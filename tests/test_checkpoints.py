"""Check milestone retention, failed saves, and execution of a real Accelerate save."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from genmoji.checkpoints import prune_checkpoints, retention_after_save


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def create(self, step):
        checkpoint = self.root / f"checkpoint-{step}"
        checkpoint.mkdir(exist_ok=True)
        (checkpoint / "optimizer.bin").write_bytes(b"state")
        return checkpoint

    def test_at_950_keep_500_and_newest_two(self):
        for step in range(50, 1000, 50):
            self.create(step)
        self.assertEqual(prune_checkpoints(self.root, 2, 500),
                         ["checkpoint-500", "checkpoint-900", "checkpoint-950"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),
                         ["checkpoint-500", "checkpoint-900", "checkpoint-950"])

    def test_milestones_survive_multiple_rounds_and_resume(self):
        for step in range(50, 1600, 50):
            self.create(step)
            retained = prune_checkpoints(self.root, 2, 500)
            self.assertIn(f"checkpoint-{step}", retained)
            for milestone in range(500, step + 1, 500):
                self.assertIn(f"checkpoint-{milestone}", retained)
        self.assertEqual(set(retained), {"checkpoint-500", "checkpoint-1000",
                                         "checkpoint-1500", "checkpoint-1550"})

    def test_unrelated_files_and_symlinks_are_untouched(self):
        self.create(50)
        self.create(100)
        (self.root / "checkpoint-not-a-step").mkdir()
        target = self.root / "elsewhere"
        target.mkdir()
        (self.root / "checkpoint-25").symlink_to(target, target_is_directory=True)
        (self.root / "training.json").write_text("{}")
        prune_checkpoints(self.root, 1, 0)
        self.assertTrue((self.root / "checkpoint-25").is_symlink())
        self.assertTrue((self.root / "checkpoint-not-a-step").is_dir())
        self.assertTrue((self.root / "training.json").is_file())
        self.assertFalse((self.root / "checkpoint-50").exists())

    def test_failed_save_does_not_prune_previous_checkpoints(self):
        self.create(50)
        self.create(100)

        class Accelerator:
            is_main_process = True

            def save_state(self, output_dir, **kwargs):
                Path(output_dir).mkdir()
                raise OSError("save interrupted")

        original = Accelerator.save_state
        with self.assertRaisesRegex(OSError, "interrupted"):
            with retention_after_save(Accelerator, 1, 500):
                Accelerator().save_state(self.root / "checkpoint-150")
        self.assertIs(Accelerator.save_state, original)
        self.assertTrue((self.root / "checkpoint-50/optimizer.bin").exists())
        self.assertTrue((self.root / "checkpoint-100/optimizer.bin").exists())

    def test_pruning_happens_after_full_save_and_preserves_return_value(self):
        old = self.create(50)

        class Accelerator:
            is_main_process = True

            def save_state(self, output_dir, **kwargs):
                assert old.exists(), "must retain previous checkpoint while saving"
                Path(output_dir).mkdir()
                (Path(output_dir) / "optimizer.bin").write_bytes(b"complete")
                return "saved"

        with redirect_stdout(io.StringIO()), retention_after_save(Accelerator, 1, 500):
            result = Accelerator().save_state(self.root / "checkpoint-100")
        self.assertEqual(result, "saved")
        self.assertFalse(old.exists())
        self.assertTrue((self.root / "checkpoint-100/optimizer.bin").exists())

    def test_wrapper_with_real_accelerate_saves_and_restores_optimizer(self):
        script = self.root / "trainer.py"
        script.write_text('''import argparse
from pathlib import Path
import torch
from accelerate import Accelerator
p = argparse.ArgumentParser()
p.add_argument("--output_dir")
a = p.parse_args()
accelerator = Accelerator(cpu=True)
model = torch.nn.Linear(1, 1)
optimizer = torch.optim.AdamW(model.parameters())
model, optimizer = accelerator.prepare(model, optimizer)
loss = model(torch.ones(1, 1)).sum()
accelerator.backward(loss)
optimizer.step()
for step in range(50, 1100, 50):
    accelerator.save_state(str(Path(a.output_dir) / f"checkpoint-{step}"))
accelerator.load_state(str(Path(a.output_dir) / "checkpoint-500"))
assert optimizer.state_dict()["state"], "optimizer state was not restored"
''')
        output = self.root / "output"
        result = subprocess.run([sys.executable, "-m", "genmoji.checkpoints",
                                 "--keep-recent", "2", "--keep-every", "500",
                                 "--trainer", str(script), "--", "--output_dir", str(output)],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual({p.name for p in output.iterdir()},
                         {"checkpoint-500", "checkpoint-1000", "checkpoint-1050"})
        for checkpoint in output.iterdir():
            self.assertTrue((checkpoint / "optimizer.bin").is_file())
            self.assertTrue((checkpoint / "scheduler.bin").is_file() or
                            (checkpoint / "random_states_0.pkl").is_file())


if __name__ == "__main__":
    unittest.main()
