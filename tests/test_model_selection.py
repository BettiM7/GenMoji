"""Exercise the family switch through preparation and PNG generation entry points."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image
from genmoji.cli import main


class ModelSelectionTests(unittest.TestCase):
    def test_prepare_flag_selects_resolution_and_path(self):
        for architecture, resolution in (("sd15", 512), ("sdxl", 1024)):
            with self.subTest(architecture=architecture), patch.object(
                sys, "argv", ["genmoji", "prepare", "--architecture", architecture]
            ), patch("genmoji.data.prepare_dataset", return_value={"counts": {"train": 1}}) as prepare:
                with redirect_stdout(io.StringIO()):
                    main()
                self.assertEqual(prepare.call_args.kwargs["resolution"], resolution)
                self.assertEqual(prepare.call_args.kwargs["output"].name, f"openmoji-{resolution}-curated")
                self.assertEqual(prepare.call_args.kwargs["validation_fraction"], 0.1)
                self.assertEqual(prepare.call_args.kwargs["test_fraction"], 0)
                self.assertTrue(prepare.call_args.kwargs["curate"])
                self.assertEqual(prepare.call_args.kwargs["caption_dropout"], 0.1)

    def test_prepare_variants_select_paths(self):
        for extra, name, curate, dropout in (
            (["--no-curate"], "openmoji-512-90-10", False, 0.0),
            (["--captions", "captions.jsonl"], "openmoji-512-curated-vlm", True, 0.1),
        ):
            with self.subTest(extra=extra), patch.object(sys, "argv", ["genmoji", "prepare", *extra]), \
                    patch("genmoji.data.prepare_dataset", return_value={"counts": {"train": 1}}) as prepare:
                with redirect_stdout(io.StringIO()):
                    main()
                self.assertEqual(prepare.call_args.kwargs["output"].name, name)
                self.assertEqual(prepare.call_args.kwargs["curate"], curate)
                self.assertEqual(prepare.call_args.kwargs["caption_dropout"], dropout)

    def test_generation_uses_record_family_pipeline_and_native_or_downscaled_png(self):
        path = Path(__file__).resolve().parents[1] / "experiments/diffusion/generate.py"
        spec = importlib.util.spec_from_file_location("generate", path)
        generate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generate)
        for architecture, resolution in (("sd15", 512), ("sdxl", 1024)):
            for export_size in (None, 128):
                with self.subTest(architecture=architecture, export_size=export_size), tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    record = root / "training.json"
                    record.write_text(json.dumps({"config": {"architecture": architecture, "model": "fixture/model"},
                                                  "model_revision": "a" * 40}))
                    torch = SimpleNamespace(
                        cuda=SimpleNamespace(is_available=lambda: False),
                        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
                        float32="float32", float16="float16", Generator=MagicMock())
                    sd15, sdxl = MagicMock(), MagicMock()
                    selected = sdxl if architecture == "sdxl" else sd15
                    pipe = selected.from_pretrained.return_value.to.return_value
                    pipe.return_value = SimpleNamespace(images=[Image.new("RGB", (resolution, resolution))])
                    diffusers = SimpleNamespace(StableDiffusionPipeline=sd15, StableDiffusionXLPipeline=sdxl,
                                                DDIMScheduler=MagicMock())
                    argv = [str(path), "--training-record", str(record), "--prompt", "robot", "--seed", "42",
                            "--output", str(root / "images")]
                    if export_size:
                        argv += ["--export-size", str(export_size)]
                    with patch.dict(sys.modules, {"torch": torch, "diffusers": diffusers}), patch.object(sys, "argv", argv):
                        with redirect_stdout(io.StringIO()):
                            generate.main()
                    selected.from_pretrained.assert_called_once()
                    (sd15 if architecture == "sdxl" else sdxl).from_pretrained.assert_not_called()
                    self.assertEqual(pipe.call_args.kwargs["height"], resolution)
                    png = next((root / "images").rglob("*.png"))
                    with Image.open(png) as image:
                        self.assertEqual(image.size, (export_size or resolution,) * 2)
                    metadata = json.loads(png.with_suffix(".json").read_text())
                    self.assertEqual(metadata["architecture"], architecture)
                    self.assertEqual(metadata["resolution"], resolution)


if __name__ == "__main__":
    unittest.main()
