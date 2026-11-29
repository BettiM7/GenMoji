"""Run the stock MFLUX trainer with a per-step finite-loss audit."""
import argparse
import json
from pathlib import Path
import time

from run_klein import RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    import mlx.core as mx
    from mflux.models.common.training.runner import TrainingRunner
    from mflux.models.common.training.trainer import TrainingTrainer

    start = time.perf_counter()
    previous = start
    step = 0
    check = TrainingTrainer._step_is_finite

    def audit(loss):
        nonlocal step, previous
        step += 1
        if not check(loss):
            raise RuntimeError(f"Nonfinite training loss at step {step}")
        now = time.perf_counter()
        record = {"step": step, "loss": float(loss), "interval_seconds": now - previous,
                  "mlx_peak_bytes_so_far": mx.get_peak_memory()}
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        previous = now
        return True

    TrainingTrainer._step_is_finite = staticmethod(audit)
    audit_path = RUN / f"{args.config.stem}_training_steps.jsonl"
    with audit_path.open("x") as handle:
        TrainingRunner.train(config_path=str(args.config.resolve()), resume_path=None)
    print(f"Completed {step} finite-loss checks in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
