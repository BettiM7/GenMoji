"""Check the two completed pilot arms used identical samples and timesteps."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    original = read_rows(HERE / "original_train.jsonl")
    descriptive = read_rows(HERE / "descriptive_train.jsonl")
    if len(original) != len(descriptive) or any(
        a["caption"] == b["caption"] or
        {k: v for k, v in a.items() if k != "caption"} != {k: v for k, v in b.items() if k != "caption"}
        for a, b in zip(original, descriptive)
    ):
        raise RuntimeError("The two training manifests must differ only in captions")
    stats, schedules = {}, []
    for arm in ("original", "descriptive"):
        run = RUNS / f"composition_caption_{arm}_v1"
        rows = read_rows(run / "loss.jsonl")
        stage = json.loads((run / "stage_000128.json").read_text())
        if stage["status"] != "complete" or [row["step"] for row in rows] != list(range(1, 129)):
            raise RuntimeError(f"{arm} update budget not met")
        counts = Counter(row["id"] for row in rows)
        if counts != {row["id"]: 4 for row in original}:
            raise RuntimeError(f"{arm} exposure mismatch")
        if any(not math.isfinite(row["loss"]) or not math.isfinite(row["gradient_norm"])
               or row["gradient_norm"] <= 0 or row["changed_tensors"] <= 0 for row in rows):
            raise RuntimeError(f"{arm} contains invalid updates")
        checkpoint = run / "checkpoints/step_000128"
        checks = json.loads((checkpoint / "checksums.json").read_text())
        for relative, digest in checks.items():
            if hashlib.sha256((checkpoint / relative).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"Checkpoint verification failed: {arm}/{relative}")
        schedules.append([(row["id"], row["sigma"]) for row in rows])
        stats[arm] = {
            **stage, "unique_training_images": len(counts),
            "mean_loss": statistics.mean(row["loss"] for row in rows),
            "mean_step_seconds": statistics.mean(row["seconds"] for row in rows),
            "peak_gradient_norm": max(row["gradient_norm"] for row in rows),
            "checkpoint_checksums_verified": True,
        }
    if schedules[0] != schedules[1]:
        raise RuntimeError("The sample or timestep sequence differed")
    print(json.dumps({"matched_sample_and_timestep_schedule": True, "conditions": stats}, indent=2))


if __name__ == "__main__":
    main()
