"""Verify the local MFLUX optimizer checkpoint and export its adapter."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
from zipfile import ZipFile

from run_klein import RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("smoke", "pilot"))
    args = parser.parse_args()

    import torch
    from safetensors.torch import load

    target = {"smoke": 1, "pilot": 32}[args.arm]
    logs = [json.loads(line) for line in (RUN / f"{args.arm}_config_training_steps.jsonl").read_text().splitlines()]
    if [row["step"] for row in logs] != list(range(1, target + 1)) or any(
        not math.isfinite(row["loss"]) for row in logs
    ):
        raise RuntimeError("Loss audit has incorrect update counts or nonfinite loss")
    matches = list((RUN / f"training_{args.arm}").glob(f"**/{target:07d}_checkpoint.zip"))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one checkpoint, found {matches}")
    with ZipFile(matches[0]) as checkpoint:
        if checkpoint.testzip():
            raise RuntimeError("Corrupt training archive")
        records = json.loads(checkpoint.read("checkpoint.json"))
        files = records["files"]
        iterator = json.loads(checkpoint.read(files["iterator"]))
        optimizer = load(checkpoint.read(files["optimizer"]))
        data = checkpoint.read(files["lora_adapter"])
        adapter = load(data)
        if iterator["num_iterations"] != target or int(optimizer["step"].item()) != target:
            raise RuntimeError("Optimizer and iterator counters do not match expected update count")
        updated = [v for k, v in adapter.items() if k.endswith(".lora_B.weight")]
        if not updated or not any(torch.count_nonzero(v).item() for v in updated):
            raise RuntimeError("No updated LoRA-B weights found")
        if any(not torch.isfinite(v).all() for v in (*adapter.values(), *optimizer.values())):
            raise RuntimeError("Nonfinite adapter or optimizer weights")
    output = RUN / f"klein_{args.arm}_lora.safetensors"
    output.write_bytes(data)
    report = {
        "updates": target, "training_set": records["metadata"]["number_of_training_data"],
        "mean_loss": statistics.mean(row["loss"] for row in logs),
        "sampled_peak_mlx_bytes": max(row["mlx_peak_bytes_so_far"] for row in logs),
        "duration": records["metadata"]["duration"],
        "checkpoint": str(matches[0]), "adapter": str(output),
        "adapter_sha256": hashlib.sha256(data).hexdigest(),
    }
    (RUN / f"training_{args.arm}_verified.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
