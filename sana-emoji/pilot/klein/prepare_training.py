"""Prepare a bounded Klein LoRA pilot from the existing balanced OpenMoji training split."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

from run_klein import HERE, ROOT, RUN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    snapshot = args.snapshot.resolve(strict=True)
    dataset = ROOT / "datasets/openmoji-17.0.0-full"
    def rows(name):
        return [json.loads(line) for line in (dataset / "manifests" / name).read_text().splitlines()]
    groups = defaultdict(list)
    for row in rows("pilot_train.jsonl"):
        groups[row["category"]].append(row)
    rng = random.Random(42)
    for group in groups.values():
        rng.shuffle(group)
    chosen = []
    while len(chosen) < 32:
        for category in sorted(groups):
            if groups[category] and len(chosen) < 32:
                chosen.append(groups[category].pop())
    val = {row["split_group"] for row in rows("validation.jsonl")}
    if len({row["split_group"] for row in chosen}) != 32 or any(row["split_group"] in val for row in chosen):
        raise RuntimeError("Unacceptable overlap in training data")

    for name, selected in (("smoke", chosen[:1]), ("pilot", chosen)):
        data = RUN / f"training_data_{name}"
        data.mkdir(parents=True, exist_ok=True)
        for row in selected:
            image = dataset / row["image"]
            if hashlib.sha256(image.read_bytes()).hexdigest() != row["image_sha256"]:
                raise RuntimeError(f"Image checksum mismatch: {image}")
            shutil.copyfile(image, data / f"{row['id']}.png")
            (data / f"{row['id']}.txt").write_text(row["caption"] + "\n")
        (data / "provenance.json").write_text(json.dumps(selected, indent=2) + "\n")
        targets = [
            {"module_path": f"transformer_blocks.{{block}}.attn.{name}",
             "rank": 4, "alpha": 4, "blocks": {"start": 0, "end": 5}}
            for name in ("to_q", "to_k", "to_v")
        ]
        targets.append({
            "module_path": "single_transformer_blocks.{block}.attn.to_qkv_mlp_proj",
            "rank": 4, "alpha": 4, "blocks": {"start": 0, "end": 20},
        })
        config = {
            "model": "flux2-klein-base-4b", "model_path": str(snapshot),
            "seed": 42, "data": str(data), "steps": 50, "guidance": 1.0,
            "quantize": 8, "gradient_checkpointing": True, "low_ram": True,
            "cache_limit_gb": 2, "max_resolution": 512,
            "training_loop": {"num_epochs": 1, "batch_size": 1},
            "optimizer": {"name": "AdamW", "learning_rate": 0.0001,
                          "optimizer_params": {"weight_decay": 0.0001}, "max_grad_norm": 1.0},
            "checkpoint": {"output_path": str(RUN / f"training_{name}"), "save_frequency": len(selected)},
            "lora_layers": {"targets": targets},
        }
        (RUN / f"{name}_config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(f"{name}: selected {len(selected)} training-only images")


if __name__ == "__main__":
    main()
