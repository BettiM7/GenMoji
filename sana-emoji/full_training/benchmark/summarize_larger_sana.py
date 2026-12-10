"""Validate the 1.6B pilot and export metrics and 64px style previews."""
import json
import math
import statistics

from PIL import Image, ImageDraw

from compare_larger_sana import MODEL, REVISION, OUT, SEEDS, reference
from run_comparison import SANA, read_inputs, sha256, write_json
from run_three_seed import scheduler_settings

TRAIN = SANA / "pilot/runs/sana_1600m_openmoji_rank4_v1"
ADAPTED = OUT / "lora_step200"


def record(path):
    return json.loads(path.read_text())


def main():
    rows = [json.loads(line) for line in (TRAIN / "loss.jsonl").read_text().splitlines()]
    if [row["step"] for row in rows] != list(range(1, 201)) or any(
        not math.isfinite(row["loss"]) or not math.isfinite(row["gradient_norm"])
        or row["gradient_norm"] <= 0 or row["changed_tensors"] <= 0 for row in rows
    ):
        raise ValueError("Invalid training record")
    for step in (1, 200):
        checkpoint = TRAIN / f"checkpoints/step_{step:06d}"
        for file, checksum in record(checkpoint / "checksums.json").items():
            if checksum != sha256(checkpoint / file):
                raise ValueError(f"Checkpoint checksum differs: {checkpoint / file}")
    adapter = TRAIN / "checkpoints/step_000200/adapter/pytorch_lora_weights.safetensors"
    stats = {
        "training": {
            "optimizer_updates": len(rows), "unique_images": len({row["id"] for row in rows}),
            "mean_loss": statistics.mean(row["loss"] for row in rows),
            "mean_update_seconds": statistics.mean(row["seconds"] for row in rows),
            "peak_driver_bytes": max(record(TRAIN / f"stage_{step:06d}.json")["peak_driver_bytes"]
                                     for step in (1, 200)),
            "wall_seconds": sum(record(TRAIN / f"stage_{step:06d}.json")["total_process_seconds"]
                                for step in (1, 200)),
            "checkpoint_sha256": sha256(adapter),
        },
        "inference": {},
    }
    prompts = [p for p in read_inputs()[1]["prompts"] if p["category"] == "relationships"]
    for name, directory in (("pretrained", OUT), ("adapted", ADAPTED)):
        measurements = []
        for prompt in prompts:
            for seed in SEEDS:
                original = reference(prompt, seed)
                old = record(original.with_suffix(".json"))
                image = directory / prompt["id"] / f"seed_{seed}.png"
                meta = record(image.with_suffix(".json"))
                for key in ("width", "height", "seed", "prompt", "dtype", "steps", "guidance_scale", "scheduler"):
                    if old[key] != meta[key]:
                        raise ValueError(f"Comparison mismatch on {key}: {image}")
                if scheduler_settings(meta["scheduler_config"]) != scheduler_settings(old["scheduler_config"]):
                    raise ValueError(f"Scheduler config mismatch: {image}")
                if meta["model_id"] != MODEL or meta["model_revision"] != REVISION or sha256(image) != meta["image_sha256"]:
                    raise ValueError(f"Model or image mismatch: {image}")
                if name == "adapted" and (meta["adapter_sha256"], meta["adapter_scale"]) != (sha256(adapter), 1.0):
                    raise ValueError(f"Adapter mismatch: {image}")
                with Image.open(image) as img:
                    if img.size != (512, 512) or img.mode != "RGB":
                        raise ValueError(f"Invalid image: {image}")
                    img.verify()
                measurements.append(meta)
        stats["inference"][name] = {
            "images": len(measurements),
            "mean_seconds": statistics.mean(m["runtime_seconds"] for m in measurements),
            "steady_mean_seconds": statistics.mean(m["runtime_seconds"] for m in measurements if not m["cold_generation"]),
            "peak_driver_bytes": max(m["peak_driver_bytes"] for m in measurements),
        }
    sheet = Image.new("RGB", (560, 38 + 84 * len(prompts)), "#f1f4f6")
    draw = ImageDraw.Draw(sheet)
    for col, text in enumerate(("42 base", "42 LoRA", "123 base", "123 LoRA")):
        draw.text((235 + col * 76, 7), text, fill="black")
    for i, prompt in enumerate(prompts):
        y = 36 + 84 * i
        draw.text((7, y + 21), f"{prompt['id']} / 64 px", fill="black")
        for col, (directory, seed) in enumerate((d, s) for s in SEEDS for d in (OUT, ADAPTED)):
            path = directory / prompt["id"] / f"seed_{seed}.png"
            with Image.open(path) as image:
                sheet.paste(image.resize((64, 64), Image.Resampling.LANCZOS), (235 + col * 76, y))
    sheet.save(ADAPTED / "emoji_at_64px.png")
    write_json(ADAPTED / "metrics.json", stats)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
