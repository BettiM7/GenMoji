"""Verify the full adapted comparison and measure a white-background proxy."""
from collections import Counter
import json
import math
import statistics

from PIL import Image, ImageDraw

from compare_larger_sana import FULL_OUT, MODEL, REVISION, reference
from run_comparison import CATEGORIES, SANA, read_inputs, sha256, write_json
from run_three_seed import scheduler_settings


def white_corners(image):
    """Require at least 95% near-white pixels in each 16px corner."""
    width, height = image.size
    for x, y in ((0, 0), (width - 16, 0), (0, height - 16), (width - 16, height - 16)):
        pixels = image.crop((x, y, x + 16, y + 16)).get_flattened_data()
        if sum(min(rgb) >= 245 for rgb in pixels) < math.ceil(0.95 * len(pixels)):
            return False
    return True


def main():
    config, benchmark = read_inputs()
    seeds = config["seeds"]
    expected_1600 = json.loads((FULL_OUT / "summary.json").read_text())["adapter_sha256"]
    prompts = benchmark["prompts"]
    records = []
    stats = {}
    for model in ("0.6B", "1.6B"):
        counts, runtimes, peaks = Counter(), [], []
        for prompt in prompts:
            for seed in seeds:
                original = reference(prompt, seed, adapted=True)
                path = original if model == "0.6B" else FULL_OUT / prompt["id"] / f"seed_{seed}.png"
                meta = json.loads(path.with_suffix(".json").read_text())
                baseline = json.loads(original.with_suffix(".json").read_text())
                for key in ("prompt", "seed", "steps", "guidance_scale", "width", "height",
                            "dtype", "vae_dtype", "text_encoder_dtype", "scheduler"):
                    if meta[key] != baseline[key]:
                        raise RuntimeError(f"Unmatched {key}: {path}")
                if scheduler_settings(meta["scheduler_config"]) != scheduler_settings(baseline["scheduler_config"]):
                    raise RuntimeError(f"Unmatched scheduler settings: {path}")
                if model == "1.6B":
                    expected = (MODEL, REVISION, expected_1600, 1.0)
                    actual = tuple(meta[key] for key in ("model_id", "model_revision", "adapter_sha256", "adapter_scale"))
                    if actual != expected:
                        raise RuntimeError(f"Unmatched 1.6B checkpoint: {path}")
                if meta["status"] != "completed" or meta["image_sha256"] != sha256(path):
                    raise RuntimeError(f"Invalid image record: {path}")
                with Image.open(path) as image:
                    if image.size != (512, 512) or image.mode != "RGB":
                        raise RuntimeError(f"Invalid image format: {path}")
                    white = white_corners(image)
                counts[prompt["category"]] += int(white)
                if not meta["cold_generation"]:
                    runtimes.append(meta["runtime_seconds"])
                if meta.get("peak_driver_bytes") is not None:
                    peaks.append(meta["peak_driver_bytes"])
                records.append({"model": model, "prompt_id": prompt["id"], "seed": seed,
                                "near_white_corners": white, "path": str(path)})
        stats[model] = {
            "images": len(prompts) * len(seeds),
            "mean_warm_seconds": statistics.mean(runtimes),
            "sampled_peak_driver_bytes": max(peaks, default=None),
            "near_white_corners": {"all": sum(counts.values()), **dict(counts)},
        }

    for category in CATEGORIES:
        filtered = [p for p in prompts if p["category"] == category]
        width, row, offset = 82, 74, 320
        canvas = Image.new("RGB", (offset + 6 * width, 26 + row * len(filtered)), "#edf1f4")
        draw = ImageDraw.Draw(canvas)
        for col, (seed, model) in enumerate((s, m) for s in seeds for m in ("0.6B", "1.6B")):
            draw.text((offset + col * width + 3, 6), f"{seed} / {model}", fill="black")
        for i, prompt in enumerate(filtered):
            y = 26 + i * row
            draw.text((6, y + 8), prompt["id"], fill="black")
            draw.text((6, y + 26), prompt["content"][:54], fill="black")
            for col, (seed, model) in enumerate((s, m) for s in seeds for m in ("0.6B", "1.6B")):
                path = (reference(prompt, seed, adapted=True) if model == "0.6B"
                        else FULL_OUT / prompt["id"] / f"seed_{seed}.png")
                with Image.open(path) as image:
                    canvas.paste(image.resize((64, 64), Image.Resampling.LANCZOS),
                                 (offset + col * width + 3, y))
        canvas.save(FULL_OUT / f"{category}_at_64px.png")
    write_json(FULL_OUT / "paired_audit.json", {
        "white_background_proxy": "Each 16x16 corner must be >=95% pixels whose RGB channels are all >=245.",
        "benchmark_sha256": sha256(SANA.parent / config["prompts_file"]),
        "models": stats, "records": records,
    })
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
