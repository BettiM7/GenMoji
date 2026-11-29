"""Review an ordered three-seed candidate batch using archived adapted Sana outputs."""
from collections import Counter
import json
from pathlib import Path
import statistics

from PIL import Image, ImageDraw

from run_comparison import ADAPTER, CATEGORIES, OUT as SEED42, SCALE, read_inputs, sha256, write_json
from run_three_seed import OUT as THREE_SEED

OUT = THREE_SEED / "candidate_batch"
SEEDS = (42, 123, 456)


def candidates(prompts):
    records = {}
    adapter_hash = sha256(ADAPTER)
    for prompt in prompts:
        prompt_id = prompt["id"]
        records[prompt_id] = []
        for seed in SEEDS:
            path = (SEED42 if seed == 42 else THREE_SEED) / "adapted" / prompt_id / f"seed_{seed}.png"
            metadata = json.loads(path.with_suffix(".json").read_text())
            checks = {
                "prompt": prompt["prompt"], "seed": seed, "image_sha256": sha256(path),
                "adapter_sha256": adapter_hash, "adapter_scale": SCALE,
                "checkpoint_step": 1000, "width": 512, "height": 512,
            }
            if any(metadata[key] != value for key, value in checks.items()):
                raise ValueError(f"Candidate metadata mismatch: {path}")
            records[prompt_id].append((path, metadata))
    return records


def sheets(prompts, records):
    for category in CATEGORIES:
        group = [prompt for prompt in prompts if prompt["category"] == category]
        cell_width, row_height = 248, 188
        canvas = Image.new("RGB", (3 * cell_width, 24 + len(group) * row_height), "#f1f4f6")
        draw = ImageDraw.Draw(canvas)
        for col, seed in enumerate(SEEDS):
            draw.text((col * cell_width + 5, 5), f"Candidate {col + 1} / seed {seed}", fill="black")
        for row, prompt in enumerate(group):
            y = 24 + row * row_height
            draw.text((5, y + 2), f"{prompt['id']} | {prompt['content']}", fill="black")
            for col, (path, _) in enumerate(records[prompt["id"]]):
                with Image.open(path) as img:
                    x = col * cell_width + 5
                    canvas.paste(img.resize((152, 152), Image.Resampling.LANCZOS), (x, y + 22))
                    canvas.paste(img.resize((64, 64), Image.Resampling.LANCZOS), (x + 160, y + 22))
                    draw.text((x + 162, y + 90), "64 px", fill="black")
        canvas.save(OUT / f"{category}_candidates.png")


def summarize(prompts, records, reviews):
    if set(reviews) != {prompt["id"] for prompt in prompts}:
        raise ValueError("Review must cover every frozen prompt")
    summary = {}
    rows = []
    for category in (*CATEGORIES, "overall"):
        counts = Counter()
        for prompt in prompts:
            if category != "overall" and category != prompt["category"]:
                continue
            statuses = reviews[prompt["id"]]
            if len(statuses) != len(SEEDS):
                raise ValueError(f"Incomplete review: {prompt['id']}")
            clean, correct = zip(*[(r["style"], r["adherence"]) for r in statuses])
            passes = [s and a for s, a in zip(clean, correct)]
            counts["prompts"] += 1
            counts["style_first"] += clean[0]
            counts["style_any"] += any(clean)
            counts["adherence_first"] += correct[0]
            counts["adherence_any"] += any(correct)
            counts["pass_first"] += passes[0]
            counts["pass_first_two"] += any(passes[:2])
            counts["pass_any"] += any(passes)
            counts["rescued"] += not passes[0] and any(passes)
            if category == "overall":
                rows.append({
                    "prompt_id": prompt["id"], "prompt": prompt["content"],
                    "first_pass_seed": next((seed for seed, passed in zip(SEEDS, passes) if passed), None),
                    "candidates": [
                        {"seed": seed, "image": str(path), **status, "pass": passed}
                        for seed, (path, _), status, passed in zip(SEEDS, records[prompt["id"]], statuses, passes)
                    ],
                })
        summary[category] = dict(counts)
    timings = [[meta["runtime_seconds"] for _, meta in batch] for batch in records.values()]
    write_json(OUT / "results.json", {
        "review": "One unblinded reviewer, using archived outputs and a fixed candidate order; ambiguous details fail.",
        "condition": "Sana 0.6B, step 1000, LoRA strength 0.35",
        "seed_order": SEEDS, "category_results": summary,
        "mean_serial_inference_seconds": {
            str(n): statistics.mean(sum(t[:n]) for t in timings) for n in range(1, 4)
        },
        "prompts": rows,
    })
    print(json.dumps(summary, indent=2))


def main():
    _, benchmark = read_inputs()
    prompts = benchmark["prompts"]
    records = candidates(prompts)
    OUT.mkdir(exist_ok=True)
    sheets(prompts, records)
    review = Path(__file__).with_name("candidate_batch_review.json")
    if review.exists():
        summarize(prompts, records, json.loads(review.read_text()))


if __name__ == "__main__":
    main()
