"""Generate Text-to-Emoji v1 images with multi-condition guidance (SD 1.5).

Each compositional benchmark prompt is split into conditions A and B
(conditions.json). Every denoising step combines the unconditional, A and B
predictions with guidance scale s and weights (w, 1 - w), or (1, 1) for the
sum weighting. Settings, seeds, output layout and metadata follow
experiments/diffusion/generate.py, so the images can be compared with the
standard CFG runs. Rerunning a command skips
completed images with matching settings. The safety checker's verdict is stored
in each sidecar, but flagged images are kept instead of being replaced with
black images (regenerate_filtered.py restores them in the CFG runs).
"""

import argparse
import hashlib
import json
import math
import time
from itertools import product
from pathlib import Path

import yaml

from genmoji.guidance import (
    adapter_file_from,
    file_sha256,
    find_training_record,
    load_adapter,
    load_conditions,
    load_pipeline,
    resolve_revision,
    sample,
    select_device,
    synchronize,
    training_steps_for,
    weightings,
)
from genmoji.models import PROFILES

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "benchmarks" / "text-to-emoji-v1"
DEFAULT_CONDITIONS = Path(__file__).resolve().parent / "conditions.json"
# Settings that must match for an existing image to count as already generated.
SETTING_KEYS = ("full_prompt", "conditions", "seed", "model", "model_revision", "adapter_sha256",
                "adapter_weight", "scheduler", "eta", "steps", "guidance_scale", "resolution", "dtype",
                "safety_checker")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", type=Path, help="LoRA safetensors file or checkpoint folder")
    parser.add_argument("--include-baseline", action="store_true", help="Also generate without the adapter")
    parser.add_argument("--guidance", type=float, default=7.5, help="Guidance scale s, greater than 1")
    parser.add_argument("--weight", action="append", type=float,
                        help="Weight w of condition A in [0, 1]; B gets 1 - w. Repeat to sweep; default 0.5")
    parser.add_argument("--sum", action="store_true",
                        help="Also run the sum weighting (1, 1): each condition gets the full guidance scale")
    parser.add_argument("--prompt-id", action="append", help="Benchmark prompt with conditions; repeat for a subset")
    parser.add_argument("--seed", action="append", type=int, help="Repeat for multiple seeds; defaults to 42, 123, 456")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--conditions", type=Path, default=DEFAULT_CONDITIONS, help="Conditions file")
    parser.add_argument("--model", default=None, help="Base model ID; defaults to SD 1.5 or the training record")
    parser.add_argument("--revision", default=None, help="Base revision; defaults to the training record or main")
    parser.add_argument("--output", type=Path, default=Path("outputs/guidance/multi"), help="Result root")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Show planned image counts without loading a model")
    args = parser.parse_args()

    config = yaml.safe_load((BENCHMARK_DIR / "experiment_config.yaml").read_text())
    benchmark = json.loads((BENCHMARK_DIR / config["prompts_file"]).read_text())
    prompts = {prompt["id"]: prompt for prompt in benchmark["prompts"]}
    conditions = load_conditions(args.conditions, benchmark)
    conditions_sha256 = file_sha256(args.conditions)
    weights = args.weight or ([] if args.sum else [0.5])
    seeds = args.seed or config["seeds"]
    resolution = PROFILES["sd15"]["resolution"]

    if not math.isfinite(args.guidance) or args.guidance <= 1:
        parser.error("--guidance must be greater than 1")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if any(not 0 <= weight <= 1 for weight in weights) or len(set(weights)) != len(weights):
        parser.error("--weight values must be distinct and between 0 and 1")
    if len(set(seeds)) != len(seeds):
        parser.error("Duplicate seeds would overwrite images")
    prompt_ids = args.prompt_id or list(conditions)
    missing = sorted(set(prompt_ids) - set(conditions))
    if missing:
        parser.error(f"No conditions for: {', '.join(missing)} (only attributes and relationships prompts)")
    if len(set(prompt_ids)) != len(prompt_ids):
        parser.error("Duplicate benchmark prompt IDs")

    adapter_file = adapter_sha256 = training_steps = record = None
    if args.adapter:
        try:
            adapter_file = adapter_file_from(args.adapter)
        except FileNotFoundError as error:
            parser.error(str(error))
        adapter_sha256 = hashlib.sha256(adapter_file.read_bytes()).hexdigest()
        record_path = find_training_record(adapter_file)
        record = json.loads(record_path.read_text()) if record_path else None
        if record and record["config"].get("architecture", "sd15") != "sd15":
            parser.error("Multi-condition guidance is implemented for SD 1.5 adapters only")
        training_steps = training_steps_for(adapter_file, adapter_sha256, record)
    model = args.model or (record["config"]["model"] if record else PROFILES["sd15"]["model"])
    revision = args.revision or (record["model_revision"] if record else "main")
    if record and (model != record["config"]["model"] or revision != record["model_revision"]):
        parser.error("Model/revision differs from the adapter's training record")

    variants = []
    if args.include_baseline or not adapter_file:
        variants.append((None, "base"))
    if adapter_file:
        variants.append((adapter_file, f"step-{training_steps}" if training_steps is not None else "step-unknown"))

    device = "dry-run" if args.dry_run else select_device(args.device)
    dtype = "torch.float16" if device in ("cuda", "mps") else "torch.float32"
    resolved_revision = revision if args.dry_run else resolve_revision(model, revision)
    model_folder = model.replace("/", "--")

    planned = []
    for adapter, label in variants:
        for name, weight_a, weight_b in weightings(weights, args.sum):
            condition = f"{label}_s{args.guidance:g}_{name}"
            jobs, existing = [], 0
            for prompt_id, seed in product(prompt_ids, seeds):
                prompt = prompts[prompt_id]
                png = args.output / model_folder / condition / prompt_id / f"seed_{seed}.png"
                metadata = {
                    "mode": "multi-condition", "variant": "adapted" if adapter else "baseline",
                    "benchmark": config["benchmark"], "benchmark_version": benchmark["version"],
                    "prompt_id": prompt_id, "category": prompt["category"],
                    "expected_elements": prompt["expected_elements"], "full_prompt": prompt["prompt"],
                    "conditions": [
                        {"label": "A", "text": conditions[prompt_id]["a"], "weight": weight_a},
                        {"label": "B", "text": conditions[prompt_id]["b"], "weight": weight_b},
                    ],
                    "weighting": "sum" if name == "sum" else "convex", "weight_a": weight_a,
                    "conditions_file": str(args.conditions), "conditions_sha256": conditions_sha256,
                    "seed": seed, "model": model, "model_revision": resolved_revision, "requested_revision": revision,
                    "adapter_sha256": adapter_sha256 if adapter else None,
                    "training_steps": training_steps if adapter else None,
                    "adapter_weight": 1.0 if adapter else 0.0,
                    "scheduler": "DDIM", "eta": 0.0, "steps": args.steps, "guidance_scale": args.guidance,
                    "architecture": "sd15", "resolution": resolution, "export_resolution": resolution,
                    "device": device, "dtype": dtype, "condition": condition,
                    "safety_checker": "verdict recorded, image not masked",
                }
                sidecar = png.with_suffix(".json")
                if png.exists() and sidecar.exists():
                    if not args.dry_run:
                        previous = json.loads(sidecar.read_text())
                        changed = [key for key in SETTING_KEYS if previous.get(key) != metadata.get(key)]
                        if changed:
                            parser.error(f"{png} exists with different {', '.join(changed)}; use a new --output")
                    existing += 1
                    continue
                jobs.append((png, metadata))
            planned.append((adapter, name, jobs))
            print(f"{condition}: {len(jobs)} to generate, {existing} already done", flush=True)
    if args.dry_run or not any(jobs for _, _, jobs in planned):
        return

    pipe = load_pipeline(model, resolved_revision, device)
    loaded = None
    cold = True
    for adapter, _, jobs in planned:
        if adapter != loaded:
            if loaded:
                pipe.unload_lora_weights()
            if adapter:
                load_adapter(pipe, adapter)
            loaded = adapter
        for png, metadata in jobs:
            png.parent.mkdir(parents=True, exist_ok=True)
            pairs = [(item["text"], item["weight"]) for item in metadata["conditions"]]
            synchronize(device)
            started = time.perf_counter()
            image, info = sample(pipe, pairs, guidance_scale=args.guidance, num_inference_steps=args.steps,
                                 seed=metadata["seed"], height=resolution, width=resolution)
            synchronize(device)
            metadata["elapsed_seconds"] = time.perf_counter() - started
            metadata["cold_generation"] = cold
            cold = False
            metadata.update(nfe_per_step=info["nfe_per_step"], total_nfe=info["total_nfe"],
                            unet_conditions=info["unet_conditions"],
                            nsfw_content_detected=info["nsfw_content_detected"])
            image.save(png)
            # The sidecar is written last and marks the image as complete.
            png.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"Saved {png} ({metadata['elapsed_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
