"""Generate FLUX.2 [klein] Base baseline or LoRA images for the Text-to-Emoji v1 benchmark.

Mirrors experiments/diffusion/generate.py: same prompts, seeds, output layout
({model}/{condition}/{prompt_id}/seed_{seed}.png) and JSON sidecar fields, so
FLUX.2 results sit next to the SD 1.5 and SDXL v2 results.

Prompts are encoded first with the Qwen3 text encoder, which is then freed before
the transformer loads. Peak memory stays near one model at a time, which lets the
4B model run on a 24 GB Mac.

Text conditioning must match how each condition was trained:
  base     pipeline defaults: hidden layers 9 18 27, 512 tokens
  adapted  trainer settings of the GenMoji run: hidden layers 10 20 30 (the
           train_dreambooth_lora_flux2_klein.py default), 128 tokens
"""

import argparse
import gc
from itertools import product
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import time

ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_DIR = ROOT / "benchmarks" / "text-to-emoji-v1"
DEFAULT_MODEL = "black-forest-labs/FLUX.2-klein-base-4B"
SMOKE_PROMPTS = ("simple_01", "attributes_01", "relationships_01")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-id", action="append", help="Benchmark prompt ID; repeat for a subset (default: all 30)")
    parser.add_argument("--smoke", action="store_true", help=f"Shortcut for {', '.join(SMOKE_PROMPTS)} with seed 42")
    parser.add_argument("--seed", action="append", type=int, help="Repeat for multiple seeds; defaults to 42, 123, 456")
    parser.add_argument("--adapter", action="append", type=Path,
                        help="LoRA safetensors file or checkpoint directory; repeat to compare checkpoints")
    parser.add_argument("--adapter-weight", action="append", type=float, help="LoRA weight in (0, 1]; repeat to sweep")
    parser.add_argument("--include-baseline", action="store_true", help="Also generate without an adapter")
    parser.add_argument("--output", type=Path, default=Path("outputs/diffusion/text-to-emoji-v1"), help="Result root")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main", help="Base model revision; resolved to a commit and recorded")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=50, help="Model-card default for the Base model")
    parser.add_argument("--guidance", type=float, default=4.0, help="Real CFG with an empty negative prompt")
    parser.add_argument("--resolution", type=int, default=512, help="Generation size; the LoRA was trained at 512")
    parser.add_argument("--base-text-layers", type=int, nargs=3, default=[9, 18, 27])
    parser.add_argument("--base-max-sequence-length", type=int, default=512)
    parser.add_argument("--adapter-text-layers", type=int, nargs=3, default=[10, 20, 30])
    parser.add_argument("--adapter-max-sequence-length", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true", help="Show planned images without loading a model")
    args = parser.parse_args()

    import yaml

    config = yaml.safe_load((BENCHMARK_DIR / "experiment_config.yaml").read_text())
    benchmark = json.loads((BENCHMARK_DIR / config["prompts_file"]).read_text())
    prompts = benchmark["prompts"]
    if args.smoke:
        if args.prompt_id or args.seed:
            parser.error("--smoke already selects prompts and seed")
        args.prompt_id, args.seed = list(SMOKE_PROMPTS), [42]
    if args.prompt_id:
        known = {prompt["id"] for prompt in prompts}
        if unknown := set(args.prompt_id) - known:
            parser.error(f"Unknown benchmark prompt IDs: {', '.join(sorted(unknown))}")
        if len(set(args.prompt_id)) != len(args.prompt_id):
            parser.error("Duplicate benchmark prompt IDs")
        prompts = [prompt for prompt in prompts if prompt["id"] in args.prompt_id]
    seeds = args.seed or config["seeds"]
    if len(set(seeds)) != len(seeds):
        parser.error("Duplicate seeds would overwrite images")
    if args.steps < 1 or args.resolution % 16:
        parser.error("--steps must be positive and --resolution a multiple of 16")
    if args.adapter_weight and not args.adapter:
        parser.error("--adapter-weight requires --adapter")
    weights = args.adapter_weight or [None]
    if any(not math.isfinite(w) or not 0 < w <= 1 for w in args.adapter_weight or []):
        parser.error("--adapter-weight must be greater than 0 and at most 1")
    if len(set(weights)) != len(weights):
        parser.error("Duplicate adapter weights")

    conditions = []  # (adapter_file, sha256, training_steps, weights, text_layers, max_sequence_length)
    if args.include_baseline or not args.adapter:
        conditions.append((None, None, None, [None], tuple(args.base_text_layers), args.base_max_sequence_length))
    for adapter in args.adapter or []:
        adapter_file = adapter / "pytorch_lora_weights.safetensors" if adapter.is_dir() else adapter
        if not adapter_file.is_file() or adapter_file.suffix != ".safetensors":
            parser.error(f"Expected a safetensors adapter: {adapter_file}")
        checkpoint = re.fullmatch(r"checkpoint-(\d+)", adapter_file.parent.name)
        conditions.append((adapter_file, hashlib.sha256(adapter_file.read_bytes()).hexdigest(),
                           int(checkpoint.group(1)) if checkpoint else None, weights,
                           tuple(args.adapter_text_layers), args.adapter_max_sequence_length))

    import torch

    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    device = next(d for d in ("cuda", "mps", "cpu") if available[d]) if args.device == "auto" else args.device
    if not args.dry_run and not available[device]:
        parser.error(f"Device unavailable: {device}")
    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    resolved_revision = args.revision
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision) and not args.dry_run:
        from huggingface_hub import HfApi
        resolved_revision = HfApi().model_info(args.model, revision=args.revision).sha

    planned, paths = [], set()
    for adapter_file, adapter_hash, training_steps, condition_weights, layers, max_length in conditions:
        label = "base" if adapter_file is None else (
            f"step-{training_steps}" if training_steps is not None else "step-unknown")
        for weight in condition_weights:
            condition = label if weight is None else f"{label}_weight-{weight}"
            jobs = []
            for prompt, seed in product(prompts, seeds):
                png = args.output / config["output_pattern"].format(
                    model=args.model.replace("/", "--"), condition=condition, prompt_id=prompt["id"], seed=seed)
                if png in paths:
                    parser.error(f"Output collision: {png}; use distinct checkpoint steps")
                paths.add(png)
                if png.exists() and png.with_suffix(".json").exists():
                    continue  # resume: keep finished images
                jobs.append((png, {
                    "mode": "adapted" if adapter_file else "baseline",
                    "prompt": prompt["prompt"], "seed": seed, "full_prompt": prompt["prompt"],
                    "model": args.model, "model_revision": resolved_revision, "requested_revision": args.revision,
                    "adapter_sha256": adapter_hash, "training_steps": training_steps,
                    "adapter_file": str(adapter_file) if adapter_file else None,
                    "adapter_weight": (1.0 if weight is None else weight) if adapter_file else 0.0,
                    "scheduler": "FlowMatchEulerDiscreteScheduler", "steps": args.steps,
                    "guidance_scale": args.guidance, "negative_prompt": "",
                    "text_encoder_out_layers": list(layers), "max_sequence_length": max_length,
                    "architecture": "flux2-klein", "resolution": args.resolution,
                    "export_resolution": config["image"]["width"],
                    "device": device, "dtype": str(dtype), "hardware": platform.machine() + " " + platform.platform(),
                    "benchmark": config["benchmark"], "benchmark_version": benchmark["version"],
                    "prompt_id": prompt["id"], "category": prompt["category"],
                    "expected_elements": prompt["expected_elements"], "condition": condition,
                }))
            planned.append((adapter_file, weight, layers, max_length, jobs))
            print(f"{condition}: {len(jobs)} to generate, {len(prompts) * len(seeds) - len(jobs)} already done",
                  flush=True)
    if args.dry_run or not any(jobs for *_, jobs in planned):
        return

    try:
        from diffusers import Flux2KleinPipeline
    except ImportError:
        import diffusers
        raise SystemExit(
            f"diffusers {diffusers.__version__} has no Flux2KleinPipeline (the project .venv pins 0.35.1). "
            "Run this script with the FLUX.2 environment: .venv-flux2/bin/python experiments/flux2/generate.py ..."
        ) from None
    from PIL import Image

    # 1. Encode every prompt (and the empty negative) once per text setting, then free the encoder.
    settings = {(layers, max_length) for _, _, layers, max_length, jobs in planned if jobs}
    texts = sorted({meta["full_prompt"] for *_, jobs in planned for _, meta in jobs} | {""})
    print(f"Encoding {len(texts)} prompts for {len(settings)} text setting(s)", flush=True)
    encoder = Flux2KleinPipeline.from_pretrained(args.model, revision=resolved_revision, transformer=None, vae=None,
                                                 torch_dtype=dtype).to(device)
    embeds = {}
    with torch.no_grad():
        for layers, max_length in settings:
            for text in texts:
                prompt_embeds, _ = encoder.encode_prompt(text, device=device, max_sequence_length=max_length,
                                                         text_encoder_out_layers=layers)
                embeds[layers, max_length, text] = prompt_embeds.cpu()
    del encoder
    gc.collect()
    if device != "cpu":
        getattr(torch, device).empty_cache()

    # 2. Denoise with the transformer and VAE only.
    pipe = Flux2KleinPipeline.from_pretrained(args.model, revision=resolved_revision, text_encoder=None,
                                              tokenizer=None, torch_dtype=dtype).to(device)
    pipe.set_progress_bar_config(disable=True)
    accelerator = getattr(torch, device) if device != "cpu" else None
    loaded = None
    for adapter_file, weight, layers, max_length, jobs in planned:
        if not jobs:
            continue
        if adapter_file != loaded:
            if loaded is not None:
                pipe.unload_lora_weights()
            if adapter_file is not None:
                pipe.load_lora_weights(str(adapter_file.parent), weight_name=adapter_file.name, adapter_name="emoji")
            loaded = adapter_file
        if adapter_file is not None:
            pipe.set_adapters("emoji", adapter_weights=1.0 if weight is None else weight)
        negative = embeds[layers, max_length, ""].to(device)
        for png, metadata in jobs:
            png.parent.mkdir(parents=True, exist_ok=True)
            generator = torch.Generator(device="cpu").manual_seed(metadata["seed"])
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            if accelerator:
                accelerator.synchronize()
            started = time.perf_counter()
            with torch.no_grad():
                image = pipe(prompt=None, prompt_embeds=embeds[layers, max_length, metadata["full_prompt"]].to(device),
                             negative_prompt_embeds=negative, height=args.resolution, width=args.resolution,
                             num_inference_steps=args.steps, guidance_scale=args.guidance,
                             generator=generator).images[0]
            if accelerator:
                accelerator.synchronize()
            metadata["elapsed_seconds"] = time.perf_counter() - started
            metadata["peak_memory_gib"] = (
                torch.cuda.max_memory_allocated() / 2**30 if device == "cuda"
                else torch.mps.driver_allocated_memory() / 2**30 if device == "mps" else None)
            if image.size != (metadata["export_resolution"],) * 2:
                image = image.resize((metadata["export_resolution"],) * 2, Image.Resampling.LANCZOS)
            image.save(png)
            png.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"Saved {png} ({metadata['elapsed_seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
