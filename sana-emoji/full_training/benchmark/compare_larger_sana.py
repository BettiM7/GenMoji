"""Compare pretrained Sana checkpoints on the frozen relationship prompts."""
import argparse
import json
import shutil
import statistics
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw

from run_comparison import CATEGORIES, BASELINE, OUT as SEED42, RUN, SANA, completed, read_inputs, sha256, write_json
from run_three_seed import OUT as THREE_SEED

MODEL = "Efficient-Large-Model/Sana_1600M_512px_diffusers"
REVISION = "3cd2e03a6210b8acc4390e8ffcd76e6e3b899e57"
OUT = RUN / "sana_1600m_relationship_comparison"
SEEDS = (42, 123)
FULL_OUT = RUN / "sana_1600m_adapted_full_benchmark"


def reference(prompt, seed, adapted=False):
    if seed == 42:
        folder = SEED42 / "adapted" if adapted else BASELINE
    else:
        folder = THREE_SEED / ("adapted" if adapted else "pretrained")
    path = folder / prompt["id"] / f"seed_{seed}.png"
    record = json.loads(path.with_suffix(".json").read_text())
    expected = {
        "prompt": prompt["prompt"], "seed": seed, "height": 512, "width": 512,
        "steps": 20, "guidance_scale": 4.5, "dtype": "float16",
        "image_sha256": sha256(path),
    }
    if any(record.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"Invalid saved comparison output: {path}")
    return path


def render(prompts, seed, output, adapted=False):
    width, height = 210, 242
    labels = ("0.6B pretrained", "1.6B pretrained", "0.6B LoRA 0.35")
    if adapted:
        labels = (*labels, "1.6B LoRA 1.00")
    sheet = Image.new("RGB", (width * len(labels), 24 + len(prompts) * height), "white")
    draw = ImageDraw.Draw(sheet)
    for col, label in enumerate(labels):
        draw.text((col * width + 5, 4), f"{label} / {seed}", fill="black")
    for row, prompt in enumerate(prompts):
        y = 24 + row * height
        images = (reference(prompt, seed), OUT / prompt["id"] / f"seed_{seed}.png",
                  reference(prompt, seed, adapted=True))
        if adapted:
            images = (*images, output / prompt["id"] / f"seed_{seed}.png")
        for col, path in enumerate(images):
            with Image.open(path) as image:
                sheet.paste(image.resize((width, width), Image.Resampling.LANCZOS), (col * width, y))
        draw.text((5, y + width + 3), f"{prompt['id']}  {prompt['content']}", fill="black")
    sheet.save(output / f"seed_{seed}_comparison.png")


def render_full(prompts, seeds, output):
    size, row = 192, 220
    for category in CATEGORIES:
        items = [p for p in prompts if p["category"] == category]
        sheet = Image.new("RGB", (size * len(seeds) * 2, 23 + row * len(items)), "white")
        draw = ImageDraw.Draw(sheet)
        for column, seed in enumerate(seeds):
            x = 2 * column * size
            draw.text((x + 5, 5), f"{seed} / 0.6B LoRA 0.35", fill="black")
            draw.text((x + size + 5, 5), f"{seed} / 1.6B LoRA 1.00", fill="black")
            for i, prompt in enumerate(items):
                y = 23 + i * row
                paths = (reference(prompt, seed, adapted=True),
                         output / prompt["id"] / f"seed_{seed}.png")
                for j, path in enumerate(paths):
                    with Image.open(path) as image:
                        sheet.paste(image.resize((size, size), Image.Resampling.LANCZOS),
                                    (x + j * size, y))
                if column == 0:
                    draw.text((5, y + size + 4), f"{prompt['id']} | {prompt['content']}", fill="black")
        sheet.save(output / f"{category}_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--adapter", type=Path, help="Local Sana 1.6B pilot adapter to evaluate at full strength")
    parser.add_argument("--full", action="store_true", help="Compare both adapted checkpoints on the full team benchmark")
    args = parser.parse_args()
    if args.full and (not args.adapter or args.smoke_only):
        parser.error("--full requires --adapter and excludes --smoke-only")
    output = FULL_OUT if args.full else OUT / "lora_step200" if args.adapter else OUT
    config, benchmark = read_inputs()
    prompts = benchmark["prompts"]
    seeds = config["seeds"] if args.full else SEEDS
    if not args.full:
        prompts = [p for p in prompts if p["category"] == "relationships"]
    jobs = [(prompt, seed) for seed in seeds for prompt in prompts]
    for prompt, seed in jobs:
        reference(prompt, seed)
        reference(prompt, seed, adapted=True)
    if args.smoke_only:
        jobs = jobs[:1]
    sys.path.insert(0, str(SANA / "feasibility/vendor"))
    sys.path.insert(0, str(SANA / "pilot"))
    from train_pilot import MemoryMonitor
    import torch
    from diffusers import SanaPipeline

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required")
    base = {
        "model_id": MODEL, "model_revision": REVISION, "width": 512, "height": 512,
        "steps": 20, "guidance_scale": 4.5, "dtype": "float16", "vae_dtype": "float32",
        "text_encoder_dtype": "float32", "device": "mps", "generator_device": "cpu",
    }
    if args.adapter:
        base.update(adapter_sha256=sha256(args.adapter), adapter_scale=1.0)
    pending, expected_jobs = [], []
    for prompt, seed in jobs:
        path = output / prompt["id"] / f"seed_{seed}.png"
        expected = {**base, "seed": seed, "prompt": prompt["prompt"], "prompt_id": prompt["id"]}
        expected_jobs.append((path, expected))
        if completed(path, path.with_suffix(".json"), expected):
            continue
        archived = OUT / "lora_step200" / path.parent.name / path.name
        if args.full and completed(archived, archived.with_suffix(".json"), expected):
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(archived, path)
            shutil.copyfile(archived.with_suffix(".json"), path.with_suffix(".json"))
        else:
            pending.append((path, expected))
    print(f"{len(pending)} new images; {len(jobs) - len(pending)} saved images reused", flush=True)
    with MemoryMonitor(torch) as monitor:
        if pending:
            t_start = time.perf_counter()
            pipe = SanaPipeline.from_pretrained(
                MODEL, revision=REVISION, variant="fp16", dtype=torch.float16, local_files_only=True,
            )
            pipe.set_progress_bar_config(disable=True)
            pipe.text_encoder.to(dtype=torch.float32)
            pipe.vae.to(dtype=torch.float32)
            pipe.to("mps")
            if args.adapter:
                pipe.load_lora_weights(args.adapter.parent, weight_name=args.adapter.name,
                                       adapter_name="openmoji", local_files_only=True)
                pipe.set_adapters("openmoji", adapter_weights=1.0)
            torch.mps.synchronize()
            load_seconds = time.perf_counter() - t_start
            for index, (path, expected) in enumerate(pending):
                t_start = time.perf_counter()
                with torch.inference_mode():
                    image = pipe(
                        prompt=expected["prompt"], height=512, width=512, num_inference_steps=20,
                        guidance_scale=4.5, generator=torch.Generator(device="cpu").manual_seed(expected["seed"]),
                    ).images[0].convert("RGB")
                torch.mps.synchronize()
                duration = time.perf_counter() - t_start
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
                write_json(path.with_suffix(".json"), {
                    **expected, "status": "completed", "image_sha256": sha256(path),
                    "runtime_seconds": duration, "cold_generation": index == 0,
                    "load_seconds": load_seconds, "peak_driver_bytes": monitor.peak_driver,
                    "scheduler": type(pipe.scheduler).__name__, "scheduler_config": dict(pipe.scheduler.config),
                })
                if not completed(path, path.with_suffix(".json"), expected):
                    raise RuntimeError(f"Invalid generated image: {path}")
                print(f"{path.parent.name}, seed {expected['seed']}: {duration:.2f}s, "
                      f"sampled driver peak {monitor.peak_driver / 2**30:.2f} GiB", flush=True)
    if args.full:
        records = []
        for path, expected in expected_jobs:
            if not completed(path, path.with_suffix(".json"), expected):
                raise RuntimeError(f"Invalid comparison output: {path}")
            records.append(json.loads(path.with_suffix(".json").read_text()))
        render_full(prompts, seeds, output)
        write_json(output / "summary.json", {
            "prompt_seed_pairs": len(records), "seeds": seeds,
            "new_images_this_invocation": len(pending),
            "mean_seconds": statistics.mean(r["runtime_seconds"] for r in records),
            "peak_driver_bytes": max(r["peak_driver_bytes"] for r in records),
            "adapter_sha256": base["adapter_sha256"],
            "benchmark_sha256": sha256(SANA.parent / config["prompts_file"]),
        })
    elif not args.smoke_only:
        for seed in seeds:
            render(prompts, seed, output, adapted=bool(args.adapter))


if __name__ == "__main__":
    main()
