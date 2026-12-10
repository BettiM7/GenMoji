"""Compare the archived seed-42 Sana baseline with step 1000 at LoRA scale 0.35."""
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import shutil
import statistics
import sys
import textwrap
import time

from PIL import Image, ImageDraw

FULL = Path(__file__).resolve().parents[1]
SANA = FULL.parent
sys.path.insert(0, str(SANA))
from run_sana_baseline import read_inputs, completed, write_json

BASELINE = SANA / "results/pretrained_baseline"
RUN = FULL / "runs/openmoji_full_rank4_epoch1_v1"
ADAPTER = RUN / "checkpoints/step_001000/adapter/pytorch_lora_weights.safetensors"
OUT = RUN / "benchmark_seed42_step1000_scale035"
SEED = 42
SCALE = 0.35
CATEGORIES = ("simple", "attributes", "relationships")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contact_sheets(jobs, output, seed=SEED):
    output.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        group = [job for job in jobs if job[0]["category"] == category]
        size, row = 220, 282
        sheet = Image.new("RGB", (4 * size, 24 + 5 * row), "white")
        draw = ImageDraw.Draw(sheet)
        for col in range(4):
            draw.text((col * size + 5, 5), ("Pretrained", "Step 1000 / 0.35")[col % 2], fill="black")
        for i, (prompt, original, adapted, _) in enumerate(group):
            x, y = (i % 2) * 2 * size, 24 + (i // 2) * row
            for j, path in enumerate((original, adapted)):
                with Image.open(path) as img:
                    sheet.paste(img.resize((size, size), Image.Resampling.LANCZOS), (x + j * size, y))
            draw.multiline_text(
                (x + 5, y + size + 3),
                f"{prompt['id']} / seed {seed}" + "\n" + "\n".join(textwrap.wrap(prompt["content"], 64)), fill="black",
            )
        sheet.save(output / f"{category}_comparison.png")



def blind_review(jobs, output):
    # Randomized order and opaque filenames allow a reviewer to score originals blind.
    items = [(prompt, path, label, settings["seed"]) for prompt, base, adapted, settings in jobs
             for path, label in ((base, "pretrained"), (adapted, "lora_0.35"))]
    random.Random(314).shuffle(items)
    review = output / "blind_review"
    review.mkdir(exist_ok=True)
    key, worksheet = {}, []
    for i, (prompt, path, condition, seed) in enumerate(items, 1):
        identifier = f"R{i:0{len(str(len(items)))}d}"
        filename = f"{identifier}.png"
        shutil.copyfile(path, review / filename)
        worksheet.append({
            "image": filename, "prompt": prompt["prompt"], "category": prompt["category"],
            "emoji_style_1_to_5": None, "expected_elements": [
                {**element, "score": None} for element in prompt["expected_elements"]
            ],
            "artifacts": None, "notes": "",
        })
        key[identifier] = {"prompt_id": prompt["id"], "condition": condition, "seed": seed}
    worksheet_path = review / "worksheet.json"
    if not worksheet_path.exists():
        write_json(worksheet_path, {
            "style": "1 = not emoji-like, 3 = partly emoji-like, 5 = clean recognizable emoji with simple shapes and consistent outlines",
            "elements": "1 = present/correct, 0 = absent/incorrect, NA = uncertain. Require the stated action for relationship items.",
            "reviewer": "", "images": worksheet,
        })
    write_json(output / "review_key.json", key)


def main():
    config, benchmark = read_inputs()
    sana = config["sana_candidate"]
    base = {
        "benchmark": config["benchmark"], "benchmark_version": benchmark["version"],
        "model_id": sana["model_id"], "model_revision": sana["model_revision"],
        "variant": sana["variant"], "steps": sana["inference_steps"],
        "guidance_scale": sana["guidance_scale"], "width": config["image"]["width"],
        "height": config["image"]["height"], "seed": SEED, "dtype": "float16",
        "text_encoder_dtype": "float32", "vae_dtype": "float32",
        "generator_device": "cpu", "negative_prompt": "", "device": "mps",
    }
    adapter_sha = sha256(ADAPTER)
    jobs = []
    for prompt in benchmark["prompts"]:
        original = BASELINE / prompt["id"] / "seed_42.png"
        path = OUT / "adapted" / prompt["id"] / "seed_42.png"
        expected = {**base, "prompt_id": prompt["id"], "prompt": prompt["prompt"],
                    "category": prompt["category"]}
        if not completed(original, original.with_suffix(".json"), {**expected, "condition": "pretrained_baseline"}):
            raise RuntimeError(f"Missing or corrupt baseline: {original}")
        jobs.append((prompt, original, path, {
            **expected, "condition": "lora_step1000_scale035", "adapter_sha256": adapter_sha,
            "checkpoint_step": 1000, "adapter_scale": SCALE, "baseline_sha256": sha256(original),
        }))
    pending = [job for job in jobs if not completed(job[2], job[2].with_suffix(".json"), job[3])]
    if pending:
        sys.path.insert(0, str(SANA / "feasibility/vendor"))
        import torch
        from diffusers import SanaPipeline

        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable")
        names = ("torch", "diffusers", "transformers", "accelerate", "huggingface_hub", "Pillow", "PyYAML")
        packages = {name: version(name) for name in names}
        start = time.perf_counter()
        pipe = SanaPipeline.from_pretrained(
            base["model_id"], revision=base["model_revision"], variant=base["variant"],
            dtype=torch.float16, local_files_only=True,
        )
        pipe.set_progress_bar_config(disable=True)
        pipe.text_encoder.to(dtype=torch.float32)
        pipe.vae.to(dtype=torch.float32)
        pipe = pipe.to("mps")
        pipe.load_lora_weights(ADAPTER.parent, weight_name=ADAPTER.name, adapter_name="openmoji")
        pipe.set_adapters("openmoji", adapter_weights=SCALE)
        torch.mps.synchronize()
        load_seconds = time.perf_counter() - start
        scheduler = json.loads(json.dumps(dict(pipe.scheduler.config)))
        for _, original, _, _ in jobs:
            old = json.loads(original.with_suffix(".json").read_text())
            old_config = old["scheduler_config"].copy()
            current_config = scheduler.copy()
            old_config.pop("_use_default_values", None)
            current_config.pop("_use_default_values", None)
            if old["packages"] != packages or old["scheduler"] != type(pipe.scheduler).__name__ or old_config != current_config:
                raise RuntimeError(f"Baseline software or scheduler settings differ: {original}")
        for i, (prompt, _, path, expected) in enumerate(pending):
            path.parent.mkdir(parents=True, exist_ok=True)
            generator = torch.Generator(device="cpu").manual_seed(SEED)
            torch.mps.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                image = pipe(
                    prompt=prompt["prompt"], height=base["height"], width=base["width"],
                    num_inference_steps=base["steps"], guidance_scale=base["guidance_scale"],
                    generator=generator,
                ).images[0].convert("RGB")
            torch.mps.synchronize()
            elapsed = time.perf_counter() - start
            temporary = path.with_suffix(".png.tmp")
            image.save(temporary, format="PNG")
            temporary.replace(path)
            write_json(path.with_suffix(".json"), {
                **expected, "status": "completed", "runtime_seconds": elapsed,
                "cold_generation": i == 0, "model_load_seconds": load_seconds,
                "packages": {**packages, "peft": version("peft")},
                "scheduler": type(pipe.scheduler).__name__, "scheduler_config": scheduler,
                "image_sha256": sha256(path), "peak_memory_bytes": None,
            })
            print(f"{prompt['id']}: {elapsed:.2f}s", flush=True)

    for _, original, adapted, expected in jobs:
        if not completed(adapted, adapted.with_suffix(".json"), expected) or sha256(original) != expected["baseline_sha256"]:
            raise RuntimeError(f"Pair verification failed: {adapted}")
    contact_sheets(jobs, OUT)
    blind_review(jobs, OUT)
    write_json(OUT / "summary.json", {
        "prompt_pairs": len(jobs), "seeds": [SEED], "category_counts": {
            c: sum(prompt["category"] == c for prompt, *_ in jobs) for c in CATEGORIES
        },
        "mean_seconds": {
            name: statistics.mean(json.loads(job[index].with_suffix(".json").read_text())["runtime_seconds"] for job in jobs)
            for name, index in (("pretrained", 1), ("adapted", 2))
        },
        "checkpoint_step": 1000, "adapter_scale": SCALE, "adapter_sha256": adapter_sha,
        "noise_matching": "Same fresh CPU generator and latent preparation in identical pipeline; historical latent tensors were not saved.",
    })
    print(f"Verified {len(jobs)} pairs. Output: {OUT}", flush=True)


if __name__ == "__main__":
    main()
