"""Finish the frozen benchmark with two new matched-noise seeds for both conditions."""
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import sys
import time

from run_comparison import (
    ADAPTER, BASELINE, OUT as SEED42, RUN, SANA, SCALE,
    blind_review, completed, contact_sheets, read_inputs, sha256, write_json,
)

OUT = RUN / "benchmark_three_seed_step1000_scale035"
CONDITIONS = ("pretrained", "adapted")


def read_record(path):
    return json.loads(path.with_suffix(".json").read_text())


def scheduler_settings(record):
    return {k: v for k, v in record.items() if k != "_use_default_values"}


def main():
    config, benchmark = read_inputs()
    prompts = benchmark["prompts"]
    seeds = config["seeds"]
    reference_pairs = []
    adapter_hash = sha256(ADAPTER)
    setting_keys = (
        "benchmark", "benchmark_version", "model_id", "model_revision", "variant",
        "steps", "guidance_scale", "width", "height", "dtype", "text_encoder_dtype",
        "vae_dtype", "generator_device", "negative_prompt", "device",
    )
    first = BASELINE / prompts[0]["id"] / "seed_42.png"
    reference = read_record(first)
    common = {key: reference[key] for key in setting_keys}
    archived = {}
    for prompt in prompts:
        prompt_id = prompt["id"]
        original = BASELINE / prompt_id / "seed_42.png"
        adapted = SEED42 / "adapted" / prompt_id / "seed_42.png"
        expected = {**common, "seed": 42, "prompt": prompt["prompt"], "prompt_id": prompt_id,
                    "category": prompt["category"]}
        if not completed(original, original.with_suffix(".json"), {
            **expected, "condition": "pretrained_baseline",
        }) or not completed(adapted, adapted.with_suffix(".json"), {
            **expected, "condition": "lora_step1000_scale035", "adapter_sha256": adapter_hash,
            "adapter_scale": SCALE, "checkpoint_step": 1000, "baseline_sha256": sha256(original),
        }):
            raise RuntimeError(f"Invalid seed-42 pair: {prompt_id}")
        archived[original] = sha256(original)
        archived[adapted] = sha256(adapted)
        reference_pairs.append((prompt, original, adapted, expected))

    sys.path.insert(0, str(SANA / "feasibility/vendor"))
    import torch
    from diffusers import SanaPipeline

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is required")
    packages = {name: version(name) for name in reference["packages"]}
    if packages != reference["packages"]:
        raise RuntimeError("Installed packages differ from the archived baseline")
    started = time.perf_counter()
    pipe = SanaPipeline.from_pretrained(
        common["model_id"], revision=common["model_revision"], variant=common["variant"],
        dtype=torch.float16, local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.to(dtype=torch.float32)
    pipe.vae.to(dtype=torch.float32)
    pipe.to("mps")
    scheduler_config = json.loads(json.dumps(dict(pipe.scheduler.config)))
    if scheduler_settings(scheduler_config) != scheduler_settings(reference["scheduler_config"]):
        raise RuntimeError("Scheduler settings differ from the archived baseline")

    shape = (1, pipe.transformer.config.in_channels, common["height"] // pipe.vae_scale_factor,
             common["width"] // pipe.vae_scale_factor)
    noise = {
        seed: torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed),
                          dtype=torch.float32)
        for seed in seeds if seed != 42
    }
    noise_hash = {seed: sha256_bytes(tensor.numpy().tobytes()) for seed, tensor in noise.items()}
    new_count = 0
    for condition in CONDITIONS:
        is_adapted = condition == "adapted"
        if is_adapted:
            pipe.load_lora_weights(ADAPTER.parent, weight_name=ADAPTER.name,
                                   adapter_name="openmoji", local_files_only=True)
            pipe.set_adapters("openmoji", adapter_weights=SCALE)
        for seed, tensor in noise.items():
            for prompt in prompts:
                prompt_id = prompt["id"]
                path = OUT / condition / prompt_id / f"seed_{seed}.png"
                meta = path.with_suffix(".json")
                expected = {
                    **common, "seed": seed, "prompt": prompt["prompt"], "prompt_id": prompt_id,
                    "category": prompt["category"], "condition": condition,
                    "checkpoint_step": 1000 if is_adapted else 0,
                    "adapter_sha256": adapter_hash if is_adapted else None,
                    "adapter_scale": SCALE if is_adapted else 0.0,
                    "initial_noise_sha256": noise_hash[seed],
                    "scheduler": type(pipe.scheduler).__name__,
                }
                if completed(path, meta, expected):
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.mps.synchronize()
                begin = time.perf_counter()
                with torch.inference_mode():
                    img = pipe(
                        prompt=prompt["prompt"], height=common["height"], width=common["width"],
                        num_inference_steps=common["steps"], guidance_scale=common["guidance_scale"],
                        latents=tensor.clone(), generator=torch.Generator(device="cpu").manual_seed(seed),
                    ).images[0].convert("RGB")
                torch.mps.synchronize()
                duration = time.perf_counter() - begin
                temporary = path.with_suffix(".png.tmp")
                img.save(temporary, format="PNG")
                temporary.replace(path)
                write_json(meta, {
                    **expected, "scheduler_config": scheduler_config, "status": "completed",
                    "packages": {**packages, "peft": version("peft")} if is_adapted else packages,
                    "runtime_seconds": duration, "cold_generation": new_count == 0,
                    "image_sha256": sha256(path),
                })
                if not completed(path, meta, expected):
                    raise RuntimeError(f"Invalid generated output: {path}")
                new_count += 1
                print(f"{condition} seed {seed} {prompt_id}: {duration:.2f}s", flush=True)

    if any(sha256(path) != digest for path, digest in archived.items()):
        raise RuntimeError("Archived seed-42 output changed")
    all_pairs = list(reference_pairs)
    for seed in noise:
        for prompt in prompts:
            relative = Path(prompt["id"]) / f"seed_{seed}.png"
            original, adapted = (OUT / condition / relative for condition in CONDITIONS)
            records = [read_record(path) for path in (original, adapted)]
            if any(record["initial_noise_sha256"] != noise_hash[seed] for record in records):
                raise RuntimeError(f"Noise mismatch: {relative}")
            all_pairs.append((prompt, original, adapted, {"seed": seed}))
    for seed in seeds:
        pairs = [pair for pair in all_pairs if pair[3]["seed"] == seed]
        contact_sheets(pairs, OUT / "comparison" / f"seed_{seed}", seed)
    blind_review(all_pairs, OUT)
    write_json(OUT / "summary.json", {
        "n_pairs": len(all_pairs), "seeds": seeds, "new_this_invocation": new_count,
        "archived_seed42_images": len(archived),
        "pairs_per_category": dict(Counter(prompt["category"] for prompt, *_ in all_pairs)),
        "new_seed_noise_sha256": noise_hash, "adapter_sha256": adapter_hash,
        "adapter_scale": SCALE, "stage_wall_seconds": time.perf_counter() - started,
        "mean_new_seed_inference_seconds": {
            condition: statistics.mean(read_record(pair[i])["runtime_seconds"]
                                       for pair in all_pairs if pair[3]["seed"] != 42)
            for i, condition in enumerate(CONDITIONS, 1)
        },
    })
    print(f"Verified {len(all_pairs)} matched prompt/seed pairs", flush=True)


def sha256_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()


if __name__ == "__main__":
    main()
