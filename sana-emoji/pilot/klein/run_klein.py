"""Run a fixed 20-image FLUX.2 Klein Base 4B benchmark in MLX."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import time

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = HERE.parent / "runs/klein_base_4b_comparison"
MODEL = "mflux-community/flux-2-klein-base-4b-mflux-q8"
SEEDS = (42, 123)
STEPS = 28
GUIDANCE = 4.0


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    # Imports follow argument handling so the plan can also be inspected without MLX.
    import mlx.core as mx
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.variants import Flux2Klein

    prompts_path = ROOT / "shared/prompts.json"
    prompts = [p for p in json.loads(prompts_path.read_text())["prompts"] if p["category"] == "relationships"]
    snapshot = args.snapshot.resolve(strict=True)
    output = RUN / ("adapted" if args.adapter else "pretrained")
    base = {
        "model": MODEL, "model_revision": snapshot.name, "quantization_bits": 8,
        "steps": STEPS, "guidance_scale": GUIDANCE, "resolution": [512, 512],
        "mflux_version": version("mflux"), "mlx_version": version("mlx"),
        "adapter_sha256": digest(args.adapter) if args.adapter else None,
        "benchmark_sha256": digest(prompts_path),
        "scheduler": "flow_match_euler_discrete",
    }
    pending, all_metadata = [], []
    for seed in args.seeds:
        for prompt in prompts:
            path = output / prompt["id"] / f"seed_{seed}.png"
            meta = path.with_suffix(".json")
            expected = {**base, "prompt_id": prompt["id"], "seed": seed, "prompt": prompt["prompt"]}
            all_metadata.append(meta)
            if path.exists() and meta.exists():
                recorded = json.loads(meta.read_text())
                if any(recorded.get(key) != value for key, value in expected.items()) or recorded.get("image_sha256") != digest(path):
                    raise RuntimeError(f"Saved output differs: {path}")
            else:
                pending.append((path, expected))
    print(f"{len(pending)} pending Klein images", flush=True)
    if pending:
        adapter = ({"lora_paths": [str(args.adapter.resolve())], "lora_scales": [1.0],
                    "bake_lora": False} if args.adapter else {})
        model = Flux2Klein(model_config=ModelConfig.from_name("flux2-klein-base-4b"),
                           model_path=str(snapshot), **adapter)
        cap = 2 * 1024**3
        mx.set_cache_limit(cap)
        for path, expected in pending:
            t0 = time.perf_counter()
            generated = model.generate_image(
                seed=expected["seed"], prompt=expected["prompt"],
                width=512, height=512, num_inference_steps=STEPS,
                guidance=GUIDANCE, scheduler="flow_match_euler_discrete",
            )
            elapsed = time.perf_counter() - t0
            path.parent.mkdir(parents=True, exist_ok=True)
            generated.save(path, overwrite=True)
            with Image.open(path) as img:
                if img.size != (512, 512):
                    raise RuntimeError(f"Invalid size: {path}")
                img.verify()
            record = {**expected, "image_sha256": digest(path), "runtime_seconds": elapsed,
                      "mlx_sampled_peak_bytes": mx.get_peak_memory()}
            meta = path.with_suffix(".json")
            temporary = meta.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            temporary.replace(meta)
            print(f"{expected['prompt_id']}, seed {expected['seed']}: {elapsed:.2f}s; "
                  f"MLX peak {record['mlx_sampled_peak_bytes']/2**30:.2f} GiB", flush=True)
    rows = [json.loads(path.read_text()) for path in all_metadata]
    (output / "summary.json").write_text(json.dumps({
        **base, "images": len(rows), "new_images": len(pending),
        "mean_seconds": statistics.mean(r["runtime_seconds"] for r in rows),
        "peak_mlx_bytes": max(r["mlx_sampled_peak_bytes"] for r in rows),
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
