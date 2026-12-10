"""Check the multi-condition sampler against the standard Stable Diffusion pipeline.

With A = B = the full prompt, multi-condition guidance reduces to standard CFG.
The script generates one benchmark prompt three ways with the same seed:

1. StableDiffusionPipeline, as experiments/diffusion/generate.py calls it;
2. the custom sampler with the single condition [full prompt, weight 1];
3. the custom sampler with A = B = full prompt and weights (w, 1 - w), unmerged,
   so every step evaluates the UNet on three inputs.

Run 2 must match run 1 pixel for pixel. Run 3 uses the general formula and a
batch of three, so floating-point rounding may differ slightly. Optionally,
--reference-png compares with an image saved by generate.py.

The sampler records the safety checker's verdict without masking images, so
run 1 disables the pipeline's checker: both then return the unmasked image,
also for prompts the checker flags.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from genmoji.guidance import (
    adapter_file_from,
    load_adapter,
    load_pipeline,
    resolve_revision,
    sample,
    select_device,
)
from genmoji.models import PROFILES

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json"


def difference(first, second):
    a = np.asarray(first.convert("RGB"), dtype=np.int16)
    b = np.asarray(second.convert("RGB"), dtype=np.int16)
    delta = np.abs(a - b)
    return {"identical": bool(not delta.any()), "max_abs": int(delta.max()), "mean_abs": float(delta.mean()),
            "changed_fraction": float((delta.max(axis=2) > 0).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-id", default="relationships_01")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--weight", type=float, default=0.5, help="Weight of A in the unmerged run")
    parser.add_argument("--adapter", type=Path, help="Optional LoRA safetensors file or checkpoint folder")
    parser.add_argument("--model", default=PROFILES["sd15"]["model"])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--reference-png", type=Path, help="Image from generate.py with the same settings")
    parser.add_argument("--save-dir", type=Path, default=Path("outputs/guidance/check"))
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    args = parser.parse_args()

    prompts = {prompt["id"]: prompt for prompt in json.loads(PROMPTS.read_text())["prompts"]}
    if args.prompt_id not in prompts:
        parser.error(f"Unknown benchmark prompt ID: {args.prompt_id}")
    full_prompt = prompts[args.prompt_id]["prompt"]
    resolution = PROFILES["sd15"]["resolution"]
    device = select_device(args.device)
    pipe = load_pipeline(args.model, resolve_revision(args.model, args.revision), device)
    if args.adapter:
        load_adapter(pipe, adapter_file_from(args.adapter))

    settings = dict(guidance_scale=args.guidance, num_inference_steps=args.steps, seed=args.seed,
                    height=resolution, width=resolution)
    checker = pipe.safety_checker
    pipe.safety_checker = None  # compare unmasked images; the sampler never masks them
    reference = pipe(full_prompt, generator=torch.Generator(device="cpu").manual_seed(args.seed),
                     num_inference_steps=args.steps, guidance_scale=args.guidance,
                     height=resolution, width=resolution).images[0]
    pipe.safety_checker = checker
    single, single_info = sample(pipe, [(full_prompt, 1.0)], **settings)
    unmerged, unmerged_info = sample(pipe, [(full_prompt, args.weight), (full_prompt, 1 - args.weight)],
                                     merge=False, **settings)

    args.save_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.prompt_id}_seed-{args.seed}_s{args.guidance:g}" + ("_adapter" if args.adapter else "_base")
    for name, image in (("pipeline", reference), ("sampler-single", single), ("sampler-unmerged", unmerged)):
        image.save(args.save_dir / f"{stem}_{name}.png")

    results = {
        "sampler_single_vs_pipeline": difference(single, reference),
        "sampler_unmerged_vs_pipeline": difference(unmerged, reference),
        "nfe_per_step": {"pipeline": 2, "sampler_single": single_info["nfe_per_step"],
                         "sampler_unmerged": unmerged_info["nfe_per_step"]},
        "safety_checker_flagged": single_info["nsfw_content_detected"],
    }
    if args.reference_png:
        with Image.open(args.reference_png) as saved:
            saved = saved.copy()
        results["pipeline_vs_reference_png"] = difference(reference, saved)
        results["sampler_single_vs_reference_png"] = difference(single, saved)
    print(json.dumps(results, indent=2))
    passed = results["sampler_single_vs_pipeline"]["identical"]
    print("PASS: the sampler reproduces the pipeline exactly" if passed
          else "FAIL: the single-condition sampler differs from the pipeline")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
