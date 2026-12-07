"""Regenerate benchmark images that the SD 1.5 safety checker replaced with black images.

experiments/diffusion/generate.py keeps the safety checker of StableDiffusionPipeline.
When the checker flags an image, the pipeline returns a black image and the sidecar
records nsfw_content_detected = [true]. On Text-to-Emoji v1 the checker flags
harmless emoji, and a black image would be scored as a generation failure.

The checker runs after the image is decoded and changes nothing else. Generating
again with the same settings and seed, with the checker disabled, therefore
restores the image the model produced. Before overwriting the images of a variant
(base or adapted), the script regenerates a few unflagged images of that variant
and stops unless they match the saved PNGs pixel for pixel. Regenerated sidecars
keep the checker's verdict and gain a "regeneration" record. Rerunning skips
images that were already regenerated.
"""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

from genmoji.guidance import adapter_file_from, load_adapter, load_pipeline, select_device, synchronize


def pixels(path_or_image):
    if isinstance(path_or_image, Path):
        with Image.open(path_or_image) as image:
            return np.asarray(image.convert("RGB"))
    return np.asarray(path_or_image.convert("RGB"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan(roots):
    """Return (png, metadata) pairs written by generate.py under the result roots."""
    entries = []
    for root in roots:
        for sidecar in sorted(root.rglob("*.json")):
            png = sidecar.with_suffix(".png")
            if not png.is_file():
                continue
            metadata = json.loads(sidecar.read_text())
            if metadata.get("mode") in ("baseline", "adapted") and "nsfw_content_detected" in metadata:
                entries.append((png, metadata))
    return entries


def flagged(metadata):
    return any(metadata.get("nsfw_content_detected") or [])


def variant_of(metadata):
    return metadata.get("adapter_sha256"), metadata.get("adapter_weight", 0.0)


def generate(pipe, metadata):
    """Repeat the pipeline call of generate.py for one sidecar."""
    import torch

    generator = torch.Generator(device="cpu").manual_seed(metadata["seed"])
    image = pipe(metadata["full_prompt"], generator=generator, num_inference_steps=metadata["steps"],
                 guidance_scale=metadata["guidance_scale"], height=metadata["resolution"],
                 width=metadata["resolution"]).images[0]
    if metadata["export_resolution"] != metadata["resolution"]:
        size = (metadata["export_resolution"], metadata["export_resolution"])
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="Result directories written by generate.py")
    parser.add_argument("--adapter", type=Path, help="LoRA of the adapted images (safetensors file or checkpoint folder)")
    parser.add_argument("--verify", type=int, default=2, help="Unflagged images per variant to reproduce first")
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Count the images to regenerate without loading a model")
    args = parser.parse_args()

    missing = [str(root) for root in args.roots if not root.is_dir()]
    if missing:
        parser.error(f"Not a directory: {', '.join(missing)}")
    if args.verify < 1:
        parser.error("--verify must be at least 1")
    entries = scan(args.roots)
    targets = [(png, metadata) for png, metadata in entries if flagged(metadata) and "regeneration" not in metadata]
    print(f"{len(entries)} images, {sum(flagged(metadata) for _, metadata in entries)} flagged by the safety checker, "
          f"{sum('regeneration' in metadata for _, metadata in entries)} already regenerated, "
          f"{len(targets)} to regenerate", flush=True)
    if not targets:
        return
    # Base images first, then each adapter weight.
    variants = sorted({variant_of(metadata) for _, metadata in targets}, key=lambda v: (v[0] is not None, v))
    for variant in variants:
        count = sum(variant_of(metadata) == variant for _, metadata in targets)
        print(f"  {'adapted, weight ' + str(variant[1]) if variant[0] else 'base'}: {count}", flush=True)

    unsupported = sorted(str(png) for png, metadata in targets
                         if metadata.get("architecture") != "sd15" or metadata.get("scheduler") != "DDIM")
    if unsupported:
        parser.error(f"Only SD 1.5 images generated with DDIM are supported: {unsupported[0]}")
    models = {(metadata["model"], metadata["model_revision"]) for _, metadata in targets}
    if len(models) != 1:
        parser.error("All images to regenerate must share one base model and revision")
    model, revision = models.pop()
    adapter_file = None
    adapter_hashes = {variant[0] for variant in variants if variant[0]}
    if adapter_hashes:
        if not args.adapter:
            parser.error("--adapter is required to regenerate adapted images")
        try:
            adapter_file = adapter_file_from(args.adapter)
        except FileNotFoundError as error:
            parser.error(str(error))
        if adapter_hashes != {sha256(adapter_file)}:
            parser.error(f"--adapter does not match adapter_sha256 {', '.join(sorted(adapter_hashes))}")
    if args.dry_run:
        return

    device = select_device(args.device)
    dtype = "torch.float16" if device in ("cuda", "mps") else "torch.float32"
    settings = {(metadata["device"], metadata["dtype"]) for _, metadata in targets}
    if settings != {(device, dtype)}:
        parser.error(f"Images were generated with {sorted(settings)}; use the same device and dtype "
                     f"to reproduce them exactly (selected {device}, {dtype})")

    pipe = load_pipeline(model, revision, device)
    pipe.safety_checker = None  # generation only; the checker's verdicts stay in the sidecars
    adapter_weight = None
    for variant in variants:
        adapter_sha256, weight = variant
        label = f"adapted (weight {weight})" if adapter_sha256 else "base"
        if adapter_sha256 and adapter_weight is None:
            load_adapter(pipe, adapter_file)
            adapter_weight = 1.0
        if adapter_sha256 and weight != adapter_weight:
            pipe.set_adapters("emoji", adapter_weights=weight)
            adapter_weight = weight

        references = [(png, metadata) for png, metadata in entries
                      if variant_of(metadata) == variant and not flagged(metadata)
                      and (metadata["model"], metadata["model_revision"]) == (model, revision)
                      and (metadata["device"], metadata["dtype"]) == (device, dtype)]
        if not references:
            raise SystemExit(f"{label}: no unflagged image to check reproducibility; nothing regenerated")
        verified = []
        for png, metadata in references[::max(1, len(references) // args.verify)][:args.verify]:
            identical = np.array_equal(pixels(generate(pipe, metadata)), pixels(png))
            print(f"Verify {png}: {'identical' if identical else 'DIFFERENT'}", flush=True)
            if not identical:
                raise SystemExit(f"{label}: regeneration does not reproduce {png}; nothing overwritten for this variant")
            verified.append(str(png))

        for png, metadata in targets:
            if variant_of(metadata) != variant:
                continue
            saved = pixels(png)
            synchronize(device)
            started = time.perf_counter()
            image = generate(pipe, metadata)
            synchronize(device)
            elapsed = time.perf_counter() - started
            regenerated = pixels(image)
            if not regenerated.any():
                raise SystemExit(f"{png}: the regenerated image is black as well; left unchanged")
            if saved.any() and not np.array_equal(saved, regenerated):
                # Only black images, or images already restored by an interrupted run, are replaced.
                raise SystemExit(f"{png} is neither black nor the regenerated image; left unchanged")
            original_sha256 = None if saved.any() else sha256(png)
            image.save(png)
            metadata["regeneration"] = {
                "reason": "the safety checker replaced the image with a black image",
                "safety_checker": "disabled for this regeneration",
                "original_png_sha256": original_sha256,
                "png_sha256": sha256(png),
                "verified_against": verified,
                "elapsed_seconds": elapsed,
                "device": device,
                "dtype": dtype,
                "regenerated_at": datetime.now().isoformat(timespec="seconds"),
                "script": "experiments/guidance/regenerate_filtered.py",
            }
            # The sidecar is written last and marks the image as regenerated.
            png.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"Regenerated {png} ({elapsed:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
