"""Evaluate the two caption-only Sana adapters and fixed reference conditions."""
import hashlib
import json
from pathlib import Path
import sys
import time

from PIL import Image, ImageDraw
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE.parent / "runs/composition_caption_evaluation_v1"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    sys.path.insert(0, str(ROOT / "sana-emoji/feasibility/vendor"))
    import torch
    from diffusers import SanaPipeline

    if not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS required")
    plan_path = HERE / "eval_plan.json"
    plan = json.loads(plan_path.read_text())
    config = yaml.safe_load((HERE / "original.yaml").read_text())
    pipe = SanaPipeline.from_pretrained(
        config["model_id"], revision=config["revision"], variant="fp16",
        dtype=torch.float16, local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.to(dtype=torch.float32)
    pipe.vae.to(dtype=torch.float32)
    pipe.to("mps")
    height, width = plan["height"], plan["width"]
    shape = (1, pipe.transformer.config.in_channels, height // pipe.vae_scale_factor,
             width // pipe.vae_scale_factor)
    noise = {seed: torch.randn(shape, generator=torch.Generator().manual_seed(seed))
             for seed in plan["seeds"]}
    for label, condition in plan["conditions"].items():
        checkpoint = condition.get("checkpoint")
        adapter_hash = None
        if checkpoint:
            adapter = ROOT / checkpoint / "adapter/pytorch_lora_weights.safetensors"
            adapter_hash = digest(adapter.read_bytes())
            pipe.load_lora_weights(adapter.parent, weight_name=adapter.name, adapter_name=label)
            pipe.set_adapters(label, adapter_weights=condition["scale"])
        for seed, tensor in noise.items():
            noise_hash = digest(tensor.numpy().tobytes())
            folder = OUT / label / f"seed_{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            for item in plan["prompts"]:
                prompt = item["text"] + plan["style_suffix"]
                image_path = folder / f"{item['id']}.png"
                metadata = image_path.with_suffix(".json")
                settings = {
                    "prompt": prompt, "seed": seed, "initial_noise_sha256": noise_hash,
                    "condition": label, "adapter_sha256": adapter_hash, "scale": condition["scale"],
                    "steps": plan["steps"], "guidance_scale": plan["guidance_scale"],
                    "resolution": [width, height], "revision": config["revision"],
                    "scheduler": type(pipe.scheduler).__name__, "plan_sha256": digest(plan_path.read_bytes()),
                }
                if image_path.exists() and metadata.exists():
                    previous = json.loads(metadata.read_text())
                    if any(previous.get(key) != value for key, value in settings.items()) or previous["image_sha256"] != digest(image_path.read_bytes()):
                        raise RuntimeError(f"Existing result differs: {image_path}")
                    continue
                start = time.perf_counter()
                with torch.inference_mode():
                    image = pipe(prompt=prompt, height=height, width=width,
                                 num_inference_steps=plan["steps"], guidance_scale=plan["guidance_scale"],
                                 latents=tensor.clone(),
                                 generator=torch.Generator().manual_seed(seed)).images[0].convert("RGB")
                torch.mps.synchronize()
                image.save(image_path)
                settings.update(image_sha256=digest(image_path.read_bytes()),
                                seconds=time.perf_counter() - start)
                metadata.write_text(json.dumps(settings, indent=2) + "\n")
            print(f"{label} seed {seed}: {len(plan['prompts'])} completed", flush=True)
        if checkpoint:
            pipe.unload_lora_weights()
    for seed in noise:
        size, row = 240, 274
        sheet = Image.new("RGB", (size * len(plan["conditions"]), 22 + row * len(plan["prompts"])), "white")
        draw = ImageDraw.Draw(sheet)
        for column, label in enumerate(plan["conditions"]):
            draw.text((column * size + 5, 4), f"{label} / seed {seed}", fill="black")
            for i, item in enumerate(plan["prompts"]):
                y = 22 + i * row
                with Image.open(OUT / label / f"seed_{seed}" / f"{item['id']}.png") as image:
                    sheet.paste(image.resize((size, size), Image.Resampling.LANCZOS), (column * size, y))
                if column == 0:
                    draw.text((5, y + size), item["id"], fill="black")
        sheet.save(OUT / f"seed_{seed}_comparison.png")


if __name__ == "__main__":
    main()
