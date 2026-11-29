"""Compare partial LoRA strength with the existing reference images."""
import gc
import hashlib
import json
from pathlib import Path
import sys
import textwrap

from PIL import Image, ImageDraw
import yaml


HERE = Path(__file__).resolve().parent
FULL = HERE.parent
RUN = FULL / "runs/openmoji_full_rank4_epoch1_v1"
REFERENCE = RUN / "development_comparison"
OUT = RUN / "adapter_strength_probe"
PROMPT_IDS = ("dev_02", "dev_05", "dev_06")
CHECKPOINTS = (1000, 4045)
SCALES = (0.35, 0.65)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


ACTIONS = {
    "dev_05": "A small fox holds out the string of a blue balloon. A smiling turtle reaches for the string with one front foot",
    "dev_06": "A friendly toaster with eyes looks down at an open map it is holding. A separate green bicycle stands beside the toaster",
}


def action_sheet(output, prompts, seeds, scales):
    width, row_height = 240, 262
    columns = [(scale, rewritten) for scale in scales for rewritten in (False, True)]
    canvas = Image.new("RGB", (4 * width, 24 + len(prompts) * len(seeds) * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (scale, rewritten) in enumerate(columns):
        x = col * width
        draw.text((x + 6, 5), f"{scale:.2f} / " + ("Explicit action" if rewritten else "Original"), fill="black")
        for index, (prompt, seed) in enumerate((p, seed) for p in prompts for seed in seeds):
            scale_folder = f"scale_{scale:.2f}"
            relative = Path(f"seed_{seed}") / scale_folder / f"{prompt['id']}.png"
            new_path = output / relative
            if seed == 42:
                original = OUT / f"step_001000_{scale_folder}" / relative.name
            else:
                original = RUN / "adapter_strength_confirmation" / relative
            new_meta = json.loads(new_path.with_suffix(".json").read_text())
            old_meta = json.loads(original.with_suffix(".json").read_text())
            keys = ("seed", "adapter_scale", "adapter_sha256", "initial_noise_sha256",
                    "revision", "resolution", "steps", "guidance_scale", "scheduler", "dtype")
            if digest(original) != old_meta["image_sha256"] or any(new_meta[k] != old_meta[k] for k in keys):
                raise RuntimeError(f"Reference settings mismatch: {original}")
            y = 24 + index * row_height
            with Image.open(new_path if rewritten else original) as image:
                canvas.paste(image.resize((width, width), Image.Resampling.LANCZOS), (x, y))
            if col == 0:
                draw.text((6, y + width), f"{prompt['id']} / seed {seed}", fill="black")
    canvas.save(output / "action_wording_contact_sheet.png")


def confirm(rewrite=False):
    """Check the two candidate strengths on fresh seeds and all development prompts."""
    sys.path.insert(0, str(FULL.parent / "feasibility/vendor"))
    import torch
    from diffusers import SanaPipeline

    if not torch.backends.mps.is_available():
        raise RuntimeError("This comparison requires MPS")
    torch.set_grad_enabled(False)
    config = yaml.safe_load((FULL / "full_config.yaml").read_text())
    plan = json.loads((REFERENCE / "development_prompts.json").read_text())
    prompts = plan["prompts"]
    output = RUN / "adapter_strength_confirmation"
    if rewrite:
        prompts = [
            {**p, "original_prompt": p["prompt"],
             "prompt": ACTIONS[p["id"]] + p["prompt"][len(p["content"]):]}
            for p in prompts if p["id"] in ACTIONS
        ]
        output = RUN / "action_wording_probe"
    output.mkdir()
    pipe = SanaPipeline.from_pretrained(
        config["model_id"], revision=config["revision"], variant="fp16",
        dtype=torch.float32, local_files_only=True,
    )
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.to("mps", dtype=torch.float32)
    embeddings = {}
    for prompt in prompts:
        tensors = pipe.encode_prompt(
            prompt["prompt"], do_classifier_free_guidance=True,
            device="mps", max_sequence_length=300,
        )
        embeddings[prompt["id"]] = tuple(t.cpu() for t in tensors)
    del tensors
    pipe.text_encoder.to("cpu")
    pipe.text_encoder = None
    gc.collect()
    torch.mps.empty_cache()
    pipe.transformer.to("mps")
    pipe.vae.to("mps")
    adapter = RUN / "checkpoints/step_001000/adapter/pytorch_lora_weights.safetensors"
    shape = (1, pipe.transformer.config.in_channels, 512 // pipe.vae_scale_factor, 512 // pipe.vae_scale_factor)
    seeds = (42, 123, 456) if rewrite else (123, 456)
    scales = SCALES if rewrite else (0.0, *SCALES)
    for scale in scales:
        if scale == SCALES[0]:
            pipe.load_lora_weights(adapter.parent, weight_name=adapter.name, adapter_name="confirm", local_files_only=True)
        if scale:
            pipe.set_adapters("confirm", adapter_weights=scale)
        for seed in seeds:
            noise = torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32)
            noise_hash = hashlib.sha256(noise.numpy().tobytes()).hexdigest()
            folder = output / f"seed_{seed}" / f"scale_{scale:.2f}"
            folder.mkdir(parents=True)
            for prompt in prompts:
                emb, mask, neg, negmask = (t.to("mps") for t in embeddings[prompt["id"]])
                with torch.inference_mode():
                    result = pipe(
                        negative_prompt=None, prompt_embeds=emb, prompt_attention_mask=mask,
                        negative_prompt_embeds=neg, negative_prompt_attention_mask=negmask,
                        height=512, width=512, num_inference_steps=plan["steps"],
                        guidance_scale=plan["guidance_scale"], latents=noise.clone().to("mps"),
                        generator=torch.Generator(device="cpu").manual_seed(seed),
                    )
                path = folder / f"{prompt['id']}.png"
                result.images[0].convert("RGB").save(path)
                record = {
                    **prompt, "seed": seed, "checkpoint_step": 1000 if scale else 0,
                    "adapter_scale": scale, "adapter_sha256": digest(adapter) if scale else None,
                    "initial_noise_sha256": noise_hash, "image_sha256": digest(path),
                    "model": config["model_id"], "revision": config["revision"],
                    "dtype": "float32", "resolution": plan["resolution"], "steps": plan["steps"],
                    "guidance_scale": plan["guidance_scale"], "scheduler": type(pipe.scheduler).__name__,
                }
                path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
            print(f"seed {seed}, scale {scale:.2f}: {len(prompts)} images", flush=True)
    if rewrite:
        action_sheet(output, prompts, seeds, scales)
        return
    for seed in seeds:
        canvas = Image.new("RGB", (3 * 240, 22 + len(prompts) * 275), "white")
        draw = ImageDraw.Draw(canvas)
        for column, scale in enumerate(scales):
            x = column * 240
            draw.text((x + 6, 5), f"Seed {seed} / " + (f"Step 1000 @ {scale:.2f}" if scale else "Pretrained"), fill="black")
            for row, prompt in enumerate(prompts):
                y = 22 + row * 275
                path = output / f"seed_{seed}" / f"scale_{scale:.2f}" / f"{prompt['id']}.png"
                with Image.open(path) as image:
                    canvas.paste(image.resize((240, 240), Image.Resampling.LANCZOS), (x, y))
                if column == 0:
                    draw.multiline_text((6, y + 240), "\n".join(textwrap.wrap(prompt["content"], 36)), fill="black")
        canvas.save(output / f"seed_{seed}_contact_sheet.png")


def main():
    sys.path.insert(0, str(FULL.parent / "feasibility/vendor"))
    import torch
    from diffusers import SanaPipeline

    if not torch.backends.mps.is_available():
        raise RuntimeError("This comparison requires MPS")
    torch.set_grad_enabled(False)
    config = yaml.safe_load((FULL / "full_config.yaml").read_text())
    plan = json.loads((REFERENCE / "development_prompts.json").read_text())
    prompts = [p for p in plan["prompts"] if p["id"] in PROMPT_IDS]
    noise = torch.load(REFERENCE / "initial_noise_seed42.pt", map_location="cpu", weights_only=True)
    noise_hash = hashlib.sha256(noise.numpy().tobytes()).hexdigest()

    cells = [("Pretrained", REFERENCE / "step_000000")]
    for step in CHECKPOINTS:
        cells.extend((f"{step} @ {scale:.2f}", OUT / f"step_{step:06d}_scale_{scale:.2f}") for scale in SCALES)
        cells.append((f"{step} @ 1.00", REFERENCE / f"step_{step:06d}"))
    for _, folder in cells:
        if folder.parent != REFERENCE:
            continue
        for prompt in prompts:
            image_path = folder / f"{prompt['id']}.png"
            record = json.loads(image_path.with_suffix(".json").read_text())
            expected = {
                "image_sha256": digest(image_path),
                "initial_noise_sha256": noise_hash,
                "prompt": prompt["prompt"],
                "resolution": plan["resolution"],
                "seed": plan["seed"],
                "guidance_scale": plan["guidance_scale"],
                "steps": plan["steps"],
                "revision": config["revision"],
            }
            if any(record[key] != value for key, value in expected.items()):
                raise RuntimeError(f"Reference metadata mismatch: {image_path}")

    OUT.mkdir(parents=True)
    pipe = SanaPipeline.from_pretrained(
        config["model_id"], revision=config["revision"], variant="fp16",
        torch_dtype=torch.float32, local_files_only=True,
    )
    pipe.text_encoder.to("mps", dtype=torch.float32)
    embeddings = {}
    for prompt in prompts:
        tensors = pipe.encode_prompt(
            prompt["prompt"], do_classifier_free_guidance=True,
            device="mps", max_sequence_length=300,
        )
        embeddings[prompt["id"]] = tuple(t.cpu() for t in tensors)
    del tensors
    pipe.text_encoder.to("cpu")
    pipe.text_encoder = None
    gc.collect()
    torch.mps.empty_cache()
    pipe.transformer.to("mps")
    pipe.vae.to("mps")
    for step in CHECKPOINTS:
        adapter = RUN / f"checkpoints/step_{step:06d}/adapter/pytorch_lora_weights.safetensors"
        pipe.load_lora_weights(
            adapter.parent, weight_name=adapter.name, adapter_name="probe", local_files_only=True,
        )
        for scale in SCALES:
            pipe.set_adapters("probe", adapter_weights=scale)
            folder = OUT / f"step_{step:06d}_scale_{scale:.2f}"
            folder.mkdir()
            for prompt in prompts:
                emb, mask, neg, negmask = (t.to("mps") for t in embeddings[prompt["id"]])
                with torch.inference_mode():
                    result = pipe(
                        negative_prompt=None, prompt_embeds=emb,
                        prompt_attention_mask=mask, negative_prompt_embeds=neg,
                        negative_prompt_attention_mask=negmask,
                        height=512, width=512, num_inference_steps=plan["steps"],
                        guidance_scale=plan["guidance_scale"], latents=noise.clone().to("mps"),
                        generator=torch.Generator(device="cpu").manual_seed(plan["seed"]),
                    )
                path = folder / f"{prompt['id']}.png"
                result.images[0].convert("RGB").save(path)
                metadata = {
                    **prompt, "checkpoint_step": step, "adapter_scale": scale,
                    "adapter_sha256": digest(adapter), "image_sha256": digest(path),
                    "seed": plan["seed"], "steps": plan["steps"],
                    "guidance_scale": plan["guidance_scale"], "resolution": plan["resolution"],
                    "initial_noise_sha256": noise_hash, "revision": config["revision"],
                    "model": config["model_id"], "dtype": "float32",
                    "scheduler": type(pipe.scheduler).__name__,
                }
                path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
                print(f"{step} @ {scale:.2f} {prompt['id']}", flush=True)
        pipe.unload_lora_weights()

    width = 196
    row_height = 229
    canvas = Image.new("RGB", (len(cells) * width, 24 + len(prompts) * row_height), "white")
    draw = ImageDraw.Draw(canvas)
    for col, (label, folder) in enumerate(cells):
        draw.text((col * width + 6, 5), label, fill="black")
        for row, prompt in enumerate(prompts):
            y = 24 + row * row_height
            with Image.open(folder / f"{prompt['id']}.png") as image:
                canvas.paste(image.resize((width, width), Image.Resampling.LANCZOS), (col * width, y))
            if col == 0:
                draw.multiline_text((6, y + width), "\n".join(textwrap.wrap(prompt["content"], 31)), fill="black")
    canvas.save(OUT / "adapter_strength_contact_sheet.png")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--rewrite", action="store_true", help="Compare explicit action prompts")
    modes.add_argument("--confirm", action="store_true", help="Run the two-seed follow-up")
    args = parser.parse_args()
    if args.rewrite or args.confirm:
        confirm(rewrite=args.rewrite)
    else:
        main()
