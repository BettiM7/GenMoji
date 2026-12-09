"""Multi-condition guidance on Sana 0.6B (512 px), to compare with Stable Diffusion and FLUX.

Run it from the repository root in the project environment:

  python experiments/guidance/generate_sana.py --check   # guided loop = SanaPipeline
  python experiments/guidance/generate_sana.py           # 240 images
  python experiments/guidance/generate_sana.py --part 1/2   # one machine (--part 2/2 on the other)

--part K/N keeps every N-th prompt, starting from the K-th, so each prompt with
all its conditions and seeds is generated on one machine. --list prints the
selected prompts without loading the model.

Settings follow Person 2's Sana benchmark (sana-emoji/full_training/benchmark on
flow_matching and the shared experiment_config.yaml): Sana_600M_512px_diffusers
at a pinned revision, fp16 variant with the text encoder and VAE in fp32, MPS,
512 x 512, 20 steps, guidance 4.5, negative prompt "" and initial noise drawn
on the CPU from the seed. The model is the pretrained one, without adapter.

Standard CFG images come from SanaPipeline itself. The multi-condition sampler
repeats the pipeline's loop and changes only the guidance:

  v = v_u + s [w (v_A - v_u) + (1 - w) (v_B - v_u)]

with the batch [unconditional, A, B] in one transformer call per step, as for
Stable Diffusion. --check compares the loop with the pipeline, combining the
full prompt once (batch of two) and as A = B (batch of three).

Images go to outputs/guidance/sana/<condition>/<prompt_id>/seed_<n>.png with a
JSON sidecar. Existing images are skipped, so an interrupted run resumes.
"""

import argparse
import hashlib
import inspect
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from genmoji.guidance import file_sha256, load_conditions  # noqa: E402

MODEL = "Efficient-Large-Model/Sana_600M_512px_diffusers"
REVISION = "83d7a190bfd1fd070570a793d2dab5c7a3231b9d"
STEPS, GUIDANCE, SIZE, NEGATIVE, DEVICE = 20, 4.5, 512, "", "mps"
SEEDS = (42, 123, 456)
WEIGHTS = (0.3, 0.5, 0.7)
BENCHMARK = ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json"
CONDITIONS = ROOT / "experiments" / "guidance" / "conditions.json"
OUTPUT = ROOT / "outputs" / "guidance" / "sana"


def load_pipeline():
    from diffusers import SanaPipeline

    pipe = SanaPipeline.from_pretrained(MODEL, revision=REVISION, variant="fp16", torch_dtype=torch.float16)
    pipe.text_encoder.to(dtype=torch.float32)
    pipe.vae.to(dtype=torch.float32)
    pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def initial_latents(pipe, seed):
    shape = (1, pipe.transformer.config.in_channels, SIZE // pipe.vae_scale_factor, SIZE // pipe.vae_scale_factor)
    return torch.randn(shape, generator=torch.Generator(device="cpu").manual_seed(seed), dtype=torch.float32)


def standard(pipe, seed, prompt):
    """Standard CFG, called as in Person 2's benchmark."""
    return pipe(prompt=prompt, negative_prompt=NEGATIVE, height=SIZE, width=SIZE, num_inference_steps=STEPS,
                guidance_scale=GUIDANCE, latents=initial_latents(pipe, seed),
                generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]


@torch.no_grad()
def guided(pipe, seed, conditions):
    """SanaPipeline's loop with conditions [(text, weight)]; one condition reproduces the pipeline's CFG."""
    from diffusers.pipelines.sana.pipeline_sana import ASPECT_RATIO_512_BIN, retrieve_timesteps

    device = pipe._execution_device
    instruction = inspect.signature(pipe.__call__).parameters["complex_human_instruction"].default
    height, width = pipe.image_processor.classify_height_width_bin(SIZE, SIZE, ratios=ASPECT_RATIO_512_BIN)
    embeds, masks = [], []
    for text, _ in conditions:
        prompt_embeds, prompt_mask, negative_embeds, negative_mask = pipe.encode_prompt(
            text, True, negative_prompt=NEGATIVE, num_images_per_prompt=1, device=device, clean_caption=False,
            max_sequence_length=300, complex_human_instruction=instruction)
        embeds.append(prompt_embeds)
        masks.append(prompt_mask)
    prompt_embeds = torch.cat([negative_embeds, *embeds], dim=0)
    prompt_mask = torch.cat([negative_mask, *masks], dim=0)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, STEPS, device, None, None)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent_channels = pipe.transformer.config.in_channels
    latents = pipe.prepare_latents(1, latent_channels, height, width, torch.float32, device, generator,
                                   initial_latents(pipe, seed))
    extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, 0.0)
    dtype = pipe.transformer.dtype
    batch = 1 + len(conditions)
    for t in timesteps:
        latent_model_input = torch.cat([latents] * batch)
        timestep = t.expand(latent_model_input.shape[0]) * pipe.transformer.config.timestep_scale
        noise = pipe.transformer(latent_model_input.to(dtype=dtype), encoder_hidden_states=prompt_embeds.to(dtype=dtype),
                                 encoder_attention_mask=prompt_mask, timestep=timestep, return_dict=False,
                                 attention_kwargs=None)[0].float()
        chunks = noise.chunk(batch)
        if batch == 2:
            noise = chunks[0] + GUIDANCE * (chunks[1] - chunks[0])
        else:
            noise = chunks[0] + GUIDANCE * sum(w * (chunk - chunks[0]) for (_, w), chunk in zip(conditions, chunks[1:]))
        if pipe.transformer.config.out_channels // 2 == latent_channels:
            noise = noise.chunk(2, dim=1)[0]
        latents = pipe.scheduler.step(noise, t, latents, **extra_step_kwargs, return_dict=False)[0]
    latents = latents.to(pipe.vae.dtype)
    image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False)[0]
    image = pipe.image_processor.resize_and_crop_tensor(image, SIZE, SIZE)
    return pipe.image_processor.postprocess(image, output_type="pil")[0]


def check(pipe, prompts):
    prompt = prompts["relationships_03"]["prompt"]
    reference = np.asarray(standard(pipe, 42, prompt), dtype=np.int16)
    for label, conditions in (("merged, batch of 2", [(prompt, 1.0)]),
                              ("A = B = full prompt, batch of 3", [(prompt, 0.5), (prompt, 0.5)])):
        image = np.asarray(guided(pipe, 42, conditions), dtype=np.int16)
        difference = np.abs(image - reference)
        print(f"{label}: identical={not difference.any()}, max pixel difference {difference.max()}, "
              f"mean {difference.mean():.4f}", flush=True)


def selected_prompts(conditions, part):
    """All compositional prompts, or every N-th one starting from the K-th for --part K/N."""
    ids = sorted(conditions)
    if not part:
        return ids
    k, n = (int(value) for value in part.split("/"))
    if not 1 <= k <= n <= len(ids):
        raise SystemExit(f"--part {part} does not fit {len(ids)} prompts")
    return ids[k - 1::n]


def machine():
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
        return chip.strip() or platform.machine()
    except OSError:
        return platform.machine()


def generate(pipe, prompts, conditions, prompt_ids, part):
    common = {"model": MODEL, "model_revision": REVISION, "variant": "fp16", "dtype": "float16",
              "text_encoder_dtype": "float32", "vae_dtype": "float32", "device": DEVICE, "generator_device": "cpu",
              "diffusers": version("diffusers"), "torch": version("torch"), "steps": STEPS,
              "guidance_scale": GUIDANCE, "negative_prompt": NEGATIVE, "resolution": [SIZE, SIZE],
              "scheduler": type(pipe.scheduler).__name__, "conditions_sha256": file_sha256(CONDITIONS),
              "adapter": None, "machine": machine(), "part": part}
    jobs = [(seed, prompt_id, label) for seed in SEEDS for prompt_id in prompt_ids
            for label in ("cfg", *(f"w{w:g}" for w in WEIGHTS))]
    pending = [job for job in jobs if not (OUTPUT / job[2] / job[1] / f"seed_{job[0]}.png").is_file()]
    print(f"{len(jobs)} Sana images, {len(pending)} to generate", flush=True)
    cold = True
    for done, (seed, prompt_id, label) in enumerate(pending, 1):
        prompt = prompts[prompt_id]["prompt"]
        start = time.perf_counter()
        if label == "cfg":
            image = standard(pipe, seed, prompt)
            details = {"method": "cfg", "nfe_per_step": 2}
        else:
            weight = float(label[1:])
            weights = (weight, round(1 - weight, 10))
            texts = [conditions[prompt_id]["a"], conditions[prompt_id]["b"]]
            image = guided(pipe, seed, list(zip(texts, weights)))
            details = {"method": "multi", "nfe_per_step": 3,
                       "conditions": [{"text": text, "weight": w} for text, w in zip(texts, weights)]}
        torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        path = OUTPUT / label / prompt_id / f"seed_{seed}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.stem + ".tmp.png")
        image.save(temporary)
        temporary.replace(path)
        sidecar = {**common, **details, "condition": label, "prompt_id": prompt_id, "full_prompt": prompt,
                   "category": prompts[prompt_id]["category"], "seed": seed, "elapsed_seconds": elapsed,
                   "cold_generation": cold, "png_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
        cold = False
        print(f"[{done}/{len(pending)}] {label} {prompt_id} seed {seed}: {elapsed:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Compare the guided loop with SanaPipeline")
    parser.add_argument("--part", metavar="K/N", help="Generate every N-th prompt starting from the K-th")
    parser.add_argument("--list", action="store_true", help="Print the selected prompts and stop")
    args = parser.parse_args()
    benchmark = json.loads(BENCHMARK.read_text())
    prompts = {prompt["id"]: prompt for prompt in benchmark["prompts"]}
    conditions = load_conditions(CONDITIONS, benchmark)
    prompt_ids = selected_prompts(conditions, args.part)
    if args.list:
        done = sum((OUTPUT / label / pid / f"seed_{seed}.png").is_file() for pid in prompt_ids for seed in SEEDS
                   for label in ("cfg", *(f"w{w:g}" for w in WEIGHTS)))
        print(f"{len(prompt_ids)} prompts, {len(prompt_ids) * len(SEEDS) * (1 + len(WEIGHTS))} images "
              f"({done} already done): {', '.join(prompt_ids)}")
        return
    pipe = load_pipeline()
    if args.check:
        check(pipe, prompts)
    else:
        generate(pipe, prompts, conditions, prompt_ids, args.part)


if __name__ == "__main__":
    main()
