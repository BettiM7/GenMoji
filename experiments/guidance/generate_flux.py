"""Multi-condition guidance on FLUX.2 Klein Base 4B (MFLUX), to compare with Stable Diffusion.

Run it from the repository root with the separate MFLUX environment (Python 3.13,
MFLUX 0.24.0, MLX 0.32.5, see README):

  downloads/mflux-venv/bin/python experiments/guidance/generate_flux.py --check
  downloads/mflux-venv/bin/python experiments/guidance/generate_flux.py
  downloads/mflux-venv/bin/python experiments/guidance/generate_flux.py --part 1/2   # one machine
  downloads/mflux-venv/bin/python experiments/guidance/generate_flux.py --part 2/2   # the other

--part K/N keeps every N-th prompt, starting from the K-th, so each prompt with
all its conditions and seeds is generated on one machine. --list prints the
selected prompts without loading the model.

Settings follow the team's Klein runs (sana-emoji/pilot/klein/run_klein.py on
flow_matching): 8-bit MLX weights at a pinned revision, 512 x 512, 28 steps,
flow_match_euler_discrete, guidance 4.0 and MFLUX's negative prompt " ".
Standard CFG images come from MFLUX's own generate_image. The multi-condition
sampler repeats that loop and changes only the guidance:

  v = v_u + s [w (v_A - v_u) + (1 - w) (v_B - v_u)]

with three transformer calls per step instead of two. --check compares the loop
with generate_image, combining the full prompt once (two calls) and as A = B
(three calls).

Images go to outputs/guidance/flux/<condition>/<prompt_id>/seed_<n>.png with a
JSON sidecar. Existing images are skipped, so an interrupted run resumes.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from genmoji.guidance import file_sha256, load_conditions  # noqa: E402

REPO = "mflux-community/flux-2-klein-base-4b-mflux-q8"
REVISION = "eba2ef41e5ac332b91f845f297086b23925e683d"
STEPS, GUIDANCE, SIZE, SCHEDULER, NEGATIVE = 28, 4.0, 512, "flow_match_euler_discrete", " "
SEEDS = (42, 123, 456)
WEIGHTS = (0.3, 0.5, 0.7)
BENCHMARK = ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json"
CONDITIONS = ROOT / "experiments" / "guidance" / "conditions.json"
OUTPUT = ROOT / "outputs" / "guidance" / "flux"


def load_model():
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.variants import Flux2Klein

    snapshot = snapshot_download(REPO, revision=REVISION)  # downloads the pinned revision if missing
    model = Flux2Klein(model_config=ModelConfig.from_name("flux2-klein-base-4b"), model_path=snapshot)
    mx.set_cache_limit(2 * 1024**3)
    return model


def standard(model, seed, prompt):
    """Standard CFG, exactly as the team's runner calls MFLUX."""
    return model.generate_image(seed=seed, prompt=prompt, width=SIZE, height=SIZE, num_inference_steps=STEPS,
                                guidance=GUIDANCE, scheduler=SCHEDULER).image


def predictor(model, weights):
    """Compiled noise prediction: one weight = MFLUX's CFG formula, two weights = A and B."""
    import mlx.core as mx

    transformer = model.transformer

    def call(latents, latent_ids, embeds, ids, timestep):
        return transformer(hidden_states=latents, encoder_hidden_states=embeds, timestep=timestep,
                           img_ids=latent_ids, txt_ids=ids, guidance=None)

    if len(weights) == 1:
        def predict(latents, latent_ids, embeds, ids, negative_embeds, negative_ids, timestep):
            noise = call(latents, latent_ids, embeds, ids, timestep)
            negative_noise = call(latents, latent_ids, negative_embeds, negative_ids, timestep)
            return negative_noise + GUIDANCE * (noise - negative_noise)
    else:
        weight_a, weight_b = weights

        def predict(latents, latent_ids, embeds_a, ids_a, embeds_b, ids_b, negative_embeds, negative_ids, timestep):
            noise_a = call(latents, latent_ids, embeds_a, ids_a, timestep)
            noise_b = call(latents, latent_ids, embeds_b, ids_b, timestep)
            negative_noise = call(latents, latent_ids, negative_embeds, negative_ids, timestep)
            return negative_noise + GUIDANCE * (weight_a * (noise_a - negative_noise)
                                                + weight_b * (noise_b - negative_noise))
    return mx.compile(predict)


def guided(model, seed, texts, predict):
    """Run MFLUX's denoising loop with the given conditions and compiled predictor."""
    import mlx.core as mx
    from mflux.models.common.config.config import Config
    from mflux.utils.image_util import ImageUtil

    config = Config(model_config=model.model_config, num_inference_steps=STEPS, height=SIZE, width=SIZE,
                    guidance=GUIDANCE, image_path=None, image_strength=None, scheduler=SCHEDULER)
    embeds, ids, negative_embeds, negative_ids = model._encode_prompt_pair(
        prompt=texts[0], negative_prompt=NEGATIVE, guidance=GUIDANCE)
    encoded = [embeds, ids]
    for text in texts[1:]:
        more_embeds, more_ids, _, _ = model._encode_prompt_pair(prompt=text, negative_prompt=None, guidance=GUIDANCE)
        encoded += [more_embeds, more_ids]
    latents, latent_ids, latent_height, latent_width = model._prepare_generation_latents(seed=seed, config=config)
    for t in config.time_steps:
        noise = predict(latents, latent_ids, *encoded, negative_embeds, negative_ids, config.scheduler.timesteps[t])
        latents = config.scheduler.step(noise=noise, timestep=t, latents=latents, sigmas=config.scheduler.sigmas)
        mx.eval(latents)
    packed = latents.reshape(latents.shape[0], latent_height, latent_width, latents.shape[-1]).transpose(0, 3, 1, 2)
    decoded = model.vae.decode_packed_latents(packed, tiling_config=model.tiling_config)
    return ImageUtil.to_image(decoded_latents=decoded, config=config, seed=seed, prompt=texts[0],
                              quantization=model.bits, generation_time=config.time_steps.format_dict["elapsed"],
                              lora_paths=model.lora_paths, lora_scales=model.lora_scales,
                              generation_parameters=model._generation_parameters()).image


def check(model, prompts):
    import numpy as np

    prompt = prompts["relationships_03"]["prompt"]
    reference = np.asarray(standard(model, 42, prompt), dtype=np.int16)
    for label, weights, texts in (("merged, 2 calls per step", (1.0,), [prompt]),
                                  ("A = B = full prompt, 3 calls per step", (0.5, 0.5), [prompt, prompt])):
        image = np.asarray(guided(model, 42, texts, predictor(model, weights)), dtype=np.int16)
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


def generate(model, prompts, conditions, prompt_ids, part):
    predictors = {}
    cold = True
    common = {"model": REPO, "model_revision": REVISION, "mflux": version("mflux"), "mlx": version("mlx"),
              "steps": STEPS, "guidance_scale": GUIDANCE, "scheduler": SCHEDULER, "negative_prompt": NEGATIVE,
              "resolution": [SIZE, SIZE], "conditions_sha256": file_sha256(CONDITIONS), "adapter": None,
              "machine": machine(), "part": part}
    jobs = [(seed, prompt_id, label) for seed in SEEDS for prompt_id in prompt_ids
            for label in ("cfg", *(f"w{w:g}" for w in WEIGHTS))]
    pending = [job for job in jobs if not (OUTPUT / job[2] / job[1] / f"seed_{job[0]}.png").is_file()]
    print(f"{len(jobs)} FLUX images, {len(pending)} to generate", flush=True)
    for done, (seed, prompt_id, label) in enumerate(pending, 1):
        prompt = prompts[prompt_id]["prompt"]
        start = time.perf_counter()
        if label == "cfg":
            image = standard(model, seed, prompt)
            details = {"method": "cfg", "nfe_per_step": 2}
        else:
            weight = float(label[1:])
            weights = (weight, round(1 - weight, 10))
            if weights not in predictors:
                predictors[weights] = predictor(model, weights)
            texts = [conditions[prompt_id]["a"], conditions[prompt_id]["b"]]
            image = guided(model, seed, texts, predictors[weights])
            details = {"method": "multi", "nfe_per_step": 3,
                       "conditions": [{"text": text, "weight": w} for text, w in zip(texts, weights)]}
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
    parser.add_argument("--check", action="store_true", help="Compare the guided loop with MFLUX's generate_image")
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
    model = load_model()
    if args.check:
        check(model, prompts)
    else:
        generate(model, prompts, conditions, prompt_ids, args.part)


if __name__ == "__main__":
    main()
