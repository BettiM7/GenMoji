"""Multi-condition classifier-free guidance for Stable Diffusion 1.5.

Standard CFG combines one unconditional and one conditional noise prediction:

    eps = eps_u + s * (eps_c - eps_u)

Multi-condition guidance splits a prompt into conditions c_1..c_n with weights
w_1..w_n and combines all their predictions at every denoising step:

    eps = eps_u + s * sum_i w_i * (eps_i - eps_u)

With two conditions and weights (w, 1 - w) this is the work-split formula.
Torch and Diffusers are imported lazily, so the helpers that only handle
prompts and weights work without them.
"""

import hashlib
import json
import logging
import re
from pathlib import Path

ADAPTER_NAME = "emoji"
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
CHECKPOINT_PATTERN = re.compile(r"checkpoint-(\d+)")
SAFETY_CHECKER_LOGGER = "diffusers.pipelines.stable_diffusion.safety_checker"


def combine_guidance(eps_uncond, eps_conds, weights, scale):
    """Return eps_u + scale * sum_i w_i * (eps_i - eps_u) for tensors or numbers."""
    if not eps_conds or len(eps_conds) != len(weights):
        raise ValueError("Provide one weight per condition")
    if len(eps_conds) == 1 and weights[0] == 1.0:
        # The expression used by StableDiffusionPipeline, so a single condition reproduces it exactly.
        return eps_uncond + scale * (eps_conds[0] - eps_uncond)
    delta = sum(weight * (eps - eps_uncond) for weight, eps in zip(weights, eps_conds))
    return eps_uncond + scale * delta


def weightings(convex_weights, include_sum=False):
    """Return (name, weight_a, weight_b) for each weighting of conditions A and B.

    Convex weightings (w, 1 - w) keep the total guidance budget of standard CFG.
    The sum weighting (1, 1) gives each condition the full guidance scale, as in
    the conjunction of Composable Diffusion (Liu et al., 2022).
    """
    result = [(f"w{weight:g}", float(weight), round(1 - weight, 10)) for weight in convex_weights]
    if include_sum:
        result.append(("sum", 1.0, 1.0))
    return result


def merge_conditions(conditions):
    """Merge identical condition texts by summing their weights.

    Identical texts give identical predictions, so merging saves network evaluations
    without changing the guided prediction (up to floating-point rounding).
    """
    merged = {}
    for text, weight in conditions:
        merged[text] = merged.get(text, 0.0) + float(weight)
    return list(merged.items())


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_conditions(path, benchmark):
    """Return {prompt_id: {"a": text, "b": text}} with the benchmark style suffix appended."""
    data = json.loads(Path(path).read_text())
    prompts = {prompt["id"]: prompt for prompt in benchmark["prompts"]}
    suffix = benchmark["style_suffix"]
    conditions = {}
    for prompt_id, entry in data["conditions"].items():
        prompt = prompts.get(prompt_id)
        if prompt is None:
            raise ValueError(f"{prompt_id}: not a benchmark prompt")
        if prompt["category"] == "simple":
            raise ValueError(f"{prompt_id}: simple prompts are evaluated with standard CFG only")
        texts = {key: str(entry.get(key, "")).strip() for key in ("a", "b")}
        if not all(texts.values()):
            raise ValueError(f"{prompt_id}: conditions a and b must both be nonempty")
        if texts["a"] == texts["b"]:
            raise ValueError(f"{prompt_id}: conditions a and b must differ")
        conditions[prompt_id] = {key: f"{text}, {suffix}" for key, text in texts.items()}
    return conditions


def adapter_file_from(path):
    """Accept a LoRA .safetensors file or a folder that contains pytorch_lora_weights.safetensors."""
    path = Path(path)
    adapter_file = path / "pytorch_lora_weights.safetensors" if path.is_dir() else path
    if not adapter_file.is_file() or adapter_file.suffix != ".safetensors":
        raise FileNotFoundError(f"Expected a safetensors adapter: {adapter_file}")
    return adapter_file


def find_training_record(adapter_file):
    """Locate training.json next to the adapter or its checkpoint folder, as generate.py does."""
    candidate = adapter_file.parent / "training.json"
    if candidate.is_file():
        return candidate
    if CHECKPOINT_PATTERN.fullmatch(adapter_file.parent.name):
        candidate = adapter_file.parent.parent / "training.json"
        if candidate.is_file():
            return candidate
    return None


def training_steps_for(adapter_file, adapter_sha256, record):
    match = CHECKPOINT_PATTERN.fullmatch(adapter_file.parent.name)
    if match:
        return int(match.group(1))
    if record and record.get("status") == "completed" and record.get("adapter_sha256") == adapter_sha256:
        return record["config"]["steps"]
    return None


def resolve_revision(model, revision):
    if SHA_PATTERN.fullmatch(revision):
        return revision
    from huggingface_hub import HfApi

    return HfApi().model_info(model, revision=revision).sha


def select_device(name="auto"):
    import torch

    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_pipeline(model, revision, device):
    """Load SD 1.5 with the same settings as experiments/diffusion/generate.py."""
    import torch
    from diffusers import DDIMScheduler, StableDiffusionPipeline

    dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
    pipe = StableDiffusionPipeline.from_pretrained(model, revision=revision, torch_dtype=dtype, use_safetensors=True)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.enable_attention_slicing()
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_adapter(pipe, adapter_file):
    pipe.load_lora_weights(str(adapter_file.parent), weight_name=adapter_file.name, adapter_name=ADAPTER_NAME)


def synchronize(device):
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def safety_verdict(pipe, image, device, dtype):
    """Return the safety checker's verdict on decoded images without masking them.

    StableDiffusionPipeline replaces flagged images with black images. On the emoji
    benchmark the checker flags harmless images, so the verdict is recorded and the
    image is kept. Returns None when the pipeline has no safety checker.
    """
    if pipe.safety_checker is None:
        return None
    checker_logger = logging.getLogger(SAFETY_CHECKER_LOGGER)
    level = checker_logger.level
    checker_logger.setLevel(logging.ERROR)  # its warning announces a black image, which is not returned here
    try:
        # The checker zeroes flagged images in place, so it receives a copy.
        _, has_nsfw = pipe.run_safety_checker(image.clone(), device, dtype)
    finally:
        checker_logger.setLevel(level)
    return [bool(flag) for flag in has_nsfw]


def sample(pipe, conditions, *, guidance_scale, num_inference_steps, seed, height=512, width=512, merge=True):
    """Generate one image with multi-condition guidance.

    `conditions` is a list of (text, weight) pairs. Each step runs one UNet call on
    the batch [unconditional, condition_1, ..., condition_n] and combines the
    predictions with `combine_guidance`. Every other operation mirrors
    StableDiffusionPipeline.__call__ in Diffusers 0.35.1 with an empty negative
    prompt, eta 0 and a CPU generator seeded with `seed`, with one exception: the
    safety checker's verdict is recorded, but flagged images are not replaced with
    black images. A single condition with weight 1 therefore reproduces the
    standard pipeline for every image the checker does not flag, and for all
    images when the pipeline runs without its checker.
    """
    import torch

    if guidance_scale <= 1:
        raise ValueError("guidance_scale must be greater than 1")
    if merge:
        conditions = merge_conditions(conditions)
    texts = [text for text, _ in conditions]
    weights = [float(weight) for _, weight in conditions]
    device = pipe._execution_device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        uncond_embeds = None
        cond_embeds = []
        for text in texts:
            embeds, uncond_embeds = pipe.encode_prompt(text, device, 1, True, None)
            cond_embeds.append(embeds)
        prompt_embeds = torch.cat([uncond_embeds, *cond_embeds])
        batch = prompt_embeds.shape[0]

        pipe.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = pipe.scheduler.timesteps
        latents = pipe.prepare_latents(
            1, pipe.unet.config.in_channels, height, width, prompt_embeds.dtype, device, generator
        )
        extra_step_kwargs = pipe.prepare_extra_step_kwargs(generator, 0.0)
        for t in timesteps:
            model_input = pipe.scheduler.scale_model_input(torch.cat([latents] * batch), t)
            noise_pred = pipe.unet(model_input, t, encoder_hidden_states=prompt_embeds, return_dict=False)[0]
            eps_uncond, *eps_conds = noise_pred.chunk(batch)
            guided = combine_guidance(eps_uncond, eps_conds, weights, guidance_scale)
            latents = pipe.scheduler.step(guided, t, latents, **extra_step_kwargs, return_dict=False)[0]

        image = pipe.vae.decode(latents / pipe.vae.config.scaling_factor, return_dict=False, generator=generator)[0]
        has_nsfw = safety_verdict(pipe, image, device, prompt_embeds.dtype)
    result = pipe.image_processor.postprocess(image, output_type="pil", do_denormalize=[True] * image.shape[0])[0]
    info = {
        "unet_conditions": [{"text": text, "weight": weight} for text, weight in conditions],
        "nfe_per_step": batch,
        "total_nfe": batch * len(timesteps),
        "nsfw_content_detected": has_nsfw,
    }
    return result, info
