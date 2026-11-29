"""Shared model-family settings for preparation, training and generation."""

PROFILES = {
    "sd15": {
        "model": "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "resolution": 512,
        "trainer": "examples/text_to_image/train_text_to_image_lora.py",
        # v2 = curated data + VLM captions + updated recipe; old runs stay in outputs/diffusion/lora.
        "output": "outputs/diffusion/lora-v2",
    },
    "sdxl": {
        "model": "stabilityai/stable-diffusion-xl-base-1.0",
        "resolution": 1024,
        "trainer": "examples/text_to_image/train_text_to_image_lora_sdxl.py",
        "output": "outputs/diffusion/lora-sdxl-v2",
    },
}

# Dataset variants, from the original release to the recommended training set:
#   "90-10"       every OpenMoji entry, templated Unicode-name captions (legacy runs)
#   "curated"     deduplicated / filtered set, templated captions (input to VLM captioning)
#   "curated-vlm" curated set with VLM captions merged in (default training data)
DATASET_VARIANTS = ("90-10", "curated", "curated-vlm")
DEFAULT_TRAINING_VARIANT = "curated-vlm"


def dataset_path(architecture, variant=DEFAULT_TRAINING_VARIANT):
    if variant not in DATASET_VARIANTS:
        raise ValueError(f"Unknown dataset variant: {variant}")
    return f"data/processed/openmoji-{PROFILES[architecture]['resolution']}-{variant}"
