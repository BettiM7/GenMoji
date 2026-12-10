# Shared OpenMoji dataset

## Source and reproducibility

The dataset named in `work_split.md` is [OpenMoji](https://github.com/hfg-gmuend/openmoji).
The root README downloads the fixed [17.0.0 release](https://github.com/hfg-gmuend/openmoji/releases/tag/17.0.0).
It supplies `color/svg/<hexcode>.svg`, `data/openmoji.json`, and `LICENSE.txt`.
Use assets and metadata from the same checkout. An existing local OpenMoji checkout
can also be passed with `--source /path/to/openmoji`.

With the Python 3.12 `.venv` activated, `genmoji prepare` records the Git commit, metadata SHA-256, each selected
SVG's SHA-256, original metadata including authors, processing settings and counts.
A modified source checkout is refused. Archive downloads without `.git` are supported,
but their revision is `null`; their source content is still hashed. Retain the
generated `provenance/` directory alongside experiment results. Record installed
package versions with `python -m pip freeze > outputs/environment.txt`.

## Curated v2 dataset (default for training)

The full release trained poor adapters: 2,030 of its 4,495 images are skin-tone
variants, about 700 more are flags, letters, keycaps, clock faces, logos and UI
glyphs, and captions are bare Unicode names. `genmoji prepare` now curates by
default (`--no-curate` restores the original selection):

- Keep one image per skin-tone family (the toneless base, or the first variant
  when no base exists).
- Drop groups `flags`, `component` and subgroups `flags`, `subdivision-flag`,
  `regional-indicator`, `symbol-other`, `keycap`, `alphanum`, `punctuation`,
  `math`, `currency`, `arrow`, `av-symbol`, `geometric`, `time`, `ui-element`, `brand`.
- Cap `people-body` at 25% of the result (`--people-fraction`), sampled by seeded hash.
- Excluded hexcodes and reasons go to `provenance/excluded.json`; counts go to the manifest.
- Transparent RGBA copies are written to `<output>/rgba/<split>/` (`--no-rgba` disables).
  Training still uses the white-background RGB images.

Captions come from a vision-language model, run once:

```bash
genmoji prepare --architecture sd15                       # data/processed/openmoji-512-curated
python scripts/recaption_vlm.py data/processed/openmoji-512-curated \
  --output data/captions/openmoji-vlm-captions.jsonl      # CUDA GPU, e.g. one L4
genmoji prepare --architecture sd15 --captions data/captions/openmoji-vlm-captions.jsonl
genmoji prepare --architecture sdxl --captions data/captions/openmoji-vlm-captions.jsonl
```

The last two write `openmoji-512-curated-vlm` and `openmoji-1024-curated-vlm`,
the training defaults. With captions, each `text` in `metadata.jsonl` is a list
of 20 strings; the Diffusers LoRA trainers pick one at random each time the
image is drawn. It holds 40% `OpenMoji style emoji of <description>, on a white
background.`, 40% `<Description>, flat vector emoji style, simple shapes, clean
outlines, white background` (the benchmark phrasing), 10% the short Unicode-name
caption and 10% empty strings (`--caption-dropout`). The
[training notebook](../experiments/diffusion/colab_training.ipynb) runs all of
these steps on Workbench or Colab.

## Processing choices

- Render the full color SVG canvas directly at **512 × 512** for SD1.5/Sana
  or **1024 × 1024** for SDXL (`genmoji prepare --architecture sdxl`), without upscaling a
  72px PNG. Composite transparency onto **white** and save **RGB PNGs**.
- Remove undefined local SVG marker references in memory before rendering
  (one OpenMoji 17.0.0 flag references an absent `Dot` marker that crashes CairoSVG).
  Preserve defined markers and source files. Record removals in each example's
  `svg_adjustments` and the total `adjusted_svg_count` in the manifest.
- Caption: `OpenMoji style emoji of {annotation}, on a white background.`
  Annotations come from OpenMoji, without invented attributes or keyword expansion.
  Inspect image/caption pairs before training; annotations can be terse or ambiguous.
- With `--no-curate`, include all metadata entries (including flags, symbols,
  extras, and skin tones). Curated datasets apply the documented filter above,
  identically for both resolutions.
- Assign roughly 90% train / 10% validation using SHA-256 of seed 42
  and a skin-tone family key. Skin-tone variants and their base stay together.
  Fractions are approximate because families are indivisible. Other related or
  near-duplicate designs can still cross splits; this is not a semantic holdout.
- No random crop, flip, augmentation, tokenization, latent encoding, or model
  normalization is performed. Disable horizontal flips when training: direction,
  text, and symbols may change meaning. Let each trainer use its own tokenizer,
  text encoder, VAE, and normalization. SD latents are not compatible with Sana's.
- Existing output directories are refused. Use a new path when changing settings;
  processing failures do not publish a partial dataset.

CLI overrides: `--architecture sd15|sdxl` (selects default resolution and output path), `--source`, `--output`, `--resolution`, `--seed`,
`--validation-fraction`, `--test-fraction`, and `--limit`. A smoke subset can have
empty held-out splits; use the full dataset for experiments.
Preparation omits empty split directories and records their zero counts in the
manifest. For the former 80/10/10 split, pass `--test-fraction 0.1` and a separate
`--output` path.

## Shared ingestion contract

The layout follows [Hugging Face ImageFolder with metadata](https://huggingface.co/docs/diffusers/training/create_dataset).
Inside each split, `metadata.jsonl` has one line per local PNG:

```json
{"file_name":"1F600.png","text":"OpenMoji style emoji of grinning face, on a white background."}
```

`file_name` is resolved by ImageFolder into an `image` column. Both models consume
these same `image` and `text` columns:

```python
from datasets import load_dataset

dataset = load_dataset("imagefolder", data_dir="data/processed/openmoji-512-90-10/imagefolder")
example = dataset["train"][0]
assert example["image"].mode == "RGB"
assert example["image"].size == (512, 512)
caption = example["text"]
```

Use the `imagefolder/` path, not its parent containing provenance. To make a training
example consume only the training split, pass `imagefolder/train` as the dataset
path. For baseline inference, use the
[Text-to-Emoji v1 benchmark](../benchmarks/text-to-emoji-v1/evaluation_protocol.md).
Emoji held-out images and novel-composition
evaluation prompts measure different things.

## Training-script setup (separate GPU environment)

These are ingestion examples for upstream trainers, not a hardware-validated
training recipe. Install PyTorch for the target GPU first, and create a separate
Python 3.12 environment. Pin Diffusers' code and package to the same release:

```bash
git clone --depth 1 --branch v0.35.1 https://github.com/huggingface/diffusers.git external/diffusers
python -m pip install -e external/diffusers
# SD 1.5 environment:
python -m pip install -r external/diffusers/examples/text_to_image/requirements.txt
# Sana environment (also explicitly install datasets for per-image captions):
python -m pip install -r external/diffusers/examples/dreambooth/requirements_sana.txt datasets
accelerate config
```

Run commands from the GenMoji repository root. Tune precision, memory options,
batch size, and training steps after the feasibility test. Pin base-model revisions
in experiment logs. Do not assume Mac MPS supports every upstream training option.

### Stable Diffusion 1.5 / Person 1

The [upstream text-to-image LoRA trainer](https://github.com/huggingface/diffusers/blob/v0.35.1/examples/text_to_image/train_text_to_image_lora.py)
accepts this ImageFolder directly:

```bash
accelerate launch external/diffusers/examples/text_to_image/train_text_to_image_lora.py \
  --pretrained_model_name_or_path stable-diffusion-v1-5/stable-diffusion-v1-5 \
  --train_data_dir data/processed/openmoji-512-90-10/imagefolder/train \
  --image_column image --caption_column text \
  --resolution 512 --center_crop \
  --train_batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 --lr_scheduler constant --lr_warmup_steps 0 \
  --max_train_steps 1000 --seed 42 \
  --output_dir outputs/diffusion/lora
```

### Stable Diffusion XL / Person 1

The shared launcher selects the pinned SDXL LoRA trainer and validates 1024px RGB
metadata. Use the same architecture flag for PNG conversion and training:

```bash
genmoji prepare --architecture sdxl
genmoji diffusion train --architecture sdxl --device cuda
```

This renders source SVGs directly at 1024px into `data/processed/openmoji-1024-90-10`;
family-based splits and captions are identical to the 512px version. Outputs go
to `outputs/diffusion/lora-sdxl`. In the Colab notebook, set `ARCHITECTURE` at
the start to apply the selection to all steps, including archive restore and resume.

### Sana 0.6B / Person 2

Use [Sana_600M_512px_diffusers](https://huggingface.co/Efficient-Large-Model/Sana_600M_512px_diffusers).
The [upstream Sana LoRA trainer](https://github.com/huggingface/diffusers/blob/v0.35.1/examples/dreambooth/train_dreambooth_lora_sana.py)
loads local ImageFolder datasets via `--dataset_name` and supports per-image captions:

```bash
accelerate launch external/diffusers/examples/dreambooth/train_dreambooth_lora_sana.py \
  --pretrained_model_name_or_path Efficient-Large-Model/Sana_600M_512px_diffusers \
  --dataset_name data/processed/openmoji-512-90-10/imagefolder/train \
  --image_column image --caption_column text \
  --instance_prompt "OpenMoji style emoji" \
  --resolution 512 --center_crop \
  --train_batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 --lr_scheduler constant --lr_warmup_steps 0 \
  --max_train_steps 1000 --seed 42 \
  --output_dir outputs/flow_matching/lora
```

Do not use `--instance_data_dir` for this captioned dataset: that branch of the
trainer opens files as images and uses one shared instance prompt. In the example
above, `text` supplies the per-image prompts; `--instance_prompt` is the required
fallback. Fine-tuning feasibility for the 600M model and available hardware still
needs verification. The upstream Sana trainer also caches processed training
images in memory, so begin with a small prepared subset.

## Verification and attribution

`scripts/check_dataset.py` loads every nonempty split through Hugging Face Datasets,
decodes every image, checks captions, counts and RGB dimensions, and checks family
isolation against provenance. It needs no model weights or GPU.

Artwork attribution: OpenMoji, https://openmoji.org, CC BY-SA 4.0. Retain the copied
license, attribution, author records, and notice of rasterization/caption changes
when sharing the prepared assets. These artifacts describe the source dataset;
base models have their own licenses. No claim about trained-weight licensing is
made by this preparation pipeline.
