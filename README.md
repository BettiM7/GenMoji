# GenMoji

Text-to-emoji project using **Stable Diffusion 1.5 + LoRA**, flow-matching
experiments on **Sana** and **FLUX.2 Klein**, and compositional guidance.
Responsibilities and research scope are in [work_split.md](work_split.md).
For the flow-matching findings, start with the
[experiment results and blind reviewer handoff](sana-emoji/experiment_results/README.md).

## Setup and prepare the shared dataset

Use **Python 3.12 in a local `.venv` virtual environment** and install with pip.
Data preparation runs on CPU; downloading model weights is unnecessary here.

Run these commands from the repository root.

Create and activate the Python 3.12 environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[data]'
python --version
python -c "import sys; print(sys.executable)"
```

The version should be `3.12.x` and the executable should be inside this project's
`.venv/bin/`. Activate the environment with `source .venv/bin/activate` in each new
terminal. Select `.venv/bin/python` as the interpreter in your IDE.

CairoSVG is the Python library that renders OpenMoji's vector SVG artwork into
the 512 × 512 PNG images used by both models. Rendering directly from SVG keeps
edges sharp at the target resolution. It is only needed for data preparation.
CairoSVG also needs the native Cairo library. If importing it reports that Cairo
cannot be found, install it with `brew install cairo` on macOS, or
`sudo apt-get install libcairo2` on Ubuntu. If Homebrew's library is not detected,
run preparation with `DYLD_FALLBACK_LIBRARY_PATH="$(brew --prefix cairo)/lib"`
set for that command.

Download a fixed OpenMoji release, with only color SVGs and metadata:

```bash
git clone --depth 1 --filter=blob:none --sparse --branch 17.0.0 \
  https://github.com/hfg-gmuend/openmoji.git data/raw/openmoji
git -C data/raw/openmoji sparse-checkout set color/svg data
genmoji prepare
```

Root files, including `LICENSE.txt`, are retained by Git's cone-mode sparse checkout.
Full preparation uses all entries in the release metadata. For a quick conversion
check first, use a separate output directory:

```bash
genmoji prepare --limit 20 --output data/processed/smoke-512
```

See [the dataset guide](docs/dataset.md) for splits, captions, licensing,
validation, and exact ingestion commands for both models.

## Project structure

```text
src/genmoji/
  cli.py                  # genmoji prepare CLI
  data.py                 # SVG rasterization, captions, family splits, provenance
data/
  raw/openmoji/           # downloaded source; ignored by Git
  processed/openmoji-512-90-10/ # generated data; ignored by Git
    imagefolder/
      train/              # RGB PNGs + metadata.jsonl
      validation/         # same format
    provenance/           # source hashes, authors, settings, license
experiments/
  diffusion/README.md     # Person 1: SD baseline and LoRA integration
  flow_matching/README.md # Person 2: Sana integration and feasibility
  guidance/README.md      # Person 3: shared SD data and prompt conventions
benchmarks/
  text-to-emoji-v1/        # frozen evaluation prompts, settings, and scoring protocol
scripts/
  check_dataset.py        # verify ImageFolder decoding and split isolation
docs/dataset.md           # data contract and training entry points
outputs/                  # model adapters, images, logs; ignored by Git
                          # except outputs/guidance/{sana,flux}
tests/                    # data pipeline regression tests
```

### Flow-matching experiments (Sana and FLUX.2 Klein)

The flow-matching work is self-contained under `sana-emoji/`, with its own dataset
manifests and benchmark copy:

```text
shared/                      # Frozen prompts, seeds, and evaluation protocol
datasets/
  openmoji-17.0.0-full/      # Full collection manifests and provenance
  openmoji-17.0.0/           # Historical curated subset
  tools/                     # Dataset preparation and validation
sana-emoji/
  run_sana_baseline.py       # Pretrained Sana baseline
  feasibility/               # One-update training diagnostics
  pilot/                     # Bounded adaptation experiments
    composition/             # Caption comparison
    sana_1600m/              # Larger Sana configuration
    klein/                   # Klein training and blind review tools
  full_training/
    benchmark/               # Matched generation and scoring scripts
  experiment_results/        # Findings, metrics, and selected figures
```

| Folder | Contents |
| --- | --- |
| [shared/](shared/) | Frozen 30-prompt benchmark, three seed IDs, and shared evaluation protocol |
| [datasets/](datasets/README.md) | OpenMoji manifests, provenance, licensing, dataset preparation and validation |
| [sana-emoji/](sana-emoji/README.md) | Baseline setup and generation |
| [sana-emoji/pilot/](sana-emoji/pilot/README.md) | LoRA feasibility follow-ups, bounded Sana training, caption pilot, and Klein experiment |
| [sana-emoji/full_training/](sana-emoji/full_training/README.md) | Full OpenMoji training run and matched benchmark scripts |
| [sana-emoji/experiment_results/](sana-emoji/experiment_results/README.md) | Shareable results, selected figures, and review handoff |

Sana uses its own environment in `sana-emoji/.venv`; see the
[Sana setup instructions](sana-emoji/README.md#setup) and
[dataset reconstruction instructions](datasets/README.md). From the repository
root, validate the shared benchmark without loading a model:

```bash
sana-emoji/.venv/bin/python sana-emoji/run_sana_baseline.py --validate-only
```

Raw OpenMoji images, local model weights, feature caches, run directories, and
blind review bundles are kept locally. The versioned manifests identify the
sources and checksums needed to reconstruct the dataset.

## LoRA weights

Adapters are not in Git, except the small Sana 1.6B demo adapter in
`sana-emoji/demo/weights/`. All other trained LoRA weights are in the team's shared
Google Drive folder. Download the checkpoint folder you need and place it under
`outputs/diffusion/` with the name below, which is where the scripts look for it.
Only `pytorch_lora_weights.safetensors` is needed for generation; the optimizer
and RNG files are only for resuming training.

| Adapter | Base model | Checkpoints | Local folder | Trained on branch |
|---|---|---|---|---|
| SD 1.5 v2 (used by guidance) | `stable-diffusion-v1-5` | 1000–3000, guidance uses 3000 | `outputs/diffusion/lora-v2/` | `diffusion` |
| SDXL v2 | `stable-diffusion-xl-base-1.0` | 500–3000 | `outputs/diffusion/lora-sdxl-v2/` | `diffusion` |
| FLUX.2 Klein Base 4B v2 | `black-forest-labs/FLUX.2-klein-base-4B` | 250–1500 | `outputs/diffusion/lora-flux2-klein-v2/` | `diffusion` (`experiments/flux2/`) |
| Sana 0.6B | `Sana_600M_512px_diffusers` | step 1000, used at scale 0.35 | see `sana-emoji/full_training/` | `flow_matching` |
| Sana 1.6B | `Sana_1600M_512px_diffusers` | step 200, scale 1.0 | bundled in `sana-emoji/demo/weights/` | `flow_matching` |

All methods use the [Text-to-Emoji v1 benchmark](benchmarks/text-to-emoji-v1/evaluation_protocol.md)
for evaluation. It defines 30 exact prompts, seeds 42, 123, and 456, and 512px
RGB exports. Training uses the separately prepared OpenMoji data.

```bash
python scripts/check_dataset.py data/processed/openmoji-512-90-10
python -m unittest discover -s tests -v
```

OpenMoji artwork is by [OpenMoji](https://openmoji.org), licensed under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Source attribution and the original license are included with every prepared dataset.
