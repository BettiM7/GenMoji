# Person 3 — Compositional guidance

Research question: can changing only the guidance improve prompts with several
concepts, attributes and relationships, without retraining the model?

## Inputs

- **Benchmark:** [Text-to-Emoji v1](../../benchmarks/text-to-emoji-v1/evaluation_protocol.md),
  with 30 exact prompts, seeds 42, 123 and 456, and 512px exports.
- **Base model:** SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`),
  downloaded from Hugging Face on the first run.
- **Emoji adapter:** Person 1's SD 1.5 v2 LoRA (curated data, VLM captions,
  rank 32, 3,000 updates). Adapters are not in Git. Place the checkpoint folder
  at `outputs/diffusion/lora-v2/checkpoint-3000/`; only
  `pytorch_lora_weights.safetensors` is needed for generation. If the run's
  `training.json` is available, put it at `outputs/diffusion/lora-v2/training.json`.
  `generate.py` then finds it and uses the base-model revision from training.

No additional training dataset is required.

## Setup

Follow the root README, or create the Python 3.12 environment with uv:

```bash
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
uv pip install -e '.[diffusion]'
```

## Part A — CFG baseline and sweep

Part A uses Person 1's generator unchanged (DDIM, 30 steps). Start with a
two-image smoke test, base and adapted:

```bash
python experiments/diffusion/generate.py --adapter outputs/diffusion/lora-v2/checkpoint-3000 --include-baseline --prompt-id relationships_01 --seed 42 --output outputs/guidance/smoke
```

For the sweep, use one output folder per guidance scale so runs do not collide:

```bash
for s in 3 5 7.5 10; do
  python experiments/diffusion/generate.py --adapter outputs/diffusion/lora-v2/checkpoint-3000 \
    --include-baseline --guidance "$s" --output "outputs/guidance/cfg-$s"
done
```

Each scale writes 90 base and 90 adapted images (30 prompts × 3 seeds) with
JSON sidecars, for 720 images in total. Add `--dry-run` to preview a run, or
`--prompt-id` and `--seed` to select a subset.

## Part B — Multi-condition guidance (to implement)

- **Conditions file (to create here):** for each attributes and relationships
  prompt, the full prompt plus sub-prompts A and B, each keeping the benchmark
  style suffix. The simple prompts serve as a control.
- **Sampler (to create as `src/genmoji/guidance.py`):** a denoising loop on the
  same pipeline components and DDIM scheduler. At every step it combines the
  unconditional, A and B predictions:
  `eps = eps_u + s * (w * (eps_a - eps_u) + (1 - w) * (eps_b - eps_u))`.
- **Correctness check:** with A = B = full prompt, the sampler must reproduce
  `generate.py`'s images for the same seed and settings.
- **Experiments:** weights w = 0.3, 0.5 and 0.7 at the best scale from Part A.
  Compare with standard CFG at equal steps (2 versus 3 network evaluations per
  step) and at an equal total number of evaluations.

## Outputs and evaluation

Write results under `outputs/guidance/` (ignored by Git). Each JSON sidecar
records the prompt, conditions A and B, seed, scheduler, steps, guidance scale,
weights, network evaluations per step, runtime, model revision and adapter hash.
Score images with the benchmark rubric (expected elements, emoji style,
artifacts), blind to the condition where possible, and keep failure cases.
