# Person 3 — Compositional guidance

Research question: can changing only the guidance improve prompts with several
concepts, attributes and relationships, without retraining the model?

The draft of the report section is in [REPORT_DRAFT.md](REPORT_DRAFT.md).

## Inputs

- **Benchmark:** [Text-to-Emoji v1](../../benchmarks/text-to-emoji-v1/evaluation_protocol.md),
  with 30 exact prompts, seeds 42, 123 and 456, and 512px exports.
- **Base model:** SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`),
  downloaded from Hugging Face on the first run.
- **Emoji adapter:** Person 1's SD 1.5 v2 LoRA (curated data, VLM captions,
  rank 32, 3,000 updates). Adapters are not in Git: download `lora-v2/checkpoint-3000`
  from the team's shared Google Drive folder (see [LoRA weights](../../README.md#lora-weights))
  and place it at `outputs/diffusion/lora-v2/checkpoint-3000/`; only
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

### Safety checker

`generate.py` keeps the SD 1.5 safety checker. When the checker flags an image,
the pipeline returns a black image and the sidecar records
`nsfw_content_detected: [true]`. On this benchmark the checker flags harmless
emoji. In the first sweep it blacked out 84 of 720 images, 73 of them adapted,
and the inspected ones were ordinary emoji. Most stay flagged with the checker
in fp32 on CPU, so this is not an MPS or fp16 artifact. Scored as failures,
these images would measure the filter instead of the guidance.

The checker runs after decoding and changes nothing else. Generating again with
the same seed and the checker disabled therefore restores the exact image. After
every `generate.py` run, restore the black images:

```bash
python experiments/guidance/regenerate_filtered.py outputs/guidance/cfg-3 outputs/guidance/cfg-5 \
  outputs/guidance/cfg-7.5 outputs/guidance/cfg-10 --adapter outputs/diffusion/lora-v2/checkpoint-3000
```

Before overwriting anything, the script regenerates two unflagged images per
variant and stops unless they match the saved PNGs pixel for pixel. Regenerated
sidecars keep the checker's verdict and add a `regeneration` record.
`generate_guided.py` (Part B) stores the verdict without masking, so both parts
treat flagged images the same way. Report this as a method choice, and score
flagged images like all others.

## Part B — Multi-condition guidance

### Conditions A and B

[`conditions.json`](conditions.json) splits each of the 10 attributes and 10
relationships prompts into two sub-prompts with one rule:

- Both conditions name the main subject, with its role if it has one.
- A describes how the characters look: emotions, body colors and worn
  accessories. It names any second character with its emotion.
- B describes what the main character does: the action or relationship, with
  the objects it involves and their colors. Attributes prompts have no action,
  so B takes the worn or held item instead; when there is none
  (attributes_01), the role moves to B.

Every expected element appears whole in A or in B, so each attribute stays
with its noun, and neither condition adds words that are not in the full
prompt. [`tests/test_guidance.py`](../../tests/test_guidance.py) checks both
properties. The benchmark style suffix is appended to both conditions at run
time. Simple prompts have no decomposition and are evaluated with standard CFG
only.

The conditions were written from this rule before any multi-condition image
of the benchmark had been inspected, apart from one demo image. A review on
2026-12-06 checked coverage, binding and consistency with the rule. It changed
no condition and only made the written rule precise. The file is frozen
(sha256 `e2fba0420aed551f8797e7cba79106db34e9f59c2c750d3fe02bf6893ba67a82`),
and every image records its hash.

### Sampler and weightings

[`src/genmoji/guidance.py`](../../src/genmoji/guidance.py) mirrors
`StableDiffusionPipeline` (Diffusers 0.35.1) and changes only the guidance.
Each step evaluates the UNet once on the batch [unconditional, A, B]. It
records the safety checker's verdict but never replaces an image with a black
one. Two weightings are tested:

- **Convex**, weights (w, 1 − w):
  `eps = eps_u + s * (w * (eps_a - eps_u) + (1 - w) * (eps_b - eps_u))`.
  The guidance budget is the one of standard CFG, and w sets the balance
  between A and B. Runs use w = 0.3, 0.5 and 0.7.
- **Sum**, weights (1, 1): `eps = eps_u + s * ((eps_a - eps_u) + (eps_b - eps_u))`,
  the conjunction of Composable Diffusion (Liu et al., 2022). Each condition
  gets the full scale, at the risk of too strong a guidance on what A and B
  share.

The two weightings separate two questions: whether redistributing the same
guidance helps, and whether adding guidance for each concept helps.

First check that the sampler reproduces the standard pipeline when A = B = the
full prompt. The second command uses an image that the safety checker flags:

```bash
python experiments/guidance/check_equivalence.py --reference-png \
  outputs/guidance/smoke/stable-diffusion-v1-5--stable-diffusion-v1-5/base/relationships_01/seed_42.png
python experiments/guidance/check_equivalence.py --prompt-id attributes_08 --guidance 10 \
  --adapter outputs/diffusion/lora-v2/checkpoint-3000 --reference-png \
  outputs/guidance/cfg-10/stable-diffusion-v1-5--stable-diffusion-v1-5/step-3000/attributes_08/seed_42.png
```

Both must print `PASS` with every comparison `identical: true`.

### Main runs

All main runs use s = 7.5 and DDIM. The methods are compared at the same scale.
7.5 is the Stable Diffusion default; in the CFG sweep, base images are clean
from s = 5 upward and LoRA images change little across scales (visual check of
seed 42). If the scored sweep shows another scale to be clearly better, repeat
the runs at that scale.

```bash
python experiments/guidance/generate_guided.py --adapter outputs/diffusion/lora-v2/checkpoint-3000 \
  --include-baseline --guidance 7.5 --weight 0.3 --weight 0.5 --weight 0.7 --sum --output outputs/guidance/multi
```

This makes 480 images (20 prompts × 3 seeds × 4 weightings × base and LoRA),
saved as `<output>/<model>/<base|step-3000>_s7.5_<w0.3|w0.5|w0.7|sum>/<prompt_id>/seed_<seed>.png`.
Rerun the same command to resume an interrupted run.

Multi-condition guidance evaluates the UNet 3 times per step instead of 2, so
it is also compared with standard CFG at 45 steps, which makes the same 90
network evaluations per image:

```bash
IDS=$(for c in attributes relationships; do for i in 01 02 03 04 05 06 07 08 09 10; do echo --prompt-id ${c}_$i; done; done)
python experiments/diffusion/generate.py --adapter outputs/diffusion/lora-v2/checkpoint-3000 \
  --include-baseline --guidance 7.5 --steps 45 $IDS --output outputs/guidance/cfg-7.5-steps45
python experiments/guidance/regenerate_filtered.py outputs/guidance/cfg-7.5-steps45 \
  --adapter outputs/diffusion/lora-v2/checkpoint-3000
```

The sweep's s = 7.5 run shared the GPU with other jobs, so its runtimes are not
usable. A timing reference repeats standard CFG with 30 steps for the same 20
prompts in the same job, right after the runs above (`--steps 30 --output
outputs/guidance/timing/cfg-7.5-steps30`; the job paused overnight while the
Mac slept). All its images that the safety checker did not flag (108 of 120)
match the sweep's pixel for pixel, a reproducibility check across processes
and days.

## Evaluation

### Blind review

[`pack_review.py`](pack_review.py) builds review packages in Person 2's format:
shuffled images named `R0001.png` and up, an offline review page and a
worksheet. The private key that maps images to conditions stays next to the
ZIP in `outputs/guidance/review/` and must not be shared with the reviewer.

```bash
for c in simple attributes relationships; do python experiments/guidance/pack_review.py cfg-sweep --category $c; done
python experiments/guidance/pack_review.py guidance-core --category attributes
for k in 1 2; do python experiments/guidance/pack_review.py guidance-core --category relationships --part $k/2; done
python experiments/guidance/pack_review.py cfg-sweep --sample 96   # second rater
python experiments/guidance/pack_review.py flux --shuffle-seed 41157   # guidance-model-b
python experiments/guidance/pack_review.py sana --shuffle-seed 41158   # guidance-model-c
```

- `cfg-sweep-<category>`: 240 images each, the four scales of standard CFG,
  base and LoRA, all mixed.
- `guidance-core-<category>`: 240 images each, base and LoRA, all mixed:
  - CFG with 30 steps;
  - the three convex weightings w = 0.3, 0.5 and 0.7.

  The CFG images are the sweep's s = 7.5 images of the same prompts and seeds.
  Every weighting is therefore compared with its baseline inside one session.
  The relationships package is split into two halves of 120 images (see
  below).
- `guidance-model-b` (FLUX) and `guidance-model-c` (Sana): 240 images each, the
  20 compositional prompts with standard CFG and the three convex weightings,
  all mixed. The names are neutral, so that the reviewer is not told the model.
  Each package has its own shuffle seed, so the two do not share an order.
- `cfg-sweep-sample96`: 12 images per condition for a second rater.
- `guidance-<category>`, in `review/superseded/`: the first version, with
  360 images each. It added CFG with 45 steps and the sum weighting. It was
  replaced on 2026-12-07, before anyone opened it, so that the required
  weightings are scored first. `pack_review.py guidance` still rebuilds it
  identically.

Order of scoring, decided on 2026-12-07:

1. `cfg-sweep-simple`, already returned.
2. The two `guidance-core` packages. Their results are looked at once both
   are scored.
3. The sweep's compositional prompts at s = 3, 5 and 10, which the project
   requires: 360 images, or 480 if `cfg-sweep-attributes` and
   `cfg-sweep-relationships` are used as built, with s = 7.5 scored again.
4. Optional: the sum weighting and CFG with 45 steps, in one package that
   repeats the CFG images with 30 steps as a common baseline (360 images).

**A second rater for relationships (2026-12-09).** Before any of its images
had been scored, `guidance-core-relationships` was split by prompt with
`--part`, so that a teammate can score half of it:

- `part1of2` holds relationships 1–5 and `part2of2` holds relationships 6–10,
  120 images each.
- Both halves are published in [`blind_review/`](../../blind_review/): images,
  page, worksheet and `README.txt`. The keys stay in `outputs/`.
- The halves contain the same images as the full package, byte for byte. The
  full package moved to `review/superseded/`.
- Each half holds every condition and seed of its prompts, so each paired
  comparison stays within one rater.
- Results split by prompt, category or element type may also differ by rater,
  so they are reported with that caveat.

**Scoring by Claude Opus 5.5 (2026-12-09).** The primary rater scores
`guidance-core-attributes`. Claude Opus 5.5 (effort medium) scores every
other package:

- `guidance-core-relationships`, using the full 240-image package in
  `review/superseded/`, which holds the same images as the two halves;
- the FLUX and Sana packages (`guidance-model-b` and `guidance-model-c`);
- the rest of the sweep: `cfg-sweep-attributes` and `cfg-sweep-relationships`,
  whose CFG images at s = 7.5 repeat those of the core packages.

Each package gets its own chat, with the instructions in
[`opus_review_prompt.md`](opus_review_prompt.md). Each package is extracted
outside the repository, so that the private keys cannot be read. Opus's
reviewer name is `opus-5.5`.

Agreement between Opus and the primary rater is not used to accept or reject
its scores. Every result names the rater of the packages it uses.

The reviewer extracts a ZIP, opens `review.html` offline and scores every
image with the benchmark rubric: emoji style from 1 to 5 at 64 px, each
expected element as present, absent or unclear (an action needs visual
evidence of the action itself) and visible artifacts. Keyboard input and
autosave are described in the page and in `README.txt`. The reviewer returns
`genmoji-review-<package>.json`; keep returned files in
`outputs/guidance/review/returned/`.

**Scoring rules.** Every package except `cfg-sweep-simple` shows these rules
in its page and `README.txt`. They were added on 2026-12-07, after the simple
prompts were scored and before any compositional package was opened. The
simple prompts have only an object and an emotion, so the new rules do not
apply to them.

- Each detail is judged on its own. It is present when a viewer would see it
  without reading the prompt. Image quality goes into style and artifacts.
- Unclear is used only when the rater cannot decide. No visual evidence
  counts as absent.
- A color counts only on the named thing: a yellow robot with a gray hat
  fails "yellow hat". An item needs its stated color, and a worn item must be
  on the character.
- A second character or object must be its own thing, not fused into the
  main one. When it is missing, its emotion is absent too. Emotions count
  only on the right character.
- Actions and relations need visual evidence of the action with the named
  participants. Colors inside an action phrase are not required.
- A role needs visible features (an astronaut's helmet or suit). A count must
  be exact.
- Artifacts are marked when a defect is noticeable without looking for it.

### Review log

| Package | Rater | Returned | Review sha256 | Scored |
|---|---|---|---|---|
| `cfg-sweep-simple` | alessio | 2026-12-07 | `145da1d0bdde…` | 240/240, 0 unclear |
| `guidance-core-attributes` | alessio | 2026-12-09 | `76f7bcaf72bf…` | 240/240, 3 unclear |
| `guidance-core-relationships` | opus-5.5 | 2026-12-09 | `c793ee090a9d…` | 240/240, 0 unclear |
| `cfg-sweep-attributes` | opus-5.5 | 2026-12-09 | `b62f5978b2ae…` | 240/240, 0 unclear |
| `cfg-sweep-relationships` | opus-5.5 | 2026-12-09 | `a26bcac134f0…` | 240/240, 0 unclear |
| `guidance-model-b` (FLUX) | opus-5.5 | 2026-12-10 | `e46afc697137…` | 240/240, 0 unclear |
| `guidance-model-c` (Sana) | opus-5.5 | 2026-12-10 | `9db32cc73961…` | 240/240, 0 unclear |

Opus scored the full `guidance-core-relationships` package, so the main
analysis uses that review. A teammate's review of `part2of2` (reviewer
`claude-opus-5-5`, in `blind_review/`) covers 120 of the same images and is
not used.

The rater's intermediate exports are kept in `returned/intermediate/`. They
show the order in which images were scored.

During `cfg-sweep-simple` the keyboard layout for style was reversed:

- Before the change, key 1 meant "not emoji-like". After it, key 1 meant
  "clean emoji". The stored scale never changed.
- The change came after image 25 and before about image 42. Some later images
  may also have been scored before the page was reloaded.
- A habit error would store the mirror value 6 − s, so the scores were checked
  against look-alike images: the same variant, prompt and seed at other
  scales. In every part of the scoring order, the scores fit their look-alikes
  better as entered than mirrored.
- Three isolated scores fit better mirrored. They were kept: correcting only
  them would make the scales look more alike, which favors hypothesis 1.

### Analysis

```bash
R=outputs/guidance/review
python experiments/guidance/analyze_scores.py --rater alessio \
  --review $R/returned/genmoji-review-cfg-sweep-simple.json $R/cfg-sweep-simple-private-key.json \
  --review $R/returned/genmoji-review-cfg-sweep-attributes.json $R/cfg-sweep-attributes-private-key.json \
  --review $R/returned/genmoji-review-cfg-sweep-relationships.json $R/cfg-sweep-relationships-private-key.json \
  --review $R/returned/genmoji-review-guidance-core-attributes.json $R/guidance-core-attributes-private-key.json \
  --review $R/returned/genmoji-review-guidance-core-relationships.json $R/superseded/guidance-core-relationships-private-key.json \
  --review $R/returned/genmoji-review-guidance-model-b.json $R/guidance-model-b-private-key.json \
  --review $R/returned/genmoji-review-guidance-model-c.json $R/guidance-model-c-private-key.json
```

Pass only the packages that have been returned. The relationships review
belongs to the full package, whose key is in `superseded/`. Opus has scored
more images than the primary rater, so `--rater alessio` names the primary
rater; without it, the primary rater defaults to whoever scored the most
images.

Each package is analyzed with one rater's scores:

- the primary rater's, if they scored it;
- otherwise those of the only rater who did.

Sample packages such as `cfg-sweep-sample96` are used only to measure
agreement between raters.

The script stops if an image would be counted twice within one family. The
optional package of step 4 would trigger this check. It needs the
common-baseline comparison of the analysis plan, which is written only if
that package is scored.

Add `--review` pairs for a second rater. The script writes `results.json`,
`report.md` (tables for the report) and figures to `outputs/guidance/analysis/`.
The plan's check without seed 42 is the same command with
`--exclude-seed 42 --output outputs/guidance/analysis-without-seed42`.
Its per-condition presence and style match Person 2's `score_review.py` when
no element is marked unclear. [`src/genmoji/review_stats.py`](../../src/genmoji/review_stats.py)
holds the statistics, tested in [`tests/test_review_stats.py`](../../tests/test_review_stats.py).

### Automatic judge, FLUX and Sana

The judge runs in the project environment. The first run downloads
Qwen3-VL-4B-Instruct (8.9 GB). Answers are cached in
`outputs/guidance/judge/answers.jsonl`.

```bash
R=outputs/guidance/review
python experiments/guidance/judge.py run --key $R/cfg-sweep-simple-private-key.json
python experiments/guidance/judge.py validate $R/returned/genmoji-review-cfg-sweep-simple.json $R/cfg-sweep-simple-private-key.json
python experiments/guidance/judge.py export $R/cfg-sweep-simple-private-key.json judge-cfg-sweep-simple.json
```

`export` writes the judge's answers as a review, which `analyze_scores.py`
treats as one more rater.

FLUX needs the separate environment that the team used, in `downloads/`
(ignored by Git). The first run downloads the 8-bit FLUX.2 Klein Base 4B
weights (8.6 GB).

```bash
uv venv --python 3.13 downloads/mflux-venv
uv pip install --python downloads/mflux-venv/bin/python 'mflux==0.24.0' 'mlx==0.32.5'
downloads/mflux-venv/bin/python experiments/guidance/generate_flux.py --check   # loop = MFLUX
downloads/mflux-venv/bin/python experiments/guidance/generate_flux.py           # 240 images
python experiments/guidance/judge.py run --images outputs/guidance/flux
```

Sana runs in the project environment. The first run downloads the fp16
variant of Sana 0.6B (7.7 GB).

```bash
python experiments/guidance/generate_sana.py --check   # loop = SanaPipeline
python experiments/guidance/generate_sana.py           # 240 images
python experiments/guidance/judge.py run --images outputs/guidance/sana
```

Both scripts run the pretrained models without adapter (`"adapter": null` in
every sidecar). They test whether the guidance change transfers to other model
families, not the emoji LoRAs. The FLUX.2 Klein and Sana LoRAs exist in the
shared Google Drive folder but were not used here.

To share the work between two Apple Silicon Macs, run both scripts with
`--part 1/2` on one Mac and `--part 2/2` on the other.

- Each half holds every other prompt: 5 attributes and 5 relationships
  prompts, 120 images per model. All conditions and seeds of a prompt stay
  on one machine.
- The sidecars record the chip and the part. Runtimes are compared only
  within one machine.
- `--list` shows the selected prompts and how many images are done.
- Afterwards, copy the second Mac's `outputs/guidance/{sana,flux}` folders
  into the first one's, or share them through Git, which tracks these two
  folders. The prompt folders do not overlap.
- The images were generated on 2026-12-09 and 2026-12-10, each half on its own
  Apple M4 Pro. Model revisions, library versions, settings and
  `conditions.json` are identical in all 480 sidecars.

### Analysis plan

This plan was fixed on 2026-12-06, before any image was scored. It was amended
on 2026-12-07, before any multi-condition image was scored (see "Amendment").

- **Metric.** For each image, the share of expected elements scored present,
  leaving out unclear ones. Images are averaged per prompt (over the 3 seeds),
  then over prompts, as the protocol asks. Prompts are the units: intervals
  are 95% bootstrap intervals that resample prompts (10,000 resamples).
- **Hypotheses.**
  1. CFG sweep: the base model gains element presence and style from s = 3
     to s ≥ 5, while the LoRA changes style far more than the scale does.
     This repeats a visual observation of seed 42, so it confirms that
     observation rather than testing it independently.
  2. At s = 7.5, at least one weighting raises element presence on the 20
     compositional prompts over standard CFG with 30 steps, for the base
     model, the LoRA or both.
  3. The gain remains against standard CFG with 45 steps (equal network
     evaluations).
  4. The gains concentrate on emotions and second subjects, which A
     isolates, more than on actions.
  5. The sum weighting gains more presence than the convex weightings, with a
     possible cost in style or artifacts.
- **Tests.** Each weighting is compared with CFG on the same prompt and seed;
  differences are averaged per prompt. The primary test is an exact sign-flip
  permutation test over the 20 prompts. It is Holm-adjusted over the three
  convex weightings against CFG with 30 steps (hypothesis 2), separately for
  base and LoRA. The sign test is reported as a robustness check. The plan of
  2026-12-06 used a family of four weightings, tested against both CFG with
  30 steps and CFG with 45 steps.
- **Amendment (2026-12-07).** The project requires the convex weightings.
  The sum weighting and CFG with 45 steps were additions. To score the
  required part first:
  - Hypothesis 2 is tested on `guidance-core` alone.
  - Hypotheses 3 and 5 are tested only if the optional package is scored.
    They are then secondary and reported without adjustment.
  - Those comparisons go through the common baseline: for example, the
    difference "w − CFG 30 steps" in `guidance-core` minus the difference
    "CFG 45 steps − CFG 30 steps" in the optional package.
  - Whether the optional package is scored depends on the time left, not on
    the results of `guidance-core`. Its results cannot change the test of
    hypothesis 2.
- **Decision rule.** A weighting improves presence when the interval of the
  paired difference excludes 0 and the Holm-adjusted p is below 0.05.
  Otherwise the result is "no detectable change", and the interval bounds the
  possible effect. With 20 prompts, only effects consistent across most prompts
  can pass.
- **Secondary and exploratory.** Style, artifacts, the share of images with
  every element, categories and element types are reported with intervals
  but without multiplicity correction, and labeled exploratory.
- **Sweep differences (added 2026-12-09, after the results were seen).**
  Overlapping intervals per scale do not show whether two scales differ on
  the same prompts and seeds. The report therefore adds paired differences,
  computed like those of hypothesis 2:
  - within each model, each scale against s = 3, and s = 10 against s = 5;
  - between models, LoRA against base at each scale.

  They cover presence, style and artifacts, with unadjusted p values, and are
  exploratory. Their figure is `cfg_sweep_differences.png`.
- **FLUX and Sana as analyzed (2026-12-10).** Opus scored both packages, in
  place of the judge described below. The report contains:
  - each convex weighting against the same model's CFG, with the tests of
    hypothesis 2, unadjusted and exploratory, as planned;
  - that comparison for all four models side by side;
  - standard CFG of all four models, all scored by Opus. For Stable Diffusion
    these are the s = 7.5 images of the sweep packages, because the primary
    rater scored `guidance-core-attributes`. This table was added after the
    FLUX and Sana scores were returned.

  The figures are `models_conditions.png`, `models_by_type.png` and
  `models_differences.png`. The runtime table lists the two halves of FLUX and
  Sana separately, because each ran on its own machine.
- **Agreement.** A second rater scores `cfg-sweep-sample96`; agreement on
  elements is Cohen's κ, on style quadratic-weighted κ. CFG images scored
  twice give the primary rater's own consistency: the s = 7.5 images, if the
  sweep packages repeat them.
- **Blinding.** The primary rater saw labeled contact sheets of the CFG sweep at
  seed 42 before scoring, and no labeled image of the main Part B runs. The
  CFG sweep is therefore also analyzed without seed 42 (`--exclude-seed 42`)
  as a sensitivity check, and the second rater has not seen labeled images.
- **When results are seen.** This rule was added on 2026-12-07, after the
  first package was returned and before any result was looked at. The rater
  sees the results of a family only after scoring all of its packages.
  - The base model at s = 3 and LoRA images are recognizable. Results seen
    earlier could therefore shift scores in the remaining packages of the
    same family.
  - The guidance family is unblinded once both `guidance-core` packages are
    scored, before the rest of the sweep. Its comparisons are all at s = 7.5,
    so they say nothing about the other scales.
  - If the sweep packages repeat s = 7.5, those images would show any drift.
  - The simple prompts stay sealed until the sweep family is complete.
- **Automatic judge and FLUX (added 2026-12-09, before the judge had seen
  any image).** These analyses are secondary and exploratory. Human scores
  stay the primary result.
  - Outcome: on `cfg-sweep-simple` the judge reached κ = 0.33 with the
    primary rater (objects 0.07, emotions 0.19), below the acceptance
    threshold, so it is not used.
  - It was replaced by scoring with Claude Opus 5.5 (see Evaluation), and
    the rest of this bullet describes the original plan.
  - Judge: Qwen3-VL-4B-Instruct, revision `ebb281e`, in bf16 on MPS
    ([`judge.py`](judge.py)).
  - Questions: one yes/no question per expected element, in
    [`judge_questions.json`](judge_questions.json) (sha256 `5b28a88d…`),
    written from the scoring rules before the judge was run. The judge keeps
    the probability of "yes" over "yes" + "no" at the first answer token. An
    element counts as present above 0.5.
  - Validation: agreement with the primary rater on the images they scored,
    as accuracy and Cohen's κ, overall and by element group. Objects and
    emotions are checked on `cfg-sweep-simple`. Attributes and actions are
    checked on the `guidance-core` packages once they are returned.
  - Acceptance: the judge scores FLUX only if its overall κ on the
    compositional packages is at least 0.6. Otherwise FLUX is shown with
    images only.
  - Blinding: validation prints agreement only. Judge results by condition
    on Part B are not looked at before the human scoring of Part B is
    complete.
  - FLUX: FLUX.2 Klein Base 4B with the team's settings (MFLUX 0.24.0, 8-bit
    weights at revision `eba2ef4`, 512 × 512, 28 steps,
    `flow_match_euler_discrete`, guidance 4.0), pretrained without adapter.
    It is run on the 20 compositional prompts and 3 seeds, with standard CFG
    and the three convex weightings, using the frozen `conditions.json`.
  - FLUX comparisons: the judge scores both SD and FLUX, so the two models
    are compared on the same metric. Paired tests are as for SD, but
    unadjusted.
  - Sana (added 2026-12-09, before any Sana image was generated): Sana 0.6B
    at 512 px with Person 2's settings, pretrained without adapter
    ([`generate_sana.py`](generate_sana.py)). It uses the same prompts,
    seeds, conditions, tests and acceptance rule as FLUX.
  - Human scoring of FLUX and Sana, if done instead of the judge: blind
    packages of one model each, every condition mixed. The comparison is
    each weighting against the same model's CFG.
- **Runtime.** Median seconds per image, without the first image of each
  process, from runs that had the GPU to themselves: `cfg-5`, `cfg-10`, the
  base half of `cfg-3`, `multi`, `cfg-7.5-steps45` and
  `timing/cfg-7.5-steps30`. The `cfg-7.5` run and the LoRA half of `cfg-3`
  shared the GPU and are left out.

## Outputs

Results go under `outputs/guidance/` (ignored by Git, except `flux/` and
`sana/`). Each JSON sidecar records the prompt, conditions A and B, weighting,
seed, scheduler, steps, guidance scale, network evaluations per step, runtime,
model revision, adapter hash and the safety checker's verdict. Regenerated CFG
images also carry a `regeneration` record; their `elapsed_seconds` is the
original run's.
`generate_guided.py` marks the first image of each process as
`cold_generation`; `analyze_scores.py` leaves it out of runtimes, and for
`generate.py` runs it leaves out the earliest image of each run.
