# Compositional guidance — report draft (Person 3)

Draft of the guidance section of the project report. Sections marked **TODO**
are filled from `outputs/guidance/analysis/report.md` after the blind review.
Commands and the full analysis plan are in [README.md](README.md).

## Question

Text-to-image models often drop or mix up parts of prompts with several
concepts: an attribute moves to the wrong object, a second character is
missing, an action becomes mere co-occurrence. This part asks whether changing
only the guidance, without retraining, improves such prompts, both for
Stable Diffusion 1.5 and for Person 1's emoji LoRA.

## Method

**Classifier-free guidance (CFG).** At every denoising step the model predicts
the noise without the prompt (`eps_u`) and with it (`eps_c`), and the sampler
uses `eps = eps_u + s (eps_c − eps_u)`. Larger guidance scales s follow the
prompt more closely at the cost of diversity and, eventually, image quality.
We sweep s ∈ {3, 5, 7.5, 10}.

**Multi-condition guidance.** The prompt is split into conditions with
weights w_i, and every step combines all their predictions:
`eps = eps_u + s Σ_i w_i (eps_i − eps_u)`. We use two conditions, A and B, and
two weightings:

- convex, (w, 1 − w) with w ∈ {0.3, 0.5, 0.7}: the guidance budget of CFG is
  redistributed between A and B;
- sum, (1, 1): each condition gets the full scale, as in the conjunction of
  Composable Diffusion (Liu et al., 2022).

One network call per step processes the batch [unconditional, A, B], so the
method needs 3 network evaluations per step instead of 2. The blind review
compares the three convex weightings with CFG at the same number of steps
(30). The sum weighting and CFG with 45 steps, which uses the same number of
evaluations, were also generated and timed.

**Decomposition rule.** Both conditions name the main subject (with its role,
if any). A describes how the characters look: emotions, body colors, worn
accessories, and any second character with its emotion. B describes what the
main character does: the action or relationship, with the objects involved
and their colors. Attributes prompts have no action, so B takes the worn or
held item (or the role, when there is none). Every expected element appears
whole in one condition, and no condition adds words.

| Prompt | A | B |
|---|---|---|
| A happy blue robot wearing a yellow hat | A happy blue robot | A robot wearing a yellow hat |
| A sad robot giving a red flower to a happy cat | A sad robot and a happy cat | A robot giving a red flower to a cat |
| A sleepy penguin drinking coffee while wearing a blue hat | A sleepy penguin wearing a blue hat | A penguin drinking coffee |

The 20 decompositions were written from the rule before any multi-condition
result was inspected and were frozen before the main runs.

**Implementation and verification.** The sampler re-implements the Diffusers
0.35.1 Stable Diffusion pipeline and changes only the guidance. With
A = B = the full prompt it reproduces the standard pipeline pixel for pixel,
for the base model and the LoRA and for both the merged (2 evaluations) and
unmerged (3 evaluations) computation.

**Safety checker.** SD 1.5's safety checker replaced 84 of the 720 CFG sweep
images with black images (73 with the LoRA). All 84 were ordinary emoji when
regenerated, and most stay flagged when the checker runs in fp32 on CPU. The
checker acts only after decoding, so we regenerated these images with the same
seed and the checker disabled, after checking that this procedure reproduces
unflagged images exactly. The checker's verdict stays in every image's
metadata; the multi-condition sampler records it without masking.

## Setup

- **Benchmark:** Text-to-Emoji v1, 30 prompts (10 simple, 10 attributes,
  10 relationships) with expected elements; seeds 42, 123 and 456; 512 px.
  Multi-condition guidance applies to the 20 compositional prompts.
- **Models:** Stable Diffusion 1.5 (revision `451f4fe`) and Person 1's LoRA
  v2 at 3,000 steps (adapter sha256 `8afad932…`).
- **Sampling:** DDIM, 30 steps (45 for the equal-evaluation baseline), eta 0,
  fp16 on Apple MPS, empty negative prompt, CPU random generator per seed.
- **Runs:** CFG sweep, 720 images (4 scales × 30 prompts × 3 seeds × base and
  LoRA); multi-condition guidance at s = 7.5, 480 images (4 weightings × 20
  prompts × 3 seeds × 2); CFG with 45 steps, 120 images; a timing reference
  of CFG with 30 steps, 120 images.
- **Evaluation:** blind human review with the benchmark rubric: each expected
  element present, absent or unclear (actions need visual evidence of the
  action), emoji style 1–5 at 64 px, visible artifacts. A color or item
  counts only on the named object, a second character only as a separate
  figure, and an emotion only on the right character. Images of all
  conditions are shuffled together, without metadata. The primary metric is the
  share of expected elements present, averaged per prompt over seeds and then
  over prompts, with 95% bootstrap intervals over prompts. Each convex
  weighting is compared with CFG with 30 steps on the same prompt and seed,
  scored in the same session, with an exact sign-flip permutation test over
  prompts, Holm-adjusted over the three weightings. The plan was fixed before
  scoring. It was amended once, before any multi-condition image was scored,
  so that the required weightings were reviewed first.

## Observations before scoring

Automatic measures on all 720 CFG images and a visual inspection of seed 42.

**Style comes from the LoRA, not from the scale.** Share of images whose four
corners are near-white (Person 2's background test):

| | s = 3 | s = 5 | s = 7.5 | s = 10 |
|---|---|---|---|---|
| Base | 0/90 | 1/90 | 3/90 | 3/90 |
| LoRA | 84/90 | 90/90 | 89/90 | 89/90 |

Base images get cleaner and more saturated as s grows (mean saturation 83 at
s = 3, 103 at s = 10); s = 3 is visibly noisy. LoRA images keep almost the same
composition at every scale; the seed decides the layout and the scale changes
details.

**Failure types (CFG, seed 42), present at every scale:**

- emotions dropped, especially with the LoRA (an avocado, a mushroom and a
  toaster without a face; OpenMoji object emoji have no faces);
- a second subject missing (the cat that should receive the flower);
- attributes moving to the wrong object (the yellow hat colors the robot's
  body; yellow stars turn the octopus yellow; the face lands on the pumpkin);
- concepts fused (a dinosaur in purple boots becomes a purple boot; a pumpkin
  becomes a flower pot);
- relations reduced to co-occurrence or with roles swapped (a penguin holding
  but not drinking coffee; a person riding the bicycle instead of the
  dinosaur).

**Runtime** (median per image, Apple M4 Pro, fp16, runs without other GPU
work, first image of each process left out):

| | Network evaluations | Base | LoRA |
|---|---|---|---|
| CFG, 30 steps (timing reference) | 60 | 8.9 s | 9.3 s |
| CFG, 30 steps (sweep at s = 5 and 10) | 60 | 9.7 s | 10.0 s |
| Multi-condition guidance, 30 steps | 90 | 12.9 s | 13.6 s |
| CFG, 45 steps | 90 | 13.4 s | 13.8 s |

Multi-condition guidance costs about 1.45 times CFG with 30 steps, in line
with its 1.5 times as many network evaluations, and slightly less than CFG
with 45 steps: it computes the three predictions of a step in one batched
call, so it makes 30 network calls instead of 45. The two CFG rows with 30
steps were measured on different days and differ by about 8%, so small
differences between runs should not be over-interpreted.

## Results — TODO after the blind review

1. CFG sweep: element presence and style by scale, base and LoRA
   (`figures/cfg_sweep.png`, tables by category and element type).
2. Multi-condition guidance at s = 7.5: presence by condition
   (`figures/guidance_conditions.png`) and paired differences against CFG with
   30 steps (`figures/guidance_differences.png`), with the decision rule of
   the analysis plan. Sum and 45 steps only if their package is scored.
3. Where gains or losses occur: element types (`figures/guidance_by_type.png`)
   and categories; style and artifacts.
4. Agreement between raters and the sensitivity analysis without seed 42.
5. Failure cases: one figure with representative successes and failures,
   chosen after scoring from the scored images.

## Limitations

- One primary rater, who had seen labeled seed-42 images of the CFG sweep;
  agreement with a second rater on a sample and an analysis without seed 42
  measure the effect.
- In the first package (simple prompts), the review page's style keys were
  reversed after the first 25–42 images. A check against look-alike images
  found no stretch of reversed scores.
- 20 compositional prompts and 3 seeds: only effects consistent across most
  prompts can be detected.
- Multi-condition guidance was run at one scale (7.5) and one decomposition
  per prompt, written by hand from a fixed rule.
- The blind review covers the required convex weightings. Without the sum
  weighting and CFG with 45 steps, the comparison at equal computation rests
  on runtime alone: the method costs about 1.45 times CFG with 30 steps.
- One hardware platform (Apple MPS, fp16); exact pixels may differ elsewhere.
- Benchmark images restored after the safety checker are the model's real
  outputs, but a deployed system with the checker would have shown black
  images.
