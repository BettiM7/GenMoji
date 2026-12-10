# GenMoji — team report

**Course:** Generative AI (USI) · **Team:** 3 people

We tried to generate new emoji-style images from text prompts, such as *"A sad robot giving a red flower to a happy cat"*, and compared how different models and guidance strategies affect three things: whether the image shows what the prompt asks for, whether it looks like an emoji, and how long it takes. The original plan and division of work are in [work_split.md](work_split.md). This report says what each member actually did and found. Details live in each member's own write-ups, linked in every section.

## Who did what

| Role | Member | Branch | Main folders |
|---|---|---|---|
| diffusion models (SD 1.5, SDXL, FLUX.2 Klein) | Michelangelo Bettini | `diffusion` | `src/genmoji/`, `experiments/diffusion/`, `experiments/flux2/`, `docs/dataset.md` |
| flow matching (Sana, FLUX.2 Klein) | Fatih Tekin | `flow_matching` | `sana-emoji/`, `datasets/`, `shared/` |
| compositional guidance | Alessio | `guidance` | `experiments/guidance/`, `outputs/guidance/`, `blind_review/` |

All three branches are merged into `main`.

## Shared ground rules

Everyone used the same **Text-to-Emoji v1 benchmark** ([protocol](benchmarks/text-to-emoji-v1/evaluation_protocol.md), also copied in [shared/](shared/)):

- **30 fixed prompts** in three groups of 10: *simple* ("A sleepy penguin"), *attributes* ("A sleepy penguin wearing a red scarf") and *relationships* ("A sad robot giving a red flower to a happy cat").
- **3 seeds** (42, 123, 456) per prompt, 512 × 512 images on a white background.
- **Scoring:** each requested element (object, attribute, emotion, action) is marked present or absent; emoji style is rated 1 to 5; visible defects are noted. Raters do not see which model made an image.

All training data comes from [OpenMoji](https://openmoji.org) 17.0.0 (CC BY-SA 4.0).

---

## Michelangelo: diffusion models

**Question:** can a small LoRA add-on teach a pretrained diffusion model to draw in emoji style, without losing the ability to follow unusual prompts?

### What I did

- **Built the shared dataset pipeline** (`genmoji prepare`, [src/genmoji/data.py](src/genmoji/data.py)). It renders OpenMoji's SVG files directly at 512 px (or 1024 px for SDXL) on white, writes captions, keeps all variants of an emoji in the same split, and records provenance and licensing. See the [dataset guide](docs/dataset.md).
- **Curated a better training set (v2).** The first adapters, trained on all 4,495 images with bare Unicode names as captions, were poor. 2,030 of those images are skin-tone variants and about 700 more are flags, letters, keycaps, logos and similar symbols. The v2 set keeps one image per skin-tone family, drops those symbol groups, and caps people at 25%.
- **Recaptioned the images with a vision-language model.** Each image now has 20 descriptive captions, one of which is picked at random during training. They mix OpenMoji-style wording, the benchmark's own wording, short names and empty captions.
- **Wrote the LoRA training launcher** around the unmodified Diffusers v0.35.1 trainers. It pins the model revision, hashes the data, saves and resumes checkpoints safely, and keeps milestone checkpoints. It runs on CUDA, Apple MPS, Colab and Vertex AI Workbench ([colab_training.ipynb](experiments/diffusion/colab_training.ipynb)).
- **Trained in two rounds.** The v1 adapters (SD 1.5 and SDXL: rank 4, constant learning rate, all 4,495 images, Unicode-name captions) were poor. I then changed how the dataset is built (curation and VLM captions, above) and **retrained SD 1.5 and SDXL from scratch on the new v2 data**, with a new recipe: rank 32, cosine learning rate with warmup, noise offset and min-SNR. I also **trained FLUX.2 Klein Base 4B on the same v2 data** (rank 16, [its own notebook](experiments/flux2/colab_training.ipynb)). The v1 runs remain resumable but are no longer used.
- **Compared checkpoints visually and picked the best one per model.** For each model I rendered 3 benchmark prompts (one per group) × 3 seeds for the base model and each checkpoint, with every column starting from the same noise. I shared the picks and weights with the team in the shared Google Drive (see [LoRA weights](README.md#lora-weights)):

  | Adapter | Base model | Checkpoints trained | Recommended |
  |---|---|---|---|
  | SD 1.5 v2 | `stable-diffusion-v1-5` | 1,000–3,000 | **step 2,000** |
  | SDXL v2 | `stable-diffusion-xl-base-1.0` (1024 px) | 500–3,000 | **step 500** |
  | FLUX.2 Klein Base 4B v2 | `black-forest-labs/FLUX.2-klein-base-4B` | 250–1,500 | **step 1,000 at LoRA weight 0.5** (best compromise) |

  For SD 1.5 and SDXL, use the v2 adapters: they are better than v1.
- **Wrote the benchmark generator** ([experiments/diffusion/generate.py](experiments/diffusion/generate.py), [experiments/flux2/generate.py](experiments/flux2/generate.py)). It produces the 90 benchmark images per model with a JSON record for each. The guidance study used it unchanged. I also wrote an [SDXL adapter-strength sweep](experiments/diffusion/sweep_sdxl.sh).
- **Helped with the guidance study:** handed over the adapters so Alessio could start, generated part of the FLUX and Sana guidance images, and committed the AI rater's scores for several review packages.

### What we found

The SD 1.5 adapter was measured in Alessio's blind review ([guidance report](outputs/guidance/analysis-independent/report.md), sections 1 and 4):

- **The LoRA changes the look, not the content.** Emoji style rises from **2.1 to 3.5** out of 5. The adapter adds 1.5 to 1.8 points of style, much more than changing the guidance scale does (0.8).
- **It does not help prompt following.** SD 1.5 shows **34–41%** of the requested elements with or without the LoRA.
- **The guidance study used step 3,000, not the recommended 2,000.** The checkpoint comparison found 2,000 and 3,000 nearly identical from the same seed, so this should not change the conclusions.

From Michelangelo's checkpoint comparisons (9 images per condition, visual inspection, not scored):

- **v2 is cleaner than v1 on SD 1.5.** v2 at step 2,000 drew one subject on a white background in all 9 images. v1 often added a square frame, scattered shapes or a grey background. The safety checker falsely blacked out 6 of 36 v1 images and none of the v2 ones. v1 sometimes kept a little more of the prompt (a hat, the only smiling avocado), and neither version reliably got every detail.
- **SD 1.5 v2 learns the style by step 1,000** and is mostly settled by 2,000. At half strength (weight 0.5) the subjects stay closer to the prompt while keeping outlines and white backgrounds.
- **SDXL breaks if trained too long.** Steps 500 and 1,000 keep a single subject; step 500 stays closer to the base model's look and step 1,000 is flatter and more emoji-like. By step 2,000, 7 of 9 images are tiled patterns or loose fragments. Base SDXL already follows these prompts well.
- **FLUX.2 Klein never breaks, and learns the style by step 250.** All 54 images are one subject on white. The LoRA changes the drawing style, not the composition, but weakens expressions (fewer smiles than base). Halving the weight to 0.5 barely changes the look and makes the penguin sleepy in all three seeds. Base FLUX.2 is already strong. One caveat: base and LoRA rows encode the prompt slightly differently, which may explain part of the difference.
- **Data quality mattered more than settings.** The v1 adapters on the uncurated set were poor; the v2 data (curated images and richer captions) is what produced usable emoji style.
---

## Fatih: flow matching (Sana and FLUX.2 Klein)

**Question:** can flow-matching models be adapted to OpenMoji style on a laptop, and does it help?

### What I did

- **Built a separate full-collection dataset** ([datasets/](datasets/DATASET_REPORT.md)): all 4,495 OpenMoji images, nothing excluded, split **4,045 for training and 450 for validation** with related emojis kept together. A balanced **192-image pilot** subset is part of it.
- **Checked that training works on an Apple M4 Pro** (MPS, fp32). I fixed the training objective so it uses the flow-matching scheduler rather than the inference scheduler, then ran one-update smoke tests ([feasibility](sana-emoji/TRAINING_FEASIBILITY.md)).
- **Ran a 200-update pilot** on Sana 0.6B with the 192 images, including checks that training resumes exactly from a saved checkpoint ([pilot report](sana-emoji/pilot/PILOT_EXPERIMENT_REPORT.md), [stage 10](sana-emoji/pilot/STAGE_10_REPORT.md)).
- **Trained a full one-pass LoRA on Sana 0.6B** over all 4,045 training images: 4,045 updates in about **82 minutes**, peak memory about 12.5 GiB ([full report](sana-emoji/full_training/FULL_TRAINING_EXPERIMENT_REPORT.md)).
- **Trained two more adapters:** Sana 1.6B (200 updates on the 192 images, bundled in [sana-emoji/demo/weights/](sana-emoji/demo/)) and a small FLUX.2 Klein Base 4B pilot ([sana-emoji/pilot/klein/](sana-emoji/pilot/klein/README.md)): 32 updates on 32 images, using 8-bit MLX weights on Apple Silicon. This is separate from Michelangelo's full Klein adapter, which was trained with Diffusers for up to 1,500 updates on the curated v2 data.
- **Ran smaller studies:** how much picking the best of several images helps, and whether more descriptive captions help actions.
- **Built blind review packages** that a reviewer opens offline, plus a [scoring script](sana-emoji/full_training/benchmark/score_review.py). Alessio reused this format.

### What we found

From [experiment results](sana-emoji/experiment_results/README.md):

- **The full Sana 0.6B run learned the style.** Validation loss fell from **0.368 to 0.294** (−20%), with all 32 held-out cases improving. Most of the gain came by step 1,000. Images get bolder black outlines, flatter colors and simpler shapes.
- **The style costs some details.** Some faces and expressions disappear (the cheerful teapot loses its face by step 1,000), and complex scenes stay unresolved. The latest checkpoint is not best on everything; the team uses **step 1,000 at strength 0.35**.
- **Relationships stay hard.** With up to three tries per prompt, Sana 0.6B passed **19 of 30** prompts, but only **1 of 10** relationship prompts.
- **Better captions did not fix actions.** With either caption style, 8 of 12 actions were clear, the same as pretrained Sana.
- **Sana 1.6B vs 0.6B** (90 matched pairs): 1.6B made some expressions and actions clearer but dropped some details. It takes **8.1 s** per image against **3.8 s** for 0.6B.
- **FLUX.2 Klein pilot:** the pretrained model already showed interactions more clearly on several prompts; the 32-update pilot adapter strengthened outlines. It is slow on a Mac: **97 s** per image.

![Sana validation loss](sana-emoji/experiment_results/figures/sana_validation_loss.png)

### Not done

**Independent blind review of the three adapters is still pending.** The packages are built but not yet scored, so there is no scored winner. The findings above come from visual inspection, not human ratings.

---

## compositional guidance

**Question:** without retraining, can changing only the guidance make images follow prompts with several concepts better?

### What I did

- **Measured normal guidance (CFG) first.** I swept the guidance strength s = 3, 5, 7.5, 10 on SD 1.5, with and without Michelangelo's LoRA, over all 30 prompts. That is 720 images.
- **Implemented and tested split-prompt guidance.** The prompt is split into **A** (how the character looks or feels: *An angry cactus*) and **B** (what it does or wears: *A cactus wearing sunglasses*). The push is shared between them with weight w = 0.3, 0.5 or 0.7, keeping the total push the same.
- **Extended the test from SD 1.5 to FLUX and Sana** by writing samplers for both models.
- **Packaged 1,680 images into 7 blind review sets** of 240 images each and organised the scoring. I rated some sets myself and an AI rater (opus-5.5) rated the others; we both rated the same 60 images to check agreement.
- **Analysed the scores** ([analyze_scores.py](experiments/guidance/analyze_scores.py)) and wrote the [guidance report](outputs/guidance/analysis-independent/report.md).

### What we found

- **Splitting the prompt does not help. With every model and every split, images showed fewer of the requested elements than with normal CFG.** The loss is small for SD 1.5 (3–9 points out of 100) and large for FLUX and Sana (14–29 points). In FLUX and Sana, at least 16 of 20 prompts got worse with every split.
- **The half with the smaller share goes missing.** With w = 0.3 most emotions disappear (FLUX: 83% → 19%); with w = 0.7 most actions disappear (FLUX: 73% → 9%).
- **A stronger normal push helps SD 1.5 only at first:** elements present go from 29% at s = 3 to 37% at s = 5, then barely move (39% at s = 10). Style keeps improving.
- **The split prompt is about 1.5 times slower**, because the model makes three predictions per step instead of two.
- **Of our three hypotheses, one was confirmed** (stronger guidance helps base SD, and the LoRA changes style more than guidance does) **and two were rejected** (no split beat CFG, and nothing improved for emotions or second characters).

![Split prompt against CFG](outputs/guidance/analysis-independent/figures/split_vs_cfg.png)

### Not done

The **"sum" version**, which gives the full push to both A and B, may avoid the loss above. Those images exist for SD 1.5 but have not been rated. [REPORT_DRAFT.md](experiments/guidance/REPORT_DRAFT.md) is an earlier draft, replaced by the guidance report.

---

## The models side by side

From the guidance study, all with normal CFG and rated by the same AI rater ([guidance report](outputs/guidance/analysis-independent/report.md), sections 4 and 5):

| Model | Requested elements shown | Typical time per image |
|---|---|---|
| SD 1.5 | 34–41% | 8.9 s |
| SD 1.5 + LoRA (Michelangelo) | 34–41% | 9.3 s |
| FLUX (pretrained) | about 85–88% | about 92 s on a Mac |
| Sana (pretrained) | about 85–88% | about 4 s on a Mac |

![Four models with CFG](outputs/guidance/analysis-independent/figures/four_models.png)

**What this means overall:**

1. **The base model matters most for prompt following.** The newer flow-matching models (FLUX, Sana) show more than twice as much of what the prompt asks for as SD 1.5.
2. **A LoRA adds emoji style but not prompt following.** This held for SD 1.5 (measured), and for Sana and FLUX.2 Klein (visual inspection, with some details and expressions lost).
3. **Guidance tricks did not help.** Splitting the prompt made every model worse.
4. **Sana gives the best balance of quality and speed** on a laptop. FLUX is similar in quality but over 20 times slower.

## Limits

- **Few prompts.** With 20 or 30 prompts, small effects can go unnoticed.
- **One of the two raters is an AI.** On the same 60 images, the two raters agreed on 89% of the elements but only 65% on defects. Each comparison was scored by one rater, so the disagreement does not favour either side.
- **The adapters had different training budgets** and some ran on different hardware, so their comparison is not strictly fair. The same seed number does not give the same starting noise across models.
- **Not everything is scored yet.** Fatih's adapters and Michelangelo's SDXL and Klein adapters still need blind review.

## Where to find everything

| Member | Documents |
|---|---|
| Michelangelo | [experiments/diffusion/README.md](experiments/diffusion/README.md), [docs/dataset.md](docs/dataset.md), [ASSESSMENT.md](experiments/diffusion/ASSESSMENT.md), [TODO.md](experiments/diffusion/TODO.md) |
| Fatih | [experiment results](sana-emoji/experiment_results/README.md), [full training report](sana-emoji/full_training/FULL_TRAINING_EXPERIMENT_REPORT.md), [pilot report](sana-emoji/pilot/PILOT_EXPERIMENT_REPORT.md), [dataset report](datasets/DATASET_REPORT.md), [curated dataset report](datasets/CURATED_DATASET_REPORT.md) |
| Alessio | [guidance report](outputs/guidance/analysis-independent/report.md), [guidance README](experiments/guidance/README.md), [draft](experiments/guidance/REPORT_DRAFT.md) |
