# Full Sana LoRA training experiment report

**Verified outcome: one fresh full-dataset experiment completed exactly 4,045 optimizer updates (one pass over 4,045 training IDs).** This run did not continue from the 192-image pilot. It retained the original pretrained reference and adapters/training states at 1,000, 2,000, 3,000 and 4,045. No second epoch or sampling ablation was run.

The fixed 32-example held-out flow-matching loss decreased from **0.367661** to **0.294444** (**19.91%**). All 32 fixed cases had lower loss at the final checkpoint. This is a numerical velocity-objective result, **not a style score**. Unblinded visual inspection shows a clear shift toward heavier black outlines, flatter fills and simpler icon geometry, alongside losses in some requested details and unresolved compositions. Structured human scores have **not** been collected; blank review worksheets are provided.

## 1. Settings and preservation

Run directory: `sana-emoji/full_training/runs/openmoji_full_rank4_epoch1_v1/`.
Configuration: `full_config.yaml`. Trainer: `train_full.py`, copied/adapted from the frozen validated pilot implementation without editing the pilot source. Fingerprints bind full config, training/validation manifests, held-out selection, protocol JSON, trainer source and recorded package versions.

| Setting | Actual value |
| --- | --- |
| Base checkpoint | Efficient-Large-Model/Sana_600M_512px_diffusers |
| Pinned revision | 83d7a190bfd1fd070570a793d2dab5c7a3231b9d |
| Checkpoint files | Existing cached fp16 variant, loaded/computed in float32 |
| Initialization | Original pretrained base + fresh Gaussian-initialized rank-4 LoRA; no pilot adapter/optimizer reuse |
| Device / precision | Apple M4 Pro, MPS / fp32; default memory safety limits; operator CPU fallback disabled |
| Resolution | 512×512 RGB; existing white-composited, aspect-preserving processed images |
| Dataset | OpenMoji 17.0.0, existing full split: 4,045 training / 450 validation |
| Trainable weights | Only transformer LoRA adapters, rank 4, alpha 4, scale 1 |
| Targets | to_q / to_k / to_v in self- and cross-attention across all 28 transformer blocks |
| Frozen components | Base transformer, text encoder and AutoencoderDC VAE |
| Batch / gradient accumulation | 1 / 1 |
| Optimizer | AdamW, lr 1e-4, betas (0.9,0.999), eps 1e-8, weight decay 1e-4, foreach=False |
| Gradient checkpointing / clipping | Enabled / global norm 1.0 |
| LR schedule | Constant; no warmup or within-run adjustment |
| Augmentation | None; no crop/flip augmentation |
| Budget | Exactly 4,045 updates, one epoch, no early quality-based stopping |
| Seed / ordering | Initialization 42; deterministic random.Random(42) permutation; dedicated CPU training-noise generator 42; global training RNG 43 |

The sampler and logged IDs were independently checked: every training ID occurs exactly once, with no validation IDs. A full collection includes legitimate variants and duplicate designs, so unique IDs are not equivalent to independent visual designs. Training/validation split groups remain the preexisting ones. No dataset manifest, source image, shared evaluation prompt/configuration, archived baseline, feasibility result or pilot/checkpoint was changed. **11,833 protected file hashes passed.** All work remained on flow_matching; no main edits, switches, merges, commits or pushes occurred.

## 2. Training objective and loading behavior

The validated corrected objective was preserved. Explicitly load **FlowMatchEulerDiscreteScheduler** from the pinned scheduler subfolder for training; do not use the checkpoint's DPMSolver inference schedule as a training schedule. Sample a training index uniformly, retrieve its matching timestep/sigma, assert sigma in [0,1], and use:

```text
x = VAE.encode(image).latent * VAE.config.scaling_factor
x_s = (1 - sigma) * x + sigma * noise
target = noise - x
loss = mean((transformer(x_s, timestep, caption) - target)^2)
```

The `none` weighting scheme supplies unit weights. Frozen encoders run under no_grad on MPS; all trainable gradient tensors must exist and be finite, at least one must be nonzero, updated weights must stay finite, and some adapter weights must change after every update. Non-finite values, OOMs or critical errors abort rather than changing hyperparameters or silently falling back to CPU.

For memory control, frozen text features are cached first, then the text encoder is released. VAE latents follow, then the VAE is released before transformer training. 192 matching frozen feature files from the pilot were copied byte-for-byte to avoid redundant encoding; record equality and the same pinned frozen components/settings were checked. These are **features, not trained weights or optimizer state**. The remaining examples were encoded fresh. The run has 4,077 complete feature files: 4,045 train plus 32 held-out evaluation examples; approximately 11 GiB disk. No new model weights or training dependencies were downloaded/upgraded.

Environment remained Python 3.14.4 ARM64, PyTorch 2.15.0, Diffusers 0.43.0, Transformers 5.23.0, Accelerate 1.16.0 and isolated PEFT 0.21.3, as in the working pilot. Plotting reuses the pilot's isolated Matplotlib packages; those packages are not imported by training.

## 3. Evaluation fixed before optimizer updates

The evaluation protocol, six development prompts, 32-example selection, real reference sheet and human-review worksheet were prepared during setup, before the first optimizer update. Definitions and hashes are in evaluation_protocol.json, EVALUATION_PROTOCOL.md, evaluation_pretraining_hashes.json, development_prompts.json and validation_selection.json/jsonl.

### Numerical held-out evaluation

Select 32 images from the existing 450 validation examples using deterministic category round-robin/SHA ordering, with distinct split families and no training-family overlap. This coverage-oriented subset is **not** the entire validation set or a frequency-weighted estimate of the people/variant-heavy full collection.

Each selected example uses one fixed uniformly sampled training index (CPU generator seed 1729+selection index), and fixed Gaussian noise (independent CPU generator seed 101729+selection index). Image, caption, latent, noise and timestep are reused at every checkpoint. Evaluate mean velocity MSE under model.eval/no_grad at 0/1000/2000/3000/4045. Preserve and restore CPU/MPS RNG around evaluation; the training noise generator is not consumed. Validation does not alter optimizer weights, LR or the epoch budget.

Per-image losses, IDs, timesteps and sigmas are retained in validation/step_*.json. All checkpoint evaluations were checked to use the same 32 IDs/timesteps/sigmas. Exact per-example seeds are enumerated in validation_seed_schedule.json. This is a finite fixed Monte Carlo test; do not infer population uncertainty or image quality from it alone.

### Development image generation

Six fixed prompts inherited from the separate pilot development set span simple concepts, attributes and complex compositions. They are not exact prompts from the frozen 30-prompt team benchmark. The set was already inspected during the pilot, so it is a development set, not an untouched final test. No development prompt was added to training captions.

Generate each prompt at 512×512, **20 inference steps**, **CFG 4.5**, **seed 42**, fp32, and the identical explicit initial latent-noise tensor at every checkpoint. All 30 sidecars contain the same noise hash, `eb3b1325e43b7ede031cdb8601286bd824371f92a6fe6e910bee8f901392effa`. Same original inference scheduler, frozen embeddings and VAE across conditions; adapter scale 1; loaded adapter tensors checked against saved files. Caption embeddings are precomputed once on MPS and the text encoder released to limit inference memory.

This fresh fp32 step-0 control is separate from the older fp16-transformer archived baseline. The archived baseline remains unchanged. No sampling parameters were varied. Development strings retain the pilot's flat-vector style phrase rather than switching to an OpenMoji-specific trigger after seeing results; this constrains interpretation of style transfer under other prompt wording.

### Human rubric and references

Real reference sheet: openmoji_style_references.png, with the fixed 32 source IDs/authors/URLs/checksums in validation_selection.json and preserved CC BY-SA license/attribution. References are examples of the target visual language, not pixel reconstruction targets for novel prompts.

Score separately, each on an anchored 1–5 scale: (a) outline consistency/boldness/cleanliness, (b) flat colors and simple shapes, (c) isolated icon readability. 1 denotes photographic/complex/inconsistent or cluttered construction; 3 partially matches the reference style; 5 closely matches the reference visual language. Score required objects, attributes and actions/relations separately as present=1, absent/incorrect=0, uncertain=NA; mere co-presence does not establish an interaction. Record artifacts and notes. Use at least two raters and report disagreement where feasible.

Blank sheets human_review/worksheet.csv and adherence_worksheet.csv cover all 30 generated cases. Randomized checkpoint-blind image IDs R01–R30 are supplied in that directory, with the separate human_review_key.json kept outside the scoring worksheet. These individual images avoid step labels, unlike the diagnostic side-by-side contact sheet. **No human ratings or numerical style scores were invented.** No validated automatic style metric was available, so no FID/CLIP-style score is asserted.

## 4. Measured training and validation results

| Training interval | Updates | Mean loss | Median | Min–max | Mean step seconds |
| --- | ---: | ---: | ---: | --- | ---: |
| 1-1000 | 1000 | 0.275677 | 0.146452 | 0.015012–1.689936 | 0.4061 |
| 1001-2000 | 1000 | 0.255489 | 0.132551 | 0.014368–1.824078 | 0.4052 |
| 2001-3000 | 1000 | 0.247347 | 0.143832 | 0.015077–1.603312 | 0.4045 |
| 3001-4045 | 1045 | 0.260696 | 0.134327 | 0.013421–1.826421 | 0.4049 |
| 1-4045 | 4045 | 0.259812 | 0.138998 | 0.013421–1.826421 | 0.4052 |

| Checkpoint | Fixed held-out mean loss | Reduction vs pretrained | Improved fixed cases |
| --- | ---: | ---: | ---: |
| 0 | 0.367661 | 0.00% | 0/32 |
| 1000 | 0.314218 | 14.54% | 31/32 |
| 2000 | 0.300819 | 18.18% | 32/32 |
| 3000 | 0.298262 | 18.88% | 32/32 |
| 4045 | 0.294444 | 19.91% | 32/32 |

Training-loss intervals use different images and noise levels, so their means are not matched comparisons. The later stochastic training interval is higher than the preceding one, while the fixed held-out metric continues to decrease. A direct train-vs-validation loss-gap interpretation would therefore be inappropriate here. Largest held-out reduction occurs by 1,000; later gains are smaller.

- Mean synchronized training-step duration: **0.4052 s**; sum **1638.97 s** (about 27.32 minutes).
- Training-function wall runtime: **4943.79 s** (about **82.40 minutes**), including model loading, frozen-feature preprocessing, inline held-out evaluation and checkpoint/verification overhead. Imports and preflight dataset checks precede this timer. The difference from summed step time combines these costs; they were not separately instrumented and should not be labeled entirely as preprocessing.
- Sampled process-wide peak MPS driver allocation: **12.46 GiB**. Sampled peak live allocation: **9.96 GiB**. Sampling every 50ms can miss brief peaks; driver/live/RSS overlap under unified memory and must not be added.
- All losses, gradients and updated weights finite. **18 updates** exceeded the existing pre-clipping norm threshold of 1.0 and were clipped. Largest pre-clipping norm **8.847028**, at step 2369 (1F9DF-200D-2640-FE0F); its loss was finite (0.271758). No numerical/OOM failure occurred and no emergency hyperparameter adjustment was made.
- Mean development pipeline inference time: **3.610 s/image**, excluding caption preprocessing and saving. Per-image metadata records driver allocation at save time; that snapshot is not an inference peak measurement.

Training plots: [PNG](runs/openmoji_full_rank4_epoch1_v1/experiment_records/training_curves.png), [SVG](runs/openmoji_full_rank4_epoch1_v1/experiment_records/training_curves.svg). Fixed validation plot: [PNG](runs/openmoji_full_rank4_epoch1_v1/experiment_records/validation_loss.png), [SVG](runs/openmoji_full_rank4_epoch1_v1/experiment_records/validation_loss.svg).

## 5. Checkpoints and faithful state restoration

Retained reference/checkpoints:

- checkpoints/step_000000/reference.json — pinned original pretrained model; no adapter required.
- checkpoints/step_001000/
- checkpoints/step_002000/
- checkpoints/step_003000/
- checkpoints/step_004045/

Every trained checkpoint contains adapter safetensors, AdamW state, completed global step, explicit data position/next sample, CPU RNG, MPS RNG and independent CPU noise-generator state, metrics and file hashes. Every update was committed atomically as a rolling checkpoint; only latest plus requested milestones were retained. An exclusive lock prevents concurrent writers and an in-flight marker prevents silently repeating an ambiguous uncommitted optimizer update after failure.

All checkpoint hashes and step counters passed. In a separate post-training MPS process, each of the four adapters and optimizer states was actually restored and recursively compared exactly with the saved values; all RNG states and next sample positions also matched. These checks performed **zero forward/backward passes or optimizer updates**. Actual results are in checkpoint_resume_checks.json. This is saved-state fidelity, not a guarantee of bitwise future gradients after a hardware/library change.

The log contains exactly steps 1–4045 once each, and all 4,045 IDs match the deterministic one-epoch permutation. The end-state marker is complete.json; no running lock or in-flight update remains. Retrying the same completed budget will not perform another update. Source/config/package fingerprints reject incompatible resumes. Extending to another epoch is not part of this experiment.

## 6. Subjective visual assessment — not human scores

[All checkpoint comparison sheet](runs/openmoji_full_rank4_epoch1_v1/development_comparison/all_checkpoints_contact_sheet.png). Columns are pretrained, 1,000, 2,000, 3,000 and 4,045. Full-size per-prompt strips dev_01_comparison.png through dev_06_comparison.png accompany it.

| Prompt | Observed changes and remaining failures |
| --- | --- |
| Smiling pear | The brown/soft contour becomes bold black, colors flatten and face construction simplifies. The smile persists; by 4,045 the eye dots disappear. This is a strong icon-style shift with loss of facial detail, not uniform improvement. |
| Cheerful teapot | Shape becomes simpler with much heavier black outlines and flatter fills, resembling the reference visual language more closely. The cheerful face disappears already by 1,000 and does not return: style transfer costs a requested expression. |
| Sleepy red panda, blue scarf | Fur/contours become more geometric and scarf details simplify; blue scarf and recognizable animal persist. The expression changes from closed sleepy eyes toward a more stern/narrow-eyed face. Outline similarity improves subjectively, while sleepiness is less clear. |
| Worried purple suitcase, yellow boots | Suitcase geometry and colors become flatter/cleaner, but the worried expression remains absent at all checkpoints. The plural boots reduce toward a single simplified boot-like shape at later checkpoints. Object/color adherence is stronger than emotional/relational adherence. |
| Fox handing blue balloon to smiling turtle | Bold black outlines and simple colors emerge clearly. Fox, turtle and blue balloon remain visible. The handover is still ambiguous; the fox appears to hold the balloon rather than transfer it. No clear relationship improvement is established. |
| Toaster reading map beside green bicycle | Graphics become strongly simplified/outlined, but toaster identity and reading action remain poorly resolved. Some later bicycle/map structures look fused or malformed, especially around 3,000. Simplifying the image does not solve composition. |

These are unblinded assistant visual observations of six seed-42 cases, **not collected human ratings**. They support the hypothesis of OpenMoji-like style adaptation, not a statistically validated style-quality gain. Several changes are already strong at 1,000; the latest checkpoint is not uniformly best for detail or adherence. The real-reference sheet and blank randomized worksheet are provided for independent review rather than converting these impressions into fabricated scores.

## 7. Overfitting and interpretation

Verified: the fixed held-out velocity objective improves at every saved milestone and all 32 selected cases improve by the final checkpoint. There is no aggregate held-out-loss reversal in this particular test.

Not verified: absence of overfitting or memorization, whole-validation-set performance, multi-seed diversity, final 30-prompt benchmark scores, or statistically superior human style/adherence scores. Only 32 category-coverage-oriented families and one noise/timestep realization each were evaluated numerically; the broader 450-image split was not exhaustively loss-evaluated. Six development prompts were previously used during the pilot and cannot serve as an untouched final test.

Possible over-specialization/degradation signals include disappearing facial details/expressions, reduced boot multiplicity and malformed map/bicycle geometry. These could reflect domain/style bias or prompt-following tradeoffs rather than memorization; the experiment cannot distinguish the causes. The full collection's many people/skin-tone variants and repeated designs also give unequal visual-frequency weighting despite one pass per ID.

**Conclusion:** this first full-data LoRA run establishes reproducible local one-epoch adaptation and a visible shift toward the target graphic language. Numerical held-out improvement does not make step 4,045 the best generation checkpoint automatically. The next useful action is to complete blinded human review of early versus late checkpoints and check adherence tradeoffs—not automatically add epochs, increase rank/LR, or start sampling sweeps. No further training or ablations were started.

## 8. Technical notes and limitations

No critical training, restoration or generation errors occurred. Expected non-blocking warnings included torch_dtype deprecation, ignored local_dir_use_symlinks, float32 casting advisories and macOS multiprocessing redirect support.

The full config retains an unused legacy validation.samples=4 metadata field from the pilot. Actual evaluation sizes are fixed by validation_loss_manifest (32) and development_prompts.json (6), which the executed scripts use; this unused field did not control this experiment. The original hashed protocol JSON also has a shorthand noise-seed description that omitted the 100000 offset. The executable trainer, Markdown protocol and seed clarification/map recorded before optimizer updates correctly use 101729+index. The immutable original was retained for fingerprint consistency; no actual seed or method changed mid-run. See EVALUATION_SEED_CLARIFICATION.md and validation_seed_schedule.json for exact values.

Default MPS memory limits stayed intact; no CPU operator fallback, mixed precision, 8-bit optimizer or CUDA-only optimization was enabled. CPU activity was limited to image preprocessing, random-noise generation, checkpoint staging/serialization and plotting; neural model computation was on MPS. Memory/runtime here describe this hardware/software/configuration, not a cross-architecture efficiency claim.

## 9. Reproduction and output index

Preparation/definitions: full_config.yaml, train_full.py, evaluation_protocol.json, EVALUATION_PROTOCOL.md, validation_selection.json/jsonl, validation_seed_schedule.json, development_prompts.json, openmoji_style_references.png and its license/attribution. All are under sana-emoji/full_training/; no training input was changed.

Executed initial training command:

```bash
sana-emoji/.venv/bin/python sana-emoji/full_training/train_full.py --train
```

For interrupted runs, use the same command plus --resume after inspecting locks/in-flight markers. The trainer automatically chooses the latest valid committed state; do not erase the marker to repeat an uncertain update. Checkpoint optimizer files are trusted local PyTorch pickle files; do not load arbitrary third-party .pt files. A completed 4,045-step run stays complete.

Post-training scripts: verify_checkpoints.py, evaluate_full.py, plot_full.py, summarize_full.py. The evaluator explicitly reuses the same initial noise and adapters without fusing into base weights. No training is performed by those scripts.

Run-relative outputs under **runs/openmoji_full_rank4_epoch1_v1/**:

- checkpoints/step_000000/, step_001000/, step_002000/, step_003000/, step_004045/.
- run.json, complete.json, stage_004045.json: configuration fingerprint and completion/runtime records.
- loss.jsonl: all 4,045 per-step losses, gradient norms, timings, sampled memory peaks, sample IDs and examples_seen/epoch_fraction progress.
- feature_cache/: 4,077 frozen feature files (train plus held-out loss subset), about 11 GiB.
- validation/step_000000.json through step_004045.json: five complete 32-case numerical evaluations.
- checkpoint_resume_checks.json: actual no-update MPS restorations.
- experiment_records/training_metrics.csv, interval_statistics.json, paired_validation_comparison.json, full_summary.json.
- experiment_records/training_curves.png/.svg and validation_loss.png/.svg.
- development_comparison/development_prompts.json and initial_noise_seed42.pt.
- development_comparison/step_000000/, step_001000/, step_002000/, step_003000/, step_004045/: six image/metadata pairs each, **30 total**.
- development_comparison/all_checkpoints_contact_sheet.png and dev_01_comparison.png through dev_06_comparison.png.
- human_review/: blinded R01–R30 images, worksheet.csv, adherence_worksheet.csv, real_openmoji_references.png and source license/attribution. The answer key remains human_review_key.json in the full_training root, outside the scoring directory.

Console logs in full_training/: training.log, verification.log, generation.log, plots.log and summary.log. Source/data preservation: preservation_hashes.json verifies all 11,833 protected files unchanged. New files remain local; existing .git/info/exclude rules hide new files under sana-emoji/ from ordinary untracked status. No automatic staging or push was performed.
