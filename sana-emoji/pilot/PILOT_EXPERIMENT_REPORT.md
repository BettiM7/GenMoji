# Sana 600M LoRA pilot experiment — 200 cumulative updates

**Completed on flow_matching: exactly 190 new optimizer updates, from step 10 to step 200.** The earlier ten updates were not repeated. This is one logical resumable run over the same 192-image balanced pilot, not full-dataset training. No merge, commit, push, architecture change, hyperparameter change or final-benchmark modification occurred.

## Run and method

Run directory: `sana-emoji/pilot/runs/openmoji_continuous_rank4_v1/`.

The frozen `pilot_config_staged.yaml` and trainer fingerprint matched the step-10 run before resuming. The continuation used:

```bash
sana-emoji/.venv/bin/python sana-emoji/pilot/train_pilot.py \
  --config sana-emoji/pilot/pilot_config_staged.yaml \
  --resume --stop-at 200 --train
```

Same pinned Sana_600M_512px_diffusers revision, rank 4/alpha 4, frozen base transformer/text encoder/VAE, fp32 MPS, batch 1, AdamW lr 1e-4, norm clipping 1.0 and gradient checkpointing. The validated objective remained explicit FlowMatchEuler uniform timestep sampling, unit-weight velocity MSE, target noise minus scaled VAE latent. The inference scheduler was not used for training. CPU operator fallback stayed disabled and no MPS memory watermarks were modified.

Step 11 consumed the expected olive sample (`1FAD2`). The complete sample sequence was checked against the deterministic step-indexed shuffle: 192 unique images in the first epoch, then eight examples from the next epoch. No validation images entered training. Preprocessing cached only the remaining required pilot examples before restoring saved training RNG states.

## Measured training results

| Cumulative interval | Updates | Mean loss | Median loss | Loss min–max | Mean step seconds |
| --- | ---: | ---: | ---: | --- | ---: |
| 1-10 | 10 | 0.345806 | 0.216286 | 0.085639–0.944238 | 0.4444 |
| 11-50 | 40 | 0.196118 | 0.131999 | 0.055427–0.820106 | 0.4037 |
| 51-100 | 50 | 0.330362 | 0.138590 | 0.042374–1.356225 | 0.4021 |
| 101-200 | 100 | 0.315199 | 0.159263 | 0.040888–1.874052 | 0.4049 |
| 1-200 | 200 | 0.296704 | 0.150818 | 0.040888–1.874052 | 0.4059 |

All 200 logged losses, gradients and updated LoRA parameters were finite. Every step had nonzero gradients and changed adapter weights. Maximum recorded pre-clipping gradient norm: **0.848187**. No gradient norm reached the 1.0 clipping threshold. No training exceptions or OOMs occurred.

- Continuation end-to-end runtime: **256.09 s**, including loading, frozen feature preprocessing and per-update checkpoint I/O.
- Additional 190 forward/backward/update steps: **76.74 s**.
- Combined two-stage training-process runtime: **342.98 s**; total synchronized training-step time across all 200 steps: **81.19 s**.
- Sampled process-wide peak MPS driver allocation: **12.46 GiB**, sampled every 50 ms, including encoder preprocessing. This is a sampled lower bound on transient peak, not isolated training memory or unique total unified memory; do not add RSS.

Training loss is stochastic across different images and sigmas. The trailing mean fluctuates and does **not** show a sustained monotonic decrease: the mean at 11–50 is lower than later intervals. This is neither evidence of convergence nor by itself evidence of degradation. There is no held-out denoising-loss curve in this experiment.

Standalone curves: [PNG](runs/openmoji_continuous_rank4_v1/experiment_records/training_curves.png) and [SVG](runs/openmoji_continuous_rank4_v1/experiment_records/training_curves.svg). They show raw loss, trailing ten-step mean, pre-clipping gradient norm and step duration. Underlying metrics: loss.jsonl, experiment_records/training_metrics.csv and interval_statistics.json.

## Checkpoints, integrity and resume

The following directories are retained, each containing adapter safetensors, trusted local PyTorch optimizer/RNG state, per-step metrics and SHA-256 checksums:

- `checkpoints/step_000010/`
- `checkpoints/step_000050/`
- `checkpoints/step_000100/`
- `checkpoints/step_000200/`

The step-10 state and its existing verification/report artifacts were preserved byte-for-byte. All checkpoint hashes passed; each checkpoint's global step, AdamW parameter step counters and explicit data position equal its checkpoint number. The saved next sample agrees with the deterministic shuffled sequence.

After training, a separate process actually restored checkpoints 50, 100 and 200 onto MPS. Adapter tensors, optimizer state and CPU/MPS/noise-generator RNG states matched exactly, with **zero forward/backward passes or optimizer updates** in verification. Saved next samples: step 50 → `1F3AD`; step 100 → `1F407`; step 200 → `1F64E`. The existing stage-10 verification had already passed the same restoration checks. This verifies saved-state restoration, not bitwise future-gradient equality across devices/library versions.

The log contains exactly steps 1–200, each once. No incomplete-update marker or running lock remains. The completed run will not take further updates when invoked with the same 200-step target. Training script, configuration and manifests still match the run fingerprint. Checkpoint 200 is a resumable end state; extending beyond the deliberately hard-capped pilot budget requires separate authorization and an explicit continuation design, not restarting from pretrained Sana.

## Controlled development generation

Six prompts were fixed in a separate development script before inspecting generated comparisons: two simple concepts, two attribute prompts, and two compositions. Exact prompt text and settings are saved in development_comparison/development_prompts.json. No prompt is an exact shared benchmark prompt; no development image or prompt was added to training. Basic subject overlap with training concepts is expected, so these are not guaranteed unseen-concept tests.

Generated **30 images**: six prompts × pretrained step 0 and LoRA steps 10/50/100/200. Every image uses 512×512 RGB, **20 inference steps, CFG 4.5, seed 42**, identical prompt text and **the exact same float32 initial latent noise tensor**. Its SHA-256 is recorded in every sidecar, and the tensor is saved as initial_noise_seed42.pt. The original model inference scheduler is used identically across all five cases. Adapter scale is 1 (alpha/rank = 1). Loaded adapter state tensors were checked against each saved checkpoint before generation.

All comparison inference uses fp32 consistently. This freshly generated step-0 control is separate from the archived fp16-transformer pretrained benchmark; it is not a pixel reproduction of that older benchmark. Frozen text embeddings were encoded once per development prompt on MPS and reused across cases; the text encoder was then released before transformer/VAE inference to limit memory. Adapters were unloaded between cases without fusing into base weights. No inference settings were swept.

Every image/sidecar passed resolution, format, hash and inference-setting validation; all 30 sidecars have the same initial-noise hash. Mean synchronized per-image inference time: **3.624 s, excluding caption preprocessing and saving. Each output lives under development_comparison/step_000000/, step_000010/, step_000050/, step_000100/ or step_000200/.

[All-checkpoint contact sheet](runs/openmoji_continuous_rank4_v1/development_comparison/all_checkpoints_contact_sheet.png). Full-resolution side-by-side strips: dev_01_comparison.png through dev_06_comparison.png in the same directory.

## Subjective visual observations — not scored quality measurements

| Development prompt | Visual inspection across checkpoints |
| --- | --- |
| Smiling pear | Recognizable smiling pear and clean outline already present at step 0; only small contour/color changes through 200. No clear quality gain. |
| Cheerful teapot | Cheerful face, orange pot and outline remain consistent. Small shading/shape changes, without a compelling checkpoint preference. |
| Sleepy red panda with blue scarf | Scarf and sleepy expression remain recognizable. Fine contour/fur details vary slightly; no clear movement toward a more minimal OpenMoji style. |
| Worried purple suitcase with yellow boots | Purple case and yellow boots persist, but a worried facial expression is absent throughout. Adaptation does not visibly solve that attribute failure. |
| Fox handing blue balloon to smiling turtle | Both animals and balloon are present at all checkpoints; actual handing-over remains ambiguous. Minor pose/contour changes do not establish improved relationship adherence. |
| Toaster reading map beside green bicycle | Map and bicycle dominate; the toaster/reading relationship remains poorly resolved. The map becomes larger/changes layout by step 200, without a clear compositional improvement. |

Across these six seed-42 examples, images are mostly similar from 0 to 200. No obvious global style collapse or catastrophic loss of basic subjects was seen, but compositional failures persist. These observations are by one unblinded visual reviewer, not human-rater agreement or a benchmark score.

As a measured change check, mean absolute RGB pixel differences from the paired step-0 images (0–255 scale) were approximately 0.50 at step 10, 1.57 at 50, 2.70 at 100 and 4.72 at 200. These values confirm increasing output changes under fixed noise; **they are not image-quality metrics**. Per-prompt values are in development_comparison/pixel_change.json.

## Overfitting, limitations and decision

Only about 1.04 passes over 192 images were completed. This experiment does not measure memorization, train-versus-validation denoising gaps or multiple-seed output diversity; no claim that overfitting is absent is supported. Minor changes in layout and unresolved attributes may reflect weak adaptation, limited examples or the pretrained model's compositional limitations rather than overfitting. Six development prompts at one seed cannot distinguish those explanations.

**Recommendation: the pilot validates technical readiness for a further bounded experiment, but does not yet establish a quality benefit that justifies a large full-dataset training job.** Before committing that budget, review/score these fixed comparisons for style and adherence and add a held-out validation measure. Choose any future full-data run and budget explicitly, accounting for its people/variant-heavy distribution and roughly 10.5 GiB of fp32 frozen-feature disk cache. Do not silently increase rank, LR or step count in this completed run. Full-dataset training was not started.

## Technical issues, dependencies and preservation

No training/restore errors occurred. Non-blocking loader warnings included torch_dtype deprecation, ignored local_dir_use_symlinks, float32 casting advisories and macOS multiprocessing-redirection support.

The first development-generation attempt failed before saving any images: precomputed negative_prompt_embeds conflicted with Diffusers' default empty-string negative_prompt argument. Passing negative_prompt=None while reusing the already-encoded empty unconditional embedding fixed this. The retry produced all 30 images. Both the failed and successful logs are retained; no extra optimizer updates resulted.

Matplotlib and its plotting dependencies were installed only into pilot/plot_vendor with --no-deps; the trainer never imports that directory. Training package versions, script and configuration remained unchanged. Exact plotting versions are in experiment_records/plot_environment.json. No training dependencies were upgraded.

All 124 protected files matched their pre-continuation hashes, including baseline images, shared prompts, feasibility results, dataset manifests, stage-10 checkpoint/report, trainer and run configuration. Existing local Git exclusions hide new untracked pilot files; no staging, commits, merges or pushes were performed.

## Output index

All run-relative paths below are under sana-emoji/pilot/runs/openmoji_continuous_rank4_v1/:

- checkpoints/step_000010/, step_000050/, step_000100/, step_000200/: resumable checkpoints.
- loss.jsonl and experiment_records/training_metrics.csv: all 200 per-step measurements.
- experiment_records/interval_statistics.json: interval means, medians, ranges, gradient/timing/memory statistics.
- experiment_records/training_curves.png and training_curves.svg: standalone plots.
- continuation_resume_checks.json: actual no-update MPS restorations for steps 50/100/200.
- experiment_records/completion_checks.json and pilot_summary.json: final measured/accounting checks.
- stage_000200.json and complete.json: completed global-step markers.
- development_comparison/development_prompts.json, all_image_metadata.json, initial_noise_seed42.pt and pixel_change.json: fixed development settings and measured output-change records.
- development_comparison/all_checkpoints_contact_sheet.png and dev_01_comparison.png through dev_06_comparison.png: labeled comparisons.
- development_comparison/step_000000/, step_000010/, step_000050/, step_000100/, step_000200/: six images and six sidecars per condition.

Scripts: pilot/development/verify_checkpoint_states.py, evaluate_checkpoints.py and plot_training.py. Console logs: pilot/continuation_10_to_200.log, continuation_verify.log, development_comparison.log (initial API error), development_comparison_retry.log (successful retry) and plot_metrics.log.
