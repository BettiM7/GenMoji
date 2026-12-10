# Sana LoRA pilot: stage 10

Completed exactly **10 cumulative optimizer updates** on MPS; paused for review before 50. No validation or evaluation images were used for training; no generated-image validation was run.

Run: `sana-emoji/pilot/runs/openmoji_continuous_rank4_v1`.
Configuration: `pilot_config_staged.yaml`, fixed maximum 200, retained milestones 10/50/100/200. Dataset: preserved 192 balanced pilot IDs in the full-collection manifests. Fresh rank-4/alpha-4 LoRA on the pinned pretrained Sana 600M checkpoint; no diagnostic adapters reused. Base weights, text encoder and VAE frozen. FP32 MPS, batch 1, AdamW lr 1e-4, gradient checkpointing and clipping 1.0. Objective unchanged: uniform FlowMatchEuler timestep sampling, unit-weight velocity MSE with target noise minus scaled VAE latent. Default MPS safety limits remained enabled and operator CPU fallback disabled.

## Results

- Average loss: **0.345806**; range 0.085639–0.944238.
- Mean synchronized training-step duration: **0.444 s**; total **4.444 s** for forward/backward/update, including gradient checks and parameter snapshots.
- End-to-end training process: **86.89 s**, including loading, ten-sample frozen-feature preprocessing and checkpoint I/O.
- Sampled peak MPS driver allocation: **12.46 GiB**. This is the process-wide 50ms sampled peak including frozen encoding, not a precise isolated training-step peak. Unified-memory counters overlap; do not add RSS.
- All per-step losses, gradients and updated parameters finite; nonzero gradient norms throughout. Changed tensors: 168 at initialization, then 336 each subsequent step, consistent with zero-initialized LoRA B matrices.
- No training errors or OOMs. Non-blocking warnings: torch_dtype deprecation, ignored Hub symlink argument, float32 casting advisories and macOS multiprocessing redirection note.

| Step | Image ID | Loss | Gradient norm | Step seconds |
| --- | --- | ---: | ---: | ---: |
| 1 | 1F9E9 | 0.085639 | 0.025924 | 0.776 |
| 2 | E342 | 0.280233 | 0.083088 | 0.405 |
| 3 | E142 | 0.372810 | 0.046384 | 0.415 |
| 4 | 1F3B0 | 0.112140 | 0.045985 | 0.406 |
| 5 | 1F693 | 0.542886 | 0.126076 | 0.408 |
| 6 | 1F4B8 | 0.786912 | 0.061548 | 0.405 |
| 7 | 1F62E-200D-1F4A8 | 0.086335 | 0.016719 | 0.413 |
| 8 | 1F471 | 0.944238 | 0.439656 | 0.397 |
| 9 | 26F8 | 0.152339 | 0.017377 | 0.410 |
| 10 | 1F44A | 0.094531 | 0.017460 | 0.410 |

Ten different samples/timesteps are insufficient to claim loss convergence or improved image quality. The step-8 loss spike remained finite with finite gradients; it is not by itself evidence of divergence. Review later milestones before drawing quality conclusions.

## Resume verification

`checkpoints/step_000010/` contains the adapter, AdamW state, completed step, explicit data position and next sample ID, CPU/MPS RNG states, independent CPU noise-generator state, metrics and hashes. Optimizer state counters were independently checked: all are at step 10. Checkpoint hashes passed.

A separate MPS process restored the adapter with exact tensor equality, the optimizer state with recursive tensor/value equality, and all three RNG states with exact equality, then exited **without a forward pass or optimizer update**. Saved data position is 10 (epoch 0, next offset 10); the next image is `1FAD2` (olive). All ten observed sample IDs match the deterministic shuffled sequence. No training/validation overlap was found. This verifies state restoration, not a bitwise comparison of future uninterrupted-versus-resumed gradients; backend reproducibility limits still apply.

`loss.jsonl` has exactly ten entries. Only the completed step-10 checkpoint remains after rolling-checkpoint cleanup. No in-flight update or running lock remains. Protected baseline, shared prompts and feasibility artifact hashes are unchanged. The raw log, summary JSON, restored-state report and frozen trainer/config snapshots are in the run folder.

## Continuing after review

Do not change max_steps or the run configuration between stages. Changing only the cumulative CLI stop target preserves the fingerprint and optimizer trajectory. Later stages must use this same output and **--resume**, never a new pretrained initialization.

After explicit authorization for step 50, the continuation command would be:

```bash
sana-emoji/.venv/bin/python sana-emoji/pilot/train_pilot.py \
  --config sana-emoji/pilot/pilot_config_staged.yaml \
  --resume --stop-at 50 --train
```

That command has **not** been run. A repeated step-10 command with --resume --stop-at 10 performs no further updates. `--resume --verify-resume --stop-at 10` restores and checks the state without training. Keep the trainer/config/package versions stable; source/config/data/package fingerprints intentionally block incompatible resumes. Feature caching now covers only samples needed for the authorized stage; future stages extend it before restoring training RNG. Loss/optimizer settings and sample sequence are unchanged by that optimization.
