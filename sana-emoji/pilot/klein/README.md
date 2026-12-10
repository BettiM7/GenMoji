# FLUX.2 Klein Base 4B

This experiment used MFLUX 0.24.0 and MLX 0.32.5 in a separate Python 3.13 environment on Apple Silicon. It used the 8-bit MLX weights from `mflux-community/flux-2-klein-base-4b-mflux-q8`, revision `eba2ef41e5ac332b91f845f297086b23925e683d`. Inference used 512×512, 28 flow-matching steps, and guidance 4.0.

| Script | Purpose |
| --- | --- |
| [run_klein.py](run_klein.py) | Pretrained comparison on the 10 relationship prompts at seeds 42 and 123. With the saved pilot adapter, use seed 42 to repeat the adapted comparison. |
| [prepare_training.py](prepare_training.py) | Verify and select 32 train-only OpenMoji examples. Generate machine-specific smoke and pilot configs from the local model snapshot. |
| [train_klein.py](train_klein.py), [verify_training.py](verify_training.py) | Run the one-update smoke test and bounded 32-update pilot. Verify the saved optimizer state and export the adapter. |
| [render_comparison.py](render_comparison.py), [pack_review.py](pack_review.py) | Create labeled comparisons for the owner and separate blinded packages for reviewers. |

All generated configs, images, checkpoints, and review packages live under `sana-emoji/pilot/runs/klein_base_4b_comparison/`. See the [measured results and review instructions](../../experiment_results/README.md) before sharing an artifact.
