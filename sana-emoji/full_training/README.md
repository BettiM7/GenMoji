# Full OpenMoji training and Sana evaluation

Start with the [experiment report](FULL_TRAINING_EXPERIMENT_REPORT.md) for the 4,045-update Sana 0.6B run, its checkpoints, and its held-out validation loss. The [shared results index](../experiment_results/README.md) provides the shorter project-wide summary.

| Location | Purpose |
| --- | --- |
| [full_config.yaml](full_config.yaml), [train_full.py](train_full.py) | Full-data configuration and resumable trainer |
| [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | Development prompts, held-out loss, and style review setup for the full run |
| [evaluate_full.py](evaluate_full.py), [verify_checkpoints.py](verify_checkpoints.py) | Development generations and checkpoint restoration checks |
| [adapter_probe/](adapter_probe/) | Development checks for LoRA strength and action wording |
| [benchmark/](benchmark/) | Frozen 30-prompt comparisons, candidate-batch analysis, and blind review scoring |

The **development evaluation** uses separate prompts to inspect model behavior. The **team benchmark** uses the prompts and seeds in [shared/](../../shared/) and is the basis for the cross-checkpoint results. Cached features, raw image grids, and checkpoints are local under `runs/`. Use the [preflight and reproduction instructions in the report](FULL_TRAINING_EXPERIMENT_REPORT.md#9-reproduction-and-output-index) when repeating the full run.
