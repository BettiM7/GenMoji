# OpenMoji data

| Location | Purpose |
| --- | --- |
| [openmoji-17.0.0-full/](openmoji-17.0.0-full/) | Main dataset. 4,495 valid images, with 4,045 for training and 450 for validation. Use the train-only 192-image pilot manifest for a small run. |
| [openmoji-17.0.0/](openmoji-17.0.0/) | Original curated build, retained for historical runs. Its split differs from the full collection split. |
| [tools/](tools/) | Deterministic preparation and validation scripts for both builds. |

Start with the [full data report](DATASET_REPORT.md) for selection rules, split design, provenance, and licensing. The [curated report](CURATED_DATASET_REPORT.md) documents the earlier build. For a curated experiment under the full split, use the `curated_*.jsonl` manifests under the full dataset root.

From the repository root, with the [project Python environment](../sana-emoji/README.md#setup) available:

```bash
sana-emoji/.venv/bin/python datasets/tools/prepare_openmoji_full.py --download
sana-emoji/.venv/bin/python datasets/tools/prepare_openmoji_full.py --validate-only
```

The full builder reuses the versioned OpenMoji metadata, license, and curated manifests. It can download missing raw images directly. If you need to reproduce a historical curated run, follow the curated report. Processed image directories are local. Keep the [frozen prompt benchmark](../shared/prompts.json) separate from training captions.
