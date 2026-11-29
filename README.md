# GenMoji

University Generative AI project for text-to-emoji generation. This branch contains the flow-matching experiments on Sana and FLUX.2 Klein with OpenMoji style adaptation. Start with the [experiment findings and blind reviewer handoff](sana-emoji/experiment_results/README.md).

```text
GenMoji/
├── shared/                      # Frozen prompts, seeds, and evaluation protocol
├── datasets/
│   ├── openmoji-17.0.0-full/     # Full collection manifests and provenance
│   ├── openmoji-17.0.0/          # Historical curated subset
│   └── tools/                   # Dataset preparation and validation
├── sana-emoji/
│   ├── run_sana_baseline.py      # Pretrained Sana baseline
│   ├── feasibility/             # One-update training diagnostics
│   ├── pilot/                   # Bounded adaptation experiments
│   │   ├── composition/         # Caption comparison
│   │   ├── sana_1600m/           # Larger Sana configuration
│   │   └── klein/               # Klein training and blind review tools
│   ├── full_training/
│   │   └── benchmark/           # Matched generation and scoring scripts
│   └── experiment_results/      # Findings, metrics, and selected figures
└── work_split.md                # Team responsibilities
```

| Folder | Contents |
| --- | --- |
| [shared/](shared/) | Frozen 30-prompt benchmark, three seed IDs, and shared evaluation protocol |
| [datasets/](datasets/README.md) | OpenMoji manifests, provenance, licensing, dataset preparation and validation |
| [sana-emoji/](sana-emoji/README.md) | Baseline setup and generation |
| [sana-emoji/pilot/](sana-emoji/pilot/README.md) | LoRA feasibility follow-ups, bounded Sana training, caption pilot, and Klein experiment |
| [sana-emoji/full_training/](sana-emoji/full_training/README.md) | Full OpenMoji training run and matched benchmark scripts |
| [sana-emoji/experiment_results/](sana-emoji/experiment_results/README.md) | Shareable results, selected figures, and review handoff |

From the repository root, validate the shared benchmark without loading a model:

```bash
sana-emoji/.venv/bin/python sana-emoji/run_sana_baseline.py --validate-only
```

For a fresh clone, use the [Sana setup instructions](sana-emoji/README.md#setup) and [dataset reconstruction instructions](datasets/README.md). Raw OpenMoji images, local model weights, feature caches, run directories, and blind review bundles are kept locally. The versioned manifests identify the sources and checksums needed to reconstruct the dataset.

Team responsibilities are in [work_split.md](work_split.md).
