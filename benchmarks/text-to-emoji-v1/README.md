# Text-to-Emoji v1 benchmark

Frozen evaluation benchmark shared by all methods: 30 prompts (10 simple,
10 attributes, 10 relationships), seeds 42, 123 and 456, and 512 × 512 RGB
exports. Scoring and logging rules are in the [evaluation protocol](evaluation_protocol.md).

These files are copies of `shared/` on the `flow_matching` branch, unchanged
there since commit `2c32616`:

| File | Compared with `flow_matching:shared/` |
| --- | --- |
| `prompts.json` | Identical |
| `evaluation_protocol.md` | Identical |
| `experiment_config.yaml` | Two lines adapted for `experiments/diffusion/generate.py`: `prompts_file` is relative to this folder, and `output_pattern` uses the `{model}` field that the script fills in |

Prompt text, seeds and output size are unchanged, so results stay comparable
with the Sana runs. When the branches are merged, keep one copy and point the
scripts that read `shared/` to it.
