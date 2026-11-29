# Bounded adaptation experiments

| Experiment | Entry point | Evidence |
| --- | --- | --- |
| Sana 0.6B local feasibility | [Feasibility probe](../feasibility/one_step_mps.py) | [Corrected one-update result](../TRAINING_FEASIBILITY.md#corrected-end-to-end-optimizer-smoke-test) |
| Sana 0.6B resumable pilot | [Trainer](train_pilot.py) and [staged config](pilot_config_staged.yaml) | [Step-10 report](STAGE_10_REPORT.md), [200-step report](PILOT_EXPERIMENT_REPORT.md), [checkpoint tools](development/) |
| Caption comparison | [Composition preparation](composition/prepare.py) and [fixed evaluation](composition/eval_plan.json) | Two 128-update arms, same 32 images. [Training summary](composition/training_summary.json) |
| Sana 1.6B 512px | [Separate 200-update config](sana_1600m/config.yaml) | [Comparison against adapted 0.6B](../experiment_results/README.md#benchmark-results) |
| FLUX.2 Klein Base 4B | [Klein setup and scripts](klein/README.md) | [Klein results and reviewer handoff](../experiment_results/README.md#blind-review) |

Sana pilot scripts use the [Sana environment](../README.md#setup) plus [isolated PEFT](../TRAINING_FEASIBILITY.md#artifacts-and-reproducibility). Klein uses its own MLX environment. Both keep generated data and checkpoints under the ignored `runs/` directory. For the 4,045-update Sana experiment, use the separate [full-data trainer](../full_training/README.md). Historical run names and config paths are kept stable for checkpoint verification.
