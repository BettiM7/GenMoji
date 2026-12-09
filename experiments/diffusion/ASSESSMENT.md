# Diffusion project and hardware assessment

Prepared 12 November 2026. No model training or hardware benchmarking has been
performed. Memory, runtime and budget figures below are planning estimates.

## Project audit

| Area | Observed state | Consequence |
|---|---|---|
| Scope | Person 1 owns pretrained SD 1.5, shared training-data integration, LoRA, paired generation, ablations, and analysis | Implement a reusable pipeline for Person 3 as well as a runnable experiment |
| Data code | `src/genmoji/data.py` and `cli.py` implement SVG rendering, white RGB backgrounds, captions, family splits, and provenance | Reuse this rather than building another dataset pipeline |
| Local data | Full OpenMoji dataset exists locally, although ignored by Git: **4,495** images; **3,717 train / 382 validation / 396 test**; 512 × 512; approximately **102 MB** prepared | Transfer the prepared dataset and provenance to compute; a fresh clone will not contain them |
| Provenance | OpenMoji commit `f9fc506a3f913be9897ab0181d611d4c910a4104`; split seed 42; no subset limit; one recorded SVG marker adjustment | Keep the manifest and original license with results |
| Verification | All **7** existing tests pass; full checker decoded all 4,495 images and confirmed skin-tone family isolation | Data ingestion works; this does not validate caption quality or semantic separation |
| Installation | Added `pyproject.toml` with package discovery, CLI entry point and data/diffusion extras after the audit | Hardware-specific dependency versions still need recording after a successful model run |
| Local environment | Python 3.12.13; CairoSVG, Pillow and Datasets installed; PyTorch, Diffusers, Accelerate and PEFT absent from the package listing | Model feasibility has not been established |
| Diffusion | Only `experiments/diffusion/README.md`; upstream trainer invocation documented in `docs/dataset.md` | Baseline, training orchestration, inference, logging, and comparison tools remain to implement |
| Shared evaluation | Prompt conventions exist in prose; no committed prompt/seed file or evaluation implementation found | Agree and commit the contract before producing final comparisons |

Audit commands, run from the repository root:

```bash
HF_HOME=/private/tmp/genmoji-plan-hf PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
HF_HOME=/private/tmp/genmoji-plan-hf .venv/bin/python scripts/check_dataset.py data/processed/openmoji-512
```

The temporary cache location was needed because this audit's sandbox cannot write
the default home cache; the initial default-cache test failure was a permissions
issue. These commands passed with the writable cache.

## Hardware feasibility

The following memory ranges are **engineering estimates for this proposed
512px SD 1.5 setup**, not measurements or hard minimums. LoRA reduces trainable
weights and optimizer state, but still needs the base model and UNet activations.
Plan roughly **4–8 GB** device memory for batch-1 inference, and **6–10 GB** for
memory-conscious CUDA training at microbatch 1, FP16 and checkpointing. Actual
usage can exceed these ranges; the pilot is the acceptance test. Prefer **16–24 GB
VRAM** for comfortable experimentation. Full-model training is outside this scope.

| Available option | Assessment for Person 1 | Starting settings and limitations |
|---|---|---|
| **M4 Pro, 24 GB unified memory — free** | Good for data, implementation, baseline/adapter inference and small pilots. Full LoRA training is plausible but not yet validated; it is the fallback with the most compatibility/runtime uncertainty. | One MPS process, microbatch 1, accumulation 4, checkpointing; begin training with FP32 / mixed precision disabled. Unified memory also serves macOS and other applications, so 24 GB is not dedicated VRAM. Close heavy apps, watch memory pressure and swap; stop if sustained swapping occurs. Avoid spending days debugging Mac training when CUDA is available. |
| **Node with 2 × RTX 2080 Ti — free, availability unknown** | A realistic primary training option: target one **11 GB** GPU first. A100 capacity is unnecessary for the initial LoRA. | FP16, microbatch 1, accumulation 4, checkpointing, PyTorch attention first. No BF16 or TF32 assumptions. If attention memory is excessive, test a compatible xFormers build. Each card must fit the model independently; normal distributed training does **not** pool them into 22 GB. |
| **Second 2080 Ti on the same node** | Most useful for independent ablations or parallel generation once one GPU works. Distributed training is optional. | If using two-process DDP, preserve batch 4 with microbatch 1 × accumulation 2 × 2 GPUs. Record GPU count and image exposures. Communication can limit speedup; do not assume 2× throughput. Respect scheduler allocation rules. |
| **A100 node — free, availability unknown** | Preferred if available promptly; plenty of headroom with a full 40/80 GB card. Queue delay may outweigh its speed advantage. | Start microbatch 2 × accumulation 2, FP16; test BF16 if supported by the chosen stack. Scale batch only after measuring. Confirm actual usable VRAM, GPU variant and MIG allocation. A small MIG slice changes feasibility. |
| **Rented 24 GB CUDA GPU — paid** | Straightforward fallback with sufficient headroom. Start with a 3090/4090-class instance rather than requiring an A100. | Linux, FP16, microbatch 1 × accumulation 4 initially. Prefer an available stable instance and working image over optimizing a few cents per hour. Benchmark before a long run. |

For CUDA machines, request **4–8 CPU cores, 16 GB host RAM minimum / 32 GB
preferred, and 30–50 GB free SSD/scratch** for environment, model cache, data,
checkpoint states and outputs. The prepared data is small; model caches and
checkpoint history dominate. Retain at most a few resumable checkpoints while
keeping selected adapter exports. CPU-only training is not the intended path.

**Mac compatibility gate:** Diffusers documents MPS inference, but that does not
establish training performance on this M4. The pinned trainer contains MPS-specific
AMP handling; run the full backward/save/resume path before trusting it. Avoid
CUDA-only optimizations on MPS. If the trainer's validation generator path fails,
run validation separately with the shared inference implementation and a CPU
generator. Relevant references: [MPS inference](https://huggingface.co/docs/diffusers/optimization/mps)
and [pinned trainer](https://github.com/huggingface/diffusers/blob/v0.35.1/examples/text_to_image/train_text_to_image_lora.py).

## Runtime and paid-compute budget

No honest hardware-specific duration can be established from the repository alone.
Measure **seconds per optimizer update**, including accumulation, after 10 warm-up
updates; use at least 50 measured updates. Also time checkpoint writing and the
fixed validation images. Repeat the measurement if microbatch, precision,
checkpointing or GPU count changes.

```text
training hours = optimizer updates × measured seconds/update / 3600
evaluation hours = number of images × measured seconds/image / 3600
total billed hours = setup + training + evaluation + reruns + idle instance time
```

Sensitivity examples for a 3,000-update run, **not device benchmarks**:

| Measured time/update | Training time before checkpoint/validation overhead |
|---|---:|
| 2 seconds | 1.7 hours |
| 5 seconds | 4.2 hours |
| 15 seconds | 12.5 hours |
| 60 seconds | 50 hours |

Plan the initial study as one pilot, one run of up to 3,000 total updates with
intermediate adapter exports, 150 final baseline/adapted images, and roughly
80–160 development/ablation images. Budget **10–30 billed GPU hours provisionally**,
including setup and some reruns; replace this allowance after the pilot. It is not
a promise that every hardware option will finish within 30 hours.

Public [Runpod Pod pricing](https://www.runpod.io/pricing), checked **12 November
2026**, lists these illustrative hourly rates. Actual deployment price and stock
must be checked when booking; these are dedicated Pods, not serverless inference:

| Example GPU | Listed USD/hour | 10–30 hours of compute |
|---|---:|---:|
| RTX 3090, 24 GB | $0.50 | $5–15 |
| RTX 4090, 24 GB | $0.89 | $8.90–26.70 |
| A100 PCIe, 80 GB | $1.79 | $17.90–53.70 |

These equal-hour totals compare prices, not time-to-solution. A faster card may
need fewer hours. Allow another **$5–15** for storage and incidental overhead as
a budget reserve, not a quoted storage tariff. Thus **$20–50** is a reasonable
initial 3090/4090 spending envelope; keep **$100** available if repeating training
seeds, debugging, or expanding ablations. USD figures exclude tax and conversion
to CHF. Record actual billed cost afterward. Provider
[billing documentation](https://docs.runpod.io/pods/pricing) distinguishes compute
and storage; export results, stop unused compute, and remove paid storage after
backups are verified. No paid resources have been provisioned by this plan.

