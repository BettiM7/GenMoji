# Local GenMoji demo

Set up the [Sana environment](../README.md#setup) and [PEFT](../TRAINING_FEASIBILITY.md#artifacts-and-reproducibility) on Apple Silicon. The demo requires the cached FP16 variant of `Efficient-Large-Model/Sana_1600M_512px_diffusers` at revision `3cd2e03a6210b8acc4390e8ffcd76e6e3b899e57`. The [step-200 OpenMoji LoRA](weights/pytorch_lora_weights.safetensors) comes with the branch.

From the repository root, start the demo.

```sh
sana-emoji/.venv/bin/python sana-emoji/demo/server.py
```

Open [the local demo](http://127.0.0.1:8765/) and wait for the model to load. Enter a description or select an example, then generate. Leave the seed blank for a fresh candidate, or enter the displayed seed with the same prompt to reuse the same starting noise. The page displays the 512 px image, a 64 px preview, and generation time.

The server uses the OpenMoji LoRA at scale 1.0. It uses Apple MPS, 20 inference steps, and guidance 4.5, and appends the project's emoji-style suffix.

Images and settings are saved in the Git-ignored `sana-emoji/demo/runs/` directory. The model stays loaded while the server is running. Press Ctrl-C in the server terminal to stop it. Use `--port 8766` to select another local port if needed.
