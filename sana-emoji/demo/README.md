# Local GenMoji demo

From the repository root on the Apple Silicon Mac with the Sana environment, run:

```sh
sana-emoji/.venv/bin/python sana-emoji/demo/server.py
```

Open [the local demo](http://127.0.0.1:8765/) and wait for the model to load. Enter a description or select an example, then generate. Leave the seed blank for a fresh candidate, or enter the displayed seed with the same prompt to reuse the same starting noise. The page displays the 512 px image, a 64 px preview, and generation time.

The server uses the cached, pinned Sana 1.6B 512 px checkpoint and the local step-200 OpenMoji LoRA at scale 1.0. It uses Apple MPS, 20 inference steps, and guidance 4.5, and appends the project's emoji-style suffix. It expects the existing environment and local pilot adapter. There are no new packages to install.

Images and settings are saved in the Git-ignored `sana-emoji/demo/runs/` directory. The model stays loaded while the server is running. Press Ctrl-C in the server terminal to stop it. Use `--port 8766` to select another local port if needed.
