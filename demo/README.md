# GenMoji demo: four models, LoRA vs base

Type a prompt and the demo generates it with SD 1.5, Sana 1.6B, SDXL and
FLUX.2 [klein] 4B. Each model makes two images from the same seed: first with
our OpenMoji LoRA, then as the base model. Images appear as they finish.

| Model | Resolution | Steps | CFG | LoRA |
|---|---|---|---|---|
| Stable Diffusion 1.5 | 512 | 30 (DDIM) | 7.5 | step 2,000, weight 1.0 |
| Sana 1.6B | 512 | 20 | 4.5 | step 200, weight 1.0 |
| SDXL | 1024 | 30 (DDIM) | 7.5 | step 500, weight 1.0 |
| FLUX.2 [klein] 4B | 512 | 50 | 4.0 | step 1,000, weight 0.5 |

These settings come from the team's generation scripts, and the checkpoints are the ones
recommended in [TEAM_REPORT.md](../TEAM_REPORT.md). You can change CFG per model in the
page, or untick it (per model, or for all four in the column header) to generate without
CFG: the model then runs at guidance scale 1 and skips the unconditional pass, which makes it
about twice as fast. The LoRA and base images of a model always use the same CFG, so the
LoRA is the only difference. By default the prompt gets the benchmark style suffix (`flat vector emoji
style, simple shapes, clean outlines, white background`); untick the box to send it as typed.

## Run it on a Vast.ai GPU

1. Rent an instance with the PyTorch template and the On-start script from
   [scripts/vast_onstart.sh](../scripts/vast_onstart.sh). Use a 24 GB GPU or more, at least
   120 GB of disk, and about 64 GB of RAM. Wait for `/workspace/.genmoji_ready`
   (`tail -f /workspace/genmoji_setup.log`).
2. From the repository root on your laptop, paste the SSH command from the Vast console:

   ```bash
   python3 demo/vast_demo.py "ssh -p <ssh_port> root@<ip> -L 8080:localhost:8080"
   ```

   [vast_demo.py](vast_demo.py) connects with `~/.ssh/id_vastai` (change it with `-i`) and:
   - checks the instance every 30 s until the setup is done: the four models in
     `/workspace/hf_cache`, and diffusers with the FLUX.2 pipeline and CUDA. While the setup
     runs it prints how much is downloaded and the last log line. If the setup never ran
     (for example the template's On-start box only has `entrypoint.sh`), it starts
     [scripts/vast_onstart.sh](../scripts/vast_onstart.sh) itself; if the setup stopped
     without finishing, it shows the end of the log and restarts it (`--retries`, default 2).
     It gives up after `--timeout` minutes (default 90); Ctrl-C stops waiting, not the setup;
   - uploads `all_checkpoints/genmoji_loras.zip` and unpacks it, unless the same zip is
     already there;
   - uploads this folder and starts `server.py` in the background, restarting it when the
     LoRAs or demo files changed (`--restart` forces it); its log is `/workspace/demo_server.log`;
   - opens the SSH tunnel on port 8765, opens the page, and prints the models' loading
     progress.

   Ctrl-C closes the tunnel; the server keeps running on the instance, so the next run
   reconnects without reloading the models. `--stop` stops it.

Or do the same steps by hand:

1. Upload the LoRAs and this folder:

   ```bash
   scripts/vast_push_loras.sh <ssh_port> <ip>
   scp -P <ssh_port> -r demo root@<ip>:/workspace/
   ```

2. On the instance, start the server:

   ```bash
   . /venv/main/bin/activate && export HF_HOME=/workspace/hf_cache
   python /workspace/demo/server.py
   ```

   It loads the four models (a few minutes) and prints the LoRA file it found for each.
3. On your laptop, open the tunnel and browse to <http://localhost:8765/>:

   ```bash
   ssh -N -p <ssh_port> root@<ip> -L 8765:localhost:8765
   ```

   Keep the same port number on both ends: the server only answers requests for
   `localhost:8765`.

You can submit a prompt while the models load; it runs as soon as they are ready.
Each image shows its generation time (the denoising run only). The summary line shows the
total time of the whole comparison, including moving models onto the GPU; it counts up while
the job runs. Images and a `job.json` with every setting and both times are saved in
`demo/runs/` on the instance.

## LoRA files

The server searches `/workspace/lora-safetensors/` (change it with `--lora-root`) for
`pytorch_lora_weights.safetensors` files. It assigns a folder to a model by its name:
`sana…`, `flux…`/`klein…`, `…xl…`, and `sd15`/`sd1.5`/`lora-v2` for SD 1.5. It takes
`checkpoint-<recommended step>` if it exists, otherwise the latest checkpoint. Set a file
by hand with `--lora MODEL=PATH`, for example:

```bash
python demo/server.py --lora sd15=/workspace/lora-safetensors/sd15/checkpoint-2000
```

A model without a LoRA still runs; its LoRA slot shows "No LoRA found".

## GPU memory

The four models need about 35 GB together, more than a 24 GB card holds. The server keeps
them in RAM and moves one model at a time onto the GPU, which adds a few seconds per model
and job. With 60 GB of GPU memory or more (or `--keep-all-on-gpu`), all four stay on the GPU.

## Try the page without a GPU

```bash
python demo/server.py --fake
```

This needs only Python and Pillow. It draws placeholder images instead of loading models,
so you can check the page and the tunnel.

## Presenting GenMoji

Keep `openmoji/` beside `index.html` when copying the demo. Opening the HTML
directly previews the animation offline. Use the server for generation.

- Pause motion stops the background. It starts paused when the system requests
  reduced motion. The header has a fullscreen button on supported desktops.
- Click Random prompt or type a description. Enter generates and Shift+Enter
  adds a line. Settings opens seed, style suffix and per-model guidance controls.
- The comparison appears after submission with LoRA above base. Switch views to
  isolate either row. Click an image to enlarge it and press Escape to close.
  Select New prompt to return to the composer.

The original SVGs in `openmoji/` come from `data/raw/openmoji/color/svg/`.
Artwork by [OpenMoji](https://openmoji.org/), HfG Schwäbisch Gmünd and
contributors, licensed under [CC BY-SA 4.0](openmoji/LICENSE.txt).
