"""GenMoji demo: one prompt, four models, each first with its emoji LoRA and then as the base model.

Runs on a CUDA GPU (for example a Vast.ai instance) and serves the page at
http://127.0.0.1:8765/. From your laptop, open an SSH tunnel and browse to the same URL:

    ssh -N -p <ssh_port> root@<ip> -L 8765:localhost:8765

Use --fake to try the page without a GPU (placeholder images, no models).
"""
import argparse
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
from queue import Queue
import re
import secrets
import sys
from threading import Lock, Thread
import time
import traceback

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
STYLE = "flat vector emoji style, simple shapes, clean outlines, white background"
EXPORT_SIZE = 512
VARIANTS = ("lora", "base")
MAX_JOBS = 30

# Page and generation order. Settings follow the team's generation scripts and
# the checkpoints recommended in TEAM_REPORT.md.
MODELS = [
    {"key": "sd15", "name": "Stable Diffusion 1.5", "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5",
     "family": "sd15", "resolution": 512, "steps": 30, "cfg": 7.5, "scheduler": "DDIM",
     "lora_step": 2000, "lora_weight": 1.0},
    {"key": "sdxl", "name": "SDXL", "repo": "stabilityai/stable-diffusion-xl-base-1.0",
     "family": "sdxl", "resolution": 1024, "steps": 30, "cfg": 7.5, "scheduler": "DDIM",
     "lora_step": 500, "lora_weight": 1.0},
    {"key": "sana", "name": "Sana 1.6B", "repo": "Efficient-Large-Model/Sana_1600M_512px_diffusers",
     "family": "sana", "resolution": 512, "steps": 20, "cfg": 4.5, "scheduler": "default",
     "lora_step": 200, "lora_weight": 1.0},
    {"key": "flux2", "name": "FLUX.2 [klein] 4B", "repo": "black-forest-labs/FLUX.2-klein-base-4B",
     "family": "flux2", "resolution": 512, "steps": 50, "cfg": 4.0, "scheduler": "default",
     "lora_step": 1000, "lora_weight": 0.5},
]
# FLUX.2 text conditioning must match training: the LoRA used the trainer's settings.
FLUX_TEXT = {"lora": ((10, 20, 30), 128), "base": ((9, 18, 27), 512)}


def folder_family(name):
    """Guess which model a LoRA folder belongs to from its name."""
    n = re.sub(r"[^a-z0-9]", "", name.lower())
    if "sana" in n:
        return "sana"
    if "flux" in n or "klein" in n:
        return "flux2"
    if "xl" in n:
        return "sdxl"
    if "sd15" in n or n.startswith("sd1") or "stablediffusion" in n or n.startswith("lorav"):
        return "sd15"
    return None


def find_lora(root, model):
    """Return (step, file): checkpoint-<recommended step> if present, otherwise the latest checkpoint."""
    root = Path(root)
    if not root.is_dir():
        return None
    candidates = []
    for file in root.rglob("pytorch_lora_weights.safetensors"):
        if any(folder_family(part) == model["family"] for part in file.relative_to(root).parts[:-1]):
            match = re.fullmatch(r"checkpoint-(\d+)", file.parent.name)
            candidates.append((int(match.group(1)) if match else None, file))
    if not candidates:
        return None
    for step, file in candidates:
        if step == model["lora_step"]:
            return step, file
    return max(candidates, key=lambda candidate: candidate[0] or -1)


class Engine:
    def __init__(self, args):
        self.args = args
        self.models = OrderedDict((m["key"], {**m, "state": "waiting", "message": None, "lora": None})
                                  for m in MODELS)
        self.state = "loading"
        self.message = None
        self.gpu = None
        self.keep_all = False
        self.pipes = {}
        self.on_gpu = None
        self.jobs = OrderedDict()
        self.jobs_lock = Lock()
        self.queue = Queue()

    # ---- status -------------------------------------------------------------------------------
    def status(self):
        with self.jobs_lock:
            waiting = sum(job["state"] in ("queued", "running") for job in self.jobs.values())
        models = [{k: m[k] for k in ("key", "name", "repo", "resolution", "steps", "cfg", "scheduler", "state",
                                     "message", "lora", "lora_step", "lora_weight")} for m in self.models.values()]
        return {"state": self.state, "message": self.message, "gpu": self.gpu, "fake": self.args.fake,
                "keep_all_on_gpu": self.keep_all, "jobs_waiting": waiting, "style": STYLE, "models": models}

    def job_view(self, job):
        with self.jobs_lock:
            ahead = sum(1 for other in self.jobs.values()
                        if other["state"] in ("queued", "running") and other["created"] < job["created"])
        now = time.time()
        results = []
        for result in job["results"]:
            view = {k: v for k, v in result.items() if k not in ("png", "started")}
            if result["state"] == "running":
                view["elapsed"] = round(now - result["started"], 1)
            if result["state"] == "done":
                view["image"] = f"/api/jobs/{job['id']}/{result['model']}-{result['variant']}.png"
            results.append(view)
        return {k: job[k] for k in ("id", "state", "prompt", "full_prompt", "seed", "cfg", "style")} | {
            "ahead": ahead if job["state"] == "queued" else 0, "results": results,
            # Wall time of the whole comparison, including moving models onto the GPU.
            "total_seconds": round((job.get("finished") or now) - job["started"], 1) if job.get("started") else None}

    # ---- loading ------------------------------------------------------------------------------
    def load_all(self):
        if self.args.fake:
            self.gpu = "fake mode, no GPU"
            for m in self.models.values():
                m["state"] = "loading"
                time.sleep(0.3)
                m["lora"] = {"step": m["lora_step"], "weight": m["lora_weight"], "path": "(fake)"}
                m["state"] = "ready"
            self.state = "ready"
            return

        import torch
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU is visible to PyTorch. Use --fake to try the page without one.")
        props = torch.cuda.get_device_properties(0)
        total = props.total_memory / 2**30
        self.gpu = f"{props.name}, {total:.0f} GB"
        self.keep_all = self.args.keep_all_on_gpu or total >= 60
        overrides = dict(self.args.lora or [])
        print(f"GPU: {self.gpu}; {'all models stay on the GPU' if self.keep_all else 'one model on the GPU at a time'}",
              flush=True)

        for key, m in self.models.items():
            m["state"] = "loading"
            started = time.perf_counter()
            try:
                pipe = self.build(m)
            except Exception as exc:
                m["state"], m["message"] = "error", f"{type(exc).__name__}: {exc}"
                print(f"[{key}] failed to load: {m['message']}", file=sys.stderr, flush=True)
                traceback.print_exc()
                continue
            found = None
            if key in overrides:
                file = Path(overrides[key])
                file = file / "pytorch_lora_weights.safetensors" if file.is_dir() else file
                step = re.fullmatch(r"checkpoint-(\d+)", file.parent.name)
                found = (int(step.group(1)) if step else None, file) if file.is_file() else None
            else:
                found = find_lora(self.args.lora_root, m)
            if found:
                step, file = found
                try:
                    pipe.load_lora_weights(str(file.parent), weight_name=file.name, adapter_name="emoji")
                    pipe.set_adapters("emoji", adapter_weights=m["lora_weight"])
                    m["lora"] = {"step": step, "weight": m["lora_weight"], "path": str(file)}
                except Exception as exc:
                    m["message"] = f"LoRA failed to load: {exc}"
                    traceback.print_exc()
            else:
                m["message"] = f"No LoRA found for {m['name']} under {self.args.lora_root}"
            if self.keep_all:
                pipe.to("cuda")
            self.pipes[key] = pipe
            m["state"] = "ready"
            lora = m["lora"]
            print(f"[{key}] ready in {time.perf_counter() - started:.0f}s; LoRA: "
                  f"{lora['path'] + ' @ ' + str(lora['weight']) if lora else 'none'}", flush=True)
        self.state = "ready" if self.pipes else "error"
        if not self.pipes:
            self.message = "No model could be loaded. See the server terminal."

    def build(self, m):
        torch = self.torch
        import diffusers

        family = m["family"]
        if family in ("sd15", "sdxl"):
            cls = diffusers.StableDiffusionXLPipeline if family == "sdxl" else diffusers.StableDiffusionPipeline
            # SD 1.5's safety checker blacks out harmless emoji (see experiments/guidance/README.md).
            extra = {"safety_checker": None, "requires_safety_checker": False} if family == "sd15" else {}
            pipe = cls.from_pretrained(m["repo"], torch_dtype=torch.float16, variant="fp16",
                                       use_safetensors=True, **extra)
            pipe.scheduler = diffusers.DDIMScheduler.from_config(pipe.scheduler.config)
        elif family == "sana":
            pipe = diffusers.SanaPipeline.from_pretrained(m["repo"], variant="fp16", torch_dtype=torch.float16)
            pipe.text_encoder.to(torch.bfloat16)
            pipe.vae.to(torch.bfloat16)
        else:
            if not hasattr(diffusers, "Flux2KleinPipeline"):
                raise RuntimeError(f"diffusers {diffusers.__version__} has no Flux2KleinPipeline; "
                                   "install diffusers from GitHub main.")
            pipe = diffusers.Flux2KleinPipeline.from_pretrained(m["repo"], torch_dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)
        return pipe

    # ---- generation ---------------------------------------------------------------------------
    def to_gpu(self, key):
        if self.args.fake or self.keep_all or self.on_gpu == key:
            return
        if self.on_gpu is not None:
            self.pipes[self.on_gpu].to("cpu")
            self.on_gpu = None
            self.torch.cuda.empty_cache()
        self.pipes[key].to("cuda")
        self.on_gpu = key

    def run(self, m, variant, prompt, seed, cfg):
        if self.args.fake:
            return self.fake_image(m, variant, prompt, seed, cfg)
        torch = self.torch
        pipe = self.pipes[m["key"]]
        if m["lora"]:
            if variant == "lora":
                pipe.enable_lora()
                pipe.set_adapters("emoji", adapter_weights=m["lora"]["weight"])
            else:
                pipe.disable_lora()
        size = m["resolution"]
        # cfg None = CFG off: at guidance_scale 1 every pipeline skips the unconditional pass.
        kwargs = {"prompt": prompt, "height": size, "width": size, "num_inference_steps": m["steps"],
                  "guidance_scale": 1.0 if cfg is None else cfg,
                  "generator": torch.Generator(device="cpu").manual_seed(seed)}
        if m["family"] == "sana":
            kwargs["negative_prompt"] = ""
        if m["family"] == "flux2":
            layers, length = FLUX_TEXT[variant]
            kwargs.update(text_encoder_out_layers=layers, max_sequence_length=length)
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            image = pipe(**kwargs).images[0].convert("RGB")
        torch.cuda.synchronize()
        return image, time.perf_counter() - started

    def fake_image(self, m, variant, prompt, seed, cfg):
        from PIL import Image, ImageDraw

        started = time.perf_counter()
        time.sleep(0.6 + 0.4 * (m["steps"] / 50))
        hue = {"sd15": (255, 214, 102), "sana": (140, 200, 255), "sdxl": (190, 160, 255), "flux2": (140, 230, 170)}
        color = hue[m["key"]] if variant == "lora" else (225, 225, 225)
        image = Image.new("RGB", (m["resolution"],) * 2, "white")
        draw = ImageDraw.Draw(image)
        r = m["resolution"]
        draw.ellipse((r * .18, r * .18, r * .82, r * .82), fill=color, outline="black", width=max(2, r // 64))
        draw.text((r * .06, r * .06), f"{m['name']} · {variant} · cfg {cfg or 'off'} · seed {seed}", fill="black")
        draw.text((r * .06, r * .9), prompt[:70], fill="black")
        return image, time.perf_counter() - started

    def submit(self, prompt, seed, style, cfg):
        full = prompt
        if style and not prompt.lower().rstrip(". ").endswith(STYLE):
            full = prompt.rstrip(". ") + ", " + STYLE
        job = {"id": secrets.token_hex(6), "created": time.time(), "state": "queued", "prompt": prompt,
               "full_prompt": full, "seed": seed, "style": style, "cfg": cfg, "results": []}
        for key in self.models:
            for variant in VARIANTS:
                job["results"].append({"model": key, "variant": variant, "state": "queued",
                                       "cfg": cfg[key], "message": None})
        with self.jobs_lock:
            self.jobs[job["id"]] = job
            finished = [i for i, j in self.jobs.items() if j["state"] in ("done", "error")]
            for old in finished[:max(0, len(self.jobs) - MAX_JOBS)]:
                del self.jobs[old]
        self.queue.put(job)
        return job

    def process(self, job):
        job["state"] = "running"
        job["started"] = time.time()
        print(f"Job {job['id']}: seed {job['seed']} · {job['full_prompt']!r}", flush=True)
        folder = RUNS / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + job["id"])
        for result in job["results"]:
            m = self.models[result["model"]]
            if self.state == "error" or m["state"] != "ready":
                result.update(state="error", message=m["message"] or self.message or "Model unavailable.")
                continue
            if result["variant"] == "lora" and not m["lora"]:
                result.update(state="skipped", message=m["message"] or "No LoRA found.")
                continue
            result.update(state="running", started=time.time())
            try:
                self.to_gpu(m["key"])
                image, seconds = self.run(m, result["variant"], job["full_prompt"], job["seed"], result["cfg"])
            except Exception as exc:
                result.update(state="error", message=f"{type(exc).__name__}: {str(exc)[:300]}")
                print(f"Job {job['id']} {m['key']}/{result['variant']} failed:", file=sys.stderr, flush=True)
                traceback.print_exc()
                if not self.args.fake:
                    self.torch.cuda.empty_cache()
                continue
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{m['key']}-{result['variant']}"
            image.save(folder / f"{name}.png")
            if image.size != (EXPORT_SIZE, EXPORT_SIZE):
                from PIL import Image
                image = image.resize((EXPORT_SIZE, EXPORT_SIZE), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            result.update(state="done", seconds=round(seconds, 1), png=buffer.getvalue())
            print(f"  {name}: {seconds:.1f}s", flush=True)
        job["finished"] = time.time()
        job["state"] = "done"
        print(f"Job {job['id']} done in {job['finished'] - job['started']:.1f}s", flush=True)
        if folder.is_dir():
            record = {k: job[k] for k in ("id", "prompt", "full_prompt", "seed", "style", "cfg")}
            record["total_seconds"] = round(job["finished"] - job["started"], 1)
            record["results"] = [{k: v for k, v in r.items() if k not in ("png", "started")} for r in job["results"]]
            record["models"] = {k: {f: m[f] for f in ("repo", "resolution", "steps", "scheduler", "lora")}
                                for k, m in self.models.items()}
            (folder / "job.json").write_text(json.dumps(record, indent=2) + "\n")

    def worker(self):
        try:
            self.load_all()
        except Exception as exc:
            self.state, self.message = "error", str(exc)
            print(f"Loading failed: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
        while True:
            job = self.queue.get()
            try:
                self.process(job)
            except Exception:
                traceback.print_exc()
                job["state"] = "error"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the terminal for model and job output
        pass

    def respond(self, status, data, content_type="application/json"):
        body = json.dumps(data).encode() if content_type == "application/json" else data
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def local_host(self):
        port = self.server.server_port
        if self.headers.get("Host", "") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.respond(403, {"error": f"Open the demo at http://localhost:{port}/ (through the SSH tunnel)."})
            return False
        return True

    def do_GET(self):
        if not self.local_host():
            return
        engine = self.server.engine
        if self.path == "/":
            self.respond(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif re.fullmatch(r"/openmoji/[0-9A-F]{4,6}\.svg", self.path) and (HERE / self.path[1:]).is_file():
            self.respond(200, (HERE / self.path[1:]).read_bytes(), "image/svg+xml")
        elif self.path == "/api/status":
            self.respond(200, engine.status())
        elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{12})", self.path):
            job = engine.jobs.get(match.group(1))
            self.respond(200, engine.job_view(job)) if job else self.respond(404, {"error": "Unknown job."})
        elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{12})/([a-z0-9]+)-(lora|base)\.png", self.path):
            job = engine.jobs.get(match.group(1))
            result = next((r for r in job["results"] if (r["model"], r["variant"]) == match.group(2, 3)
                           and r.get("png")), None) if job else None
            self.respond(200, result["png"], "image/png") if result else self.respond(404, {"error": "No image."})
        else:
            self.respond(404, {"error": "Page not found."})

    def do_POST(self):
        if not self.local_host():
            return
        if self.path != "/api/jobs":
            self.respond(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Expected JSON."})
            return
        engine = self.server.engine
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 1 <= length <= 8192:
                raise ValueError("Invalid request size.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Expected a JSON object.")
            prompt = request.get("prompt")
            if not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 400:
                raise ValueError("Enter a prompt between 1 and 400 characters.")
            seed = request.get("seed")
            if seed is None:
                seed = secrets.randbits(32)
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("Seed must be an integer from 0 to 4294967295.")
            style = request.get("style", True)
            if type(style) is not bool:
                raise ValueError("style must be true or false.")
            requested = request.get("cfg") or {}
            if not isinstance(requested, dict):
                raise ValueError("cfg must map model keys to numbers, or null to turn CFG off.")
            cfg = {}
            for key, m in engine.models.items():
                value = requested.get(key, m["cfg"])
                if value is None:  # CFG off
                    cfg[key] = None
                    continue
                if type(value) not in (int, float) or not 1 <= value <= 20:
                    raise ValueError(f"CFG for {m['name']} must be between 1 and 20.")
                cfg[key] = float(value)
        except (ValueError, TypeError) as exc:
            self.respond(400, {"error": str(exc)})
            return
        if engine.state == "error":
            self.respond(503, {"error": engine.message or "The models failed to load."})
            return
        job = engine.submit(prompt.strip(), seed, style, cfg)
        self.respond(202, engine.job_view(job))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--lora-root", type=Path, default=Path("/workspace/lora-safetensors"),
                        help="Folder searched for <model>/checkpoint-<step>/pytorch_lora_weights.safetensors")
    parser.add_argument("--lora", action="append", metavar="MODEL=PATH",
                        type=lambda s: tuple(s.split("=", 1)) if "=" in s else parser.error("--lora needs MODEL=PATH"),
                        help=f"Use this LoRA file or folder for a model ({', '.join(m['key'] for m in MODELS)})")
    parser.add_argument("--keep-all-on-gpu", action="store_true",
                        help="Keep all four models on the GPU (automatic with 60 GB or more)")
    parser.add_argument("--fake", action="store_true", help="Placeholder images, no GPU or models")
    args = parser.parse_args()
    for key, _ in args.lora or []:
        if key not in {m["key"] for m in MODELS}:
            parser.error(f"Unknown model in --lora: {key}")

    engine = Engine(args)
    Thread(target=engine.worker, daemon=True).start()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.engine = engine
        print(f"Open http://localhost:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Demo stopped.", flush=True)


if __name__ == "__main__":
    main()
