"""Run the local Sana 1.6B emoji demo on Apple MPS."""
import argparse
import base64
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import secrets
import sys
from threading import Lock, Thread
import time

HERE = Path(__file__).resolve().parent
SANA = HERE.parent
MODEL = "Efficient-Large-Model/Sana_1600M_512px_diffusers"
REVISION = "3cd2e03a6210b8acc4390e8ffcd76e6e3b899e57"
ADAPTER = SANA / "pilot/runs/sana_1600m_openmoji_rank4_v1/checkpoints/step_000200/adapter/pytorch_lora_weights.safetensors"
SUFFIX = ", flat vector emoji style, simple shapes, clean outlines, white background"
ARCHIVE = HERE / "runs"


class Generator:
    def __init__(self):
        self.lock = Lock()
        self.status = {"state": "loading"}
        self.generated = 0

    def load(self):
        try:
            start = time.perf_counter()
            sys.path.insert(0, str(SANA / "feasibility/vendor"))
            import torch
            from diffusers import SanaPipeline

            if not ADAPTER.is_file():
                raise RuntimeError("The local Sana 1.6B step-200 LoRA file is missing.")
            if not torch.backends.mps.is_available():
                raise RuntimeError("Apple MPS is unavailable in this process.")
            pipe = SanaPipeline.from_pretrained(
                MODEL, revision=REVISION, variant="fp16", dtype=torch.float16, local_files_only=True,
            )
            pipe.set_progress_bar_config(disable=True)
            pipe.text_encoder.to(dtype=torch.float32)
            pipe.vae.to(dtype=torch.float32)
            pipe.to("mps")
            pipe.load_lora_weights(ADAPTER.parent, weight_name=ADAPTER.name,
                                   adapter_name="emoji", local_files_only=True)
            pipe.set_adapters("emoji", adapter_weights=1.0)
            torch.mps.synchronize()
            self.pipe = pipe
            self.torch = torch
            self.status = {"state": "ready", "load_seconds": round(time.perf_counter() - start, 2)}
            print(f"Model ready in {self.status['load_seconds']}s", flush=True)
        except Exception as exc:
            self.status = {"state": "error", "message": str(exc)}
            print(f"Model failed to load: {exc}", file=sys.stderr, flush=True)

    def generate(self, prompt, seed):
        text = prompt if prompt.lower().endswith(SUFFIX.lower()) else prompt + SUFFIX
        rng = self.torch.Generator(device="cpu").manual_seed(seed)
        self.torch.mps.synchronize()
        start = time.perf_counter()
        with self.torch.inference_mode():
            image = self.pipe(
                prompt=text, width=512, height=512, num_inference_steps=20,
                guidance_scale=4.5, generator=rng,
            ).images[0].convert("RGB")
        self.torch.mps.synchronize()
        elapsed = time.perf_counter() - start
        info = {
            "prompt": text, "seed": seed, "model": MODEL, "revision": REVISION,
            "adapter_step": 200, "adapter_scale": 1.0, "steps": 20, "guidance_scale": 4.5,
            "scheduler": type(self.pipe.scheduler).__name__, "resolution": [512, 512],
            "generation_seconds": round(elapsed, 2), "cold_generation": self.generated == 0,
        }
        self.generated += 1
        ARCHIVE.mkdir(exist_ok=True)
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + secrets.token_hex(4)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        png = buffer.getvalue()
        (ARCHIVE / f"{name}.png").write_bytes(png)
        (ARCHIVE / f"{name}.json").write_text(json.dumps(info, indent=2) + "\n")
        print(f"Generated {name} · seed {seed} · {elapsed:.2f}s", flush=True)
        return {**info, "image": base64.b64encode(png).decode("ascii"), "file": f"{name}.png"}


class Handler(BaseHTTPRequestHandler):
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
        host = self.headers.get("Host", "")
        port = self.server.server_port
        if host not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
            self.respond(403, {"error": "Open the demo using its localhost URL."})
            return False
        return True

    def do_GET(self):
        if not self.local_host():
            return
        if self.path == "/":
            self.respond(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            gen = self.server.generator
            self.respond(200, {**gen.status, "busy": gen.lock.locked()})
        else:
            self.respond(404, {"error": "Page not found."})

    def do_POST(self):
        if not self.local_host():
            return
        if self.path != "/api/generate":
            self.respond(404, {"error": "Page not found."})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond(415, {"error": "Expected JSON."})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 1 <= length <= 8192:
                raise ValueError("Invalid request size.")
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError("Expected a prompt and optional seed.")
            text = request.get("prompt")
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= 400:
                raise ValueError("Enter a prompt between 1 and 400 characters.")
            seed = request.get("seed")
            if seed is None:
                seed = secrets.randbits(32)
            if type(seed) is not int or not 0 <= seed < 2**32:
                raise ValueError("Seed must be an integer from 0 to 4294967295.")
        except (ValueError, TypeError) as exc:
            self.respond(400, {"error": str(exc)})
            return

        gen = self.server.generator
        if gen.status["state"] != "ready":
            self.respond(503, {"error": gen.status.get("message", "The model is loading.")})
            return
        if not gen.lock.acquire(blocking=False):
            self.respond(409, {"error": "Another image is generating. Try again in a moment."})
            return
        try:
            result = gen.generate(text.strip(), seed)
        except Exception as exc:
            print(f"Generation failed: {exc}", file=sys.stderr, flush=True)
            self.respond(500, {"error": "Generation failed. See the demo terminal for details."})
        else:
            self.respond(200, result)
        finally:
            gen.lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    generator = Generator()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.generator = generator
        Thread(target=generator.load, daemon=True).start()
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Demo stopped.", flush=True)


if __name__ == "__main__":
    main()
