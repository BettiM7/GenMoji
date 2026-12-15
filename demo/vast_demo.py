#!/usr/bin/env python3
"""Launch the GenMoji demo on a Vast.ai instance from your laptop, in one command.

Paste the SSH command from the Vast console (in quotes):

    python3 demo/vast_demo.py "ssh -p 41234 root@ssh5.vast.ai -L 8080:localhost:8080"

It then:
  1. connects with your Vast key (~/.ssh/id_vastai),
  2. checks the instance every 30 s until the setup (scripts/vast_onstart.sh) has installed the
     packages and downloaded the four models; if the setup never ran it starts it, and if it
     failed it shows the log and restarts it (up to --retries times),
  3. uploads all_checkpoints/genmoji_loras.zip and unpacks it (skipped if unchanged),
  4. uploads demo/ and (re)starts demo/server.py if needed,
  5. opens an SSH tunnel and the page at http://localhost:8765/.

Press Ctrl-C to close the tunnel. The server keeps running on the instance (and keeps the GPU
busy); add --stop to stop it instead. Only the Python standard library is needed.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
import urllib.request
import json
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "demo"
ZIP = ROOT / "all_checkpoints" / "genmoji_loras.zip"
REMOTE_ZIP = "/workspace/genmoji_loras.zip"
REMOTE_DEMO = "/workspace/demo"
REMOTE_LOG = "/workspace/demo_server.log"
MODELS = {
    "SD 1.5": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "Sana 1.6B": "Efficient-Large-Model/Sana_1600M_512px_diffusers",
    "SDXL": "stabilityai/stable-diffusion-xl-base-1.0",
    "FLUX.2 klein 4B": "black-forest-labs/FLUX.2-klein-base-4B",
}
ONSTART = ROOT / "scripts" / "vast_onstart.sh"
SETUP_LOG = "/workspace/genmoji_setup.log"
DOWNLOAD_GB = 79.4  # the four models as the setup downloads them (Hugging Face file sizes, Dec 2026)
SETUP_MARK ="HF_HUB_ENABLE_HF_TRANSFER"  # appears in the running setup's command line
DEMO_FILES_SKIP ={"runs", "__pycache__", ".DS_Store", Path(__file__).name}  # this launcher stays local


def say(message):
    print(f"\033[1m==>\033[0m {message}", flush=True)


def fail(message):
    print(f"\033[31mError:\033[0m {message}", file=sys.stderr, flush=True)
    sys.exit(1)


def parse_ssh(text):
    """Return (user@host, port) from a pasted Vast SSH command or 'root@host:port'."""
    tokens = shlex.split(text)
    port, target = None, None
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token == "-p" and i + 1 < len(tokens):
            port = tokens[i + 1]
            i += 2
            continue
        if token.startswith("-p") and token[2:].isdigit():
            port = token[2:]
        elif token in ("-L", "-i", "-o", "-R", "-D", "-l"):
            i += 2
            continue
        elif "@" in token and not token.startswith("-"):
            target = token
        i += 1
    if target and port is None and target.count(":") == 1:  # root@host:port
        target, port = target.split(":")
    if not target or not port or not str(port).isdigit():
        fail(f"Could not find user@host and -p <port> in: {text!r}")
    if target.startswith("ssh://"):
        target = target[len("ssh://"):]
    return target, int(port)


class Remote:
    def __init__(self, target, port, identity):
        self.target, self.port = target, port
        # Short path: Unix sockets are limited to 104 bytes, and macOS's $TMPDIR is long.
        control = f"/tmp/gm-{os.getuid()}-%C"
        self.base_options = ["-p", str(port), "-i", str(identity), "-o", "IdentitiesOnly=yes",
                             "-o", "StrictHostKeyChecking=accept-new", "-o", "ServerAliveInterval=30",
                             "-o", "ConnectTimeout=15"]
        # Reuse one connection for the many short commands.
        self.options = [*self.base_options, "-o", "ControlMaster=auto", "-o", f"ControlPath={control}",
                        "-o", "ControlPersist=120"]

    def ssh(self, command, *, input=None, check=True, capture=True, timeout=600):
        text = input is None or isinstance(input, str)
        try:
            result = subprocess.run(["ssh", *self.options, self.target, command], input=input,
                                    capture_output=capture, text=text, timeout=timeout)
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess(command, 124, "" if text else b"",
                                                 f"no answer within {timeout} s" if text else b"timeout")
        if check and result.returncode != 0:
            detail = (result.stderr or "").strip() if capture and text else ""
            fail(f"Remote command failed ({result.returncode}): {command[:80]}\n{detail}")
        return result

    def run(self, script, check=True, timeout=600):
        """Run a bash script on the instance and return its stdout."""
        return self.ssh("bash -s", input=script, check=check, timeout=timeout).stdout

    def upload(self, local, remote):
        has_rsync = self.ssh("command -v rsync", check=False).returncode == 0
        if has_rsync and subprocess.run(["which", "rsync"], capture_output=True).returncode == 0:
            command = ["rsync", "-a", "--partial", "--progress", "-e", shlex.join(["ssh", *self.options]),
                       str(local), f"{self.target}:{remote}"]
        else:
            command = ["scp", *[o if o != "-p" else "-P" for o in self.options], str(local), f"{self.target}:{remote}"]
        if subprocess.run(command).returncode != 0:
            fail(f"Upload of {local} failed")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def demo_files():
    for path in sorted(DEMO.rglob("*")):
        if path.is_file() and not DEMO_FILES_SKIP & set(path.relative_to(DEMO).parts):
            yield path


def demo_hash():
    digest = hashlib.sha256()
    for path in demo_files():
        digest.update(str(path.relative_to(DEMO)).encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def start_setup(remote):
    """Run the On-start setup (scripts/vast_onstart.sh without its entrypoint.sh line) in the background."""
    script = "\n".join(line for line in ONSTART.read_text().splitlines() if line.strip() != "entrypoint.sh")
    remote.ssh("cat > /workspace/genmoji_setup.sh", input=script + "\n")
    remote.run("rm -f /workspace/.genmoji_ready /workspace/genmoji_setup.log\n"
               "setsid nohup bash /workspace/genmoji_setup.sh > /dev/null 2>&1 < /dev/null &\nsleep 2")


def read_info(output):
    info = {}
    for line in output.splitlines():
        key, _, value = line.partition("=")
        info[key] = value
    return info


def instance_state(remote, port):
    """Cheap checks, run every poll. Returns None when the instance does not answer in time."""
    checks = f"""
set +e
echo "gpu=$(timeout 30 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1)"
echo "ready=$([ -f /workspace/.genmoji_ready ] && echo yes || echo no)"
echo "setup_running=$(pgrep -f '{SETUP_MARK}' > /dev/null && echo yes || echo no)"
echo "setup_log_exists=$([ -f {SETUP_LOG} ] && echo yes || echo no)"
echo "setup_log=$(tail -c 4000 {SETUP_LOG} 2>/dev/null | tr '\\r' '\\n' | grep -v '^[[:space:]]*$' | tail -n 1 | cut -c1-150)"
echo "cache_bytes=$(timeout 60 du -sb /workspace/hf_cache 2>/dev/null | cut -f1)"
echo "disk_free=$(df -h /workspace | awk 'NR==2{{print $4}}')"
echo "ram_gb=$(free -g | awk '/Mem:/{{print $2}}')"
echo "incomplete=$(find /workspace/hf_cache/hub -name '*.incomplete' 2>/dev/null | wc -l)"
for repo in {' '.join(MODELS.values())}; do
  dir=/workspace/hf_cache/hub/models--$(echo $repo | sed 's#/#--#g')
  # Files live in a shared blob store; a broken link in the snapshot means a missing file.
  n=$(ls "$dir/snapshots" 2>/dev/null | wc -l)
  broken=$(find -L "$dir/snapshots" -type l 2>/dev/null | wc -l)
  echo "model:$repo=$n:$broken"
done
echo "server=$(timeout 10 /venv/main/bin/python -c "import urllib.request as u; print(u.urlopen(u.Request('http://127.0.0.1:{port}/api/status', headers={{'Host': 'localhost:{port}'}}), timeout=3).status)" 2>/dev/null || echo down)"
echo "deployed=$(cat {REMOTE_DEMO}/.deployed 2>/dev/null)"
"""
    result = remote.ssh("bash -s", input=checks, check=False, timeout=180)
    if result.returncode != 0 or "ready=" not in result.stdout:
        return None
    return read_info(result.stdout)


def python_check(remote):
    """Import torch and diffusers on the instance (slow under load). Only our marked line counts."""
    script = ("timeout 600 /venv/main/bin/python -c 'import torch, diffusers; print(\"PYCHECK\", "
              "diffusers.__version__, hasattr(diffusers, \"Flux2KleinPipeline\"), torch.cuda.is_available())' "
              "2>/tmp/genmoji_pycheck.err | grep \"^PYCHECK\" | cut -c9-; tail -n 3 /tmp/genmoji_pycheck.err >&2")
    result = remote.ssh("bash -s", input=script, check=False, timeout=660)
    found = result.stdout.strip()
    return found, (result.stderr or "").strip()


def model_problems(info):
    problems = []
    for name, repo in MODELS.items():
        snapshots, broken = (info.get(f"model:{repo}") or "0:0").split(":")
        if snapshots == "0" or broken != "0":
            problems.append(f"{name} not fully downloaded")
    if info.get("incomplete", "0") != "0":
        problems.append(f"{info['incomplete']} partial download file(s) in the cache")
    return problems


def show_failure(remote, message):
    tail = remote.run(f"tail -n 15 {SETUP_LOG} 2>/dev/null", check=False, timeout=120) or ""
    print(f"    \033[33m{message}\033[0m\n    Last lines of {SETUP_LOG}:", flush=True)
    print("".join(f"      | {l}\n" for l in tail.splitlines()), end="", flush=True)


def wait_until_ready(remote, port, interval, timeout, retries):
    """Poll until the setup is done. Start it if it never ran; restart it only if it stopped without
    finishing (no .genmoji_ready). A finished setup is never restarted."""
    started, attempts, last, silent = time.time(), 0, None, 0
    while True:
        minutes = (time.time() - started) / 60
        if minutes > timeout:
            fail(f"Setup still not ready after {timeout} min. Check {SETUP_LOG} on the instance.")
        info = instance_state(remote, port)
        if info is None:
            silent += 1
            print(f"    [{minutes:4.1f} min] instance not responding (busy?), retrying ({silent})", flush=True)
            time.sleep(interval)
            continue
        silent = 0
        if not info.get("gpu"):
            fail("No NVIDIA GPU visible on the instance (nvidia-smi). Rent another instance.")

        if info.get("setup_running") == "yes":
            size = int(info.get("cache_bytes") or 0) / 1e9
            line = f"setup running · {size:.1f} / {DOWNLOAD_GB} GB · {info.get('setup_log') or '(no log yet)'}"
            if line != last:
                print(f"    [{minutes:4.1f} min] {line}", flush=True)
                last = line
        elif info.get("ready") == "yes":
            break
        else:
            if info.get("setup_log_exists") == "yes":
                show_failure(remote, "Setup stopped without finishing.")
                attempts += 1
                if attempts > retries:
                    fail(f"Setup failed {attempts} times; fix the error above and run this again.")
                say(f"Restarting the setup (retry {attempts}/{retries})")
            else:
                say("Setup never ran on this instance (no On-start log); starting it now")
            start_setup(remote)
            last = None
        time.sleep(interval)

    say("Setup finished; checking the models and the Python environment (can take a few minutes)")
    problems = model_problems(info)
    python, errors = python_check(remote)
    if python.split()[1:] != ["True", "True"]:
        problems.append(f"Python check failed: {python or 'no result'}" + (f"\n      {errors}" if errors else ""))
    print(f"    GPU:  {info['gpu']}")
    print(f"    RAM:  {info.get('ram_gb')} GB    free disk: {info.get('disk_free')}    "
          f"models: {int(info.get('cache_bytes') or 0) / 1e9:.1f} GB")
    print(f"    diffusers / FLUX.2 pipeline / CUDA: {python or '?'}")
    if problems:
        show_failure(remote, "The setup finished, but something is missing.")
        fail("Not restarting a finished setup:\n  - " + "\n  - ".join(problems)
             + f"\nTo run it again from scratch: ssh in, rm /workspace/.genmoji_ready, and rerun this script.")
    for name, repo in MODELS.items():
        print(f"    ok  {name} ({repo})")
    if info.get("ram_gb", "0").isdigit() and int(info["ram_gb"]) < 48:
        print(f"    \033[33mWarning:\033[0m {info['ram_gb']} GB RAM; the demo keeps ~35 GB of models in RAM.")
    return info


def push_loras(remote, zip_path):
    if not zip_path.is_file():
        fail(f"Missing {zip_path}")
    local = sha256(zip_path)
    remote_hash = remote.run(f"sha256sum {REMOTE_ZIP} 2>/dev/null | cut -d' ' -f1; "
                             "[ -d /workspace/lora-safetensors ] && echo unpacked", check=False).split()
    if remote_hash[:1] == [local] and "unpacked" in remote_hash:
        say("LoRAs already on the instance (same zip), skipping upload")
        return False
    say(f"Uploading {zip_path.name} ({zip_path.stat().st_size / 2**20:.0f} MB)")
    remote.upload(zip_path, REMOTE_ZIP)
    print(remote.run(f"""set -e
rm -rf /workspace/lora-safetensors
python3 -m zipfile -e {REMOTE_ZIP} /workspace/
find /workspace/lora-safetensors -name '*.safetensors' | sort | sed 's/^/    /'
"""), end="")
    return True


def push_demo(remote, deployed):
    version = demo_hash()
    if deployed == version:
        say("demo/ already up to date on the instance")
        return version, False
    say("Uploading demo/")
    files = [str(p.relative_to(ROOT)) for p in demo_files()]
    tar = subprocess.run(["tar", "-czf", "-", "-C", str(ROOT), *files], capture_output=True,
                         env={**os.environ, "COPYFILE_DISABLE": "1"})
    if tar.returncode != 0:
        fail(f"tar failed: {tar.stderr.decode()}")
    remote.ssh(f"mkdir -p /workspace && tar -xzf - -C /workspace && echo {version} > {REMOTE_DEMO}/.deployed",
               input=tar.stdout)
    return version, True


def start_server(remote, port, restart):
    running = remote.run(f"pgrep -f '{REMOTE_DEMO}/server.py' >/dev/null && echo yes || echo no").strip() == "yes"
    if running and not restart:
        say("Demo server already running on the instance")
        return
    say("Restarting the demo server" if running else "Starting the demo server")
    remote.run(f"""
pkill -f '{REMOTE_DEMO}/server.py' 2>/dev/null
# The old server holds the port until it has freed its models, which takes a few seconds.
for i in $(seq 60); do pgrep -f '{REMOTE_DEMO}/server.py' >/dev/null || break; sleep 1; done
pkill -9 -f '{REMOTE_DEMO}/server.py' 2>/dev/null; sleep 1
cd /workspace
. /venv/main/bin/activate
export HF_HOME=/workspace/hf_cache
setsid nohup python {REMOTE_DEMO}/server.py --port {port} > {REMOTE_LOG} 2>&1 < /dev/null &
sleep 2
pgrep -f '{REMOTE_DEMO}/server.py' >/dev/null || {{ tail -n 30 {REMOTE_LOG}; exit 1; }}
""")


def port_free(port):
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) != 0


def status(port):
    with urllib.request.urlopen(f"http://localhost:{port}/api/status", timeout=5) as response:
        return json.load(response)


def tunnel_and_open(remote, port, open_browser):
    if not port_free(port):
        fail(f"Port {port} is already in use on this computer (a local demo server or an old tunnel?). "
             f"Stop it, or pass --port with another number.")
    say(f"Opening SSH tunnel localhost:{port} -> instance:{port}")
    # Own connection (no ControlMaster), so the forward ends when this script ends.
    tunnel = subprocess.Popen(["ssh", "-N", "-o", "ExitOnForwardFailure=yes", "-o", "ControlPath=none",
                               "-L", f"{port}:localhost:{port}", *remote.base_options, remote.target])
    url = f"http://localhost:{port}/"
    try:
        opened, last = False, None
        deadline = time.time() + 120
        while True:
            if tunnel.poll() is not None:
                fail("The SSH tunnel closed unexpectedly.")
            try:
                data = status(port)
            except OSError:
                if not opened and time.time() > deadline:
                    fail(f"The server does not answer. Check its log: ssh ... tail -f {REMOTE_LOG}")
                time.sleep(2)
                continue
            if not opened:
                say(f"Demo is up: {url}")
                if open_browser:
                    webbrowser.open(url)
                opened = True
            line = " · ".join(f"{m['name']}: {m['state']}{'' if m['lora'] else ' (no LoRA)'}"
                              for m in data["models"])
            if line != last:
                print(f"    {data['state']}: {line}", flush=True)
                last = line
            if data["state"] in ("ready", "error"):
                if data["state"] == "error":
                    print(f"\033[31m    {data.get('message')}\033[0m", flush=True)
                break
            time.sleep(3)
        print(f"\nTunnel open. Use the page at {url}. Press Ctrl-C to close the tunnel.", flush=True)
        tunnel.wait()
    except KeyboardInterrupt:
        print()
    finally:
        tunnel.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ssh", help='The Vast SSH command, quoted ("ssh -p 41234 root@1.2.3.4 ..."), or root@host:port')
    parser.add_argument("-i", "--identity", default="~/.ssh/id_vastai", help="SSH private key (default: %(default)s)")
    parser.add_argument("--port", type=int, default=8765, help="Demo port, same on both ends (default: %(default)s)")
    parser.add_argument("--zip", type=Path, default=ZIP, help="LoRA zip to upload (default: %(default)s)")
    parser.add_argument("--interval", type=int, default=30, help="Seconds between readiness checks (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=90, help="Minutes to wait for the setup (default: %(default)s)")
    parser.add_argument("--retries", type=int, default=2, help="Restarts of a failed setup (default: %(default)s)")
    parser.add_argument("--restart", action="store_true", help="Restart the server even if nothing changed")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    parser.add_argument("--stop", action="store_true", help="Stop the demo server on the instance and exit")
    args = parser.parse_args()

    identity = Path(os.path.expanduser(args.identity))
    if not identity.is_file():
        fail(f"SSH key not found: {identity}")
    target, ssh_port = parse_ssh(args.ssh)
    remote = Remote(target, ssh_port, identity)

    say(f"Connecting to {target} on port {ssh_port}")
    result = remote.ssh("echo ok", check=False)
    if result.returncode != 0 or result.stdout.strip() != "ok":
        hint = ""
        if "Permission denied" in result.stderr:
            hint = f"\nIs your public key ({identity.name}.pub) added in Vast (Account > Keys) before the instance started?"
        elif "Connection refused" in result.stderr or "timed out" in result.stderr:
            hint = "\nIs the instance running? Check the SSH port in the Vast console."
        fail(f"SSH connection failed:\n{result.stderr.strip()}{hint}")

    if args.stop:
        remote.run(f"pkill -f '{REMOTE_DEMO}/server.py' && echo '    stopped' || echo '    was not running'")
        return

    say("Checking the instance (waits until the setup is done; Ctrl-C to stop waiting)")
    try:
        info = wait_until_ready(remote, args.port, args.interval, args.timeout, args.retries)
    except KeyboardInterrupt:
        print("\nStopped waiting. The setup keeps running on the instance; run this again later.")
        return
    loras_changed = push_loras(remote, args.zip)
    _, demo_changed = push_demo(remote, info.get("deployed"))
    server_up = info.get("server") == "200"
    start_server(remote, args.port, restart=args.restart or loras_changed or demo_changed or not server_up)
    tunnel_and_open(remote, args.port, not args.no_browser)
    print(f"The demo server is still running on the instance. Stop it with:\n"
          f"  python3 {Path(__file__).relative_to(ROOT)} {shlex.quote(args.ssh)} --stop")


if __name__ == "__main__":
    main()
