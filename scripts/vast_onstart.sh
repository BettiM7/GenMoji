# GenMoji: install packages and download the 4 models once, in the background,
# so SSH/Jupyter come up right away. Progress: tail -f /workspace/genmoji_setup.log
mkdir -p /workspace  # entrypoint.sh creates it later; the setup log needs it now
echo 'export HF_HOME=/workspace/hf_cache' > /etc/profile.d/genmoji.sh
grep -q HF_HOME ~/.bashrc || echo 'export HF_HOME=/workspace/hf_cache' >> ~/.bashrc
if [ ! -f /workspace/.genmoji_ready ]; then
nohup bash -c '
set -eo pipefail
. /venv/main/bin/activate
export HF_HOME=/workspace/hf_cache HF_HUB_ENABLE_HF_TRANSFER=1
pip install --no-cache-dir -U "diffusers==0.39.0" "transformers>=4.51,<5" "accelerate>=1.2,<2" "peft>=0.17" "huggingface_hub[hf_transfer]>=0.34,<1" safetensors sentencepiece protobuf Pillow PyYAML
python - <<PY
from huggingface_hub import snapshot_download
skip = ["*.ckpt", "*.bin", "*.pth", "*.msgpack", "*.onnx", "*.onnx_data", "*.h5", "*.ot"]
for repo, extra in [
    ("Efficient-Large-Model/Sana_1600M_512px_diffusers", []),
    ("stable-diffusion-v1-5/stable-diffusion-v1-5", ["v1-5-*"]),
    ("stabilityai/stable-diffusion-xl-base-1.0", ["sd_xl_*"]),
    ("black-forest-labs/FLUX.2-klein-base-4B", []),
]:
    print("==>", repo, flush=True)
    print(snapshot_download(repo, ignore_patterns=skip + extra), flush=True)
PY
touch /workspace/.genmoji_ready
echo "GenMoji setup done"
' > /workspace/genmoji_setup.log 2>&1 &
fi
entrypoint.sh
