#!/bin/bash
# Upload the demo LoRAs to a Vast instance and unpack them into /workspace/lora-safetensors/.
# Usage: scripts/vast_push_loras.sh <ssh_port> <ip> [zip]
#   ssh_port and ip come from the instance's SSH connect command: ssh -p <ssh_port> root@<ip>
#   zip defaults to all_checkpoints/genmoji_loras.zip, which holds only the recommended checkpoints:
#     sd15-v2/checkpoint-2000, sdxl-v2/checkpoint-500, sana-1.6b/checkpoint-200, flux2/checkpoint-1000
# Safe to re-run: an unchanged zip is not uploaded again, and the folder is replaced, not merged.
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <ssh_port> <ip> [zip]" >&2
    exit 1
fi
PORT=$1
HOST=root@$2
ZIP=${3:-"$(cd "$(dirname "$0")/.." && pwd)/all_checkpoints/genmoji_loras.zip"}
SSH=(ssh -p "$PORT" -o StrictHostKeyChecking=accept-new)

if [ ! -f "$ZIP" ]; then
    echo "Missing $ZIP" >&2
    exit 1
fi

echo "Uploading $ZIP ($(du -h "$ZIP" | cut -f1)) to $HOST:/workspace/"
if "${SSH[@]}" "$HOST" 'command -v rsync' >/dev/null 2>&1; then
    rsync -a --partial --progress -e "${SSH[*]}" "$ZIP" "$HOST:/workspace/genmoji_loras.zip"
else
    scp -P "$PORT" -o StrictHostKeyChecking=accept-new "$ZIP" "$HOST:/workspace/genmoji_loras.zip"
fi

echo "Unpacking on the instance"
"${SSH[@]}" "$HOST" 'set -e
rm -rf /workspace/lora-safetensors
python3 -m zipfile -e /workspace/genmoji_loras.zip /workspace/
echo "LoRA weights now on the instance:"
find /workspace/lora-safetensors -name "*.safetensors" | sort
du -sh /workspace/lora-safetensors'
