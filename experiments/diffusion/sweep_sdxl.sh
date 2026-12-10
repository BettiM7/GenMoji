#!/usr/bin/env bash
set -euo pipefail

run=outputs/diffusion/lora-sdxl
output=outputs/diffusion/sdxl-strength-quick
if [[ ${1:-} == --full ]]; then
  shift
  output=outputs/diffusion/sdxl-strength-sweep
else
  has_prompt=false
  has_seed=false
  for arg in "$@"; do
    case "$arg" in
      --prompt|--prompt=*|--prompt-id|--prompt-id=*|--raw-prompt|--raw-prompt=*) has_prompt=true ;;
      --seed|--seed=*) has_seed=true ;;
    esac
  done
  if ! "$has_prompt"; then
    set -- --prompt-id relationships_01 "$@"
  fi
  if ! "$has_seed"; then
    set -- --seed 42 "$@"
  fi
fi

exec python experiments/diffusion/generate.py \
  --training-record "$run/training.json" \
  --adapter "$run/checkpoint-250" \
  --adapter "$run/checkpoint-1000" \
  --adapter-weight 0.25 --adapter-weight 0.5 --adapter-weight 1.0 \
  --include-baseline \
  --device mps --steps 30 --guidance 7.5 \
  --output "$output" "$@"
