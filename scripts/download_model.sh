#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_REPO="${MODEL_REPO:-nvidia/nemotron-3.5-asr-streaming-0.6b}"
MODEL_FILE="${MODEL_FILE:-nemotron-3.5-asr-streaming-0.6b.nemo}"
MODEL_DIR="${MODEL_DIR:-$ROOT/models/nvidia-nemotron-3.5-asr-streaming-0.6b}"
MODEL_PATH="$MODEL_DIR/$MODEL_FILE"

cd "$ROOT"

if [[ ! -x "$ROOT/.venv/bin/hf" ]]; then
  echo "Hugging Face CLI was not found in .venv. Run scripts/setup_env.sh first." >&2
  exit 1
fi

if [[ -f "$MODEL_PATH" ]]; then
  echo "Model already exists: $MODEL_PATH"
  exit 0
fi

mkdir -p "$MODEL_DIR"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"

"$ROOT/.venv/bin/hf" download "$MODEL_REPO" "$MODEL_FILE" --local-dir "$MODEL_DIR"

echo "Model downloaded: $MODEL_PATH"
