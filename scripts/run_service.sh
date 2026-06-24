#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${MODEL:-$ROOT/models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-46185}"
THREADS="${THREADS:-4}"
MAX_UPLOAD_MIB="${MAX_UPLOAD_MIB:-256}"

if [[ -z "${FFMPEG_BIN:-}" ]]; then
  if [[ -x /usr/bin/ffmpeg ]]; then
    FFMPEG_BIN="/usr/bin/ffmpeg"
  elif command -v ffmpeg >/dev/null 2>&1; then
    FFMPEG_BIN="$(command -v ffmpeg)"
  else
    FFMPEG_BIN="ffmpeg"
  fi
fi

cd "$ROOT"

if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  echo "Python environment was not found. Run scripts/setup_env.sh first." >&2
  exit 1
fi

if [[ ! -f "$MODEL" ]]; then
  echo "Model file was not found: $MODEL" >&2
  echo "Run scripts/download_model.sh first, or set MODEL=/path/to/model.nemo." >&2
  exit 1
fi

export HOME="${NEMOTRON_HOME:-$ROOT/.home}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TORCH_HOME="${TORCH_HOME:-$ROOT/.cache/torch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$ROOT/.cache/matplotlib}"
mkdir -p "$HOME" "$HF_HOME" "$TORCH_HOME" "$MPLCONFIGDIR"

echo "Starting Nemotron ASR service"
echo "  host: $HOST"
echo "  port: $PORT"
echo "  model: $MODEL"
echo "  ffmpeg: $FFMPEG_BIN"

exec "$ROOT/.venv/bin/python" "$ROOT/scripts/serve_nemo_cpu.py" \
  --model "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --threads "$THREADS" \
  --max-upload-mib "$MAX_UPLOAD_MIB" \
  --ffmpeg-bin "$FFMPEG_BIN" \
  "$@"
