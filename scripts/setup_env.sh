#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

if [[ ! -x "$UV_BIN" ]]; then
  echo "uv was not found at: $UV_BIN" >&2
  echo "Install uv first, or set UV_BIN=/path/to/uv." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 && [[ ! -x /usr/bin/ffmpeg ]]; then
  echo "warning: ffmpeg was not found. MP3/M4A and non-16 kHz input support will be unavailable." >&2
  echo "On Ubuntu, install it yourself with: sudo apt install ffmpeg" >&2
fi

cd "$ROOT"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.uv-cache}"

"$UV_BIN" python install "$PYTHON_VERSION"
"$UV_BIN" venv --python "$PYTHON_VERSION" .venv
"$UV_BIN" pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch torchaudio
"$UV_BIN" pip install --python .venv/bin/python \
  'numba>=0.62' \
  'nemo_toolkit[asr]' \
  huggingface_hub \
  soundfile \
  librosa \
  onnxruntime \
  fastapi \
  uvicorn \
  python-multipart

echo "Environment ready: $ROOT/.venv"
