# Nemotron ASR CPU Gateway

This repository runs `nvidia/nemotron-3.5-asr-streaming-0.6b` on CPU through NeMo and exposes it as an HTTP ASR service with OpenAI-compatible Whisper transcription endpoints.

## Service Deployment

Use this path to deploy the HTTP ASR service. The service keeps the NeMo model loaded in memory, so requests do not pay the model restore cost each time.

### 1. Install Prerequisites

Python is managed with `uv`. This workspace expects `uv` at:

```bash
/home/hydai/.local/bin/uv
```

Install `ffmpeg` on the host so the service can accept MP3, M4A, non-16 kHz WAV, and other ffmpeg-decodable inputs. On Ubuntu:

```bash
sudo apt install ffmpeg
```

Run sudo commands yourself; the project does not require Codex or the service process to run as root.

### 2. Create The Python Environment

From this repository root:

```bash
scripts/setup_env.sh
```

This creates `.venv` with Python 3.12 and installs CPU PyTorch, NeMo ASR, ONNX Runtime, FastAPI, Uvicorn, and multipart upload support. Set `UV_BIN=/path/to/uv` first if `uv` is not at `/home/hydai/.local/bin/uv`.

### 3. Download The Model

The `.nemo` file is large, is licensed separately by NVIDIA under OpenMDW-1.1, and is intentionally not tracked by Git:

```bash
scripts/download_model.sh
```

Expected model path:

```text
models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo
```

### 4. Start The Service

Use workspace-local cache directories so libraries do not write into the real `$HOME`. Bind to `0.0.0.0` only when the service should be reachable from other machines on the network.

```bash
scripts/run_service.sh
```

Startup takes about 50 seconds on the Intel N150 test machine because the 2.3 GB model is restored once at service boot. Keep this process running.

For a new machine, you can run setup, model download, and service startup in one command:

```bash
scripts/deploy_service.sh
```

`deploy_service.sh` blocks in the foreground after startup because it hands control to the HTTP service.

Configuration is through environment variables:

| Variable | Default | Purpose |
| --- | --- | --- |
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `46185` | HTTP port |
| `THREADS` | `4` | PyTorch CPU threads |
| `MAX_UPLOAD_MIB` | `256` | Max upload size |
| `FFMPEG_BIN` | `/usr/bin/ffmpeg` if present, otherwise `ffmpeg` | Audio decoder/converter |
| `MODEL` | `models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo` | `.nemo` checkpoint |
| `UV_BIN` | `/home/hydai/.local/bin/uv` | Used by `setup_env.sh` |

Example:

```bash
PORT=8000 THREADS=2 FFMPEG_BIN=/usr/bin/ffmpeg scripts/run_service.sh
```

If a host firewall is enabled, open the service port yourself:

```bash
sudo ufw allow 46185/tcp
```

### 5. Verify The Service

From the service machine:

```bash
curl -s http://127.0.0.1:46185/health
curl -s http://127.0.0.1:46185/v1/models
```

From another machine on the same LAN, replace `SERVER_IP` with the service machine IP:

```bash
curl -s \
  -F "file=@audio.m4a" \
  -F "model=whisper-1" \
  -F "language=en" \
  -F "response_format=json" \
  http://SERVER_IP:46185/v1/audio/transcriptions
```

### 6. Configure OpenAI-Compatible Clients

For clients that ask for an OpenAI base URL:

```text
http://SERVER_IP:46185/v1
```

Use these values:

| Setting | Value |
| --- | --- |
| Model | `whisper-1` or `nemotron-3.5-asr-streaming-0.6b` |
| Language | `en`, `en-US`, `zh`, `zh-TW`, `ja`, etc. |
| Endpoint | `/v1/audio/transcriptions` |
| Response format | `json`, `text`, `verbose_json`, `srt`, or `vtt` |

The `model` field is accepted for OpenAI compatibility. The service always uses the loaded Nemotron model.

## CLI Smoke Tests

Load the model without starting HTTP:

```bash
HOME="$PWD/.home" \
HF_HOME="$PWD/.cache/huggingface" \
TORCH_HOME="$PWD/.cache/torch" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
.venv/bin/python scripts/load_nemo_cpu.py \
  models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo \
  --threads 4
```

Transcribe a WAV from the CLI:

```bash
HOME="$PWD/.home" \
HF_HOME="$PWD/.cache/huggingface" \
TORCH_HOME="$PWD/.cache/torch" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
.venv/bin/python scripts/transcribe_nemo_cpu.py \
  models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo \
  data/librispeech_dummy.wav \
  --target-lang en-US \
  --threads 4
```

## Current Baseline

On this Intel N150 CPU:

- Model restore: 49.83 seconds
- Peak RSS: 5889 MiB
- Test audio: 5.855 seconds
- Single-run inference time: 1.96 seconds
- Warmed median inference time: 1.94 seconds (`--warmup 1 --repeats 3`)
- RTF: 0.33
- Transcript: `Mr. <en-US> Quilter is the apostle of the middle classes, and we are glad to welcome his gospel. <en-US>`

## ONNX Encoder Experiment

The ONNX path currently exports the prompted encoder only. It is useful for measuring the main acoustic encoder acceleration, but it is not yet a full end-to-end ASR runtime because NeMo preprocessing and RNNT decoding are still outside the ONNX graph.

Export the prompted encoder:

```bash
HOME="$PWD/.home" \
HF_HOME="$PWD/.cache/huggingface" \
TORCH_HOME="$PWD/.cache/torch" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
.venv/bin/python scripts/export_encoder_onnx.py \
  models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo \
  data/librispeech_dummy.wav \
  --output outputs/onnx/nemotron_prompted_encoder.onnx \
  --target-lang en-US \
  --threads 4
```

Quantize MatMul nodes dynamically. This was the fastest useful variant on the Intel N150 test machine:

```bash
.venv/bin/python scripts/quantize_encoder_onnx.py \
  outputs/onnx/nemotron_prompted_encoder.onnx \
  outputs/onnx_int8/nemotron_prompted_encoder.matmul_dynamic_int8.onnx \
  --mode matmul
```

Benchmark ONNX against the PyTorch encoder:

```bash
HOME="$PWD/.home" \
HF_HOME="$PWD/.cache/huggingface" \
TORCH_HOME="$PWD/.cache/torch" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
.venv/bin/python scripts/bench_encoder_onnx.py \
  models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo \
  outputs/onnx_int8/nemotron_prompted_encoder.matmul_dynamic_int8.onnx \
  data/librispeech_dummy.wav \
  --target-lang en-US \
  --threads 4 \
  --warmup 1 \
  --repeats 5
```

Encoder-only benchmark results on the 5.855 second test WAV:

| Runtime | Median seconds | RTF | Max abs diff vs PyTorch |
| --- | ---: | ---: | ---: |
| PyTorch encoder | 1.0952 | 0.187 | reference |
| ONNX Runtime FP32 encoder | 0.8150 | 0.139 | 0.000006 |
| ONNX Runtime MatMul dynamic INT8 encoder | 0.4806 | 0.082 | 0.378981 |
| ONNX Runtime full dynamic INT8 encoder | 0.7319 | 0.125 | 8.120543 |

The recommended ONNX experiment path is MatMul-only dynamic INT8. Full dynamic INT8 also quantizes convolution nodes, but it was slower than MatMul-only and had much larger encoder numerical drift.

Run a hybrid end-to-end transcription with ONNX Runtime for the prompted encoder and NeMo/PyTorch for RNNT decoding:

```bash
HOME="$PWD/.home" \
HF_HOME="$PWD/.cache/huggingface" \
TORCH_HOME="$PWD/.cache/torch" \
MPLCONFIGDIR="$PWD/.cache/matplotlib" \
.venv/bin/python scripts/transcribe_onnx_encoder_cpu.py \
  models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo \
  outputs/onnx_int8/nemotron_prompted_encoder.matmul_dynamic_int8.onnx \
  data/librispeech_dummy.wav \
  --target-lang en-US \
  --threads 4 \
  --warmup 1 \
  --repeats 3
```

End-to-end results:

| Runtime | Median seconds | RTF | Notes |
| --- | ---: | ---: | --- |
| NeMo/PyTorch full ASR | 1.94 | 0.33 | `--warmup 1 --repeats 3` |
| ONNX MatMul INT8 encoder + NeMo RNNT decoder | 2.80 | 0.48 | Same transcript, slower overall |

The current practical recommendation is to keep NeMo/PyTorch for full CPU transcription. ONNX Runtime does accelerate the encoder in isolation, but the hybrid path does not improve end-to-end latency yet because RNNT decoding and glue overhead dominate after replacing only the encoder.

The installed ONNX Runtime providers are `AzureExecutionProvider` and `CPUExecutionProvider`; there is no OpenVINO execution provider in this environment.

## HTTP API Reference

The deployment command above starts `scripts/serve_nemo_cpu.py`. Uploaded audio is converted to 16 kHz mono WAV with `ffmpeg` before transcription when `ffmpeg_available` is true in `/health`.

Endpoints:

| Method | Path | Request | Response |
| --- | --- | --- | --- |
| `GET` | `/health` | none | service status, model class, restore time, memory |
| `GET` | `/v1/languages` | none | supported `target_lang` values |
| `GET` | `/v1/models` | none | OpenAI-compatible model list |
| `POST` | `/v1/transcribe` | multipart form: `file`, optional `target_lang` | transcript, duration, inference time, RTF |
| `POST` | `/v1/audio/transcriptions` | OpenAI-compatible multipart form | OpenAI Whisper-style transcription |
| `POST` | `/audio/transcriptions` | same as above | Compatibility alias for clients that omit `/v1` |
| `POST` | `/v1/audio/translations` | same as transcription | Compatibility alias; true translation is not implemented |
| `POST` | `/audio/translations` | same as transcription | Compatibility alias for clients that omit `/v1` |

Example from another machine on the same network:

```bash
curl -s \
  -F "file=@audio_16khz.wav" \
  -F "target_lang=en-US" \
  http://SERVER_IP:46185/v1/transcribe
```

MP3/M4A use the same request shape:

```bash
curl -s \
  -F "file=@audio.m4a" \
  -F "target_lang=en-US" \
  http://SERVER_IP:46185/v1/transcribe
```

Example response:

```json
{
  "text": "Mr. <en-US> Quilter is the apostle of the middle classes, and we are glad to welcome his gospel. <en-US>",
  "transcripts": [
    "Mr. <en-US> Quilter is the apostle of the middle classes, and we are glad to welcome his gospel. <en-US>"
  ],
  "target_lang": "en-US",
  "duration_seconds": 5.855,
  "inference_seconds": 1.94,
  "rtf": 0.33,
  "filename": "audio_16khz.wav"
}
```

FastAPI also exposes interactive API docs at `/docs`.

### OpenAI-Compatible Whisper Endpoint

Some clients can connect to OpenAI-compatible Whisper endpoints such as whisper.cpp, faster-whisper, and LocalAI. Use this endpoint:

```text
POST /v1/audio/transcriptions
```

Supported multipart fields:

| Field | Required | Notes |
| --- | --- | --- |
| `file` | yes | WAV, MP3, M4A, or another ffmpeg-decodable audio file |
| `model` | usually yes for clients | Accepted values include `nemotron-3.5-asr-streaming-0.6b` and `whisper-1`; the loaded Nemotron model is always used |
| `language` | no | OpenAI-style code such as `en`, `zh`, `ja`, or a Nemotron tag such as `en-US` |
| `response_format` | no | `json`, `text`, `verbose_json`, `srt`, or `vtt`; defaults to `json` |
| `prompt` | no | Accepted for compatibility, currently ignored |
| `temperature` | no | Accepted for compatibility, currently ignored |

Example:

```bash
curl -s \
  -F "file=@audio.m4a" \
  -F "model=whisper-1" \
  -F "language=en" \
  -F "response_format=json" \
  http://SERVER_IP:46185/v1/audio/transcriptions
```

JSON response:

```json
{"text": "transcribed text"}
```

`verbose_json` includes a single segment spanning the full audio. This is for client compatibility; word-level or segment-level timestamps are not available from the current NeMo path.

Text response:

```bash
curl -s \
  -F "file=@audio.mp3" \
  -F "model=whisper-1" \
  -F "language=en" \
  -F "response_format=text" \
  http://SERVER_IP:46185/v1/audio/transcriptions
```

## Notes

The Hugging Face checkpoint target references `nemo.collections.asr.models.rnnt_bpe_models_prompt.EncDecRNNTBPEModelWithPrompt`, but PyPI `nemo-toolkit==2.7.3` exposes the compatible class as `EncDecHybridRNNTCTCBPEModelWithPrompt`. The scripts install a runtime alias and use `strict=False` when restoring.

The transcribe script also patches prompt length construction to use the encoder's actual time dimension. Without that patch, this environment hits a one-frame prompt mismatch on the test WAV.

WAV works through `soundfile` even without `ffmpeg`. MP3/M4A and non-16 kHz inputs require `ffmpeg` so the service can convert them to 16 kHz mono WAV.

## License

The service code, scripts, and documentation in this repository are licensed under the Apache License 2.0. See `LICENSE`.

The NVIDIA Nemotron 3.5 ASR model weights are not included in this repository and remain governed by their own terms, currently OpenMDW-1.1 on the Hugging Face model page:

```text
https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b
```
