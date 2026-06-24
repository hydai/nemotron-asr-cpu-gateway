import argparse
import os
import resource
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt import (
    HybridRNNTCTCPromptTranscribeConfig,
)
from starlette.concurrency import run_in_threadpool

from nemotron_compat import install_nemotron_compat_alias

OPENAI_COMPAT_MODEL = "nemotron-3.5-asr-streaming-0.6b"
OPENAI_COMPAT_MODEL_ALIASES = {"whisper-1", OPENAI_COMPAT_MODEL}
LANGUAGE_ALIASES = {
    "zh": "zh-TW",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "nb": "nb-NO",
    "nn": "nn-NO",
}


def mib(value: int) -> float:
    return value / 1024


def normalize_transcribe_output(output):
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, list):
        return [getattr(item, "text", item) for item in output]
    return [getattr(output, "text", output)]


def format_timestamp(seconds: float, decimal_separator: str) -> str:
    total_milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(total_milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{decimal_separator}{milliseconds:03}"


def srt_response(text: str, duration: float) -> str:
    return f"1\n00:00:00,000 --> {format_timestamp(duration, ',')}\n{text}\n"


def vtt_response(text: str, duration: float) -> str:
    return f"WEBVTT\n\n00:00:00.000 --> {format_timestamp(duration, '.')}\n{text}\n"


def verbose_json_response(result: dict, target_lang: str) -> dict:
    duration = float(result["duration_seconds"])
    text = result["text"]
    return {
        "task": "transcribe",
        "language": target_lang,
        "duration": duration,
        "text": text,
        "segments": [
            {
                "id": 0,
                "seek": 0,
                "start": 0.0,
                "end": duration,
                "text": text,
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 0.0,
                "no_speech_prob": 0.0,
            }
        ],
    }


def assert_port_available(host: str, port: int) -> None:
    bind_host = "" if host in {"0.0.0.0", "::"} else host
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((bind_host, port))
        except OSError as exc:
            raise SystemExit(f"Port {host}:{port} is not available: {exc}") from exc


def normalize_lang_tag(value: str) -> str:
    parts = value.strip().replace("_", "-").split("-")
    if not parts:
        return value
    if len(parts) == 1:
        return parts[0].lower()
    return "-".join([parts[0].lower(), *[part.upper() for part in parts[1:]]])


def resolve_target_lang(language: str | None, supported_languages: set[str]) -> str:
    if not language:
        return "en-US"

    candidates = []
    normalized = normalize_lang_tag(language)
    candidates.extend([language, normalized, normalized.lower(), LANGUAGE_ALIASES.get(normalized.lower(), "")])

    for candidate in candidates:
        if candidate and candidate in supported_languages:
            return candidate

    raise ValueError(f"Unknown language: {language}")


class NemoASRService:
    def __init__(self, model_path: Path, threads: int, max_upload_mib: int, ffmpeg_bin: str):
        self.model_path = model_path
        self.threads = threads
        self.max_upload_bytes = max_upload_mib * 1024 * 1024
        self.ffmpeg_bin = ffmpeg_bin
        self.ffmpeg_path = shutil.which(ffmpeg_bin) if not Path(ffmpeg_bin).exists() else ffmpeg_bin
        self.lock = threading.Lock()

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        install_nemotron_compat_alias()

        restore_start = time.perf_counter()
        self.model = ASRModel.restore_from(
            restore_path=str(model_path),
            map_location=torch.device("cpu"),
            strict=False,
        )
        self.model.eval()
        self.restore_seconds = time.perf_counter() - restore_start
        self.model_class = self.model.__class__.__name__
        self.device = str(next(self.model.parameters()).device)

    def languages(self):
        prompt_dict = self.model.cfg.model_defaults.get("prompt_dictionary")
        return sorted(prompt_dict.keys())

    def supported_language_set(self):
        return set(self.model.cfg.model_defaults.get("prompt_dictionary"))

    def prepare_audio(self, input_path: Path, output_path: Path) -> bool:
        if not self.ffmpeg_path:
            return False

        subprocess.run(
            [
                self.ffmpeg_path,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(input_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(output_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return True

    def transcribe_file(self, audio_path: Path, target_lang: str):
        if target_lang not in self.model.cfg.model_defaults.get("prompt_dictionary"):
            raise ValueError(f"Unknown target_lang: {target_lang}")

        info = sf.info(audio_path)
        if info.samplerate != 16000:
            raise ValueError(f"Expected 16 kHz audio, got {info.samplerate} Hz")

        transcribe_config = HybridRNNTCTCPromptTranscribeConfig(
            use_lhotse=False,
            batch_size=1,
            num_workers=0,
            verbose=False,
            target_lang=target_lang,
            prompt_field="target_lang",
        )

        infer_start = time.perf_counter()
        with self.lock, torch.inference_mode():
            result = self.model.transcribe(
                [str(audio_path)],
                override_config=transcribe_config,
            )
        infer_seconds = time.perf_counter() - infer_start

        duration_seconds = info.frames / info.samplerate
        transcripts = normalize_transcribe_output(result)
        return {
            "text": transcripts[0] if transcripts else "",
            "transcripts": transcripts,
            "target_lang": target_lang,
            "duration_seconds": duration_seconds,
            "inference_seconds": infer_seconds,
            "rtf": infer_seconds / duration_seconds if duration_seconds else None,
        }

    def status(self):
        return {
            "status": "ok",
            "model_class": self.model_class,
            "model_path": str(self.model_path),
            "device": self.device,
            "threads": self.threads,
            "restore_seconds": self.restore_seconds,
            "max_upload_mib": self.max_upload_bytes // 1024 // 1024,
            "ffmpeg_available": self.ffmpeg_path is not None,
            "ffmpeg_path": self.ffmpeg_path,
            "openai_compatible": True,
            "openai_model_aliases": sorted(OPENAI_COMPAT_MODEL_ALIASES),
            "max_rss_mib": mib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        }


async def transcribe_upload(service: NemoASRService, file: UploadFile, target_lang: str):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(data) > service.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file is too large")

    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    try:
        with tempfile.TemporaryDirectory(prefix="nemotron-asr-") as temp_dir:
            upload_path = Path(temp_dir) / f"upload{suffix}"
            wav_path = Path(temp_dir) / "audio_16khz_mono.wav"
            upload_path.write_bytes(data)

            converted = await run_in_threadpool(service.prepare_audio, upload_path, wav_path)
            audio_path = wav_path if converted else upload_path
            result = await run_in_threadpool(service.transcribe_file, audio_path, target_lang)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except sf.LibsndfileError as exc:
        message = f"Unsupported or invalid audio file: {exc}"
        if not service.ffmpeg_path:
            message += f". ffmpeg was not found from --ffmpeg-bin={service.ffmpeg_bin!r}."
        raise HTTPException(status_code=415, detail=message) from exc
    except subprocess.CalledProcessError as exc:
        raise HTTPException(status_code=415, detail=f"ffmpeg could not decode audio: {exc.stderr}") from exc

    result["filename"] = file.filename
    result["ffmpeg_used"] = converted
    return result


def create_app(service: NemoASRService) -> FastAPI:
    app = FastAPI(title="Nemotron 3.5 ASR CPU Service")

    @app.get("/health")
    def health():
        return service.status()

    @app.get("/v1/languages")
    def languages():
        return {"languages": service.languages()}

    @app.get("/v1/models")
    def models():
        now = int(time.time())
        return {
            "object": "list",
            "data": [
                {
                    "id": OPENAI_COMPAT_MODEL,
                    "object": "model",
                    "created": now,
                    "owned_by": "local",
                },
                {
                    "id": "whisper-1",
                    "object": "model",
                    "created": now,
                    "owned_by": "local",
                },
            ],
        }

    @app.post("/v1/transcribe")
    async def transcribe(file: UploadFile = File(...), target_lang: str = Form("en-US")):
        return await transcribe_upload(service, file, target_lang)

    @app.post("/audio/transcriptions")
    @app.post("/audio/translations")
    @app.post("/v1/audio/transcriptions")
    @app.post("/v1/audio/translations")
    async def openai_transcriptions(
        file: UploadFile = File(...),
        model: str = Form(OPENAI_COMPAT_MODEL),
        language: str | None = Form(None),
        response_format: str = Form("json"),
        prompt: str | None = Form(None),
        temperature: float | None = Form(None),
    ):
        del prompt, temperature

        if model not in OPENAI_COMPAT_MODEL_ALIASES:
            # Many clients hard-code arbitrary model names for local Whisper-compatible services.
            # Accept the request but expose the loaded model via /v1/models and /health.
            pass

        try:
            target_lang = resolve_target_lang(language, service.supported_language_set())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        result = await transcribe_upload(service, file, target_lang)
        text = result["text"]
        response_format = response_format.lower()

        if response_format == "json":
            return {"text": text}
        if response_format == "verbose_json":
            return verbose_json_response(result, target_lang)
        if response_format == "text":
            return PlainTextResponse(text)
        if response_format == "srt":
            return PlainTextResponse(srt_response(text, result["duration_seconds"]))
        if response_format == "vtt":
            return PlainTextResponse(vtt_response(text, result["duration_seconds"]))

        raise HTTPException(
            status_code=400,
            detail="Unsupported response_format. Supported values: json, text, verbose_json, srt, vtt.",
        )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve Nemotron ASR on CPU over HTTP.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("models/nvidia-nemotron-3.5-asr-streaming-0.6b/nemotron-3.5-asr-streaming-0.6b.nemo"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-upload-mib", type=int, default=256)
    parser.add_argument("--ffmpeg-bin", default="ffmpeg")
    args = parser.parse_args()

    assert_port_available(args.host, args.port)
    service = NemoASRService(
        args.model,
        threads=args.threads,
        max_upload_mib=args.max_upload_mib,
        ffmpeg_bin=args.ffmpeg_bin,
    )
    app = create_app(service)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
