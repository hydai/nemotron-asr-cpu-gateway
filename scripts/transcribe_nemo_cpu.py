import argparse
import os
import resource
import statistics
import time
from pathlib import Path

import soundfile as sf
import torch
from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt import (
    HybridRNNTCTCPromptTranscribeConfig,
)
from nemotron_compat import install_nemotron_compat_alias


def mib(value: int) -> float:
    return value / 1024


def audio_duration(path: Path) -> float:
    info = sf.info(path)
    return info.frames / info.samplerate


def normalize_transcribe_output(output):
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, list):
        return [getattr(item, "text", item) for item in output]
    return [getattr(output, "text", output)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe one audio file with Nemotron ASR on CPU.")
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--target-lang", default="en-US")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_nemotron_compat_alias()

    restore_start = time.perf_counter()
    model = ASRModel.restore_from(
        restore_path=str(args.model),
        map_location=torch.device("cpu"),
        strict=False,
    )
    model.eval()
    restore_seconds = time.perf_counter() - restore_start

    transcribe_config = HybridRNNTCTCPromptTranscribeConfig(
        use_lhotse=False,
        batch_size=1,
        num_workers=0,
        verbose=False,
        target_lang=args.target_lang,
        prompt_field="target_lang",
    )

    def run_once():
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.transcribe(
                [str(args.audio)],
                override_config=transcribe_config,
            )
        return output, time.perf_counter() - start

    for _ in range(args.warmup):
        run_once()

    infer_times = []
    result = None
    for _ in range(args.repeats):
        result, infer_seconds = run_once()
        infer_times.append(infer_seconds)
    infer_seconds = statistics.median(infer_times)

    duration = audio_duration(args.audio)
    transcripts = normalize_transcribe_output(result)
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    print(f"model_class={model.__class__.__name__}")
    print(f"device={next(model.parameters()).device}")
    print(f"target_lang={args.target_lang}")
    print(f"audio_seconds={duration:.3f}")
    print(f"restore_seconds={restore_seconds:.2f}")
    print(f"warmup={args.warmup}")
    print(f"repeats={args.repeats}")
    print(f"infer_seconds={infer_seconds:.2f}")
    if len(infer_times) > 1:
        print(f"infer_seconds_all={[round(value, 4) for value in infer_times]}")
    print(f"rtf={infer_seconds / duration:.2f}")
    print(f"max_rss_mib={mib(max_rss):.1f}")
    for index, transcript in enumerate(transcripts):
        print(f"transcript[{index}]={transcript}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
