import argparse
import os
import resource
import statistics
import time
from pathlib import Path
from types import MethodType

import onnxruntime as ort
import soundfile as sf
import torch
from nemo.collections.asr.models import ASRModel
from nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt import (
    HybridRNNTCTCPromptTranscribeConfig,
)
from nemo.core.classes import typecheck

from nemotron_compat import install_nemotron_compat_alias, prompt_vector_for


def mib(value: int) -> float:
    return value / 1024


def audio_duration(path: Path) -> float:
    info = sf.info(path)
    return info.frames / info.samplerate


def normalize_hypotheses(output):
    if isinstance(output, tuple):
        output = output[0]
    if isinstance(output, list):
        return [getattr(item, "text", item) for item in output]
    return [getattr(output, "text", output)]


def to_nemo_encoder_layout(encoded_np):
    encoded = torch.from_numpy(encoded_np)
    return encoded.transpose(1, 2).contiguous().transpose(1, 2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe one WAV with ONNX Runtime encoder and NeMo RNNT decoder.")
    parser.add_argument("model", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--target-lang", default="en-US")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_nemotron_compat_alias()
    typecheck.set_typecheck_enabled(False)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = args.threads
    session_options.inter_op_num_threads = 1
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(args.onnx),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    audio_info = sf.info(args.audio)
    if audio_info.samplerate != 16000:
        raise ValueError(f"Expected 16 kHz WAV, got {audio_info.samplerate} Hz")
    audio_seconds = audio_duration(args.audio)

    restore_start = time.perf_counter()
    model = ASRModel.restore_from(
        restore_path=str(args.model),
        map_location=torch.device("cpu"),
        strict=False,
    )
    model.eval()
    restore_seconds = time.perf_counter() - restore_start

    encoder_timings = []

    def ort_transcribe_forward(self, batch, trcfg):
        audio, audio_lens = batch[0], batch[1]

        preprocess_start = time.perf_counter()
        processed, processed_len = self.preprocessor(input_signal=audio, length=audio_lens)
        prompt = prompt_vector_for(self, trcfg.target_lang, batch_size=processed.shape[0])
        preprocess_seconds = time.perf_counter() - preprocess_start

        encoder_start = time.perf_counter()
        encoded_np, encoded_len_np = session.run(
            ["encoded", "encoded_len"],
            {
                "processed_signal": processed.numpy(),
                "processed_signal_length": processed_len.numpy(),
                "prompt_vector": prompt.numpy(),
            },
        )
        encoder_seconds = time.perf_counter() - encoder_start
        encoder_timings.append((preprocess_seconds, encoder_seconds))

        return {
            "encoded": to_nemo_encoder_layout(encoded_np),
            "encoded_len": torch.from_numpy(encoded_len_np),
        }

    model._transcribe_forward = MethodType(ort_transcribe_forward, model)

    transcribe_config = HybridRNNTCTCPromptTranscribeConfig(
        use_lhotse=False,
        batch_size=1,
        num_workers=0,
        verbose=False,
        target_lang=args.target_lang,
        prompt_field="target_lang",
    )

    def run_once():
        timing_start = len(encoder_timings)
        start = time.perf_counter()
        with torch.inference_mode():
            output = model.transcribe(
                [str(args.audio)],
                override_config=transcribe_config,
            )
        infer = time.perf_counter() - start
        current_timings = encoder_timings[timing_start:]
        preprocess = sum(item[0] for item in current_timings)
        encoder = sum(item[1] for item in current_timings)
        decode_and_overhead = infer - preprocess - encoder
        return output, infer, preprocess, encoder, decode_and_overhead

    for _ in range(args.warmup):
        run_once()

    result = None
    runs = []
    for _ in range(args.repeats):
        result, infer, preprocess, encoder, decode_and_overhead = run_once()
        runs.append((infer, preprocess, encoder, decode_and_overhead))

    infer_seconds = statistics.median(item[0] for item in runs)
    preprocess_seconds = statistics.median(item[1] for item in runs)
    encoder_seconds = statistics.median(item[2] for item in runs)
    decode_and_overhead_seconds = statistics.median(item[3] for item in runs)

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    transcripts = normalize_hypotheses(result)

    print(f"model_class={model.__class__.__name__}")
    print(f"provider={session.get_providers()[0]}")
    print(f"target_lang={args.target_lang}")
    print(f"audio_seconds={audio_seconds:.3f}")
    print(f"restore_seconds={restore_seconds:.2f}")
    print(f"warmup={args.warmup}")
    print(f"repeats={args.repeats}")
    print(f"preprocess_seconds={preprocess_seconds:.4f}")
    print(f"onnx_encoder_seconds={encoder_seconds:.4f}")
    print(f"decode_and_overhead_seconds={decode_and_overhead_seconds:.4f}")
    print(f"infer_seconds={infer_seconds:.4f}")
    if len(runs) > 1:
        print(f"infer_seconds_all={[round(item[0], 4) for item in runs]}")
    print(f"rtf={infer_seconds / audio_seconds:.2f}")
    print(f"max_rss_mib={mib(max_rss):.1f}")
    for index, transcript in enumerate(transcripts):
        print(f"transcript[{index}]={transcript}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
