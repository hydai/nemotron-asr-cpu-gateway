import argparse
import os
import statistics
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from nemo.collections.asr.models import ASRModel
from nemo.core.classes import typecheck

from nemotron_compat import PromptedEncoder, install_nemotron_compat_alias, prompt_vector_for


def load_audio(path: Path):
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    return torch.from_numpy(samples).unsqueeze(0), sample_rate


def timed(fn, repeats: int):
    values = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        values.append(time.perf_counter() - start)
    return result, values


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Nemotron prompted encoder ONNX vs PyTorch.")
    parser.add_argument("model", type=Path)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--target-lang", default="en-US")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_nemotron_compat_alias()
    typecheck.set_typecheck_enabled(False)

    audio, sample_rate = load_audio(args.audio)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz WAV for this smoke test, got {sample_rate} Hz")
    audio_len = torch.tensor([audio.shape[1]], dtype=torch.long)

    model = ASRModel.restore_from(
        restore_path=str(args.model),
        map_location=torch.device("cpu"),
        strict=False,
    )
    model.eval()
    encoder = PromptedEncoder(model).eval()
    prompt = prompt_vector_for(model, args.target_lang, batch_size=1)

    with torch.inference_mode():
        processed, processed_len = encoder.preprocess(audio, audio_len)

    def run_torch():
        with torch.inference_mode():
            return encoder(processed, processed_len, prompt)

    for _ in range(args.warmup):
        run_torch()
    (torch_encoded, torch_len), torch_times = timed(run_torch, args.repeats)

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = args.threads
    session_options.inter_op_num_threads = 1
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(args.onnx),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    ort_inputs = {
        "processed_signal": processed.numpy(),
        "processed_signal_length": processed_len.numpy(),
        "prompt_vector": prompt.numpy(),
    }

    def run_ort():
        return session.run(["encoded", "encoded_len"], ort_inputs)

    for _ in range(args.warmup):
        run_ort()
    (ort_encoded, ort_len), ort_times = timed(run_ort, args.repeats)

    torch_np = torch_encoded.detach().numpy()
    len_np = torch_len.detach().numpy()
    max_abs_diff = float(np.max(np.abs(torch_np - ort_encoded)))
    len_equal = bool(np.array_equal(len_np, ort_len))
    audio_seconds = audio.shape[1] / sample_rate

    print(f"provider={session.get_providers()[0]}")
    print(f"audio_seconds={audio_seconds:.3f}")
    print(f"processed_shape={tuple(processed.shape)}")
    print(f"encoded_shape={tuple(torch_encoded.shape)}")
    print(f"encoded_len_torch={len_np.tolist()}")
    print(f"encoded_len_onnx={ort_len.tolist()}")
    print(f"encoded_len_equal={len_equal}")
    print(f"max_abs_diff={max_abs_diff:.6f}")
    print(f"torch_encoder_median_seconds={statistics.median(torch_times):.4f}")
    print(f"onnx_encoder_median_seconds={statistics.median(ort_times):.4f}")
    print(f"torch_encoder_rtf={statistics.median(torch_times) / audio_seconds:.3f}")
    print(f"onnx_encoder_rtf={statistics.median(ort_times) / audio_seconds:.3f}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
