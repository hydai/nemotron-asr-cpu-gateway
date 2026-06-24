import argparse
import os
import time
from pathlib import Path

import soundfile as sf
import torch
from nemo.collections.asr.models import ASRModel
from nemo.core.classes import typecheck

from nemotron_compat import PromptedEncoder, install_nemotron_compat_alias, prompt_vector_for


def load_audio(path: Path):
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    return torch.from_numpy(samples).unsqueeze(0), sample_rate


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Nemotron prompted encoder to ONNX.")
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path, help="Example WAV used to trace representative feature shapes.")
    parser.add_argument("--output", type=Path, default=Path("outputs/onnx/nemotron_prompted_encoder.onnx"))
    parser.add_argument("--target-lang", default="en-US")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_nemotron_compat_alias()
    typecheck.set_typecheck_enabled(False)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    audio, sample_rate = load_audio(args.audio)
    if sample_rate != 16000:
        raise ValueError(f"Expected 16 kHz WAV for this smoke test, got {sample_rate} Hz")
    audio_len = torch.tensor([audio.shape[1]], dtype=torch.long)

    restore_start = time.perf_counter()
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
        encoded, encoded_len = encoder(processed, processed_len, prompt)
    restore_seconds = time.perf_counter() - restore_start

    export_start = time.perf_counter()
    with torch.inference_mode():
        torch.onnx.export(
            encoder,
            (processed, processed_len, prompt),
            str(args.output),
            input_names=["processed_signal", "processed_signal_length", "prompt_vector"],
            output_names=["encoded", "encoded_len"],
            dynamic_axes={
                "processed_signal": {0: "batch", 2: "feature_frames"},
                "processed_signal_length": {0: "batch"},
                "prompt_vector": {0: "batch"},
                "encoded": {0: "batch", 2: "encoded_frames"},
                "encoded_len": {0: "batch"},
            },
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    export_seconds = time.perf_counter() - export_start

    print(f"output={args.output}")
    print(f"sample_rate={sample_rate}")
    print(f"processed_shape={tuple(processed.shape)}")
    print(f"encoded_shape={tuple(encoded.shape)}")
    print(f"encoded_len={encoded_len.tolist()}")
    print(f"restore_seconds={restore_seconds:.2f}")
    print(f"export_seconds={export_seconds:.2f}")
    print(f"output_size_mib={args.output.stat().st_size / 1024 / 1024:.1f}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
