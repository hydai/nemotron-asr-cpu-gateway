import argparse
import time
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def mib(path: Path) -> float:
    return path.stat().st_size / 1024 / 1024


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamically quantize a Nemotron prompted encoder ONNX model.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--mode",
        choices=["matmul", "full"],
        default="matmul",
        help="Quantize only MatMul nodes, or all ORT dynamic quantization-supported nodes.",
    )
    parser.add_argument("--no-per-channel", action="store_true")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    op_types = ["MatMul"] if args.mode == "matmul" else None

    start = time.perf_counter()
    quantize_dynamic(
        model_input=args.input,
        model_output=args.output,
        op_types_to_quantize=op_types,
        per_channel=not args.no_per_channel,
        weight_type=QuantType.QInt8,
        use_external_data_format=True,
    )
    seconds = time.perf_counter() - start

    print(f"mode={args.mode}")
    print(f"input={args.input}")
    print(f"output={args.output}")
    print(f"quantize_seconds={seconds:.2f}")
    print(f"output_onnx_mib={mib(args.output):.1f}")
    external_data = args.output.with_name(args.output.name + '.data')
    if external_data.exists():
        print(f"output_data_mib={mib(external_data):.1f}")


if __name__ == "__main__":
    main()
