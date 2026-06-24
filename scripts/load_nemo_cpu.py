import argparse
import os
import resource
import time
from pathlib import Path

import torch
from nemo.collections.asr.models import ASRModel
from nemotron_compat import install_nemotron_compat_alias


def mib(value: int) -> float:
    return value / 1024


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a NeMo ASR .nemo model on CPU.")
    parser.add_argument("model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    install_nemotron_compat_alias()

    start = time.perf_counter()
    model = ASRModel.restore_from(
        restore_path=str(args.model),
        map_location=torch.device("cpu"),
        strict=False,
    )
    model.eval()
    elapsed = time.perf_counter() - start

    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(f"model_class={model.__class__.__name__}")
    print(f"device={next(model.parameters()).device}")
    print(f"torch_threads={torch.get_num_threads()}")
    print(f"restore_seconds={elapsed:.2f}")
    print(f"max_rss_mib={mib(max_rss):.1f}")


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
