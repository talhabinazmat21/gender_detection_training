#!/usr/bin/env python3
"""Simple PyTorch CUDA check for NVIDIA GPUs."""

import sys

import torch


def main() -> int:
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("PyTorch cannot detect an NVIDIA CUDA GPU.")
        print("Check that you installed a CUDA-enabled PyTorch build and the NVIDIA driver is working.")
        return 1

    device_count = torch.cuda.device_count()
    print(f"GPU count: {device_count}")

    for index in range(device_count):
        props = torch.cuda.get_device_properties(index)
        vram_gb = props.total_memory / (1024 ** 3)
        print(f"GPU {index}: {torch.cuda.get_device_name(index)}")
        print(f"  VRAM: {vram_gb:.2f} GB")
        print(f"  Compute capability: {props.major}.{props.minor}")

    current = torch.cuda.current_device()
    print(f"Current device: {current}")

    x = torch.tensor([1.0, 2.0, 3.0], device="cuda")
    print(f"Test tensor device: {x.device}")
    print("CUDA test passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
