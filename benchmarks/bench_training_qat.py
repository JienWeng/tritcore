"""Benchmark Eager PyTorch STE vs Fused Triton QAT forward + backward latency & peak VRAM."""

from __future__ import annotations

import argparse
import time

import torch

from tritcore.kernels.triton_qat import has_triton
from tritcore.nn.bitlinear import BitLinear

DEFAULT_SHAPES: list[tuple[int, int, int]] = [
    (4 * 256, 768, 3072),
    (4 * 256, 2048, 8192),
    (2 * 256, 4096, 14336),
]


def _bench_mode(
    mode: str,
    tokens: int,
    in_features: int,
    out_features: int,
    *,
    dtype: torch.dtype,
    device: torch.device,
    warmup: int,
    iters: int,
) -> tuple[float, float]:
    layer = BitLinear(in_features, out_features, bias=False, mode=mode, subln=True).to(device)  # type: ignore[arg-type]
    x = torch.randn(tokens, in_features, device=device, dtype=dtype, requires_grad=True)

    def _step() -> None:
        layer.zero_grad(set_to_none=True)
        if x.grad is not None:
            x.grad = None
        y = layer(x)
        y.sum().backward()

    if device.type == "cuda":
        for _ in range(warmup):
            _step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            _step()
        end.record()
        torch.cuda.synchronize()
        lat_ms = float(start.elapsed_time(end)) / max(iters, 1)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        return lat_ms, peak_mb

    for _ in range(warmup):
        _step()
    t0 = time.perf_counter()
    for _ in range(iters):
        _step()
    lat_ms = (time.perf_counter() - t0) * 1000.0 / max(iters, 1)
    return lat_ms, 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Eager STE vs Fused Triton QAT.")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    if args.cpu_smoke:
        shapes = [(8, 64, 128)]
        warmup, iters = 1, 2
    elif args.quick:
        shapes = [(4 * 128, 768, 3072)]
        warmup, iters = 3, 10
    else:
        shapes = DEFAULT_SHAPES
        warmup, iters = args.warmup, args.iters

    print(f"tritcore QAT benchmark | device={device} | dtype={dtype} | triton={has_triton()}")
    header = f"{'Shape (TxKxM)':>20} | {'Mode':>12} | {'Step(ms)':>10} | {'PeakVRAM(MB)':>12}"
    print(header)
    print("-" * len(header))

    modes = ["ste_ref", "triton_qat"] if has_triton() else ["ste_ref"]
    for t_dim, k_dim, m_dim in shapes:
        for mode in modes:
            lat_ms, peak_mb = _bench_mode(
                mode, t_dim, k_dim, m_dim, dtype=dtype, device=device, warmup=warmup, iters=iters
            )
            print(f"{f'{t_dim}x{k_dim}x{m_dim}':>20} | {mode:>12} | {lat_ms:>10.3f} | {peak_mb:>12.2f}")


if __name__ == "__main__":
    main()
