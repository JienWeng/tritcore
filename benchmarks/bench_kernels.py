"""Kernel benchmark suite for tritcore packed ternary inference.

Compares on realistic LLM projection shapes (768x768, 768x3072, 2048x8192,
4096x14336) and batch sizes (1, 4, 16, 64):
- BF16 ``nn.Linear``
- INT4 group-128 weight-only baseline
- ``BP2_200`` (Triton + CUDA C++/PTX)
- ``T5_160`` (Triton + CUDA C++/PTX)
- ``Double-Sparse`` (80% zero ``BLOCK_K=64`` activation blocks)

Uses CUDA Graphs for small-batch decode latency on CUDA, computes effective
HBM bandwidth (GB/s), weight memory footprint (MB), and pynvml energy (mJ/call)
when available.
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tritcore.format.bitpack import pack_bp2, pack_t5, quantize_weights_absmean
from tritcore.kernels.cuda_ptx import (
    bp2_gemv_ptx,
    build_activation_block_mask_ptx,
    ds_bp2_gemv_ptx,
    has_cuda_ptx,
    t5_gemv_ptx,
)
from tritcore.kernels.ref_ops import quant_act_int8_absmax
from tritcore.kernels.triton_double_sparse import (
    build_activation_block_mask,
    triton_double_sparse,
)
from tritcore.kernels.triton_gemv_bp2 import triton_gemv_bp2
from tritcore.kernels.triton_gemv_t5 import triton_gemv_t5
from tritcore.kernels.triton_qat import has_triton

DEFAULT_SHAPES: list[tuple[int, int]] = [
    (768, 768),
    (768, 3072),
    (2048, 8192),
    (4096, 14336),
]
DEFAULT_BATCHES: list[int] = [1, 4, 16, 64]


def _pack_int4_group128(w: Tensor, group_size: int = 128) -> tuple[Tensor, Tensor]:
    """Simple symmetric INT4 group-wise packed baseline (2 weights per uint8)."""
    m, k = w.shape
    num_g = math.ceil(k / group_size)
    k_pad = num_g * group_size
    w_pad = F.pad(w.float(), (0, k_pad - k), value=0.0).view(m, num_g, group_size)
    scale = (w_pad.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-5)
    q = (w_pad / scale).round().clamp(-8, 7).to(torch.int8) + 8  # [0, 15]
    q_flat = q.view(m, k_pad).to(torch.uint8)
    packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).contiguous()
    return packed, scale.squeeze(-1).to(torch.float16).contiguous()


def _int4_baseline_forward(
    x: Tensor,
    packed: Tensor,
    scales: Tensor,
    orig_k: int,
    group_size: int = 128,
) -> Tensor:
    m = packed.shape[0]
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    w_u = torch.stack([lo, hi], dim=-1).view(m, -1)
    s_exp = scales.float().repeat_interleave(group_size, dim=-1)[:, :orig_k]
    w_fp = (w_u[:, :orig_k].float() * s_exp).to(x.dtype)
    return F.linear(x, w_fp)


def _try_init_nvml():
    if not torch.cuda.is_available():
        return None
    try:
        import pynvml

        pynvml.nvmlInit()
        idx = torch.cuda.current_device()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx)
    except Exception:
        return None


def _measure_energy_mj(nvml_ctx, fn: Callable[[], object], iters: int) -> str:
    if nvml_ctx is None:
        return "N/A"
    pynvml, handle = nvml_ctx
    try:
        torch.cuda.synchronize()
        p0 = pynvml.nvmlDeviceGetPowerUsage(handle)  # milliwatts
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        p1 = pynvml.nvmlDeviceGetPowerUsage(handle)
        avg_mw = 0.5 * (p0 + p1)
        mj_per_call = (avg_mw * dt) / max(iters, 1)
        return f"{mj_per_call:.3f}"
    except Exception:
        return "N/A"


def _benchmark_fn(
    fn: Callable[[], object],
    *,
    warmup: int,
    iters: int,
    use_cuda_graph: bool,
) -> float:
    """Return median/mean latency in milliseconds."""
    if not torch.cuda.is_available():
        for _ in range(warmup):
            fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / max(iters, 1)

    if use_cuda_graph:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(max(warmup, 3)):
                fn()
        torch.cuda.current_stream().wait_stream(stream)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            fn()
        torch.cuda.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            g.replay()
        end.record()
        torch.cuda.synchronize()
        return float(start.elapsed_time(end)) / max(iters, 1)

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return float(start.elapsed_time(end)) / max(iters, 1)


def _make_block_sparse_x(batch: int, k: int, sparsity: float, device: torch.device) -> Tensor:
    x = torch.randn(batch, k, dtype=torch.float32, device=device)
    block_k = 64
    num_blocks = math.ceil(k / block_k)
    keep_blocks = max(1, int(round(num_blocks * (1.0 - sparsity))))
    keep_mask = torch.zeros((batch, num_blocks), dtype=torch.bool, device=device)
    for b in range(batch):
        idx = torch.randperm(num_blocks, device=device)[:keep_blocks]
        keep_mask[b, idx] = True
    pad_k = num_blocks * block_k
    x_pad = F.pad(x, (0, pad_k - k), value=0.0).view(batch, num_blocks, block_k)
    x_pad = torch.where(keep_mask.unsqueeze(-1), x_pad, torch.zeros_like(x_pad))
    return x_pad.reshape(batch, pad_k)[:, :k].contiguous()


def run_benchmark(
    shapes: list[tuple[int, int]],
    batches: list[int],
    warmup: int,
    iters: int,
    no_cuda_graphs: bool,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"tritcore kernel benchmark | device={device} | triton={has_triton()} | cuda_ptx={has_cuda_ptx()}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(device)}")
    nvml_ctx = _try_init_nvml()

    header = (
        f"{'Shape (MxK)':>12} | {'B':>3} | {'Kernel':>18} | {'Latency(ms)':>11} | "
        f"{'BW(GB/s)':>9} | {'Wt(MB)':>7} | {'mJ/call':>8}"
    )
    print(header)
    print("-" * len(header))

    for k_dim, m_dim in shapes:
        torch.manual_seed(0)
        lin_bf16 = nn.Linear(k_dim, m_dim, bias=False).to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
        w_fp32 = lin_bf16.weight.detach().float().contiguous()
        w_q, scales = quantize_weights_absmean(w_fp32, group_size=None)
        bp2 = pack_bp2(w_q, scales=scales, tile_m=128, tile_k=64, swizzle=True).to(device)
        t5 = pack_t5(w_q, scales=scales, pad_k_multiple=80).to(device)
        int4_p, int4_s = _pack_int4_group128(w_fp32, group_size=128)
        int4_p, int4_s = int4_p.to(device), int4_s.to(device)

        wt_bytes_bf16 = m_dim * k_dim * (2 if device.type == "cuda" else 4)
        wt_bytes_int4 = int4_p.numel() + int4_s.numel() * 2
        wt_bytes_bp2 = bp2.nbytes()
        wt_bytes_t5 = t5.nbytes()

        for b in batches:
            use_cg = device.type == "cuda" and (not no_cuda_graphs) and b <= 16
            x_bf16 = torch.randn(b, k_dim, device=device, dtype=lin_bf16.weight.dtype)
            x_fp32 = x_bf16.float()
            x_i8, sx = quant_act_int8_absmax(x_fp32)
            x_sp = _make_block_sparse_x(b, k_dim, sparsity=0.80, device=device)
            x_sp_i8, sx_sp = quant_act_int8_absmax(x_sp)
            sp_mask = build_activation_block_mask(x_sp_i8, block_k=64)

            cases: list[tuple[str, int, Callable[[], object]]] = [
                ("bf16_linear", wt_bytes_bf16, lambda: lin_bf16(x_bf16)),
                ("int4_g128", wt_bytes_int4, lambda: _int4_baseline_forward(x_bf16, int4_p, int4_s, k_dim)),
                ("bp2_triton", wt_bytes_bp2, lambda: triton_gemv_bp2(x_i8, sx, bp2)),
                ("t5_triton", wt_bytes_t5, lambda: triton_gemv_t5(x_i8, sx, t5)),
                ("ds80_triton", int(wt_bytes_bp2 * 0.2), lambda: triton_double_sparse(x_sp_i8, sx_sp, bp2, sp_mask, block_k=64)),
            ]
            if has_cuda_ptx():
                sp_mask_ptx = build_activation_block_mask_ptx(x_sp_i8)
                cases.append(("bp2_cuda_ptx", wt_bytes_bp2, lambda: bp2_gemv_ptx(x_i8, sx, bp2)))
                cases.append(("t5_cuda_ptx", wt_bytes_t5, lambda: t5_gemv_ptx(x_i8, sx, t5)))
                cases.append(
                    (
                        "ds_bp2_cuda_ptx",
                        int(wt_bytes_bp2 * 0.2),
                        lambda: ds_bp2_gemv_ptx(x_sp_i8, sx_sp, bp2, sp_mask_ptx),
                    )
                )

            for name, wt_bytes, fn in cases:
                lat_ms = _benchmark_fn(fn, warmup=warmup, iters=iters, use_cuda_graph=use_cg)
                total_bytes = wt_bytes + b * k_dim + b * m_dim * 4
                bw_gbs = (total_bytes / (lat_ms * 1e-3)) / 1e9 if lat_ms > 0 else 0.0
                mj_str = _measure_energy_mj(nvml_ctx, fn, max(iters // 2, 1)) if device.type == "cuda" else "N/A"
                print(
                    f"{f'{m_dim}x{k_dim}':>12} | {b:>3} | {name:>18} | {lat_ms:>11.4f} | "
                    f"{bw_gbs:>9.1f} | {wt_bytes / (1024 * 1024):>7.2f} | {mj_str:>8}"
                )

    if nvml_ctx is not None:
        pynvml, _ = nvml_ctx
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark tritcore packed ternary kernels.")
    parser.add_argument("--quick", action="store_true", help="Run reduced shape/batch matrix.")
    parser.add_argument("--cpu-smoke", action="store_true", help="Tiny CPU smoke test.")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--no-cuda-graphs", action="store_true")
    parser.add_argument(
        "--shapes",
        type=str,
        default="",
        help="Comma-separated MxK shapes, e.g. '14336x4096,4096x4096'.",
    )
    parser.add_argument(
        "--batches",
        type=str,
        default="",
        help="Comma-separated batch sizes, e.g. '1,4,8,16'.",
    )
    args = parser.parse_args()

    if args.cpu_smoke:
        shapes = [(128, 128)]
        batches = [1, 4]
        warmup, iters = 1, 2
    elif args.quick:
        shapes = [(768, 768), (768, 3072)]
        batches = [1, 16]
        warmup, iters = 5, 20
    else:
        shapes = DEFAULT_SHAPES
        batches = DEFAULT_BATCHES
        warmup, iters = args.warmup, args.iters

    if args.shapes:
        shapes = []
        for item in args.shapes.split(","):
            m_str, k_str = item.strip().lower().split("x")
            # Internal tuple convention is (K, M)
            shapes.append((int(k_str), int(m_str)))
    if args.batches:
        batches = [int(b.strip()) for b in args.batches.split(",") if b.strip()]

    run_benchmark(shapes, batches, warmup, iters, args.no_cuda_graphs)


if __name__ == "__main__":
    main()
