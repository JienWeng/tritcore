"""Tests for packed ternary inference (BP2_200, T5_160, Triton, and CUDA C++/PTX)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tritcore.format.bitpack import pack_bp2, pack_t5, unpack_bp2
from tritcore.kernels.cuda_ptx import (
    bp2_gemv_int32_ptx,
    bp2_gemv_ptx,
    has_cuda_ptx,
    t5_gemv_int32_ptx,
    t5_gemv_ptx,
    unpack_t5_to_bp2,
)
from tritcore.kernels.ref_ops import exact_int32_ternary_matmul, quant_act_int8_absmax
from tritcore.kernels.triton_gemv_bp2 import triton_gemv_bp2, triton_gemv_bp2_int32
from tritcore.kernels.triton_gemv_t5 import triton_gemv_t5, triton_gemv_t5_int32
from tritcore.kernels.triton_qat import has_triton
from tritcore.nn.bitlinear import BitLinear
from tritcore.nn.packed_linear import PackedTernaryLinear


@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (256, 512)])
def test_exact_int32_packed_parity_cpu(shape: tuple[int, int]) -> None:
    torch.manual_seed(33)
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8)
    x_int8 = torch.randint(-127, 128, (5, k), dtype=torch.int8)
    ref = exact_int32_ternary_matmul(x_int8, w_q)

    bp2 = pack_bp2(w_q, tile_m=128, tile_k=64, swizzle=True)
    t5 = pack_t5(w_q, pad_k_multiple=80)

    assert torch.equal(triton_gemv_bp2_int32(x_int8, bp2), ref)
    assert torch.equal(triton_gemv_t5_int32(x_int8, t5, decode_mode="mulshift"), ref)
    assert torch.equal(triton_gemv_t5_int32(x_int8, t5, decode_mode="lut"), ref)


@pytest.mark.parametrize("fmt", ["BP2_200", "T5_160"])
@pytest.mark.parametrize("subln", [True, False])
@pytest.mark.parametrize("use_bias", [True, False])
@pytest.mark.parametrize("group_size", [None, 64])
def test_bitlinear_to_packed_linear_parity_and_bitbin(
    tmp_path: Path,
    fmt: str,
    subln: bool,
    use_bias: bool,
    group_size: int | None,
) -> None:
    torch.manual_seed(77)
    layer = BitLinear(131, 67, bias=use_bias, mode="ste_ref", subln=subln, group_size=group_size)
    x = torch.randn(2, 5, 131, dtype=torch.float32)

    y_qat = layer(x).detach()
    packed = PackedTernaryLinear.from_bitlinear(layer, fmt=fmt, backend="ref")  # type: ignore[arg-type]
    y_packed = packed(x)
    assert y_packed.shape == y_qat.shape
    assert torch.allclose(y_packed, y_qat, atol=1e-4, rtol=1e-4)
    assert packed.memory_bytes() > 0

    ckpt = tmp_path / f"layer_{fmt}.bitbin"
    packed.save_bitbin(ckpt)
    reloaded = PackedTernaryLinear.load_bitbin(ckpt, backend="ref")
    # FP16 scale storage in .bitbin introduces minor ~1e-3 rounding difference.
    y_reloaded = reloaded(x)
    assert torch.allclose(y_reloaded, y_packed, atol=2e-3, rtol=2e-3)

    # Verify .to(device) moves registered buffers cleanly (CPU round-trip).
    moved = reloaded.to("cpu")
    assert torch.equal(moved(x), y_reloaded)


@pytest.mark.skipif(not torch.cuda.is_available() or not has_triton(), reason="CUDA + Triton required")
@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (768, 3072)])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 64])
def test_cuda_triton_packed_gemv_parity(shape: tuple[int, int], batch: int) -> None:
    torch.manual_seed(101 + batch)
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    x_fp = torch.randn(batch, k, dtype=torch.float32, device="cuda")
    x_i8, sx = quant_act_int8_absmax(x_fp)
    scales = torch.rand(m, 1, dtype=torch.float32, device="cuda") + 0.1
    bias = torch.randn(m, dtype=torch.float32, device="cuda")

    ref_i32 = exact_int32_ternary_matmul(x_i8, w_q)
    ref_fp = ref_i32.float() * sx * scales.view(1, m) + bias.view(1, m)

    bp2 = pack_bp2(w_q, scales=scales, tile_m=128, tile_k=64, swizzle=True)
    t5 = pack_t5(w_q, scales=scales, pad_k_multiple=80)

    assert torch.equal(triton_gemv_bp2_int32(x_i8, bp2), ref_i32)
    assert torch.equal(triton_gemv_t5_int32(x_i8, t5, decode_mode="mulshift"), ref_i32)
    assert torch.equal(triton_gemv_t5_int32(x_i8, t5, decode_mode="lut"), ref_i32)

    assert torch.allclose(triton_gemv_bp2(x_i8, sx, bp2, bias=bias), ref_fp, atol=1e-3, rtol=1e-3)
    assert torch.allclose(
        triton_gemv_t5(x_i8, sx, t5, bias=bias, decode_mode="mulshift"), ref_fp, atol=1e-3, rtol=1e-3
    )
    assert torch.allclose(
        triton_gemv_t5(x_i8, sx, t5, bias=bias, decode_mode="lut"), ref_fp, atol=1e-3, rtol=1e-3
    )


@pytest.mark.skipif(not has_cuda_ptx(), reason="CUDA + nvcc required for CUDA C++/PTX extension")
@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (768, 3072)])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 64])
def test_cuda_ptx_gemv_exact_parity(shape: tuple[int, int], batch: int) -> None:
    torch.manual_seed(202 + batch)
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    x_fp = torch.randn(batch, k, dtype=torch.float32, device="cuda")
    x_i8, sx = quant_act_int8_absmax(x_fp)
    scales = torch.rand(m, 1, dtype=torch.float32, device="cuda") + 0.1
    bias = torch.randn(m, dtype=torch.float32, device="cuda")

    ref_i32 = exact_int32_ternary_matmul(x_i8, w_q)
    ref_fp = ref_i32.float() * sx * scales.view(1, m) + bias.view(1, m)

    bp2 = pack_bp2(w_q, scales=scales, tile_m=128, tile_k=64, swizzle=True)
    t5 = pack_t5(w_q, scales=scales, pad_k_multiple=80)

    assert torch.equal(bp2_gemv_int32_ptx(x_i8, bp2), ref_i32)
    assert torch.equal(t5_gemv_int32_ptx(x_i8, t5), ref_i32)
    assert torch.allclose(bp2_gemv_ptx(x_i8, sx, bp2, bias=bias), ref_fp, atol=1e-3, rtol=1e-3)
    assert torch.allclose(t5_gemv_ptx(x_i8, sx, t5, bias=bias), ref_fp, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not has_cuda_ptx(), reason="CUDA + nvcc required for GPU T5->BP2 unpack")
@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (512, 1024)])
def test_t5_to_bp2_gpu_unpack_and_auto_dispatch(tmp_path: Path, shape: tuple[int, int]) -> None:
    torch.manual_seed(606)
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    scales = torch.rand(m, 1, dtype=torch.float32, device="cuda") + 0.1
    t5 = pack_t5(w_q, scales=scales, pad_k_multiple=80)
    bp2_from_t5 = unpack_t5_to_bp2(t5)
    assert bp2_from_t5.fmt == "BP2_200"
    assert bp2_from_t5.swizzled
    assert torch.equal(unpack_bp2(bp2_from_t5), w_q)

    # Verify .bitbin T5_160 load with unpack_to_bp2=True vs direct T5_160 execution + auto-dispatch.
    layer = BitLinear(k, m, bias=True, mode="ste_ref", subln=False).cuda()
    packed_t5 = PackedTernaryLinear.from_bitlinear(layer, fmt="T5_160", backend="auto").cuda()
    ckpt = tmp_path / f"t5_{m}x{k}.bitbin"
    packed_t5.save_bitbin(ckpt)

    reloaded_t5 = PackedTernaryLinear.load_bitbin(ckpt, backend="auto", unpack_to_bp2=False, device="cuda")
    reloaded_bp2 = PackedTernaryLinear.load_bitbin(ckpt, backend="auto", unpack_to_bp2=True, device="cuda")
    converted_bp2 = reloaded_t5.to_bp2()
    assert reloaded_t5.fmt == "T5_160"
    assert reloaded_bp2.fmt == "BP2_200"
    assert converted_bp2.fmt == "BP2_200"

    for b, expected_backend in [(1, "cuda_ptx"), (4, "cuda_ptx"), (7, "cuda_ptx"), (8, "triton"), (16, "triton")]:
        x = torch.randn(b, k, device="cuda")
        y_t5 = reloaded_t5(x)
        y_bp2 = reloaded_bp2(x)
        y_conv = converted_bp2(x)
        assert reloaded_bp2.last_backend == expected_backend
        assert torch.allclose(y_bp2, y_t5, atol=1e-3, rtol=1e-3)
        assert torch.allclose(y_conv, y_t5, atol=1e-3, rtol=1e-3)
