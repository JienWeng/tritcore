"""Tests for double-sparse ternary inference and activation block bitmaps."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from tritcore.format.bitpack import pack_bp2
from tritcore.kernels.cuda_ptx import (
    build_activation_block_mask_ptx,
    ds_bp2_gemv_int32_ptx,
    ds_bp2_gemv_ptx,
    has_cuda_ptx,
)
from tritcore.kernels.ref_ops import (
    double_sparse_ternary_ref,
    exact_int32_ternary_matmul,
)
from tritcore.kernels.triton_double_sparse import (
    block_mask_sparsity,
    build_activation_block_mask,
    triton_double_sparse,
)
from tritcore.kernels.triton_qat import has_triton
from tritcore.nn.bitlinear import BitLinear
from tritcore.nn.sparse_linear import DoubleSparseBitLinear, relu_squared


def _make_block_sparse_int8(
    batch: int,
    k: int,
    sparsity: float,
    block_k: int = 64,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    num_blocks = math.ceil(k / block_k)
    pad_k = num_blocks * block_k
    x = torch.randint(-127, 128, (batch, pad_k), dtype=torch.int8, device=device).view(
        batch, num_blocks, block_k
    )
    if sparsity >= 1.0:
        x.zero_()
    elif sparsity > 0.0:
        keep = max(1, int(round(num_blocks * (1.0 - sparsity))))
        keep_mask = torch.zeros((batch, num_blocks), dtype=torch.bool, device=device)
        for b in range(batch):
            perm = torch.randperm(num_blocks, device=device)[:keep]
            keep_mask[b, perm] = True
        x = torch.where(keep_mask.unsqueeze(-1), x, torch.zeros_like(x))
    return x.reshape(batch, pad_k)[:, :k].contiguous()


def test_build_activation_block_mask_bits() -> None:
    x = torch.zeros(2, 200, dtype=torch.int8)
    # Row 0: block 0 (0..63) and block 2 (128..191) active -> bits 0 and 2 => 0b0101 = 5
    x[0, 17] = 3
    x[0, 130] = -7
    # Row 1: tail block 3 (192..199) active -> bit 3 => 0b1000 = 8
    x[1, 199] = 1
    mask = build_activation_block_mask(x, block_k=64)
    assert mask.shape == (2, 1)
    assert int(mask[0, 0].item()) == 5
    assert int(mask[1, 0].item()) == 8
    assert math.isclose(block_mask_sparsity(mask, 200, block_k=64), 5.0 / 8.0, abs_tol=1e-6)


@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (256, 512)])
@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.8, 0.95, 1.0])
def test_double_sparse_matches_dense_cpu(shape: tuple[int, int], sparsity: float) -> None:
    torch.manual_seed(55 + int(sparsity * 100))
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8)
    scales = torch.rand(m, 1, dtype=torch.float32) + 0.1
    bias = torch.randn(m, dtype=torch.float32)
    bp2 = pack_bp2(w_q, scales=scales, tile_m=128, tile_k=64, swizzle=True)

    x_i8 = _make_block_sparse_int8(4, k, sparsity, block_k=64)
    sx = torch.rand(4, 1, dtype=torch.float32) + 0.1
    mask = build_activation_block_mask(x_i8, block_k=64)

    dense = exact_int32_ternary_matmul(x_i8, w_q).float() * sx * scales.view(1, m) + bias.view(1, m)
    out = triton_double_sparse(x_i8, sx, bp2, mask, block_k=64, bias=bias)
    ref = double_sparse_ternary_ref(x_i8, w_q, scales, block_k=64, bias=None) * sx + bias.view(1, m)

    assert torch.allclose(out, dense, atol=1e-4, rtol=1e-4)
    assert torch.allclose(out, ref, atol=1e-4, rtol=1e-4)


def test_double_sparse_bitlinear_module_and_relu2() -> None:
    torch.manual_seed(88)
    x = torch.randn(3, 4, 256)
    r2 = relu_squared(x)
    assert torch.equal(r2, F.relu(x).pow(2))

    layer = BitLinear(256, 128, bias=True, mode="ste_ref", subln=False)
    ds = DoubleSparseBitLinear.from_bitlinear(layer, apply_relu2=True, block_k=64, backend="ref")
    # Force two entire 64-element blocks negative so ReLU^2 zeroes them out.
    x_neg = torch.randn(2, 256)
    x_neg[:, :128] = -1.0
    y = ds(x_neg)
    assert y.shape == (2, 128)
    assert ds.last_block_sparsity >= 0.5


@pytest.mark.skipif(not torch.cuda.is_available() or not has_triton(), reason="CUDA + Triton required")
@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (256, 512)])
@pytest.mark.parametrize("batch", [1, 4, 16, 64])
@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.8, 0.95, 1.0])
def test_cuda_triton_double_sparse_parity(
    shape: tuple[int, int],
    batch: int,
    sparsity: float,
) -> None:
    torch.manual_seed(303 + batch + int(sparsity * 100))
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    scales = torch.rand(m, 1, dtype=torch.float32, device="cuda") + 0.1
    bias = torch.randn(m, dtype=torch.float32, device="cuda")
    bp2 = pack_bp2(w_q, scales=scales, tile_m=128, tile_k=64, swizzle=True)

    x_i8 = _make_block_sparse_int8(batch, k, sparsity, block_k=64, device="cuda")
    sx = torch.rand(batch, 1, dtype=torch.float32, device="cuda") + 0.1
    mask = build_activation_block_mask(x_i8, block_k=64)

    dense = exact_int32_ternary_matmul(x_i8, w_q).float() * sx * scales.view(1, m) + bias.view(1, m)
    out = triton_double_sparse(x_i8, sx, bp2, mask, block_k=64, bias=bias)
    assert torch.allclose(out, dense, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not has_cuda_ptx(), reason="CUDA + nvcc required for CUDA C++/PTX extension")
@pytest.mark.parametrize("shape", [(13, 37), (129, 255), (256, 512)])
@pytest.mark.parametrize("batch", [1, 2, 4, 8])
@pytest.mark.parametrize("sparsity", [0.0, 0.5, 0.8, 0.95, 1.0])
def test_cuda_ptx_ds_bp2_exact_parity(
    shape: tuple[int, int],
    batch: int,
    sparsity: float,
) -> None:
    torch.manual_seed(404 + batch + int(sparsity * 100))
    m, k = shape
    w_q = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    scales = torch.rand(m, 1, dtype=torch.float32, device="cuda") + 0.1
    bias = torch.randn(m, dtype=torch.float32, device="cuda")
    bp2 = pack_bp2(w_q, scales=scales, tile_m=128, tile_k=64, swizzle=True)

    x_i8 = _make_block_sparse_int8(batch, k, sparsity, block_k=64, device="cuda")
    sx = torch.rand(batch, 1, dtype=torch.float32, device="cuda") + 0.1

    mask_ref = build_activation_block_mask(x_i8, block_k=64)
    mask_ptx = build_activation_block_mask_ptx(x_i8)
    assert torch.equal(mask_ptx, mask_ref)

    ref_i32 = exact_int32_ternary_matmul(x_i8, w_q)
    ref_fp = ref_i32.float() * sx * scales.view(1, m) + bias.view(1, m)

    out_i32 = ds_bp2_gemv_int32_ptx(x_i8, bp2, mask_ptx)
    out_fp = ds_bp2_gemv_ptx(x_i8, sx, bp2, mask_ptx, bias=bias)
    assert torch.equal(out_i32, ref_i32)
    assert torch.allclose(out_fp, ref_fp, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not has_cuda_ptx(), reason="CUDA + nvcc required for auto-dispatch test")
def test_double_sparse_auto_dispatch_routing() -> None:
    torch.manual_seed(505)
    layer = BitLinear(512, 256, bias=True, mode="ste_ref", subln=False).cuda()
    ds = DoubleSparseBitLinear.from_bitlinear(layer, apply_relu2=True, block_k=64, backend="auto").cuda()

    x_small = torch.randn(4, 512, device="cuda")
    x_small[:, :256] = -1.0
    y_small = ds(x_small)
    assert ds.last_backend == "cuda_ptx"
    assert y_small.shape == (4, 256)

    x_large = torch.randn(16, 512, device="cuda")
    x_large[:, :256] = -1.0
    y_large = ds(x_large)
    assert ds.last_backend == "triton"
    assert y_large.shape == (16, 256)

    ds_ref = DoubleSparseBitLinear.from_bitlinear(layer, apply_relu2=True, block_k=64, backend="ref").cuda()
    assert torch.allclose(y_small, ds_ref(x_small), atol=1e-3, rtol=1e-3)
    assert torch.allclose(y_large, ds_ref(x_large), atol=1e-3, rtol=1e-3)
