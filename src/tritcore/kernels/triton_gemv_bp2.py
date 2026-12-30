"""Triton packed inference kernel for ``BP2_200`` split-bitplane ternary weights.

Loads ``pos_plane`` and ``neg_plane`` ``uint32`` words directly from HBM into
registers, unpacks 32 ternary weights per word with pure bitwise operations
(``>>``, ``&``, ``sub``), accumulates exact ``int32`` dot products against
``int8`` activations, and rescales once at the epilogue for per-row weights.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from tritcore.format.bitpack import PackedTernaryTensor, unpack_bp2
from tritcore.kernels.ref_ops import exact_int32_ternary_matmul, rescale_ternary_matmul

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _bp2_gemv_small_kernel(
        x_ptr,
        pos_ptr,
        neg_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        B,
        M,
        K,
        K_WORDS,
        NUM_TK,
        stride_xb,
        stride_ob,
        stride_om,
        TILE_M: tl.constexpr,
        TILE_K_WORDS: tl.constexpr,
        SWIZZLED: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        RETURN_INT32: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_m = offs_m < M
        mask_b = offs_b < B
        shifts = tl.arange(0, 32)

        acc_i32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.int32)
        acc_f32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)

        if SWIZZLED:
            tm = offs_m // TILE_M
            rm = offs_m % TILE_M
            row_word_base = tm * (NUM_TK * TILE_M * TILE_K_WORDS) + rm * TILE_K_WORDS
        else:
            row_word_base = offs_m * K_WORDS

        for kw in range(0, K_WORDS):
            if SWIZZLED:
                tk = kw // TILE_K_WORDS
                rk = kw % TILE_K_WORDS
                w_idx = row_word_base + tk * (TILE_M * TILE_K_WORDS) + rk
            else:
                w_idx = row_word_base + kw

            pos_w = tl.load(pos_ptr + w_idx, mask=mask_m, other=0)
            neg_w = tl.load(neg_ptr + w_idx, mask=mask_m, other=0)
            pos_bits = (pos_w[:, None] >> shifts[None, :]) & 1
            neg_bits = (neg_w[:, None] >> shifts[None, :]) & 1
            w_tile = pos_bits - neg_bits

            k_offs = kw * 32 + tl.arange(0, 32)
            x_mask = mask_b[:, None] & (k_offs[None, :] < K)
            x_tile = tl.load(x_ptr + offs_b[:, None] * stride_xb + k_offs[None, :], mask=x_mask, other=0).to(tl.int32)

            dot = tl.sum(x_tile[:, None, :] * w_tile[None, :, :], axis=2)
            if GROUP_SIZE > 0 and not RETURN_INT32:
                g = (kw * 32) // GROUP_SIZE
                num_g = tl.cdiv(K, GROUP_SIZE)
                sw_g = tl.load(sw_ptr + offs_m * num_g + g, mask=mask_m, other=0.0).to(tl.float32)
                acc_f32 += dot.to(tl.float32) * sw_g[None, :]
            else:
                acc_i32 += dot

        out_mask = mask_b[:, None] & mask_m[None, :]
        out_ptrs = out_ptr + offs_b[:, None] * stride_ob + offs_m[None, :] * stride_om
        if RETURN_INT32:
            tl.store(out_ptrs, acc_i32, mask=out_mask)
        else:
            sx = tl.load(sx_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
            if GROUP_SIZE > 0:
                res = acc_f32 * sx[:, None]
            else:
                sw = tl.load(sw_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                res = acc_i32.to(tl.float32) * sx[:, None] * sw[None, :]
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                res = res + bias[None, :]
            tl.store(out_ptrs, res, mask=out_mask)

    @triton.jit
    def _bp2_gemm_batched_kernel(
        x_ptr,
        pos_ptr,
        neg_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        B,
        M,
        K,
        K_WORDS,
        NUM_TK,
        stride_xb,
        stride_ob,
        stride_om,
        TILE_M: tl.constexpr,
        TILE_K_WORDS: tl.constexpr,
        SWIZZLED: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        RETURN_INT32: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K_WORDS: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_m = offs_m < M
        mask_b = offs_b < B
        shifts = tl.arange(0, 32)
        kw_local = tl.arange(0, BLOCK_K_WORDS)
        BLOCK_K: tl.constexpr = BLOCK_K_WORDS * 32

        acc_i32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.int32)
        acc_f32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.float32)

        if SWIZZLED:
            tm = offs_m // TILE_M
            rm = offs_m % TILE_M
            row_word_base = tm * (NUM_TK * TILE_M * TILE_K_WORDS) + rm * TILE_K_WORDS
        else:
            row_word_base = offs_m * K_WORDS

        for kw_base in range(0, K_WORDS, BLOCK_K_WORDS):
            kw_offs = kw_base + kw_local
            kw_mask = kw_offs < K_WORDS
            if SWIZZLED:
                tk = kw_offs // TILE_K_WORDS
                rk = kw_offs % TILE_K_WORDS
                w_idx = row_word_base[:, None] + tk[None, :] * (TILE_M * TILE_K_WORDS) + rk[None, :]
            else:
                w_idx = row_word_base[:, None] + kw_offs[None, :]

            w_mask = mask_m[:, None] & kw_mask[None, :]
            pos_w = tl.load(pos_ptr + w_idx, mask=w_mask, other=0)
            neg_w = tl.load(neg_ptr + w_idx, mask=w_mask, other=0)
            pos_bits = ((pos_w[:, :, None] >> shifts[None, None, :]) & 1).to(tl.int8)
            neg_bits = ((neg_w[:, :, None] >> shifts[None, None, :]) & 1).to(tl.int8)
            w_i8 = tl.reshape(pos_bits - neg_bits, (BLOCK_M, BLOCK_K))

            k_offs = kw_base * 32 + tl.arange(0, BLOCK_K)
            x_mask = mask_b[:, None] & (k_offs[None, :] < K)
            x_i8 = tl.load(x_ptr + offs_b[:, None] * stride_xb + k_offs[None, :], mask=x_mask, other=0).to(tl.int8)

            if GROUP_SIZE > 0 and not RETURN_INT32:
                dot = tl.dot(x_i8, tl.trans(w_i8), out_dtype=tl.int32)
                g = (kw_base * 32) // GROUP_SIZE
                num_g = tl.cdiv(K, GROUP_SIZE)
                sw_g = tl.load(sw_ptr + offs_m * num_g + g, mask=mask_m, other=0.0).to(tl.float32)
                acc_f32 += dot.to(tl.float32) * sw_g[None, :]
            else:
                acc_i32 = tl.dot(x_i8, tl.trans(w_i8), acc_i32, out_dtype=tl.int32)

        out_mask = mask_b[:, None] & mask_m[None, :]
        out_ptrs = out_ptr + offs_b[:, None] * stride_ob + offs_m[None, :] * stride_om
        if RETURN_INT32:
            tl.store(out_ptrs, acc_i32, mask=out_mask)
        else:
            sx = tl.load(sx_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
            if GROUP_SIZE > 0:
                res = acc_f32 * sx[:, None]
            else:
                sw = tl.load(sw_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                res = acc_i32.to(tl.float32) * sx[:, None] * sw[None, :]
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                res = res + bias[None, :]
            tl.store(out_ptrs, res, mask=out_mask)


def _launch_bp2(
    x_int8: Tensor,
    scale_x: Tensor | None,
    packed: PackedTernaryTensor,
    bias: Tensor | None,
    return_int32: bool,
    out_dtype: torch.dtype,
) -> Tensor:
    if packed.fmt != "BP2_200" or packed.pos_plane is None or packed.neg_plane is None:
        raise ValueError("Expected a BP2_200 PackedTernaryTensor")

    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    _, k_pad = packed.padded_shape
    x_2d = x_int8.reshape(-1, k).contiguous()
    b = x_2d.shape[0]
    if b == 0 or m == 0:
        dt = torch.int32 if return_int32 else out_dtype
        return torch.zeros((*lead_shape, m), dtype=dt, device=x_int8.device)

    gs = packed.group_size
    can_triton_gs = (gs is None) or (gs % 32 == 0)

    if not (x_2d.is_cuda and HAS_TRITON and can_triton_gs):
        w_q = unpack_bp2(packed).to(x_2d.device)
        if return_int32:
            return exact_int32_ternary_matmul(x_2d, w_q).reshape(*lead_shape, m)
        assert scale_x is not None
        return rescale_ternary_matmul(
            x_2d,
            scale_x.reshape(b, 1),
            w_q,
            packed.scales.to(x_2d.device),
            group_size=gs,
            bias=None if bias is None else bias.to(x_2d.device),
            out_dtype=out_dtype,
        ).reshape(*lead_shape, m)

    k_words = k_pad // 32
    pos_flat = packed.pos_plane.contiguous().view(-1)
    neg_flat = packed.neg_plane.contiguous().view(-1)
    tile_m = packed.tile_m if packed.swizzled else 1
    tile_k_words = (packed.tile_k // 32) if packed.swizzled else 1
    num_tk = (k_pad // packed.tile_k) if packed.swizzled else 1
    gs_int = 0 if gs is None else int(gs)

    out_buf = torch.empty(
        (b, m),
        dtype=torch.int32 if return_int32 else torch.float32,
        device=x_2d.device,
    )
    sx_ptr = scale_x.reshape(b).float().contiguous() if (not return_int32 and scale_x is not None) else out_buf
    sw_ptr = packed.scales.float().contiguous().view(-1) if not return_int32 else out_buf
    has_bias = (bias is not None) and (not return_int32)
    bias_ptr = bias.float().contiguous() if has_bias and bias is not None else out_buf

    if b < 8:
        if b == 1:
            block_b, block_m, num_warps = 1, 32, 4
        elif b <= 4:
            block_b, block_m, num_warps = 4, 16, 4
        else:
            block_b, block_m, num_warps = 8, 16, 4
        grid = (math.ceil(m / block_m), math.ceil(b / block_b))
        _bp2_gemv_small_kernel[grid](
            x_2d,
            pos_flat,
            neg_flat,
            sx_ptr,
            sw_ptr,
            bias_ptr,
            out_buf,
            b,
            m,
            k,
            k_words,
            num_tk,
            x_2d.stride(0),
            out_buf.stride(0),
            out_buf.stride(1),
            TILE_M=tile_m,
            TILE_K_WORDS=tile_k_words,
            SWIZZLED=packed.swizzled,
            GROUP_SIZE=gs_int,
            HAS_BIAS=has_bias,
            RETURN_INT32=return_int32,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            num_warps=num_warps,
        )
    else:
        # Route B >= 8 (padding B=8..15 to BLOCK_B=16) onto INT8 Tensor Core tl.dot
        # with vectorized 128-bit coalesced loads (BLOCK_K_WORDS=4 -> 128 trits).
        block_b, block_m = 16, 32
        if gs_int > 0 and not return_int32:
            if gs_int % 128 == 0:
                block_k_words = 4
            elif gs_int % 64 == 0:
                block_k_words = 2
            else:
                block_k_words = 1
        else:
            block_k_words = 4
        grid = (math.ceil(m / block_m), math.ceil(b / block_b))
        _bp2_gemm_batched_kernel[grid](
            x_2d,
            pos_flat,
            neg_flat,
            sx_ptr,
            sw_ptr,
            bias_ptr,
            out_buf,
            b,
            m,
            k,
            k_words,
            num_tk,
            x_2d.stride(0),
            out_buf.stride(0),
            out_buf.stride(1),
            TILE_M=tile_m,
            TILE_K_WORDS=tile_k_words,
            SWIZZLED=packed.swizzled,
            GROUP_SIZE=gs_int,
            HAS_BIAS=has_bias,
            RETURN_INT32=return_int32,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            BLOCK_K_WORDS=block_k_words,
            num_warps=4,
            num_stages=2,
        )

    if return_int32:
        return out_buf.reshape(*lead_shape, m)
    return out_buf.to(out_dtype).reshape(*lead_shape, m)


def triton_gemv_bp2_int32(
    x_int8: Tensor,
    packed: PackedTernaryTensor,
) -> Tensor:
    """Compute exact ``int32`` dot product directly over ``BP2_200`` packed weights."""
    return _launch_bp2(x_int8, None, packed, None, return_int32=True, out_dtype=torch.int32)


def triton_gemv_bp2(
    x_int8: Tensor,
    scale_x: Tensor,
    packed: PackedTernaryTensor,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Run ``BP2_200`` packed inference kernel with epilogue rescaling."""
    return _launch_bp2(x_int8, scale_x, packed, bias, return_int32=False, out_dtype=out_dtype)
