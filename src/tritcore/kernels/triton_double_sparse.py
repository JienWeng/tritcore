"""Triton double-sparse FFN kernel skipping zero activation blocks completely.

Builds a 1-bit-per-block activation nonzero mask over ``block_k=64`` blocks.
Inside the K-loop, the kernel checks the block bitmap via a warp-uniform scalar
branch and completely skips HBM weight loads, activation loads, and compute for
all-zero activation blocks.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from tritcore.format.bitpack import PackedTernaryTensor, unpack_bp2
from tritcore.kernels.ref_ops import rescale_ternary_matmul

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
    def _build_block_mask_kernel(
        x_ptr,
        mask_ptr,
        B,
        K,
        NUM_WORDS,
        stride_xb,
        stride_mb,
        BLOCK_K: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_b = tl.program_id(1)
        word = tl.zeros((), dtype=tl.int32)
        base_bk = pid_w * 32
        row_x = x_ptr + pid_b * stride_xb
        for bit in range(0, 32):
            bk = base_bk + bit
            k_start = bk * BLOCK_K
            if k_start < K:
                offs = k_start + tl.arange(0, BLOCK_K)
                k_mask = offs < K
                xv = tl.load(row_x + offs, mask=k_mask, other=0)
                nz = tl.max(tl.where(k_mask, (xv != 0).to(tl.int32), 0), axis=0)
                word = word | (nz << bit)
        tl.store(mask_ptr + pid_b * stride_mb + pid_w, word)

    @triton.jit
    def _double_sparse_bp2_single_kernel(
        x_ptr,
        pos_ptr,
        neg_ptr,
        mask_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        M,
        K,
        NUM_BLOCKS_K,
        NUM_MASK_WORDS,
        NUM_TK,
        stride_xb,
        stride_mb,
        stride_ob,
        stride_om,
        TILE_M: tl.constexpr,
        TILE_K_WORDS: tl.constexpr,
        SWIZZLED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        shifts = tl.arange(0, 32).to(tl.uint32)
        k_words = tl.cdiv(K, 32)

        if SWIZZLED:
            tm = offs_m // TILE_M
            rm = offs_m % TILE_M
            row_word_base = tm * (NUM_TK * TILE_M * TILE_K_WORDS) + rm * TILE_K_WORDS
        else:
            row_word_base = offs_m * k_words

        acc_i32 = tl.zeros((BLOCK_M,), dtype=tl.int32)
        row_x = x_ptr + pid_b * stride_xb
        row_mask = mask_ptr + pid_b * stride_mb

        for bk in range(0, NUM_BLOCKS_K):
            mw = tl.load(row_mask + (bk >> 5)).to(tl.uint32, bitcast=True)
            is_active = ((mw >> (bk & 31).to(tl.uint32)) & 1).to(tl.int32)
            if is_active != 0:
                kw_base = bk * 2
                for sub in range(0, 2):
                    kw = kw_base + sub
                    k_offs = kw * 32 + tl.arange(0, 32)
                    if kw * 32 < K:
                        if SWIZZLED:
                            tk = kw // TILE_K_WORDS
                            rk = kw % TILE_K_WORDS
                            w_idx = row_word_base + tk * (TILE_M * TILE_K_WORDS) + rk
                        else:
                            w_idx = row_word_base + kw
                        pos_u = tl.load(pos_ptr + w_idx, mask=mask_m, other=0).to(tl.uint32, bitcast=True)
                        neg_u = tl.load(neg_ptr + w_idx, mask=mask_m, other=0).to(tl.uint32, bitcast=True)
                        pos_bits = ((pos_u[:, None] >> shifts[None, :]) & 1).to(tl.int32)
                        neg_bits = ((neg_u[:, None] >> shifts[None, :]) & 1).to(tl.int32)
                        w_tile = pos_bits - neg_bits
                        x_vec = tl.load(row_x + k_offs, mask=k_offs < K, other=0).to(tl.int32)
                        acc_i32 += tl.sum(w_tile * x_vec[None, :], axis=1)

        sx = tl.load(sx_ptr + pid_b).to(tl.float32)
        sw = tl.load(sw_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        res = acc_i32.to(tl.float32) * sx * sw
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            res = res + bias
        tl.store(out_ptr + pid_b * stride_ob + offs_m * stride_om, res, mask=mask_m)

    @triton.jit
    def _double_sparse_bp2_batched_kernel(
        x_ptr,
        pos_ptr,
        neg_ptr,
        mask_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        B,
        M,
        K,
        NUM_BLOCKS_K,
        NUM_MASK_WORDS,
        NUM_TK,
        stride_xb,
        stride_mb,
        stride_ob,
        stride_om,
        TILE_M: tl.constexpr,
        TILE_K_WORDS: tl.constexpr,
        SWIZZLED: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_m = offs_m < M
        mask_b = offs_b < B
        shifts = tl.arange(0, 32).to(tl.uint32)
        k_words = tl.cdiv(K, 32)

        if SWIZZLED:
            tm = offs_m // TILE_M
            rm = offs_m % TILE_M
            row_word_base = tm * (NUM_TK * TILE_M * TILE_K_WORDS) + rm * TILE_K_WORDS
        else:
            row_word_base = offs_m * k_words

        acc_i32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.int32)

        for bk in range(0, NUM_BLOCKS_K):
            mw = tl.load(mask_ptr + offs_b * stride_mb + (bk >> 5), mask=mask_b, other=0).to(
                tl.uint32, bitcast=True
            )
            active_bits = ((mw >> (bk & 31).to(tl.uint32)) & 1).to(tl.int32)
            any_active = tl.max(active_bits, axis=0)
            if any_active != 0:
                kw_base = bk * 2
                for sub in range(0, 2):
                    kw = kw_base + sub
                    k_offs = kw * 32 + tl.arange(0, 32)
                    if kw * 32 < K:
                        if SWIZZLED:
                            tk = kw // TILE_K_WORDS
                            rk = kw % TILE_K_WORDS
                            w_idx = row_word_base + tk * (TILE_M * TILE_K_WORDS) + rk
                        else:
                            w_idx = row_word_base + kw
                        pos_u = tl.load(pos_ptr + w_idx, mask=mask_m, other=0).to(tl.uint32, bitcast=True)
                        neg_u = tl.load(neg_ptr + w_idx, mask=mask_m, other=0).to(tl.uint32, bitcast=True)
                        pos_bits = ((pos_u[:, None] >> shifts[None, :]) & 1).to(tl.int8)
                        neg_bits = ((neg_u[:, None] >> shifts[None, :]) & 1).to(tl.int8)
                        w_i8 = pos_bits - neg_bits
                        x_mask = mask_b[:, None] & (k_offs[None, :] < K)
                        x_i8 = tl.load(
                            x_ptr + offs_b[:, None] * stride_xb + k_offs[None, :],
                            mask=x_mask,
                            other=0,
                        ).to(tl.int8)
                        acc_i32 = tl.dot(x_i8, tl.trans(w_i8), acc_i32)

        sx = tl.load(sx_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
        sw = tl.load(sw_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
        res = acc_i32.to(tl.float32) * sx[:, None] * sw[None, :]
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            res = res + bias[None, :]
        out_mask = mask_b[:, None] & mask_m[None, :]
        tl.store(out_ptr + offs_b[:, None] * stride_ob + offs_m[None, :] * stride_om, res, mask=out_mask)


def build_activation_block_mask(x: Tensor, block_k: int = 64) -> Tensor:
    """Build a 1-bit-per-block activation nonzero mask packed into ``int32`` words.

    Returns shape ``(*x.shape[:-1], ceil(ceil(K / block_k) / 32))``. Bit
    ``bk & 31`` of word ``bk >> 5`` is ``1`` iff any element in block
    ``[bk * block_k, min((bk + 1) * block_k, K))`` is nonzero.
    """
    if block_k <= 0:
        raise ValueError(f"block_k must be positive, got {block_k}")
    lead_shape = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).contiguous()
    b = x_2d.shape[0]
    num_blocks = math.ceil(k / block_k)
    num_words = math.ceil(num_blocks / 32)

    if b == 0 or num_words == 0:
        return torch.zeros((*lead_shape, num_words), dtype=torch.int32, device=x.device)

    if x_2d.is_cuda and HAS_TRITON and (block_k & (block_k - 1)) == 0 and block_k <= 1024:
        mask_out = torch.empty((b, num_words), dtype=torch.int32, device=x.device)
        _build_block_mask_kernel[(num_words, b)](
            x_2d,
            mask_out,
            b,
            k,
            num_words,
            x_2d.stride(0),
            mask_out.stride(0),
            BLOCK_K=block_k,
            num_warps=2,
        )
        return mask_out.reshape(*lead_shape, num_words)

    pad_k = num_blocks * block_k
    x_pad = F.pad(x_2d, (0, pad_k - k), value=0)
    nz_blocks = x_pad.view(b, num_blocks, block_k).ne(0).any(dim=-1)
    pad_blocks = num_words * 32
    nz_pad = F.pad(nz_blocks, (0, pad_blocks - num_blocks), value=False)
    shifts = torch.arange(32, dtype=torch.int64, device=x.device)
    words = ((nz_pad.view(b, num_words, 32).to(torch.int64)) << shifts).sum(dim=-1).to(torch.int32)
    return words.reshape(*lead_shape, num_words).contiguous()


def block_mask_sparsity(block_mask: Tensor, k: int, block_k: int = 64) -> float:
    """Compute fraction of ``block_k`` activation blocks that are entirely zero."""
    num_blocks = math.ceil(k / block_k)
    if block_mask.numel() == 0 or num_blocks == 0:
        return 0.0
    m_2d = block_mask.reshape(-1, block_mask.shape[-1])
    b = m_2d.shape[0]
    shifts = torch.arange(32, dtype=torch.int64, device=block_mask.device)
    u = m_2d.to(torch.int64) & 0xFFFFFFFF
    bits = ((u.unsqueeze(-1) >> shifts) & 1).reshape(b, -1)[:, :num_blocks]
    return float(1.0 - bits.float().mean().item())


def triton_double_sparse(
    x_int8: Tensor,
    scale_x: Tensor,
    packed_bp2: PackedTernaryTensor,
    block_mask: Tensor,
    block_k: int = 64,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Execute double-sparse ternary matmul using ``BP2_200`` and a block bitmap."""
    if packed_bp2.fmt != "BP2_200" or packed_bp2.pos_plane is None or packed_bp2.neg_plane is None:
        raise ValueError("triton_double_sparse requires a BP2_200 PackedTernaryTensor")

    lead_shape = x_int8.shape[:-1]
    m, k = packed_bp2.orig_shape
    _, k_pad = packed_bp2.padded_shape
    x_2d = x_int8.reshape(-1, k).contiguous()
    b = x_2d.shape[0]
    if b == 0 or m == 0:
        return torch.zeros((*lead_shape, m), dtype=out_dtype, device=x_int8.device)

    use_triton = (
        x_2d.is_cuda
        and HAS_TRITON
        and block_k == 64
        and packed_bp2.group_size is None
    )

    if not use_triton:
        w_q = unpack_bp2(packed_bp2).to(x_2d.device)
        m_2d = block_mask.reshape(b, -1)
        num_blocks = math.ceil(k / block_k)
        shifts = torch.arange(32, dtype=torch.int64, device=x_2d.device)
        active = (
            ((m_2d.to(torch.int64) & 0xFFFFFFFF).unsqueeze(-1) >> shifts) & 1
        ).reshape(b, -1)[:, :num_blocks].bool()
        pad_k = num_blocks * block_k
        x_pad = F.pad(x_2d, (0, pad_k - k), value=0).view(b, num_blocks, block_k)
        x_masked = torch.where(active.unsqueeze(-1), x_pad, torch.zeros_like(x_pad)).reshape(b, pad_k)[:, :k]
        return rescale_ternary_matmul(
            x_masked,
            scale_x.reshape(b, 1),
            w_q,
            packed_bp2.scales.to(x_2d.device),
            group_size=packed_bp2.group_size,
            bias=None if bias is None else bias.to(x_2d.device),
            out_dtype=out_dtype,
        ).reshape(*lead_shape, m)

    m_2d = block_mask.reshape(b, -1).contiguous()
    num_blocks_k = math.ceil(k / block_k)
    num_mask_words = m_2d.shape[1]
    pos_flat = packed_bp2.pos_plane.contiguous().view(-1)
    neg_flat = packed_bp2.neg_plane.contiguous().view(-1)
    tile_m = packed_bp2.tile_m if packed_bp2.swizzled else 1
    tile_k_words = (packed_bp2.tile_k // 32) if packed_bp2.swizzled else 1
    num_tk = (k_pad // packed_bp2.tile_k) if packed_bp2.swizzled else 1

    out_buf = torch.empty((b, m), dtype=torch.float32, device=x_2d.device)
    sx = scale_x.reshape(b).float().contiguous()
    sw = packed_bp2.scales.float().contiguous().view(-1)
    has_bias = bias is not None
    bias_ptr = bias.float().contiguous() if bias is not None else out_buf

    if b <= 8:
        block_m = 32
        grid = (math.ceil(m / block_m), b)
        _double_sparse_bp2_single_kernel[grid](
            x_2d,
            pos_flat,
            neg_flat,
            m_2d,
            sx,
            sw,
            bias_ptr,
            out_buf,
            m,
            k,
            num_blocks_k,
            num_mask_words,
            num_tk,
            x_2d.stride(0),
            m_2d.stride(0),
            out_buf.stride(0),
            out_buf.stride(1),
            TILE_M=tile_m,
            TILE_K_WORDS=tile_k_words,
            SWIZZLED=packed_bp2.swizzled,
            HAS_BIAS=has_bias,
            BLOCK_M=block_m,
            BLOCK_K=64,
            num_warps=4,
        )
    else:
        block_b, block_m = 16, 32
        grid = (math.ceil(m / block_m), math.ceil(b / block_b))
        _double_sparse_bp2_batched_kernel[grid](
            x_2d,
            pos_flat,
            neg_flat,
            m_2d,
            sx,
            sw,
            bias_ptr,
            out_buf,
            b,
            m,
            k,
            num_blocks_k,
            num_mask_words,
            num_tk,
            x_2d.stride(0),
            m_2d.stride(0),
            out_buf.stride(0),
            out_buf.stride(1),
            TILE_M=tile_m,
            TILE_K_WORDS=tile_k_words,
            SWIZZLED=packed_bp2.swizzled,
            HAS_BIAS=has_bias,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            num_warps=4,
            num_stages=2,
        )

    return out_buf.to(out_dtype).reshape(*lead_shape, m)
