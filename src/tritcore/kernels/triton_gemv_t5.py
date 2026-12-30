"""Triton packed inference kernel for ``T5_160`` base-3 bytecode (5 trits/byte).

Loads power-of-2 byte tiles ``(BLOCK_M, BLOCK_BYTES)`` directly from HBM,
decodes each byte into 5 separate ``(BLOCK_M, BLOCK_BYTES)`` trit tiles using
either division-free multiply-shift (``q = (v * 171) >> 9``) or the 243-entry
``T5_LUT``, accumulates exact ``int32`` dot products against strided INT8
activation slices, and rescales once at the epilogue for per-row weights.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

from tritcore.format.bitpack import T5_LUT, PackedTernaryTensor, unpack_t5
from tritcore.kernels.ref_ops import exact_int32_ternary_matmul, rescale_ternary_matmul

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_LUT_CACHE: dict[int, Tensor] = {}


def _get_device_lut(device: torch.device) -> Tensor:
    key = device.index if device.index is not None else -1
    cached = _LUT_CACHE.get(key)
    if cached is None or cached.device != device:
        cached = T5_LUT.to(device=device).contiguous()
        _LUT_CACHE[key] = cached
    return cached


if HAS_TRITON:

    @triton.jit
    def _decode_t5_5x(b_i32, lut_ptr, USE_LUT: tl.constexpr):
        if USE_LUT:
            base = b_i32 * 5
            t0 = tl.load(lut_ptr + base + 0).to(tl.int8)
            t1 = tl.load(lut_ptr + base + 1).to(tl.int8)
            t2 = tl.load(lut_ptr + base + 2).to(tl.int8)
            t3 = tl.load(lut_ptr + base + 3).to(tl.int8)
            t4 = tl.load(lut_ptr + base + 4).to(tl.int8)
            return t0, t1, t2, t3, t4

        q0 = (b_i32 * 171) >> 9
        t0 = ((b_i32 - 3 * q0) - 1).to(tl.int8)
        q1 = (q0 * 171) >> 9
        t1 = ((q0 - 3 * q1) - 1).to(tl.int8)
        q2 = (q1 * 171) >> 9
        t2 = ((q1 - 3 * q2) - 1).to(tl.int8)
        q3 = (q2 * 171) >> 9
        t3 = ((q2 - 3 * q3) - 1).to(tl.int8)
        q4 = (q3 * 171) >> 9
        t4 = ((q3 - 3 * q4) - 1).to(tl.int8)
        return t0, t1, t2, t3, t4

    @triton.jit
    def _t5_gemv_small_kernel(
        x_ptr,
        data_ptr,
        lut_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        B,
        M,
        K,
        K_BYTES,
        stride_xb,
        stride_dm,
        stride_ob,
        stride_om,
        USE_LUT: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        RETURN_INT32: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_m = offs_m < M
        mask_b = offs_b < B

        acc_i32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.int32)

        for byte_start in range(0, K_BYTES, BLOCK_BYTES):
            byte_offs = byte_start + tl.arange(0, BLOCK_BYTES)
            byte_mask = byte_offs < K_BYTES
            d_ptrs = data_ptr + offs_m[:, None] * stride_dm + byte_offs[None, :]
            b_u8 = tl.load(d_ptrs, mask=mask_m[:, None] & byte_mask[None, :], other=121)
            t0, t1, t2, t3, t4 = _decode_t5_5x(b_u8.to(tl.int32), lut_ptr, USE_LUT)

            k_base = byte_offs * 5
            x_base = x_ptr + offs_b[:, None] * stride_xb
            x0 = tl.load(x_base + (k_base + 0)[None, :], mask=mask_b[:, None] & ((k_base + 0)[None, :] < K), other=0).to(tl.int32)
            x1 = tl.load(x_base + (k_base + 1)[None, :], mask=mask_b[:, None] & ((k_base + 1)[None, :] < K), other=0).to(tl.int32)
            x2 = tl.load(x_base + (k_base + 2)[None, :], mask=mask_b[:, None] & ((k_base + 2)[None, :] < K), other=0).to(tl.int32)
            x3 = tl.load(x_base + (k_base + 3)[None, :], mask=mask_b[:, None] & ((k_base + 3)[None, :] < K), other=0).to(tl.int32)
            x4 = tl.load(x_base + (k_base + 4)[None, :], mask=mask_b[:, None] & ((k_base + 4)[None, :] < K), other=0).to(tl.int32)

            dot = (
                tl.sum(x0[:, None, :] * t0.to(tl.int32)[None, :, :], axis=2)
                + tl.sum(x1[:, None, :] * t1.to(tl.int32)[None, :, :], axis=2)
                + tl.sum(x2[:, None, :] * t2.to(tl.int32)[None, :, :], axis=2)
                + tl.sum(x3[:, None, :] * t3.to(tl.int32)[None, :, :], axis=2)
                + tl.sum(x4[:, None, :] * t4.to(tl.int32)[None, :, :], axis=2)
            )
            acc_i32 += dot

        out_mask = mask_b[:, None] & mask_m[None, :]
        out_ptrs = out_ptr + offs_b[:, None] * stride_ob + offs_m[None, :] * stride_om
        if RETURN_INT32:
            tl.store(out_ptrs, acc_i32, mask=out_mask)
        else:
            sx = tl.load(sx_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
            sw = tl.load(sw_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            res = acc_i32.to(tl.float32) * sx[:, None] * sw[None, :]
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                res = res + bias[None, :]
            tl.store(out_ptrs, res, mask=out_mask)

    @triton.jit
    def _t5_gemm_batched_kernel(
        x_ptr,
        data_ptr,
        lut_ptr,
        sx_ptr,
        sw_ptr,
        bias_ptr,
        out_ptr,
        B,
        M,
        K,
        K_BYTES,
        stride_xb,
        stride_dm,
        stride_ob,
        stride_om,
        USE_LUT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        RETURN_INT32: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_b = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_m = offs_m < M
        mask_b = offs_b < B

        acc_i32 = tl.zeros((BLOCK_B, BLOCK_M), dtype=tl.int32)

        for byte_start in range(0, K_BYTES, BLOCK_BYTES):
            byte_offs = byte_start + tl.arange(0, BLOCK_BYTES)
            byte_mask = byte_offs < K_BYTES
            d_ptrs = data_ptr + offs_m[:, None] * stride_dm + byte_offs[None, :]
            b_u8 = tl.load(d_ptrs, mask=mask_m[:, None] & byte_mask[None, :], other=121)
            t0, t1, t2, t3, t4 = _decode_t5_5x(b_u8.to(tl.int32), lut_ptr, USE_LUT)

            k_base = byte_offs * 5
            x_base = x_ptr + offs_b[:, None] * stride_xb
            x0 = tl.load(x_base + (k_base + 0)[None, :], mask=mask_b[:, None] & ((k_base + 0)[None, :] < K), other=0).to(tl.int8)
            x1 = tl.load(x_base + (k_base + 1)[None, :], mask=mask_b[:, None] & ((k_base + 1)[None, :] < K), other=0).to(tl.int8)
            x2 = tl.load(x_base + (k_base + 2)[None, :], mask=mask_b[:, None] & ((k_base + 2)[None, :] < K), other=0).to(tl.int8)
            x3 = tl.load(x_base + (k_base + 3)[None, :], mask=mask_b[:, None] & ((k_base + 3)[None, :] < K), other=0).to(tl.int8)
            x4 = tl.load(x_base + (k_base + 4)[None, :], mask=mask_b[:, None] & ((k_base + 4)[None, :] < K), other=0).to(tl.int8)

            acc_i32 = tl.dot(x0, tl.trans(t0), acc_i32, out_dtype=tl.int32)
            acc_i32 = tl.dot(x1, tl.trans(t1), acc_i32, out_dtype=tl.int32)
            acc_i32 = tl.dot(x2, tl.trans(t2), acc_i32, out_dtype=tl.int32)
            acc_i32 = tl.dot(x3, tl.trans(t3), acc_i32, out_dtype=tl.int32)
            acc_i32 = tl.dot(x4, tl.trans(t4), acc_i32, out_dtype=tl.int32)

        out_mask = mask_b[:, None] & mask_m[None, :]
        out_ptrs = out_ptr + offs_b[:, None] * stride_ob + offs_m[None, :] * stride_om
        if RETURN_INT32:
            tl.store(out_ptrs, acc_i32, mask=out_mask)
        else:
            sx = tl.load(sx_ptr + offs_b, mask=mask_b, other=0.0).to(tl.float32)
            sw = tl.load(sw_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            res = acc_i32.to(tl.float32) * sx[:, None] * sw[None, :]
            if HAS_BIAS:
                bias = tl.load(bias_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                res = res + bias[None, :]
            tl.store(out_ptrs, res, mask=out_mask)


def _launch_t5(
    x_int8: Tensor,
    scale_x: Tensor | None,
    packed: PackedTernaryTensor,
    bias: Tensor | None,
    decode_mode: Literal["mulshift", "lut"],
    return_int32: bool,
    out_dtype: torch.dtype,
) -> Tensor:
    if packed.fmt != "T5_160" or packed.data is None:
        raise ValueError("Expected a T5_160 PackedTernaryTensor")
    if decode_mode not in ("mulshift", "lut"):
        raise ValueError(f"Unknown decode_mode: {decode_mode!r}")

    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    _, k_pad = packed.padded_shape
    x_2d = x_int8.reshape(-1, k).contiguous()
    b = x_2d.shape[0]
    if b == 0 or m == 0:
        dt = torch.int32 if return_int32 else out_dtype
        return torch.zeros((*lead_shape, m), dtype=dt, device=x_int8.device)

    gs = packed.group_size
    use_triton = x_2d.is_cuda and HAS_TRITON and (return_int32 or gs is None)

    if not use_triton:
        w_q = unpack_t5(packed, method=decode_mode).to(x_2d.device)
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

    k_bytes = k_pad // 5
    data = packed.data.contiguous()
    use_lut = decode_mode == "lut"
    lut_tensor = _get_device_lut(x_2d.device) if use_lut else data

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
            block_b, block_m, block_bytes = 1, 32, 16
        elif b <= 4:
            block_b, block_m, block_bytes = 4, 16, 16
        else:
            block_b, block_m, block_bytes = 8, 16, 16
        grid = (math.ceil(m / block_m), math.ceil(b / block_b))
        _t5_gemv_small_kernel[grid](
            x_2d,
            data,
            lut_tensor,
            sx_ptr,
            sw_ptr,
            bias_ptr,
            out_buf,
            b,
            m,
            k,
            k_bytes,
            x_2d.stride(0),
            data.stride(0),
            out_buf.stride(0),
            out_buf.stride(1),
            USE_LUT=use_lut,
            GROUP_SIZE=0,
            HAS_BIAS=has_bias,
            RETURN_INT32=return_int32,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            BLOCK_BYTES=block_bytes,
            num_warps=4,
        )
    else:
        block_b, block_m, block_bytes = 16, 32, 32
        grid = (math.ceil(m / block_m), math.ceil(b / block_b))
        _t5_gemm_batched_kernel[grid](
            x_2d,
            data,
            lut_tensor,
            sx_ptr,
            sw_ptr,
            bias_ptr,
            out_buf,
            b,
            m,
            k,
            k_bytes,
            x_2d.stride(0),
            data.stride(0),
            out_buf.stride(0),
            out_buf.stride(1),
            USE_LUT=use_lut,
            HAS_BIAS=has_bias,
            RETURN_INT32=return_int32,
            BLOCK_B=block_b,
            BLOCK_M=block_m,
            BLOCK_BYTES=block_bytes,
            num_warps=4,
            num_stages=2,
        )

    if return_int32:
        return out_buf.reshape(*lead_shape, m)
    return out_buf.to(out_dtype).reshape(*lead_shape, m)


def triton_gemv_t5_int32(
    x_int8: Tensor,
    packed: PackedTernaryTensor,
    decode_mode: Literal["mulshift", "lut"] = "mulshift",
) -> Tensor:
    """Compute exact ``int32`` dot product directly over ``T5_160`` packed weights."""
    return _launch_t5(
        x_int8,
        None,
        packed,
        None,
        decode_mode=decode_mode,
        return_int32=True,
        out_dtype=torch.int32,
    )


def triton_gemv_t5(
    x_int8: Tensor,
    scale_x: Tensor,
    packed: PackedTernaryTensor,
    bias: Tensor | None = None,
    decode_mode: Literal["mulshift", "lut"] = "mulshift",
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Run ``T5_160`` packed inference kernel with epilogue rescaling."""
    return _launch_t5(
        x_int8,
        scale_x,
        packed,
        bias,
        decode_mode=decode_mode,
        return_int32=False,
        out_dtype=out_dtype,
    )
