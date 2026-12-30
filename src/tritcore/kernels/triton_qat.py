"""Fused Triton QAT kernel for SubLN + INT8 absmax + ternary absmean + matmul.

Registered cleanly via ``torch.library.custom_op("tritcore::fused_bitlinear_qat")``
with ``register_fake`` and ``register_autograd`` so ``torch.compile`` works
without graph breaks while keeping VRAM low (recomputing quantized tiles during
backward instead of caching ``x_deq``/``w_deq``).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor

from tritcore.kernels.ref_ops import bitlinear_ste_ref, dequant_weight_ternary, quant_act_int8_absmax
from tritcore.format.bitpack import quantize_weights_absmean

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    HAS_TRITON = False


def has_triton() -> bool:
    """Return True if Triton is importable and CUDA is available."""
    return HAS_TRITON and torch.cuda.is_available()


if HAS_TRITON:

    @triton.jit
    def _fused_subln_act_quant_1pass_kernel(
        x_ptr,
        sw_ptr,
        x_deq_ptr,
        inv_rms_ptr,
        stride_xm,
        stride_ym,
        K,
        eps,
        quant_eps,
        HAS_SUBLN: tl.constexpr,
        HAS_SW: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        x = tl.load(x_ptr + row * stride_xm + offs, mask=mask, other=0.0).to(tl.float32)

        if HAS_SUBLN:
            mean_sq = tl.sum(x * x, axis=0) / K
            inv_rms = tl.rsqrt(mean_sq + eps)
            tl.store(inv_rms_ptr + row, inv_rms)
            x_norm = x * inv_rms
            if HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x_norm = x_norm * sw
        else:
            x_norm = x

        abs_x = tl.where(mask, tl.abs(x_norm), 0.0)
        absmax = tl.maximum(tl.max(abs_x, axis=0), quant_eps)
        scale = absmax / 127.0
        q = libdevice.rint(x_norm / scale)
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        x_deq = q * scale
        tl.store(x_deq_ptr + row * stride_ym + offs, x_deq, mask=mask)

    @triton.jit
    def _fused_subln_act_quant_chunked_kernel(
        x_ptr,
        sw_ptr,
        x_deq_ptr,
        inv_rms_ptr,
        stride_xm,
        stride_ym,
        K,
        eps,
        quant_eps,
        HAS_SUBLN: tl.constexpr,
        HAS_SW: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        row_x = x_ptr + row * stride_xm
        row_y = x_deq_ptr + row * stride_ym

        if HAS_SUBLN:
            sum_sq = 0.0
            for start in range(0, K, BLOCK_K):
                offs = start + tl.arange(0, BLOCK_K)
                mask = offs < K
                xv = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
                sum_sq += tl.sum(xv * xv, axis=0)
            inv_rms = tl.rsqrt(sum_sq / K + eps)
            tl.store(inv_rms_ptr + row, inv_rms)
        else:
            inv_rms = 1.0

        absmax = quant_eps
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
            x_norm = xv * inv_rms
            if HAS_SUBLN and HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x_norm = x_norm * sw
            abs_chunk = tl.where(mask, tl.abs(x_norm), 0.0)
            absmax = tl.maximum(absmax, tl.max(abs_chunk, axis=0))

        scale = absmax / 127.0
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            xv = tl.load(row_x + offs, mask=mask, other=0.0).to(tl.float32)
            x_norm = xv * inv_rms
            if HAS_SUBLN and HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                x_norm = x_norm * sw
            q = libdevice.rint(x_norm / scale)
            q = tl.minimum(tl.maximum(q, -127.0), 127.0)
            tl.store(row_y + offs, q * scale, mask=mask)

    @triton.jit
    def _fused_weight_ternary_quant_kernel(
        w_ptr,
        w_deq_ptr,
        stride_wm,
        stride_ym,
        K,
        GROUP_SIZE,
        quant_eps,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        grp = tl.program_id(1)
        g_start = grp * GROUP_SIZE
        g_end = tl.minimum(g_start + GROUP_SIZE, K)
        g_len = g_end - g_start

        row_w = w_ptr + row * stride_wm
        row_y = w_deq_ptr + row * stride_ym

        sum_abs = 0.0
        for offset in range(0, GROUP_SIZE, BLOCK_K):
            offs = g_start + offset + tl.arange(0, BLOCK_K)
            mask = offs < g_end
            wv = tl.load(row_w + offs, mask=mask, other=0.0).to(tl.float32)
            sum_abs += tl.sum(tl.where(mask, tl.abs(wv), 0.0), axis=0)

        gamma = tl.maximum(sum_abs / g_len, quant_eps)
        for offset in range(0, GROUP_SIZE, BLOCK_K):
            offs = g_start + offset + tl.arange(0, BLOCK_K)
            mask = offs < g_end
            wv = tl.load(row_w + offs, mask=mask, other=0.0).to(tl.float32)
            q = libdevice.rint(wv / gamma)
            q = tl.minimum(tl.maximum(q, -1.0), 1.0)
            tl.store(row_y + offs, q * gamma, mask=mask)

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_N": 128, "BLOCK_M": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=8),
            triton.Config({"BLOCK_N": 64, "BLOCK_M": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_N": 128, "BLOCK_M": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_N": 64, "BLOCK_M": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_N": 32, "BLOCK_M": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=3, num_warps=4),
            triton.Config({"BLOCK_N": 16, "BLOCK_M": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8}, num_stages=2, num_warps=2),
        ],
        key=["N", "M", "K", "USE_IEEE_FP32"],
    )
    @triton.jit
    def _fused_bitlinear_matmul_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        bias_ptr,
        N,
        M,
        K,
        stride_an,
        stride_ak,
        stride_bm,
        stride_bk,
        stride_cn,
        stride_cm,
        HAS_BIAS: tl.constexpr,
        USE_IEEE_FP32: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_in_group = GROUP_SIZE_M * num_pid_m
        group_id = pid // num_pid_in_group
        first_pid_n = group_id * GROUP_SIZE_M
        group_size_n = tl.minimum(num_pid_n - first_pid_n, GROUP_SIZE_M)
        pid_n = first_pid_n + (pid % group_size_n)
        pid_m = (pid % num_pid_in_group) // group_size_n

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + offs_n[:, None] * stride_an + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_m[:, None] * stride_bm + offs_k[None, :] * stride_bk

        acc = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_mask = (k_start + offs_k) < K
            a_mask = (offs_n[:, None] < N) & k_mask[None, :]
            b_mask = (offs_m[:, None] < M) & k_mask[None, :]
            a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            b = tl.load(b_ptrs, mask=b_mask, other=0.0)
            if USE_IEEE_FP32:
                acc = tl.dot(a, tl.trans(b), acc, input_precision="ieee")
            else:
                acc = tl.dot(a, tl.trans(b), acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_m, mask=offs_m < M, other=0.0).to(tl.float32)
            acc = acc + bias[None, :]

        c_ptrs = c_ptr + offs_n[:, None] * stride_cn + offs_m[None, :] * stride_cm
        c_mask = (offs_n[:, None] < N) & (offs_m[None, :] < M)
        tl.store(c_ptrs, acc, mask=c_mask)

    @triton.jit
    def _fused_subln_backward_1pass_kernel(
        grad_y_ptr,
        x_ptr,
        sw_ptr,
        inv_rms_ptr,
        grad_x_ptr,
        stride_gn,
        stride_xn,
        stride_dxn,
        K,
        HAS_SW: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK_K)
        mask = offs < K
        gy = tl.load(grad_y_ptr + row * stride_gn + offs, mask=mask, other=0.0).to(tl.float32)
        xv = tl.load(x_ptr + row * stride_xn + offs, mask=mask, other=0.0).to(tl.float32)
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
        if HAS_SW:
            sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            u = gy * sw
        else:
            u = gy
        mean_ux = tl.sum(u * xv, axis=0) / K
        dx = inv_rms * (u - xv * (inv_rms * inv_rms) * mean_ux)
        tl.store(grad_x_ptr + row * stride_dxn + offs, dx, mask=mask)

    @triton.jit
    def _fused_subln_backward_chunked_kernel(
        grad_y_ptr,
        x_ptr,
        sw_ptr,
        inv_rms_ptr,
        grad_x_ptr,
        stride_gn,
        stride_xn,
        stride_dxn,
        K,
        HAS_SW: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        inv_rms = tl.load(inv_rms_ptr + row).to(tl.float32)
        sum_ux = 0.0
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            gy = tl.load(grad_y_ptr + row * stride_gn + offs, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + row * stride_xn + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                u = gy * sw
            else:
                u = gy
            sum_ux += tl.sum(u * xv, axis=0)
        mean_ux = sum_ux / K
        inv_rms_sq = inv_rms * inv_rms
        for start in range(0, K, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            mask = offs < K
            gy = tl.load(grad_y_ptr + row * stride_gn + offs, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_ptr + row * stride_xn + offs, mask=mask, other=0.0).to(tl.float32)
            if HAS_SW:
                sw = tl.load(sw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                u = gy * sw
            else:
                u = gy
            dx = inv_rms * (u - xv * inv_rms_sq * mean_ux)
            tl.store(grad_x_ptr + row * stride_dxn + offs, dx, mask=mask)


def _triton_quantize_x(
    x_2d: Tensor,
    subln_weight: Optional[Tensor],
    subln: bool,
    eps: float,
    quant_eps: float = 1e-5,
) -> tuple[Tensor, Optional[Tensor]]:
    n, k = x_2d.shape
    x_deq = torch.empty((n, k), dtype=torch.float32, device=x_2d.device)
    inv_rms = torch.empty((n,), dtype=torch.float32, device=x_2d.device) if subln else None
    sw_contig = subln_weight.contiguous() if (subln and subln_weight is not None) else x_2d
    inv_ptr_tensor = inv_rms if inv_rms is not None else x_deq
    has_sw = subln and (subln_weight is not None)

    if k <= 4096:
        block_k = triton.next_power_of_2(max(k, 16))
        num_warps = 4 if block_k <= 1024 else 8
        _fused_subln_act_quant_1pass_kernel[(n,)](
            x_2d,
            sw_contig,
            x_deq,
            inv_ptr_tensor,
            x_2d.stride(0),
            x_deq.stride(0),
            k,
            eps,
            quant_eps,
            HAS_SUBLN=subln,
            HAS_SW=has_sw,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _fused_subln_act_quant_chunked_kernel[(n,)](
            x_2d,
            sw_contig,
            x_deq,
            inv_ptr_tensor,
            x_2d.stride(0),
            x_deq.stride(0),
            k,
            eps,
            quant_eps,
            HAS_SUBLN=subln,
            HAS_SW=has_sw,
            BLOCK_K=2048,
            num_warps=8,
        )
    return x_deq, inv_rms


def _triton_quantize_w(
    weight: Tensor,
    group_size: int,
    quant_eps: float = 1e-5,
) -> Tensor:
    m, k = weight.shape
    eff_group = k if group_size <= 0 else group_size
    num_groups = math.ceil(k / eff_group)
    w_deq = torch.empty((m, k), dtype=torch.float32, device=weight.device)
    block_k = min(1024, triton.next_power_of_2(max(eff_group, 16)))
    _fused_weight_ternary_quant_kernel[(m, num_groups)](
        weight,
        w_deq,
        weight.stride(0),
        w_deq.stride(0),
        k,
        eff_group,
        quant_eps,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return w_deq


def _triton_subln_backward(
    grad_x_norm: Tensor,
    x_2d: Tensor,
    subln_weight: Optional[Tensor],
    inv_rms: Tensor,
) -> tuple[Tensor, Optional[Tensor]]:
    n, k = x_2d.shape
    grad_x = torch.empty((n, k), dtype=torch.float32, device=x_2d.device)
    has_sw = subln_weight is not None
    sw_contig = subln_weight.contiguous() if has_sw else x_2d

    if k <= 4096:
        block_k = triton.next_power_of_2(max(k, 16))
        num_warps = 4 if block_k <= 1024 else 8
        _fused_subln_backward_1pass_kernel[(n,)](
            grad_x_norm,
            x_2d,
            sw_contig,
            inv_rms,
            grad_x,
            grad_x_norm.stride(0),
            x_2d.stride(0),
            grad_x.stride(0),
            k,
            HAS_SW=has_sw,
            BLOCK_K=block_k,
            num_warps=num_warps,
        )
    else:
        _fused_subln_backward_chunked_kernel[(n,)](
            grad_x_norm,
            x_2d,
            sw_contig,
            inv_rms,
            grad_x,
            grad_x_norm.stride(0),
            x_2d.stride(0),
            grad_x.stride(0),
            k,
            HAS_SW=has_sw,
            BLOCK_K=2048,
            num_warps=8,
        )

    grad_sw: Optional[Tensor] = None
    if has_sw and subln_weight is not None:
        grad_sw = (grad_x_norm * x_2d.float() * inv_rms.unsqueeze(-1)).sum(dim=0).to(
            subln_weight.dtype
        )
    return grad_x, grad_sw


def _fused_bitlinear_qat_forward_triton(
    x: Tensor,
    weight: Tensor,
    subln_weight: Optional[Tensor],
    bias: Optional[Tensor],
    subln: bool,
    group_size: int,
    eps: float,
) -> Tensor:
    lead_shape = x.shape[:-1]
    k = x.shape[-1]
    m = weight.shape[0]
    x_2d = x.reshape(-1, k).contiguous()
    w_contig = weight.contiguous()
    n = x_2d.shape[0]

    x_deq, _ = _triton_quantize_x(x_2d, subln_weight, subln, eps)
    w_deq = _triton_quantize_w(w_contig, group_size)

    use_ieee = x.dtype == torch.float32
    a_mat = x_deq if use_ieee else x_deq.to(x.dtype)
    b_mat = w_deq if use_ieee else w_deq.to(x.dtype)
    c_mat = torch.empty((n, m), dtype=x.dtype, device=x.device)

    has_bias = bias is not None
    bias_ptr = bias.contiguous() if has_bias else c_mat

    def grid(meta):
        return (triton.cdiv(n, meta["BLOCK_N"]) * triton.cdiv(m, meta["BLOCK_M"]),)
    _fused_bitlinear_matmul_kernel[grid](
        a_mat,
        b_mat,
        c_mat,
        bias_ptr,
        n,
        m,
        k,
        a_mat.stride(0),
        a_mat.stride(1),
        b_mat.stride(0),
        b_mat.stride(1),
        c_mat.stride(0),
        c_mat.stride(1),
        HAS_BIAS=has_bias,
        USE_IEEE_FP32=use_ieee,
    )
    return c_mat.reshape(*lead_shape, m)


@torch.library.custom_op("tritcore::fused_bitlinear_qat", mutates_args=())
def fused_bitlinear_qat_op(
    x: Tensor,
    weight: Tensor,
    subln_weight: Optional[Tensor],
    bias: Optional[Tensor],
    subln: bool,
    group_size: int,
    eps: float,
) -> Tensor:
    """Custom PyTorch op for fused BitLinear QAT forward."""
    if x.is_cuda and HAS_TRITON:
        return _fused_bitlinear_qat_forward_triton(
            x, weight, subln_weight, bias, subln, group_size, eps
        )
    gs = None if group_size <= 0 else group_size
    with torch.no_grad():
        return bitlinear_ste_ref(
            x,
            weight,
            subln_weight=subln_weight,
            bias=bias,
            subln=subln,
            group_size=gs,
            eps=eps,
        )


@fused_bitlinear_qat_op.register_fake
def _fused_bitlinear_qat_fake(
    x: Tensor,
    weight: Tensor,
    subln_weight: Optional[Tensor],
    bias: Optional[Tensor],
    subln: bool,
    group_size: int,
    eps: float,
) -> Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _setup_context(ctx: object, inputs: tuple, output: Tensor) -> None:
    x, weight, subln_weight, bias, subln, group_size, eps = inputs
    ctx.save_for_backward(x, weight, subln_weight)  # type: ignore[attr-defined]
    ctx.subln = subln  # type: ignore[attr-defined]
    ctx.group_size = group_size  # type: ignore[attr-defined]
    ctx.eps = eps  # type: ignore[attr-defined]
    ctx.has_bias = bias is not None  # type: ignore[attr-defined]
    ctx.bias_dtype = bias.dtype if bias is not None else x.dtype  # type: ignore[attr-defined]


def _backward(
    ctx: object,
    grad_y: Tensor,
) -> tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor], None, None, None]:
    x, weight, subln_weight = ctx.saved_tensors  # type: ignore[attr-defined]
    subln: bool = ctx.subln  # type: ignore[attr-defined]
    group_size: int = ctx.group_size  # type: ignore[attr-defined]
    eps: float = ctx.eps  # type: ignore[attr-defined]
    has_bias: bool = ctx.has_bias  # type: ignore[attr-defined]
    bias_dtype: torch.dtype = ctx.bias_dtype  # type: ignore[attr-defined]

    lead_shape = x.shape[:-1]
    k = x.shape[-1]
    x_2d = x.reshape(-1, k).contiguous()
    gy_2d = grad_y.reshape(-1, weight.shape[0]).float().contiguous()
    gs = None if group_size <= 0 else group_size

    if x.is_cuda and HAS_TRITON:
        x_deq, inv_rms = _triton_quantize_x(x_2d, subln_weight, subln, eps)
        w_deq = _triton_quantize_w(weight.contiguous(), group_size)
        grad_weight = (gy_2d.t() @ x_deq).to(weight.dtype)
        grad_x_norm = gy_2d @ w_deq
        if subln:
            assert inv_rms is not None
            grad_x_2d, grad_sw = _triton_subln_backward(grad_x_norm, x_2d, subln_weight, inv_rms)
        else:
            grad_x_2d = grad_x_norm
            grad_sw = None
    else:
        x_f = x_2d.float()
        if subln:
            inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
            x_norm = x_f * inv_rms
            if subln_weight is not None:
                x_norm = x_norm * subln_weight.float()
        else:
            inv_rms = None
            x_norm = x_f

        x_q, scale_x = quant_act_int8_absmax(x_norm, eps=1e-5)
        x_deq = x_q.float() * scale_x
        w_q, gamma_w = quantize_weights_absmean(weight.float(), group_size=gs, eps=1e-5)
        w_deq = dequant_weight_ternary(w_q, gamma_w, group_size=gs)

        grad_weight = (gy_2d.t() @ x_deq).to(weight.dtype)
        grad_x_norm = gy_2d @ w_deq

        if subln:
            assert inv_rms is not None
            if subln_weight is not None:
                u = grad_x_norm * subln_weight.float()
                grad_sw = (grad_x_norm * x_f * inv_rms).sum(dim=0).to(subln_weight.dtype)
            else:
                u = grad_x_norm
                grad_sw = None
            mean_ux = (u * x_f).mean(dim=-1, keepdim=True)
            grad_x_2d = inv_rms * (u - x_f * inv_rms.pow(2) * mean_ux)
        else:
            grad_x_2d = grad_x_norm
            grad_sw = None

    grad_x = grad_x_2d.reshape(*lead_shape, k).to(x.dtype)
    grad_bias = gy_2d.sum(dim=0).to(bias_dtype) if has_bias else None

    if not ctx.needs_input_grad[0]:  # type: ignore[attr-defined]
        grad_x = None
    if not ctx.needs_input_grad[1]:  # type: ignore[attr-defined]
        grad_weight = None
    if not ctx.needs_input_grad[2]:  # type: ignore[attr-defined]
        grad_sw = None
    if not ctx.needs_input_grad[3]:  # type: ignore[attr-defined]
        grad_bias = None

    return grad_x, grad_weight, grad_sw, grad_bias, None, None, None


fused_bitlinear_qat_op.register_autograd(_backward, setup_context=_setup_context)


def fused_bitlinear_qat(
    x: Tensor,
    weight: Tensor,
    subln_weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    subln: bool = True,
    group_size: Optional[int] = None,
    eps: float = 1e-6,
) -> Tensor:
    """Run fused Triton BitLinear QAT forward/backward (falls back to STE ref on CPU/MPS)."""
    gs_int = 0 if group_size is None else int(group_size)
    return fused_bitlinear_qat_op(x, weight, subln_weight, bias, subln, gs_int, float(eps))
