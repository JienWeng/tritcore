"""Pure-PyTorch ground-truth reference operations (CPU, MPS, and CUDA)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

from tritcore.format.bitpack import quantize_weights_absmean


def rmsnorm_ref(
    x: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """Compute RMSNorm in FP32 and cast back to ``x.dtype``."""
    x_f = x.float()
    inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_f * inv_rms
    if weight is not None:
        y = y * weight.float()
    return y.to(x.dtype)


def quant_act_int8_absmax(
    x: Tensor,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Per-token symmetric INT8 absmax activation quantization.

    Returns ``(x_q, scale_x)`` where ``x_q`` is ``int8`` in ``[-127, 127]`` and
    ``scale_x = max(absmax(x), eps) / 127.0`` in ``float32`` with shape
    ``(*x.shape[:-1], 1)``.
    """
    x_f = x.detach().float()
    absmax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale_x = absmax / 127.0
    x_q = (x_f / scale_x).round().clamp(-127.0, 127.0).to(torch.int8)
    return x_q.contiguous(), scale_x.contiguous()


def quant_weight_ternary_absmean(
    w: Tensor,
    group_size: int | None = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Per-row or per-group absmean ternary weight quantization (reference)."""
    return quantize_weights_absmean(w, group_size=group_size, eps=eps)


def expand_group_scales(
    scales: Tensor,
    k: int,
    group_size: int | None,
) -> Tensor:
    """Expand ``(M, num_groups)`` scales to ``(M, K)`` in ``float32``."""
    scales_f = scales.float()
    if group_size is None:
        return scales_f.expand(scales_f.shape[0], k)
    if scales_f.shape[1] == 1 and k <= group_size:
        return scales_f.expand(scales_f.shape[0], k)
    expanded = scales_f.repeat_interleave(group_size, dim=-1)
    return expanded[:, :k]


def dequant_weight_ternary(
    w_q: Tensor,
    gamma: Tensor,
    group_size: int | None = None,
) -> Tensor:
    """Dequantize ternary ``{-1, 0, +1}`` weights to ``float32`` using ``gamma``."""
    m, k = w_q.shape
    scale_exp = expand_group_scales(gamma, k, group_size)
    return w_q.float() * scale_exp


def _quant_act_ste_fp32(x_f: Tensor, eps: float = 1e-5) -> Tensor:
    absmax = x_f.detach().abs().amax(dim=-1, keepdim=True).clamp(min=eps)
    scale_x = absmax / 127.0
    x_deq = (x_f.detach() / scale_x).round().clamp(-127.0, 127.0) * scale_x
    return x_f + (x_deq - x_f).detach()


def _quant_weight_ste_fp32(
    w_f: Tensor,
    group_size: int | None = None,
    eps: float = 1e-5,
) -> Tensor:
    w_q, gamma = quantize_weights_absmean(w_f, group_size=group_size, eps=eps)
    w_deq = dequant_weight_ternary(w_q, gamma, group_size=group_size)
    return w_f + (w_deq - w_f).detach()


def bitlinear_ste_ref(
    x: Tensor,
    weight: Tensor,
    subln_weight: Tensor | None = None,
    bias: Tensor | None = None,
    subln: bool = True,
    group_size: int | None = None,
    eps: float = 1e-6,
) -> Tensor:
    """BitLinear QAT forward pass with clean Straight-Through Estimator autograd.

    Executes optional SubLN (RMSNorm), per-token INT8 absmax activation
    quantization (STE), per-row/per-group absmean ternary weight quantization
    (STE), and FP32 linear projection cast back to ``x.dtype``.
    """
    x_f = x.float()
    if subln:
        inv_rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + eps)
        x_norm = x_f * inv_rms
        if subln_weight is not None:
            x_norm = x_norm * subln_weight.float()
    else:
        x_norm = x_f

    x_ste = _quant_act_ste_fp32(x_norm, eps=1e-5)
    w_ste = _quant_weight_ste_fp32(weight.float(), group_size=group_size, eps=1e-5)
    bias_f = None if bias is None else bias.float()
    out = F.linear(x_ste, w_ste, bias_f)
    return out.to(x.dtype)


def exact_int32_ternary_matmul(
    x_int8: Tensor,
    w_ternary_int8: Tensor,
) -> Tensor:
    """Exact ``int32`` matrix multiplication ``x_int8 @ w_ternary_int8.T``.

    Works across CPU, CUDA, and MPS without overflow or FP32 precision loss:
    - CPU: native ``torch.mm`` in ``int32``.
    - CUDA: ``torch.mm`` in ``float64`` (exact up to ``2**53``), cast to ``int32``.
    - MPS: chunked along ``K`` in blocks of ``65536`` (``128 * 65536 = 2**23 < 2**24``
      exact in ``float32``), summed in ``int32``.
    """
    if w_ternary_int8.ndim != 2:
        raise ValueError(
            f"Expected 2D weight tensor, got shape {tuple(w_ternary_int8.shape)}"
        )
    if x_int8.shape[-1] != w_ternary_int8.shape[1]:
        raise ValueError(
            f"Inner dimension mismatch: x has {x_int8.shape[-1]}, w has {w_ternary_int8.shape[1]}"
        )

    lead_shape = x_int8.shape[:-1]
    k = x_int8.shape[-1]
    m = w_ternary_int8.shape[0]
    x_2d = x_int8.reshape(-1, k)
    if x_2d.shape[0] == 0 or m == 0:
        return torch.zeros((*lead_shape, m), dtype=torch.int32, device=x_int8.device)

    dev_type = x_2d.device.type
    if dev_type == "cpu":
        acc = torch.mm(x_2d.to(torch.int32), w_ternary_int8.to(torch.int32).t())
    elif dev_type == "cuda":
        acc = (
            torch.mm(x_2d.to(torch.float64), w_ternary_int8.to(torch.float64).t())
            .round()
            .to(torch.int32)
        )
    elif dev_type == "mps":
        chunk_k = 65536
        acc = torch.zeros((x_2d.shape[0], m), dtype=torch.int32, device=x_2d.device)
        for start in range(0, k, chunk_k):
            end = min(start + chunk_k, k)
            partial = F.linear(
                x_2d[:, start:end].float(),
                w_ternary_int8[:, start:end].float(),
            )
            acc = acc + partial.round().to(torch.int32)
    else:
        acc = (
            torch.mm(x_2d.to(torch.float64), w_ternary_int8.to(torch.float64).t())
            .round()
            .to(torch.int32)
        )

    return acc.reshape(*lead_shape, m).contiguous()


def rescale_ternary_matmul(
    x_int8: Tensor,
    scale_x: Tensor,
    w_ternary_int8: Tensor,
    scales_w: Tensor,
    group_size: int | None = None,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Compute exact ternary matmul with per-row or per-group scale epilogue."""
    lead_shape = x_int8.shape[:-1]
    k = x_int8.shape[-1]
    m = w_ternary_int8.shape[0]
    x_2d = x_int8.reshape(-1, k)
    b = x_2d.shape[0]
    sx_2d = scale_x.reshape(b, 1).float()
    sw_f = scales_w.float()

    if group_size is None or sw_f.shape[1] == 1:
        acc_i32 = exact_int32_ternary_matmul(x_2d, w_ternary_int8)
        out = acc_i32.float() * sx_2d * sw_f.view(1, m)
    else:
        num_groups = math.ceil(k / group_size)
        out = torch.zeros((b, m), dtype=torch.float32, device=x_int8.device)
        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, k)
            acc_g = exact_int32_ternary_matmul(x_2d[:, start:end], w_ternary_int8[:, start:end])
            out = out + acc_g.float() * sw_f[:, g].view(1, m)
        out = out * sx_2d

    if bias is not None:
        out = out + bias.float().view(1, m)
    return out.to(out_dtype).reshape(*lead_shape, m).contiguous()


def double_sparse_ternary_ref(
    x: Tensor,
    w_ternary_int8: Tensor,
    scales: Tensor,
    block_k: int = 64,
    group_size: int | None = None,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Reference double-sparse ternary matmul skipping zero ``block_k`` blocks.

    Accepts either floating-point activations (quantized via absmax per token)
    or pre-quantized ``int8`` activations (treated as unit scale ``1.0``).
    """
    if block_k <= 0:
        raise ValueError(f"block_k must be positive, got {block_k}")

    lead_shape = x.shape[:-1]
    k = x.shape[-1]
    if x.dtype == torch.int8:
        x_int8 = x.reshape(-1, k)
        scale_x = torch.ones((x_int8.shape[0], 1), dtype=torch.float32, device=x.device)
    else:
        x_int8, scale_x = quant_act_int8_absmax(x.reshape(-1, k))

    b = x_int8.shape[0]
    num_blocks = math.ceil(k / block_k)
    pad_k = num_blocks * block_k
    x_pad = F.pad(x_int8, (0, pad_k - k), value=0).view(b, num_blocks, block_k)
    active = x_pad.ne(0).any(dim=-1, keepdim=True)
    x_masked = torch.where(active, x_pad, torch.zeros_like(x_pad)).reshape(b, pad_k)[:, :k]

    out = rescale_ternary_matmul(
        x_masked,
        scale_x,
        w_ternary_int8,
        scales,
        group_size=group_size,
        bias=bias,
        out_dtype=out_dtype,
    )
    return out.reshape(*lead_shape, w_ternary_int8.shape[0]).contiguous()
