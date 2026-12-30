"""Drop-in ``BitLinear`` layer for 1.58-bit ternary QAT with FP32 master weights."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tritcore.format.bitpack import quantize_weights_absmean
from tritcore.kernels.ref_ops import bitlinear_ste_ref
from tritcore.kernels.triton_qat import fused_bitlinear_qat, has_triton

BitLinearMode = Literal["auto", "triton_qat", "ste_ref", "bf16"]


class BitLinear(nn.Module):
    """Ternary 1.58-bit linear layer with optional SubLN and group-wise scaling.

    Args:
        in_features: Input hidden dimension ``K``.
        out_features: Output hidden dimension ``M``.
        bias: Whether to include a learnable bias vector.
        mode: Execution mode: ``"auto"``, ``"triton_qat"``, ``"ste_ref"``, or ``"bf16"``.
        subln: Whether to apply RMSNorm (SubLN) immediately before activation quant.
        group_size: Weight quantization group size (``None`` for per-row absmean).
        eps: Numerical stability epsilon for RMSNorm.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        mode: BitLinearMode = "auto",
        subln: bool = True,
        group_size: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mode not in ("auto", "triton_qat", "ste_ref", "bf16"):
            raise ValueError(f"Unsupported BitLinear mode: {mode!r}")
        if group_size is not None and group_size <= 0:
            raise ValueError(f"group_size must be positive or None, got {group_size}")

        self.in_features = in_features
        self.out_features = out_features
        self.mode: BitLinearMode = mode
        self.subln = subln
        self.group_size = group_size
        self.eps = eps

        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=torch.float32)
        )
        if bias:
            self.bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(out_features, dtype=torch.float32)
            )
        else:
            self.register_parameter("bias", None)

        if subln:
            self.subln_weight: nn.Parameter | None = nn.Parameter(
                torch.ones(in_features, dtype=torch.float32)
            )
        else:
            self.register_parameter("subln_weight", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.in_features
            bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)
        if self.subln_weight is not None:
            nn.init.ones_(self.subln_weight)

    def get_ternary_weights(self) -> tuple[Tensor, Tensor]:
        """Quantize current master weights to ternary ``int8`` and ``float32`` scales."""
        return quantize_weights_absmean(self.weight, group_size=self.group_size)

    def forward(self, x: Tensor) -> Tensor:
        if self.mode == "bf16":
            y = x.to(torch.bfloat16)
            if self.subln:
                y_f = y.float()
                inv_rms = torch.rsqrt(y_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
                y_f = y_f * inv_rms
                if self.subln_weight is not None:
                    y_f = y_f * self.subln_weight.float()
                y = y_f.to(torch.bfloat16)
            b_bf16 = None if self.bias is None else self.bias.to(torch.bfloat16)
            return F.linear(y, self.weight.to(torch.bfloat16), b_bf16).to(x.dtype)

        if self.weight.dtype != torch.float32:
            raise RuntimeError(
                f"BitLinear master weights must remain torch.float32 during QAT "
                f"(got {self.weight.dtype}). Do not call .half()/.bfloat16() on the "
                f"module in mode={self.mode!r}; pass BF16/FP16 activations instead or "
                f"use mode='bf16'."
            )

        use_triton = self.mode == "triton_qat" or (self.mode == "auto" and x.is_cuda and has_triton())
        if use_triton:
            return fused_bitlinear_qat(
                x,
                self.weight,
                subln_weight=self.subln_weight,
                bias=self.bias,
                subln=self.subln,
                group_size=self.group_size,
                eps=self.eps,
            )

        return bitlinear_ste_ref(
            x,
            self.weight,
            subln_weight=self.subln_weight,
            bias=self.bias,
            subln=self.subln,
            group_size=self.group_size,
            eps=self.eps,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, mode={self.mode!r}, "
            f"subln={self.subln}, group_size={self.group_size}"
        )
