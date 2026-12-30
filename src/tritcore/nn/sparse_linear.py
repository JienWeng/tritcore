"""Double-sparse ternary linear layer using ``ReLU^2`` activation block skipping."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from tritcore.format.bitpack import PackedTernaryTensor, pack_bp2
from tritcore.kernels.cuda_ptx import (
    build_activation_block_mask_ptx,
    ds_bp2_gemv_ptx,
    has_cuda_ptx,
)
from tritcore.kernels.ref_ops import quant_act_int8_absmax, rmsnorm_ref
from tritcore.kernels.triton_double_sparse import (
    block_mask_sparsity,
    build_activation_block_mask,
    triton_double_sparse,
)
from tritcore.kernels.triton_qat import has_triton
from tritcore.nn.bitlinear import BitLinear

SparseBackend = Literal["auto", "cuda_ptx", "triton", "ref"]


def relu_squared(x: Tensor) -> Tensor:
    """Apply ``ReLU^2(x) = relu(x)^2`` activation to induce block sparsity."""
    r = F.relu(x)
    return r * r


class DoubleSparseBitLinear(nn.Module):
    """Packed ``BP2_200`` linear layer that skips zero ``BLOCK_K`` activation blocks."""

    def __init__(
        self,
        packed_bp2: PackedTernaryTensor,
        *,
        apply_relu2: bool = False,
        block_k: int = 64,
        backend: SparseBackend = "auto",
        subln: bool = False,
        subln_weight: Tensor | None = None,
        bias: Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if packed_bp2.fmt != "BP2_200":
            raise ValueError("DoubleSparseBitLinear requires a BP2_200 PackedTernaryTensor")
        if backend not in ("auto", "cuda_ptx", "triton", "ref"):
            raise ValueError(f"Unsupported backend: {backend!r}")
        if block_k <= 0:
            raise ValueError(f"block_k must be positive, got {block_k}")

        self.orig_shape = packed_bp2.orig_shape
        self.padded_shape = packed_bp2.padded_shape
        self.out_features, self.in_features = packed_bp2.orig_shape
        self.group_size = packed_bp2.group_size
        self.tile_m = packed_bp2.tile_m
        self.tile_k = packed_bp2.tile_k
        self.apply_relu2 = apply_relu2
        self.block_k = block_k
        self.backend: SparseBackend = backend
        self.subln = subln
        self.eps = eps
        self.last_block_sparsity: float = 0.0
        self.last_backend: str = ""

        self.register_buffer("scales", packed_bp2.scales.detach().clone())
        self.register_buffer("pos_plane", packed_bp2.pos_plane.detach().clone())  # type: ignore[union-attr]
        self.register_buffer("neg_plane", packed_bp2.neg_plane.detach().clone())  # type: ignore[union-attr]
        self.register_buffer(
            "subln_weight",
            None if subln_weight is None else subln_weight.detach().float().clone(),
        )
        self.register_buffer(
            "bias",
            None if bias is None else bias.detach().float().clone(),
        )

    @property
    def packed_weight(self) -> PackedTernaryTensor:
        return PackedTernaryTensor(
            fmt="BP2_200",
            orig_shape=self.orig_shape,
            padded_shape=self.padded_shape,
            group_size=self.group_size,
            scales=self.scales,  # type: ignore[arg-type]
            tile_m=self.tile_m,
            tile_k=self.tile_k,
            pos_plane=self.pos_plane,  # type: ignore[arg-type]
            neg_plane=self.neg_plane,  # type: ignore[arg-type]
        )

    @classmethod
    def from_bitlinear(
        cls,
        layer: BitLinear,
        *,
        apply_relu2: bool = False,
        block_k: int = 64,
        backend: SparseBackend = "auto",
    ) -> "DoubleSparseBitLinear":
        w_q, scales = layer.get_ternary_weights()
        packed = pack_bp2(
            w_q,
            scales=scales,
            group_size=layer.group_size,
            tile_m=128,
            tile_k=64,
            swizzle=True,
        )
        return cls(
            packed_bp2=packed,
            apply_relu2=apply_relu2,
            block_k=block_k,
            backend=backend,
            subln=layer.subln,
            subln_weight=layer.subln_weight,
            bias=layer.bias,
            eps=layer.eps,
        )

    def _resolve_backend(self, x: Tensor, batch_size: int) -> str:
        can_ptx = (
            x.is_cuda
            and has_cuda_ptx()
            and self.block_k == 64
            and self.group_size is None
        )
        if self.backend == "ref":
            return "ref"
        if self.backend == "cuda_ptx":
            if can_ptx:
                return "cuda_ptx"
            raise RuntimeError(
                "backend='cuda_ptx' requires CUDA, nvcc, block_k=64, and group_size=None"
            )
        if self.backend == "triton":
            return "triton" if (x.is_cuda and has_triton()) else "ref"
        # auto: B <= 8 sparse FFN decode -> fused ds_bp2_cuda_ptx; B > 8 prefill -> Triton INT8 TC.
        if can_ptx and batch_size <= 8:
            return "cuda_ptx"
        if x.is_cuda and has_triton():
            return "triton"
        if can_ptx:
            return "cuda_ptx"
        return "ref"

    def forward(self, x: Tensor) -> Tensor:
        out_dtype = x.dtype if x.is_floating_point() else torch.float32
        act = relu_squared(x) if self.apply_relu2 else x
        if self.subln:
            act = rmsnorm_ref(act, self.subln_weight, eps=self.eps)  # type: ignore[arg-type]

        x_int8, scale_x = quant_act_int8_absmax(act, eps=1e-5)
        batch_size = x_int8.reshape(-1, self.in_features).shape[0]
        chosen = self._resolve_backend(x_int8, batch_size)
        self.last_backend = chosen

        if chosen == "cuda_ptx":
            block_mask = build_activation_block_mask_ptx(x_int8)
            self.last_block_sparsity = block_mask_sparsity(
                block_mask, self.in_features, block_k=self.block_k
            )
            return ds_bp2_gemv_ptx(
                x_int8,
                scale_x,
                self.packed_weight,
                block_mask,
                bias=self.bias,  # type: ignore[arg-type]
                out_dtype=out_dtype,
            )

        block_mask = build_activation_block_mask(x_int8, block_k=self.block_k)
        self.last_block_sparsity = block_mask_sparsity(block_mask, self.in_features, block_k=self.block_k)

        if chosen == "ref":
            # Force CPU-equivalent masked path via temporary group/ref dispatch.
            from tritcore.format.bitpack import unpack_bp2
            from tritcore.kernels.ref_ops import double_sparse_ternary_ref

            w_q = unpack_bp2(self.packed_weight).to(x_int8.device)
            lead_shape = x_int8.shape[:-1]
            b = x_int8.reshape(-1, self.in_features).shape[0]
            y_unit = double_sparse_ternary_ref(
                x_int8.reshape(b, self.in_features),
                w_q,
                self.scales.to(x_int8.device),  # type: ignore[arg-type]
                block_k=self.block_k,
                group_size=self.group_size,
                bias=None,
                out_dtype=torch.float32,
            )
            y = y_unit * scale_x.reshape(b, 1).float()
            if self.bias is not None:
                y = y + self.bias.to(x_int8.device).float().view(1, -1)
            return y.to(out_dtype).reshape(*lead_shape, self.out_features)

        return triton_double_sparse(
            x_int8,
            scale_x,
            self.packed_weight,
            block_mask,
            block_k=self.block_k,
            bias=self.bias,  # type: ignore[arg-type]
            out_dtype=out_dtype,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"apply_relu2={self.apply_relu2}, block_k={self.block_k}, "
            f"backend={self.backend!r}"
        )
