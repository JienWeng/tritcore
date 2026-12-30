"""Packed ternary inference linear layer supporting ``BP2_200`` and ``T5_160``."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor

from tritcore.format.bitpack import (
    FormatType,
    PackedTernaryTensor,
    pack_bp2,
    pack_t5,
    unpack_bp2,
    unpack_t5,
)
from tritcore.format.checkpoint import load_bitbin_full, save_bitbin
from tritcore.kernels.cuda_ptx import (
    bp2_gemv_ptx,
    has_cuda_ptx,
    t5_gemv_ptx,
    unpack_t5_to_bp2,
)
from tritcore.kernels.ref_ops import (
    quant_act_int8_absmax,
    rescale_ternary_matmul,
    rmsnorm_ref,
)
from tritcore.kernels.triton_gemv_bp2 import triton_gemv_bp2
from tritcore.kernels.triton_gemv_t5 import triton_gemv_t5
from tritcore.kernels.triton_qat import has_triton
from tritcore.nn.bitlinear import BitLinear

InferenceBackend = Literal["auto", "cuda_ptx", "triton", "ref"]


class PackedTernaryLinear(nn.Module):
    """Inference-only linear layer storing packed 1.58-bit ternary weights."""

    def __init__(
        self,
        packed_weight: PackedTernaryTensor,
        backend: InferenceBackend = "auto",
        subln: bool = False,
        subln_weight: Tensor | None = None,
        bias: Tensor | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if backend not in ("auto", "cuda_ptx", "triton", "ref"):
            raise ValueError(f"Unsupported inference backend: {backend!r}")

        self.fmt: FormatType = packed_weight.fmt
        self.orig_shape: tuple[int, int] = packed_weight.orig_shape
        self.padded_shape: tuple[int, int] = packed_weight.padded_shape
        self.out_features, self.in_features = packed_weight.orig_shape
        self.group_size: int | None = packed_weight.group_size
        self.tile_m: int = packed_weight.tile_m
        self.tile_k: int = packed_weight.tile_k
        self.backend: InferenceBackend = backend
        self.subln: bool = subln
        self.eps: float = eps
        self.last_backend: str = ""

        self.register_buffer("scales", packed_weight.scales.detach().clone())
        self.register_buffer(
            "pos_plane",
            None if packed_weight.pos_plane is None else packed_weight.pos_plane.detach().clone(),
        )
        self.register_buffer(
            "neg_plane",
            None if packed_weight.neg_plane is None else packed_weight.neg_plane.detach().clone(),
        )
        self.register_buffer(
            "data",
            None if packed_weight.data is None else packed_weight.data.detach().clone(),
        )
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
        """Reconstruct the ``PackedTernaryTensor`` view backed by registered buffers."""
        return PackedTernaryTensor(
            fmt=self.fmt,
            orig_shape=self.orig_shape,
            padded_shape=self.padded_shape,
            group_size=self.group_size,
            scales=self.scales,  # type: ignore[arg-type]
            tile_m=self.tile_m,
            tile_k=self.tile_k,
            pos_plane=self.pos_plane,  # type: ignore[arg-type]
            neg_plane=self.neg_plane,  # type: ignore[arg-type]
            data=self.data,  # type: ignore[arg-type]
        )

    @classmethod
    def from_bitlinear(
        cls,
        layer: BitLinear,
        fmt: FormatType = "T5_160",
        backend: InferenceBackend = "auto",
    ) -> "PackedTernaryLinear":
        """Pack a trained ``BitLinear`` layer into a ``PackedTernaryLinear``."""
        w_q, scales = layer.get_ternary_weights()
        if fmt == "BP2_200":
            packed = pack_bp2(
                w_q,
                scales=scales,
                group_size=layer.group_size,
                tile_m=128,
                tile_k=64,
                swizzle=True,
            )
        elif fmt == "T5_160":
            packed = pack_t5(
                w_q,
                scales=scales,
                group_size=layer.group_size,
                pad_k_multiple=80,
            )
        else:
            raise ValueError(f"Unsupported format: {fmt!r}")

        return cls(
            packed_weight=packed,
            backend=backend,
            subln=layer.subln,
            subln_weight=layer.subln_weight,
            bias=layer.bias,
            eps=layer.eps,
        )

    def save_bitbin(self, path: str | Path) -> Path:
        """Persist packed weights, scales, and optional SubLN/bias to ``.bitbin``."""
        return save_bitbin(
            self.packed_weight,
            path,
            subln_weight=self.subln_weight if self.subln else None,  # type: ignore[arg-type]
            bias=self.bias,  # type: ignore[arg-type]
            eps=self.eps,
        )

    @classmethod
    def load_bitbin(
        cls,
        path: str | Path,
        backend: InferenceBackend = "auto",
        unpack_to_bp2: bool = False,
        device: torch.device | str | None = None,
    ) -> "PackedTernaryLinear":
        """Load and SHA-256-verify a ``.bitbin`` file into ``PackedTernaryLinear``.

        Args:
            path: Path to the ``.bitbin`` checkpoint (default on-disk format is ``T5_160``).
            backend: Execution backend (``"auto"``, ``"cuda_ptx"``, ``"triton"``, ``"ref"``).
            unpack_to_bp2: If True and the checkpoint is ``T5_160``, unpack on-the-fly
                to swizzled ``BP2_200`` (using the fast GPU PTX unpack kernel when on CUDA).
            device: Optional target device to move tensors to prior to optional GPU unpack.
        """
        packed, extras = load_bitbin_full(path)
        subln_w = extras["subln_weight"]
        bias = extras["bias"]
        if device is not None:
            packed = packed.to(device)
            if subln_w is not None:
                subln_w = subln_w.to(device)
            if bias is not None:
                bias = bias.to(device)
        if unpack_to_bp2 and packed.fmt == "T5_160":
            packed = unpack_t5_to_bp2(packed, tile_m=128, tile_k=64)
        return cls(
            packed_weight=packed,
            backend=backend,
            subln=subln_w is not None,
            subln_weight=subln_w,
            bias=bias,
            eps=extras["eps"],
        )

    def to_bp2(self) -> "PackedTernaryLinear":
        """Return a ``BP2_200`` view/conversion of this layer (fast GPU unpack for ``T5_160``)."""
        if self.fmt == "BP2_200":
            return self
        packed_bp2 = unpack_t5_to_bp2(self.packed_weight, tile_m=128, tile_k=64)
        return PackedTernaryLinear(
            packed_weight=packed_bp2,
            backend=self.backend,
            subln=self.subln,
            subln_weight=self.subln_weight,
            bias=self.bias,
            eps=self.eps,
        )

    def memory_bytes(self) -> int:
        """Return total packed payload + scales (+ optional SubLN/bias) byte count."""
        total = self.packed_weight.nbytes()
        if self.subln_weight is not None:
            total += self.subln_weight.numel() * self.subln_weight.element_size()
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return total

    def _resolve_backend(self, x: Tensor, batch_size: int) -> str:
        if self.backend == "ref":
            return "ref"
        if self.backend == "cuda_ptx":
            if x.is_cuda and has_cuda_ptx() and self.group_size is None:
                return "cuda_ptx"
            raise RuntimeError(
                "backend='cuda_ptx' requires CUDA, nvcc, and group_size=None"
            )
        if self.backend == "triton":
            return "triton" if (x.is_cuda and has_triton()) else "ref"
        # auto: B <= 8 decode -> register-tiled CUDA C++/PTX; B > 8 prefill -> vectorized INT8 TC Triton.
        if x.is_cuda and has_cuda_ptx() and self.group_size is None and batch_size <= 8:
            return "cuda_ptx"
        if x.is_cuda and has_triton():
            return "triton"
        if x.is_cuda and has_cuda_ptx() and self.group_size is None:
            return "cuda_ptx"
        return "ref"

    def forward(self, x: Tensor) -> Tensor:
        out_dtype = x.dtype if x.is_floating_point() else torch.float32
        x_in = rmsnorm_ref(x, self.subln_weight, eps=self.eps) if self.subln else x  # type: ignore[arg-type]
        x_int8, scale_x = quant_act_int8_absmax(x_in, eps=1e-5)

        lead_shape = x_int8.shape[:-1]
        x_2d = x_int8.reshape(-1, self.in_features)
        sx_2d = scale_x.reshape(x_2d.shape[0], 1)
        chosen = self._resolve_backend(x_2d, x_2d.shape[0])
        self.last_backend = chosen
        packed = self.packed_weight

        if chosen == "cuda_ptx":
            if self.fmt == "BP2_200":
                y = bp2_gemv_ptx(x_2d, sx_2d, packed, bias=self.bias, out_dtype=out_dtype)  # type: ignore[arg-type]
            else:
                y = t5_gemv_ptx(x_2d, sx_2d, packed, bias=self.bias, out_dtype=out_dtype)  # type: ignore[arg-type]
        elif chosen == "triton":
            if self.fmt == "BP2_200":
                y = triton_gemv_bp2(x_2d, sx_2d, packed, bias=self.bias, out_dtype=out_dtype)  # type: ignore[arg-type]
            else:
                y = triton_gemv_t5(x_2d, sx_2d, packed, bias=self.bias, out_dtype=out_dtype)  # type: ignore[arg-type]
        else:
            w_q = unpack_bp2(packed) if self.fmt == "BP2_200" else unpack_t5(packed, method="lut")
            y = rescale_ternary_matmul(
                x_2d,
                sx_2d,
                w_q.to(x_2d.device),
                self.scales.to(x_2d.device),  # type: ignore[arg-type]
                group_size=self.group_size,
                bias=None if self.bias is None else self.bias.to(x_2d.device),  # type: ignore[arg-type]
                out_dtype=out_dtype,
            )

        return y.reshape(*lead_shape, self.out_features)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"fmt={self.fmt!r}, backend={self.backend!r}, "
            f"subln={self.subln}, group_size={self.group_size}"
        )
