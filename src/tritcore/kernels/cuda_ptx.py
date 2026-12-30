"""Lazy JIT loader and ``torch.library.custom_op`` wrappers for the CUDA C++/PTX hot kernels."""

from __future__ import annotations

import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from tritcore.format.bitpack import PackedTernaryTensor, pack_bp2, unpack_bp2, unpack_t5

_EXT_CACHE: dict[tuple[int, int], Any] = {}
_CSRC_PATH = Path(__file__).resolve().parent.parent / "csrc" / "ternary_ptx_kernel.cu"


def _find_nvcc() -> str | None:
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidate = Path(cuda_home) / "bin" / "nvcc"
        if candidate.is_file():
            return str(candidate)
    which_nvcc = shutil.which("nvcc")
    if which_nvcc is not None:
        return which_nvcc
    # Auto-discover pip/uv-installed NVIDIA CUDA toolkit (e.g. nvidia/cu13 or nvidia/cuda_nvcc).
    site_nvidia = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
    )
    if site_nvidia.is_dir():
        for sub in ("cu13", "cu12", "cuda_nvcc"):
            candidate = site_nvidia / sub / "bin" / "nvcc"
            if candidate.is_file():
                os.environ.setdefault("CUDA_HOME", str(candidate.parent.parent))
                return str(candidate)
    return None


def has_cuda_ptx() -> bool:
    """Return True if CUDA, ``nvcc``, and the kernel source are available."""
    return bool(torch.cuda.is_available() and _find_nvcc() is not None and _CSRC_PATH.is_file())


def load_cuda_ptx_extension(device: torch.device | None = None) -> Any:
    """Lazily compile and cache ``ternary_ptx_kernel.cu`` for the active CUDA arch."""
    nvcc_path = _find_nvcc()
    if not (torch.cuda.is_available() and nvcc_path is not None and _CSRC_PATH.is_file()):
        raise RuntimeError(
            "CUDA C++/PTX extension requires CUDA, nvcc, and ternary_ptx_kernel.cu"
        )
    idx = torch.cuda.current_device() if device is None or device.index is None else device.index
    cap = torch.cuda.get_device_capability(idx)
    cached = _EXT_CACHE.get(cap)
    if cached is not None:
        return cached

    from torch.utils.cpp_extension import load

    major, minor = cap
    build_dir = Path.home() / ".cache" / "tritcore" / f"ptx_v02_sm{major}{minor}"
    build_dir.mkdir(parents=True, exist_ok=True)
    ext = load(
        name=f"tritcore_ptx_v02_sm{major}{minor}",
        sources=[str(_CSRC_PATH)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-maxrregcount=32",
            f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )
    _EXT_CACHE[cap] = ext
    return ext


def _pad_x_to_k(x_2d: Tensor, k_pad: int) -> Tensor:
    k = x_2d.shape[1]
    if k == k_pad:
        return x_2d.contiguous()
    if k > k_pad:
        raise ValueError(f"x_int8 K={k} exceeds padded K_pad={k_pad}")
    return F.pad(x_2d, (0, k_pad - k), value=0).contiguous()


def _ensure_bp2_ptx_layout(packed: PackedTernaryTensor) -> tuple[Tensor, Tensor, int]:
    if packed.fmt != "BP2_200" or packed.pos_plane is None or packed.neg_plane is None:
        raise ValueError("Expected a BP2_200 PackedTernaryTensor")
    if packed.swizzled and packed.tile_k == 64 and packed.tile_m % 2 == 0:
        return (
            packed.pos_plane.contiguous(),
            packed.neg_plane.contiguous(),
            packed.padded_shape[1],
        )
    w_q = unpack_bp2(packed)
    repacked = pack_bp2(
        w_q,
        scales=packed.scales,
        group_size=packed.group_size,
        tile_m=128,
        tile_k=64,
        swizzle=True,
    )
    assert repacked.pos_plane is not None and repacked.neg_plane is not None
    return (
        repacked.pos_plane.contiguous(),
        repacked.neg_plane.contiguous(),
        repacked.padded_shape[1],
    )


@torch.library.custom_op("tritcore::bp2_gemv_ptx", mutates_args=())
def _bp2_gemv_ptx_op(
    x_int8: Tensor,
    pos_plane: Tensor,
    neg_plane: Tensor,
    scale_x: Tensor,
    scale_w: Tensor,
    bias: Optional[Tensor],
    m: int,
    k_pad: int,
) -> Tensor:
    ext = load_cuda_ptx_extension(x_int8.device)
    b_arg = None if bias is None else bias.float().contiguous()
    return ext.bp2_gemv_fp32(
        x_int8.contiguous(),
        pos_plane.contiguous(),
        neg_plane.contiguous(),
        scale_x.float().contiguous(),
        scale_w.float().contiguous(),
        b_arg,
        m,
        k_pad,
    )


@_bp2_gemv_ptx_op.register_fake
def _bp2_gemv_ptx_fake(
    x_int8: Tensor,
    pos_plane: Tensor,
    neg_plane: Tensor,
    scale_x: Tensor,
    scale_w: Tensor,
    bias: Optional[Tensor],
    m: int,
    k_pad: int,
) -> Tensor:
    return x_int8.new_empty((x_int8.shape[0], m), dtype=torch.float32)


@torch.library.custom_op("tritcore::ds_bp2_gemv_ptx", mutates_args=())
def _ds_bp2_gemv_ptx_op(
    x_int8: Tensor,
    pos_plane: Tensor,
    neg_plane: Tensor,
    block_mask: Tensor,
    scale_x: Tensor,
    scale_w: Tensor,
    bias: Optional[Tensor],
    m: int,
    k_pad: int,
) -> Tensor:
    ext = load_cuda_ptx_extension(x_int8.device)
    b_arg = None if bias is None else bias.float().contiguous()
    return ext.ds_bp2_gemv_fp32(
        x_int8.contiguous(),
        pos_plane.contiguous(),
        neg_plane.contiguous(),
        block_mask.to(torch.int32).contiguous(),
        scale_x.float().contiguous(),
        scale_w.float().contiguous(),
        b_arg,
        m,
        k_pad,
    )


@_ds_bp2_gemv_ptx_op.register_fake
def _ds_bp2_gemv_ptx_fake(
    x_int8: Tensor,
    pos_plane: Tensor,
    neg_plane: Tensor,
    block_mask: Tensor,
    scale_x: Tensor,
    scale_w: Tensor,
    bias: Optional[Tensor],
    m: int,
    k_pad: int,
) -> Tensor:
    return x_int8.new_empty((x_int8.shape[0], m), dtype=torch.float32)


@torch.library.custom_op("tritcore::t5_gemv_ptx", mutates_args=())
def _t5_gemv_ptx_op(
    x_int8: Tensor,
    data: Tensor,
    scale_x: Tensor,
    scale_w: Tensor,
    bias: Optional[Tensor],
    m: int,
    k_pad: int,
) -> Tensor:
    ext = load_cuda_ptx_extension(x_int8.device)
    b_arg = None if bias is None else bias.float().contiguous()
    return ext.t5_gemv_fp32(
        x_int8.contiguous(),
        data.contiguous(),
        scale_x.float().contiguous(),
        scale_w.float().contiguous(),
        b_arg,
        m,
        k_pad,
    )


@_t5_gemv_ptx_op.register_fake
def _t5_gemv_ptx_fake(
    x_int8: Tensor,
    data: Tensor,
    scale_x: Tensor,
    scale_w: Tensor,
    bias: Optional[Tensor],
    m: int,
    k_pad: int,
) -> Tensor:
    return x_int8.new_empty((x_int8.shape[0], m), dtype=torch.float32)


def bp2_gemv_int32_ptx(x_int8: Tensor, packed: PackedTernaryTensor) -> Tensor:
    """Compute exact ``int32`` dot products with the ``BP2_200`` CUDA C++/PTX kernel."""
    ext = load_cuda_ptx_extension(x_int8.device)
    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    pos_p, neg_p, k_pad = _ensure_bp2_ptx_layout(packed)
    x_2d = _pad_x_to_k(x_int8.reshape(-1, k), k_pad)
    out = ext.bp2_gemv_int32(x_2d, pos_p, neg_p, m, k_pad)
    return out.reshape(*lead_shape, m)


def bp2_gemv_ptx(
    x_int8: Tensor,
    scale_x: Tensor,
    packed: PackedTernaryTensor,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Run ``BP2_200`` CUDA C++/PTX kernel with epilogue rescaling."""
    if packed.group_size is not None:
        raise ValueError("bp2_gemv_ptx supports per-row scaling (group_size=None) only")
    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    pos_p, neg_p, k_pad = _ensure_bp2_ptx_layout(packed)
    x_2d = _pad_x_to_k(x_int8.reshape(-1, k), k_pad)
    sx = scale_x.reshape(x_2d.shape[0]).float().contiguous()
    sw = packed.scales.reshape(m).float().contiguous()
    b_arg = None if bias is None else bias.reshape(m).float().contiguous()
    out = _bp2_gemv_ptx_op(x_2d, pos_p, neg_p, sx, sw, b_arg, m, k_pad)
    return out.to(out_dtype).reshape(*lead_shape, m)


def build_activation_block_mask_ptx(x_int8: Tensor) -> Tensor:
    """Build 1-bit-per-64-element activation block mask using warp-ballot CUDA PTX."""
    ext = load_cuda_ptx_extension(x_int8.device)
    lead_shape = x_int8.shape[:-1]
    k = x_int8.shape[-1]
    x_2d = x_int8.reshape(-1, k).contiguous()
    mask = ext.build_block_mask(x_2d)
    return mask.reshape(*lead_shape, mask.shape[-1])


def ds_bp2_gemv_int32_ptx(
    x_int8: Tensor,
    packed: PackedTernaryTensor,
    block_mask: Tensor,
) -> Tensor:
    """Compute exact ``int32`` dot products with fused double-sparse ``BP2_200`` PTX."""
    ext = load_cuda_ptx_extension(x_int8.device)
    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    pos_p, neg_p, k_pad = _ensure_bp2_ptx_layout(packed)
    x_2d = _pad_x_to_k(x_int8.reshape(-1, k), k_pad)
    m_2d = block_mask.reshape(x_2d.shape[0], -1).to(torch.int32).contiguous()
    out = ext.ds_bp2_gemv_int32(x_2d, pos_p, neg_p, m_2d, m, k_pad)
    return out.reshape(*lead_shape, m)


def ds_bp2_gemv_ptx(
    x_int8: Tensor,
    scale_x: Tensor,
    packed: PackedTernaryTensor,
    block_mask: Tensor,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Run fused double-sparse ``BP2_200`` CUDA C++/PTX kernel with epilogue rescaling."""
    if packed.group_size is not None:
        raise ValueError("ds_bp2_gemv_ptx supports per-row scaling (group_size=None) only")
    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    pos_p, neg_p, k_pad = _ensure_bp2_ptx_layout(packed)
    x_2d = _pad_x_to_k(x_int8.reshape(-1, k), k_pad)
    m_2d = block_mask.reshape(x_2d.shape[0], -1).to(torch.int32).contiguous()
    sx = scale_x.reshape(x_2d.shape[0]).float().contiguous()
    sw = packed.scales.reshape(m).float().contiguous()
    b_arg = None if bias is None else bias.reshape(m).float().contiguous()
    out = _ds_bp2_gemv_ptx_op(x_2d, pos_p, neg_p, m_2d, sx, sw, b_arg, m, k_pad)
    return out.to(out_dtype).reshape(*lead_shape, m)


def unpack_t5_to_bp2(
    packed_t5: PackedTernaryTensor,
    tile_m: int = 128,
    tile_k: int = 64,
) -> PackedTernaryTensor:
    """Convert ``T5_160`` packed weights to swizzled ``BP2_200`` (fast GPU PTX when available)."""
    if packed_t5.fmt != "T5_160" or packed_t5.data is None:
        raise ValueError("Expected a T5_160 PackedTernaryTensor")
    m, k = packed_t5.orig_shape
    if packed_t5.data.is_cuda and has_cuda_ptx() and tile_k == 64 and tile_m % 2 == 0:
        ext = load_cuda_ptx_extension(packed_t5.data.device)
        pos, neg = ext.t5_to_bp2_swizzled(packed_t5.data.contiguous(), m, k, tile_m)
        m_pad = math.ceil(m / tile_m) * tile_m
        k_pad = math.ceil(k / tile_k) * tile_k
        return PackedTernaryTensor(
            fmt="BP2_200",
            orig_shape=(m, k),
            padded_shape=(m_pad, k_pad),
            group_size=packed_t5.group_size,
            scales=packed_t5.scales.detach().clone(),
            tile_m=tile_m,
            tile_k=tile_k,
            pos_plane=pos,
            neg_plane=neg,
        )
    w_q = unpack_t5(packed_t5, method="lut")
    return pack_bp2(
        w_q,
        scales=packed_t5.scales,
        group_size=packed_t5.group_size,
        tile_m=tile_m,
        tile_k=tile_k,
        swizzle=True,
    )


def _pad_t5_data_if_needed(packed: PackedTernaryTensor) -> tuple[Tensor, int]:
    if packed.fmt != "T5_160" or packed.data is None:
        raise ValueError("Expected a T5_160 PackedTernaryTensor")
    m, k_pad = packed.padded_shape
    if k_pad % 80 == 0 and packed.data.shape[1] % 16 == 0:
        return packed.data.contiguous(), k_pad
    target_k_pad = math.ceil(k_pad / 80) * 80
    target_bytes = target_k_pad // 5
    # Byte 121 encodes five zeros: t = (1, 1, 1, 1, 1) -> 1 + 3 + 9 + 27 + 81 = 121.
    padded = F.pad(packed.data, (0, target_bytes - packed.data.shape[1]), value=121).contiguous()
    return padded, target_k_pad


def t5_gemv_int32_ptx(x_int8: Tensor, packed: PackedTernaryTensor) -> Tensor:
    """Compute exact ``int32`` dot products with the ``T5_160`` CUDA C++/PTX kernel."""
    ext = load_cuda_ptx_extension(x_int8.device)
    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    data, k_pad = _pad_t5_data_if_needed(packed)
    x_2d = _pad_x_to_k(x_int8.reshape(-1, k), k_pad)
    out = ext.t5_gemv_int32(x_2d, data, m, k_pad)
    return out.reshape(*lead_shape, m)


def t5_gemv_ptx(
    x_int8: Tensor,
    scale_x: Tensor,
    packed: PackedTernaryTensor,
    bias: Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Run ``T5_160`` CUDA C++/PTX kernel with epilogue rescaling."""
    if packed.group_size is not None:
        raise ValueError("t5_gemv_ptx supports per-row scaling (group_size=None) only")
    lead_shape = x_int8.shape[:-1]
    m, k = packed.orig_shape
    data, k_pad = _pad_t5_data_if_needed(packed)
    x_2d = _pad_x_to_k(x_int8.reshape(-1, k), k_pad)
    sx = scale_x.reshape(x_2d.shape[0]).float().contiguous()
    sw = packed.scales.reshape(m).float().contiguous()
    b_arg = None if bias is None else bias.reshape(m).float().contiguous()
    out = _t5_gemv_ptx_op(x_2d, data, sx, sw, b_arg, m, k_pad)
    return out.to(out_dtype).reshape(*lead_shape, m)
