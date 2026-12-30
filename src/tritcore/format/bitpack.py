"""1.58-bit ternary quantization and bit-packing bytecode (BP2_200 & T5_160).

Formats:
- ``BP2_200`` (Split Bitplane, 2.00 bits/weight):
  Packs 32 ternary weights along K into two 32-bit words (``pos_plane`` where
  ``w == +1`` and ``neg_plane`` where ``w == -1``), stored in ``torch.int32``
  containers for universal CPU/MPS/CUDA PyTorch op compatibility and bitcast to
  ``uint32`` inside Triton and CUDA C++/PTX kernels. Supports warp-aligned tile
  swizzling ``(num_tm, num_tk, tile_m=128, tile_k//32)``.
- ``T5_160`` (Base-3 Bytecode, 1.60 bits/weight):
  Maps ``{-1, 0, +1} -> {0, 1, 2}`` and packs 5 trits per ``uint8``
  (``b = t0 + 3*t1 + 9*t2 + 27*t3 + 81*t4``, ``3**5 = 243 <= 256``), with a
  helper for 20 trits per ``uint32`` word. Provides both a 243-entry lookup
  table (``T5_LUT``) and a division-free reciprocal multiply-shift unpacker
  (``q = (x * 171) >> 9; r = x - 3 * q``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

FormatType = Literal["BP2_200", "T5_160"]
T5DecodeMethod = Literal["lut", "mulshift"]


def _build_t5_lut() -> Tensor:
    """Build the exact 243-entry base-3 lookup table of shape ``(243, 5)``."""
    codes = torch.arange(243, dtype=torch.int32)
    cols: list[Tensor] = []
    cur = codes
    for _ in range(5):
        q = (cur * 171) >> 9
        r = cur - 3 * q
        cols.append((r - 1).to(torch.int8))
        cur = q
    return torch.stack(cols, dim=-1).contiguous()


T5_LUT: Tensor = _build_t5_lut()


@dataclass
class PackedTernaryTensor:
    """Container for packed 1.58-bit ternary weights and quantization metadata."""

    fmt: FormatType
    orig_shape: tuple[int, int]
    padded_shape: tuple[int, int]
    group_size: int | None
    scales: Tensor
    tile_m: int = 0
    tile_k: int = 0
    pos_plane: Tensor | None = None
    neg_plane: Tensor | None = None
    data: Tensor | None = None

    def __post_init__(self) -> None:
        if self.fmt not in ("BP2_200", "T5_160"):
            raise ValueError(f"Unsupported format: {self.fmt!r}")
        if self.fmt == "BP2_200":
            if self.pos_plane is None or self.neg_plane is None:
                raise ValueError("BP2_200 requires both pos_plane and neg_plane")
            if self.pos_plane.shape != self.neg_plane.shape:
                raise ValueError("pos_plane and neg_plane shapes must match")
        else:
            if self.data is None:
                raise ValueError("T5_160 requires data tensor")

    @property
    def swizzled(self) -> bool:
        """Whether a BP2_200 payload is stored in 4D tile-swizzled layout."""
        return self.fmt == "BP2_200" and self.tile_m > 0 and self.tile_k > 0

    def to(self, device: torch.device | str) -> "PackedTernaryTensor":
        """Return a copy with all tensor fields moved to ``device``."""
        target = torch.device(device)
        return PackedTernaryTensor(
            fmt=self.fmt,
            orig_shape=self.orig_shape,
            padded_shape=self.padded_shape,
            group_size=self.group_size,
            scales=self.scales.to(device=target),
            tile_m=self.tile_m,
            tile_k=self.tile_k,
            pos_plane=None if self.pos_plane is None else self.pos_plane.to(device=target),
            neg_plane=None if self.neg_plane is None else self.neg_plane.to(device=target),
            data=None if self.data is None else self.data.to(device=target),
        )

    def nbytes(self) -> int:
        """Return total byte size of packed payload plus scales."""
        total = self.scales.numel() * self.scales.element_size()
        if self.pos_plane is not None:
            total += self.pos_plane.numel() * self.pos_plane.element_size()
        if self.neg_plane is not None:
            total += self.neg_plane.numel() * self.neg_plane.element_size()
        if self.data is not None:
            total += self.data.numel() * self.data.element_size()
        return total

    def bits_per_weight(self) -> float:
        """Return effective storage bits per original unpadded weight."""
        m, k = self.orig_shape
        return (self.nbytes() * 8.0) / float(m * k)


def quantize_weights_absmean(
    w: Tensor,
    group_size: int | None = None,
    eps: float = 1e-5,
) -> tuple[Tensor, Tensor]:
    """Quantize a 2D weight matrix to ternary ``{-1, 0, +1}`` via absmean scaling.

    Args:
        w: Weight tensor of shape ``(M, K)``.
        group_size: If ``None``, compute one ``gamma`` per row ``(M, 1)``.
            Otherwise compute ``gamma`` per contiguous group along ``K``,
            computing the mean of ``|w|`` strictly over valid elements in the
            last partial group.
        eps: Minimum clamp for ``gamma`` to prevent division by zero.

    Returns:
        Tuple ``(w_q, gamma)`` with ``w_q`` of dtype ``int8`` in ``{-1, 0, +1}``
        and ``gamma`` of dtype ``float32`` with shape ``(M, num_groups)``.
    """
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(w.shape)}")

    m, k = w.shape
    w_f = w.detach().float()

    if group_size is None:
        gamma = w_f.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
        w_q = (w_f / gamma).round().clamp(-1.0, 1.0).to(torch.int8)
        return w_q.contiguous(), gamma.contiguous()

    if group_size <= 0:
        raise ValueError(f"group_size must be positive or None, got {group_size}")

    num_groups = math.ceil(k / group_size)
    if k % group_size == 0:
        w_g = w_f.view(m, num_groups, group_size)
        gamma = w_g.abs().mean(dim=-1).clamp(min=eps)
        w_q = (w_g / gamma.unsqueeze(-1)).round().clamp(-1.0, 1.0).to(torch.int8).view(m, k)
        return w_q.contiguous(), gamma.contiguous()

    full_groups = k // group_size
    gamma_parts: list[Tensor] = []
    q_parts: list[Tensor] = []

    if full_groups > 0:
        w_full = w_f[:, : full_groups * group_size].view(m, full_groups, group_size)
        g_full = w_full.abs().mean(dim=-1).clamp(min=eps)
        q_full = (
            (w_full / g_full.unsqueeze(-1))
            .round()
            .clamp(-1.0, 1.0)
            .to(torch.int8)
            .view(m, full_groups * group_size)
        )
        gamma_parts.append(g_full)
        q_parts.append(q_full)

    w_tail = w_f[:, full_groups * group_size :]
    g_tail = w_tail.abs().mean(dim=-1, keepdim=True).clamp(min=eps)
    q_tail = (w_tail / g_tail).round().clamp(-1.0, 1.0).to(torch.int8)
    gamma_parts.append(g_tail)
    q_parts.append(q_tail)

    gamma = torch.cat(gamma_parts, dim=-1).contiguous()
    w_q = torch.cat(q_parts, dim=-1).contiguous()
    return w_q, gamma


def _validate_ternary_2d(w_q: Tensor) -> tuple[int, int]:
    if w_q.ndim != 2:
        raise ValueError(f"Expected 2D ternary tensor, got shape {tuple(w_q.shape)}")
    if w_q.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError(f"Expected integer ternary tensor, got dtype {w_q.dtype}")
    if w_q.numel() > 0:
        min_v = int(w_q.min().item())
        max_v = int(w_q.max().item())
        if min_v < -1 or max_v > 1:
            raise ValueError(
                f"Ternary weights must be in {{-1, 0, +1}}, got range [{min_v}, {max_v}]"
            )
    return int(w_q.shape[0]), int(w_q.shape[1])


def _normalize_scales(
    scales: Tensor | None,
    m: int,
    k: int,
    group_size: int | None,
    device: torch.device,
) -> Tensor:
    expected_groups = 1 if group_size is None else math.ceil(k / group_size)
    if scales is None:
        return torch.ones((m, expected_groups), dtype=torch.float32, device=device)
    if scales.ndim == 1:
        if expected_groups != 1 or scales.shape[0] != m:
            raise ValueError(
                f"Expected scales shape {(m, expected_groups)}, got {tuple(scales.shape)}"
            )
        return scales.unsqueeze(-1).to(dtype=torch.float32, device=device).contiguous()
    if tuple(scales.shape) != (m, expected_groups):
        raise ValueError(
            f"Expected scales shape {(m, expected_groups)}, got {tuple(scales.shape)}"
        )
    return scales.to(dtype=torch.float32, device=device).contiguous()


def pack_bp2(
    w_q: Tensor,
    scales: Tensor | None = None,
    group_size: int | None = None,
    tile_m: int = 128,
    tile_k: int = 64,
    swizzle: bool = True,
) -> PackedTernaryTensor:
    """Pack ternary ``{-1, 0, +1}`` weights into split-bitplane ``BP2_200`` format.

    Each 32 weights along ``K`` become one bitplane pair ``(pos_word, neg_word)``
    stored in ``torch.int32``. When ``swizzle=True``, payload tensors are padded
    to multiples of ``(tile_m, tile_k)`` and stored as
    ``(M_pad // tile_m, K_pad // tile_k, tile_m, tile_k // 32)``.
    """
    m, k = _validate_ternary_2d(w_q)
    scales_norm = _normalize_scales(scales, m, k, group_size, w_q.device)

    if swizzle:
        if tile_k <= 0 or tile_k % 32 != 0:
            raise ValueError(f"tile_k must be a positive multiple of 32, got {tile_k}")
        if tile_m < 2 or tile_m % 2 != 0:
            raise ValueError(f"tile_m must be an even integer >= 2, got {tile_m}")
        m_pad = math.ceil(m / tile_m) * tile_m
        k_pad = math.ceil(k / tile_k) * tile_k
        stored_tm, stored_tk = tile_m, tile_k
    else:
        m_pad = m
        k_pad = math.ceil(k / 32) * 32
        stored_tm, stored_tk = 0, 0

    w_pad = F.pad(w_q.to(torch.int8), (0, k_pad - k, 0, m_pad - m), value=0)
    k_words = k_pad // 32

    shifts = torch.arange(32, dtype=torch.int64, device=w_q.device)
    w_groups = w_pad.view(m_pad, k_words, 32)
    pos_words = ((w_groups == 1).to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)
    neg_words = ((w_groups == -1).to(torch.int64) << shifts).sum(dim=-1).to(torch.int32)

    if swizzle:
        num_tm = m_pad // stored_tm
        num_tk = k_pad // stored_tk
        tk_words = stored_tk // 32
        pos_words = (
            pos_words.view(num_tm, stored_tm, num_tk, tk_words).permute(0, 2, 1, 3).contiguous()
        )
        neg_words = (
            neg_words.view(num_tm, stored_tm, num_tk, tk_words).permute(0, 2, 1, 3).contiguous()
        )
    else:
        pos_words = pos_words.contiguous()
        neg_words = neg_words.contiguous()

    return PackedTernaryTensor(
        fmt="BP2_200",
        orig_shape=(m, k),
        padded_shape=(m_pad, k_pad),
        group_size=group_size,
        scales=scales_norm,
        tile_m=stored_tm,
        tile_k=stored_tk,
        pos_plane=pos_words,
        neg_plane=neg_words,
    )


def unpack_bp2(packed: PackedTernaryTensor) -> Tensor:
    """Unpack a ``BP2_200`` ``PackedTernaryTensor`` back to exact ``int8`` ternary values."""
    if packed.fmt != "BP2_200" or packed.pos_plane is None or packed.neg_plane is None:
        raise ValueError("Expected a BP2_200 PackedTernaryTensor")

    m, k = packed.orig_shape
    m_pad, k_pad = packed.padded_shape
    k_words = k_pad // 32

    pos_words = packed.pos_plane
    neg_words = packed.neg_plane
    if packed.swizzled:
        pos_words = pos_words.permute(0, 2, 1, 3).reshape(m_pad, k_words)
        neg_words = neg_words.permute(0, 2, 1, 3).reshape(m_pad, k_words)

    shifts = torch.arange(32, dtype=torch.int64, device=pos_words.device)
    pos_u = pos_words.to(torch.int64) & 0xFFFFFFFF
    neg_u = neg_words.to(torch.int64) & 0xFFFFFFFF
    pos_bits = ((pos_u.unsqueeze(-1) >> shifts) & 1).to(torch.int8)
    neg_bits = ((neg_u.unsqueeze(-1) >> shifts) & 1).to(torch.int8)
    w_pad = (pos_bits - neg_bits).reshape(m_pad, k_pad)
    return w_pad[:m, :k].contiguous()


def pack_t5(
    w_q: Tensor,
    scales: Tensor | None = None,
    group_size: int | None = None,
    pad_k_multiple: int = 80,
) -> PackedTernaryTensor:
    """Pack ternary ``{-1, 0, +1}`` weights into base-3 ``T5_160`` bytecode.

    Default ``pad_k_multiple=80`` aligns each row to 16 packed bytes (one
    128-bit ``uint4`` ``LDG.128`` vector load / four ``uint32`` words).
    """
    if pad_k_multiple <= 0 or pad_k_multiple % 5 != 0:
        raise ValueError(f"pad_k_multiple must be a positive multiple of 5, got {pad_k_multiple}")

    m, k = _validate_ternary_2d(w_q)
    scales_norm = _normalize_scales(scales, m, k, group_size, w_q.device)

    k_pad = math.ceil(k / pad_k_multiple) * pad_k_multiple
    w_pad = F.pad(w_q.to(torch.int8), (0, k_pad - k), value=0)
    t = (w_pad.to(torch.int16) + 1).view(m, k_pad // 5, 5)
    packed_bytes = (
        t[..., 0] + 3 * t[..., 1] + 9 * t[..., 2] + 27 * t[..., 3] + 81 * t[..., 4]
    ).to(torch.uint8).contiguous()

    return PackedTernaryTensor(
        fmt="T5_160",
        orig_shape=(m, k),
        padded_shape=(m, k_pad),
        group_size=group_size,
        scales=scales_norm,
        data=packed_bytes,
    )


def unpack_t5_mulshift(packed_bytes: Tensor) -> Tensor:
    """Decode base-3 ``uint8`` bytes (5 trits/byte) without integer division.

    Uses ``q = (x * 171) >> 9; r = x - 3 * q`` computed in ``int32`` (since
    ``242 * 171 = 41382`` overflows signed ``int16``). Returns ``int8`` values in
    ``{-1, 0, +1}`` with shape ``(*packed_bytes.shape, 5)``.
    """
    cur = packed_bytes.to(torch.int32)
    cols: list[Tensor] = []
    for _ in range(5):
        q = (cur * 171) >> 9
        r = cur - 3 * q
        cols.append((r - 1).to(torch.int8))
        cur = q
    return torch.stack(cols, dim=-1).contiguous()


def unpack_t5(
    packed: PackedTernaryTensor,
    method: T5DecodeMethod = "lut",
) -> Tensor:
    """Unpack a ``T5_160`` ``PackedTernaryTensor`` back to exact ``int8`` ternary values."""
    if packed.fmt != "T5_160" or packed.data is None:
        raise ValueError("Expected a T5_160 PackedTernaryTensor")

    m, k = packed.orig_shape
    _, k_pad = packed.padded_shape

    if method == "lut":
        lut = T5_LUT.to(device=packed.data.device)
        decoded = lut[packed.data.long()]
    elif method == "mulshift":
        decoded = unpack_t5_mulshift(packed.data)
    else:
        raise ValueError(f"Unknown T5 decode method: {method!r} (expected 'lut' or 'mulshift')")

    return decoded.reshape(m, k_pad)[:, :k].contiguous()


def pack_t5_u32(w_q: Tensor) -> tuple[Tensor, tuple[int, int]]:
    """Pack ternary ``{-1, 0, +1}`` weights at 20 trits per ``int32``/``uint32`` word.

    Returns ``(packed_u32, orig_shape)`` where ``packed_u32`` has dtype
    ``torch.int32`` and shape ``(M, ceil(K / 20))``.
    """
    m, k = _validate_ternary_2d(w_q)
    packed = pack_t5(w_q, pad_k_multiple=20)
    assert packed.data is not None
    b = packed.data.to(torch.int64).view(m, -1, 4)
    words = (b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)).to(
        torch.int32
    ).contiguous()
    return words, (m, k)


def unpack_t5_u32(
    packed_u32: Tensor,
    orig_shape: tuple[int, int],
    method: T5DecodeMethod = "mulshift",
) -> Tensor:
    """Unpack 20-trit ``int32``/``uint32`` words back to ``orig_shape``."""
    m, k = orig_shape
    u = packed_u32.to(torch.int64) & 0xFFFFFFFF
    bytes_4 = torch.stack(
        [
            (u & 0xFF).to(torch.uint8),
            ((u >> 8) & 0xFF).to(torch.uint8),
            ((u >> 16) & 0xFF).to(torch.uint8),
            ((u >> 24) & 0xFF).to(torch.uint8),
        ],
        dim=-1,
    ).reshape(m, -1)

    if method == "lut":
        decoded = T5_LUT.to(device=bytes_4.device)[bytes_4.long()]
    elif method == "mulshift":
        decoded = unpack_t5_mulshift(bytes_4)
    else:
        raise ValueError(f"Unknown T5 decode method: {method!r} (expected 'lut' or 'mulshift')")

    return decoded.reshape(m, -1)[:, :k].contiguous()
