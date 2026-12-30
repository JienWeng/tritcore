"""Immutable ``.bitbin`` binary checkpoint serialization with SHA-256 verification.

Layout (little-endian):
- Fixed 64-byte header (``struct.Struct("<4s11I2Q")``):
    magic (4s): b"TBIT"
    version (u32): 1
    encoding_id (u32): 1 = BP2_200, 2 = T5_160
    orig_m, orig_k, pad_m, pad_k (u32 each)
    group_size (u32, 0 denotes per-row / None)
    tile_m, tile_k (u32 each)
    flags (u32: bit 0 = has_subln, bit 1 = has_bias)
    extra_len (u32: length of optional layer metadata section)
    scales_len_bytes (u64)
    payload_len_bytes (u64)
- FP16 scales bytes (``(M, num_groups)`` row-major contiguous)
- Packed payload bytes:
    BP2_200: ``pos_plane`` (int32) followed by ``neg_plane`` (int32), equal sizes
    T5_160: ``data`` (uint8)
- Optional extra metadata bytes (``extra_len``):
    if flags != 0: float32 ``eps`` (4 bytes), followed by optional FP16
    ``subln_weight`` (``orig_k * 2`` bytes) and optional FP16 ``bias``
    (``orig_m * 2`` bytes).
- 32-byte SHA-256 digest over ``header + scales + payload + extra``.
"""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from tritcore.format.bitpack import PackedTernaryTensor

BITBIN_MAGIC = b"TBIT"
BITBIN_VERSION = 1
BITBIN_ENCODING_BP2_200 = 1
BITBIN_ENCODING_T5_160 = 2

_FLAG_HAS_SUBLN = 1 << 0
_FLAG_HAS_BIAS = 1 << 1

_HEADER_STRUCT = struct.Struct("<4s11I2Q")
_SHA256_LEN = 32


def _tensor_to_bytes(t: Tensor) -> bytes:
    cpu_contig = t.detach().cpu().contiguous().clone()
    return bytes(cpu_contig.untyped_storage())


def _bytes_to_tensor(buf: bytes, dtype: torch.dtype, shape: tuple[int, ...]) -> Tensor:
    if len(buf) == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(bytearray(buf), dtype=dtype).clone().reshape(shape)


def save_bitbin(
    packed: PackedTernaryTensor,
    path: str | Path,
    *,
    subln_weight: Tensor | None = None,
    bias: Tensor | None = None,
    eps: float = 1e-6,
) -> Path:
    """Serialize a ``PackedTernaryTensor`` (and optional layer params) to ``.bitbin``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    orig_m, orig_k = packed.orig_shape
    pad_m, pad_k = packed.padded_shape
    group_size_val = 0 if packed.group_size is None else int(packed.group_size)

    scales_fp16 = packed.scales.detach().cpu().to(torch.float16).contiguous()
    scales_bytes = _tensor_to_bytes(scales_fp16)

    if packed.fmt == "BP2_200":
        encoding_id = BITBIN_ENCODING_BP2_200
        assert packed.pos_plane is not None and packed.neg_plane is not None
        pos_bytes = _tensor_to_bytes(packed.pos_plane.to(torch.int32))
        neg_bytes = _tensor_to_bytes(packed.neg_plane.to(torch.int32))
        payload_bytes = pos_bytes + neg_bytes
    elif packed.fmt == "T5_160":
        encoding_id = BITBIN_ENCODING_T5_160
        assert packed.data is not None
        payload_bytes = _tensor_to_bytes(packed.data.to(torch.uint8))
    else:
        raise ValueError(f"Unsupported format: {packed.fmt!r}")

    flags = 0
    extra_parts: list[bytes] = []
    if subln_weight is not None:
        flags |= _FLAG_HAS_SUBLN
    if bias is not None:
        flags |= _FLAG_HAS_BIAS

    if flags != 0:
        extra_parts.append(struct.pack("<f", float(eps)))
        if subln_weight is not None:
            if tuple(subln_weight.shape) != (orig_k,):
                raise ValueError(
                    f"subln_weight must have shape {(orig_k,)}, got {tuple(subln_weight.shape)}"
                )
            extra_parts.append(_tensor_to_bytes(subln_weight.to(torch.float16)))
        if bias is not None:
            if tuple(bias.shape) != (orig_m,):
                raise ValueError(f"bias must have shape {(orig_m,)}, got {tuple(bias.shape)}")
            extra_parts.append(_tensor_to_bytes(bias.to(torch.float16)))

    extra_bytes = b"".join(extra_parts)
    header = _HEADER_STRUCT.pack(
        BITBIN_MAGIC,
        BITBIN_VERSION,
        encoding_id,
        orig_m,
        orig_k,
        pad_m,
        pad_k,
        group_size_val,
        packed.tile_m,
        packed.tile_k,
        flags,
        len(extra_bytes),
        len(scales_bytes),
        len(payload_bytes),
    )

    body = header + scales_bytes + payload_bytes + extra_bytes
    digest = hashlib.sha256(body).digest()
    out_path.write_bytes(body + digest)
    return out_path


def load_bitbin_full(path: str | Path) -> tuple[PackedTernaryTensor, dict[str, Any]]:
    """Load and SHA-256-verify a ``.bitbin`` checkpoint along with optional extras."""
    raw = Path(path).read_bytes()
    min_size = _HEADER_STRUCT.size + _SHA256_LEN
    if len(raw) < min_size:
        raise ValueError(
            f"Corrupt .bitbin file: size {len(raw)} bytes is smaller than minimum {min_size}"
        )

    body = raw[:-_SHA256_LEN]
    expected_digest = raw[-_SHA256_LEN:]
    actual_digest = hashlib.sha256(body).digest()
    if actual_digest != expected_digest:
        raise ValueError(
            "SHA-256 checksum verification failed for .bitbin checkpoint "
            f"(expected {expected_digest.hex()}, got {actual_digest.hex()})"
        )

    (
        magic,
        version,
        encoding_id,
        orig_m,
        orig_k,
        pad_m,
        pad_k,
        group_size_val,
        tile_m,
        tile_k,
        flags,
        extra_len,
        scales_len,
        payload_len,
    ) = _HEADER_STRUCT.unpack_from(body, 0)

    if magic != BITBIN_MAGIC:
        raise ValueError(f"Invalid .bitbin magic: {magic!r} (expected {BITBIN_MAGIC!r})")
    if version != BITBIN_VERSION:
        raise ValueError(f"Unsupported .bitbin version: {version} (expected {BITBIN_VERSION})")

    expected_body_len = _HEADER_STRUCT.size + scales_len + payload_len + extra_len
    if len(body) != expected_body_len:
        raise ValueError(
            f"Corrupt .bitbin section lengths: body is {len(body)} bytes, expected {expected_body_len}"
        )

    offset = _HEADER_STRUCT.size
    scales_buf = body[offset : offset + scales_len]
    offset += scales_len
    payload_buf = body[offset : offset + payload_len]
    offset += payload_len
    extra_buf = body[offset : offset + extra_len]

    group_size: int | None = None if group_size_val == 0 else int(group_size_val)
    num_groups = 1 if group_size is None else math.ceil(orig_k / group_size)
    expected_scales_len = orig_m * num_groups * 2
    if scales_len != expected_scales_len:
        raise ValueError(
            f"Invalid scales byte length: got {scales_len}, expected {expected_scales_len}"
        )
    scales = _bytes_to_tensor(scales_buf, torch.float16, (orig_m, num_groups)).to(torch.float32)

    if encoding_id == BITBIN_ENCODING_BP2_200:
        if payload_len % 2 != 0:
            raise ValueError("BP2_200 payload length must be even")
        half = payload_len // 2
        if tile_m > 0 and tile_k > 0:
            if pad_m % tile_m != 0 or pad_k % tile_k != 0 or tile_k % 32 != 0:
                raise ValueError("Invalid BP2_200 tile dimensions in .bitbin header")
            plane_shape: tuple[int, ...] = (
                pad_m // tile_m,
                pad_k // tile_k,
                tile_m,
                tile_k // 32,
            )
        else:
            if pad_k % 32 != 0:
                raise ValueError("Invalid BP2_200 pad_k in .bitbin header")
            plane_shape = (pad_m, pad_k // 32)
        expected_plane_bytes = math.prod(plane_shape) * 4
        if half != expected_plane_bytes:
            raise ValueError(
                f"Invalid BP2_200 plane byte length: got {half}, expected {expected_plane_bytes}"
            )
        pos_plane = _bytes_to_tensor(payload_buf[:half], torch.int32, plane_shape)
        neg_plane = _bytes_to_tensor(payload_buf[half:], torch.int32, plane_shape)
        packed = PackedTernaryTensor(
            fmt="BP2_200",
            orig_shape=(orig_m, orig_k),
            padded_shape=(pad_m, pad_k),
            group_size=group_size,
            scales=scales,
            tile_m=tile_m,
            tile_k=tile_k,
            pos_plane=pos_plane,
            neg_plane=neg_plane,
        )
    elif encoding_id == BITBIN_ENCODING_T5_160:
        if pad_k % 5 != 0:
            raise ValueError("Invalid T5_160 pad_k in .bitbin header")
        data_shape = (pad_m, pad_k // 5)
        expected_data_bytes = pad_m * (pad_k // 5)
        if payload_len != expected_data_bytes:
            raise ValueError(
                f"Invalid T5_160 payload length: got {payload_len}, expected {expected_data_bytes}"
            )
        data = _bytes_to_tensor(payload_buf, torch.uint8, data_shape)
        packed = PackedTernaryTensor(
            fmt="T5_160",
            orig_shape=(orig_m, orig_k),
            padded_shape=(pad_m, pad_k),
            group_size=group_size,
            scales=scales,
            data=data,
        )
    else:
        raise ValueError(f"Unknown .bitbin encoding ID: {encoding_id}")

    extras: dict[str, Any] = {
        "subln_weight": None,
        "bias": None,
        "eps": 1e-6,
    }
    if flags != 0:
        if len(extra_buf) < 4:
            raise ValueError("Corrupt .bitbin extra metadata header")
        (eps_val,) = struct.unpack_from("<f", extra_buf, 0)
        extras["eps"] = float(eps_val)
        eo = 4
        if flags & _FLAG_HAS_SUBLN:
            need = orig_k * 2
            if eo + need > len(extra_buf):
                raise ValueError("Corrupt .bitbin subln_weight section")
            extras["subln_weight"] = _bytes_to_tensor(
                extra_buf[eo : eo + need], torch.float16, (orig_k,)
            ).to(torch.float32)
            eo += need
        if flags & _FLAG_HAS_BIAS:
            need = orig_m * 2
            if eo + need > len(extra_buf):
                raise ValueError("Corrupt .bitbin bias section")
            extras["bias"] = _bytes_to_tensor(
                extra_buf[eo : eo + need], torch.float16, (orig_m,)
            ).to(torch.float32)
            eo += need
        if eo != len(extra_buf):
            raise ValueError("Unexpected trailing bytes in .bitbin extra metadata")
    elif extra_len != 0:
        raise ValueError("Unexpected extra metadata bytes when flags == 0")

    return packed, extras


def load_bitbin(path: str | Path) -> PackedTernaryTensor:
    """Load and SHA-256-verify a ``.bitbin`` checkpoint, returning the packed tensor."""
    packed, _ = load_bitbin_full(path)
    return packed
