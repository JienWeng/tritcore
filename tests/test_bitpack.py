"""Tests for Layer 0 bit-packing (BP2_200, T5_160), PTX helper math, and .bitbin format."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tritcore.format.bitpack import (
    T5_LUT,
    pack_bp2,
    pack_t5,
    pack_t5_u32,
    quantize_weights_absmean,
    unpack_bp2,
    unpack_t5,
    unpack_t5_mulshift,
    unpack_t5_u32,
)
from tritcore.format.checkpoint import load_bitbin, save_bitbin


@pytest.mark.parametrize("shape", [(1, 1), (13, 37), (129, 255), (128, 64), (768, 3072)])
@pytest.mark.parametrize("swizzle", [True, False])
def test_bp2_roundtrip_bit_exact(shape: tuple[int, int], swizzle: bool) -> None:
    torch.manual_seed(123 + shape[0] + shape[1])
    w_q = torch.randint(-1, 2, shape, dtype=torch.int8)
    packed = pack_bp2(w_q, tile_m=128, tile_k=64, swizzle=swizzle)
    assert packed.orig_shape == shape
    if swizzle:
        assert packed.padded_shape[0] % 128 == 0
        assert packed.padded_shape[1] % 64 == 0
        assert packed.swizzled
    else:
        assert packed.padded_shape[0] == shape[0]
        assert packed.padded_shape[1] % 32 == 0
        assert not packed.swizzled
    w_rec = unpack_bp2(packed)
    assert w_rec.dtype == torch.int8
    assert torch.equal(w_rec, w_q)


@pytest.mark.parametrize("shape", [(1, 1), (13, 37), (129, 255), (128, 64), (768, 3072)])
@pytest.mark.parametrize("method", ["lut", "mulshift"])
def test_t5_roundtrip_bit_exact(shape: tuple[int, int], method: str) -> None:
    torch.manual_seed(456 + shape[0] + shape[1])
    w_q = torch.randint(-1, 2, shape, dtype=torch.int8)
    packed = pack_t5(w_q, pad_k_multiple=80)
    assert packed.orig_shape == shape
    assert packed.padded_shape[1] % 80 == 0
    w_rec = unpack_t5(packed, method=method)  # type: ignore[arg-type]
    assert w_rec.dtype == torch.int8
    assert torch.equal(w_rec, w_q)


@pytest.mark.parametrize("shape", [(1, 1), (13, 37), (129, 255), (64, 80)])
def test_t5_u32_roundtrip(shape: tuple[int, int]) -> None:
    torch.manual_seed(789 + shape[0])
    w_q = torch.randint(-1, 2, shape, dtype=torch.int8)
    words, orig = pack_t5_u32(w_q)
    assert orig == shape
    assert words.dtype == torch.int32
    assert torch.equal(unpack_t5_u32(words, orig, method="mulshift"), w_q)
    assert torch.equal(unpack_t5_u32(words, orig, method="lut"), w_q)


def test_t5_lut_vs_mulshift_exhaustive() -> None:
    all_bytes = torch.arange(243, dtype=torch.uint8)
    decoded_ms = unpack_t5_mulshift(all_bytes)
    assert decoded_ms.shape == (243, 5)
    assert torch.equal(decoded_ms, T5_LUT)
    # Re-encode and confirm exact identity across all 243 codewords.
    t = decoded_ms.to(torch.int32) + 1
    reencoded = t[:, 0] + 3 * t[:, 1] + 9 * t[:, 2] + 27 * t[:, 3] + 81 * t[:, 4]
    assert torch.equal(reencoded, torch.arange(243, dtype=torch.int32))


def test_cuda_lop3_unpack_bp2_4x_simulation_exhaustive() -> None:
    """Exhaustively verify CUDA unpack_bp2_4x (lop3.b32 immLut 0xEC) over all 3^4=81 inputs."""
    mask32 = 0xFFFFFFFF

    def lop3_ec(a: int, b: int, c: int) -> int:
        res = 0
        for bit in range(32):
            ia = (a >> bit) & 1
            ib = (b >> bit) & 1
            ic = (c >> bit) & 1
            idx = (ia << 2) | (ib << 1) | ic
            res |= ((0xEC >> idx) & 1) << bit
        return res

    def unpack_bp2_4x(p4: int, n4: int) -> int:
        p_raw = (p4 * 0x00204081) & mask32
        n_mask = (((n4 * 0x00204081) & 0x01010101) * 0xFF) & mask32
        return lop3_ec(p_raw, n_mask, 0x01010101)

    for w0 in (-1, 0, 1):
        for w1 in (-1, 0, 1):
            for w2 in (-1, 0, 1):
                for w3 in (-1, 0, 1):
                    ws = (w0, w1, w2, w3)
                    p4 = sum((1 << i) for i, w in enumerate(ws) if w == 1)
                    n4 = sum((1 << i) for i, w in enumerate(ws) if w == -1)
                    out = unpack_bp2_4x(p4, n4)
                    for i, w in enumerate(ws):
                        byte = (out >> (8 * i)) & 0xFF
                        signed = byte - 256 if byte >= 128 else byte
                        assert signed == w


def test_cuda_byte_perm_t5_repacking_simulation() -> None:
    """Verify CUDA __byte_perm selectors repack 4x5=20 trits into 5 int32 words exactly."""

    def byte_perm(a: int, b: int, sel: int) -> int:
        src = [(a >> (8 * i)) & 0xFF for i in range(4)] + [
            (b >> (8 * i)) & 0xFF for i in range(4)
        ]
        out = 0
        for i in range(4):
            idx = (sel >> (4 * i)) & 0x7
            out |= src[idx] << (8 * i)
        return out

    def pack_entry(trits: list[int]) -> tuple[int, int]:
        bs = [x & 0xFF for x in trits]
        lo = bs[0] | (bs[1] << 8) | (bs[2] << 16) | (bs[3] << 24)
        hi = bs[4]
        return lo, hi

    torch.manual_seed(2026)
    for _ in range(100):
        w = torch.randint(-1, 2, (1, 20), dtype=torch.int8)
        packed4, _ = pack_t5_u32(w)
        word = int(packed4.item()) & 0xFFFFFFFF
        e = []
        for i in range(4):
            code = (word >> (8 * i)) & 0xFF
            e.append(pack_entry(T5_LUT[code].tolist()))

        w0 = e[0][0]
        w1 = byte_perm(e[0][1], e[1][0], 0x6540)
        w2 = byte_perm(byte_perm(e[1][0], e[1][1], 0x0043), e[2][0], 0x5410)
        w3 = byte_perm(byte_perm(e[2][0], e[2][1], 0x0432), e[3][0], 0x4210)
        w4 = byte_perm(e[3][0], e[3][1], 0x4321)

        unpacked: list[int] = []
        for ww in (w0, w1, w2, w3, w4):
            for bi in range(4):
                v = (ww >> (8 * bi)) & 0xFF
                unpacked.append(v - 256 if v >= 128 else v)
        assert unpacked == w[0].tolist()


def test_quantize_weights_absmean_groups() -> None:
    torch.manual_seed(7)
    w = torch.randn(19, 37)
    w_q_row, g_row = quantize_weights_absmean(w, group_size=None)
    assert w_q_row.dtype == torch.int8
    assert g_row.shape == (19, 1)
    assert torch.all(w_q_row.abs() <= 1)

    w_q_grp, g_grp = quantize_weights_absmean(w, group_size=16)
    assert g_grp.shape == (19, 3)
    # Tail group of length 5 must match exact mean of valid 5 elements (no zero dilution).
    tail_expected = w[:, 32:37].abs().mean(dim=-1).clamp(min=1e-5)
    assert torch.allclose(g_grp[:, 2], tail_expected, atol=1e-6)
    assert torch.all(w_q_grp.abs() <= 1)

    # All-zero row clamps gamma to eps >= 1e-5.
    w_zero = torch.zeros(4, 16)
    zq, zg = quantize_weights_absmean(w_zero)
    assert torch.all(zq == 0)
    assert torch.allclose(zg, torch.full((4, 1), 1e-5))


@pytest.mark.parametrize("fmt", ["BP2_200", "T5_160"])
def test_bitbin_roundtrip_and_sha256_corruption(tmp_path: Path, fmt: str) -> None:
    torch.manual_seed(99)
    w = torch.randn(37, 93)
    w_q, scales = quantize_weights_absmean(w, group_size=32)
    if fmt == "BP2_200":
        packed = pack_bp2(w_q, scales=scales, group_size=32, tile_m=128, tile_k=64, swizzle=True)
    else:
        packed = pack_t5(w_q, scales=scales, group_size=32, pad_k_multiple=80)

    ckpt_path = tmp_path / f"test_{fmt}.bitbin"
    save_bitbin(packed, ckpt_path)
    loaded = load_bitbin(ckpt_path)

    assert loaded.fmt == packed.fmt
    assert loaded.orig_shape == packed.orig_shape
    assert loaded.padded_shape == packed.padded_shape
    assert loaded.group_size == packed.group_size
    assert torch.allclose(loaded.scales, packed.scales.to(torch.float16).float(), atol=1e-6)
    if fmt == "BP2_200":
        assert torch.equal(unpack_bp2(loaded), w_q)
    else:
        assert torch.equal(unpack_t5(loaded), w_q)

    # Flip 1 byte in header, scales, payload, and digest -> every case must raise ValueError.
    raw = bytearray(ckpt_path.read_bytes())
    offsets = [0, 64, 80, len(raw) - 1]
    for off in offsets:
        corrupted = bytearray(raw)
        corrupted[off] ^= 0xFF
        bad_path = tmp_path / f"bad_{fmt}_{off}.bitbin"
        bad_path.write_bytes(bytes(corrupted))
        with pytest.raises(ValueError, match="SHA-256"):
            load_bitbin(bad_path)
