# tritcore

Standalone **1.58-bit ternary bit-packing bytecode** and **CUDA-compatible GPU kernel library** (Triton + CUDA C++/PTX) for PyTorch.

- License: Apache-2.0
- Scope: Layer 0 bit-packing bytecode, `.bitbin` checkpoint format, reference oracle, fused Triton QAT and packed inference kernels, ~200-line CUDA C++/PTX hot kernel (`lop3.b32` + `__dp4a`), drop-in PyTorch `nn` modules, training diagnostics, benchmarks, and Colab verification notebook.

## Bytecode Specification

| Format | Encoding | Bits / Weight | Layout | Typical Alignment |
|---|---|---:|---|---|
| `BP2_200` | Split bitplane (`pos_plane` where `w == +1`, `neg_plane` where `w == -1`) | `2.00` | 32 weights per `(uint32, uint32)` pair; optional warp-aligned tile swizzle `(num_tm, num_tk, tile_m=128, tile_k//32=2)` | `tile_m=128, tile_k=64` |
| `T5_160` | Base-3 bytecode (`{-1, 0, +1} -> {0, 1, 2}`, `b = t0 + 3*t1 + 9*t2 + 27*t3 + 81*t4`, 3^5 = 243 <= 256) | `1.60` | 5 trits per `uint8` (or 20 trits per `uint32`); decoded via 243-entry LUT or division-free `(x * 171) >> 9` | `K_pad` multiple of `80` (16 bytes / `LDG.128`) |

### Immutable `.bitbin` Format

1. Fixed 64-byte little-endian header: magic `b"TBIT"`, version `1`, encoding ID (`1 = BP2_200`, `2 = T5_160`), original/padded `(M, K)`, `group_size` (`0` for per-row), `tile_m`, `tile_k`, flags (`has_subln`, `has_bias`), `extra_len`, `scales_len_bytes`, `payload_len_bytes`.
2. Raw FP16 scales (`(M, num_groups)`).
3. Raw packed payload (`pos_plane` + `neg_plane` for `BP2_200`, or `data` bytes for `T5_160`).
4. Optional layer metadata (`eps`, FP16 `subln_weight`, FP16 `bias`).
5. 32-byte **SHA-256** digest verified on every load (`ValueError` on mismatch or truncation).

## Quickstart

### Training with `BitLinear` (FP32 Master Weights + STE)

```python
import torch
from tritcore import BitLinear, TernaryVitalsTracker

layer = BitLinear(768, 3072, bias=False, mode="auto", subln=True, group_size=None)
tracker = TernaryVitalsTracker()
tracker.attach(layer)

x = torch.randn(4, 16, 768)
y = layer(x)
y.pow(2).mean().backward()
tracker.step()
print(tracker.summary())
```

### Packed Ternary Inference & `.bitbin` Persistence

```python
from tritcore import PackedTernaryLinear

packed = PackedTernaryLinear.from_bitlinear(layer, fmt="T5_160", backend="auto")
packed.save_bitbin("proj.bitbin")
reloaded = PackedTernaryLinear.load_bitbin("proj.bitbin", backend="auto")
y_inf = reloaded(x)
```

### Double-Sparse FFN (`ReLU^2` + `BLOCK_K=64` Masking)

```python
from tritcore import DoubleSparseBitLinear

sparse = DoubleSparseBitLinear.from_bitlinear(layer, apply_relu2=True, block_k=64, backend="auto")
y_sp = sparse(x)
print(f"Skipped block ratio: {sparse.last_block_sparsity:.2%}")
```

### CUDA C++ / PTX Hot Kernel

```python
from tritcore.kernels.cuda_ptx import has_cuda_ptx, bp2_gemv_ptx, t5_gemv_ptx

if has_cuda_ptx():
    print("CUDA C++/PTX extension available (lazy JIT compiled into ~/.cache/tritcore)")
```

The kernel source lives in `src/tritcore/csrc/ternary_ptx_kernel.cu` and uses inline PTX `lop3.b32` (immLut `0xEC`) for split-bitplane unpacking, `__dp4a` for 4-way INT8 x ternary dot products, 128-bit `uint4`/`int4` (`LDG.128`) loads, `__shfl_xor_sync` warp reductions, and bank-conflict-free shared-memory LUT padding for `T5_160`. It compiles lazily with `nvcc` for `sm_80` (A100), `sm_89` (L4/RTX 4090), and `sm_90` (H100), and safely returns `False` from `has_cuda_ptx()` on CPU-only machines.

## Installation

```bash
pip install -e ".[dev]"        # CPU / MPS / dev testing
pip install -e ".[cuda,dev]"   # CUDA + Triton + pynvml + pytest
```

## Google Colab AI Ultra Verification & Benchmarks

Open [`notebooks/colab_cuda_verify_and_bench.ipynb`](notebooks/colab_cuda_verify_and_bench.ipynb) on an **A100**, **H100**, or **L4** runtime to:

1. Verify GPU architecture and CUDA toolkit.
2. Install `tritcore` with `[cuda,dev]` extras.
3. Run the full `pytest -v` suite including CUDA Triton and CUDA C++/PTX exact `int32` parity tests.
4. Run `benchmarks/bench_kernels.py` (with CUDA Graphs and `pynvml` energy when available) and `benchmarks/bench_training_qat.py`.
5. Run an end-to-end `BitLinear -> PackedTernaryLinear -> .bitbin` and `TernaryVitalsTracker` demo.
