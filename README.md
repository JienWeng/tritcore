# tritcore

A lightweight, open-source **1.58-bit ternary weight compression and CUDA kernel library** for PyTorch, built to cut memory bandwidth, VRAM footprint, and inference energy for low-power language models.

## Purpose

Standard dense matrix multiplications spend most of their energy moving heavy weights from memory and running floating-point multiplies. `tritcore` provides the low-level building blocks to replace dense linear layers with multiplication-free ternary weights (`{-1, 0, +1}`):

- **Bit-packing bytecode (`BP2_200` / `T5_160`) & `.bitbin` format** — packs ternary weights down to `2.0` or `1.60` bits/weight.
- **CUDA-compatible Triton & CUDA C++/PTX kernels** — fused 1.58-bit QAT training, packed register-unpack inference (`lop3.b32` + `__dp4a`), and double-sparse `ReLU^2` block skipping.
- **Drop-in PyTorch layers** — `BitLinear`, `PackedTernaryLinear`, and `DoubleSparseBitLinear`.

## License

Apache-2.0
