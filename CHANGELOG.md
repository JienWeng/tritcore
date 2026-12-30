# Changelog

All notable changes to `tritcore` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-30

### Added
- **Fused Double-Sparse + `BP2_200` CUDA C++/PTX Kernel (`ds_bp2_gemv_ptx` / `ds_bp2_gemv_int32_ptx`)**:
  - Skips all-zero 32-block words warp-uniformly and skips zero 64-element K-blocks inside the PTX inner loop with exact `int32` accumulation parity.
  - Added fast warp-ballot CUDA activation block-mask builder (`build_activation_block_mask_ptx`).
- **Batched Register-Tiled `BP2_200` PTX (`BLOCK_B = 1, 2, 4, 8`)**:
  - Loads each weight chunk once and reuses across `BLOCK_B` activation vectors in registers.
  - Stages `x_int8` K-tiles in shared memory with `cp.async` on `sm_80+` to reduce register pressure while maintaining `0 B` spills.
- **Fast GPU `T5_160` -> `BP2_200` Unpack (`unpack_t5_to_bp2`)**:
  - Keeps `T5_160` as the default `.bitbin` on-disk format with optional fast GPU unpack-to-`BP2_200` on load (`PackedTernaryLinear.load_bitbin(..., unpack_to_bp2=True)` and `.to_bp2()`).
- **Open-Source Release Hygiene**:
  - Added `CONTRIBUTING.md`, `CHANGELOG.md`, `SECURITY.md`, GitHub issue/PR templates, and GitHub Actions CI workflow (CPU pytest matrix, `ruff` lint, and wheel/sdist build check).

### Changed
- **Triton Hardening (Triton 3.9+ / CUDA 13.x)**:
  - Explicit `out_dtype=tl.int32` on all INT8 `tl.dot` calls across `triton_gemv_bp2`, `triton_gemv_t5`, and `triton_double_sparse`.
  - Plain `tl.int32` shift/bit-unpack paths and `uint32` block-mask accumulation with `int32` bitcast store.
  - Fixed `_fused_weight_ternary_quant_kernel` loop bound to `range(0, GROUP_SIZE, BLOCK_K)`.
- **Vectorized Triton Prefill & Auto-Dispatch**:
  - Vectorized `BP2_200` Triton prefill loads (`BLOCK_K_WORDS = 4` = 128 trits) and routed `B >= 8` (padding `B = 8..15` to `BLOCK_B = 16`) onto the INT8 Tensor Core `tl.dot` path.
  - Updated `PackedTernaryLinear` and `DoubleSparseBitLinear` `backend="auto"` routing: `B <= 7` dense -> `bp2_cuda_ptx`, `B <= 7` sparse FFN -> `ds_bp2_cuda_ptx`, `B >= 8` prefill -> vectorized INT8 Tensor Core Triton.
- **Auto-Discovery of pip/uv CUDA Toolkits**:
  - `_find_nvcc()` automatically detects `nvidia/cu13`, `nvidia/cu12`, and `nvidia/cuda_nvcc` inside the active Python environment.

## [0.1.0] - 2026-12-29

### Added
- Initial standalone release of `tritcore`:
  - `BP2_200` (2.00 bits/weight split-bitplane) and `T5_160` (1.60 bits/weight base-3 bytecode) packing/unpacking with `.bitbin` SHA-256 checkpoint format.
  - Fused Triton QAT (`fused_bitlinear_qat`) with `torch.library.custom_op` and `torch.compile` support.
  - Triton and CUDA C++/PTX inference kernels (`bp2_gemv_ptx`, `t5_gemv_ptx`, `triton_gemv_bp2`, `triton_gemv_t5`, `triton_double_sparse`).
  - Drop-in PyTorch layers (`BitLinear`, `PackedTernaryLinear`, `DoubleSparseBitLinear`) and `TernaryVitalsTracker`.
