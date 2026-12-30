"""Reference PyTorch oracle, Triton kernels, and lazy CUDA C++/PTX dispatch."""

from tritcore.kernels.cuda_ptx import (
    bp2_gemv_int32_ptx,
    bp2_gemv_ptx,
    build_activation_block_mask_ptx,
    ds_bp2_gemv_int32_ptx,
    ds_bp2_gemv_ptx,
    has_cuda_ptx,
    t5_gemv_int32_ptx,
    t5_gemv_ptx,
    unpack_t5_to_bp2,
)
from tritcore.kernels.ref_ops import (
    bitlinear_ste_ref,
    dequant_weight_ternary,
    double_sparse_ternary_ref,
    exact_int32_ternary_matmul,
    quant_act_int8_absmax,
    quant_weight_ternary_absmean,
    rmsnorm_ref,
)
from tritcore.kernels.triton_double_sparse import (
    build_activation_block_mask,
    triton_double_sparse,
)
from tritcore.kernels.triton_gemv_bp2 import (
    triton_gemv_bp2,
    triton_gemv_bp2_int32,
)
from tritcore.kernels.triton_gemv_t5 import (
    triton_gemv_t5,
    triton_gemv_t5_int32,
)
from tritcore.kernels.triton_qat import (
    fused_bitlinear_qat,
    has_triton,
)

__all__ = [
    "bitlinear_ste_ref",
    "bp2_gemv_int32_ptx",
    "bp2_gemv_ptx",
    "build_activation_block_mask",
    "build_activation_block_mask_ptx",
    "dequant_weight_ternary",
    "double_sparse_ternary_ref",
    "ds_bp2_gemv_int32_ptx",
    "ds_bp2_gemv_ptx",
    "exact_int32_ternary_matmul",
    "fused_bitlinear_qat",
    "has_cuda_ptx",
    "has_triton",
    "quant_act_int8_absmax",
    "quant_weight_ternary_absmean",
    "rmsnorm_ref",
    "t5_gemv_int32_ptx",
    "t5_gemv_ptx",
    "triton_double_sparse",
    "triton_gemv_bp2",
    "triton_gemv_bp2_int32",
    "triton_gemv_t5",
    "triton_gemv_t5_int32",
    "unpack_t5_to_bp2",
]
