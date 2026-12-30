"""Drop-in PyTorch ``nn.Module`` layers for 1.58-bit ternary training and inference."""

from tritcore.nn.bitlinear import BitLinear
from tritcore.nn.packed_linear import PackedTernaryLinear
from tritcore.nn.sparse_linear import DoubleSparseBitLinear, relu_squared

__all__ = [
    "BitLinear",
    "DoubleSparseBitLinear",
    "PackedTernaryLinear",
    "relu_squared",
]
