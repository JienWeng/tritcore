// High-performance packed 1.58-bit ternary GEMV/small-batch GEMM CUDA/PTX kernels.
// BP2_200: swizzled split-bitplane (inline PTX lop3.b32 + __dp4a + uint4 LDG.128)
//          with SMEM-staged x_int8 (cp.async on sm_80+), batched register tiling
//          (BLOCK_B = 1, 2, 4, 8), and fused double-sparse K-block skipping.
// T5_160:  base-3 bytecode, 5 trits/byte (bank-conflict-free shared LUT + __dp4a)
//          plus fast GPU T5_160 -> swizzled BP2_200 unpack kernel.
// Compiles cleanly with nvcc on CUDA 12.x/13.x for sm_80, sm_86, sm_89, and sm_90.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {

// Unpack 4 trits into 4 packed signed int8 bytes (+1->0x01, 0->0x00, -1->0xFF).
// lop3.b32 immLut 0xEC computes (a & c) | b: a=p_raw, b=n_mask, c=0x01010101.
__device__ __forceinline__ int32_t unpack_bp2_4x(uint32_t p4, uint32_t n4) {
    uint32_t p_raw = p4 * 0x00204081u;
    uint32_t n_mask = ((n4 * 0x00204081u) & 0x01010101u) * 0xFFu;
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, 0xEC;" : "=r"(out) : "r"(p_raw), "r"(n_mask), "r"(0x01010101u));
    return static_cast<int32_t>(out);
}

// Accumulate 32 trits (one uint32 pos/neg word) against 8 int32 words in SMEM
// (1 register at a time for x to keep register pressure <= 32 regs/thread).
__device__ __forceinline__ int32_t dp4a_bp2_32_smem(uint32_t pos, uint32_t neg, const int32_t* x8, int32_t acc) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc = __dp4a(unpack_bp2_4x((pos >> (4 * i)) & 0xFu, (neg >> (4 * i)) & 0xFu), x8[i], acc);
    }
    return acc;
}

// Accumulate 16 trits (low 16 bits of pos/neg) against one 16-byte int4 activation chunk.
__device__ __forceinline__ int32_t dp4a_bp2_16(uint32_t pos16, uint32_t neg16, int4 xv, int32_t acc) {
    acc = __dp4a(unpack_bp2_4x(pos16 & 0xFu, neg16 & 0xFu), xv.x, acc);
    acc = __dp4a(unpack_bp2_4x((pos16 >> 4) & 0xFu, (neg16 >> 4) & 0xFu), xv.y, acc);
    acc = __dp4a(unpack_bp2_4x((pos16 >> 8) & 0xFu, (neg16 >> 8) & 0xFu), xv.z, acc);
    acc = __dp4a(unpack_bp2_4x((pos16 >> 12) & 0xFu, (neg16 >> 12) & 0xFu), xv.w, acc);
    return acc;
}

__device__ __forceinline__ int32_t warp_reduce_sum(int32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    return val;
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* glob_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *reinterpret_cast<int4*>(smem_ptr) = *reinterpret_cast<const int4*>(glob_ptr);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// ============================================================================
// 1. Batched Register-Tiled BP2_200 PTX Kernel with SMEM x_int8 Staging
//    - Stages 2048-byte K-tiles (32 x 64-element blocks) per batch row in SMEM
//      using cp.async on sm_80+, shared across all 8 warps in the CTA.
//    - Processes one int4 (16 bytes) at a time to keep register pressure <= 32
//      regs/thread with 0 B spills.
//    - Loads each uint4 weight chunk ONCE and reuses across BLOCK_B vectors.
// ============================================================================

template <int BLOCK_B, bool RETURN_INT32>
__device__ __forceinline__ void bp2_gemv_ptx_impl(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B,
    int M,
    int K_pad,
    int num_tk,
    int tile_m,
    bool has_bias
) {
    // 128 int4s = 2048 int8s = 32 K-blocks of 64 elements per batch row.
    __shared__ int4 x_smem[BLOCK_B][128];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp_id) * 2;
    const int row1 = row0 + 1;
    const int b_base = blockIdx.y * BLOCK_B;
    const bool valid_warp = (row0 < M);

    const int tm = valid_warp ? (row0 / tile_m) : 0;
    const int rm = valid_warp ? (row0 % tile_m) : 0;
    const uint4* pos_v4 = reinterpret_cast<const uint4*>(pos_plane);
    const uint4* neg_v4 = reinterpret_cast<const uint4*>(neg_plane);
    const int k_v4 = K_pad >> 4;  // K_pad / 16

    int32_t acc0[BLOCK_B];
    int32_t acc1[BLOCK_B];
    #pragma unroll
    for (int bi = 0; bi < BLOCK_B; ++bi) {
        acc0[bi] = 0;
        acc1[bi] = 0;
    }

    for (int tk_base = 0; tk_base < num_tk; tk_base += 32) {
        const int v4_base = tk_base * 4;
        const int v4_rem = k_v4 - v4_base;
        const int v4_count = v4_rem < 128 ? v4_rem : 128;

        // Cooperatively stage BLOCK_B x 2048 bytes of x_int8 into SMEM.
        constexpr int total_v4 = BLOCK_B * 128;
        #pragma unroll
        for (int idx = tid; idx < total_v4; idx += 256) {
            const int bi = idx >> 7;
            const int vi = idx & 127;
            const int b_idx = b_base + bi;
            if (b_idx < B && vi < v4_count) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_int8 + static_cast<size_t>(b_idx) * K_pad
                ) + v4_base + vi;
                cp_async_16(&x_smem[bi][vi], src);
            } else {
                x_smem[bi][vi] = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        const int tk = tk_base + lane_id;
        if (valid_warp && tk < num_tk) {
            const size_t w_idx = (static_cast<size_t>(tm * num_tk + tk) * tile_m + rm) >> 1;
            const uint4 p4 = pos_v4[w_idx];
            const uint4 n4 = neg_v4[w_idx];
            const int x_off = lane_id * 4;

            #pragma unroll
            for (int bi = 0; bi < BLOCK_B; ++bi) {
                const int32_t* x_lo = reinterpret_cast<const int32_t*>(&x_smem[bi][x_off]);
                const int32_t* x_hi = x_lo + 8;
                acc0[bi] = dp4a_bp2_32_smem(p4.x, n4.x, x_lo, acc0[bi]);
                acc1[bi] = dp4a_bp2_32_smem(p4.z, n4.z, x_lo, acc1[bi]);
                acc0[bi] = dp4a_bp2_32_smem(p4.y, n4.y, x_hi, acc0[bi]);
                acc1[bi] = dp4a_bp2_32_smem(p4.w, n4.w, x_hi, acc1[bi]);
            }
        }
        __syncthreads();
    }

    if (!valid_warp) return;

    #pragma unroll
    for (int bi = 0; bi < BLOCK_B; ++bi) {
        acc0[bi] = warp_reduce_sum(acc0[bi]);
        acc1[bi] = warp_reduce_sum(acc1[bi]);
    }

    if (lane_id == 0) {
        const float sw0 = RETURN_INT32 ? 0.0f : scale_w[row0];
        const float sw1 = (RETURN_INT32 || row1 >= M) ? 0.0f : scale_w[row1];
        const float b0 = (!RETURN_INT32 && has_bias) ? bias[row0] : 0.0f;
        const float b1 = (!RETURN_INT32 && has_bias && row1 < M) ? bias[row1] : 0.0f;

        #pragma unroll
        for (int bi = 0; bi < BLOCK_B; ++bi) {
            const int b_idx = b_base + bi;
            if (b_idx < B) {
                const size_t ob = static_cast<size_t>(b_idx) * M;
                if constexpr (RETURN_INT32) {
                    auto* o = reinterpret_cast<int32_t*>(out);
                    o[ob + row0] = acc0[bi];
                    if (row1 < M) o[ob + row1] = acc1[bi];
                } else {
                    auto* o = reinterpret_cast<float*>(out);
                    const float sx = scale_x[b_idx];
                    o[ob + row0] = static_cast<float>(acc0[bi]) * sx * sw0 + b0;
                    if (row1 < M) o[ob + row1] = static_cast<float>(acc1[bi]) * sx * sw1 + b1;
                }
            }
        }
    }
}

// B=1 decode kernel: no __launch_bounds__ so -maxrregcount=32 caps at 32 regs, 0 B spills.
template <bool RETURN_INT32>
__global__ void bp2_gemv_b1_ptx_kernel(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B, int M, int K_pad, int num_tk, int tile_m, bool has_bias
) {
    bp2_gemv_ptx_impl<1, RETURN_INT32>(x_int8, pos_plane, neg_plane, scale_x, scale_w, bias, out, B, M, K_pad, num_tk, tile_m, has_bias);
}

// Batched BLOCK_B=2,4 register-tiled kernels: __launch_bounds__(256) ensures 0 B spills.
template <int BLOCK_B, bool RETURN_INT32>
__global__ __launch_bounds__(256) void bp2_gemv_ptx_kernel(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B, int M, int K_pad, int num_tk, int tile_m, bool has_bias
) {
    bp2_gemv_ptx_impl<BLOCK_B, RETURN_INT32>(x_int8, pos_plane, neg_plane, scale_x, scale_w, bias, out, B, M, K_pad, num_tk, tile_m, has_bias);
}

// ============================================================================
// 2. Specialized BLOCK_B = 8 Register-Tiled BP2_200 PTX Kernel (1 row / warp)
//    Using 1 row per warp cuts accumulator registers from 16 -> 8 so even B=8
//    stays <= 32 regs/thread with 0 B spills while reusing weight loads 8x.
// ============================================================================

template <bool RETURN_INT32>
__global__ __launch_bounds__(256) void bp2_gemv_b8_ptx_kernel(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B,
    int M,
    int K_pad,
    int num_tk,
    int tile_m,
    bool has_bias
) {
    __shared__ int4 x_smem[8][128];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row = blockIdx.x * 8 + warp_id;
    const int b_base = blockIdx.y * 8;
    const bool valid_warp = (row < M);

    const int tm = valid_warp ? (row / tile_m) : 0;
    const int rm = valid_warp ? (row % tile_m) : 0;
    const uint2* pos_v2 = reinterpret_cast<const uint2*>(pos_plane);
    const uint2* neg_v2 = reinterpret_cast<const uint2*>(neg_plane);
    const int k_v4 = K_pad >> 4;

    int32_t acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int tk_base = 0; tk_base < num_tk; tk_base += 32) {
        const int v4_base = tk_base * 4;
        const int v4_rem = k_v4 - v4_base;
        const int v4_count = v4_rem < 128 ? v4_rem : 128;

        #pragma unroll
        for (int idx = tid; idx < 1024; idx += 256) {
            const int bi = idx >> 7;
            const int vi = idx & 127;
            const int b_idx = b_base + bi;
            if (b_idx < B && vi < v4_count) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_int8 + static_cast<size_t>(b_idx) * K_pad
                ) + v4_base + vi;
                cp_async_16(&x_smem[bi][vi], src);
            } else {
                x_smem[bi][vi] = make_int4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        const int tk = tk_base + lane_id;
        if (valid_warp && tk < num_tk) {
            const size_t w_idx = static_cast<size_t>(tm * num_tk + tk) * tile_m + rm;
            const uint2 p2 = pos_v2[w_idx];
            const uint2 n2 = neg_v2[w_idx];
            const int x_off = lane_id * 4;

            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                acc[bi] = dp4a_bp2_16(p2.x, n2.x, x_smem[bi][x_off + 0], acc[bi]);
                acc[bi] = dp4a_bp2_16(p2.x >> 16, n2.x >> 16, x_smem[bi][x_off + 1], acc[bi]);
                acc[bi] = dp4a_bp2_16(p2.y, n2.y, x_smem[bi][x_off + 2], acc[bi]);
                acc[bi] = dp4a_bp2_16(p2.y >> 16, n2.y >> 16, x_smem[bi][x_off + 3], acc[bi]);
            }
        }
        __syncthreads();
    }

    if (!valid_warp) return;

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        acc[bi] = warp_reduce_sum(acc[bi]);
    }

    if (lane_id == 0) {
        const float sw = RETURN_INT32 ? 0.0f : scale_w[row];
        const float bv = (!RETURN_INT32 && has_bias) ? bias[row] : 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            const int b_idx = b_base + bi;
            if (b_idx < B) {
                const size_t idx = static_cast<size_t>(b_idx) * M + row;
                if constexpr (RETURN_INT32) {
                    reinterpret_cast<int32_t*>(out)[idx] = acc[bi];
                } else {
                    reinterpret_cast<float*>(out)[idx] =
                        static_cast<float>(acc[bi]) * scale_x[b_idx] * sw + bv;
                }
            }
        }
    }
}

// ============================================================================
// 3. Fused Double-Sparse + BP2_200 PTX Kernel (ds_bp2_gemv_ptx_kernel)
//    - Accepts uint32 bitmask over 64-element K-blocks (matching BP2 tile_k=64).
//    - Skips all-zero 32-block words warp-uniformly (`if (any_mw == 0u) continue`)
//      AND skips zero individual K-blocks inside the inner loop
//      (`if (!(any_mw & bit)) continue;`) without issuing HBM weight loads.
//    - Supports BLOCK_B = 1, 2, 4 (register-tiled) and exact int32/fp32 output.
// ============================================================================

template <int BLOCK_B, bool RETURN_INT32>
__device__ __forceinline__ void ds_bp2_gemv_ptx_impl(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const uint32_t* __restrict__ block_mask,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B,
    int M,
    int K_pad,
    int num_tk,
    int num_mask_words,
    int tile_m,
    bool has_bias
) {
    __shared__ int4 x_smem[BLOCK_B][128];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int row0 = (blockIdx.x * 8 + warp_id) * 2;
    const int row1 = row0 + 1;
    const int b_base = blockIdx.y * BLOCK_B;
    const bool valid_warp = (row0 < M);

    const int tm = valid_warp ? (row0 / tile_m) : 0;
    const int rm = valid_warp ? (row0 % tile_m) : 0;
    const uint4* pos_v4 = reinterpret_cast<const uint4*>(pos_plane);
    const uint4* neg_v4 = reinterpret_cast<const uint4*>(neg_plane);
    const int k_v4 = K_pad >> 4;
    const uint32_t lane_bit = 1u << lane_id;

    int32_t acc0[BLOCK_B];
    int32_t acc1[BLOCK_B];
    #pragma unroll
    for (int bi = 0; bi < BLOCK_B; ++bi) {
        acc0[bi] = 0;
        acc1[bi] = 0;
    }

    for (int w = 0; w < num_mask_words; ++w) {
        uint32_t mw[BLOCK_B];
        uint32_t any_mw = 0u;
        #pragma unroll
        for (int bi = 0; bi < BLOCK_B; ++bi) {
            const int b_idx = b_base + bi;
            mw[bi] = (b_idx < B) ? block_mask[static_cast<size_t>(b_idx) * num_mask_words + w] : 0u;
            any_mw |= mw[bi];
        }
        if (any_mw == 0u) continue;  // Block-uniform skip of 32 K-blocks (2048 elements).

        const int tk_base = w << 5;
        const int v4_base = tk_base * 4;
        const int v4_rem = k_v4 - v4_base;
        const int v4_count = v4_rem < 128 ? v4_rem : 128;

        // Only stage active K-blocks of x_int8 into SMEM using cp.async.
        constexpr int total_v4 = BLOCK_B * 128;
        #pragma unroll
        for (int idx = tid; idx < total_v4; idx += 256) {
            const int bi = idx >> 7;
            const int vi = idx & 127;
            const int b_idx = b_base + bi;
            const uint32_t blk_bit = 1u << (vi >> 2);
            if (b_idx < B && vi < v4_count && (mw[bi] & blk_bit)) {
                const int4* src = reinterpret_cast<const int4*>(
                    x_int8 + static_cast<size_t>(b_idx) * K_pad
                ) + v4_base + vi;
                cp_async_16(&x_smem[bi][vi], src);
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();

        const int tk = tk_base + lane_id;
        if (valid_warp && tk < num_tk && (any_mw & lane_bit)) {
            const size_t w_idx = (static_cast<size_t>(tm * num_tk + tk) * tile_m + rm) >> 1;
            const uint4 p4 = pos_v4[w_idx];
            const uint4 n4 = neg_v4[w_idx];
            const int x_off = lane_id * 4;

            #pragma unroll
            for (int bi = 0; bi < BLOCK_B; ++bi) {
                if (mw[bi] & lane_bit) {
                    const int32_t* x_lo = reinterpret_cast<const int32_t*>(&x_smem[bi][x_off]);
                    const int32_t* x_hi = x_lo + 8;
                    acc0[bi] = dp4a_bp2_32_smem(p4.x, n4.x, x_lo, acc0[bi]);
                    acc1[bi] = dp4a_bp2_32_smem(p4.z, n4.z, x_lo, acc1[bi]);
                    acc0[bi] = dp4a_bp2_32_smem(p4.y, n4.y, x_hi, acc0[bi]);
                    acc1[bi] = dp4a_bp2_32_smem(p4.w, n4.w, x_hi, acc1[bi]);
                }
            }
        }
        __syncthreads();
    }

    if (!valid_warp) return;

    #pragma unroll
    for (int bi = 0; bi < BLOCK_B; ++bi) {
        acc0[bi] = warp_reduce_sum(acc0[bi]);
        acc1[bi] = warp_reduce_sum(acc1[bi]);
    }

    if (lane_id == 0) {
        const float sw0 = RETURN_INT32 ? 0.0f : scale_w[row0];
        const float sw1 = (RETURN_INT32 || row1 >= M) ? 0.0f : scale_w[row1];
        const float b0 = (!RETURN_INT32 && has_bias) ? bias[row0] : 0.0f;
        const float b1 = (!RETURN_INT32 && has_bias && row1 < M) ? bias[row1] : 0.0f;

        #pragma unroll
        for (int bi = 0; bi < BLOCK_B; ++bi) {
            const int b_idx = b_base + bi;
            if (b_idx < B) {
                const size_t ob = static_cast<size_t>(b_idx) * M;
                if constexpr (RETURN_INT32) {
                    auto* o = reinterpret_cast<int32_t*>(out);
                    o[ob + row0] = acc0[bi];
                    if (row1 < M) o[ob + row1] = acc1[bi];
                } else {
                    auto* o = reinterpret_cast<float*>(out);
                    const float sx = scale_x[b_idx];
                    o[ob + row0] = static_cast<float>(acc0[bi]) * sx * sw0 + b0;
                    if (row1 < M) o[ob + row1] = static_cast<float>(acc1[bi]) * sx * sw1 + b1;
                }
            }
        }
    }
}

// B=1 double-sparse decode kernel: <= 32 regs/thread, 0 B spills.
template <bool RETURN_INT32>
__global__ void ds_bp2_gemv_b1_ptx_kernel(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const uint32_t* __restrict__ block_mask,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B, int M, int K_pad, int num_tk, int num_mask_words, int tile_m, bool has_bias
) {
    ds_bp2_gemv_ptx_impl<1, RETURN_INT32>(x_int8, pos_plane, neg_plane, block_mask, scale_x, scale_w, bias, out, B, M, K_pad, num_tk, num_mask_words, tile_m, has_bias);
}

// Batched BLOCK_B=2,4 double-sparse kernels: __launch_bounds__(256) ensures 0 B spills.
template <int BLOCK_B, bool RETURN_INT32>
__global__ __launch_bounds__(256) void ds_bp2_gemv_ptx_kernel(
    const int8_t* __restrict__ x_int8,
    const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane,
    const uint32_t* __restrict__ block_mask,
    const float* __restrict__ scale_x,
    const float* __restrict__ scale_w,
    const float* __restrict__ bias,
    void* __restrict__ out,
    int B, int M, int K_pad, int num_tk, int num_mask_words, int tile_m, bool has_bias
) {
    ds_bp2_gemv_ptx_impl<BLOCK_B, RETURN_INT32>(x_int8, pos_plane, neg_plane, block_mask, scale_x, scale_w, bias, out, B, M, K_pad, num_tk, num_mask_words, tile_m, has_bias);
}

// ============================================================================
// 4. Fast Warp-Ballot Activation Block Mask Builder (block_k = 64)
//    Each warp builds one 32-bit mask word (32 x 64 = 2048 int8 elements) in
//    a single __ballot_sync instruction.
// ============================================================================

__global__ __launch_bounds__(256) void build_block_mask_ptx_kernel(
    const int8_t* __restrict__ x_int8,
    uint32_t* __restrict__ mask_out,
    int B,
    int K,
    int num_words
) {
    const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane_id = threadIdx.x & 31;
    const int b = blockIdx.y;
    if (b >= B || warp_global >= num_words) return;

    const int bk = (warp_global << 5) + lane_id;
    const int k_start = bk * 64;
    int nz = 0;
    if (k_start < K) {
        const int8_t* row_x = x_int8 + static_cast<size_t>(b) * K;
        if (k_start + 64 <= K && ((reinterpret_cast<uintptr_t>(row_x + k_start) & 15u) == 0u)) {
            const int4* v4 = reinterpret_cast<const int4*>(row_x + k_start);
            int32_t acc = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int4 v = v4[i];
                acc |= v.x | v.y | v.z | v.w;
            }
            nz = (acc != 0);
        } else {
            const int k_end = (k_start + 64 < K) ? (k_start + 64) : K;
            for (int k = k_start; k < k_end; ++k) {
                if (row_x[k] != 0) {
                    nz = 1;
                    break;
                }
            }
        }
    }
    const uint32_t word = __ballot_sync(0xFFFFFFFFu, nz);
    if (lane_id == 0) {
        mask_out[static_cast<size_t>(b) * num_words + warp_global] = word;
    }
}

// ============================================================================
// 5. T5_160 Base-3 Bytecode GEMV PTX Kernel + Fast GPU T5 -> BP2 Unpack
// ============================================================================

// Stride-3 words (12B) per entry => gcd(3, 32) == 1 (bank-conflict-free SMEM).
struct alignas(4) T5LutPadded { uint32_t lo, hi, _pad; };

__device__ __forceinline__ int32_t dp4a_t5_u32(uint32_t packed4, const int32_t* x5, const T5LutPadded* lut) {
    const T5LutPadded e0 = lut[packed4 & 0xFFu], e1 = lut[(packed4 >> 8) & 0xFFu];
    const T5LutPadded e2 = lut[(packed4 >> 16) & 0xFFu], e3 = lut[(packed4 >> 24) & 0xFFu];
    const uint32_t w0 = e0.lo;
    const uint32_t w1 = __byte_perm(e0.hi, e1.lo, 0x6540u);
    const uint32_t w2 = __byte_perm(__byte_perm(e1.lo, e1.hi, 0x0043u), e2.lo, 0x5410u);
    const uint32_t w3 = __byte_perm(__byte_perm(e2.lo, e2.hi, 0x0432u), e3.lo, 0x4210u);
    const uint32_t w4 = __byte_perm(e3.lo, e3.hi, 0x4321u);
    int32_t acc = __dp4a(static_cast<int32_t>(w0), x5[0], 0);
    acc = __dp4a(static_cast<int32_t>(w1), x5[1], acc);
    acc = __dp4a(static_cast<int32_t>(w2), x5[2], acc);
    acc = __dp4a(static_cast<int32_t>(w3), x5[3], acc);
    return __dp4a(static_cast<int32_t>(w4), x5[4], acc);
}

template <bool RETURN_INT32>
__global__ __launch_bounds__(256) void t5_gemv_ptx_kernel(
    const int8_t* __restrict__ x_int8, const uint8_t* __restrict__ data,
    const float* __restrict__ scale_x, const float* __restrict__ scale_w,
    const float* __restrict__ bias, void* __restrict__ out,
    int M, int K_pad, int num_vec, bool has_bias
) {
    __shared__ T5LutPadded smem_lut[256];
    if (threadIdx.x < 243) {
        uint32_t v = threadIdx.x, q;
        q = (v * 171u) >> 9; uint32_t t0 = (v - 3u * q - 1u) & 0xFFu; v = q;
        q = (v * 171u) >> 9; uint32_t t1 = (v - 3u * q - 1u) & 0xFFu; v = q;
        q = (v * 171u) >> 9; uint32_t t2 = (v - 3u * q - 1u) & 0xFFu; v = q;
        q = (v * 171u) >> 9; uint32_t t3 = (v - 3u * q - 1u) & 0xFFu; v = q;
        q = (v * 171u) >> 9; uint32_t t4 = (v - 3u * q - 1u) & 0xFFu;
        smem_lut[threadIdx.x] = {t0 | (t1 << 8) | (t2 << 16) | (t3 << 24), t4, 0u};
    }
    __syncthreads();  // MUST run before any warp early-return.

    const int warp_id = threadIdx.x >> 5, lane_id = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id, b = blockIdx.y;
    if (row >= M) return;

    const uint4* w_v4 = reinterpret_cast<const uint4*>(data) + static_cast<size_t>(row) * num_vec;
    const int4* x_v4 = reinterpret_cast<const int4*>(x_int8 + static_cast<size_t>(b) * K_pad);
    int32_t acc = 0;

    for (int v = lane_id; v < num_vec; v += 32) {
        const uint4 w4 = w_v4[v];
        const int xb = v * 5;
        const int4 xv0 = x_v4[xb + 0], xv1 = x_v4[xb + 1], xv2 = x_v4[xb + 2];
        const int4 xv3 = x_v4[xb + 3], xv4 = x_v4[xb + 4];
        const int32_t x20[20] = {
            xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w, xv2.x, xv2.y,
            xv2.z, xv2.w, xv3.x, xv3.y, xv3.z, xv3.w, xv4.x, xv4.y, xv4.z, xv4.w
        };
        acc += dp4a_t5_u32(w4.x, x20, smem_lut) + dp4a_t5_u32(w4.y, x20 + 5, smem_lut)
             + dp4a_t5_u32(w4.z, x20 + 10, smem_lut) + dp4a_t5_u32(w4.w, x20 + 15, smem_lut);
    }
    acc = warp_reduce_sum(acc);
    if (lane_id == 0) {
        const size_t idx = static_cast<size_t>(b) * M + row;
        if constexpr (RETURN_INT32) reinterpret_cast<int32_t*>(out)[idx] = acc;
        else reinterpret_cast<float*>(out)[idx] =
            static_cast<float>(acc) * scale_x[b] * scale_w[row] + (has_bias ? bias[row] : 0.0f);
    }
}

// Fast GPU T5_160 -> swizzled BP2_200 unpack kernel (1 thread per 32-trit word).
__global__ __launch_bounds__(256) void t5_to_bp2_swizzled_kernel(
    const uint8_t* __restrict__ t5_data,
    uint32_t* __restrict__ pos_plane,
    uint32_t* __restrict__ neg_plane,
    int M,
    int K,
    int t5_stride,
    int M_pad,
    int num_tk,
    int tile_m
) {
    __shared__ uint8_t smem_pos[256];
    __shared__ uint8_t smem_neg[256];
    if (threadIdx.x < 243) {
        uint32_t v = threadIdx.x, q;
        uint8_t p_mask = 0, n_mask = 0;
        #pragma unroll
        for (int i = 0; i < 5; ++i) {
            q = (v * 171u) >> 9;
            int r = static_cast<int>(v - 3u * q) - 1;
            if (r == 1) p_mask |= static_cast<uint8_t>(1u << i);
            else if (r == -1) n_mask |= static_cast<uint8_t>(1u << i);
            v = q;
        }
        smem_pos[threadIdx.x] = p_mask;
        smem_neg[threadIdx.x] = n_mask;
    }
    __syncthreads();

    const int k_words = num_tk * 2;
    const int kw = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (row >= M_pad || kw >= k_words) return;

    uint32_t pos_w = 0u;
    uint32_t neg_w = 0u;

    if (row < M) {
        const uint8_t* row_t5 = t5_data + static_cast<size_t>(row) * t5_stride;
        const int k_base = kw * 32;
        if (k_base < K) {
            int cur_byte_idx = -1;
            uint8_t p5 = 0, n5 = 0;
            #pragma unroll
            for (int bit = 0; bit < 32; ++bit) {
                const int k = k_base + bit;
                if (k >= K) break;
                const int b_idx = k / 5;
                const int sub = k - b_idx * 5;
                if (b_idx != cur_byte_idx) {
                    cur_byte_idx = b_idx;
                    const uint8_t code = row_t5[b_idx];
                    p5 = smem_pos[code];
                    n5 = smem_neg[code];
                }
                if ((p5 >> sub) & 1u) pos_w |= (1u << bit);
                if ((n5 >> sub) & 1u) neg_w |= (1u << bit);
            }
        }
    }

    const int tm = row / tile_m;
    const int rm = row % tile_m;
    const int tk = kw >> 1;
    const int rk = kw & 1;
    const size_t dst_idx = (static_cast<size_t>(tm * num_tk + tk) * tile_m + rm) * 2 + rk;
    pos_plane[dst_idx] = pos_w;
    neg_plane[dst_idx] = neg_w;
}

// ============================================================================
// Host Launchers
// ============================================================================

inline void check_cuda(const torch::Tensor& t, torch::ScalarType dt, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be CUDA");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    TORCH_CHECK(t.scalar_type() == dt, name, " dtype mismatch");
}

torch::Tensor launch_bp2(torch::Tensor x, torch::Tensor pos, torch::Tensor neg,
                         torch::Tensor sx, torch::Tensor sw, c10::optional<torch::Tensor> bias,
                         int64_t M, int64_t K_pad, bool ret_i32) {
    check_cuda(x, torch::kInt8, "x_int8"); check_cuda(pos, torch::kInt32, "pos_plane");
    check_cuda(neg, torch::kInt32, "neg_plane");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == K_pad, "x_int8 shape mismatch");
    TORCH_CHECK(pos.dim() == 4 && neg.sizes() == pos.sizes(), "plane shape mismatch");
    TORCH_CHECK(pos.size(2) % 2 == 0 && pos.size(3) == 2, "expected even tile_m and tile_k=64");
    const int B = static_cast<int>(x.size(0));
    bool has_b = bias.has_value() && !ret_i32;
    const float *sxp = nullptr, *swp = nullptr, *bp = nullptr;
    if (!ret_i32) {
        check_cuda(sx, torch::kFloat32, "scale_x"); check_cuda(sw, torch::kFloat32, "scale_w");
        TORCH_CHECK(sx.numel() == B && sw.numel() == M, "scale shape mismatch");
        sxp = sx.data_ptr<float>(); swp = sw.data_ptr<float>();
        if (has_b) { check_cuda(*bias, torch::kFloat32, "bias"); bp = bias->data_ptr<float>(); }
    }
    auto out = torch::empty({B, M}, x.options().dtype(ret_i32 ? torch::kInt32 : torch::kFloat32));
    if (B == 0 || M == 0) return out;

    auto st = at::cuda::getCurrentCUDAStream();
    const auto* pp = reinterpret_cast<const uint32_t*>(pos.data_ptr<int32_t>());
    const auto* np = reinterpret_cast<const uint32_t*>(neg.data_ptr<int32_t>());
    const int num_tk = static_cast<int>(pos.size(1));
    const int tile_m = static_cast<int>(pos.size(2));

    if (B == 1) {
        dim3 grid(static_cast<unsigned>((M + 15) / 16), 1u);
        if (ret_i32) bp2_gemv_b1_ptx_kernel<true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, false);
        else bp2_gemv_b1_ptx_kernel<false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, has_b);
    } else if (B <= 2) {
        dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>((B + 1) / 2));
        if (ret_i32) bp2_gemv_ptx_kernel<2, true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, false);
        else bp2_gemv_ptx_kernel<2, false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, has_b);
    } else if (B <= 4) {
        dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>((B + 3) / 4));
        if (ret_i32) bp2_gemv_ptx_kernel<4, true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, false);
        else bp2_gemv_ptx_kernel<4, false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, has_b);
    } else {
        dim3 grid(static_cast<unsigned>((M + 7) / 8), static_cast<unsigned>((B + 7) / 8));
        if (ret_i32) bp2_gemv_b8_ptx_kernel<true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, false);
        else bp2_gemv_b8_ptx_kernel<false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, tile_m, has_b);
    }
    return out;
}

torch::Tensor launch_ds_bp2(torch::Tensor x, torch::Tensor pos, torch::Tensor neg,
                            torch::Tensor block_mask, torch::Tensor sx, torch::Tensor sw,
                            c10::optional<torch::Tensor> bias, int64_t M, int64_t K_pad, bool ret_i32) {
    check_cuda(x, torch::kInt8, "x_int8");
    check_cuda(pos, torch::kInt32, "pos_plane");
    check_cuda(neg, torch::kInt32, "neg_plane");
    check_cuda(block_mask, torch::kInt32, "block_mask");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == K_pad, "x_int8 shape mismatch");
    TORCH_CHECK(pos.dim() == 4 && neg.sizes() == pos.sizes(), "plane shape mismatch");
    TORCH_CHECK(pos.size(2) % 2 == 0 && pos.size(3) == 2, "expected even tile_m and tile_k=64");
    const int B = static_cast<int>(x.size(0));
    const int num_tk = static_cast<int>(pos.size(1));
    const int tile_m = static_cast<int>(pos.size(2));
    TORCH_CHECK(block_mask.dim() == 2 && block_mask.size(0) == B, "block_mask batch mismatch");
    const int num_mask_words = static_cast<int>(block_mask.size(1));

    bool has_b = bias.has_value() && !ret_i32;
    const float *sxp = nullptr, *swp = nullptr, *bp = nullptr;
    if (!ret_i32) {
        check_cuda(sx, torch::kFloat32, "scale_x"); check_cuda(sw, torch::kFloat32, "scale_w");
        TORCH_CHECK(sx.numel() == B && sw.numel() == M, "scale shape mismatch");
        sxp = sx.data_ptr<float>(); swp = sw.data_ptr<float>();
        if (has_b) { check_cuda(*bias, torch::kFloat32, "bias"); bp = bias->data_ptr<float>(); }
    }
    auto out = torch::empty({B, M}, x.options().dtype(ret_i32 ? torch::kInt32 : torch::kFloat32));
    if (B == 0 || M == 0) return out;

    auto st = at::cuda::getCurrentCUDAStream();
    const auto* pp = reinterpret_cast<const uint32_t*>(pos.data_ptr<int32_t>());
    const auto* np = reinterpret_cast<const uint32_t*>(neg.data_ptr<int32_t>());
    const auto* mp = reinterpret_cast<const uint32_t*>(block_mask.data_ptr<int32_t>());

    if (B == 1) {
        dim3 grid(static_cast<unsigned>((M + 15) / 16), 1u);
        if (ret_i32) ds_bp2_gemv_b1_ptx_kernel<true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, mp, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, num_mask_words, tile_m, false);
        else ds_bp2_gemv_b1_ptx_kernel<false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, mp, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, num_mask_words, tile_m, has_b);
    } else if (B <= 2) {
        dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>((B + 1) / 2));
        if (ret_i32) ds_bp2_gemv_ptx_kernel<2, true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, mp, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, num_mask_words, tile_m, false);
        else ds_bp2_gemv_ptx_kernel<2, false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, mp, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, num_mask_words, tile_m, has_b);
    } else {
        dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>((B + 3) / 4));
        if (ret_i32) ds_bp2_gemv_ptx_kernel<4, true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, mp, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, num_mask_words, tile_m, false);
        else ds_bp2_gemv_ptx_kernel<4, false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, mp, sxp, swp, bp, out.data_ptr(), B, M, K_pad, num_tk, num_mask_words, tile_m, has_b);
    }
    return out;
}

torch::Tensor launch_build_block_mask(torch::Tensor x) {
    check_cuda(x, torch::kInt8, "x_int8");
    TORCH_CHECK(x.dim() == 2, "x_int8 must be 2D");
    const int B = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int num_blocks = (K + 63) / 64;
    const int num_words = (num_blocks + 31) / 32;
    auto out = torch::empty({B, num_words}, x.options().dtype(torch::kInt32));
    if (B == 0 || num_words == 0) return out;
    dim3 grid(static_cast<unsigned>((num_words + 7) / 8), static_cast<unsigned>(B));
    auto st = at::cuda::getCurrentCUDAStream();
    build_block_mask_ptx_kernel<<<grid, 256, 0, st>>>(
        x.data_ptr<int8_t>(),
        reinterpret_cast<uint32_t*>(out.data_ptr<int32_t>()),
        B, K, num_words
    );
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> launch_t5_to_bp2(
    torch::Tensor t5_data, int64_t M, int64_t K, int64_t tile_m
) {
    check_cuda(t5_data, torch::kUInt8, "t5_data");
    TORCH_CHECK(t5_data.dim() == 2 && t5_data.size(0) == M, "t5_data shape mismatch");
    TORCH_CHECK(tile_m >= 2 && tile_m % 2 == 0, "tile_m must be even >= 2");
    const int M_pad = static_cast<int>(((M + tile_m - 1) / tile_m) * tile_m);
    const int num_tm = M_pad / static_cast<int>(tile_m);
    const int K_pad = static_cast<int>(((K + 63) / 64) * 64);
    const int num_tk = K_pad / 64;
    const int k_words = num_tk * 2;

    auto pos = torch::empty({num_tm, num_tk, tile_m, 2}, t5_data.options().dtype(torch::kInt32));
    auto neg = torch::empty({num_tm, num_tk, tile_m, 2}, t5_data.options().dtype(torch::kInt32));
    if (M_pad == 0 || k_words == 0) return {pos, neg};

    dim3 grid(static_cast<unsigned>((k_words + 255) / 256), static_cast<unsigned>(M_pad));
    auto st = at::cuda::getCurrentCUDAStream();
    t5_to_bp2_swizzled_kernel<<<grid, 256, 0, st>>>(
        t5_data.data_ptr<uint8_t>(),
        reinterpret_cast<uint32_t*>(pos.data_ptr<int32_t>()),
        reinterpret_cast<uint32_t*>(neg.data_ptr<int32_t>()),
        static_cast<int>(M),
        static_cast<int>(K),
        static_cast<int>(t5_data.size(1)),
        M_pad,
        num_tk,
        static_cast<int>(tile_m)
    );
    return {pos, neg};
}

torch::Tensor launch_t5(torch::Tensor x, torch::Tensor data,
                        torch::Tensor sx, torch::Tensor sw, c10::optional<torch::Tensor> bias,
                        int64_t M, int64_t K_pad, bool ret_i32) {
    check_cuda(x, torch::kInt8, "x_int8"); check_cuda(data, torch::kUInt8, "data");
    TORCH_CHECK(x.dim() == 2 && x.size(1) == K_pad && K_pad % 80 == 0, "x_int8/K_pad mismatch");
    TORCH_CHECK(data.dim() == 2 && data.size(0) == M && data.size(1) == K_pad / 5 && data.size(1) % 16 == 0, "T5 data mismatch");
    const int B = static_cast<int>(x.size(0)), num_vec = static_cast<int>(data.size(1) / 16);
    bool has_b = bias.has_value() && !ret_i32;
    const float *sxp = nullptr, *swp = nullptr, *bp = nullptr;
    if (!ret_i32) {
        check_cuda(sx, torch::kFloat32, "scale_x"); check_cuda(sw, torch::kFloat32, "scale_w");
        TORCH_CHECK(sx.numel() == B && sw.numel() == M, "scale shape mismatch");
        sxp = sx.data_ptr<float>(); swp = sw.data_ptr<float>();
        if (has_b) { check_cuda(*bias, torch::kFloat32, "bias"); bp = bias->data_ptr<float>(); }
    }
    auto out = torch::empty({B, M}, x.options().dtype(ret_i32 ? torch::kInt32 : torch::kFloat32));
    if (B == 0 || M == 0) return out;
    dim3 grid(static_cast<unsigned>((M + 7) / 8), static_cast<unsigned>(B));
    auto st = at::cuda::getCurrentCUDAStream();
    if (ret_i32) t5_gemv_ptx_kernel<true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), data.data_ptr<uint8_t>(), sxp, swp, bp, out.data_ptr(), M, K_pad, num_vec, false);
    else t5_gemv_ptx_kernel<false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), data.data_ptr<uint8_t>(), sxp, swp, bp, out.data_ptr(), M, K_pad, num_vec, has_b);
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bp2_gemv_fp32", [](torch::Tensor x, torch::Tensor p, torch::Tensor n, torch::Tensor sx, torch::Tensor sw, c10::optional<torch::Tensor> b, int64_t M, int64_t K) { return launch_bp2(x, p, n, sx, sw, b, M, K, false); });
    m.def("bp2_gemv_int32", [](torch::Tensor x, torch::Tensor p, torch::Tensor n, int64_t M, int64_t K) { return launch_bp2(x, p, n, torch::Tensor(), torch::Tensor(), c10::nullopt, M, K, true); });
    m.def("ds_bp2_gemv_fp32", [](torch::Tensor x, torch::Tensor p, torch::Tensor n, torch::Tensor mask, torch::Tensor sx, torch::Tensor sw, c10::optional<torch::Tensor> b, int64_t M, int64_t K) { return launch_ds_bp2(x, p, n, mask, sx, sw, b, M, K, false); });
    m.def("ds_bp2_gemv_int32", [](torch::Tensor x, torch::Tensor p, torch::Tensor n, torch::Tensor mask, int64_t M, int64_t K) { return launch_ds_bp2(x, p, n, mask, torch::Tensor(), torch::Tensor(), c10::nullopt, M, K, true); });
    m.def("build_block_mask", [](torch::Tensor x) { return launch_build_block_mask(x); });
    m.def("t5_to_bp2_swizzled", [](torch::Tensor d, int64_t M, int64_t K, int64_t tile_m) { return launch_t5_to_bp2(d, M, K, tile_m); });
    m.def("t5_gemv_fp32", [](torch::Tensor x, torch::Tensor d, torch::Tensor sx, torch::Tensor sw, c10::optional<torch::Tensor> b, int64_t M, int64_t K) { return launch_t5(x, d, sx, sw, b, M, K, false); });
    m.def("t5_gemv_int32", [](torch::Tensor x, torch::Tensor d, int64_t M, int64_t K) { return launch_t5(x, d, torch::Tensor(), torch::Tensor(), c10::nullopt, M, K, true); });
}
