// High-performance packed 1.58-bit ternary GEMV/small-batch GEMM CUDA/PTX kernel.
// BP2_200: swizzled split-bitplane (inline PTX lop3.b32 + __dp4a + uint4 LDG.128).
// T5_160: base-3 bytecode, 5 trits/byte (bank-conflict-free shared LUT + __dp4a).
// Compiles cleanly with nvcc on CUDA 12.x for sm_80, sm_89, and sm_90.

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

__device__ __forceinline__ int32_t dp4a_bp2_word(uint32_t pos, uint32_t neg, const int32_t* x4) {
    int32_t acc = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        acc = __dp4a(unpack_bp2_4x((pos >> (4 * i)) & 0xFu, (neg >> (4 * i)) & 0xFu), x4[i], acc);
    return acc;
}

__device__ __forceinline__ int32_t warp_reduce_sum(int32_t val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
    return val;
}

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
__global__ __launch_bounds__(256) void bp2_gemv_ptx_kernel(
    const int8_t* __restrict__ x_int8, const uint32_t* __restrict__ pos_plane,
    const uint32_t* __restrict__ neg_plane, const float* __restrict__ scale_x,
    const float* __restrict__ scale_w, const float* __restrict__ bias,
    void* __restrict__ out, int M, int K_pad, int num_tk, int tile_m, bool has_bias
) {
    const int warp_id = threadIdx.x >> 5, lane_id = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp_id) * 2, row1 = row0 + 1, b = blockIdx.y;
    if (row0 >= M) return;  // Warp-uniform exit.

    const int tm = row0 / tile_m, rm = row0 % tile_m;
    const uint4* pos_v4 = reinterpret_cast<const uint4*>(pos_plane);
    const uint4* neg_v4 = reinterpret_cast<const uint4*>(neg_plane);
    const int4* x_v4 = reinterpret_cast<const int4*>(x_int8 + static_cast<size_t>(b) * K_pad);
    int32_t acc0 = 0, acc1 = 0;

    for (int tk = lane_id; tk < num_tk; tk += 32) {
        const size_t idx = (static_cast<size_t>(tm * num_tk + tk) * tile_m + rm) >> 1;
        const uint4 p4 = pos_v4[idx], n4 = neg_v4[idx];
        const int4 xv0 = x_v4[tk * 4 + 0], xv1 = x_v4[tk * 4 + 1];
        const int4 xv2 = x_v4[tk * 4 + 2], xv3 = x_v4[tk * 4 + 3];
        const int32_t x_lo[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
        const int32_t x_hi[8] = {xv2.x, xv2.y, xv2.z, xv2.w, xv3.x, xv3.y, xv3.z, xv3.w};
        acc0 += dp4a_bp2_word(p4.x, n4.x, x_lo) + dp4a_bp2_word(p4.y, n4.y, x_hi);
        acc1 += dp4a_bp2_word(p4.z, n4.z, x_lo) + dp4a_bp2_word(p4.w, n4.w, x_hi);
    }
    acc0 = warp_reduce_sum(acc0);
    acc1 = warp_reduce_sum(acc1);

    if (lane_id == 0) {
        const size_t ob = static_cast<size_t>(b) * M;
        if constexpr (RETURN_INT32) {
            auto* o = reinterpret_cast<int32_t*>(out);
            o[ob + row0] = acc0;
            if (row1 < M) o[ob + row1] = acc1;
        } else {
            auto* o = reinterpret_cast<float*>(out);
            const float sx = scale_x[b];
            o[ob + row0] = static_cast<float>(acc0) * sx * scale_w[row0] + (has_bias ? bias[row0] : 0.0f);
            if (row1 < M)
                o[ob + row1] = static_cast<float>(acc1) * sx * scale_w[row1] + (has_bias ? bias[row1] : 0.0f);
        }
    }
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
    dim3 grid(static_cast<unsigned>((M + 15) / 16), static_cast<unsigned>(B));
    auto st = at::cuda::getCurrentCUDAStream();
    const auto* pp = reinterpret_cast<const uint32_t*>(pos.data_ptr<int32_t>());
    const auto* np = reinterpret_cast<const uint32_t*>(neg.data_ptr<int32_t>());
    if (ret_i32) bp2_gemv_ptx_kernel<true><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), M, K_pad, pos.size(1), pos.size(2), false);
    else bp2_gemv_ptx_kernel<false><<<grid, 256, 0, st>>>(x.data_ptr<int8_t>(), pp, np, sxp, swp, bp, out.data_ptr(), M, K_pad, pos.size(1), pos.size(2), has_b);
    return out;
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
    m.def("t5_gemv_fp32", [](torch::Tensor x, torch::Tensor d, torch::Tensor sx, torch::Tensor sw, c10::optional<torch::Tensor> b, int64_t M, int64_t K) { return launch_t5(x, d, sx, sw, b, M, K, false); });
    m.def("t5_gemv_int32", [](torch::Tensor x, torch::Tensor d, int64_t M, int64_t K) { return launch_t5(x, d, torch::Tensor(), torch::Tensor(), c10::nullopt, M, K, true); });
}
