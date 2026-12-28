// SPDX-License-Identifier: BSD-3-Clause

#include <cuda_runtime.h>

#include "utils.cuh"

#ifndef M_LOG2E
#define M_LOG2E 1.4426950408889634074
#endif

#include "flash_decode.cuh"

namespace flash {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define COMFY_FLASH_BODY(...) __VA_ARGS__
#define COMFY_FLASH_PARAM __grid_constant__
#else
#define COMFY_FLASH_BODY(...)
#define COMFY_FLASH_PARAM
#endif

// Single-query decode and bottom-right causal multi-query decode (a speculative verify
// step, seqlen_q <= kBlockM) share the split-KV kernel.
using Traits64 = Flash_fwd_kernel_traits<64, 64, 256, 4, cutlass::bfloat16_t>;
using Traits128 = Flash_fwd_kernel_traits<128, 64, 128, 4, cutlass::bfloat16_t>;
using Traits256 = Flash_fwd_kernel_traits<256, 64, 64, 4, cutlass::bfloat16_t>;

template<typename Traits, bool Is_causal, bool Ring, bool Split>
__global__ void flash_decode_kernel(COMFY_FLASH_PARAM const DecodeParams params) {
    COMFY_FLASH_BODY((compute_decode<Traits, Is_causal, Ring, Split>(params));)
}

template<typename Traits, int LogMaxSplits>
__global__ void flash_decode_combine_kernel(COMFY_FLASH_PARAM const DecodeParams params) {
    // 128 threads each copy four values: a 64-wide head needs eight rows per tile.
    constexpr int kCombineRows = Traits::kHeadDim == 64 ? 8 : 4;
    COMFY_FLASH_BODY((combine_attn_seqk_parallel<Traits, kCombineRows, LogMaxSplits>(params));)
}

template<typename Traits, bool Is_causal, bool Ring = false>
void launch_flash_decode_typed(DecodeParams& params, cudaStream_t stream) {
    constexpr size_t smem_size = Traits::kSmemSize;
    const int m_blocks = (params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM;
    dim3 grid(m_blocks, params.num_splits > 1 ? params.num_splits : params.b, params.num_splits > 1 ? params.b * params.h : params.h);

    if (params.num_splits > 1) {
        auto kernel = &flash_decode_kernel<Traits, Is_causal, Ring, true>;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        kernel<<<grid, Traits::kNThreads, smem_size, stream>>>(params);

        constexpr int kCombineRows = Traits::kHeadDim == 64 ? 8 : 4;
        const dim3 combine_grid((params.b * params.h * params.seqlen_q + kCombineRows - 1) / kCombineRows);
        if (params.num_splits <= 2) {
            flash_decode_combine_kernel<Traits, 1><<<combine_grid, Traits::kNThreads, 0, stream>>>(params);
        } else if (params.num_splits <= 4) {
            flash_decode_combine_kernel<Traits, 2><<<combine_grid, Traits::kNThreads, 0, stream>>>(params);
        } else if (params.num_splits <= 8) {
            flash_decode_combine_kernel<Traits, 3><<<combine_grid, Traits::kNThreads, 0, stream>>>(params);
        } else if (params.num_splits <= 16) {
            flash_decode_combine_kernel<Traits, 4><<<combine_grid, Traits::kNThreads, 0, stream>>>(params);
        } else {
            flash_decode_combine_kernel<Traits, 5><<<combine_grid, Traits::kNThreads, 0, stream>>>(params);
        }
    } else {
        auto kernel = &flash_decode_kernel<Traits, Is_causal, Ring, false>;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        kernel<<<grid, Traits::kNThreads, smem_size, stream>>>(params);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace flash

static flash::DecodeParams decode_params(
    const void* q, const void* k, const void* v, const int* kv_lengths,
    void* output, float* softmax_lse, float* softmax_lse_accum, float* output_accum,
    int batch, int query_length, int heads, int kv_heads, int kv_capacity, int head_dim, int num_splits,
    int64_t q_batch_stride, int64_t q_row_stride, int64_t q_head_stride,
    int64_t k_batch_stride, int64_t k_row_stride, int64_t k_head_stride,
    int64_t o_batch_stride, int64_t o_row_stride, int64_t o_head_stride) {
    flash::DecodeParams params{};
    params.q_ptr = q;
    params.k_ptr = k;
    params.v_ptr = v;
    params.o_ptr = output;
    params.softmax_lse_ptr = softmax_lse;
    params.softmax_lseaccum_ptr = softmax_lse_accum;
    params.oaccum_ptr = output_accum;
    params.q_batch_stride = q_batch_stride;
    params.q_row_stride = q_row_stride;
    params.q_head_stride = q_head_stride;
    params.o_batch_stride = o_batch_stride;
    params.o_row_stride = o_row_stride;
    params.o_head_stride = o_head_stride;
    params.k_batch_stride = k_batch_stride;
    params.k_row_stride = k_row_stride;
    params.k_head_stride = k_head_stride;
    params.v_batch_stride = k_batch_stride;
    params.v_row_stride = k_row_stride;
    params.v_head_stride = k_head_stride;
    params.kv_lengths = kv_lengths;
    params.b = batch;
    params.h = heads;
    params.h_h_k_ratio = heads / kv_heads;
    params.seqlen_q = query_length;
    params.seqlen_k = kv_capacity;
    params.d_rounded = head_dim;
    params.scale_softmax = head_dim == 64 ? 0.125f : (head_dim == 128 ? 0.08838834764831845f : 0.0625f);
    params.scale_softmax_log2 = head_dim == 64 ? 0.18033688011112042f : (head_dim == 128 ? 0.12751743082871335f : 0.09016844005556021f);
    params.num_splits = num_splits;
    return params;
}

// One noncausal Ring partition. Keep the same key tile width as FA2: changing
// it changes the order in which the online softmax rounds probabilities.
template<int M, int N>
static void partial_tile(const flash::DecodeParams& p, cudaStream_t stream) {
    using Traits = Flash_fwd_kernel_traits<128, M, N, 4, cutlass::bfloat16_t>;
    auto kernel = &flash::flash_decode_kernel<Traits, false, false, false>;
    if constexpr (Traits::kSmemSize >= 48 * 1024) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemSize));
    }
    dim3 grid((p.seqlen_q + M - 1) / M, p.b, p.h);
    kernel<<<grid, Traits::kNThreads, Traits::kSmemSize, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void launch_ring_partial(
    const void* q, const void* k, const void* v, void* out, float* lse,
    int batch, int heads, int rows, int keys, float scale,
    int64_t qb, int64_t qh, int64_t qs, int64_t kb, int64_t kh, int64_t ks,
    int64_t vb, int64_t vh, int64_t vs, cudaStream_t stream) {
    auto p = decode_params(q, k, v, nullptr, out, lse, nullptr, nullptr,
                           batch, rows, heads, heads, keys, 128, 1,
                           qb, qs, qh, kb, ks, kh, int64_t(rows) * heads * 128, heads * 128, 128);
    p.v_batch_stride = vb;
    p.v_head_stride = vh;
    p.v_row_stride = vs;
    p.scale_softmax = scale;
    p.scale_softmax_log2 = scale * float(M_LOG2E);
    int device, major, minor, sms;
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    if (major < 8) throw std::runtime_error("BF16 Ring requires SM80 or newer");
    if ((major == 8 && minor > 0) || major == 12) {
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        if (batch * heads * ((rows + 127) / 128) < 2 * sms) partial_tile<64, 64>(p, stream);
        else partial_tile<128, 32>(p, stream);
    } else {
        partial_tile<128, 64>(p, stream);
    }
}

// Each warp owns one packed head. Broadcast the previous row mass before
// lane zero overwrites it. Empty partitions carry -inf and contribute nothing.
__global__ void ring_update_kernel(
    float* acc, float* acc_lse, const __nv_bfloat16* part, const float* lse, __nv_bfloat16* out,
    int count, int rows, int heads, bool first,
    int64_t pb, int64_t ps, int64_t ob, int64_t os) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= count) return;
    const int lane = threadIdx.x % 32;
    const int h = i % heads, s = (i / heads) % rows, b = i / heads / rows;
    const int j = (b * heads + h) * rows + s;
    const float next = lse[j];
    const float prev = __shfl_sync(0xffffffff, lane == 0 && !first ? acc_lse[j] : -INFINITY, 0);
    const bool add = isfinite(next), keep = isfinite(prev);
    const float peak = fmaxf(keep ? prev : -INFINITY, add ? next : -INFINITY);
    const float a = keep ? __expf(prev - peak) : 0.f;
    const float b_weight = add ? __expf(next - peak) : 0.f;
    const float sum = a + b_weight;
    const float inv = sum > 0.f ? 1.f / sum : 0.f;
    if (lane == 0) acc_lse[j] = sum > 0.f ? peak + __logf(sum) : -INFINITY;
    #pragma unroll
    for (int d = lane; d < 128; d += 32) {
        const int col = h * 128 + d;
        const float old_value = keep ? acc[i * 128 + d] : 0.f;
        const float value = add ? __bfloat162float(part[b * pb + s * ps + col]) : 0.f;
        const float merged = (old_value * a + value * b_weight) * inv;
        acc[i * 128 + d] = merged;
        if (out) out[b * ob + s * os + col] = __float2bfloat16_rn(merged);
    }
}

extern "C" void launch_ring_update(
    float* acc, float* acc_lse, const void* part, const float* lse, void* out,
    int batch, int rows, int heads, bool first,
    int64_t pb, int64_t ps, int64_t ob, int64_t os, cudaStream_t stream) {
    const int count = batch * rows * heads;
    ring_update_kernel<<<(count + 3) / 4, 128, 0, stream>>>(
        acc, acc_lse, static_cast<const __nv_bfloat16*>(part), lse, static_cast<__nv_bfloat16*>(out),
        count, rows, heads, first, pb, ps, ob, os);
    CUDA_CHECK(cudaGetLastError());
}

extern "C" void launch_flash_decode(
    const void* q, const void* k, const void* v, const int* kv_lengths,
    void* output, float* softmax_lse, float* softmax_lse_accum, float* output_accum,
    int batch, int query_length, int heads, int head_dim, int kv_capacity, int num_splits,
    int64_t q_batch_stride, int64_t q_row_stride, int64_t q_head_stride,
    int64_t k_batch_stride, int64_t k_row_stride, int64_t k_head_stride,
    cudaStream_t stream) {
    auto params = decode_params(q, k, v, kv_lengths, output, softmax_lse, softmax_lse_accum, output_accum,
                                batch, query_length, heads, heads, kv_capacity, head_dim, num_splits,
                                q_batch_stride, q_row_stride, q_head_stride,
                                k_batch_stride, k_row_stride, k_head_stride,
                                q_batch_stride, q_row_stride, q_head_stride);
    if (head_dim == 64) {
        // The unpadded LSE path guards the final partial merge tile. LSE is internal
        // scratch for this entry point; its head-first layout is not returned.
        params.unpadded_lse = true;
        flash::launch_flash_decode_typed<flash::Traits64, false>(params, stream);
    } else if (head_dim == 128) {
        flash::launch_flash_decode_typed<flash::Traits128, false>(params, stream);
    } else {
        flash::launch_flash_decode_typed<flash::Traits256, false>(params, stream);
    }
}

// GQA decode over a [batch, kv_heads, capacity, head_dim] cache. causal: query row j of each head
// attends slots < kv_lengths[b] - query_length + j + 1 (the verify staircase); otherwise
// every row attends slots < kv_lengths[b].
extern "C" void launch_flash_decode_gqa(
    const void* q, const void* k, const void* v, const int* kv_lengths,
    void* output, float* softmax_lse, float* softmax_lse_accum, float* output_accum,
    int batch, int query_length, int heads, int kv_heads, int kv_capacity, int head_dim, int num_splits, bool causal, int window,
    int64_t q_batch_stride, int64_t q_row_stride, int64_t q_head_stride,
    int64_t k_batch_stride, int64_t k_row_stride, int64_t k_head_stride,
    int64_t o_batch_stride, int64_t o_row_stride, int64_t o_head_stride,
    cudaStream_t stream) {
    auto params = decode_params(q, k, v, kv_lengths, output, softmax_lse, softmax_lse_accum, output_accum,
                                batch, query_length, heads, kv_heads, kv_capacity, head_dim, num_splits,
                                q_batch_stride, q_row_stride, q_head_stride,
                                k_batch_stride, k_row_stride, k_head_stride,
                                o_batch_stride, o_row_stride, o_head_stride);
    params.window = window;
    if (window > 0) {
        if (head_dim == 128) {
            if (causal) flash::launch_flash_decode_typed<flash::Traits128, true, true>(params, stream);
            else flash::launch_flash_decode_typed<flash::Traits128, false, true>(params, stream);
        } else {
            if (causal) flash::launch_flash_decode_typed<flash::Traits256, true, true>(params, stream);
            else flash::launch_flash_decode_typed<flash::Traits256, false, true>(params, stream);
        }
    } else if (causal) {
        if (head_dim == 128) {
            flash::launch_flash_decode_typed<flash::Traits128, true>(params, stream);
        } else {
            flash::launch_flash_decode_typed<flash::Traits256, true>(params, stream);
        }
    } else {
        if (head_dim == 128) {
            flash::launch_flash_decode_typed<flash::Traits128, false>(params, stream);
        } else {
            flash::launch_flash_decode_typed<flash::Traits256, false>(params, stream);
        }
    }
}

// Tree-verify rows: the GQA decode pass above attended only the committed prefix
// (kv_lengths = the committed length, causal = false) and returned its log-sum-exp; a row's
// own token and its ancestors inside this step are the slots that prefix skips. Fold them in
// exactly as further softmax columns:
//   s_t = scale * q . k_t;  m = max(lse, max_t s_t)
//   o = (out * e^(lse - m) + sum_t v_t * e^(s_t - m)) / (e^(lse - m) + sum_t e^(s_t - m))
// mask[j] holds the rows to fold into row j (bit t = row t, always including j itself).
// One warp per (batch, row, head), eight dims per lane, fp32 math, bf16 out.
namespace tree_merge {

constexpr int kMergeHeadDim = 256;
constexpr int kMergeWarps = 8;
constexpr int kMaxRows = 16;

__global__ void __launch_bounds__(kMergeWarps * 32) flash_decode_tree_merge_kernel(
    const __nv_bfloat16* __restrict__ out, const float* __restrict__ lse,
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const int* __restrict__ mask, __nv_bfloat16* __restrict__ merged,
    int total, int rows, int heads, int groups, float scale,
    int64_t q_bs, int64_t q_hs, int64_t q_rs,
    int64_t k_bs, int64_t k_hs, int64_t k_rs,
    int64_t v_bs, int64_t v_hs, int64_t v_rs,
    int64_t o_bs, int64_t o_rs,
    int64_t m_bs, int64_t m_rs) {
    const int lane = threadIdx.x & 31;
    const int idx = blockIdx.x * kMergeWarps + (threadIdx.x >> 5);
    if (idx >= total) return;
    const int h = idx % heads;
    const int j = (idx / heads) % rows;
    const int b = idx / (heads * rows);
    const int kh = h / groups;
    const int d0 = lane * 8;
    const int bits = mask[j];

    const uint4 qv = *reinterpret_cast<const uint4*>(q + b * q_bs + h * q_hs + j * q_rs + d0);
    const auto* q2 = reinterpret_cast<const __nv_bfloat162*>(&qv);

    float s[kMaxRows];
    const float l = lse[(b * heads + h) * rows + j];
    float m = l;
#pragma unroll
    for (int t = 0; t < kMaxRows; ++t) {
        s[t] = -INFINITY;
        if (t < rows && (bits & (1 << t))) {
            const uint4 kv4 = *reinterpret_cast<const uint4*>(k + b * k_bs + kh * k_hs + t * k_rs + d0);
            const auto* k2 = reinterpret_cast<const __nv_bfloat162*>(&kv4);
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 qf = __bfloat1622float2(q2[i]), kf = __bfloat1622float2(k2[i]);
                dot += qf.x * kf.x + qf.y * kf.y;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            s[t] = dot * scale;
            m = fmaxf(m, s[t]);
        }
    }

    const float w_flash = expf(l - m);
    float denom = w_flash;
    float acc[8];
    const uint4 ov = *reinterpret_cast<const uint4*>(out + b * o_bs + j * o_rs + h * kMergeHeadDim + d0);
    const auto* o2 = reinterpret_cast<const __nv_bfloat162*>(&ov);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 of = __bfloat1622float2(o2[i]);
        acc[2 * i] = of.x * w_flash;
        acc[2 * i + 1] = of.y * w_flash;
    }
#pragma unroll
    for (int t = 0; t < kMaxRows; ++t) {
        if (t < rows && (bits & (1 << t))) {
            const float w = expf(s[t] - m);
            denom += w;
            const uint4 vv = *reinterpret_cast<const uint4*>(v + b * v_bs + kh * v_hs + t * v_rs + d0);
            const auto* v2 = reinterpret_cast<const __nv_bfloat162*>(&vv);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 vf = __bfloat1622float2(v2[i]);
                acc[2 * i] = fmaf(vf.x, w, acc[2 * i]);
                acc[2 * i + 1] = fmaf(vf.y, w, acc[2 * i + 1]);
            }
        }
    }
    const float inv = 1.f / denom;
    uint4 res;
    auto* r2 = reinterpret_cast<__nv_bfloat162*>(&res);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        r2[i] = __floats2bfloat162_rn(acc[2 * i] * inv, acc[2 * i + 1] * inv);
    *reinterpret_cast<uint4*>(merged + b * m_bs + j * m_rs + h * kMergeHeadDim + d0) = res;
}

} // namespace tree_merge

extern "C" void launch_flash_decode_tree_merge(
    const void* out, const float* lse, const void* q, const void* k, const void* v, const int* mask, void* merged,
    int batch, int rows, int heads, int kv_heads,
    int64_t q_batch_stride, int64_t q_head_stride, int64_t q_row_stride,
    int64_t k_batch_stride, int64_t k_head_stride, int64_t k_row_stride,
    int64_t v_batch_stride, int64_t v_head_stride, int64_t v_row_stride,
    int64_t o_batch_stride, int64_t o_row_stride,
    int64_t m_batch_stride, int64_t m_row_stride,
    cudaStream_t stream) {
    using namespace tree_merge;
    const int warps = batch * rows * heads;
    flash_decode_tree_merge_kernel<<<(warps + kMergeWarps - 1) / kMergeWarps, kMergeWarps * 32, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(out), lse,
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k), static_cast<const __nv_bfloat16*>(v),
        mask, static_cast<__nv_bfloat16*>(merged),
        warps, rows, heads, heads / kv_heads, 1.0f / sqrtf(float(kMergeHeadDim)),
        q_batch_stride, q_head_stride, q_row_stride,
        k_batch_stride, k_head_stride, k_row_stride,
        v_batch_stride, v_head_stride, v_row_stride,
        o_batch_stride, o_row_stride, m_batch_stride, m_row_stride);
}
