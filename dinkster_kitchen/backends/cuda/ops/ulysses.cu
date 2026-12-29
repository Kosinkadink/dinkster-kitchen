// BF16 peer scatter from dinkster-kernels/cuda/kernels.cu.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
struct MgpuPeerPtrs8 {
    void* p[8];
};

// Ulysses Forward AllToAll P2P Scatter:
// Reads local `[B, S_local, H_total, D]` (with optional input `src_s_stride` e.g. `3 * H_total * D` directly from fused QKV)
// and writes each head partition `p in 0..P` directly into peer `p`'s receive buffer `[B, S_total, H_local, D]`
// at `s_dst = rank * S_local + s_local`! Zero intermediate transpose buffers!
__global__ void ulysses_scatter_seq_to_heads_p2p_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    MgpuPeerPtrs8 peer_recv_bufs,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim
) {
    const int h_total = world_size * h_local;
    const int s_total = world_size * s_local;
    const int hd_local = h_local * head_dim;
    const int64_t total = (int64_t)b_count * s_local * h_total * head_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = (int)(idx % head_dim);
    int64_t t1 = idx / head_dim;
    int h = (int)(t1 % h_total);
    int64_t t2 = t1 / h_total;
    int sl = (int)(t2 % s_local);
    int b = (int)(t2 / s_local);

    int dst_peer = h / h_local;
    int hl = h % h_local;
    int s_global = rank * s_local + sl;

    const int64_t src_off = (int64_t)b * src_b_stride + (int64_t)sl * src_s_stride + (int64_t)h * head_dim + d;
    const int64_t dst_off = (((int64_t)b * s_total + s_global) * hd_local) + (int64_t)hl * head_dim + d;
    __nv_bfloat16* peer_dst = reinterpret_cast<__nv_bfloat16*>(peer_recv_bufs.p[dst_peer]);
    peer_dst[dst_off] = src_bf16[src_off];
}

// Ulysses Reverse AllToAll P2P Scatter:
// Reads local attention output `[B, S_total, H_local, D]` and scatters each sequence slice `p in 0..P`
// directly into peer `p`'s output buffer `[B, S_local, H_total, D]` at `h_dst = rank * H_local + h_local`.
__global__ void ulysses_scatter_heads_to_seq_p2p_bf16_kernel(
    const __nv_bfloat16* __restrict__ local_attn_bf16,
    MgpuPeerPtrs8 peer_out_bufs,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim
) {
    const int s_total = world_size * s_local;
    const int hd_local = h_local * head_dim;
    const int64_t total = (int64_t)b_count * s_total * hd_local;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = (int)(idx % head_dim);
    int64_t t1 = idx / head_dim;
    int hl = (int)(t1 % h_local);
    int64_t t2 = t1 / h_local;
    int sg = (int)(t2 % s_total);
    int b = (int)(t2 / s_total);

    int dst_peer = sg / s_local;
    int sl = sg % s_local;
    int h_global = rank * h_local + hl;

    const int64_t dst_off = (int64_t)b * dst_b_stride + (int64_t)sl * dst_s_stride + (int64_t)h_global * head_dim + d;
    __nv_bfloat16* peer_dst = reinterpret_cast<__nv_bfloat16*>(peer_out_bufs.p[dst_peer]);
    peer_dst[dst_off] = local_attn_bf16[idx];
}

} // namespace

cudaError_t launch_ulysses(const void* src, void* const* outputs, int rank, int world,
                           int b, int s, int h, int d, int64_t bs, int64_t ss,
                           bool reverse, cudaStream_t stream) {
    MgpuPeerPtrs8 peers{};
    for (int i = 0; i < world; ++i) peers.p[i] = outputs[i];
    const auto* input = static_cast<const __nv_bfloat16*>(src);
    unsigned blocks = (int64_t(b) * s * world * h * d + 255) / 256;
    if (reverse) {
        ulysses_scatter_heads_to_seq_p2p_bf16_kernel<<<blocks, 256, 0, stream>>>(
            input, peers, int64_t(s) * world * h * d, int64_t(world) * h * d,
            rank, world, b, s, h, d);
    } else {
        ulysses_scatter_seq_to_heads_p2p_bf16_kernel<<<blocks, 256, 0, stream>>>(
            input, bs, ss, peers, rank, world, b, s, h, d);
    }
    return cudaGetLastError();
}
