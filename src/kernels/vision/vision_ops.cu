// CUDA kernels for Qwen4ExpVisionModel (27-layer ViT + 48x48 bilinear pos_embed + axial 2D RoPE
// + varlen bidirectional FlashAttention + 2x2 spatial PatchMerger).

#include "kernels/vision/vision.h"

#include "core/device.h"
#include "kernels/common/warp.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace qwengine::kernels {
namespace {

using vision::VisionAttnTile;
using vision::VisionPatchMeta;

// Precomputed inv_freq[k] = 1.0f / powf(10000.0f, 2*k / 36.0f) for k = 0..17 (exact FP32 match to PyTorch).
__device__ __constant__ float kVisionInvFreq[18] = {
    1.0000000000f, 0.5994842052f, 0.3593813777f, 0.2154434472f, 0.1291549653f, 0.0774263591f,
    0.0464158878f, 0.0278255939f, 0.0166810043f, 0.0100000000f, 0.0059948424f, 0.0035938136f,
    0.0021544346f, 0.0012915496f, 0.0007742636f, 0.0004641589f, 0.0002782559f, 0.0001668101f,
};

// 1 CTA (256 threads) per patch: adds proj_bias + 4-tap bilinear pos_embed (align_corners=True)
// and computes rope_cos[p][0..35] & rope_sin[p][0..35].
__global__ __launch_bounds__(256) void vision_add_bias_pos_embed_and_rotary_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ proj_bias,
    const __nv_bfloat16* __restrict__ pos_embed, const VisionPatchMeta* __restrict__ meta,
    std::int32_t num_patches, float* __restrict__ rope_cos, float* __restrict__ rope_sin) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= num_patches) return;
    const int tid = static_cast<int>(threadIdx.x);

    const VisionPatchMeta m = meta[p];
    const float row         = static_cast<float>(m.row);
    const float col         = static_cast<float>(m.col);
    const int gh            = static_cast<int>(m.grid_h);
    const int gw            = static_cast<int>(m.grid_w);

    // Bilinear align_corners=True onto 48x48 pos_embed grid (exact match to vision_utils.py).
    constexpr int kSide = vision::kPosGridSide;
    const float h_denom = static_cast<float>(gh > 1 ? (gh - 1) : 1);
    const float w_denom = static_cast<float>(gw > 1 ? (gw - 1) : 1);
    const float src_h   = row * static_cast<float>(kSide - 1) / h_denom;
    const float src_w   = col * static_cast<float>(kSide - 1) / w_denom;
    const int h0        = max(0, min(kSide - 1, static_cast<int>(floorf(src_h))));
    const int h1        = max(0, min(kSide - 1, static_cast<int>(floorf(src_h)) + 1));
    const int w0        = max(0, min(kSide - 1, static_cast<int>(floorf(src_w))));
    const int w1        = max(0, min(kSide - 1, static_cast<int>(floorf(src_w)) + 1));
    const float dh      = src_h - floorf(src_h);
    const float dw      = src_w - floorf(src_w);
    const float wh0     = fmaxf(0.0f, 1.0f - dh);
    const float wh1     = fmaxf(0.0f, dh);
    const float ww0     = fmaxf(0.0f, 1.0f - dw);
    const float ww1     = fmaxf(0.0f, dw);

    const float wt00 = wh0 * ww0;
    const float wt01 = wh0 * ww1;
    const float wt10 = wh1 * ww0;
    const float wt11 = wh1 * ww1;

    const __nv_bfloat16* pe00 = pos_embed + static_cast<std::int64_t>(h0 * kSide + w0) * vision::kHidden;
    const __nv_bfloat16* pe01 = pos_embed + static_cast<std::int64_t>(h0 * kSide + w1) * vision::kHidden;
    const __nv_bfloat16* pe10 = pos_embed + static_cast<std::int64_t>(h1 * kSide + w0) * vision::kHidden;
    const __nv_bfloat16* pe11 = pos_embed + static_cast<std::int64_t>(h1 * kSide + w1) * vision::kHidden;
    __nv_bfloat16* dst        = hidden + static_cast<std::int64_t>(p) * vision::kHidden;

    for (int d = tid; d < vision::kHidden; d += 256) {
        // Match PyTorch: patch_embed(x) (bf16 with bias) + pos_embeds.to(bf16)
        const float base = __bfloat162float(
            __float2bfloat16_rn(__bfloat162float(dst[d]) + __bfloat162float(proj_bias[d])));
        const float pos_f = wt00 * __bfloat162float(pe00[d]) + wt01 * __bfloat162float(pe01[d]) +
                            wt10 * __bfloat162float(pe10[d]) + wt11 * __bfloat162float(pe11[d]);
        const float pos_bf16 = __bfloat162float(__float2bfloat16_rn(pos_f));
        dst[d]               = __float2bfloat16_rn(base + pos_bf16);
    }

    // 2D axial rotary cos/sin: [0..17] = h * inv_freq, [18..35] = w * inv_freq.
    if (tid < vision::kSpatialDim) {
        const float coord = (tid < 18) ? row : col;
        const float inv_f = kVisionInvFreq[tid < 18 ? tid : (tid - 18)];
        float s, c;
        sincosf(coord * inv_f, &s, &c);
        rope_cos[static_cast<std::int64_t>(p) * vision::kSpatialDim + tid] = c;
        rope_sin[static_cast<std::int64_t>(p) * vision::kSpatialDim + tid] = s;
    }
}

// Exact FP32 LayerNorm (1 CTA of 256 threads = 8 warps per row).
__global__ __launch_bounds__(256) void vision_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias, std::int32_t rows, std::int32_t dim,
    __nv_bfloat16* __restrict__ out) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= rows) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* src = x + static_cast<std::int64_t>(r) * dim;
    __nv_bfloat16* dst       = out + static_cast<std::int64_t>(r) * dim;

    float sum = 0.0f;
    for (int d = tid; d < dim; d += 256) { sum += __bfloat162float(src[d]); }
    sum = warp_sum(sum);
    __shared__ float s_partial[8];
    if (lane == 0) s_partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_partial[lane] : 0.0f;
        v       = warp_sum(v);
        if (lane == 0) s_partial[0] = v / static_cast<float>(dim);
    }
    __syncthreads();
    const float mean = s_partial[0];

    float var = 0.0f;
    for (int d = tid; d < dim; d += 256) {
        const float diff = __bfloat162float(src[d]) - mean;
        var += diff * diff;
    }
    var = warp_sum(var);
    if (lane == 0) s_partial[warp] = var;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_partial[lane] : 0.0f;
        v       = warp_sum(v);
        if (lane == 0) s_partial[0] = rsqrtf(v / static_cast<float>(dim) + vision::kLayerNormEps);
    }
    __syncthreads();
    const float inv = s_partial[0];

    for (int d = tid; d < dim; d += 256) {
        const float v = (__bfloat162float(src[d]) - mean) * inv;
        const float y = v * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        dst[d]        = __float2bfloat16_rn(y);
    }
}

// In-place QKV bias + 2D axial vision RoPE.
// 1 CTA per patch (576 threads? Use 256 threads looping over 16 heads * 36 pairs = 576 units).
__global__ __launch_bounds__(256) void vision_qkv_bias_rope_kernel(
    __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ qkv_bias,
    const float* __restrict__ rope_cos, const float* __restrict__ rope_sin,
    std::int32_t num_patches) {
    const int p = static_cast<int>(blockIdx.x);
    if (p >= num_patches) return;
    const int tid = static_cast<int>(threadIdx.x);

    __nv_bfloat16* row   = qkv + static_cast<std::int64_t>(p) * (3 * vision::kHidden);
    const float* cos_row = rope_cos + static_cast<std::int64_t>(p) * vision::kSpatialDim;
    const float* sin_row = rope_sin + static_cast<std::int64_t>(p) * vision::kSpatialDim;

    // 16 heads * 36 rotary pairs = 576 pairs per (Q, K); also bias-add V's 576 pairs.
    constexpr int kPairs = vision::kNumHeads * vision::kSpatialDim;  // 576
    for (int idx = tid; idx < kPairs; idx += 256) {
        const int h    = idx / vision::kSpatialDim;
        const int d    = idx % vision::kSpatialDim;
        const int col0 = h * vision::kHeadDim + d;
        const int col1 = col0 + vision::kSpatialDim;
        const float c  = cos_row[d];
        const float s  = sin_row[d];

        // Q (offset 0)
        {
            const float x0 = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(row[col0]) + __bfloat162float(qkv_bias[col0])));
            const float x1 = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(row[col1]) + __bfloat162float(qkv_bias[col1])));
            row[col0] = __float2bfloat16_rn(x0 * c - x1 * s);
            row[col1] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
        // K (offset kHidden)
        {
            const int kc0  = vision::kHidden + col0;
            const int kc1  = vision::kHidden + col1;
            const float x0 = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(row[kc0]) + __bfloat162float(qkv_bias[kc0])));
            const float x1 = __bfloat162float(
                __float2bfloat16_rn(__bfloat162float(row[kc1]) + __bfloat162float(qkv_bias[kc1])));
            row[kc0] = __float2bfloat16_rn(x0 * c - x1 * s);
            row[kc1] = __float2bfloat16_rn(x1 * c + x0 * s);
        }
        // V (offset 2 * kHidden): bias only
        {
            const int vc0 = 2 * vision::kHidden + col0;
            const int vc1 = 2 * vision::kHidden + col1;
            row[vc0] = __float2bfloat16_rn(__bfloat162float(row[vc0]) + __bfloat162float(qkv_bias[vc0]));
            row[vc1] = __float2bfloat16_rn(__bfloat162float(row[vc1]) + __bfloat162float(qkv_bias[vc1]));
        }
    }
}

// Bidirectional online-softmax FlashAttention over ragged temporal slices.
// Grid: (num_tiles, 16 heads), Block: 128 threads (4 warps, 1 warp per query in the tile).
// Each warp loads its 72-dim Q into 3 registers per lane (d = lane, lane+32, lane+64 for lane<8)
// and streams tiles of BK=32 K/V vectors through shared memory (9.2 KB total smem).
constexpr int kAttnWarps = kVisionAttnTileQ;  // 4
constexpr int kAttnBK    = 32;
constexpr int kAttnStride = 72;

__global__ __launch_bounds__(kAttnWarps * 32) void vision_attention_varlen_kernel(
    const __nv_bfloat16* __restrict__ qkv, const VisionAttnTile* __restrict__ tiles,
    std::int32_t num_tiles, __nv_bfloat16* __restrict__ out) {
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int head     = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_tiles) return;

    const VisionAttnTile tile = tiles[tile_idx];
    const int tid             = static_cast<int>(threadIdx.x);
    const int warp            = tid >> 5;
    const int lane            = tid & 31;

    const int q_pos     = tile.q_start + warp;
    const bool q_active = q_pos < tile.seg_end;

    constexpr std::int64_t kQkvRow = 3 * vision::kHidden;  // 3456
    const int head_off             = head * vision::kHeadDim;
    const float scale              = 0.11785113019775793f;  // 1.0f / sqrt(72.0f)

    // Load Q into registers (3 dims per lane: lane, lane+32, lane+64).
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_active) {
        const __nv_bfloat16* q_ptr =
            qkv + static_cast<std::int64_t>(q_pos) * kQkvRow + head_off;
        q0 = __bfloat162float(q_ptr[lane]) * scale;
        q1 = __bfloat162float(q_ptr[lane + 32]) * scale;
        if (lane < 8) q2 = __bfloat162float(q_ptr[lane + 64]) * scale;
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ __nv_bfloat16 s_k[kAttnBK * kAttnStride];
    __shared__ __nv_bfloat16 s_v[kAttnBK * kAttnStride];

    for (int k_base = tile.seg_start; k_base < tile.seg_end; k_base += kAttnBK) {
        const int bk = min(kAttnBK, tile.seg_end - k_base);
        // Cooperative load of K and V tiles into shared memory (bk * 72 elements).
        const int total_elems = bk * kAttnStride;
        for (int e = tid; e < total_elems; e += kAttnWarps * 32) {
            const int j        = e / kAttnStride;
            const int d        = e - j * kAttnStride;
            const std::int64_t row_off = static_cast<std::int64_t>(k_base + j) * kQkvRow;
            s_k[e] = qkv[row_off + vision::kHidden + head_off + d];
            s_v[e] = qkv[row_off + 2 * vision::kHidden + head_off + d];
        }
        __syncthreads();

        if (q_active) {
            // Compute scores for all bk keys in this tile; store in lane's scalar my_score (lane < bk).
            float my_score = -1e30f;
            for (int j = 0; j < bk; ++j) {
                const __nv_bfloat16* kr = s_k + j * kAttnStride;
                float dot = q0 * __bfloat162float(kr[lane]) + q1 * __bfloat162float(kr[lane + 32]);
                if (lane < 8) dot += q2 * __bfloat162float(kr[lane + 64]);
                dot = warp_sum(dot);
                if (lane == j) my_score = dot;
            }
            const float tile_max = warp_max(my_score);
            const float m_new    = fmaxf(m_i, tile_max);
            const float alpha    = (m_i > -1e20f) ? expf(m_i - m_new) : 0.0f;
            acc0 *= alpha;
            acc1 *= alpha;
            acc2 *= alpha;
            l_i *= alpha;
            m_i = m_new;

            const float my_p = (lane < bk) ? expf(my_score - m_new) : 0.0f;
            l_i += warp_sum(my_p);

            for (int j = 0; j < bk; ++j) {
                const float p = __shfl_sync(kFullWarpMask, my_p, j);
                const __nv_bfloat16* vr = s_v + j * kAttnStride;
                acc0 += p * __bfloat162float(vr[lane]);
                acc1 += p * __bfloat162float(vr[lane + 32]);
                if (lane < 8) acc2 += p * __bfloat162float(vr[lane + 64]);
            }
        }
        __syncthreads();
    }

    if (q_active) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16* dst =
            out + static_cast<std::int64_t>(q_pos) * vision::kHidden + head_off;
        dst[lane]      = __float2bfloat16_rn(acc0 * inv_l);
        dst[lane + 32] = __float2bfloat16_rn(acc1 * inv_l);
        if (lane < 8) dst[lane + 64] = __float2bfloat16_rn(acc2 * inv_l);
    }
}

__global__ __launch_bounds__(256) void vision_bias_residual_add_kernel(
    __nv_bfloat16* __restrict__ hidden, const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ bias, std::int64_t total, std::int32_t dim) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) return;
    const int col = static_cast<int>(idx % dim);
    // Match PyTorch: Linear(x) with bias rounds to bf16, then hidden + out rounds to bf16.
    const float proj = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(delta[idx]) + __bfloat162float(bias[col])));
    hidden[idx] = __float2bfloat16_rn(__bfloat162float(hidden[idx]) + proj);
}

__global__ __launch_bounds__(256) void vision_bias_gelu_tanh_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, std::int64_t total,
    std::int32_t dim) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) return;
    const int col = static_cast<int>(idx % dim);
    const float v = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col])));
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner            = kSqrt2OverPi * (v + 0.044715f * v * v * v);
    const float y                = 0.5f * v * (1.0f + tanhf(inner));
    x[idx]                       = __float2bfloat16_rn(y);
}

__global__ __launch_bounds__(256) void vision_bias_gelu_exact_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, std::int64_t total,
    std::int32_t dim) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) return;
    const int col = static_cast<int>(idx % dim);
    const float v = __bfloat162float(
        __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col])));
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    const float y             = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
    x[idx]                    = __float2bfloat16_rn(y);
}

__global__ __launch_bounds__(256) void vision_bias_add_kernel(
    __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias, std::int64_t total,
    std::int32_t dim) {
    const std::int64_t idx =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
    if (idx >= total) return;
    const int col = static_cast<int>(idx % dim);
    x[idx]        = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
}

}  // namespace

void vision_add_bias_pos_embed_and_rotary(
    __nv_bfloat16* hidden, const __nv_bfloat16* proj_bias, const __nv_bfloat16* pos_embed,
    const VisionPatchMeta* patch_meta, std::int32_t num_patches, float* rope_cos, float* rope_sin,
    cudaStream_t stream) {
    if (num_patches <= 0) return;
    vision_add_bias_pos_embed_and_rotary_kernel<<<dim3(static_cast<unsigned>(num_patches)),
                                                  dim3(256), 0, stream>>>(
        hidden, proj_bias, pos_embed, patch_meta, num_patches, rope_cos, rope_sin);
    CUDA_CHECK(cudaGetLastError());
}

void vision_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                           const __nv_bfloat16* bias, std::int32_t rows, std::int32_t dim,
                           __nv_bfloat16* out, cudaStream_t stream) {
    if (rows <= 0) return;
    vision_layernorm_bf16_kernel<<<dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream>>>(
        x, weight, bias, rows, dim, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_qkv_bias_rope(__nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                          const float* rope_cos, const float* rope_sin, std::int32_t num_patches,
                          cudaStream_t stream) {
    if (num_patches <= 0) return;
    vision_qkv_bias_rope_kernel<<<dim3(static_cast<unsigned>(num_patches)), dim3(256), 0, stream>>>(
        qkv, qkv_bias, rope_cos, rope_sin, num_patches);
    CUDA_CHECK(cudaGetLastError());
}

void vision_attention_varlen(const __nv_bfloat16* qkv, const VisionAttnTile* tiles,
                             std::int32_t num_tiles, __nv_bfloat16* out, cudaStream_t stream) {
    if (num_tiles <= 0) return;
    const dim3 grid(static_cast<unsigned>(num_tiles),
                    static_cast<unsigned>(vision::kNumHeads));
    vision_attention_varlen_kernel<<<grid, dim3(kAttnWarps * 32), 0, stream>>>(
        qkv, tiles, num_tiles, out);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_residual_add(__nv_bfloat16* hidden, const __nv_bfloat16* delta,
                              const __nv_bfloat16* bias, std::int32_t rows, std::int32_t dim,
                              cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(rows) * dim;
    if (total <= 0) return;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    vision_bias_residual_add_kernel<<<blocks, 256, 0, stream>>>(hidden, delta, bias, total, dim);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_gelu_tanh(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t rows,
                           std::int32_t dim, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(rows) * dim;
    if (total <= 0) return;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    vision_bias_gelu_tanh_kernel<<<blocks, 256, 0, stream>>>(x, bias, total, dim);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_gelu_exact(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t rows,
                            std::int32_t dim, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(rows) * dim;
    if (total <= 0) return;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    vision_bias_gelu_exact_kernel<<<blocks, 256, 0, stream>>>(x, bias, total, dim);
    CUDA_CHECK(cudaGetLastError());
}

void vision_bias_add(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t rows,
                     std::int32_t dim, cudaStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(rows) * dim;
    if (total <= 0) return;
    const unsigned blocks = static_cast<unsigned>((total + 255) / 256);
    vision_bias_add_kernel<<<blocks, 256, 0, stream>>>(x, bias, total, dim);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::kernels
