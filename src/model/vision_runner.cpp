#include "model/vision_runner.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace qwengine::model {
namespace {

namespace k = qwengine::kernels;
namespace v = qwengine::kernels::vision;

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

struct VisionScratchLayout {
    std::size_t weight_slot[2];
    std::size_t weight_region_bytes;
    std::size_t hidden;
    std::size_t normed;
    std::size_t qkv_or_mlp;  // doubles as patches_in during stem, qkv/mlp_h during blocks, merger_h during merger
    std::size_t attn_out;    // doubles as merger_out during merger
    std::size_t rope_cos;
    std::size_t rope_sin;
    std::size_t meta;
    std::size_t tiles;
    std::size_t total;
};

VisionScratchLayout compute_scratch_layout(const VisionWeights& weights, std::int32_t max_patches,
                                           std::int32_t max_tiles) {
    VisionScratchLayout l{};
    const std::size_t block_b  = align_up(weights.block_offsets().total_bytes);
    const std::size_t stem_b   = align_up(weights.stem_offsets().total_bytes);
    const std::size_t merger_b = align_up(weights.merger_offsets().total_bytes);
    // Weight region holds either 2 ping-pong ViT blocks (~61 MiB), stem (~9 MiB), or merger (~61.3 MiB).
    const std::size_t w_region = std::max({2 * block_b, stem_b, merger_b});
    std::size_t cur            = 0;
    l.weight_slot[0]           = cur;
    l.weight_slot[1]           = cur + block_b;
    l.weight_region_bytes      = w_region;
    cur                        = align_up(cur + w_region);

    const std::size_t N   = std::size_t(max_patches);
    const std::size_t M   = N / v::kMergeUnit;  // merged vision tokens
    auto take             = [&](std::size_t bytes) {
        const std::size_t off = cur;
        cur                   = align_up(cur + bytes);
        return off;
    };

    l.hidden   = take(N * v::kHidden * sizeof(__nv_bfloat16));
    l.normed   = take(N * v::kHidden * sizeof(__nv_bfloat16));
    const std::size_t wide_bytes =
        std::max({N * v::kPatchDim * sizeof(__nv_bfloat16),
                  N * v::kIntermediate * sizeof(__nv_bfloat16),
                  M * v::kMergerDim * sizeof(__nv_bfloat16)});
    l.qkv_or_mlp = take(wide_bytes);
    l.attn_out   = take(std::max(N * v::kHidden * sizeof(__nv_bfloat16),
                                 M * v::kOutHidden * sizeof(__nv_bfloat16)));
    l.rope_cos   = take(N * v::kSpatialDim * sizeof(float));
    l.rope_sin   = take(N * v::kSpatialDim * sizeof(float));
    l.meta       = take(N * sizeof(v::VisionPatchMeta));
    l.tiles      = take(std::size_t(std::max<std::int32_t>(1, max_tiles)) *
                        sizeof(v::VisionAttnTile));
    l.total      = cur;
    return l;
}

// Compute maximum patches per batch that fit in `stage_bytes`.
std::int32_t max_patches_for_stage(const VisionWeights& weights, std::size_t stage_bytes) {
    // Upper cap 8192 patches (2048 vision tokens = 1448x1448 image or 8 video slices) amortizes
    // the 851 MiB H2D weight stream while keeping peak scratch ~188 MiB.
    for (std::int32_t cap = 8192; cap >= 256; cap /= 2) {
        const auto layout = compute_scratch_layout(weights, cap, cap / k::kVisionAttnTileQ + 64);
        if (layout.total <= stage_bytes) return cap;
    }
    const auto min_layout = compute_scratch_layout(weights, 256, 128);
    throw std::runtime_error("VisionRunner: workspace stage scratch too small (" +
                             std::to_string(stage_bytes >> 20) + " MiB < " +
                             std::to_string((min_layout.total >> 20) + 1) + " MiB)");
}

// Build exact 2x2 merge-block order patch metadata for one temporal slice (h, w).
void append_slice_meta_and_tiles(std::int32_t seg_start, std::int32_t h, std::int32_t w,
                                 std::vector<v::VisionPatchMeta>& metas,
                                 std::vector<v::VisionAttnTile>& tiles) {
    constexpr std::int32_t kMerge = v::kSpatialMerge;  // 2
    const std::int32_t blocks_h   = h / kMerge;
    const std::int32_t blocks_w   = w / kMerge;
    for (std::int32_t bh = 0; bh < blocks_h; ++bh) {
        for (std::int32_t bw = 0; bw < blocks_w; ++bw) {
            for (std::int32_t ih = 0; ih < kMerge; ++ih) {
                for (std::int32_t iw = 0; iw < kMerge; ++iw) {
                    metas.push_back(v::VisionPatchMeta{
                        static_cast<std::int16_t>(bh * kMerge + ih),
                        static_cast<std::int16_t>(bw * kMerge + iw),
                        static_cast<std::int16_t>(h),
                        static_cast<std::int16_t>(w),
                    });
                }
            }
        }
    }
    const std::int32_t seg_end = seg_start + h * w;
    for (std::int32_t q = seg_start; q < seg_end; q += k::kVisionAttnTileQ) {
        tiles.push_back(v::VisionAttnTile{seg_start, seg_end, q});
    }
}

}  // namespace

VisionRunner::VisionRunner(const VisionWeights& weights, k::CublasLtContext& cublas,
                           cudaStream_t compute_stream, cudaStream_t dma_stream)
    : weights_(weights),
      cublas_(cublas),
      compute_stream_(compute_stream),
      dma_stream_(dma_stream ? dma_stream : compute_stream) {
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&h2d_ready_[i], cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&slot_free_[i], cudaEventDisableTiming));
    }
}

VisionRunner::~VisionRunner() {
    for (int i = 0; i < 2; ++i) {
        if (h2d_ready_[i]) cudaEventDestroy(h2d_ready_[i]);
        if (slot_free_[i]) cudaEventDestroy(slot_free_[i]);
    }
}

void VisionRunner::run_batch(const std::uint16_t* batch_patches, std::int32_t N,
                             const std::vector<v::VisionPatchMeta>& metas,
                             const std::vector<v::VisionAttnTile>& tiles, void* stage_scratch,
                             std::size_t stage_bytes, void* linear_ws, std::size_t linear_ws_bytes,
                             std::uint16_t* host_out) {
    const auto l = compute_scratch_layout(weights_, N, static_cast<std::int32_t>(tiles.size()));
    if (l.total > stage_bytes) {
        throw std::runtime_error("VisionRunner: batch exceeds workspace stage scratch");
    }

    auto* base = static_cast<std::uint8_t*>(stage_scratch);
    auto ptr   = [&](std::size_t off) { return base + off; };

    auto* d_hidden   = reinterpret_cast<__nv_bfloat16*>(ptr(l.hidden));
    auto* d_normed   = reinterpret_cast<__nv_bfloat16*>(ptr(l.normed));
    auto* d_wide     = reinterpret_cast<__nv_bfloat16*>(ptr(l.qkv_or_mlp));
    auto* d_attn_out = reinterpret_cast<__nv_bfloat16*>(ptr(l.attn_out));
    auto* d_cos      = reinterpret_cast<float*>(ptr(l.rope_cos));
    auto* d_sin      = reinterpret_cast<float*>(ptr(l.rope_sin));
    auto* d_meta     = reinterpret_cast<v::VisionPatchMeta*>(ptr(l.meta));
    auto* d_tiles    = reinterpret_cast<v::VisionAttnTile*>(ptr(l.tiles));

    const auto& stem_off   = weights_.stem_offsets();
    const auto& block_off  = weights_.block_offsets();
    const auto& merger_off = weights_.merger_offsets();

    // 1. Upload patch pixels, metadata, tiles, and stem weights.
    auto* d_stem = ptr(l.weight_slot[0]);
    CUDA_CHECK(cudaMemcpyAsync(d_wide, batch_patches,
                               std::size_t(N) * v::kPatchDim * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_meta, metas.data(), metas.size() * sizeof(v::VisionPatchMeta),
                               cudaMemcpyHostToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_tiles, tiles.data(), tiles.size() * sizeof(v::VisionAttnTile),
                               cudaMemcpyHostToDevice, compute_stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_stem, weights_.stem_host(), stem_off.total_bytes,
                               cudaMemcpyHostToDevice, compute_stream_));

    // 2. PatchEmbed Conv3d (GEMM [N, 1536] x [1152, 1536]^T) + bias + bilinear pos_embed + axial RoPE.
    const auto* d_proj_w = reinterpret_cast<const __nv_bfloat16*>(d_stem + stem_off.proj_weight);
    const auto* d_proj_b = reinterpret_cast<const __nv_bfloat16*>(d_stem + stem_off.proj_bias);
    const auto* d_pos_w  = reinterpret_cast<const __nv_bfloat16*>(d_stem + stem_off.pos_embed);
    k::linear_bf16_general(d_wide, N, d_proj_w, v::kHidden, v::kPatchDim, d_hidden, &cublas_,
                           linear_ws, linear_ws_bytes, compute_stream_);
    k::vision_add_bias_pos_embed_and_rotary(d_hidden, d_proj_b, d_pos_w, d_meta, N, d_cos, d_sin,
                                            compute_stream_);

    // Ensure stem is finished before reusing slot 0 for block 0.
    CUDA_CHECK(cudaEventRecord(slot_free_[0], compute_stream_));
    CUDA_CHECK(cudaEventRecord(slot_free_[1], compute_stream_));

    // 3. Double-buffered streaming across all 27 ViT blocks.
    const bool overlap_dma = (dma_stream_ != compute_stream_);
    auto enqueue_block_h2d = [&](int b) {
        const int slot = b & 1;
        if (overlap_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(dma_stream_, slot_free_[slot], 0));
        }
        CUDA_CHECK(cudaMemcpyAsync(ptr(l.weight_slot[slot]), weights_.block_host(b),
                                   block_off.total_bytes, cudaMemcpyHostToDevice, dma_stream_));
        if (overlap_dma) {
            CUDA_CHECK(cudaEventRecord(h2d_ready_[slot], dma_stream_));
        }
    };

    enqueue_block_h2d(0);
    for (int b = 0; b < v::kDepth; ++b) {
        const int slot = b & 1;
        if (overlap_dma) {
            CUDA_CHECK(cudaStreamWaitEvent(compute_stream_, h2d_ready_[slot], 0));
        }
        if (b + 1 < v::kDepth) {
            enqueue_block_h2d(b + 1);
        }

        const auto* blk = ptr(l.weight_slot[slot]);
        const auto* n1_w   = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.norm1_weight);
        const auto* n1_b   = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.norm1_bias);
        const auto* qkv_w  = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.qkv_weight);
        const auto* qkv_b  = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.qkv_bias);
        const auto* proj_w = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.proj_weight);
        const auto* proj_b = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.proj_bias);
        const auto* n2_w   = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.norm2_weight);
        const auto* n2_b   = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.norm2_bias);
        const auto* fc1_w  = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.fc1_weight);
        const auto* fc1_b  = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.fc1_bias);
        const auto* fc2_w  = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.fc2_weight);
        const auto* fc2_b  = reinterpret_cast<const __nv_bfloat16*>(blk + block_off.fc2_bias);

        // Attention branch
        k::vision_layernorm_bf16(d_hidden, n1_w, n1_b, N, v::kHidden, d_normed, compute_stream_);
        k::linear_bf16_general(d_normed, N, qkv_w, 3 * v::kHidden, v::kHidden, d_wide, &cublas_,
                               linear_ws, linear_ws_bytes, compute_stream_);
        k::vision_qkv_bias_rope(d_wide, qkv_b, d_cos, d_sin, N, compute_stream_);
        k::vision_attention_varlen(d_wide, d_tiles, static_cast<std::int32_t>(tiles.size()),
                                   d_attn_out, compute_stream_);
        k::linear_bf16_general(d_attn_out, N, proj_w, v::kHidden, v::kHidden, d_normed, &cublas_,
                               linear_ws, linear_ws_bytes, compute_stream_);
        k::vision_bias_residual_add(d_hidden, d_normed, proj_b, N, v::kHidden, compute_stream_);

        // MLP branch
        k::vision_layernorm_bf16(d_hidden, n2_w, n2_b, N, v::kHidden, d_normed, compute_stream_);
        k::linear_bf16_general(d_normed, N, fc1_w, v::kIntermediate, v::kHidden, d_wide, &cublas_,
                               linear_ws, linear_ws_bytes, compute_stream_);
        k::vision_bias_gelu_tanh(d_wide, fc1_b, N, v::kIntermediate, compute_stream_);
        k::linear_bf16_general(d_wide, N, fc2_w, v::kHidden, v::kIntermediate, d_normed, &cublas_,
                               linear_ws, linear_ws_bytes, compute_stream_);
        k::vision_bias_residual_add(d_hidden, d_normed, fc2_b, N, v::kHidden, compute_stream_);

        if (overlap_dma) {
            CUDA_CHECK(cudaEventRecord(slot_free_[slot], compute_stream_));
        }
    }

    // 4. Upload PatchMerger (~61.3 MiB) into the unified weight region (after last block finishes).
    auto* d_merger = ptr(l.weight_slot[0]);
    CUDA_CHECK(cudaMemcpyAsync(d_merger, weights_.merger_host(), merger_off.total_bytes,
                               cudaMemcpyHostToDevice, compute_stream_));
    const auto* mn_w  = reinterpret_cast<const __nv_bfloat16*>(d_merger + merger_off.norm_weight);
    const auto* mn_b  = reinterpret_cast<const __nv_bfloat16*>(d_merger + merger_off.norm_bias);
    const auto* m1_w  = reinterpret_cast<const __nv_bfloat16*>(d_merger + merger_off.fc1_weight);
    const auto* m1_b  = reinterpret_cast<const __nv_bfloat16*>(d_merger + merger_off.fc1_bias);
    const auto* m2_w  = reinterpret_cast<const __nv_bfloat16*>(d_merger + merger_off.fc2_weight);
    const auto* m2_b  = reinterpret_cast<const __nv_bfloat16*>(d_merger + merger_off.fc2_bias);

    // use_postshuffle_norm=False: LayerNorm(1152) on [N, 1152], then view as [N/4, 4608].
    const std::int32_t M = N / v::kMergeUnit;
    k::vision_layernorm_bf16(d_hidden, mn_w, mn_b, N, v::kHidden, d_normed, compute_stream_);
    k::linear_bf16_general(d_normed, M, m1_w, v::kMergerDim, v::kMergerDim, d_wide, &cublas_,
                           linear_ws, linear_ws_bytes, compute_stream_);
    k::vision_bias_gelu_exact(d_wide, m1_b, M, v::kMergerDim, compute_stream_);
    k::linear_bf16_general(d_wide, M, m2_w, v::kOutHidden, v::kMergerDim, d_attn_out, &cublas_,
                           linear_ws, linear_ws_bytes, compute_stream_);
    k::vision_bias_add(d_attn_out, m2_b, M, v::kOutHidden, compute_stream_);

    // 5. Download merged embeddings [M, 2048] BF16 to host.
    CUDA_CHECK(cudaMemcpyAsync(host_out, d_attn_out,
                               std::size_t(M) * v::kOutHidden * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToHost, compute_stream_));
    CUDA_CHECK(cudaStreamSynchronize(compute_stream_));
}

std::vector<std::uint16_t> VisionRunner::encode(const std::uint16_t* patches_bf16,
                                                std::span<const VisionGridThw> grids,
                                                void* stage_scratch, std::size_t stage_bytes,
                                                void* linear_ws, std::size_t linear_ws_bytes) {
    if (!weights_.loaded()) {
        throw std::logic_error("VisionRunner::encode: vision weights are not loaded");
    }
    if (grids.empty()) return {};

    // Expand each (t, h, w) grid into t independent temporal slices of (h, w) patches.
    struct Slice {
        std::int32_t h;
        std::int32_t w;
        std::size_t patch_offset;
        std::size_t merged_offset;
    };
    std::vector<Slice> slices;
    std::size_t total_patches = 0;
    std::size_t total_merged  = 0;
    for (const auto& g : grids) {
        if (g.t <= 0 || g.h <= 0 || g.w <= 0 || (g.h % v::kSpatialMerge) != 0 ||
            (g.w % v::kSpatialMerge) != 0) {
            throw std::invalid_argument("VisionRunner: invalid grid_thw (" + std::to_string(g.t) +
                                        "," + std::to_string(g.h) + "," + std::to_string(g.w) +
                                        ")");
        }
        const std::size_t slice_p = std::size_t(g.h) * std::size_t(g.w);
        const std::size_t slice_m = slice_p / v::kMergeUnit;
        for (std::int32_t ti = 0; ti < g.t; ++ti) {
            slices.push_back({g.h, g.w, total_patches, total_merged});
            total_patches += slice_p;
            total_merged += slice_m;
        }
    }

    const std::int32_t max_batch = max_patches_for_stage(weights_, stage_bytes);
    std::vector<std::uint16_t> out(total_merged * v::kOutHidden);

    std::size_t si = 0;
    while (si < slices.size()) {
        std::size_t batch_start_p = slices[si].patch_offset;
        std::size_t batch_start_m = slices[si].merged_offset;
        std::int32_t batch_n      = 0;
        std::vector<v::VisionPatchMeta> metas;
        std::vector<v::VisionAttnTile> tiles;

        while (si < slices.size()) {
            const std::int32_t sp = slices[si].h * slices[si].w;
            if (batch_n > 0 && batch_n + sp > max_batch) break;
            if (sp > max_batch) {
                throw std::runtime_error("VisionRunner: single frame has " + std::to_string(sp) +
                                         " patches exceeding scratch capacity " +
                                         std::to_string(max_batch));
            }
            append_slice_meta_and_tiles(batch_n, slices[si].h, slices[si].w, metas, tiles);
            batch_n += sp;
            ++si;
        }

        run_batch(patches_bf16 + batch_start_p * v::kPatchDim, batch_n, metas, tiles,
                  stage_scratch, stage_bytes, linear_ws, linear_ws_bytes,
                  out.data() + batch_start_m * v::kOutHidden);
    }

    return out;
}

}  // namespace qwengine::model
