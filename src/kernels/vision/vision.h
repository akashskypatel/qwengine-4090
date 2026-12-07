#pragma once

// CUDA kernels for the Qwen4-35B-A3B native 3D Vision/Video Encoder (Qwen4ExpVisionModel):
//   - depth=27 ViT blocks, hidden_size=1152, intermediate_size=4304 (gelu_pytorch_tanh)
//   - 16 heads x head_dim=72, 2D axial Vision RoPE (theta=10000, spatial_dim=36)
//   - 48x48 learned pos_embed with bilinear align_corners=True interpolation in 2x2 merge-block order
//   - 2x2 spatial PatchMerger (LayerNorm(1152) -> reshape 4608 -> Linear 4608 -> exact GELU -> Linear 2048)

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace qwengine::kernels {

namespace vision {

inline constexpr std::int32_t kDepth           = 27;
inline constexpr std::int32_t kHidden          = 1152;
inline constexpr std::int32_t kIntermediate    = 4304;
inline constexpr std::int32_t kNumHeads        = 16;
inline constexpr std::int32_t kHeadDim         = 72;
inline constexpr std::int32_t kSpatialDim      = 36;  // kHeadDim / 2
inline constexpr std::int32_t kInChannels      = 3;
inline constexpr std::int32_t kPatchSize       = 16;
inline constexpr std::int32_t kTemporalPatch   = 2;
inline constexpr std::int32_t kSpatialMerge    = 2;
inline constexpr std::int32_t kMergeUnit       = kSpatialMerge * kSpatialMerge;  // 4
inline constexpr std::int32_t kPatchDim        = kInChannels * kTemporalPatch * kPatchSize * kPatchSize;  // 1536
inline constexpr std::int32_t kMergerDim       = kHidden * kMergeUnit;           // 4608
inline constexpr std::int32_t kOutHidden       = 2048;
inline constexpr std::int32_t kPosGridSide     = 48;
inline constexpr std::int32_t kPosEmbeddings   = kPosGridSide * kPosGridSide;    // 2304
inline constexpr float kLayerNormEps           = 1e-6f;
inline constexpr float kRopeTheta              = 10000.0f;

// Per-patch spatial metadata (one entry per patch in the batch, computed on host for ragged grids).
struct VisionPatchMeta {
    std::int16_t row;     // patch y in [0, grid_h)
    std::int16_t col;     // patch x in [0, grid_w)
    std::int16_t grid_h;  // segment height in patches
    std::int16_t grid_w;  // segment width in patches
};

// One FlashAttention query tile over a single temporal slice [seg_start, seg_end).
struct VisionAttnTile {
    std::int32_t seg_start;
    std::int32_t seg_end;
    std::int32_t q_start;
};

}  // namespace vision

// In-place: hidden[p][d] = bf16(float(hidden[p][d]) + float(proj_bias[d]) + bilinear_pos_embed(p, d))
// Also writes per-patch FP32 cos[p][36] and sin[p][36] for 2D axial vision RoPE.
void vision_add_bias_pos_embed_and_rotary(
    __nv_bfloat16* hidden, const __nv_bfloat16* proj_bias, const __nv_bfloat16* pos_embed,
    const vision::VisionPatchMeta* patch_meta, std::int32_t num_patches, float* rope_cos,
    float* rope_sin, cudaStream_t stream);

// Exact FP32 LayerNorm(D, eps=1e-6) with BF16 weight & bias: out[n][d] = bf16((x - mean) * inv * w + b)
void vision_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                           const __nv_bfloat16* bias, std::int32_t rows, std::int32_t dim,
                           __nv_bfloat16* out, cudaStream_t stream);

// In-place on qkv[N][3 * 1152] (layout [N][3][16][72]):
// Adds qkv_bias[3456] and applies 2D axial Vision RoPE (FP32) to Q (part 0) and K (part 1).
void vision_qkv_bias_rope(__nv_bfloat16* qkv, const __nv_bfloat16* qkv_bias,
                          const float* rope_cos, const float* rope_sin, std::int32_t num_patches,
                          cudaStream_t stream);

// Unmasked bidirectional online-softmax FlashAttention over ragged temporal slices.
// qkv: BF16 [N][3][16][72], out: BF16 [N][16][72].
// `tiles` lists all Q-tiles across all segments (each tile covers up to kVisionAttnTileQ queries).
inline constexpr std::int32_t kVisionAttnTileQ = 4;
void vision_attention_varlen(const __nv_bfloat16* qkv, const vision::VisionAttnTile* tiles,
                             std::int32_t num_tiles, __nv_bfloat16* out, cudaStream_t stream);

// In-place residual add with bias: hidden[i] = bf16(float(hidden[i]) + float(delta[i]) + float(bias[i % dim]))
void vision_bias_residual_add(__nv_bfloat16* hidden, const __nv_bfloat16* delta,
                              const __nv_bfloat16* bias, std::int32_t rows, std::int32_t dim,
                              cudaStream_t stream);

// In-place bias + gelu_pytorch_tanh (used by Qwen4ExpVisionMLP fc1).
void vision_bias_gelu_tanh(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t rows,
                           std::int32_t dim, cudaStream_t stream);

// In-place bias + exact erf GELU (used by Qwen4ExpVisionPatchMerger fc1).
void vision_bias_gelu_exact(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t rows,
                            std::int32_t dim, cudaStream_t stream);

// In-place bias add: x[i] = bf16(float(x[i]) + float(bias[i % dim])) (used by merger fc2).
void vision_bias_add(__nv_bfloat16* x, const __nv_bfloat16* bias, std::int32_t rows,
                     std::int32_t dim, cudaStream_t stream);

}  // namespace qwengine::kernels
