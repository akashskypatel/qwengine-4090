#pragma once

// Zero-permanent-VRAM streaming executor for Qwen4ExpVisionModel.
// Runs before LLM layer 0 during multimodal prefill, borrowing Workspace's mutually-exclusive
// stage scratch region (400+ MiB at T=4096) and streaming the 27 ViT blocks from pinned host RAM
// with double-buffered async H2D DMA overlapped with cuBLASLt BF16 GEMM + FlashAttention.

#include "kernels/linear/linear.h"
#include "kernels/vision/vision.h"
#include "model/vision_weights.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qwengine::model {

struct VisionGridThw {
    std::int32_t t = 0;  // temporal slices (1 for image, num_frames/2 for video)
    std::int32_t h = 0;  // height in 16px patches (even, divisible by merge_size=2)
    std::int32_t w = 0;  // width in 16px patches (even, divisible by merge_size=2)
};

class VisionRunner {
public:
    VisionRunner(const VisionWeights& weights, kernels::CublasLtContext& cublas,
                 cudaStream_t compute_stream, cudaStream_t dma_stream);
    ~VisionRunner();

    VisionRunner(const VisionRunner&)            = delete;
    VisionRunner& operator=(const VisionRunner&) = delete;

    // Encodes `patches_bf16` (host [sum(t*h*w), 1536] BF16 raw uint16 bits) for `grids`,
    // reusing `stage_scratch` (device memory, >= 80 MiB, 256-byte aligned) and `linear_ws`
    // (cuBLASLt scratch). Returns host BF16 embeddings of shape [sum(t*h*w/4), 2048].
    [[nodiscard]] std::vector<std::uint16_t> encode(const std::uint16_t* patches_bf16,
                                                    std::span<const VisionGridThw> grids,
                                                    void* stage_scratch,
                                                    std::size_t stage_bytes, void* linear_ws,
                                                    std::size_t linear_ws_bytes);

private:
    void run_batch(const std::uint16_t* batch_patches, std::int32_t batch_patches_count,
                   const std::vector<kernels::vision::VisionPatchMeta>& metas,
                   const std::vector<kernels::vision::VisionAttnTile>& tiles,
                   void* stage_scratch, std::size_t stage_bytes, void* linear_ws,
                   std::size_t linear_ws_bytes, std::uint16_t* host_out);

    const VisionWeights& weights_;
    kernels::CublasLtContext& cublas_;
    cudaStream_t compute_stream_ = nullptr;
    cudaStream_t dma_stream_     = nullptr;
    cudaEvent_t h2d_ready_[2]{};
    cudaEvent_t slot_free_[2]{};
};

}  // namespace qwengine::model
