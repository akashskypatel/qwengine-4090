#pragma once

// Pinned host-RAM loader for the Qwen4-35B-A3B native 3D Vision/Video Encoder (`model.visual.*`).
//
// All 333 BF16 tensors (~851.8 MiB) live in pinned host RAM (zero permanent VRAM!), packed into
// contiguous 256-byte-aligned slabs:
//   - stem   (~8.8 MiB) : patch_embed.proj.{weight,bias} + pos_embed.weight
//   - blocks[0..26] (~30.5 MiB each): norm1, attn.qkv, attn.proj, norm2, mlp.fc1, mlp.fc2
//   - merger (~61.3 MiB): norm, linear_fc1, linear_fc2
// During multimodal prefill, VisionRunner streams each slab into the Workspace stage scratch VRAM
// via double-buffered async PCIe H2D DMA overlapped with cuBLASLt BF16 Tensor Core compute.

#include "core/host_memory.h"
#include "core/safetensors.h"
#include "kernels/vision/vision.h"

#include <cuda_bf16.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace qwengine::model {

// Relative byte offsets within the stem slab.
struct VisionStemOffsets {
    std::size_t proj_weight = 0;  // [1152][1536] BF16
    std::size_t proj_bias   = 0;  // [1152] BF16
    std::size_t pos_embed   = 0;  // [2304][1152] BF16
    std::size_t total_bytes = 0;
};

// Relative byte offsets within one ViT block slab (identical layout for all 27 blocks).
struct VisionBlockOffsets {
    std::size_t norm1_weight = 0;  // [1152]
    std::size_t norm1_bias   = 0;  // [1152]
    std::size_t qkv_weight   = 0;  // [3456][1152]
    std::size_t qkv_bias     = 0;  // [3456]
    std::size_t proj_weight  = 0;  // [1152][1152]
    std::size_t proj_bias    = 0;  // [1152]
    std::size_t norm2_weight = 0;  // [1152]
    std::size_t norm2_bias   = 0;  // [1152]
    std::size_t fc1_weight   = 0;  // [4304][1152]
    std::size_t fc1_bias     = 0;  // [4304]
    std::size_t fc2_weight   = 0;  // [1152][4304]
    std::size_t fc2_bias     = 0;  // [1152]
    std::size_t total_bytes  = 0;
};

// Relative byte offsets within the merger slab.
struct VisionMergerOffsets {
    std::size_t norm_weight = 0;  // [1152]
    std::size_t norm_bias   = 0;  // [1152]
    std::size_t fc1_weight  = 0;  // [4608][4608]
    std::size_t fc1_bias    = 0;  // [4608]
    std::size_t fc2_weight  = 0;  // [2048][4608]
    std::size_t fc2_bias    = 0;  // [2048]
    std::size_t total_bytes = 0;
};

class VisionWeights {
public:
    // Loads `model.visual.*` from `model` into pinned host RAM. If the checkpoint has no visual
    // weights, returns an unloaded VisionWeights (loaded() == false) without error.
    static VisionWeights load(const SafetensorsModel& model, int read_threads = 8);

    VisionWeights()                                = default;
    VisionWeights(VisionWeights&&) noexcept        = default;
    VisionWeights& operator=(VisionWeights&&) noexcept = default;

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }
    [[nodiscard]] std::size_t host_bytes() const noexcept { return host_slab_.size(); }

    [[nodiscard]] const VisionStemOffsets& stem_offsets() const noexcept { return stem_off_; }
    [[nodiscard]] const VisionBlockOffsets& block_offsets() const noexcept { return block_off_; }
    [[nodiscard]] const VisionMergerOffsets& merger_offsets() const noexcept { return merger_off_; }

    [[nodiscard]] const void* stem_host() const noexcept {
        return host_slab_.data() + stem_base_;
    }
    [[nodiscard]] const void* block_host(int b) const noexcept {
        return host_slab_.data() + block_base_[std::size_t(b)];
    }
    [[nodiscard]] const void* merger_host() const noexcept {
        return host_slab_.data() + merger_base_;
    }

private:
    bool loaded_ = false;
    HostRegion host_slab_;
    VisionStemOffsets stem_off_{};
    VisionBlockOffsets block_off_{};
    VisionMergerOffsets merger_off_{};
    std::size_t stem_base_ = 0;
    std::array<std::size_t, kernels::vision::kDepth> block_base_{};
    std::size_t merger_base_ = 0;
};

}  // namespace qwengine::model
