#include "model/vision_weights.h"

#include <spdlog/spdlog.h>

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace qwengine::model {
namespace {

namespace v = qwengine::kernels::vision;

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

VisionStemOffsets compute_stem_offsets() {
    VisionStemOffsets o{};
    std::size_t cur = 0;
    auto take       = [&](std::size_t elems) {
        const std::size_t off = cur;
        cur                   = align_up(cur + elems * sizeof(__nv_bfloat16));
        return off;
    };
    o.proj_weight = take(std::size_t(v::kHidden) * v::kPatchDim);
    o.proj_bias   = take(std::size_t(v::kHidden));
    o.pos_embed   = take(std::size_t(v::kPosEmbeddings) * v::kHidden);
    o.total_bytes = cur;
    return o;
}

VisionBlockOffsets compute_block_offsets() {
    VisionBlockOffsets o{};
    std::size_t cur = 0;
    auto take       = [&](std::size_t elems) {
        const std::size_t off = cur;
        cur                   = align_up(cur + elems * sizeof(__nv_bfloat16));
        return off;
    };
    o.norm1_weight = take(std::size_t(v::kHidden));
    o.norm1_bias   = take(std::size_t(v::kHidden));
    o.qkv_weight   = take(std::size_t(3 * v::kHidden) * v::kHidden);
    o.qkv_bias     = take(std::size_t(3 * v::kHidden));
    o.proj_weight  = take(std::size_t(v::kHidden) * v::kHidden);
    o.proj_bias    = take(std::size_t(v::kHidden));
    o.norm2_weight = take(std::size_t(v::kHidden));
    o.norm2_bias   = take(std::size_t(v::kHidden));
    o.fc1_weight   = take(std::size_t(v::kIntermediate) * v::kHidden);
    o.fc1_bias     = take(std::size_t(v::kIntermediate));
    o.fc2_weight   = take(std::size_t(v::kHidden) * v::kIntermediate);
    o.fc2_bias     = take(std::size_t(v::kHidden));
    o.total_bytes  = cur;
    return o;
}

VisionMergerOffsets compute_merger_offsets() {
    VisionMergerOffsets o{};
    std::size_t cur = 0;
    auto take       = [&](std::size_t elems) {
        const std::size_t off = cur;
        cur                   = align_up(cur + elems * sizeof(__nv_bfloat16));
        return off;
    };
    o.norm_weight = take(std::size_t(v::kHidden));
    o.norm_bias   = take(std::size_t(v::kHidden));
    o.fc1_weight  = take(std::size_t(v::kMergerDim) * v::kMergerDim);
    o.fc1_bias    = take(std::size_t(v::kMergerDim));
    o.fc2_weight  = take(std::size_t(v::kOutHidden) * v::kMergerDim);
    o.fc2_bias    = take(std::size_t(v::kOutHidden));
    o.total_bytes = cur;
    return o;
}

struct ReadJob {
    std::string name;
    std::size_t dst_offset = 0;
    std::size_t expected_bytes = 0;
};

}  // namespace

VisionWeights VisionWeights::load(const SafetensorsModel& model, int read_threads) {
    VisionWeights w;
    if (!model.find("model.visual.patch_embed.proj.weight")) {
        return w;  // Text-only checkpoint: vision optional.
    }

    const auto t0  = std::chrono::steady_clock::now();
    w.stem_off_    = compute_stem_offsets();
    w.block_off_   = compute_block_offsets();
    w.merger_off_  = compute_merger_offsets();

    std::size_t total = 0;
    w.stem_base_      = total;
    total             = align_up(total + w.stem_off_.total_bytes);
    for (int b = 0; b < v::kDepth; ++b) {
        w.block_base_[std::size_t(b)] = total;
        total                         = align_up(total + w.block_off_.total_bytes);
    }
    w.merger_base_ = total;
    total          = align_up(total + w.merger_off_.total_bytes);

    w.host_slab_ = HostRegion(total);
    auto* base   = w.host_slab_.data();

    std::vector<ReadJob> jobs;
    jobs.reserve(340);
    auto add = [&](std::string name, std::size_t abs_off, std::size_t elems) {
        jobs.push_back({std::move(name), abs_off, elems * sizeof(__nv_bfloat16)});
    };

    // Stem
    add("model.visual.patch_embed.proj.weight", w.stem_base_ + w.stem_off_.proj_weight,
        std::size_t(v::kHidden) * v::kPatchDim);
    add("model.visual.patch_embed.proj.bias", w.stem_base_ + w.stem_off_.proj_bias, v::kHidden);
    add("model.visual.pos_embed.weight", w.stem_base_ + w.stem_off_.pos_embed,
        std::size_t(v::kPosEmbeddings) * v::kHidden);

    // 27 ViT blocks
    for (int b = 0; b < v::kDepth; ++b) {
        const std::size_t bb = w.block_base_[std::size_t(b)];
        const std::string p  = "model.visual.blocks." + std::to_string(b) + ".";
        add(p + "norm1.weight", bb + w.block_off_.norm1_weight, v::kHidden);
        add(p + "norm1.bias", bb + w.block_off_.norm1_bias, v::kHidden);
        add(p + "attn.qkv.weight", bb + w.block_off_.qkv_weight,
            std::size_t(3 * v::kHidden) * v::kHidden);
        add(p + "attn.qkv.bias", bb + w.block_off_.qkv_bias, 3 * v::kHidden);
        add(p + "attn.proj.weight", bb + w.block_off_.proj_weight,
            std::size_t(v::kHidden) * v::kHidden);
        add(p + "attn.proj.bias", bb + w.block_off_.proj_bias, v::kHidden);
        add(p + "norm2.weight", bb + w.block_off_.norm2_weight, v::kHidden);
        add(p + "norm2.bias", bb + w.block_off_.norm2_bias, v::kHidden);
        add(p + "mlp.linear_fc1.weight", bb + w.block_off_.fc1_weight,
            std::size_t(v::kIntermediate) * v::kHidden);
        add(p + "mlp.linear_fc1.bias", bb + w.block_off_.fc1_bias, v::kIntermediate);
        add(p + "mlp.linear_fc2.weight", bb + w.block_off_.fc2_weight,
            std::size_t(v::kHidden) * v::kIntermediate);
        add(p + "mlp.linear_fc2.bias", bb + w.block_off_.fc2_bias, v::kHidden);
    }

    // Merger
    add("model.visual.merger.norm.weight", w.merger_base_ + w.merger_off_.norm_weight, v::kHidden);
    add("model.visual.merger.norm.bias", w.merger_base_ + w.merger_off_.norm_bias, v::kHidden);
    add("model.visual.merger.linear_fc1.weight", w.merger_base_ + w.merger_off_.fc1_weight,
        std::size_t(v::kMergerDim) * v::kMergerDim);
    add("model.visual.merger.linear_fc1.bias", w.merger_base_ + w.merger_off_.fc1_bias,
        v::kMergerDim);
    add("model.visual.merger.linear_fc2.weight", w.merger_base_ + w.merger_off_.fc2_weight,
        std::size_t(v::kOutHidden) * v::kMergerDim);
    add("model.visual.merger.linear_fc2.bias", w.merger_base_ + w.merger_off_.fc2_bias,
        v::kOutHidden);

    const int nthreads = std::max(1, std::min<int>(read_threads, 8));
    std::atomic<std::size_t> cursor{0};
    std::exception_ptr first_error;
    std::mutex err_mu;

    auto worker = [&]() {
        try {
            for (;;) {
                const std::size_t i = cursor.fetch_add(1, std::memory_order_relaxed);
                if (i >= jobs.size()) break;
                const ReadJob& j = jobs[i];
                const auto ref   = model.at(j.name);
                if (ref->dtype != "BF16") {
                    throw std::runtime_error("vision: expected BF16 for " + j.name + ", got " +
                                             ref->dtype);
                }
                if (ref->bytes != j.expected_bytes) {
                    throw std::runtime_error("vision: size mismatch for " + j.name + " (got " +
                                             std::to_string(ref->bytes) + ", expected " +
                                             std::to_string(j.expected_bytes) + ")");
                }
                ref.file->read(*ref.tensor, base + j.dst_offset);
            }
        } catch (...) {
            std::lock_guard lock(err_mu);
            if (!first_error) first_error = std::current_exception();
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(std::size_t(nthreads));
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();
    if (first_error) std::rethrow_exception(first_error);

    w.host_slab_.register_with_cuda();
    w.loaded_ = true;
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("loaded native vision encoder ({} tensors, {:.1f} MiB pinned host RAM, 0 MiB VRAM) in {:.2f} s",
                 jobs.size(), double(total) / double(1 << 20), secs);
    return w;
}

}  // namespace qwengine::model
