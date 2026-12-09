// GPU numeric-parity test for Qwen4-35B-A3B Native Vision/Video Encoder + 3D Interleaved MRoPE.
// Compares VisionRunner (pinned host RAM streaming, 0 permanent VRAM), qsa_qk_norm_rope 3D MRoPE,
// and indexer_prepare ring_mrope against ground-truth PyTorch transformers 5.22.1 golden tensors.

#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "kernels/qsa/rope_freq.h"
#include "kernels/vision/vision.h"
#include "model/vision_runner.h"
#include "model/vision_weights.h"
#include "qa01_guards.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;
using namespace qwengine::model;

namespace {

void require(bool cond, const char* msg) {
    if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

float bf16_to_f32(std::uint16_t bits) {
    std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
    float f         = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1u;
    return static_cast<std::uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

struct GoldenFixture {
    std::uint32_t img_patches_n = 0, img_merged_n = 0;
    std::uint32_t img_t = 0, img_h = 0, img_w = 0;
    std::uint32_t vid_patches_n = 0, vid_merged_n = 0;
    std::uint32_t vid_t = 0, vid_h = 0, vid_w = 0;
    std::uint32_t seq_len = 0, rotary_dim = 0;
    std::int32_t rope_delta = 0;
    std::vector<std::uint16_t> img_patches;
    std::vector<std::uint16_t> img_merged;
    std::vector<std::uint16_t> vid_patches;
    std::vector<std::uint16_t> vid_merged;
    std::vector<std::int32_t> pos3d;      // [3][seq_len]
    std::vector<float> mrope_cos;         // [seq_len][64]
    std::vector<float> mrope_sin;         // [seq_len][64]
};

GoldenFixture load_golden(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open golden fixture: " + path.string());
    GoldenFixture g;
    std::uint32_t h1[8]{};
    f.read(reinterpret_cast<char*>(h1), sizeof(h1));
    g.img_patches_n = h1[0];
    g.img_merged_n  = h1[1];
    g.img_t         = h1[2];
    g.img_h         = h1[3];
    g.img_w         = h1[4];
    g.vid_patches_n = h1[5];
    g.vid_merged_n  = h1[6];
    g.vid_t         = h1[7];
    std::uint32_t h2[4]{};
    f.read(reinterpret_cast<char*>(h2), sizeof(h2));
    g.vid_h      = h2[0];
    g.vid_w      = h2[1];
    g.seq_len    = h2[2];
    g.rotary_dim = h2[3];
    f.read(reinterpret_cast<char*>(&g.rope_delta), sizeof(g.rope_delta));

    g.img_patches.resize(std::size_t(g.img_patches_n) * 1536);
    g.img_merged.resize(std::size_t(g.img_merged_n) * 2048);
    g.vid_patches.resize(std::size_t(g.vid_patches_n) * 1536);
    g.vid_merged.resize(std::size_t(g.vid_merged_n) * 2048);
    g.pos3d.resize(std::size_t(3) * g.seq_len);
    g.mrope_cos.resize(std::size_t(g.seq_len) * g.rotary_dim);
    g.mrope_sin.resize(std::size_t(g.seq_len) * g.rotary_dim);

    f.read(reinterpret_cast<char*>(g.img_patches.data()), g.img_patches.size() * 2);
    f.read(reinterpret_cast<char*>(g.img_merged.data()), g.img_merged.size() * 2);
    f.read(reinterpret_cast<char*>(g.vid_patches.data()), g.vid_patches.size() * 2);
    f.read(reinterpret_cast<char*>(g.vid_merged.data()), g.vid_merged.size() * 2);
    f.read(reinterpret_cast<char*>(g.pos3d.data()), g.pos3d.size() * 4);
    f.read(reinterpret_cast<char*>(g.mrope_cos.data()), g.mrope_cos.size() * 4);
    f.read(reinterpret_cast<char*>(g.mrope_sin.data()), g.mrope_sin.size() * 4);
    require(bool(f), "truncated golden fixture");
    return g;
}

void compare_bf16(const char* label, const std::vector<std::uint16_t>& got,
                  const std::vector<std::uint16_t>& ref, float max_err_limit, float min_cos) {
    require(got.size() == ref.size(), "size mismatch in compare_bf16");
    double dot = 0.0, na = 0.0, nb = 0.0, sq_err = 0.0;
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float a = bf16_to_f32(got[i]);
        const float b = bf16_to_f32(ref[i]);
        const float e = std::fabs(a - b);
        if (e > max_abs) max_abs = e;
        sq_err += double(e) * double(e);
        dot += double(a) * double(b);
        na += double(a) * double(a);
        nb += double(b) * double(b);
    }
    const double rmse = std::sqrt(sq_err / double(got.size()));
    const double cos  = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    std::printf("  [%s] n=%zu max_abs=%.5f rmse=%.6f cos=%.7f\n", label, got.size(), max_abs, rmse,
                cos);
    require(max_abs <= max_err_limit, "max_abs exceeded tolerance");
    require(cos >= min_cos, "cosine similarity below tolerance");
}

void test_3d_mrope(const GoldenFixture& g, cudaStream_t stream) {
    const int32_t T = static_cast<int32_t>(g.seq_len);
    // Construct QKV [T][9216] where Q head 0 has dims [0..31] = 1.0, dims [32..63] = 0.0, rest 0.0.
    // After RMSNorm(eps=1e-6) with weight=sqrt(32/256), each dim [0..31] becomes 1.0 exactly,
    // and NeoX rotation of (1.0, 0.0) produces (cos[f], sin[f]) directly!
    std::vector<std::uint16_t> h_qkv(std::size_t(T) * 9216, 0);
    const float rms_scale = std::sqrt(32.0f / 256.0f + 1e-6f);
    std::vector<float> h_norm(256, rms_scale);
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < 32; ++f) {
            h_qkv[std::size_t(t) * 9216 + f] = f32_to_bf16(1.0f);
        }
    }
    std::vector<std::int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) h_pos[t] = t;

    DeviceBuffer d_qkv(h_qkv.size() * 2);
    DeviceBuffer d_norm(256 * 4);
    DeviceBuffer d_pos(T * 4);
    DeviceBuffer d_mrope(3 * T * 4);
    DeviceBuffer d_q(std::size_t(T) * 16 * 256 * 2);
    DeviceBuffer d_k(std::size_t(T) * 2 * 256 * 2);

    CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mrope.p, g.pos3d.data(), d_mrope.bytes, cudaMemcpyHostToDevice));

    qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const float*>(d_norm.p),
                     static_cast<const float*>(d_norm.p), static_cast<const int32_t*>(d_pos.p), T,
                     static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p), stream,
                     static_cast<const int32_t*>(d_mrope.p), nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint16_t> h_q(std::size_t(T) * 16 * 256);
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.p, d_q.bytes, cudaMemcpyDeviceToHost));

    float max_cos_err = 0.0f, max_sin_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        const std::size_t row = std::size_t(t) * 16 * 256;
        for (int f = 0; f < 32; ++f) {
            const float got_c = bf16_to_f32(h_q[row + f]);
            const float got_s = bf16_to_f32(h_q[row + 32 + f]);
            const float ref_c = g.mrope_cos[std::size_t(t) * 64 + f];
            const float ref_s = g.mrope_sin[std::size_t(t) * 64 + f];
            max_cos_err       = std::max(max_cos_err, std::fabs(got_c - ref_c));
            max_sin_err       = std::max(max_sin_err, std::fabs(got_s - ref_s));
        }
    }
    std::printf("  [3D MRoPE QSA] T=%d max_cos_err=%.5f max_sin_err=%.5f (BF16 quant limit ~0.008)\n",
                T, max_cos_err, max_sin_err);
    require(max_cos_err < 0.01f && max_sin_err < 0.01f, "3D MRoPE QSA mismatch vs PyTorch");

    // Also test rope_delta_dev for post-vision decode token (logical pos = T, rope pos = T + delta)!
    const int32_t dec_pos   = T;
    const int32_t dec_delta = g.rope_delta;
    DeviceBuffer d_dec_pos(4), d_dec_delta(4);
    CUDA_CHECK(cudaMemcpy(d_dec_pos.p, &dec_pos, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dec_delta.p, &dec_delta, 4, cudaMemcpyHostToDevice));
    qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const float*>(d_norm.p),
                     static_cast<const float*>(d_norm.p), static_cast<const int32_t*>(d_dec_pos.p),
                     1, static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p),
                     stream, nullptr, static_cast<const int32_t*>(d_dec_delta.p));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.p, 16 * 256 * 2, cudaMemcpyDeviceToHost));
    const int expected_rope_pos = T + dec_delta;  // 64 + (-34) = 30
    // Verify against exact angle expected_rope_pos * inv_freq[f]
    float max_dec_err = 0.0f;
    for (int f = 0; f < 32; ++f) {
        float inv_f = 0.0f;
        std::memcpy(&inv_f, &kQsaRopeInvFreqBits[f], sizeof(inv_f));
        const float angle = static_cast<float>(expected_rope_pos) * inv_f;
        max_dec_err       = std::max(max_dec_err, std::fabs(bf16_to_f32(h_q[f]) - std::cos(angle)));
        max_dec_err       = std::max(max_dec_err, std::fabs(bf16_to_f32(h_q[32 + f]) - std::sin(angle)));
    }
    std::printf("  [Decode rope_delta=%d] logical=%d -> rope=%d max_err=%.5f\n", dec_delta,
                dec_pos, expected_rope_pos, max_dec_err);
    require(max_dec_err < 0.01f, "decode rope_delta mismatch");

    // Also test indexer_prepare with 3D MRoPE split across an unaligned chunk boundary (62 + 2)!
    const int32_t split = 62;  // 62 % 4 == 2 -> block 15 starts at pos 60 inside chunk 0, finishes at 63 in chunk 1!
    std::vector<std::uint16_t> h_idx(std::size_t(T) * 640, 0);
    const float idx_rms = std::sqrt(32.0f / 128.0f + 1e-6f);
    std::vector<float> h_inorm(128, idx_rms);
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < 32; ++f) {
            h_idx[std::size_t(t) * 640 + f]       = f32_to_bf16(1.0f);  // q head 0
            h_idx[std::size_t(t) * 640 + 512 + f] = f32_to_bf16(1.0f);  // raw key
        }
    }
    DeviceBuffer d_idx(h_idx.size() * 2);
    DeviceBuffer d_inorm(128 * 4);
    DeviceBuffer d_ring(16 * 128 * 2);
    DeviceBuffer d_ring_mrope(256);
    DeviceBuffer d_bkeys((T / 4) * 128 * 2);
    DeviceBuffer d_qidx(std::size_t(T) * 4 * 128 * 2);
    d_ring.fill(0);
    d_ring_mrope.fill(0);
    CUDA_CHECK(cudaMemcpy(d_idx.p, h_idx.data(), d_idx.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inorm.p, h_inorm.data(), d_inorm.bytes, cudaMemcpyHostToDevice));

    // Chunk 0: tokens [0..62)
    std::vector<std::int32_t> mrope0(3 * split);
    for (int a = 0; a < 3; ++a)
        std::memcpy(mrope0.data() + a * split, g.pos3d.data() + a * T, split * 4);
    DeviceBuffer d_m0(mrope0.size() * 4);
    CUDA_CHECK(cudaMemcpy(d_m0.p, mrope0.data(), d_m0.bytes, cudaMemcpyHostToDevice));
    indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                    static_cast<const int32_t*>(d_pos.p), split,
                    static_cast<const float*>(d_inorm.p), static_cast<const float*>(d_inorm.p),
                    static_cast<__nv_bfloat16*>(d_ring.p), static_cast<__nv_bfloat16*>(d_bkeys.p),
                    static_cast<__nv_bfloat16*>(d_qidx.p), stream,
                    static_cast<const int32_t*>(d_m0.p), nullptr,
                    static_cast<int32_t*>(d_ring_mrope.p));

    // Chunk 1: tokens [62..64) -> completes block 15 (start pos = 60, read from ring_mrope!)
    const int32_t rem = T - split;
    std::vector<std::int32_t> mrope1(3 * rem);
    for (int a = 0; a < 3; ++a)
        std::memcpy(mrope1.data() + a * rem, g.pos3d.data() + a * T + split, rem * 4);
    DeviceBuffer d_m1(mrope1.size() * 4);
    CUDA_CHECK(cudaMemcpy(d_m1.p, mrope1.data(), d_m1.bytes, cudaMemcpyHostToDevice));
    indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p) + std::size_t(split) * 640,
                    static_cast<const int32_t*>(d_pos.p) + split, rem,
                    static_cast<const float*>(d_inorm.p), static_cast<const float*>(d_inorm.p),
                    static_cast<__nv_bfloat16*>(d_ring.p), static_cast<__nv_bfloat16*>(d_bkeys.p),
                    static_cast<__nv_bfloat16*>(d_qidx.p) + std::size_t(split) * 4 * 128, stream,
                    static_cast<const int32_t*>(d_m1.p), nullptr,
                    static_cast<int32_t*>(d_ring_mrope.p));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint16_t> h_bkeys((T / 4) * 128);
    CUDA_CHECK(cudaMemcpy(h_bkeys.data(), d_bkeys.p, d_bkeys.bytes, cudaMemcpyDeviceToHost));
    float max_bk_err = 0.0f;
    for (int b = 0; b < T / 4; ++b) {
        const int start_tok = b * 4;
        for (int f = 0; f < 32; ++f) {
            const float gc = bf16_to_f32(h_bkeys[std::size_t(b) * 128 + f]);
            const float gs = bf16_to_f32(h_bkeys[std::size_t(b) * 128 + 32 + f]);
            max_bk_err     = std::max(max_bk_err, std::fabs(gc - g.mrope_cos[start_tok * 64 + f]));
            max_bk_err     = std::max(max_bk_err, std::fabs(gs - g.mrope_sin[start_tok * 64 + f]));
        }
    }
    std::printf("  [Indexer 3D MRoPE + ring_mrope split] blocks=%d max_err=%.5f\n", T / 4, max_bk_err);
    require(max_bk_err < 0.01f, "indexer 3D MRoPE mismatch");
}

void test_embed_inject(cudaStream_t stream) {
    constexpr int32_t T = 8;
    constexpr int32_t H = 2048;
    DeviceBuffer d_X(std::size_t(T) * 4 * H * sizeof(float));
    d_X.fill(0);
    std::vector<std::uint16_t> h_vis(2 * H);
    for (int i = 0; i < 2 * H; ++i) h_vis[i] = f32_to_bf16(static_cast<float>((i % 97) - 48) * 0.1f);
    const std::int32_t h_idx[2] = {2, 5};
    DeviceBuffer d_vis(h_vis.size() * 2);
    DeviceBuffer d_idx(sizeof(h_idx));
    CUDA_CHECK(cudaMemcpy(d_vis.p, h_vis.data(), d_vis.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_idx.p, h_idx, sizeof(h_idx), cudaMemcpyHostToDevice));
    embed_inject_vision(static_cast<const __nv_bfloat16*>(d_vis.p),
                        static_cast<const int32_t*>(d_idx.p), 2, static_cast<float*>(d_X.p),
                        nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> h_X(std::size_t(T) * 4 * H);
    CUDA_CHECK(cudaMemcpy(h_X.data(), d_X.p, d_X.bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 2; ++i) {
        const int t = h_idx[i];
        for (int s = 0; s < 4; ++s) {
            for (int d = 0; d < H; ++d) {
                const float got = h_X[(std::size_t(t) * 4 + s) * H + d];
                const float ref = bf16_to_f32(h_vis[std::size_t(i) * H + d]);
                require(got == ref, "embed_inject_vision value mismatch");
            }
        }
    }
    std::printf("  [embed_inject_vision] exact match across all 4 residual streams!\n");
}

}  // namespace

int main(int argc, char** argv) {
    static const std::vector<qa01::Subcase> kSubcases = {
        {"embed_inject", qa01::Phase::kPreLive,
         "exact embed_inject_vision residual writes across all 4 streams (synthetic)"},
        {"mrope_parity", qa01::Phase::kPreLive,
         "3D MRoPE QSA + decode rope_delta + indexer ring_mrope vs golden fixture "
         "(fixture-gated via QWENGINE_VISION_GOLDEN; a missing mandatory fixture is BLOCKED, "
         "never PASS)"},
        {"vision_weights", qa01::Phase::kFinalLive,
         "image/video ViT encode vs golden with real vision weights; FINAL_LIVE: explicit "
         "--subcase + QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_MODEL_DIR + QWENGINE_VISION_GOLDEN"},
    };
    const std::string sel = qa01::select_subcase(argc, argv, kSubcases);
    // QA01-R01A (review finding R01): default dispatch is structurally
    // PRE_LIVE-only. FINAL_LIVE subcases are reachable ONLY through explicit
    // --subcase selection; default dispatch never calls the FINAL_LIVE gate
    // and never reads the artifact env vars, so a contaminated environment
    // cannot cause a PRE_LIVE invocation to reach a real artifact loader.
    const bool default_dispatch = sel.empty();
    const auto want     = [&](const char* n) { return sel == n; };
    const auto want_pre = [&](const char* n) { return default_dispatch || sel == n; };

    std::printf("=== test_vision_mrope ===\n");
    qa01::OutcomeLedger ledger;
    if (default_dispatch) qa01::note_structural_deferrals(kSubcases, &ledger);

    try {
        // Resolve each selected subcase's fixture requirements INDEPENDENTLY
        // (QA01-R01A review finding R02): golden-fixture resolution no longer
        // depends on mrope_parity being selected, so an explicitly selected
        // vision_weights with a valid QWENGINE_VISION_GOLDEN reaches execution.
        // All gate work is host-only: no CUDA context is created until every
        // gate has passed.
        std::string golden_path;
        bool golden_ok  = false;
        bool stop_early = false;

        if (want_pre("mrope_parity")) {
            const qa01::FixtureResult f =
                qa01::gate_fixture("mrope_parity", "QWENGINE_VISION_GOLDEN");
            if (f.decision == qa01::FixtureDecision::kExecute) {
                golden_path = f.path;
                golden_ok   = true;
            } else {
                ledger.record("mrope_parity",
                              f.decision == qa01::FixtureDecision::kFailedMissing
                                  ? qa01::Outcome::kFailed
                                  : qa01::Outcome::kBlocked);
                stop_early = true;
            }
        }

        std::string model_dir;
        bool model_ok = false;
        if (!stop_early && want("vision_weights")) {
            const qa01::GateResult g =
                qa01::gate_final_live("vision_weights", "QWENGINE_MODEL_DIR");
            if (g.decision == qa01::GateDecision::kExecute) {
                model_dir = g.path;
                model_ok  = true;
                // Instrumented boundary (QA01-R01A): entering artifact/fixture
                // access. The guard selftest asserts its presence here for an
                // explicitly authorized selection (mock paths only).
                qa01::note_boundary("vision_weights", "QWENGINE_MODEL_DIR", model_dir);
                // The golden fixture is required alongside the model dir and is
                // resolved HERE, independently of mrope_parity (R02).
                const qa01::FixtureResult f =
                    qa01::gate_fixture("vision_weights", "QWENGINE_VISION_GOLDEN");
                if (f.decision == qa01::FixtureDecision::kExecute) {
                    golden_path = f.path;
                    golden_ok   = true;
                } else {
                    ledger.record("vision_weights",
                                  f.decision == qa01::FixtureDecision::kFailedMissing
                                      ? qa01::Outcome::kFailed
                                      : qa01::Outcome::kBlocked);
                    stop_early = true;
                }
            } else if (g.decision == qa01::GateDecision::kRefused) {
                ledger.record("vision_weights", qa01::Outcome::kFailed);
                stop_early = true;
            } else {
                ledger.record("vision_weights",
                              g.decision == qa01::GateDecision::kDeferredLive
                                  ? qa01::Outcome::kDeferredLive
                                  : qa01::Outcome::kBlocked);
                stop_early = true;
            }
        }

        if (stop_early) return ledger.finish("test_vision_mrope");

        const bool run_embed  = default_dispatch || want("embed_inject");
        const bool run_mrope  = want_pre("mrope_parity") && golden_ok;
        const bool run_vision = want("vision_weights") && model_ok && golden_ok;

        // Validate the golden fixture host-side BEFORE creating any CUDA context:
        // a truncated/malformed fixture fails even on hosts without a GPU.
        std::unique_ptr<GoldenFixture> golden;
        if (run_mrope || run_vision) golden = std::make_unique<GoldenFixture>(load_golden(golden_path));

        cudaStream_t stream = nullptr, dma_stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        CUDA_CHECK(cudaStreamCreate(&dma_stream));

        if (run_embed) {
            test_embed_inject(stream);
            ledger.record("embed_inject", qa01::Outcome::kExecuted);
        }

        if (run_mrope) {
            test_3d_mrope(*golden, stream);
            ledger.record("mrope_parity", qa01::Outcome::kExecuted);
        }

        if (run_vision) {
            const GoldenFixture& g = *golden;
            SafetensorsModel sf(model_dir);
            VisionWeights vw = VisionWeights::load(sf, 8);
            require(vw.loaded(), "VisionWeights failed to load");
            CublasLtContext cublas;
            VisionRunner runner(vw, cublas, stream, dma_stream);
            DeviceBuffer stage(200ULL << 20);
            DeviceBuffer lin_ws(32ULL << 20);

            const VisionGridThw img_grid{int32_t(g.img_t), int32_t(g.img_h), int32_t(g.img_w)};
            const auto img_got = runner.encode(g.img_patches.data(), {&img_grid, 1}, stage.p,
                                               stage.bytes, lin_ws.p, lin_ws.bytes);
            compare_bf16("Image ViT [1,8,12]->[24,2048]", img_got, g.img_merged, 0.04f, 0.999f);

            const VisionGridThw vid_grid{int32_t(g.vid_t), int32_t(g.vid_h), int32_t(g.vid_w)};
            const auto vid_got = runner.encode(g.vid_patches.data(), {&vid_grid, 1}, stage.p,
                                               stage.bytes, lin_ws.p, lin_ws.bytes);
            compare_bf16("Video ViT [2,6,8]->[24,2048]", vid_got, g.vid_merged, 0.04f, 0.999f);
            ledger.record("vision_weights", qa01::Outcome::kExecuted);
        }

        cudaStreamDestroy(dma_stream);
        cudaStreamDestroy(stream);
        return ledger.finish("test_vision_mrope");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
        return 1;
    }
}
