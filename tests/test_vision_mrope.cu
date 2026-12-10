// GPU numeric-parity test for the Qwen4-35B-A3B Native Vision/Video Encoder + 3D Interleaved MRoPE.
//
// Subcases (tests/qa01_guards.h dispatch):
//   embed_inject   (PRE_LIVE)  exact embed_inject_vision residual writes across all 4 residual
//                              streams; fully synthetic, no fixture.
//   mrope_parity   (PRE_LIVE)  qsa_qk_norm_rope 3D MRoPE, decode rope_delta and
//                              indexer_prepare ring_mrope checked against the INDEPENDENT
//                              synthetic oracle fixture (QWMO v1) produced by
//                              tests/qa01_mrope_reference.py from the documented configuration
//                              only — never from the kernels under test, never from a real model
//                              (QA01-R01B / review finding R04: no self-derived golden).
//                              Fixture-gated via QWENGINE_VISION_MROPE_ORACLE: a missing
//                              mandatory fixture is BLOCKED, never PASS.
//   vision_weights (FINAL_LIVE) image/video ViT encode vs golden with real vision weights.
//                              Requires explicit --subcase + QWENGINE_ALLOW_FINAL_LIVE=1 +
//                              QWENGINE_MODEL_DIR (+ QWENGINE_VISION_GOLDEN in real mode).
//                              Mock loader mode (QWENGINE_QA01_MOCK_LOADER=1, host-only) proves
//                              the instrumented artifact boundary is reached exactly once and
//                              only AFTER fixture validation, without opening any file
//                              (QA01-R01B / B-04, A-02).
//
// QA01-R01B structure:
//   * The mrope_parity fixture is parsed and validated by the pure-host, bounded parser
//     (tests/qa01_mrope_oracle.h) BEFORE any CUDA context, stream or device buffer exists.
//   * embed_inject, mrope_parity and vision_weights resolve fixtures and record outcomes
//     INDEPENDENTLY (per-subcase try/catch; no stop_early short-circuit).
//   * GPU availability is explicit infrastructure: a subcase that reached execution on a host
//     with no CUDA device is recorded BLOCKED (exit 2), never silently skipped.
//   * The vision_weights subcase has exactly ONE artifact access point (load_vision_artifacts);
//     default dispatch structurally never reaches it.

#include "core/arena.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/qsa/qsa.h"
#include "kernels/vision/vision.h"
#include "model/vision_runner.h"
#include "model/vision_weights.h"
#include "qa01_guards.h"
#include "qa01_mrope_oracle.h"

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

// QA01-R01B (B-02): an explicit finiteness assertion over a whole bf16 output buffer. The
// tolerance comparisons alone cannot catch NaN (fabs(NaN - ref) > limit is FALSE), so every
// kernel output that is read back is asserted finite BEFORE the tolerance check.
void require_all_finite(const std::vector<std::uint16_t>& bits, const char* what) {
    for (std::size_t i = 0; i < bits.size(); ++i) {
        if (!std::isfinite(bf16_to_f32(bits[i]))) {
            throw std::runtime_error(std::string("non-finite value in ") + what + " at index " +
                                     std::to_string(i));
        }
    }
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

// NOTE (QA01-R01B): the legacy golden-fixture parser below is used ONLY by the FINAL_LIVE
// vision_weights subcase (real-mode golden tensors). Hardening it to the bounded, diagnostic
// style of tests/qa01_mrope_oracle.h is deferred; the model-free mrope_parity path never
// touches it.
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

// ---------------------------------------------------------------------------
// QA01-R01B (B-04 / A-02): the ONLY artifact access point of the vision_weights
// subcase. Real mode loads safetensors + vision weights from `model_dir`.
// Mock mode (QWENGINE_QA01_MOCK_LOADER=1 — host-only, requires full FINAL_LIVE
// authorization enforced by the caller) increments the call counter, prints the
// instrumented mock markers and NEVER opens a file: it proves the boundary is
// reached exactly once and only after fixture validation, without touching real
// weights. `fixture_validated` is fail-closed: artifact access is refused before
// the mandatory fixture has been validated.
// ---------------------------------------------------------------------------
struct VisionArtifactBoundary {
    int load_calls = 0;
};

struct VisionArtifacts {
    std::unique_ptr<SafetensorsModel> model;
    std::unique_ptr<VisionWeights> weights;
};

void load_vision_artifacts(const std::string& model_dir, bool mock_mode, bool fixture_validated,
                           VisionArtifactBoundary* boundary, VisionArtifacts* out) {
    require(boundary != nullptr && out != nullptr, "load_vision_artifacts: null out param");
    require(fixture_validated,
            "load_vision_artifacts: refused before fixture validation (fail-closed ordering)");
    boundary->load_calls += 1;
    if (mock_mode) {
        std::printf("QA01-MOCK-BOUNDARY: vision_weights — mock loader boundary reached after "
                    "fixture validation; model dir %s never opened\n",
                    model_dir.c_str());
        std::printf("QA01-MOCK-CALLS=%d\n", boundary->load_calls);
        return;  // out stays empty: the mock proves the callback ordering, not the encoder
    }
    out->model   = std::make_unique<SafetensorsModel>(std::filesystem::path(model_dir));
    out->weights = std::make_unique<VisionWeights>(VisionWeights::load(*out->model, 8));
}

// ---------------------------------------------------------------------------
// QA01-R01B (B-02): the real kernels run on synthetic tensors; the ONLY source of
// expected values is the independent fixture. Input construction is unchanged from
// the pre-R01B test: Q head 0 dims [0..31] = 1.0, rest 0.0, so after
// RMSNorm(weight=sqrt(32/256+eps)) dims 0..31 become exactly 1.0 and the NeoX
// rotation produces (cos[f], sin[f]) directly — the fixture reference then decides
// correctness, not the kernel's own tables.
// ---------------------------------------------------------------------------

// 3D MRoPE rotation of a full grid case (qsa_grid).
void run_qsa_grid_case(const qa01::MropeOracleCase& c, cudaStream_t stream) {
    const int32_t T = static_cast<int32_t>(c.seq_len);
    require(T >= 1 && c.pos3d.size() == std::size_t(T) * 3, "qsa_grid case shape");
    require(c.cos_exp.size() == std::size_t(T) * 32 && c.sin_exp.size() == std::size_t(T) * 32,
            "qsa_grid case reference shape");

    std::vector<std::uint16_t> h_qkv(std::size_t(T) * 9216, 0);
    const float rms_scale = std::sqrt(32.0f / 256.0f + 1e-6f);
    std::vector<float> h_norm(256, rms_scale);
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < 32; ++f) h_qkv[std::size_t(t) * 9216 + f] = f32_to_bf16(1.0f);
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
    CUDA_CHECK(cudaMemcpy(d_mrope.p, c.pos3d.data(), d_mrope.bytes, cudaMemcpyHostToDevice));

    qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const float*>(d_norm.p),
                     static_cast<const float*>(d_norm.p), static_cast<const int32_t*>(d_pos.p), T,
                     static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p), stream,
                     static_cast<const int32_t*>(d_mrope.p), nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint16_t> h_q(std::size_t(T) * 16 * 256);
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.p, d_q.bytes, cudaMemcpyDeviceToHost));
    require_all_finite(h_q, "qsa_grid q output");

    float max_cos_err = 0.0f, max_sin_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        const std::size_t row = std::size_t(t) * 16 * 256;
        for (int f = 0; f < 32; ++f) {
            const float got_c = bf16_to_f32(h_q[row + f]);
            const float got_s = bf16_to_f32(h_q[row + 32 + f]);
            const float ref_c = c.cos_exp[std::size_t(t) * 32 + f];
            const float ref_s = c.sin_exp[std::size_t(t) * 32 + f];
            max_cos_err       = std::max(max_cos_err, std::fabs(got_c - ref_c));
            max_sin_err       = std::max(max_sin_err, std::fabs(got_s - ref_s));
        }
    }
    std::printf("  [qsa_grid id=%u] T=%u grid=%ux%ux%u max_cos_err=%.5f max_sin_err=%.5f "
                "(BF16 quant limit ~0.008)\n",
                c.case_id, c.seq_len, c.grid[0], c.grid[1], c.grid[2], max_cos_err, max_sin_err);
    require(max_cos_err < 0.01f && max_sin_err < 0.01f,
            "qsa_grid 3D MRoPE mismatch vs the independent oracle");
}

// Decode rope_delta: one token at logical_pos, rotated at position logical_pos +
// rope_delta on ALL 32 frequencies (scalar, not per-axis). The pre-R01B test
// recomputed the expected angles from the kernel's own inv_freq table (circular —
// review finding R04); the independent fixture reference is now the only truth.
void run_decode_delta_case(const qa01::MropeOracleCase& c, cudaStream_t stream) {
    require(c.seq_len == 1, "decode_delta case must have seq_len 1");
    require(c.cos_exp.size() == 32 && c.sin_exp.size() == 32, "decode_delta case reference shape");

    std::vector<std::uint16_t> h_qkv(9216, 0);
    for (int f = 0; f < 32; ++f) h_qkv[f] = f32_to_bf16(1.0f);
    const float rms_scale = std::sqrt(32.0f / 256.0f + 1e-6f);
    std::vector<float> h_norm(256, rms_scale);
    std::int32_t h_pos[1]   = {static_cast<std::int32_t>(c.logical_pos)};
    std::int32_t h_delta[1] = {c.rope_delta};

    DeviceBuffer d_qkv(h_qkv.size() * 2);
    DeviceBuffer d_norm(256 * 4);
    DeviceBuffer d_pos(4);
    DeviceBuffer d_delta(4);
    DeviceBuffer d_q(16 * 256 * 2);
    DeviceBuffer d_k(2 * 256 * 2);
    CUDA_CHECK(cudaMemcpy(d_qkv.p, h_qkv.data(), d_qkv.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_norm.p, h_norm.data(), d_norm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta, sizeof(h_delta), cudaMemcpyHostToDevice));

    qsa_qk_norm_rope(static_cast<const __nv_bfloat16*>(d_qkv.p), static_cast<const float*>(d_norm.p),
                     static_cast<const float*>(d_norm.p), static_cast<const int32_t*>(d_pos.p), 1,
                     static_cast<__nv_bfloat16*>(d_q.p), static_cast<__nv_bfloat16*>(d_k.p), stream,
                     nullptr, static_cast<const int32_t*>(d_delta.p));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<std::uint16_t> h_q(16 * 256);
    CUDA_CHECK(cudaMemcpy(h_q.data(), d_q.p, d_q.bytes, cudaMemcpyDeviceToHost));
    require_all_finite(h_q, "decode_delta q output");

    float max_err = 0.0f;
    for (int f = 0; f < 32; ++f) {
        max_err = std::max(max_err, std::fabs(bf16_to_f32(h_q[f]) - c.cos_exp[f]));
        max_err = std::max(max_err, std::fabs(bf16_to_f32(h_q[32 + f]) - c.sin_exp[f]));
    }
    const int32_t rope_pos = static_cast<int32_t>(c.logical_pos) + c.rope_delta;
    std::printf("  [decode_delta id=%u] logical_pos=%u delta=%d -> rope_pos=%d max_err=%.5f\n",
                c.case_id, c.logical_pos, c.rope_delta, rope_pos, max_err);
    require(max_err < 0.01f, "decode rope_delta mismatch vs the independent oracle");
}

// indexer_prepare with 3D MRoPE split across an unaligned chunk boundary: the split
// forces at least one 4-token block to straddle the two chunks (split % 4 != 0), and
// the straddling block's key must be reconstructed from ring_mrope written by the
// first chunk. The expected row of EVERY block b is the fixture reference at the
// block-start token b*4 (block keys are rotated at the block-start coordinates).
void run_indexer_split_case(const qa01::MropeOracleCase& c, cudaStream_t stream) {
    const int32_t T     = static_cast<int32_t>(c.seq_len);
    const int32_t split = static_cast<int32_t>(c.split);
    require(T >= 62 && split >= 1 && split < T, "indexer_split case shape");
    require(c.pos3d.size() == std::size_t(T) * 3, "indexer_split pos3d shape");
    require(c.cos_exp.size() == std::size_t(T) * 32 && c.sin_exp.size() == std::size_t(T) * 32,
            "indexer_split case reference shape");

    std::vector<std::uint16_t> h_idx(std::size_t(T) * 640, 0);
    const float idx_rms = std::sqrt(32.0f / 128.0f + 1e-6f);
    std::vector<float> h_inorm(128, idx_rms);
    for (int t = 0; t < T; ++t) {
        for (int f = 0; f < 32; ++f) {
            h_idx[std::size_t(t) * 640 + f]       = f32_to_bf16(1.0f);  // q head 0
            h_idx[std::size_t(t) * 640 + 512 + f] = f32_to_bf16(1.0f);  // raw key
        }
    }
    std::vector<std::int32_t> h_pos(T);
    for (int t = 0; t < T; ++t) h_pos[t] = t;

    DeviceBuffer d_idx(h_idx.size() * 2);
    DeviceBuffer d_inorm(128 * 4);
    DeviceBuffer d_pos(T * 4);
    DeviceBuffer d_ring(16 * 128 * 2);
    DeviceBuffer d_ring_mrope(256);
    DeviceBuffer d_bkeys((T / 4) * 128 * 2);
    DeviceBuffer d_qidx(std::size_t(T) * 4 * 128 * 2);
    d_ring.fill(0);
    d_ring_mrope.fill(0);
    CUDA_CHECK(cudaMemcpy(d_idx.p, h_idx.data(), d_idx.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inorm.p, h_inorm.data(), d_inorm.bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pos.p, h_pos.data(), d_pos.bytes, cudaMemcpyHostToDevice));

    // Chunk 0: tokens [0, split). The kernel expects the axis-major [3][split] layout.
    std::vector<std::int32_t> mrope0(3 * split);
    for (int a = 0; a < 3; ++a)
        std::memcpy(mrope0.data() + a * split, c.pos3d.data() + a * T, split * 4);
    DeviceBuffer d_m0(mrope0.size() * 4);
    CUDA_CHECK(cudaMemcpy(d_m0.p, mrope0.data(), d_m0.bytes, cudaMemcpyHostToDevice));
    indexer_prepare(static_cast<const __nv_bfloat16*>(d_idx.p),
                    static_cast<const int32_t*>(d_pos.p), split,
                    static_cast<const float*>(d_inorm.p), static_cast<const float*>(d_inorm.p),
                    static_cast<__nv_bfloat16*>(d_ring.p), static_cast<__nv_bfloat16*>(d_bkeys.p),
                    static_cast<__nv_bfloat16*>(d_qidx.p), stream,
                    static_cast<const int32_t*>(d_m0.p), nullptr,
                    static_cast<int32_t*>(d_ring_mrope.p));

    // Chunk 1: tokens [split, T) — completes any block straddling the boundary from
    // ring_mrope (slot block_start % 16, written by chunk 0's ring update).
    const int32_t rem = T - split;
    std::vector<std::int32_t> mrope1(3 * rem);
    for (int a = 0; a < 3; ++a)
        std::memcpy(mrope1.data() + a * rem, c.pos3d.data() + a * T + split, rem * 4);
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
    require_all_finite(h_bkeys, "indexer block_keys output");

    const int32_t blocks = T / 4;
    float max_err = 0.0f, first_err = 0.0f, last_err = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const int start_tok = b * 4;
        float block_err     = 0.0f;
        for (int f = 0; f < 32; ++f) {
            const float gc = bf16_to_f32(h_bkeys[std::size_t(b) * 128 + f]);
            const float gs = bf16_to_f32(h_bkeys[std::size_t(b) * 128 + 32 + f]);
            const float rc = c.cos_exp[std::size_t(start_tok) * 32 + f];
            const float rs = c.sin_exp[std::size_t(start_tok) * 32 + f];
            block_err      = std::max(block_err, std::fabs(gc - rc));
            block_err      = std::max(block_err, std::fabs(gs - rs));
        }
        if (b == 0) first_err = block_err;
        if (b == blocks - 1) last_err = block_err;
        max_err = std::max(max_err, block_err);
    }
    std::printf("  [indexer_split id=%u] T=%u split=%d blocks=%d max_err=%.5f "
                "(first block=%.5f last block=%.5f)\n",
                c.case_id, c.seq_len, split, blocks, max_err, first_err, last_err);
    require(max_err < 0.01f, "indexer 3D MRoPE mismatch vs the independent oracle");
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
         "3D MRoPE QSA + decode rope_delta + indexer ring_mrope vs the independent synthetic "
         "oracle fixture (fixture-gated via QWENGINE_VISION_MROPE_ORACLE; a missing mandatory "
         "fixture is BLOCKED, never PASS)"},
        {"vision_weights", qa01::Phase::kFinalLive,
         "image/video ViT encode vs golden with real vision weights; FINAL_LIVE: explicit "
         "--subcase + QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_MODEL_DIR (+ QWENGINE_VISION_GOLDEN "
         "real mode; mock loader mode QWENGINE_QA01_MOCK_LOADER=1 uses the synthetic oracle and "
         "never opens a file)"},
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

    // -----------------------------------------------------------------------
    // HOST-ONLY PHASE (QA01-R01B / B-03): every gate, fixture resolution and
    // fixture validation happens before any CUDA context, stream or device
    // buffer exists. A malformed fixture fails even on hosts without a GPU, and
    // the bounded parser (tests/qa01_mrope_oracle.h) rejects bad magic /
    // truncation / trailing bytes / overflow values / non-finite references /
    // formula deviations with explicit diagnostics BEFORE any large allocation.
    // Each subcase resolves its own fixture independently (R02) and records its
    // own outcome (R03) — one subcase's failure never short-circuits another.
    // -----------------------------------------------------------------------
    bool oracle_ready = false;  // mrope_parity: fixture parsed + all three kinds present
    bool golden_ready = false;  // vision_weights real mode: golden parsed host-side
    std::string model_dir;      // vision_weights authorized artifact dir
    std::unique_ptr<GoldenFixture> golden;
    std::unique_ptr<qa01::MropeOracleFixture> oracle;

    if (want_pre("mrope_parity")) {
        const qa01::FixtureResult f =
            qa01::gate_fixture("mrope_parity", "QWENGINE_VISION_MROPE_ORACLE");
        if (f.decision == qa01::FixtureDecision::kExecute) {
            try {
                oracle = std::make_unique<qa01::MropeOracleFixture>(
                    qa01::parse_mrope_oracle(f.path));
                // Semantic completeness: all three MRoPE paths must be exercised by
                // the supplied fixture, otherwise the subcase cannot PASS honestly.
                bool has_qsa = false, has_split = false, has_decode = false;
                for (const auto& c : oracle->cases) {
                    if (c.kind == qa01::kOracleQsaGrid)            has_qsa    = true;
                    else if (c.kind == qa01::kOracleIndexerSplit)  has_split  = true;
                    else                                           has_decode = true;
                }
                if (!has_qsa || !has_split || !has_decode) {
                    throw std::runtime_error("oracle fixture must contain at least one case of "
                                             "each kind (qsa_grid, indexer_split, decode_delta) "
                                             "so that all three MRoPE paths are exercised");
                }
                oracle_ready = true;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
                ledger.record("mrope_parity", qa01::Outcome::kFailed);
            }
        } else {
            ledger.record("mrope_parity",
                          f.decision == qa01::FixtureDecision::kFailedMissing
                              ? qa01::Outcome::kFailed
                              : qa01::Outcome::kBlocked);
        }
    }

    if (want("vision_weights")) {
        const qa01::GateResult g =
            qa01::gate_final_live("vision_weights", "QWENGINE_MODEL_DIR");
        if (g.decision == qa01::GateDecision::kRefused) {
            ledger.record("vision_weights", qa01::Outcome::kFailed);
        } else if (g.decision == qa01::GateDecision::kDeferredLive) {
            ledger.record("vision_weights", qa01::Outcome::kDeferredLive);
        } else if (g.decision == qa01::GateDecision::kBlocked) {
            ledger.record("vision_weights", qa01::Outcome::kBlocked);
        } else {
            // kExecute: authorized. Instrumented boundary (R01): entering the
            // artifact/fixture access point.
            qa01::note_boundary("vision_weights", "QWENGINE_MODEL_DIR", g.path);
            model_dir = g.path;

            std::string mock_flag;
            const bool mock_mode =
                qa01::env_set("QWENGINE_QA01_MOCK_LOADER", &mock_flag) && mock_flag == "1";
            if (mock_mode) {
                // Mock loader boundary (B-04 / A-02): the synthetic oracle is the
                // only fixture class available on the host; QWENGINE_VISION_GOLDEN
                // is NOT consulted in mock mode. The fixture must be fully
                // validated BEFORE the mock callback (fail-closed ordering), and
                // the mock never opens a file.
                const qa01::FixtureResult f =
                    qa01::gate_fixture("vision_weights", "QWENGINE_VISION_MROPE_ORACLE");
                if (f.decision != qa01::FixtureDecision::kExecute) {
                    ledger.record("vision_weights",
                                  f.decision == qa01::FixtureDecision::kFailedMissing
                                      ? qa01::Outcome::kFailed
                                      : qa01::Outcome::kBlocked);
                } else {
                    try {
                        const qa01::MropeOracleFixture validated =
                            qa01::parse_mrope_oracle(f.path);
                        (void)validated;
                        VisionArtifactBoundary boundary;
                        VisionArtifacts artifacts;
                        load_vision_artifacts(model_dir, /*mock_mode=*/true,
                                              /*fixture_validated=*/true, &boundary, &artifacts);
                        require(boundary.load_calls == 1,
                                "mock loader must be invoked exactly once");
                        ledger.record("vision_weights", qa01::Outcome::kExecuted);
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
                        ledger.record("vision_weights", qa01::Outcome::kFailed);
                    }
                }
            } else {
                // Real mode: the golden fixture is resolved HERE, independently of
                // mrope_parity (R02), and loaded host-side before any CUDA context.
                const qa01::FixtureResult f =
                    qa01::gate_fixture("vision_weights", "QWENGINE_VISION_GOLDEN");
                if (f.decision == qa01::FixtureDecision::kExecute) {
                    try {
                        golden       = std::make_unique<GoldenFixture>(load_golden(f.path));
                        golden_ready = true;
                    } catch (const std::exception& e) {
                        std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
                        ledger.record("vision_weights", qa01::Outcome::kFailed);
                    }
                } else {
                    ledger.record("vision_weights",
                                  f.decision == qa01::FixtureDecision::kFailedMissing
                                      ? qa01::Outcome::kFailed
                                      : qa01::Outcome::kBlocked);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // EXECUTION PHASE. GPU availability is explicit infrastructure (B-02): a
    // subcase that reached execution on a host with no CUDA device is recorded
    // BLOCKED (exit 2), never silently skipped.
    // -----------------------------------------------------------------------
    std::vector<const char*> pending;
    if (default_dispatch || want("embed_inject")) pending.push_back("embed_inject");
    if (oracle_ready) pending.push_back("mrope_parity");
    const bool run_vision = want("vision_weights") && golden_ready;  // real mode only
    if (run_vision) pending.push_back("vision_weights");

    if (pending.empty()) return ledger.finish("test_vision_mrope");

    int device_count = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count < 1) {
        std::string names;
        for (std::size_t i = 0; i < pending.size(); ++i) {
            if (i != 0) names += ", ";
            names += pending[i];
        }
        std::fprintf(stderr,
                     "BLOCKED(guard): test_vision_mrope — no CUDA device available "
                     "(cudaGetDeviceCount: %s, count=%d); the GPU subcase(s) %s cannot execute "
                     "(explicit BLOCKED, never a silent skip)\n",
                     cudaGetErrorName(dev_err), device_count, names.c_str());
        for (const char* n : pending) ledger.record(n, qa01::Outcome::kBlocked);
        return ledger.finish("test_vision_mrope");
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaStream_t dma_stream = nullptr;
    if (run_vision) CUDA_CHECK(cudaStreamCreate(&dma_stream));

    // Each subcase runs independently (R03 continuation): a failure is recorded
    // for that subcase and the remaining subcases still run and record their own
    // outcome. The failure diagnostic always carries the "FAIL test_vision_mrope"
    // token asserted by the guard selftest.
    if (default_dispatch || want("embed_inject")) {
        try {
            test_embed_inject(stream);
            ledger.record("embed_inject", qa01::Outcome::kExecuted);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
            ledger.record("embed_inject", qa01::Outcome::kFailed);
        }
    }

    if (oracle_ready) {
        try {
            for (const auto& c : oracle->cases) {
                switch (c.kind) {
                    case qa01::kOracleQsaGrid:      run_qsa_grid_case(c, stream);      break;
                    case qa01::kOracleIndexerSplit: run_indexer_split_case(c, stream); break;
                    case qa01::kOracleDecodeDelta:  run_decode_delta_case(c, stream);  break;
                    default:
                        throw std::runtime_error("unknown oracle case kind " +
                                                 std::to_string(c.kind));
                }
            }
            ledger.record("mrope_parity", qa01::Outcome::kExecuted);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
            ledger.record("mrope_parity", qa01::Outcome::kFailed);
        }
    }

    if (run_vision) {
        try {
            const GoldenFixture& g = *golden;
            // Real artifact access happens ONLY here — the single access point
            // (load_vision_artifacts), reached only after every gate and fixture
            // validation passed. Default dispatch structurally never reaches it.
            VisionArtifactBoundary boundary;
            VisionArtifacts artifacts;
            load_vision_artifacts(model_dir, /*mock_mode=*/false, /*fixture_validated=*/true,
                                  &boundary, &artifacts);
            require(boundary.load_calls == 1,
                    "vision artifact loader must be invoked exactly once");
            require(artifacts.weights != nullptr && artifacts.weights->loaded(),
                    "VisionWeights failed to load");
            CublasLtContext cublas;
            VisionRunner runner(*artifacts.weights, cublas, stream, dma_stream);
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
        } catch (const std::exception& e) {
            std::fprintf(stderr, "FAIL test_vision_mrope: %s\n", e.what());
            ledger.record("vision_weights", qa01::Outcome::kFailed);
        }
    }

    if (run_vision) cudaStreamDestroy(dma_stream);
    cudaStreamDestroy(stream);
    return ledger.finish("test_vision_mrope");
}