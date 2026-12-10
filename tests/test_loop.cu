#include "core/arena.h"
#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/linear/linear.h"
#include "kernels/loop/loop_ops.h"
#include "model/loop_weights.h"
#include "model/state.h"
#include "qa01_guards.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::kernels;

// ---------------------------------------------------------------------------
// Independent CPU reference (QA01-R01D D-01/D-02). Every routine below is
// derived from the documented Open-Channel v4 math (RMS-norm / RMS-match /
// workspace-entry / mixer / LoopCD formulas) and NEVER calls the CUDA kernels
// under test, so a kernel reduction or alias defect cannot mask itself.
// ---------------------------------------------------------------------------

float bf16_round(float v) { return __bfloat162float(__float2bfloat16(v)); }

// Finiteness guards used BEFORE any max/error aggregation so a NaN or Inf in a
// kernel output can never slip through a comparison (NaN > x is false). These
// are exercised by a negative control in test_oracle_negative_controls.
bool all_finite(const std::vector<float>& v) {
    for (float f : v) {
        if (!std::isfinite(f)) return false;
    }
    return true;
}
bool all_finite_bf16(const std::vector<__nv_bfloat16>& v) {
    for (__nv_bfloat16 b : v) {
        if (!std::isfinite(__bfloat162float(b))) return false;
    }
    return true;
}

void cpu_rms_norm_1p(const std::vector<float>& x, const std::vector<float>& w1p, int T,
                     std::vector<float>& out) {
    out.resize(x.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const std::size_t off = std::size_t(t) * dims::kStreamHidden + std::size_t(h) * dims::kHidden;
            double s2 = 0.0;
            for (int d = 0; d < dims::kHidden; ++d) {
                double v = x[off + d];
                s2 += v * v;
            }
            const float inv = 1.0f / std::sqrt(float(s2 / dims::kHidden) + dims::kRmsEps);
            for (int d = 0; d < dims::kHidden; ++d) {
                out[off + d] = x[off + d] * inv * w1p[std::size_t(h) * dims::kHidden + d];
            }
        }
    }
}

void cpu_rms_match_stream(std::vector<float>& src, const std::vector<float>& ref, int T) {
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const std::size_t off = std::size_t(t) * dims::kStreamHidden + std::size_t(h) * dims::kHidden;
            double ss = 0.0, sr = 0.0;
            for (int d = 0; d < dims::kHidden; ++d) {
                ss += double(src[off + d]) * double(src[off + d]);
                sr += double(ref[off + d]) * double(ref[off + d]);
            }
            const float scale = std::sqrt(float(sr / dims::kHidden) + dims::kRmsEps) /
                                std::sqrt(float(ss / dims::kHidden) + dims::kRmsEps);
            for (int d = 0; d < dims::kHidden; ++d) src[off + d] *= scale;
        }
    }
}

// Fill a [T][kStreamHidden] residual tensor with DISTINCT magnitude per stream
// and per warp, plus deliberate zero / near-zero blocks and finite extremes.
// The per-warp scaling (warp = (d & 255) >> 5, the warp that owns element d in
// the 256-thread block) makes every block reduction sensitive to each warp's
// contribution, so a corrupted shared-scratch reduction (the R01A WAR hazard)
// cannot accidentally produce a near-correct scalar. Deterministic for a seed.
void gen_residual(int T, unsigned seed, std::vector<float>& out) {
    constexpr int S = dims::kStreamHidden;
    constexpr int H = dims::kHidden;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    out.assign(std::size_t(T) * S, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < dims::kStreams; ++h) {
            const float stream_scale = 1.0f + 0.75f * float(h);  // streams differ: 1.00..3.25
            const bool zero_block = (t == 1 && h == 2);           // all-zero -> exercises eps
            const bool tiny_block = (t == 0 && h == 3);           // near-zero RMS
            for (int d = 0; d < H; ++d) {
                const int warp       = (d & 255) >> 5;            // 0..7 within the block
                const float warp_scale = 1.0f + 0.5f * float(warp);
                float v = u(rng) * stream_scale * warp_scale;
                // Small-magnitude variety. Large finite extremes are NOT injected
                // here: s_prev/anchor feed the bf16 cat (2e-2), where a value of
                // |ns|~8 has a 1-ULP spacing of 0.03125 > 2e-2 and float noise
                // between the FP32 kernel and the double oracle could straddle a
                // bf16 boundary. The finite-extreme requirement is met on the
                // delta path instead (see gen_weights_and_delta), which feeds only
                // the FP32 x_out comparison and never cat.
                if ((d & 63) == 5) v *= 0.01f;
                if (tiny_block) v *= 1e-3f;
                if (zero_block) v = 0.0f;
                out[std::size_t(t) * S + std::size_t(h) * H + d] = v;
            }
        }
    }
}

// Fill the [kStreamHidden] per-stream weight vectors and the [T][S] bf16 delta.
void gen_weights_and_delta(int T, unsigned seed, std::vector<float>& ns1p, std::vector<float>& na1p,
                           std::vector<float>& gs, std::vector<float>& gm,
                           std::vector<__nv_bfloat16>& delta) {
    constexpr int S = dims::kStreamHidden;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> wsmall(-0.05f, 0.05f);
    ns1p.assign(S, 0.0f);
    na1p.assign(S, 0.0f);
    gs.assign(S, 0.0f);
    gm.assign(S, 0.0f);
    for (int j = 0; j < S; ++j) {
        ns1p[j] = 1.0f + wsmall(rng);  // pre-shifted (1 + weight)
        na1p[j] = 1.0f + wsmall(rng);
        gs[j]   = wsmall(rng);
        gm[j]   = wsmall(rng);
    }
    delta.resize(std::size_t(T) * S);
    for (auto& v : delta) v = __float2bfloat16(wsmall(rng));
    // Finite extremes on the delta path: a sparse set of large-magnitude bf16
    // deltas. delta reaches x_out only (FP32 comparison, threshold 2e-5) and
    // never the bf16 cat, so this exercises the finite range (and the kernel's
    // handling of large inputs) without perturbing cat's bf16 rounding.
    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < S; j += 89) {
            delta[std::size_t(t) * S + j] =
                __float2bfloat16(((j / 89) % 2 == 0) ? 900.0f : -900.0f);
        }
    }
}

// Independent reference for the FULL workspace-entry pipeline (prep + finish).
struct WorkspaceEntryOracle {
    std::vector<__nv_bfloat16> cat;  // [T][2S] = [bf16(ns) | bf16(na)]
    std::vector<float> x_out;        // [T][S]
};

void cpu_workspace_entry(const std::vector<float>& anchor, const std::vector<float>& s_prev,
                         const std::vector<float>& ns1p, const std::vector<float>& na1p,
                         const std::vector<float>& gs, const std::vector<float>& gm,
                         const std::vector<__nv_bfloat16>& delta, bool mul_ref, bool delta_rm,
                         int T, WorkspaceEntryOracle& out) {
    constexpr int S = dims::kStreamHidden;
    out.cat.assign(std::size_t(T) * 2 * S, __float2bfloat16(0.0f));
    out.x_out.assign(std::size_t(T) * S, 0.0f);

    std::vector<float> ns, na;
    cpu_rms_norm_1p(s_prev, ns1p, T, ns);  // ns = rms_norm_1p(s_prev, norm_s_1p)
    cpu_rms_norm_1p(anchor, na1p, T, na);  // na = rms_norm_1p(anchor, norm_a_1p)

    std::vector<float> s_hat = ns;
    if (mul_ref) {
        // s_hat = ns * rms(anchor)
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < dims::kStreams; ++h) {
                const std::size_t off = std::size_t(t) * S + std::size_t(h) * dims::kHidden;
                double sa = 0.0;
                for (int d = 0; d < dims::kHidden; ++d) {
                    sa += double(anchor[off + d]) * anchor[off + d];
                }
                const float ra = std::sqrt(float(sa / dims::kHidden) + dims::kRmsEps);
                for (int d = 0; d < dims::kHidden; ++d) s_hat[off + d] *= ra;
            }
        }
    } else {
        cpu_rms_match_stream(s_hat, anchor, T);  // s_hat = rms_match(ns, anchor)
    }

    std::vector<float> d_ref(std::size_t(T) * S);
    for (std::size_t i = 0; i < d_ref.size(); ++i) d_ref[i] = __bfloat162float(delta[i]);
    if (delta_rm) cpu_rms_match_stream(d_ref, anchor, T);  // d = rms_match(delta, anchor)

    for (int t = 0; t < T; ++t) {
        for (int j = 0; j < S; ++j) {
            const std::size_t ti = std::size_t(t) * S + j;
            out.cat[std::size_t(t) * 2 * S + j]     = __float2bfloat16(ns[ti]);
            out.cat[std::size_t(t) * 2 * S + S + j] = __float2bfloat16(na[ti]);
            const float mixed = anchor[ti] + gs[j] * (s_hat[ti] - anchor[ti]);
            out.x_out[ti] = mixed + gm[j] * d_ref[ti];
        }
    }
}

// ---------------------------------------------------------------------------
// D-01: workspace_entry prep/finish vs the independent oracle.
// Covers all mul_ref_rms x delta_rms_match combinations, T = 1..8 (incl. the
// 1/4/5/8 required values and tails), distinct per-warp/stream magnitude,
// zero/near-zero RMS and finite extremes. Explicit finiteness checks run
// BEFORE max aggregation. The finish kernel is exercised in BOTH contract
// modes: exact in-place (x_out aliases mixed_f32, as production does) and
// fully disjoint; the two must agree bit-for-bit. thresholds unchanged:
// max_cat <= 2e-2, max_out <= 2e-5.
// ---------------------------------------------------------------------------
void test_workspace_entry(cudaStream_t s) {
    constexpr int S = dims::kStreamHidden;
    const std::vector<int> T_values = {1, 2, 3, 4, 5, 6, 7, 8};

    for (int T : T_values) {
        std::vector<float> h_anchor, h_sprev, h_ns1p, h_na1p, h_gs, h_gm;
        std::vector<__nv_bfloat16> h_delta;
        gen_residual(T, 1000u + unsigned(T), h_anchor);
        gen_residual(T, 2000u + unsigned(T), h_sprev);
        gen_weights_and_delta(T, 3000u + unsigned(T), h_ns1p, h_na1p, h_gs, h_gm, h_delta);

        DeviceBuffer d_a(std::size_t(T) * S * 4), d_s(std::size_t(T) * S * 4), d_ns1p(S * 4),
            d_na1p(S * 4), d_gs(S * 4), d_gm(S * 4), d_cat(std::size_t(T) * 2 * S * 2),
            d_delta(std::size_t(T) * S * 2), d_mixed(std::size_t(T) * S * 4),
            d_out(std::size_t(T) * S * 4);
        CUDA_CHECK(cudaMemcpy(d_a.p, h_anchor.data(), d_a.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_s.p, h_sprev.data(), d_s.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ns1p.p, h_ns1p.data(), d_ns1p.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_na1p.p, h_na1p.data(), d_na1p.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gs.p, h_gs.data(), d_gs.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gm.p, h_gm.data(), d_gm.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta.data(), d_delta.bytes, cudaMemcpyHostToDevice));

        for (bool mul_ref : {false, true}) {
            for (bool delta_rm : {false, true}) {
                WorkspaceEntryOracle orc;
                cpu_workspace_entry(h_anchor, h_sprev, h_ns1p, h_na1p, h_gs, h_gm, h_delta,
                                    mul_ref, delta_rm, T, orc);

                // --- Mode A: exact in-place (x_out aliases mixed_f32) --------
                loop_workspace_entry_prep(static_cast<const float*>(d_a.p),
                                          static_cast<const float*>(d_s.p),
                                          static_cast<const float*>(d_ns1p.p),
                                          static_cast<const float*>(d_na1p.p),
                                          static_cast<const float*>(d_gs.p), mul_ref, T,
                                          static_cast<__nv_bfloat16*>(d_cat.p),
                                          static_cast<float*>(d_mixed.p), s);
                loop_workspace_entry_finish(static_cast<const float*>(d_a.p),
                                            static_cast<const float*>(d_mixed.p),
                                            static_cast<const __nv_bfloat16*>(d_delta.p),
                                            static_cast<const float*>(d_gm.p), delta_rm, T,
                                            static_cast<float*>(d_mixed.p), s);
                CUDA_CHECK(cudaStreamSynchronize(s));

                std::vector<__nv_bfloat16> got_cat(std::size_t(T) * 2 * S);
                std::vector<float> got_inplace(std::size_t(T) * S);
                CUDA_CHECK(cudaMemcpy(got_cat.data(), d_cat.p, d_cat.bytes, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(got_inplace.data(), d_mixed.p, d_mixed.bytes, cudaMemcpyDeviceToHost));

                // Explicit finiteness check BEFORE any max aggregation.
                if (!all_finite_bf16(got_cat) || !all_finite(got_inplace)) {
                    std::fprintf(stderr,
                                 "FAIL workspace_entry (T=%d mul_ref=%d delta_rm=%d, in-place): "
                                 "non-finite kernel output\n",
                                 T, int(mul_ref), int(delta_rm));
                    std::exit(1);
                }

                float max_cat = 0.0f;
                for (int t = 0; t < T; ++t) {
                    for (int j = 0; j < S; ++j) {
                        const float c0 = std::abs(__bfloat162float(got_cat[std::size_t(t) * 2 * S + j]) -
                                                  __bfloat162float(orc.cat[std::size_t(t) * 2 * S + j]));
                        const float c1 = std::abs(__bfloat162float(got_cat[std::size_t(t) * 2 * S + S + j]) -
                                                  __bfloat162float(orc.cat[std::size_t(t) * 2 * S + S + j]));
                        max_cat = std::max(max_cat, std::max(c0, c1));
                    }
                }
                float max_out_a = 0.0f;
                for (std::size_t i = 0; i < got_inplace.size(); ++i) {
                    max_out_a = std::max(max_out_a, std::abs(got_inplace[i] - orc.x_out[i]));
                }
                if (max_cat > 2e-2f || max_out_a > 2e-5f) {
                    std::fprintf(stderr,
                                 "FAIL workspace_entry in-place (T=%d mul_ref=%d delta_rm=%d): "
                                 "max_cat=%g max_out=%g\n",
                                 T, int(mul_ref), int(delta_rm), max_cat, max_out_a);
                    std::exit(1);
                }

                // --- Mode B: fully disjoint (x_out is a separate buffer) -----
                loop_workspace_entry_prep(static_cast<const float*>(d_a.p),
                                          static_cast<const float*>(d_s.p),
                                          static_cast<const float*>(d_ns1p.p),
                                          static_cast<const float*>(d_na1p.p),
                                          static_cast<const float*>(d_gs.p), mul_ref, T,
                                          static_cast<__nv_bfloat16*>(d_cat.p),
                                          static_cast<float*>(d_mixed.p), s);
                loop_workspace_entry_finish(static_cast<const float*>(d_a.p),
                                            static_cast<const float*>(d_mixed.p),
                                            static_cast<const __nv_bfloat16*>(d_delta.p),
                                            static_cast<const float*>(d_gm.p), delta_rm, T,
                                            static_cast<float*>(d_out.p), s);
                CUDA_CHECK(cudaStreamSynchronize(s));

                std::vector<float> got_disjoint(std::size_t(T) * S);
                CUDA_CHECK(cudaMemcpy(got_disjoint.data(), d_out.p, d_out.bytes, cudaMemcpyDeviceToHost));
                if (!all_finite(got_disjoint)) {
                    std::fprintf(stderr,
                                 "FAIL workspace_entry (T=%d mul_ref=%d delta_rm=%d, disjoint): "
                                 "non-finite kernel output\n",
                                 T, int(mul_ref), int(delta_rm));
                    std::exit(1);
                }
                float max_out_b = 0.0f;
                for (std::size_t i = 0; i < got_disjoint.size(); ++i) {
                    max_out_b = std::max(max_out_b, std::abs(got_disjoint[i] - orc.x_out[i]));
                }
                if (max_out_b > 2e-5f) {
                    std::fprintf(stderr,
                                 "FAIL workspace_entry disjoint (T=%d mul_ref=%d delta_rm=%d): "
                                 "max_out=%g\n",
                                 T, int(mul_ref), int(delta_rm), max_out_b);
                    std::exit(1);
                }
                // Alias contract: exact in-place and disjoint must be identical.
                for (std::size_t i = 0; i < got_disjoint.size(); ++i) {
                    if (got_disjoint[i] != got_inplace[i]) {
                        std::fprintf(stderr,
                                     "FAIL workspace_entry alias (T=%d mul_ref=%d delta_rm=%d): "
                                     "in-place != disjoint at %zu (%g vs %g)\n",
                                     T, int(mul_ref), int(delta_rm), i, got_inplace[i], got_disjoint[i]);
                        std::exit(1);
                    }
                }
            }
        }

        // --- Zero-token no-op (tokens <= 0 must not launch or corrupt) -------
        {
            std::vector<float> sentinel(std::size_t(T) * S, std::numeric_limits<float>::quiet_NaN());
            CUDA_CHECK(cudaMemcpy(d_mixed.p, sentinel.data(), d_mixed.bytes, cudaMemcpyHostToDevice));
            loop_workspace_entry_prep(static_cast<const float*>(d_a.p), static_cast<const float*>(d_s.p),
                                      static_cast<const float*>(d_ns1p.p),
                                      static_cast<const float*>(d_na1p.p),
                                      static_cast<const float*>(d_gs.p), true, /*tokens=*/0,
                                      static_cast<__nv_bfloat16*>(d_cat.p),
                                      static_cast<float*>(d_mixed.p), s);
            loop_workspace_entry_finish(static_cast<const float*>(d_a.p),
                                        static_cast<const float*>(d_mixed.p),
                                        static_cast<const __nv_bfloat16*>(d_delta.p),
                                        static_cast<const float*>(d_gm.p), true, /*tokens=*/0,
                                        static_cast<float*>(d_mixed.p), s);
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<float> after(std::size_t(T) * S);
            CUDA_CHECK(cudaMemcpy(after.data(), d_mixed.p, d_mixed.bytes, cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < after.size(); ++i) {
                if (!std::isnan(after[i])) {  // sentinel NaN must survive a no-op
                    std::fprintf(stderr,
                                 "FAIL workspace_entry zero-token no-op (T=%d): buffer modified at %zu\n",
                                 T, i);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("PASS test_workspace_entry\n");
}

// ---------------------------------------------------------------------------
// D-02: production loop_mixer_norm / loop_mixer_finish and loop_cd_hidden
// (global + per-stream) vs the independent reference. omega = 0 / positive /
// negative, delta match in both directions, distinct per-warp/stream data,
// repeated shared reductions, and the in-place (identical) vs disjoint (s_ref)
// buffer contract. omega == 0 must be an EXACT no-op. thresholds unchanged.
// ---------------------------------------------------------------------------
void test_mixer_and_cd(cudaStream_t s) {
    constexpr int S = dims::kStreamHidden;
    const std::vector<int> T_values = {1, 4, 5, 8};

    for (int T : T_values) {
        std::vector<float> h_x, h_m, h_nw, h_dk, h_gm;
        std::vector<__nv_bfloat16> h_delta;
        gen_residual(T, 4000u + unsigned(T), h_x);
        gen_residual(T, 5000u + unsigned(T), h_m);
        {
            std::mt19937 rng(6000u + unsigned(T));
            std::uniform_real_distribution<float> wsmall(-0.02f, 0.02f);
            h_nw.assign(S, 0.0f);
            h_dk.assign(S, 0.0f);
            h_gm.assign(S, 0.0f);
            for (int j = 0; j < S; ++j) {
                h_nw[j] = 1.0f + wsmall(rng);  // norm_1p (pre-shifted)
                h_dk[j] = 1.0f + wsmall(rng);  // one_plus_dkappa_eff ~ 1
                h_gm[j] = wsmall(rng);         // gamma_eff small
            }
            h_delta.resize(std::size_t(T) * S);
            for (auto& v : h_delta) v = __float2bfloat16(wsmall(rng));
        }

        DeviceBuffer d_x(std::size_t(T) * S * 4), d_m(std::size_t(T) * S * 4), d_nw(S * 4),
            d_dk(S * 4), d_gm(S * 4), d_u(std::size_t(T) * S * 2), d_delta(std::size_t(T) * S * 2);
        CUDA_CHECK(cudaMemcpy(d_m.p, h_m.data(), d_m.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw.p, h_nw.data(), d_nw.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_dk.p, h_dk.data(), d_dk.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gm.p, h_gm.data(), d_gm.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_delta.p, h_delta.data(), d_delta.bytes, cudaMemcpyHostToDevice));

        // --- mixer_norm -----------------------------------------------------
        loop_mixer_norm(static_cast<const float*>(d_m.p), static_cast<const float*>(d_nw.p), T,
                        static_cast<__nv_bfloat16*>(d_u.p), s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> u_ref;
        cpu_rms_norm_1p(h_m, h_nw, T, u_ref);
        std::vector<__nv_bfloat16> got_u(std::size_t(T) * S);
        CUDA_CHECK(cudaMemcpy(got_u.data(), d_u.p, d_u.bytes, cudaMemcpyDeviceToHost));
        if (!all_finite_bf16(got_u)) {
            std::fprintf(stderr, "FAIL mixer_norm (T=%d): non-finite output\n", T);
            std::exit(1);
        }
        float max_u = 0.0f;
        for (std::size_t i = 0; i < got_u.size(); ++i) {
            max_u = std::max(max_u, std::abs(__bfloat162float(got_u[i]) - bf16_round(u_ref[i])));
        }
        if (max_u > 2e-2f) {
            std::fprintf(stderr, "FAIL mixer_norm (T=%d): max_u=%g\n", T, max_u);
            std::exit(1);
        }

        // --- mixer_finish (in-place), delta match both, repeated reductions --
        for (bool delta_rm : {false, true}) {
            for (int rep = 0; rep < 4; ++rep) {  // repeated shared reductions
                CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
                loop_mixer_finish(static_cast<float*>(d_x.p),
                                  static_cast<const __nv_bfloat16*>(d_delta.p),
                                  static_cast<const float*>(d_dk.p), static_cast<const float*>(d_gm.p),
                                  delta_rm, T, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<float> got_x(std::size_t(T) * S);
                CUDA_CHECK(cudaMemcpy(got_x.data(), d_x.p, d_x.bytes, cudaMemcpyDeviceToHost));
                if (!all_finite(got_x)) {
                    std::fprintf(stderr, "FAIL mixer_finish (T=%d delta_rm=%d rep=%d): non-finite\n",
                                 T, int(delta_rm), rep);
                    std::exit(1);
                }
                std::vector<float> d_ref(std::size_t(T) * S);
                for (std::size_t i = 0; i < d_ref.size(); ++i) d_ref[i] = __bfloat162float(h_delta[i]);
                if (delta_rm) cpu_rms_match_stream(d_ref, h_x, T);
                float max_e = 0.0f;
                for (int t = 0; t < T; ++t) {
                    for (int j = 0; j < S; ++j) {
                        const float ref = h_dk[j] * h_x[std::size_t(t) * S + j] +
                                          h_gm[j] * d_ref[std::size_t(t) * S + j];
                        max_e = std::max(max_e, std::abs(got_x[std::size_t(t) * S + j] - ref));
                    }
                }
                if (max_e > 2e-5f) {
                    std::fprintf(stderr, "FAIL mixer_finish (T=%d delta_rm=%d rep=%d): max_e=%g\n",
                                 T, int(delta_rm), rep, max_e);
                    std::exit(1);
                }
            }
        }

        // --- LoopCD-Hidden: omega = 0 / + / -, global + per-stream ----------
        const std::vector<float> omegas = {0.0f, 0.15f, -0.15f};
        for (bool global_rms : {false, true}) {
            for (float omega : omegas) {
                CUDA_CHECK(cudaMemcpy(d_x.p, h_x.data(), d_x.bytes, cudaMemcpyHostToDevice));
                loop_cd_hidden(static_cast<float*>(d_x.p), static_cast<const float*>(d_m.p), omega,
                               global_rms, T, s);
                CUDA_CHECK(cudaStreamSynchronize(s));
                std::vector<float> got_cd(std::size_t(T) * S);
                CUDA_CHECK(cudaMemcpy(got_cd.data(), d_x.p, d_x.bytes, cudaMemcpyDeviceToHost));

                if (omega == 0.0f) {
                    // Exact no-op: launcher returns before launching; buffer unchanged.
                    for (std::size_t i = 0; i < got_cd.size(); ++i) {
                        if (got_cd[i] != h_x[i]) {
                            std::fprintf(stderr,
                                         "FAIL loop_cd omega=0 (T=%d global=%d): not a no-op at %zu "
                                         "(%g vs %g)\n",
                                         T, int(global_rms), i, got_cd[i], h_x[i]);
                            std::exit(1);
                        }
                    }
                    continue;
                }

                if (!all_finite(got_cd)) {
                    std::fprintf(stderr, "FAIL loop_cd (T=%d global=%d omega=%g): non-finite\n",
                                 T, int(global_rms), omega);
                    std::exit(1);
                }
                std::vector<float> ref_cd(std::size_t(T) * S);
                for (std::size_t i = 0; i < ref_cd.size(); ++i) {
                    ref_cd[i] = h_x[i] + omega * (h_x[i] - h_m[i]);
                }
                if (!global_rms) {
                    cpu_rms_match_stream(ref_cd, h_x, T);
                } else {
                    for (int t = 0; t < T; ++t) {
                        double sm = 0.0, sr = 0.0;
                        for (int j = 0; j < S; ++j) {
                            sm += double(h_x[std::size_t(t) * S + j]) * h_x[std::size_t(t) * S + j];
                            sr += double(ref_cd[std::size_t(t) * S + j]) * ref_cd[std::size_t(t) * S + j];
                        }
                        const float sc = std::sqrt(float(sm / S) + dims::kRmsEps) /
                                         std::sqrt(float(sr / S) + dims::kRmsEps);
                        for (int j = 0; j < S; ++j) ref_cd[std::size_t(t) * S + j] *= sc;
                    }
                }
                float max_cd = 0.0f;
                for (std::size_t i = 0; i < got_cd.size(); ++i) {
                    max_cd = std::max(max_cd, std::abs(got_cd[i] - ref_cd[i]));
                }
                if (max_cd > 2e-5f) {
                    std::fprintf(stderr, "FAIL loop_cd (T=%d global=%d omega=%g): max_cd=%g\n",
                                 T, int(global_rms), omega, max_cd);
                    std::exit(1);
                }
            }
        }
    }
    std::printf("PASS test_mixer_and_cd\n");
}

// ---------------------------------------------------------------------------
// D-04 negative control (host-only, no CUDA): prove the finiteness guard used
// before max aggregation actually rejects NaN/Inf (is not dead code), and that
// the independent oracle stays finite (eps-guarded) for an all-zero / zero-RMS
// input rather than manufacturing NaN/Inf of its own.
// ---------------------------------------------------------------------------
void test_oracle_negative_controls() {
    const std::vector<float> finite_v{1.0f, -2.5f, 0.0f, 3.25f, 1e-30f, 1e30f};
    if (!all_finite(finite_v)) {
        std::fprintf(stderr, "FAIL oracle_negative: finite vector rejected\n");
        std::exit(1);
    }
    const std::vector<float> nan_v{1.0f, std::nanf(""), 2.0f};
    if (all_finite(nan_v)) {
        std::fprintf(stderr, "FAIL oracle_negative: NaN accepted by finiteness guard\n");
        std::exit(1);
    }
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> inf_v{1.0f, inf, -inf, 2.0f};
    if (all_finite(inf_v)) {
        std::fprintf(stderr, "FAIL oracle_negative: Inf accepted by finiteness guard\n");
        std::exit(1);
    }

    // Zero / zero-RMS input must yield a finite (all-zero) reference, never NaN.
    const int T = 2;
    constexpr int S = dims::kStreamHidden;
    std::vector<float> z(std::size_t(T) * S, 0.0f);
    std::vector<float> w(S, 1.0f);
    std::vector<float> zgs(S, 0.0f), zgm(S, 0.0f);
    std::vector<__nv_bfloat16> zdelta(std::size_t(T) * S, __float2bfloat16(0.0f));
    WorkspaceEntryOracle orc;
    cpu_workspace_entry(z, z, w, w, zgs, zgm, zdelta, /*mul_ref=*/true, /*delta_rm=*/true, T, orc);
    if (!all_finite(orc.x_out) || !all_finite_bf16(orc.cat)) {
        std::fprintf(stderr, "FAIL oracle_negative: zero-input oracle produced a non-finite reference\n");
        std::exit(1);
    }
    std::printf("PASS test_oracle_negative_controls\n");
}

void test_state_multi_pass(cudaStream_t s) {
    model::StateOptions opt;
    opt.max_context     = 256;
    opt.kv_format       = QsaKvFormat::K8V8;
    opt.has_mtp         = true;
    opt.has_dflash      = false;
    opt.loop_passes     = 3;
    opt.loop_core_start = 12;
    opt.loop_core_end   = 28;
    model::ModelState st(opt);
    st.reset(s);
    if (st.num_loop_passes() != 3) {
        std::fprintf(stderr, "FAIL state num_loop_passes\n");
        std::exit(1);
    }
    // Check QSA cache indices are unique across pass 0, 1, 2 for core QSA layers 15, 19, 23, 27.
    if (st.qsa_cache_index(15, 0) != 3 || st.qsa_cache_index(27, 0) != 6 ||
        st.qsa_cache_index(15, 1) != 11 || st.qsa_cache_index(27, 1) != 14 ||
        st.qsa_cache_index(15, 2) != 15 || st.qsa_cache_index(27, 2) != 18) {
        std::fprintf(stderr, "FAIL state qsa_cache_index mapping\n");
        std::exit(1);
    }
    // Verify GDN recurrent/conv pointers differ per pass.
    if (st.gdn_recurrent(9, 0) == st.gdn_recurrent(9, 1) ||
        st.gdn_recurrent(9, 1) == st.gdn_recurrent(9, 2)) {
        std::fprintf(stderr, "FAIL state GDN recurrent pointer aliasing across passes\n");
        std::exit(1);
    }
    std::printf("PASS test_state_multi_pass\n");
}

// FINAL_LIVE subcase: loads the REAL loop-adapter safetensors sidecars. The
// adapter directory comes only from QWENGINE_LOOP_ADAPTER_DIR and is gated by
// qa01_guards.h (explicit --subcase selection required; no hardcoded developer
// path; refused without the FINAL_LIVE allow flag). Provided-but-missing
// sidecars are a hard failure, never a skip.
// This subcase owns its CUDA stream, created only AFTER the sidecar check
// passes, so every guard/fixture failure path stays host-only (no CUDA
// context is ever created for a refused or misconfigured request). Failures
// throw so main can report them through the outcome ledger (QA01-R01A/R03).
void test_loop_weights_real(const std::string& adapter_dir_str) {
    const std::filesystem::path adapter_dir = adapter_dir_str;
    // Instrumented boundary (QA01-R01A): entering real artifact access. The
    // guard selftest asserts its absence under a contaminated environment for
    // default (PRE_LIVE) invocations, and its presence for explicitly
    // authorized FINAL_LIVE selections.
    qa01::note_boundary("loop_weights_real", "QWENGINE_LOOP_ADAPTER_DIR", adapter_dir_str);
    const std::filesystem::path mlx   = adapter_dir / "mlx/default_t3/loop_adapter_mlx.safetensors";
    const std::filesystem::path sushi = adapter_dir / "sushi/default_t3/loop_adapter_mlx.safetensors";
    if (!std::filesystem::exists(mlx) || !std::filesystem::exists(sushi)) {
        throw std::runtime_error(
            "loop adapter sidecars missing under " + adapter_dir_str +
            " (expected mlx/default_t3/ and sushi/default_t3/ loop_adapter_mlx.safetensors)");
    }
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    auto w_mlx   = model::LoopWeights::load(adapter_dir / "mlx/default_t3", s);
    auto w_sushi = model::LoopWeights::load(adapter_dir / "sushi/default_t3", s);
    if (!w_mlx.loaded() || !w_sushi.loaded() || w_mlx.num_passes() != 3 ||
        w_mlx.config().entry_rank != 128 || !w_mlx.mixer_for_layer(15) ||
        !w_mlx.mixer_for_layer(27) || w_mlx.mixer_for_layer(14) != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(s));
        throw std::runtime_error("LoopWeights load metadata invalid for the provided adapter dir");
    }
    // Check pre-folded gm_eff matches between mlx (gm_tanh) and sushi (folded gm).
    std::vector<float> a(dims::kStreamHidden), b(dims::kStreamHidden);
    CUDA_CHECK(cudaMemcpy(a.data(), w_mlx.entry_pass(1).gm_eff, a.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b.data(), w_sushi.entry_pass(1).gm_eff, b.size() * 4, cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) max_diff = std::max(max_diff, std::abs(a[i] - b[i]));
    CUDA_CHECK(cudaStreamDestroy(s));
    if (max_diff > 1e-6f) {
        throw std::runtime_error("mlx vs sushi gm_eff mismatch: " + std::to_string(max_diff));
    }
    std::printf("PASS test_loop_weights_real_sidecar (mlx == sushi max_diff=%g)\n", max_diff);
}

}  // namespace

int main(int argc, char** argv) {
    static const std::vector<qa01::Subcase> kSubcases = {
        {"workspace_entry", qa01::Phase::kPreLive,
         "synthetic loop workspace entry prep/finish vs CPU RMS oracle (D-01: all flags, T tails, "
         "distinct warp/stream magnitude, zero/near-zero RMS, finite extremes, in-place+disjoint)"},
        {"mixer_cd", qa01::Phase::kPreLive,
         "synthetic mixer + LoopCD-Hidden global/per-stream RMS vs CPU reference (D-02: omega 0/±, "
         "delta match both, repeated reductions, in-place+disjoint)"},
        {"oracle_negative", qa01::Phase::kPreLive,
         "host-only negative control: finiteness guard rejects NaN/Inf; zero-RMS oracle stays finite"},
        {"state_multi_pass", qa01::Phase::kPreLive,
         "multi-pass ModelState QSA cache index / GDN pointer layout checks"},
        {"loop_weights_real", qa01::Phase::kFinalLive,
         "real loop-adapter safetensors sidecars (mlx vs sushi gm_eff parity); FINAL_LIVE: "
         "explicit --subcase + QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_LOOP_ADAPTER_DIR"},
    };
    const std::string sel = qa01::select_subcase(argc, argv, kSubcases);
    // QA01-R01A (review finding R01): default dispatch is structurally
    // PRE_LIVE-only. FINAL_LIVE subcases are reachable ONLY through explicit
    // --subcase selection; default dispatch never calls gate_final_live and
    // never reads the artifact env var, so a contaminated environment cannot
    // cause a PRE_LIVE invocation to reach a real artifact loader.
    const bool default_dispatch = sel.empty();
    const auto want     = [&](const char* n) { return sel == n; };
    const auto want_pre = [&](const char* n) { return default_dispatch || sel == n; };

    qa01::OutcomeLedger ledger;
    if (default_dispatch) qa01::note_structural_deferrals(kSubcases, &ledger);

    try {
        // Gate the FINAL_LIVE subcase BEFORE creating any CUDA context: the
        // defer/refuse/block paths are host-only and can never open a real
        // artifact during pre-live.
        std::string adapter_dir;
        if (want("loop_weights_real")) {
            const qa01::GateResult g =
                qa01::gate_final_live("loop_weights_real", "QWENGINE_LOOP_ADAPTER_DIR");
            if (g.decision == qa01::GateDecision::kRefused ||
                g.decision == qa01::GateDecision::kClosed) {
                // kRefused: fail-closed (artifact path without the allow flag).
                // kClosed (QA01-R01C-A / C-10a): allow flag + path is env-only
                // authorization; real execution stays CLOSED until the freeze
                // contract (C-07 / C-B) — the gate printed the QA01-FINAL-CLOSED
                // diagnostic. Either way: no artifact open, never PASS.
                ledger.record("loop_weights_real", qa01::Outcome::kFailed);
                return ledger.finish("test_loop");
            }
            if (g.decision != qa01::GateDecision::kExecute) {
                ledger.record("loop_weights_real",
                              g.decision == qa01::GateDecision::kDeferredLive
                                  ? qa01::Outcome::kDeferredLive
                                  : qa01::Outcome::kBlocked);
                return ledger.finish("test_loop");
            }
            // kExecute: DORMANT since QA01-R01C-A — the gate returns kClosed
            // for allow+path; this is the documented re-wiring point for the
            // freeze authorization contract (C-07 / C-B). Unreachable until then.
            adapter_dir = g.path;
        }

        // The host-only negative control (D-04) runs before any CUDA context.
        if (want_pre("oracle_negative")) {
            test_oracle_negative_controls();
            ledger.record("oracle_negative", qa01::Outcome::kExecuted);
        }

        const bool run_pre = want_pre("workspace_entry") || want_pre("mixer_cd") ||
                             want_pre("state_multi_pass");
        cudaStream_t s = nullptr;
        if (run_pre) CUDA_CHECK(cudaStreamCreate(&s));
        if (want_pre("workspace_entry")) {
            test_workspace_entry(s);
            ledger.record("workspace_entry", qa01::Outcome::kExecuted);
        }
        if (want_pre("mixer_cd")) {
            test_mixer_and_cd(s);
            ledger.record("mixer_cd", qa01::Outcome::kExecuted);
        }
        if (want_pre("state_multi_pass")) {
            test_state_multi_pass(s);
            ledger.record("state_multi_pass", qa01::Outcome::kExecuted);
        }
        if (run_pre) CUDA_CHECK(cudaStreamDestroy(s));
        // The FINAL_LIVE subcase owns its stream (created only after its
        // sidecar check passes), so every guard refusal path stays host-only.
        if (!adapter_dir.empty()) {
            test_loop_weights_real(adapter_dir);
            ledger.record("loop_weights_real", qa01::Outcome::kExecuted);
        }
        return ledger.finish("test_loop");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL test_loop: %s\n", e.what());
        return 1;
    }
}