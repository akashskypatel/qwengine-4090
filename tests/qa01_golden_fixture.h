// QA01-R01B-R02 (review findings B-R02-02/B-R02-03; requirements B2-02/B2-03):
// bounded, host-only, TYPED validation of the legacy vision golden fixture,
// plus the shared injected host-mock boundary used by the PRE_LIVE mock
// subcase. The pre-R02 load_golden read counts/dimensions from the raw header
// and resized seven vectors BEFORE checking header completeness, file length,
// caps or shape relationships, and the mock path validated the alternate QWMO
// format while passing `fixture_validated=true` as a literal. This header is
// the ONE pure-host fixture resolution/validation routine shared by:
//
//   * the vision_weights REAL path (FINAL_LIVE — the validated fixture is
//     handed to the encoder runner only after every check below passed), and
//   * the vision_fixture_mock PRE_LIVE subcase (the validated fixture is
//     handed to an INJECTED host mock callback — never a real loader), and
//   * the host-only oracle/golden test binary (tests/qa01_oracle_host_test).
//
// Design rules (same discipline as tests/qa01_mrope_oracle.h):
//   * PURE HOST: no CUDA, no model, no kernel includes. Validation completes
//     before any CUDA context, stream, device buffer or artifact loader.
//   * BOUNDED MEMORY: the file is capped at kMaxFileBytes up front; every
//     allocation size is computed ONLY from fields that passed their bound
//     checks, and every payload read is checked against the remaining file
//     size first. The exact payload size is verified against the file size
//     (truncated AND trailing bytes are both rejected) BEFORE allocation.
//   * TYPED RESULT (B-R02-02): validate_golden_fixture returns a
//     GoldenValidation {ok, error, fixture} — a typed validation result, NOT
//     a caller-supplied boolean. Callers branch on the typed result; the
//     artifact boundary receives the validated fixture object, so there is
//     no boolean a caller can forget to set.
//   * FAIL-CLOSED: every rejected input class carries an explicit, grep-able
//     diagnostic (truncated header / bounded dimension / grid product /
//     merge mismatch / odd grid / rotary_dim / rope_delta / trailing bytes /
//     truncated payload / non-finite ...).
//
// Legacy golden schema (little-endian; the format the FINAL_LIVE vision
// runner consumes — image+video ViT encode vs golden tensors):
//
//   Header (52 bytes):
//     u32 img_patches_n, img_merged_n, img_t, img_h, img_w,
//     vid_patches_n, vid_merged_n, vid_t, vid_h, vid_w, seq_len, rotary_dim
//     i32 rope_delta
//   Payload (exact size, in this order):
//     img_patches  u16[img_patches_n * 1536]   (bf16 patch rows)
//     img_merged   u16[img_merged_n  * 2048]   (bf16 merged rows)
//     vid_patches  u16[vid_patches_n * 1536]
//     vid_merged   u16[vid_merged_n  * 2048]
//     pos3d        i32[3 * seq_len]            (axis-major MRoPE coordinates)
//     mrope_cos    f32[seq_len * rotary_dim]
//     mrope_sin    f32[seq_len * rotary_dim]
//
// Documented shape contract (B2-02):
//   * every count/dimension is a bounded positive value;
//   * t*h*w == patch count per modality (overflow-checked: each extent is
//     bounded by kMaxGridDim BEFORE the product is formed);
//   * patch count % kMergeUnit == 0 and merged count == patches / kMergeUnit
//     (the 2x2 spatial patch merge);
//   * the spatial grid dims are even (a 2x2 spatial merge tiles h/w only);
//   * rotary_dim == 64 (the documented vision rotary dimension) and
//     |rope_delta| < 2^24, checked by widening to int64 before any negation
//     (the INT32_MIN rule from B-R02-01);
//   * the file ends exactly at the last payload byte;
//   * every bf16 value is finite, every pos3d value is in [0, 2^24) and every
//     mrope cos/sin value is finite with |v| <= 1 + 1e-5 — all checked before
//     the fixture is handed to any GPU code or loader.
#pragma once

#include "qa01_mrope_oracle.h"  // reuse the bounded LeReader + position domain constants

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qa01 {

struct GoldenFixture {
    static constexpr std::uint32_t kPatchRowU16  = 1536;        // bf16 values per patch row
    static constexpr std::uint32_t kMergedRowU16 = 2048;        // bf16 values per merged row
    static constexpr std::uint32_t kMergeUnit    = 4;           // 2x2 spatial patch merge
    static constexpr std::uint32_t kRotaryDim    = 64;          // documented vision rotary dim
    static constexpr std::uint32_t kHeaderBytes  = 52;          // 12 u32 + 1 i32
    static constexpr std::uint32_t kMaxGridDim   = 1024;        // bounded per-axis extent
    static constexpr std::uint32_t kMaxPatches   = 1u << 20;    // bounded patch count
    static constexpr std::uint32_t kMaxSeqLen    = 1u << 20;    // bounded sequence length
    static constexpr std::uint64_t kMaxFileBytes = 64ULL << 20; // bounded file (matches oracle cap)
    static constexpr std::int64_t  kMaxPosition  = 1LL << 24;   // documented position domain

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
    std::vector<std::int32_t> pos3d;      // [3][seq_len], axis-major
    std::vector<float> mrope_cos;         // [seq_len][rotary_dim]
    std::vector<float> mrope_sin;         // [seq_len][rotary_dim]
};

// TYPED validation result (B-R02-02): ok + diagnostic + the fully validated
// fixture. A caller never supplies or interprets a bare "validated" boolean;
// it branches on the typed result and forwards the validated fixture object.
struct GoldenValidation {
    bool ok = false;
    std::string error;      // non-empty iff !ok (explicit grep-able diagnostic)
    GoldenFixture fixture;  // populated iff ok
};

namespace golden_detail {

// A bf16 bit pattern is non-finite iff its exponent field is all-ones
// (0x7F80): mantissa 0 => +/-Inf, mantissa != 0 => NaN.
inline bool bf16_bits_finite(std::uint16_t v) { return (v & 0x7F80u) != 0x7F80u; }

// The internal throwing validator. Every rejected class throws
// std::runtime_error with an explicit diagnostic; the public
// validate_golden_fixture wraps it into the typed result.
inline GoldenFixture validate_golden_throwing(const std::string& path) {
    using G = GoldenFixture;

    std::error_code ec;
    const std::uintmax_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("cannot stat golden fixture: " + path + " (" + ec.message() +
                                 ")");
    }
    if (file_size > G::kMaxFileBytes) {
        throw std::runtime_error("oversized golden fixture: " + path + " is " +
                                 std::to_string(file_size) + " bytes, exceeding the " +
                                 std::to_string(G::kMaxFileBytes) +
                                 " byte documented cap (bounded memory)");
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open golden fixture: " + path);
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(file_size));
    if (!buf.empty() &&
        !f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
        throw std::runtime_error("truncated golden fixture: cannot read " + path);
    }

    // ---- header: complete before anything is trusted ----------------------
    if (buf.size() < G::kHeaderBytes) {
        throw std::runtime_error("truncated golden header: " + path + " carries " +
                                 std::to_string(buf.size()) + " bytes, the legacy header needs " +
                                 std::to_string(G::kHeaderBytes));
    }
    mrope_oracle_detail::LeReader r(buf);
    const std::uint32_t img_patches_n = r.u32("img_patches_n");
    const std::uint32_t img_merged_n  = r.u32("img_merged_n");
    const std::uint32_t img_t         = r.u32("img_t");
    const std::uint32_t img_h         = r.u32("img_h");
    const std::uint32_t img_w         = r.u32("img_w");
    const std::uint32_t vid_patches_n = r.u32("vid_patches_n");
    const std::uint32_t vid_merged_n  = r.u32("vid_merged_n");
    const std::uint32_t vid_t         = r.u32("vid_t");
    const std::uint32_t vid_h         = r.u32("vid_h");
    const std::uint32_t vid_w         = r.u32("vid_w");
    const std::uint32_t seq_len       = r.u32("seq_len");
    const std::uint32_t rotary_dim    = r.u32("rotary_dim");
    const std::int32_t rope_delta     = r.i32("rope_delta");

    // ---- bounded positive dimensions/counts (BEFORE any product) ----------
    auto require_bounded = [](std::uint32_t val, std::uint32_t max, const char* what) {
        if (val < 1 || val > max) {
            throw std::runtime_error(std::string(what) + " = " + std::to_string(val) +
                                     " outside [1, " + std::to_string(max) +
                                     "] (bounded positive value; zero/oversized counts and "
                                     "dimensions are rejected before any allocation)");
        }
    };
    require_bounded(img_t, G::kMaxGridDim, "img_t");
    require_bounded(img_h, G::kMaxGridDim, "img_h");
    require_bounded(img_w, G::kMaxGridDim, "img_w");
    require_bounded(vid_t, G::kMaxGridDim, "vid_t");
    require_bounded(vid_h, G::kMaxGridDim, "vid_h");
    require_bounded(vid_w, G::kMaxGridDim, "vid_w");
    require_bounded(img_patches_n, G::kMaxPatches, "img_patches_n");
    require_bounded(img_merged_n, G::kMaxPatches, "img_merged_n");
    require_bounded(vid_patches_n, G::kMaxPatches, "vid_patches_n");
    require_bounded(vid_merged_n, G::kMaxPatches, "vid_merged_n");
    require_bounded(seq_len, G::kMaxSeqLen, "seq_len");

    // ---- rotary fields -----------------------------------------------------
    if (rotary_dim != G::kRotaryDim) {
        throw std::runtime_error("rotary_dim " + std::to_string(rotary_dim) + " != " +
                                 std::to_string(G::kRotaryDim) +
                                 " (the documented vision rotary dimension; invalid rotary "
                                 "fields are rejected)");
    }
    // Widen BEFORE negating (the B-R02-01 INT32_MIN rule): all bound checks
    // run in int64; nothing is narrowed back to int32.
    const std::int64_t delta64   = std::int64_t(rope_delta);
    const std::int64_t abs_delta = delta64 < 0 ? -delta64 : delta64;
    if (abs_delta >= G::kMaxPosition) {
        throw std::runtime_error("rope_delta " + std::to_string(rope_delta) +
                                 " outside (-2^24, 2^24)");
    }

    // ---- grid / patch / merge relationships (overflow-checked) ------------
    // Every extent is bounded by kMaxGridDim (1024) BEFORE the product, so
    // each product is <= 1024^3 = 2^30 and cannot overflow uint64.
    auto require_modality = [&](std::uint32_t t, std::uint32_t h, std::uint32_t w,
                                std::uint32_t patches_n, std::uint32_t merged_n,
                                const char* tag) {
        const std::uint64_t grid_product = std::uint64_t(t) * std::uint64_t(h) *
                                           std::uint64_t(w);
        if (grid_product != std::uint64_t(patches_n)) {
            throw std::runtime_error(std::string(tag) + " grid product " +
                                     std::to_string(grid_product) + " (" + std::to_string(t) +
                                     "x" + std::to_string(h) + "x" + std::to_string(w) +
                                     ") != " + std::string(tag) + "_patches_n " +
                                     std::to_string(patches_n));
        }
        if (patches_n % G::kMergeUnit != 0) {
            throw std::runtime_error(std::string(tag) + "_patches_n " +
                                     std::to_string(patches_n) +
                                     " is not divisible by the merge unit " +
                                     std::to_string(G::kMergeUnit) + " (odd grid)");
        }
        if (std::uint64_t(merged_n) != std::uint64_t(patches_n) / G::kMergeUnit) {
            throw std::runtime_error(std::string(tag) + "_merged_n " + std::to_string(merged_n) +
                                     " != " + std::string(tag) + "_patches_n / " +
                                     std::to_string(G::kMergeUnit) + " (" +
                                     std::to_string(patches_n) + "; merge mismatch)");
        }
        if (h % 2 != 0 || w % 2 != 0) {
            throw std::runtime_error(std::string(tag) +
                                     " spatial grid dims must be even for the 2x2 spatial patch "
                                     "merge (odd grid: h=" + std::to_string(h) + ", w=" +
                                     std::to_string(w) + ")");
        }
    };
    require_modality(img_t, img_h, img_w, img_patches_n, img_merged_n, "img");
    require_modality(vid_t, vid_h, vid_w, vid_patches_n, vid_merged_n, "vid");

    // ---- exact payload size (bounded factors; no overflow possible) --------
    const std::uint64_t payload_bytes =
        std::uint64_t(img_patches_n) * G::kPatchRowU16 * 2 +
        std::uint64_t(img_merged_n) * G::kMergedRowU16 * 2 +
        std::uint64_t(vid_patches_n) * G::kPatchRowU16 * 2 +
        std::uint64_t(vid_merged_n) * G::kMergedRowU16 * 2 +
        3 * std::uint64_t(seq_len) * 4 +
        std::uint64_t(seq_len) * G::kRotaryDim * 4 +
        std::uint64_t(seq_len) * G::kRotaryDim * 4;
    const std::uint64_t body_bytes = std::uint64_t(file_size) - G::kHeaderBytes;
    if (payload_bytes > body_bytes) {
        throw std::runtime_error("truncated golden payload: needs " + std::to_string(payload_bytes) +
                                 " bytes after the header, only " + std::to_string(body_bytes) +
                                 " remain");
    }
    if (payload_bytes < body_bytes) {
        throw std::runtime_error("trailing bytes after the golden payload: " +
                                 std::to_string(body_bytes - payload_bytes) +
                                 " unexpected bytes (the fixture must end exactly at the last "
                                 "payload)");
    }

    // ---- allocate (bounded, exact) + read + value validation ---------------
    // Sizes come ONLY from the fields validated above; the total allocation is
    // bounded by the exact, file-size-checked payload.
    GoldenFixture g;
    g.img_patches_n = img_patches_n; g.img_merged_n = img_merged_n;
    g.img_t = img_t; g.img_h = img_h; g.img_w = img_w;
    g.vid_patches_n = vid_patches_n; g.vid_merged_n = vid_merged_n;
    g.vid_t = vid_t; g.vid_h = vid_h; g.vid_w = vid_w;
    g.seq_len = seq_len; g.rotary_dim = rotary_dim; g.rope_delta = rope_delta;

    auto read_span = [&](void* dst, std::size_t bytes, const char* what) {
        r.take(bytes, what);
        std::memcpy(dst, buf.data() + r.pos, bytes);
        r.pos += bytes;
    };

    g.img_patches.resize(std::size_t(img_patches_n) * G::kPatchRowU16);
    g.img_merged.resize(std::size_t(img_merged_n) * G::kMergedRowU16);
    g.vid_patches.resize(std::size_t(vid_patches_n) * G::kPatchRowU16);
    g.vid_merged.resize(std::size_t(vid_merged_n) * G::kMergedRowU16);
    g.pos3d.resize(std::size_t(3) * seq_len);
    g.mrope_cos.resize(std::size_t(seq_len) * G::kRotaryDim);
    g.mrope_sin.resize(std::size_t(seq_len) * G::kRotaryDim);

    read_span(g.img_patches.data(), g.img_patches.size() * 2, "img_patches");
    read_span(g.img_merged.data(), g.img_merged.size() * 2, "img_merged");
    read_span(g.vid_patches.data(), g.vid_patches.size() * 2, "vid_patches");
    read_span(g.vid_merged.data(), g.vid_merged.size() * 2, "vid_merged");
    read_span(g.pos3d.data(), g.pos3d.size() * 4, "pos3d");
    read_span(g.mrope_cos.data(), g.mrope_cos.size() * 4, "mrope_cos");
    read_span(g.mrope_sin.data(), g.mrope_sin.size() * 4, "mrope_sin");

    // Finite bf16 patch/merged values BEFORE the fixture reaches any GPU code
    // or loader (a NaN bf16 pattern is indistinguishable from data downstream).
    auto require_bf16_finite = [&](const std::vector<std::uint16_t>& v, const char* what) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (!bf16_bits_finite(v[i])) {
                throw std::runtime_error(std::string("non-finite bf16 value in ") + what +
                                         " at index " + std::to_string(i));
            }
        }
    };
    require_bf16_finite(g.img_patches, "img_patches");
    require_bf16_finite(g.img_merged, "img_merged");
    require_bf16_finite(g.vid_patches, "vid_patches");
    require_bf16_finite(g.vid_merged, "vid_merged");

    for (std::size_t i = 0; i < g.pos3d.size(); ++i) {
        if (g.pos3d[i] < 0 || std::int64_t(g.pos3d[i]) >= G::kMaxPosition) {
            throw std::runtime_error("pos3d value " + std::to_string(g.pos3d[i]) +
                                     " outside [0, 2^24)");
        }
    }
    auto require_f32_table = [&](const std::vector<float>& v, const char* what) {
        for (std::size_t i = 0; i < v.size(); ++i) {
            if (!std::isfinite(v[i]) || std::fabs(v[i]) > 1.0f + 1e-5f) {
                throw std::runtime_error(std::string("non-finite or out-of-range ") + what +
                                         " value at index " + std::to_string(i));
            }
        }
    };
    require_f32_table(g.mrope_cos, "mrope_cos");
    require_f32_table(g.mrope_sin, "mrope_sin");

    return g;
}

}  // namespace golden_detail

// The shared typed fixture-validation boundary (B-R02-02). Pure host: opens
// nothing but the fixture file itself, allocates only from validated bounds,
// and returns a typed result — never a caller-supplied boolean.
inline GoldenValidation validate_golden_fixture(const std::string& path) {
    GoldenValidation v;
    try {
        v.fixture = golden_detail::validate_golden_throwing(path);
        v.ok = true;
    } catch (const std::exception& e) {
        v.ok = false;
        v.error = e.what();
    }
    return v;
}

// ---------------------------------------------------------------------------
// B-R02-03 (B2-03): the injected host-mock boundary. The PRE_LIVE mock
// subcase validates the synthetic golden fixture through the typed boundary
// above and then hands the VALIDATED fixture object to this mock — the mock
// never opens the golden file, the model dir or any artifact, and it is
// structurally unreachable from the FINAL_LIVE real path. Individual
// assertion IDs are printed so the guard selftest can assert each one
// separately; invalid fixtures never reach the callback (zero callbacks).
// ---------------------------------------------------------------------------
struct MockLoaderBoundary {
    int load_calls = 0;
};

inline void mock_assert(const char* subcase, const char* assertion) {
    std::printf("QA01-MOCK-ASSERT:%s:%s\n", subcase, assertion);
}

// Invokes the injected host mock with the fully validated fixture. Prints the
// ordering assertion (validated-before-callback), the boundary marker and the
// call counter; the caller then asserts load_calls == 1 exactly.
inline void run_validated_mock(const GoldenFixture& validated, const char* subcase,
                               const std::string& golden_path, MockLoaderBoundary* boundary) {
    if (boundary != nullptr) {
        mock_assert(subcase, "validated-before-callback");
        std::printf("QA01-MOCK-BOUNDARY: %s — injected host mock reached with the validated "
                    "synthetic golden fixture (%s, %u img patches / %u vid patches); the mock "
                    "opens no file and no model artifact is touched\n",
                    subcase, golden_path.c_str(), validated.img_patches_n, validated.vid_patches_n);
        boundary->load_calls += 1;
        std::printf("QA01-MOCK-CALLS=%d\n", boundary->load_calls);
    }
}

}  // namespace qa01