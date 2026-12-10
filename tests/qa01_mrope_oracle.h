// QA01-R01B (review findings R04/R08; requirement B-03): robust, host-only
// parser/validator for the synthetic MRoPE oracle fixture ("QWMO" v1)
// produced by tests/qa01_mrope_reference.py.
//
// Design rules (B-03: "boundary/shape/payload/finite checks before
// allocation"; the pre-R01B golden parser trusted dimensions and hardcoded
// seq_len/split — this parser validates everything, bounded, BEFORE any
// large allocation):
//
//   * PURE HOST: no CUDA, no model, no kernel includes. The fixture is fully
//     parsed and validated in the host-only phase, before any CUDA context,
//     stream or device buffer exists.
//   * BOUNDED MEMORY: the file is capped at kMaxFileBytes (64 MiB) up front;
//     every allocation size is computed ONLY from fields that passed their
//     bound checks (seq_len <= kMaxSeqLen before any payload is sized), and
//     every payload read is checked against the remaining file size first.
//   * FAIL-CLOSED: every rejected input class throws std::runtime_error with
//     an explicit, grep-able diagnostic (bad magic / truncated / trailing
//     bytes / below the documented minimum / exceeds the documented v1
//     bound / rotary_dim / n_pairs / grid product / split / case_id /
//     outside / non-finite / deviates from the documented formula).
//   * EXACT SIZE: the file must end exactly at the last case's payload —
//     trailing bytes are rejected (and truncation is caught by the
//     remaining-size checks).
//
// Documented v1 rules (version-locked; a future format version may relax
// them deliberately):
//   magic == "QWMO", version == 1
//   rotary_dim == 64, n_pairs == 32
//   inv_freq[i] == float32(1 / 1e7 ** (2i/64)) within 1e-6 RELATIVE — the
//     relative tolerance absorbs (a) <=1-ulp differences between the
//     documented double-precision derivation and HF's float32 derivation
//     and (b) <=1-ulp libm differences between the generator's and this
//     parser's double evaluation; it still catches tampering (a 2.0 value
//     deviates by 100%).
//   1 <= n_cases <= 64
//   qsa_grid / indexer_split: 62 <= seq_len <= 4096 (sequences below the
//     documented minimum 62 cannot exercise the mandatory block-boundary
//     assertions and are rejected, never silently accepted), grid product ==
//     seq_len, positions in [0, 2^24); indexer_split additionally requires
//     1 <= split < seq_len
//   decode_delta: seq_len == 1, grid == 1x1x1, split == 0, logical_pos in
//     [1, 2^24), |rope_delta| < 2^24
//   all reference values finite with |v| <= 1 + 1e-5
//   case_id >= 1 and unique across the fixture
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace qa01 {

enum OracleKind : std::uint32_t {
    kOracleQsaGrid = 0,
    kOracleIndexerSplit = 1,
    kOracleDecodeDelta = 2,
};

inline const char* oracle_kind_name(std::uint32_t kind) {
    switch (kind) {
        case kOracleQsaGrid:       return "qsa_grid";
        case kOracleIndexerSplit:  return "indexer_split";
        case kOracleDecodeDelta:   return "decode_delta";
        default:                   return "unknown";
    }
}

struct MropeOracleCase {
    std::uint32_t kind = 0;
    std::uint32_t case_id = 0;
    std::uint32_t seq_len = 0;
    std::uint32_t split = 0;        // indexer_split only
    std::uint32_t logical_pos = 0;  // decode_delta only
    std::int32_t rope_delta = 0;    // decode_delta only
    std::uint32_t grid[3] = {1, 1, 1};
    std::vector<std::int32_t> pos3d;  // 3*seq_len, axis-major; empty for decode
    std::vector<float> cos_exp;       // expected_rows * n_pairs
    std::vector<float> sin_exp;       // expected_rows * n_pairs
    std::size_t expected_rows = 0;    // seq_len (grid kinds) or 1 (decode)
};

struct MropeOracleFixture {
    static constexpr std::uint32_t kRotaryDim     = 64;
    static constexpr std::uint32_t kNPairs        = 32;
    static constexpr std::uint32_t kMinSeqLen     = 62;   // documented minimum (B-03)
    static constexpr std::uint32_t kMaxSeqLen     = 4096; // documented v1 bound
    static constexpr std::uint32_t kMaxCases      = 64;
    static constexpr std::int64_t kMaxPosition    = 1LL << 24;
    static constexpr std::size_t kMaxFileBytes    = 64ULL << 20;

    std::uint32_t rotary_dim = 0;
    std::uint32_t n_pairs = 0;
    std::vector<float> inv_freq;  // kNPairs values, formula-validated
    std::vector<MropeOracleCase> cases;
};

namespace mrope_oracle_detail {

// Bounds-checked little-endian reader over the whole file buffer. Every
// read checks the remaining size first; a short read is always "truncated".
struct LeReader {
    const std::vector<std::uint8_t>& b;
    std::size_t pos = 0;

    explicit LeReader(const std::vector<std::uint8_t>& bytes) : b(bytes) {}

    std::size_t remaining() const { return b.size() - pos; }

    void take(std::size_t bytes, const char* what) {
        if (bytes > remaining()) {
            throw std::runtime_error(std::string("truncated fixture: ") + what +
                                     " needs " + std::to_string(bytes) +
                                     " more bytes, only " + std::to_string(remaining()) +
                                     " remain");
        }
    }

    std::uint32_t u32(const char* what) {
        take(4, what);
        const std::uint32_t v = static_cast<std::uint32_t>(b[pos]) |
                                (static_cast<std::uint32_t>(b[pos + 1]) << 8) |
                                (static_cast<std::uint32_t>(b[pos + 2]) << 16) |
                                (static_cast<std::uint32_t>(b[pos + 3]) << 24);
        pos += 4;
        return v;
    }

    std::int32_t i32(const char* what) {
        return static_cast<std::int32_t>(u32(what));
    }

    float f32(const char* what) {
        const std::uint32_t bits = u32(what);
        float f = 0.0f;
        std::memcpy(&f, &bits, sizeof(f));
        return f;
    }

    std::uint32_t magic4(const char* what) {
        take(4, what);
        const std::uint32_t v = static_cast<std::uint32_t>(b[pos]) |
                                (static_cast<std::uint32_t>(b[pos + 1]) << 8) |
                                (static_cast<std::uint32_t>(b[pos + 2]) << 16) |
                                (static_cast<std::uint32_t>(b[pos + 3]) << 24);
        pos += 4;
        return v;
    }
};

// float32(1 / theta ** (2i / rotary_dim)) — the documented formula, evaluated
// in double precision and rounded once (matches the generator's derivation;
// the caller's 1e-6 relative tolerance absorbs libm 1-ulp differences).
inline float documented_inv_freq(std::uint32_t i) {
    return static_cast<float>(1.0 / std::pow(1.0e7, static_cast<double>(2 * i) / 64.0));
}

}  // namespace mrope_oracle_detail

// Parses and validates the fixture at `path`. Throws std::runtime_error with
// an explicit diagnostic for EVERY rejected input class (see the header
// comment). Nothing is allocated beyond the validated, bounded payload sizes.
inline MropeOracleFixture parse_mrope_oracle(const std::string& path) {
    using namespace mrope_oracle_detail;
    using F = MropeOracleFixture;

    std::error_code ec;
    const std::uintmax_t file_size = std::filesystem::file_size(path, ec);
    if (ec) {
        throw std::runtime_error("cannot stat MRoPE oracle fixture: " + path + " (" +
                                 ec.message() + ")");
    }
    if (file_size > F::kMaxFileBytes) {
        throw std::runtime_error("oversized fixture: " + path + " is " +
                                 std::to_string(file_size) + " bytes, exceeding the " +
                                 std::to_string(F::kMaxFileBytes) +
                                 " byte documented cap (bounded memory)");
    }

    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open MRoPE oracle fixture: " + path);
    }
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(file_size));
    if (!file_size || !f.read(reinterpret_cast<char*>(buf.data()),
                              static_cast<std::streamsize>(buf.size()))) {
        throw std::runtime_error("truncated fixture: cannot read " + path);
    }

    LeReader r(buf);
    F fx;

    // ---- global header ----------------------------------------------------
    const std::uint32_t magic = r.magic4("magic");
    if (magic != 0x4F4D5751u) {  // "QWMO" little-endian
        throw std::runtime_error("bad magic (expected 'QWMO', got 0x" +
                                 ([&] {
                                     char b[16];
                                     std::snprintf(b, sizeof(b), "%08X", magic);
                                     return std::string(b);
                                 })() +
                                 ")");
    }
    const std::uint32_t version = r.u32("version");
    if (version != 1) {
        throw std::runtime_error("unsupported fixture version " + std::to_string(version) +
                                 " (this parser implements QWMO v1)");
    }
    fx.rotary_dim = r.u32("rotary_dim");
    if (fx.rotary_dim != F::kRotaryDim) {
        throw std::runtime_error("rotary_dim " + std::to_string(fx.rotary_dim) + " != " +
                                 std::to_string(F::kRotaryDim) +
                                 " (the documented rotary dimension)");
    }
    fx.n_pairs = r.u32("n_pairs");
    if (fx.n_pairs != F::kNPairs) {
        throw std::runtime_error("n_pairs " + std::to_string(fx.n_pairs) + " != " +
                                 std::to_string(F::kNPairs) +
                                 " (rotary_dim 64 implies 32 pairs)");
    }
    fx.inv_freq.resize(F::kNPairs);
    for (std::uint32_t i = 0; i < F::kNPairs; ++i) {
        const float got = r.f32("inv_freq");
        const float expected = documented_inv_freq(i);
        if (!std::isfinite(got)) {
            throw std::runtime_error("non-finite inv_freq[" + std::to_string(i) +
                                     "] in fixture header");
        }
        if (std::fabs(got - expected) > 1e-6f * expected) {
            throw std::runtime_error("inv_freq[" + std::to_string(i) + "]=" +
                                     std::to_string(got) + " deviates from the documented "
                                     "formula (expected " + std::to_string(expected) +
                                     "; relative tolerance 1e-6)");
        }
        fx.inv_freq[i] = got;
    }
    const std::uint32_t n_cases = r.u32("n_cases");
    if (n_cases < 1 || n_cases > F::kMaxCases) {
        throw std::runtime_error("n_cases " + std::to_string(n_cases) +
                                 " outside the documented range [1, " +
                                 std::to_string(F::kMaxCases) + "]");
    }

    // ---- cases -------------------------------------------------------------
    std::set<std::uint32_t> seen_ids;
    fx.cases.resize(n_cases);
    for (std::uint32_t ci = 0; ci < n_cases; ++ci) {
        MropeOracleCase& c = fx.cases[ci];
        const std::string where = "case " + std::to_string(ci) + ": ";

        c.kind      = r.u32((where + "kind").c_str());
        c.case_id   = r.u32((where + "case_id").c_str());
        c.seq_len   = r.u32((where + "seq_len").c_str());
        c.split     = r.u32((where + "split").c_str());
        c.logical_pos = r.u32((where + "logical_pos").c_str());
        c.rope_delta  = r.i32((where + "rope_delta").c_str());
        for (int a = 0; a < 3; ++a) {
            c.grid[a] = r.u32((where + "grid").c_str());
        }
        if (c.kind > kOracleDecodeDelta) {
            throw std::runtime_error(where + "unknown case kind " +
                                     std::to_string(c.kind));
        }
        if (c.case_id < 1) {
            throw std::runtime_error(where + "case_id must be >= 1, got " +
                                     std::to_string(c.case_id));
        }
        if (!seen_ids.insert(c.case_id).second) {
            throw std::runtime_error(where + "duplicate case_id " +
                                     std::to_string(c.case_id));
        }

        if (c.kind == kOracleQsaGrid || c.kind == kOracleIndexerSplit) {
            if (c.seq_len < F::kMinSeqLen) {
                throw std::runtime_error(where + "seq_len " + std::to_string(c.seq_len) +
                                         " is below the documented minimum " +
                                         std::to_string(F::kMinSeqLen) + " for kind " +
                                         oracle_kind_name(c.kind) +
                                         " (short sequences cannot exercise the "
                                         "mandatory block-boundary assertions)");
            }
            if (c.seq_len > F::kMaxSeqLen) {
                throw std::runtime_error(where + "seq_len " + std::to_string(c.seq_len) +
                                         " exceeds the documented v1 bound " +
                                         std::to_string(F::kMaxSeqLen) +
                                         " (bounded memory; overflow values are rejected)");
            }
            const std::uint64_t grid_product =
                std::uint64_t(c.grid[0]) * c.grid[1] * c.grid[2];
            if (grid_product != std::uint64_t(c.seq_len)) {
                throw std::runtime_error(where + "grid product " +
                                         std::to_string(grid_product) + " != seq_len " +
                                         std::to_string(c.seq_len));
            }
            if (c.kind == kOracleIndexerSplit &&
                (c.split < 1 || c.split >= c.seq_len)) {
                throw std::runtime_error(where + "split " + std::to_string(c.split) +
                                         " outside [1, seq_len) for indexer_split");
            }
            c.expected_rows = c.seq_len;
            // Payload: pos3d i32[3*seq_len] + cos f32[seq_len*32] + sin f32[...].
            const std::size_t pos_bytes = std::size_t(c.seq_len) * 3 * 4;
            const std::size_t ref_bytes = std::size_t(c.seq_len) * F::kNPairs * 4;
            r.take(pos_bytes + 2 * ref_bytes, (where + "payload").c_str());
            c.pos3d.resize(std::size_t(c.seq_len) * 3);
            for (std::size_t i = 0; i < c.pos3d.size(); ++i) {
                c.pos3d[i] = r.i32((where + "pos3d").c_str());
                if (c.pos3d[i] < 0 || c.pos3d[i] >= F::kMaxPosition) {
                    throw std::runtime_error(where + "position value " +
                                             std::to_string(c.pos3d[i]) +
                                             " outside [0, 2^24)");
                }
            }
            c.cos_exp.resize(std::size_t(c.seq_len) * F::kNPairs);
            c.sin_exp.resize(std::size_t(c.seq_len) * F::kNPairs);
            for (std::size_t i = 0; i < c.cos_exp.size(); ++i) {
                c.cos_exp[i] = r.f32((where + "cos_exp").c_str());
                if (!std::isfinite(c.cos_exp[i]) || std::fabs(c.cos_exp[i]) > 1.0f + 1e-5f) {
                    throw std::runtime_error(where + "non-finite or out-of-range cos_exp "
                                             "reference value at index " +
                                             std::to_string(i));
                }
            }
            for (std::size_t i = 0; i < c.sin_exp.size(); ++i) {
                c.sin_exp[i] = r.f32((where + "sin_exp").c_str());
                if (!std::isfinite(c.sin_exp[i]) || std::fabs(c.sin_exp[i]) > 1.0f + 1e-5f) {
                    throw std::runtime_error(where + "non-finite or out-of-range sin_exp "
                                             "reference value at index " +
                                             std::to_string(i));
                }
            }
        } else {  // kOracleDecodeDelta
            if (c.seq_len != 1) {
                throw std::runtime_error(where + "decode_delta seq_len must be 1, got " +
                                         std::to_string(c.seq_len));
            }
            if (c.grid[0] != 1 || c.grid[1] != 1 || c.grid[2] != 1) {
                throw std::runtime_error(where + "decode_delta grid must be 1x1x1");
            }
            if (c.split != 0) {
                throw std::runtime_error(where + "decode_delta split must be 0, got " +
                                         std::to_string(c.split));
            }
            if (c.logical_pos < 1 || c.logical_pos >= F::kMaxPosition) {
                throw std::runtime_error(where + "logical_pos " +
                                         std::to_string(c.logical_pos) +
                                         " outside [1, 2^24)");
            }
            if (c.rope_delta < 0 ? std::int64_t(-c.rope_delta) >= F::kMaxPosition
                                 : std::int64_t(c.rope_delta) >= F::kMaxPosition) {
                throw std::runtime_error(where + "rope_delta " +
                                         std::to_string(c.rope_delta) +
                                         " outside (-2^24, 2^24)");
            }
            c.expected_rows = 1;
            const std::size_t ref_bytes = std::size_t(F::kNPairs) * 4;
            r.take(2 * ref_bytes, (where + "payload").c_str());
            c.cos_exp.resize(F::kNPairs);
            c.sin_exp.resize(F::kNPairs);
            for (std::size_t i = 0; i < c.cos_exp.size(); ++i) {
                c.cos_exp[i] = r.f32((where + "cos_exp").c_str());
                if (!std::isfinite(c.cos_exp[i]) || std::fabs(c.cos_exp[i]) > 1.0f + 1e-5f) {
                    throw std::runtime_error(where + "non-finite or out-of-range cos_exp "
                                             "reference value at index " +
                                             std::to_string(i));
                }
            }
            for (std::size_t i = 0; i < c.sin_exp.size(); ++i) {
                c.sin_exp[i] = r.f32((where + "sin_exp").c_str());
                if (!std::isfinite(c.sin_exp[i]) || std::fabs(c.sin_exp[i]) > 1.0f + 1e-5f) {
                    throw std::runtime_error(where + "non-finite or out-of-range sin_exp "
                                             "reference value at index " +
                                             std::to_string(i));
                }
            }
        }
    }

    if (r.remaining() != 0) {
        throw std::runtime_error("trailing bytes after the last case: " +
                                 std::to_string(r.remaining()) +
                                 " unexpected bytes (the fixture must end exactly at "
                                 "the last payload)");
    }
    return fx;
}

}  // namespace qa01
