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
//     assertions and are rejected, never silently accepted); EVERY grid
//     extent is individually bounded by [1, seq_len] BEFORE any product is
//     formed (B-R02-01: three arbitrary uint32 factors multiplied first can
//     overflow uint64 — with each factor <= 4096 the product cannot), the
//     grid product == seq_len, positions in [0, 2^24) AND the canonical grid
//     coordinate for the token index (w fastest, then h, then t);
//     indexer_split additionally requires 1 <= split < seq_len
//   canonical irrelevant fields (B-R02-01): split is indexer_split-only
//     (qsa_grid carries the canonical 0); logical_pos and rope_delta are
//     decode_delta-only and must be the canonical 0 on grid kinds
//   decode_delta: seq_len == 1, grid == 1x1x1, split == 0, logical_pos in
//     [1, 2^24), |rope_delta| < 2^24 — checked by WIDENING to int64 before
//     any negation (B-R02-01: int32 negation of INT32_MIN is UB), and the
//     effective rotation position logical_pos + rope_delta must stay inside
//     the documented position domain [0, 2^24)
//   all reference values finite with |v| <= 1 + 1e-5
//   case_id >= 1 and unique across the fixture
//   MANDATORY CASE INVENTORY (B-R02-01 / B2-01): the fixture must carry
//     EXACTLY the six mandatory signatures — qsa_grid id=1 (64, 2x4x8),
//     indexer_split id=2 (64, 4x4x4, split=62, the "62+2" straddle),
//     indexer_split id=3 (64, 2x4x8, split=63, the "63+1" alternate),
//     decode_delta ids 4/5/6 (logical_pos=64, deltas 0/-34/+5). A fixture
//     that omits, duplicates or alters any of them cannot PASS the parity
//     subcase honestly; extending the inventory is a deliberate two-sided
//     change (generator + this parser), never a silent fixture edit.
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

// B-R02-01 (B2-01): one mandatory case signature of the v1 inventory.
struct MandatoryOracleCase {
    std::uint32_t kind;
    std::uint32_t case_id;
    std::uint32_t seq_len;
    std::uint32_t split;
    std::uint32_t logical_pos;
    std::int32_t rope_delta;
    std::uint32_t grid[3];
};

// B-R02-01 (B2-01): enforce the EXACT mandatory six-case inventory. The
// pre-R02 parser only required "at least one of each kind" at the call site,
// so an aligned-only split and a single zero-delta case passed. The straddle
// geometry (62+2 and 63+1), all three decode deltas (0/-34/+5) and the
// canonical grid geometry are the qualification contract: missing, duplicate
// or altered mandatory cases are rejected here, for EVERY consumer of the
// parser (parity subcase, mock subcase, host tests).
inline void verify_mandatory_inventory(const MropeOracleFixture& fx) {
    static constexpr MandatoryOracleCase kMandatory[] = {
        // qsa_grid id=1: plain 3D MRoPE rotation, grid 2x4x8, canonical fields
        {kOracleQsaGrid, 1, 64, 0, 0, 0, {2, 4, 8}},
        // indexer_split id=2: "62+2" — 62 % 4 == 2, block 15 starts at token
        // 60 inside chunk 0 and straddles into chunk 1 (mandatory unaligned)
        {kOracleIndexerSplit, 2, 64, 62, 0, 0, {4, 4, 4}},
        // indexer_split id=3: "63+1" — the alternate unaligned split
        {kOracleIndexerSplit, 3, 64, 63, 0, 0, {2, 4, 8}},
        // decode_delta ids 4/5/6: zero, negative (-34) and positive (+5)
        {kOracleDecodeDelta, 4, 1, 0, 64, 0, {1, 1, 1}},
        {kOracleDecodeDelta, 5, 1, 0, 64, -34, {1, 1, 1}},
        {kOracleDecodeDelta, 6, 1, 0, 64, 5, {1, 1, 1}},
    };
    constexpr std::size_t kMandatoryCount = sizeof(kMandatory) / sizeof(kMandatory[0]);
    if (fx.cases.size() != kMandatoryCount) {
        throw std::runtime_error("mandatory case inventory: the fixture carries " +
                                 std::to_string(fx.cases.size()) + " cases; the v1 contract "
                                 "requires exactly the six mandatory signatures (qsa_grid id=1, "
                                 "indexer_split id=2 split=62, indexer_split id=3 split=63, "
                                 "decode_delta ids 4/5/6 with deltas 0/-34/+5) — missing, "
                                 "duplicate or altered cases cannot PASS the parity subcase "
                                 "honestly");
    }
    for (const MandatoryOracleCase& m : kMandatory) {
        bool found = false;
        for (const MropeOracleCase& c : fx.cases) {
            if (c.kind == m.kind && c.case_id == m.case_id && c.seq_len == m.seq_len &&
                c.split == m.split && c.logical_pos == m.logical_pos &&
                c.rope_delta == m.rope_delta && c.grid[0] == m.grid[0] &&
                c.grid[1] == m.grid[1] && c.grid[2] == m.grid[2]) {
                found = true;
                break;
            }
        }
        if (!found) {
            throw std::runtime_error(std::string("mandatory case inventory: ") +
                                     oracle_kind_name(m.kind) + " id=" +
                                     std::to_string(m.case_id) + " (seq_len=" +
                                     std::to_string(m.seq_len) + ", split=" +
                                     std::to_string(m.split) + ", logical_pos=" +
                                     std::to_string(m.logical_pos) + ", rope_delta=" +
                                     std::to_string(m.rope_delta) + ", grid=" +
                                     std::to_string(m.grid[0]) + "x" + std::to_string(m.grid[1]) +
                                     "x" + std::to_string(m.grid[2]) +
                                     ") is missing or altered (the exact mandatory signature is "
                                     "required; the 62/63 straddle splits and the 0/-34/+5 "
                                     "decode deltas must not disappear)");
        }
    }
}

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
            // B-R02-01 (B2-01): bound EVERY grid factor BEFORE any product is
            // formed. The pre-R02 parser multiplied three arbitrary uint32
            // dimensions into uint64 first — three 2^32-scale factors can
            // overflow uint64 before any bound is applied. With each extent
            // individually bounded by [1, seq_len] (seq_len <= kMaxSeqLen =
            // 4096, checked above), the product is <= 4096^3 < 2^37 and
            // overflow is impossible; a zero extent (empty axis) or an extent
            // above seq_len (cannot divide into seq_len) is rejected here,
            // never via a wrapped product.
            for (int a = 0; a < 3; ++a) {
                if (c.grid[a] < 1 || c.grid[a] > c.seq_len) {
                    throw std::runtime_error(where + "grid dimension " + std::to_string(a) +
                                             " = " + std::to_string(c.grid[a]) +
                                             " outside [1, seq_len] (per-factor bound before "
                                             "the product; zero/oversized extents and "
                                             "multiplication-overflow attempts are rejected)");
                }
            }
            const std::uint64_t grid_product = std::uint64_t(c.grid[0]) *
                                               std::uint64_t(c.grid[1]) *
                                               std::uint64_t(c.grid[2]);
            if (grid_product != std::uint64_t(c.seq_len)) {
                throw std::runtime_error(where + "grid product " +
                                         std::to_string(grid_product) + " != seq_len " +
                                         std::to_string(c.seq_len));
            }
            // B-R02-01 (B2-01): canonical irrelevant fields. split is
            // indexer_split-only (qsa_grid must carry the canonical 0 — the
            // pre-R02 parser ignored it, so an aligned split=4 passed);
            // logical_pos/rope_delta are decode_delta-only and must be the
            // canonical 0 on grid kinds (they were ignored before).
            if (c.kind == kOracleQsaGrid && c.split != 0) {
                throw std::runtime_error(where + "qsa_grid split must be the canonical 0, got " +
                                         std::to_string(c.split) +
                                         " (split is indexer_split-only; non-canonical fields "
                                         "are inconsistent fixtures)");
            }
            if (c.kind == kOracleIndexerSplit &&
                (c.split < 1 || c.split >= c.seq_len)) {
                throw std::runtime_error(where + "split " + std::to_string(c.split) +
                                         " outside [1, seq_len) for indexer_split");
            }
            if (c.logical_pos != 0) {
                throw std::runtime_error(where + "grid-kind logical_pos must be the canonical 0, "
                                         "got " + std::to_string(c.logical_pos) +
                                         " (logical_pos is decode_delta-only; non-canonical "
                                         "fields are inconsistent fixtures)");
            }
            if (c.rope_delta != 0) {
                throw std::runtime_error(where + "grid-kind rope_delta must be the canonical 0, "
                                         "got " + std::to_string(c.rope_delta) +
                                         " (rope_delta is decode_delta-only; non-canonical "
                                         "fields are inconsistent fixtures)");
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
            // B-R02-01 (B2-01): "actually valid 3D coordinates" — every token
            // must carry the canonical grid coordinate for its index (w
            // fastest, then h, then t; the documented Qwen2-VL 3D order the
            // generator emits and the kernels consume; pos3d is axis-major,
            // [3][seq_len]). In-range but permuted or non-canonical coordinates
            // are inconsistent with the grid contract and are rejected.
            for (std::size_t i = 0; i < c.seq_len; ++i) {
                const std::uint64_t w = i % c.grid[2];
                const std::uint64_t h = (i / c.grid[2]) % c.grid[1];
                const std::uint64_t t = i / (std::uint64_t(c.grid[2]) * c.grid[1]);
                if (std::uint64_t(c.pos3d[i]) != t ||
                    std::uint64_t(c.pos3d[c.seq_len + i]) != h ||
                    std::uint64_t(c.pos3d[2 * c.seq_len + i]) != w) {
                    throw std::runtime_error(where + "pos3d at token " + std::to_string(i) +
                                             " is not the canonical grid coordinate (expected " +
                                             std::to_string(t) + "," + std::to_string(h) + "," +
                                             std::to_string(w) + ")");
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
            // B-R02-01 (B2-01): WIDEN BEFORE NEGATING. The pre-R02 parser
            // computed std::int64_t(-c.rope_delta): the sign inversion happens
            // in signed int32 BEFORE the conversion, which is UB for
            // INT32_MIN. Every bound check below runs in int64 (delta64 is in
            // [INT32_MIN, INT32_MAX], so -delta64 cannot overflow int64); no
            // value is ever narrowed back to int32.
            const std::int64_t delta64   = std::int64_t(c.rope_delta);
            const std::int64_t abs_delta = delta64 < 0 ? -delta64 : delta64;
            if (abs_delta >= F::kMaxPosition) {
                throw std::runtime_error(where + "rope_delta " +
                                         std::to_string(c.rope_delta) +
                                         " outside (-2^24, 2^24)");
            }
            // The effective rotation position is logical_pos + rope_delta
            // (int64; both operands are bounded by 2^24, so the sum cannot
            // overflow). It must stay inside the documented position domain
            // [0, 2^24) — the same domain every other fixture position is
            // validated against; an effective position outside it (e.g. a
            // negative one from a large negative delta) is rejected.
            const std::int64_t rope_pos = std::int64_t(c.logical_pos) + delta64;
            if (rope_pos < 0 || rope_pos >= F::kMaxPosition) {
                throw std::runtime_error(where + "effective rotation position (logical_pos + "
                                         "rope_delta) = " + std::to_string(rope_pos) +
                                         " outside [0, 2^24)");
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

    // B-R02-01 (B2-01): the exact mandatory six-case inventory is enforced by
    // the parser itself, so EVERY consumer (parity subcase, mock subcase,
    // host tests) gets the strict contract — not just a call site that asks
    // for "at least one of each kind".
    verify_mandatory_inventory(fx);

    if (r.remaining() != 0) {
        throw std::runtime_error("trailing bytes after the last case: " +
                                 std::to_string(r.remaining()) +
                                 " unexpected bytes (the fixture must end exactly at "
                                 "the last payload)");
    }
    return fx;
}

}  // namespace qa01
