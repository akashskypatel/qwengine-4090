// QA01-R01B-R02 (review findings B-R02-01/02/03; requirements B2-01/B2-02/
// B2-03): host-only UNIT coverage for the three fixture-boundary components:
//
//   1. the bounded QWMO parser (tests/qa01_mrope_oracle.h) — the valid
//      six-case control plus EVERY malformed class (bad magic, truncation,
//      trailing bytes, INT32_MIN/MAX deltas, effective positions outside the
//      documented domain, zero/oversized grid extents, multiplication-
//      overflow attempts, inconsistent canonical fields, mandatory-inventory
//      violations, duplicate ids, non-finite payloads);
//   2. the typed legacy-golden validator (tests/qa01_golden_fixture.h) — the
//      valid synthetic control plus every malformed class (partial header,
//      zero/huge counts, product-overflow attempts, patch/merge mismatches,
//      odd grids, rotary/rope fields, NaN/Inf tensors, trailing/truncated
//      bytes);
//   3. the injected host-mock boundary — exactly one callback on the valid
//      fixture and ZERO callbacks when validation fails (the fail-closed
//      subcase flow: the mock is only ever handed a validated fixture).
//
// MODEL-FREE and CUDA-FREE by construction (the t00_repro pattern: no CUDA
// includes, no library links). This binary never fabricates its own fixtures:
// every fixture comes from the sanctioned independent generator
// (tests/qa01_mrope_reference.py) via the Python wrapper
// (tests/qa01_oracle_host_selftest.py), which passes the directory in via
// --fixture-dir. A missing fixture file is an explicit failure — never a
// silent pass.
//
// UBSan note (B2-01 "no signed UB under host UBSan if available"): the CMake
// target compiles this binary with -fsanitize=undefined when the compiler
// supports it, and the wrapper runs it with UBSAN_OPTIONS=halt_on_error=1.
// The INT32_MIN/MAX delta fixtures below are the UB-triggering inputs: on a
// UBSan build, a clean run (exit 0) proves the widen-before-negate fix — the
// pre-R02 parser's int32 negation of INT32_MIN would abort the run.

#include "qa01_golden_fixture.h"  // pulls in qa01_mrope_oracle.h + qa01_bounded_file.h

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <sys/stat.h>  // mkfifo / chmod / ftruncate (the bounded fixture probes)
#endif

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& name, const std::string& detail = "") {
    ++g_checks;
    if (ok) {
        std::printf("  [ok] %s\n", name.c_str());
    } else {
        ++g_failures;
        std::printf("  [FAIL] %s — %s\n", name.c_str(), detail.c_str());
    }
}

// One malformed-fixture class: the generator's negative-mode name and the
// diagnostic substring the bounded parser/validator must produce for it.
// These lists MUST stay in sync with NEGATIVE_MODES / NEGATIVE_MODES_GOLDEN
// in tests/qa01_mrope_reference.py (the generator selftest pins the exact
// sets; a divergence here fails loudly as a missing fixture file).
struct NegClass {
    const char* mode;
    const char* diag;
};

const NegClass kOracleNegClasses[] = {
    {"bad-magic",             "bad magic"},
    {"truncated",             "truncated fixture"},
    {"trailing-bytes",        "trailing bytes"},
    {"zero-seq",              "below the documented minimum"},
    {"short-seq",             "below the documented minimum"},
    {"rotary-dim",            "rotary_dim"},
    {"grid-mismatch",         "grid product"},
    {"overflow-seq",          "exceeds the documented v1 bound"},
    {"overflow-pos",          "outside [0, 2^24)"},
    {"nonfinite-ref",         "non-finite"},
    {"inv-freq-tamper",       "deviates from the documented formula"},
    // QA01-R01B-R02 (B2-01) classes:
    {"delta-int32-min",       "outside (-2^24, 2^24)"},   // the UB class (widen-before-negate)
    {"delta-int32-max",       "outside (-2^24, 2^24)"},
    {"eff-pos-negative",      "effective rotation position"},
    {"eff-pos-oversize",      "effective rotation position"},
    {"grid-zero",             "grid dimension"},
    {"grid-huge",             "grid dimension"},
    {"grid-overflow-product", "grid dimension"},          // per-factor bound fires before any product
    {"qsa-split-nonzero",     "canonical"},
    {"grid-logical-pos",      "canonical"},
    {"grid-rope-delta",       "canonical"},
    {"aligned-split",         "mandatory case inventory"},
    {"delta-tamper",          "mandatory case inventory"},
    {"missing-mandatory-id",  "mandatory case inventory"},
    {"dup-case-id",           "duplicate case_id"},
    {"nonfinite-inf",         "non-finite"},
};

const NegClass kGoldenNegClasses[] = {
    {"g-partial-header",    "truncated golden header"},
    {"g-truncated-payload", "truncated golden payload"},
    {"g-trailing-bytes",    "trailing bytes after the golden payload"},
    {"g-zero-counts",       "bounded positive value"},
    {"g-huge-counts",       "bounded positive value"},
    {"g-product-overflow",  "bounded positive value"},
    {"g-patch-mismatch",    "grid product"},
    {"g-merge-mismatch",    "merge mismatch"},
    {"g-odd-grid",          "odd grid"},
    {"g-rotary-dim",        "rotary_dim"},
    {"g-rope-delta-oob",    "rope_delta"},
    {"g-nan-bf16",          "non-finite bf16"},
    {"g-inf-f32",           "non-finite or out-of-range mrope_cos"},
    {"g-pos-oob",           "outside [0, 2^24)"},
};

std::string fixture_path(const std::string& dir, const std::string& name) {
    return dir + "/" + name;
}

}  // namespace

int main(int argc, char** argv) {
    // QA01-R01C-A (C-03): strict argv — exactly one "--fixture-dir DIR" with a
    // non-empty, non-flag-like DIR. Unknown, duplicate, trailing, missing or
    // empty arguments are refused with an exact diagnostic and exit 1 BEFORE
    // any fixture access (usage errors are refusals, rc=1 — the old rc=2
    // conflated them with BLOCKED).
    std::string fixture_dir;
    bool seen = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg.empty()) {
            std::fprintf(stderr, "FAIL: empty argument at position %d; usage: %s --fixture-dir DIR\n",
                         i, argv[0]);
            return 1;
        }
        if (arg == "--fixture-dir") {
            if (seen) {
                std::fprintf(stderr,
                             "FAIL: duplicate --fixture-dir — exactly one is allowed; usage: %s "
                             "--fixture-dir DIR\n", argv[0]);
                return 1;
            }
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FAIL: --fixture-dir requires a DIR; usage: %s "
                                     "--fixture-dir DIR\n", argv[0]);
                return 1;
            }
            const std::string dir = argv[++i];
            if (dir.empty()) {
                std::fprintf(stderr, "FAIL: --fixture-dir requires a non-empty DIR; usage: %s "
                                     "--fixture-dir DIR\n", argv[0]);
                return 1;
            }
            if (dir.rfind("--", 0) == 0) {
                std::fprintf(stderr, "FAIL: --fixture-dir requires a DIR, got flag-like '%s'; "
                                     "usage: %s --fixture-dir DIR\n", dir.c_str(), argv[0]);
                return 1;
            }
            fixture_dir = dir;
            seen = true;
        } else {
            std::fprintf(stderr,
                         "FAIL: unrecognized argument '%s' (exactly one --fixture-dir DIR is "
                         "allowed); usage: %s --fixture-dir DIR\n", arg.c_str(), argv[0]);
            return 1;
        }
    }
    if (!seen) {
        std::fprintf(stderr, "FAIL: --fixture-dir is required; usage: %s --fixture-dir DIR\n",
                     argv[0]);
        return 1;
    }

    std::printf("== qa01_oracle_host_test (host-only, model-free, CUDA-free) ==\n");

    // ---- 0. sync guard: every negative fixture in the directory must be
    //         covered by this binary's class lists — an unhandled file means
    //         the generator gained a negative mode this binary does not test
    //         (fail loud; never a silent coverage gap). ----
    {
        std::vector<std::string> known_oracle, known_golden;
        for (const NegClass& nc : kOracleNegClasses)
            known_oracle.push_back(std::string("oracle_neg_") + nc.mode + ".bin");
        for (const NegClass& nc : kGoldenNegClasses)
            known_golden.push_back(std::string("golden_neg_") + nc.mode + ".bin");
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(fixture_dir, ec)) {
            if (!entry.is_regular_file()) continue;
            const std::string name = entry.path().filename().string();
            const bool is_oracle = name.rfind("oracle_neg_", 0) == 0;
            const bool is_golden = name.rfind("golden_neg_", 0) == 0;
            if (!is_oracle && !is_golden) continue;
            const std::vector<std::string>& known = is_oracle ? known_oracle : known_golden;
            bool found = false;
            for (const std::string& k : known) {
                if (k == name) { found = true; break; }
            }
            if (!found) {
                check(false, "fixture-dir sync",
                      "unhandled negative fixture '" + name +
                          "' — sync the class lists with the generator's negative modes");
            }
        }
    }

    // ---- 1. valid QWMO control: parses, carries the exact mandatory inventory ----
    {
        const std::string path = fixture_path(fixture_dir, "oracle_valid.bin");
        try {
            const qa01::MropeOracleFixture fx = qa01::parse_mrope_oracle(path);
            check(fx.cases.size() == 6, "valid oracle: exactly the six mandatory cases",
                  "case count " + std::to_string(fx.cases.size()));
            bool has_qsa = false, has_split = false, has_decode = false;
            bool has_62 = false, has_63 = false;
            bool has_d0 = false, has_dneg = false, has_dpos = false;
            for (const auto& c : fx.cases) {
                if (c.kind == qa01::kOracleQsaGrid)          has_qsa = true;
                else if (c.kind == qa01::kOracleIndexerSplit) has_split = true;
                else                                          has_decode = true;
                if (c.kind == qa01::kOracleIndexerSplit && c.split == 62) has_62 = true;
                if (c.kind == qa01::kOracleIndexerSplit && c.split == 63) has_63 = true;
                if (c.kind == qa01::kOracleDecodeDelta) {
                    if (c.rope_delta == 0)   has_d0 = true;
                    if (c.rope_delta == -34) has_dneg = true;
                    if (c.rope_delta == 5)   has_dpos = true;
                }
            }
            check(has_qsa && has_split && has_decode,
                  "valid oracle: all three MRoPE kinds present");
            check(has_62 && has_63,
                  "valid oracle: the 62+2 and 63+1 straddle splits are present");
            check(has_d0 && has_dneg && has_dpos,
                  "valid oracle: the 0/-34/+5 decode deltas are present");
        } catch (const std::exception& e) {
            check(false, "valid oracle: parses", e.what());
        }
    }

    // ---- 2. every malformed QWMO class: explicit rejection with its diagnostic ----
    for (const NegClass& nc : kOracleNegClasses) {
        const std::string path =
            fixture_path(fixture_dir, std::string("oracle_neg_") + nc.mode + ".bin");
        std::string name = std::string("oracle rejects '") + nc.mode + "'";
        try {
            (void)qa01::parse_mrope_oracle(path);
            check(false, name, "fixture was ACCEPTED (must be rejected)");
        } catch (const std::exception& e) {
            const std::string msg = e.what();
            check(msg.find(nc.diag) != std::string::npos, name,
                  "diagnostic lacks '" + std::string(nc.diag) + "': " + msg);
        }
    }

    // ---- 3. valid synthetic legacy golden: typed validation passes -------------
    qa01::GoldenValidation golden_valid;
    {
        const std::string path = fixture_path(fixture_dir, "golden_valid.bin");
        golden_valid = qa01::validate_golden_fixture(path);
        check(golden_valid.ok, "valid golden: typed validation passes", golden_valid.error);
        if (golden_valid.ok) {
            const qa01::GoldenFixture& g = golden_valid.fixture;
            check(g.img_patches_n == 96 && g.img_merged_n == 24 &&
                      g.vid_patches_n == 96 && g.vid_merged_n == 24,
                  "valid golden: geometry 96/24 patches/merged per modality");
            check(g.seq_len == 192 && g.rotary_dim == 64 && g.rope_delta == 0,
                  "valid golden: seq_len 192, rotary_dim 64, rope_delta 0");
            check(g.img_patches.size() == std::size_t(96) * 1536 &&
                      g.img_merged.size() == std::size_t(24) * 2048 &&
                      g.vid_patches.size() == std::size_t(96) * 1536 &&
                      g.vid_merged.size() == std::size_t(24) * 2048 &&
                      g.pos3d.size() == std::size_t(3) * 192 &&
                      g.mrope_cos.size() == std::size_t(192) * 64 &&
                      g.mrope_sin.size() == std::size_t(192) * 64,
                  "valid golden: payload sizes match the schema");
        }
    }

    // ---- 4. every malformed golden class: typed rejection with its diagnostic --
    for (const NegClass& nc : kGoldenNegClasses) {
        const std::string path =
            fixture_path(fixture_dir, std::string("golden_neg_") + nc.mode + ".bin");
        std::string name = std::string("golden validator rejects '") + nc.mode + "'";
        const qa01::GoldenValidation v = qa01::validate_golden_fixture(path);
        check(!v.ok, name, "fixture was ACCEPTED (must be rejected)");
        if (!v.ok) {
            check(v.error.find(nc.diag) != std::string::npos, name + " (diagnostic)",
                  "diagnostic lacks '" + std::string(nc.diag) + "': " + v.error);
        }
    }

    // ---- 5. the injected mock boundary: one callback on valid, ZERO on invalid --
    {
        qa01::MockLoaderBoundary boundary;
        if (golden_valid.ok) {
            qa01::run_validated_mock(golden_valid.fixture, "vision_fixture_mock",
                                     fixture_path(fixture_dir, "golden_valid.bin"), &boundary);
        }
        check(boundary.load_calls == 1,
              "mock: the validated fixture yields exactly one mock callback",
              "load_calls=" + std::to_string(boundary.load_calls));
    }
    {
        // The fail-closed subcase flow: the mock is handed NOTHING unless the
        // typed validation passed. Model the flow over a rejected fixture —
        // zero callbacks must result.
        const std::string path =
            fixture_path(fixture_dir, "golden_neg_g-nan-bf16.bin");
        const qa01::GoldenValidation v = qa01::validate_golden_fixture(path);
        qa01::MockLoaderBoundary boundary;
        if (v.ok) {  // never taken for a correctly rejected fixture
            qa01::run_validated_mock(v.fixture, "vision_fixture_mock", path, &boundary);
        }
        check(!v.ok && boundary.load_calls == 0,
              "mock: an invalid fixture yields zero mock callbacks",
              v.ok ? "invalid fixture was accepted"
                   : "load_calls=" + std::to_string(boundary.load_calls));
    }

    // ---- 6. UB probe note (B2-01): the INT32_MIN/MAX classes above are the
    //         UB-triggering inputs; on a UBSan build (halt_on_error=1) a clean
    //         run proves the widen-before-negate fix. ----
    std::printf("  [info] INT32_MIN/MAX delta + effective-position classes exercised "
                "(UB probe: clean exit on a UBSan build proves widen-before-negate)\n");

    // ---- 7. QA01-R01C-B1 (C-08 / C-10b / finding B2-C02): bounded
    //         regular-file fixture input. SYNTHETIC temp files ONLY (no model,
    //         no real fixture): directory / FIFO (bounded, never blocks) /
    //         cap+1 sparse / empty / short / trailing / unreadable are all
    //         rejected explicitly BEFORE any payload is trusted, and the
    //         valid exact fixture still passes through the new bounded read
    //         path. The growth/replacement guard is the post-read fstat
    //         re-check on the same fd (stat and consumed bytes are bound to
    //         ONE file description by construction; a deterministic racing
    //         test is not possible in-process — recorded as an inspection
    //         guarantee, QA01-R01C-B1). ----
    {
        const std::filesystem::path tmp =
            std::filesystem::temp_directory_path() /
            ("qa01_b1_boundary_" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(tmp);
        struct Cleanup {
            std::filesystem::path dir;
            ~Cleanup() {
                std::error_code ec;
                // restore owner permissions first (the unreadable case
                // chmod 000's a file), then remove everything
                std::filesystem::permissions(
                    dir,
                    std::filesystem::perms::owner_read | std::filesystem::perms::owner_write |
                        std::filesystem::perms::owner_exec,
                    std::filesystem::perm_options::add, ec);
                std::filesystem::remove_all(dir, ec);
            }
        } cleanup{tmp};

        // The golden parser returns a typed result; the oracle parser throws.
        auto oracle_rejects = [&](const std::string& path, const char* diag,
                                  const char* what) {
            try {
                qa01::parse_mrope_oracle(path);
                check(false, what, "fixture was ACCEPTED (must be rejected)");
            } catch (const std::exception& e) {
                const std::string err = e.what();
                check(err.find(diag) != std::string::npos, what,
                      "diagnostic lacks '" + std::string(diag) + "': " + err);
            }
        };

        // (a) the valid exact fixture passes through the bounded read path
        {
            const qa01::GoldenValidation v =
                qa01::validate_golden_fixture(fixture_path(fixture_dir, "golden_valid.bin"));
            check(v.ok, "boundary: the valid exact fixture passes the bounded read path",
                  v.ok ? "" : v.error);
        }

        // (b) a directory is rejected as non-regular BEFORE any payload read
        {
            const std::string dir = (tmp / "a-directory").string();
            std::filesystem::create_directory(dir);
            const qa01::GoldenValidation v = qa01::validate_golden_fixture(dir);
            check(!v.ok && v.error.find("not a regular file") != std::string::npos,
                  "boundary: a directory fixture is rejected (not a regular file)",
                  v.ok ? "directory was ACCEPTED" : "diagnostic: " + v.error);
            const qa01::BoundedFileProbe probe = qa01::probe_bounded_regular_file(dir);
            check(!probe.ok, "boundary: the gate probe rejects a directory",
                  probe.ok ? "probe accepted a directory" : "");
        }

        // (c) a FIFO is rejected by the BOUNDED probe — it never blocks the
        //     open (O_NONBLOCK + S_ISREG); the elapsed bound proves it.
#if !defined(_WIN32)
        {
            const std::string fifo = (tmp / "a-fifo").string();
            if (::mkfifo(fifo.c_str(), 0600) != 0) {
                check(false, "boundary: mkfifo failed (environment limitation)",
                      std::strerror(errno));
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                oracle_rejects(fifo, "not a regular file",
                               "boundary: a FIFO is rejected by the bounded probe "
                               "(no blocking open)");
                const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                            std::chrono::steady_clock::now() - t0)
                                            .count();
                check(elapsed_ms < 5000,
                      "boundary: the FIFO rejection was BOUNDED (< 5 s, no blocking open)",
                      "probe took " + std::to_string(elapsed_ms) + " ms");
            }
        }
#endif

        // (d) a cap+1 SPARSE file is rejected BEFORE any read (bounded memory)
        {
            const std::string big = (tmp / "cap-plus-one.bin").string();
            const std::uintmax_t cap_plus_one =
                static_cast<std::uintmax_t>(qa01::GoldenFixture::kMaxFileBytes) + 1;
            bool made = false;
#if !defined(_WIN32)
            {
                const int fd = ::open(big.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
                if (fd >= 0) {
                    made = (::ftruncate(fd, static_cast<off_t>(cap_plus_one)) == 0);
                    ::close(fd);
                }
            }
#endif
            if (!made) {
                check(false, "boundary: sparse cap+1 file creation failed (environment)",
                      "");
            } else {
                const qa01::GoldenValidation v = qa01::validate_golden_fixture(big);
                check(!v.ok && v.error.find("oversized") != std::string::npos,
                      "boundary: a cap+1 SPARSE file is rejected before any read",
                      v.ok ? "oversized sparse file was ACCEPTED" : "diagnostic: " + v.error);
            }
        }

        // (e) empty + short files are rejected as truncated (both parsers)
        {
            const std::string empty = (tmp / "empty.bin").string();
            { std::ofstream f(empty, std::ios::binary); }
            const qa01::GoldenValidation vg = qa01::validate_golden_fixture(empty);
            check(!vg.ok && vg.error.find("truncated") != std::string::npos,
                  "boundary: an empty golden fixture is rejected as truncated",
                  vg.ok ? "empty file was ACCEPTED" : "diagnostic: " + vg.error);
            oracle_rejects(empty, "truncated fixture",
                           "boundary: an empty oracle fixture is rejected as truncated");

            const std::string shorty = (tmp / "short.bin").string();
            {
                std::ofstream f(shorty, std::ios::binary);
                f.write("0123456789", 10);
            }
            const qa01::GoldenValidation vs = qa01::validate_golden_fixture(shorty);
            check(!vs.ok && vs.error.find("truncated") != std::string::npos,
                  "boundary: a short golden fixture is rejected as truncated",
                  vs.ok ? "short file was ACCEPTED" : "diagnostic: " + vs.error);
        }

        // (f) trailing bytes after a complete payload are rejected (both
        //     parsers): the fixture must end exactly at the last payload.
        {
            // Copy a VALID fixture from the fixture dir (the wrapper's
            // contract: oracle_valid.bin / golden_valid.bin) and append
            // trailing bytes — the source MUST exist and the copy MUST
            // materialize (a missing source is a loud test error, never a
            // silent empty file).
            auto append_trailing = [&](const char* src_name, const std::string& dst) {
                const std::string src = fixture_path(fixture_dir, src_name);
                std::ifstream in(src, std::ios::binary);
                check(in.good(),
                      std::string("boundary: the valid source fixture is readable: ") +
                          src_name,
                      "source fixture not readable: " + src);
                std::ofstream out(dst, std::ios::binary);
                out << in.rdbuf();
                out.write("TRAILING", 8);
                out.flush();
                std::error_code fec;
                const auto dst_size = std::filesystem::file_size(dst, fec);
                check(!fec && out.good() && dst_size > 8,
                      std::string("boundary: the trailing fixture materialized: ") + dst,
                      "trailing fixture materialization failed (size=" +
                          std::to_string(fec ? 0 : static_cast<unsigned long long>(dst_size)) +
                          ")");
            };

            const std::string trail = (tmp / "trailing.bin").string();
            append_trailing("golden_valid.bin", trail);
            const qa01::GoldenValidation v = qa01::validate_golden_fixture(trail);
            check(!v.ok && v.error.find("trailing bytes") != std::string::npos,
                  "boundary: trailing bytes after a golden payload are rejected",
                  v.ok ? "trailing fixture was ACCEPTED" : "diagnostic: " + v.error);

            const std::string otrail = (tmp / "oracle-trailing.bin").string();
            append_trailing("oracle_valid.bin", otrail);
            oracle_rejects(otrail, "trailing bytes",
                           "boundary: trailing bytes after the last oracle case are rejected");
        }

        // (g) an unreadable regular file is rejected explicitly (open fails;
        //     never a silent pass) — POSIX chmod; restored by the cleanup.
#if !defined(_WIN32)
        {
            const std::string unreadable = (tmp / "unreadable.bin").string();
            {
                std::ofstream f(unreadable, std::ios::binary);
                f.write("x", 1);
            }
            if (::chmod(unreadable.c_str(), 0000) != 0) {
                check(false, "boundary: chmod failed (environment limitation)",
                      std::strerror(errno));
            } else {
                const qa01::GoldenValidation v = qa01::validate_golden_fixture(unreadable);
                check(!v.ok && v.error.find("cannot open") != std::string::npos,
                      "boundary: an unreadable fixture is rejected (cannot open)",
                      v.ok ? "unreadable file was ACCEPTED" : "diagnostic: " + v.error);
                ::chmod(unreadable.c_str(), 0600);
            }
        }
#endif

        std::printf("  [info] growth/replacement guard: post-read fstat re-check on the "
                    "same fd (stat/consumed-byte desynchronization is structurally "
                    "impossible — one file description; inspection guarantee, B1)\n");
    }

    if (g_failures != 0) {
        std::printf("FAIL: qa01_oracle_host_test — %d of %d checks failed\n", g_failures,
                    g_checks);
        return 1;
    }
    std::printf("PASS: qa01_oracle_host_test (%d checks)\n", g_checks);
    return 0;
}