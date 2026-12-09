// QA01: shared subcase dispatch, fail-closed FINAL_LIVE guard, and per-subcase
// outcome tracking for test executables (tests/qa01_guards.h).
//
// Purpose (QA01-V00 + QA01-R01A review remediation, findings R01/R02/R03):
//
// 1. STRUCTURAL PHASE ISOLATION (review finding R01 — P0 freeze boundary):
//    Default suite dispatch (no --subcase) selects PRE_LIVE subcases ONLY, by
//    construction. A FINAL_LIVE subcase is reachable only through an explicit
//    --subcase NAME selection; default dispatch never calls the FINAL_LIVE
//    gate, never reads the artifact env vars and never reaches a real artifact
//    loader — so a contaminated environment cannot change the phase
//    classification of a PRE_LIVE invocation.
//
// 2. FAIL-CLOSED FINAL_LIVE AUTHORIZATION:
//    A real model artifact (checkpoint, drafter, adapter, vision weights,
//    model-repo fixture directory) is opened only when ALL of:
//      1. the subcase is explicitly selected (--subcase NAME), AND
//      2. QWENGINE_ALLOW_FINAL_LIVE=1 is set, AND
//      3. an explicit artifact-path env var is provided.
//    Outcomes for an explicitly selected FINAL_LIVE subcase:
//      allow flag + path    -> QA01-BOUNDARY marker, then artifact access;
//      path, no allow flag  -> refused with a nonzero exit BEFORE any file is
//                              opened (fail-closed);
//      no path, no flag     -> QA01-DEFERRED-LIVE (recorded; the registered
//                              FINAL_LIVE CTest entry carries SKIP_REGULAR_EXPRESSION
//                              "QA01-DEFERRED-LIVE", so CTest reports Skipped,
//                              never Passed);
//      allow flag, no path  -> BLOCKED (nonzero): a missing mandatory artifact
//                              in authorized mode can never produce PASS.
//
// 3. OUTCOME TRACKING (review finding R03): every subcase in scope records
//    exactly one outcome (executed / failed / blocked / deferred-live) in an
//    OutcomeLedger; the suite's final status and exit code are derived from
//    the ledger — never from "no exception was thrown". A missing mandatory
//    fixture can therefore never produce a successful qualification.
//    Exit codes: 0 = executed (recorded deferrals listed) or deferred;
//                1 = FAIL; 2 = BLOCKED (missing mandatory fixture or
//                infrastructure — explicit, never a silent pass).
//
// No developer absolute paths are permitted in test code: fixture/artifact
// locations come only from the explicit env vars named below.
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace qa01 {

enum class Phase { kPreLive, kFinalLive };

struct Subcase {
    const char* name;
    Phase phase;
    const char* description;
};

// ---------------------------------------------------------------------------
// Machine-readable result tokens. These are matched by
// tests/qa01_guard_selftest.py and by the SKIP_REGULAR_EXPRESSION property of the
// registered FINAL_LIVE CTest entries (tests/CMakeLists.txt):
//   "QA01-DEFERRED-LIVE" — a FINAL_LIVE subcase was not executed in this
//                          invocation (recorded; never a silent skip).
//   "QA01-BOUNDARY"      — an explicitly authorized FINAL_LIVE subcase is
//                          entering real artifact/fixture access (instrumented
//                          boundary used by the guard selftest).
//   "BLOCKED"            — a mandatory fixture/infrastructure was unavailable;
//                          no assertions executed for it.
// ---------------------------------------------------------------------------

inline bool env_set(const char* name, std::string* out) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (out != nullptr) *out = v;
    return true;
}

inline bool final_live_allow_flag_set() {
    const char* v = std::getenv("QWENGINE_ALLOW_FINAL_LIVE");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// ---------------------------------------------------------------------------
// Per-subcase outcome ledger (review finding R03).
// ---------------------------------------------------------------------------
enum class Outcome {
    kExecuted,     // assertions ran to completion and passed
    kFailed,       // assertions ran and failed, or the guard refused input
    kBlocked,      // mandatory fixture/infrastructure unavailable; nothing ran for it
    kDeferredLive, // FINAL_LIVE subcase not executed in this invocation (recorded)
};

struct OutcomeEntry {
    std::string subcase;
    Outcome outcome;
};

struct OutcomeLedger {
    void record(const std::string& subcase, Outcome outcome) {
        entries_.push_back(OutcomeEntry{subcase, outcome});
    }

    const std::vector<OutcomeEntry>& entries() const { return entries_; }

    // Prints the honest aggregate for the suite and returns the process exit
    // code. A failure dominates; a blocked subcase (missing mandatory
    // fixture/infrastructure) prevents PASS (exit 2); with nothing executed
    // the only legitimate outcome is a recorded deferral (exit 0, with the
    // QA01-DEFERRED-LIVE token so the registered FINAL_LIVE CTest entry is
    // Skipped via SKIP_REGULAR_EXPRESSION, never Passed).
    int finish(const char* suite) const {
        std::vector<std::string> executed, failed, blocked, deferred;
        for (const OutcomeEntry& e : entries_) {
            switch (e.outcome) {
                case Outcome::kExecuted:      executed.push_back(e.subcase); break;
                case Outcome::kFailed:        failed.push_back(e.subcase);   break;
                case Outcome::kBlocked:       blocked.push_back(e.subcase);  break;
                case Outcome::kDeferredLive:  deferred.push_back(e.subcase); break;
            }
        }
        auto join = [](const std::vector<std::string>& v) {
            std::string s;
            for (std::size_t i = 0; i < v.size(); ++i) {
                if (i != 0) s += ", ";
                s += v[i];
            }
            return s;
        };
        if (!failed.empty()) {
            std::printf("FAIL %s: failed subcase(s): %s\n", suite, join(failed).c_str());
            return 1;
        }
        if (!blocked.empty()) {
            std::printf("BLOCKED %s: blocked subcase(s): %s — a mandatory fixture or "
                        "infrastructure was unavailable; no assertions executed for it "
                        "(a missing mandatory fixture can never produce PASS)\n",
                        suite, join(blocked).c_str());
            return 2;
        }
        if (executed.empty()) {
            std::printf("QA01-DEFERRED-LIVE: %s — no subcase executed in this invocation "
                        "(recorded deferred: %s)\n",
                        suite, join(deferred).c_str());
            return 0;
        }
        std::printf("PASS %s (executed: %s; recorded deferred: %s)\n", suite,
                    join(executed).c_str(),
                    deferred.empty() ? "none" : join(deferred).c_str());
        return 0;
    }

private:
    std::vector<OutcomeEntry> entries_;
};

// ---------------------------------------------------------------------------
// Subcase selection. Parses "--subcase NAME", "--list-subcases" and "--help".
// Returns the explicitly selected subcase name, or an empty string for the
// DEFAULT dispatch — which runs PRE_LIVE subcases ONLY (structural phase
// isolation, review finding R01). Unknown subcases or malformed usage print a
// diagnostic and exit 1.
// ---------------------------------------------------------------------------
inline std::string select_subcase(int argc, char** argv, const std::vector<Subcase>& table) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::printf("usage: %s [--subcase NAME | --list-subcases]\n", argv[0]);
            std::printf("subcases (no --subcase: default dispatch runs PRE_LIVE subcases ONLY —\n"
                        "structurally; FINAL_LIVE subcases are never selected by default):\n");
            for (const auto& sc : table) {
                std::printf("  %-22s %-11s %s\n", sc.name,
                            sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
            }
            std::printf("FINAL_LIVE subcases require explicit --subcase NAME plus\n"
                        "QWENGINE_ALLOW_FINAL_LIVE=1 plus their explicit artifact env var; a path\n"
                        "without the allow flag is refused (fail-closed); an authorized selection\n"
                        "with a missing mandatory path is BLOCKED (exit 2), never PASS.\n"
                        "Exit codes: 0 = executed (or recorded deferral), 1 = FAIL, 2 = BLOCKED.\n");
            std::exit(0);
        }
        if (arg == "--list-subcases") {
            for (const auto& sc : table) {
                std::printf("%s\t%s\t%s\n", sc.name,
                            sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
            }
            std::exit(0);
        }
        if (arg == "--subcase") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "FAIL: --subcase requires a NAME (see --help)\n");
                std::exit(1);
            }
            const std::string name = argv[++i];
            for (const auto& sc : table) {
                if (name == sc.name) return name;
            }
            std::fprintf(stderr, "FAIL: unknown subcase '%s'; known subcases:", name.c_str());
            for (const auto& sc : table) std::fprintf(stderr, " %s", sc.name);
            std::fprintf(stderr, "\n");
            std::exit(1);
        }
        std::fprintf(stderr, "FAIL: unrecognized argument '%s' (see --help)\n", arg.c_str());
        std::exit(1);
    }
    return std::string();  // default dispatch: PRE_LIVE subcases only
}

// ---------------------------------------------------------------------------
// Gate for a FINAL_LIVE subcase that loads a real model artifact (pure — it
// prints diagnostics and returns a decision; the caller records the outcome
// and decides the exit code). artifact_env names the env var carrying the
// explicit artifact path.
//   allow flag + path    -> kExecute (path is valid; caller proceeds and must
//                           print note_boundary before artifact access)
//   path, no allow flag  -> kRefused (fail-closed: refused BEFORE any file is
//                           opened; caller exits nonzero)
//   no path, no flag     -> kDeferredLive (recorded; exit 0 with the
//                           QA01-DEFERRED-LIVE token)
//   allow flag, no path  -> kBlocked (authorized mode, missing mandatory
//                           artifact path; nonzero, never PASS)
// ---------------------------------------------------------------------------
enum class GateDecision { kExecute, kDeferredLive, kRefused, kBlocked };

struct GateResult {
    GateDecision decision;
    std::string path;  // valid only for kExecute
};

inline GateResult gate_final_live(const char* subcase, const char* artifact_env) {
    std::string path;
    const bool provided = env_set(artifact_env, &path);
    const bool allowed  = final_live_allow_flag_set();
    if (provided && !allowed) {
        std::fprintf(stderr,
                     "FAIL(guard): %s — %s=%s was provided without QWENGINE_ALLOW_FINAL_LIVE=1; "
                     "refusing to open the real model artifact (fail-closed; FINAL_LIVE only after "
                     "QA04).\n",
                     subcase, artifact_env, path.c_str());
        return GateResult{GateDecision::kRefused, std::string()};
    }
    if (!provided && !allowed) {
        std::printf("QA01-DEFERRED-LIVE: %s — no artifact path requested via the explicit env var "
                    "(real artifacts load only in FINAL_LIVE after QA04, with an explicit --subcase "
                    "selection, QWENGINE_ALLOW_FINAL_LIVE=1 and the explicit artifact env var)\n",
                    subcase);
        return GateResult{GateDecision::kDeferredLive, std::string()};
    }
    if (allowed && !provided) {
        std::fprintf(stderr,
                     "BLOCKED(guard): %s — QWENGINE_ALLOW_FINAL_LIVE=1 is set but %s is not "
                     "provided; the mandatory artifact path is missing (a missing mandatory "
                     "fixture can never produce PASS)\n",
                     subcase, artifact_env);
        return GateResult{GateDecision::kBlocked, std::string()};
    }
    return GateResult{GateDecision::kExecute, path};
}

// ---------------------------------------------------------------------------
// Gate for a subcase with a mandatory fixture (e.g. the golden tensors).
// There is NO fallback path. A missing mandatory fixture is BLOCKED — never
// a silent skip and never PASS (review finding R03).
//   unset          -> kBlockedAbsent (recorded BLOCKED; nonzero)
//   set, missing   -> kFailedMissing (hard failure; nonzero)
//   set, exists    -> kExecute (format/semantic validation belongs to the
//                     caller, before any allocation or CUDA context)
// ---------------------------------------------------------------------------
enum class FixtureDecision { kExecute, kFailedMissing, kBlockedAbsent };

struct FixtureResult {
    FixtureDecision decision;
    std::string path;  // valid only for kExecute
};

inline FixtureResult gate_fixture(const char* subcase, const char* fixture_env) {
    std::string path;
    if (!env_set(fixture_env, &path)) {
        std::printf("BLOCKED(fixture): %s — %s not provided; the mandatory fixture is unavailable "
                    "on this host (explicit, recorded; no hardcoded fallback path; a missing "
                    "mandatory fixture can never produce PASS)\n",
                    subcase, fixture_env);
        return FixtureResult{FixtureDecision::kBlockedAbsent, std::string()};
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "FAIL(fixture): %s — %s=%s does not exist or is not readable\n",
                     subcase, fixture_env, path.c_str());
        return FixtureResult{FixtureDecision::kFailedMissing, std::string()};
    }
    std::fclose(f);
    return FixtureResult{FixtureDecision::kExecute, path};
}

// ---------------------------------------------------------------------------
// Instrumented boundary marker (review finding R01 testability): printed
// immediately before an explicitly authorized FINAL_LIVE subcase enters real
// artifact/fixture access. The guard selftest asserts its ABSENCE for default
// (PRE_LIVE) invocations under a contaminated environment, and its PRESENCE
// for explicitly authorized FINAL_LIVE selections (mock paths only).
// ---------------------------------------------------------------------------
inline void note_boundary(const char* subcase, const char* artifact_env, const std::string& path) {
    std::printf("QA01-BOUNDARY: %s — FINAL_LIVE authorized; entering real artifact/fixture access "
                "(%s=%s)\n",
                subcase, artifact_env, path.c_str());
}

// ---------------------------------------------------------------------------
// Default dispatch (no --subcase): structurally exclude every FINAL_LIVE
// subcase with a recorded QA01-DEFERRED-LIVE note. The gate and the loaders
// are never called and the artifact env vars are never read for these
// subcases, so a contaminated environment cannot change this outcome
// (review finding R01).
// ---------------------------------------------------------------------------
inline void note_structural_deferrals(const std::vector<Subcase>& table, OutcomeLedger* ledger) {
    for (const auto& sc : table) {
        if (sc.phase != Phase::kFinalLive) continue;
        std::printf("QA01-DEFERRED-LIVE: %s — structurally excluded from default dispatch "
                    "(default runs PRE_LIVE subcases only); FINAL_LIVE requires explicit "
                    "--subcase %s plus QWENGINE_ALLOW_FINAL_LIVE=1 and its explicit artifact env "
                    "var\n",
                    sc.name, sc.name);
        if (ledger != nullptr) ledger->record(sc.name, Outcome::kDeferredLive);
    }
}

}  // namespace qa01
