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
// 2. FAIL-CLOSED FINAL_LIVE AUTHORIZATION + FREEZE CLOSURE
//    (QA01-R01C-A / C-10a / finding B2-C01): QWENGINE_ALLOW_FINAL_LIVE=1 plus
//    an explicit artifact-path env var is ENV-ONLY authorization and is NOT
//    authorization. Until the QA04 freeze authorization contract exists
//    (C-07 / QA01-R01C-B), real FINAL_LIVE execution is CLOSED: a real model
//    artifact (checkpoint, drafter, adapter, vision weights, model-repo
//    fixture directory) is never opened — not even from an "authorized"
//    selection. Outcomes for an explicitly selected FINAL_LIVE subcase:
//      allow flag + path    -> QA01-FINAL-CLOSED: refused (nonzero) BEFORE any
//                              fixture resolution, artifact open or loader call
//                              (env-only authorization is not authorization);
//      path, no allow flag  -> refused with a nonzero exit BEFORE any file is
//                              opened (fail-closed);
//      no path, no flag     -> QA01-DEFERRED-LIVE with the RESERVED skip exit
//                              code 3 (recorded; the registered FINAL_LIVE
//                              CTest entry carries SKIP_RETURN_CODE 3, so CTest
//                              reports Skipped — never Passed; exit 1/2 is never
//                              skipped even if the deferral token appears in the
//                              output — QA01-R01C-A / C-02);
//      allow flag, no path  -> BLOCKED (nonzero): a missing mandatory artifact
//                              in authorized mode can never produce PASS.
//    Under the FINAL_LIVE vision identity ANY presence of the mock flag
//    (QWENGINE_QA01_MOCK_LOADER set to any value INCLUDING the empty string)
//    is refused BEFORE the gate and before any fixture resolution — a malformed
//    mock option must never fall back to real mode (C-10a / B2-C01).
//
// 3. OUTCOME TRACKING (review finding R03): every subcase in scope records
//    exactly one outcome (executed / failed / blocked / deferred-live) in an
//    OutcomeLedger; the suite's final status and exit code are derived from
//    the ledger — never from "no exception was thrown". A missing mandatory
//    fixture can therefore never produce a successful qualification.
//    Exit codes: 0 = executed (recorded deferrals listed);
//                1 = FAIL (including invalid usage — refused before any
//                    callback, fixture access or GPU use, QA01-R01C-A/C-03);
//                2 = BLOCKED (missing mandatory fixture or
//                infrastructure — explicit, never a silent pass);
//                3 = reserved SKIP (intentional FINAL_LIVE deferral only —
//                    the registered CTest entry's SKIP_RETURN_CODE 3 maps it
//                    to Skipped, never Passed; C-02).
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
// tests/qa01_guard_selftest.py. Since QA01-R01C-A (C-02) the FINAL_LIVE CTest
// entries use the RESERVED SKIP RETURN CODE (SKIP_RETURN_CODE 3), NOT an
// output regex — a token in a path or error message can never mask a failure:
//   "QA01-DEFERRED-LIVE" — a FINAL_LIVE subcase was not executed in this
//                          invocation (recorded; informational only — the skip
//                          classification comes from exit code 3, never from
//                          this token; never a silent skip).
//   "QA01-BOUNDARY"      — DORMANT since QA01-R01C-A: an explicitly authorized
//                          FINAL_LIVE subcase entering real artifact/fixture
//                          access. Real execution is CLOSED until the QA04
//                          freeze authorization contract (C-07 / C-B), so this
//                          marker must be ABSENT from every C-A invocation
//                          (the guard selftest asserts its absence everywhere).
//   "QA01-FINAL-CLOSED"  — QA01-R01C-A (C-10a): a FINAL_LIVE subcase was
//                          refused because real execution is closed pending the
//                          freeze authorization contract; no fixture, artifact
//                          or loader was accessed.
//   "BLOCKED"            — a mandatory fixture/infrastructure was unavailable;
//                          no assertions executed for it.
// ---------------------------------------------------------------------------

inline bool env_set(const char* name, std::string* out) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return false;
    if (out != nullptr) *out = v;
    return true;
}

// QA01-R01C-A (C-10a / finding B2-C01): PRESENCE check for the mock flag.
// Unlike env_set (empty value = unset), a variable set to ANY value INCLUDING
// the empty string is "present". Under a real (FINAL_LIVE) selection the mock
// flag's presence — empty, whitespace, "0", "1" or malformed — must be refused
// before fixture resolution; env_set's empty-is-unset semantics would silently
// fall through to real mode (the B2-C01 defect).
inline bool env_present(const char* name) { return std::getenv(name) != nullptr; }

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
    // fixture/infrastructure) prevents PASS (exit 2); with nothing executed the
    // only legitimate outcome is a recorded deferral — the RESERVED skip exit
    // code 3 (QA01-R01C-A / C-02). The registered FINAL_LIVE CTest entry
    // carries SKIP_RETURN_CODE 3, so CTest reports Skipped — never Passed —
    // and an exit 1/2 is NEVER skipped even if the QA01-DEFERRED-LIVE token
    // appears in a path or error message (the old SKIP_REGULAR_EXPRESSION
    // could mask a real failure that way — finding A-04/A-05). An empty ledger
    // (nothing recorded at all) also lands here: nonzero, never a silent pass.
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
                        "(recorded deferred: %s); reserved skip exit code 3 — the registered "
                        "FINAL_LIVE CTest entry carries SKIP_RETURN_CODE 3, so CTest reports "
                        "Skipped, never Passed; exit 1/2 is never skipped even if this token "
                        "appears in output (QA01-R01C-A / C-02)\n",
                        suite, join(deferred).c_str());
            return 3;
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
// Subcase selection with FULL argv validation (QA01-R01C-A / C-03; findings
// A-05/B2-C03: the old parser returned at the first --subcase match and never
// saw trailing, duplicate or conflicting arguments). The ENTIRE argv is
// validated against the four valid invocation forms BEFORE any dispatch,
// callback, fixture access or GPU use:
//   (no arguments)      -> DEFAULT dispatch: PRE_LIVE subcases ONLY (structural
//                          phase isolation, review finding R01)
//   --subcase NAME      -> explicit selection; NAME non-empty and not flag-like
//   --help | -h         -> usage; EXCLUSIVE — must be the only argument
//   --list-subcases     -> subcase table; EXCLUSIVE — must be the only argument
// Unknown, duplicate, conflicting, trailing, missing or empty arguments are
// refused with an exact diagnostic and exit 1 (nonzero before any callback).
// ---------------------------------------------------------------------------
inline std::string select_subcase(int argc, char** argv, const std::vector<Subcase>& table) {
    // Pre-scan: an empty argument anywhere is refused (it can never be a valid
    // flag or NAME; C-03 "empty options").
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] == '\0') {
            std::fprintf(stderr, "FAIL: empty argument at position %d (see --help)\n", i);
            std::exit(1);
        }
    }
    const int nargs = argc - 1;
    if (nargs == 0) {
        // default dispatch: PRE_LIVE subcases only (structural phase isolation)
    } else if (nargs == 1 &&
               (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        std::printf("usage: %s [--subcase NAME | --list-subcases]\n", argv[0]);
        std::printf("subcases (no --subcase: default dispatch runs PRE_LIVE subcases ONLY —\n"
                    "structurally; FINAL_LIVE subcases are never selected by default):\n");
        for (const auto& sc : table) {
            std::printf("  %-22s %-11s %s\n", sc.name,
                        sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
        }
        std::printf("--help and --list-subcases are exclusive: each must be the only argument.\n"
                    "FINAL_LIVE subcases require an explicit --subcase NAME; real execution stays\n"
                    "CLOSED until the QA04 freeze authorization contract exists (QA01-R01C-B / C-07):\n"
                    "allow flag + path is env-only authorization and is refused (QA01-FINAL-CLOSED)\n"
                    "before any fixture/artifact/loader access; a path without the allow flag is\n"
                    "refused (fail-closed); an unauthorized selection is recorded DEFERRED-LIVE\n"
                    "(reserved skip exit 3); an authorized selection with a missing mandatory path\n"
                    "is BLOCKED (exit 2), never PASS.\n"
                    "Exit codes: 0 = executed, 1 = FAIL (including invalid usage), 2 = BLOCKED,\n"
                    "3 = reserved SKIP (intentional deferral; CTest SKIP_RETURN_CODE 3).\n");
        std::exit(0);
    } else if (nargs == 1 && std::strcmp(argv[1], "--list-subcases") == 0) {
        for (const auto& sc : table) {
            std::printf("%s\t%s\t%s\n", sc.name,
                        sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
        }
        std::exit(0);
    } else if (nargs == 2 && std::strcmp(argv[1], "--subcase") == 0) {
        const std::string name = argv[2];
        if (name.rfind("--", 0) == 0) {
            std::fprintf(stderr, "FAIL: --subcase requires a NAME, got flag-like '%s' (see --help)\n",
                         name.c_str());
            std::exit(1);
        }
        for (const auto& sc : table) {
            if (name == sc.name) return name;
        }
        std::fprintf(stderr, "FAIL: unknown subcase '%s'; known subcases:", name.c_str());
        for (const auto& sc : table) std::fprintf(stderr, " %s", sc.name);
        std::fprintf(stderr, "\n");
        std::exit(1);
    } else {
        // Everything else: an exact diagnostic distinguishing the cause.
        const std::string a1 = argv[1];
        if (a1 == "--subcase") {
            if (nargs == 1) {
                std::fprintf(stderr, "FAIL: --subcase requires a NAME (see --help)\n");
            } else {
                // nargs >= 3: more arguments beyond the single valid NAME.
                bool duplicate = false;
                for (int i = 2; i <= nargs; ++i) {
                    if (std::strcmp(argv[i], "--subcase") == 0) { duplicate = true; break; }
                }
                if (duplicate) {
                    std::fprintf(stderr, "FAIL: duplicate --subcase — only one subcase may be "
                                         "selected (see --help)\n");
                } else {
                    std::fprintf(stderr, "FAIL: trailing argument '%s' after --subcase NAME — "
                                         "exactly one invocation form is valid (see --help)\n",
                                 argv[2]);
                }
            }
        } else if (a1 == "--help" || a1 == "-h") {
            std::fprintf(stderr, "FAIL: --help is exclusive — it must be the only argument "
                                 "(got %d arguments; see --help)\n", nargs);
        } else if (a1 == "--list-subcases") {
            std::fprintf(stderr, "FAIL: --list-subcases is exclusive — it must be the only "
                                 "argument (got %d arguments; see --help)\n", nargs);
        } else {
            std::fprintf(stderr, "FAIL: unrecognized argument '%s' (see --help)\n", a1.c_str());
        }
        std::exit(1);
    }
    return std::string();  // default dispatch: PRE_LIVE subcases only
}

// ---------------------------------------------------------------------------
// Gate for a FINAL_LIVE subcase that loads a real model artifact (pure — it
// prints diagnostics and returns a decision; the caller records the outcome
// and decides the exit code). artifact_env names the env var carrying the
// explicit artifact path.
//   allow flag + path    -> kClosed (QA01-R01C-A / C-10a): env-only
//                           authorization is NOT authorization; real execution
//                           stays CLOSED until the QA04 freeze authorization
//                           contract (C-07 / QA01-R01C-B) — the caller refuses
//                           BEFORE any fixture resolution, artifact open or
//                           loader call. kExecute is never returned by this
//                           gate in C-A; the callers' kExecute branches stay
//                           dormant as the documented C-B re-wiring point.
//   path, no allow flag  -> kRefused (fail-closed: refused BEFORE any file is
//                           opened; caller exits nonzero)
//   no path, no flag     -> kDeferredLive (recorded; reserved skip exit 3 with
//                           the QA01-DEFERRED-LIVE record)
//   allow flag, no path  -> kBlocked (authorized mode, missing mandatory
//                           artifact path; nonzero, never PASS)
// ---------------------------------------------------------------------------
enum class GateDecision { kExecute, kDeferredLive, kRefused, kBlocked, kClosed };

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
    // QA01-R01C-A (C-10a / finding B2-C01): allow flag + path is env-only
    // authorization. Real FINAL_LIVE execution is CLOSED until the QA04 freeze
    // authorization contract exists (C-07 / QA01-R01C-B): refuse BEFORE any
    // fixture resolution, artifact open or loader call. The kExecute return is
    // gone — the callers' kExecute branches stay dormant as the documented
    // C-B re-wiring point and are unreachable until then.
    std::printf("QA01-FINAL-CLOSED: %s — real FINAL_LIVE execution is CLOSED pending the QA04 "
                "freeze authorization contract (QA01-R01C-B / C-07); QWENGINE_ALLOW_FINAL_LIVE=1 "
                "plus %s is env-only authorization and is NOT authorization; no fixture, artifact "
                "or loader was accessed\n",
                subcase, artifact_env);
    return GateResult{GateDecision::kClosed, std::string()};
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
