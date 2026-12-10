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
// 4. SHARED CUDA-INDEPENDENT DISPATCH CONTRACT (QA01-R01C-A-R02 / CA2-04):
//    ONE pure selection routine (plan_dispatch — no exit, no env reads, no
//    I/O) plus the suite plan tables (tests/qa01_suite_plans.h — the SINGLE
//    SOURCE) are consumed identically by the three mixed-suite executables
//    AND by the host-only dispatch contract test
//    (tests/qa01_dispatch_host_test.cpp). Default dispatch selects exactly
//    the DEFAULT-ELIGIBLE subcases (Subcase::default_eligible) under clean
//    AND contaminated environments with zero gate/loader calls; the host
//    test injects synthetic callbacks and asserts the exact selection, so
//    the contract is proven without CUDA and without a real loader, and a
//    negative case detects an intentionally altered plan.
//
// 5. HONEST LEDGER CLASSIFICATION (QA01-R01C-A-R02 / CA2-02): the exit-code
//    classification is plan-aware — an EMPTY ledger is an execution failure
//    (rc 1; never the old reserved-skip 3); duplicate / contradictory /
//    unknown subcase or outcome records are rc 1; the reserved skip rc 3
//    requires an ELIGIBLE explicit recorded deferral (exactly the explicitly
//    selected FINAL_LIVE subcase, nothing executed); a default structural
//    deferral is valid only WITH the required pre execution; executed +
//    unexpected deferred never implies success.
//
// No developer absolute paths are permitted in test code: fixture/artifact
// locations come only from the explicit env vars named below.
#pragma once

#include "qa01_bounded_file.h"  // QA01-R01C-B1: bounded regular-file fixture gate probe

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
    // QA01-R01C-A-R02 / CA2-04: default-dispatch eligibility — TRUE: the
    // subcase runs under default dispatch (no --subcase); FALSE: reachable
    // only through an explicit --subcase NAME selection. FINAL_LIVE subcases
    // are always FALSE (structural phase isolation). A PRE_LIVE subcase is
    // FALSE only when it is deliberately explicit-only (vision_fixture_mock:
    // its fixture channel is supplied by the sanctioned runner, never
    // implicitly by default dispatch — QA01-R01B-R02 / B-R02-03).
    bool default_eligible;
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
// Shared CUDA-independent dispatch contract (QA01-R01C-A-R02 / CA2-04).
//
// ONE pure selection routine consumed identically by (a) the three mixed-suite
// executables (test_loop, test_text_and_spec, test_vision_mrope) and (b) the
// host-only dispatch contract test (tests/qa01_dispatch_host_test.cpp), which
// injects synthetic callbacks and asserts the exact selection — so the
// default-dispatch proof runs over the SAME code and the SAME plan tables
// (tests/qa01_suite_plans.h — single source) the executables run, with zero
// real-loader calls and no CUDA.
//
// FULL argv validation (QA01-R01C-A / C-03; findings A-05/B2-C03: the old
// parser returned at the first --subcase match and never saw trailing,
// duplicate or conflicting arguments). The ENTIRE argv is validated against
// the four valid invocation forms BEFORE any dispatch, callback, fixture
// access or GPU use:
//   (no arguments)      -> DEFAULT dispatch: every DEFAULT-ELIGIBLE subcase
//                          (Subcase::default_eligible — PRE_LIVE only by
//                          construction; FINAL_LIVE and deliberately
//                          explicit-only PRE_LIVE cases such as
//                          vision_fixture_mock are NEVER selected by default —
//                          structural phase isolation, review finding R01);
//                          the FINAL_LIVE subcases become the plan's
//                          structural deferrals.
//   --subcase NAME      -> explicit selection of exactly NAME (any phase; the
//                          FINAL_LIVE gate decides execution, never this
//                          selection layer)
//   --help | -h         -> usage; EXCLUSIVE — must be the only argument
//   --list-subcases     -> subcase table; EXCLUSIVE — must be the only argument
// Unknown, duplicate, conflicting, trailing, missing or empty arguments are
// refused with an exact diagnostic (plan.ok=false; enforce_dispatch prints it
// and exits 1 in the executables — BEFORE any callback, fixture access or GPU
// use).
//
// plan_dispatch is PURE: no exit, no env reads, no I/O — diagnostics come back
// in DispatchPlanResult::error so the host test can assert them without
// killing its own process.
// ---------------------------------------------------------------------------
enum class DispatchIntent { kRun, kHelp, kListSubcases };

struct DispatchPlanResult {
    bool ok = false;                           // false => error holds the exact diagnostic
    std::string error;                         // exact diagnostic when !ok
    DispatchIntent intent = DispatchIntent::kRun;
    bool is_default = false;                   // true: no --subcase argument
    std::string explicit_case;                 // valid only when !is_default
    std::vector<const Subcase*> selected;      // ordered: the cases to execute
    std::vector<const Subcase*> deferred;      // ordered: structural deferrals (default dispatch)
    const std::vector<Subcase>* table = nullptr;  // the plan this result was computed from
};

inline DispatchPlanResult plan_dispatch(const std::vector<Subcase>& table,
                                        int argc, const char* const* argv) {
    DispatchPlanResult r;
    r.table = &table;
    // Pre-scan: an empty argument anywhere is refused (it can never be a valid
    // flag or NAME; C-03 "empty options").
    for (int i = 1; i < argc; ++i) {
        if (argv[i][0] == '\0') {
            r.error = "FAIL: empty argument at position " + std::to_string(i) + " (see --help)";
            return r;
        }
    }
    const int nargs = argc - 1;
    if (nargs == 0) {
        // DEFAULT dispatch: every default-eligible subcase (structural phase
        // isolation: FINAL_LIVE and explicit-only PRE_LIVE cases are excluded);
        // the FINAL_LIVE subcases are the structural deferrals.
        r.ok = true;
        r.is_default = true;
        for (const auto& sc : table) {
            if (sc.default_eligible) r.selected.push_back(&sc);
            if (sc.phase == Phase::kFinalLive) r.deferred.push_back(&sc);
        }
        return r;
    }
    if (nargs == 1 &&
        (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        r.ok = true;
        r.intent = DispatchIntent::kHelp;
        return r;
    }
    if (nargs == 1 && std::strcmp(argv[1], "--list-subcases") == 0) {
        r.ok = true;
        r.intent = DispatchIntent::kListSubcases;
        return r;
    }
    if (nargs == 2 && std::strcmp(argv[1], "--subcase") == 0) {
        const std::string name = argv[2];
        if (name.rfind("--", 0) == 0) {
            r.error = "FAIL: --subcase requires a NAME, got flag-like '" + name + "' (see --help)";
            return r;
        }
        for (const auto& sc : table) {
            if (name == sc.name) {
                r.ok = true;
                r.explicit_case = name;
                r.selected.push_back(&sc);
                return r;
            }
        }
        std::string known;
        for (const auto& sc : table) known += std::string(" ") + sc.name;
        r.error = "FAIL: unknown subcase '" + name + "'; known subcases:" + known;
        return r;
    }
    // Everything else: an exact diagnostic distinguishing the cause.
    const std::string a1 = argv[1];
    if (a1 == "--subcase") {
        if (nargs == 1) {
            r.error = "FAIL: --subcase requires a NAME (see --help)";
        } else {
            // nargs >= 3: more arguments beyond the single valid NAME.
            bool duplicate = false;
            for (int i = 2; i <= nargs; ++i) {
                if (std::strcmp(argv[i], "--subcase") == 0) { duplicate = true; break; }
            }
            if (duplicate) {
                r.error = "FAIL: duplicate --subcase — only one subcase may be selected (see --help)";
            } else {
                r.error = "FAIL: trailing argument '" + std::string(argv[2]) +
                          "' after --subcase NAME — exactly one invocation form is valid (see --help)";
            }
        }
    } else if (a1 == "--help" || a1 == "-h") {
        r.error = "FAIL: --help is exclusive — it must be the only argument (got " +
                  std::to_string(nargs) + " arguments; see --help)";
    } else if (a1 == "--list-subcases") {
        r.error = "FAIL: --list-subcases is exclusive — it must be the only argument (got " +
                  std::to_string(nargs) + " arguments; see --help)";
    } else {
        r.error = "FAIL: unrecognized argument '" + a1 + "' (see --help)";
    }
    return r;
}

// Suite-facing wrapper around plan_dispatch (QA01-R01C-A-R02 / CA2-04): the
// exact process behavior lives HERE so the pure selection above stays
// host-testable. Invalid argv: the exact diagnostic to stderr and exit 1
// (BEFORE any callback, fixture access or GPU use). --help / --list-subcases:
// the established output and exit 0. kRun: returns; the caller proceeds with
// plan.selected / plan.deferred.
inline void enforce_dispatch(const DispatchPlanResult& plan, const char* argv0) {
    if (!plan.ok) {
        std::fprintf(stderr, "%s\n", plan.error.c_str());
        std::exit(1);
    }
    const std::vector<Subcase>& table = *plan.table;
    if (plan.intent == DispatchIntent::kHelp) {
        std::printf("usage: %s [--subcase NAME | --list-subcases]\n", argv0);
        std::printf("subcases (no --subcase: default dispatch runs the DEFAULT-ELIGIBLE subcases\n"
                    "only — structurally PRE_LIVE; FINAL_LIVE and explicitly-flagged PRE_LIVE\n"
                    "subcases are never selected by default):\n");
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
    }
    if (plan.intent == DispatchIntent::kListSubcases) {
        for (const auto& sc : table) {
            std::printf("%s\t%s\t%s\n", sc.name,
                        sc.phase == Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE", sc.description);
        }
        std::exit(0);
    }
}

// ---------------------------------------------------------------------------
// Per-subcase outcome ledger (review finding R03; QA01-R01C-A-R02 / CA2-02
// plan-aware classification).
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
    // code, classifying EVERY recorded outcome against the dispatch plan the
    // invocation actually ran (QA01-R01C-A-R02 / CA2-02):
    //   empty ledger                -> 1 (execution failure — never the old
    //                                 reserved-skip 3, never a pass)
    //   unknown subcase / duplicate
    //   record / contradictory
    //   outcomes / unknown outcome  -> 1 (the ledger is not an honest record)
    //   failed                      -> 1 (dominates)
    //   blocked                     -> 2
    //   full pre execution          -> 0 (default dispatch: every default-
    //                                 eligible subcase executed; the recorded
    //                                 structural FINAL_LIVE deferrals are
    //                                 listed)
    //   eligible explicit recorded
    //   deferral (exactly the
    //   explicitly selected FINAL_LIVE subcase, nothing executed) -> 3 (the
    //                                 RESERVED skip code; the registered
    //                                 FINAL_LIVE CTest entry carries
    //                                 SKIP_RETURN_CODE 3, so CTest reports
    //                                 Skipped — never Passed; exit 1/2 is
    //                                 never skipped even if the
    //                                 QA01-DEFERRED-LIVE token appears in a
    //                                 path or error message — C-02)
    //   default structural deferral
    //   WITHOUT the required pre
    //   execution / executed +
    //   unexpected deferred         -> 1 (never implies success)
    int finish(const char* suite, const DispatchPlanResult& plan) const {
        const std::vector<Subcase>& table = *plan.table;
        // (1) An EMPTY ledger is an execution failure — never a deferral and
        //     never a pass (CA2-02: the pre-R02 code landed an empty ledger on
        //     the reserved skip code 3).
        if (entries_.empty()) {
            std::fprintf(stderr,
                         "FAIL %s: empty outcome ledger — no subcase outcome was recorded; an "
                         "empty ledger is an execution failure, never a deferral and never a pass "
                         "(QA01-R01C-A-R02 / CA2-02)\n",
                         suite);
            return 1;
        }
        // (2) Structural honesty: every record must carry a known outcome, a
        //     subcase declared in the plan, and be recorded EXACTLY ONCE with
        //     one outcome (duplicate / contradictory records are unknown-state
        //     records — rc 1).
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const OutcomeEntry& e = entries_[i];
            bool known = false;
            switch (e.outcome) {
                case Outcome::kExecuted:
                case Outcome::kFailed:
                case Outcome::kBlocked:
                case Outcome::kDeferredLive: known = true; break;
            }
            if (!known) {
                std::printf("FAIL %s: subcase '%s' carries an unknown outcome value — the ledger "
                            "cannot classify it (execution failure; QA01-R01C-A-R02 / CA2-02)\n",
                            suite, e.subcase.c_str());
                return 1;
            }
            bool declared = false;
            for (const auto& sc : table) {
                if (e.subcase == sc.name) { declared = true; break; }
            }
            if (!declared) {
                std::printf("FAIL %s: recorded outcome for UNKNOWN subcase '%s' — not declared in "
                            "the suite plan (QA01-R01C-A-R02 / CA2-02)\n",
                            suite, e.subcase.c_str());
                return 1;
            }
            for (std::size_t j = 0; j < i; ++j) {
                if (entries_[j].subcase == e.subcase) {
                    std::printf("FAIL %s: %s outcome record for subcase '%s' — every subcase "
                                "records exactly one outcome (QA01-R01C-A-R02 / CA2-02)\n",
                                suite,
                                entries_[j].outcome == e.outcome ? "duplicate" : "contradictory",
                                e.subcase.c_str());
                    return 1;
                }
            }
        }
        // (3) Classify the recorded outcomes.
        std::vector<std::string> executed, failed, blocked, deferred;
        for (const OutcomeEntry& e : entries_) {
            switch (e.outcome) {
                case Outcome::kExecuted:     executed.push_back(e.subcase); break;
                case Outcome::kFailed:       failed.push_back(e.subcase);   break;
                case Outcome::kBlocked:      blocked.push_back(e.subcase);  break;
                case Outcome::kDeferredLive: deferred.push_back(e.subcase); break;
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
        // (4) The expected deferral set of THIS invocation: default dispatch
        //     structurally defers every FINAL_LIVE subcase; an explicit
        //     invocation defers only its explicitly selected FINAL_LIVE
        //     subcase (if any). Executed + unexpected deferred never implies
        //     success (CA2-02).
        std::vector<std::string> expected_deferred;
        if (plan.is_default) {
            for (const auto& sc : table) {
                if (sc.phase == Phase::kFinalLive) expected_deferred.push_back(sc.name);
            }
        } else {
            for (const auto& sc : table) {
                if (sc.name == plan.explicit_case && sc.phase == Phase::kFinalLive) {
                    expected_deferred.push_back(sc.name);
                }
            }
        }
        auto same_set = [](const std::vector<std::string>& a, const std::vector<std::string>& b) {
            if (a.size() != b.size()) return false;
            for (const std::string& x : a) {
                bool found = false;
                for (const std::string& y : b) if (x == y) { found = true; break; }
                if (!found) return false;
            }
            return true;
        };
        if (!same_set(deferred, expected_deferred)) {
            std::printf("FAIL %s: recorded deferral(s) [%s] do not match this invocation's "
                        "expected structural deferral(s) [%s] — executed + unexpected deferred "
                        "never implies success (QA01-R01C-A-R02 / CA2-02)\n",
                        suite, join(deferred).c_str(), join(expected_deferred).c_str());
            return 1;
        }
        // (5) Every executed subcase must be one this invocation selected.
        for (const std::string& name : executed) {
            bool selected = false;
            for (const Subcase* sc : plan.selected) {
                if (name == sc->name) { selected = true; break; }
            }
            if (!selected) {
                std::printf("FAIL %s: executed subcase '%s' was not selected by this invocation "
                            "(QA01-R01C-A-R02 / CA2-02)\n", suite, name.c_str());
                return 1;
            }
        }
        if (executed.empty()) {
            if (plan.is_default) {
                // Default dispatch recorded ONLY structural FINAL_LIVE
                // deferrals: the required PRE_LIVE execution is missing.
                std::printf("FAIL %s: default dispatch recorded only structural FINAL_LIVE "
                            "deferrals — the required PRE_LIVE execution is missing (a default "
                            "structural deferral is valid only WITH the required pre execution; "
                            "QA01-R01C-A-R02 / CA2-02)\n", suite);
                return 1;
            }
            // Eligible explicit recorded deferral — the ONLY legitimate
            // nothing-executed outcome: exactly the explicitly selected
            // FINAL_LIVE subcase, unauthorized (the gate recorded
            // kDeferredLive). Reserved skip exit code 3.
            std::printf("QA01-DEFERRED-LIVE: %s — no subcase executed in this invocation "
                        "(recorded deferred: %s); reserved skip exit code 3 — the registered "
                        "FINAL_LIVE CTest entry carries SKIP_RETURN_CODE 3, so CTest reports "
                        "Skipped, never Passed; exit 1/2 is never skipped even if this token "
                        "appears in output (QA01-R01C-A / C-02)\n",
                        suite, join(deferred).c_str());
            return 3;
        }
        // (6) Default dispatch success requires the REQUIRED pre execution:
        //     every default-eligible subcase must have executed (failed /
        //     blocked already returned above).
        if (plan.is_default) {
            for (const auto& sc : table) {
                if (!sc.default_eligible) continue;
                bool done = false;
                for (const std::string& name : executed) {
                    if (name == sc.name) { done = true; break; }
                }
                if (!done) {
                    std::printf("FAIL %s: required pre subcase '%s' has no recorded execution in "
                                "a default dispatch (QA01-R01C-A-R02 / CA2-02)\n",
                                suite, sc.name);
                    return 1;
                }
            }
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
// Subcase selection: see the SHARED DISPATCH CONTRACT above
// (plan_dispatch / enforce_dispatch — QA01-R01C-A-R02 / CA2-04). The old
// select_subcase (exit-on-error string parser) is replaced by the pure
// plan_dispatch + the suite-facing enforce_dispatch wrapper, consumed
// identically by the executables and the host-only dispatch contract test.
// ---------------------------------------------------------------------------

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
    // QA01-R01C-B1 (C-08 / C-10b / finding B2-C02): the gate probe is a
    // BOUNDED regular-file check on one file descriptor (O_NONBLOCK open +
    // fstat S_ISREG) — a FIFO never blocks it, a directory is never accepted
    // as "readable", and the check happens BEFORE any payload open.
    const BoundedFileProbe probe = probe_bounded_regular_file(path);
    if (!probe.ok) {
        std::fprintf(stderr, "FAIL(fixture): %s — %s=%s %s\n",
                     subcase, fixture_env, path.c_str(), probe.error.c_str());
        return FixtureResult{FixtureDecision::kFailedMissing, std::string()};
    }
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
// subcase with a recorded QA01-DEFERRED-LIVE note — the plan's deferred set
// (QA01-R01C-A-R02 / CA2-04: the SAME selection layer the host dispatch
// contract test consumes). The gate and the loaders are never called and the
// artifact env vars are never read for these subcases, so a contaminated
// environment cannot change this outcome (review finding R01).
// ---------------------------------------------------------------------------
inline void note_structural_deferrals(const DispatchPlanResult& plan, OutcomeLedger* ledger) {
    for (const Subcase* sc : plan.deferred) {
        std::printf("QA01-DEFERRED-LIVE: %s — structurally excluded from default dispatch "
                    "(default runs the default-eligible PRE_LIVE subcases only); FINAL_LIVE "
                    "requires explicit --subcase %s plus QWENGINE_ALLOW_FINAL_LIVE=1 and its "
                    "explicit artifact env var\n",
                    sc->name, sc->name);
        if (ledger != nullptr) ledger->record(sc->name, Outcome::kDeferredLive);
    }
}

}  // namespace qa01
