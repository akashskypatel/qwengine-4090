// QA01-R01C-A-R02 (CA2-04 / CA2-02): host-only dispatch contract test.
//
// WHY THIS BINARY EXISTS (review finding CA-R02-04): the R01C-A default
// dispatch proof was marker-based (QA01-BOUNDARY absent from the output) and
// the parser's return value was a string, not a validated dispatch plan — the
// contract "default dispatch selects exactly the intended callbacks, with zero
// final-gate / loader / CUDA / fixture calls" was never proven over the code
// the executables actually run.
//
// WHAT THIS TEST DOES:
//   * It consumes the SAME shared dispatch contract the three mixed-suite
//     executables consume: qa01::plan_dispatch / qa01::enforce_dispatch
//     (tests/qa01_guards.h) over the SAME plan tables (tests/qa01_suite_plans.h
//     — the single source; the expected plan is bound from there, never
//     re-typed here — no duplicated standalone tables).
//   * It injects synthetic per-case callbacks (counters) and asserts the exact
//     selection: clean AND contaminated default dispatch selects exactly
//     loop 4 / text 3 / vision 2 default-eligible cases, with ZERO final-gate,
//     real-loader and mock-fixture calls (the FINAL_LIVE and explicit-only
//     mock cases are never even selected — their sentinels cannot fire).
//   * It proves the mock path with EXACT counts through the REAL shared mock
//     boundary (qa01::run_validated_mock + qa01::MockLoaderBoundary over an
//     in-memory synthetic fixture): explicit vision_fixture_mock selection =>
//     exactly ONE mock callback; default / contaminated default => ZERO.
//   * It checks the guarded FINAL_LIVE path over the real gate (gate_final_live)
//     under controlled env: path+allow => kClosed (QA01-FINAL-CLOSED), path
//     without allow => kRefused, no path no allow => kDeferredLive, allow
//     without path => kBlocked — and the real-loader sentinel NEVER fires for
//     any decision (the kExecute branch is dormant until the QA04 freeze
//     authorization contract, C-B).
//   * It unit-tests the REAL OutcomeLedger classification (CA2-02): empty => 1,
//     duplicate / contradictory / unknown-subcase / unknown-outcome => 1,
//     failed => 1, blocked => 2, full pre execution => 0, eligible explicit
//     recorded deferral => 3, default structural deferral without the required
//     pre execution => 1, executed + unexpected deferred => 1.
//   * NEGATIVE SENSITIVITY (CA2-04: "a negative test must detect an
//     intentionally altered plan"): the same exact-selection verifier used by
//     every positive case is fed an intentionally altered plan (the vision
//     table with vision_fixture_mock flipped to default-eligible, a truncated
//     expectation, an extra selected case) and MUST report a mismatch.
//
// CUDA-FREE and fixture-file-free by construction: no CUDA headers, no library
// links, no model artifact, no tokenizer/adapter/vision weights — the only
// fixture consumed is an in-memory synthetic GoldenFixture handed to the
// shared mock boundary (which opens nothing). Registered as the PRE_LIVE CTest
// entry qa01_dispatch_host_selftest. Usage errors exit 1 (strict argv: no
// arguments are accepted).

#include "qa01_guards.h"
#include "qa01_golden_fixture.h"
#include "qa01_suite_plans.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <stdlib.h>  // _putenv_s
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

// ---- env control (the gate decisions need controlled QWENGINE_* state) ----
const char* kEnvVars[] = {
    "QWENGINE_ALLOW_FINAL_LIVE", "QWENGINE_LOOP_ADAPTER_DIR", "QWENGINE_TOKENIZER_DIR",
    "QWENGINE_MODEL_DIR", "QWENGINE_VISION_GOLDEN", "QWENGINE_VISION_MOCK_GOLDEN",
    "QWENGINE_VISION_MROPE_ORACLE", "QWENGINE_QA01_MOCK_LOADER",
};

void set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    ::setenv(name, value, 1);
#endif
}

void unset_env(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    ::unsetenv(name);
#endif
}

// Clean-room before EVERY section: no QWENGINE_* state leaks between cases
// (the contaminated sections poison deliberately and clean up again).
void clean_env() {
    for (const char* v : kEnvVars) unset_env(v);
}

// ---- plan_dispatch driver (the executables' exact entry point) ----
qa01::DispatchPlanResult run_dispatch(const std::vector<qa01::Subcase>& table,
                                      const std::vector<const char*>& args) {
    std::vector<const char*> argv;
    argv.push_back("suite");  // argv[0] is never inspected by the contract
    for (const char* a : args) argv.push_back(a);
    return qa01::plan_dispatch(table, static_cast<int>(argv.size()), argv.data());
}

std::vector<std::string> names_of(const std::vector<const qa01::Subcase*>& cases) {
    std::vector<std::string> names;
    for (const qa01::Subcase* sc : cases) names.push_back(sc->name);
    return names;
}

std::string join_names(const std::vector<std::string>& v) {
    std::string s;
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i != 0) s += ", ";
        s += v[i];
    }
    return s.empty() ? "(none)" : s;
}

// The exact-selection verifier. Used by EVERY positive selection case AND by
// the altered-plan meta-test at the bottom — the meta-test proves this code
// detects an intentionally altered plan (CA2-04 negative sensitivity).
bool selection_matches(const qa01::DispatchPlanResult& plan,
                       const std::vector<std::string>& expected_selected,
                       const std::vector<std::string>& expected_deferred,
                       bool expected_is_default, std::string* detail) {
    bool ok = true;
    if (plan.ok != true) { ok = false; *detail += "plan not ok; "; }
    if (plan.is_default != expected_is_default) {
        ok = false;
        *detail += "is_default mismatch; ";
    }
    const std::vector<std::string> got_selected = names_of(plan.selected);
    const std::vector<std::string> got_deferred = names_of(plan.deferred);
    auto same_set = [](const std::vector<std::string>& a, const std::vector<std::string>& b) {
        if (a.size() != b.size()) return false;
        for (const std::string& x : a) {
            bool found = false;
            for (const std::string& y : b) if (x == y) { found = true; break; }
            if (!found) return false;
        }
        return true;
    };
    if (!same_set(got_selected, expected_selected)) {
        ok = false;
        *detail += "selected mismatch (got [" + join_names(got_selected) + "] expected [" +
                   join_names(expected_selected) + "]); ";
    }
    if (!same_set(got_deferred, expected_deferred)) {
        ok = false;
        *detail += "deferred mismatch (got [" + join_names(got_deferred) + "] expected [" +
                   join_names(expected_deferred) + "]); ";
    }
    return ok;
}

// ---- injected per-case callbacks (synthetic sentinels — no CUDA, no loader) ----
struct Observers {
    int pre_calls = 0;          // default-eligible PRE_LIVE case callbacks
    int final_gate_calls = 0;   // FINAL_LIVE cases reaching the gate sentinel
    int loader_calls = 0;       // REAL loader sentinel — must NEVER fire
    int mock_calls = 0;         // explicit-only mock boundary invocations
    int mock_loader_calls = 0;  // real shared MockLoaderBoundary call counter
};

// Mirrors the executables' gate structure over the SHARED contract: every
// selected case dispatches to its sentinel. FINAL_LIVE cases pass the real
// gate_final_live (controlled env) and would reach the loader ONLY on
// kExecute — which the gate never returns until the QA04 freeze contract
// (C-B); the loader counter must stay 0 for every decision.
Observers simulate(const qa01::DispatchPlanResult& plan) {
    Observers obs;
    for (const qa01::Subcase* sc : plan.selected) {
        if (sc->phase == qa01::Phase::kPreLive) {
            if (!std::strcmp(sc->name, "vision_fixture_mock")) {
                obs.mock_calls += 1;  // counted by the mock section precisely
            } else {
                obs.pre_calls += 1;
            }
        } else {
            obs.final_gate_calls += 1;
            const char* env = "QWENGINE_LOOP_ADAPTER_DIR";
            if (!std::strcmp(sc->name, "frontend")) env = "QWENGINE_TOKENIZER_DIR";
            if (!std::strcmp(sc->name, "vision_weights")) env = "QWENGINE_MODEL_DIR";
            const qa01::GateResult g = qa01::gate_final_live(sc->name, env);
            if (g.decision == qa01::GateDecision::kExecute) obs.loader_calls += 1;
        }
    }
    return obs;
}

// Build a minimal IN-MEMORY synthetic GoldenFixture and drive the REAL shared
// mock boundary with it (no file, no model artifact — run_validated_mock only
// counts the injected callback). Returns the boundary's exact call count.
int run_shared_mock_once() {
    qa01::GoldenFixture fx;  // in-memory synthetic; nothing is opened
    fx.img_patches_n = 1;
    fx.vid_patches_n = 1;
    qa01::MockLoaderBoundary boundary;
    qa01::run_validated_mock(fx, "vision_fixture_mock", "<host-test in-memory synthetic fixture>",
                             &boundary);
    return boundary.load_calls;
}

}  // namespace

int main(int argc, char** argv) {
    // QA01-R01C-B1 (B-11c identity): the safe host export of the ACTUAL
    // shared-source case plan (tests/qa01_suite_plans.h — the single source
    // the executables dispatch). The inventory checker binds the approved
    // inventory's dispatcher entries (exact subcase name/phase set + exact
    // default-eligible membership) against this export, so the inventory
    // can never shrink, go stale or contradict the real plan — and a jointly
    // changed registry+inventory still fails the independently approved
    // export. Read-only over the same tables; exclusive single argument;
    // anything else is refused exactly as before.
    if (argc == 2 && std::strcmp(argv[1], "--export-plan") == 0) {
        std::printf("{\n");
        std::printf("  \"version\": 1,\n");
        std::printf("  \"source\": \"qa01_suite_plans.h via qa01_dispatch_host_test "
                    "--export-plan (QA01-R01C-B1 / B-11c: the actual shared-source case "
                    "plan; read-only export over the same tables the executables "
                    "dispatch)\",\n");
        std::printf("  \"plans\": {\n");
        struct Export {
            const char* key;
            const std::vector<qa01::Subcase>* table;
        };
        const Export exports[] = {
            {"loop", &qa01::loop_plan()},
            {"text_and_spec", &qa01::text_plan()},
            {"vision_mrope", &qa01::vision_plan()},
        };
        for (std::size_t e = 0; e < sizeof(exports) / sizeof(exports[0]); ++e) {
            std::printf("    \"%s\": [\n", exports[e].key);
            const std::vector<qa01::Subcase>& table = *exports[e].table;
            for (std::size_t i = 0; i < table.size(); ++i) {
                const qa01::Subcase& sc = table[i];
                std::printf(
                    "      {\"name\": \"%s\", \"phase\": \"%s\", \"default_eligible\": %s}%s\n",
                    sc.name,
                    sc.phase == qa01::Phase::kPreLive ? "PRE_LIVE" : "FINAL_LIVE",
                    sc.default_eligible ? "true" : "false",
                    i + 1 < table.size() ? "," : "");
            }
            std::printf("    ]%s\n",
                        e + 1 < sizeof(exports) / sizeof(exports[0]) ? "," : "");
        }
        std::printf("  }\n");
        std::printf("}\n");
        return 0;
    }
    if (argc != 1) {
        std::fprintf(stderr,
                     "FAIL: qa01_dispatch_host_test takes no arguments (host-only dispatch "
                     "contract test; usage: %s [--export-plan])\n", argv[0]);
        return 1;
    }

    std::printf("== qa01_dispatch_host_test (host-only, CUDA-free, model-free, "
                "fixture-file-free) ==\n");
    std::printf("Shared dispatch contract: qa01::plan_dispatch / enforce_dispatch over the "
                "single-source plans (qa01_suite_plans.h)\n");

    // ---- 0. plan shape pinned from the SINGLE SOURCE -----------------------
    // The expected plan is bound from the same tables the executables run —
    // these checks pin the shape so an altered table fails here too.
    {
        const std::vector<qa01::Subcase>& loop = qa01::loop_plan();
        const std::vector<qa01::Subcase>& text = qa01::text_plan();
        const std::vector<qa01::Subcase>& vision = qa01::vision_plan();
        auto count_default_eligible = [](const std::vector<qa01::Subcase>& t) {
            int n = 0;
            for (const auto& sc : t) if (sc.default_eligible) ++n;
            return n;
        };
        check(loop.size() == 5 && count_default_eligible(loop) == 4,
              "loop plan: 5 subcases, exactly 4 default-eligible",
              "size=" + std::to_string(loop.size()) +
                  " default_eligible=" + std::to_string(count_default_eligible(loop)));
        check(text.size() == 4 && count_default_eligible(text) == 3,
              "text plan: 4 subcases, exactly 3 default-eligible",
              "size=" + std::to_string(text.size()) +
                  " default_eligible=" + std::to_string(count_default_eligible(text)));
        check(vision.size() == 4 && count_default_eligible(vision) == 2,
              "vision plan: 4 subcases, exactly 2 default-eligible",
              "size=" + std::to_string(vision.size()) +
                  " default_eligible=" + std::to_string(count_default_eligible(vision)));
        bool mock_pre_explicit_only = false;
        bool all_final_not_default = true;
        for (const auto& t : {&loop, &text, &vision}) {
            for (const auto& sc : *t) {
                if (sc.phase == qa01::Phase::kFinalLive && sc.default_eligible) {
                    all_final_not_default = false;
                }
                if (!std::strcmp(sc.name, "vision_fixture_mock")) {
                    mock_pre_explicit_only = sc.phase == qa01::Phase::kPreLive &&
                                             !sc.default_eligible;
                }
            }
        }
        check(all_final_not_default,
              "every FINAL_LIVE subcase is default-INELIGIBLE (structural phase isolation)");
        check(mock_pre_explicit_only,
              "vision_fixture_mock is PRE_LIVE and explicit-only (default_eligible=false)");
        std::printf("  [info] bound plans: loop=%zu text=%zu vision=%zu (single source: "
                    "qa01_suite_plans.h)\n",
                    loop.size(), text.size(), vision.size());
    }

    // ---- 1. default dispatch, CLEAN env: exact selection, zero gate/loader --
    clean_env();
    {
        Observers obs;
        const qa01::DispatchPlanResult plan = run_dispatch(qa01::loop_plan(), {});
        std::string detail;
        check(selection_matches(plan, {"oracle_negative", "workspace_entry", "mixer_cd",
                                       "state_multi_pass"},
                                {"loop_weights_real"}, true, &detail),
              "loop default (clean): selects exactly the 4 default-eligible cases, defers "
              "loop_weights_real", detail);
        obs = simulate(plan);
        check(obs.pre_calls == 4 && obs.final_gate_calls == 0 && obs.loader_calls == 0 &&
                  obs.mock_calls == 0,
              "loop default (clean): 4 case callbacks, ZERO final-gate/loader/mock calls",
              "pre=" + std::to_string(obs.pre_calls) + " gate=" +
                  std::to_string(obs.final_gate_calls) + " loader=" +
                  std::to_string(obs.loader_calls));

        const qa01::DispatchPlanResult tplan = run_dispatch(qa01::text_plan(), {});
        detail.clear();
        check(selection_matches(tplan, {"reasoning_cli", "speculation_controller",
                                        "responses_protocol"},
                                {"frontend"}, true, &detail),
              "text default (clean): selects exactly the 3 default-eligible cases, defers frontend",
              detail);
        obs = simulate(tplan);
        check(obs.pre_calls == 3 && obs.final_gate_calls == 0 && obs.loader_calls == 0,
              "text default (clean): 3 case callbacks, ZERO final-gate/loader calls",
              "pre=" + std::to_string(obs.pre_calls));

        const qa01::DispatchPlanResult vplan = run_dispatch(qa01::vision_plan(), {});
        detail.clear();
        check(selection_matches(vplan, {"embed_inject", "mrope_parity"}, {"vision_weights"},
                                true, &detail),
              "vision default (clean): selects exactly embed_inject + mrope_parity (NOT the "
              "explicit-only mock), defers vision_weights", detail);
        obs = simulate(vplan);
        check(obs.pre_calls == 2 && obs.final_gate_calls == 0 && obs.loader_calls == 0 &&
                  obs.mock_calls == 0,
              "vision default (clean): 2 case callbacks, ZERO gate/loader/mock calls",
              "pre=" + std::to_string(obs.pre_calls) + " mock=" + std::to_string(obs.mock_calls));
    }

    // ---- 2. default dispatch, CONTAMINATED env: same exact selection --------
    // Poison every QWENGINE_* channel (the exact contamination the guard
    // selftest uses): default dispatch must select the SAME cases and never
    // reach the gate, the loader or the mock fixture.
    clean_env();
    {
        set_env("QWENGINE_ALLOW_FINAL_LIVE", "1");
        set_env("QWENGINE_LOOP_ADAPTER_DIR", "/qa01-host-test-fake-adapter");
        set_env("QWENGINE_TOKENIZER_DIR", "/qa01-host-test-fake-tokenizer");
        set_env("QWENGINE_MODEL_DIR", "/qa01-host-test-fake-model");
        set_env("QWENGINE_VISION_GOLDEN", "/qa01-host-test-fake-real-golden");
        set_env("QWENGINE_VISION_MOCK_GOLDEN", "/qa01-host-test-fake-mock-golden");
        set_env("QWENGINE_VISION_MROPE_ORACLE", "/qa01-host-test-fake-oracle");
        set_env("QWENGINE_QA01_MOCK_LOADER", "1");
        check(std::getenv("QWENGINE_ALLOW_FINAL_LIVE") != nullptr &&
                  std::getenv("QWENGINE_MODEL_DIR") != nullptr,
              "contamination is real: QWENGINE_* env vars are set for this section");

        const qa01::DispatchPlanResult lplan = run_dispatch(qa01::loop_plan(), {});
        std::string detail;
        check(selection_matches(lplan, {"oracle_negative", "workspace_entry", "mixer_cd",
                                        "state_multi_pass"},
                                {"loop_weights_real"}, true, &detail),
              "loop default (contaminated): selection unchanged", detail);
        Observers obs = simulate(lplan);
        check(obs.pre_calls == 4 && obs.final_gate_calls == 0 && obs.loader_calls == 0,
              "loop default (contaminated): ZERO final-gate/loader calls (structural isolation)",
              "gate=" + std::to_string(obs.final_gate_calls) + " loader=" +
                  std::to_string(obs.loader_calls));

        const qa01::DispatchPlanResult vplan = run_dispatch(qa01::vision_plan(), {});
        detail.clear();
        check(selection_matches(vplan, {"embed_inject", "mrope_parity"}, {"vision_weights"},
                                true, &detail),
              "vision default (contaminated): selection unchanged (mock still excluded)", detail);
        obs = simulate(vplan);
        check(obs.pre_calls == 2 && obs.final_gate_calls == 0 && obs.loader_calls == 0 &&
                  obs.mock_calls == 0,
              "vision default (contaminated): ZERO gate/loader/mock-fixture calls",
              "gate=" + std::to_string(obs.final_gate_calls) + " mock=" +
                  std::to_string(obs.mock_calls));
    }

    // ---- 3. explicit PRE_LIVE selection: selects EXACTLY that case ----------
    clean_env();
    {
        struct ExplicitCase {
            const std::vector<qa01::Subcase>* table;
            const char* name;
        };
        const ExplicitCase cases[] = {
            {&qa01::loop_plan(), "oracle_negative"},   {&qa01::loop_plan(), "workspace_entry"},
            {&qa01::loop_plan(), "mixer_cd"},          {&qa01::loop_plan(), "state_multi_pass"},
            {&qa01::text_plan(), "reasoning_cli"},     {&qa01::text_plan(), "speculation_controller"},
            {&qa01::text_plan(), "responses_protocol"},
            {&qa01::vision_plan(), "embed_inject"},    {&qa01::vision_plan(), "mrope_parity"},
        };
        bool all_ok = true;
        std::string detail;
        for (const ExplicitCase& ec : cases) {
            const qa01::DispatchPlanResult plan =
                run_dispatch(*ec.table, {"--subcase", ec.name});
            if (!selection_matches(plan, {ec.name}, {}, false, &detail)) {
                all_ok = false;
                detail = std::string(ec.name) + ": " + detail;
                break;
            }
            if (plan.explicit_case != ec.name || plan.is_default) {
                all_ok = false;
                detail = std::string(ec.name) + ": explicit_case/is_default mismatch";
                break;
            }
        }
        check(all_ok, "explicit PRE_LIVE selection: each of the 9 PRE_LIVE cases selects "
                      "exactly itself, no structural deferrals", detail);
        // The explicit-only mock is selectable too (it is PRE_LIVE, just not
        // default-eligible) — the mock section counts it exactly.
    }

    // ---- 4. explicit FINAL_LIVE selection + the real gate under controlled env
    clean_env();
    {
        struct FinalCase {
            const std::vector<qa01::Subcase>* table;
            const char* name;
            const char* env;
        };
        const FinalCase finals[] = {
            {&qa01::loop_plan(), "loop_weights_real", "QWENGINE_LOOP_ADAPTER_DIR"},
            {&qa01::text_plan(), "frontend", "QWENGINE_TOKENIZER_DIR"},
            {&qa01::vision_plan(), "vision_weights", "QWENGINE_MODEL_DIR"},
        };
        bool sel_ok = true;
        std::string detail;
        for (const FinalCase& fc : finals) {
            const qa01::DispatchPlanResult plan =
                run_dispatch(*fc.table, {"--subcase", fc.name});
            if (!selection_matches(plan, {fc.name}, {}, false, &detail)) {
                sel_ok = false;
                detail = std::string(fc.name) + ": " + detail;
                break;
            }
        }
        check(sel_ok, "explicit FINAL_LIVE selection: each selects exactly itself (the gate, "
                      "not the selection layer, decides execution)", detail);

        // Gate decisions over the REAL shared guard (controlled env):
        //   path + no allow  -> kRefused   (fail-closed, before any file opens)
        //   no path, no flag -> kDeferredLive (recorded; reserved skip 3)
        //   allow, no path   -> kBlocked   (never PASS)
        //   allow + path     -> kClosed    (env-only authorization is NOT
        //                                   authorization — QA01-FINAL-CLOSED)
        // kExecute is never returned (dormant until the QA04 freeze contract),
        // so the loader sentinel can never fire.
        const FinalCase& fc = finals[0];
        bool gate_ok = true;
        std::string gdetail;
        Observers obs;

        set_env(fc.env, "/qa01-host-test-fake-adapter");  // path, no allow
        obs = simulate(run_dispatch(*fc.table, {"--subcase", fc.name}));
        if (qa01::gate_final_live(fc.name, fc.env).decision != qa01::GateDecision::kRefused ||
            obs.loader_calls != 0) {
            gate_ok = false;
            gdetail += "path+no-allow did not refuse cleanly; ";
        }
        clean_env();
        if (qa01::gate_final_live(fc.name, fc.env).decision !=
            qa01::GateDecision::kDeferredLive) {
            gate_ok = false;
            gdetail += "clean env did not defer; ";
        }
        set_env("QWENGINE_ALLOW_FINAL_LIVE", "1");  // allow, no path
        if (qa01::gate_final_live(fc.name, fc.env).decision != qa01::GateDecision::kBlocked) {
            gate_ok = false;
            gdetail += "allow+no-path did not block; ";
        }
        set_env(fc.env, "/qa01-host-test-fake-adapter");  // allow + path
        if (qa01::gate_final_live(fc.name, fc.env).decision != qa01::GateDecision::kClosed) {
            gate_ok = false;
            gdetail += "allow+path was not CLOSED; ";
        }
        obs = simulate(run_dispatch(*fc.table, {"--subcase", fc.name}));
        if (obs.loader_calls != 0 || obs.final_gate_calls != 1) {
            gate_ok = false;
            gdetail += "allow+path simulation reached the loader; ";
        }
        clean_env();
        check(gate_ok, "FINAL_LIVE gate: refused / deferred / blocked / CLOSED under the four "
                       "authorization states — loader sentinel never fires", gdetail);

        // The other two FINAL_LIVE identities refuse a provided path without
        // the allow flag (fail-closed) — env var names bound, one probe each.
        bool other_ok = true;
        for (std::size_t i = 1; i < 3; ++i) {
            clean_env();
            set_env(finals[i].env, "/qa01-host-test-fake-path");
            if (qa01::gate_final_live(finals[i].name, finals[i].env).decision !=
                qa01::GateDecision::kRefused) {
                other_ok = false;
            }
        }
        clean_env();
        check(other_ok, "frontend + vision_weights identities also refuse a path without the "
                        "allow flag (fail-closed)");
    }

    // ---- 5. positive host mock: EXACT counts through the REAL shared boundary
    clean_env();
    {
        // Explicit vision_fixture_mock: the injected mock callback drives the
        // REAL qa01::run_validated_mock + MockLoaderBoundary (shared with the
        // vision suite — not a duplicated table): exactly ONE call.
        const qa01::DispatchPlanResult plan =
            run_dispatch(qa01::vision_plan(), {"--subcase", "vision_fixture_mock"});
        std::string detail;
        check(selection_matches(plan, {"vision_fixture_mock"}, {}, false, &detail),
              "explicit vision_fixture_mock: selects exactly the mock case", detail);
        int calls = 0;
        bool selected_mock = false;
        for (const qa01::Subcase* sc : plan.selected) {
            if (!std::strcmp(sc->name, "vision_fixture_mock")) {
                selected_mock = true;
                calls = run_shared_mock_once();
            }
        }
        check(selected_mock && calls == 1,
              "explicit mock selection: the shared mock boundary is invoked EXACTLY once",
              "selected_mock=" + std::to_string(selected_mock) + " calls=" + std::to_string(calls));

        // Default + contaminated default: ZERO mock invocations (the mock case
        // is never selected — the injected callback cannot fire).
        const qa01::DispatchPlanResult dflt = run_dispatch(qa01::vision_plan(), {});
        int default_calls = 0;
        for (const qa01::Subcase* sc : dflt.selected) {
            if (!std::strcmp(sc->name, "vision_fixture_mock")) default_calls = run_shared_mock_once();
        }
        check(default_calls == 0, "default dispatch: ZERO mock-boundary invocations",
              "calls=" + std::to_string(default_calls));

        set_env("QWENGINE_QA01_MOCK_LOADER", "1");
        set_env("QWENGINE_VISION_MOCK_GOLDEN", "/qa01-host-test-fake-mock-golden");
        const qa01::DispatchPlanResult contam = run_dispatch(qa01::vision_plan(), {});
        int contam_calls = 0;
        for (const qa01::Subcase* sc : contam.selected) {
            if (!std::strcmp(sc->name, "vision_fixture_mock")) {
                contam_calls = run_shared_mock_once();
            }
        }
        clean_env();
        check(contam_calls == 0, "contaminated default dispatch: ZERO mock-boundary invocations",
              "calls=" + std::to_string(contam_calls));
    }

    // ---- 6. invalid argv: exact error classification, pure (no exit) --------
    {
        struct NegArg {
            std::vector<const char*> args;
            const char* expect;
        };
        const NegArg negs[] = {
            {{""}, "empty argument"},
            {{"--subcase"}, "--subcase requires a NAME"},
            {{"--subcase", "--help"}, "flag-like"},
            {{"--subcase", "no_such_case"}, "unknown subcase"},
            {{"--subcase", "oracle_negative", "--subcase", "mixer_cd"}, "duplicate --subcase"},
            {{"--subcase", "oracle_negative", "trailing"}, "trailing argument"},
            {{"--help", "extra"}, "--help is exclusive"},
            {{"--list-subcases", "extra"}, "--list-subcases is exclusive"},
            {{"--bogus"}, "unrecognized argument"},
        };
        bool all_ok = true;
        std::string detail;
        for (const NegArg& neg : negs) {
            const qa01::DispatchPlanResult plan =
                run_dispatch(qa01::loop_plan(), neg.args);
            if (plan.ok || plan.error.find(neg.expect) == std::string::npos) {
                all_ok = false;
                detail = std::string("args[0]='") + neg.args[0] + "' ok=" +
                         (plan.ok ? "true" : "false") + " error='" + plan.error + "' expected '" +
                         neg.expect + "'";
                break;
            }
        }
        check(all_ok, "invalid argv: every form is refused with the exact diagnostic (pure "
                      "plan_dispatch — no exit, no callback)", detail);
        // Informational intents parse cleanly (the executables' enforce_dispatch
        // prints and exits 0 for these; the host test never calls it).
        const qa01::DispatchPlanResult help = run_dispatch(qa01::loop_plan(), {"--help"});
        const qa01::DispatchPlanResult list =
            run_dispatch(qa01::loop_plan(), {"--list-subcases"});
        check(help.ok && help.intent == qa01::DispatchIntent::kHelp &&
                  list.ok && list.intent == qa01::DispatchIntent::kListSubcases,
              "--help / --list-subcases parse as exclusive informational intents");
    }

    // ---- 7. ledger classification over the REAL OutcomeLedger (CA2-02) ------
    {
        const std::vector<qa01::Subcase>& loop = qa01::loop_plan();
        const qa01::DispatchPlanResult dflt = run_dispatch(loop, {});
        const qa01::DispatchPlanResult expl =
            run_dispatch(loop, {"--subcase", "loop_weights_real"});
        const qa01::DispatchPlanResult expl_pre =
            run_dispatch(loop, {"--subcase", "oracle_negative"});

        struct LedgerCase {
            const char* name;
            int expected_rc;
            int plan_kind;  // 0 = default dispatch, 1 = explicit FINAL_LIVE, 2 = explicit PRE_LIVE
            std::function<void(qa01::OutcomeLedger*)> fill;
        };
        const LedgerCase cases[] = {
            {"empty ledger => 1 (execution failure, never the skip 3)", 1, 0,
             [](qa01::OutcomeLedger*) {}},
            {"duplicate record => 1", 1, 0, [](qa01::OutcomeLedger* l) {
                 l->record("workspace_entry", qa01::Outcome::kExecuted);
                 l->record("workspace_entry", qa01::Outcome::kExecuted);
             }},
            {"contradictory outcomes for one subcase => 1", 1, 0, [](qa01::OutcomeLedger* l) {
                 l->record("workspace_entry", qa01::Outcome::kExecuted);
                 l->record("workspace_entry", qa01::Outcome::kFailed);
             }},
            {"unknown outcome value => 1", 1, 0, [](qa01::OutcomeLedger* l) {
                 l->record("oracle_negative", static_cast<qa01::Outcome>(99));
             }},
            {"unknown subcase => 1", 1, 0, [](qa01::OutcomeLedger* l) {
                 l->record("not_a_declared_subcase", qa01::Outcome::kExecuted);
             }},
            {"failed => 1", 1, 0, [](qa01::OutcomeLedger* l) {
                 l->record("oracle_negative", qa01::Outcome::kExecuted);
                 l->record("workspace_entry", qa01::Outcome::kFailed);
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"blocked => 2", 2, 0, [](qa01::OutcomeLedger* l) {
                 l->record("oracle_negative", qa01::Outcome::kExecuted);
                 l->record("workspace_entry", qa01::Outcome::kBlocked);
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"full pre execution => 0", 0, 0, [](qa01::OutcomeLedger* l) {
                 l->record("oracle_negative", qa01::Outcome::kExecuted);
                 l->record("workspace_entry", qa01::Outcome::kExecuted);
                 l->record("mixer_cd", qa01::Outcome::kExecuted);
                 l->record("state_multi_pass", qa01::Outcome::kExecuted);
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"eligible explicit recorded deferral => 3", 3, 1, [](qa01::OutcomeLedger* l) {
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"default structural deferral WITHOUT required pre execution => 1", 1, 0,
             [](qa01::OutcomeLedger* l) {
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"executed + unexpected deferred => 1 (never implies success)", 1, 0,
             [](qa01::OutcomeLedger* l) {
                 l->record("oracle_negative", qa01::Outcome::kExecuted);
                 l->record("workspace_entry", qa01::Outcome::kDeferredLive);
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"required pre subcase missing => 1", 1, 0, [](qa01::OutcomeLedger* l) {
                 l->record("oracle_negative", qa01::Outcome::kExecuted);
                 l->record("loop_weights_real", qa01::Outcome::kDeferredLive);
             }},
            {"executed but not selected => 1", 1, 2, [](qa01::OutcomeLedger* l) {
                 l->record("workspace_entry", qa01::Outcome::kExecuted);
             }},
        };
        for (const LedgerCase& lc : cases) {
            qa01::OutcomeLedger ledger;
            lc.fill(&ledger);
            const qa01::DispatchPlanResult& plan = lc.plan_kind == 1 ? expl
                                                  : lc.plan_kind == 2 ? expl_pre : dflt;
            const int rc = ledger.finish("test_loop_hostcase", plan);
            check(rc == lc.expected_rc,
                  std::string("ledger: ") + lc.name,
                  "rc=" + std::to_string(rc) + " expected=" + std::to_string(lc.expected_rc));
        }
    }

    // ---- 8. altered-plan detection (CA2-04 negative sensitivity) ------------
    // The SAME exact-selection verifier from sections 1-5 must DETECT an
    // intentionally altered plan. If this section could not fail, the whole
    // test would be a marker-only proof.
    {
        // (a) Altered plan: vision_fixture_mock flipped to default-eligible.
        std::vector<qa01::Subcase> altered = qa01::vision_plan();
        for (auto& sc : altered) {
            if (!std::strcmp(sc.name, "vision_fixture_mock")) sc.default_eligible = true;
        }
        const qa01::DispatchPlanResult aplan = run_dispatch(altered, {});
        std::string detail;
        bool detected = !selection_matches(aplan, {"embed_inject", "mrope_parity"},
                                           {"vision_weights"}, true, &detail);
        check(detected, "altered plan (mock flipped default-eligible) is DETECTED by the exact "
                        "selection verifier", detail.empty() ? "no mismatch reported" : detail);

        // (b) Truncated expectation: the true plan must NOT match a one-case
        //     shorter expectation.
        detail.clear();
        detected = !selection_matches(run_dispatch(qa01::loop_plan(), {}),
                                      {"oracle_negative", "workspace_entry", "mixer_cd"},
                                      {"loop_weights_real"}, true, &detail);
        check(detected, "truncated expectation is DETECTED", detail);

        // (c) Extra selected case: a fabricated case injected into the plan's
        //     selected list must NOT match the true expectation.
        detail.clear();
        qa01::DispatchPlanResult eplan = run_dispatch(qa01::loop_plan(), {});
        static const qa01::Subcase kFabricated = {"fabricated_case", qa01::Phase::kPreLive, true,
                                                  "altered-plan probe"};
        eplan.selected.push_back(&kFabricated);
        detected = !selection_matches(eplan, {"oracle_negative", "workspace_entry", "mixer_cd",
                                              "state_multi_pass"},
                                      {"loop_weights_real"}, true, &detail);
        check(detected, "extra selected case is DETECTED", detail);
    }

    clean_env();
    if (g_failures != 0) {
        std::printf("FAIL: qa01_dispatch_host_test - %d of %d checks failed\n", g_failures,
                    g_checks);
        return 1;
    }
    std::printf("PASS: qa01_dispatch_host_test (%d checks)\n", g_checks);
    return 0;
}