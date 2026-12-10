// QA01-R01C-A-R02 (CA2-04): SINGLE SOURCE OF TRUTH for the three mixed
// suites' subcase plans. The actual suite executables (tests/test_loop.cu,
// tests/test_text_and_spec.cpp, tests/test_vision_mrope.cu) build their
// dispatch from these tables, and the host-only dispatch contract test
// (tests/qa01_dispatch_host_test.cpp, registered as qa01_dispatch_host_selftest)
// binds its expected plan from the SAME tables — no duplicated tables, no
// marker-only proof: the default-dispatch contract is proven over the exact
// plan the executables run, through the exact selection routine they run
// (qa01::plan_dispatch in tests/qa01_guards.h).
//
// default_eligible (QA01-R01C-A-R02 / CA2-04): TRUE = the subcase runs under
// default dispatch (no --subcase). FALSE = reachable only through an explicit
// --subcase NAME selection. FINAL_LIVE subcases are always FALSE (structural
// phase isolation — default dispatch never selects, gates or loads them);
// vision_fixture_mock is PRE_LIVE but deliberately explicit-only (its
// fixture channel is supplied by the sanctioned runner, never implicitly by
// default dispatch — QA01-R01B-R02 / B-R02-03).
//
// Default-dispatch selection (the contract the host test pins):
//   loop   -> oracle_negative, workspace_entry, mixer_cd, state_multi_pass (4)
//   text   -> reasoning_cli, speculation_controller, responses_protocol  (3)
//   vision -> embed_inject, mrope_parity                                 (2)
#pragma once

#include <vector>

#include "qa01_guards.h"

namespace qa01 {

inline const std::vector<Subcase>& loop_plan() {
    static const std::vector<Subcase> table = {
        {"workspace_entry", qa01::Phase::kPreLive, true,
         "synthetic loop workspace entry prep/finish vs CPU RMS oracle (D-01: all flags, T tails, "
         "distinct warp/stream magnitude, zero/near-zero RMS, finite extremes, in-place+disjoint)"},
        {"mixer_cd", qa01::Phase::kPreLive, true,
         "synthetic mixer + LoopCD-Hidden global/per-stream RMS vs CPU reference (D-02: omega 0/±, "
         "delta match both, repeated reductions, in-place+disjoint)"},
        {"oracle_negative", qa01::Phase::kPreLive, true,
         "host-only negative control: finiteness guard rejects NaN/Inf; zero-RMS oracle stays finite"},
        {"state_multi_pass", qa01::Phase::kPreLive, true,
         "multi-pass ModelState QSA cache index / GDN pointer layout checks"},
        {"loop_weights_real", qa01::Phase::kFinalLive, false,
         "real loop-adapter safetensors sidecars (mlx vs sushi gm_eff parity); FINAL_LIVE: "
         "explicit --subcase + QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_LOOP_ADAPTER_DIR"},
    };
    return table;
}

inline const std::vector<Subcase>& text_plan() {
    static const std::vector<Subcase> table = {
        {"reasoning_cli", qa01::Phase::kPreLive, true,
         "reasoning-effort parsing + CLI EngineOptions flag parsing"},
        {"speculation_controller", qa01::Phase::kPreLive, true,
         "speculation width/source/adaptation/probe controller behaviour"},
        {"responses_protocol", qa01::Phase::kPreLive, true,
         "OpenAI responses request parsing + sync/stream response encoding"},
        {"frontend", qa01::Phase::kFinalLive, false,
         "Qwen4 frontend/chat-template/output-session vs tokenizer fixture "
         "(QWENGINE_TOKENIZER_DIR; model-repo fixture, FINAL_LIVE: explicit --subcase + "
         "QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_TOKENIZER_DIR)"},
    };
    return table;
}

inline const std::vector<Subcase>& vision_plan() {
    static const std::vector<Subcase> table = {
        {"embed_inject", qa01::Phase::kPreLive, true,
         "exact embed_inject_vision residual writes across all 4 streams (synthetic)"},
        {"mrope_parity", qa01::Phase::kPreLive, true,
         "3D MRoPE QSA + decode rope_delta + indexer ring_mrope vs the independent synthetic "
         "oracle fixture (fixture-gated via QWENGINE_VISION_MROPE_ORACLE; a missing mandatory "
         "fixture is BLOCKED, never PASS; the parser enforces the exact mandatory six-case "
         "inventory — QA01-R01B-R02 / B-R02-01)"},
        // QA01-R01C-A-R02 / CA2-04: PRE_LIVE but explicitly-flagged — NOT part
        // of default dispatch (default_eligible=false): its fixture channel is
        // supplied by the sanctioned runner, never implicitly by default
        // dispatch. Independently selectable only (B-R02-03).
        {"vision_fixture_mock", qa01::Phase::kPreLive, false,
         "PRE_LIVE mock qualification (QA01-R01B-R02 / B-R02-03; role-separated QA01-R01C-A / "
         "C-10a): the synthetic legacy golden fixture (QWENGINE_VISION_MOCK_GOLDEN — the MOCK role "
         "channel; the real-role QWENGINE_VISION_GOLDEN is never read here) is validated by the "
         "shared typed boundary and handed to an injected host mock exactly once; no model artifact "
         "is opened, the FINAL_LIVE gate is never called and QWENGINE_MODEL_DIR is never read; NOT "
         "part of default dispatch — independently selectable only"},
        {"vision_weights", qa01::Phase::kFinalLive, false,
         "image/video ViT encode vs golden with real vision weights; FINAL_LIVE: explicit "
         "--subcase + QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_MODEL_DIR + QWENGINE_VISION_GOLDEN "
         "(real-role golden). Real execution is CLOSED until the QA04 freeze authorization contract "
         "exists (QA01-R01C-B / C-07): allow flag + path is env-only authorization and is refused "
         "(QA01-FINAL-CLOSED) before any fixture/artifact/loader access. Mock-flag PRESENCE "
         "(QWENGINE_QA01_MOCK_LOADER set to ANY value INCLUDING the empty string) is refused "
         "first — a malformed mock option never falls back to real mode; mock qualification "
         "belongs to the PRE_LIVE vision_fixture_mock subcase"},
    };
    return table;
}

}  // namespace qa01