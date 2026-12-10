#!/usr/bin/env python3
"""QA01: negative-guard + phase-isolation selftest for the fail-closed FINAL_LIVE
model guards and the structural phase dispatch (tests/qa01_guards.h) in the
mixed-suite test executables.

Black-box by construction: every case runs a built test executable as a
subprocess with controlled environment and asserts the exit status plus
explicit diagnostics. Model-free throughout — only temporary fake paths and
synthetic fixtures are used; no real checkpoint, drafter, adapter, vision/audio
model or model-repo fixture is ever referenced.

Review requirements covered (QA01-R01A — findings R01/R02/R03):

  R01 (structural phase isolation, P0 freeze boundary):
    * a real artifact path provided WITHOUT QWENGINE_ALLOW_FINAL_LIVE=1 is
      REFUSED with a nonzero exit BEFORE any file is opened (fail-closed);
    * a CONTAMINATED environment (allow flag + fake artifact path) cannot make
      a default (PRE_LIVE) invocation reach a real artifact loader: the
      QA01-BOUNDARY marker must be absent and the suite must structurally
      defer its FINAL_LIVE subcases (QA01-DEFERRED-LIVE notes);
    * an explicitly selected, authorized FINAL_LIVE subcase DOES reach the
      instrumented boundary (QA01-BOUNDARY present) — proven with fake/mock
      paths, never real weights.

  R02 (per-subcase fixture resolution):
    * an explicitly selected vision_weights resolves its own golden-fixture
      requirement independently of mrope_parity selection (the boundary case
      below proves the resolution path is reached with a valid env config).

  R03 (accurate outcomes — no false-green qualification):
    * an explicitly selected FINAL_LIVE subcase without authorization records
      a visible DEFERRED-LIVE outcome (exit 0 + QA01-DEFERRED-LIVE token, so
      the registered CTest entry is Skipped via SKIP_REGULAR_EXPRESSION — never Passed);
    * an authorized selection with a missing mandatory artifact path is
      BLOCKED (exit 2), never PASS;
    * a missing mandatory fixture in a PRE_LIVE subcase is BLOCKED (exit 2),
      never PASS; a provided-but-missing fixture path is a hard FAIL; a
      malformed fixture fails before any GPU execution.

Review requirements covered (QA01-R01B — findings R04/R08; B-01..B-05):

  B-03 (robust parser): every malformed oracle-fixture class is rejected with
    an explicit diagnostic and a nonzero exit, host-only (the bounded parser in
    tests/qa01_mrope_oracle.h validates before any CUDA allocation): bad magic,
    truncation, trailing bytes, zero/short sequence (< 62), rotary_dim != 64,
    grid/count mismatch, overflow values, non-finite references, and inv_freq
    deviation from the documented formula.

  B-04 (injectable mock loader boundary): the vision_weights artifact boundary
    is reached EXACTLY ONCE and only AFTER the mandatory fixture is validated
    (QA01-MOCK-BOUNDARY + QA01-MOCK-CALLS=1) in mock mode; an invalid or
    unauthorized selection produces ZERO mock callbacks and never opens a file.

  B-05 (independent dispatch): embed_inject and mrope_parity are independently
    selectable; a valid oracle under a contaminated environment still PASSes the
    PRE_LIVE subcases with zero FINAL_LIVE callbacks; embed_inject alone PASSes
    with no fixture at all.

GPU note: every guard/refusal/blocked/deferred/parse case is host-only (no CUDA
context is created before the gates pass; the B-03 parser rejections and the
B-04 mock cases never reach a CUDA call). Two default-dispatch
structural-isolation cases execute the suites' model-free PRE_LIVE subcases
(synthetic CUDA kernels) on the qualification GPU so the FINAL_LIVE loader's
unreachability is proven from real default-dispatch output: loop (its PRE_LIVE
subcases) and vision_mrope (embed_inject). The vision case stays exit-code
robust: with a GPU, embed executes while mrope_parity stays BLOCKED (no oracle
in that case's env) => exit 2; without a GPU both are BLOCKED => exit 2. They
touch no real artifact; the loop case asserts isolation without asserting the
suite's exit code (a pre-existing loop workspace_entry GPU transient is tracked
by the loop CTest entry, R01C scope), and the vision case asserts exit 2 which
holds with or without a GPU.

Usage (registered by tests/CMakeLists.txt with --tests-dir pointing at the
build's test-executable directory and --generator pointing at the independent
MRoPE reference script):

    python tests/qa01_guard_selftest.py --tests-dir <build>/tests \
        --generator tests/qa01_mrope_reference.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved or a
required executable/fixture is missing (explicit — never a silent pass).
"""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

CASES_RUN = 0
CASES_FAILED = 0

# Every QWENGINE_* variable the guards consult; each case starts from an
# environment with ALL of them removed (pre-live env hygiene, mirrored from
# tests/qa01_pre_live.sh).
GUARD_ENV_VARS = (
    "QWENGINE_ALLOW_FINAL_LIVE",
    "QWENGINE_MODEL_DIR",
    "QWENGINE_LOOP_ADAPTER_DIR",
    "QWENGINE_TOKENIZER_DIR",
    "QWENGINE_VISION_GOLDEN",
    "QWENGINE_VISION_MROPE_ORACLE",
    "QWENGINE_QA01_MOCK_LOADER",
)

# The 11 deliberately malformed oracle fixtures (tests/qa01_mrope_reference.py
# --negative MODE) and the parser diagnostic each must produce (B-03).
B03_NEGATIVE_MODES = (
    ("bad-magic", "bad magic"),
    ("truncated", "truncated"),
    ("trailing-bytes", "trailing bytes"),
    ("zero-seq", "below the documented minimum"),
    ("short-seq", "below the documented minimum"),
    ("rotary-dim", "rotary_dim"),
    ("grid-mismatch", "grid product"),
    ("overflow-seq", "exceeds the documented v1 bound"),
    ("overflow-pos", "outside [0, 2^24)"),
    ("nonfinite-ref", "non-finite"),
    ("inv-freq-tamper", "deviates from the documented formula"),
)


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if k not in GUARD_ENV_VARS}
    if extra:
        env.update(extra)
    return env


def find_exe(tests_dir, name):
    for candidate in (name, name + ".exe"):
        p = Path(tests_dir) / candidate
        if p.is_file():
            return str(p)
    return None


def stream_run(args, env):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=300, env=env)
    return proc.returncode, proc.stdout + proc.stderr


def case(name, exe_args, env_extra, expect_rc, expect_substr=None, expect_absent=None):
    """expect_rc: 0, "nonzero", "any" (do not assert the exit code), or an
    exact exit code (e.g. 2 for BLOCKED).
    expect_substr: a string or list of strings that must ALL appear in the
    combined output. expect_absent: a string or list of strings that must
    NONE appear (e.g. the loader boundary marker under contamination)."""
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    rc, out = stream_run(exe_args, clean_env(env_extra))
    if expect_rc == "any":
        ok = True  # exit code deliberately not asserted (see the case comment)
    elif expect_rc == "nonzero":
        ok = rc != 0
    else:
        ok = rc == expect_rc
    required = expect_substr if isinstance(expect_substr, (list, tuple)) else (
        [expect_substr] if expect_substr is not None else [])
    forbidden = expect_absent if isinstance(expect_absent, (list, tuple)) else (
        [expect_absent] if expect_absent is not None else [])
    for s in required:
        if s not in out:
            ok = False
    for s in forbidden:
        if s in out:
            ok = False
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected_rc={expect_rc!r} "
              f"expect_substr={required!r} expect_absent={forbidden!r}\n"
              f"--- output ---\n{out}\n--------------")
    else:
        print(f"ok   case {name!r}")


def gen_fixture(generator, out_path, negative=None):
    """Run the independent MRoPE reference generator to produce a fixture.
    Returns True on success. Fixture supply failure is an explicit selftest
    failure (missing required infrastructure is never a silent pass)."""
    args = [sys.executable, str(generator), "--out", str(out_path)]
    if negative is not None:
        args += ["--negative", negative]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        print(f"FAIL: fixture generation failed for {negative or 'valid oracle'} "
              f"({out_path}):\n{proc.stdout}\n{proc.stderr}")
        return False
    return True


def main():
    parser = argparse.ArgumentParser(
        description="QA01 fail-closed guard + structural phase-isolation negative tests")
    parser.add_argument("--tests-dir", required=True,
                        help="directory containing the built test executables")
    parser.add_argument("--generator", required=True,
                        help="path to tests/qa01_mrope_reference.py (independent MRoPE "
                             "reference / synthetic oracle fixture generator)")
    args = parser.parse_args()

    exes = {}
    for name in ("test_loop", "test_vision_mrope", "test_text_and_spec"):
        path = find_exe(args.tests_dir, name)
        if path is None:
            print(f"FAIL: required test executable {name} not found in {args.tests_dir} "
                  f"(missing required test infrastructure is explicit — R01-04)")
            return 1
        exes[name] = path

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        fake_model = td / "fake-model-dir"        # never a real model path
        fake_model.mkdir()
        fake_adapter = td / "fake-loop-adapter"
        fake_adapter.mkdir()
        fake_tokenizer = td / "fake-tokenizer-dir"
        fake_tokenizer.mkdir()
        bad_golden = td / "malformed_golden.bin"
        bad_golden.write_bytes(b"\x00\x01\x02")  # truncated: header incomplete

        # Synthetic oracle fixtures (QA01-R01B): one valid + the 11 malformed
        # classes, all produced by the independent reference generator.
        valid_oracle = td / "qa01_mrope_oracle_v1.bin"
        if not gen_fixture(args.generator, valid_oracle):
            return 1
        neg_paths = {}
        for mode, _diag in B03_NEGATIVE_MODES:
            p = td / f"neg_{mode}.bin"
            if not gen_fixture(args.generator, p, negative=mode):
                return 1
            neg_paths[mode] = p

        # ---- A. refusal: artifact path WITHOUT the allow flag (fail-closed) ----
        case("loop: adapter path without allow flag is refused",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc="nonzero", expect_substr="refusing",
             expect_absent="QA01-BOUNDARY")
        case("vision: model dir without allow flag is refused",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc="nonzero", expect_substr="refusing",
             expect_absent="QA01-BOUNDARY")
        case("text: tokenizer dir without allow flag is refused",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             {"QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc="nonzero", expect_substr="refusing",
             expect_absent="QA01-BOUNDARY")

        # ---- B. explicit DEFERRED-LIVE: no artifact path (recorded outcome;
        #      exit 0 + token => the registered CTest entry is Skipped, never
        #      Passed; the boundary marker must be absent) ----
        case("loop: no artifact path => explicit DEFERRED-LIVE (recorded, not PASS-as-executed)",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             None,
             expect_rc=0, expect_substr="QA01-DEFERRED-LIVE",
             expect_absent="QA01-BOUNDARY")
        case("vision: no artifact path => explicit DEFERRED-LIVE (recorded, not PASS-as-executed)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             None,
             expect_rc=0, expect_substr="QA01-DEFERRED-LIVE",
             expect_absent="QA01-BOUNDARY")
        case("text: no artifact path => explicit DEFERRED-LIVE (recorded, not PASS-as-executed)",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             None,
             expect_rc=0, expect_substr="QA01-DEFERRED-LIVE",
             expect_absent="QA01-BOUNDARY")

        # ---- C. STRUCTURAL ISOLATION (R01): a contaminated environment
        #      (allow flag + fake artifact path) cannot make a default (PRE_LIVE)
        #      invocation reach a real artifact loader: no QA01-BOUNDARY marker,
        #      FINAL_LIVE subcases structurally deferred, PRE_LIVE subcases run.
        # Isolation is asserted without asserting the suite's exit code: the
        # structural-deferral note proves default dispatch started and deferred
        # loop_weights_real, and the absent boundary proves the FINAL_LIVE
        # loader was never reached. Loop's PRE_LIVE subcase health is the loop
        # CTest entry's concern; the host-only text case below still asserts
        # full rc=0 + PASS under contamination. The vision case asserts exit 2,
        # robust with or without a GPU: with a GPU embed executes while
        # mrope_parity stays BLOCKED (no oracle in this case's env); without a
        # GPU both are BLOCKED — either way mrope_parity BLOCKED => exit 2.
        case("loop: default dispatch + contaminated env never reaches the loader "
             "(structural PRE_LIVE-only dispatch; isolation via deferred-note + "
             "absent boundary, exit code not asserted)",
             [exes["test_loop"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc="any", expect_substr=["QA01-DEFERRED-LIVE"],
             expect_absent="QA01-BOUNDARY")
        case("text: default dispatch + contaminated env never reaches the loader "
             "(structural PRE_LIVE-only dispatch)",
             [exes["test_text_and_spec"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc=0, expect_substr=["PASS test_text_and_spec", "QA01-DEFERRED-LIVE"],
             expect_absent="QA01-BOUNDARY")
        case("vision: default dispatch + contaminated env never reaches the vision loader "
             "(mrope_parity oracle fixture absent => BLOCKED, never PASS)",
             [exes["test_vision_mrope"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc=2, expect_substr=["BLOCKED test_vision_mrope", "QA01-DEFERRED-LIVE"],
             expect_absent="QA01-BOUNDARY")

        # ---- D. explicit FINAL_LIVE selection reaches the guarded boundary
        #      (R01 acceptance: mocked paths only — never real weights) ----
        case("loop: explicit subcase + allow flag + fake adapter dir => boundary reached, "
             "loader fails on missing sidecars (not a guard refusal)",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc="nonzero", expect_substr=["QA01-BOUNDARY", "sidecars missing"],
             expect_absent="refusing")
        case("text: explicit subcase + allow flag + fake tokenizer dir => boundary reached, "
             "loader fails on missing tokenizer.json (R02: fixture resolution per subcase)",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc="nonzero", expect_substr=["QA01-BOUNDARY", "does not contain tokenizer.json"],
             expect_absent="refusing")
        case("vision: explicit subcase + allow flag + fake model dir, golden absent => "
             "boundary reached, then BLOCKED (missing mandatory fixture, R03)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc=2, expect_substr=["QA01-BOUNDARY", "BLOCKED"],
             expect_absent="refusing")
        case("vision: explicit subcase + allow flag + fake model dir + malformed golden => "
             "boundary reached, malformed fixture fails before GPU execution",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_VISION_GOLDEN": str(bad_golden)},
             expect_rc="nonzero", expect_substr=["QA01-BOUNDARY", "FAIL test_vision_mrope"],
             expect_absent="refusing")

        # ---- E. authorized selection with a missing mandatory artifact path =>
        #      BLOCKED (exit 2), never PASS (R03) ----
        case("loop: allow flag but no artifact path => BLOCKED (exit 2)",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1"},
             expect_rc=2, expect_substr=["BLOCKED(guard)", "BLOCKED test_loop"])
        case("text: allow flag but no tokenizer dir => BLOCKED (exit 2)",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1"},
             expect_rc=2, expect_substr=["BLOCKED(guard)", "BLOCKED test_text_and_spec"])
        case("vision: allow flag but no model dir => BLOCKED (exit 2)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1"},
             expect_rc=2, expect_substr=["BLOCKED(guard)", "BLOCKED test_vision_mrope"])

        # ---- F. missing mandatory fixture in a PRE_LIVE subcase => BLOCKED,
        #      never PASS (R03) ----
        case("vision: mrope_parity without oracle fixture => BLOCKED (exit 2, never PASS)",
             [exes["test_vision_mrope"], "--subcase", "mrope_parity"],
             None,
             expect_rc=2, expect_substr=["BLOCKED(fixture)", "BLOCKED test_vision_mrope"],
             expect_absent="PASS test_vision_mrope")

        # ---- G/H. provided-but-nonexistent / malformed fixture paths are hard
        #      failures, never silent skips (fail-closed) ----
        case("vision: malformed oracle fixture fails (mrope_parity, before GPU execution)",
             [exes["test_vision_mrope"], "--subcase", "mrope_parity"],
             {"QWENGINE_VISION_MROPE_ORACLE": str(neg_paths["truncated"])},
             expect_rc="nonzero", expect_substr="FAIL test_vision_mrope")
        case("vision: nonexistent oracle path fails (no silent skip)",
             [exes["test_vision_mrope"], "--subcase", "mrope_parity"],
             {"QWENGINE_VISION_MROPE_ORACLE": str(td / "does-not-exist.bin")},
             expect_rc="nonzero", expect_substr="does not exist or is not readable")

        # ---- B-03. robust parser: every malformed oracle class is rejected
        #      host-only with an explicit diagnostic (exact exit 1, no CUDA
        #      allocation, no PASS). The parser validates before any large
        #      allocation (tests/qa01_mrope_oracle.h bounded rules). ----
        for mode, diag in B03_NEGATIVE_MODES:
            case(f"vision: mrope_parity rejects '{mode}' oracle fixture (B-03, host-only)",
                 [exes["test_vision_mrope"], "--subcase", "mrope_parity"],
                 {"QWENGINE_VISION_MROPE_ORACLE": str(neg_paths[mode])},
                 expect_rc=1, expect_substr=[diag, "FAIL test_vision_mrope"],
                 expect_absent="PASS test_vision_mrope")

        # ---- B-04. injectable mock loader boundary: reached exactly once and
        #      only AFTER fixture validation; invalid/unauthorized => ZERO
        #      callbacks and no file opened. ----
        case("vision: mock loader reached exactly once after fixture validation (B-04)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_VISION_MROPE_ORACLE": str(valid_oracle),
              "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc=0,
             expect_substr=["QA01-MOCK-BOUNDARY", "QA01-MOCK-CALLS=1\n",
                            "PASS test_vision_mrope"],
             expect_absent="refusing")
        case("vision: mock loader NOT called on malformed oracle (B-04, zero callbacks)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_VISION_MROPE_ORACLE": str(neg_paths["truncated"]),
              "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc=1, expect_substr="FAIL test_vision_mrope",
             expect_absent="QA01-MOCK-CALLS")
        case("vision: mock loader NOT called when oracle absent (B-04, BLOCKED, zero callbacks)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc=2, expect_substr=["BLOCKED(fixture)", "BLOCKED test_vision_mrope"],
             expect_absent="QA01-MOCK-CALLS")
        case("vision: mock loader refused without the allow flag (B-04, zero callbacks)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_MODEL_DIR": str(fake_model), "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc="nonzero", expect_substr="refusing",
             expect_absent=["QA01-MOCK-CALLS", "QA01-BOUNDARY"])

        # ---- B-05. independent dispatch: a valid oracle under a contaminated
        #      environment still PASSes the PRE_LIVE subcases with zero
        #      FINAL_LIVE callbacks; embed_inject alone PASSes with no fixture. ----
        case("vision: default dispatch + valid oracle + contaminated env => embed+parity "
             "execute, zero FINAL_LIVE callbacks (B-05)",
             [exes["test_vision_mrope"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_VISION_MROPE_ORACLE": str(valid_oracle)},
             expect_rc=0,
             expect_substr=["PASS test_vision_mrope", "executed: embed_inject, mrope_parity"],
             expect_absent=["QA01-BOUNDARY", "QA01-MOCK"])
        case("vision: embed_inject alone, no fixture => independent PASS (B-05)",
             [exes["test_vision_mrope"], "--subcase", "embed_inject"],
             None,
             expect_rc=0, expect_substr=["PASS test_vision_mrope", "executed: embed_inject"],
             expect_absent="QA01-BOUNDARY")

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_guard_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_guard_selftest (structural isolation, refusals, boundary reach, "
          "blocked/deferred outcomes, fixture failures, parser rejections and mock-boundary "
          "ordering all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())