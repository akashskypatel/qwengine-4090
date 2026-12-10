#!/usr/bin/env python3
"""QA01: negative-guard + phase-isolation selftest for the fail-closed FINAL_LIVE
model guards, the freeze closure and the structural phase dispatch
(tests/qa01_guards.h) in the mixed-suite test executables.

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
      defer its FINAL_LIVE subcases (QA01-DEFERRED-LIVE notes).

  R03 (accurate outcomes — no false-green qualification):
    * an explicitly selected FINAL_LIVE subcase without authorization records
      a visible DEFERRED-LIVE outcome with the RESERVED skip exit code 3
      (QA01-R01C-A / C-02 — never exit 0, never an output-regex skip);
    * an authorized selection with a missing mandatory artifact path is
      BLOCKED (exit 2), never PASS;
    * a missing mandatory fixture in a PRE_LIVE subcase is BLOCKED (exit 2),
      never PASS; a provided-but-missing fixture path is a hard FAIL; a
      malformed fixture fails before any GPU execution.

Review requirements covered (QA01-R01B / R01B-R02 — B-03/B-04/B-05, B-R02-01..03):
the full malformed-oracle class matrix (host-only, exact exit 1), the mock
boundary (FINAL_LIVE mock substitution refused; PRE_LIVE vision_fixture_mock
exactly-once / zero-callback) and independent dispatch (valid oracle under a
contaminated environment still PASSes the PRE_LIVE subcases with zero FINAL_LIVE
callbacks).

Review requirements covered (QA01-R01C-A — C-01/02/03/09a/b/10a; findings
A-04/A-05, D-C01/D-C02, B2-C01/B2-C03):

  C-03 (full argv validation): unknown, duplicate, conflicting, trailing,
    missing or empty arguments — and --help/--list-subcases combined with
    anything — are refused with exit 1 and an exact diagnostic BEFORE any
    callback, fixture access or GPU use (the old parser returned at the first
    --subcase match and never saw trailing/duplicate flags). Positive
    --help/--list-subcases remain exclusive informational modes (exit 0).

  C-02 (reserved skip return code, not output regex): an explicit FINAL_LIVE
    deferral exits with the reserved code 3 (the registered CTest entry's
    SKIP_RETURN_CODE 3 maps it to Skipped — never Passed); a synthetic CTest
    fixture proves the old skip token in a path or error message with exit 1/2
    is reported FAILED, never Skipped; the live registry audit proves no entry
    carries SKIP_REGULAR_EXPRESSION/DISABLED/ENVIRONMENT/DEPENDS and exactly
    the FINAL_LIVE subcase entries carry SKIP_RETURN_CODE 3.

  C-10a (freeze closure + mock presence + role separation; B2-C01):
    * allow flag + artifact path is ENV-ONLY authorization: every mixed suite
      refuses it with QA01-FINAL-CLOSED BEFORE any fixture resolution,
      artifact open or loader call — QA01-BOUNDARY is absent from EVERY
      C-A invocation (the old boundary-reach cases are superseded);
    * QWENGINE_QA01_MOCK_LOADER PRESENCE under the real vision identity is
      refused for ANY value — empty, whitespace, "0", "1" and malformed —
      before the gate and before any fixture resolution (env_set's
      empty-is-unset semantics would fall through to real mode: the B2-C01
      defect); zero mock callbacks in every case;
    * mock/real fixture role separation: the PRE_LIVE vision_fixture_mock
      subcase consumes QWENGINE_VISION_MOCK_GOLDEN (the MOCK role) and never
      the real-role QWENGINE_VISION_GOLDEN; a mock-role fixture can never
      authorize or substitute the real identity.

  C-09a/b (prior D obligations): every negative child runs from an explicitly
    sanitized environment (all artifact/fixture/allow/mock vars removed —
    GUARD_ENV_VARS, mirrored from tests/qa01_pre_live.sh); exact refusal 1 /
    blocked 2 / deferred 3 on dummy cases; the loop host-only oracle_negative
    dispatch is proven with exact outcomes under contamination (a math-only
    oracle is not a dispatch test); the loop default-contamination case no
    longer accepts any exit (the accepted R01D fix makes it deterministic).

GPU note: every guard/refusal/blocked/deferred/parse/mock/argv case is
host-only (no CUDA context is created before the gates pass; the parser
rejections, the golden validation rejections, the argv rejections and the
mock-boundary cases never reach a CUDA call). Two default-dispatch
structural-isolation cases execute the suites' model-free PRE_LIVE subcases
(synthetic CUDA kernels) on the qualification GPU so the FINAL_LIVE loader's
unreachability is proven from real default-dispatch output: loop (its PRE_LIVE
subcases — with the accepted R01D fix the deterministic outcome under
contamination is rc=0 + PASS; a host without a CUDA device fails this case
loudly, never silently) and vision_mrope (embed executes while mrope_parity
stays BLOCKED without an oracle => exit 2 — robust with or without a GPU).
They touch no real artifact.

Usage (registered by tests/CMakeLists.txt with --tests-dir pointing at the
build's test-executable directory and --generator pointing at the independent
MRoPE reference script):

    python tests/qa01_guard_selftest.py --tests-dir <build>/tests \
        --generator tests/qa01_mrope_reference.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved or a
required executable/fixture/tool is missing (explicit — never a silent pass).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

CASES_RUN = 0
CASES_FAILED = 0

# Every QWENGINE_* variable the guards consult; each case starts from an
# environment with ALL of them removed (pre-live env hygiene, mirrored from
# tests/qa01_pre_live.sh; QA01-R01C-A / C-09a: the role-separated mock golden
# QWENGINE_VISION_MOCK_GOLDEN is part of the sanitized set).
GUARD_ENV_VARS = (
    "QWENGINE_ALLOW_FINAL_LIVE",
    "QWENGINE_MODEL_DIR",
    "QWENGINE_LOOP_ADAPTER_DIR",
    "QWENGINE_TOKENIZER_DIR",
    "QWENGINE_VISION_GOLDEN",
    "QWENGINE_VISION_MOCK_GOLDEN",
    "QWENGINE_VISION_MROPE_ORACLE",
    "QWENGINE_QA01_MOCK_LOADER",
)

# The deliberately malformed oracle fixtures (tests/qa01_mrope_reference.py
# --negative MODE) and the parser diagnostic each must produce (B-03; the
# B2-01 additions are QA01-R01B-R02 / B-R02-01).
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
    # QA01-R01B-R02 (B-R02-01 / B2-01):
    ("delta-int32-min", "outside (-2^24, 2^24)"),
    ("delta-int32-max", "outside (-2^24, 2^24)"),
    ("eff-pos-negative", "effective rotation position"),
    ("eff-pos-oversize", "effective rotation position"),
    ("grid-zero", "grid dimension"),
    ("grid-huge", "grid dimension"),
    ("grid-overflow-product", "grid dimension"),
    ("qsa-split-nonzero", "canonical"),
    ("grid-logical-pos", "canonical"),
    ("grid-rope-delta", "canonical"),
    ("aligned-split", "mandatory case inventory"),
    ("delta-tamper", "mandatory case inventory"),
    ("missing-mandatory-id", "mandatory case inventory"),
    ("dup-case-id", "duplicate case_id"),
    ("nonfinite-inf", "non-finite"),
)

# Markers that must be ABSENT from every refused invocation: nothing executed,
# no boundary entered, no mock callback, no deferral record.
NO_EXECUTION_MARKERS = ["PASS test_", "QA01-BOUNDARY", "QA01-MOCK", "QA01-DEFERRED-LIVE",
                        "QA01-FINAL-CLOSED", "BLOCKED"]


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
    exact exit code (e.g. 2 for BLOCKED, 3 for the reserved skip).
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


def check(name, ok, details=""):
    """Custom case (registry audit, synthetic CTest fixture): the caller does
    the work and asserts; the accounting matches case()."""
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    if ok:
        print(f"ok   case {name!r}")
    else:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: {details}")


def gen_fixture(generator, out_path, negative=None, golden=False, golden_negative=None):
    """Run the independent MRoPE reference generator to produce a fixture
    (QWMO oracle by default; the synthetic LEGACY golden with golden=True —
    QA01-R01B-R02 / B2-02). Returns True on success. Fixture supply failure is
    an explicit selftest failure (missing required infrastructure is never a
    silent pass)."""
    args = [sys.executable, str(generator), "--out", str(out_path)]
    if golden:
        args.append("--golden")
    if negative is not None:
        args += ["--negative", negative]
    if golden_negative is not None:
        args += ["--golden-negative", golden_negative]
    proc = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        print(f"FAIL: fixture generation failed for "
              f"{golden_negative or negative or ('valid golden' if golden else 'valid oracle')} "
              f"({out_path}):\n{proc.stdout}\n{proc.stderr}")
        return False
    return True


def registry_audit(tests_dir):
    """C-02 live-registry property audit (ctest enumeration only — nothing is
    executed): no entry may carry SKIP_REGULAR_EXPRESSION/DISABLED/ENVIRONMENT/
    DEPENDS; exactly the FINAL_LIVE-labeled entries carry SKIP_RETURN_CODE 3;
    PRE_LIVE entries never carry a skip code. Returns (ok, details)."""
    build_dir = Path(tests_dir).parent
    ctest = shutil.which("ctest")
    if not ctest:
        return False, ("ctest not found on PATH — the live-registry audit cannot run "
                       "(missing required test infrastructure is explicit — never a silent pass)")
    proc = subprocess.run([ctest, "--test-dir", str(build_dir), "--show-only=json-v1"],
                          capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        return False, f"ctest enumeration exited {proc.returncode}: {proc.stderr.strip()}"
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return False, f"cannot parse ctest JSON: {exc}"
    tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(tests, list) or not tests:
        return False, "registry has no tests list"
    forbidden = ("SKIP_REGULAR_EXPRESSION", "DISABLED", "ENVIRONMENT", "DEPENDS")
    problems = []
    final_live = 0
    for t in tests:
        name = t.get("name", "?")
        props = {p.get("name"): p.get("value") for p in (t.get("properties") or [])
                 if isinstance(p, dict)}
        labels = set()
        lv = props.get("LABELS")
        if isinstance(lv, list):
            labels = {str(x) for x in lv}
        elif lv is not None:
            labels = {str(lv)}
        for prop in forbidden:
            if prop in props:
                problems.append(f"{name!r} carries forbidden property {prop}")
        has_skip = "SKIP_RETURN_CODE" in props
        if "FINAL_LIVE" in labels:
            final_live += 1
            if not has_skip or str(props["SKIP_RETURN_CODE"]) != "3":
                problems.append(f"{name!r} (FINAL_LIVE) must carry SKIP_RETURN_CODE 3, "
                                f"got {props.get('SKIP_RETURN_CODE')!r}")
        elif has_skip:
            problems.append(f"{name!r} (not FINAL_LIVE) carries SKIP_RETURN_CODE "
                            f"{props['SKIP_RETURN_CODE']!r} — a PRE_LIVE entry must never skip")
    if final_live == 0:
        problems.append("no FINAL_LIVE entry found in the registry")
    return (not problems), ("; ".join(problems) if problems else
                            f"{len(tests)} entries audited, {final_live} FINAL_LIVE with "
                            f"SKIP_RETURN_CODE 3")


def ctest_skip_fixture(td, ctest, cmake):
    """C-02 synthetic CTest fixture: a mini project proving the CTest result
    semantics directly —
      * the OLD skip token in a test's ERROR OUTPUT with exit 1/2 => FAILED
        (never Skipped — the old SKIP_REGULAR_EXPRESSION masked exactly this);
      * the OLD skip token in a test's PATH with exit 1 => FAILED;
      * exit 3 WITH SKIP_RETURN_CODE 3 => Skipped (the reserved mechanism);
      * exit 1/2 without any skip property => FAILED.
    Returns (ok, details)."""
    proj = Path(td) / "ctest_fixture"
    proj.mkdir()
    (proj / "token_fail.py").write_text(
        "import sys\nsys.stderr.write('QA01-DEFERRED-LIVE token inside an error message\\n')\n"
        "sys.exit(1)\n", encoding="utf-8")
    (proj / "token_fail2.py").write_text(
        "import sys\nsys.stderr.write('QA01-DEFERRED-LIVE token inside an error message\\n')\n"
        "sys.exit(2)\n", encoding="utf-8")
    # The old skip token in the test's PATH (script filename), exit 1.
    (proj / "QA01-DEFERRED-LIVE_path.py").write_text(
        "import sys\nsys.exit(1)\n", encoding="utf-8")
    (proj / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(qa01_ctest_fixture C)\n"
        "enable_testing()\n"
        "add_test(NAME tokfail_1 COMMAND \"" + sys.executable + "\" \"" +
        str(proj / "token_fail.py") + "\")\n"
        "add_test(NAME tokfail_2 COMMAND \"" + sys.executable + "\" \"" +
        str(proj / "token_fail2.py") + "\")\n"
        "add_test(NAME tokfail_path COMMAND \"" + sys.executable + "\" \"" +
        str(proj / "QA01-DEFERRED-LIVE_path.py") + "\")\n"
        "add_test(NAME tokdefer COMMAND \"" + sys.executable +
        "\" -c \"import sys; sys.exit(3)\")\n"
        "set_tests_properties(tokdefer PROPERTIES SKIP_RETURN_CODE 3)\n",
        encoding="utf-8")
    cfg = subprocess.run([cmake, "-S", str(proj), "-B", str(proj / "build")],
                         capture_output=True, text=True, timeout=300)
    if cfg.returncode != 0:
        return False, f"fixture cmake configure failed: {cfg.stderr.strip()}"
    junit = proj / "results.xml"
    run = subprocess.run([ctest, "--test-dir", str(proj / "build"),
                          "--output-junit", str(junit)],
                         capture_output=True, text=True, timeout=300)
    if not junit.is_file():
        return False, (f"ctest run produced no junit report (rc={run.returncode}): "
                       f"{run.stdout[-400:]} {run.stderr[-400:]}")
    try:
        root = ET.parse(junit).getroot()
    except ET.ParseError as exc:
        return False, f"cannot parse junit report: {exc}"
    results = {}
    for tc in root.iter("testcase"):
        name = tc.get("name")
        if tc.find("failure") is not None:
            results[name] = "Failed"
        elif tc.find("skipped") is not None:
            results[name] = "Skipped"
        elif tc.find("error") is not None:
            results[name] = "Error"
        else:
            results[name] = "Passed"
    problems = []
    for name, expect in (("tokfail_1", "Failed"), ("tokfail_2", "Failed"),
                         ("tokfail_path", "Failed"), ("tokdefer", "Skipped")):
        if results.get(name) != expect:
            problems.append(f"{name}: got {results.get(name)!r}, expected {expect!r}")
    return (not problems), ("; ".join(problems) if not problems else
                            f"results: {results}")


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
    for name in ("test_loop", "test_vision_mrope", "test_text_and_spec",
                 "qa01_oracle_host_test"):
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

        # Synthetic oracle fixtures (QA01-R01B; QA01-R01B-R02 extends the
        # classes): one valid + every malformed class, all produced by the
        # independent reference generator.
        valid_oracle = td / "qa01_mrope_oracle_v1.bin"
        if not gen_fixture(args.generator, valid_oracle):
            return 1
        neg_paths = {}
        for mode, _diag in B03_NEGATIVE_MODES:
            p = td / f"neg_{mode}.bin"
            if not gen_fixture(args.generator, p, negative=mode):
                return 1
            neg_paths[mode] = p

        # Synthetic legacy golden fixtures (QA01-R01B-R02 / B2-02): one valid +
        # representative malformed classes for the typed-boundary integration
        # cases (the full class matrix is the host test binary's job).
        valid_golden = td / "qa01_legacy_golden.bin"
        if not gen_fixture(args.generator, valid_golden, golden=True):
            return 1
        neg_golden_paths = {}
        for gmode in ("g-partial-header", "g-nan-bf16", "g-merge-mismatch"):
            p = td / f"golden_neg_{gmode}.bin"
            if not gen_fixture(args.generator, p, golden=True, golden_negative=gmode):
                return 1
            neg_golden_paths[gmode] = p

        # ---- A. refusal: artifact path WITHOUT the allow flag (fail-closed) ----
        case("loop: adapter path without allow flag is refused",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc=1, expect_substr="refusing",
             expect_absent="QA01-BOUNDARY")
        case("vision: model dir without allow flag is refused",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc=1, expect_substr="refusing",
             expect_absent="QA01-BOUNDARY")
        case("text: tokenizer dir without allow flag is refused",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             {"QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc=1, expect_substr="refusing",
             expect_absent="QA01-BOUNDARY")

        # ---- B. explicit DEFERRED-LIVE: no artifact path (recorded outcome;
        #      RESERVED skip exit code 3 — QA01-R01C-A / C-02: the registered
        #      CTest entry's SKIP_RETURN_CODE 3 maps it to Skipped, never
        #      Passed; exit 1/2 is never skipped even if the token appears in
        #      output; the boundary marker must be absent) ----
        case("loop: no artifact path => explicit DEFERRED-LIVE, reserved skip exit 3",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             None,
             expect_rc=3, expect_substr="QA01-DEFERRED-LIVE",
             expect_absent="QA01-BOUNDARY")
        case("vision: no artifact path => explicit DEFERRED-LIVE, reserved skip exit 3",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             None,
             expect_rc=3, expect_substr="QA01-DEFERRED-LIVE",
             expect_absent="QA01-BOUNDARY")
        case("text: no artifact path => explicit DEFERRED-LIVE, reserved skip exit 3",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             None,
             expect_rc=3, expect_substr="QA01-DEFERRED-LIVE",
             expect_absent="QA01-BOUNDARY")

        # ---- C. STRUCTURAL ISOLATION (R01): a contaminated environment
        #      (allow flag + fake artifact path + mock markers) cannot make a
        #      default (PRE_LIVE) invocation reach a real artifact loader: no
        #      QA01-BOUNDARY marker, FINAL_LIVE subcases structurally deferred,
        #      PRE_LIVE subcases run.
        # The loop case asserts the EXACT deterministic outcome (QA01-R01C-A /
        # C-09b / D-C02: the old "any" expectation is replaced — the accepted
        # R01D fix makes loop's PRE_LIVE subcases deterministic on the
        # qualification GPU; a host without a CUDA device fails this case
        # loudly, never silently). The vision case asserts exit 2, robust with
        # or without a GPU: with a GPU embed executes while mrope_parity stays
        # BLOCKED (no oracle in this case's env); without a GPU both are
        # BLOCKED — either way exit 2. ----
        case("loop: default dispatch + contaminated env never reaches the loader "
             "(structural PRE_LIVE-only dispatch; exact rc=0 + PASS under the accepted "
             "R01D fix; requires the qualification CUDA device)",
             [exes["test_loop"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter),
              "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc=0,
             expect_substr=["PASS test_loop", "QA01-DEFERRED-LIVE"],
             expect_absent=["QA01-BOUNDARY", "QA01-MOCK"])
        # C-09b: the loop host-only negative control is a genuine dispatch test
        # with exact outcomes — host-only (no CUDA), exact rc, zero callbacks,
        # no boundary, no deferral record (explicit selection).
        case("loop: oracle_negative host-only dispatch under full contamination => exact "
             "rc=0, zero callbacks (C-09b: a math-only oracle is not a dispatch test)",
             [exes["test_loop"], "--subcase", "oracle_negative"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter),
              "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc=0,
             expect_substr=["PASS test_loop", "executed: oracle_negative"],
             expect_absent=["QA01-BOUNDARY", "QA01-MOCK", "QA01-DEFERRED-LIVE"])
        case("text: default dispatch + contaminated env never reaches the loader "
             "(structural PRE_LIVE-only dispatch)",
             [exes["test_text_and_spec"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc=0, expect_substr=["PASS test_text_and_spec", "QA01-DEFERRED-LIVE"],
             expect_absent="QA01-BOUNDARY")
        case("vision: default dispatch + contaminated env never reaches the vision loader "
             "(mrope_parity oracle fixture absent => BLOCKED, never PASS)",
             [exes["test_vision_mrope"]],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_QA01_MOCK_LOADER": "1", "QWENGINE_VISION_MOCK_GOLDEN": str(valid_golden)},
             expect_rc=2, expect_substr=["BLOCKED test_vision_mrope", "QA01-DEFERRED-LIVE"],
             expect_absent=["QA01-BOUNDARY", "QA01-MOCK"])

        # ---- D. FREEZE CLOSURE (QA01-R01C-A / C-10a / B2-C01): allow flag +
        #      artifact path is ENV-ONLY authorization — every mixed suite
        #      refuses it (QA01-FINAL-CLOSED) BEFORE any fixture resolution,
        #      artifact open or loader call. The old boundary-reach cases are
        #      SUPERSEDED: QA01-BOUNDARY must be absent and no loader diagnostic
        #      may appear. ----
        case("loop: allow flag + fake adapter dir => CLOSED refusal before any artifact "
             "access (env-only authorization is not authorization)",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc=1, expect_substr="QA01-FINAL-CLOSED",
             expect_absent=["QA01-BOUNDARY", "sidecars missing", "PASS test_loop"])
        case("text: allow flag + fake tokenizer dir => CLOSED refusal before any fixture "
             "access (C-10a)",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc=1, expect_substr="QA01-FINAL-CLOSED",
             expect_absent=["QA01-BOUNDARY", "tokenizer.json", "PASS test_text_and_spec"])
        case("vision: allow flag + fake model dir => CLOSED refusal before any fixture "
             "resolution (no BLOCKED(fixture), no loader)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc=1, expect_substr="QA01-FINAL-CLOSED",
             expect_absent=["QA01-BOUNDARY", "BLOCKED(fixture)", "PASS test_vision_mrope"])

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

        # ---- G. provided-but-nonexistent / malformed fixture paths are hard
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

        # ---- C-10a (B2-C01): mock-flag PRESENCE under the real vision
        #      identity is refused for ANY value — empty, whitespace, "0", "1"
        #      and malformed — BEFORE the gate and before any fixture
        #      resolution. Strongest contamination: allow + path + a VALID
        #      mock-role fixture are all present, and the refusal still comes
        #      first (zero mock callbacks, never PASS, no fixture consumed). ----
        for label, value in (("empty", ""), ("whitespace", " "), ("zero", "0"),
                             ("one", "1"), ("malformed-numeric", "2"),
                             ("malformed-text", "garbage")):
            case(f"vision: mock flag {label} under FINAL_LIVE is refused before the gate "
                 f"and any fixture resolution (C-10a / B2-C01: empty never falls through)",
                 [exes["test_vision_mrope"], "--subcase", "vision_weights"],
                 {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
                  "QWENGINE_VISION_MOCK_GOLDEN": str(valid_golden),
                  "QWENGINE_QA01_MOCK_LOADER": value},
                 expect_rc=1,
                 expect_substr=["FAIL(guard): vision_weights", "mock substitution is refused",
                                "FAIL test_vision_mrope"],
                 expect_absent=["QA01-MOCK-CALLS", "QA01-MOCK-BOUNDARY", "QA01-BOUNDARY",
                                "BLOCKED(fixture)", "PASS test_vision_mrope"])
        case("vision: mock flag refused even WITHOUT the allow flag (refusal precedes the "
             "gate; zero callbacks)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_MODEL_DIR": str(fake_model), "QWENGINE_QA01_MOCK_LOADER": "1"},
             expect_rc=1, expect_substr="mock substitution is refused",
             expect_absent=["QA01-MOCK-CALLS", "QA01-BOUNDARY", "PASS test_vision_mrope"])

        # ---- C-10a: mock/real fixture ROLE SEPARATION — the PRE_LIVE mock
        #      subcase consumes QWENGINE_VISION_MOCK_GOLDEN (the MOCK role) and
        #      never the real-role QWENGINE_VISION_GOLDEN; a mock-role fixture
        #      can never authorize or substitute the real identity. ----
        case("vision: vision_fixture_mock + valid MOCK-role golden => exactly one mock "
             "callback with individual assertion IDs (B2-03 / C-10a)",
             [exes["test_vision_mrope"], "--subcase", "vision_fixture_mock"],
             {"QWENGINE_VISION_MOCK_GOLDEN": str(valid_golden)},
             expect_rc=0,
             expect_substr=["QA01-MOCK-ASSERT:vision_fixture_mock:validated-before-callback",
                            "QA01-MOCK-BOUNDARY: vision_fixture_mock",
                            "QA01-MOCK-CALLS=1\n",
                            "QA01-MOCK-ASSERT:vision_fixture_mock:callback-exactly-once",
                            "PASS test_vision_mrope"],
             expect_absent=["QA01-BOUNDARY", "refusing"])
        case("vision: vision_fixture_mock ignores the REAL-role golden (role separation: "
             "mock fixture absent in the MOCK channel => BLOCKED, zero callbacks)",
             [exes["test_vision_mrope"], "--subcase", "vision_fixture_mock"],
             {"QWENGINE_VISION_GOLDEN": str(valid_golden)},
             expect_rc=2, expect_substr=["BLOCKED(fixture)", "BLOCKED test_vision_mrope"],
             expect_absent=["QA01-MOCK-CALLS", "PASS test_vision_mrope"])
        case("vision: vision_fixture_mock + golden absent => BLOCKED, zero callbacks (B2-03)",
             [exes["test_vision_mrope"], "--subcase", "vision_fixture_mock"],
             None,
             expect_rc=2, expect_substr=["BLOCKED(fixture)", "BLOCKED test_vision_mrope"],
             expect_absent=["QA01-MOCK-CALLS", "PASS test_vision_mrope"])
        case("vision: vision_fixture_mock + malformed golden => FAIL before any callback, "
             "zero callbacks (B2-03)",
             [exes["test_vision_mrope"], "--subcase", "vision_fixture_mock"],
             {"QWENGINE_VISION_MOCK_GOLDEN": str(neg_golden_paths["g-nan-bf16"])},
             expect_rc=1,
             expect_substr=["FAIL test_vision_mrope", "golden fixture validation failed",
                            "zero mock callbacks"],
             expect_absent=["QA01-MOCK-CALLS", "PASS test_vision_mrope"])
        case("vision: vision_fixture_mock under contaminated env (real-role golden + allow + "
             "path present) => still PRE_LIVE mock boundary only, MOCK channel consumed, "
             "no model access (B2-03 / C-10a)",
             [exes["test_vision_mrope"], "--subcase", "vision_fixture_mock"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_VISION_GOLDEN": str(valid_golden),
              "QWENGINE_VISION_MOCK_GOLDEN": str(valid_golden)},
             expect_rc=0,
             expect_substr=["QA01-MOCK-CALLS=1\n", "PASS test_vision_mrope"],
             expect_absent=["QA01-BOUNDARY", "refusing"])
        case("vision: mock-role fixture does NOT authorize the real identity (allow + path "
             "+ valid MOCK-role golden, no mock flag => CLOSED refusal, no fixture consumed)",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model),
              "QWENGINE_VISION_MOCK_GOLDEN": str(valid_golden)},
             expect_rc=1, expect_substr="QA01-FINAL-CLOSED",
             expect_absent=["QA01-BOUNDARY", "BLOCKED(fixture)", "PASS test_vision_mrope"])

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

        # ---- C-03. FULL argv validation: unknown, duplicate, conflicting,
        #      trailing, missing or empty arguments are refused with exit 1 and
        #      an exact diagnostic BEFORE any callback, fixture access or GPU
        #      use (no execution marker of any kind). The parser is shared
        #      (tests/qa01_guards.h): the full matrix runs on vision_mrope;
        #      loop/text/host-test get representative coverage. ----
        V = exes["test_vision_mrope"]
        argv_negatives = (
            ("unknown argument", ["--bogus"], "unrecognized argument"),
            ("duplicate --subcase", ["--subcase", "embed_inject", "--subcase", "mrope_parity"],
             "duplicate --subcase"),
            ("trailing argument", ["--subcase", "embed_inject", "trailing"], "trailing argument"),
            ("missing --subcase NAME", ["--subcase"], "--subcase requires a NAME"),
            ("empty argument", [""], "empty argument"),
            ("empty --subcase NAME", ["--subcase", ""], "empty argument"),
            ("flag-like --subcase NAME", ["--subcase", "--help"], "flag-like"),
            ("--help not exclusive", ["--help", "--list-subcases"], "--help is exclusive"),
            ("--help + --subcase", ["--help", "--subcase", "embed_inject"], "--help is exclusive"),
            ("--list-subcases + --subcase", ["--list-subcases", "--subcase", "embed_inject"],
             "--list-subcases is exclusive"),
        )
        for label, argv, diag in argv_negatives:
            case(f"vision: argv {label} refused before any callback (C-03)",
                 [V] + argv, None,
                 expect_rc=1, expect_substr=[diag, "FAIL"],
                 expect_absent=NO_EXECUTION_MARKERS)
        case("vision: --help exclusive informational mode (exit 0)",
             [V, "--help"], None,
             expect_rc=0, expect_substr="usage:")
        case("vision: --list-subcases exclusive informational mode (exit 0)",
             [V, "--list-subcases"], None,
             expect_rc=0, expect_substr="embed_inject")
        for label, argv, diag in (
                ("unknown argument", ["--bogus"], "unrecognized argument"),
                ("duplicate --subcase", ["--subcase", "oracle_negative",
                                         "--subcase", "workspace_entry"], "duplicate --subcase"),
                ("trailing argument", ["--subcase", "oracle_negative", "trailing"],
                 "trailing argument")):
            case(f"loop: argv {label} refused before any callback (C-03)",
                 [exes["test_loop"]] + argv, None,
                 expect_rc=1, expect_substr=[diag, "FAIL"],
                 expect_absent=NO_EXECUTION_MARKERS)
        for label, argv, diag in (
                ("unknown argument", ["--bogus"], "unrecognized argument"),
                ("duplicate --subcase", ["--subcase", "frontend",
                                         "--subcase", "frontend"], "duplicate --subcase")):
            case(f"text: argv {label} refused before any callback (C-03)",
                 [exes["test_text_and_spec"]] + argv, None,
                 expect_rc=1, expect_substr=[diag, "FAIL"],
                 expect_absent=NO_EXECUTION_MARKERS)
        for label, argv, diag in (
                ("missing --fixture-dir", [], "--fixture-dir is required"),
                ("duplicate --fixture-dir", ["--fixture-dir", str(td), "--fixture-dir", str(td)],
                 "duplicate --fixture-dir"),
                ("trailing argument", ["--fixture-dir", str(td), "extra"],
                 "unrecognized argument"),
                ("empty --fixture-dir value", ["--fixture-dir", ""], "non-empty")):
            case(f"host-test: argv {label} refused before any fixture access (C-03)",
                 [exes["qa01_oracle_host_test"]] + argv, None,
                 expect_rc=1, expect_substr=[diag, "FAIL"],
                 expect_absent=["PASS: qa01_oracle_host_test"])

        # ---- C-02. reserved skip return code: live-registry property audit +
        #      synthetic CTest fixture (the old skip token in path/error with
        #      exit 1/2 => FAILED, never Skipped; exit 3 + SKIP_RETURN_CODE 3 =>
        #      Skipped). ----
        ok, details = registry_audit(args.tests_dir)
        check("registry audit: no SKIP_REGULAR_EXPRESSION/DISABLED/ENVIRONMENT/DEPENDS; "
              "exactly the FINAL_LIVE entries carry SKIP_RETURN_CODE 3 (C-02)",
              ok, details)
        cmake = shutil.which("cmake")
        ctest = shutil.which("ctest")
        if cmake is None or ctest is None:
            check("C-02 synthetic CTest fixture (cmake + ctest required)", False,
                  f"cmake={cmake} ctest={ctest} — missing required test infrastructure is "
                  f"explicit (never a silent pass)")
        else:
            ok, details = ctest_skip_fixture(td, ctest, cmake)
            check("C-02 synthetic CTest fixture: old skip token in path/error with exit 1/2 "
                  "=> FAILED (never Skipped); exit 3 + SKIP_RETURN_CODE 3 => Skipped",
                  ok, details)

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_guard_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_guard_selftest (structural isolation, refusals, freeze closure, "
          "reserved-skip deferrals, blocked outcomes, fixture failures, parser rejections, "
          "mock-presence/role separation, full argv validation and registry/skip-property "
          "audits all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
