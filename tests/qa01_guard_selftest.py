#!/usr/bin/env python3
"""QA01: negative-guard selftest for the fail-closed FINAL_LIVE model guards
(tests/qa01_guards.h) in the mixed-suite test executables.

Black-box by construction: every case runs a built test executable as a
subprocess with controlled environment and asserts the exit status plus an
explicit diagnostic. Model-free throughout — only temporary fake paths are
used; no real checkpoint, drafter, adapter, vision/audio model or model-repo
fixture is ever referenced.

Review requirement (QA01-V00 / requirement 1) — the negative guard proves:
  * a real artifact path provided WITHOUT QWENGINE_ALLOW_FINAL_LIVE=1 is
    REFUSED with a nonzero exit BEFORE any file is opened (fail-closed);
  * with no artifact path, the FINAL_LIVE subcase reports an explicit
    DEFERRED-LIVE skip (visible, recorded — never a silent pass);
  * with the allow flag set, the gate defers to the loader, which still fails
    explicitly on the (fake) path — the refusal message is specific to the
    missing allow flag;
  * a malformed golden fixture fails with a nonzero exit.

All exercised paths are host-only: the guards and fixture validation run
before any CUDA context is created, so this selftest needs no GPU.

Usage (registered by tests/CMakeLists.txt with --tests-dir pointing at the
build's test-executable directory):

    python tests/qa01_guard_selftest.py --tests-dir <build>/tests

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved or a
required executable is missing (explicit — never a silent pass).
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


def case(name, exe_args, env_extra, expect_rc_nonzero, expect_substr, stream=None):
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    rc, out = stream_run(exe_args, clean_env(env_extra))
    ok = (rc != 0) == expect_rc_nonzero
    if ok and expect_substr is not None:
        ok = expect_substr in out
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected_rc_nonzero={expect_rc_nonzero} "
              f"expect_substr={expect_substr!r}\n--- output ---\n{out}\n--------------")
    else:
        print(f"ok   case {name!r}")


def stream_run(args, env):
    proc = subprocess.run(args, capture_output=True, text=True, timeout=120, env=env)
    return proc.returncode, proc.stdout + proc.stderr


def main():
    parser = argparse.ArgumentParser(description="QA01 fail-closed guard negative tests")
    parser.add_argument("--tests-dir", required=True,
                        help="directory containing the built test executables")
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

        # ---- refusal: artifact path WITHOUT the allow flag (fail-closed) ----
        case("loop: adapter path without allow flag is refused",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc_nonzero=True, expect_substr="refusing")
        case("vision: model dir without allow flag is refused",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc_nonzero=True, expect_substr="refusing")
        case("text: tokenizer dir without allow flag is refused",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             {"QWENGINE_TOKENIZER_DIR": str(fake_tokenizer)},
             expect_rc_nonzero=True, expect_substr="refusing")

        # ---- explicit DEFERRED-LIVE skip: no artifact path ----
        case("loop: no artifact path => explicit DEFERRED-LIVE skip",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             None,
             expect_rc_nonzero=False, expect_substr="SKIP(DEFERRED-LIVE)")
        case("vision: no artifact path => explicit DEFERRED-LIVE skip",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             None,
             expect_rc_nonzero=False, expect_substr="SKIP(DEFERRED-LIVE)")
        case("text: no artifact path => explicit DEFERRED-LIVE skip",
             [exes["test_text_and_spec"], "--subcase", "frontend"],
             None,
             expect_rc_nonzero=False, expect_substr="SKIP(DEFERRED-LIVE)")

        # ---- allow-flag control: gate defers to the loader, which fails
        #      explicitly on the fake path; the refusal message is specific
        #      to the missing allow flag ----
        case("loop: allow flag + fake adapter dir => loader fails on missing sidecars "
             "(not a guard refusal)",
             [exes["test_loop"], "--subcase", "loop_weights_real"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_LOOP_ADAPTER_DIR": str(fake_adapter)},
             expect_rc_nonzero=True, expect_substr="sidecars missing")
        case("vision: allow flag + model dir but no golden => explicit fixture failure",
             [exes["test_vision_mrope"], "--subcase", "vision_weights"],
             {"QWENGINE_ALLOW_FINAL_LIVE": "1", "QWENGINE_MODEL_DIR": str(fake_model)},
             expect_rc_nonzero=True, expect_substr="QWENGINE_VISION_GOLDEN not provided")

        # ---- malformed golden fixture fails (R01-06-style fail-closed,
        #      model-free: a 3-byte truncated fixture) ----
        case("vision: malformed golden fixture fails",
             [exes["test_vision_mrope"], "--subcase", "mrope_parity"],
             {"QWENGINE_VISION_GOLDEN": str(bad_golden)},
             expect_rc_nonzero=True, expect_substr="ERROR")

        # ---- provided-but-nonexistent fixture path is a hard failure,
        #      never a silent skip ----
        case("vision: nonexistent golden path fails (no silent skip)",
             [exes["test_vision_mrope"], "--subcase", "mrope_parity"],
             {"QWENGINE_VISION_GOLDEN": str(td / "does-not-exist.bin")},
             expect_rc_nonzero=True, expect_substr="does not exist or is not readable")

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_guard_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_guard_selftest (negative guards and fixture failures all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
