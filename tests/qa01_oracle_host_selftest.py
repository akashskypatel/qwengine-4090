#!/usr/bin/env python3
"""QA01-R01B-R02 (B2-01/B2-02/B2-03): wrapper for the host-only fixture-
boundary test binary (tests/qa01_oracle_host_test.cpp).

Supplies every fixture through the sanctioned independent generator
(tests/qa01_mrope_reference.py) — the binary never fabricates fixtures — then
runs the binary and asserts the full pass. The negative-mode lists are derived
from the generator module itself (single source of truth; the generator
selftest pins the exact sets), so a generator mode that the binary does not
handle fails loudly via the binary's fixture-dir sync guard.

UBSan (B2-01 "no signed UB under host UBSan if available"): the CMake target
compiles the binary with -fsanitize=undefined when the compiler supports it,
and this wrapper runs it with UBSAN_OPTIONS=halt_on_error=1 — any signed-UB
report (e.g. a regression of the INT32_MIN negation class) aborts the run and
fails this test explicitly.

Usage (registered by tests/CMakeLists.txt):

    python tests/qa01_oracle_host_selftest.py \
        --tests-dir <build>/tests --generator tests/qa01_mrope_reference.py

Exit status: 0 = all fixtures behaved as expected, 1 = any case misbehaved or
a required executable/fixture is missing (explicit — never a silent pass).
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

# QA01-R01C-A (finding B2-C03): required-case-set floor for the host binary's
# check count (the binary's own summary). Coverage: valid oracle control
# (mandatory six-case inventory) + 26 QWMO classes + valid golden control +
# 14 golden classes + mock-boundary ordering = 64 checks; QA01-R01C-B1 adds
# the bounded-file boundary section (valid exact fixture through the bounded
# read path; directory / FIFO (bounded) / cap+1 sparse / empty / short /
# trailing / unreadable rejections; source-readable + materialization guards)
# = +16 checks -> 80 observed on the qualification host (WSL2 RTX 4090,
# commit 8c96c0b). The floor is raised to the exact observed count — the
# deliberate two-sided change B2-C03 requires (a silently dropped check class
# would lower the count and fail this floor).
MIN_REQUIRED_CHECKS = 80


def main():
    ap = argparse.ArgumentParser(
        description="QA01-R01B-R02 host-only fixture-boundary test wrapper "
                    "(QWMO parser + typed golden validator + mock boundary)")
    ap.add_argument("--tests-dir", required=True,
                    help="directory containing the built test executables")
    ap.add_argument("--generator", required=True,
                    help="path to tests/qa01_mrope_reference.py (the sanctioned "
                         "independent fixture generator)")
    args = ap.parse_args()

    generator = Path(args.generator)
    if not generator.is_file():
        print(f"FAIL: required generator not found: {generator} "
              f"(missing required test infrastructure is explicit — R01-04)")
        return 1

    host_test = None
    for candidate in ("qa01_oracle_host_test", "qa01_oracle_host_test.exe"):
        p = Path(args.tests_dir) / candidate
        if p.is_file():
            host_test = p
            break
    if host_test is None:
        print(f"FAIL: required host test executable qa01_oracle_host_test not found "
              f"in {args.tests_dir} (missing required test infrastructure is "
              f"explicit — R01-04)")
        return 1

    # Derive the negative-mode lists from the generator module (single source
    # of truth). The generator is stdlib-only and host-only; importing it runs
    # no side effects (main() is __name__-guarded).
    sys.path.insert(0, str(generator.parent))
    try:
        import qa01_mrope_reference as gen
    except Exception as exc:  # noqa: BLE001 — any import problem is explicit
        print(f"FAIL: cannot import the generator module {generator}: {exc}")
        return 1
    oracle_modes = sorted(gen.NEGATIVE_MODES)
    golden_modes = sorted(gen.NEGATIVE_MODES_GOLDEN)
    print(f"negative classes: {len(oracle_modes)} QWMO + {len(golden_modes)} golden "
          f"(derived from the generator)")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        def generate(out_name, extra_args):
            out = td / out_name
            proc = subprocess.run(
                [sys.executable, str(generator), "--out", str(out)] + extra_args,
                capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                print(f"FAIL: fixture generation failed for {out_name} {extra_args}:\n"
                      f"{proc.stdout}\n{proc.stderr}")
                return False
            if not out.is_file() or out.stat().st_size == 0:
                print(f"FAIL: generated fixture is missing or empty: {out}")
                return False
            return True

        # Valid controls + every malformed class, all from the sanctioned
        # generator (the ONLY way fixtures are produced).
        if not generate("oracle_valid.bin", []):
            return 1
        for mode in oracle_modes:
            if not generate(f"oracle_neg_{mode}.bin", ["--negative", mode]):
                return 1
        if not generate("golden_valid.bin", ["--golden"]):
            return 1
        for mode in golden_modes:
            if not generate(f"golden_neg_{mode}.bin",
                            ["--golden", "--golden-negative", mode]):
                return 1

        env = dict(os.environ)
        # Fail closed on any sanitizer report: a UBSan diagnostic (e.g. the
        # INT32_MIN negation class regressing) aborts the run instead of
        # passing silently.
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        proc = subprocess.run([str(host_test), "--fixture-dir", str(td)],
                              capture_output=True, text=True, timeout=600, env=env)
        out = proc.stdout + proc.stderr
        print(out)
        # QA01-R01C-A (finding B2-C03): reconcile the required case set, not
        # just a PASS marker — the binary's summary line carries the exact
        # check count and the wrapper asserts it against a required-case-set
        # floor. Raising the floor is a deliberate two-sided change (the checks
        # are added to the binary first; a silently dropped check class would
        # otherwise lower the count and still pass the marker check).
        m = re.search(r"PASS: qa01_oracle_host_test \((\d+) checks\)", out)
        if proc.returncode != 0 or m is None or int(m.group(1)) < MIN_REQUIRED_CHECKS:
            got = m.group(1) if m else None
            print(f"FAIL: qa01_oracle_host_selftest — host test misbehaved "
                  f"(rc={proc.returncode}, checks={got}, required floor "
                  f"{MIN_REQUIRED_CHECKS})")
            return 1
        print(f"host test check count: {m.group(1)} (required floor {MIN_REQUIRED_CHECKS})")

    print("PASS: qa01_oracle_host_selftest (valid controls carry the mandatory inventory, "
          "every malformed class rejected with its explicit diagnostic, mock boundary "
          "exactly-once on valid / zero callbacks on invalid)")
    return 0


if __name__ == "__main__":
    sys.exit(main())