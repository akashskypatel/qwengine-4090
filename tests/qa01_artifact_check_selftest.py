#!/usr/bin/env python3
"""QA01 (R01-06): positive/negative host tests for
tests/qa01_artifact_check.py.

Black-box by construction: every case builds a temporary artifact tree and
required-artifact list, runs the checker as a subprocess, and asserts the
exit status plus an explicit diagnostic. The checker's internals are never
imported. No model file is opened.

Review disposition R01-06: these negative cases demonstrate artifact-
verification failure behavior DIRECTLY (missing file, unhashable path, hash
mismatch, empty required list). An unrelated tool failure — e.g. a compiler
version error — is never used as evidence for artifact-hashing behavior, and
no case here invokes any compiler.

Coverage:
  positive: all artifacts present and matching (hashes-file and JSON-manifest
            input formats); binary marker '*' tolerated.
  negative: missing artifact; hash mismatch; unhashable artifact (a directory
            where a file is required); empty required-artifact list; malformed
            hashes line; missing --root.

Stdlib only. Run:

    python tests/qa01_artifact_check_selftest.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "qa01_artifact_check.py"

CASES_RUN = 0
CASES_FAILED = 0


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def run_checker(*args):
    proc = subprocess.run([sys.executable, str(CHECKER), *args],
                          capture_output=True, text=True, timeout=60)
    return proc.returncode, proc.stdout + proc.stderr


def case(name, args, expect_rc, expect_substr=None):
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    rc, out = run_checker(*args)
    ok = rc == expect_rc
    if ok and expect_substr is not None:
        ok = expect_substr in out
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected_rc={expect_rc} "
              f"expect_substr={expect_substr!r}\n--- output ---\n{out}\n--------------")
    else:
        print(f"ok   case {name!r}")


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        root = td / "root"
        (root / "bin").mkdir(parents=True)

        a_content = b"artifact A content\n"
        b_content = b"artifact B content\n"
        (root / "bin" / "appA").write_bytes(a_content)
        (root / "bin" / "appB").write_bytes(b_content)
        hash_a = sha256_bytes(a_content)
        hash_b = sha256_bytes(b_content)

        hashes_file = td / "hashes.txt"
        hashes_file.write_text(f"{hash_a}  bin/appA\n{hash_b}  bin/appB\n", encoding="utf-8")

        # ---- positive --------------------------------------------------------
        case("hashes file: all artifacts verified",
             ["--root", str(root), "--hashes", str(hashes_file)],
             expect_rc=0, expect_substr="PASS")

        manifest = td / "manifest.json"
        manifest.write_text(json.dumps({"artifacts": [
            {"path": "bin/appA", "sha256": hash_a},
            {"path": "bin/appB", "sha256": hash_b},
        ]}), encoding="utf-8")
        case("JSON manifest: all artifacts verified",
             ["--root", str(root), "--manifest", str(manifest)],
             expect_rc=0, expect_substr="PASS")

        star_file = td / "hashes-star.txt"
        star_file.write_text(f"{hash_a} *bin/appA\n", encoding="utf-8")
        case("binary marker '*' tolerated",
             ["--root", str(root), "--hashes", str(star_file)],
             expect_rc=0, expect_substr="PASS")

        # ---- negative: missing artifact --------------------------------------
        missing_file = td / "hashes-missing.txt"
        missing_file.write_text(f"{hash_a}  bin/appA\n{hash_b}  bin/appDELETED\n",
                                encoding="utf-8")
        case("missing artifact fails with explicit diagnostic (R01-06)",
             ["--root", str(root), "--hashes", str(missing_file)],
             expect_rc=1, expect_substr="missing required artifact: bin/appDELETED")

        # ---- negative: hash mismatch -----------------------------------------
        mismatch_file = td / "hashes-mismatch.txt"
        mismatch_file.write_text(f"{hash_a}  bin/appA\n{'0' * 64}  bin/appB\n",
                                 encoding="utf-8")
        case("hash mismatch fails with expected/observed (R01-06)",
             ["--root", str(root), "--hashes", str(mismatch_file)],
             expect_rc=1, expect_substr="hash mismatch for required artifact: bin/appB")

        # ---- negative: unhashable artifact (directory where file required) ---
        dir_artifact_file = td / "hashes-dir.txt"
        dir_artifact_file.write_text(f"{'0' * 64}  bin/appdir\n", encoding="utf-8")
        (root / "bin" / "appdir").mkdir()
        case("unhashable artifact (directory) fails (R01-06)",
             ["--root", str(root), "--hashes", str(dir_artifact_file)],
             expect_rc=1, expect_substr="unhashable required artifact (not a regular file)")

        # ---- negative: empty required-artifact list --------------------------
        empty_file = td / "hashes-empty.txt"
        empty_file.write_text("# nothing required\n", encoding="utf-8")
        case("empty required-artifact list fails closed (R01-06)",
             ["--root", str(root), "--hashes", str(empty_file)],
             expect_rc=1, expect_substr="EMPTY")

        # ---- negative: malformed input ----------------------------------------
        malformed = td / "hashes-malformed.txt"
        malformed.write_text("not-a-hash  bin/appA\n", encoding="utf-8")
        case("malformed hashes line fails explicitly",
             ["--root", str(root), "--hashes", str(malformed)],
             expect_rc=2, expect_substr="not a '<sha256>  <path>' line")

        case("missing --root fails explicitly",
             ["--root", str(td / "no-such-dir"), "--hashes", str(hashes_file)],
             expect_rc=2, expect_substr="not a directory")

        # ---- mutation after capture is detected ------------------------------
        (root / "bin" / "appA").write_bytes(b"tampered after capture\n")
        case("post-capture tampering detected on re-verification",
             ["--root", str(root), "--hashes", str(hashes_file)],
             expect_rc=1, expect_substr="hash mismatch for required artifact: bin/appA")

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_artifact_check_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_artifact_check_selftest (positive and negative cases all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
