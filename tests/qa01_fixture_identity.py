#!/usr/bin/env python3
"""QA01-R01C-B1 (C-08 / C-10b): fixture identity verification.

Verifies that a PRE_LIVE synthetic fixture is EXACTLY the independently
approved byte sequence for its declared role, against the committed identity
pins (tests/qa01_b1_identity_pins.json — the anchor lives in the version-
controlled pin file, bound to the approved commit via the source verification
chain; a candidate-tree fixture + sidecar pair can NEVER self-authenticate):

  * the fixture's role (oracle | legacy_golden) maps to its approved pin;
  * the fixture is a BOUNDED regular-file read (O_NONBLOCK open — a FIFO
    never blocks; S_ISREG required — a directory/device is rejected before any
    payload read; size cap checked BEFORE the read; consumed bytes bound to
    the stat'ed size on ONE file descriptor; post-read re-stat rejects
    growth/replacement — the same discipline as tests/qa01_bounded_file.h);
  * the fixture's sha256 == the pin's sha256 (and its size == the pin's
    recorded byte count);
  * --generator FILE (optional): the sanctioned generator script's sha256 must
    match the pin's generator identity;
  * --sidecar FILE (optional provenance sidecar): if given, it must exist and
    its recorded sha256 must match the ACTUAL fixture bytes. A jointly altered
    self-consistent sidecar (fixture + sidecar mutated together) still fails:
    the pin holds the approved hash, not the candidate pair.

Role separation (C-08): the dummy legacy golden can NEVER satisfy the real
role — the real golden (QWENGINE_VISION_GOLDEN) stays structurally separate and
unverified until the QA04 freeze contract (the pin file's real_golden_contract
section records this).

Stdlib only; no model file is ever opened (synthetic fixtures + pins only).

Run:
    python tests/qa01_fixture_identity.py --role oracle --fixture FILE \
        [--pins FILE] [--generator FILE] [--sidecar FILE]
    python tests/qa01_fixture_identity.py --selftest

Exit status: 0 = identity verified, 1 = mismatch/rejection (explicit
diagnostic), 2 = cannot run (missing/unreadable pins or malformed arguments).
"""

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DEFAULT_PINS = Path(__file__).resolve().parent / "qa01_b1_identity_pins.json"

# The same documented cap as the C++ parsers (tests/qa01_bounded_file.h
# consumers): 64 MiB, checked BEFORE any read (bounded memory).
MAX_FIXTURE_BYTES = 64 * 1024 * 1024

# The exact six-case oracle inventory + the legacy golden are the ONLY two
# approved PRE_LIVE synthetic fixture roles (C-08).
ROLE_FIXTURE = {
    "oracle": "qa01_mrope_oracle_v1.bin",
    "legacy_golden": "qa01_legacy_golden.bin",
}


class FixtureBoundaryError(Exception):
    """Bounded regular-file boundary violation (explicit diagnostic)."""


def read_bounded_regular_file(path, max_bytes=MAX_FIXTURE_BYTES):
    """Bounded regular-file read — mirrors tests/qa01_bounded_file.h:
    O_NONBLOCK open (a FIFO never blocks), S_ISREG required, size cap BEFORE
    the read, exact-size read loop on ONE fd, post-read re-stat (growth/
    replacement rejected). Returns the bytes; raises FixtureBoundaryError."""
    if not os.path.isabs(path):
        raise FixtureBoundaryError(f"fixture path {path!r} is not absolute")
    flags = os.O_RDONLY
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise FixtureBoundaryError(
            f"cannot open fixture {path!r} (missing, unreadable or a would-block device — "
            f"a FIFO never blocks this probe): {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise FixtureBoundaryError(
                f"fixture {path!r} is not a regular file (directory/FIFO/device rejected "
                f"before any payload read)")
        if st.st_size > max_bytes:
            raise FixtureBoundaryError(
                f"fixture {path!r} is oversized ({st.st_size} bytes exceeds the {max_bytes} "
                f"byte documented cap — checked BEFORE any read; bounded memory)")
        chunks = []
        got = 0
        while got < st.st_size:
            b = os.read(fd, st.st_size - got)
            if not b:
                break  # EOF: short read => truncated
            chunks.append(b)
            got += len(b)
        if got != st.st_size:
            raise FixtureBoundaryError(
                f"fixture {path!r} truncated: read {got} of {st.st_size} stat'ed bytes "
                f"(the consumed bytes must equal the bound size exactly)")
        st2 = os.fstat(fd)
        if not stat.S_ISREG(st2.st_mode) or st2.st_size != st.st_size:
            raise FixtureBoundaryError(
                f"fixture {path!r} changed during read (growth/replacement detected; the "
                f"consumed bytes are no longer bound to a verified immutable copy)")
        return b"".join(chunks)
    finally:
        os.close(fd)


def load_pins(path):
    """Load the identity pins. Returns (pins, None) or (None, error)."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"cannot read the identity pins {path}: {exc} (the fixture identity " \
                     f"is REQUIRED — a missing pin file is an explicit failure, never a " \
                     f"silent pass)"
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"cannot parse the identity pins {path}: {exc}"
    if not isinstance(data, dict) or not isinstance(data.get("fixtures"), dict):
        return None, f"identity pins {path} lack a 'fixtures' object"
    return data, None


def verify_fixture_identity(role, fixture_path, pins, generator_path=None,
                            sidecar_path=None):
    """Verify the fixture identity against the pins. Returns a list of
    explicit diagnostics (empty = verified)."""
    problems = []
    if role not in ROLE_FIXTURE:
        return [f"unknown fixture role {role!r} (approved roles: "
                f"{', '.join(sorted(ROLE_FIXTURE))})"]
    fixture_name = ROLE_FIXTURE[role]
    pin = pins["fixtures"].get(fixture_name)
    if not isinstance(pin, dict) or not isinstance(pin.get("sha256"), str):
        return [f"identity pins lack a valid '{fixture_name}' fixture pin for role "
                f"{role!r}"]
    # 1. bounded regular-file read (the file boundary itself).
    try:
        data = read_bounded_regular_file(fixture_path)
    except FixtureBoundaryError as exc:
        return [str(exc)]
    actual = hashlib.sha256(data).hexdigest()
    # 2. byte identity against the approved pin.
    if actual != pin["sha256"]:
        problems.append(
            f"fixture {fixture_path!r} sha256 is {actual}, the approved pin records "
            f"{pin['sha256']} (role {role!r} — a mutated, wrong-digest or role-swapped "
            f"fixture fails closed; the pin lives in the committed pin file, so a "
            f"candidate-tree pair cannot self-authenticate)")
    if isinstance(pin.get("bytes"), int) and pin["bytes"] != len(data):
        problems.append(
            f"fixture {fixture_path!r} is {len(data)} bytes, the approved pin records "
            f"{pin['bytes']} bytes (role {role!r})")
    # 3. generator identity (optional but fail-closed when declared).
    if generator_path is not None:
        gen_pin = pins.get("generator")
        if not isinstance(gen_pin, dict) or not isinstance(gen_pin.get("sha256"), str):
            problems.append("identity pins lack a valid 'generator' identity pin")
        else:
            try:
                gdata = read_bounded_regular_file(generator_path, MAX_FIXTURE_BYTES)
            except FixtureBoundaryError as exc:
                problems.append(f"generator {generator_path!r}: {exc}")
            else:
                gactual = hashlib.sha256(gdata).hexdigest()
                if gactual != gen_pin["sha256"]:
                    problems.append(
                        f"generator {generator_path!r} sha256 is {gactual}, the approved pin "
                        f"records {gen_pin['sha256']} (only the sanctioned generator may "
                        f"supply qualification fixtures)")
    # 4. provenance sidecar consistency (optional). The sidecar must exist and
    #    record the ACTUAL fixture hash — a jointly altered self-consistent
    #    sidecar still fails step 2 (the pin is the independent anchor).
    if sidecar_path is not None:
        try:
            side = json.loads(Path(sidecar_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"cannot read the provenance sidecar {sidecar_path!r}: {exc}")
        else:
            rec = side.get("sha256") if isinstance(side, dict) else None
            if not isinstance(rec, str):
                problems.append(
                    f"provenance sidecar {sidecar_path!r} records no sha256 (a sidecar "
                    f"without a recorded hash cannot attest the fixture)")
            elif rec != actual:
                problems.append(
                    f"provenance sidecar {sidecar_path!r} records sha256 {rec}, the actual "
                    f"fixture hashes to {actual} (sidecar/fixture inconsistency)")
    return problems


def run_verify(args):
    pins, err = load_pins(args.pins or DEFAULT_PINS)
    if err is not None:
        print(f"FAIL: {err}")
        return 2
    # The bounded regular-file read inside verify_fixture_identity handles
    # missing / unreadable / directory / FIFO / oversized uniformly (one code
    # path, fail-closed — a missing mandatory fixture is never a silent pass).
    problems = verify_fixture_identity(args.role, args.fixture, pins,
                                       generator_path=args.generator,
                                       sidecar_path=args.sidecar)
    if problems:
        for p in problems:
            print(f"FAIL: {p}")
        print(f"FAIL: fixture identity NOT verified ({len(problems)} problem(s)) — the "
              f"fixture is rejected, never silently accepted (QA01-R01C-B1 / C-08)")
        return 1
    pin = pins["fixtures"][ROLE_FIXTURE[args.role]]
    print(f"PASS: fixture identity verified — role {args.role!r} "
          f"({ROLE_FIXTURE[args.role]}), {os.path.getsize(args.fixture)} bytes, sha256 == "
          f"the approved pin {pin['sha256']}"
          + (f", generator identity verified ({args.generator})" if args.generator else "")
          + (f", sidecar consistent ({args.sidecar})" if args.sidecar else ""))
    return 0


# ---------------------------------------------------------------------------
# Selftest (synthetic temp files + synthetic pins ONLY — no real fixture, no
# model file; every case is a subprocess run asserting the exact exit status)
# ---------------------------------------------------------------------------

SELFTEST_FAILED = 0
SELFTEST_RUN = 0


def _write(path, data):
    if isinstance(data, str):
        data = data.encode("utf-8")
    Path(path).write_bytes(data)


def _pins_for(fixture_name, sha256, nbytes, generator_sha="g" * 64):
    return {"version": 1,
            "fixtures": {fixture_name: {"sha256": sha256, "bytes": nbytes,
                                        "role": "synthetic selftest"}},
            "generator": {"path": "qa01_mrope_reference.py", "sha256": generator_sha}}


def selftest_case(name, runner, expect_rc):
    global SELFTEST_FAILED, SELFTEST_RUN
    SELFTEST_RUN += 1
    rc, out = runner()
    ok = rc == expect_rc
    if not ok or "Traceback" in out:
        SELFTEST_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected={expect_rc}\n--- output ---\n{out}"
              f"--------------")
    else:
        print(f"ok   case {name!r}")


def run_selftest():
    global SELFTEST_FAILED, SELFTEST_RUN
    tool = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        good = b"QA01-B1-SYNTHETIC-FIXTURE-BYTES" * 64  # 2048 bytes, synthetic
        good_hash = hashlib.sha256(good).hexdigest()
        other = b"DIFFERENT-BYTES-MUST-NEVER-MATCH" * 64
        other_hash = hashlib.sha256(other).hexdigest()

        fixture = td / "qa01_mrope_oracle_v1.bin"
        legacy = td / "qa01_legacy_golden.bin"
        pins = td / "pins.json"
        sidecar = td / "sidecar.json"
        generator = td / "generator.py"

        _write(fixture, good)
        _write(legacy, other)
        _write(pins, json.dumps(_pins_for(ROLE_FIXTURE["oracle"], good_hash, len(good))))
        _write(generator, b"# synthetic generator stand-in\n")
        gen_hash = hashlib.sha256(Path(generator).read_bytes()).hexdigest()
        pins_doc = json.loads(Path(pins).read_text())
        pins_doc["generator"]["sha256"] = gen_hash
        _write(pins, json.dumps(pins_doc))

        def run(*extra):
            cmd = [sys.executable, tool, "--pins", str(pins), *extra]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            return proc.returncode, proc.stdout + proc.stderr

        # (1) the valid exact fixture passes.
        selftest_case("valid exact fixture passes",
                      lambda: run("--role", "oracle", "--fixture", str(fixture)), 0)
        # (2) generator identity verified when declared.
        selftest_case("generator identity verified",
                      lambda: run("--role", "oracle", "--fixture", str(fixture),
                                  "--generator", str(generator)), 0)
        # (3) wrong generator identity rejected.
        bad_gen = td / "bad_generator.py"
        _write(bad_gen, b"# altered generator\n")
        selftest_case("mutated generator rejected",
                      lambda: run("--role", "oracle", "--fixture", str(fixture),
                                  "--generator", str(bad_gen)), 1)
        # (4) wrong digest rejected.
        wrong = td / "wrong.bin"
        _write(wrong, other)
        selftest_case("wrong-digest fixture rejected",
                      lambda: run("--role", "oracle", "--fixture", str(wrong)), 1)
        # (5) role swap rejected: the legacy bytes under the oracle role fail
        #     the oracle pin (a dummy can never satisfy another role's identity).
        selftest_case("role-swapped fixture rejected",
                      lambda: run("--role", "oracle", "--fixture", str(legacy)), 1)
        # (6) legacy role verifies against ITS OWN pin (role separation is
        #     per-role identity, not one shared hash).
        pins2 = td / "pins2.json"
        _write(pins2, json.dumps(_pins_for(ROLE_FIXTURE["legacy_golden"], other_hash,
                                           len(other))))
        cmd = [sys.executable, tool, "--pins", str(pins2), "--role", "legacy_golden",
               "--fixture", str(legacy)]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        selftest_case("legacy role verifies against its own pin",
                      lambda: (proc.returncode, proc.stdout + proc.stderr), 0)
        # (7) the legacy bytes under the oracle pin are STILL rejected (the
        #     two pins are independent).
        selftest_case("legacy bytes rejected under the oracle pin",
                      lambda: run("--role", "oracle", "--fixture", str(legacy)), 1)
        # (8) jointly altered self-consistent sidecar: fixture + sidecar mutated
        #     together still fails the PIN.
        _write(sidecar, json.dumps({"sha256": good_hash, "generator": "qa01_mrope_reference.py"}))
        selftest_case("consistent sidecar accepted",
                      lambda: run("--role", "oracle", "--fixture", str(fixture),
                                  "--sidecar", str(sidecar)), 0)
        mutated = b"MUTATED-FIXTURE" * 128
        mutated_hash = hashlib.sha256(mutated).hexdigest()
        _write(fixture, mutated)
        _write(sidecar, json.dumps({"sha256": mutated_hash}))  # self-consistent mutation
        rc, out = run("--role", "oracle", "--fixture", str(fixture),
                      "--sidecar", str(sidecar))
        selftest_case("jointly altered self-consistent sidecar rejected by the pin",
                      lambda: (rc, out), 1)
        _write(fixture, good)  # restore for the remaining cases
        # (9) sidecar/fixture inconsistency (sidecar alone altered).
        _write(sidecar, json.dumps({"sha256": other_hash}))
        selftest_case("inconsistent sidecar rejected",
                      lambda: run("--role", "oracle", "--fixture", str(fixture),
                                  "--sidecar", str(sidecar)), 1)
        # (10) missing fixture.
        selftest_case("missing fixture rejected",
                      lambda: run("--role", "oracle", "--fixture", str(td / "nope.bin")), 1)
        # (11) missing pins file (rc 2 — cannot run, explicit).
        selftest_case("missing pins file is an explicit rc=2",
                      lambda: run_role_missing_pins(), 2)
        # (12) unknown role (rc 2).
        selftest_case("unknown role is an explicit rc=2",
                      lambda: run("--role", "real_golden", "--fixture", str(fixture)), 2)

        # (13) directory rejected as non-regular (before any payload read).
        adir = td / "a-directory"
        adir.mkdir()
        selftest_case("directory fixture rejected",
                      lambda: run("--role", "oracle", "--fixture", str(adir)), 1)

        # (14) oversized file rejected BEFORE any read (cap+1 sparse).
        big = td / "big.bin"
        made = False
        if os.name != "nt":
            fd = os.open(str(big), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, MAX_FIXTURE_BYTES + 1)
                made = True
            finally:
                os.close(fd)
        else:
            with open(big, "wb") as f:
                f.seek(MAX_FIXTURE_BYTES)
                f.write(b"\0")
            made = True
        if made:
            selftest_case("oversized fixture rejected before any read",
                          lambda: run("--role", "oracle", "--fixture", str(big)), 1)

        # (15) truncated file rejected (consumed bytes bound to stat'ed size).
        short = td / "short.bin"
        _write(short, good[: len(good) // 2])
        # NOTE: a truncated file still hashes to SOMETHING — it is rejected by
        # the pin comparison; the boundary read itself succeeds (the file is
        # complete, just small). The truncated-READ class (short read vs the
        # stat'ed size) is a race guard, covered by the C++ boundary test.
        selftest_case("truncated-content fixture rejected by the pin",
                      lambda: run("--role", "oracle", "--fixture", str(short)), 1)

        # (16) FIFO rejected by the BOUNDED probe (never blocks) — POSIX only.
        if os.name != "nt" and hasattr(os, "mkfifo"):
            fifo = td / "a-fifo"
            os.mkfifo(str(fifo), 0o600)
            t0 = time.monotonic()
            rc, out = run("--role", "oracle", "--fixture", str(fifo))
            elapsed = time.monotonic() - t0
            selftest_case("FIFO fixture rejected by the bounded probe",
                          lambda: (rc, out), 1)
            SELFTEST_RUN += 1
            if elapsed >= 5.0:
                SELFTEST_FAILED += 1
                print(f"FAIL case 'FIFO rejection was BOUNDED': {elapsed:.1f}s (unbounded?)")
            else:
                print(f"ok   case 'FIFO rejection was BOUNDED' ({elapsed * 1000:.0f} ms)")
        else:
            print("skip case 'FIFO rejected' (POSIX-only; no FIFO on this platform)")

        # (17) unreadable regular file rejected (POSIX chmod; restored after).
        if os.name != "nt":
            unread = td / "unreadable.bin"
            _write(unread, good)
            os.chmod(str(unread), 0o000)
            try:
                selftest_case("unreadable fixture rejected",
                              lambda: run("--role", "oracle", "--fixture", str(unread)), 1)
            finally:
                os.chmod(str(unread), 0o600)
        else:
            print("skip case 'unreadable fixture rejected' (POSIX-only)")

    print(f"{'FAIL' if SELFTEST_FAILED else 'PASS'}: fixture identity selftest — "
          f"{SELFTEST_RUN - SELFTEST_FAILED}/{SELFTEST_RUN} cases behaved as expected")
    return 1 if SELFTEST_FAILED else 0


def run_role_missing_pins():
    tool = str(Path(__file__).resolve())
    with tempfile.TemporaryDirectory() as td:
        cmd = [sys.executable, tool, "--pins", str(Path(td) / "nope.json"),
               "--role", "oracle", "--fixture", str(Path(td) / "x.bin")]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return proc.returncode, proc.stdout + proc.stderr


def main():
    parser = argparse.ArgumentParser(
        description="QA01-R01C-B1 (C-08/C-10b): fixture identity verification against "
                    "the committed identity pins")
    parser.add_argument("--role", choices=sorted(ROLE_FIXTURE), default=None,
                        help="the fixture's declared role")
    parser.add_argument("--fixture", default=None, help="the fixture file to verify")
    parser.add_argument("--pins", default=None,
                        help="identity pins file (default: tests/qa01_b1_identity_pins.json "
                             "next to this script)")
    parser.add_argument("--generator", default=None,
                        help="optional: the sanctioned generator script to verify against "
                             "the pin's generator identity")
    parser.add_argument("--sidecar", default=None,
                        help="optional: the provenance sidecar that must record the "
                             "ACTUAL fixture hash")
    parser.add_argument("--selftest", action="store_true",
                        help="run the synthetic selftest (temp files + synthetic pins only)")
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()
    if not args.role or not args.fixture:
        print("FAIL: --role and --fixture are required (or --selftest)")
        return 2
    return run_verify(args)


if __name__ == "__main__":
    sys.exit(main())
