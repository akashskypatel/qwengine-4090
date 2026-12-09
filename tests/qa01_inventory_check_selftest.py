#!/usr/bin/env python3
"""QA01: positive/negative host tests for tests/qa01_inventory_check.py.

Black-box by construction: every case writes a synthetic inventory and a
synthetic captured registry (ctest --show-only=json-v1 shape) to a temp dir,
runs the checker as a subprocess, and asserts the exit status plus an explicit
diagnostic. The checker's internals are never imported.

Coverage:
  positive: a consistent synthetic inventory/registry pair; the repository's
            real inventory file must at least parse and be internally valid.
  negative: required test missing from the registry; unclassified registry
            test; missing expected label; wrong phase label; inventory entry
            without a phase label; inventory with two phase labels; malformed
            inventory JSON; malformed registry JSON; empty inventory.

Stdlib only, no model file opened. Run:

    python tests/qa01_inventory_check_selftest.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "qa01_inventory_check.py"
REPO_INVENTORY = Path(__file__).resolve().parent / "qa01_test_inventory.json"

CASES_RUN = 0
CASES_FAILED = 0


def run_checker(inventory_text, registry):
    # registry: a dict (serialized as JSON) or a raw string (written verbatim,
    # used for malformed-JSON cases).
    with tempfile.TemporaryDirectory() as td:
        inv = Path(td) / "inventory.json"
        inv.write_text(inventory_text, encoding="utf-8")
        reg = Path(td) / "registry.json"
        reg.write_text(registry if isinstance(registry, str) else json.dumps(registry),
                       encoding="utf-8")
        proc = subprocess.run(
            [sys.executable, str(CHECKER), "--inventory", str(inv), "--registry-json", str(reg)],
            capture_output=True, text=True, timeout=60)
        return proc.returncode, proc.stdout + proc.stderr


def case(name, inventory, registry, expect_pass, expect_substr=None):
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    rc, out = run_checker(inventory, registry)
    ok = (rc == 0) == expect_pass
    if ok and expect_substr is not None:
        ok = expect_substr in out
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected_pass={expect_pass} "
              f"expect_substr={expect_substr!r}\n--- output ---\n{out}\n--------------")
    else:
        print(f"ok   case {name!r}")


def inv(*entries):
    return json.dumps({"version": 1, "tests": list(entries)})


def reg(*tests):
    # Real ctest --show-only=json-v1 shape: labels ride in the properties
    # list as {"name": "LABELS", "value": [...]}.
    return {"tests": [{"name": n,
                       "properties": [{"name": "LABELS", "value": list(labels)}]}
                      for n, labels in tests]}


def main():
    global CASES_RUN, CASES_FAILED
    # --- positive: consistent pair -----------------------------------------
    case("consistent pair",
         inv({"name": "suite_a", "labels": ["PRE_LIVE"]},
             {"name": "suite_a.live", "labels": ["FINAL_LIVE"]}),
         reg(("suite_a", ["PRE_LIVE"]), ("suite_a.live", ["FINAL_LIVE"])),
         expect_pass=True, expect_substr="PASS")

    # --- negative: required test missing from registry ----------------------
    case("required test missing",
         inv({"name": "suite_a", "labels": ["PRE_LIVE"]},
             {"name": "suite_b", "labels": ["PRE_LIVE"]}),
         reg(("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="'suite_b' is MISSING")

    # --- negative: unclassified registry test -------------------------------
    case("unclassified registry test",
         inv({"name": "suite_a", "labels": ["PRE_LIVE"]}),
         reg(("suite_a", ["PRE_LIVE"]), ("mystery", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="'mystery' is UNCLASSIFIED")

    # --- negative: missing expected label -----------------------------------
    case("missing expected label",
         inv({"name": "suite_a", "labels": ["PRE_LIVE", "EXTRA"]}),
         reg(("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="missing inventory")

    # --- negative: wrong phase label ----------------------------------------
    case("wrong phase label",
         inv({"name": "suite_a", "labels": ["PRE_LIVE"]}),
         reg(("suite_a", ["FINAL_LIVE"])),
         expect_pass=False, expect_substr="missing inventory")

    # --- negative: inventory entry without a phase label --------------------
    case("inventory entry without phase label",
         inv({"name": "suite_a", "labels": ["SMOKE"]}),
         reg(("suite_a", ["SMOKE"])),
         expect_pass=False, expect_substr="exactly one phase label")

    # --- negative: inventory entry with two phase labels --------------------
    case("inventory entry with two phase labels",
         inv({"name": "suite_a", "labels": ["PRE_LIVE", "FINAL_LIVE"]}),
         reg(("suite_a", ["PRE_LIVE", "FINAL_LIVE"])),
         expect_pass=False, expect_substr="exactly one phase label")

    # --- negative: malformed inventory JSON ---------------------------------
    case("malformed inventory JSON", "{not json", reg(("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="cannot parse inventory")

    # --- negative: empty inventory ------------------------------------------
    case("empty inventory", inv(), reg(("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="non-empty 'tests' list")

    # --- negative: malformed registry JSON ----------------------------------
    case("malformed registry JSON",
         inv({"name": "suite_a", "labels": ["PRE_LIVE"]}), "{not json",
         expect_pass=False, expect_substr="cannot parse registry JSON")

    # --- positive: the repository inventory must be internally valid --------
    CASES_RUN += 1
    text = REPO_INVENTORY.read_text(encoding="utf-8")
    rc, out = run_checker(text, {"tests": []})
    # With an empty synthetic registry, every real required test is reported
    # missing; the inventory itself must parse (no parse/internal errors).
    ok = rc == 1 and "MISSING" in out and "cannot parse inventory" not in out
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case 'repo inventory parses': rc={rc}\n--- output ---\n{out}\n----------")
    else:
        print("ok   case 'repo inventory parses'")

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_inventory_check_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_inventory_check_selftest (positive and negative cases all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
