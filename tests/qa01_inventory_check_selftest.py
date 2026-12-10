#!/usr/bin/env python3
"""QA01: positive/negative host tests for tests/qa01_inventory_check.py.

Black-box by construction: every case writes a synthetic inventory and a
synthetic captured registry (ctest --show-only=json-v1 shape) to a temp dir,
runs the checker as a subprocess, and asserts the exit status plus an explicit
diagnostic. The checker's internals are never imported.

Coverage (QA01-R01C-A / C-01 extends the original R01-04 set):
  positive: a consistent synthetic inventory/registry pair (with command,
            subcase and reserved-skip bindings); the repository's real
            inventory file must at least parse and be internally valid.
  negative: required test missing from the registry; unclassified registry
            test; missing expected label; wrong phase label; inventory entry
            without a phase label; inventory with two phase labels; malformed
            inventory JSON; malformed registry JSON; empty inventory; empty
            registry; DUPLICATE registry names (C-01); registry label surplus
            in BOTH directions — dual and prefix labels (C-01); phase/label
            inconsistency inside the inventory; wrong command binding; wrong
            --subcase; --subcase on a default entry; command not binding to
            the executable; DISABLED / SKIP_REGULAR_EXPRESSION / ENVIRONMENT /
            DEPENDS properties (C-01/C-02); SKIP_RETURN_CODE declared-but-
            missing and present-but-undeclared; selected_subcases naming a
            FINAL_LIVE subcase or an undeclared subcase; FINAL_LIVE subcase
            entry without the reserved skip code.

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
    return json.dumps({"version": 2, "tests": list(entries)})


def entry(name, labels, phase=None, **extra):
    """One synthetic inventory entry; 'phase' defaults to the entry's single
    phase label (the real inventory always carries both)."""
    e = {"name": name, "labels": list(labels)}
    e["phase"] = phase if phase is not None else next(
        (l for l in labels if l in ("PRE_LIVE", "FINAL_LIVE")), None)
    e.update(extra)
    return e


def reg_test(name, labels, command=None, extra_props=None):
    """One synthetic ctest --show-only=json-v1 test entry."""
    props = [{"name": "LABELS", "value": list(labels)}]
    for k, v in (extra_props or {}).items():
        props.append({"name": k, "value": v})
    t = {"name": name, "properties": props}
    if command is not None:
        t["command"] = command
    return t


def reg(*tests):
    return {"tests": list(tests)}


def main():
    global CASES_RUN, CASES_FAILED
    # --- positive: consistent pair (with command/subcase/skip bindings) -----
    case("consistent pair",
         inv(entry("suite_a", ["PRE_LIVE"], executable="test_suite_a",
                   subcases=[{"name": "case_1", "phase": "PRE_LIVE"}],
                   selected_subcases=["case_1"]),
             entry("suite_a.live", ["FINAL_LIVE"], executable="test_suite_a",
                   subcase="live_case", skip_return_code=3, subcases=[])),
         reg(reg_test("suite_a", ["PRE_LIVE"], command=["/build/tests/test_suite_a"]),
             reg_test("suite_a.live", ["FINAL_LIVE"],
                      command=["/build/tests/test_suite_a", "--subcase", "live_case"],
                      extra_props={"SKIP_RETURN_CODE": 3})),
         expect_pass=True, expect_substr="PASS")

    # --- negative: required test missing from registry ----------------------
    case("required test missing",
         inv(entry("suite_a", ["PRE_LIVE"]), entry("suite_b", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="'suite_b' is MISSING")

    # --- negative: unclassified registry test -------------------------------
    case("unclassified registry test",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE"]), reg_test("mystery", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="'mystery' is UNCLASSIFIED")

    # --- negative: missing expected label -----------------------------------
    case("missing expected label",
         inv(entry("suite_a", ["PRE_LIVE", "EXTRA"])),
         reg(reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="missing inventory")

    # --- negative: wrong phase label ----------------------------------------
    case("wrong phase label",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["FINAL_LIVE"])),
         expect_pass=False, expect_substr="label mismatch")

    # --- negative: inventory entry without a phase label --------------------
    case("inventory entry without phase label",
         inv({"name": "suite_a", "labels": ["SMOKE"], "phase": "SMOKE"}),
         reg(reg_test("suite_a", ["SMOKE"])),
         expect_pass=False, expect_substr="exactly one phase label")

    # --- negative: inventory entry with two phase labels --------------------
    case("inventory entry with two phase labels",
         inv({"name": "suite_a", "labels": ["PRE_LIVE", "FINAL_LIVE"], "phase": "PRE_LIVE"}),
         reg(reg_test("suite_a", ["PRE_LIVE", "FINAL_LIVE"])),
         expect_pass=False, expect_substr="exactly one phase label")

    # --- negative: malformed inventory JSON ---------------------------------
    case("malformed inventory JSON", "{not json", reg(reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="cannot parse inventory")

    # --- negative: empty inventory ------------------------------------------
    case("empty inventory", inv(), reg(reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="non-empty 'tests' list")

    # --- negative: malformed registry JSON ----------------------------------
    case("malformed registry JSON",
         inv(entry("suite_a", ["PRE_LIVE"])), "{not json",
         expect_pass=False, expect_substr="cannot parse registry JSON")

    # --- negative: empty registry (C-01: zero tests is never a pass) --------
    case("empty registry",
         inv(entry("suite_a", ["PRE_LIVE"])), {"tests": []},
         expect_pass=False, expect_substr="'suite_a' is MISSING")

    # --- negative: duplicate registry names (C-01) ---------------------------
    case("duplicate registry names",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE"]), reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="DUPLICATE test name")

    # --- negative: dual label on the registry side (C-01) --------------------
    case("registry dual label",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE", "FINAL_LIVE"])),
         expect_pass=False, expect_substr="UNDECLARED label")

    # --- negative: prefix label on the registry side (C-01) ------------------
    case("registry prefix label",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE_EXTENDED"])),
         expect_pass=False, expect_substr="label mismatch")

    # --- negative: phase/label inconsistency inside the inventory (C-01) ----
    case("inventory phase/label mismatch",
         inv(entry("suite_a", ["FINAL_LIVE"], phase="PRE_LIVE")),
         reg(reg_test("suite_a", ["FINAL_LIVE"])),
         expect_pass=False, expect_substr="does not match its phase label")

    # --- negative: wrong subcase command (C-01) ------------------------------
    case("wrong subcase command",
         inv(entry("suite_a.live", ["FINAL_LIVE"], executable="test_suite_a",
                   subcase="live_case", skip_return_code=3, subcases=[])),
         reg(reg_test("suite_a.live", ["FINAL_LIVE"],
                      command=["/build/tests/test_suite_a", "--subcase", "other_case"],
                      extra_props={"SKIP_RETURN_CODE": 3})),
         expect_pass=False, expect_substr="inventory declares --subcase 'live_case'")

    # --- negative: declared subcase missing from the command (C-01) ----------
    case("missing subcase in command",
         inv(entry("suite_a.live", ["FINAL_LIVE"], executable="test_suite_a",
                   subcase="live_case", skip_return_code=3, subcases=[])),
         reg(reg_test("suite_a.live", ["FINAL_LIVE"],
                      command=["/build/tests/test_suite_a"],
                      extra_props={"SKIP_RETURN_CODE": 3})),
         expect_pass=False, expect_substr="exactly one --subcase")

    # --- negative: --subcase on a default entry (C-01) -----------------------
    case("subcase on default entry",
         inv(entry("suite_a", ["PRE_LIVE"], executable="test_suite_a",
                   subcases=[{"name": "case_1", "phase": "PRE_LIVE"}],
                   selected_subcases=["case_1"])),
         reg(reg_test("suite_a", ["PRE_LIVE"],
                      command=["/build/tests/test_suite_a", "--subcase", "case_1"])),
         expect_pass=False, expect_substr="default-dispatch entry must not carry --subcase")

    # --- negative: command not binding to the executable (C-01) --------------
    case("command does not bind to executable",
         inv(entry("suite_a", ["PRE_LIVE"], executable="test_suite_a",
                   subcases=[{"name": "case_1", "phase": "PRE_LIVE"}],
                   selected_subcases=["case_1"])),
         reg(reg_test("suite_a", ["PRE_LIVE"], command=["/build/tests/test_other_suite"])),
         expect_pass=False, expect_substr="does not bind to the inventory executable")

    # --- negative: DISABLED property (C-01) ----------------------------------
    case("disabled test",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE"], extra_props={"DISABLED": True})),
         expect_pass=False, expect_substr="forbidden property DISABLED")

    # --- negative: SKIP_REGULAR_EXPRESSION (C-01/C-02) -----------------------
    case("output-regex skip",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE"],
                      extra_props={"SKIP_REGULAR_EXPRESSION": ["QA01-DEFERRED-LIVE"]})),
         expect_pass=False, expect_substr="forbidden property SKIP_REGULAR_EXPRESSION")

    # --- negative: SKIP_RETURN_CODE declared but missing (C-01/C-02) ---------
    case("skip code declared but missing",
         inv(entry("suite_a.live", ["FINAL_LIVE"], executable="test_suite_a",
                   subcase="live_case", skip_return_code=3, subcases=[])),
         reg(reg_test("suite_a.live", ["FINAL_LIVE"],
                      command=["/build/tests/test_suite_a", "--subcase", "live_case"])),
         expect_pass=False, expect_substr="carries no SKIP_RETURN_CODE")

    # --- negative: SKIP_RETURN_CODE present but undeclared (C-01) ------------
    case("skip code present but undeclared",
         inv(entry("suite_a", ["PRE_LIVE"], executable="test_suite_a",
                   subcases=[{"name": "case_1", "phase": "PRE_LIVE"}],
                   selected_subcases=["case_1"])),
         reg(reg_test("suite_a", ["PRE_LIVE"], command=["/build/tests/test_suite_a"],
                      extra_props={"SKIP_RETURN_CODE": 3})),
         expect_pass=False, expect_substr="must never skip")

    # --- negative: ENVIRONMENT / DEPENDS properties (C-01) -------------------
    case("baked-in environment or dependency",
         inv(entry("suite_a", ["PRE_LIVE"])),
         reg(reg_test("suite_a", ["PRE_LIVE"],
                      extra_props={"ENVIRONMENT": ["X=1"], "DEPENDS": ["other"]})),
         expect_pass=False, expect_substr="forbidden property ENVIRONMENT")

    # --- negative: selected FINAL_LIVE subcase (structural isolation) --------
    case("selected FINAL_LIVE subcase",
         inv(entry("suite_a", ["PRE_LIVE"],
                   subcases=[{"name": "case_1", "phase": "PRE_LIVE"},
                             {"name": "case_live", "phase": "FINAL_LIVE"}],
                   selected_subcases=["case_1", "case_live"])),
         reg(reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="may never select a FINAL_LIVE subcase")

    # --- negative: selected subcase not declared -----------------------------
    case("selected subcase not declared",
         inv(entry("suite_a", ["PRE_LIVE"],
                   subcases=[{"name": "case_1", "phase": "PRE_LIVE"}],
                   selected_subcases=["ghost_case"])),
         reg(reg_test("suite_a", ["PRE_LIVE"])),
         expect_pass=False, expect_substr="is not a declared subcase")

    # --- negative: FINAL_LIVE subcase entry without the reserved skip code ---
    case("FINAL_LIVE entry without skip code",
         inv(entry("suite_a.live", ["FINAL_LIVE"], executable="test_suite_a",
                   subcase="live_case", subcases=[])),
         reg(reg_test("suite_a.live", ["FINAL_LIVE"],
                      command=["/build/tests/test_suite_a", "--subcase", "live_case"])),
         expect_pass=False, expect_substr="must declare 'skip_return_code'")

    # --- positive: the repository inventory must be internally valid --------
    CASES_RUN += 1
    text = REPO_INVENTORY.read_text(encoding="utf-8")
    rc, out = run_checker(text, {"tests": []})
    # With an empty synthetic registry, every real required test is reported
    # missing; the inventory itself must parse and be internally valid (no
    # schema/internal errors).
    ok = (rc == 1 and "MISSING" in out and "cannot parse inventory" not in out
          and "FAIL: inventory entry" not in out)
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
