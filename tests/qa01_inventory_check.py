#!/usr/bin/env python3
"""QA01 (R01-04; QA01-R01C-A / C-01): verify the live CTest registry against
the required-test inventory (tests/qa01_test_inventory.json).

Fails closed on:
  - a required test missing from the registry (silent disappearance is exactly
    what R01-04 forbids — e.g. a Python test that drops out when the
    interpreter is absent);
  - a registry test that is absent from the inventory (every registered test
    must be classified PRE_LIVE or FINAL_LIVE);
  - a DUPLICATE registry test name (C-01: the old dict-based comparison
    silently collapsed duplicates);
  - a label mismatch in EITHER direction — exact set equality is required, so
    dual labels (PRE_LIVE+FINAL_LIVE on one entry), prefix labels and extra
    registry labels are all rejected (C-01);
  - a phase/label inconsistency inside the inventory (C-01);
  - a selected_subcases entry that is not a declared subcase or is FINAL_LIVE
    (a default-dispatch entry may never select a FINAL_LIVE subcase —
    structural phase isolation, C-01);
  - a command/argv mismatch: the registry command must bind to the inventory
    executable, and a suite.subcase entry's command must carry exactly its
    declared --subcase NAME while a default entry's command must carry none
    (C-01: wrong command / wrong subcase);
  - a forbidden property: SKIP_REGULAR_EXPRESSION (the deferral mechanism is
    the RESERVED skip return code, C-02), DISABLED, ENVIRONMENT or DEPENDS
    (C-01: disabled tests and baked-in env/dependency surprises);
  - a SKIP_RETURN_CODE that is declared but absent from the registry, or
    present but undeclared (a PRE_LIVE entry must never skip, C-01/C-02);
  - a malformed or empty inventory / registry (never a silent pass).

The registry is read from `ctest --test-dir <build> --show-only=json-v1`
(enumeration only — nothing is executed), or from a captured JSON file via
--registry-json (offline/evidence mode).

Stdlib only; no model file opened. Run:

    python tests/qa01_inventory_check.py --build-dir <build> \
        [--inventory tests/qa01_test_inventory.json]

Exit status: 0 = registry matches the inventory, 1 = any mismatch (explicit
diagnostic per mismatch), 2 = cannot run the check (missing tool/inputs).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

PHASE_LABELS = {"PRE_LIVE", "FINAL_LIVE"}

# Properties that must NEVER ride on a registered test (C-01): the deferral
# mechanism is the reserved skip return code (C-02), never an output regex;
# disabled tests and baked-in env/dependency surprises are forbidden surprises.
FORBIDDEN_PROPERTIES = ("SKIP_REGULAR_EXPRESSION", "DISABLED", "ENVIRONMENT", "DEPENDS")


def test_labels(t):
    """Labels for one test from ctest --show-only=json-v1 output.

    The json-v1 schema carries test properties as a list of
    {"name": ..., "value": ...} objects; LABELS is one of them (verified
    against CMake 4.4 output). Other serializations may use a top-level
    "labels" list — both shapes are accepted. A missing/empty label set is
    NOT silently tolerated downstream: the comparison fails closed.
    """
    labels = set()
    for prop in t.get("properties") or []:
        if isinstance(prop, dict) and prop.get("name") == "LABELS":
            value = prop.get("value")
            if isinstance(value, list):
                labels.update(str(v) for v in value)
            elif value is not None:
                labels.add(str(value))
    top = t.get("labels")
    if isinstance(top, list):
        labels.update(str(v) for v in top)
    elif isinstance(top, str):
        labels.add(top)
    return labels


def test_properties(t):
    """{property_name: value} for one test from the json-v1 properties list."""
    props = {}
    for prop in t.get("properties") or []:
        if isinstance(prop, dict) and "name" in prop:
            props[str(prop["name"])] = prop.get("value")
    return props


def fail(messages):
    for msg in messages:
        print(f"FAIL: {msg}")
    print(f"FAIL: {len(messages)} inventory/registry problem(s)")
    return 1


def load_inventory(path):
    """Parse + internally validate the inventory. Returns
    {name: {labels, phase, executable, subcase, skip_return_code}} or None."""
    try:
        inv = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot parse inventory {path}: {exc}")
        return None
    if not isinstance(inv, dict) or not isinstance(inv.get("tests"), list) or not inv["tests"]:
        print(f"FAIL: inventory {path} must be an object with a non-empty 'tests' list")
        return None
    required = {}
    problems = []
    for entry in inv["tests"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"]:
            problems.append(f"inventory entry without a name: {entry!r}")
            continue
        name = entry["name"]
        if name in required:
            problems.append(f"inventory contains DUPLICATE entry name {name!r}")
            continue
        labels = entry.get("labels")
        if not isinstance(labels, list) or not labels:
            problems.append(f"inventory entry {name!r}: 'labels' must be a non-empty list")
            continue
        phase_labels = [label for label in labels if label in PHASE_LABELS]
        if len(phase_labels) != 1:
            problems.append(
                f"inventory entry {name!r}: must carry exactly one phase label "
                f"({', '.join(sorted(PHASE_LABELS))}), got {labels!r}")
            continue
        phase = phase_labels[0]
        # C-01: the declared phase field must agree with the phase label.
        declared_phase = entry.get("phase")
        if declared_phase != phase:
            problems.append(
                f"inventory entry {name!r}: 'phase' field {declared_phase!r} does not match "
                f"its phase label {phase!r}")
            continue
        # C-01: selected_subcases (default-dispatch entries) — every selected
        # subcase must be a declared subcase of the entry AND PRE_LIVE (a
        # default entry may never select a FINAL_LIVE subcase: structural
        # phase isolation).
        subcases = entry.get("subcases") or []
        subcase_phases = {}
        for sc in subcases:
            if isinstance(sc, dict) and isinstance(sc.get("name"), str):
                subcase_phases[sc["name"]] = sc.get("phase")
        selected = entry.get("selected_subcases")
        if selected is not None:
            if not isinstance(selected, list) or not all(isinstance(s, str) for s in selected):
                problems.append(f"inventory entry {name!r}: 'selected_subcases' must be a list "
                                f"of subcase names")
                continue
            if entry.get("subcase") is not None:
                problems.append(f"inventory entry {name!r}: cannot declare both 'subcase' and "
                                f"'selected_subcases'")
                continue
            for s in selected:
                if s not in subcase_phases:
                    problems.append(f"inventory entry {name!r}: selected_subcase {s!r} is not a "
                                    f"declared subcase")
                elif subcase_phases[s] != "PRE_LIVE":
                    problems.append(f"inventory entry {name!r}: selected_subcase {s!r} is "
                                    f"{subcase_phases[s]!r} — a default-dispatch entry may never "
                                    f"select a FINAL_LIVE subcase (structural phase isolation)")
        # C-01: subcase (suite.subcase entries) — the explicitly selected
        # subcase name; FINAL_LIVE subcase entries must declare the reserved
        # skip return code (the deferral mechanism, C-02).
        subcase = entry.get("subcase")
        if subcase is not None and not isinstance(subcase, str):
            problems.append(f"inventory entry {name!r}: 'subcase' must be a string")
            continue
        if subcase is not None and phase == "FINAL_LIVE" and entry.get("skip_return_code") is None:
            problems.append(f"inventory entry {name!r}: FINAL_LIVE subcase entry must declare "
                            f"'skip_return_code' (the reserved deferral skip code, C-02)")
            continue
        skip_rc = entry.get("skip_return_code")
        if skip_rc is not None and (not isinstance(skip_rc, int) or isinstance(skip_rc, bool)
                                    or skip_rc <= 0):
            problems.append(f"inventory entry {name!r}: 'skip_return_code' must be a positive "
                            f"integer, got {skip_rc!r}")
            continue
        executable = entry.get("executable")
        if executable is not None and not isinstance(executable, str):
            problems.append(f"inventory entry {name!r}: 'executable' must be a string")
            continue
        required[name] = {"labels": set(labels), "phase": phase, "executable": executable,
                          "subcase": subcase, "skip_return_code": skip_rc}
    if problems:
        return fail(problems)
    return required


def load_registry(args):
    """Returns ({name: {labels, command, properties}}, None) or (None, None)
    on an explicit failure. Duplicate registry names fail closed (C-01)."""
    problems = []
    if args.registry_json:
        try:
            data = json.loads(Path(args.registry_json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"FAIL: cannot parse registry JSON {args.registry_json}: {exc}")
            return None, None
        tests = data.get("tests") if isinstance(data, dict) else None
        if not isinstance(tests, list):
            print("FAIL: registry JSON must be an object with a 'tests' list")
            return None, None
    else:
        ctest = args.ctest or shutil.which("ctest")
        if not ctest:
            print("FAIL: ctest not found; pass --ctest or --registry-json (R01-04: missing "
                  "required test infrastructure is an explicit failure, never a silent pass)")
            return None, None
        if not args.build_dir:
            print("FAIL: --build-dir is required when reading the live registry")
            return None, None
        cmd = [ctest, "--test-dir", args.build_dir, "--show-only=json-v1"]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(f"FAIL: cannot enumerate CTest registry: {exc}")
            return None, None
        if proc.returncode != 0:
            print(f"FAIL: ctest enumeration exited {proc.returncode}: {proc.stderr.strip()}")
            return None, None
        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            print(f"FAIL: cannot parse ctest JSON output: {exc}")
            return None, None
        tests = data.get("tests") if isinstance(data, dict) else None
        if not isinstance(tests, list):
            print("FAIL: ctest JSON output has no 'tests' list")
            return None, None

    registry = {}
    for t in tests:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        name = t["name"]
        if name in registry:
            problems.append(f"registry contains DUPLICATE test name {name!r} (C-01: duplicate "
                            f"or contradictory outcomes must never collapse silently)")
            continue
        command = t.get("command")
        registry[name] = {"labels": test_labels(t),
                          "command": command if isinstance(command, list) else None,
                          "properties": test_properties(t)}
    if problems:
        fail(problems)
        return None, None
    return registry, None


def validate_entry(name, spec, reg_entry, problems):
    """C-01: exact label equality, command/argv binding, forbidden properties
    and the reserved skip code — one registry entry against its inventory
    declaration."""
    # Exact label set equality (both directions): dual/prefix/extra labels fail.
    missing = spec["labels"] - reg_entry["labels"]
    extra = reg_entry["labels"] - spec["labels"]
    if missing or extra:
        detail = []
        if missing:
            detail.append(f"registry labels {sorted(reg_entry['labels'])} missing inventory "
                          f"label(s) {sorted(missing)}")
        if extra:
            detail.append(f"registry carries UNDECLARED label(s) {sorted(extra)} (exact set "
                          f"equality is required — dual/prefix/extra labels fail closed)")
        problems.append(f"test {name!r}: label mismatch: " + "; ".join(detail))

    # Command/argv binding.
    command = reg_entry["command"]
    executable = spec["executable"]
    if executable is not None:
        if command is None:
            problems.append(f"test {name!r}: registry entry carries no command list "
                            f"(cannot verify the invocation argv)")
        elif executable.startswith("python:"):
            script = os.path.basename(executable[len("python:"):])
            if not any(os.path.basename(str(c)) == script for c in command):
                problems.append(f"test {name!r}: command {command!r} does not invoke the "
                                f"inventory script {script!r}")
        elif not command or os.path.basename(str(command[0])) != executable:
            problems.append(f"test {name!r}: command {command!r} does not bind to the inventory "
                            f"executable {executable!r}")
        if spec["subcase"] is not None:
            if command is None:
                pass  # already reported above
            else:
                subs = [i for i, c in enumerate(command) if c == "--subcase"]
                if len(subs) != 1:
                    problems.append(f"test {name!r}: command {command!r} must carry exactly one "
                                    f"--subcase (inventory declares {spec['subcase']!r})")
                elif subs[0] + 1 >= len(command) or str(command[subs[0] + 1]) != spec["subcase"]:
                    problems.append(f"test {name!r}: command {command!r} selects "
                                    f"{command[subs[0] + 1] if subs[0] + 1 < len(command) else None!r} "
                                    f"but the inventory declares --subcase {spec['subcase']!r}")
        elif command is not None and any(c == "--subcase" for c in command):
            problems.append(f"test {name!r}: default-dispatch entry must not carry --subcase "
                            f"(command {command!r})")

    # Forbidden properties (C-01/C-02).
    for prop in FORBIDDEN_PROPERTIES:
        if prop in reg_entry["properties"]:
            problems.append(f"test {name!r}: forbidden property {prop} is set "
                            f"({reg_entry['properties'][prop]!r}) — disabled tests, output-regex "
                            f"skips and baked-in env/dependencies fail closed (C-01/C-02)")
    # Reserved skip code: declared <=> present, exact value.
    declared = spec["skip_return_code"]
    actual = reg_entry["properties"].get("SKIP_RETURN_CODE")
    if declared is not None:
        if actual is None:
            problems.append(f"test {name!r}: inventory declares skip_return_code "
                            f"{declared} but the registry entry carries no SKIP_RETURN_CODE")
        elif str(actual) != str(declared):
            problems.append(f"test {name!r}: SKIP_RETURN_CODE is {actual!r} but the inventory "
                            f"declares {declared}")
    elif actual is not None:
        problems.append(f"test {name!r}: registry carries SKIP_RETURN_CODE {actual!r} but the "
                        f"inventory does not declare it (a PRE_LIVE entry must never skip)")


def main():
    parser = argparse.ArgumentParser(description="QA01 required-test inventory vs CTest registry")
    parser.add_argument("--build-dir", default=None, help="CMake build dir holding the CTest registry")
    parser.add_argument("--inventory", default=str(Path(__file__).resolve().parent / "qa01_test_inventory.json"),
                        help="required-test inventory JSON (default: tests/qa01_test_inventory.json)")
    parser.add_argument("--registry-json", default=None,
                        help="read the registry from a captured ctest --show-only=json-v1 file instead")
    parser.add_argument("--ctest", default=None, help="path to the ctest executable")
    args = parser.parse_args()

    required = load_inventory(args.inventory)
    if required is None:
        return 1
    registry, _ = load_registry(args)
    if registry is None:
        return 1

    problems = []
    for name in sorted(required):
        if name not in registry:
            problems.append(
                f"required test {name!r} is MISSING from the CTest registry "
                f"(silent disappearance is forbidden — R01-04)")
            continue
        validate_entry(name, required[name], registry[name], problems)
    for name in sorted(registry):
        if name not in required:
            problems.append(
                f"registry test {name!r} is UNCLASSIFIED: not present in the required-test "
                f"inventory (every registered test must be classified PRE_LIVE or FINAL_LIVE)")

    if problems:
        return fail(problems)
    pre = sum(1 for n in required if "PRE_LIVE" in registry[n]["labels"])
    final = sum(1 for n in required if "FINAL_LIVE" in registry[n]["labels"])
    print(f"PASS: CTest registry matches the required-test inventory "
          f"({len(required)} tests: {pre} PRE_LIVE, {final} FINAL_LIVE; exact names, labels, "
          f"commands, phases and skip properties verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
