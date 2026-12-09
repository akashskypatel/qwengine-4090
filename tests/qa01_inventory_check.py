#!/usr/bin/env python3
"""QA01 (R01-04): verify the live CTest registry against the required-test
inventory (tests/qa01_test_inventory.json).

Fails closed on:
  - a required test missing from the registry (silent disappearance is exactly
    what R01-04 forbids — e.g. a Python test that drops out when the
    interpreter is absent);
  - a registry test that is absent from the inventory (every registered test
    must be classified PRE_LIVE or FINAL_LIVE);
  - a label mismatch between registry and inventory.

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
import shutil
import subprocess
import sys
from pathlib import Path

PHASE_LABELS = {"PRE_LIVE", "FINAL_LIVE"}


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


def fail(messages):
    for msg in messages:
        print(f"FAIL: {msg}")
    print(f"FAIL: {len(messages)} inventory/registry problem(s)")
    return 1


def load_inventory(path):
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
        labels = entry.get("labels")
        if not isinstance(labels, list) or not labels:
            problems.append(f"inventory entry {entry['name']!r}: 'labels' must be a non-empty list")
            continue
        phase_labels = [label for label in labels if label in PHASE_LABELS]
        if len(phase_labels) != 1:
            problems.append(
                f"inventory entry {entry['name']!r}: must carry exactly one phase label "
                f"({', '.join(sorted(PHASE_LABELS))}), got {labels!r}")
            continue
        # The registry must carry EVERY inventory label (not only the phase
        # label): silently dropping extra labels would recreate the silent
        # leniency QA01 forbids.
        required[entry["name"]] = set(labels)
    if problems:
        return fail(problems)
    return required


def load_registry(args):
    if args.registry_json:
        try:
            data = json.loads(Path(args.registry_json).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"FAIL: cannot parse registry JSON {args.registry_json}: {exc}")
            return None
        tests = data.get("tests") if isinstance(data, dict) else None
        if not isinstance(tests, list):
            print(f"FAIL: registry JSON must be an object with a 'tests' list")
            return None
        return {t.get("name"): test_labels(t) for t in tests
                if isinstance(t, dict) and t.get("name")}
    ctest = args.ctest or shutil.which("ctest")
    if not ctest:
        print("FAIL: ctest not found; pass --ctest or --registry-json (R01-04: missing "
              "required test infrastructure is an explicit failure, never a silent pass)")
        return None
    if not args.build_dir:
        print("FAIL: --build-dir is required when reading the live registry")
        return None
    cmd = [ctest, "--test-dir", args.build_dir, "--show-only=json-v1"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"FAIL: cannot enumerate CTest registry: {exc}")
        return None
    if proc.returncode != 0:
        print(f"FAIL: ctest enumeration exited {proc.returncode}: {proc.stderr.strip()}")
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(f"FAIL: cannot parse ctest JSON output: {exc}")
        return None
    tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(tests, list):
        print("FAIL: ctest JSON output has no 'tests' list")
        return None
    registry = {}
    for t in tests:
        if isinstance(t, dict) and t.get("name"):
            registry[t["name"]] = test_labels(t)
    return registry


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
    registry = load_registry(args)
    if registry is None:
        return 1

    problems = []
    for name in sorted(required):
        if name not in registry:
            problems.append(
                f"required test {name!r} is MISSING from the CTest registry "
                f"(silent disappearance is forbidden — R01-04)")
            continue
        missing_labels = required[name] - registry[name]
        if missing_labels:
            problems.append(
                f"test {name!r}: registry labels {sorted(registry[name])} missing inventory "
                f"label(s) {sorted(missing_labels)}")
    for name in sorted(registry):
        if name not in required:
            problems.append(
                f"registry test {name!r} is UNCLASSIFIED: not present in the required-test "
                f"inventory (every registered test must be classified PRE_LIVE or FINAL_LIVE)")

    if problems:
        return fail(problems)
    pre = sum(1 for n in required if "PRE_LIVE" in registry.get(n, set()))
    final = sum(1 for n in required if "FINAL_LIVE" in registry.get(n, set()))
    print(f"PASS: CTest registry matches the required-test inventory "
          f"({len(required)} tests: {pre} PRE_LIVE, {final} FINAL_LIVE)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
