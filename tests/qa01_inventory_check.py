#!/usr/bin/env python3
"""QA01 (R01-04; QA01-R01C-A / C-01; QA01-R01C-A-R02 / CA2-01..03): verify the
live CTest registry against the required-test inventory
(tests/qa01_test_inventory.json).

Fails closed on:
  - a required test missing from the registry (silent disappearance is exactly
    what R01-04 forbids — e.g. a Python test that drops out when the
    interpreter is absent);
  - a registry test that is absent from the inventory (every registered test
    must be classified PRE_LIVE or FINAL_LIVE);
  - a DUPLICATE registry test name (C-01);
  - a label mismatch in EITHER direction — exact set equality is required
    (C-01);
  - an invocation-template mismatch (QA01-R01C-A-R02 / CA2-01): the registry
    command must bind EXACTLY to the approved per-entry template — native
    entries bind the executable path ($TESTS_DIR/<executable> with the
    target-platform suffix) plus the derived argv tail; python entries bind
    the interpreter ROLE, the exact script position/path
    ($SOURCE_DIR/<script>) and the exact argument tail. Wrong basename/path,
    same-basename-different-directory, default --help/--list-subcases, extra/
    trailing/duplicate/wrong args and arbitrary non-Python executables carrying
    the expected script name all fail closed. A Python-missing BLOCKED stub is
    recognized but explicitly NON-QUALIFYING (the stub fails at run time —
    R01-04);
  - a CTest property OUTSIDE the CLOSED allow-list (CA2-02): only LABELS
    (exact set equality), WORKING_DIRECTORY (must equal the verified tests
    directory) and SKIP_RETURN_CODE (the reserved integer 3, eligible FINAL_LIVE
    explicit entries only) are approved. WILL_FAIL, PASS/SKIP/FAIL_REGULAR_
    EXPRESSION, ENVIRONMENT(_MODIFICATION), FIXTURES_SETUP/CLEANUP/REQUIRED,
    DEPENDS, DISABLED and unknown properties all fail closed — the closed
    allow-list replaces the old incomplete blacklist;
  - an unexpected skip on a PRE_LIVE entry or an altered skip code (1/2/other)
    even when the inventory agrees (CA2-02);
  - a schema violation in EITHER file (CA2-03): unsupported version, missing
    kind/executable/args/selected cases, empty/duplicate names and case lists,
    invalid nested types, contradictory phases, missing/unknown parent mapping,
    malformed nameless registry records, duplicate JSON/property keys — every
    one is a controlled failure: exact rc=1 with an explicit diagnostic, never
    a traceback and never a generic non-zero acceptance;
  - a malformed or empty inventory / registry (never a silent pass).

The normalized expected execution plan (every entry with its resolved argv and
selected_subcases — preserved, not discarded) is available to the C-B runner
via --dump-plan <path>.

The registry is read from `ctest --test-dir <build> --show-only=json-v1`
(enumeration only — nothing is executed), or from a captured JSON file via
--registry-json (offline/evidence mode).

Stdlib only; no model file opened. Run:

    python tests/qa01_inventory_check.py --build-dir <build> \
        [--inventory tests/qa01_test_inventory.json] [--dump-plan plan.json]

Exit status: 0 = registry matches the inventory exactly, 1 = any mismatch or
malformed/contradictory input (explicit diagnostic per problem), 2 = cannot run
the check (missing tool/inputs).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

INVENTORY_VERSION = 3
SUPPORTED_KINDS = {"ctest"}
PHASE_LABELS = {"PRE_LIVE", "FINAL_LIVE"}

# The reserved deferral skip return code (QA01-R01C-A / C-02): the ONLY
# approved SKIP_RETURN_CODE value, and only on eligible FINAL_LIVE explicit
# subcase entries (QA01-R01C-A-R02 / CA2-02).
RESERVED_SKIP_RETURN_CODE = 3

# CLOSED allow-list of approved CTest properties (QA01-R01C-A-R02 / CA2-02).
# Everything else fails closed: the old FORBIDDEN_PROPERTIES blacklist was
# incomplete — WILL_FAIL / PASS_REGULAR_EXPRESSION turn a nonzero exit into
# Passed (overall ctest exit 0), ENVIRONMENT(_MODIFICATION) and FIXTURES_*
# inject behavior the inventory never approved.
ALLOWED_PROPERTIES = ("LABELS", "WORKING_DIRECTORY", "SKIP_RETURN_CODE")

# The Python interpreter ROLE for python entries (CA2-01): the configured
# interpreter basename must be a CPython executable (python, python3,
# python3.x, plus the target-platform suffix). An arbitrary non-Python
# executable carrying the expected script name fails this role check.
PYTHON_INTERPRETER_RE = re.compile(r"^python(\d+(\.\d+)*)?(\.exe)?$")


def exe_suffix():
    """The target-platform executable suffix (CA2-01: .exe support)."""
    return ".exe" if os.name == "nt" else ""


def fail(messages):
    for msg in messages:
        print(f"FAIL: {msg}")
    print(f"FAIL: {len(messages)} inventory/registry problem(s)")
    return 1


def _reject_duplicate_keys(pairs):
    """json object_pairs_hook: duplicate JSON keys are malformed input
    (CA2-03) — the default parser silently keeps the last one."""
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def parse_json_strict(text):
    """Returns (data, None) or (None, error_string)."""
    try:
        return json.loads(text, object_pairs_hook=_reject_duplicate_keys), None
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"
    except ValueError as exc:  # duplicate keys (and any other strict-parse rejection)
        return None, str(exc)


def load_json_strict(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        return None, f"cannot read {path}: {exc}"
    return parse_json_strict(text)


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


# ---------------------------------------------------------------------------
# Inventory (v3 strict schema — QA01-R01C-A-R02 / CA2-03)
# ---------------------------------------------------------------------------

def _validate_inventory_entry(entry, idx, required, problems):
    """Validates one inventory entry against the v3 strict schema. Returns the
    normalized spec dict, or None (a problem is appended). Entry kinds:
      * explicit <parent>.<subcase> mapping entry ('subcase' field) — validated
        against the parent suite declaration in pass 2;
      * dispatcher suite entry (non-empty 'subcases') — selected_subcases is a
        non-empty, unique, PRE_LIVE subset of the declared subcases;
      * atomic entry (neither) — the whole registered test is the required
        assertion group: selected_subcases must be exactly [name] (no
        selectable CLI is invented — CA-R02-03).
    """
    if not isinstance(entry, dict):
        problems.append(f"inventory entry #{idx} is malformed (not an object): {entry!r}")
        return None
    name = entry.get("name")
    if not isinstance(name, str) or not name:
        problems.append(f"inventory entry #{idx} has no name (an empty/nameless entry is "
                        f"rejected, never dropped — CA2-03): {entry!r}")
        return None
    if name in required:
        problems.append(f"inventory contains DUPLICATE entry name {name!r}")
        return None

    kind = entry.get("kind")
    if kind not in SUPPORTED_KINDS:
        problems.append(f"inventory entry {name!r}: 'kind' is required and must be one of "
                        f"{sorted(SUPPORTED_KINDS)}, got {kind!r}")
        return None

    labels = entry.get("labels")
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        problems.append(f"inventory entry {name!r}: 'labels' must be a non-empty list of "
                        f"strings")
        return None
    phase_labels = [label for label in labels if label in PHASE_LABELS]
    if len(phase_labels) != 1:
        problems.append(
            f"inventory entry {name!r}: must carry exactly one phase label "
            f"({', '.join(sorted(PHASE_LABELS))}), got {labels!r}")
        return None
    phase = phase_labels[0]
    # C-01: the declared phase field must agree with the phase label.
    declared_phase = entry.get("phase")
    if declared_phase != phase:
        problems.append(
            f"inventory entry {name!r}: 'phase' field {declared_phase!r} does not match "
            f"its phase label {phase!r}")
        return None

    # CA2-03: 'executable' is REQUIRED on every entry (a missing/empty
    # declaration cannot bind an invocation — fail closed).
    executable = entry.get("executable")
    if not isinstance(executable, str) or not executable:
        problems.append(f"inventory entry {name!r}: 'executable' is required (a non-empty "
                        f"string — the native binary name or 'python:<script>'; a missing or "
                        f"empty declaration fails closed — CA2-03)")
        return None
    is_python = executable.startswith("python:")

    # CA2-01/CA2-03: python entries declare the exact argv tail ('args',
    # placeholders $BUILD_DIR/$TESTS_DIR/$SOURCE_DIR); native entries derive
    # their argv tail from the subcase mapping (single source — declaring
    # 'args' there is a contradiction).
    args = entry.get("args")
    if is_python:
        if args is None:
            problems.append(f"inventory entry {name!r}: python entries must declare 'args' "
                            f"(the exact argv tail after the script — may be an empty list; "
                            f"CA2-01/CA2-03)")
            return None
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            problems.append(f"inventory entry {name!r}: 'args' must be a list of strings")
            return None
    elif args is not None:
        problems.append(f"inventory entry {name!r}: native entries must NOT declare 'args' — "
                        f"the argv tail is derived from the subcase mapping (single source; "
                        f"CA2-03)")
        return None

    subcase = entry.get("subcase")
    subcases = entry.get("subcases")
    selected = entry.get("selected_subcases")
    if subcase is not None and (not isinstance(subcase, str) or not subcase):
        problems.append(f"inventory entry {name!r}: 'subcase' must be a non-empty string")
        return None

    # CA2-03: 'selected_subcases' is REQUIRED on every entry — the normalized
    # expected execution plan (preserved for C-B, not discarded); empty,
    # missing or duplicate case lists fail closed.
    if not isinstance(selected, list) or not selected or \
            not all(isinstance(s, str) and s for s in selected):
        problems.append(f"inventory entry {name!r}: 'selected_subcases' is required — a "
                        f"non-empty list of subcase names (every entry declares its expected "
                        f"execution plan; empty/missing/duplicate case lists fail closed — "
                        f"CA2-03)")
        return None
    if len(set(selected)) != len(selected):
        problems.append(f"inventory entry {name!r}: 'selected_subcases' contains DUPLICATE "
                        f"names")
        return None

    subcase_phases = {}
    if subcase is not None:
        # Explicit <parent>.<subcase> mapping entry.
        if subcases is not None:
            problems.append(f"inventory entry {name!r}: explicit entries must not declare "
                            f"'subcases' (the parent suite declares them — CA2-03)")
            return None
        if "." not in name:
            problems.append(f"inventory entry {name!r}: explicit entries must be named "
                            f"'<parent>.<subcase>'")
            return None
        parent_name, _, sub_in_name = name.rpartition(".")
        if not parent_name or sub_in_name != subcase:
            problems.append(f"inventory entry {name!r}: the name '<parent>.<subcase>' does "
                            f"not match its 'subcase' field {subcase!r}")
            return None
        if selected != [subcase]:
            problems.append(f"inventory entry {name!r}: 'selected_subcases' must be exactly "
                            f"[{subcase!r}] (the explicitly selected subcase runs; CA2-03)")
            return None
        # NB: the parent mapping is validated in pass 2 (the parent may be
        # declared after its explicit entries) — but ONLY for entries that
        # fully validate here; the registration happens at the end.
    elif subcases is None:
        # Atomic entry (no dispatcher CLI): the whole registered test is the
        # required assertion group — described explicitly, never as an invented
        # selectable CLI (CA-R02-03).
        if selected != [name]:
            problems.append(f"inventory entry {name!r}: atomic entries (no dispatcher CLI) "
                            f"must declare selected_subcases == [{name!r}] (the whole test is "
                            f"the required assertion group — CA2-03)")
            return None
    else:
        # Dispatcher suite entry.
        if not isinstance(subcases, list) or not subcases:
            problems.append(f"inventory entry {name!r}: 'subcases' must be a non-empty list "
                            f"for dispatcher entries")
            return None
        for sc in subcases:
            if not isinstance(sc, dict) or not isinstance(sc.get("name"), str) or not sc["name"]:
                problems.append(f"inventory entry {name!r}: malformed subcase record {sc!r}")
                return None
            if sc.get("phase") not in PHASE_LABELS:
                problems.append(f"inventory entry {name!r}: subcase {sc['name']!r} must "
                                f"declare a phase ({', '.join(sorted(PHASE_LABELS))})")
                return None
            if sc["name"] in subcase_phases:
                problems.append(f"inventory entry {name!r}: DUPLICATE subcase name "
                                f"{sc['name']!r}")
                return None
            subcase_phases[sc["name"]] = sc["phase"]
        # C-01: every selected subcase must be declared AND PRE_LIVE (a
        # default-dispatch entry may never select a FINAL_LIVE subcase —
        # structural phase isolation).
        for s in selected:
            if s not in subcase_phases:
                problems.append(f"inventory entry {name!r}: selected_subcase {s!r} is not a "
                                f"declared subcase")
                return None
            if subcase_phases[s] != "PRE_LIVE":
                problems.append(f"inventory entry {name!r}: selected_subcase {s!r} is "
                                f"{subcase_phases[s]!r} — a default-dispatch entry may never "
                                f"select a FINAL_LIVE subcase (structural phase isolation)")
                return None

    # CA2-02: skip_return_code — the reserved integer 3 on eligible FINAL_LIVE
    # explicit entries ONLY. Altered codes fail closed even when the inventory
    # agrees; a PRE_LIVE entry must never skip.
    skip_rc = entry.get("skip_return_code")
    eligible_final = phase == "FINAL_LIVE" and subcase is not None
    if skip_rc is not None:
        if not eligible_final:
            problems.append(f"inventory entry {name!r}: 'skip_return_code' is only allowed on "
                            f"FINAL_LIVE explicit subcase entries (the reserved deferral "
                            f"mechanism, C-02/CA2-02)")
            return None
        if not isinstance(skip_rc, int) or isinstance(skip_rc, bool) or \
                skip_rc != RESERVED_SKIP_RETURN_CODE:
            problems.append(f"inventory entry {name!r}: 'skip_return_code' must be exactly the "
                            f"reserved integer {RESERVED_SKIP_RETURN_CODE}, got {skip_rc!r} "
                            f"(altered skip codes fail closed even when the inventory agrees — "
                            f"CA2-02)")
            return None
    elif eligible_final:
        problems.append(f"inventory entry {name!r}: FINAL_LIVE explicit entries must declare "
                        f"'skip_return_code' (the reserved deferral skip code "
                        f"{RESERVED_SKIP_RETURN_CODE}, C-02)")
        return None

    return {"name": name, "kind": kind, "phase": phase, "labels": set(labels),
            "executable": executable, "args": args, "subcase": subcase,
            "skip_return_code": skip_rc, "selected_subcases": selected,
            "subcase_phases": subcase_phases}


def load_inventory(path):
    """Parse + strictly validate the v3 inventory. Returns
    {name: normalized_spec} or None (failures are printed; CA2-03: every
    malformed/contradictory case is a controlled rc=1 diagnostic)."""
    data, err = load_json_strict(path)
    if err is not None:
        print(f"FAIL: cannot parse inventory {path}: {err}")
        return None
    if not isinstance(data, dict) or not isinstance(data.get("tests"), list) or not data["tests"]:
        print(f"FAIL: inventory {path} must be an object with a non-empty 'tests' list")
        return None
    # CA2-03: the supported schema version is exactly one; v2 lacked the exact
    # invocation contract and the required selected-case plan.
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != INVENTORY_VERSION:
        print(f"FAIL: unsupported inventory schema version {version!r} (supported: "
              f"{INVENTORY_VERSION}; a version mismatch fails closed — CA2-03)")
        return None

    required = {}
    problems = []
    explicit_pending = []  # (name, subcase) — validated against the parent in pass 2
    for idx, entry in enumerate(data["tests"]):
        spec = _validate_inventory_entry(entry, idx, required, problems)
        if spec is not None:
            required[spec["name"]] = spec
            # Only FULLY validated entries join the parent-mapping pass (a
            # pass-1-rejected entry must never KeyError here — CA2-03).
            if spec["subcase"] is not None:
                explicit_pending.append((spec["name"], spec["subcase"]))

    # Pass 2: the exact parent/explicit mapping (the parent suite may be
    # declared after its explicit entries — order-independently validated).
    for name, subcase in explicit_pending:
        parent_name = name.rpartition(".")[0]
        parent = required.get(parent_name)
        if parent is None:
            problems.append(f"inventory entry {name!r}: explicit subcase entry has no parent "
                            f"suite entry {parent_name!r} in the inventory (the exact "
                            f"parent/explicit mapping is required — CA2-03)")
            continue
        declared_phase = parent["subcase_phases"].get(subcase)
        if declared_phase is None:
            problems.append(f"inventory entry {name!r}: parent suite {parent_name!r} does not "
                            f"declare subcase {subcase!r} (exact parent/explicit mapping — "
                            f"CA2-03)")
            continue
        if required[name]["phase"] != declared_phase:
            problems.append(f"inventory entry {name!r}: phase {required[name]['phase']!r} "
                            f"contradicts parent suite {parent_name!r}'s declaration of "
                            f"subcase {subcase!r} ({declared_phase!r})")

    if problems:
        fail(problems)
        return None
    return required


# ---------------------------------------------------------------------------
# Registry (strict json-v1 parsing — CA2-03)
# ---------------------------------------------------------------------------

def load_registry(args):
    """Returns (registry, None) or (None, None) on an explicit failure.
    Duplicate registry names, malformed/nameless records, malformed commands
    and duplicate property keys fail closed (C-01 / CA2-03)."""
    problems = []
    if args.registry_json:
        data, err = load_json_strict(args.registry_json)
        if err is not None:
            print(f"FAIL: cannot parse registry JSON {args.registry_json}: {err}")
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
        data, err = parse_json_strict(proc.stdout)
        if err is not None:
            print(f"FAIL: cannot parse ctest JSON output: {err}")
            return None, None

    tests = data.get("tests") if isinstance(data, dict) else None
    if not isinstance(tests, list):
        print("FAIL: registry JSON must be an object with a 'tests' list")
        return None, None

    registry = {}
    for idx, t in enumerate(tests):
        if not isinstance(t, dict):
            problems.append(f"registry record #{idx} is malformed (not an object): {t!r}")
            continue
        # CA2-03: a nameless/malformed registry record is malformed input —
        # rejected, never silently dropped.
        name = t.get("name")
        if not isinstance(name, str) or not name:
            problems.append(f"registry record #{idx} is malformed or nameless (a nameless "
                            f"record is malformed input, never silently dropped — CA2-03)")
            continue
        if name in registry:
            problems.append(f"registry contains DUPLICATE test name {name!r} (C-01: duplicate "
                            f"or contradictory outcomes must never collapse silently)")
            continue
        command = t.get("command")
        if not isinstance(command, list) or not command or \
                not all(isinstance(c, str) and c for c in command):
            problems.append(f"registry test {name!r}: 'command' must be a non-empty list of "
                            f"non-empty strings (the exact invocation argv — CA2-01)")
            continue
        props_list = t.get("properties")
        if props_list is not None and not isinstance(props_list, list):
            problems.append(f"registry test {name!r}: 'properties' must be a list")
            continue
        props = {}
        malformed = False
        for p in props_list or []:
            if not isinstance(p, dict) or not isinstance(p.get("name"), str) or not p["name"]:
                problems.append(f"registry test {name!r}: malformed property record {p!r}")
                malformed = True
                break
            # CA2-03: duplicate property keys are malformed input — rejected,
            # never silently overwritten.
            if p["name"] in props:
                problems.append(f"registry test {name!r}: DUPLICATE property key "
                                f"{p['name']!r} (CA2-03)")
                malformed = True
                break
            props[p["name"]] = p.get("value")
        if malformed:
            continue
        registry[name] = {"labels": test_labels(t), "command": command, "properties": props}
    if problems:
        fail(problems)
        return None, None
    return registry, None


# ---------------------------------------------------------------------------
# Invocation binding + closed property allow-list (CA2-01 / CA2-02)
# ---------------------------------------------------------------------------

class CheckContext:
    """Resolved paths for the invocation templates (CA2-01):
      * $BUILD_DIR  — the CMake build directory (--build-dir);
      * $TESTS_DIR  — the build's tests directory (--tests-dir, else
                      <build-dir>/tests);
      * $SOURCE_DIR — the directory holding the inventory (= the registered
                      ${CMAKE_CURRENT_SOURCE_DIR} for every python script)."""

    def __init__(self, build_dir, tests_dir, source_dir):
        self.build_dir = build_dir
        self.tests_dir = tests_dir
        self.source_dir = source_dir
        self.exe_suffix = exe_suffix()


def resolve_args(args, entry_name, ctx, problems):
    """Resolve $BUILD_DIR/$TESTS_DIR/$SOURCE_DIR placeholders in a python
    entry's argv tail. Returns the resolved list, or None when a placeholder
    cannot be resolved (a problem is appended — fail closed, never a silent
    pass)."""
    resolved = []
    for a in args:
        if "$BUILD_DIR" in a and ctx.build_dir is None:
            problems.append(f"inventory entry {entry_name!r}: cannot resolve $BUILD_DIR in "
                            f"arg {a!r} (pass --build-dir)")
            return None
        if "$TESTS_DIR" in a and ctx.tests_dir is None:
            problems.append(f"inventory entry {entry_name!r}: cannot resolve $TESTS_DIR in "
                            f"arg {a!r} (pass --build-dir or --tests-dir)")
            return None
        out = a
        if ctx.build_dir is not None:
            out = out.replace("$BUILD_DIR", str(ctx.build_dir))
        if ctx.tests_dir is not None:
            out = out.replace("$TESTS_DIR", str(ctx.tests_dir))
        out = out.replace("$SOURCE_DIR", str(ctx.source_dir))
        resolved.append(out)
    return resolved


def validate_invocation(name, spec, reg_entry, ctx, problems, notes):
    """CA2-01: exact per-entry invocation binding — the registry command must
    equal the approved template EXACTLY (nothing informational-only, nothing
    partial). Native: [$TESTS_DIR/<executable><platform suffix>] + the derived
    argv tail. Python: [<python interpreter role>, $SOURCE_DIR/<script>] + the
    exact declared argv tail. A Python-missing BLOCKED stub is recognized and
    reported as explicitly NON-QUALIFYING (the stub fails at run time —
    R01-04)."""
    command = reg_entry["command"]
    executable = spec["executable"]
    if not os.path.isabs(command[0]):
        problems.append(f"test {name!r}: registry command[0] {command[0]!r} is not an "
                        f"absolute path (CTest emits absolute executable paths; a relative "
                        f"path cannot be bound exactly — CA2-01)")
        return

    if executable.startswith("python:"):
        script = executable[len("python:"):]
        # Python-missing BLOCKED stub shape (tests/CMakeLists.txt
        # qa01_add_python_test): [cmake, -DQA01_BLOCKED_TEST=<name>, -P,
        # <source>/qa01_blocked_test.cmake].
        stub_script = os.path.join(str(ctx.source_dir), "qa01_blocked_test.cmake")
        if (len(command) == 4
                and os.path.basename(command[0]).startswith("cmake")
                and command[1] == f"-DQA01_BLOCKED_TEST={name}"
                and command[2] == "-P"
                and os.path.realpath(command[3]) == os.path.realpath(stub_script)):
            notes.append(f"test {name!r} is registered as a BLOCKED stub (Python3 missing at "
                         f"configure time) — NON-QUALIFYING: the stub fails at run time, so "
                         f"qualification on this host is explicitly BLOCKED (R01-04); the "
                         f"command structure matches the approved stub template")
            return
        if len(command) < 2:
            problems.append(f"test {name!r}: python entry command {command!r} must be "
                            f"[<python interpreter>, <script>, ...args]")
            return
        interp = os.path.basename(command[0])
        if not PYTHON_INTERPRETER_RE.match(interp):
            problems.append(f"test {name!r}: command[0] {command[0]!r} is not a Python "
                            f"interpreter (role check: the basename must match "
                            f"python[3[.x]][.exe]) — an arbitrary non-Python executable "
                            f"carrying the expected script name fails closed (CA2-01)")
            return
        expected_script = os.path.realpath(os.path.join(str(ctx.source_dir), script))
        if os.path.realpath(command[1]) != expected_script:
            problems.append(f"test {name!r}: script position/path mismatch — command[1] "
                            f"{command[1]!r} != the approved {expected_script!r} (a wrong "
                            f"script or a same-basename script in a different directory fails "
                            f"closed — CA2-01)")
            return
        tail = resolve_args(spec["args"], name, ctx, problems)
        if tail is None:
            return
        if command[2:] != tail:
            problems.append(f"test {name!r}: argument tail mismatch — command {command[2:]!r} "
                            f"!= the approved {tail!r} (default --help/--list-subcases, extra, "
                            f"trailing, duplicate or wrong args fail closed — CA2-01)")
            return
    else:
        if ctx.tests_dir is None:
            problems.append(f"test {name!r}: cannot verify the executable path — $TESTS_DIR "
                            f"is unresolved (pass --build-dir or --tests-dir)")
            return
        expected_exe = os.path.realpath(
            os.path.join(str(ctx.tests_dir), executable + ctx.exe_suffix))
        if os.path.realpath(command[0]) != expected_exe:
            problems.append(f"test {name!r}: command[0] {command[0]!r} does not bind to the "
                            f"inventory executable {executable!r} at {expected_exe!r} (a "
                            f"wrong basename/path or a same-basename executable in a "
                            f"different directory fails closed — CA2-01)")
            return
        # The argv tail is DERIVED from the subcase mapping (single source):
        # a default entry carries no arguments (never --help/--list-subcases or
        # extra args); an explicit entry carries exactly --subcase <name>.
        tail = ["--subcase", spec["subcase"]] if spec["subcase"] is not None else []
        if command[1:] != tail:
            problems.append(f"test {name!r}: argument tail mismatch — command {command[1:]!r} "
                            f"!= the approved {tail!r} (a default entry may not carry "
                            f"--help/--list-subcases/--subcase or extra args; an explicit "
                            f"entry may not carry trailing/duplicate/wrong args — CA2-01)")
            return


def validate_properties(name, spec, reg_entry, ctx, problems):
    """CA2-02: the CLOSED allow-list — only LABELS (exact set equality with the
    inventory), WORKING_DIRECTORY (must equal the verified tests directory) and
    SKIP_RETURN_CODE (the reserved integer 3, eligible FINAL_LIVE explicit
    entries only) are approved; EVERYTHING else fails closed. Unexpected skips
    on PRE_LIVE entries and altered skip codes fail closed EVEN when the
    inventory agrees."""
    props = reg_entry["properties"]
    for prop_name in sorted(props):
        if prop_name not in ALLOWED_PROPERTIES:
            problems.append(
                f"test {name!r}: property {prop_name!r} ({props[prop_name]!r}) is NOT on the "
                f"approved allow-list {sorted(ALLOWED_PROPERTIES)} — WILL_FAIL, "
                f"PASS/SKIP/FAIL_REGULAR_EXPRESSION, ENVIRONMENT(_MODIFICATION), "
                f"FIXTURES_SETUP/CLEANUP/REQUIRED, DEPENDS, DISABLED and unknown properties "
                f"all fail closed (the closed allow-list replaces the old incomplete "
                f"blacklist — CA2-02: these properties can mask a nonzero exit as Passed)")

    # LABELS: exact set equality (both directions).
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

    # WORKING_DIRECTORY: required, must equal the verified tests directory.
    if "WORKING_DIRECTORY" not in props:
        problems.append(f"test {name!r}: registry entry carries no WORKING_DIRECTORY property "
                        f"(the approved allow-list requires the verified default working "
                        f"directory — CA2-02)")
    elif ctx.tests_dir is None:
        problems.append(f"test {name!r}: cannot verify WORKING_DIRECTORY "
                        f"({props['WORKING_DIRECTORY']!r}) — $TESTS_DIR is unresolved (pass "
                        f"--build-dir or --tests-dir)")
    elif not isinstance(props["WORKING_DIRECTORY"], str) or \
            os.path.realpath(props["WORKING_DIRECTORY"]) != os.path.realpath(str(ctx.tests_dir)):
        problems.append(f"test {name!r}: WORKING_DIRECTORY "
                        f"{props['WORKING_DIRECTORY']!r} != the expected tests directory "
                        f"{ctx.tests_dir!r} (CA2-02)")

    # SKIP_RETURN_CODE: the reserved integer 3 on eligible FINAL_LIVE explicit
    # entries only.
    actual_skip = props.get("SKIP_RETURN_CODE")
    eligible_final = spec["phase"] == "FINAL_LIVE" and spec["subcase"] is not None
    if actual_skip is not None:
        if not eligible_final:
            problems.append(f"test {name!r}: SKIP_RETURN_CODE {actual_skip!r} on a "
                            f"non-eligible entry — only FINAL_LIVE explicit subcase entries "
                            f"may carry the reserved skip code; an unexpected skip fails "
                            f"closed even when the inventory agrees (CA2-02)")
        elif not (isinstance(actual_skip, int) and not isinstance(actual_skip, bool)
                  and actual_skip == RESERVED_SKIP_RETURN_CODE):
            problems.append(f"test {name!r}: SKIP_RETURN_CODE {actual_skip!r} != the reserved "
                            f"integer {RESERVED_SKIP_RETURN_CODE} — an altered skip code "
                            f"fails closed even when the inventory agrees (CA2-02)")
    declared = spec["skip_return_code"]
    if declared is not None and actual_skip is None:
        problems.append(f"test {name!r}: inventory declares skip_return_code {declared} but "
                        f"the registry entry carries no SKIP_RETURN_CODE")


# ---------------------------------------------------------------------------
# Normalized expected execution plan (CA2-03 — preserved for the C-B runner)
# ---------------------------------------------------------------------------

def dump_plan(required, ctx, out_path):
    """Write the NORMALIZED expected execution plan (QA01-R01C-A-R02 /
    CA2-03: selected_subcases are preserved in the normalized inventory
    instead of being discarded after validation).

    The dump is the checker's full post-validation view of the approved
    inventory: every registered entry with its exact phase, labels, invocation
    (executable + resolved argv tail) and expected selection. C-B consumes
    this file as the expected plan; nothing here claims a test RAN — it is the
    approved expectation the runner must reproduce."""
    entries = []
    for name in sorted(required):
        e = required[name]
        if e["executable"].startswith("python:"):
            args = resolve_args(e["args"], name, ctx, []) or e["args"]
        else:
            args = ["--subcase", e["subcase"]] if e["subcase"] is not None else []
        entries.append({
            "name": name,
            "phase": e["phase"],
            "labels": sorted(e["labels"]),
            "kind": e["kind"],
            "executable": e["executable"],
            "args": args,
            "selected_subcases": e["selected_subcases"],
            "subcase": e["subcase"],
            "skip_return_code": e["skip_return_code"],
        })
    doc = {
        "version": INVENTORY_VERSION,
        "task": "QA01",
        "description": (
            "Normalized expected execution plan validated against the live "
            "CTest registry (QA01-R01C-A-R02 / CA2-03). Consumed by the "
            "QA01-R01C-B runner as the approved expectation; not a record of "
            "executed tests."),
        "tests": entries,
    }
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write("\n")
    except OSError as exc:
        fail([f"cannot write the normalized plan to {out_path}: {exc}"])
        sys.exit(1)


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run_check(args):
    build_dir = Path(args.build_dir).resolve() if args.build_dir else None
    tests_dir = (Path(args.tests_dir).resolve() if args.tests_dir
                 else (build_dir / "tests" if build_dir is not None else None))
    source_dir = Path(args.inventory).resolve().parent
    ctx = CheckContext(build_dir, tests_dir, source_dir)

    required = load_inventory(args.inventory)
    if required is None:
        return 1
    registry, _ = load_registry(args)
    if registry is None:
        return 1

    problems = []
    notes = []
    for name in sorted(required):
        if name not in registry:
            problems.append(
                f"required test {name!r} is MISSING from the CTest registry "
                f"(silent disappearance is forbidden — R01-04)")
            continue
        validate_invocation(name, required[name], registry[name], ctx, problems, notes)
        validate_properties(name, required[name], registry[name], ctx, problems)
    for name in sorted(registry):
        if name not in required:
            problems.append(
                f"registry test {name!r} is UNCLASSIFIED: not present in the required-test "
                f"inventory (every registered test must be classified PRE_LIVE or FINAL_LIVE)")

    for note in notes:
        print(f"NOTE: {note}")
    if problems:
        return fail(problems)

    if args.dump_plan:
        dump_plan(required, ctx, args.dump_plan)

    pre = sum(1 for n in required if "PRE_LIVE" in registry[n]["labels"])
    final = sum(1 for n in required if "FINAL_LIVE" in registry[n]["labels"])
    print(f"PASS: CTest registry matches the required-test inventory "
          f"({len(required)} tests: {pre} PRE_LIVE, {final} FINAL_LIVE; exact names, labels, "
          f"invocation templates, phases, selected-case plans and the closed property "
          f"allow-list verified)")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="QA01 required-test inventory vs CTest registry "
                    "(QA01-R01C-A-R02: exact invocation templates, closed property "
                    "allow-list, strict schema)")
    parser.add_argument("--build-dir", default=None,
                        help="CMake build dir holding the CTest registry")
    parser.add_argument("--inventory",
                        default=str(Path(__file__).resolve().parent / "qa01_test_inventory.json"),
                        help="required-test inventory JSON (default: tests/qa01_test_inventory.json)")
    parser.add_argument("--registry-json", default=None,
                        help="read the registry from a captured ctest --show-only=json-v1 file instead")
    parser.add_argument("--ctest", default=None, help="path to the ctest executable")
    parser.add_argument("--tests-dir", default=None,
                        help="the build's tests directory (default: <build-dir>/tests); the "
                             "$TESTS_DIR placeholder and the native executable / "
                             "WORKING_DIRECTORY binding resolve against it")
    parser.add_argument("--dump-plan", default=None,
                        help="write the normalized expected execution plan (post-validation, "
                             "placeholders resolved) to this path for the C-B runner "
                             "(QA01-R01C-A-R02 / CA2-03)")
    args = parser.parse_args(argv)

    try:
        return run_check(args)
    except Exception as exc:  # backstop: NEVER a traceback (CA2-03: controlled
        # failure with an explicit diagnostic; a generic non-zero acceptance is
        # not the contract — the diagnostic names the cause).
        print(f"FAIL: controlled rejection — unexpected internal error while validating the "
              f"inventory/registry: {exc!r} (malformed or contradictory input must produce an "
              f"explicit diagnostic, never a traceback — QA01-R01C-A-R02 / CA2-03)")
        return 1


if __name__ == "__main__":
    sys.exit(main())