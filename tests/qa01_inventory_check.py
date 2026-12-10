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

QA01-R01C-B1 identity closure (C-06 / B-11b / B-11c):
  - the OBSERVED file identity of the actual invoked components is verified and
    recorded (interpreter — role applied to the RESOLVED basename; script;
    native executable: regular file, readable, sha256, resolved path under the
    approved root — a missing/unreadable/escaped component fails closed);
  - --strict rejects NON-QUALIFYING blocked stubs outright and compares the
    observed interpreter/enumeration-tool identities against the committed
    identity pins (--identity-pins tests/qa01_b1_identity_pins.json): a
    same-basename alternate interpreter/cmake fails strict qualification;
  - --plan-export binds the inventory's dispatcher entries against the ACTUAL
    shared-source case plan (qa01_dispatch_host_test --export-plan): exact
    subcase name/phase sets + exact default-eligible membership — a stale,
    shortened or jointly changed registry+inventory cannot match;
  - inventory v4 schema: exactly one canonical phase label (no duplicate/extra
    labels), typed fixture/real-artifact roles (real_artifacts ⟺ FINAL_LIVE,
    non-empty fixtures on FINAL_LIVE), exact parent executable consistency;
  - --verify-plan re-verifies a written plan: integrity bindings (entry_count +
    content_sha256 — no caller-truncated set) + every recorded file identity
    (replaced/mutated artifacts and symlink retargets fail closed).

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
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# v4 (QA01-R01C-B1): identity schema — exact single phase labels, typed
# fixture/real-artifact roles, parent executable consistency, plan-export
# binding against the actual shared source plan, observed file identities and
# the normalized plan v4 (expected vs observed, nonqualifying state, hashes,
# immutable content binding). v3 files are unsupported (fail closed).
INVENTORY_VERSION = 4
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


# ---------------------------------------------------------------------------
# Observed file identity (QA01-R01C-B1 / C-06 / B-11b)
# ---------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_sha256(obj):
    """sha256 over the canonical (sorted-key, compact) JSON serialization —
    the integrity binding of the normalized plan (QA01-R01C-B1: a truncated,
    shortened or altered dump can never pass re-verification)."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_file_identity(path_str, what, expect_under=None):
    """Verify + record the OBSERVED file identity of one ACTUAL invoked
    component (QA01-R01C-B1 / C-06 / B-11b: the identity of the actual
    executable and actual inputs, not merely the expected executable type).

    Returns (identity, None) on success or (None, diagnostic). The identity
    records: the configured path, the fully resolved path (documented symlink
    policy — a venv wrapper resolves to the real interpreter; the resolved
    path must stay under the approved root, a symlink escape is rejected),
    the regular-file type, and the sha256 of the ACTUAL bytes. A same-basename
    alternate elsewhere is recorded here and rejected under --strict with
    identity pins; anything that is not a readable regular file fails closed
    in every mode."""
    if not isinstance(path_str, str) or not os.path.isabs(path_str):
        return None, (f"{what} path {path_str!r} is not absolute (the exact absolute command "
                      f"is required — B-11b)")
    if not os.path.exists(path_str):
        return None, (f"{what} {path_str!r} does not exist (a missing configured input fails "
                      f"closed — B-11b)")
    resolved = os.path.realpath(path_str)
    if expect_under is not None:
        root = os.path.realpath(str(expect_under))
        if resolved != root and not resolved.startswith(root + os.sep):
            return None, (f"{what} {path_str!r} resolves to {resolved!r} OUTSIDE the approved "
                          f"root {root!r} (symlink escape rejected — B-11b)")
    if not os.path.isfile(resolved):
        return None, (f"{what} {path_str!r} resolves to {resolved!r} which is not a regular "
                      f"readable file (directory/FIFO/device/symlink-to-nonregular rejected — "
                      f"B-11b)")
    try:
        digest = sha256_file(resolved)
    except OSError as exc:
        return None, f"{what} {path_str!r} is not readable ({exc}) — B-11b"
    return {"path": path_str,
            "resolved_path": resolved,
            "sha256": digest,
            "file_type": "regular",
            "symlink_resolved": os.path.abspath(path_str) != resolved}, None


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
# Inventory (v4 strict schema — QA01-R01C-A-R02 / CA2-03 + QA01-R01C-B1)
# ---------------------------------------------------------------------------

def _validate_inventory_entry(entry, idx, required, problems):
    """Validates one inventory entry against the v4 strict schema (QA01-R01C-
    B1: exact single phase label, typed fixture/real-artifact roles). Returns
    the normalized spec dict, or None (a problem is appended). Entry kinds:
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
    # QA01-R01C-B1 (B-11c): EXACTLY one canonical phase label and nothing
    # else — duplicate labels or extra (including non-phase) labels fail closed
    # even when the registry agrees (a jointly changed pair must never pass).
    if len(labels) != 1 or labels[0] not in PHASE_LABELS:
        problems.append(
            f"inventory entry {name!r}: 'labels' must be EXACTLY one canonical phase label "
            f"({', '.join(sorted(PHASE_LABELS))}) and nothing else, got {labels!r} "
            f"(duplicate/extra labels fail closed — B-11c)")
        return None
    phase = labels[0]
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
            # QA01-R01C-B1 (B-11c): TYPED fixture/real-artifact roles — every
            # subcase record declares its role explicitly and the role must
            # match its phase:
            #   PRE_LIVE   -> real_artifacts=false (synthetic/simulated inputs
            #                only; a dummy can never masquerade as a real
            #                artifact); 'fixtures' may name synthetic fixture
            #                env vars but must be a list of env names.
            #   FINAL_LIVE -> real_artifacts=true AND a non-empty 'fixtures'
            #                list (the real-input role is declared, never
            #                implied; a FINAL_LIVE subcase may never hide
            #                behind a synthetic one).
            if "real_artifacts" not in sc:
                problems.append(f"inventory entry {name!r}: subcase {sc['name']!r} must "
                                f"declare 'real_artifacts' (typed fixture/real-artifact roles "
                                f"— B-11c)")
                return None
            ra = sc["real_artifacts"]
            if not isinstance(ra, bool):
                problems.append(f"inventory entry {name!r}: subcase {sc['name']!r} "
                                f"'real_artifacts' must be a boolean, got {ra!r} (B-11c)")
                return None
            if "fixtures" not in sc:
                problems.append(f"inventory entry {name!r}: subcase {sc['name']!r} must "
                                f"declare 'fixtures' (typed fixture roles — B-11c)")
                return None
            fx = sc["fixtures"]
            if not isinstance(fx, list) or not all(isinstance(x, str) and x for x in fx):
                problems.append(f"inventory entry {name!r}: subcase {sc['name']!r} 'fixtures' "
                                f"must be a list of non-empty env-var names, got {fx!r} "
                                f"(B-11c)")
                return None
            if sc["phase"] == "FINAL_LIVE":
                if ra is not True:
                    problems.append(f"inventory entry {name!r}: FINAL_LIVE subcase "
                                    f"{sc['name']!r} must declare 'real_artifacts': true (the "
                                    f"real-input role is declared explicitly — B-11c)")
                    return None
                if not fx:
                    problems.append(f"inventory entry {name!r}: FINAL_LIVE subcase "
                                    f"{sc['name']!r} must declare a non-empty 'fixtures' list "
                                    f"(typed fixture roles — B-11c)")
                    return None
            elif ra is not False:
                problems.append(f"inventory entry {name!r}: PRE_LIVE subcase {sc['name']!r} "
                                f"must declare 'real_artifacts': false (a synthetic/simulated "
                                f"subcase can never carry the real-artifact role — B-11c)")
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
    """Parse + strictly validate the v4 inventory. Returns
    {name: normalized_spec} or None (failures are printed; CA2-03: every
    malformed/contradictory case is a controlled rc=1 diagnostic)."""
    data, err = load_json_strict(path)
    if err is not None:
        print(f"FAIL: cannot parse inventory {path}: {err}")
        return None
    if not isinstance(data, dict) or not isinstance(data.get("tests"), list) or not data["tests"]:
        print(f"FAIL: inventory {path} must be an object with a non-empty 'tests' list")
        return None
    # CA2-03 + QA01-R01C-B1: the supported schema version is exactly one; v2
    # lacked the exact invocation contract and the required selected-case plan,
    # v3 lacked the B1 identity schema (exact single phase label, typed
    # fixture/real-artifact roles, parent executable consistency).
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
        # QA01-R01C-B1 (B-11c): the explicit entry must run the SAME executable
        # as its parent suite — the exact parent executable. An explicit entry
        # pointing at a different binary is a substituted dispatch, rejected.
        if required[name]["executable"] != parent["executable"]:
            problems.append(f"inventory entry {name!r}: executable "
                            f"{required[name]['executable']!r} differs from parent suite "
                            f"{parent_name!r}'s executable {parent['executable']!r} (the exact "
                            f"parent executable is required — B-11c)")

    if problems:
        fail(problems)
        return None
    return required


# ---------------------------------------------------------------------------
# Registry (strict json-v1 parsing — CA2-03)
# ---------------------------------------------------------------------------

def load_registry(args, tool_id=None):
    """Returns (registry, None) or (None, None) on an explicit failure.
    Duplicate registry names, malformed/nameless records, malformed commands
    and duplicate property keys fail closed (C-01 / CA2-03). When `tool_id`
    is given (a dict), the live enumeration path records the OBSERVED identity
    of the ctest tool actually used (QA01-R01C-B1 / C-06: exact configured
    tool identity — resolved path + sha256 of the actual file)."""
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
        # QA01-R01C-B1 (C-06 / B-11b): record the identity of the ACTUAL
        # enumeration tool (fail closed if it cannot be verified).
        if tool_id is not None:
            ident, err = verify_file_identity(ctest, "ctest enumeration tool")
            if err is not None:
                print(f"FAIL: cannot record the ctest enumeration tool identity: {err}")
                return None, None
            tool_id["ctest"] = ident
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


def validate_invocation(name, spec, reg_entry, ctx, problems, notes, identities):
    """CA2-01: exact per-entry invocation binding — the registry command must
    equal the approved template EXACTLY (nothing informational-only, nothing
    partial). Native: [$TESTS_DIR/<executable><platform suffix>] + the derived
    argv tail. Python: [<python interpreter role>, $SOURCE_DIR/<script>] + the
    exact declared argv tail. A Python-missing BLOCKED stub is recognized and
    reported as explicitly NON-QUALIFYING (the stub fails at run time —
    R01-04).

    QA01-R01C-B1 (C-06 / B-11b): once the template binds, the OBSERVED file
    identity of the ACTUAL invoked components is verified and recorded in
    `identities` — the interpreter (role applied to the RESOLVED basename; the
    resolved identity recorded per the documented symlink policy), the script
    and the native executable (regular file, readable, sha256, resolved path
    under the approved root). A same-basename alternate is recorded here and
    rejected under --strict with identity pins; a missing/unreadable/escaped
    component fails closed in every mode."""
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
            # QA01-R01C-B1: the nonqualifying state is recorded in the
            # normalized plan (the stub's command files are NOT identity-
            # verified — their absence is the documented stub condition;
            # --strict rejects the entry outright).
            identities[name] = {
                "nonqualifying": ("blocked stub (Python3 missing at configure time) — the "
                                  "stub fails at run time; NON-QUALIFYING"),
                "command": list(command),
            }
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
        # QA01-R01C-B1 (B-11b): the ACTUAL interpreter identity — the role
        # check above matches the CONFIGURED basename; a symlinked alternate
        # must also satisfy the role on its RESOLVED basename, and the resolved
        # identity + sha256 of the actual bytes are recorded (strict mode
        # compares them against the committed identity pins: a same-basename
        # alternate elsewhere fails the pin).
        ident, err = verify_file_identity(command[0], f"test {name!r}: interpreter")
        if err is not None:
            problems.append(err)
            return
        resolved_base = os.path.basename(ident["resolved_path"])
        if not PYTHON_INTERPRETER_RE.match(resolved_base):
            problems.append(f"test {name!r}: interpreter {command[0]!r} resolves to "
                            f"{ident['resolved_path']!r}, whose basename is not a Python "
                            f"interpreter (the role check applies to the RESOLVED basename — a "
                            f"symlinked alternate fails closed — B-11b)")
            return
        s_ident, err = verify_file_identity(command[1], f"test {name!r}: script",
                                            expect_under=ctx.source_dir)
        if err is not None:
            problems.append(err)
            return
        identities[name] = {"interpreter": ident, "script": s_ident,
                            "nonqualifying": None}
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
        # QA01-R01C-B1 (B-11b): the ACTUAL native executable identity — regular
        # file, readable, sha256 of the actual bytes, resolved path recorded
        # (must stay under the approved tests directory; the template binding
        # above already pins the resolved path — this is defense in depth plus
        # the immutable-snapshot binding for the normalized plan).
        ident, err = verify_file_identity(command[0], f"test {name!r}: executable",
                                          expect_under=ctx.tests_dir)
        if err is not None:
            problems.append(err)
            return
        identities[name] = {"executable": ident, "nonqualifying": None}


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
# Actual shared-source plan export binding (QA01-R01C-B1 / B-11c)
# ---------------------------------------------------------------------------

def load_plan_export(path):
    """Load + validate the actual shared-source case plan export
    (qa01_dispatch_host_test --export-plan — the SINGLE SOURCE the executables
    dispatch). Returns the export dict or None (failures are printed)."""
    data, err = load_json_strict(path)
    if err is not None:
        print(f"FAIL: cannot parse the plan export {path}: {err}")
        return None
    if not isinstance(data, dict) or data.get("version") != 1:
        print(f"FAIL: plan export {path} must be a version-1 object (qa01_dispatch_host_test "
              f"--export-plan)")
        return None
    plans = data.get("plans")
    if not isinstance(plans, dict) or not plans:
        print(f"FAIL: plan export {path} carries no non-empty 'plans' object")
        return None
    for key, table in plans.items():
        if not isinstance(table, list) or not table:
            print(f"FAIL: plan export {path}: plan {key!r} must be a non-empty list")
            return None
        names = set()
        for rec in table:
            if (not isinstance(rec, dict) or not isinstance(rec.get("name"), str)
                    or not rec["name"] or rec.get("phase") not in PHASE_LABELS
                    or not isinstance(rec.get("default_eligible"), bool)):
                print(f"FAIL: plan export {path}: malformed plan record in {key!r}: {rec!r}")
                return None
            if rec["name"] in names:
                print(f"FAIL: plan export {path}: DUPLICATE subcase name {rec['name']!r} in "
                      f"plan {key!r}")
                return None
            names.add(rec["name"])
    return data


def bind_plan_export(required, export, problems):
    """QA01-R01C-B1 (B-11c): bind the approved inventory's dispatcher entries
    against the ACTUAL shared-source case plan (the export). For every exported
    plan key naming an inventory entry: the inventory's subcase name/phase set
    must equal the export EXACTLY, and selected_subcases must equal the
    export's default-eligible set EXACTLY — no stale, shortened or altered
    selection, no missing/extra subcase. A jointly changed registry+inventory
    still fails here: the export is the independently approved expectation
    (bound to the actual C++ single source), not the candidate tree."""
    for key in sorted(export["plans"]):
        table = export["plans"][key]
        spec = required.get(key)
        if spec is None:
            problems.append(f"plan export carries plan {key!r} but the inventory has no entry "
                            f"named {key!r} (the actual shared-source plan is not represented "
                            f"in the approved inventory — B-11c)")
            continue
        if spec["subcase"] is not None:
            problems.append(f"inventory entry {key!r} is an explicit mapping entry but the "
                            f"actual shared-source plan exports it as a dispatcher suite "
                            f"(B-11c)")
            continue
        if not spec["subcase_phases"]:
            problems.append(f"inventory entry {key!r} declares no subcases but the actual "
                            f"shared-source plan exports {len(table)} for it (B-11c)")
            continue
        want_phases = {rec["name"]: rec["phase"] for rec in table}
        want_default = sorted(rec["name"] for rec in table if rec["default_eligible"])
        got_phases = dict(spec["subcase_phases"])
        if got_phases != want_phases:
            detail = []
            missing = sorted(set(want_phases) - set(got_phases))
            extra = sorted(set(got_phases) - set(want_phases))
            altered = sorted(n for n in set(got_phases) & set(want_phases)
                             if got_phases[n] != want_phases[n])
            if missing:
                detail.append(f"inventory is MISSING subcase(s) {missing} (stale/shortened "
                              f"case set)")
            if extra:
                detail.append(f"inventory carries UNDECLARED subcase(s) {extra}")
            if altered:
                detail.append(f"inventory phase(s) ALTERED vs the actual plan: {altered}")
            problems.append(f"inventory entry {key!r}: subcase set does not match the actual "
                            f"shared-source plan export — " + "; ".join(detail) +
                            " (B-11c)")
            continue
        if sorted(spec["selected_subcases"]) != want_default:
            problems.append(f"inventory entry {key!r}: selected_subcases "
                            f"{sorted(spec['selected_subcases'])!r} != the actual "
                            f"default-eligible set {want_default!r} from the shared-source "
                            f"plan export (a stale, shortened or jointly altered selection "
                            f"fails closed — B-11c)")


# ---------------------------------------------------------------------------
# Normalized expected execution plan v4 (CA2-03 + QA01-R01C-B1 identity)
# ---------------------------------------------------------------------------

def dump_plan(required, ctx, out_path, registry, identities, inventory_path,
              ctest_ident, meta):
    """Write the NORMALIZED expected execution plan v4 (QA01-R01C-B1).

    The dump preserves — per entry — the EXPECTED invocation (the approved
    argv template with placeholders resolved) AND the OBSERVED invocation
    (the exact absolute registry command, cwd, properties, the verified file
    identities of the actual invoked components, and the explicit
    NON-QUALIFYING state of a blocked stub). Top-level integrity bindings
    (entry_count + inventory_sha256 + content_sha256) make a truncated,
    shortened or altered dump detectable by --verify-plan: no caller-truncated
    set can pass re-verification. C-B consumes this file as the approved
    expectation bound to an immutable snapshot; nothing here claims a test
    RAN."""
    entries = []
    for name in sorted(required):
        e = required[name]
        if e["executable"].startswith("python:"):
            args = resolve_args(e["args"], name, ctx, []) or e["args"]
            expected_argv = (
                ["<python interpreter>",
                 os.path.join(str(ctx.source_dir), e["executable"][len("python:"):])]
                + list(args))
        else:
            args = ["--subcase", e["subcase"]] if e["subcase"] is not None else []
            tests_dir = str(ctx.tests_dir) if ctx.tests_dir is not None else "$TESTS_DIR"
            expected_argv = (
                [os.path.join(tests_dir, e["executable"] + ctx.exe_suffix)] + list(args))
        reg_e = registry.get(name)
        ident = identities.get(name) or {}
        entries.append({
            "name": name,
            "phase": e["phase"],
            "labels": sorted(e["labels"]),
            "kind": e["kind"],
            "executable": e["executable"],
            "expected": {"argv_template": expected_argv, "cwd_template": "$TESTS_DIR"},
            "observed": {
                "command": list(reg_e["command"]) if reg_e else None,
                "cwd": (reg_e["properties"].get("WORKING_DIRECTORY") if reg_e else None),
                "properties": dict(reg_e["properties"]) if reg_e else None,
                "identity": {k: ident[k] for k in ("executable", "interpreter", "script")
                             if k in ident},
                "nonqualifying": ident.get("nonqualifying"),
            },
            "args": args,
            "selected_subcases": e["selected_subcases"],
            "subcase": e["subcase"],
            "skip_return_code": e["skip_return_code"],
        })
    doc = {
        "version": INVENTORY_VERSION,
        "task": "QA01-R01C-B1",
        "description": (
            "Normalized expected execution plan v4 validated against the live CTest "
            "registry, with the EXPECTED vs OBSERVED invocation identities of the actual "
            "invoked components (QA01-R01C-B1 / C-06 / B-11b). Consumed by the "
            "QA01-R01C-B runner as the approved expectation bound to an immutable snapshot "
            "(--verify-plan re-checks integrity + every recorded file identity); not a "
            "record of executed tests."),
        "entry_count": len(entries),
        "inventory_path": str(inventory_path),
        "inventory_sha256": sha256_file(inventory_path),
        "content_sha256": canonical_json_sha256(entries),
        "registry_source": meta.get("registry_source"),
        "enumeration_tool": ctest_ident,
        "identity_pins": meta.get("identity_pins"),
        "strict": bool(meta.get("strict")),
        "plan_export": meta.get("plan_export"),
        "tests": entries,
    }
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, sort_keys=True)
            f.write("\n")
    except OSError as exc:
        fail([f"cannot write the normalized plan to {out_path}: {exc}"])
        sys.exit(1)


def verify_plan(path):
    """QA01-R01C-B1: re-verify a previously written normalized plan (the
    B2 pre-execution binding primitive). Fails closed on:
      * an incomplete/truncated/altered dump (JSON parse, entry_count and the
        content_sha256 integrity binding — no caller-truncated set),
      * a replaced or mutated artifact (every recorded identity is
        re-verified: the configured path must still resolve to a regular file
        whose resolved path and sha256 match the plan's recorded snapshot).
    """
    doc, err = load_json_strict(path)
    if err is not None:
        return fail([f"cannot parse the normalized plan {path}: {err} (an incomplete/"
                     f"truncated dump is an explicit failure — QA01-R01C-B1)"])
    if not isinstance(doc, dict) or doc.get("version") != INVENTORY_VERSION:
        return fail([f"normalized plan {path}: unsupported version {doc.get('version')!r} "
                     f"(supported: {INVENTORY_VERSION})"])
    tests = doc.get("tests")
    if not isinstance(tests, list):
        return fail([f"normalized plan {path}: 'tests' must be a list"])
    problems = []
    if doc.get("entry_count") != len(tests):
        problems.append(f"normalized plan {path}: entry_count {doc.get('entry_count')!r} != "
                        f"the {len(tests)} entries actually present (an incomplete/truncated "
                        f"dump fails closed — no caller-truncated set)")
    if canonical_json_sha256(tests) != doc.get("content_sha256"):
        problems.append(f"normalized plan {path}: content integrity mismatch — the recorded "
                        f"content_sha256 does not match the plan content (the dump was "
                        f"altered or truncated — QA01-R01C-B1)")
    for t in tests:
        if not isinstance(t, dict) or not isinstance(t.get("name"), str):
            problems.append(f"normalized plan {path}: malformed test record {t!r}")
            continue
        name = t["name"]
        obs = t.get("observed") or {}
        ident = obs.get("identity") or {}
        for what in ("executable", "interpreter", "script"):
            rec = ident.get(what)
            if rec is None:
                continue
            if not isinstance(rec, dict) or not isinstance(rec.get("path"), str):
                problems.append(f"plan entry {name!r}: malformed {what} identity record "
                                f"{rec!r}")
                continue
            cur, err = verify_file_identity(rec["path"], f"plan entry {name!r}: {what}")
            if err is not None:
                problems.append(f"plan re-verification: {err}")
                continue
            if cur["sha256"] != rec.get("sha256"):
                problems.append(f"plan entry {name!r}: {what} {rec['path']!r} sha256 is now "
                                f"{cur['sha256']}, the plan recorded {rec.get('sha256')!r} "
                                f"(artifact replaced/mutated since the plan was verified — "
                                f"QA01-R01C-B1)")
            elif cur["resolved_path"] != rec.get("resolved_path"):
                problems.append(f"plan entry {name!r}: {what} {rec['path']!r} now resolves to "
                                f"{cur['resolved_path']!r}, the plan recorded "
                                f"{rec.get('resolved_path')!r} (symlink retargeted since the "
                                f"plan was verified — QA01-R01C-B1)")
    if problems:
        return fail(problems)
    print(f"PASS: normalized plan {path} re-verified — {len(tests)} entries, content "
          f"integrity binding intact, every recorded file identity still matches (no "
          f"replaced/mutated artifact, no truncated set)")
    return 0


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def compare_tool_pins(identities, tool_id, pins):
    """QA01-R01C-B1 (C-06 / B-11b): strict comparison of the OBSERVED tool
    identities against the committed identity pins. A same-basename alternate
    interpreter/cmake elsewhere (or a byte-mutated tool) fails here. Returns
    the problem list (empty = all recorded identities match the pins)."""
    problems = []
    tools = pins.get("qualification_host_tools") if isinstance(pins, dict) else None
    if not isinstance(tools, dict):
        return ["identity pins lack a 'qualification_host_tools' section — strict tool "
                "identity verification cannot run (fail closed)"]
    py_pin = tools.get("python_interpreter")
    if isinstance(py_pin, dict):
        for name in sorted(identities):
            ident = identities[name].get("interpreter")
            if ident is None:
                continue  # stub entries: rejected separately as NON-QUALIFYING
            for field, pin_field in (("path", "configured_path"),
                                     ("resolved_path", "resolved_path"),
                                     ("sha256", "sha256")):
                want = py_pin.get(pin_field)
                if ident.get(field) != want:
                    problems.append(
                        f"test {name!r}: interpreter {field} is {ident.get(field)!r}, the "
                        f"committed identity pin records {want!r} (a same-basename alternate "
                        f"or a mutated interpreter fails strict qualification — B-11b)")
    else:
        problems.append("identity pins lack a valid 'qualification_host_tools."
                        "python_interpreter' pin — strict interpreter identity cannot be "
                        "verified (fail closed)")
    ctest_pin = tools.get("ctest")
    ctest_ident = (tool_id or {}).get("ctest")
    if isinstance(ctest_pin, dict) and ctest_ident is not None:
        for field in ("resolved_path", "sha256"):
            want = ctest_pin.get(field)
            if ctest_ident.get(field) != want:
                problems.append(
                    f"enumeration tool ctest {field} is {ctest_ident.get(field)!r}, the "
                    f"committed identity pin records {want!r} (B-11b)")
    return problems


def run_check(args):
    build_dir = Path(args.build_dir).resolve() if args.build_dir else None
    tests_dir = (Path(args.tests_dir).resolve() if args.tests_dir
                 else (build_dir / "tests" if build_dir is not None else None))
    source_dir = Path(args.inventory).resolve().parent
    ctx = CheckContext(build_dir, tests_dir, source_dir)

    required = load_inventory(args.inventory)
    if required is None:
        return 1
    tool_id = {}
    registry, _ = load_registry(args, tool_id)
    if registry is None:
        return 1

    problems = []
    notes = []
    identities = {}
    for name in sorted(required):
        if name not in registry:
            problems.append(
                f"required test {name!r} is MISSING from the CTest registry "
                f"(silent disappearance is forbidden — R01-04)")
            continue
        validate_invocation(name, required[name], registry[name], ctx, problems, notes,
                            identities)
        validate_properties(name, required[name], registry[name], ctx, problems)

    # QA01-R01C-B1 (B-11c): bind the dispatcher entries against the ACTUAL
    # shared-source case plan export (when provided) — the independently
    # approved expectation a jointly changed registry+inventory cannot match.
    plan_export_meta = None
    if args.plan_export:
        export = load_plan_export(args.plan_export)
        if export is None:
            return 1
        bind_plan_export(required, export, problems)
        try:
            plan_export_meta = {"path": str(args.plan_export),
                                "sha256": sha256_file(args.plan_export)}
        except OSError as exc:
            problems.append(f"cannot hash the plan export {args.plan_export}: {exc}")

    # QA01-R01C-B1 (C-06 / B-11b): strict qualification — NON-QUALIFYING
    # blocked stubs are rejected outright and the observed tool identities are
    # compared against the committed identity pins. (B2 consumes this mode;
    # the B1 diagnostic runner stays non-strict.)
    if args.strict:
        for name in sorted(identities):
            nq = identities[name].get("nonqualifying")
            if nq:
                problems.append(f"test {name!r} is NON-QUALIFYING ({nq}) — strict "
                                f"qualification rejects stubs (a diagnostic stub is never a "
                                f"qualifying execution — QA01-R01C-B1)")
        if args.identity_pins:
            try:
                pins, pins_err = load_json_strict(args.identity_pins)
            except Exception as exc:  # backstop — controlled, never a traceback
                pins, pins_err = None, repr(exc)
            if pins_err is not None:
                problems.append(f"cannot read the identity pins {args.identity_pins}: "
                                f"{pins_err} (--strict with --identity-pins requires "
                                f"readable pins)")
            else:
                problems.extend(compare_tool_pins(identities, tool_id, pins))
        elif any(identities[n].get("interpreter") for n in identities):
            problems.append("--strict requires --identity-pins (the exact configured tool "
                            "identity must be compared against the committed pins — a "
                            "same-basename alternate must never pass strict qualification; "
                            "QA01-R01C-B1)")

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
        meta = {
            "registry_source": ("--registry-json " + str(args.registry_json)
                                if args.registry_json else "live ctest enumeration"),
            "identity_pins": args.identity_pins,
            "strict": bool(args.strict),
            "plan_export": plan_export_meta,
        }
        dump_plan(required, ctx, args.dump_plan, registry, identities, args.inventory,
                  tool_id.get("ctest"), meta)

    pre = sum(1 for n in required if "PRE_LIVE" in registry[n]["labels"])
    final = sum(1 for n in required if "FINAL_LIVE" in registry[n]["labels"])
    print(f"PASS: CTest registry matches the required-test inventory "
          f"({len(required)} tests: {pre} PRE_LIVE, {final} FINAL_LIVE; exact names, labels, "
          f"invocation templates, phases, selected-case plans, observed file identities and "
          f"the closed property allow-list verified)")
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
                        help="write the normalized expected execution plan v4 (post-validation, "
                             "placeholders resolved, EXPECTED vs OBSERVED identities, "
                             "nonqualifying state, integrity bindings) to this path for the "
                             "C-B runner (QA01-R01C-A-R02 / CA2-03 + QA01-R01C-B1)")
    parser.add_argument("--strict", action="store_true",
                        help="QA01-R01C-B1: strict qualification — NON-QUALIFYING blocked "
                             "stubs are rejected outright and (with --identity-pins) the "
                             "observed interpreter/enumeration-tool identities must match "
                             "the committed pins exactly (B2 consumes this; the B1 "
                             "diagnostic runner stays non-strict)")
    parser.add_argument("--identity-pins", default=None,
                        help="identity pins file (tests/qa01_b1_identity_pins.json); with "
                             "--strict, the exact configured interpreter + enumeration tool "
                             "identities are compared against the pins (a same-basename "
                             "alternate fails closed)")
    parser.add_argument("--plan-export", default=None,
                        help="QA01-R01C-B1 (B-11c): the actual shared-source case plan "
                             "export (qa01_dispatch_host_test --export-plan); the "
                             "inventory's dispatcher entries are bound against it exactly "
                             "(no stale/shortened/altered case sets)")
    parser.add_argument("--verify-plan", default=None,
                        help="re-verify a previously written normalized plan: integrity "
                             "bindings (entry_count + content_sha256) + every recorded file "
                             "identity (rejects incomplete/truncated dumps and replaced or "
                             "mutated artifacts)")
    args = parser.parse_args(argv)

    if args.verify_plan:
        try:
            return verify_plan(args.verify_plan)
        except Exception as exc:  # backstop: NEVER a traceback (CA2-03)
            print(f"FAIL: controlled rejection — unexpected internal error while verifying "
                  f"the normalized plan: {exc!r}")
            return 1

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