#!/usr/bin/env python3
"""QA01: positive/negative host tests for tests/qa01_inventory_check.py.

Black-box by construction: every case writes a synthetic v3 inventory and a
synthetic captured registry (ctest --show-only=json-v1 shape) to a temp dir,
runs the checker as a subprocess, and asserts the EXACT exit status (0 pass /
1 controlled validation failure — never a generic non-zero acceptance) plus an
explicit diagnostic and the ABSENCE of any Python traceback (QA01-R01C-A-R02 /
CA2-03). The checker's internals are never imported.

Coverage (QA01-R01C-A-R02 / CA2-01..03 extends the R01C-A set):
  positive: a consistent v3 synthetic pair (native + python + blocked-stub
            shapes); the normalized-plan dump preserves selected_subcases and
            the resolved argv; the repository's real inventory must parse and
            be internally valid.
  negative (CA2-01 exact invocation templates): default --help /
            --list-subcases / extra args; explicit trailing / duplicate /
            wrong args; wrong executable basename; same-basename executable
            in a different directory; non-Python executable carrying the
            expected script name; wrong script; same-basename script in a
            different directory; wrong python args; missing executable.
  negative (CA2-02 closed property allow-list): WILL_FAIL,
            PASS_REGULAR_EXPRESSION, SKIP_REGULAR_EXPRESSION, ENVIRONMENT,
            ENVIRONMENT_MODIFICATION, FIXTURES_SETUP/CLEANUP/REQUIRED,
            DEPENDS, DISABLED, unknown properties; unexpected skip on
            PRE_LIVE; altered skip codes (1/2) even when the inventory
            agrees; missing/altered WORKING_DIRECTORY; skip declared-but-
            missing.
  negative (CA2-03 strict schema): unsupported/missing/string versions;
            empty/duplicate entry names; empty/duplicate/missing
            selected_subcases; invalid nested types; duplicate JSON keys
            (inventory AND registry); duplicate property keys; nameless /
            malformed registry records; malformed commands; missing parent /
            undeclared subcase / contradictory phase in the explicit
            parent/explicit mapping; native entries declaring args; python
            entries missing args; explicit entries declaring subcases.
  negative (R01-04/C-01 carried): required test missing; unclassified
            registry test; label mismatches in both directions; phase/label
            inconsistency; malformed/empty inventory/registry; duplicate
            registry names.

Stdlib only, no model file opened. Run:

    python tests/qa01_inventory_check_selftest.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved.
"""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "qa01_inventory_check.py"
REPO_INVENTORY = Path(__file__).resolve().parent / "qa01_test_inventory.json"

CASES_RUN = 0
CASES_FAILED = 0

EXE_SUFFIX = ".exe" if os.name == "nt" else ""


class Ctx:
    """The synthetic path context every case is built against: the checker is
    invoked with --build-dir <td>/build --tests-dir <td>/build/tests and the
    inventory at <td>/src/inventory.json, so $BUILD_DIR / $TESTS_DIR /
    $SOURCE_DIR resolve exactly like the real registered commands."""

    def __init__(self, td):
        self.td = td
        self.build = str(Path(td) / "build")
        self.tests = str(Path(td) / "build" / "tests")
        self.source = str(Path(td) / "src")
        self.suffix = EXE_SUFFIX

    def exe(self, name):
        """The exact expected native command[0] for an inventory executable."""
        return str(Path(self.tests) / (name + self.suffix))

    def script(self, name):
        """The exact expected python script path ($SOURCE_DIR/<name>)."""
        return str(Path(self.source) / name)

    def other_exe(self, name):
        """A same-basename executable in a DIFFERENT directory (must be
        rejected — CA2-01)."""
        return str(Path(self.td) / "elsewhere" / (name + self.suffix))


def run_case(ctx, inventory_text, registry, dump_to=None):
    inv = Path(ctx.source) / "inventory.json"
    inv.parent.mkdir(parents=True, exist_ok=True)
    inv.write_text(inventory_text, encoding="utf-8")
    reg = Path(ctx.td) / "registry.json"
    reg.write_text(registry if isinstance(registry, str) else json.dumps(registry),
                   encoding="utf-8")
    cmd = [sys.executable, str(CHECKER),
           "--inventory", str(inv), "--registry-json", str(reg),
           "--build-dir", ctx.build, "--tests-dir", ctx.tests]
    if dump_to is not None:
        cmd += ["--dump-plan", str(dump_to)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    return proc.returncode, proc.stdout + proc.stderr


def case(name, builders, expect_pass, expect_substr=None, dump_assert=None):
    """One black-box case. builders: callable(ctx) -> (inventory_text,
    registry). EXACT exit status: 0 for a pass, 1 for a controlled validation
    failure (never a generic non-zero acceptance), and NO traceback anywhere
    (CA2-03). dump_assert: callable(dump_path, output) -> bool for the
    --dump-plan cases."""
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    with tempfile.TemporaryDirectory() as td:
        ctx = Ctx(td)
        inventory_text, registry = builders(ctx)
        dump_to = str(Path(td) / "plan.json") if dump_assert is not None else None
        rc, out = run_case(ctx, inventory_text, registry, dump_to=dump_to)
        ok = (rc == 0) if expect_pass else (rc == 1)
        if ok and not expect_pass and "Traceback" in out:
            ok = False  # controlled failure required — never a traceback
        if ok and expect_substr is not None:
            ok = expect_substr in out
        if ok and dump_assert is not None:
            ok = dump_assert(dump_to, out)
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected_pass={expect_pass} "
              f"expect_substr={expect_substr!r}\n--- output ---\n{out}\n--------------")
    else:
        print(f"ok   case {name!r}")


# ---------------------------------------------------------------------------
# Synthetic inventory / registry builders (v3 shapes)
# ---------------------------------------------------------------------------

def inv_doc(*entries, version=3):
    return json.dumps({"version": version, "tests": list(entries)})


def entry(name, phase, executable, *, kind="ctest", labels=None, subcases=None,
          selected=None, subcase=None, skip=None, args=None):
    e = {"name": name, "kind": kind, "executable": executable, "phase": phase,
         "labels": list(labels) if labels is not None else [phase]}
    if subcases is not None:
        e["subcases"] = subcases
    if subcase is not None:
        e["subcase"] = subcase
    if selected is not None:
        e["selected_subcases"] = selected
    if skip is not None:
        e["skip_return_code"] = skip
    if args is not None:
        e["args"] = args
    return e


def dispatcher_entry(name, ctx, executable="test_suite_a", selected=("case_1",),
                     subcases=None):
    """A PRE_LIVE dispatcher suite entry with one PRE_LIVE + one FINAL_LIVE
    declared subcase (the FINAL_LIVE one is never selected)."""
    if subcases is None:
        subcases = [{"name": "case_1", "phase": "PRE_LIVE"},
                    {"name": "live_case", "phase": "FINAL_LIVE"}]
    return entry(name, "PRE_LIVE", executable, subcases=subcases,
                 selected=list(selected))


def explicit_entry(name, ctx, *, subcase="live_case", phase="FINAL_LIVE",
                   executable="test_suite_a", skip=3):
    return entry(name, phase, executable, subcase=subcase, selected=[subcase],
                 skip=skip)


def reg_test(name, phase, command, ctx, *, wd=None, extra_props=None, skip=None,
             labels=None):
    """One synthetic ctest --show-only=json-v1 test entry with the approved
    property set (LABELS + verified WORKING_DIRECTORY)."""
    props = [{"name": "LABELS",
              "value": list(labels) if labels is not None else [phase]}]
    props.append({"name": "WORKING_DIRECTORY",
                  "value": wd if wd is not None else ctx.tests})
    if skip is not None:
        props.append({"name": "SKIP_RETURN_CODE", "value": skip})
    for k, v in (extra_props or {}).items():
        props.append({"name": k, "value": v})
    return {"name": name, "command": list(command), "properties": props}


def reg(*tests):
    return {"tests": list(tests)}


def consistent_pair(ctx):
    """The positive v3 pair: a dispatcher suite entry + its explicit FINAL_LIVE
    subcase entry, both bound exactly. The explicit entry's name is
    <parent>.<subcase> (the exact parent/explicit mapping the checker
    validates — CA2-03)."""
    inventory = inv_doc(
        dispatcher_entry("suite_a", ctx),
        explicit_entry("suite_a.live_case", ctx))
    registry = reg(
        reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx),
        reg_test("suite_a.live_case", "FINAL_LIVE",
                 [ctx.exe("test_suite_a"), "--subcase", "live_case"], ctx, skip=3))
    return inventory, registry


def python_case(ctx, *, interpreter=None, script="qa01_demo_selftest.py",
                args=("--tests-dir", "$TESTS_DIR", "--generator",
                      "$SOURCE_DIR/qa01_demo_generator.py"),
                command_tail=None, executable=None):
    """A python entry + its registry command. command_tail overrides the
    actual argv tail (for the wrong-args negative); interpreter overrides the
    actual interpreter (for the non-Python-executable negative)."""
    inventory = inv_doc(entry(
        "qa01_demo_selftest", "PRE_LIVE",
        executable if executable is not None else f"python:{script}",
        args=list(args), selected=["qa01_demo_selftest"]))
    interp = interpreter if interpreter is not None else sys.executable
    if command_tail is None:
        command_tail = [interp, ctx.script(script)]
        for a in args:
            command_tail.append(a.replace("$TESTS_DIR", ctx.tests)
                                .replace("$SOURCE_DIR", ctx.source)
                                .replace("$BUILD_DIR", ctx.build))
    else:
        command_tail = [interp] + list(command_tail)
    registry = reg(reg_test("qa01_demo_selftest", "PRE_LIVE", command_tail, ctx))
    return inventory, registry


def main():
    global CASES_RUN, CASES_FAILED

    # === positive cases ======================================================
    case("consistent pair (v3)", consistent_pair, True, expect_substr="PASS")

    case("python entry binds interpreter role + exact script + args",
         python_case, True, expect_substr="PASS")

    # The Python-missing BLOCKED stub shape is recognized but explicitly
    # NON-QUALIFYING (the stub fails at run time — R01-04).
    def blocked_stub(ctx):
        inventory = inv_doc(entry(
            "qa01_demo_selftest", "PRE_LIVE", "python:qa01_demo_selftest.py",
            args=[], selected=["qa01_demo_selftest"]))
        stub_command = [str(Path(ctx.td) / "bin" / "cmake"),
                        "-DQA01_BLOCKED_TEST=qa01_demo_selftest",
                        "-P", ctx.script("qa01_blocked_test.cmake")]
        return inventory, reg(reg_test("qa01_demo_selftest", "PRE_LIVE",
                                       stub_command, ctx))
    case("blocked stub shape accepted as NON-QUALIFYING", blocked_stub, True,
         expect_substr="NON-QUALIFYING")

    # The normalized plan dump preserves the selected-case plan + resolved
    # argv for the C-B runner (CA2-03).
    def dump_plan_assert(dump_path, out):
        try:
            doc = json.loads(Path(dump_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        tests = {t["name"]: t for t in doc.get("tests", [])}
        a = tests.get("suite_a")
        live = tests.get("suite_a.live_case")
        return (a is not None and live is not None
                and a["selected_subcases"] == ["case_1"]
                and a["args"] == []
                and a["phase"] == "PRE_LIVE"
                and live["selected_subcases"] == ["live_case"]
                and live["subcase"] == "live_case"
                and live["skip_return_code"] == 3)
    case("normalized plan dump preserves selected_subcases + resolved argv",
         consistent_pair, True, expect_substr="PASS", dump_assert=dump_plan_assert)

    def dump_plan_python_assert(dump_path, out):
        try:
            doc = json.loads(Path(dump_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        tests = {t["name"]: t for t in doc.get("tests", [])}
        t = tests.get("qa01_demo_selftest")
        return (t is not None and t["selected_subcases"] == ["qa01_demo_selftest"]
                and t["executable"] == "python:qa01_demo_selftest.py")
    case("normalized plan dump for a python entry", python_case, True,
         expect_substr="PASS", dump_assert=dump_plan_python_assert)

    # === negative: CA2-01 exact invocation templates ========================
    def with_default_extra(ctx, extra):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][0]["command"] = [ctx.exe("test_suite_a")] + list(extra)
        return inventory, registry
    case("default entry carrying --help is refused",
         lambda ctx: with_default_extra(ctx, ["--help"]), False,
         expect_substr="argument tail mismatch")
    case("default entry carrying --list-subcases is refused",
         lambda ctx: with_default_extra(ctx, ["--list-subcases"]), False,
         expect_substr="argument tail mismatch")
    case("default entry carrying extra args is refused",
         lambda ctx: with_default_extra(ctx, ["--verbose"]), False,
         expect_substr="argument tail mismatch")

    def with_explicit_tail(ctx, tail):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][1]["command"] = [ctx.exe("test_suite_a")] + list(tail)
        return inventory, registry
    case("explicit entry with trailing args is refused",
         lambda ctx: with_explicit_tail(ctx, ["--subcase", "live_case", "extra"]), False,
         expect_substr="argument tail mismatch")
    case("explicit entry with duplicate --subcase is refused",
         lambda ctx: with_explicit_tail(ctx, ["--subcase", "live_case", "--subcase", "live_case"]),
         False, expect_substr="argument tail mismatch")
    case("explicit entry with wrong subcase name is refused",
         lambda ctx: with_explicit_tail(ctx, ["--subcase", "case_1"]), False,
         expect_substr="argument tail mismatch")
    case("explicit entry without --subcase is refused",
         lambda ctx: with_explicit_tail(ctx, []), False,
         expect_substr="argument tail mismatch")

    case("wrong executable basename is refused",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE",
                                   [ctx.exe("test_other_suite")], ctx))),
         False, expect_substr="does not bind to the inventory executable")

    def same_basename_other_dir(ctx):
        # Same basename, DIFFERENT directory — must be rejected (CA2-01).
        return (inv_doc(dispatcher_entry("suite_a", ctx)),
                reg(reg_test("suite_a", "PRE_LIVE",
                             [ctx.other_exe("test_suite_a")], ctx)))
    case("same-basename executable in a different directory is refused",
         same_basename_other_dir, False,
         expect_substr="does not bind to the inventory executable")

    case("non-Python executable carrying the script name is refused",
         lambda ctx: python_case(ctx, interpreter=str(Path(ctx.td) / "bin" / "true")),
         False, expect_substr="not a Python interpreter")

    case("python entry with a wrong script is refused",
         lambda ctx: python_case(ctx, command_tail=[ctx.script("other_script.py")]),
         False, expect_substr="script position/path mismatch")

    def script_other_dir(ctx):
        # Same-basename script in a DIFFERENT directory — rejected (CA2-01).
        inventory, registry = python_case(ctx)
        registry["tests"][0]["command"][1] = str(Path(ctx.td) / "elsewhere" /
                                                 "qa01_demo_selftest.py")
        return inventory, registry
    case("python script in a different directory is refused",
         script_other_dir, False, expect_substr="script position/path mismatch")

    case("python entry with a wrong args tail is refused",
         lambda ctx: python_case(
             ctx, command_tail=[ctx.script("qa01_demo_selftest.py"),
                                "--tests-dir", "/somewhere/else"]),
         False, expect_substr="argument tail mismatch")

    case("missing executable declaration is refused",
         lambda ctx: (inv_doc({"name": "suite_a", "kind": "ctest", "phase": "PRE_LIVE",
                               "labels": ["PRE_LIVE"],
                               "subcases": [{"name": "case_1", "phase": "PRE_LIVE"}],
                               "selected_subcases": ["case_1"]}),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="'executable' is required")

    # === negative: CA2-02 closed property allow-list ========================
    def with_prop(ctx, prop_name, prop_value):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][0]["properties"].append({"name": prop_name, "value": prop_value})
        return inventory, registry
    case("WILL_FAIL is not on the allow-list",
         lambda ctx: with_prop(ctx, "WILL_FAIL", True), False,
         expect_substr="NOT on the approved allow-list")
    case("PASS_REGULAR_EXPRESSION is not on the allow-list",
         lambda ctx: with_prop(ctx, "PASS_REGULAR_EXPRESSION", ["EXPECTED_MARKER"]), False,
         expect_substr="NOT on the approved allow-list")
    case("SKIP_REGULAR_EXPRESSION is not on the allow-list",
         lambda ctx: with_prop(ctx, "SKIP_REGULAR_EXPRESSION", ["QA01-DEFERRED-LIVE"]), False,
         expect_substr="NOT on the approved allow-list")
    case("ENVIRONMENT is not on the allow-list",
         lambda ctx: with_prop(ctx, "ENVIRONMENT", ["X=1"]), False,
         expect_substr="NOT on the approved allow-list")
    case("ENVIRONMENT_MODIFICATION is not on the allow-list",
         lambda ctx: with_prop(ctx, "ENVIRONMENT_MODIFICATION", ["X=1"]), False,
         expect_substr="NOT on the approved allow-list")
    case("FIXTURES_SETUP is not on the allow-list",
         lambda ctx: with_prop(ctx, "FIXTURES_SETUP", ["fixture"]), False,
         expect_substr="NOT on the approved allow-list")
    case("FIXTURES_CLEANUP is not on the allow-list",
         lambda ctx: with_prop(ctx, "FIXTURES_CLEANUP", ["fixture"]), False,
         expect_substr="NOT on the approved allow-list")
    case("FIXTURES_REQUIRED is not on the allow-list",
         lambda ctx: with_prop(ctx, "FIXTURES_REQUIRED", ["fixture"]), False,
         expect_substr="NOT on the approved allow-list")
    case("DEPENDS is not on the allow-list",
         lambda ctx: with_prop(ctx, "DEPENDS", ["other"]), False,
         expect_substr="NOT on the approved allow-list")
    case("DISABLED is not on the allow-list",
         lambda ctx: with_prop(ctx, "DISABLED", True), False,
         expect_substr="NOT on the approved allow-list")
    case("unknown property is not on the allow-list",
         lambda ctx: with_prop(ctx, "SOME_UNAPPROVED_PROPERTY", "x"), False,
         expect_substr="NOT on the approved allow-list")

    # Unexpected skip on a PRE_LIVE entry — even though the inventory cannot
    # declare it (it must not), the registry-side skip fails closed.
    def pre_live_skip(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][0]["properties"].append({"name": "SKIP_RETURN_CODE", "value": 3})
        return inventory, registry
    case("SKIP_RETURN_CODE on a PRE_LIVE entry is refused", pre_live_skip, False,
         expect_substr="non-eligible entry")

    # Altered skip codes fail closed EVEN when the inventory agrees.
    def altered_skip_registry(ctx):
        inventory, registry = consistent_pair(ctx)
        for p in registry["tests"][1]["properties"]:
            if p["name"] == "SKIP_RETURN_CODE":
                p["value"] = 1
        return inventory, registry
    case("altered registry skip code 1 is refused even though the inventory says 3",
         altered_skip_registry, False, expect_substr="altered skip code")

    def altered_skip_inventory(ctx):
        inventory, registry = consistent_pair(ctx)
        doc = json.loads(inventory)
        doc["tests"][1]["skip_return_code"] = 2
        return json.dumps(doc), registry
    case("altered inventory skip code 2 is refused",
         altered_skip_inventory, False,
         expect_substr="must be exactly the reserved integer 3")

    def missing_working_directory(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][0]["properties"] = [
            p for p in registry["tests"][0]["properties"]
            if p["name"] != "WORKING_DIRECTORY"]
        return inventory, registry
    case("missing WORKING_DIRECTORY is refused", missing_working_directory, False,
         expect_substr="carries no WORKING_DIRECTORY")

    def wrong_working_directory(ctx):
        inventory, registry = consistent_pair(ctx)
        for p in registry["tests"][0]["properties"]:
            if p["name"] == "WORKING_DIRECTORY":
                p["value"] = str(Path(ctx.td) / "somewhere_else")
        return inventory, registry
    case("WORKING_DIRECTORY outside the verified tests dir is refused",
         wrong_working_directory, False,
         expect_substr="!= the expected tests directory")

    def skip_missing(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][1]["properties"] = [
            p for p in registry["tests"][1]["properties"] if p["name"] != "SKIP_RETURN_CODE"]
        return inventory, registry
    case("declared skip code missing from the registry is refused", skip_missing, False,
         expect_substr="carries no SKIP_RETURN_CODE")

    # === negative: CA2-03 strict schema =====================================
    case("unsupported inventory version 2 is refused",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx), version=2),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="unsupported inventory schema version")
    case("missing inventory version is refused",
         lambda ctx: (json.dumps({"tests": [dispatcher_entry("suite_a", ctx)]}),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="unsupported inventory schema version")
    case("string inventory version is refused",
         lambda ctx: (json.dumps({"version": "3",
                                  "tests": [dispatcher_entry("suite_a", ctx)]}),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="unsupported inventory schema version")

    case("duplicate entry names are refused",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx),
                              dispatcher_entry("suite_a", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="DUPLICATE entry name")

    case("empty entry name is refused",
         lambda ctx: (inv_doc(entry("", "PRE_LIVE", "test_suite_a")),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="has no name")

    case("empty selected_subcases is refused",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx, selected=())),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="'selected_subcases' is required")

    case("missing selected_subcases is refused",
         lambda ctx: (inv_doc({"name": "suite_a", "kind": "ctest", "phase": "PRE_LIVE",
                               "labels": ["PRE_LIVE"], "executable": "test_suite_a",
                               "subcases": [{"name": "case_1", "phase": "PRE_LIVE"}]}),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="'selected_subcases' is required")

    case("duplicate selected_subcases is refused",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx, selected=("case_1", "case_1"))),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="DUPLICATE names")

    case("missing kind is refused",
         lambda ctx: (inv_doc({"name": "suite_a", "phase": "PRE_LIVE",
                               "labels": ["PRE_LIVE"], "executable": "test_suite_a",
                               "subcases": [{"name": "case_1", "phase": "PRE_LIVE"}],
                               "selected_subcases": ["case_1"]}),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="'kind' is required")

    case("invalid nested type (labels as string) is refused without a traceback",
         lambda ctx: (inv_doc({"name": "suite_a", "kind": "ctest", "phase": "PRE_LIVE",
                               "labels": "PRE_LIVE", "executable": "test_suite_a"}),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="'labels' must be a non-empty list")

    case("invalid nested type (args as string) is refused without a traceback",
         lambda ctx: (inv_doc({"name": "qa01_demo_selftest", "kind": "ctest",
                               "phase": "PRE_LIVE", "labels": ["PRE_LIVE"],
                               "executable": "python:qa01_demo_selftest.py",
                               "args": "--selftest",
                               "selected_subcases": ["qa01_demo_selftest"]}),
                      reg(reg_test("qa01_demo_selftest", "PRE_LIVE",
                                   [sys.executable, ctx.script("qa01_demo_selftest.py"),
                                    "--selftest"], ctx))),
         False, expect_substr="'args' must be a list of strings")

    def duplicate_inventory_json_keys(ctx):
        return ('{"version": 3, "version": 2, "tests": []}',
                reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx)))
    case("duplicate JSON keys in the inventory are refused",
         duplicate_inventory_json_keys, False, expect_substr="duplicate JSON key")

    def duplicate_registry_json_keys(ctx):
        return (inv_doc(dispatcher_entry("suite_a", ctx)),
                '{"tests": [{"name": "suite_a", "name": "suite_b", '
                '"command": ["x"], "properties": []}]}')
    case("duplicate JSON keys in the registry are refused",
         duplicate_registry_json_keys, False, expect_substr="duplicate JSON key")

    def duplicate_property_keys(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][0]["properties"].append(
            {"name": "WORKING_DIRECTORY", "value": ctx.tests})
        return inventory, registry
    case("duplicate property keys are refused", duplicate_property_keys, False,
         expect_substr="DUPLICATE property key")

    def nameless_registry_record(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"].append({"name": "", "command": ["x"], "properties": []})
        return inventory, registry
    case("nameless registry record is refused (never silently dropped)",
         nameless_registry_record, False, expect_substr="malformed or nameless")

    def malformed_registry_record(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"].append("not-an-object")
        return inventory, registry
    case("malformed (non-object) registry record is refused",
         malformed_registry_record, False, expect_substr="malformed (not an object)")

    def malformed_command(ctx):
        inventory, registry = consistent_pair(ctx)
        registry["tests"][0]["command"] = "test_suite_a"
        return inventory, registry
    case("non-list command is refused", malformed_command, False,
         expect_substr="'command' must be a non-empty list")

    def native_with_args(ctx):
        e = dispatcher_entry("suite_a", ctx)
        e["args"] = ["--bogus"]
        return inv_doc(e), reg(reg_test("suite_a", "PRE_LIVE",
                                        [ctx.exe("test_suite_a")], ctx))
    case("native entry declaring args is refused (derived tail is the single source)",
         native_with_args, False, expect_substr="must NOT declare 'args'")

    def python_without_args(ctx):
        return (inv_doc(entry("qa01_demo_selftest", "PRE_LIVE",
                              "python:qa01_demo_selftest.py",
                              selected=["qa01_demo_selftest"])),
                reg(reg_test("qa01_demo_selftest", "PRE_LIVE",
                             [sys.executable, ctx.script("qa01_demo_selftest.py")], ctx)))
    case("python entry missing args is refused", python_without_args, False,
         expect_substr="must declare 'args'")

    def explicit_with_subcases(ctx):
        e = explicit_entry("suite_a.live_case", ctx)
        e["subcases"] = []
        return inv_doc(e), reg(reg_test("suite_a.live_case", "FINAL_LIVE",
                                        [ctx.exe("test_suite_a"), "--subcase", "live_case"],
                                        ctx, skip=3))
    case("explicit entry declaring subcases is refused", explicit_with_subcases, False,
         expect_substr="must not declare 'subcases'")

    def explicit_name_mismatch(ctx):
        e = explicit_entry("suite_a.wrong_name", ctx)  # subcase field says live_case
        return inv_doc(e), reg(reg_test("suite_a.wrong_name", "FINAL_LIVE",
                                        [ctx.exe("test_suite_a"), "--subcase", "live_case"],
                                        ctx, skip=3))
    case("explicit entry name/subcase mismatch is refused", explicit_name_mismatch, False,
         expect_substr="does not match its 'subcase' field")

    def explicit_no_parent(ctx):
        e = explicit_entry("orphan.live_case", ctx)
        return inv_doc(e), reg(reg_test("orphan.live_case", "FINAL_LIVE",
                                        [ctx.exe("test_suite_a"), "--subcase", "live_case"],
                                        ctx, skip=3))
    case("explicit entry without a parent suite is refused", explicit_no_parent, False,
         expect_substr="has no parent suite entry")

    def explicit_undeclared_subcase(ctx):
        # suite_a declares case_1/live_case only; the explicit entry claims a
        # subcase the parent does not declare (exact parent mapping — CA2-03).
        e = explicit_entry("suite_a.ghost_case", ctx, subcase="ghost_case")
        inventory = inv_doc(dispatcher_entry("suite_a", ctx), e)
        return inventory, reg(
            reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx),
            reg_test("suite_a.ghost_case", "FINAL_LIVE",
                     [ctx.exe("test_suite_a"), "--subcase", "ghost_case"], ctx, skip=3))
    case("explicit entry whose subcase the parent does not declare is refused",
         explicit_undeclared_subcase, False, expect_substr="does not declare subcase")

    def explicit_phase_contradiction(ctx):
        # suite_a declares live_case as FINAL_LIVE; the explicit entry claims
        # PRE_LIVE — a contradictory phase mapping (CA2-03).
        e = explicit_entry("suite_a.live_case", ctx, phase="PRE_LIVE", skip=None)
        inventory = inv_doc(dispatcher_entry("suite_a", ctx), e)
        return inventory, reg(
            reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx),
            reg_test("suite_a.live_case", "PRE_LIVE",
                     [ctx.exe("test_suite_a"), "--subcase", "live_case"], ctx))
    case("explicit entry contradicting the parent's subcase phase is refused",
         explicit_phase_contradiction, False, expect_substr="contradicts parent suite")

    # === negative: R01-04 / C-01 carried ====================================
    case("required test missing from the registry",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx),
                              dispatcher_entry("suite_b", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="'suite_b' is MISSING")

    case("unclassified registry test",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx),
                          reg_test("mystery", "PRE_LIVE", [ctx.exe("mystery")], ctx))),
         False, expect_substr="'mystery' is UNCLASSIFIED")

    case("registry dual label",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx,
                                   labels=["PRE_LIVE", "FINAL_LIVE"]))),
         False, expect_substr="UNDECLARED label")

    case("registry prefix label",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx,
                                   labels=["PRE_LIVE_EXTENDED"]))),
         False, expect_substr="label mismatch")

    case("inventory phase/label mismatch",
         lambda ctx: (inv_doc({"name": "suite_a", "kind": "ctest", "phase": "PRE_LIVE",
                               "labels": ["FINAL_LIVE"], "executable": "test_suite_a"}),
                      reg(reg_test("suite_a", "FINAL_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="does not match its phase label")

    case("inventory entry with two phase labels",
         lambda ctx: (inv_doc(entry("suite_a", "PRE_LIVE", "test_suite_a",
                                    labels=["PRE_LIVE", "FINAL_LIVE"])),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="exactly one phase label")

    case("malformed inventory JSON",
         lambda ctx: ("{not json",
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="cannot parse inventory")

    case("empty inventory",
         lambda ctx: (inv_doc(),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="non-empty 'tests' list")

    case("malformed registry JSON",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)), "{not json"),
         False, expect_substr="cannot parse registry JSON")

    case("empty registry",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)), {"tests": []}),
         False, expect_substr="'suite_a' is MISSING")

    case("duplicate registry names",
         lambda ctx: (inv_doc(dispatcher_entry("suite_a", ctx)),
                      reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx),
                          reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="DUPLICATE test name")

    case("selected FINAL_LIVE subcase (structural isolation)",
         lambda ctx: (inv_doc(entry(
             "suite_a", "PRE_LIVE", "test_suite_a",
             subcases=[{"name": "case_1", "phase": "PRE_LIVE"},
                       {"name": "case_live", "phase": "FINAL_LIVE"}],
             selected=["case_1", "case_live"])),
             reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="may never select a FINAL_LIVE subcase")

    case("selected subcase not declared",
         lambda ctx: (inv_doc(entry(
             "suite_a", "PRE_LIVE", "test_suite_a",
             subcases=[{"name": "case_1", "phase": "PRE_LIVE"}],
             selected=["ghost_case"])),
             reg(reg_test("suite_a", "PRE_LIVE", [ctx.exe("test_suite_a")], ctx))),
         False, expect_substr="is not a declared subcase")

    case("FINAL_LIVE explicit entry without the reserved skip code",
         lambda ctx: (inv_doc(entry("suite_a.live_case", "FINAL_LIVE", "test_suite_a",
                                    subcase="live_case", selected=["live_case"])),
                      reg(reg_test("suite_a.live_case", "FINAL_LIVE",
                                   [ctx.exe("test_suite_a"), "--subcase", "live_case"],
                                   ctx, skip=3))),
         False, expect_substr="must declare 'skip_return_code'")

    # === positive: the repository inventory must be internally valid ========
    CASES_RUN += 1
    with tempfile.TemporaryDirectory() as td:
        ctx = Ctx(td)
        text = REPO_INVENTORY.read_text(encoding="utf-8")
        rc, out = run_case(ctx, text, {"tests": []})
    # With an empty synthetic registry, every real required test is reported
    # missing; the inventory itself must parse and be internally valid (no
    # schema/internal errors) — EXACT rc=1, no traceback.
    ok = (rc == 1 and "MISSING" in out and "cannot parse inventory" not in out
          and "FAIL: inventory entry" not in out and "Traceback" not in out)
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