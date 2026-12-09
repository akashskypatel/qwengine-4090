#!/usr/bin/env python3
"""T00-R01 (R00-04): independent positive/negative host tests for
tests/t00_manifest_check.py.

Black-box by construction: every case writes a crafted manifest (or points at
the repository manifest) and runs the checker as a subprocess, then asserts
the exit status and — for invalid manifests — an explicit diagnostic naming
the problem. The checker's internals are never imported, so these tests stay
independent of its implementation.

Coverage (review disposition R00-04):
  positive: the real pinned runtime-manifest.json; a synthetic valid manifest;
            a synthetic valid manifest matching an expected reference identity.
  negative: missing required fields; incorrect field types; boolean values
            incorrectly supplied as integer sizes/ports; malformed revisions
            and checksums; unsafe model directories and relative file paths;
            duplicate package pins; unexpected reference identity; malformed
            JSON and non-object roots.

Every invalid manifest must return a nonzero exit code with an explicit
diagnostic; every valid manifest must return 0.

Stdlib only, no model file opened. Run:

    python tests/t00_manifest_check_selftest.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved.
"""

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "t00_manifest_check.py"
REPO_MANIFEST = Path(__file__).resolve().parent.parent / "runtime-manifest.json"

PASS_MARK = "PASS: runtime-manifest.json schema and pinned revisions valid"

# Synthetic baseline: schema-complete but obviously not the pinned reference.
BASE = {
    "name": "selftest-synthetic",
    "model": {
        "repo_id": "test/synthetic-model",
        "revision": "a" * 40,
        "version": "v0",
        "directory": "Synthetic-Model",
        "files": {
            "config.json": {"size": 100, "sha256": "b" * 64},
            "sub/weights.bin": {"size": 200, "sha256": "c" * 64},
        },
    },
    "serving": {
        "host": "127.0.0.1",
        "port": 8000,
        "ctx": 4096,
        "prefill_chunk": 512,
        "default_max_tokens": 128,
        "kv": "k8v8",
        "spec": "auto",
        "model_id": "synthetic",
    },
    "runtime": {
        "cuda": "13.4.92",
        "cuda_packages": ["nvidia-cuda-nvcc==13.4.92"],
        "build_tools": ["cmake==4.4.4", "ninja==1.13.2"],
    },
}


def run_checker(target: str, extra_args=()) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(CHECKER), target, *extra_args],
        capture_output=True, text=True, timeout=60,
    )


def run_manifest(manifest: dict, extra_args=()) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="t00-manifest-") as tmp:
        path = Path(tmp) / "manifest.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        return run_checker(str(path), extra_args)


def run_raw(text: str, extra_args=()) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory(prefix="t00-manifest-") as tmp:
        path = Path(tmp) / "manifest.json"
        path.write_text(text, encoding="utf-8")
        return run_checker(str(path), extra_args)


def mutate(**top) -> dict:
    """Return a deep copy of BASE with top-level/`model`/`serving`/`runtime`
    keys replaced (None deletes). Section values merge one level deep; a
    section value of None deletes the whole section."""
    manifest = copy.deepcopy(BASE)
    for key, value in top.items():
        if key in ("model", "serving", "runtime"):
            if value is None:
                manifest.pop(key, None)
                continue
            for sub_key, sub_value in value.items():
                if sub_value is None:
                    manifest[key].pop(sub_key, None)
                else:
                    manifest[key][sub_key] = sub_value
        elif value is None:
            manifest.pop(key, None)
        else:
            manifest[key] = value
    return manifest


CASES = []


def case(name: str, expect_valid: bool, diagnostic: str | None = None):
    def register(fn):
        CASES.append((name, expect_valid, diagnostic, fn))
        return fn
    return register


# ---------------------------------------------------------------- positive --

@case("positive: repository runtime-manifest.json", True, PASS_MARK)
def _():
    return run_checker(str(REPO_MANIFEST))


@case("positive: synthetic valid manifest", True, PASS_MARK)
def _():
    return run_manifest(copy.deepcopy(BASE))


@case("positive: synthetic manifest matching expected identity", True, PASS_MARK)
def _():
    return run_manifest(copy.deepcopy(BASE),
                        ("--expect-repo-id", "test/synthetic-model",
                         "--expect-revision", "a" * 40))


# ---------------------------------------------------------------- negative --

@case("negative: missing top-level section (serving)", False, "missing top-level key: serving")
def _():
    return run_manifest(mutate(serving=None))


@case("negative: missing model.revision", False, "model.revision")
def _():
    return run_manifest(mutate(model={"revision": None}))


@case("negative: missing model.files", False, "model.files")
def _():
    return run_manifest(mutate(model={"files": None}))


@case("negative: incorrect field type (model.repo_id as int)", False, "model.repo_id")
def _():
    return run_manifest(mutate(model={"repo_id": 123}))


@case("negative: incorrect field type (serving.port as string)", False, "serving.port")
def _():
    return run_manifest(mutate(serving={"port": "8000"}))


@case("negative: incorrect field type (runtime.cuda_packages as object)", False, "runtime.cuda_packages")
def _():
    return run_manifest(mutate(runtime={"cuda_packages": {"nvcc": "13.4.92"}}))


@case("negative: boolean true as integer file size", False, "size")
def _():
    manifest = mutate()
    manifest["model"]["files"]["config.json"]["size"] = True
    return run_manifest(manifest)


@case("negative: boolean false as integer file size", False, "size")
def _():
    manifest = mutate()
    manifest["model"]["files"]["config.json"]["size"] = False
    return run_manifest(manifest)


@case("negative: boolean true as serving.port", False, "serving.port")
def _():
    return run_manifest(mutate(serving={"port": True}))


@case("negative: malformed revision (39 hex digits)", False, "model.revision")
def _():
    return run_manifest(mutate(model={"revision": "a" * 39}))


@case("negative: malformed revision (non-hex characters)", False, "model.revision")
def _():
    return run_manifest(mutate(model={"revision": "z" * 40}))


@case("negative: malformed revision (integer, not a string)", False, "model.revision")
def _():
    return run_manifest(mutate(model={"revision": int("a" * 40, 16)}))


@case("negative: malformed checksum (63 hex digits)", False, "sha256")
def _():
    manifest = mutate()
    manifest["model"]["files"]["config.json"]["sha256"] = "b" * 63
    return run_manifest(manifest)


@case("negative: malformed checksum (non-hex character)", False, "sha256")
def _():
    manifest = mutate()
    manifest["model"]["files"]["config.json"]["sha256"] = "b" * 63 + "z"
    return run_manifest(manifest)


@case("negative: unsafe model directory ('..')", False, "model.directory")
def _():
    return run_manifest(mutate(model={"directory": ".."}))


@case("negative: unsafe model directory ('.')", False, "model.directory")
def _():
    return run_manifest(mutate(model={"directory": "."}))


@case("negative: unsafe file path (parent traversal)", False, "safe relative path")
def _():
    manifest = mutate()
    manifest["model"]["files"]["../escape.bin"] = {"size": 1, "sha256": "d" * 64}
    return run_manifest(manifest)


@case("negative: unsafe file path (absolute)", False, "safe relative path")
def _():
    manifest = mutate()
    manifest["model"]["files"]["/etc/passwd"] = {"size": 1, "sha256": "d" * 64}
    return run_manifest(manifest)


@case("negative: unsafe file path (embedded traversal)", False, "safe relative path")
def _():
    manifest = mutate()
    manifest["model"]["files"]["sub/../../escape.bin"] = {"size": 1, "sha256": "d" * 64}
    return run_manifest(manifest)


@case("negative: unsafe file path (backslash)", False, "safe relative path")
def _():
    manifest = mutate()
    manifest["model"]["files"]["sub\\escape.bin"] = {"size": 1, "sha256": "d" * 64}
    return run_manifest(manifest)


@case("negative: duplicate package pin in cuda_packages", False, "duplicate package names")
def _():
    return run_manifest(mutate(runtime={"cuda_packages": ["nvidia-cuda-nvcc==13.4.92",
                                                          "nvidia-cuda-nvcc==13.4.91"]}))


@case("negative: duplicate package pin in build_tools", False, "duplicate package names")
def _():
    return run_manifest(mutate(runtime={"build_tools": ["cmake==4.4.4", "cmake==4.4.3"]}))


@case("negative: unexpected reference identity (repo)", False, "unexpected reference identity")
def _():
    return run_manifest(copy.deepcopy(BASE),
                        ("--expect-repo-id", "other/some-other-model"))


@case("negative: unexpected reference identity (revision)", False, "unexpected reference identity")
def _():
    return run_manifest(copy.deepcopy(BASE), ("--expect-revision", "0" * 40))


@case("negative: malformed JSON text", False, "cannot parse manifest")
def _():
    return run_raw("{ this is not json")


@case("negative: manifest root is a list", False, "manifest root must be a JSON object")
def _():
    return run_raw("[1, 2, 3]")


@case("negative: file entry missing sha256", False, "sha256")
def _():
    manifest = mutate()
    manifest["model"]["files"]["config.json"] = {"size": 100}
    return run_manifest(manifest)


def main() -> int:
    if not CHECKER.is_file():
        print(f"FATAL: checker not found at {CHECKER}")
        return 1
    if not REPO_MANIFEST.is_file():
        print(f"FATAL: repository manifest not found at {REPO_MANIFEST}")
        return 1

    failures = []
    for name, expect_valid, diagnostic, fn in CASES:
        try:
            result = fn()
        except Exception as exc:  # a crashing case is a test failure, never silent
            failures.append(f"{name}: case raised {exc!r}")
            print(f"[FAIL] {name}: case raised {exc!r}")
            continue
        output = result.stdout + result.stderr
        if expect_valid:
            ok = result.returncode == 0 and (diagnostic is None or diagnostic in output)
            detail = f"exit={result.returncode}"
            if not ok and diagnostic is not None and diagnostic not in output:
                detail += f", missing diagnostic {diagnostic!r}"
        else:
            ok = result.returncode != 0 and diagnostic is not None and diagnostic in output
            detail = f"exit={result.returncode}"
            if result.returncode == 0:
                detail += ", invalid manifest accepted"
            elif diagnostic is not None and diagnostic not in output:
                detail += f", missing diagnostic {diagnostic!r}"
        if ok:
            print(f"[ ok ] {name}")
        else:
            print(f"[FAIL] {name}: {detail}")
            failures.append(name)

    print(f"\n{len(CASES)} cases, {len(CASES) - len(failures)} behaved as expected, "
          f"{len(failures)} failed")
    if failures:
        print("FAIL: t00_manifest_check_selftest")
        return 1
    print("PASS: t00_manifest_check_selftest (positive and negative cases all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())