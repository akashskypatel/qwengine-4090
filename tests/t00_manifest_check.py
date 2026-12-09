#!/usr/bin/env python3
"""T00-V01: check the baseline runtime-manifest.json schema and pinned revisions.

Validates the fields scripts/install.sh depends on (its validator at
scripts/install.sh L148-179 is the reference): a full 40-hex-digit model
revision, a safe model directory name, per-file size/sha256 metadata, serving
profile fields, and name==version pins for the CUDA packages and build tools.

T00-R01 (R00-04) hardening:
- Python bool is a subclass of int, so `true`/`false` can no longer pass as
  integer sizes or ports (explicit bool exclusion everywhere).
- model.directory must not be "." or ".."; model.files keys must be safe
  relative paths (no ".", "..", backslash, empty segment or absolute path).
- Section and root types are validated (the manifest root and the model,
  serving and runtime sections must be JSON objects).
- Optional --expect-repo-id / --expect-revision pin the expected reference
  identity; a mismatch is reported as "unexpected reference identity".

Stdlib only; run directly on the host:

    python tests/t00_manifest_check.py [path/to/runtime-manifest.json]
        [--expect-repo-id REPO_ID] [--expect-revision COMMIT]

Exit status: 0 = schema, pins and (when requested) expected identity valid,
1 = a required field is missing/malformed or the identity does not match.
Every failure prints an explicit diagnostic naming the field. This is a
metadata/offline check only: no model file is opened or downloaded (QA04
freeze: no model loading before T00-V02 is deferred live).
"""

import argparse
import json
import re
import sys
from pathlib import Path

REVISION_RE = re.compile(r"[0-9a-f]{40}")
DIRECTORY_RE = re.compile(r"[A-Za-z0-9_.-]+")
PIN_RE = re.compile(r"[A-Za-z0-9_.-]+==[A-Za-z0-9_.+-]+")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
VERSION_RE = re.compile(r"[0-9]+(\.[0-9]+)*")

failures: list[str] = []


def check(cond: bool, msg: str) -> bool:
    if not cond:
        failures.append(msg)
    return cond


def is_positive_int(value) -> bool:
    # bool is an int subclass in Python: true/false must never pass as sizes.
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def is_safe_relative_path(key) -> bool:
    if not isinstance(key, str) or not key or "\\" in key:
        return False
    for segment in key.split("/"):
        if not DIRECTORY_RE.fullmatch(segment) or segment in (".", ".."):
            return False
    return True


def section(manifest: dict, key: str) -> dict:
    value = manifest.get(key)
    if not check(isinstance(value, dict), f"{key} section missing or not a JSON object"):
        return {}
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="T00 runtime-manifest.json schema/pin check")
    parser.add_argument("path", nargs="?",
                        default=str(Path(__file__).resolve().parent.parent / "runtime-manifest.json"))
    parser.add_argument("--expect-repo-id", default=None,
                        help="required model.repo_id identity (reference pin)")
    parser.add_argument("--expect-revision", default=None,
                        help="required model.revision identity (reference pin)")
    args = parser.parse_args()

    path = Path(args.path)
    print(f"t00_manifest_check: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot parse manifest: {exc}")
        return 1
    if not check(isinstance(manifest, dict), "manifest root must be a JSON object"):
        _report()
        return 1

    # Top-level shape.
    for key in ("name", "model", "serving", "runtime"):
        check(key in manifest, f"missing top-level key: {key}")
    check(isinstance(manifest.get("name"), str) and bool(manifest["name"]),
          "name missing or not a non-empty string")
    model = section(manifest, "model")
    serving = section(manifest, "serving")
    runtime = section(manifest, "runtime")

    # Model pins.
    check(isinstance(model.get("repo_id"), str) and bool(model["repo_id"]),
          "model.repo_id missing or empty")
    revision = model.get("revision")
    check(isinstance(revision, str) and bool(REVISION_RE.fullmatch(revision)),
          f"model.revision must be a 40-hex-digit commit string, got {revision!r}")
    directory = model.get("directory")
    check(isinstance(directory, str) and bool(DIRECTORY_RE.fullmatch(directory))
          and directory not in (".", ".."),
          f"model.directory must be a safe name matching [A-Za-z0-9_.-]+ (not '.' or '..'), "
          f"got {directory!r}")
    files = model.get("files")
    check(isinstance(files, dict) and files, "model.files missing or empty")
    if isinstance(files, dict):
        total = 0
        for name, meta in files.items():
            check(is_safe_relative_path(name),
                  f"model.files key must be a safe relative path (no '.', '..', backslash, "
                  f"empty or absolute segment), got {name!r}")
            ok = check(isinstance(meta, dict), f"model.files[{name!r}] is not an object")
            if not ok:
                continue
            size = meta.get("size")
            check(is_positive_int(size),
                  f"model.files[{name!r}].size must be a positive integer, got {size!r}")
            sha = meta.get("sha256")
            check(isinstance(sha, str) and bool(SHA256_RE.fullmatch(sha)),
                  f"model.files[{name!r}].sha256 must be 64 hex digits, got {sha!r}")
            if is_positive_int(size):
                total += size
        print(f"  model files: {len(files)} entries, {total} bytes "
              f"({total / 1e9:.1f} GB)")

    # Serving profile.
    check(isinstance(serving.get("host"), str) and bool(serving["host"]),
          "serving.host missing or empty")
    port = serving.get("port")
    check(isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535,
          f"serving.port must be an integer in 1..65535, got {port!r}")
    for key in ("ctx", "prefill_chunk", "default_max_tokens"):
        value = serving.get(key)
        check(is_positive_int(value),
              f"serving.{key} must be a positive integer, got {value!r}")
    for key in ("kv", "spec", "model_id"):
        check(isinstance(serving.get(key), str) and bool(serving[key]),
              f"serving.{key} missing or empty")

    # Runtime pins (consumed by scripts/install.sh).
    cuda = runtime.get("cuda")
    check(isinstance(cuda, str) and bool(VERSION_RE.fullmatch(cuda)),
          f"runtime.cuda must be a version string, got {cuda!r}")
    pin_lists: dict[str, list] = {}
    for key in ("cuda_packages", "build_tools"):
        pins = runtime.get(key)
        check(isinstance(pins, list) and pins, f"runtime.{key} missing or empty")
        if not isinstance(pins, list):
            continue
        names = []
        for pin in pins:
            check(isinstance(pin, str) and bool(PIN_RE.fullmatch(pin)),
                  f"runtime.{key} pin must match name==version, got {pin!r}")
            if isinstance(pin, str) and PIN_RE.fullmatch(pin):
                names.append(pin.split("==", 1)[0])
        check(len(names) == len(set(names)), f"runtime.{key} contains duplicate package names")
        pin_lists[key] = pins
        print(f"  runtime.{key}: {', '.join(pins)}")

    # Expected reference identity (T00-R01 R00-04): optional pins the caller
    # must match; a mismatch is an unexpected reference identity, never silent.
    if args.expect_repo_id is not None:
        check(model.get("repo_id") == args.expect_repo_id,
              f"unexpected reference identity: model.repo_id is {model.get('repo_id')!r}, "
              f"expected {args.expect_repo_id!r}")
    if args.expect_revision is not None:
        check(revision == args.expect_revision,
              f"unexpected reference identity: model.revision is {revision!r}, "
              f"expected {args.expect_revision!r}")

    # Observed pinned values (recorded in the T00 evidence manifest).
    print(f"  model repo_id: {model.get('repo_id')}")
    print(f"  model revision: {revision}")
    print(f"  model version: {model.get('version', '')}")
    print(f"  serving model_id: {serving.get('model_id')}")

    if failures:
        _report()
        return 1
    print("PASS: runtime-manifest.json schema and pinned revisions valid")
    return 0


def _report() -> None:
    print(f"FAIL: {len(failures)} schema/pin problem(s):")
    for msg in failures:
        print(f"  - {msg}")


if __name__ == "__main__":
    sys.exit(main())