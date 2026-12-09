#!/usr/bin/env python3
"""T00-V01: check the baseline runtime-manifest.json schema and pinned revisions.

Validates the fields scripts/install.sh depends on (its validator at
scripts/install.sh L148-179 is the reference): a full 40-hex-digit model
revision, a safe model directory name, per-file size/sha256 metadata, serving
profile fields, and name==version pins for the CUDA packages and build tools.

Stdlib only; run directly on the host:

    python tests/t00_manifest_check.py [path/to/runtime-manifest.json]

Exit status: 0 = schema and pins valid, 1 = a required field is missing or
malformed. This is a metadata/offline check only: no model file is opened or
downloaded (QA04 freeze: no model loading before T00-V02 is deferred live).
"""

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


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "runtime-manifest.json"
    print(f"t00_manifest_check: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot parse manifest: {exc}")
        return 1

    # Top-level shape.
    for key in ("name", "model", "serving", "runtime"):
        check(key in manifest, f"missing top-level key: {key}")
    model = manifest.get("model", {})
    serving = manifest.get("serving", {})
    runtime = manifest.get("runtime", {})

    # Model pins.
    check(isinstance(model.get("repo_id"), str) and model["repo_id"],
          "model.repo_id missing or empty")
    revision = model.get("revision", "")
    check(bool(REVISION_RE.fullmatch(str(revision))),
          f"model.revision must be a full 40-hex commit, got {revision!r}")
    directory = model.get("directory", "")
    check(bool(DIRECTORY_RE.fullmatch(str(directory))),
          f"model.directory must match [A-Za-z0-9_.-]+, got {directory!r}")
    files = model.get("files")
    check(isinstance(files, dict) and files, "model.files missing or empty")
    if isinstance(files, dict):
        total = 0
        for name, meta in files.items():
            ok = isinstance(meta, dict)
            check(ok, f"model.files[{name}] is not an object")
            if not ok:
                continue
            size = meta.get("size")
            check(isinstance(size, int) and size > 0,
                  f"model.files[{name}].size must be a positive integer, got {size!r}")
            sha = meta.get("sha256")
            check(isinstance(sha, str) and bool(SHA256_RE.fullmatch(sha)),
                  f"model.files[{name}].sha256 must be 64 hex digits, got {sha!r}")
            if isinstance(size, int):
                total += size
        print(f"  model files: {len(files)} entries, {total} bytes "
              f"({total / 1e9:.1f} GB)")

    # Serving profile.
    check(isinstance(serving.get("host"), str) and serving["host"],
          "serving.host missing or empty")
    port = serving.get("port")
    check(isinstance(port, int) and 1 <= port <= 65535,
          f"serving.port must be an integer in 1..65535, got {port!r}")
    for key in ("ctx", "prefill_chunk", "default_max_tokens"):
        value = serving.get(key)
        check(isinstance(value, int) and value > 0,
              f"serving.{key} must be a positive integer, got {value!r}")
    for key in ("kv", "spec", "model_id"):
        check(isinstance(serving.get(key), str) and serving[key],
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

    # Observed pinned values (recorded in the T00 evidence manifest).
    print(f"  model repo_id: {model.get('repo_id')}")
    print(f"  model revision: {revision}")
    print(f"  model version: {model.get('version', '')}")
    print(f"  serving model_id: {serving.get('model_id')}")

    if failures:
        print(f"FAIL: {len(failures)} schema/pin problem(s):")
        for msg in failures:
            print(f"  - {msg}")
        return 1
    print("PASS: runtime-manifest.json schema and pinned revisions valid")
    return 0


if __name__ == "__main__":
    sys.exit(main())