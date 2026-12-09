#!/usr/bin/env python3
"""QA01 (R01-06): fail-closed verification of required build artifacts.

Given a required-artifact list, every artifact must exist, be a regular
readable file, and hash (SHA256) to its pinned value. Missing artifacts,
unhashable artifacts (not a regular file / not readable) and hash mismatches
all fail closed with an explicit per-artifact diagnostic naming the reason.

An EMPTY required-artifact list is itself a failure: verification with no
required artifacts proves nothing (fail-closed).

Accepted inputs:
  * --hashes FILE   sha256sum-style lines "<64-hex>  <path>" (the format the
                    build evidence hashes-*.txt captures use; GNU coreutils
                    two-space separator, '*' binary marker tolerated), with
                    paths relative to --root.
  * --manifest FILE JSON {"artifacts": [{"path": ..., "sha256": ...}, ...]}
                    with paths relative to --root.

This check is about artifact presence/hashability/hash values ONLY. It does
not invoke compilers or any other tool whose failure could be mistaken for
artifact-verification behavior (review disposition R01-06).

Stdlib only; no model file opened. Run:

    python tests/qa01_artifact_check.py --root <dir> --hashes <file>

Exit status: 0 = every required artifact verified, 1 = any artifact missing /
unhashable / mismatched (explicit diagnostic each), 2 = cannot run the check
(missing input file / malformed input).
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HASH_LINE_RE = re.compile(r"^([0-9a-fA-F]{64}) [ *](.+)$")


def parse_hashes_file(path):
    entries = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        m = HASH_LINE_RE.match(line)
        if not m:
            print(f"FAIL: {path}:{lineno}: not a '<sha256>  <path>' line: {line!r}")
            return None
        entries.append((m.group(2).strip(), m.group(1).lower()))
    return entries


def parse_manifest_file(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot parse artifact manifest {path}: {exc}")
        return None
    artifacts = data.get("artifacts") if isinstance(data, dict) else None
    if not isinstance(artifacts, list):
        print(f"FAIL: {path} must be an object with an 'artifacts' list")
        return None
    entries = []
    for i, a in enumerate(artifacts):
        if not isinstance(a, dict) or not isinstance(a.get("path"), str) \
                or not isinstance(a.get("sha256"), str):
            print(f"FAIL: {path} artifacts[{i}] must have string 'path' and 'sha256'")
            return None
        entries.append((a["path"], a["sha256"].lower()))
    return entries


def verify(root, entries):
    """Returns the number of failing artifacts."""
    if not entries:
        print("FAIL: the required-artifact list is EMPTY — verification with no "
              "required artifacts proves nothing (R01-06 fail-closed)")
        return 1
    failures = 0
    for rel, expected in entries:
        path = Path(root) / rel
        if not path.exists():
            print(f"FAIL: missing required artifact: {rel}")
            failures += 1
            continue
        if not path.is_file():
            print(f"FAIL: unhashable required artifact (not a regular file): {rel}")
            failures += 1
            continue
        try:
            h = hashlib.sha256()
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        except OSError as exc:
            print(f"FAIL: unhashable required artifact (cannot read {rel}): {exc}")
            failures += 1
            continue
        got = h.hexdigest()
        if got != expected:
            print(f"FAIL: hash mismatch for required artifact: {rel} "
                  f"expected {expected}, got {got}")
            failures += 1
    return failures


def main():
    parser = argparse.ArgumentParser(description="QA01 fail-closed required-artifact verification (R01-06)")
    parser.add_argument("--root", required=True, help="directory the artifact paths are relative to")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--hashes", help="sha256sum-style '<sha256>  <path>' file")
    src.add_argument("--manifest", help='JSON {"artifacts": [{"path": ..., "sha256": ...}]}')
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"FAIL: --root is not a directory: {root}")
        return 2

    if args.hashes:
        entries = parse_hashes_file(args.hashes)
    else:
        entries = parse_manifest_file(args.manifest)
    if entries is None:
        return 2

    failures = verify(root, entries)
    if failures:
        print(f"FAIL: {failures}/{len(entries)} required artifact(s) failed verification")
        return 1
    print(f"PASS: all {len(entries)} required artifact(s) present, hashable and matching")
    return 0


if __name__ == "__main__":
    sys.exit(main())
