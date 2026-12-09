#!/usr/bin/env python3
"""QA01 (R01-01, R01-02): reference identity and checksum verification.

R01-01 — verify the actual pinned source identity BEFORE any stock
reconstruction or qualification build:
  * git mode:   --repo DIR --expect-commit SHA [--require-clean]
                The tree's HEAD must equal the pinned commit; with
                --require-clean the tree must also carry no modifications
                to tracked files (a modified source tree cannot pass
                reference verification). Untracked files (evidence, build
                artifacts) are ignored by the cleanliness check: they do
                not modify the pinned source, and the authoritative build
                input is the sha256-verified archive export, checked
                separately.
  * archive mode: --archive FILE --expect-archive-sha256 SHA
                The `git archive` export actually built must hash to the
                pinned archive digest.

R01-02 — reference-manifest identity and checksum validation:
  * --reference-manifest evidence/T00-R01/reference-manifest.json
    --repo-root DIR
    The manifest's recorded sha256 of runtime-manifest.json must match the
    file actually present (recomputed here), and the manifest's
    target_checkpoint repo_id/revision must match the runtime-manifest.json
    model identity actually present. A modified manifest, a swapped
    runtime-manifest or an unexpected checkpoint identity fails closed.

Every failure prints an explicit diagnostic naming the check and the observed
vs expected value. Stdlib only; no model file is opened (identities are
metadata). Run:

    python tests/qa01_reference_check.py --mode source|manifest|all [options]

Exit status: 0 = all requested checks pass, 1 = any check fails,
2 = a check cannot run (missing tool/input — explicit, never a silent pass).
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_source_git(args, problems):
    git = shutil.which("git")
    if not git:
        print("BLOCKED: git not found; source identity (R01-01) cannot be verified "
              "without it (explicit, fail-closed)")
        sys.exit(2)
    repo = Path(args.repo)
    if not (repo / ".git").exists() and not (repo / "HEAD").exists():
        print(f"FAIL: {repo} does not look like a git tree (R01-01)")
        problems.append("source git identity")
        return
    head = subprocess.run([git, "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True)
    if head.returncode != 0:
        print(f"FAIL: git rev-parse HEAD failed in {repo}: {head.stderr.strip()}")
        problems.append("source git identity")
        return
    head_sha = head.stdout.strip()
    if not COMMIT_RE.fullmatch(head_sha):
        print(f"FAIL: HEAD is not a full 40-hex commit: {head_sha!r}")
        problems.append("source git identity")
    elif head_sha != args.expect_commit:
        print(f"FAIL: source identity mismatch — {repo} HEAD is {head_sha}, "
              f"pinned reference is {args.expect_commit}")
        problems.append("source git identity")
    else:
        print(f"ok: source identity — {repo} HEAD == pinned {head_sha}")
    if args.require_clean:
        # Tracked-file modifications only: untracked files (evidence, build
        # artifacts) do not modify the pinned source; the archive export is
        # the authoritative build input and is verified by sha256 separately.
        status = subprocess.run([git, "-C", str(repo), "status", "--porcelain",
                                 "--untracked-files=no"],
                                capture_output=True, text=True)
        if status.returncode != 0:
            print(f"FAIL: git status failed in {repo}: {status.stderr.strip()}")
            problems.append("source tree cleanliness")
        elif status.stdout.strip():
            print(f"FAIL: source tree is modified (R01-01: a modified source tree "
                  f"cannot pass reference verification):\n{status.stdout}")
            problems.append("source tree cleanliness")
        else:
            print(f"ok: source tree clean (--require-clean)")


def check_source_archive(args, problems):
    archive = Path(args.archive)
    if not archive.is_file():
        print(f"FAIL: archive file not found: {archive}")
        problems.append("source archive identity")
        return
    got = sha256_file(archive)
    if got != args.expect_archive_sha256:
        print(f"FAIL: source archive identity mismatch — {archive} sha256 is {got}, "
              f"pinned reference is {args.expect_archive_sha256}")
        problems.append("source archive identity")
    else:
        print(f"ok: source archive identity — {archive.name} sha256 == pinned {got}")


def check_manifest(args, problems):
    ref_path = Path(args.reference_manifest)
    try:
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot parse reference manifest {ref_path}: {exc}")
        problems.append("reference manifest")
        return
    if not isinstance(ref, dict):
        print(f"FAIL: reference manifest {ref_path} must be a JSON object")
        problems.append("reference manifest")
        return

    source = ref.get("source")
    if not isinstance(source, dict):
        print("FAIL: reference manifest lacks a 'source' section")
        problems.append("reference manifest")
        return
    manifest_file = source.get("manifest_file") or "runtime-manifest.json"
    recorded = source.get("manifest_sha256")
    if not isinstance(recorded, str) or not SHA256_RE.fullmatch(recorded):
        print(f"FAIL: reference manifest source.manifest_sha256 missing or malformed: {recorded!r}")
        problems.append("reference manifest checksum")
        return

    runtime_path = Path(args.repo_root) / manifest_file
    if not runtime_path.is_file():
        print(f"FAIL: pinned manifest file not found: {runtime_path}")
        problems.append("reference manifest checksum")
        return
    actual = sha256_file(runtime_path)
    if actual != recorded:
        print(f"FAIL: unexpected manifest identity — {runtime_path} sha256 is {actual}, "
              f"reference manifest records {recorded}")
        problems.append("reference manifest checksum")
    else:
        print(f"ok: reference manifest checksum — {manifest_file} sha256 == {actual}")

    target = ref.get("target_checkpoint")
    if not isinstance(target, dict):
        print("FAIL: reference manifest lacks a 'target_checkpoint' section")
        problems.append("reference checkpoint identity")
        return
    try:
        runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: cannot parse {runtime_path}: {exc}")
        problems.append("reference checkpoint identity")
        return
    model = runtime.get("model") if isinstance(runtime, dict) else None
    if not isinstance(model, dict):
        print(f"FAIL: {runtime_path} lacks a 'model' section")
        problems.append("reference checkpoint identity")
        return
    for key in ("repo_id", "revision"):
        want = target.get(key)
        got = model.get(key)
        if want != got:
            print(f"FAIL: unexpected checkpoint identity — {manifest_file} model.{key} is "
                  f"{got!r}, reference manifest target_checkpoint.{key} is {want!r}")
            problems.append("reference checkpoint identity")
        else:
            print(f"ok: reference checkpoint identity — model.{key} == {got!r}")


def main():
    parser = argparse.ArgumentParser(description="QA01 reference identity verification (R01-01/R01-02)")
    parser.add_argument("--mode", choices=("source", "manifest", "all"), required=True)
    parser.add_argument("--repo", help="git tree to verify (source mode)")
    parser.add_argument("--expect-commit", help="pinned full 40-hex commit (source mode)")
    parser.add_argument("--require-clean", action="store_true",
                        help="also require the git tree to carry no modifications")
    parser.add_argument("--archive", help="git archive file to verify (source mode)")
    parser.add_argument("--expect-archive-sha256", help="pinned archive sha256 (source mode)")
    parser.add_argument("--reference-manifest", help="reference-manifest.json path (manifest mode)")
    parser.add_argument("--repo-root", help="repository root containing the pinned manifest file (manifest mode)")
    args = parser.parse_args()

    problems = []
    ran = 0

    if args.mode in ("source", "all"):
        if args.repo:
            if not args.expect_commit or not COMMIT_RE.fullmatch(args.expect_commit):
                print("FAIL: --expect-commit must be a full 40-hex commit")
                return 2
            ran += 1
            check_source_git(args, problems)
        if args.archive:
            if not args.expect_archive_sha256 or not SHA256_RE.fullmatch(args.expect_archive_sha256):
                print("FAIL: --expect-archive-sha256 must be a 64-hex digest")
                return 2
            ran += 1
            check_source_archive(args, problems)
        if not args.repo and not args.archive:
            print("FAIL: source mode requires --repo or --archive")
            return 2

    if args.mode in ("manifest", "all"):
        if not args.reference_manifest or not args.repo_root:
            print("FAIL: manifest mode requires --reference-manifest and --repo-root")
            return 2
        ran += 1
        check_manifest(args, problems)

    if ran == 0:
        print("FAIL: no checks requested")
        return 2
    if problems:
        print(f"FAIL: {len(problems)} reference verification problem(s): {', '.join(problems)}")
        return 1
    print("PASS: reference identity verification (R01-01/R01-02)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
