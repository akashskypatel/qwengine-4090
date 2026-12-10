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

QA01-R01C-B1 (C-05) identity closure — the pair can NEVER self-authenticate:
  * --bind-extract DIR (with --archive + --expect-archive-sha256): the
    verified archive is extracted to a private temp dir and the extracted
    tree at DIR must match it EXACTLY — every file byte-identical, no
    additions (untracked build-affecting mutations), no deletions. A verified
    archive with a modified extraction is rejected, not accepted.
  * manifest mode binds the reference manifest's OWN sha256 to the committed
    identity pins (tests/qa01_b1_identity_pins.json, --identity-pins to
    override): a jointly altered reference-manifest + runtime-manifest pair
    fails the pin even when the pair is internally consistent, because the
    approved hash lives in the committed pin (bound to the approved commit
    via the source verification chain), not in the candidate tree. The pin
    file missing/unreadable/malformed is an explicit failure (rc 1, never a
    silent pass) — the required reference identity is NOT optional.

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
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

DEFAULT_IDENTITY_PINS = Path(__file__).resolve().parent / "qa01_b1_identity_pins.json"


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
    """Returns True iff the archive hashed to the pinned digest."""
    archive = Path(args.archive)
    if not archive.is_file():
        print(f"FAIL: archive file not found: {archive}")
        problems.append("source archive identity")
        return False
    got = sha256_file(archive)
    if got != args.expect_archive_sha256:
        print(f"FAIL: source archive identity mismatch — {archive} sha256 is {got}, "
              f"pinned reference is {args.expect_archive_sha256}")
        problems.append("source archive identity")
        return False
    print(f"ok: source archive identity — {archive.name} sha256 == pinned {got}")
    return True


def tree_identity_map(root):
    """{relative path: sha256 (files) | 'symlink:<target>' (symlinks)} for
    every entry under root (recursive). Used by the extraction binding."""
    out = {}
    root = Path(root)
    for p in sorted(root.rglob("*")):
        rel = str(p.relative_to(root))
        if p.is_symlink():
            out[rel] = "symlink:" + os.readlink(p)
        elif p.is_file():
            out[rel] = sha256_file(p)
    return out


def check_bind_extract(args, problems):
    """QA01-R01C-B1 (C-05): bind the extracted tree to the VERIFIED archive.
    The archive (sha256 already verified by the caller) is extracted to a
    private temp dir; the tree at --bind-extract must match it EXACTLY —
    every file byte-identical, no extra files (untracked build-affecting
    mutations), no missing files. A verified archive whose extraction was
    modified is rejected, never accepted."""
    extract_dir = Path(args.bind_extract)
    if not extract_dir.is_dir():
        print(f"FAIL: --bind-extract is not a directory: {extract_dir}")
        problems.append("extracted tree identity")
        return
    try:
        with tempfile.TemporaryDirectory() as td:
            with tarfile.open(args.archive, "r:gz") as tf:
                try:
                    tf.extractall(td, filter="data")
                except TypeError:  # Python < 3.11.4: no filter parameter
                    tf.extractall(td)
            want = tree_identity_map(td)
            got = tree_identity_map(extract_dir)
    except (tarfile.TarError, OSError) as exc:
        print(f"FAIL: cannot extract the verified archive for binding: {exc}")
        problems.append("extracted tree identity")
        return
    if not want:
        print("FAIL: the verified archive extracted to an EMPTY tree — binding is "
              "meaningless (fail-closed)")
        problems.append("extracted tree identity")
        return
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    modified = sorted(k for k in set(want) & set(got) if want[k] != got[k])
    for rel in missing:
        print(f"FAIL: extracted tree is MISSING {rel} (present in the verified "
              f"archive — deletion is a build-affecting mutation)")
        problems.append("extracted tree identity")
    for rel in extra:
        print(f"FAIL: extracted tree carries EXTRA file {rel} (not in the verified "
              f"archive — an untracked build-affecting mutation)")
        problems.append("extracted tree identity")
    for rel in modified:
        print(f"FAIL: extracted tree file MODIFIED: {rel} (content differs from the "
              f"verified archive — sha256 mismatch)")
        problems.append("extracted tree identity")
    if not problems:
        print(f"ok: extracted tree identity — {len(want)} files byte-identical to the "
              f"verified archive (no additions/deletions/modifications)")


def load_identity_pins(path, problems):
    """Load the committed identity pins (QA01-R01C-B1). Returns the pins dict
    or None (a problem is printed — the pins are a REQUIRED input for the
    manifest binding; a missing/unreadable pin file is an explicit failure,
    never a silent pass)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        print(f"FAIL: cannot read the identity pins {path}: {exc} (the reference "
              f"identity is REQUIRED — a missing pin file is an explicit failure, "
              f"never a silent pass)")
        problems.append("identity pins")
        return None
    except json.JSONDecodeError as exc:
        print(f"FAIL: cannot parse the identity pins {path}: {exc}")
        problems.append("identity pins")
        return None
    if not isinstance(data, dict):
        print(f"FAIL: identity pins {path} must be a JSON object")
        problems.append("identity pins")
        return None
    return data


def check_manifest(args, problems):
    ref_path = Path(args.reference_manifest)

    # QA01-R01C-B1 (C-05): the reference manifest's OWN sha256 must match the
    # committed identity pin BEFORE any identity inside it is trusted. A
    # jointly altered reference-manifest + runtime-manifest pair fails here
    # even when internally consistent: the approved hash lives in the pinned
    # file (bound to the approved commit), not in the candidate tree.
    pins = load_identity_pins(args.identity_pins or DEFAULT_IDENTITY_PINS, problems)
    if pins is None:
        return
    pin_section = pins.get("reference_manifest")
    pinned = pin_section.get("sha256") if isinstance(pin_section, dict) else None
    if not isinstance(pinned, str) or not SHA256_RE.fullmatch(pinned):
        print(f"FAIL: identity pins {args.identity_pins or DEFAULT_IDENTITY_PINS} lack a "
              f"valid reference_manifest.sha256 pin: {pinned!r}")
        problems.append("reference manifest pin")
        return
    if not ref_path.is_file():
        print(f"FAIL: reference manifest not found: {ref_path}")
        problems.append("reference manifest pin")
        return
    actual_pin = sha256_file(ref_path)
    if actual_pin != pinned:
        print(f"FAIL: reference manifest identity mismatch — {ref_path} sha256 is "
              f"{actual_pin}, the committed identity pin records {pinned} (a jointly "
              f"altered reference+runtime-manifest pair cannot self-authenticate: the "
              f"approved hash lives in the pinned file, not in the candidate tree)")
        problems.append("reference manifest pin")
        return
    print(f"ok: reference manifest pin — {ref_path.name} sha256 == committed pin "
          f"{actual_pin}")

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
    parser.add_argument("--bind-extract", default=None,
                        help="QA01-R01C-B1 (C-05): the extracted tree that must match "
                             "the verified archive EXACTLY (requires --archive + "
                             "--expect-archive-sha256; additions/deletions/modifications "
                             "all fail closed)")
    parser.add_argument("--identity-pins", default=None,
                        help="identity pins file (default: tests/qa01_b1_identity_pins.json "
                             "next to this script); the reference manifest's own sha256 is "
                             "bound to it — a jointly altered pair cannot self-authenticate")
    parser.add_argument("--reference-manifest", help="reference-manifest.json path (manifest mode)")
    parser.add_argument("--repo-root", help="repository root containing the pinned manifest file (manifest mode)")
    args = parser.parse_args()

    problems = []
    ran = 0

    if args.bind_extract and not (args.archive and args.expect_archive_sha256):
        print("FAIL: --bind-extract requires --archive + --expect-archive-sha256 (the "
              "extraction is bound to the VERIFIED archive)")
        return 2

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
            archive_ok = check_source_archive(args, problems)
            if args.bind_extract and archive_ok:
                # QA01-R01C-B1 (C-05): bind the extracted tree to the VERIFIED
                # archive (only after the archive identity itself passed).
                ran += 1
                check_bind_extract(args, problems)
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
