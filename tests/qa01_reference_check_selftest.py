#!/usr/bin/env python3
"""QA01 (R01-01, R01-02): positive/negative host tests for
tests/qa01_reference_check.py.

Black-box by construction: every case builds a synthetic fixture (temporary
git repo, temporary archive, synthetic manifest pair), runs the checker as a
subprocess, and asserts the exit status plus an explicit diagnostic. The
checker's internals are never imported. No model file is opened.

Coverage (review disposition R01-01/R01-02 — "demonstrate that modified
source or unexpected checkpoint identities cannot pass reference
verification"):
  source/git:   pinned commit passes; wrong expected commit fails; modified
                (dirty) tree fails with --require-clean; clean tree passes.
  source/archive: pinned digest passes; wrong digest fails; missing archive fails.
  manifest:     valid synthetic pair passes; tampered runtime-manifest revision
                fails (unexpected checkpoint identity); tampered repo_id fails;
                wrong recorded manifest_sha256 fails (checksum); missing
                runtime-manifest fails.

Stdlib only. Run:

    python tests/qa01_reference_check_selftest.py

Exit status: 0 = all cases behaved as expected, 1 = any case misbehaved.
Requires git for the source/git cases (absent git => explicit BLOCKED, exit 2
from the checker; this selftest then reports a misbehaving environment).
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

CHECKER = Path(__file__).resolve().parent / "qa01_reference_check.py"

CASES_RUN = 0
CASES_FAILED = 0


def run_checker(*args, cwd=None):
    proc = subprocess.run([sys.executable, str(CHECKER), *args],
                          capture_output=True, text=True, timeout=120, cwd=cwd)
    return proc.returncode, proc.stdout + proc.stderr


def case(name, args, expect_rc, expect_substr=None, cwd=None):
    global CASES_RUN, CASES_FAILED
    CASES_RUN += 1
    rc, out = run_checker(*args, cwd=cwd)
    ok = rc == expect_rc
    if ok and expect_substr is not None:
        ok = expect_substr in out
    if not ok:
        CASES_FAILED += 1
        print(f"FAIL case {name!r}: rc={rc} expected_rc={expect_rc} "
              f"expect_substr={expect_substr!r}\n--- output ---\n{out}\n--------------")
    else:
        print(f"ok   case {name!r}")


def git(args, cwd):
    proc = subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd, env=GIT_ENV)
    if proc.returncode != 0:
        raise RuntimeError(f"git {args} failed: {proc.stderr}")
    return proc.stdout.strip()


GIT_ENV = {**os.environ,
           "GIT_AUTHOR_NAME": "qa01-selftest",
           "GIT_AUTHOR_EMAIL": "qa01@example.invalid",
           "GIT_COMMITTER_NAME": "qa01-selftest",
           "GIT_COMMITTER_EMAIL": "qa01@example.invalid"}


def make_git_repo(td):
    repo = Path(td) / "repo"
    repo.mkdir()
    git(["init", "-q"], repo)
    (repo / "file.txt").write_text("pinned\n", encoding="utf-8")
    git(["add", "file.txt"], repo)
    git(["commit", "-q", "-m", "pinned commit"], repo)
    head = git(["rev-parse", "HEAD"], repo)
    return repo, head


def main():
    if not shutil.which("git"):
        print("BLOCKED: git not available; the source/git cases cannot run "
              "(R01-04: missing required test infrastructure is explicit)")
        return 1

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # ---- source/git ----------------------------------------------------
        repo, head = make_git_repo(td)
        case("git: pinned commit passes",
             ["--mode", "source", "--repo", str(repo), "--expect-commit", head],
             expect_rc=0, expect_substr="PASS")
        case("git: wrong expected commit fails (modified source identity)",
             ["--mode", "source", "--repo", str(repo), "--expect-commit", "0" * 40],
             expect_rc=1, expect_substr="source identity mismatch")
        case("git: clean tree passes --require-clean",
             ["--mode", "source", "--repo", str(repo), "--expect-commit", head, "--require-clean"],
             expect_rc=0, expect_substr="source tree clean")
        (repo / "untracked-evidence.txt").write_text("evidence is not source\n", encoding="utf-8")
        case("git: untracked files do not fail --require-clean (evidence semantics)",
             ["--mode", "source", "--repo", str(repo), "--expect-commit", head, "--require-clean"],
             expect_rc=0, expect_substr="PASS")
        (repo / "untracked-evidence.txt").unlink()
        (repo / "file.txt").write_text("MODIFIED\n", encoding="utf-8")
        case("git: modified tree fails --require-clean (R01-01 negative)",
             ["--mode", "source", "--repo", str(repo), "--expect-commit", head, "--require-clean"],
             expect_rc=1, expect_substr="source tree is modified")
        git(["checkout", "--", "file.txt"], repo)

        # ---- source/archive ------------------------------------------------
        archive = td / "tree.tar"
        archive.write_bytes(b"synthetic archive content\n")
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        case("archive: pinned digest passes",
             ["--mode", "source", "--archive", str(archive), "--expect-archive-sha256", digest],
             expect_rc=0, expect_substr="PASS")
        case("archive: wrong digest fails",
             ["--mode", "source", "--archive", str(archive), "--expect-archive-sha256", "0" * 64],
             expect_rc=1, expect_substr="source archive identity mismatch")
        case("archive: missing archive fails",
             ["--mode", "source", "--archive", str(td / "nope.tar"), "--expect-archive-sha256", digest],
             expect_rc=1, expect_substr="archive file not found")

        # ---- manifest (R01-02) ----------------------------------------------
        root = td / "root"
        root.mkdir()
        runtime = {
            "name": "selftest-synthetic",
            "model": {
                "repo_id": "test/synthetic-model",
                "revision": "a" * 40,
                "version": "v0",
                "directory": "Synthetic-Model",
                "files": {"config.json": {"size": 10, "sha256": "b" * 64}},
            },
        }
        runtime_path = root / "runtime-manifest.json"
        runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        runtime_digest = hashlib.sha256(runtime_path.read_bytes()).hexdigest()

        ref_dir = td / "ref"
        ref_dir.mkdir()
        ref_path = ref_dir / "reference-manifest.json"

        def write_ref(runtime_digest_value, repo_id="test/synthetic-model", revision="a" * 40):
            ref_path.write_text(json.dumps({
                "source": {
                    "manifest_file": "runtime-manifest.json",
                    "manifest_sha256": runtime_digest_value,
                },
                "target_checkpoint": {"repo_id": repo_id, "revision": revision},
            }, indent=2), encoding="utf-8")

        write_ref(runtime_digest)
        case("manifest: valid synthetic pair passes",
             ["--mode", "manifest", "--reference-manifest", str(ref_path), "--repo-root", str(root)],
             expect_rc=0, expect_substr="PASS")

        write_ref("0" * 64)
        case("manifest: wrong recorded checksum fails (R01-02 negative)",
             ["--mode", "manifest", "--reference-manifest", str(ref_path), "--repo-root", str(root)],
             expect_rc=1, expect_substr="unexpected manifest identity")

        write_ref(runtime_digest, repo_id="test/other-model")
        case("manifest: unexpected checkpoint repo_id fails (R01-02 negative)",
             ["--mode", "manifest", "--reference-manifest", str(ref_path), "--repo-root", str(root)],
             expect_rc=1, expect_substr="unexpected checkpoint identity")

        write_ref(runtime_digest, revision="c" * 40)
        case("manifest: unexpected checkpoint revision fails (R01-02 negative)",
             ["--mode", "manifest", "--reference-manifest", str(ref_path), "--repo-root", str(root)],
             expect_rc=1, expect_substr="unexpected checkpoint identity")

        # Tamper the runtime manifest itself (swapped checkpoint identity).
        write_ref(runtime_digest)
        runtime["model"]["revision"] = "d" * 40
        runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        case("manifest: swapped runtime-manifest fails checksum (R01-02 negative)",
             ["--mode", "manifest", "--reference-manifest", str(ref_path), "--repo-root", str(root)],
             expect_rc=1, expect_substr="unexpected manifest identity")

        # Missing runtime manifest.
        runtime_path.unlink()
        case("manifest: missing runtime-manifest fails",
             ["--mode", "manifest", "--reference-manifest", str(ref_path), "--repo-root", str(root)],
             expect_rc=1, expect_substr="pinned manifest file not found")

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_reference_check_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_reference_check_selftest (positive and negative cases all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
