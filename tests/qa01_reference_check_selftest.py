#!/usr/bin/env python3
"""QA01 (R01-01, R01-02): positive/negative host tests for
tests/qa01_reference_check.py.

Black-box by construction: every case builds a synthetic fixture (temporary
git repo, temporary archive, synthetic manifest pair), runs the checker as a
subprocess, and asserts the exit status plus an explicit diagnostic. The
checker's internals are never imported. No model file is opened.

Coverage (review disposition R01-01/R01-02 — "demonstrate that modified
source or unexpected checkpoint identities cannot pass reference
verification"; QA01-R01C-B1 / C-05 — "verified archive AND extracted tree
contents, matched mutated pairs, required reference identity"):
  source/git:   pinned commit passes; wrong expected commit fails; modified
                (dirty) tree fails with --require-clean; clean tree passes.
  source/archive: pinned digest passes; wrong digest fails; missing archive fails.
  source/archive extraction binding (C-05): verified archive + matching
                extraction passes; modified / extra (untracked
                build-affecting) / deleted extraction files all fail closed;
                --bind-extract without a verified archive is an explicit rc=2.
  manifest:     valid synthetic pair passes (bound to the synthetic identity
                pin); tampered runtime-manifest revision fails (unexpected
                checkpoint identity); tampered repo_id fails; wrong recorded
                manifest_sha256 fails (checksum); missing runtime-manifest
                fails.
  manifest pin binding (C-05): a JOINTLY altered self-consistent
                reference+runtime-manifest pair fails the committed pin (the
                pair cannot self-authenticate); a wrong pin fails; a missing
                pin file and a malformed pin file are explicit failures — the
                required reference identity is never optional.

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

        # ---- source/archive + extraction binding (QA01-R01C-B1 / C-05) ------
        # A REAL tar.gz archive + its extraction tree: the verified archive is
        # extracted privately and the extraction must match it EXACTLY.
        src_tree = td / "src-tree"
        (src_tree / "sub").mkdir(parents=True)
        (src_tree / "a.txt").write_text("alpha\n", encoding="utf-8")
        (src_tree / "sub" / "b.txt").write_text("beta\n", encoding="utf-8")
        import tarfile
        archive_gz = td / "tree.tar.gz"
        with tarfile.open(archive_gz, "w:gz") as tf:
            tf.add(src_tree, arcname=".")
        digest_gz = hashlib.sha256(archive_gz.read_bytes()).hexdigest()

        extract = td / "extract"
        (extract / "sub").mkdir(parents=True)
        shutil.copy2(src_tree / "a.txt", extract / "a.txt")
        shutil.copy2(src_tree / "sub" / "b.txt", extract / "sub" / "b.txt")

        def bind_args():
            return ["--mode", "source", "--archive", str(archive_gz),
                    "--expect-archive-sha256", digest_gz,
                    "--bind-extract", str(extract)]

        case("archive: verified archive + matching extraction passes (C-05)",
             bind_args(), 0, "byte-identical")
        (extract / "a.txt").write_text("MUTATED\n", encoding="utf-8")
        case("archive: modified extraction is rejected (C-05)",
             bind_args(), 1, "MODIFIED")
        (extract / "a.txt").write_text("alpha\n", encoding="utf-8")
        (extract / "untracked-intruder.txt").write_text("intruder\n", encoding="utf-8")
        case("archive: extra file in the extraction is rejected (untracked build-affecting mutation, C-05)",
             bind_args(), 1, "EXTRA file")
        (extract / "untracked-intruder.txt").unlink()
        (extract / "sub" / "b.txt").unlink()
        case("archive: deleted file in the extraction is rejected (C-05)",
             bind_args(), 1, "MISSING")
        case("archive: --bind-extract without a verified archive is an explicit rc=2",
             ["--mode", "source", "--bind-extract", str(extract)], 2,
             "requires --archive")
        case("archive: wrong archive digest fails before any extraction binding (C-05)",
             ["--mode", "source", "--archive", str(archive_gz),
              "--expect-archive-sha256", "0" * 64, "--bind-extract", str(extract)],
             1, "source archive identity mismatch")

        # ---- manifest (R01-02 + QA01-R01C-B1 / C-05 pin binding) ------------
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
        pins_path = td / "identity-pins.json"

        def write_ref(runtime_digest_value, repo_id="test/synthetic-model",
                      revision="a" * 40, repin=True):
            ref_path.write_text(json.dumps({
                "source": {
                    "manifest_file": "runtime-manifest.json",
                    "manifest_sha256": runtime_digest_value,
                },
                "target_checkpoint": {"repo_id": repo_id, "revision": revision},
            }, indent=2), encoding="utf-8")
            if repin:
                # The synthetic pin tracks the APPROVED reference manifest —
                # in production the pin is the committed file (the independent
                # anchor); here it is regenerated per approved variant.
                pins_path.write_text(json.dumps({
                    "reference_manifest": {
                        "path": "reference-manifest.json",
                        "sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest()},
                }), encoding="utf-8")

        def manifest_args():
            return ["--mode", "manifest", "--reference-manifest", str(ref_path),
                    "--repo-root", str(root), "--identity-pins", str(pins_path)]

        write_ref(runtime_digest)
        case("manifest: valid synthetic pair passes",
             manifest_args(), 0, "PASS")
        case("manifest: reference manifest pin verified before any inner identity",
             manifest_args(), 0, "reference manifest pin")

        write_ref("0" * 64)
        case("manifest: wrong recorded checksum fails (R01-02 negative)",
             manifest_args(), 1, "unexpected manifest identity")

        write_ref(runtime_digest, repo_id="test/other-model")
        case("manifest: unexpected checkpoint repo_id fails (R01-02 negative)",
             manifest_args(), 1, "unexpected checkpoint identity")

        write_ref(runtime_digest, revision="c" * 40)
        case("manifest: unexpected checkpoint revision fails (R01-02 negative)",
             manifest_args(), 1, "unexpected checkpoint identity")

        # Tamper the runtime manifest itself (swapped checkpoint identity).
        write_ref(runtime_digest)
        runtime["model"]["revision"] = "d" * 40
        runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        case("manifest: swapped runtime-manifest fails checksum (R01-02 negative)",
             manifest_args(), 1, "unexpected manifest identity")

        # C-05: a JOINTLY altered reference+runtime-manifest pair (internally
        # consistent) cannot self-authenticate — the pin holds the approved
        # hash of the reference manifest, not the candidate pair.
        runtime["model"]["revision"] = "a" * 40
        runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        write_ref(runtime_digest)  # approved pair + pin
        runtime["model"]["revision"] = "e" * 40
        runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        joint_digest = hashlib.sha256(runtime_path.read_bytes()).hexdigest()
        write_ref(joint_digest, revision="e" * 40, repin=False)  # pair altered TOGETHER
        case("manifest: jointly altered self-consistent pair fails the pin (C-05)",
             manifest_args(), 1, "cannot self-authenticate")

        # Restore the approved pair.
        runtime["model"]["revision"] = "a" * 40
        runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
        write_ref(runtime_digest)
        case("manifest: approved pair passes again after restore",
             manifest_args(), 0, "PASS")

        # Wrong pin / missing pin / malformed pin — the required reference
        # identity is NEVER optional (C-05 fail-closed).
        pins_path.write_text(json.dumps({"reference_manifest": {"sha256": "0" * 64}}),
                             encoding="utf-8")
        case("manifest: wrong pin fails closed", manifest_args(), 1, "identity mismatch")
        pins_path.unlink()
        case("manifest: missing pin file is an explicit failure (reference identity REQUIRED)",
             manifest_args(), 1, "REQUIRED")
        pins_path.write_text("{not json", encoding="utf-8")
        case("manifest: malformed pin file fails closed", manifest_args(), 1,
             "cannot parse the identity pins")

        # Missing runtime manifest.
        write_ref(runtime_digest)
        pins_path.unlink()
        pins_path.write_text(json.dumps({
            "reference_manifest": {
                "path": "reference-manifest.json",
                "sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest()},
        }), encoding="utf-8")
        runtime_path.unlink()
        case("manifest: missing runtime-manifest fails",
             manifest_args(), 1, "pinned manifest file not found")

    print(f"\n{CASES_RUN} cases, {CASES_FAILED} failed")
    if CASES_FAILED:
        print("FAIL: qa01_reference_check_selftest — one or more cases misbehaved")
        return 1
    print("PASS: qa01_reference_check_selftest (positive and negative cases all behaved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
