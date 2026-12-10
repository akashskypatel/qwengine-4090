#!/usr/bin/env bash
# QA01 pre-live qualification runner — operationalizes the test execution
# boundary from docs/roadmap/validation.md.
#
# Enforced order (fail-closed at every step; any failure aborts with a
# nonzero exit and an explicit diagnostic):
#   1. Required test infrastructure: python3 must exist, otherwise the run is
#      explicitly BLOCKED (R01-04 — never a silent pass with tests absent).
#   2. Env hygiene: every QWENGINE_* model/artifact env var is unset, so no
#      real checkpoint/drafter/adapter/vision path is reachable during the run
#      (QA01-V00). The in-binary guards (tests/qa01_guards.h) refuse anyway.
#   3. Synthetic MRoPE oracle fixture supply (QA01-R01B / B-01): generate the
#      independent model-free reference fixture (QWMO v1, deterministic) from
#      the documented configuration with tests/qa01_mrope_reference.py and
#      export QWENGINE_VISION_MROPE_ORACLE. A failed/empty supply is BLOCKED
#      (exit 2), never a silent pass; the sha256 is logged for provenance.
#   3b. Synthetic legacy golden fixture supply (QA01-R01B-R02 / B2-02): same
#      generator, --golden mode — synthetic (same binary schema as the real
#      encoder golden, dummy finite tensors only; NEVER the real encoder file)
#      — and export QWENGINE_VISION_MOCK_GOLDEN (the MOCK role channel;
#      role-separated QA01-R01C-A / C-10a) for the PRE_LIVE
#      vision_fixture_mock subcase. Same discipline: failed/empty supply is
#      BLOCKED (exit 2); the sha256 is logged for provenance. The REAL-role
#      QWENGINE_VISION_GOLDEN is never set by this runner: real FINAL_LIVE
#      execution stays CLOSED until the QA04 freeze authorization contract
#      exists (QA01-R01C-B / C-07), and a mock-role fixture can never satisfy
#      a real identity (and vice versa).
#   4. Reference identity verification (R01-01/R01-02) when source/reference
#      arguments are given: pinned source identity + reference-manifest
#      checksums BEFORE any test execution.
#   5. Required-test inventory vs the live CTest registry (R01-04).
#   6. ONLY the filtered PRE_LIVE CTest command (validation.md):
#        ctest --test-dir <build> -L '^PRE_LIVE$' --output-on-failure
#      The phase selector is EXACTLY anchored (QA01-R01C-A / C-01: ctest -L
#      matches labels as a regex SEARCH, so '^PRE_LIVE' alone would also match
#      prefix labels such as PRE_LIVE_EXTENDED). Never unrestricted CTest
#      before QA04.
#
# Usage:
#   tests/qa01_pre_live.sh --build-dir DIR \
#       [--source-repo DIR --expect-commit SHA [--require-clean] \
#        | --source-archive FILE --expect-archive-sha256 SHA] \
#       [--reference-manifest FILE --repo-root DIR] \
#       [--ctest-exclude REGEX] [-- python3-exe PATH]
#
# Exit: 0 = pre-live qualification passed; 1 = a check/test failed;
#       2 = BLOCKED (missing required infrastructure or invalid invocation).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BUILD_DIR=""
SOURCE_REPO=""
EXPECT_COMMIT=""
REQUIRE_CLEAN=0
SOURCE_ARCHIVE=""
EXPECT_ARCHIVE_SHA=""
REFERENCE_MANIFEST=""
REPO_ROOT_ARG=""
CTEST_EXCLUDE=""
PYTHON3=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --source-repo) SOURCE_REPO="$2"; shift 2 ;;
    --expect-commit) EXPECT_COMMIT="$2"; shift 2 ;;
    --require-clean) REQUIRE_CLEAN=1; shift ;;
    --source-archive) SOURCE_ARCHIVE="$2"; shift 2 ;;
    --expect-archive-sha256) EXPECT_ARCHIVE_SHA="$2"; shift 2 ;;
    --reference-manifest) REFERENCE_MANIFEST="$2"; shift 2 ;;
    --repo-root) REPO_ROOT_ARG="$2"; shift 2 ;;
    --ctest-exclude) CTEST_EXCLUDE="$2"; shift 2 ;;
    --python3) PYTHON3="$2"; shift 2 ;;
    *) echo "FAIL: unknown argument: $1 (see --help in the header)" >&2; exit 2 ;;
  esac
done

[[ -n "$BUILD_DIR" ]] || { echo "FAIL: --build-dir is required" >&2; exit 2; }
[[ -d "$BUILD_DIR" ]] || { echo "FAIL: --build-dir is not a directory: $BUILD_DIR" >&2; exit 2; }
[[ -n "$PYTHON3" ]] || PYTHON3="$(command -v python3 || command -v python || true)"

# ---- 1. required test infrastructure (R01-04) --------------------------------
if [[ -z "$PYTHON3" ]]; then
  echo "BLOCKED: python3 not found — the QA01 qualification tooling (inventory/reference/"
  echo "artifact/guard checks) cannot run. Qualification on this host is BLOCKED until"
  echo "Python 3 is provided (R01-04: missing required infrastructure is explicit)." >&2
  exit 2
fi
echo "== 1. required test infrastructure: $PYTHON3 =="
"$PYTHON3" --version

# ---- 2. env hygiene (QA01-V00) ------------------------------------------------
# QA01-R01C-A / C-09a/C-10a: EVERY guard/fixture/allow/mock variable is unset
# UNCONDITIONALLY — including variables set to the EMPTY string: an empty
# QWENGINE_QA01_MOCK_LOADER is still "present" and must never survive into a
# child process (the in-binary guards refuse any presence under a real
# selection; the old value-based check let an empty flag slip through).
echo "== 2. env hygiene: unsetting every QWENGINE_* model/artifact env var (incl. empty) =="
for var in QWENGINE_ALLOW_FINAL_LIVE QWENGINE_MODEL_DIR QWENGINE_LOOP_ADAPTER_DIR \
           QWENGINE_TOKENIZER_DIR QWENGINE_VISION_GOLDEN QWENGINE_VISION_MOCK_GOLDEN \
           QWENGINE_VISION_MROPE_ORACLE QWENGINE_QA01_MOCK_LOADER; do
  if [[ -n "${!var+x}" ]]; then
    echo "   unset $var (was set — refused for pre-live)"
  fi
  unset "$var"
done

# ---- 3. synthetic MRoPE oracle fixture supply (QA01-R01B / B-01) -------------
# The independent model-free MRoPE reference fixture (QWMO v1) is generated from
# the documented configuration by tests/qa01_mrope_reference.py — never derived
# from the kernels under test (review finding R04: no self-derived golden).
# Deterministic: the same generator revision always produces byte-identical
# output; the sha256 is logged for provenance. Failure to supply the mandatory
# fixture is BLOCKED (exit 2), never a silent pass.
echo "== 3. synthetic MRoPE oracle fixture supply (QA01-R01B / B-01) =="
ORACLE_PATH="$BUILD_DIR/qa01-fixtures/qa01_mrope_oracle_v1.bin"
if ! "$PYTHON3" "$SCRIPT_DIR/qa01_mrope_reference.py" --out "$ORACLE_PATH"; then
  echo "BLOCKED: failed to generate the synthetic MRoPE oracle fixture" >&2
  exit 2
fi
[[ -s "$ORACLE_PATH" ]] || { echo "BLOCKED: MRoPE oracle fixture is empty: $ORACLE_PATH" >&2; exit 2; }
"$PYTHON3" -c "import hashlib,sys; d=open(sys.argv[1],'rb').read(); print(f'   oracle fixture: {len(d)} bytes sha256={hashlib.sha256(d).hexdigest()}')" "$ORACLE_PATH"
export QWENGINE_VISION_MROPE_ORACLE="$ORACLE_PATH"
echo "   exported QWENGINE_VISION_MROPE_ORACLE=$ORACLE_PATH"

# ---- 3b. synthetic legacy golden fixture supply (QA01-R01B-R02 / B2-02) -----
# The PRE_LIVE vision_fixture_mock subcase consumes the legacy golden schema
# through the MOCK-role channel (QWENGINE_VISION_MOCK_GOLDEN; role-separated
# QA01-R01C-A / C-10a); the synthetic fixture (dummy finite tensors only) is
# generated by the same sanctioned generator. Model-free: no real encoder file
# is ever referenced. The REAL-role QWENGINE_VISION_GOLDEN is never exported:
# real FINAL_LIVE execution stays CLOSED until the QA04 freeze authorization
# contract exists (QA01-R01C-B / C-07).
echo "== 3b. synthetic legacy golden fixture supply (QA01-R01B-R02 / B2-02) =="
GOLDEN_PATH="$BUILD_DIR/qa01-fixtures/qa01_legacy_golden.bin"
if ! "$PYTHON3" "$SCRIPT_DIR/qa01_mrope_reference.py" --golden --out "$GOLDEN_PATH"; then
  echo "BLOCKED: failed to generate the synthetic legacy golden fixture" >&2
  exit 2
fi
[[ -s "$GOLDEN_PATH" ]] || { echo "BLOCKED: legacy golden fixture is empty: $GOLDEN_PATH" >&2; exit 2; }
"$PYTHON3" -c "import hashlib,sys; d=open(sys.argv[1],'rb').read(); print(f'   golden fixture: {len(d)} bytes sha256={hashlib.sha256(d).hexdigest()}')" "$GOLDEN_PATH"
export QWENGINE_VISION_MOCK_GOLDEN="$GOLDEN_PATH"
echo "   exported QWENGINE_VISION_MOCK_GOLDEN=$GOLDEN_PATH (synthetic MOCK role — model-free)"

# ---- 4. reference identity (R01-01/R01-02) ------------------------------------
if [[ -n "$SOURCE_REPO" || -n "$SOURCE_ARCHIVE" || -n "$REFERENCE_MANIFEST" ]]; then
  echo "== 4. reference identity verification =="
  ref_args=(--mode all)
  if [[ -n "$SOURCE_REPO" ]]; then
    ref_args+=(--repo "$SOURCE_REPO")
    [[ -n "$EXPECT_COMMIT" ]] || { echo "FAIL: --source-repo requires --expect-commit" >&2; exit 2; }
    ref_args+=(--expect-commit "$EXPECT_COMMIT")
    [[ $REQUIRE_CLEAN -eq 1 ]] && ref_args+=(--require-clean)
  fi
  if [[ -n "$SOURCE_ARCHIVE" ]]; then
    [[ -n "$EXPECT_ARCHIVE_SHA" ]] || { echo "FAIL: --source-archive requires --expect-archive-sha256" >&2; exit 2; }
    ref_args+=(--archive "$SOURCE_ARCHIVE" --expect-archive-sha256 "$EXPECT_ARCHIVE_SHA")
  fi
  if [[ -n "$REFERENCE_MANIFEST" ]]; then
    [[ -n "$REPO_ROOT_ARG" ]] || { echo "FAIL: --reference-manifest requires --repo-root" >&2; exit 2; }
    ref_args+=(--reference-manifest "$REFERENCE_MANIFEST" --repo-root "$REPO_ROOT_ARG")
  fi
  "$PYTHON3" "$SCRIPT_DIR/qa01_reference_check.py" "${ref_args[@]}"
else
  echo "== 4. reference identity: no source/reference arguments given — SKIPPED (record it) =="
fi

# ---- 5. required-test inventory (R01-04) --------------------------------------
echo "== 5. required-test inventory vs CTest registry =="
"$PYTHON3" "$SCRIPT_DIR/qa01_inventory_check.py" --build-dir "$BUILD_DIR" \
  --inventory "$SCRIPT_DIR/qa01_test_inventory.json"

# ---- 6. filtered PRE_LIVE CTest only (never unrestricted) ----------------------
# QA01-R01C-A / C-01: the phase selector is EXACTLY anchored ('^PRE_LIVE$') —
# ctest -L matches labels as a regex SEARCH, so an unanchored/prefix form
# would also select prefix-label tests.
echo "== 6. PRE_LIVE allowlist run (ctest -L '^PRE_LIVE$' --output-on-failure) =="
ctest_args=(--test-dir "$BUILD_DIR" -L '^PRE_LIVE$' --output-on-failure)
if [[ -n "$CTEST_EXCLUDE" ]]; then
  echo "   excluding per explicit audited filter: -E '$CTEST_EXCLUDE' (record the reason)"
  ctest_args+=(-E "$CTEST_EXCLUDE")
fi
rc=0
ctest "${ctest_args[@]}" || rc=$?
echo "== pre-live runner exit: $rc =="
exit "$rc"
