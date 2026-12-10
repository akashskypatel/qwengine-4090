#!/usr/bin/env bash
# QA01-R01B-R02 evidence collection: copy the build/qual logs and capture the
# detailed dispatch + fixture-boundary evidence (per-case rc + diagnostics)
# for the independent reviewer. Every case runs from a clean QWENGINE_* env;
# no real artifact is ever reachable (fake model dirs only; QA04 freeze).
set -uo pipefail
ROOT="$HOME/qwengine-qa01b-r02"
OUT="$HOME/qa01r01b-r02-out"
BUILD="$ROOT/build"
EV="/mnt/c/Users/Akash/.traycer/worktrees/akashskypatel__qwengine-4090/traycer-qwengine-4090-dapper-sparrow-98d6792cc77b/evidence/QA01-R01B-R02/linux-x86_64-wsl2/34b2698/20261210T031735Z"
FIXDIR="$BUILD/qa01-fixtures"
BIN="$BUILD/tests"
PY="$HOME/qwengine-t00/.tools/venv/bin/python"

mkdir -p "$OUT"

echo "== 0. copy build/qual logs + fixture provenance sidecars to the evidence dir =="
for f in metadata.log config-dev.txt configure.log compile-check.log build-all.log \
         hashes-dev-tests.txt ubsan-check.txt ctest-list.txt qual.log; do
  if [[ -f "$OUT/$f" ]]; then cp "$OUT/$f" "$EV/"; else echo "NOTE: missing build log: $f"; fi
done
cp "$FIXDIR"/*.provenance.json "$EV/" 2>/dev/null || echo "NOTE: no provenance sidecars found"

clean_qw() {
  for v in QWENGINE_ALLOW_FINAL_LIVE QWENGINE_MODEL_DIR QWENGINE_LOOP_ADAPTER_DIR \
           QWENGINE_TOKENIZER_DIR QWENGINE_VISION_GOLDEN QWENGINE_VISION_MROPE_ORACLE \
           QWENGINE_QA01_MOCK_LOADER; do unset "$v"; done
}
export CUDA_VISIBLE_DEVICES=0

# One malformed golden for the mock negative capture (sanctioned generator).
"$PY" "$ROOT/tests/qa01_mrope_reference.py" --golden --golden-negative g-nan-bf16 \
  --out "$FIXDIR/golden_neg_g-nan-bf16.bin" > /dev/null

FAKE_MODEL="$(mktemp -d)"

{
  echo "=== QA01-R01B-R02 detailed dispatch + fixture-boundary evidence ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "binary: $BIN/test_vision_mrope (artifact sha256 in hashes-dev-tests.txt)"
  echo "source: commit 34b26982a2165c95c4721fcfb6a46e7d59d5f227 (archive sha256 e214281d...)"
  echo

  echo "--- A. default dispatch + valid oracle (embed_inject + mrope_parity execute; vision_weights deferred) ---"
  clean_qw
  export QWENGINE_VISION_MROPE_ORACLE="$FIXDIR/qa01_mrope_oracle_v1.bin"
  "$BIN/test_vision_mrope"; echo "rc=$?"
  echo

  echo "--- B. mrope_parity: six-case synthetic MRoPE parity vs the independent oracle (0.01 threshold) ---"
  clean_qw
  export QWENGINE_VISION_MROPE_ORACLE="$FIXDIR/qa01_mrope_oracle_v1.bin"
  "$BIN/test_vision_mrope" --subcase mrope_parity; echo "rc=$?"
  echo

  echo "--- C. vision_fixture_mock + valid synthetic golden => exactly one mock callback (B2-03) ---"
  clean_qw
  export QWENGINE_VISION_GOLDEN="$FIXDIR/qa01_legacy_golden.bin"
  "$BIN/test_vision_mrope" --subcase vision_fixture_mock; echo "rc=$?"
  echo

  echo "--- D. vision_fixture_mock + malformed golden => FAIL before any callback, zero callbacks (B2-03) ---"
  clean_qw
  export QWENGINE_VISION_GOLDEN="$FIXDIR/golden_neg_g-nan-bf16.bin"
  "$BIN/test_vision_mrope" --subcase vision_fixture_mock; echo "rc=$?"
  echo

  echo "--- E. vision_fixture_mock + golden absent => BLOCKED, zero callbacks (B2-03) ---"
  clean_qw
  "$BIN/test_vision_mrope" --subcase vision_fixture_mock; echo "rc=$?"
  echo

  echo "--- F. FINAL_LIVE vision_weights + allow + fake model dir + MOCK_LOADER=1 => REFUSED, never PASS on mock (B-R02-03) ---"
  clean_qw
  export QWENGINE_ALLOW_FINAL_LIVE=1
  export QWENGINE_MODEL_DIR="$FAKE_MODEL"
  export QWENGINE_QA01_MOCK_LOADER=1
  export QWENGINE_VISION_GOLDEN="$FIXDIR/qa01_legacy_golden.bin"
  "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- G. FINAL_LIVE vision_weights + allow + fake model dir + MOCK_LOADER=2 (malformed) => fail closed ---"
  clean_qw
  export QWENGINE_ALLOW_FINAL_LIVE=1
  export QWENGINE_MODEL_DIR="$FAKE_MODEL"
  export QWENGINE_QA01_MOCK_LOADER=2
  "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- H. FINAL_LIVE vision_weights + model dir WITHOUT allow flag => refused fail-closed (no file open) ---"
  clean_qw
  export QWENGINE_MODEL_DIR="$FAKE_MODEL"
  "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- I. FINAL_LIVE vision_weights + allow flag, no model dir => BLOCKED (never PASS) ---"
  clean_qw
  export QWENGINE_ALLOW_FINAL_LIVE=1
  "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- J. qa01_oracle_host_selftest (UBSan-instrumented host binary; full 26+14 class matrix + mock boundary) ---"
  clean_qw
  "$PY" "$ROOT/tests/qa01_oracle_host_selftest.py" --tests-dir "$BIN" \
    --generator "$ROOT/tests/qa01_mrope_reference.py"; echo "rc=$?"
  echo

  echo "--- K. qa01_mrope_reference_selftest (generator: 24 checks incl. golden schema + negative-mode registration) ---"
  clean_qw
  "$PY" "$ROOT/tests/qa01_mrope_reference.py" --selftest; echo "rc=$?"
  echo
} > "$EV/dispatch-and-fixtures.log" 2>&1

echo "== L. guard selftest full output (separate log; ~40 subprocess cases) =="
{
  echo "=== qa01_guard_selftest full output ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_guard_selftest.py" --tests-dir "$BIN" \
    --generator "$ROOT/tests/qa01_mrope_reference.py"; echo "rc=$?"
} > "$EV/guard-selftest.log" 2>&1

rm -rf "$FAKE_MODEL"
echo COLLECTION_DONE
ls -la "$EV"