#!/usr/bin/env bash
# QA01-R01A FINAL evidence stage (commit df1cc83): clean output dir, build,
# official pre-live runner, registry inspection, verbose audited-allowlist
# re-run, flake re-measurement, SKIP_REGULAR_EXPRESSION mechanism proof, and
# GPU state. Tests only; no source changes.
set -u
ROOT="$HOME/qwengine-qa01"
OUT="$HOME/qa01r01a-out"
rm -rf "$OUT" && mkdir -p "$OUT"

echo "== BUILD =="
bash "$HOME/qa01-wsl-build.sh" >"$OUT/build-console.log" 2>&1
brc=$?
echo "BUILD_RC=$brc"
if [ "$brc" -ne 0 ]; then echo "BUILD_FAILED"; tail -20 "$OUT/build-console.log"; exit 1; fi

echo "== OFFICIAL PRE_LIVE RUNNER =="
bash "$HOME/qa01-wsl-run.sh" >"$OUT/run-console.log" 2>&1
echo "RUN_RC=$?"

echo "== REGISTRY INSPECTION (show-only, no execution) =="
cd "$ROOT"
ctest --test-dir build --show-only=json-v1 >"$OUT/registry-inspection.log" 2>&1
echo "REGISTRY_RC=$?"

echo "== VERBOSE AUDITED-ALLOWLIST RERUN =="
NS=/usr/lib/wsl/lib/nvidia-smi
$NS --query-gpu=index,name,uuid,memory.free,memory.used --format=csv,noheader 2>/dev/null | head -2 >"$OUT/gpu-before.log"
env -u QWENGINE_ALLOW_FINAL_LIVE -u QWENGINE_MODEL_DIR -u QWENGINE_LOOP_ADAPTER_DIR \
    -u QWENGINE_TOKENIZER_DIR -u QWENGINE_VISION_GOLDEN \
    CUDA_VISIBLE_DEVICES=0 \
    ctest --test-dir build -L '^PRE_LIVE' -E '^t00_repro$' -V >"$OUT/verbose-rerun.log" 2>&1
echo "VERBOSE_RC=$?"
$NS --query-gpu=index,name,uuid,memory.free,memory.used --format=csv,noheader 2>/dev/null | head -2 >"$OUT/gpu-after.log"

echo "== FLAKE RE-MEASUREMENT =="
{
  echo "loop standalone (fresh process, no ctest sequence):"
  cd "$ROOT/build/tests"
  f=0; for i in $(seq 1 30); do ./test_loop >/dev/null 2>&1 || f=$((f+1)); done
  echo "  test_loop: $f/30 failed"
  cd "$ROOT"
  echo "guard selftest standalone:"
  g=0; for i in 1 2 3; do python3 tests/qa01_guard_selftest.py --tests-dir build/tests >/dev/null 2>&1 || g=$((g+1)); done
  echo "  qa01_guard_selftest: $g/3 failed"
} | tee "$OUT/flake-check.log"

echo "== SKIP_REGULAR_EXPRESSION MECHANISM PROOF (standalone, no model tests) =="
DIAG="$HOME/qa01-skipregex-diag"
rm -rf "$DIAG/build"
cmake -S "$DIAG" -B "$DIAG/build" >"$OUT/skip-mechanism.log" 2>&1
(cd "$DIAG/build" && ctest -V) >>"$OUT/skip-mechanism.log" 2>&1
echo "SKIP_MECH_RC=$?"

echo "== SUMMARY =="
echo "--- runner failed tests ---"
grep -E "^\s+[0-9]+ - .*\((Failed|Skipped)\)|tests passed|tests failed" "$OUT/run-console.log" | tail -6
echo "--- verbose failed tests ---"
grep -E "^\s+[0-9]+ - .*\((Failed|Skipped)\)|tests passed|tests failed" "$OUT/verbose-rerun.log" | tail -6
echo "--- guard selftest in verbose run ---"
grep -E "cases,.*failed|PASS: qa01_guard_selftest|FAIL: qa01_guard_selftest" "$OUT/verbose-rerun.log" | head -3
echo "--- registry FINAL_LIVE skip props ---"
python3 - "$OUT/registry-inspection.log" <<'PYEOF'
import json,sys
d=json.load(open(sys.argv[1]))
for t in d["tests"]:
    props={p["name"]:p["value"] for p in t.get("properties",[])}
    if "SKIP_REGULAR_EXPRESSION" in props or "FINAL_LIVE" in str(props.get("LABELS","")):
        print(f"  {t['name']}: LABELS={props.get('LABELS')} SKIP_REGULAR_EXPRESSION={props.get('SKIP_REGULAR_EXPRESSION')!r}")
PYEOF
echo "QA01R01A_FINAL_DONE"