#!/usr/bin/env bash
# QA01-R01D qualification on WSL2 (RTX 4090, sm_89).
#
# Covers:
#   D-04  build-evidence finalize + dispatch isolation with EXACT exit statuses
#         (default PRE_LIVE, host-only oracle_negative, FINAL_LIVE refused and
#         blocked) -- no rc=any, no retry masking, no real model.
#   D-03  >=100 repeated same-seed trials of the loop PRE_LIVE numerical suite
#         at idle AND under controlled competing synthetic allocation, for BOTH
#         the fixed kernel and a stock (reverted-loop_ops.cu) comparison binary;
#         every trial's output and exit code is retained; plus focused
#         compute-sanitizer (memcheck/racecheck/synccheck) on the fixed kernel.
#
# Fail-closed on required steps. A failed/unavailable required test is recorded
# as nonpassing, never retried until it passes. No model/adapter weights.
set -uo pipefail
cd "$HOME"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01r01d"
T00="$HOME/qwengine-t00"
CUDA_HOME="$T00/.cuda-toolkit/nvidia/cu13"
OUT="$HOME/qa01r01d-out"
TESTLOOP="$ROOT/build/tests/test_loop"
STOCK_SRC="$HOME/loop_ops_stock.cu"
export CUDA_VISIBLE_DEVICES=0

N_TRIALS="${N_TRIALS:-100}"
K_CONCURRENT="${K_CONCURRENT:-4}"
SAN_TIMEOUT="${SAN_TIMEOUT:-600}"
DO_STOCK_IDLE="${DO_STOCK_IDLE:-1}"

mkdir -p "$OUT/trials" "$OUT/sanitizer"

gpu_state() {
  date -u
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv 2>/dev/null \
    || nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv
}

echo "===== 0. finalize build evidence (commit 66188a0) ====="
{
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "commit: 66188a067d1a83445623a3c2ed89205c230d909b"
  echo "archive_sha256: 01f8154a660e9e1fc755a2f7a42672b08f6518a361f29c63f8eb65d69bb63ca9"
  echo "--- test_loop binary hash ---"
  ( cd "$ROOT" && sha256sum build/tests/test_loop )
  echo "--- source identity (pure archive tree) ---"
  ( cd "$ROOT" && sha256sum tests/test_loop.cu src/kernels/loop/loop_ops.cu src/kernels/loop/loop_ops.h )
  echo "--- ctest listing (loop / PRE_LIVE / total) ---"
  ctest --test-dir "$ROOT/build" -N 2>/dev/null | grep -iE 'loop|PRE_LIVE|Total Tests' || true
} 2>&1 | tee "$OUT/qual-build-evidence.log"

echo "===== GPU state BEFORE ====="
gpu_state 2>&1 | tee "$OUT/gpu-before.log"

# ---------------------------------------------------------------------------
# D-04: dispatch isolation with exact exit statuses. Each case is run once;
# its real exit code is recorded (no rc=any). Cases 3 and 4 never open a real
# artifact (refused before file access / missing mandatory path), so they are
# host-only and safe under the QA04 freeze.
# ---------------------------------------------------------------------------
echo "===== D-04 dispatch isolation (exact exit statuses) ====="
D04="$OUT/d04-dispatch.log"
: > "$D04"
d04_case() {
  local desc="$1"; shift
  echo "--- $desc ---"
  "$@"
  local rc=$?
  echo "EXIT_CODE=$rc"
  echo
}
{
  d04_case "[1] default dispatch: PRE_LIVE suite runs, FINAL_LIVE structurally deferred (expect 0)" \
    "$TESTLOOP"
  d04_case "[2] host-only oracle_negative run separately (expect 0)" \
    "$TESTLOOP" --subcase oracle_negative
  d04_case "[3] FINAL_LIVE refused: artifact path set WITHOUT allow flag -> fail-closed before any file open (expect nonzero)" \
    env QWENGINE_LOOP_ADAPTER_DIR=/nonexistent-qa01-r01d "$TESTLOOP" --subcase loop_weights_real
  d04_case "[4] FINAL_LIVE blocked: allow flag set WITHOUT path -> missing mandatory fixture (expect 2)" \
    env QWENGINE_ALLOW_FINAL_LIVE=1 "$TESTLOOP" --subcase loop_weights_real
} 2>&1 | tee -a "$D04"

# ---------------------------------------------------------------------------
# Save the fixed binary, then build the stock comparison binary by reverting
# loop_ops.cu to the pre-fix c1b701d version (WAR hazard + restrict lie),
# rebuilding test_loop, saving it, and restoring the fixed source.
# ---------------------------------------------------------------------------
echo "===== build stock-vs-fix comparison binaries ====="
{
  cp "$TESTLOOP" "$OUT/test_loop_fix"
  cp "$ROOT/src/kernels/loop/loop_ops.cu" "$OUT/loop_ops_fix.cu.bak"
  echo "--- swap in stock loop_ops.cu (c1b701d) ---"
  cp "$STOCK_SRC" "$ROOT/src/kernels/loop/loop_ops.cu"
  grep -n "return smem\[0\];" "$ROOT/src/kernels/loop/loop_ops.cu" | sed 's/^/  stock-has: /'
  ( cd "$ROOT" && cmake --build build --target test_loop 2>&1 | tail -4 )
  cp "$TESTLOOP" "$OUT/test_loop_stock"
  echo "--- restore fixed loop_ops.cu + rebuild ---"
  cp "$OUT/loop_ops_fix.cu.bak" "$ROOT/src/kernels/loop/loop_ops.cu"
  ( cd "$ROOT" && cmake --build build --target test_loop 2>&1 | tail -3 )
  echo "--- hashes ---"
  sha256sum "$OUT/test_loop_fix" "$OUT/test_loop_stock"
  echo "--- fixed kernel must NOT contain the racy 'return smem[0];' ---"
  echo "  fix occurrences: $(grep -c 'return smem\[0\];' "$OUT/loop_ops_fix.cu.bak")"
  echo "  stock occurrences: $(grep -c 'return smem\[0\];' "$STOCK_SRC")"
} 2>&1 | tee "$OUT/qual-stock-build.log"

# ---------------------------------------------------------------------------
# Trial runner. mode=idle: sequential. mode=contention: K_CONCURRENT concurrent
# instances per round (competing synthetic GPU allocation + SM contention).
# Every trial's stdout+stderr and exit code is retained under trials/<label>/.
# ---------------------------------------------------------------------------
run_trials() {
  local label="$1" binary="$2" mode="$3" n="$4"
  local dir="$OUT/trials/$label"
  mkdir -p "$dir"
  : > "$dir/SUMMARY.txt"
  local fails=0 i=0 rc
  if [[ "$mode" == "idle" ]]; then
    while [[ $i -lt $n ]]; do
      "$binary" >"$dir/trial_$(printf '%04d' "$i").log" 2>&1
      rc=$?
      echo "trial=$i rc=$rc" >> "$dir/SUMMARY.txt"
      [[ $rc -ne 0 ]] && fails=$((fails + 1))
      i=$((i + 1))
    done
  else
    while [[ $i -lt $n ]]; do
      local pids=() j=0 pid
      while [[ $j -lt $K_CONCURRENT && $i -lt $n ]]; do
        ( "$binary" >"$dir/trial_$(printf '%04d' "$i").log" 2>&1; echo $? >"$dir/trial_$(printf '%04d' "$i").rc" ) &
        pids+=($!)
        i=$((i + 1)); j=$((j + 1))
      done
      for pid in "${pids[@]}"; do wait "$pid"; done
    done
    local k
    for ((k = 0; k < n; k++)); do
      rc="$(cat "$dir/trial_$(printf '%04d' "$k").rc" 2>/dev/null || echo MISSING)"
      echo "trial=$k rc=$rc" >> "$dir/SUMMARY.txt"
      [[ "$rc" != "0" ]] && fails=$((fails + 1))
    done
  fi
  echo "SUMMARY label=$label mode=$mode binary=$binary trials=$n fails=$fails" | tee -a "$dir/SUMMARY.txt"
  echo "SUMMARY $label fails=$fails/$n"
}

echo "===== D-03 repeated trials (>= $N_TRIALS each condition) ====="
run_trials "fix-idle"         "$OUT/test_loop_fix"   idle        "$N_TRIALS"
run_trials "fix-contention"   "$OUT/test_loop_fix"   contention  "$N_TRIALS"
run_trials "stock-contention" "$OUT/test_loop_stock" contention  "$N_TRIALS"
if [[ "$DO_STOCK_IDLE" == "1" ]]; then
  run_trials "stock-idle"     "$OUT/test_loop_stock" idle        "$N_TRIALS"
fi

# ---------------------------------------------------------------------------
# D-03 sanitizer: focused compute-sanitizer on the FIXED kernel (workspace_entry
# is the primary block-reduction site). racecheck targets shared-memory races
# (the WAR hazard class), synccheck targets divergent __syncthreads, memcheck
# targets out-of-bounds. An unsupported/timeout tool is recorded explicitly,
# never silently represented as a pass.
# ---------------------------------------------------------------------------
echo "===== D-03 sanitizer (focused: fixed kernel, workspace_entry) ====="
SAN="$CUDA_HOME/bin/compute-sanitizer"
SAN_SUM="$OUT/sanitizer/SUMMARY.log"
: > "$SAN_SUM"
if [[ ! -x "$SAN" ]]; then
  echo "SANITIZER_UNSUPPORTED: compute-sanitizer not found at $SAN" | tee -a "$SAN_SUM"
else
  "$SAN" --version 2>&1 | head -3 | tee -a "$SAN_SUM"
  for tool in racecheck synccheck memcheck; do
    echo "--- compute-sanitizer --tool $tool test_loop --subcase workspace_entry (timeout ${SAN_TIMEOUT}s) ---" | tee -a "$SAN_SUM"
    timeout "$SAN_TIMEOUT" "$SAN" --tool "$tool" "$OUT/test_loop_fix" --subcase workspace_entry \
      >"$OUT/sanitizer/$tool.log" 2>&1
    trc=$?
    echo "tool=$tool rc=$trc (0=clean, 124=timeout)" | tee -a "$SAN_SUM"
    echo "  ERROR SUMMARY lines:" | tee -a "$SAN_SUM"
    grep -iE "error summary|race detected|execution barrier|invalid|LEAK SUMMARY" "$OUT/sanitizer/$tool.log" 2>/dev/null | head -8 | sed 's/^/    /' | tee -a "$SAN_SUM"
  done
fi

echo "===== GPU state AFTER ====="
gpu_state 2>&1 | tee "$OUT/gpu-after.log"

echo "===== QUALIFICATION COMPLETE ====="
echo "trial summaries:"
grep -h "^SUMMARY label" "$OUT/trials/"*/SUMMARY.txt 2>/dev/null | tee -a "$OUT/qual-final-summary.log"
echo "QA01_R01D_WSL_QUAL_DONE"