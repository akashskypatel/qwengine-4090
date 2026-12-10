#!/usr/bin/env bash
# QA01-R01B PRE_LIVE qualification run on WSL2 (RTX 4090, sm_89).
#
# Runs tests/qa01_pre_live.sh (env hygiene + synthetic MRoPE oracle fixture
# supply + reference/inventory checks + filtered ctest -L '^PRE_LIVE' only —
# never unrestricted CTest) against the freshly built candidate tree, on the
# qualification GPU. The runner's step 3 generates the independent oracle and
# exports QWENGINE_VISION_MROPE_ORACLE, so vision_mrope / vision_mrope.mrope_parity
# must no longer be BLOCKED.
#
# t00_repro exclusion: per the review disposition (carried forward from R01A),
# the historical F01/F02 reproductions are NOT re-run (no code change since the
# T00-R01 PASS; evidence referenced instead). The exclusion is explicit and
# recorded. (R01C will replace arbitrary exclusions with an approved manifest.)
set -uo pipefail
cd "$HOME"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01"
OUT="$HOME/qa01r01b-out"

# Force device 0 = RTX 4090 (sm_89 build; the RTX 3080 is SM 8.6 and cannot
# run sm_89 code — recorded in the evidence).
export CUDA_VISIBLE_DEVICES=0

echo "== pre-run GPU state =="
{
  date -u
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv
} | tee "$OUT/gpu-before.log"

echo "== env hygiene + oracle fixture supply + reference/inventory + filtered PRE_LIVE run =="
rc=0
bash "$ROOT/tests/qa01_pre_live.sh" --build-dir "$ROOT/build" \
  --ctest-exclude '^t00_repro$' 2>&1 | tee "$OUT/qa01-pre-live-run.log" || rc=$?

echo "== post-run GPU state =="
{
  date -u
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv
} | tee "$OUT/gpu-after.log"

echo "== R01B focus: standalone guard selftest (B-03/B-04/B-05 acceptance) =="
gs_rc=0
python3 "$ROOT/tests/qa01_guard_selftest.py" \
  --tests-dir "$ROOT/build/tests" \
  --generator "$ROOT/tests/qa01_mrope_reference.py" \
  2>&1 | tee "$OUT/guard-selftest-standalone.log" || gs_rc=$?
echo "GUARD_SELFTEST_STANDALONE_EXIT=$gs_rc"

echo "== R01B focus: vision_mrope suite + independent subcase entries (explicit) =="
vm_rc=0
{
  echo "--- test_vision_mrope default dispatch, oracle NOT set in this shell: proves the missing-oracle BLOCKED path ---"
  "$ROOT/build/tests/test_vision_mrope"; echo "vision_default_rc=$?"
  echo "--- test_vision_mrope --subcase mrope_parity WITH the generated oracle ---"
  QWENGINE_VISION_MROPE_ORACLE="$ROOT/build/qa01-fixtures/qa01_mrope_oracle_v1.bin" \
    "$ROOT/build/tests/test_vision_mrope" --subcase mrope_parity; echo "vision_parity_rc=$?"
  echo "--- test_vision_mrope --subcase embed_inject (no fixture) ---"
  "$ROOT/build/tests/test_vision_mrope" --subcase embed_inject; echo "vision_embed_rc=$?"
} 2>&1 | tee "$OUT/vision-mrope-focus.log" || vm_rc=$?

echo "== QA01-R01B PRE_LIVE run exit: $rc =="
echo "QA01_R01B_WSL_RUN_EXIT=$rc"
exit "$rc"