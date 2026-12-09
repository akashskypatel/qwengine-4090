#!/usr/bin/env bash
# QA01 PRE_LIVE qualification run on WSL2 (RTX 4090, sm_89).
#
# Runs tests/qa01_pre_live.sh (env hygiene + inventory check + filtered
# ctest -L '^PRE_LIVE' only — never unrestricted CTest) against the freshly
# built candidate tree, on the qualification GPU.
#
# t00_repro exclusion: per the review disposition, the historical F01/F02
# reproductions are NOT re-run (no code change since the T00-R01 PASS;
# evidence referenced instead). The exclusion is explicit and recorded.
set -uo pipefail
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01"
OUT="$HOME/qa01-out"

# Force device 0 = RTX 4090 (sm_89 build; the RTX 3080 is SM 8.6 and cannot
# run sm_89 code — recorded in the evidence).
export CUDA_VISIBLE_DEVICES=0

echo "== pre-run GPU state =="
{
  date -u
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv
} | tee "$OUT/gpu-before.log"

echo "== env hygiene + reference/inventory + filtered PRE_LIVE run =="
rc=0
bash "$ROOT/tests/qa01_pre_live.sh" --build-dir "$ROOT/build" \
  --ctest-exclude '^t00_repro$' 2>&1 | tee "$OUT/qa01-pre-live-run.log" || rc=$?

echo "== post-run GPU state =="
{
  date -u
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv
} | tee "$OUT/gpu-after.log"

echo "== QA01 PRE_LIVE run exit: $rc =="
echo "QA01_WSL_RUN_EXIT=$rc"
exit "$rc"
