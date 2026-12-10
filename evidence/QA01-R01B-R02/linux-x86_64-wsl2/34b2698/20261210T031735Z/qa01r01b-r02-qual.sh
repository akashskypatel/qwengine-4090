#!/usr/bin/env bash
# QA01-R01B-R02 qualification run on WSL2 (RTX 4090, sm_89).
#
# Runs the SANCTIONED pre-live runner (tests/qa01_pre_live.sh) against the
# sha-pinned candidate tree: env hygiene, synthetic fixture supply (QWMO
# oracle + synthetic legacy golden — model-free), inventory check, and the
# filtered PRE_LIVE CTest allowlist ONLY (never unrestricted CTest; QA04
# freeze). Clean-room env: every QWENGINE_* var unset BEFORE the runner (the
# runner unsets them again internally) and CUDA_VISIBLE_DEVICES=0 pinned.
# No model fetch, no model load, no inference, no real artifact.
#
# Source identity: the tree is the pure `git archive 34b2698...` export whose
# sha256 the BUILD script verified fail-closed (the runner's reference-
# identity step stays SKIPPED/recorded because --mode all additionally
# requires the T00 reference manifest, which is R01C/QA04 scope).
set -uo pipefail
cd "$HOME"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01b-r02"
OUT="$HOME/qa01r01b-r02-out"
BUILD="$ROOT/build"
VENV_PY="$HOME/qwengine-t00/.tools/venv/bin/python"

mkdir -p "$OUT"

# Clean-room env hygiene (mirror of the runner's step 2, applied BEFORE the
# runner so nothing inherited can leak into it or into the captured evidence).
for var in QWENGINE_ALLOW_FINAL_LIVE QWENGINE_MODEL_DIR QWENGINE_LOOP_ADAPTER_DIR \
           QWENGINE_TOKENIZER_DIR QWENGINE_VISION_GOLDEN QWENGINE_VISION_MROPE_ORACLE \
           QWENGINE_QA01_MOCK_LOADER; do
  if [[ -n "${!var:-}" ]]; then
    echo "unset $var (was set — refused for the pre-live run)"
    unset "$var"
  fi
done
export CUDA_VISIBLE_DEVICES=0

echo "== QA01-R01B-R02 qualification: sanctioned pre-live runner =="
echo "build: $BUILD"
echo "start_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "--- gpu baseline (name, uuid, driver, memory.free) ---"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv

rc=0
bash "$ROOT/tests/qa01_pre_live.sh" --build-dir "$BUILD" --python3 "$VENV_PY" \
  2>&1 | tee "$OUT/qual.log" || rc=$?

echo "--- gpu after (name, uuid, driver, memory.free) ---"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv
echo "end_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "QUAL_RC=$rc"
echo QA01_R01B_R02_QUAL_DONE
exit "$rc"