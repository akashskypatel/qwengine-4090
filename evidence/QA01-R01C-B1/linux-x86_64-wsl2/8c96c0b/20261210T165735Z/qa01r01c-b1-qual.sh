#!/usr/bin/env bash
# QA01-R01C-B1 qualification run on WSL2 (RTX 4090, sm_89).
#
# Runs the SANCTIONED pre-live runner (tests/qa01_pre_live.sh — UNCHANGED,
# diagnostic/non-qualifying until B2) against the sha-pinned candidate tree,
# then records the B1 identity diagnostics (explicitly NON-QUALIFYING — the
# runner itself is not switched to strict; B2 consumes the strict mode):
#   1. the actual shared-source plan export (qa01_dispatch_host_test
#      --export-plan) bound against the inventory (--plan-export);
#   2. the normalized plan v4 dump + --verify-plan re-verification (positive);
#   3. the STRICT diagnostic checker run with the committed identity pins
#      (interpreter + enumeration-tool identities must match the pins on this
#      host; NON-QUALIFYING — recorded, not a qualification pass);
#   4. fixture identity verification (oracle + legacy golden, supplied by the
#      runner) against the committed pins — C-08 byte identity on the
#      qualification host;
#   5. the reference-manifest pin anchor check (the committed reference
#      manifest's sha256 == the committed pin — the QA04-scope anchor is
#      valid; the full manifest check stays SKIPPED: the stock runtime
#      manifest is QA04 scope, not fetched).
#
# Clean-room env: every QWENGINE_* var unset BEFORE the runner (the runner
# unsets them again internally) and CUDA_VISIBLE_DEVICES=0 pinned. No model
# fetch, no model load, no inference, no real artifact, no unrestricted CTest.
set -uo pipefail
cd "$HOME"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"
source /opt/rh/gcc-toolset-14/enable 2>/dev/null || true

ROOT="$HOME/qwengine-qa01r01c-b1"
OUT="$HOME/qa01r01c-b1-out"
BUILD="$ROOT/build"
VENV_PY="$HOME/qwengine-t00/.tools/venv/bin/python"

mkdir -p "$OUT"

# Clean-room env hygiene (mirror of the runner's step 2, applied BEFORE the
# runner so nothing inherited can leak into it or into the captured evidence;
# QA01-R01C-A / C-09a: UNCONDITIONAL unset incl. empty-valued vars).
for var in QWENGINE_ALLOW_FINAL_LIVE QWENGINE_MODEL_DIR QWENGINE_LOOP_ADAPTER_DIR \
           QWENGINE_TOKENIZER_DIR QWENGINE_VISION_GOLDEN QWENGINE_VISION_MOCK_GOLDEN \
           QWENGINE_VISION_MROPE_ORACLE QWENGINE_QA01_MOCK_LOADER; do
  if [[ -n "${!var+x}" ]]; then
    echo "unset $var (was set — refused for the pre-live run)"
  fi
  unset "$var"
done
export CUDA_VISIBLE_DEVICES=0

rc=0
echo "== QA01-R01C-B1 qualification: sanctioned pre-live runner (diagnostic) =="
echo "build: $BUILD"
echo "start_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "--- gpu baseline (name, uuid, driver, memory.free) ---"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv

bash "$ROOT/tests/qa01_pre_live.sh" --build-dir "$BUILD" --python3 "$VENV_PY" \
  2>&1 | tee "$OUT/qual.log" || rc=$?

echo "--- gpu after (name, uuid, driver, memory.free) ---"
/usr/lib/wsl/lib/nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv 2>/dev/null \
  || nvidia-smi --query-gpu=name,uuid,driver_version,memory.free --format=csv
echo "end_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "QUAL_RC=$rc"

if [[ "$rc" -ne 0 ]]; then
  echo "B1 diagnostics skipped: the diagnostic qualification run did not pass" >&2
  echo QA01_R01C_B1_QUAL_DONE
  exit "$rc"
fi

# ---------------------------------------------------------------------------
# B1 recorded identity diagnostics (NON-QUALIFYING — recorded evidence)
# ---------------------------------------------------------------------------
b1rc=0

echo
echo "== B1-1. actual shared-source plan export + inventory binding =="
"$BUILD/tests/qa01_dispatch_host_test" --export-plan > "$OUT/plan-export.json" 2>"$OUT/plan-export.err" \
  || { echo "FATAL: plan export failed" >&2; b1rc=1; }
python -c "import json,sys; d=json.load(open('$OUT/plan-export.json')); print('plan export ok: plans =', sorted(d['plans'].keys()))" \
  2>&1 | tee -a "$OUT/plan-export.log" || b1rc=1
python "$ROOT/tests/qa01_inventory_check.py" --build-dir "$BUILD" \
  --inventory "$ROOT/tests/qa01_test_inventory.json" \
  --plan-export "$OUT/plan-export.json" --dump-plan "$OUT/plan.json" \
  2>&1 | tee "$OUT/checker-plan-bound.log" || b1rc=1

echo
echo "== B1-2. normalized plan v4 re-verification (positive) =="
python "$ROOT/tests/qa01_inventory_check.py" --verify-plan "$OUT/plan.json" \
  2>&1 | tee "$OUT/plan-verify.log" || b1rc=1

echo
echo "== B1-3. STRICT diagnostic checker run with the committed identity pins (NON-QUALIFYING) =="
python "$ROOT/tests/qa01_inventory_check.py" --build-dir "$BUILD" \
  --inventory "$ROOT/tests/qa01_test_inventory.json" \
  --strict --identity-pins "$ROOT/tests/qa01_b1_identity_pins.json" \
  --plan-export "$OUT/plan-export.json" --dump-plan "$OUT/plan-strict.json" \
  2>&1 | tee "$OUT/strict-diagnostic.log" || b1rc=1

echo
echo "== B1-4. fixture identity vs the committed pins (runner-supplied fixtures) =="
FIXDIR="$BUILD/qa01-fixtures"
ls -la "$FIXDIR" 2>&1 | tee "$OUT/fixture-identity.log"
for role_file in "oracle:qa01_mrope_oracle_v1.bin" "legacy_golden:qa01_legacy_golden.bin"; do
  role="${role_file%%:*}"; file="${role_file##*:}"
  if [[ -f "$FIXDIR/$file" ]]; then
    python "$ROOT/tests/qa01_fixture_identity.py" --role "$role" \
      --fixture "$FIXDIR/$file" --generator "$ROOT/tests/qa01_mrope_reference.py" \
      --pins "$ROOT/tests/qa01_b1_identity_pins.json" 2>&1 | tee -a "$OUT/fixture-identity.log" \
      || b1rc=1
  else
    echo "FATAL: runner-supplied fixture missing: $FIXDIR/$file" >&2 | tee -a "$OUT/fixture-identity.log"
    b1rc=1
  fi
done

echo
echo "== B1-5. reference-manifest pin anchor (the QA04-scope anchor is valid) =="
python - "$ROOT" <<'PYEOF' 2>&1 | tee "$OUT/reference-pin.log"
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1])
pins = json.loads((root / "tests" / "qa01_b1_identity_pins.json").read_text(encoding="utf-8"))
ref = root / "evidence" / "T00-R01" / "reference-manifest.json"
actual = hashlib.sha256(ref.read_bytes()).hexdigest()
pinned = pins["reference_manifest"]["sha256"]
ok = actual == pinned
print(f"{'ok  ' if ok else 'FAIL'}: committed reference manifest sha256 == committed pin: {actual}")
if not ok:
    print(f"      pin records: {pinned}")
# The FULL manifest check stays SKIPPED (recorded): the stock runtime-manifest
# is QA04 scope (not fetched); the pin anchor above is the B1 deliverable.
print("note: the full --mode manifest check stays SKIPPED — the stock runtime-manifest is QA04 scope (not fetched)")
sys.exit(0 if ok else 1)
PYEOF
[[ "${PIPESTATUS[0]}" -eq 0 ]] || b1rc=1

echo
echo "B1 diagnostics rc=$b1rc (recorded NON-QUALIFYING — the runner stays diagnostic until B2)"
echo QA01_R01C_B1_QUAL_DONE
exit "$b1rc"
