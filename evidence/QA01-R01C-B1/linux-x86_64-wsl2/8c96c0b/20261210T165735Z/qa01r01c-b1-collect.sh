#!/usr/bin/env bash
# QA01-R01C-B1 evidence collection: copy the build/qual + B1 identity
# diagnostic logs, capture the full host-test logs (guard incl. the new
# directory/FIFO gate cases / oracle host incl. the new bounded-file boundary
# section / inventory 94+ cases / reference 26 cases / the NEW fixture
# identity selftest / dispatch host + plan export), the normalized plan v4
# excerpt and the recorded strict diagnostic. Every case runs from a clean
# QWENGINE_* env; no real artifact is ever reachable (QA04 freeze).
set -uo pipefail
ROOT="$HOME/qwengine-qa01r01c-b1"
OUT="$HOME/qa01r01c-b1-out"
BUILD="$ROOT/build"
EV_ROOT="/mnt/c/Users/Akash/.traycer/worktrees/akashskypatel__qwengine-4090/traycer-qwengine-4090-dapper-sparrow-98d6792cc77b/evidence/QA01-R01C-B1/linux-x86_64-wsl2/8c96c0b"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
EV="$EV_ROOT/$TS"
FIXDIR="$BUILD/qa01-fixtures"
BIN="$BUILD/tests"
PY="$HOME/qwengine-t00/.tools/venv/bin/python"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"

mkdir -p "$EV"

echo "== 0. copy build/qual + B1 diagnostic logs to the evidence dir =="
for f in metadata.log config-dev.txt configure.log compile-check.log build-all.log \
         hashes-dev-tests.txt ubsan-check.txt ctest-list.txt qual.log \
         source-identity.log tool-identity.log \
         plan-export.json plan-export.log checker-plan-bound.log plan-verify.log \
         strict-diagnostic.log fixture-identity.log reference-pin.log \
         plan.json plan-strict.json; do
  if [[ -f "$OUT/$f" ]]; then cp "$OUT/$f" "$EV/"; else echo "NOTE: missing log: $f"; fi
done
cp "$FIXDIR"/*.provenance.json "$EV/" 2>/dev/null || echo "NOTE: no provenance sidecars found"

clean_qw() {
  for v in QWENGINE_ALLOW_FINAL_LIVE QWENGINE_MODEL_DIR QWENGINE_LOOP_ADAPTER_DIR \
           QWENGINE_TOKENIZER_DIR QWENGINE_VISION_GOLDEN QWENGINE_VISION_MOCK_GOLDEN \
           QWENGINE_VISION_MROPE_ORACLE QWENGINE_QA01_MOCK_LOADER; do unset "$v"; done
}
export CUDA_VISIBLE_DEVICES=0

echo "== 1. guard selftest full output (84+ cases incl. the B1 directory/FIFO gate) =="
{
  echo "=== qa01_guard_selftest full output (R02 matrix + B1 bounded gate cases) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_guard_selftest.py" --tests-dir "$BIN" \
    --generator "$ROOT/tests/qa01_mrope_reference.py"; echo "rc=$?"
} > "$EV/guard-selftest.log" 2>&1

echo "== 2. oracle host test direct (B1 bounded-file boundary section; UBSan halt) =="
{
  echo "=== qa01_oracle_host_test direct run (full output incl. the B1 boundary section) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  # The boundary section needs the wrapper's fixture set: generate the valid
  # controls + every negative class from the sanctioned generator into a temp
  # dir (the SAME generation the wrapper performs), then run the binary.
  T="$(mktemp -d)"
  "$PY" - "$ROOT/tests/qa01_mrope_reference.py" "$T" <<'PYEOF'
import subprocess, sys
from pathlib import Path
gen = Path(sys.argv[1]); td = Path(sys.argv[2])
sys.path.insert(0, str(gen.parent))
import qa01_mrope_reference as g
def generate(name, extra):
    out = td / name
    r = subprocess.run([sys.executable, str(gen), "--out", str(out)] + extra,
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"generation failed for {name}: {r.stderr}"
generate("oracle_valid.bin", [])
for mode in sorted(g.NEGATIVE_MODES):
    generate(f"oracle_neg_{mode}.bin", ["--negative", mode])
generate("golden_valid.bin", ["--golden"])
for mode in sorted(g.NEGATIVE_MODES_GOLDEN):
    generate(f"golden_neg_{mode}.bin", ["--golden", "--golden-negative", mode])
print(f"generated {len(list(td.iterdir()))} fixtures from the sanctioned generator")
PYEOF
  UBSAN_OPTIONS=halt_on_error=1 "$BIN/qa01_oracle_host_test" --fixture-dir "$T"; echo "rc=$?"
  rm -rf -- "$T"
} > "$EV/oracle-host-boundary.log" 2>&1

echo "== 3. oracle host selftest wrapper (check-count reconciliation) =="
{
  echo "=== qa01_oracle_host_selftest full output (UBSan, required-case-set floor) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_oracle_host_selftest.py" --tests-dir "$BIN" \
    --generator "$ROOT/tests/qa01_mrope_reference.py" 2>&1 | tail -25; echo "rc=${PIPESTATUS[0]}"
} > "$EV/host-selftest.log" 2>&1

echo "== 4. inventory selftest full output (94+ cases incl. the B1 identity layer) =="
{
  echo "=== qa01_inventory_check_selftest full output ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_inventory_check_selftest.py"; echo "rc=$?"
} > "$EV/inventory-selftest.log" 2>&1

echo "== 5. reference selftest full output (26 cases incl. the C-05 pin/binding cases) =="
{
  echo "=== qa01_reference_check_selftest full output ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_reference_check_selftest.py"; echo "rc=$?"
} > "$EV/reference-selftest.log" 2>&1

echo "== 6. fixture identity selftest full output (NEW B1 entry) =="
{
  echo "=== qa01_fixture_identity_selftest full output ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_fixture_identity.py" --selftest; echo "rc=$?"
} > "$EV/fixture-identity-selftest.log" 2>&1

echo "== 7. dispatch host selftest + the B1 plan export =="
{
  echo "=== qa01_dispatch_host_test direct run (full output; UBSan build) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  UBSAN_OPTIONS=halt_on_error=1 "$BIN/qa01_dispatch_host_test"; echo "rc=$?"
  echo
  echo "--- --export-plan (the B1 actual shared-source plan export) ---"
  "$BIN/qa01_dispatch_host_test" --export-plan; echo "rc=$?"
  echo
  echo "--- refusal preserved: any other argument is rejected ---"
  "$BIN/qa01_dispatch_host_test" --bogus 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
} > "$EV/dispatch-host-selftest.log" 2>&1

echo "== 8. normalized plan v4 excerpt (expected vs observed + integrity bindings) =="
{
  echo "=== QA01-R01C-B1 normalized plan v4 excerpt ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" - "$EV/plan.json" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
print(f"version: {doc['version']}, entry_count: {doc['entry_count']}, tasks: {len(doc['tests'])}")
print(f"inventory_sha256: {doc['inventory_sha256']}")
print(f"content_sha256:   {doc['content_sha256']}")
print(f"registry_source:  {doc['registry_source']}")
print(f"strict:           {doc['strict']}, identity_pins: {doc['identity_pins']}")
et = doc.get("enumeration_tool")
if et:
    print(f"enumeration_tool:  {et['resolved_path']} sha256={et['sha256']}")
for t in doc["tests"]:
    if t["name"] in ("loop", "text_and_spec", "vision_mrope", "qa01_fixture_identity_selftest"):
        obs = t.get("observed", {})
        ident = obs.get("identity", {})
        iddesc = "; ".join(f"{k}={v.get('resolved_path','?')}@{v.get('sha256','?')[:12]}"
                           for k, v in ident.items())
        print(f'{t["name"]}: phase={t["phase"]} selected={t["selected_subcases"]} '
              f'nonqualifying={obs.get("nonqualifying")}')
        print(f'    observed command: {obs.get("command")}')
        print(f'    observed identities: {iddesc}')
PYEOF
  echo
  echo "--- strict diagnostic plan excerpt (the recorded NON-QUALIFYING strict run) ---"
  "$PY" - "$EV/plan-strict.json" <<'PYEOF'
import json, sys
doc = json.load(open(sys.argv[1]))
print(f"strict: {doc['strict']}, identity_pins: {doc['identity_pins']}, "
      f"plan_export: {doc['plan_export']}")
PYEOF
} > "$EV/normalized-plan.log" 2>&1

# Copy the run scripts into the evidence dir (reproducibility).
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-b1-build.sh "$EV/" 2>/dev/null || true
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-b1-qual.sh "$EV/" 2>/dev/null || true
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-b1-collect.sh "$EV/" 2>/dev/null || true

echo COLLECTION_DONE
echo "EV=$EV"
ls -la "$EV"
