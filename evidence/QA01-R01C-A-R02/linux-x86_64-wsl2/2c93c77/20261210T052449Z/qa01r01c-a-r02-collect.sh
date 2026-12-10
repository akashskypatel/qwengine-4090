#!/usr/bin/env bash
# QA01-R01C-A-R02 evidence collection: copy the build/qual logs + fixture
# provenance, capture the full host-test logs (guard / host / inventory /
# reference selftests + live inventory check + the NEW dispatch host test +
# the normalized plan dump) and the R02 dispatch capture (exact default
# selection under clean AND contaminated env via the host contract test,
# ledger classification, gate decisions, freeze closure, mock exactly-once,
# argv negatives, live-registry property allow-list audit, CTest property
# masking fixture). Every dispatch case runs from a clean QWENGINE_* env;
# no real artifact is ever reachable (fake dirs only; QA04 freeze).
set -uo pipefail
ROOT="$HOME/qwengine-qa01r01c-a-r02"
OUT="$HOME/qa01r01c-a-r02-out"
BUILD="$ROOT/build"
EV="/mnt/c/Users/Akash/.traycer/worktrees/akashskypatel__qwengine-4090/traycer-qwengine-4090-dapper-sparrow-98d6792cc77b/evidence/QA01-R01C-A-R02/linux-x86_64-wsl2/2c93c77/20261210T052449Z"
FIXDIR="$BUILD/qa01-fixtures"
BIN="$BUILD/tests"
PY="$HOME/qwengine-t00/.tools/venv/bin/python"
export PATH="$HOME/qwengine-t00/.tools/venv/bin:$HOME/.local/bin:$PATH"

mkdir -p "$OUT" "$EV"

echo "== 0. copy build/qual logs + fixture provenance sidecars to the evidence dir =="
for f in metadata.log config-dev.txt configure.log compile-check.log build-all.log \
         hashes-dev-tests.txt ubsan-check.txt ctest-list.txt qual.log; do
  if [[ -f "$OUT/$f" ]]; then cp "$OUT/$f" "$EV/"; else echo "NOTE: missing build log: $f"; fi
done
cp "$FIXDIR"/*.provenance.json "$EV/" 2>/dev/null || echo "NOTE: no provenance sidecars found"

clean_qw() {
  for v in QWENGINE_ALLOW_FINAL_LIVE QWENGINE_MODEL_DIR QWENGINE_LOOP_ADAPTER_DIR \
           QWENGINE_TOKENIZER_DIR QWENGINE_VISION_GOLDEN QWENGINE_VISION_MOCK_GOLDEN \
           QWENGINE_VISION_MROPE_ORACLE QWENGINE_QA01_MOCK_LOADER; do unset "$v"; done
}
export CUDA_VISIBLE_DEVICES=0
FAKE_MODEL="$(mktemp -d)"; FAKE_ADAPTER="$(mktemp -d)"; FAKE_TOKENIZER="$(mktemp -d)"
MOCK_GOLDEN="$FIXDIR/qa01_legacy_golden.bin"   # supplied by runner step 3b (MOCK role)

{
  echo "=== QA01-R01C-A-R02 dispatch capture (CA2-01..04 behaviors) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "source: commit 2c93c77590ac4b6d69193ecfc213a97d48b5d8cc (archive sha256 e1ec6b19...)"
  echo "binaries: sha256 in hashes-dev-tests.txt"
  echo

  echo "--- A. host dispatch contract test (CA2-04): exact default selection under clean AND"
  echo "       contaminated env, zero gate/loader/mock calls, real mock boundary exact counts,"
  echo "       real gate decisions, ledger classification (CA2-02), altered-plan detection ---"
  clean_qw
  "$BIN/qa01_dispatch_host_test"; echo "rc=$?"
  echo

  echo "--- B. explicit FINAL_LIVE deferral => RESERVED skip exit 3 (C-02) ---"
  clean_qw
  "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- C. loop freeze closure: allow + fake adapter dir => refused before any artifact access (C-10a) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_LOOP_ADAPTER_DIR="$FAKE_ADAPTER" \
    "$BIN/test_loop" --subcase loop_weights_real; echo "rc=$?"
  echo

  echo "--- D. text freeze closure: allow + fake tokenizer dir => refused (C-10a) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_TOKENIZER_DIR="$FAKE_TOKENIZER" \
    "$BIN/test_text_and_spec" --subcase frontend; echo "rc=$?"
  echo

  echo "--- E. vision freeze closure: allow + fake model dir => refused before fixture resolution (C-10a) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_MODEL_DIR="$FAKE_MODEL" \
    "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- F. B2-C01 P0: EMPTY mock flag under real selection => refused (never falls through to real mode) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_MODEL_DIR="$FAKE_MODEL" QWENGINE_QA01_MOCK_LOADER="" \
    "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- G. role separation: mock subcase with ONLY the real-role golden => BLOCKED (mock channel absent) ---"
  clean_qw
  QWENGINE_VISION_GOLDEN="$MOCK_GOLDEN" \
    "$BIN/test_vision_mrope" --subcase vision_fixture_mock; echo "rc=$?"
  echo

  echo "--- H. role separation: mock subcase + MOCK-role golden + real-role golden (contaminated) => exactly-once, MOCK channel only ---"
  clean_qw
  QWENGINE_VISION_GOLDEN="$MOCK_GOLDEN" QWENGINE_VISION_MOCK_GOLDEN="$MOCK_GOLDEN" \
    "$BIN/test_vision_mrope" --subcase vision_fixture_mock; echo "rc=$?"
  echo

  echo "--- I. argv negatives (C-03, now over the shared plan_dispatch contract): unknown / duplicate / trailing / non-exclusive help => rc=1 before any callback ---"
  clean_qw
  "$BIN/test_vision_mrope" --bogus 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
  "$BIN/test_vision_mrope" --subcase embed_inject --subcase mrope_parity 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
  "$BIN/test_vision_mrope" --subcase embed_inject trailing 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
  "$BIN/test_vision_mrope" --help --list-subcases 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
  echo

  echo "--- J. host-test argv negatives (C-03): duplicate + missing --fixture-dir => rc=1 ---"
  clean_qw
  "$BIN/qa01_oracle_host_test" --fixture-dir "$FIXDIR" --fixture-dir "$FIXDIR" 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
  "$BIN/qa01_oracle_host_test" 2>&1 | head -2; echo "rc=${PIPESTATUS[0]}"
  echo

  echo "--- K. loop oracle_negative host-only dispatch under contamination => exact rc=0 (C-09b) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_LOOP_ADAPTER_DIR="$FAKE_ADAPTER" QWENGINE_QA01_MOCK_LOADER=1 \
    "$BIN/test_loop" --subcase oracle_negative 2>&1 | tail -3; echo "rc=${PIPESTATUS[0]}"
  echo

  echo "--- L. live-registry property audit (CA2-02 CLOSED allow-list): only LABELS /"
  echo "       WORKING_DIRECTORY / SKIP_RETURN_CODE may appear; skip code integer 3 on exactly"
  echo "       the FINAL_LIVE entries; no WILL_FAIL / regex / ENVIRONMENT / FIXTURES / DEPENDS / DISABLED ---"
  REG_JSON="$(mktemp)"
  ctest --test-dir "$BUILD" --show-only=json-v1 2>/dev/null > "$REG_JSON"
  "$PY" - "$REG_JSON" <<'PYEOF'
import json, sys
ALLOWED = {"LABELS", "WORKING_DIRECTORY", "SKIP_RETURN_CODE"}
d = json.load(open(sys.argv[1]))
outside = []
skips = []
for t in d["tests"]:
    props = {p["name"]: p.get("value") for p in (t.get("properties") or [])}
    for name in props:
        if name not in ALLOWED:
            outside.append((t["name"], name))
    if "SKIP_RETURN_CODE" in props:
        skips.append((t["name"], props["LABELS"], props["SKIP_RETURN_CODE"]))
print(f"entries: {len(d['tests'])}")
print(f"properties outside the closed allow-list: {outside or 'none'}")
for name, labels, skip in skips:
    print(f"{name}: labels={labels} SKIP_RETURN_CODE={skip!r}")
PYEOF
  rm -f -- "$REG_JSON"
  echo
} > "$EV/r02-dispatch.log" 2>&1

echo "== M. normalized expected execution plan dump (CA2-03: preserved for C-B) =="
{
  echo "=== QA01-R01C-A-R02 normalized plan dump ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_inventory_check.py" --build-dir "$BUILD" \
    --inventory "$ROOT/tests/qa01_test_inventory.json" \
    --dump-plan "$EV/normalized-plan.json"; echo "rc=$?"
  echo "--- normalized-plan.json (excerpt: the dispatcher entries' selected_subcases) ---"
  "$PY" - <<'PYEOF'
import json
doc = json.load(open("/mnt/c/Users/Akash/.traycer/worktrees/akashskypatel__qwengine-4090/traycer-qwengine-4090-dapper-sparrow-98d6792cc77b/evidence/QA01-R01C-A-R02/linux-x86_64-wsl2/2c93c77/20261210T052449Z/normalized-plan.json"))
print(f"version: {doc['version']}, entries: {len(doc['tests'])}")
for t in doc["tests"]:
    if t["name"] in ("loop", "text_and_spec", "vision_mrope", "qa01_dispatch_host_selftest"):
        print(f'{t["name"]}: phase={t["phase"]} selected={t["selected_subcases"]} args={t["args"]} skip={t["skip_return_code"]}')
PYEOF
} > "$EV/normalized-plan.log" 2>&1

echo "== N. C-02 synthetic CTest fixture (token in path/error + exit 1/2 => Failed; exit 3 + SKIP_RETURN_CODE => Skipped) =="
{
  echo "=== QA01-R01C-A C-02 synthetic CTest fixture ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  T="$(mktemp -d)"
  printf 'import sys\nsys.stderr.write("QA01-DEFERRED-LIVE token inside an error message\\n")\nsys.exit(1)\n' > "$T/token_fail.py"
  printf 'import sys\nsys.stderr.write("QA01-DEFERRED-LIVE token inside an error message\\n")\nsys.exit(2)\n' > "$T/token_fail2.py"
  printf 'import sys\nsys.exit(1)\n' > "$T/QA01-DEFERRED-LIVE_path.py"
  cat > "$T/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.20)
project(qa01_ctest_fixture C)
enable_testing()
add_test(NAME tokfail_1 COMMAND "$PY" "$T/token_fail.py")
add_test(NAME tokfail_2 COMMAND "$PY" "$T/token_fail2.py")
add_test(NAME tokfail_path COMMAND "$PY" "$T/QA01-DEFERRED-LIVE_path.py")
add_test(NAME tokdefer COMMAND "$PY" -c "import sys; sys.exit(3)")
set_tests_properties(tokdefer PROPERTIES SKIP_RETURN_CODE 3)
EOF
  cmake -S "$T" -B "$T/build" >/dev/null 2>&1
  ctest --test-dir "$T/build" --output-junit "$T/results.xml" 2>&1 | tail -14
  echo "--- junit result lines ---"
  "$PY" - <<PYEOF
import xml.etree.ElementTree as ET
root = ET.parse("$T/results.xml").getroot()
for tc in root.iter("testcase"):
    status = ("Failed" if tc.find("failure") is not None else
              "Skipped" if tc.find("skipped") is not None else
              "Error" if tc.find("error") is not None else "Passed")
    print(f'{tc.get("name")}: {status}')
PYEOF
  rm -rf -- "$T"
} > "$EV/ctest-skip-fixture.log" 2>&1

echo "== O. full host-test logs (case-by-case) =="
{
  echo "=== qa01_guard_selftest full output (R02 case matrix incl. the CTest property masking fixture) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_guard_selftest.py" --tests-dir "$BIN" \
    --generator "$ROOT/tests/qa01_mrope_reference.py"; echo "rc=$?"
} > "$EV/guard-selftest.log" 2>&1

{
  echo "=== qa01_oracle_host_selftest full output (UBSan, required-case-set floor) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  "$PY" "$ROOT/tests/qa01_oracle_host_selftest.py" --tests-dir "$BIN" \
    --generator "$ROOT/tests/qa01_mrope_reference.py" 2>&1 | tail -20; echo "rc=${PIPESTATUS[0]}"
} > "$EV/host-selftest.log" 2>&1

{
  echo "=== qa01_inventory_check_selftest full output (75 cases) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_inventory_check_selftest.py"; echo "rc=$?"
} > "$EV/inventory-selftest.log" 2>&1

{
  echo "=== qa01_mrope_reference_selftest full output ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_mrope_reference.py" --selftest 2>&1 | tail -6; echo "rc=${PIPESTATUS[0]}"
} > "$EV/reference-selftest.log" 2>&1

{
  echo "=== live inventory check: v3 inventory vs live CTest registry (exact invocation templates + closed allow-list) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_inventory_check.py" --build-dir "$BUILD" \
    --inventory "$ROOT/tests/qa01_test_inventory.json"; echo "rc=$?"
} > "$EV/inventory-check.log" 2>&1

{
  echo "=== qa01_dispatch_host_test direct run (full output; UBSan build) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  clean_qw
  UBSAN_OPTIONS=halt_on_error=1 "$BIN/qa01_dispatch_host_test"; echo "rc=$?"
} > "$EV/dispatch-host-selftest.log" 2>&1

# Copy the run scripts into the evidence dir (reproducibility).
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-a-r02-build.sh "$EV/" 2>/dev/null || true
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-a-r02-qual.sh "$EV/" 2>/dev/null || true
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-a-r02-collect.sh "$EV/" 2>/dev/null || true

rm -rf -- "$FAKE_MODEL" "$FAKE_ADAPTER" "$FAKE_TOKENIZER"
echo COLLECTION_DONE
ls -la "$EV"