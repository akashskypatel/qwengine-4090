#!/usr/bin/env bash
# QA01-R01C-A evidence collection: copy the build/qual logs + fixture
# provenance, capture the full host-test logs (guard / host / inventory /
# reference selftests + live inventory check) and a compact C-A dispatch
# capture (deferral rc=3, freeze closure, mock-presence, role separation,
# argv negatives, oracle_negative dispatch, registry property audit, C-02
# synthetic CTest fixture). Every dispatch case runs from a clean QWENGINE_*
# env; no real artifact is ever reachable (fake dirs only; QA04 freeze).
set -uo pipefail
ROOT="$HOME/qwengine-qa01r01c-a"
OUT="$HOME/qa01r01c-a-out"
BUILD="$ROOT/build"
EV="/mnt/c/Users/Akash/.traycer/worktrees/akashskypatel__qwengine-4090/traycer-qwengine-4090-dapper-sparrow-98d6792cc77b/evidence/QA01-R01C-A/linux-x86_64-wsl2/9d7bc07/20261210T041555Z"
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
  echo "=== QA01-R01C-A dispatch capture (C-02/C-03/C-09/C-10a behaviors) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "source: commit 9d7bc073e6516ced07c87a9f92931b4564ec1730 (archive sha256 53afd5a2...)"
  echo "binaries: sha256 in hashes-dev-tests.txt"
  echo

  echo "--- A. explicit FINAL_LIVE deferral => RESERVED skip exit 3 (C-02; was 0 + regex) ---"
  clean_qw
  "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- B. loop freeze closure: allow + fake adapter dir => refused before any artifact access (C-10a) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_LOOP_ADAPTER_DIR="$FAKE_ADAPTER" \
    "$BIN/test_loop" --subcase loop_weights_real; echo "rc=$?"
  echo

  echo "--- C. text freeze closure: allow + fake tokenizer dir => refused (C-10a) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_TOKENIZER_DIR="$FAKE_TOKENIZER" \
    "$BIN/test_text_and_spec" --subcase frontend; echo "rc=$?"
  echo

  echo "--- D. vision freeze closure: allow + fake model dir => refused before fixture resolution (C-10a) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_MODEL_DIR="$FAKE_MODEL" \
    "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- E. B2-C01 P0: EMPTY mock flag under real selection => refused (never falls through to real mode) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_MODEL_DIR="$FAKE_MODEL" QWENGINE_QA01_MOCK_LOADER="" \
    "$BIN/test_vision_mrope" --subcase vision_weights; echo "rc=$?"
  echo

  echo "--- F. mock flag '1' + VALID mock-role golden => still refused (a mock fixture never authorizes the real identity) ---"
  clean_qw
  QWENGINE_ALLOW_FINAL_LIVE=1 QWENGINE_MODEL_DIR="$FAKE_MODEL" \
    QWENGINE_VISION_MOCK_GOLDEN="$MOCK_GOLDEN" QWENGINE_QA01_MOCK_LOADER="1" \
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

  echo "--- I. argv negatives (C-03): unknown / duplicate / trailing / non-exclusive help => rc=1 before any callback ---"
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

  echo "--- L. live-registry property audit (C-02): SKIP_RETURN_CODE on the FINAL_LIVE entries, no output-regex skips ---"
  REG_JSON="$(mktemp)"
  ctest --test-dir "$BUILD" --show-only=json-v1 2>/dev/null > "$REG_JSON"
  "$PY" - "$REG_JSON" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
for t in d["tests"]:
    props = {p["name"]: p.get("value") for p in (t.get("properties") or [])}
    if "SKIP_RETURN_CODE" in props or "SKIP_REGULAR_EXPRESSION" in props:
        print(f'{t["name"]}: labels={props.get("LABELS")} '
              f'SKIP_RETURN_CODE={props.get("SKIP_RETURN_CODE")!r} '
              f'SKIP_REGULAR_EXPRESSION={props.get("SKIP_REGULAR_EXPRESSION")!r}')
regex_skips = [t["name"] for t in d["tests"]
               if any(p["name"] == "SKIP_REGULAR_EXPRESSION" for p in (t.get("properties") or []))]
disabled = [t["name"] for t in d["tests"]
            if any(p["name"] == "DISABLED" for p in (t.get("properties") or []))]
print(f"entries with SKIP_REGULAR_EXPRESSION: {regex_skips or 'none'}")
print(f"entries with DISABLED: {disabled or 'none'}")
PYEOF
  rm -f -- "$REG_JSON"
  echo
} > "$EV/c-a-dispatch.log" 2>&1

echo "== M. C-02 synthetic CTest fixture (token in path/error + exit 1/2 => Failed; exit 3 + SKIP_RETURN_CODE => Skipped) =="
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

echo "== N. full host-test logs (case-by-case) =="
{
  echo "=== qa01_guard_selftest full output (C-A case matrix) ==="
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
  echo "=== qa01_inventory_check_selftest full output (28 cases) ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_inventory_check_selftest.py"; echo "rc=$?"
} > "$EV/inventory-selftest.log" 2>&1

{
  echo "=== qa01_mrope_reference_selftest full output ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_mrope_reference.py" --selftest 2>&1 | tail -6; echo "rc=${PIPESTATUS[0]}"
} > "$EV/reference-selftest.log" 2>&1

{
  echo "=== live inventory check: v2 inventory vs live CTest registry ==="
  echo "captured_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  "$PY" "$ROOT/tests/qa01_inventory_check.py" --build-dir "$BUILD" \
    --inventory "$ROOT/tests/qa01_test_inventory.json"; echo "rc=$?"
} > "$EV/inventory-check.log" 2>&1

# Copy the run scripts into the evidence dir (reproducibility).
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-a-build.sh "$EV/" 2>/dev/null || true
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-a-qual.sh "$EV/" 2>/dev/null || true
cp /mnt/c/Users/Akash/AppData/Local/Temp/opencode/qa01r01c-a-collect.sh "$EV/" 2>/dev/null || true

rm -rf -- "$FAKE_MODEL" "$FAKE_ADAPTER" "$FAKE_TOKENIZER"
echo COLLECTION_DONE
ls -la "$EV"
