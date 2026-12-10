add_executable(test_nvfp4_moe test_nvfp4_moe.cu)
qwengine_internal_includes(test_nvfp4_moe)
target_link_libraries(test_nvfp4_moe PRIVATE
  qwengine_kernels_moe
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)

add_executable(test_ple_and_kernels test_ple_and_kernels.cu)
qwengine_internal_includes(test_ple_and_kernels)
target_link_libraries(test_ple_and_kernels PRIVATE
  qwengine_kernels_ple
  qwengine_kernels_gr
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_io
  qwengine_core
  CUDA::cudart)

add_executable(test_text_and_spec test_text_and_spec.cpp)
qwengine_internal_includes(test_text_and_spec)
target_link_libraries(test_text_and_spec PRIVATE
  qwengine_text
  qwengine_speculation
  qwengine_serve_protocol)

add_executable(test_dflash2 test_dflash2.cu)
qwengine_internal_includes(test_dflash2)
target_link_libraries(test_dflash2 PRIVATE
  qwengine_kernels_dflash
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)

add_executable(test_loop test_loop.cu)
qwengine_internal_includes(test_loop)
target_link_libraries(test_loop PRIVATE
  qwengine_model
  qwengine_kernels_loop
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)

add_executable(test_hybrid_moe test_hybrid_moe.cu)
qwengine_internal_includes(test_hybrid_moe)
target_link_libraries(test_hybrid_moe PRIVATE
  qwengine_model
  qwengine_kernels_moe
  qwengine_core
  CUDA::cudart)

add_executable(test_vision_mrope test_vision_mrope.cu)
qwengine_internal_includes(test_vision_mrope)
target_link_libraries(test_vision_mrope PRIVATE
  qwengine_model
  qwengine_kernels_vision
  qwengine_kernels_qsa
  qwengine_kernels_head
  qwengine_kernels_linear
  qwengine_core
  CUDA::cudart)

# T00-V01: host-only F01/F02 defect reproducers (no CUDA, no model, no library links).
add_executable(t00_repro test_t00_repro.cpp)
qwengine_internal_includes(t00_repro)

# QA01-R01B-R02 (B2-01/B2-02/B2-03): host-only fixture-boundary unit test —
# the bounded QWMO parser (mandatory six-case inventory, INT32_MIN/MAX delta
# classes, per-factor grid bounds, canonical fields), the typed legacy-golden
# validator and the injected mock boundary. No CUDA, no model, no library
# links (t00_repro pattern); fixtures are supplied from the sanctioned
# generator via qa01_oracle_host_selftest.py. Built with UBSan when the
# compiler supports it so the wrapper proves signed-UB absence with
# UBSAN_OPTIONS=halt_on_error=1 ("if available", B2-01).
add_executable(qa01_oracle_host_test qa01_oracle_host_test.cpp)
qwengine_internal_includes(qa01_oracle_host_test)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-fsanitize=undefined QA01_UBSAN_COMPILE)
check_cxx_compiler_flag(-fno-sanitize-recover=all QA01_UBSAN_NO_RECOVER)
if(QA01_UBSAN_COMPILE AND QA01_UBSAN_NO_RECOVER)
  target_compile_options(qa01_oracle_host_test PRIVATE
    -fsanitize=undefined -fno-sanitize-recover=all)
  target_link_options(qa01_oracle_host_test PRIVATE -fsanitize=undefined)
  message(STATUS "QA01: qa01_oracle_host_test built WITH UBSan instrumentation")
else()
  message(STATUS "QA01: UBSan unavailable for qa01_oracle_host_test — building WITHOUT "
                 "sanitizer instrumentation (B2-01 'if available'; recorded in evidence)")
endif()

# QA01-R01C-A-R02 (CA2-04): host-only dispatch contract test — consumes the
# SAME shared dispatch contract (qa01::plan_dispatch / enforce_dispatch in
# tests/qa01_guards.h) and the SAME single-source plan tables
# (tests/qa01_suite_plans.h) as the three mixed suite executables; injects
# synthetic callbacks and asserts the exact default selection (loop 4 / text
# 3 / vision 2) under clean AND contaminated env with zero final-gate/loader/
# mock-fixture calls, the real shared mock boundary's exact counts, the
# guarded FINAL_LIVE gate decisions, the plan-aware ledger classification
# (CA2-02) and altered-plan detection. No CUDA, no model, no fixture files,
# no library links (t00_repro pattern); built with UBSan when the compiler
# supports it (same pattern as qa01_oracle_host_test).
add_executable(qa01_dispatch_host_test qa01_dispatch_host_test.cpp)
qwengine_internal_includes(qa01_dispatch_host_test)
if(QA01_UBSAN_COMPILE AND QA01_UBSAN_NO_RECOVER)
  target_compile_options(qa01_dispatch_host_test PRIVATE
    -fsanitize=undefined -fno-sanitize-recover=all)
  target_link_options(qa01_dispatch_host_test PRIVATE -fsanitize=undefined)
  message(STATUS "QA01: qa01_dispatch_host_test built WITH UBSan instrumentation")
else()
  message(STATUS "QA01: UBSan unavailable for qa01_dispatch_host_test — building WITHOUT "
                 "sanitizer instrumentation (recorded in evidence)")
endif()

# ------------------------------------------------------------------------------------------------
# QA01: phase classification, subcase registration and the required-test inventory.
#
# - The original seven suites keep their original test names. Suite-level tests
#   invoke the executables WITHOUT arguments: default dispatch is STRUCTURALLY
#   PRE_LIVE-only (QA01-R01A / review finding R01) — FINAL_LIVE subcases are
#   never selected, gated or loaded by default, regardless of environment
#   contamination. Mixed suites also expose `--subcase NAME` /
#   `--list-subcases` for explicit independent selection
#   (tests/qa01_guards.h).
# - FINAL_LIVE subcases (real model artifacts) are additionally registered under
#   `suite.subcase` names with the FINAL_LIVE label. They require an explicit
#   --subcase selection AND QWENGINE_ALLOW_FINAL_LIVE=1 AND an explicit
#   artifact env var; a path without the allow flag is refused (fail-closed);
#   real execution stays CLOSED until the QA04 freeze authorization contract
#   exists (QA01-R01C-A / C-10a): allow flag + path is env-only authorization
#   and is refused (QA01-FINAL-CLOSED) before any fixture/artifact/loader
#   access; an unauthorized explicit selection is recorded DEFERRED-LIVE with
#   the RESERVED skip exit code 3 and the SKIP_RETURN_CODE 3 below makes CTest
#   report Skipped — never Passed (QA01-R01C-A / C-02: the old
#   SKIP_REGULAR_EXPRESSION could mask a real failure whose path/error text
#   contained the deferral token — A-04/A-05; exit 1/2 is never skipped); an
#   authorized selection with a missing mandatory path is BLOCKED (nonzero),
#   never PASS (review finding R03).
# - Suite outcomes are tracked per subcase (executed/failed/blocked/deferred)
#   and the exit code distinguishes PASS (0) / FAIL (1) / BLOCKED (2) /
#   reserved SKIP — intentional deferral only (3).
# - The machine-readable inventory of every registered test/subcase lives in
#   tests/qa01_test_inventory.json and is verified against the live CTest
#   registry by tests/qa01_inventory_check.py (qa01_inventory_check below).
# ------------------------------------------------------------------------------------------------

add_test(NAME nvfp4_moe COMMAND test_nvfp4_moe)
add_test(NAME ple_and_kernels COMMAND test_ple_and_kernels)
add_test(NAME text_and_spec COMMAND test_text_and_spec)
add_test(NAME dflash2 COMMAND test_dflash2)
add_test(NAME loop COMMAND test_loop)
add_test(NAME hybrid_moe COMMAND test_hybrid_moe)
add_test(NAME vision_mrope COMMAND test_vision_mrope)
add_test(NAME t00_repro COMMAND t00_repro)

set_tests_properties(nvfp4_moe ple_and_kernels text_and_spec dflash2 loop
                     hybrid_moe vision_mrope t00_repro
  PROPERTIES LABELS "PRE_LIVE")

# FINAL_LIVE subcases of the mixed suites (individually selectable; run only
# after QA04 with the freeze authorization contract — QA01-R01C-A / C-10a:
# until then real execution is CLOSED and even an "authorized" env-only
# selection is refused before any artifact access).
# QA01-R01C-A (C-02): the deferral mechanism is the RESERVED SKIP RETURN CODE,
# not an output regex. An explicit FINAL_LIVE selection without authorization
# records DEFERRED-LIVE and exits 3; SKIP_RETURN_CODE 3 makes CTest report
# Skipped — never Passed. Exit 1/2 (FAIL/BLOCKED) is NEVER skipped even if a
# deferral token appears in the output (the old SKIP_REGULAR_EXPRESSION could
# mask a real failure whose path/error text contained the token — A-04/A-05).
add_test(NAME text_and_spec.frontend COMMAND test_text_and_spec --subcase frontend)
add_test(NAME loop.loop_weights_real COMMAND test_loop --subcase loop_weights_real)
add_test(NAME vision_mrope.vision_weights COMMAND test_vision_mrope --subcase vision_weights)
set_tests_properties(text_and_spec.frontend loop.loop_weights_real
                     vision_mrope.vision_weights
  PROPERTIES LABELS "FINAL_LIVE"
             SKIP_RETURN_CODE 3)

# QA01-R01C-A (C-09b / finding D-C02): the loop host-only negative control is
# bound to the registry as an independently selectable PRE_LIVE entry (it also
# runs inside the loop default dispatch; a math-only oracle is not a dispatch
# test — this is the actual selected-case entry).
add_test(NAME loop.oracle_negative COMMAND test_loop --subcase oracle_negative)
set_tests_properties(loop.oracle_negative PROPERTIES LABELS "PRE_LIVE")

# QA01-R01B (B-05): the two model-free vision_mrope subcases are independently
# selectable PRE_LIVE entries. mrope_parity is fixture-gated by the independent
# synthetic oracle (QWENGINE_VISION_MROPE_ORACLE, supplied by tests/qa01_pre_live.sh
# step 3); a missing mandatory fixture is BLOCKED (nonzero), never PASS.
add_test(NAME vision_mrope.embed_inject COMMAND test_vision_mrope --subcase embed_inject)
add_test(NAME vision_mrope.mrope_parity COMMAND test_vision_mrope --subcase mrope_parity)
# QA01-R01B-R02 (B-R02-03 / B2-03): the PRE_LIVE mock qualification subcase —
# distinct result ID; the synthetic legacy golden is validated by the shared
# typed boundary and handed to the injected host mock exactly once. Mock
# substitution under the FINAL_LIVE vision_weights identity is refused, so
# this is the ONLY entry through which a mock callback can produce a result.
add_test(NAME vision_mrope.vision_fixture_mock
  COMMAND test_vision_mrope --subcase vision_fixture_mock)
set_tests_properties(vision_mrope.embed_inject vision_mrope.mrope_parity
                     vision_mrope.vision_fixture_mock
  PROPERTIES LABELS "PRE_LIVE")

# QA01-R01C-A-R02 (CA2-04): the host-only dispatch contract test registered as
# a PRE_LIVE entry. Its expected plan is bound from the SAME single-source
# tables (tests/qa01_suite_plans.h) the mixed suites run, through the SAME
# selection routine (qa01::plan_dispatch) — the default-dispatch contract is
# proven without CUDA and without a real loader, and the inventory check binds
# this entry exactly like every other registered test.
add_test(NAME qa01_dispatch_host_selftest COMMAND qa01_dispatch_host_test)
set_tests_properties(qa01_dispatch_host_selftest PROPERTIES LABELS "PRE_LIVE")

# ------------------------------------------------------------------------------------------------
# Python host tests. Required tests must NEVER silently disappear from the
# registry (R01-04): when the Python interpreter is missing, the test is still
# registered and runs an explicit BLOCKED stub that fails with a diagnostic,
# so qualification on that host is explicitly BLOCKED/FAILED instead of
# silently passing with the test absent.
# ------------------------------------------------------------------------------------------------
find_package(Python3 COMPONENTS Interpreter QUIET)
if(NOT Python3_Interpreter_FOUND)
  message(WARNING
    "Python3 interpreter not found: t00_manifest_selftest and the qa01_* "
    "checks will be registered as explicit BLOCKED stub tests (R01-04). "
    "Qualification on this host is BLOCKED until Python3 is provided.")
endif()

function(qa01_add_python_test name)
  cmake_parse_arguments(PY "" "SCRIPT" "ARGS" ${ARGN})
  if(Python3_Interpreter_FOUND)
    add_test(NAME ${name} COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/${PY_SCRIPT}" ${PY_ARGS})
  else()
    add_test(NAME ${name} COMMAND ${CMAKE_COMMAND}
      "-DQA01_BLOCKED_TEST=${name}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/qa01_blocked_test.cmake")
  endif()
  # Python host tests are always PRE_LIVE (also when registered as a BLOCKED
  # stub, so the qualification outcome is explicit rather than silent).
  set_tests_properties(${name} PROPERTIES LABELS "PRE_LIVE")
endfunction()

# T00-R01 (R00-04): independent positive/negative host tests for the T00
# manifest checker (stdlib Python; host-only, no CUDA, no model).
qa01_add_python_test(t00_manifest_selftest SCRIPT t00_manifest_check_selftest.py)

# QA01: negative guards + phase-isolation proofs — real artifact paths without
# the FINAL_LIVE allow flag must be refused (fail-closed); a contaminated
# environment must never make a default (PRE_LIVE) invocation reach a real
# artifact loader (structural isolation, R01); explicitly authorized FINAL_LIVE
# selections must reach the instrumented boundary (mock paths only); missing
# mandatory fixtures must BLOCK, never PASS (R03). Model-free (temporary fake
# paths only; no real model weights).
qa01_add_python_test(qa01_guard_selftest
  SCRIPT qa01_guard_selftest.py
  ARGS --tests-dir "$<TARGET_FILE_DIR:test_loop>"
       --generator "${CMAKE_CURRENT_SOURCE_DIR}/qa01_mrope_reference.py")

# QA01-R01B-R02 (B2-01/B2-02/B2-03): host-only wrapper for the fixture-boundary
# unit test binary — supplies every fixture from the sanctioned generator, runs
# the binary with UBSAN_OPTIONS=halt_on_error=1 and asserts the full pass
# (valid controls + every malformed class + mock-boundary ordering).
qa01_add_python_test(qa01_oracle_host_selftest
  SCRIPT qa01_oracle_host_selftest.py
  ARGS --tests-dir "$<TARGET_FILE_DIR:test_vision_mrope>"
       --generator "${CMAKE_CURRENT_SOURCE_DIR}/qa01_mrope_reference.py")

# QA01-R01B (B-01): the independent, deterministic, model-free MRoPE reference
# (tests/qa01_mrope_reference.py) carries its own host-only selftest: documented
# formula, axis rule, closed-form agreement, boundedness, structural invariants,
# determinism and negative-mode registration.
qa01_add_python_test(qa01_mrope_reference_selftest
  SCRIPT qa01_mrope_reference.py
  ARGS --selftest)

# QA01 (R01-04): verify the live CTest registry against the required-test
# inventory; missing required tests, unclassified tests and label mismatches
# fail closed.
qa01_add_python_test(qa01_inventory_check
  SCRIPT qa01_inventory_check.py
  ARGS --build-dir "${CMAKE_BINARY_DIR}"
       --inventory "${CMAKE_CURRENT_SOURCE_DIR}/qa01_test_inventory.json")
qa01_add_python_test(qa01_inventory_selftest SCRIPT qa01_inventory_check_selftest.py)

# QA01 (R01-01/R01-02): reference identity + reference-manifest checksum
# verification with negative demonstrations (modified source / unexpected
# checkpoint identity cannot pass). Model-free.
qa01_add_python_test(qa01_reference_selftest SCRIPT qa01_reference_check_selftest.py)

# QA01 (R01-06): artifact verification fails closed on missing or unhashable
# required artifacts; negative demonstrations use temporary fixtures only —
# never an unrelated tool failure as evidence.
qa01_add_python_test(qa01_artifact_selftest SCRIPT qa01_artifact_check_selftest.py)

# QA01-R01C-B1 (C-08/C-10b): fixture identity verification against the
# committed identity pins (tests/qa01_b1_identity_pins.json) — bounded
# regular-file reads (FIFO/directory/oversized rejected before any payload
# read), exact byte identity per role (wrong digest, role swap and jointly
# altered self-consistent sidecar all rejected — the pin is the independent
# anchor), generator identity and provenance-sidecar consistency. Synthetic
# temp files + synthetic pins only — no real fixture, no model file.
qa01_add_python_test(qa01_fixture_identity_selftest
  SCRIPT qa01_fixture_identity.py
  ARGS --selftest)
