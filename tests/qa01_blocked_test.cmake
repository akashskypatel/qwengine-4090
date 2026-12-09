# QA01 (R01-04): explicit BLOCKED outcome when required test infrastructure
# is missing (e.g. no Python3 interpreter on the host). The test remains in
# the CTest registry and fails with a diagnostic instead of silently
# disappearing, so qualification on this host is explicitly BLOCKED/FAILED.
if(NOT DEFINED QA01_BLOCKED_TEST OR QA01_BLOCKED_TEST STREQUAL "")
  message(FATAL_ERROR "qa01_blocked_test.cmake requires -DQA01_BLOCKED_TEST=<name>")
endif()
message(STATUS
  "BLOCKED: ${QA01_BLOCKED_TEST} — required test infrastructure is missing "
  "(Python3 interpreter not available on this host). Provide Python3 to make "
  "this test executable; until then qualification is BLOCKED (R01-04, fail-closed).")
message(FATAL_ERROR
  "BLOCKED: ${QA01_BLOCKED_TEST} cannot run: Python3 interpreter not found.")
