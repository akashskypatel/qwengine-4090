#!/usr/bin/env bash
# T00-R01 launcher: run the reconstruction with explicit exit-code capture
# (no masked status — the exact lesson of the R00-01 exit-status finding).
set -o pipefail
bash "$HOME/t00-r01/reconstruct-stock-build.sh" 2>&1 | tee "$HOME/t00-r01/build-run.log"
rc=${PIPESTATUS[0]}
echo "RECONSTRUCTION_EXIT=$rc"
exit "$rc"