# UNSAFE — do not rerun the historical R01D scripts in this directory

**Added by QA01-R01C-A** (bounded qualification-integrity turn; reviewer
disposition: R01D accepted at `8eea58c`/`b8d6556`, residuals D-C01..D-C03
carried to R01C).

The two scripts in this directory (`qa01r01d-build.sh`, `qa01r01d-qual.sh`)
are retained **as historical evidence only** for the recorded run
`20261210T021240Z` (commit `66188a0`). They are **marked unsafe for reuse**
and must not be executed again:

- **D-C01 (env contamination):** the qualification script inherits the
  parent environment; an inherited `QWENGINE_ALLOW_FINAL_LIVE` / artifact-path
  variable could reach a real-artifact branch before the QA04 freeze
  (pre-freeze real-loader risk). The script does not sanitize the full
  guard/fixture/allow/mock env set before its negative children.
- **D-C03 (completion marker is not a verdict):** the repetition script's
  completion token does not gate the build step, exact exit statuses, fixed
  trial failures or sanitizer errors; a nonzero required outcome could pass
  the marker.
- The historical 400 trial records in this directory remain **accepted** for
  their recorded purpose (R01D acceptance); this marker does not retract them.

Sanctioned replacements (separate bounded turns, per the R01C handoff):

- **QA01-R01C-A** (this turn): `tests/qa01_pre_live.sh` env hygiene is
  unconditional (including empty-valued mock flags), the mock/real fixture
  channels are role-separated, the phase selector is exactly anchored, and the
  guard selftest sanitizes every negative child explicitly.
- **QA01-R01C-B**: strict qualification runner (sole qualifying entry;
  source/reference/artifact/fixture identity bound before execution).
- **QA01-R01C-C**: corrected reusable repeated-run verifier with isolated
  negative-test paths.

No rerun of these two scripts is required or permitted absent a new reviewer
disposition; if the historical run must ever be reproduced, it requires a
newly written, isolation-fixed successor script reviewed as its own turn.
