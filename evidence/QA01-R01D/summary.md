# QA01-R01D Evidence Summary — Loop reduction WAR fix + workspace_entry_finish in-place alias resolution (D-01..D-04)

- **Task:** QA01-R01D (P0 correctness repair named by the R01B independent review; this is the loop-kernel fix turn)
- **Implementation commit:** `66188a067d1a83445623a3c2ed89205c230d909b` (branch `traycer/qwengine-4090-dapper-sparrow`, parent `c1b701d` = review docs)
- **Run ID:** `20261210T021240Z`
- **Platforms:** `windows-host` (source archive + stock-kernel extraction) and `linux-x86_64-wsl2` (dev SM89 build + CUDA qualification on RTX 4090)
- **Phase:** PRE-LIVE. QA04 freeze respected throughout: no model, adapter, drafter, or vision weights fetched, opened, or loaded; no inference. The FINAL_LIVE `loop_weights_real` subcase was exercised only in negative mode (refused / blocked), never opened a real artifact.

## Scope: R01D only

The R01B review returned PARTIAL ACCEPTANCE and named **R01D the P0 next turn**: the loop shared-memory reduction WAR + the `workspace_entry_finish` in-place restrict contradiction, with criteria D-01..D-04. The reviewer was explicit: *"Do not use one passing loop run as closure. Run controlled >=100 repetitions under idle and feasible contention, finite assertions, sanitizer; retain all failures."* **This run addresses R01D only.** R01B-R02 (fixture/mock separation) and R01C (qualification integrity) are later turns and are **not** implemented here. No staging, scheduler, or performance changes.

## Verdicts

| Item | Verdict | Basis |
|---|---|---|
| **Root cause established (not assumed)** | **PASS** | Stock kernel fails **34/100** controlled-contention trials; fixed kernel **0/100** idle and **0/100** contention under identical conditions. All 34 stock failures are `workspace_entry` numerical corruption in **both** alias modes with **zero** allocation failures — pinning the cause on the reduction WAR race, not memory pressure and not the restrict alias. |
| D-01 (workspace_entry oracle, all flags, T tails, distinct magnitude, zero/near-zero RMS, finite extremes, finite-check-before-max) | **PASS** | Independent CPU oracle; all `mul_ref_rms`×`delta_rms_match` combos; T=1..8 (1/4/5/8 + tails); per-warp/stream distinct magnitude; zero + near-zero RMS blocks; finite extremes on the delta (FP32) path; explicit finiteness assertion before every max; thresholds unchanged (max_cat ≤ 2e-2, max_out ≤ 2e-5). |
| D-02 (mixer_finish + cd global/per-stream, omega 0/±, delta match both, repeated reductions, distinct warp data, disjoint + identical finish buffers, partial-overlap contract) | **PASS** | mixer_norm/mixer_finish + LoopCD global & per-stream vs independent reference; omega = 0 / +0.15 / −0.15; delta match both; repeated shared reductions; workspace_entry_finish exercised in **both** exact-in-place and fully-disjoint modes, which must agree bit-for-bit; omega=0 and zero-token are exact no-ops. |
| D-03 (≥100 trials idle + contention, retain all, stock-vs-fix, sanitizer) | **PASS (sanitizer UNSUPPORTED, recorded)** | 100 idle + 100 contention trials for the fix (0 fails each) and 100 + 100 for stock (0 idle, 34 contention). Every trial's output + exit code retained; no selection. compute-sanitizer is absent from the pinned toolkit → recorded `SANITIZER_UNSUPPORTED`, never a silent pass; the WAR race is demonstrated empirically by the controlled stock-vs-fix comparison instead. |
| D-04 (build dev SM89, run loop PRE_LIVE suite + host-only dispatch isolation separately, negative NaN/Inf oracle + alias validation, exact exit statuses) | **PASS** | Clean SM89 build (loop_ops.cu + forward.cpp + test_loop all compile); default PRE_LIVE dispatch exit 0; host-only `oracle_negative` run separately exit 0; FINAL_LIVE refused (exit 1) and blocked (exit 2) — exact, no rc=any, no retry. Host-only negative control proves the finiteness guard rejects NaN/Inf and the zero-RMS oracle stays finite; alias validation (in-place == disjoint) is asserted in D-01. |
| QA04 freeze | **Respected** | No real artifact loaded; FINAL_LIVE exercised negative-only. |
| QA01-V02 / T00-V02 | **DEFERRED-LIVE** | Unchanged — post-QA04, SM89, real fixtures. |

**No consolidated PASS is claimed.** R01B-R02 and R01C are not complete, so per the handoff closing rule QA01 stays **IN REVIEW** and this run is returned for independent review on its own.

## The defect and the fix (commit `66188a0`)

### Hazard 1 — shared-scratch WAR in `block_reduce_sum` (the transient's actual cause)

`block_reduce_sum(v, smem)` reduces over an 8-slot shared scratch (`smem[8]`, one slot per warp) that **every** loop kernel reuses across multiple calls per CTA (workspace entry prep calls it 2–3×, finish 2×, mixer finish 2×, LoopCD 2×). Its final broadcast slot `smem[0]` is read by ALL threads (`return smem[0]`) and then overwritten by the NEXT call's first store `smem[warp] = v` (warp 0 / lane 0) — with **no barrier between that read and the next store**. A fast thread could rewrite `smem[0]` before a slow thread consumed the previous result, so the slow thread read a stale / next-call partial sum, corrupting the RMS scale. This is exactly the catastrophic transient signature (`max_cat=3.26` in R01A) and it is contention-dependent (it needs warps to deschedule mid-reduction).

**Fix:** load the result into a local register and place a trailing `__syncthreads()` so every thread has consumed `smem[0]` before any thread may reuse the scratch:

```cuda
__syncthreads();
const float result = smem[0];  // load result to a local register
__syncthreads();               // barrier: all threads consumed smem[0] before reuse
return result;
```

All call sites invoke the helper in block-uniform control flow (branches keyed only on kernel parameters such as `mul_ref_rms` / `delta_rms_match`), so CTA convergence holds and the barrier is safe. Caller audit: the only production caller is `Forward::apply_loop_workspace_entry` / `apply_loop_mixer` / the LoopCD site in `src/model/forward.cpp`; `forward.cpp` compiled unchanged against the untouched launcher interface.

### Hazard 2 — in-place restrict contradiction in `workspace_entry_finish_kernel` (latent UB, resolved)

The kernel marked **both** `mixed_f32` and `x_out` `__restrict__`, while the header said "x_out may alias mixed_f32" and production (`forward.cpp:447-448`) passes the same `ws.X` buffer as both (exact in-place). `__restrict__` on that pair is a false no-alias promise the compiler is entitled to exploit. **Fix:** drop `__restrict__` from `mixed_f32`/`x_out` (keep it on the genuinely disjoint `anchor`/`delta_bf16`/`gm_eff` inputs) and document the contract in `loop_ops.h`: `x_out` must be **fully disjoint or fully identical** to `mixed_f32`; **partial (offset) overlap is prohibited** (the per-element loop reads `mixed_f32[d]`/writes `x_out[d]`, so an offset overlap would race across threads). The per-element read-then-write under a data dependency, with each `d = tid + i*kBlockThreads` owned by exactly one thread, makes exact in-place and disjoint both correct.

> **Important distinction (actual cause vs hypothesis):** Hazard 2 was **not** the source of the 10/30 transient — the stock failures reproduce in the **disjoint** finish mode too (where no aliasing exists), and `max_cat` (a prep output, no aliasing) corrupts as well. The transient is Hazard 1 (the reduction WAR). Hazard 2 is a real latent UB/contract defect that the handoff required resolving, and it is resolved + validated (in-place == disjoint bit-for-bit), but it is reported honestly as a contract fix, not the flake's cause.

## Test results summary

- **WSL2 build** (`linux-x86_64-wsl2/66188a0/20261210T021240Z/`): archive sha256 `01f8154a…` re-verified fail-closed; SM89 dev preset; `loop_ops.cu` + `forward.cpp` + `test_loop.cu` all compile and link; `test_loop_fix` sha256 `e83debb2…`.
- **D-04 dispatch isolation** (`d04-dispatch.log`): default PRE_LIVE dispatch **exit 0** (suite PASS, FINAL_LIVE deferred); host-only `oracle_negative` **exit 0**; FINAL_LIVE refused (path, no allow) **exit 1** (fail-closed, no file open); FINAL_LIVE blocked (allow, no path) **exit 2**. Exact statuses, no rc=any.
- **D-03 repeated trials** (`trials/*/SUMMARY.txt`, 400 trials retained):

  | Condition | trials | fails |
  |---|---|---|
  | fix-idle | 100 | **0** |
  | fix-contention (K=4) | 100 | **0** |
  | stock-contention (K=4) | 100 | **34** |
  | stock-idle | 100 | 0 |

  All 34 stock failures are `workspace_entry` numerical corruption (`max_cat` 9.2–21.6 vs 0.02; `max_out` 0.088–0.645 vs 2e-5) in **both** in-place and disjoint modes, across all flag combos and T=2..8; **zero** OOM/CUDA-error failures.
- **D-03 sanitizer** (`sanitizer/SUMMARY.log`): `SANITIZER_UNSUPPORTED` — compute-sanitizer is not in the pinned CUDA 13.4 wheel toolkit and not installed system-wide. Recorded explicitly, never represented as a pass. The controlled stock-vs-fix comparison provides the causal evidence a race sanitizer would have.
- **GPU state** (`gpu-before.log`, `gpu-after.log`): RTX 4090 (UUID GPU-a682f1f7…, sm 8.9, driver 617.42), 2072 MiB free before and after — unchanged, no leak. The RTX 3080 (SM 8.6) cannot run sm_89 and was never used.

## Key findings and disclosures

1. **The flake is fixed and the cause is proven, not assumed.** The R01A/R01B "10/30 under pressure" transient is the `block_reduce_sum` shared-scratch WAR. Under controlled K=4 contention the stock kernel fails 34/100 and the fix fails 0/100; at idle both pass 100/100, confirming the race is scheduling/contention-dependent. No memory pressure was assumed: failures are reproducible numerical corruption with 2072 MiB free and zero allocation failures.
2. **The restrict alias is a separate latent defect, resolved and validated but not the transient's cause.** Stock failures occur in the disjoint mode too, so aliasing is exonerated for the transient; the restrict contradiction is still a real UB risk and is fixed + contract-documented + bit-for-bit validated (in-place == disjoint).
3. **Sanitizer is genuinely unavailable, disclosed as such.** The pinned private toolkit ships no compute-sanitizer. This is recorded as UNSUPPORTED (a nonpassing/limited result for that sub-item), not silently passed; the empirical stock-vs-fix repetition comparison stands in for the race detection a sanitizer would provide.
4. **Tolerances were not relaxed.** max_cat ≤ 2e-2 and max_out ≤ 2e-5 are unchanged; the test only adds explicit finiteness assertions before the max (NaN can no longer slip through a `NaN > x` false comparison) and more adversarial-but-bf16-safe inputs (distinct per-warp/stream magnitude, zero/near-zero RMS, finite extremes routed to the FP32 delta path so bf16 `cat` rounding cannot create false failures).
5. **No production interface change was needed.** The fix is internal to `loop_ops.cu` (+ a header contract comment); the launcher signatures and `forward.cpp` are untouched and compile unchanged.
6. **Commit amended once while unpushed.** `050fe5a` → `66188a0`: the first WSL compile-check caught two invalid single-argument `std::vector::assign` calls in the new test (fixed to `resize()`); no GPU test ever ran the broken version. Single clean unpushed commit; nothing pushed (no directive).

## Decisions and deviations

1. **Stock-vs-fix via source revert, binaries not committed.** The stock binary is built by swapping `loop_ops.cu` to the `c1b701d` version, rebuilding, and restoring; both binaries' sha256 are recorded (`test_loop_fix e83debb2…`, `test_loop_stock 389f55d0…`) but the 2.3 MB executables are not committed. The stock source is preserved as `loop_ops_stock.cu.reference`.
2. **Contention = K=4 concurrent synthetic GPU workloads.** "Controlled competing synthetic allocation" is realized as 4 concurrent `test_loop` instances per round (each allocates GPU memory + runs the kernels), on top of the existing 2072 MiB-free host pressure. Allocation failures would surface as nonzero trial exit codes (retained, explicit); none occurred.
3. **Archive export pins `git -c core.autocrlf=false`** (carried forward) for pure-LF blob bytes; sha256 re-verified fail-closed in build step 0.
4. **Toolchain reused** (T00-R01 private CUDA 13.4 toolkit + venv), re-verified fail-closed (carried forward deviation).
5. **QA01 stays IN REVIEW.** R01B-R02 and R01C are not complete; no consolidated PASS is claimed. This run is returned for independent review.

## Evidence index

- `windows-host/66188a0/20261210T021240Z/` — manifest.json (archive creation, stock-kernel extraction, commit-amend history, host info).
- `linux-x86_64-wsl2/66188a0/20261210T021240Z/` — manifest.json; qa01r01d-build.sh, qa01r01d-qual.sh (reproduction); loop_ops_stock.cu.reference; metadata.log, config-dev.txt, compile-check.log; qual-build-evidence.log; d04-dispatch.log; qual-stock-build.log; qual-final-summary.log; gpu-before.log, gpu-after.log; sanitizer/SUMMARY.log; trials/{fix-idle,fix-contention,stock-idle,stock-contention}/ (SUMMARY.txt + every trial log).
- Referenced, not duplicated: `evidence/QA01-R01A/` (10/30 transient baseline), `evidence/QA01-R01B/` (finding #3 disclosed the flake as R01D scope), `docs/reviews/QA01-R01B-review.md`, `docs/reviews/QA01-next-handoff.md` (D-01..D-04).

## Still deferred

- **R01B-R02:** bounded fixture + mock separation (B2-01..B2-04) — oracle signed-overflow, mandatory case inventory, legacy load_golden hardening, mock/real fixture separation, distinct PRE_LIVE mock subcase ID.
- **R01C:** qualification integrity (C-01..C-07) + C-08 (fixture/mock identity binding).
- **Consolidated QA01 model-free regression** after all turns, with strict inventory + artifact/reference binding.
- **QA01-V02 / T00-V02:** FINAL-LIVE qualification with real fixtures on SM89, post-QA04.
- **Sanitizer coverage:** re-run memcheck/racecheck/synccheck once a toolkit that ships compute-sanitizer is available (recorded UNSUPPORTED here).