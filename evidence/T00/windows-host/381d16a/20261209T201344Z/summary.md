# T00-V01 — Host defect reproducers and manifest check (Windows host)

- **Task:** T00 (Capture reference and preserve defect reproducers)
- **Run:** 20261209T201344Z
- **Source:** `e9089fd` + commit `381d16a` test files (tests/test_t00_repro.cpp, tests/t00_manifest_check.py, tests/CMakeLists.txt)
- **Platform:** Windows 11 Pro (10.0.26300), MSYS2 g++ 16.1.0, Python 3.14.5
- **Result: PASS** (both components, exit 0)

## T00-V01 component 1 — F01/F02 reproducers (`t00_repro`)

Compiled host-only (no CUDA, no model):

```
C:\msys64\ucrt64\bin\g++.exe -std=c++20 -O2 -Wall -Wextra -I src -I include -I third_party tests/test_t00_repro.cpp -o t00_repro_win.exe
```

Executed output (full log: `t00-repro-windows.log`) matches the audit trace exactly:

- **F01** (stale prefetch tag): loop core [12,28), depth 3, gpu_moe_layers=27, double-buffered 900 MiB pool →
  - call 1 miss buf0: contents [27,28], tags [-1,28]
  - call 2 miss buf1: contents [28,27], tags [28,28]
  - call 3 miss buf0: contents [27,28], tags [28,28]
  - call 4 (coda) apparent hit buf0 via stale tag[0]==28 while contents[0]==27 ⇒ **requested=28, actual=27**
- **F02** (cache minimum disagreement): `bytes_for_slots(64) = 113,246,976 B`; `max_slots_in_bytes` → **63** (< the 64 a full M=8 × K=8 verify batch can require); boundaries 0→0→0, 63→111,477,504→62, 64→113,246,976→63, 65→115,017,216→64; floor + 2,048 B admits 64; computed `kTotal = 452,987,904 B`; default pool double-buffered with `cache_slots_ = 533`.
- **Observation (not fixed in T00):** `expert_offload.h` L42 comment says kTotal = 452,988,928 B; the constants compute 452,987,904 B (delta 1,024 B).
- Exit 0: "t00_repro: all F01/F02 defect reproducers matched the audit trace".

## T00-V01 component 2 — manifest schema check

`python tests/t00_manifest_check.py` (stdlib only, metadata/offline — no model file opened):

- 10 model files, 46,100,226,261 bytes (46.1 GB)
- repo `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` @ `e0eb70d36f6607602cb8c8c709c8edb9ef282dc3` (v3)
- 7 CUDA packages + 2 build tools pinned name==version
- Exit 0: "PASS: runtime-manifest.json schema and pinned revisions valid"

## Freeze compliance

No model loaded, no inference run, no CUDA context created, no checkpoint opened. QA04 freeze respected.