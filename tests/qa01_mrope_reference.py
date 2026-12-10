#!/usr/bin/env python3
"""QA01-R01B (review findings R04/R08; requirement B-01): independent,
deterministic, model-free MRoPE mathematical reference and synthetic oracle
fixture generator.

The fixture this script produces is the INDEPENDENT reference for the 3D
MRoPE QSA / decode-rope-delta / indexer-ring MRoPE assertions of the
`mrope_parity` subcase in tests/test_vision_mrope.cu. It is derived ONLY
from the documented configuration — Qwen2-VL-style 3D interleaved MRoPE:
theta=1e7, rotary_dim=64, 32 frequency pairs, mrope_section [11,11,10]
round-robin over the (T,H,W) axes — and never from the kernels under test,
never from a real model checkpoint and never from real encoder output, so
comparing the kernels against it is not circular (review finding R04:
"no self-derived golden").

Format "QWMO" v1, little-endian:

  Global header (148 bytes):
    magic        4B  b"QWMO"
    version      u32 = 1
    rotary_dim   u32 = 64
    n_pairs      u32 = 32
    inv_freq     f32[32]   inv_freq[i] = float32(1 / theta ** (2i / rotary_dim))
    n_cases      u32

  Per case, fixed header (36 bytes):
    kind         u32   0 = qsa_grid, 1 = indexer_split, 2 = decode_delta
    case_id      u32   (>= 1, unique across the fixture)
    seq_len      u32
    split        u32   (indexer_split only; 1 <= split < seq_len)
    logical_pos  u32   (decode_delta only; rope position before the delta)
    rope_delta   i32   (decode_delta only)
    grid_t/h/w   u32*3 (product == seq_len for kinds 0/1; 1,1,1 for kind 2)
  then the payload:
    kinds 0/1:   pos3d  i32[3*seq_len]  axis-major (T block, H block, W block)
                 cos_exp f32[seq_len*32], sin_exp f32[seq_len*32]
    kind 2:      cos_exp f32[32], sin_exp f32[32]
                 (one row, evaluated at logical_pos + rope_delta)

Reference math (mirrors the documented configuration, NOT the kernel
sources):
    axis_of(f) = f % 3                       (0 -> T, 1 -> H, 2 -> W)
    angle      = float32(float32(pos_axis) * inv_freq[f])
    cos/sin    = float32(cos(angle)) / float32(sin(angle))

inv_freq is derived in double precision and rounded once to float32. The
HF float32 derivation documented for the kernel table may differ by <= 1
ulp; the fixture consumer validates inv_freq with a 1e-6 RELATIVE tolerance
and the numerical parity tolerance (0.01) is orders of magnitude larger
than any angle difference a 1-ulp frequency difference can produce.

Deterministic: no RNG, no timestamps inside the fixture bytes — the same
generator revision always produces byte-identical output. The
`<out>.provenance.json` sidecar records the generator sha256 (revision),
the seed ("none"), the configuration, the case table and the fixture
sha256/byte count (requirement B-01 provenance).

Modes:
  --out PATH                    generate the valid fixture + provenance sidecar
  --out PATH --negative MODE    generate a deliberately malformed QWMO fixture
                                (parser-rejection test material; see below)
  --golden --out PATH           generate the synthetic LEGACY golden fixture
                                (QA01-R01B-R02 / B2-02: same binary schema as
                                the real encoder golden, dummy finite tensors
                                only) + provenance sidecar
  --golden --golden-negative MODE
                                generate a deliberately malformed legacy golden
                                fixture (validator-rejection test material)
  --selftest                    host-only reference/format checks; no output

QWMO negative modes — each a targeted mutation of the valid fixture applied at
serialization time (the layout is known to this module only):
  bad-magic         wrong magic bytes
  truncated         file cut mid-payload
  trailing-bytes    extra bytes after the last case
  zero-seq          case 0 seq_len = 0
  short-seq         case 0 seq_len = 30 (below the documented minimum 62)
  rotary-dim        header rotary_dim = 32 (!= 64)
  grid-mismatch     case 0 grid_w = 9 (grid product != seq_len)
  overflow-seq      case 0 seq_len = 0x7FFFFFFF (above the documented bound)
  overflow-pos      case 0 first position = 2^24 (outside [0, 2^24))
  nonfinite-ref     case 0 first cos_exp value = NaN
  inv-freq-tamper   header inv_freq[0] = 2.0 (deviates from the formula)
  -- QA01-R01B-R02 (B2-01) additions --
  delta-int32-min   case 4 rope_delta = INT32_MIN (widen-before-negate class)
  delta-int32-max   case 4 rope_delta = INT32_MAX
  eff-pos-negative  case 4 effective position 1 + (-34) = -33 (outside [0,2^24))
  eff-pos-oversize  case 5 effective position (2^24-1) + 5 (outside [0,2^24))
  grid-zero         case 0 grid_t = 0 (empty axis)
  grid-huge         case 0 grid_w = 0xFFFFFFFF (extent above seq_len)
  grid-overflow-product
                    case 0 grid 0xFFFFFFFF x 0xFFFFFFFF x 2 (multiplication
                    overflow attempt — rejected per-factor before any product)
  qsa-split-nonzero case 0 split = 4 (non-canonical; split is indexer-only)
  grid-logical-pos  case 0 logical_pos = 64 (non-canonical on a grid kind)
  grid-rope-delta   case 1 rope_delta = 5 (non-canonical on a grid kind)
  aligned-split     case 1 split = 60 (aligned; the 62 straddle is mandatory)
  delta-tamper      case 4 rope_delta = -35 (the -34 decode is mandatory)
  missing-mandatory-id
                    case 5 case_id = 7 (the mandatory id 6 disappears)
  dup-case-id       case 1 case_id = 1 (duplicate id)
  nonfinite-inf     case 0 first cos_exp value = +Inf

Legacy golden negative modes (--golden-negative):
  g-partial-header    file cut to 30 bytes (header incomplete)
  g-truncated-payload file cut mid-payload
  g-trailing-bytes    extra bytes after the last payload
  g-zero-counts       img_patches_n = 0
  g-huge-counts       img_patches_n = 0x7FFFFFFF
  g-product-overflow  img grid 4096x4096x4096 (above the per-axis bound)
  g-patch-mismatch    img_patches_n = 1 vs grid 1x8x12
  g-merge-mismatch    img_merged_n = 25 (!= 96 / 4)
  g-odd-grid          img grid 1x3x32 (96 patches, odd spatial dim)
  g-rotary-dim        rotary_dim = 32 (!= 64)
  g-rope-delta-oob    rope_delta = 2^24 (outside (-2^24, 2^24))
  g-nan-bf16          img_patches[100] = bf16 NaN pattern
  g-inf-f32           mrope_cos[7] = +Inf
  g-pos-oob           pos3d[5] = 2^24 (outside [0, 2^24))

Stdlib only; host-only (no CUDA, no model). Exit 0 = success, 1 = failure.
"""

import argparse
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

MAGIC = b"QWMO"
FORMAT_VERSION = 1
THETA = 1.0e7
ROTARY_DIM = 64
N_PAIRS = 32
KIND_QSA_GRID = 0
KIND_INDEXER_SPLIT = 1
KIND_DECODE_DELTA = 2
MAX_POSITION = 1 << 24  # positions must lie in [0, 2^24)
MIN_SEQ_LEN = 62  # documented minimum for grid kinds (B-03: "< 62" rejected)
MAX_SEQ_LEN = 4096  # documented v1 bound (bounded parser memory)
HEADER_SIZE = 4 + 4 + 4 + 4 + N_PAIRS * 4 + 4  # 148
CASE_HEADER_SIZE = 9 * 4  # 36


def f32(x):
    """Round a Python number to float32 (round-to-nearest-even)."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def inv_freq_table():
    """Documented formula: inv_freq[i] = float32(1 / theta ** (2i / rotary_dim))."""
    return [f32(1.0 / (THETA ** (2.0 * i / ROTARY_DIM))) for i in range(N_PAIRS)]


def reference_row(pos_t, pos_h, pos_w, inv_freq):
    """One token's expected (cos, sin) rows, each f32[N_PAIRS].

    axis_of(f) = f % 3 (0 -> T, 1 -> H, 2 -> W; mrope_section [11,11,10]
    round-robin). angle = float32(float32(pos_axis) * inv_freq[f]).
    """
    cos_row, sin_row = [], []
    for f in range(N_PAIRS):
        pos = (pos_t, pos_h, pos_w)[f % 3]
        angle = f32(f32(pos) * inv_freq[f])
        cos_row.append(f32(math.cos(angle)))
        sin_row.append(f32(math.sin(angle)))
    return cos_row, sin_row


def grid_positions(grid_t, grid_h, grid_w):
    """Token i -> (t, h, w): w fastest, then h, then t (Qwen2-VL 3D order).

    Returns three lists (axis-major), each of length grid_t*grid_h*grid_w.
    """
    n = grid_t * grid_h * grid_w
    axes = ([], [], [])
    for i in range(n):
        w = i % grid_w
        h = (i // grid_w) % grid_h
        t = i // (grid_w * grid_h)
        axes[0].append(t)
        axes[1].append(h)
        axes[2].append(w)
    return axes


def build_cases():
    """The v1 case table (deterministic; no RNG).

    1. qsa_grid       id=1  T=64 grid 2x4x8   (plain 3D MRoPE rotation)
    2. indexer_split  id=2  T=64 grid 4x4x4 split=62 (62 % 4 == 2: block 15
                      starts at token 60 inside chunk 0, finishes in chunk 1)
    3. indexer_split  id=3  T=64 grid 2x4x8  split=63 (alternate unaligned
                      split; same straddling-block-15 geometry)
    4-6. decode_delta ids 4,5,6  logical_pos=64, deltas {0, -34, +5}
                      (zero, negative and positive rope deltas)
    """
    inv_freq = inv_freq_table()
    cases = []

    def grid_case(case_id, kind, grid, split=0):
        gt, gh, gw = grid
        axes = grid_positions(gt, gh, gw)
        n = gt * gh * gw
        cos, sin = [], []
        for i in range(n):
            c, s = reference_row(axes[0][i], axes[1][i], axes[2][i], inv_freq)
            cos.extend(c)
            sin.extend(s)
        return {"kind": kind, "case_id": case_id, "seq_len": n, "split": split,
                "logical_pos": 0, "rope_delta": 0, "grid": (gt, gh, gw),
                "pos3d": axes, "cos": cos, "sin": sin}

    def decode_case(case_id, logical_pos, rope_delta):
        # The decode path rotates with a SCALAR position on every frequency:
        # rope position = logical_pos + rope_delta (int32 add), applied to
        # all 32 pairs (no per-axis split for the decode token).
        p = logical_pos + rope_delta
        cos, sin = reference_row(p, p, p, inv_freq)
        return {"kind": KIND_DECODE_DELTA, "case_id": case_id, "seq_len": 1,
                "split": 0, "logical_pos": logical_pos, "rope_delta": rope_delta,
                "grid": (1, 1, 1), "pos3d": None, "cos": cos, "sin": sin}

    cases.append(grid_case(1, KIND_QSA_GRID, (2, 4, 8)))
    cases.append(grid_case(2, KIND_INDEXER_SPLIT, (4, 4, 4), split=62))
    cases.append(grid_case(3, KIND_INDEXER_SPLIT, (2, 4, 8), split=63))
    cases.append(decode_case(4, 64, 0))
    cases.append(decode_case(5, 64, -34))
    cases.append(decode_case(6, 64, 5))
    return cases


# ---------------------------------------------------------------------------
# Serialization. `patches` maps a dotted key to a replacement value applied
# at write time — the ONLY way negative fixtures are produced, so the byte
# layout knowledge stays inside this module.
# ---------------------------------------------------------------------------
NEGATIVE_MODES = {
    "bad-magic": {"header:magic": b"QWRM"},
    "truncated": None,  # handled by truncating the serialized bytes
    "trailing-bytes": None,  # handled by appending bytes
    "zero-seq": {"case:0:seq_len": 0},
    "short-seq": {"case:0:seq_len": 30},
    "rotary-dim": {"header:rotary_dim": 32},
    "grid-mismatch": {"case:0:grid_w": 9},
    "overflow-seq": {"case:0:seq_len": 0x7FFFFFFF},
    "overflow-pos": {"case:0:pos3d:0:0": MAX_POSITION},
    "nonfinite-ref": {"case:0:cos:0:0": float("nan")},
    "inv-freq-tamper": {"header:inv_freq:0": 2.0},
    # ---- QA01-R01B-R02 (B-R02-01 / B2-01): the new parser-contract classes --
    # INT32_MIN / INT32_MAX rope_delta — the widen-before-negate UB class
    # (the pre-R02 parser negated in int32 before converting to int64).
    "delta-int32-min": {"case:4:rope_delta": -2147483648},
    "delta-int32-max": {"case:4:rope_delta": 2147483647},
    # effective rotation position (logical_pos + rope_delta) outside the
    # documented [0, 2^24) position domain.
    "eff-pos-negative": {"case:4:logical_pos": 1, "case:4:rope_delta": -34},
    "eff-pos-oversize": {"case:5:logical_pos": MAX_POSITION - 1, "case:5:rope_delta": 5},
    # zero / oversized grid extents and multiplication-overflow attempts
    # (the pre-R02 parser multiplied three arbitrary uint32 factors into
    # uint64 before bounding them).
    "grid-zero": {"case:0:grid_t": 0},
    "grid-huge": {"case:0:grid_w": 0xFFFFFFFF},
    "grid-overflow-product": {"case:0:grid_t": 0xFFFFFFFF, "case:0:grid_h": 0xFFFFFFFF,
                              "case:0:grid_w": 2},
    # inconsistent canonical (irrelevant) fields — the pre-R02 parser ignored
    # grid-kind split/logical_pos/rope_delta entirely.
    "qsa-split-nonzero": {"case:0:split": 4},
    "grid-logical-pos": {"case:0:logical_pos": 64},
    "grid-rope-delta": {"case:1:rope_delta": 5},
    # mandatory-inventory violations: aligned-only split (the 62/63 straddle
    # is mandatory), altered delta, missing mandatory case id.
    "aligned-split": {"case:1:split": 60},
    "delta-tamper": {"case:4:rope_delta": -35},
    "missing-mandatory-id": {"case:5:case_id": 7},
    # duplicate case ids (a signature includes the id, so a duplicate
    # signature is necessarily a duplicate id).
    "dup-case-id": {"case:1:case_id": 1},
    # non-finite payload: positive-infinity variant of nonfinite-ref.
    "nonfinite-inf": {"case:0:cos:0:0": float("inf")},
}


def serialize(cases, patches=None):
    patches = patches or {}
    inv_freq = inv_freq_table()
    out = bytearray()

    def put(kind, value, key):
        nonlocal out
        if key in patches:
            value = patches[key]
        if kind == "u32":
            out.extend(struct.pack("<I", int(value) & 0xFFFFFFFF))
        elif kind == "i32":
            out.extend(struct.pack("<i", int(value)))
        else:
            out.extend(struct.pack("<f", float(value)))

    out.extend(b"QWRM" if "header:magic" in patches else MAGIC)
    put("u32", FORMAT_VERSION, "header:version")
    put("u32", ROTARY_DIM, "header:rotary_dim")
    put("u32", N_PAIRS, "header:n_pairs")
    for i, v in enumerate(inv_freq):
        put("f32", v, f"header:inv_freq:{i}")
    put("u32", len(cases), "header:n_cases")

    for ci, c in enumerate(cases):
        put("u32", c["kind"], f"case:{ci}:kind")
        put("u32", c["case_id"], f"case:{ci}:case_id")
        put("u32", c["seq_len"], f"case:{ci}:seq_len")
        put("u32", c["split"], f"case:{ci}:split")
        put("u32", c["logical_pos"], f"case:{ci}:logical_pos")
        put("i32", c["rope_delta"], f"case:{ci}:rope_delta")
        for axis, name in enumerate(("grid_t", "grid_h", "grid_w")):
            put("u32", c["grid"][axis], f"case:{ci}:{name}")
        if c["kind"] in (KIND_QSA_GRID, KIND_INDEXER_SPLIT):
            for axis in range(3):
                for t in range(c["seq_len"]):
                    put("i32", c["pos3d"][axis][t], f"case:{ci}:pos3d:{axis}:{t}")
            for t in range(c["seq_len"]):
                for f in range(N_PAIRS):
                    put("f32", c["cos"][t * N_PAIRS + f], f"case:{ci}:cos:{t}:{f}")
            for t in range(c["seq_len"]):
                for f in range(N_PAIRS):
                    put("f32", c["sin"][t * N_PAIRS + f], f"case:{ci}:sin:{t}:{f}")
        else:
            for f in range(N_PAIRS):
                put("f32", c["cos"][f], f"case:{ci}:cos:{f}")
            for f in range(N_PAIRS):
                put("f32", c["sin"][f], f"case:{ci}:sin:{f}")
    return bytes(out)


def expected_size(cases):
    """The v1 layout size computed independently of the serializer."""
    total = HEADER_SIZE
    for c in cases:
        if c["kind"] in (KIND_QSA_GRID, KIND_INDEXER_SPLIT):
            total += CASE_HEADER_SIZE + 3 * c["seq_len"] * 4
            total += 2 * c["seq_len"] * N_PAIRS * 4
        else:
            total += CASE_HEADER_SIZE + 2 * N_PAIRS * 4
    return total


def write_provenance(out_path, data, cases):
    generator = Path(__file__).resolve()
    prov = {
        "format": "QWMO",
        "format_version": FORMAT_VERSION,
        "generator": str(generator),
        "generator_sha256": hashlib.sha256(generator.read_bytes()).hexdigest(),
        "seed": "none (deterministic position grids; no RNG)",
        "config": {
            "theta": THETA,
            "rotary_dim": ROTARY_DIM,
            "n_pairs": N_PAIRS,
            "inv_freq_formula": "inv_freq[i] = float32(1 / theta ** (2i / rotary_dim))",
            "axis_rule": "axis_of(f) = f % 3 (0->T, 1->H, 2->W); mrope_section [11,11,10]",
            "angle_rule": "angle = float32(float32(pos_axis) * inv_freq[f])",
            "decode_rule": "rope position = logical_pos + rope_delta on every frequency",
        },
        "cases": [
            {"case_id": c["case_id"], "kind": c["kind"], "seq_len": c["seq_len"],
             "split": c["split"], "logical_pos": c["logical_pos"],
             "rope_delta": c["rope_delta"], "grid": list(c["grid"])}
            for c in cases
        ],
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "fixture_bytes": len(data),
    }
    sidecar = out_path.parent / (out_path.name + ".provenance.json")
    sidecar.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return sidecar


def generate(out_path, negative=None):
    out_path = Path(out_path)
    cases = build_cases()
    if negative is None:
        data = serialize(cases)
        assert len(data) == expected_size(cases), "serializer/layout disagreement"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        sidecar = write_provenance(out_path, data, cases)
        print(f"PASS: wrote {len(data)} bytes to {out_path} "
              f"(sha256={hashlib.sha256(data).hexdigest()})")
        print(f"PASS: wrote provenance sidecar {sidecar}")
        return 0
    # Negative mode: deliberately malformed fixture (parser-rejection material).
    patches = NEGATIVE_MODES[negative]
    data = serialize(cases, patches)
    if negative == "truncated":
        data = data[: len(data) // 2]
    elif negative == "trailing-bytes":
        data = data + b"\xde\xad\xbe\xef"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    print(f"wrote deliberately malformed fixture '{negative}' "
          f"({len(data)} bytes) to {out_path}")
    return 0


# ---------------------------------------------------------------------------
# QA01-R01B-R02 (B-R02-02; B2-02): the synthetic LEGACY golden fixture — the
# same binary schema as the real encoder golden, with DUMMY finite tensors
# only, never real encoder output. This is the ONLY sanctioned way to produce
# legacy-golden fixtures (positive or malformed) for the bounded typed
# validator (tests/qa01_golden_fixture.h) and the PRE_LIVE mock subcase.
#
# Geometry mirrors the documented FINAL_LIVE vision shapes (img 1x8x12 -> 96
# patches / 24 merged; vid 2x6x8 -> 96 / 24; seq_len = 96 + 96 = 192) — the
# relationships the bounded validator enforces (t*h*w == patches, merged ==
# patches / merge_unit, even spatial dims for the 2x2 spatial merge).
# mrope values use the documented 32-pair reference row, zero-padded to the
# 64-column legacy width; the legacy mrope table is NOT consumed by the
# current runner — FINAL_LIVE must re-pin its semantics against the real
# golden (this fixture proves schema/bounds validation only).
#
# Schema (little-endian):
#   header 52 B: u32 img_patches_n, img_merged_n, img_t, img_h, img_w,
#                vid_patches_n, vid_merged_n, vid_t, vid_h, vid_w, seq_len,
#                rotary_dim; i32 rope_delta
#   payload:     u16 img_patches[img_patches_n*1536], u16 img_merged
#                [img_merged_n*2048], u16 vid_patches[vid_patches_n*1536],
#                u16 vid_merged[vid_merged_n*2048], i32 pos3d[3*seq_len],
#                f32 mrope_cos[seq_len*64], f32 mrope_sin[seq_len*64]
# ---------------------------------------------------------------------------
GOLDEN_HEADER_BYTES = 52
GOLDEN_PATCH_ROW = 1536     # u16 (bf16) per patch row
GOLDEN_MERGED_ROW = 2048    # u16 (bf16) per merged row
GOLDEN_MERGE_UNIT = 4       # 2x2 spatial patch merge
GOLDEN_IMG_GRID = (1, 8, 12)
GOLDEN_VID_GRID = (2, 6, 8)
GOLDEN_ROTARY_DIM = 64
GOLDEN_SEQ_LEN = 1 * 8 * 12 + 2 * 6 * 8  # 96 + 96 = 192

# The malformed legacy-golden classes (B2-02). `patches` maps a dotted key to
# a replacement applied at write time — header fields ("golden:<field>") or
# individual payload elements ("golden:<array>:<flat_index>"). The payload is
# ALWAYS generated from the valid geometry: count-corrupting modes are
# rejected by the validator's bound/relationship checks before the size check,
# so no mode needs (or may have) a payload that matches a corrupted count.
NEGATIVE_MODES_GOLDEN = {
    "g-partial-header": None,     # truncated to 30 bytes (header incomplete)
    "g-truncated-payload": None,  # cut mid-payload
    "g-trailing-bytes": None,     # handled by appending bytes
    "g-zero-counts": {"golden:img_patches_n": 0},
    "g-huge-counts": {"golden:img_patches_n": 0x7FFFFFFF},
    "g-product-overflow": {"golden:img_t": 4096, "golden:img_h": 4096, "golden:img_w": 4096},
    "g-patch-mismatch": {"golden:img_patches_n": 1},  # patches=1 vs grid 1x8x12
    "g-merge-mismatch": {"golden:img_merged_n": 25},
    "g-odd-grid": {"golden:img_h": 3, "golden:img_w": 32},  # 1x3x32=96 patches, h odd
    "g-rotary-dim": {"golden:rotary_dim": 32},
    "g-rope-delta-oob": {"golden:rope_delta": 1 << 24},
    "g-nan-bf16": {"golden:img_patches:100": 0x7FC0},      # bf16 NaN pattern
    "g-inf-f32": {"golden:mrope_cos:7": float("inf")},
    "g-pos-oob": {"golden:pos3d:5": 1 << 24},
}


def f32_to_bf16_bits(x):
    """Round-to-nearest-even f32 -> bf16 bits (mirrors the test helper)."""
    u = struct.unpack("<I", struct.pack("<f", x))[0]
    lsb = (u >> 16) & 1
    bits = (u + 0x7FFF + lsb) >> 16
    assert bits & 0x7F80 != 0x7F80, "dummy value must stay finite"
    return bits


def dummy_bf16(i):
    """Deterministic finite dummy bf16 value (never real encoder data)."""
    return f32_to_bf16_bits(((i * 37) % 2003) / 1000.0 - 1.0)


def golden_positions():
    """Canonical pos3d [3][seq_len]: img-grid tokens then vid-grid tokens."""
    img_axes = grid_positions(*GOLDEN_IMG_GRID)
    vid_axes = grid_positions(*GOLDEN_VID_GRID)
    return [img_axes[a] + vid_axes[a] for a in range(3)]


def golden_mrope_tables(pos3d):
    """Documented 32-pair reference rows, zero-padded to the 64-column width."""
    inv_freq = inv_freq_table()
    cos_t, sin_t = [], []
    for i in range(GOLDEN_SEQ_LEN):
        c, s = reference_row(pos3d[0][i], pos3d[1][i], pos3d[2][i], inv_freq)
        cos_t.extend(c + [0.0] * (GOLDEN_ROTARY_DIM - N_PAIRS))
        sin_t.extend(s + [0.0] * (GOLDEN_ROTARY_DIM - N_PAIRS))
    return cos_t, sin_t


def expected_golden_size():
    """The legacy golden layout size computed independently of the serializer."""
    img_p = GOLDEN_IMG_GRID[0] * GOLDEN_IMG_GRID[1] * GOLDEN_IMG_GRID[2]
    img_m = img_p // GOLDEN_MERGE_UNIT
    vid_p = GOLDEN_VID_GRID[0] * GOLDEN_VID_GRID[1] * GOLDEN_VID_GRID[2]
    vid_m = vid_p // GOLDEN_MERGE_UNIT
    return (GOLDEN_HEADER_BYTES
            + img_p * GOLDEN_PATCH_ROW * 2 + img_m * GOLDEN_MERGED_ROW * 2
            + vid_p * GOLDEN_PATCH_ROW * 2 + vid_m * GOLDEN_MERGED_ROW * 2
            + 3 * GOLDEN_SEQ_LEN * 4
            + 2 * GOLDEN_SEQ_LEN * GOLDEN_ROTARY_DIM * 4)


def serialize_golden(patches=None):
    patches = patches or {}
    img_t, img_h, img_w = GOLDEN_IMG_GRID
    vid_t, vid_h, vid_w = GOLDEN_VID_GRID
    img_patches_n = img_t * img_h * img_w
    img_merged_n = img_patches_n // GOLDEN_MERGE_UNIT
    vid_patches_n = vid_t * vid_h * vid_w
    vid_merged_n = vid_patches_n // GOLDEN_MERGE_UNIT
    pos3d = golden_positions()
    mcos, msin = golden_mrope_tables(pos3d)

    out = bytearray()

    def put(kind, value, key):
        nonlocal out
        if key in patches:
            value = patches[key]
        if kind == "u32":
            out.extend(struct.pack("<I", int(value) & 0xFFFFFFFF))
        elif kind == "i32":
            out.extend(struct.pack("<i", int(value)))
        elif kind == "u16":
            out.extend(struct.pack("<H", int(value) & 0xFFFF))
        else:
            out.extend(struct.pack("<f", float(value)))

    put("u32", img_patches_n, "golden:img_patches_n")
    put("u32", img_merged_n, "golden:img_merged_n")
    put("u32", img_t, "golden:img_t")
    put("u32", img_h, "golden:img_h")
    put("u32", img_w, "golden:img_w")
    put("u32", vid_patches_n, "golden:vid_patches_n")
    put("u32", vid_merged_n, "golden:vid_merged_n")
    put("u32", vid_t, "golden:vid_t")
    put("u32", vid_h, "golden:vid_h")
    put("u32", vid_w, "golden:vid_w")
    put("u32", GOLDEN_SEQ_LEN, "golden:seq_len")
    put("u32", GOLDEN_ROTARY_DIM, "golden:rotary_dim")
    put("i32", 0, "golden:rope_delta")
    for i in range(img_patches_n):
        for j in range(GOLDEN_PATCH_ROW):
            k = i * GOLDEN_PATCH_ROW + j
            put("u16", dummy_bf16(k), f"golden:img_patches:{k}")
    for i in range(img_merged_n):
        for j in range(GOLDEN_MERGED_ROW):
            k = i * GOLDEN_MERGED_ROW + j
            put("u16", dummy_bf16(k + 1), f"golden:img_merged:{k}")
    for i in range(vid_patches_n):
        for j in range(GOLDEN_PATCH_ROW):
            k = i * GOLDEN_PATCH_ROW + j
            put("u16", dummy_bf16(k + 2), f"golden:vid_patches:{k}")
    for i in range(vid_merged_n):
        for j in range(GOLDEN_MERGED_ROW):
            k = i * GOLDEN_MERGED_ROW + j
            put("u16", dummy_bf16(k + 3), f"golden:vid_merged:{k}")
    for axis in range(3):
        for t in range(GOLDEN_SEQ_LEN):
            put("i32", pos3d[axis][t], f"golden:pos3d:{axis * GOLDEN_SEQ_LEN + t}")
    for t in range(GOLDEN_SEQ_LEN):
        for f in range(GOLDEN_ROTARY_DIM):
            put("f32", mcos[t * GOLDEN_ROTARY_DIM + f], f"golden:mrope_cos:{t * GOLDEN_ROTARY_DIM + f}")
    for t in range(GOLDEN_SEQ_LEN):
        for f in range(GOLDEN_ROTARY_DIM):
            put("f32", msin[t * GOLDEN_ROTARY_DIM + f], f"golden:mrope_sin:{t * GOLDEN_ROTARY_DIM + f}")
    return bytes(out)


def write_golden_provenance(out_path, data):
    generator = Path(__file__).resolve()
    prov = {
        "format": "LEGACY-GOLDEN-SYNTH",
        "generator": str(generator),
        "generator_sha256": hashlib.sha256(generator.read_bytes()).hexdigest(),
        "seed": "none (deterministic dummy tensors; no RNG)",
        "schema": {
            "header_bytes": GOLDEN_HEADER_BYTES,
            "img_grid": list(GOLDEN_IMG_GRID),
            "vid_grid": list(GOLDEN_VID_GRID),
            "img_patches": 1 * 8 * 12,
            "img_merged": (1 * 8 * 12) // GOLDEN_MERGE_UNIT,
            "vid_patches": 2 * 6 * 8,
            "vid_merged": (2 * 6 * 8) // GOLDEN_MERGE_UNIT,
            "seq_len": GOLDEN_SEQ_LEN,
            "rotary_dim": GOLDEN_ROTARY_DIM,
            "rope_delta": 0,
            "merge_unit": GOLDEN_MERGE_UNIT,
            "patch_row_u16": GOLDEN_PATCH_ROW,
            "merged_row_u16": GOLDEN_MERGED_ROW,
            "note": "dummy finite tensors only; never real encoder output",
        },
        "fixture_sha256": hashlib.sha256(data).hexdigest(),
        "fixture_bytes": len(data),
    }
    sidecar = out_path.parent / (out_path.name + ".provenance.json")
    sidecar.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return sidecar


def generate_golden(out_path, golden_negative=None):
    out_path = Path(out_path)
    if golden_negative is None:
        data = serialize_golden()
        assert len(data) == expected_golden_size(), "golden serializer/layout disagreement"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(data)
        sidecar = write_golden_provenance(out_path, data)
        print(f"PASS: wrote synthetic legacy golden fixture {len(data)} bytes to {out_path} "
              f"(sha256={hashlib.sha256(data).hexdigest()})")
        print(f"PASS: wrote provenance sidecar {sidecar}")
        return 0
    # Negative mode: deliberately malformed golden fixture (validator-rejection
    # material). Header/payload-value patches only; the payload geometry stays
    # valid so each mode is rejected at its intended check.
    patches = NEGATIVE_MODES_GOLDEN[golden_negative]
    data = serialize_golden(patches)
    if golden_negative == "g-partial-header":
        data = data[:30]
    elif golden_negative == "g-truncated-payload":
        data = data[: len(data) // 2]
    elif golden_negative == "g-trailing-bytes":
        data = data + b"\xde\xad\xbe\xef"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    print(f"wrote deliberately malformed golden fixture '{golden_negative}' "
          f"({len(data)} bytes) to {out_path}")
    return 0


# ---------------------------------------------------------------------------
# Selftest (requirement B-01): host-only reference/format checks.
# ---------------------------------------------------------------------------
def selftest():
    failures = []

    def check(name, ok, detail=""):
        print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
        if not ok:
            failures.append(name)

    print("== QA01 MRoPE reference selftest (host-only, model-free) ==")
    inv_freq = inv_freq_table()
    cases = build_cases()
    data = serialize(cases)

    # 1. inv_freq: documented formula, range, monotonicity.
    check("inv_freq[0] == 1.0 exactly", inv_freq[0] == 1.0)
    check("inv_freq matches the documented formula bit-exactly",
          all(v == f32(1.0 / (THETA ** (2.0 * i / ROTARY_DIM)))
              for i, v in enumerate(inv_freq)))
    check("inv_freq in (0, 1] and strictly decreasing",
          all(0.0 < v <= 1.0 for v in inv_freq)
          and all(a > b for a, b in zip(inv_freq, inv_freq[1:])))

    # 2. Axis rule: f % 3 -> (T,H,W) with section sizes [11, 11, 10].
    counts = [sum(1 for f in range(N_PAIRS) if f % 3 == a) for a in range(3)]
    check("axis section sizes are [11, 11, 10]", counts == [11, 11, 10], f"got {counts}")

    # 3. Token 0 of case 1 (all positions 0): cos == 1.0, sin == 0.0 exactly.
    c0 = cases[0]
    row0_cos = c0["cos"][:N_PAIRS]
    row0_sin = c0["sin"][:N_PAIRS]
    check("all-zero-position token: cos row exactly 1.0, sin row exactly 0.0",
          all(v == 1.0 for v in row0_cos) and all(v == 0.0 for v in row0_sin))

    # 4. Closed form against an independent double-precision angle.
    #    The fixture rounds the angle to float32 once; recomputing the angle
    #    in full double precision must agree within 1e-5 (the f32 rounding of
    #    the angle is <= 2^-24 relative, so the cos/sin deviation is tiny).
    worst = 0.0
    for c in cases:
        if c["kind"] in (KIND_QSA_GRID, KIND_INDEXER_SPLIT):
            for t in range(c["seq_len"]):
                pos = (c["pos3d"][0][t], c["pos3d"][1][t], c["pos3d"][2][t])
                for f in range(N_PAIRS):
                    angle_d = pos[f % 3] * inv_freq[f]  # full double precision
                    worst = max(worst, abs(c["cos"][t * N_PAIRS + f] - math.cos(angle_d)),
                                abs(c["sin"][t * N_PAIRS + f] - math.sin(angle_d)))
        else:
            p = c["logical_pos"] + c["rope_delta"]
            for f in range(N_PAIRS):
                angle_d = p * inv_freq[f]
                worst = max(worst, abs(c["cos"][f] - math.cos(angle_d)),
                            abs(c["sin"][f] - math.sin(angle_d)))
    check("every reference value matches the double-precision closed form "
          "(max deviation <= 1e-5)", worst <= 1e-5, f"max deviation {worst:.3e}")

    # 5. Unit norm and boundedness of every emitted reference value.
    norm_ok = True
    for c in cases:
        for i in range(len(c["cos"])):
            n = c["cos"][i] ** 2 + c["sin"][i] ** 2
            if not (abs(n - 1.0) <= 1e-5 and abs(c["cos"][i]) <= 1.0 + 1e-6
                    and abs(c["sin"][i]) <= 1.0 + 1e-6):
                norm_ok = False
                break
        if not norm_ok:
            break
    check("every (cos, sin) pair has unit norm within 1e-5 and |v| <= 1+1e-6", norm_ok)

    # 6. Structural invariants of the case table.
    kinds = sorted({c["kind"] for c in cases})
    ids = [c["case_id"] for c in cases]
    check("all three case kinds are present", kinds == [0, 1, 2], f"got {kinds}")
    check("case_ids are unique and >= 1", len(set(ids)) == len(ids) and min(ids) >= 1)
    struct_ok = True
    for c in cases:
        if c["kind"] in (KIND_QSA_GRID, KIND_INDEXER_SPLIT):
            if c["grid"][0] * c["grid"][1] * c["grid"][2] != c["seq_len"]:
                struct_ok = False
            if not (MIN_SEQ_LEN <= c["seq_len"] <= MAX_SEQ_LEN):
                struct_ok = False
            if any(not (0 <= v < MAX_POSITION) for axis in c["pos3d"] for v in axis):
                struct_ok = False
            if c["kind"] == KIND_INDEXER_SPLIT and not (1 <= c["split"] < c["seq_len"]):
                struct_ok = False
        else:
            if c["seq_len"] != 1 or c["grid"] != (1, 1, 1) or c["split"] != 0:
                struct_ok = False
            if not (1 <= c["logical_pos"] < MAX_POSITION and abs(c["rope_delta"]) < MAX_POSITION):
                struct_ok = False
    check("grid products, sequence bounds, position ranges and split rules hold", struct_ok)

    # 7. Distinct t/h/w axes are actually exercised (B-01: distinct t/h/w).
    axes1 = cases[0]["pos3d"]
    n = cases[0]["seq_len"]
    check("case 1 exercises distinct T/H/W positions (t!=h, h!=w, t!=w all occur)",
          any(axes1[0][i] != axes1[1][i] for i in range(n))
          and any(axes1[1][i] != axes1[2][i] for i in range(n))
          and any(axes1[0][i] != axes1[2][i] for i in range(n)))

    # 8. Determinism: serializing twice yields byte-identical output.
    data2 = serialize(build_cases())
    check("serialization is deterministic (byte-identical across runs)", data == data2,
          f"sha256 {hashlib.sha256(data).hexdigest()[:16]}...")

    # 9. Layout: the serialized size matches the independently computed size.
    check("serialized size matches the independently computed v1 layout",
          len(data) == expected_size(cases), f"{len(data)} vs {expected_size(cases)}")

    # 10. Header round-trip.
    magic, version, rotary_dim, n_pairs = struct.unpack("<4sIII", data[:16])
    n_cases = struct.unpack("<I", data[HEADER_SIZE - 4:HEADER_SIZE])[0]
    check("header round-trips (magic, version, rotary_dim, n_pairs, n_cases)",
          magic == MAGIC and version == FORMAT_VERSION and rotary_dim == ROTARY_DIM
          and n_pairs == N_PAIRS and n_cases == len(cases))

    # 11. Every negative mode exists and actually deviates from the valid fixture.
    neg_ok = True
    for mode, patches in NEGATIVE_MODES.items():
        if patches is None:
            neg = serialize(cases)[: len(data) // 2] if mode == "truncated" \
                else data + b"\xde\xad\xbe\xef"
        else:
            neg = serialize(cases, patches)
        if neg == data:
            neg_ok = False
            break
    check("all negative modes are registered and produce non-valid fixtures",
          neg_ok and set(NEGATIVE_MODES) == {
              "bad-magic", "truncated", "trailing-bytes", "zero-seq", "short-seq",
              "rotary-dim", "grid-mismatch", "overflow-seq", "overflow-pos",
              "nonfinite-ref", "inv-freq-tamper",
              # QA01-R01B-R02 (B2-01) additions:
              "delta-int32-min", "delta-int32-max", "eff-pos-negative",
              "eff-pos-oversize", "grid-zero", "grid-huge", "grid-overflow-product",
              "qsa-split-nonzero", "grid-logical-pos", "grid-rope-delta",
              "aligned-split", "delta-tamper", "missing-mandatory-id",
              "dup-case-id", "nonfinite-inf"})

    # 12. Legacy golden schema invariants (QA01-R01B-R02 / B2-02): the
    #     synthetic fixture obeys exactly the relationships the bounded typed
    #     validator (tests/qa01_golden_fixture.h) enforces.
    img_p = GOLDEN_IMG_GRID[0] * GOLDEN_IMG_GRID[1] * GOLDEN_IMG_GRID[2]
    img_m = img_p // GOLDEN_MERGE_UNIT
    vid_p = GOLDEN_VID_GRID[0] * GOLDEN_VID_GRID[1] * GOLDEN_VID_GRID[2]
    vid_m = vid_p // GOLDEN_MERGE_UNIT
    check("golden geometry: t*h*w == patches and merged == patches/merge_unit",
          (img_p, img_m, vid_p, vid_m) == (96, 24, 96, 24),
          f"img {img_p}/{img_m}, vid {vid_p}/{vid_m}")
    check("golden spatial grid dims are even (the 2x2 merge tiles h/w)",
          GOLDEN_IMG_GRID[1] % 2 == 0 and GOLDEN_IMG_GRID[2] % 2 == 0
          and GOLDEN_VID_GRID[1] % 2 == 0 and GOLDEN_VID_GRID[2] % 2 == 0)
    gd = serialize_golden()
    check("golden serialized size matches the independently computed layout",
          len(gd) == expected_golden_size(), f"{len(gd)} vs {expected_golden_size()}")
    check("golden serialization is deterministic (byte-identical across runs)",
          gd == serialize_golden())
    gpos = golden_positions()
    check("golden pos3d canonical and inside [0, 2^24)",
          len(gpos) == 3 and all(len(a) == GOLDEN_SEQ_LEN for a in gpos)
          and all(0 <= v < MAX_POSITION for axis in gpos for v in axis))
    gcos, gsin = golden_mrope_tables(gpos)
    check("golden mrope tables finite and bounded (|v| <= 1+1e-6)",
          len(gcos) == len(gsin) == GOLDEN_SEQ_LEN * GOLDEN_ROTARY_DIM
          and all(math.isfinite(v) and abs(v) <= 1.0 + 1e-6 for v in gcos + gsin))
    check("golden dummy bf16 values are finite (no NaN/Inf patterns)",
          all((dummy_bf16(i) & 0x7F80) != 0x7F80 for i in range(4096)))

    # 13. Every golden negative mode exists and deviates from the valid golden.
    gneg_ok = True
    for mode, gpatches in NEGATIVE_MODES_GOLDEN.items():
        if gpatches is None:
            gneg = (gd[:30] if mode == "g-partial-header"
                    else gd[: len(gd) // 2] if mode == "g-truncated-payload"
                    else gd + b"\xde\xad\xbe\xef")
        else:
            gneg = serialize_golden(gpatches)
        if gneg == gd:
            gneg_ok = False
            break
    check("all golden negative modes are registered and produce non-valid fixtures",
          gneg_ok and set(NEGATIVE_MODES_GOLDEN) == {
              "g-partial-header", "g-truncated-payload", "g-trailing-bytes",
              "g-zero-counts", "g-huge-counts", "g-product-overflow",
              "g-patch-mismatch", "g-merge-mismatch", "g-odd-grid", "g-rotary-dim",
              "g-rope-delta-oob", "g-nan-bf16", "g-inf-f32", "g-pos-oob"})

    if failures:
        print(f"FAIL: {len(failures)} check(s) failed: {', '.join(failures)}")
        return 1
    print("PASS: all MRoPE reference selftest checks passed")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="QA01-R01B independent MRoPE reference / synthetic oracle "
                    "fixture generator (deterministic, model-free)")
    ap.add_argument("--out", help="output fixture path (required unless --selftest)")
    ap.add_argument("--negative", choices=sorted(NEGATIVE_MODES),
                    help="emit a deliberately malformed QWMO oracle fixture "
                         "(parser-rejection test material; requires --out)")
    ap.add_argument("--golden", action="store_true",
                    help="emit the synthetic LEGACY golden fixture (same binary "
                         "schema as the real encoder golden, dummy finite tensors "
                         "only) instead of the QWMO oracle (QA01-R01B-R02 / B2-02)")
    ap.add_argument("--golden-negative", choices=sorted(NEGATIVE_MODES_GOLDEN),
                    help="emit a deliberately malformed legacy golden fixture "
                         "(validator-rejection test material; requires --golden and --out)")
    ap.add_argument("--selftest", action="store_true",
                    help="run host-only reference/format checks; no output file")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.out:
        ap.error("--out is required unless --selftest")
    if args.golden_negative and not args.golden:
        ap.error("--golden-negative requires --golden")
    if args.golden:
        return generate_golden(Path(args.out), golden_negative=args.golden_negative)
    return generate(Path(args.out), negative=args.negative)


if __name__ == "__main__":
    sys.exit(main())
