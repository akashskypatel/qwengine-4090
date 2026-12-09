// T00-V01: host-only reproducers for the two GPU defects F01 and F02 recorded in the
// qwengine-4090 audit (qwengine-4090.md, "F01" L64-83 and "F02" L85-95).
//
// Both reproducers are MODEL-FREE and CUDA-FREE by design: they re-declare the stock
// byte-layout constants and re-implement the stock bookkeeping/arithmetic verbatim on
// the host, then assert the ORIGINAL (incorrect) behavior documented by the audit.
// They demonstrate the defect; they do NOT test a fix. T01/T02 replace them with the
// acceptance tests when the defects are repaired. If this test fails after a change to
// src/model/expert_offload.{h,cu} or src/model/forward.cpp, the stock behavior changed
// and the audit references must be re-checked.
//
// F01 (stale prefetch tag): with loop core [12,28), depth 3, gpu_moe_layers=27 and the
// default 900 MiB double-buffered pool, the offloaded prefill calls are
// 27 -> 27 -> 27 -> 28 while Forward::moe() lookahead always requests l+1
// (src/model/forward.cpp L322-328). The run_prefill miss path overwrites the chosen
// staging buffer WITHOUT clearing its prefetched_layer_ tag
// (src/model/expert_offload.cu L710-737), so the fourth call "hits" a stale tag for
// layer 28 while the buffer physically holds layer 27: requested=28, actual=27.
//
// F02 (cache-minimum disagreement): bytes_for_slots(64) = 113,246,976 B is the
// constructor's cache-mode floor ("at least 64 slots", expert_offload.cu L98-102), but
// the inverse max_slots_in_bytes() subtracts a flat 2,048 B alignment reserve and
// reports 63 slots (expert_offload.cu L67-73) -- one short of the 64 distinct experts
// a full M=8 x K=8 verify batch can require.
//
// Expected numbers come from the audit trace table (qwengine-4090.md L72-77, L85-95).
// Constants are re-derived from src/core/model_dims.h (host-safe) and cross-checked
// against the values written in src/model/expert_offload.h.

#include "core/model_dims.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>

namespace {

namespace dims = qwengine::dims;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

// --------------------------------------------------------------------------------------
// Stock byte layout, re-declared from src/model/expert_offload.h (which cannot be
// included host-side: it pulls in CUDA headers). Every value is cross-checked against
// the constants written in that header below.
// --------------------------------------------------------------------------------------
namespace layout {

constexpr std::uint64_t kExpertAlign = 256;  // expert_offload.h L37
constexpr std::uint64_t align_up(std::uint64_t v) noexcept {
    return (v + kExpertAlign - 1) & ~(kExpertAlign - 1);
}

// Per-expert section sizes (expert_offload.h L47-54).
constexpr std::uint64_t kW13CodeExp =
    std::uint64_t(2 * dims::kExpertInter) * (dims::kHidden / 2);      // 1,048,576 B
constexpr std::uint64_t kW13ScaleExp =
    std::uint64_t(2 * dims::kExpertInter) * (dims::kHidden / 16);     // 131,072 B
constexpr std::uint64_t kW2CodeExp =
    std::uint64_t(dims::kHidden) * (dims::kExpertInter / 2);          // 524,288 B
constexpr std::uint64_t kW2ScaleExp =
    std::uint64_t(dims::kHidden) * (dims::kExpertInter / 16);         // 65,536 B
// expert_offload.h L55-56 documents kExpertBytes as 1,769,484 B.
constexpr std::uint64_t kExpertBytes =
    kW13CodeExp + kW13ScaleExp + kW2CodeExp + kW2ScaleExp + 3 * sizeof(float);

// Whole-layer layout (expert_offload.h L58-72).
constexpr std::uint64_t kW13Codes = std::uint64_t(dims::kExperts) * kW13CodeExp;
constexpr std::uint64_t kW13Scales = std::uint64_t(dims::kExperts) * kW13ScaleExp;
constexpr std::uint64_t kW2Codes = std::uint64_t(dims::kExperts) * kW2CodeExp;
constexpr std::uint64_t kW2Scales = std::uint64_t(dims::kExperts) * kW2ScaleExp;
constexpr std::uint64_t kFactors =
    align_up(std::uint64_t(dims::kExperts) * sizeof(float));

constexpr std::uint64_t kOffW13Codes = 0;
constexpr std::uint64_t kOffW13Scales = align_up(kOffW13Codes + kW13Codes);
constexpr std::uint64_t kOffW13GateF = align_up(kOffW13Scales + kW13Scales);
constexpr std::uint64_t kOffW13UpF = align_up(kOffW13GateF + kFactors);
constexpr std::uint64_t kOffW2Codes = align_up(kOffW13UpF + kFactors);
constexpr std::uint64_t kOffW2Scales = align_up(kOffW2Codes + kW2Codes);
constexpr std::uint64_t kOffW2F = align_up(kOffW2Scales + kW2Scales);
constexpr std::uint64_t kTotal = align_up(kOffW2F + kFactors);

}  // namespace layout

// --------------------------------------------------------------------------------------
// Stock capacity functions, verbatim from src/model/expert_offload.cu L67-86.
// --------------------------------------------------------------------------------------
std::int32_t max_slots_in_bytes(std::uint64_t bytes) noexcept {
    constexpr std::uint64_t kSlotBytes = layout::kExpertBytes;
    if (bytes < kSlotBytes + 2048) return 0;
    // Account for 7 section alignments (<= 7 * 256 = 1792 B).
    const std::uint64_t usable = bytes - 2048;
    return static_cast<std::int32_t>(usable / kSlotBytes);
}

std::uint64_t bytes_for_slots(std::int32_t slots) noexcept {
    const std::uint64_t s = static_cast<std::uint64_t>(std::max(slots, 0));
    std::uint64_t off = 0;
    off = layout::align_up(off + s * layout::kW13CodeExp);
    off = layout::align_up(off + s * layout::kW13ScaleExp);
    off = layout::align_up(off + s * sizeof(float));
    off = layout::align_up(off + s * sizeof(float));
    off = layout::align_up(off + s * layout::kW2CodeExp);
    off = layout::align_up(off + s * layout::kW2ScaleExp);
    off = layout::align_up(off + s * sizeof(float));
    return off;
}

// --------------------------------------------------------------------------------------
// F01: deterministic simulation of the stock double-buffered prefill bookkeeping.
//
// Mirrors the double-buffered branch of ExpertOffloadManager::run_prefill
// (expert_offload.cu L710-737) plus the lookahead request from Forward::moe
// (forward.cpp L322-328) for the offloaded-call sequence produced by
// Forward::all_layers (forward.cpp L481-529) with loop core [12,28), depth 3 and
// gpu_moe_layers=27: prelude [0,12) is resident; each of the 3 core passes runs
// layer 27 (the only offloaded core layer) with lookahead to 28; the coda then runs
// layer 28 with lookahead to 29.
//
// The audit (qwengine-4090.md L70-79) states the failure is deterministic under a
// schedule where every transfer finishes before the next call, so the simulation
// models stream/event ordering as completed and tracks only buffer identity,
// prefetched_layer_ tags, and the toggle.
// --------------------------------------------------------------------------------------
struct StageSim {
    // ExpertOffloadManager state (reset on first prefill entry, expert_offload.cu
    // L697-703): prefetched_layer_ = {-1, -1}, prefill_toggle_ = 0.
    int tag[2] = {-1, -1};       // mirrors prefetched_layer_
    int contents[2] = {-1, -1};  // physical layer identity of each staging buffer
    int toggle = 0;              // mirrors prefill_toggle_

    struct Result {
        int buf = -1;       // staging buffer selected for compute
        bool hit = false;   // selected via a prefetched_layer_ tag match
        int actual = -1;    // layer whose bytes the buffer physically held
    };

    // One run_prefill call with T > 96 (the double-buffered path; the short-prefill
    // and UVA-fallback branches do not apply to the 900 MiB pool scenario).
    Result run(int layer_slot, int next_layer_slot) {
        Result r;
        // Hit/miss selection (expert_offload.cu L710-726).
        if (tag[0] == layer_slot) {
            r.buf = 0;
            r.hit = true;
            tag[0] = -1;
        } else if (tag[1] == layer_slot) {
            r.buf = 1;
            r.hit = true;
            tag[1] = -1;
        } else {
            // Miss: DMA host_base -> stages[toggle]. The stock miss path does NOT
            // clear tag[toggle], so a stale tag survives the overwrite (F01).
            r.buf = toggle;
            contents[toggle] = layer_slot;
        }
        r.actual = contents[r.buf];

        // Lookahead prefetch of the successor layer (expert_offload.cu L728-736),
        // requested by Forward::moe as l+1 whenever l+1 is offloaded
        // (forward.cpp L322-328).
        if (next_layer_slot >= 0) {
            const int nxt = r.buf ^ 1;
            contents[nxt] = next_layer_slot;
            tag[nxt] = next_layer_slot;
        }
        toggle = r.buf ^ 1;  // expert_offload.cu L737
        return r;
    }
};

void test_f01_stale_prefetch_tag() {
    std::cout << "F01: looped offloaded prefill uses the wrong expert layer\n";

    // Scenario preconditions from the audit trigger (qwengine-4090.md L66):
    //   loop core [12,28), depth 3, gpu_moe_layers=27 (layers 0-26 resident),
    //   T > 96, pool >= 2 full layers (default 900 MiB pool; double-buffered).
    // The pool arithmetic is asserted in test_f02 below; here we drive the exact
    // offloaded-call sequence: 27 (pass 0) -> 27 (pass 1) -> 27 (pass 2) -> 28 (coda).
    StageSim sim;
    struct Call {
        int requested;  // layer_slot passed to run_prefill
        int next;       // lookahead request (l+1, offloaded) per forward.cpp L322-328
    };
    const Call calls[] = {{27, 28}, {27, 28}, {27, 28}, {28, 29}};

    // Audit trace table, qwengine-4090.md L72-77 (buffer contents and prefetch tags
    // after each operation).
    struct Row {
        int buf;
        int contents0;
        int contents1;
        int tag0;
        int tag1;
    };
    const Row expected_rows[] = {
        {0, 27, 28, -1, 28},  // layer 27, pass 0
        {1, 28, 27, 28, 28},  // layer 27, pass 1
        {0, 27, 28, 28, 28},  // layer 27, pass 2
    };

    std::cout << "  op                  buf  contents        tags          requested actual\n";
    for (std::size_t i = 0; i < 3; ++i) {
        const auto r = sim.run(calls[i].requested, calls[i].next);
        require(r.buf == expected_rows[i].buf, "F01 selected buffer differs from audit trace");
        require(sim.contents[0] == expected_rows[i].contents0,
                "F01 buffer 0 contents differ from audit trace");
        require(sim.contents[1] == expected_rows[i].contents1,
                "F01 buffer 1 contents differ from audit trace");
        require(sim.tag[0] == expected_rows[i].tag0, "F01 prefetch tag 0 differs from audit trace");
        require(sim.tag[1] == expected_rows[i].tag1, "F01 prefetch tag 1 differs from audit trace");
        require(r.actual == calls[i].requested, "F01 calls 1-3 must use the requested layer");
        std::cout << "  layer " << calls[i].requested << " pass " << i
                  << (r.hit ? " (hit)" : " (miss)")
                  << "        " << r.buf << "   [" << sim.contents[0] << ", " << sim.contents[1]
                  << "]         [" << sim.tag[0] << ", " << sim.tag[1] << "]         "
                  << calls[i].requested << "       " << r.actual << "\n";
    }

    // The defect: layer 28 (coda) hits the stale tag[0]==28 left by the pass-2 miss
    // overwrite, while buffer 0 physically holds layer 27.
    const auto r4 = sim.run(calls[3].requested, calls[3].next);
    require(r4.hit, "F01 call 4 must be an apparent tag hit");
    require(r4.buf == 0, "F01 call 4 must select buffer 0 via the stale tag");
    require(r4.actual == 27, "F01 call 4 must actually use layer 27 (stale contents)");
    std::cout << "  layer 28 coda       " << r4.buf << "   [" << sim.contents[0] << ", "
              << sim.contents[1] << "]         [" << sim.tag[0] << ", " << sim.tag[1]
              << "]         " << calls[3].requested << "       " << r4.actual
              << "   (apparent hit on stale tag)\n";

    require(r4.actual != calls[3].requested, "F01 defect did not reproduce");
    std::cout << "  F01 REPRODUCED: requested=28 actual=27 -- the miss path overwrites\n"
              << "  the staging buffer without clearing prefetched_layer_, so the coda\n"
              << "  call hits a stale tag for layer 28 while buffer 0 holds layer 27.\n";
}

// --------------------------------------------------------------------------------------
// F02: the cache-mode minimum and the admitted-pool budget disagree.
// --------------------------------------------------------------------------------------
void test_f02_cache_minimum_disagreement() {
    std::cout << "F02: cache minimum and admitted pool budget disagree\n";

    // Cross-checks against the values written in expert_offload.h.
    require(layout::kExpertBytes == 1769484ull, "kExpertBytes != 1,769,484 (header L56)");
    require(layout::kW13CodeExp == 1048576ull, "kW13CodeExp != 1,048,576 (header L48)");
    require(layout::kW13ScaleExp == 131072ull, "kW13ScaleExp != 131,072 (header L50)");
    require(layout::kW2CodeExp == 524288ull, "kW2CodeExp != 524,288 (header L52)");
    require(layout::kW2ScaleExp == 65536ull, "kW2ScaleExp != 65,536 (header L54)");

    // Audit F02 (qwengine-4090.md L87): the exact layout function computes
    // bytes_for_slots(64) = 113,246,976 bytes (108.000732 MiB).
    constexpr std::uint64_t kAuditBytesFor64 = 113246976ull;
    require(bytes_for_slots(64) == kAuditBytesFor64, "bytes_for_slots(64) != 113,246,976");

    // The constructor floor for Cache mode (expert_offload.cu L98-102):
    //   kMinCacheBytes = bytes_for_slots(kMaxM * kTopK) with kMaxM = kMaxStepTokens,
    //   kTopK = dims::kTopK (expert_offload.cu L16-17).
    constexpr std::int32_t kRequiredSlots = dims::kMaxStepTokens * dims::kTopK;  // 8 * 8 = 64
    static_assert(kRequiredSlots == 64, "full verify batch width changed");
    const std::uint64_t kMinCacheBytes = bytes_for_slots(kRequiredSlots);
    require(kMinCacheBytes == kAuditBytesFor64, "constructor floor != bytes_for_slots(64)");

    // The inverse capacity function (expert_offload.cu L67-73) subtracts a flat
    // 2,048 B alignment reserve and reports 63 slots -- one short of the 64 the
    // floor claims to provide.
    const std::int32_t admitted = max_slots_in_bytes(kMinCacheBytes);
    require(admitted == 63, "max_slots_in_bytes(113,246,976) != 63");
    require(admitted < kRequiredSlots, "F02 defect did not reproduce");
    std::cout << "  bytes_for_slots(64)                     = " << kAuditBytesFor64 << " B\n";
    std::cout << "  max_slots_in_bytes(113,246,976)         = " << admitted << " slots\n";
    std::cout << "  required for a full M=8 x K=8 verify    = " << kRequiredSlots << " slots\n";
    std::cout << "  F02 REPRODUCED: the constructor clamps Cache-mode pools to a\n"
              << "  minimum that the conservative inverse function admits as only 63\n"
              << "  slots; a batch with 64 distinct experts can hit 'no unpinned\n"
              << "  cache slot available' (expert_offload.cu pick_victim_slot).\n";

    // Boundary table for the fix's acceptance checks (qwengine-4090.md L95):
    // informational here; T02 turns these into assertions on the corrected contract.
    std::cout << "  boundary observations (slots -> bytes_for_slots, admitted back):\n";
    for (const int s : {0, 63, 64, 65}) {
        const std::uint64_t b = bytes_for_slots(s);
        std::cout << "    " << s << " -> " << b << " B, max_slots_in_bytes -> "
                  << max_slots_in_bytes(b) << "\n";
    }
    // The inverse function needs 2,048 B MORE than the floor to admit 64 slots:
    //   64 * kExpertBytes + 2,048 = 113,249,024.
    require(max_slots_in_bytes(kAuditBytesFor64 + 2048) == 64,
            "floor+2,048 should admit 64 slots");
    std::cout << "    pool of bytes_for_slots(64) + 2,048 B admits 64 slots "
              "(the floor itself does not)\n";

    // Default-pool consequences (expert_offload.h L89: pool_bytes = 900 MiB):
    //   - 2 * kTotal <= 900 MiB, so the default pool is double-buffered (this is the
    //     F01 scenario precondition), and
    //   - cache_slots_ = max_slots_in_bytes(900 MiB) = 533.
    constexpr std::uint64_t kPoolDefault = 900ull << 20;  // expert_offload.h L89
    const bool double_buffered = kPoolDefault >= 2 * layout::kTotal;
    require(double_buffered, "default 900 MiB pool must be >= 2 full layers (F01 precondition)");
    require(kPoolDefault >= layout::kTotal, "default pool must exceed one layer (no UVA fallback)");
    const std::int32_t default_slots = max_slots_in_bytes(kPoolDefault);
    require(default_slots == 533, "default-pool cache_slots_ != 533");
    std::cout << "  computed kTotal                          = " << layout::kTotal << " B\n";
    std::cout << "  default 900 MiB pool: double-buffered    = " << (double_buffered ? "yes" : "no")
              << ", cache_slots_ = " << default_slots << "\n";

    // Observation (do not fix in T00): the header comment at expert_offload.h L42
    // states "432.00 MiB = 452,988,928 B", but the constants compute kTotal =
    // 452,987,904 B -- a 1,024 B discrepancy between comment and code.
    if (layout::kTotal != 452988928ull) {
        std::cout << "  OBSERVATION: expert_offload.h L42 comment says kTotal = 452,988,928 B;\n"
                  << "  the constants compute " << layout::kTotal
                  << " B (delta " << (452988928ull - layout::kTotal) << " B). Left as-is in T00.\n";
    }
}

}  // namespace

int main() {
    test_f01_stale_prefetch_tag();
    test_f02_cache_minimum_disagreement();
    std::cout << "t00_repro: all F01/F02 defect reproducers matched the audit trace\n";
    return 0;
}