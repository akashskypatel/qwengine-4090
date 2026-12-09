#include "model/runtime.h"

#include "core/device.h"
#include "core/model_dims.h"
#include "core/safetensors.h"
#include "qwengine/types.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr int32_t kDefaultDraftVocab = 32768;

}  // namespace

ModelRuntime::ModelRuntime(const RuntimeOptions& options) : options_(options) {
    if (options_.prefill_chunk < dims::kMaxStepTokens ||
        options_.prefill_chunk % dims::kMaxStepTokens != 0) {
        throw std::invalid_argument("prefill_chunk must be a positive multiple of " +
                                    std::to_string(dims::kMaxStepTokens));
    }
    if (options_.logit_rows < dims::kMaxStepTokens) options_.logit_rows = dims::kMaxStepTokens;

    const auto t0 = std::chrono::steady_clock::now();
    config_       = ModelConfig::from_model_dir(options_.model_dir);
    if (options_.max_context > config_.max_positions) {
        throw std::invalid_argument("max_context exceeds model max_position_embeddings (" +
                                    std::to_string(config_.max_positions) + ")");
    }

    CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin | cudaDeviceMapHost));
    int least_prio = 0, greatest_prio = 0;
    CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, greatest_prio));
    CUDA_CHECK(cudaStreamCreateWithPriority(&bg_stream_, cudaStreamNonBlocking, least_prio));
    const int aux_prio = std::min(least_prio, greatest_prio + 1);
    CUDA_CHECK(cudaStreamCreateWithPriority(&aux_stream_, cudaStreamNonBlocking, aux_prio));

    const bool has_dflash = !options_.dflash_dir.empty();
    if (has_dflash) options_.mtp = false;

    // Optional environment overrides for hybrid VRAM/RAM MoE offload.
    if (options_.gpu_moe_layers < 0) {
        if (const char* env = std::getenv("QWENGINE_GPU_MOE_LAYERS")) {
            if (std::strcmp(env, "auto") != 0 && *env != '\0') {
                options_.gpu_moe_layers = std::atoi(env);
            }
        }
    }
    if (options_.expert_cache_mb < 0) {
        if (const char* env = std::getenv("QWENGINE_EXPERT_CACHE_MB")) {
            if (std::strcmp(env, "auto") != 0 && *env != '\0') {
                options_.expert_cache_mb = std::atoi(env);
            }
        }
    }
    if (options_.moe_offload == MoeOffloadMode::Auto) {
        if (const char* env = std::getenv("QWENGINE_MOE_OFFLOAD")) {
            if (std::strcmp(env, "cache") == 0) options_.moe_offload = MoeOffloadMode::Cache;
            else if (std::strcmp(env, "cpu") == 0) options_.moe_offload = MoeOffloadMode::Cpu;
            else if (std::strcmp(env, "hybrid") == 0) options_.moe_offload = MoeOffloadMode::Hybrid;
        }
    }
    if (options_.cpu_threads <= 0) {
        if (const char* env = std::getenv("QWENGINE_CPU_THREADS")) {
            const int n = std::atoi(env);
            if (n > 0) options_.cpu_threads = n;
        }
    }

    // Pre-calculate exact VRAM requirements of state + workspace + draft head + expert offload pool
    // so ModelWeights::load can auto-fit the maximum number of GPU-resident MoE layers cleanly.
    StateOptions pre_sopt;
    pre_sopt.max_context = options_.max_context;
    pre_sopt.kv_format   = options_.kv;
    pre_sopt.has_mtp     = options_.mtp;
    pre_sopt.has_dflash  = has_dflash;
    pre_sopt.loop_passes = (!options_.loop_dir.empty() && options_.loop_depth > 1)
                               ? options_.loop_depth
                               : 1;
    const std::size_t pre_state_bytes = ModelState::device_bytes(pre_sopt);
    const int32_t pre_cap =
        ((options_.max_context + kernels::kQsaKvPageTokens - 1) / kernels::kQsaKvPageTokens) *
        kernels::kQsaKvPageTokens;
    WorkspaceOptions pre_wsopt;
    pre_wsopt.max_tokens = options_.prefill_chunk;
    pre_wsopt.logit_rows = options_.logit_rows;
    pre_wsopt.max_blocks = (pre_cap + 3) / 4;
    pre_wsopt.dense_bf16 = options_.dense_bf16;
    pre_wsopt.has_mtp    = options_.mtp || options_.reserve_ablation_ws;
    pre_wsopt.has_dflash = has_dflash;
    pre_wsopt.has_loop   = !options_.loop_dir.empty() && options_.loop_depth != 1;
    const std::size_t pre_ws_bytes = WorkspaceBuffer::device_bytes(pre_wsopt);

    const std::uint64_t draft_est  = (options_.mtp || (has_dflash && options_.dflash_use_draft_head))
                                         ? (68ull << 20)
                                         : 0ull;
    const std::uint64_t dflash_est = has_dflash ? (512ull << 20) : 0ull;
    // Account for cuBLASLt handle, StepRunner, segmented CUDA graphs, and driver headroom
    // (matches kAutoHeadroom=448 MiB + ~32 MiB cuBLASLt so we pack the maximum integer GPU MoE
    // layers while still guaranteeing >= 900 MiB double-buffered offload pool).
    const std::uint64_t safety_est = 480ull << 20;
    const std::uint64_t dense_est  = options_.dense_bf16 ? (6900ull << 20) : (2400ull << 20);
    const std::uint64_t full_exp   = (std::uint64_t(dims::kLayers) + (options_.mtp ? 1u : 0u)) *
                                     ExpertLayerLayout::kTotal;

    std::size_t free_vram_start = 0, total_vram_start = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram_start, &total_vram_start));
    const std::uint64_t full_gpu_needed =
        dense_est + full_exp + pre_state_bytes + pre_ws_bytes + draft_est + dflash_est + safety_est;
    const bool expect_offload =
        (options_.gpu_moe_layers >= 0 && options_.gpu_moe_layers < dims::kLayers) ||
        (options_.gpu_moe_layers < 0 && std::uint64_t(free_vram_start) < full_gpu_needed);

    const MoeOffloadMode resolved_offload = ExpertOffloadManager::resolve_mode(options_.moe_offload);
    std::uint64_t desired_pool_bytes = 0;
    if (expect_offload) {
        if (options_.expert_cache_mb >= 0) {
            desired_pool_bytes = std::uint64_t(options_.expert_cache_mb) << 20;
        } else if (resolved_offload == MoeOffloadMode::Cpu) {
            // Single-buffered 432 MiB prefill staging so Cpu mode keeps +1 extra GPU MoE layer.
            desired_pool_bytes = 440ull << 20;
        } else {
            // 900 MiB = ~532 hot expert cache slots AND 2x432 MiB double-buffered prefill DMA!
            desired_pool_bytes = 900ull << 20;
        }
    }

    try {
        SafetensorsModel sf(options_.model_dir);
        WeightsOptions wopt;
        wopt.dense_bf16         = options_.dense_bf16;
        wopt.load_mtp_experts   = options_.mtp;
        wopt.read_threads       = options_.read_threads;
        wopt.gpu_moe_layers     = options_.gpu_moe_layers;
        wopt.reserve_vram_bytes =
            pre_state_bytes + pre_ws_bytes + draft_est + dflash_est + desired_pool_bytes + safety_est;
        weights_                = ModelWeights::load(sf, stream_, wopt);
        vision_weights_         = VisionWeights::load(sf, options_.read_threads);

        if (has_dflash) {
            dflash_weights_ =
                DFlashWeights::load(options_.dflash_dir, stream_, options_.dense_bf16);
        }

        if (!options_.loop_dir.empty() && options_.loop_depth != 1) {
            LoopLoadOptions lopt;
            lopt.depth_override        = options_.loop_depth;
            lopt.cd_omega_override     = options_.loop_cd_omega;
            lopt.cd_ref_first_override = options_.loop_cd_ref_first;
            loop_weights_              = LoopWeights::load(options_.loop_dir, stream_, lopt);
        }

        if (options_.mtp || (has_dflash && options_.dflash_use_draft_head)) {
            const std::filesystem::path vocab_path = options_.model_dir / "draft-vocab.bin";
            std::error_code ec;
            const auto bytes = std::filesystem::file_size(vocab_path, ec);
            std::vector<int32_t> vocab;
            if (!ec && (bytes == 32768 * sizeof(int32_t) || bytes == 49152 * sizeof(int32_t))) {
                vocab.resize(bytes / sizeof(int32_t));
                std::ifstream in(vocab_path, std::ios::binary);
                if (!in.read(reinterpret_cast<char*>(vocab.data()), std::streamsize(bytes))) {
                    throw StartupError("cannot read " + vocab_path.string());
                }
            } else {
                // Qwen4 BPE IDs 0..N-33 are ordered by merge frequency rank; append the 32 core
                // control/special tokens (248044..248075: <|endoftext|>, <|im_end|>, </think>,
                // <tool_call>, etc.). 32,768 rows (64 MiB) or 49,152 rows (96 MiB) stay L2-resident
                // on RTX 5090 while target verification always uses the full 248,320-row lm_head.
                int32_t draft_vocab_size = kDefaultDraftVocab;
                if (has_dflash) {
                    if (const char* env = std::getenv("QWENGINE_DFLASH_DRAFT_VOCAB")) {
                        const int v = std::atoi(env);
                        if (v == 32768 || v == 49152) draft_vocab_size = v;
                    }
                }
                constexpr int32_t kSpecialBase  = 248044;
                constexpr int32_t kSpecialCount = 32;
                const int32_t bpe_count         = draft_vocab_size - kSpecialCount;
                vocab.resize(std::size_t(draft_vocab_size));
                for (int32_t i = 0; i < bpe_count; ++i) vocab[std::size_t(i)] = i;
                for (int32_t i = 0; i < kSpecialCount; ++i) {
                    vocab[std::size_t(bpe_count + i)] = kSpecialBase + i;
                }
            }
            weights_.build_draft_head(vocab, stream_);
            if (has_dflash) {
                dflash_in_draft_vocab_.assign(dims::kVocab, 0);
                for (int32_t id : vocab) {
                    if (id >= 0 && id < dims::kVocab) dflash_in_draft_vocab_[std::size_t(id)] = 1;
                }
                dflash_supp_stamp_.assign(dims::kVocab, 0);
                dflash_supp_epoch_ = 1;
                dflash_supp_stage_ = std::make_unique<PinnedHostBuffer>(
                    sizeof(int32_t) * (kernels::kDflashMaxSupplement + 4));
            }
            spdlog::info("Draft head: {} draft-vocabulary rows ({:.1f} MiB){}", vocab.size(),
                         double(vocab.size()) * dims::kHidden / double(1 << 20),
                         has_dflash ? " + 512-token per-sequence supplement" : "");
        }

        const int32_t eos =
            config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
        ple_store_ = std::make_unique<io::PleStore>(sf, eos);

        StateOptions sopt;
        sopt.max_context     = options_.max_context;
        sopt.kv_format       = options_.kv;
        sopt.has_mtp         = options_.mtp;
        sopt.has_dflash      = has_dflash;
        sopt.loop_passes     = loop_weights_.num_passes();
        sopt.loop_core_start = loop_weights_.core_start();
        sopt.loop_core_end   = loop_weights_.core_end();
        state_               = std::make_unique<ModelState>(sopt);

        WorkspaceOptions wsopt;
        wsopt.max_tokens = options_.prefill_chunk;
        wsopt.logit_rows = options_.logit_rows;
        wsopt.max_blocks = (state_->capacity() + 3) / 4;
        wsopt.dense_bf16 = options_.dense_bf16;
        wsopt.has_mtp    = options_.mtp || options_.reserve_ablation_ws;
        wsopt.has_dflash = has_dflash;
        wsopt.has_loop   = loop_weights_.loaded();
        wsopt.loop_rank  = std::max(loop_weights_.config().entry_rank,
                                    loop_weights_.config().mixer_rank);
        workspace_       = std::make_unique<WorkspaceBuffer>(wsopt);

        cublas_ = std::make_unique<kernels::CublasLtContext>();
        if (vision_weights_.loaded()) {
            vision_runner_ =
                std::make_unique<VisionRunner>(vision_weights_, *cublas_, stream_, aux_stream_);
        }

        if (weights_.has_offloaded_experts()) {
            std::size_t free_after_ws = 0, total_after_ws = 0;
            CUDA_CHECK(cudaMemGetInfo(&free_after_ws, &total_after_ws));
            const std::uint64_t kMinHeadroom  = 256ull << 20;
            const std::uint64_t kAutoHeadroom = 448ull << 20;
            std::uint64_t pool_bytes          = desired_pool_bytes;
            if (pool_bytes == 0 && options_.expert_cache_mb < 0) {
                pool_bytes = (resolved_offload == MoeOffloadMode::Cpu) ? (440ull << 20)
                                                                       : (900ull << 20);
            }
            if (options_.expert_cache_mb < 0 && resolved_offload != MoeOffloadMode::Cpu &&
                free_after_ws > kAutoHeadroom) {
                // Auto-expand the GPU hot-expert LRU cache into all remaining free VRAM (after
                // packing the maximum integer number of full 432 MiB GPU MoE layers).
                pool_bytes = std::max<std::uint64_t>(pool_bytes, free_after_ws - kAutoHeadroom);
            }
            if (free_after_ws > kMinHeadroom) {
                pool_bytes = std::min<std::uint64_t>(pool_bytes, free_after_ws - kMinHeadroom);
            } else {
                pool_bytes = 0;
            }
            ExpertOffloadOptions eopt;
            eopt.mode        = options_.moe_offload;
            eopt.pool_bytes  = pool_bytes;
            eopt.cpu_threads = options_.cpu_threads;
            expert_offload_  = std::make_unique<ExpertOffloadManager>(eopt);
        }

        // Keep the 19.07 GiB PLE table directly in VRAM on 48-96+ GB GPUs (zero page faults,
        // zero host gather, zero PCIe traffic). On 32 GB GPUs, stay on mmap + parallel gather +
        // background sequential page-cache pre-warming.
        int force_ple_vram = -1;
        if (const char* env = std::getenv("QWENGINE_PLE_VRAM")) {
            if (std::strcmp(env, "0") == 0) force_ple_vram = 0;
            else if (std::strcmp(env, "1") == 0) force_ple_vram = 1;
        }
        std::size_t free_vram = 0, total_vram = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        const std::uint64_t ple_total_bytes = ple_store_->table_bytes();
        const bool load_ple_vram =
            (force_ple_vram == 1) ||
            (force_ple_vram != 0 && free_vram >= ple_total_bytes + (2ULL << 30));

        if (load_ple_vram) {
            const auto t_ple = std::chrono::steady_clock::now();
            ple_vram_        = DeviceBuffer(static_cast<std::size_t>(ple_total_bytes));
            const std::size_t sbytes = static_cast<std::size_t>(ple_store_->shard_bytes());
            PinnedHostBuffer stage[2] = {PinnedHostBuffer(sbytes), PinnedHostBuffer(sbytes)};
            cudaEvent_t copy_done[2]  = {nullptr, nullptr};
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[0], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[1], cudaEventDisableTiming));
            try {
                auto* dst_base = static_cast<std::uint8_t*>(ple_vram_.p);
                for (int s = 0; s < io::kNgramShards; ++s) {
                    const int slot = s & 1;
                    if (s >= 2) CUDA_CHECK(cudaEventSynchronize(copy_done[slot]));
                    ple_store_->read_shard(s, stage[slot].data());
                    CUDA_CHECK(cudaMemcpyAsync(dst_base + std::size_t(s) * sbytes,
                                               stage[slot].data(), sbytes, cudaMemcpyHostToDevice,
                                               stream_));
                    CUDA_CHECK(cudaEventRecord(copy_done[slot], stream_));
                }
                CUDA_CHECK(cudaStreamSynchronize(stream_));
            } catch (...) {
                cudaEventDestroy(copy_done[0]);
                cudaEventDestroy(copy_done[1]);
                throw;
            }
            cudaEventDestroy(copy_done[0]);
            cudaEventDestroy(copy_done[1]);

            const io::PleParams& pp    = ple_store_->params();
            ple_device_table_.data     = static_cast<const std::uint8_t*>(ple_vram_.p);
            ple_device_table_.eos      = pp.eos;
            ple_device_table_.weight_scale = pp.weight_scale;
            std::copy_n(pp.multipliers, 3, ple_device_table_.multipliers);
            std::copy_n(pp.head_sizes, io::kNgramHeads, ple_device_table_.head_sizes);
            std::copy_n(pp.head_offsets, io::kNgramHeads, ple_device_table_.head_offsets);
            ple_store_->release_host_mappings();

            const double ple_secs =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ple).count();
            spdlog::info("loaded PLE table into VRAM ({:.2f} GiB in {:.2f} s)",
                         double(ple_total_bytes) / double(1ULL << 30), ple_secs);
        } else {
            const std::size_t ple_bytes =
                std::size_t(options_.prefill_chunk) * dims::kPleHeads * dims::kPleRowBytes;
            ple_buf_ = MappedHostBuffer(ple_bytes);
            ple_store_->start_background_prewarm();
        }
        // tokens(T+1) + positions(T) + mrope(3*T) + vis_indices(T) + rope_delta(1) + padding
        input_staging_ = std::make_unique<PinnedHostBuffer>(
            sizeof(int32_t) * (6 * std::size_t(options_.prefill_chunk) + 128));
    } catch (const std::exception& e) {
        const std::string what = e.what();
        if (what.find("out of memory") != std::string::npos ||
            what.find("cudaMalloc") != std::string::npos) {
            throw StartupError("not enough GPU memory for qwengine (" + what +
                               "); stop other GPU processes or lower --ctx / --prefill-chunk");
        }
        throw;
    }

    ForwardContext ctx;
    ctx.weights          = &weights_;
    ctx.state            = state_.get();
    ctx.ws               = &workspace_->get();
    ctx.ple_rows         = ple_in_vram() ? nullptr : ple_staging_device();
    ctx.ple_weight_scale = ple_store_->weight_scale();
    ctx.ple_device_table = ple_device_table_;
    ctx.dense_bf16       = options_.dense_bf16;
    ctx.fp8_path         = options_.fp8_path;
    ctx.cublas           = cublas_.get();
    ctx.bg_stream        = bg_stream_;
    ctx.aux_stream       = aux_stream_;
    ctx.dflash           = has_dflash ? &dflash_weights_ : nullptr;
    ctx.loop             = loop_weights_.loaded() ? &loop_weights_ : nullptr;
    ctx.offload          = expert_offload_.get();
    forward_             = std::make_unique<Forward>(ctx);

    reset_sequence();
    const double secs =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    spdlog::info("runtime ready in {:.1f} s: {}", secs, summary());
}

ModelRuntime::~ModelRuntime() {
    if (stream_) {
        cudaStreamSynchronize(stream_);
        forward_.reset();
        if (bg_stream_) {
            cudaStreamSynchronize(bg_stream_);
            cudaStreamDestroy(bg_stream_);
        }
        if (aux_stream_) {
            cudaStreamSynchronize(aux_stream_);
            cudaStreamDestroy(aux_stream_);
        }
        cudaStreamDestroy(stream_);
    }
}

void ModelRuntime::reset_sequence() {
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    state_->reset(stream_);
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_       = io::NgramHistory::start(eos);
    position_      = 0;
    rope_delta_    = 0;
    max_mrope_pos_ = -1;
    last_rows_     = 0;
    reset_dflash_supplement();
}

std::vector<uint16_t> ModelRuntime::encode_vision(const uint16_t* patches_bf16,
                                                  std::span<const VisionGridThw> grids) {
    if (!vision_runner_) {
        throw std::logic_error("encode_vision: model checkpoint has no visual encoder weights");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    Workspace& w = ws();
    return vision_runner_->encode(patches_bf16, grids, w.stage_scratch, w.stage_scratch_bytes,
                                  w.linear_ws, w.linear_ws_bytes);
}

void ModelRuntime::reset_dflash_supplement(std::span<const int32_t> seed_tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    if (++dflash_supp_epoch_ == 0) {
        std::fill(dflash_supp_stamp_.begin(), dflash_supp_stamp_.end(), 0u);
        dflash_supp_epoch_ = 1;
    }
    dflash_supp_count_     = 0;
    dflash_supp_write_pos_ = 0;
    dflash_supp_dirty_     = true;
    if (!seed_tokens.empty()) note_dflash_tokens(seed_tokens);
}

void ModelRuntime::note_dflash_tokens(std::span<const int32_t> tokens) {
    if (dflash_in_draft_vocab_.empty()) return;
    const uint32_t ep = dflash_supp_epoch_;
    for (const int32_t tok : tokens) {
        if (tok < 0 || tok >= dims::kVocab) continue;
        if (dflash_in_draft_vocab_[std::size_t(tok)]) continue;
        if (dflash_supp_stamp_[std::size_t(tok)] == ep) continue;
        if (dflash_supp_count_ < kernels::kDflashMaxSupplement) {
            dflash_supp_ids_[std::size_t(dflash_supp_count_++)] = tok;
        } else {
            const int32_t old_tok = dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)];
            dflash_supp_stamp_[std::size_t(old_tok)]               = 0u;
            dflash_supp_ids_[std::size_t(dflash_supp_write_pos_)]  = tok;
            dflash_supp_write_pos_ = (dflash_supp_write_pos_ + 1) % kernels::kDflashMaxSupplement;
        }
        dflash_supp_stamp_[std::size_t(tok)] = ep;
        dflash_supp_dirty_                   = true;
    }
}

void ModelRuntime::sync_dflash_supplement(cudaStream_t s) {
    if (!dflash_supp_dirty_ || dflash_in_draft_vocab_.empty() || !dflash_supp_stage_) return;
    auto* stage = static_cast<int32_t*>(dflash_supp_stage_->data());
    stage[0]    = dflash_supp_count_;
    if (dflash_supp_count_ > 0) {
        std::memcpy(stage + 4, dflash_supp_ids_.data(),
                    sizeof(int32_t) * std::size_t(dflash_supp_count_));
        CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_ids, stage + 4,
                                   sizeof(int32_t) * std::size_t(dflash_supp_count_),
                                   cudaMemcpyHostToDevice, s));
    }
    CUDA_CHECK(cudaMemcpyAsync(ws().dflash_supp_count, stage, sizeof(int32_t),
                               cudaMemcpyHostToDevice, s));
    dflash_supp_dirty_ = false;
}

uint32_t ModelRuntime::next_seq() {
    ++seq_;
    if (seq_ == 0) seq_ = 1;
    return seq_;
}

void ModelRuntime::commit(std::span<const int32_t> tokens) {
    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_ = history_.advanced(tokens.data(), int(tokens.size()), eos);
    position_ += int32_t(tokens.size());
    note_dflash_tokens(tokens);
}

void ModelRuntime::prefill(std::span<const int32_t> tokens, const PrefillHooks* hooks,
                           std::optional<int32_t> next_token, const PrefillMultimodal* mm) {
    if (tokens.empty()) return;
    if (position_ + int64_t(tokens.size()) > options_.max_context) {
        throw std::length_error("prompt exceeds the context capacity");
    }
    note_dflash_tokens(tokens);
    std::size_t done = 0;
    while (done < tokens.size()) {
        int32_t T =
            int32_t(std::min<std::size_t>(std::size_t(options_.prefill_chunk), tokens.size() - done));
        // Snapshot hooks align to exact 4096-token (or larger prefill_chunk multiple) boundaries.
        if (hooks && hooks->after_chunk) {
            const int32_t snap_step =
                options_.prefill_chunk > 4096 ? ((options_.prefill_chunk + 4095) / 4096) * 4096
                                              : 4096;
            T = std::min(T, snap_step - position_ % snap_step);
        }
        const bool last     = done + std::size_t(T) == tokens.size();
        const bool has_next = !last || next_token.has_value();
        const int32_t next  = last ? next_token.value_or(0) : tokens[done + std::size_t(T)];
        prefill_chunk(tokens.data() + done, T, has_next, next, hooks, mm);
        done += std::size_t(T);
    }
}

void ModelRuntime::prefill_chunk(const int32_t* tokens, int32_t T, bool has_next, int32_t next,
                                 const PrefillHooks* hooks, const PrefillMultimodal* mm) {
    Workspace& w     = ws();
    const int32_t p0 = position_;

    auto* stage = static_cast<int32_t*>(input_staging_->data());
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    std::memcpy(stage, tokens, sizeof(int32_t) * std::size_t(T));
    stage[T]     = has_next ? next : 0;
    int32_t* pos = stage + T + 1;
    for (int32_t t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpyAsync(w.tokens, stage, sizeof(int32_t) * std::size_t(T + 1),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(w.positions, pos, sizeof(int32_t) * std::size_t(T),
                               cudaMemcpyHostToDevice, stream_));

    int32_t* cursor = pos + T;
    const bool has_mrope =
        mm != nullptr && static_cast<std::size_t>(p0 + T) <= mm->mrope_t.size() &&
        mm->mrope_t.size() == mm->mrope_h.size() && mm->mrope_t.size() == mm->mrope_w.size();
    int32_t chunk_max_mrope = max_mrope_pos_;
    if (has_mrope) {
        int32_t* m_stage = cursor;
        cursor += 3 * T;
        std::memcpy(m_stage, mm->mrope_t.data() + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(m_stage + T, mm->mrope_h.data() + p0, sizeof(int32_t) * std::size_t(T));
        std::memcpy(m_stage + 2 * T, mm->mrope_w.data() + p0, sizeof(int32_t) * std::size_t(T));
        for (int32_t i = 0; i < 3 * T; ++i) {
            if (m_stage[i] > chunk_max_mrope) chunk_max_mrope = m_stage[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(w.mrope_positions, m_stage,
                                   sizeof(int32_t) * std::size_t(3 * T), cudaMemcpyHostToDevice,
                                   stream_));
    } else if (rope_delta_ != 0) {
        int32_t* d_stage = cursor;
        cursor += 4;
        d_stage[0] = rope_delta_;
        CUDA_CHECK(cudaMemcpyAsync(w.rope_delta, d_stage, sizeof(int32_t), cudaMemcpyHostToDevice,
                                   stream_));
    }

    // Gather FP8 PLE rows from host RAM/mmap into host-mapped pinned staging before layer 1
    // (skipped completely when the PLE table is VRAM-resident).
    if (ple_in_vram()) {
        ple_store_->note_lookups(static_cast<std::uint64_t>(T) * io::kNgramHeads);
    } else {
        ple_store_->gather_tokens(tokens, T, history_, ple_staging_host());
    }

    StepIo io;
    io.T             = T;
    io.tokens        = w.tokens;
    io.positions     = w.positions;
    io.pass          = Pass::Prefill;
    io.last_position = p0 + T - 1;
    io.ple_prev1     = history_.prev1;
    io.ple_prev2     = history_.prev2;
    if (has_mrope) {
        io.mrope_positions = w.mrope_positions;
    } else if (rope_delta_ != 0) {
        io.rope_delta_dev = w.rope_delta;
    }

    // Stage any visual embeddings falling inside [p0, p0 + T) into w.stage_scratch (completely
    // free before layer 0 runs, so 0 extra VRAM!).
    if (mm != nullptr && !mm->vision_token_positions.empty()) {
        const auto beg = mm->vision_token_positions.begin();
        const auto end = mm->vision_token_positions.end();
        const auto lo  = std::lower_bound(beg, end, p0);
        const auto hi  = std::lower_bound(lo, end, p0 + T);
        const auto cnt = static_cast<int32_t>(hi - lo);
        if (cnt > 0) {
            const std::size_t vis_offset = static_cast<std::size_t>(lo - beg);
            const std::size_t emb_bytes =
                static_cast<std::size_t>(cnt) * dims::kHidden * sizeof(__nv_bfloat16);
            const std::size_t emb_aligned = (emb_bytes + 255u) & ~std::size_t{255u};
            const std::size_t idx_bytes   = static_cast<std::size_t>(cnt) * sizeof(int32_t);
            if (emb_aligned + idx_bytes > w.stage_scratch_bytes) {
                throw std::runtime_error("prefill_chunk: visual embeddings exceed stage scratch");
            }
            int32_t* rel_idx = cursor;
            for (int32_t i = 0; i < cnt; ++i) rel_idx[i] = lo[i] - p0;
            auto* d_vis_emb = static_cast<__nv_bfloat16*>(w.stage_scratch);
            auto* d_vis_idx = reinterpret_cast<int32_t*>(
                static_cast<std::uint8_t*>(w.stage_scratch) + emb_aligned);
            CUDA_CHECK(cudaMemcpyAsync(d_vis_emb,
                                       mm->vision_embeds_bf16.data() + vis_offset * dims::kHidden,
                                       emb_bytes, cudaMemcpyHostToDevice, stream_));
            CUDA_CHECK(cudaMemcpyAsync(d_vis_idx, rel_idx, idx_bytes, cudaMemcpyHostToDevice,
                                       stream_));
            io.vision_embeds  = d_vis_emb;
            io.vision_indices = d_vis_idx;
            io.vision_count   = cnt;
        }
    }

    forward_->embed(io, stream_);
    if (hooks && hooks->after_layer) {
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        hooks->after_layer(-1, p0, T);
    }
    std::function<void(int32_t)> after_layer;
    if (hooks && hooks->after_layer) {
        after_layer = [&](int32_t l) {
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            hooks->after_layer(l, p0, T);
        };
    }
    const bool early_stop = hooks && hooks->stop_after_layer >= 0;
    if (early_stop) {
        const int32_t stop_l = std::min<int32_t>(hooks->stop_after_layer, dims::kLayers - 1);
        for (int32_t l = 0; l <= stop_l; ++l) {
            forward_->layer(l, io, stream_, /*loop_pass=*/0, /*capture_dflash=*/false);
            if (after_layer) after_layer(l);
        }
    } else {
        forward_->all_layers(io, stream_, after_layer);
        if (hooks && hooks->on_logits) {
            forward_->final_mixer(weights_.mixer(), w.X, T, w.mix, stream_);
            for (int32_t r0 = 0; r0 < T; r0 += options_.logit_rows) {
                const int32_t rows = std::min(options_.logit_rows, T - r0);
                forward_->lm_head(w.mix + std::size_t(r0) * dims::kHidden, rows, w.logits, stream_);
                CUDA_CHECK(cudaStreamSynchronize(stream_));
                hooks->on_logits(p0 + r0, rows, w.logits);
            }
        }
        if (options_.mtp) {
            const int32_t cols = has_next ? T : T - 1;
            if (cols > 0) {
                StepIo mio        = io;
                mio.T             = cols;
                mio.tokens        = w.tokens + 1;
                mio.last_position = p0 + cols - 1;
                forward_->mtp_layer_prefill(w.X, mio, stream_);
            }
        }
        if (dflash_weights_.loaded()) {
            forward_->dflash_context_materialize(T, nullptr, nullptr, p0, stream_);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const int32_t eos =
        config_.eos_token_ids.empty() ? dims::kEosToken : config_.eos_token_ids.front();
    history_   = history_.advanced(tokens, T, eos);
    position_ += T;
    if (has_mrope) {
        max_mrope_pos_ = chunk_max_mrope;
        rope_delta_    = (max_mrope_pos_ + 1) - position_;
    } else {
        max_mrope_pos_ = position_ + rope_delta_ - 1;
    }
    last_rows_ = T;
    if (hooks && hooks->after_chunk) hooks->after_chunk(position_);
}

std::size_t ModelRuntime::snapshot_bytes() const {
    std::size_t total = 0;
    for (const auto& r : state_->snapshot_regions()) total += (r.bytes + 255) / 256 * 256;
    return total;
}

void ModelRuntime::snapshot_to(void* host) const {
    auto* dst = static_cast<unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(dst, r.data, r.bytes, cudaMemcpyDeviceToHost, stream_));
        dst += (r.bytes + 255) / 256 * 256;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream_));
}

void ModelRuntime::restore_from(const void* host, int32_t position,
                                const io::NgramHistory& history, int32_t rope_delta) {
    if (position < 0 || position > options_.max_context) {
        throw std::out_of_range("snapshot position");
    }
    const auto* src = static_cast<const unsigned char*>(host);
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    for (const auto& r : state_->snapshot_regions()) {
        CUDA_CHECK(cudaMemcpyAsync(r.data, src, r.bytes, cudaMemcpyHostToDevice, stream_));
        src += (r.bytes + 255) / 256 * 256;
    }
    const kernels::GdnStepControl control{0, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(state_->gdn_control(), &control, sizeof(control),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));
    position_      = position;
    history_       = history;
    rope_delta_    = rope_delta;
    max_mrope_pos_ = position + rope_delta - 1;
    last_rows_     = 0;
}

std::string ModelRuntime::summary() const {
    constexpr double kGiB = double(1ull << 30);
    std::ostringstream o;
    o << std::fixed << std::setprecision(2)
      << "dense " << double(weights_.dense_vram_bytes()) / kGiB << " GiB, "
      << "NVFP4 experts " << double(weights_.experts_vram_bytes()) / kGiB << " GiB VRAM ("
      << weights_.gpu_moe_layers() << "/" << dims::kLayers << ")";
    if (weights_.has_offloaded_experts()) {
        o << " + " << double(weights_.experts_host_bytes()) / kGiB << " GiB RAM ("
          << weights_.host_moe_layers() << "/" << dims::kLayers << ")";
        if (expert_offload_) {
            o << " [offload=" << moe_offload_mode_name(expert_offload_->mode())
              << ", pool=" << (expert_offload_->vram_bytes() >> 20) << " MiB/"
              << expert_offload_->cache_slots() << " slots";
            if (expert_offload_->cpu_threads() > 0) {
                o << ", cpu=" << expert_offload_->cpu_threads() << "T";
            }
            o << "]";
        }
    }
    o << ", "
      << "state " << double(state_->bytes()) / kGiB << " GiB, "
      << "workspace " << double(workspace_->bytes()) / kGiB << " GiB, "
      << "PLE " << (ple_in_vram() ? "vram " : "mmap ")
      << double(ple_store_->table_bytes()) / kGiB << " GiB, "
      << "ctx " << options_.max_context << ", chunk " << options_.prefill_chunk << ", kv "
      << (options_.kv == kernels::QsaKvFormat::K8V4   ? "k8v4"
          : options_.kv == kernels::QsaKvFormat::K8V8 ? "k8v8"
                                                      : "bf16")
      << ", dense " << (options_.dense_bf16 ? "bf16" : "fp8")
      << ", mtp " << (options_.mtp ? "on" : "off");
    if (dflash_weights_.loaded()) {
        o << ", dflash2 " << double(dflash_weights_.vram_bytes()) / kGiB << " GiB";
    }
    if (loop_weights_.loaded()) {
        o << ", loop T=" << loop_weights_.num_passes() << " ("
          << double(loop_weights_.vram_bytes()) / double(1 << 20) << " MiB)";
    }
    if (vision_weights_.loaded()) {
        o << ", vision " << double(vision_weights_.host_bytes()) / double(1 << 20)
          << " MiB host (0 VRAM)";
    }
    return o.str();
}

}  // namespace qwengine::model
