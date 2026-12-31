#pragma once
// Zwaan Native Qwen2 Dense Graph Execution Context (G3.4 / G3.5 / G3.7 / G3.8 / G3.10 / G3-P).
//
// Zero llama.cpp dependencies.
// Owns per-context execution state:
//   - GGML backend streams (optional GPU + CPU) and ggml_backend_sched_t with pre-reserved workspace
//   - Context-scoped ZwaanBufferPool + NativeKvCache
//   - Reusable compute metadata arena + pinned host staging/output buffers (zero per-decode heap alloc)
//   - Single-split pure-GPU decode fast path (host-side 1-row embedding lookup into pinned staging)
//   - Optional node observation hook for layer-level differential verification (zero overhead when null)
//   - Atomic cancellation + abort callback teardown barrier + context invalidation contract

#include "zwaan_adaptive_exec.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_backend.h"
#include "zwaan_backend_loader.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_cpu_threadpool.h"
#include "zwaan_expert_cache.h"
#include "zwaan_glm_elastic.h"
#include "zwaan_kv_cache.h"
#include "zwaan_moe_split_exec.h"
#include "zwaan_moe_split_hybrid.h"
#include "zwaan_moe_streamer.h"
#include "zwaan_paged_kv.h"
#include "zwaan_platform.h"
#include "zwaan_ple_storage.h"
#include "zwaan_qsa_ops.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_routing_trace.h"
#include "zwaan_sampling.h"
#include "zwaan_state_compat.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

namespace zwaan::native {


struct Z10fW4RunnerState;
// [Z10F-W4-DENSE-BEGIN]
// Helper declared in zwaan_w4_dense.h; keeps Qwen2Runner header lean.
// [Z10F-W4-DENSE-END]
enum class AttentionDispatch : uint8_t {
    Auto       = 0,
    FlashAttn  = 1,
    Standard   = 2,
};

struct Qwen2ContextConfig {
    int32_t           n_ctx             = 2048;
    int32_t           n_ubatch          = 512;
    int32_t           n_seq_max         = 1;
    int32_t           n_threads         = 4;
    int32_t           n_threads_batch   = 4;
    ggml_type         kv_type_k         = GGML_TYPE_F16;
    ggml_type         kv_type_v         = GGML_TYPE_F16;
    bool              kv_offload        = true;
    AttentionDispatch attn_dispatch     = AttentionDispatch::Auto;
    uint64_t          pool_budget_bytes = 0; // 0 = unlimited (governed by live VRAM admission)
    // Opt-in Z2 heterogeneous paged KV cache (contiguous NativeKvCache remains default oracle).
    bool              paged_kv           = false;
    bool              g3_abi_boundary    = false;
    uint32_t          paged_block_size   = 16;
    uint32_t          paged_gpu_blocks   = 0; // 0 = auto from n_ctx when GPU active
    uint32_t          paged_host_blocks  = 0; // 0 = auto from n_ctx (host tier)
    bool              paged_prefix_cache = true;
    bool              paged_pinned_host  = true;
    bool              paged_checksums    = false;
    uint32_t          paged_max_cached_blocks = 0;
    std::string       model_sha256;
    std::string       model_revision;
    std::string       adapter_id;
    // Z4.2 hybrid recurrent/conv state transaction & checkpoint options.
    bool              enable_recurrent_tx_backups    = true;
    uint64_t          recurrent_max_checkpoint_bytes = 256ULL << 20;
    uint32_t          recurrent_max_checkpoints      = 16;
    // Z4.3 native layer-major MoE streaming options.
    MoEPlacementPolicy moe_policy                    = MoEPlacementPolicy::Default;
    uint64_t          moe_vram_stage_budget_bytes    = 0;
    uint64_t          moe_host_pin_budget_bytes      = 0;
    uint32_t          moe_ring_slots                 = 2;
    bool              moe_async_prefetch             = true;
    bool              moe_enforce_swap_guard         = true;
    uint64_t          vram_reserve_bytes             = 256ULL << 20;
    // Z6.1 Phase A opt-in instrumentation (zero overhead / zero graph change when false).
    bool              enable_routing_trace           = false;
    uint32_t          routing_ring_capacity          = kRoutingRingDefaultCap;
    bool              enable_phase_timers            = false;
    // Z6.1 Phase B.1 adaptive op_offload mode (Auto uses live cost model when CPU MoE experts exist).
    OpOffloadMode     op_offload_mode                = OpOffloadMode::Auto;
    // Z6.2 expert residency cache (off by default; validated in docs/development/z6.2-expert-residency.md).
    ExpertCacheConfig expert_cache{};
    // ZAEF R4-1 opt-in GLM Tier-B/C elastic KV <-> ExpertCache coordinator (default OFF).
    bool              enable_glm_elastic             = false;
    GlmElasticConfig  glm_elastic{};
    // Z6.4 kernel/HW efficiency controls.
    bool              enable_mixed_kv_dtype          = true;  // promote hd>256 quantized KV to F16 on GPU FA
    bool              pin_decode_p_cores             = false; // opt-in physical P-core decode thread pinning
// [Z10F-W4-NATIVE-EXT-BEGIN]
    bool              enable_hidden_capture          = false; // opt-in zero-overhead hidden-state capture for spec sidecar
// [Z10F-W4-NATIVE-EXT-END]
};

enum class ExecStatus : int32_t {
    Ok              = 0,
    InvalidArgument = 1,
    Unsupported     = 2,
    OutOfMemory     = 3,
    ContextOverflow = 4,
    Cancelled       = 5,
    ContextInvalid  = 6,
    InternalError   = 7,
};

struct ExecResult {
    ExecStatus  status = ExecStatus::Ok;
    std::string error;

    bool ok() const { return status == ExecStatus::Ok; }
    explicit operator bool() const { return ok(); }
};

struct RunnerStats {
    uint64_t eval_prefill_calls    = 0;
    uint64_t eval_decode_calls     = 0;
    uint64_t tokens_prefilled      = 0;
    uint64_t tokens_decoded        = 0;
    uint64_t graph_builds          = 0;
    uint64_t graph_allocs          = 0;
    uint64_t graph_reuses          = 0;
    uint64_t graph_bucket_wraparounds = 0;
    uint32_t graph_bucket_count    = 0;
    uint64_t sync_calls            = 0;
    uint64_t last_graph_build_us   = 0;
    uint64_t last_graph_alloc_us   = 0;
    uint64_t last_compute_us       = 0;
    uint64_t last_logits_d2h_us    = 0;
    uint64_t last_cancel_us        = 0;
    uint64_t compute_workspace_gpu = 0;
    uint64_t prefill_workspace_gpu = 0;
    uint64_t decode_workspace_gpu  = 0;
    uint64_t compute_workspace_cpu = 0;
    uint64_t kv_cache_bytes        = 0;
    uint64_t recurrent_bytes_total = 0;
    uint64_t recurrent_bytes_seq   = 0;
    int32_t  last_sched_splits     = 0;
    int32_t  prefill_sched_splits  = 0;
    int32_t  decode_sched_splits   = 0;
    bool     last_eval_used_split_exec = false;
    uint32_t last_n_outputs        = 0;
    bool     using_flash_attn      = false;
    bool     using_pinned_host     = false;
    bool     using_gpu_argmax      = false;
    bool     context_invalid       = false;
    // Z6.1 Phase A.1 routing ring stats (zero when disabled).
    uint64_t routing_ring_pushed    = 0;
    uint64_t routing_ring_dropped   = 0;
    uint64_t routing_ring_bytes     = 0;
    // Z6.1 Phase A.3 cumulative opt-in per-phase execution timers (microseconds).
    uint64_t phase_host_prep_us       = 0;
    uint64_t phase_graph_build_us     = 0;
    uint64_t phase_graph_alloc_us     = 0;
    uint64_t phase_compute_sync_us    = 0;
    uint64_t phase_logits_d2h_us      = 0;
    uint64_t phase_routing_capture_us = 0;
    uint64_t phase_eval_count         = 0;
    // Z6.1 Phase B.1 adaptive op_offload observability.
    bool     last_op_offload_enabled  = true;
    bool     last_prefill_op_offload_enabled = true;
    uint32_t op_offload_switches      = 0;
    const char * last_op_offload_reason = "init";
    const char * last_prefill_op_offload_reason = "init";
    double   hw_pcie_h2d_gbs          = 0.0;
    double   hw_pcie_pageable_h2d_gbs = 0.0;
    double   hw_op_offload_h2d_gbs    = 0.0;
    const char * hw_op_offload_h2d_source = "unset";
    uint64_t cpu_exp_pinned_bytes     = 0;
    uint64_t cpu_exp_pageable_bytes   = 0;
    double   hw_ddr_bw_gbs            = 0.0;
    double   hw_cpu_moe_gflops        = 0.0;
    double   hw_gpu_moe_gflops        = 0.0;
    double   hw_pcie_h2d_rel_iqr      = 0.0;
    double   hw_cpu_moe_rel_iqr       = 0.0;
    double   hw_gpu_moe_rel_iqr       = 0.0;
    double   hw_probe_ms              = 0.0;
    uint32_t hw_probe_samples_cpu     = 0;
    // Z6.1 Phase B.2 hardware-aware thread selection observability.
    int32_t  resolved_n_threads       = 0;
    int32_t  resolved_n_threads_batch = 0;
    int32_t  hw_cpu_phys_cores        = 0;
    int32_t  hw_cpu_logical_cores     = 0;
    int32_t  hw_cpu_p_cores           = 0;
    int32_t  hw_ddr_opt_threads       = 0;
    double   hw_cpu_temp_c            = -1.0;
    const char * thread_policy_reason = "explicit";
    // Z6.4 mixed per-layer KV dtype & P-core affinity telemetry.
    std::vector<ggml_type> kv_layer_types_k;
    std::vector<ggml_type> kv_layer_types_v;
    uint32_t kv_layers_promoted_f16   = 0;
    bool     decode_affinity_pinned   = false;
    // Z6.5 storage-backed PLE row cache & hybrid split executor telemetry.
    bool         ple_storage_backed   = false;
    uint64_t     ple_hits             = 0;
    uint64_t     ple_misses           = 0;
    uint64_t     ple_unique_misses    = 0;
    uint64_t     ple_disk_read_bytes  = 0;
    uint64_t     ple_cache_bytes      = 0;
    uint64_t     ple_evictions        = 0;
    uint64_t     ple_io_errors        = 0;
    uint64_t     ple_io_wait_us       = 0;
    double       ple_read_amp         = 0.0;
    const char * ple_policy_reason    = "disabled";
    const char * ple_io_backend       = "none";
    bool         hybrid_split_active  = false;
};

// Lightweight RAII pinned host buffer backed by ggml_backend_dev_host_buffer_type (CUDA_Host etc.)
// with transparent fallback to pageable std::vector<uint8_t> on CPU-only backends.
class PinnedHostBuf {
public:
    PinnedHostBuf() = default;
    ~PinnedHostBuf() { release(); }

    PinnedHostBuf(const PinnedHostBuf &) = delete;
    PinnedHostBuf & operator=(const PinnedHostBuf &) = delete;

    void set_host_buft(ggml_backend_buffer_type_t buft) { host_buft_ = buft; }

    bool ensure_bytes(size_t nbytes) {
        if (nbytes <= cap_) { return true; }
        release();
        if (nbytes == 0) { return true; }
        if (nbytes > std::numeric_limits<size_t>::max() - 4095u) { return false; }
        // Round up to 4 KiB pages for clean pinned allocation.
        const size_t alloc_sz = ((nbytes + 4095u) / 4096u) * 4096u;
        if (host_buft_) {
            buf_ = ggml_backend_buft_alloc_buffer(host_buft_, alloc_sz);
            if (buf_) {
                ptr_ = static_cast<uint8_t *>(ggml_backend_buffer_get_base(buf_));
                cap_ = alloc_sz;
                pinned_ = true;
                return true;
            }
        }
        fallback_.resize(alloc_sz);
        ptr_ = fallback_.data();
        cap_ = alloc_sz;
        pinned_ = false;
        return true;
    }

    void release() {
        if (buf_) {
            ggml_backend_buffer_free(buf_);
            buf_ = nullptr;
        }
        fallback_.clear();
        fallback_.shrink_to_fit();
        ptr_ = nullptr;
        cap_ = 0;
        pinned_ = false;
    }

    uint8_t * data() { return ptr_; }
    const uint8_t * data() const { return ptr_; }
    template <typename T> T * as() { return reinterpret_cast<T *>(ptr_); }
    template <typename T> const T * as() const { return reinterpret_cast<const T *>(ptr_); }
    size_t capacity() const { return cap_; }
    bool is_pinned() const { return pinned_; }

private:
    ggml_backend_buffer_type_t host_buft_ = nullptr;
    ggml_backend_buffer_t      buf_       = nullptr;
    std::vector<uint8_t>       fallback_;
    uint8_t *                  ptr_       = nullptr;
    size_t                     cap_       = 0;
    bool                       pinned_    = false;
};

using NodeObserverFn = std::function<void(const std::string & name, const ggml_tensor * t)>;
using NodeFilterFn   = std::function<bool(const std::string & name)>;
using NativeAbortCallbackFn = bool (*)(void * user_data);

// Thread-ownership contract:
//   - At most ONE thread may execute eval_*/reset at a time. Sequential thread migration
//     (Thread A completes -> Thread B resumes) is supported; concurrent overlapping eval/reset
//     calls fail closed and increment owner_violations().
//   - Cross-thread cancel(), reset_cancel(), set_abort_callback(), is_invalid(), stats() remain allowed.
class Qwen2Runner {
public:
    Qwen2Runner() = default;
    ~Qwen2Runner();

    Qwen2Runner(const Qwen2Runner &) = delete;
    Qwen2Runner & operator=(const Qwen2Runner &) = delete;

    static ExecResult create(
        const NativeWeightModel &      model,
        const Qwen2ContextConfig &     cfg,
        std::unique_ptr<Qwen2Runner> & out_runner);

    ExecResult eval_tokens(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits);

    ExecResult eval_seq_tokens(
        int32_t         seq_id,
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits);

    ExecResult eval_tokens_masked(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        const uint8_t * logits_mask);

    ExecResult eval_batch(
        const int32_t * tokens,
        const int32_t * positions,
        const int32_t * seq_ids,
        const uint8_t * logits_mask,
        size_t          n_tokens);

// [Z10F-W4-MM-BEGIN]
    struct MixedEmbeddingsInput {
        int32_t         seq_id             = 0;
        const int32_t * tokens             = nullptr; // length n_tokens (for KV/prefix tracking)
        const float *   embeddings         = nullptr; // [n_tokens * n_embd] F32
        const int32_t * kv_positions       = nullptr; // [n_tokens] monotonic 1D KV positions
        const int32_t * mrope_pos_4        = nullptr; // optional [n_tokens * 4] [t,h,w,0] planes
        const float *   deepstack          = nullptr; // optional [n_tokens * n_ds_layers * n_embd]
        int32_t         n_deepstack_layers = 0;
        const float *   cross_k            = nullptr; // optional mllama [n_cross_tokens * cross_kv_dim]
        const float *   cross_v            = nullptr; // optional mllama [n_cross_tokens * cross_kv_dim]
        int32_t         n_cross_tokens     = 0;
        int32_t         n_cross_head_kv    = 0;
        int32_t         cross_head_dim     = 0;
        int32_t         n_tokens           = 0;
        bool            use_mrope          = false;
        bool            compute_last_logits = true;
        int32_t         vq_mask_begin      = 0;       // chameleon text-only VQ logit clamp [begin, end)
        int32_t         vq_mask_end        = 0;
    };

    ExecResult eval_mixed_embeddings(const MixedEmbeddingsInput & input);
// [Z10F-W4-MM-END]

    const float * logits_data(int32_t output_index = -1) const;
    int32_t       n_outputs() const { return n_outputs_; }
    int32_t       vocab_size() const { return static_cast<int32_t>(model_->arch().n_vocab); }
    uint64_t      logits_generation() const { return logits_generation_; }

    ExecResult sample_greedy(int32_t output_index, int32_t & out_token) const;
    ExecResult sample_next(
        int32_t                output_index,
        const SamplingConfig & cfg,
        const int32_t *        recent_tokens,
        size_t                 n_recent_tokens,
        int32_t &              out_token) const;

    bool       is_invalid() const { return invalidated_.load(std::memory_order_acquire); }
    ExecResult reset();
    ExecResult kv_rollback(int32_t pos_min, int32_t pos_max);
    ExecResult kv_rollback_seq(int32_t seq_id, int32_t pos_min, int32_t pos_max);
    RecurrentStatus save_recurrent_snapshot(
        int32_t                  seq_id,
        RecurrentStateSnapshot & out_snap,
        std::string *            err_out = nullptr) const;
    ExecResult rollback_seq_with_recurrent_snapshot(
        int32_t                        seq_id,
        int32_t                        pos_min,
        const RecurrentStateSnapshot & snap);
    RecurrentStatus begin_recurrent_tx(
        int32_t             seq_id,
        RecurrentTxHandle & tx,
        std::string *       err_out = nullptr);
    void       commit_recurrent_tx(RecurrentTxHandle & tx);
    ExecResult rollback_recurrent_tx(RecurrentTxHandle & tx, int32_t pos_min);
    bool       has_shared_qsa_partial_tail(int32_t seq_id) const;
    int32_t    kv_pos_max(int32_t seq_id = 0) const;
    int32_t    kv_n_used() const;
    bool       is_seq_active(int32_t seq_id) const;
    int32_t    seq_n_used(int32_t seq_id) const;

    ExecResult seq_create(int32_t requested_seq_id, int32_t & out_seq_id);
    ExecResult seq_destroy(int32_t seq_id);
    ExecResult seq_reset(int32_t seq_id);
    ExecResult seq_set_seed(int32_t seq_id, uint32_t seed);
    ExecResult seq_fork_prefix(int32_t src_seq_id, int32_t dst_seq_id, int32_t prefix_len, int32_t & out_reused_tokens);
    ExecResult seq_set_isolation_domain(int32_t seq_id, const std::string & domain);
    ExecResult seq_seal_prefix(int32_t seq_id, int32_t prefix_len);
    ExecResult seq_attach_prefix(int32_t seq_id, const std::vector<int32_t> & tokens, int32_t & out_reused_tokens);
    ExecResult kv_migrate_seq(int32_t seq_id, KvTier dst_tier, bool async_transfer = false);

    void cancel();
    void reset_cancel();
    void set_abort_callback(NativeAbortCallbackFn cb, void * user_data);
    void set_node_observer(NodeObserverFn observer, NodeFilterFn filter = {});
    bool set_routing_trace_enabled(bool enabled);
    bool routing_trace_enabled() const { return routing_trace_enabled_; }
// [Z10F-W4-NATIVE-EXT-BEGIN]
    enum class HiddenTapId : int32_t {
        ResultNorm        = -1,
        HyperConnResidual = -2,
        PreNormFinal      = -3,
        InputEmbd         = -4,
    };
    bool set_hidden_capture_layers(const std::vector<int32_t> & layer_ids);
    bool hidden_capture_enabled() const { return hidden_capture_enabled_; }
    bool supports_hidden_capture() const { return !is_z10f_w4_; }
    bool has_valid_scheduler() const { return sched_ != nullptr; }
    void set_sched_create_fail_next_for_test(bool fail) { sched_create_fail_next_for_test_ = fail; }
    bool recreate_sched_for_test(bool op_offload) { return recreate_sched(op_offload); }
    // Canonical contract: taps return all prompt rows (nt == n_tokens) even when lm_head slices
    // to n_outputs == 1 (matching llama.cpp t_layer_inp / result_norm and spec drafters);
    // callers wanting the last token row index h + (nt - 1) * ne. Single-token decode yields nt == 1.
    const float * captured_hidden(int32_t layer_idx, int32_t & out_n_embd, int32_t & out_n_tokens) const;
    size_t hidden_capture_buffer_bytes() const;
// [Z10F-W4-NATIVE-EXT-END]
    size_t drain_routing_ring(std::vector<RoutingRingEntry> & out);
    size_t snapshot_routing_ring(std::vector<RoutingRingEntry> & out) const;
    void clear_routing_ring();
    bool write_routing_trace_argetrc_v1(
        const std::string & path,
        const std::string & model_fingerprint,
        uint32_t            flags = 0) const;
    void reset_phase_timers();

    bool                       uses_paged_kv() const { return cfg_.paged_kv; }
    bool                       has_recurrent_state() const { return is_hybrid_; }
    bool                       qsa_active() const { return qsa_active_; }
    bool                       qsa_uses_f16_mask() const { return qsa_active_ && use_flash_attn_ && qsa_use_li_op_; }
    NativeMoEStreamer *        moe_streamer() { return moe_streamer_.get(); }
    const NativeMoEStreamer *  moe_streamer() const { return moe_streamer_.get(); }
    ExpertCache *              expert_cache() { return expert_cache_.get(); }
    const ExpertCache *        expert_cache() const { return expert_cache_.get(); }
    bool                       glm_elastic_active() const;
    GlmElasticCoordinator *    glm_coordinator() { return glm_coord_.get(); }
    GlmElasticStats            glm_elastic_stats() const;
    std::string                glm_admission_reason() const { return glm_admission_reason_; }
    uint64_t                   current_glm_bucket_epoch() const;
    uintptr_t                  current_kv_slab_base() const;
    uint64_t                   current_kv_layout_fingerprint() const;
    GlmStatus                  begin_glm_spec_tx(uint64_t tx_epoch, uint32_t shadow_chunks, std::vector<GlmChunkHandle> * out);
    GlmStatus                  commit_glm_spec_tx(uint64_t tx_epoch);
    GlmStatus                  rollback_glm_spec_tx(uint64_t tx_epoch);
    MoESplitDecodeExecutor *   split_executor() { return split_exec_.get(); }
    const MoESplitDecodeExecutor * split_executor() const { return split_exec_.get(); }
    MoESplitHybridExecutor *   hybrid_split_executor() { return hybrid_split_exec_.get(); }
    const MoESplitHybridExecutor * hybrid_split_executor() const { return hybrid_split_exec_.get(); }
    bool                       ple_storage_active() const { return ple_storage_active_; }
    PleStorageTable &          ple_table() { return ple_table_; }
    const PleStorageTable &    ple_table() const { return ple_table_; }
    uint64_t                   owner_violations() const { return decode_owner_.violations(); }
    int32_t                    cur_cpu_threads() const { return cur_threads_; }
    const CpuThreadpool &      cpu_threadpool() const { return cpu_tp_; }
    NativeMemoryEstimate       memory_estimate() const;
    const NativeKvCache &      kv_cache() const { return kv_; }
    const PagedKvCache &       paged_kv_cache() const { return pkv_; }
    PagedKvCache &             paged_kv_cache() { return pkv_; }
    const RecurrentStateStore & recurrent_state() const { return recr_; }
    RecurrentStateStore &       recurrent_state() { return recr_; }
    const StateCompatDescriptor & state_compat() const { return compat_desc_; }
    const ZwaanBufferPool &    buffer_pool() const { return pool_; }
    const Qwen2ContextConfig & config() const { return cfg_; }
    RunnerStats                stats() const;

private:
    struct GraphHandles {
        ggml_context * gctx          = nullptr;
        ggml_cgraph *  gf            = nullptr;
        ggml_tensor *  inp_tokens    = nullptr;
        ggml_tensor *  inp_embd      = nullptr; // used when host_embd == true (zero CPU split!)
        ggml_tensor *  inp_pos       = nullptr;
        ggml_tensor *  inp_kv_idxs   = nullptr;
        ggml_tensor *  inp_kv_idxs_swa = nullptr;
        ggml_tensor *  inp_mask      = nullptr;
        ggml_tensor *  inp_mask_swa  = nullptr;
        ggml_tensor *  inp_out_id    = nullptr;
        ggml_tensor *  inp_rs_read   = nullptr; // [n_seqs] I32 for recurrent get_rows
        ggml_tensor *  inp_rs_write  = nullptr; // [n_seqs] I64 for recurrent set_rows
        ggml_tensor *  inp_ple_rows  = nullptr; // [ple_n_heads * n_tokens] I32
        ggml_tensor *  inp_ple_raw   = nullptr; // raw quantized PLE rows when ple_storage_active_
// [Z10F-DENSE-BEGIN]
        ggml_tensor *  inp_attn_scale = nullptr; // [1, 1, n_tokens] F32 attn temp tuning
// [Z10F-DENSE-END]
        qsa::QsaGraphInputs qsa{};
        Z10fDsub4GraphInputs dsub4{};
        ggml_tensor *  logits        = nullptr;
        ggml_tensor *  argmax        = nullptr; // GPU greedy argmax [1] I32
        ggml_tensor *  logits_sum    = nullptr; // GPU finite guard [1] F32 (catches NaN/Inf)
        struct TopkNodeRef {
            uint16_t      layer = 0;
            ggml_tensor * node  = nullptr;
        };
        std::vector<TopkNodeRef> topk_nodes;
// [Z10F-W4-NATIVE-EXT-BEGIN]
        struct HiddenNodeRef {
            int32_t       layer = -1; // -1 = result_norm, >=0 = l_out-<il>
            ggml_tensor * node  = nullptr;
        };
        std::vector<HiddenNodeRef> hidden_nodes;
// [Z10F-W4-NATIVE-EXT-END]
        int32_t        n_tokens      = 0;
        int32_t        n_seq_tokens  = 0;
        int32_t        n_seqs        = 0;
        int32_t        n_kv          = 0;
        int32_t        n_outputs     = 0;
        bool           host_embd     = false;
        bool           gpu_argmax    = false;
        uint64_t       glm_bucket_epoch      = 0;
        uint64_t       kv_layout_fingerprint = 0;
        bool           valid                 = false;
    };

    PagedKvStatus allocate_paged_kv_with_glm(
        ggml_backend_dev_t    gpu_dev,
        bool                  use_gpu_kv,
        PagedKvConfig &       pcfg,
        std::string *         err_out);
    bool init_expert_cache_with_glm(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        const ExpertCacheConfig & ecfg,
        const PagedKvConfig *     fallback_pcfg,
        std::string *             err_out);
    bool try_prepare_glm_bipolar_slab(
        ggml_backend_dev_t      gpu_dev,
        PagedKvConfig &         pcfg,
        PagedKvInterleavedPlan & out_kv_plan,
        std::string *           err_out);
    bool try_init_glm_expert_cache(
        const NativeWeightModel & model,
        ggml_backend_dev_t        gpu_dev,
        const ExpertCacheConfig & ecfg,
        std::string *             err_out);
    PagedKvStatus fallback_disable_glm_bipolar(
        ggml_backend_dev_t    gpu_dev,
        const PagedKvConfig & pcfg,
        const std::string &   reason,
        std::string *         err_out = nullptr);
    ExecResult init_ple_storage_subsystem(
        const NativeWeightModel & model,
        size_t                    ubatch_sz);
    ExecResult init_moe_streamer_subsystem(
        const NativeWeightModel &  model,
        ggml_backend_dev_t         gpu_dev,
        const Qwen2ContextConfig & cfg);
    ExecResult init_expert_cache_and_split_subsystem(
        const NativeWeightModel &    model,
        ggml_backend_dev_t           gpu_dev,
        const Qwen2ContextConfig &   cfg,
        const PagedKvConfig *        saved_pcfg,
        int32_t &                    max_kv_rows,
        int32_t &                    max_swa_kv_rows,
        const std::vector<int32_t> & measure_out,
        const qsa::QsaKpoolPlan *    measure_qsa_ptr);
    void invalidate_cached_graph();
    void release_last_temp_graph();
    void release_split_exec_buffers();
    void enforce_expert_cache_vram_reserve();
    void ensure_host_logits() const;
    bool resolve_attention_dispatch(std::string & err_out);
    bool can_use_host_embd(bool need_eval_cb) const;
    bool dequant_tokens_to_host(const int32_t * tokens, int32_t n_tokens, float * dst) const;
    void compute_qwen4_ple_rows_for_ubatch(
        const int32_t *        tokens,
        int32_t                n_tokens,
        int32_t                eff_n_seqs,
        const int32_t *        rs_read,
        std::vector<int32_t> & out_rows) const;
    bool upload_ple_inputs(
        const GraphHandles & gh,
        const int32_t *      tokens,
        int32_t              n_tokens,
        int32_t              eff_n_seqs,
        const int32_t *      rs_read,
        bool                 is_prefill,
        std::string &        err_out);
    bool build_graph(
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        bool                         use_host_embd,
        bool                         use_gpu_argmax,
        GraphHandles &               out_h,
        int32_t                      n_seqs = 1,
        const qsa::QsaKpoolPlan *    qsa_plan = nullptr);
    void pin_graph_inputs_to_gpu(const GraphHandles & gh);
    ExecResult eval_ubatch(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs = 1,
        const int32_t *              rs_slots = nullptr,
        bool                         skip_tx_backups = false);
    ExecResult eval_ubatch_layer_major(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs,
        const int32_t *              rs_slots,
        const qsa::QsaKpoolPlan *    qsa_plan);
    struct SplitPlanHooks {
        void (*abort_fn)(void *)        = nullptr;
        void (*release_pins_fn)(void *) = nullptr;
        void * user                     = nullptr;
        void abort() const { if (abort_fn) { abort_fn(user); } }
        void release_pins() const { if (release_pins_fn) { release_pins_fn(user); } }
    };
    bool try_eval_split_decode(
        const int32_t *              tokens,
        const std::vector<int32_t> & out_ids,
        bool                         need_eval_cb,
        bool                         use_gpu_argmax,
        bool                         time_phases,
        int32_t                      n_kv,
        const BatchKvPlan &          plan,
        PagedBatchPlan &             pplan,
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        bool                         plan_is_overwrite,
        const SplitPlanHooks &       hooks,
        bool &                       plan_settled,
        ExecResult &                 out_res,
        int32_t                      rs_slot = 0,
        const qsa::QsaKpoolPlan *    qsa_plan = nullptr,
        RecurrentBatchPlan *         rplan = nullptr);
    bool try_eval_split_prefill(
        const int32_t *              tokens,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        bool                         need_eval_cb,
        bool                         use_gpu_argmax,
        bool                         time_phases,
        int32_t                      n_kv,
        const BatchKvPlan &          plan,
        PagedBatchPlan &             pplan,
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        bool                         plan_is_overwrite,
        const SplitPlanHooks &       hooks,
        bool &                       plan_settled,
        ExecResult &                 out_res,
        int32_t                      rs_slot = 0,
        const qsa::QsaKpoolPlan *    qsa_plan = nullptr,
        RecurrentBatchPlan *         rplan = nullptr);
    void invalidate_cached_mask() {
        cached_mask_pos_ = -2;
        cached_mask_nkv_ = 0;
        cached_mask_seq_id_ = -1;
        cached_mask_paged_epoch_ = 0;
        cached_mask_is_split_ = false;
    }
    bool prepare_hybrid_hidden_capture(std::vector<HybridHiddenCaptureSpec> & out_specs);
    void commit_hybrid_hidden_capture(const std::vector<HybridHiddenCaptureSpec> & specs);
    bool parity_trace_layers_enabled() const;
    void tag_parity_trace_nodes(const GraphHandles & gh);
    void emit_parity_trace_layers(const GraphHandles & gh, int32_t n_tokens);
    void collect_qsa_seq_cells(
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        int32_t                      n_tokens,
        std::vector<std::vector<std::pair<int32_t, int32_t>>> & out_cells) const;
    void upload_attention_mask(
        ggml_tensor *                target,
        PinnedHostBuf &              buf,
        int64_t                      swa_window,
        int32_t                      eff_n_kv,
        bool                         use_ring,
        bool                         allow_delta,
        int32_t                      n_tokens,
        bool                         reusing_cached,
        bool                         can_cache_decode,
        bool                         plan_is_overwrite,
        bool                         single_seq_fast,
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        ggml_backend_t               gpu_be);
    void capture_routing_trace(const GraphHandles & gh, int32_t n_tokens, bool time_phases);
    void capture_hidden_states(const GraphHandles & gh);
    void tag_hidden_capture_nodes(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  inp_layer0,
        ggml_tensor *  inpL,
        ggml_tensor *  res_hc,
        int64_t        n_embd,
        int64_t        hc_count,
        GraphHandles & out_h);
    void set_cpu_threads(int32_t n_threads, bool is_batch = false);
    bool recreate_sched(bool op_offload);
    bool check_aborted() const;
    KvTier active_exec_tier() const { return cfg_.paged_kv ? pkv_.default_exec_tier() : (kv_.on_gpu() ? KvTier::Gpu : KvTier::Host); }
    ggml_tensor * kv_k_rot() const { return cfg_.paged_kv ? pkv_.k_rot() : kv_.k_rot(); }
    ggml_tensor * kv_v_rot() const { return cfg_.paged_kv ? pkv_.v_rot() : kv_.v_rot(); }
    ggml_tensor * kv_k_rot_at(int32_t il) const { return cfg_.paged_kv ? pkv_.k_rot_at(il) : kv_.k_rot_at(il); }
    ggml_tensor * kv_v_rot_at(int32_t il) const { return cfg_.paged_kv ? pkv_.v_rot_at(il) : kv_.v_rot_at(il); }
    ggml_tensor * kv_k_layer(int32_t il) const { return cfg_.paged_kv ? pkv_.k_layer(il, pkv_.default_exec_tier()) : kv_.k_layer(il); }
    ggml_tensor * kv_v_layer(int32_t il) const { return cfg_.paged_kv ? pkv_.v_layer(il, pkv_.default_exec_tier()) : kv_.v_layer(il); }
    ggml_tensor * kv_build_k_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
        return cfg_.paged_kv ? pkv_.build_k_read_view(ctx, il, pkv_.default_exec_tier(), n_kv) : kv_.build_k_read_view(ctx, il, n_kv);
    }
    ggml_tensor * kv_build_v_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
        return cfg_.paged_kv ? pkv_.build_v_read_view(ctx, il, pkv_.default_exec_tier(), n_kv) : kv_.build_v_read_view(ctx, il, n_kv);
    }
    int32_t kv_tier_row_capacity() const {
        if (!has_kv_) { return 0; }
        return cfg_.paged_kv ? pkv_.tier_slot_capacity(pkv_.default_exec_tier()) : kv_.kv_size_padded();
    }
    int32_t kv_swa_row_capacity() const {
        if (!has_kv_) { return 0; }
        return (!cfg_.paged_kv && kv_.is_swa_ring_active()) ? kv_.swa_kv_capacity() : kv_tier_row_capacity();
    }

    static bool ggml_abort_trampoline(void * data);
    static bool ggml_eval_observe_trampoline(ggml_tensor * t, bool ask, void * user_data);

    const NativeWeightModel * model_           = nullptr;
    Qwen2ContextConfig        cfg_{};
    bool                      use_flash_attn_  = true;
    bool                      host_embd_cap_   = false;
    bool                      gpu_argmax_cap_  = false;

    ggml_backend_t            gpu_backend_     = nullptr;
    ggml_backend_t            cpu_backend_     = nullptr;
    ggml_backend_sched_t      sched_           = nullptr;
    ggml_backend_set_n_threads_t set_n_threads_fn_ = nullptr;
    CpuThreadpool                cpu_tp_;
    ggml_backend_set_abort_callback_t cpu_abort_fn_ = nullptr;
    ggml_backend_set_abort_callback_t gpu_abort_fn_ = nullptr;

    ZwaanBufferPool           pool_;
    NativeKvCache             kv_;
    PagedKvCache              pkv_;
    RecurrentStateStore       recr_;
    StateCompatDescriptor     compat_desc_{};
    bool                      is_hybrid_       = false;
    bool                      is_z10f_hybrid_  = false;
// [Z10F-W4-DENSE-BEGIN]
    bool                      is_z10f_w4_      = false;
    std::unique_ptr<Z10fW4RunnerState> w4_state_;
    ExecResult eval_w4_dense_ubatch(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs);
// [Z10F-W4-DENSE-END]
    bool                      has_kv_          = true;
    bool                      has_global_attn_ = true;
    bool                      qsa_active_      = false;
    bool                      qsa_use_li_op_   = false;
    bool                      qsa_use_topk_mask_op_ = false;
    bool                      qsa_dirty_       = false;
    std::unique_ptr<NativeMoEStreamer>      moe_streamer_;
    std::unique_ptr<ExpertCache>            expert_cache_;
    std::unique_ptr<MoESplitDecodeExecutor> split_exec_;
    std::unique_ptr<MoESplitHybridExecutor> hybrid_split_exec_;
    std::unique_ptr<GlmElasticCoordinator>  glm_coord_;
    std::string                             glm_admission_reason_ = "disabled";
    ExpertBipolarFramePlan                  glm_pending_ec_frame_{};
    uint32_t                                glm_pending_ec_slots_ = 0;
    uint32_t                                glm_pending_init_ec_slots_ = 0;
    PleStorageTable                         ple_table_;
    bool                                    ple_storage_active_ = false;
    std::vector<int32_t>                    ple_rows_scratch_;
    std::vector<uint8_t>                    ple_raw_tmp_;
    uint64_t                                split_step_id_ = 1;
    uint64_t                                vram_reserve_decode_step_ = 0;
    SingleThreadOwner                       decode_owner_;
    mutable std::vector<SequenceSamplerState> samplers_;
    std::vector<int32_t>      output_seq_ids_;
    std::vector<std::vector<uint32_t>> pkv_slot_cache_;
    std::vector<uint8_t>      pkv_slot_cached_;
    static constexpr size_t   kGraphBucketSlots  = 256;
    static constexpr size_t   kGraphBucketStride = 64;
    static_assert(kGraphBucketStride % alignof(std::max_align_t) == 0,
                  "graph bucket stride must preserve max_align_t alignment");
    struct GraphShapeKey {
        int32_t n_tokens       = 0;
        int32_t n_seqs         = 0;
        int32_t n_kv           = 0;
        int32_t n_out          = 0;
        int32_t qsa_n_pool     = 0;
        int32_t qsa_n_new      = 0;
        int32_t qsa_kpool      = 0;
        int32_t qsa_n_top_pool = 0;
        uint8_t flags          = 0; // bit0=host_embd, bit1=gpu_argmax, bit2=qsa_active, bit3=paged_kv, bit4=qsa_plan, bit5=qsa_f16_mask, bit6=ple_storage
        uint64_t glm_bucket_epoch      = 0;
        uint64_t kv_layout_fingerprint = 0;
        bool operator==(const GraphShapeKey & o) const {
            return n_tokens == o.n_tokens && n_seqs == o.n_seqs &&
                   n_kv == o.n_kv && n_out == o.n_out &&
                   qsa_n_pool == o.qsa_n_pool && qsa_n_new == o.qsa_n_new &&
                   qsa_kpool == o.qsa_kpool && qsa_n_top_pool == o.qsa_n_top_pool &&
                   flags == o.flags &&
                   glm_bucket_epoch == o.glm_bucket_epoch &&
                   kv_layout_fingerprint == o.kv_layout_fingerprint;
        }
    };
    struct GraphBucketSlot {
        GraphShapeKey key{};
        uint64_t      last_used_ns = 0;
    };
    size_t graph_bucket_slot(const GraphShapeKey & key);
    std::vector<GraphBucketSlot> graph_buckets_;
    uint64_t                  graph_bucket_wraparounds_ = 0;
    size_t                    graph_meta_min_bytes_ = 0;
    std::vector<uint8_t>      graph_meta_buf_;
    GraphHandles              cached_decode_{};
    GraphHandles              last_temp_gh_{};

    // Pinned host staging buffers (CUDA_Host when GPU present; pageable fallback on CPU-only).
    mutable PinnedHostBuf     pinned_logits_;
    PinnedHostBuf             pinned_embd_;
    PinnedHostBuf             pinned_tokens_;
    PinnedHostBuf             pinned_pos_;
    PinnedHostBuf             pinned_kv_idxs_;
    PinnedHostBuf             pinned_kv_idxs_swa_;
    PinnedHostBuf             pinned_out_ids_;
    PinnedHostBuf             pinned_mask_;
    PinnedHostBuf             pinned_mask_swa_;
    PinnedHostBuf             pinned_rs_read_;
    PinnedHostBuf             pinned_rs_write_;
    PinnedHostBuf             pinned_ple_rows_;
    PinnedHostBuf             pinned_ple_raw_;
// [Z10F-DENSE-BEGIN]
    PinnedHostBuf             pinned_attn_scale_;
// [Z10F-DENSE-END]
    PinnedHostBuf             pinned_qsa_pool_cells_;
    PinnedHostBuf             pinned_qsa_pool_idxs_;
    PinnedHostBuf             pinned_qsa_pool_mask_;
    PinnedHostBuf             pinned_qsa_tail_idxs_;
    PinnedHostBuf             pinned_qsa_new_idxs_;
    PinnedHostBuf             pinned_qsa_new_rep_;
    PinnedHostBuf             pinned_qsa_new_pos_;
    PinnedHostBuf             pinned_scalars_; // [0..3]=int32 argmax, [4..7]=float logits_sum
    int32_t                   cached_mask_pos_ = -2;
    int32_t                   cached_mask_nkv_ = 0;
    int32_t                   cached_mask_seq_id_ = -1;
    uint64_t                  cached_mask_paged_epoch_ = 0;
    bool                      cached_mask_is_split_ = false;
    std::vector<float>        split_embd_scratch_;
    std::vector<uint32_t>     paged_slots_scratch_;
    std::vector<int32_t>      prev_toks_scratch_;
    uint64_t                  cached_auto_oo_free_vram_ = 0;
    uint64_t                  cached_auto_oo_tot_vram_  = 0;
    uint64_t                  auto_oo_vram_query_step_  = 0;

    // Lazy full-logits / GPU greedy argmax state (zero 608 KB D2H unless caller asks for logits!)
    mutable bool              logits_host_valid_  = false;
    ggml_tensor *             last_logits_tensor_ = nullptr;
    bool                      gpu_argmax_ready_   = false;
    int32_t                   gpu_argmax_token_   = -1;
    float                     gpu_logits_sum_     = 0.0f;

    int32_t                   n_outputs_         = 0;
    uint64_t                  logits_generation_ = 0;
    int32_t                   cur_threads_       = 0;
    bool                      last_eval_cb_      = false;
    bool                      last_trace_layers_ = false;
    bool                      cur_op_offload_    = true;
    bool                      sched_create_fail_next_for_test_ = false;
    size_t                    graph_nodes_cap_   = 0;
    uint64_t                  cpu_exp_bytes_     = 0;
    uint64_t                  cpu_exp_pinned_bytes_   = 0;
    uint64_t                  cpu_exp_pageable_bytes_ = 0;
    uint64_t                  max_cpu_exp_tensor_bytes_ = 0;
    uint64_t                  measured_oo1_ws_delta_    = 0;
    ggml_type                 cpu_exp_type_      = GGML_TYPE_Q4_0;
    double                    cpu_exp_bpp_       = 0.5625;
    AdaptiveHardwareProfile   hw_prof_{};
    bool                      auto_threads_decode_ = false;
    int32_t                   cpu_phys_cores_      = 1;
    int32_t                   cpu_logical_cores_   = 1;
    bool                      decode_affinity_done_ = false;
    uint32_t                  thermal_check_ctr_   = 0;
    bool                      thermal_throttled_   = false;

    std::atomic<bool>         invalidated_{false};
    std::atomic<bool>         cancel_flag_{false};
    std::atomic<bool>         eval_aborted_{false};

    mutable std::mutex        cb_mu_;
    NativeAbortCallbackFn     abort_cb_          = nullptr;
    void *                    abort_ud_          = nullptr;
    mutable std::atomic<int32_t> cb_inflight_{0};

    NodeObserverFn            node_observer_;
    NodeFilterFn              node_filter_;
    bool                      routing_trace_enabled_ = false;
// [Z10F-W4-NATIVE-EXT-BEGIN]
    bool                      hidden_capture_enabled_ = false;
    std::vector<int32_t>      hidden_capture_layers_;
    struct HiddenCaptureBuf {
        int32_t            layer    = -1;
        int32_t            n_embd   = 0;
        int32_t            n_tokens = 0;
        std::vector<float> data;
    };
    std::vector<HiddenCaptureBuf> hidden_capture_bufs_;
// [Z10F-W4-NATIVE-EXT-END]
    bool                      phase_timers_enabled_  = false;
    uint32_t                  routing_step_          = 0;
    RoutingRingBuffer         routing_ring_;
    std::vector<int32_t>      topk_scratch_;
    mutable ZwaanPolicySnapshot policy_snap_{};
    mutable std::vector<std::vector<std::pair<int32_t, int32_t>>> qsa_seq_cells_scratch_;
    mutable std::vector<uint32_t> qsa_slots_scratch_;
    RunnerStats               stats_{};
};

} // namespace zwaan::native
