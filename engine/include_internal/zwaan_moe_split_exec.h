#pragma once
// Zwaan Native Split-Tier MoE Decode Executor (Z6.2 Phases B & C).
//
// Zero llama.cpp dependencies (pure libggml compute + backend event APIs).
// Active ONLY for single-token decode (n_tokens == 1) when ExpertCache is active,
// avoiding ggml_backend_sched_reset/alloc per layer and overlapping GPU hit-experts
// (+ Gemma4 shared dense FFN) with CPU miss-experts using explicit stream order.
//
// Supports:
//   - Gemma4Moe (parallel shared dense FFN + scaled router + per-expert down scale)
//   - Standard MoE (OLMoE / Qwen3MoE / Qwen2MoE with optional shared expert)
// Fails closed cleanly on unsupported architectures (hybrid/DeltaNet/PLE/multi-seq).

#include "zwaan_arch_desc.h"
#include "zwaan_expert_cache.h"
#include "zwaan_kv_cache.h"
#include "zwaan_paged_kv.h"
#include "zwaan_routing_trace.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

bool is_prebound_gallocr_buft_name(const char * bname);

struct SplitDecodeTimers {
    uint64_t eval_tokens          = 0;
    uint64_t total_decode_us      = 0;
    uint64_t embd_h2d_us          = 0;
    uint64_t router_sync_us       = 0; // Pre-MoE GPU attn + router + sync wait
    uint64_t act_d2h_us           = 0; // D2H of cur_moe_in + topk + weights
    uint64_t partition_us         = 0; // O(k) cache lookup + acquire
    uint64_t gpu_branch_launch_us = 0; // Launch shared_ffn + hit_experts[h]
    uint64_t gpu_branch_serial_us = 0; // Only non-zero when overlap == false
    uint64_t cpu_miss_us          = 0; // CPU mul_mat_id on miss_ids
    uint64_t join_h2d_launch_us   = 0; // H2D miss_sum + launch post_moe
    uint64_t lm_head_sync_us      = 0; // Final norm + lm_head + argmax + sync
    uint64_t hit_launches         = 0;
    uint64_t miss_launches        = 0;
    uint64_t shared_ffn_launches  = 0;
    uint64_t sync_calls           = 0;
    uint64_t static_rebuilds      = 0;
    uint64_t nkv_rebuilds         = 0;
    uint64_t step_reuses          = 0;
    // Estimated overlap efficiency when overlap==true: sum(min(cpu, gpu_est)) / max(cpu, gpu_est).
    double   overlap_eff_num_us   = 0.0;
    double   overlap_eff_den_us   = 0.0;
};

struct SplitDecodeStepResult {
    bool        ok                  = false;
    bool        aborted             = false;
    bool        kv_mutated          = false; // true once pre_moe_[il] compute was submitted
    bool        fallback_monolithic = false; // safe to replay on monolithic path when !kv_mutated && !aborted
    int32_t     argmax_token        = -1;
    float       logits_sum          = 0.0f;
    uint64_t    sync_calls          = 0;
    std::string error;
};

struct SplitPrefillResult {
    bool        ok                  = false;
    bool        aborted             = false;
    bool        kv_mutated          = false;
    bool        fallback_monolithic = false;
    int32_t     argmax_token        = -1;
    float       logits_sum          = 0.0f;
    uint64_t    sync_calls          = 0;
    uint64_t    hits                = 0;
    uint64_t    misses              = 0;
    bool        used_all_hit_fast   = false;
    std::string error;
};

struct MoESplitPrefillScratch {
    ggml_context *        ctx          = nullptr;
    ggml_backend_buffer_t buf          = nullptr;
    size_t                buf_cap      = 0;
    ggml_gallocr_t        gpu_galloc   = nullptr;
    ggml_gallocr_t        cpu_galloc   = nullptr;
    ggml_backend_buffer_t gpu_tmp_buf  = nullptr;
    size_t                gpu_tmp_cap  = 0;
    ggml_backend_buffer_t cpu_tmp_buf  = nullptr;
    size_t                cpu_tmp_cap  = 0;
    int32_t               shape_nt     = 0;
    int32_t               shape_nkv    = 0;
    int32_t               shape_nkv_swa = 0;
    ggml_type             shape_mask_t = GGML_TYPE_F16;
    bool                  shape_swa_l  = false;
    bool                  shape_glob_l = false;
    ggml_tensor *         h_state      = nullptr;
    ggml_tensor *         ffn_inp      = nullptr;
    ggml_tensor *         moe_in       = nullptr;
    ggml_tensor *         topk         = nullptr;
    ggml_tensor *         weights      = nullptr;
    ggml_tensor *         mlp_out      = nullptr;
    ggml_tensor *         hit_sum      = nullptr;
    ggml_tensor *         miss_sum     = nullptr;
    ggml_tensor *         pos          = nullptr;
    ggml_tensor *         kv_idx       = nullptr;
    ggml_tensor *         kv_idx_swa   = nullptr;
    ggml_tensor *         mask         = nullptr;
    ggml_tensor *         mask_swa     = nullptr;
    std::vector<int64_t>  swa_slots;
    std::vector<int32_t>  h_topk;
    std::vector<float>    h_weights;
    std::vector<float>    h_moe_in;
    std::vector<float>    h_miss_sum;
    std::vector<int32_t>  acquired_slots;
    std::vector<int32_t>  exp_slot_map;
    std::vector<int32_t>  uniq_miss;
    std::vector<int32_t>  slot_ids;
    std::vector<int32_t>  hit_tok;
    std::vector<int32_t>  hit_slot;
    std::vector<float>    hit_w;
    std::vector<int32_t>  miss_tok;
    std::vector<int32_t>  miss_eid;
    std::vector<float>    miss_w;
    std::vector<float>    hS;
    std::vector<size_t>   hS_nz_idx;
    std::vector<uint8_t>  meta_gpu;
    std::vector<uint8_t>  meta_cpu;
    std::vector<uint8_t>  meta_aux;
    void release() {
        if (cpu_tmp_buf) { ggml_backend_buffer_free(cpu_tmp_buf); cpu_tmp_buf = nullptr; }
        if (gpu_tmp_buf) { ggml_backend_buffer_free(gpu_tmp_buf); gpu_tmp_buf = nullptr; }
        cpu_tmp_cap = gpu_tmp_cap = 0;
        if (cpu_galloc)  { ggml_gallocr_free(cpu_galloc); cpu_galloc = nullptr; }
        if (gpu_galloc)  { ggml_gallocr_free(gpu_galloc); gpu_galloc = nullptr; }
        if (ctx)         { ggml_free(ctx); ctx = nullptr; }
        if (buf)         { ggml_backend_buffer_free(buf); buf = nullptr; }
        buf_cap = 0;
        shape_nt = shape_nkv = shape_nkv_swa = 0;
        h_state = ffn_inp = moe_in = topk = weights = mlp_out = nullptr;
        hit_sum = miss_sum = pos = kv_idx = kv_idx_swa = mask = mask_swa = nullptr;
    }
};

// Thread-ownership contract:
//   - At most ONE decode thread may call init, destroy, release_buffers, reacquire_buffers,
//     or run_token at a time. Sequential thread migration (Thread A completes -> Thread B
//     resumes) is supported; concurrent overlapping calls fail closed and increment owner_violations().
class MoESplitDecodeExecutor {
public:
    MoESplitDecodeExecutor() = default;
    ~MoESplitDecodeExecutor();

    MoESplitDecodeExecutor(const MoESplitDecodeExecutor &) = delete;
    MoESplitDecodeExecutor & operator=(const MoESplitDecodeExecutor &) = delete;

    // Initializes persistent IO buffers, gallocr scratch, and pre-built static subgraphs.
    // Returns false with reason in err_out if model/config is unsupported (caller falls back to eval_ubatch).
    bool init(
        const NativeWeightModel & model,
        ExpertCache &             cache,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        std::string *             err_out = nullptr,
        int32_t                   max_mask_nkv = 0,
        int32_t                   max_mask_swa_nkv = 0);

    // Pure conservative estimate of GPU VRAM needed by io_buf_ + pre_moe_galloc_ + static_gpu_galloc_.
    static uint64_t estimate_vram_bytes(
        const NativeWeightModel & model,
        int32_t                   max_mask_nkv,
        int32_t                   max_mask_swa_nkv,
        bool                      use_flash_attn);

    void destroy();
    // Releases all GPU/CPU subgraph contexts, gallocr scratch, IO buffers, and pinned staging
    // while retaining validated model/backend handles so reacquire_buffers() can recover on regrowth.
    void release_buffers();
    bool reacquire_buffers(std::string * err_out = nullptr);
    bool should_try_reacquire(uint64_t arena_gen, uint64_t glm_epoch = 0) const {
        return initialized_ && !ready_ &&
               (!has_failed_arena_gen_ || failed_arena_gen_ != arena_gen || failed_glm_epoch_ != glm_epoch);
    }
    bool has_buffers() const;
    bool can_reacquire() const { return initialized_; }
    void set_overlap(bool enabled) { overlap_cpu_gpu_ = enabled; }
    bool overlap() const { return overlap_cpu_gpu_; }
    void set_time_phases(bool enabled) { time_phases_ = enabled; }
    void reset_timers() { timers_ = SplitDecodeTimers{}; }
    const SplitDecodeTimers & timers() const { return timers_; }
    bool ready() const { return ready_; }
    uint64_t owner_violations() const { return decode_owner_.violations(); }
    void set_fail_next_static_rebuild_for_test(bool v) { fail_next_static_rebuild_.store(v, std::memory_order_release); }
    void set_fail_next_reacquire_for_test(bool v) { fail_next_reacquire_.store(v, std::memory_order_release); }
    void set_fail_midstep_layer_for_test(int32_t il) { fail_midstep_layer_.store(il, std::memory_order_release); }

    // Executes one single-token decode step (pos_val -> kv_slot) updating KV in-place via ggml_set_rows.
    // On `logits_host_out != nullptr`, copies full vocab logits D2H; otherwise transfers 8-byte argmax+sum.
    SplitDecodeStepResult run_token(
        int32_t                n_kv,
        int32_t                pos_val,
        int64_t                kv_slot,
        const float *          embd_host_f32, // [n_embd]
        const void *           mask_global,   // nullptr if no global layer
        size_t                 mask_global_bytes,
        const void *           mask_swa,      // nullptr if no SWA layer
        size_t                 mask_swa_bytes,
        const NativeKvCache *  kv_contig,
        const PagedKvCache *   kv_paged,
        uint64_t               step_id,
        bool                   want_gpu_argmax,
        float *                logits_host_out,
        const std::atomic<bool> * cancel_flag,
        RoutingRingBuffer *    routing_ring = nullptr,
        uint32_t               routing_step = 0);

    // Executes one multi-token prefill ubatch reusing GPU-resident ExpertCache slots
    // (all-hit batched GPU fast path, or partial-hit compacted GPU+CPU path without -1 IDs).
    SplitPrefillResult run_prefill(
        int32_t                     n_tokens,
        int32_t                     n_kv,
        const int32_t *             positions,
        const int64_t *             kv_slots,
        const float *               embd_host_f32, // [n_tokens * n_embd]
        const void *                mask_global,
        size_t                      mask_global_bytes,
        const void *                mask_swa,
        size_t                      mask_swa_bytes,
        const std::vector<int32_t> & out_ids,
        const NativeKvCache *       kv_contig,
        const PagedKvCache *        kv_paged,
        uint64_t                    step_id,
        bool                        want_gpu_argmax,
        float *                     logits_host_out,
        const std::atomic<bool> *   cancel_flag);

    // Exposes device logits tensor for lazy on-demand logits_data() read after greedy argmax step.
    ggml_tensor * last_logits_tensor() const { return io_logits_; }
    uint64_t      io_vram_bytes() const;
    int32_t       max_mask_nkv() const { return max_mask_nkv_; }
    int32_t       max_mask_swa_nkv() const { return max_mask_swa_nkv_; }
    uint64_t      built_arena_generation() const { return built_arena_gen_; }
    uint64_t      failed_arena_generation() const { return failed_arena_gen_; }
    bool          cpu_pin_aliased() const {
        return cpu_pin_alias_buf_ != nullptr && c_moe_in_ != nullptr && c_miss_sum_ != nullptr &&
               c_moe_in_->data == static_cast<void *>(h_moe_in_) &&
               c_miss_sum_->data == static_cast<void *>(h_miss_sum_);
    }
    bool          pre_moe_graphs_prebound() const { return pre_moe_graphs_prebound_; }
    bool          static_graphs_prebound() const { return static_graphs_prebound_; }
    bool          cpu_graphs_prebound() const { return cpu_graphs_prebound_; }

private:
    struct Subgraph {
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf  = nullptr;
    };

    void emit_io_output(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  node,
        ggml_tensor *  io_dst);
    ggml_tensor * build_layer_pre_moe(
        ggml_context *        ctx,
        ggml_cgraph *         gf,
        int32_t               il,
        ggml_tensor *         h_in,
        int32_t               n_kv,
        int32_t               n_kv_swa,
        bool                  swa_ring,
        const NativeKvCache * kv_contig,
        const PagedKvCache *  kv_paged);
    ggml_tensor * build_layer_post_moe(
        ggml_context * ctx,
        int32_t        il,
        int            mode,
        bool           has_mlp);
    bool reserve_and_bind_group(
        ggml_gallocr_t                     galloc,
        ggml_backend_buffer_type_t         buft,
        const std::vector<ggml_cgraph *> & graphs,
        size_t &                           out_buf_size,
        bool *                             out_all_prebound = nullptr);
    bool rebuild_nkv_graphs(int32_t n_kv, const NativeKvCache * kv_contig, const PagedKvCache * kv_paged);
    bool build_static_subgraphs();
    void free_nkv_graphs();
    void free_static_subgraphs();
    void free_io_buffers();

    const NativeWeightModel * model_          = nullptr;
    ExpertCache *             cache_          = nullptr;
    ggml_backend_dev_t        gpu_dev_        = nullptr;
    ggml_backend_t            gpu_backend_    = nullptr;
    ggml_backend_t            cpu_backend_    = nullptr;
    bool                      use_flash_attn_ = true;
    bool                      overlap_cpu_gpu_ = false;
    bool                      time_phases_    = false;
    bool                      initialized_    = false;
    bool                      ready_          = false;
    bool                      is_gemma4_moe_  = false;
    bool                      has_global_l_   = false;
    bool                      has_swa_l_      = false;
    int32_t                   n_layers_       = 0;
    int32_t                   n_embd_         = 0;
    int32_t                   n_vocab_        = 0;
    int32_t                   n_used_         = 0;
    int32_t                   built_n_kv_     = 0;
    int32_t                   built_n_kv_swa_ = 0;
    const void *              built_kv_tag_   = nullptr;
    uint64_t                  built_kv_fingerprint_ = 0;
    uint64_t                  built_glm_epoch_ = 0;
    uint64_t                  built_arena_gen_ = 0;
    bool                      has_failed_arena_gen_ = false;
    uint64_t                  failed_arena_gen_ = 0;
    uint64_t                  failed_glm_epoch_ = 0;
    SingleThreadOwner         decode_owner_;
    std::atomic<bool>         fail_next_static_rebuild_{false};
    std::atomic<bool>         fail_next_reacquire_{false};
    std::atomic<int32_t>      fail_midstep_layer_{-1};

    // Persistent GPU IO buffer + tensors (never touched by gallocr).
    ggml_context *            io_ctx_         = nullptr;
    ggml_backend_buffer_t     io_buf_         = nullptr;
    ggml_tensor *             io_h_state_     = nullptr;
    ggml_tensor *             io_ffn_inp_     = nullptr;
    ggml_tensor *             io_d2h_pkt_     = nullptr; // contiguous [moe_in | topk | weights]
    ggml_tensor *             io_moe_in_      = nullptr;
    ggml_tensor *             io_topk_        = nullptr;
    ggml_tensor *             io_weights_     = nullptr;
    size_t                    d2h_pkt_bytes_  = 0;
    ggml_tensor *             io_mlp_out_     = nullptr;
    ggml_tensor *             io_hit_sum_     = nullptr;
    ggml_tensor *             io_miss_sum_    = nullptr;
    ggml_tensor *             io_pos_         = nullptr;
    ggml_tensor *             io_kv_idx_      = nullptr;
    ggml_tensor *             io_kv_idx_swa_  = nullptr;
    ggml_tensor *             io_mask_        = nullptr;
    ggml_tensor *             io_mask_swa_    = nullptr;
    ggml_tensor *             io_logits_      = nullptr;
    ggml_tensor *             io_argmax_      = nullptr;
    ggml_tensor *             io_logits_sum_  = nullptr;
    // Per hit-count (1..k) contiguous H2D packets so hit_experts stays shape-invariant for CUDA Graphs.
    std::vector<ggml_tensor *> io_hit_pkt_;
    std::vector<size_t>        hit_pkt_bytes_;
    std::vector<ggml_tensor *> io_hit_slots_;
    std::vector<ggml_tensor *> io_hit_weights_;
    size_t                     hit_slots_stride_b_ = 0;
    int32_t                   max_mask_nkv_     = 0;
    int32_t                   max_mask_swa_nkv_ = 0;

    // Pinned host staging buffers for tiny per-layer D2H/H2D transfers.
    ggml_backend_buffer_t     pin_buf_        = nullptr;
    uint8_t *                 pin_base_       = nullptr;
    std::vector<uint8_t>      pin_fallback_;
    float *                   h_embd_         = nullptr;
    uint8_t *                 h_d2h_pkt_      = nullptr;
    float *                   h_moe_in_       = nullptr;
    int32_t *                 h_topk_         = nullptr;
    float *                   h_weights_      = nullptr;
    uint8_t *                 h_hit_pkt_      = nullptr;
    int32_t *                 h_hit_slots_    = nullptr;
    float *                   h_hit_weights_  = nullptr;
    float *                   h_miss_sum_     = nullptr;
    int32_t *                 h_pos_          = nullptr;
    int64_t *                 h_kv_idx_       = nullptr;
    int64_t *                 h_kv_idx_swa_   = nullptr;
    int32_t *                 h_argmax_       = nullptr;
    float *                   h_logits_sum_   = nullptr;

    // CPU-side scratch IO context for cpu_miss[il][m].
    ggml_context *            cpu_io_ctx_        = nullptr;
    ggml_backend_buffer_t     cpu_io_buf_        = nullptr;
    ggml_backend_buffer_t     cpu_pin_alias_buf_ = nullptr;
    ggml_tensor *             c_moe_in_          = nullptr;
    ggml_tensor *             c_miss_sum_        = nullptr;
    std::vector<ggml_tensor *> c_miss_ids_;
    std::vector<ggml_tensor *> c_miss_weights_;

    // Isolated transient scratch allocators:
    //   - pre_moe_galloc_:    strictly for n_kv-dependent pre_moe_ graphs (grows on KV boundary changes)
    //   - static_gpu_galloc_: strictly for n_kv-invariant static subgraphs (never reallocates mid-decode)
    //   - cpu_galloc_:        strictly for CPU miss_experts subgraphs
    ggml_gallocr_t            pre_moe_galloc_          = nullptr;
    ggml_gallocr_t            static_gpu_galloc_       = nullptr;
    ggml_gallocr_t            cpu_galloc_              = nullptr;
    size_t                    pre_moe_buf_size_        = 0;
    size_t                    static_gpu_buf_size_     = 0;
    bool                      pre_moe_graphs_prebound_ = false;
    bool                      static_graphs_prebound_  = false;
    bool                      cpu_graphs_prebound_     = false;

    // Pre-built fused subgraphs (cuts Gemma-4-26B cudaGraphLaunch from 121 -> 61/tok).
    Subgraph                              pre_0_{};     // layer 0 pre_moe
    std::vector<std::vector<Subgraph>>    post_pre_;    // [n_layers - 1][3]: fused post_moe[il] + pre_moe[il+1]
    std::vector<std::vector<Subgraph>>    branch_;      // [n_layers][n_used + 1]: fused shared_ffn[il] + hit_experts[h] (if layer has shared FFN)
    std::vector<uint8_t>                  layer_has_shared_ffn_;
    std::vector<uint8_t>                  layer_is_dense_;
    std::vector<uint8_t>                  layer_mode_; // 0=Dense, 1=CachedMoe, 2=GpuDirectMoe, 3=CpuFallbackMoe
    std::vector<int32_t>                  layer_group_id_;
    std::vector<Subgraph>                 hit_experts_; // [n_used + 1] (uniform K==1 alias / group 0)
    std::vector<std::vector<Subgraph>>    hit_experts_g_; // [num_groups][n_used + 1]
    std::vector<std::vector<Subgraph>>    cpu_miss_;    // [n_layers][n_used + 1], indexed by m in [1..n_used]
    Subgraph                              post_lm_[3]{}; // fused post_moe[n_layers - 1][pmode] + lm_head
    double                                pre_only_ema_us_      = 0.0;
    double                                branch_no_cpu_ema_us_ = 0.0;

    MoESplitPrefillScratch    pp_scratch_{};
    SplitDecodeTimers         timers_{};
};

} // namespace zwaan::native
