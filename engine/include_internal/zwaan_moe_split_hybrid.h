#pragma once
// Zwaan Modular Hybrid MoE Split-Tier Decode Executor (Z6.5).
//
// Zero llama.cpp dependencies (pure libggml compute + existing hybrid/qsa/ops primitives).
// Supports hybrid MoE architectures such as Qwen4Exp (30 GDN recurrent layers +
// 10 QSA sparse attention layers + HyperConn hc_mix/hc_combine + blk.1 storage-backed PLE +
// Q4_K ExpertCache split-tier hit/miss decode with CPU_REPACK coexistence).
//
// All architecture checks are capability-driven from ModelArchDesc (zero hardcoded model names).

#include "zwaan_arch_desc.h"
#include "zwaan_expert_cache.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_kv_cache.h"
#include "zwaan_moe_split_exec.h"
#include "zwaan_paged_kv.h"
#include "zwaan_ple_storage.h"
#include "zwaan_qsa_ops.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native {

struct HybridSplitPlan {
    bool     supported          = false;
    int32_t  n_layers           = 0;
    int32_t  n_recurrent_layers = 0; // Gated DeltaNet layers
    int32_t  n_qsa_layers       = 0; // Sparse attention layers w/ indexer
    int32_t  n_full_attn_layers = 0; // Dense/gated full attention layers
    int32_t  ple_layer_idx      = -1; // Layer consuming storage-backed PLE rows (e.g. 1)
    int32_t  n_expert_used      = 0;
    int64_t  hc_count           = 0;
    bool     has_hyperconn      = false;
    bool     has_ple_ngram      = false;
    uint64_t ple_row_bytes      = 0;
    uint64_t ple_rows_per_token = 0;
    uint64_t ple_compact_bytes  = 0; // Per-token raw quantized bytes gathered before ple_layer_idx
    std::string reason;
};

// Pure capability-based validation for hybrid MoE split-tier decode.
HybridSplitPlan validate_hybrid_split_plan_caps(
    const ModelArchDesc &             arch,
    const std::vector<LayerWeights> & layers,
    bool                              has_tok_embd,
    bool                              has_output,
    bool                              has_output_norm,
    bool                              has_hc_head,
    const TensorDesc *                ple_tensor_desc,
    std::string *                     err_out = nullptr);

HybridSplitPlan validate_hybrid_split_support(
    const NativeWeightModel & model,
    std::string *             err_out = nullptr);

struct HybridSplitDecodeTimers {
    uint64_t eval_tokens          = 0;
    uint64_t total_decode_us      = 0;
    uint64_t ple_prefetch_us      = 0; // Host hash + async submit before blk.0
    uint64_t ple_wait_stall_us    = 0; // Unhidden tail wait right before ple_layer_idx
    uint64_t ple_rows_hit         = 0;
    uint64_t ple_rows_miss        = 0;
    uint64_t gdn_layers_exec      = 0;
    uint64_t qsa_layers_exec      = 0;
    uint64_t hc_mix_ops           = 0;
    uint64_t moe_hit_launches     = 0;
    uint64_t moe_miss_launches    = 0;
    uint64_t sync_calls           = 0;
    uint64_t batch_calls          = 0;
    uint64_t batch_tokens         = 0;
    uint64_t batch_hit_pairs      = 0;
    uint64_t batch_miss_pairs     = 0;
    uint64_t batch_unique_hits    = 0;
    uint64_t batch_unique_misses  = 0;
    uint64_t static_rebuilds      = 0;
    uint64_t nkv_rebuilds         = 0;
    uint64_t step_reuses          = 0;
};

static constexpr int32_t kMaxHybridVerifyBatchTokens = 8;

struct HybridHiddenCaptureSpec {
    int32_t              layer    = -1; // >=0 l_out-<il>, -1 ResultNorm, -2 HyperConnResidual, -3 PreNormFinal
    int32_t              n_embd   = 0;  // populated on success
    int32_t              n_tokens = 0;  // populated on success
    std::vector<float> * dst      = nullptr;
};

struct HybridSplitBatchInput {
    const int32_t *           token_ids           = nullptr; // [n_tokens] (required when model has PLE-ngram)
    const int32_t *           prev_tokens         = nullptr; // [n_tokens * (ngram_size - 1)] oldest-first (-1 missing)
    int32_t                   n_tokens            = 0;       // 2 <= n_tokens <= kMaxHybridVerifyBatchTokens
    int32_t                   n_kv                = 0;
    const int32_t *           positions           = nullptr; // [n_tokens]
    const int64_t *           kv_slots            = nullptr; // [n_tokens]
    int32_t                   rs_read_slot        = 0;
    int64_t                   rs_write_slot       = 0;
    const float *             embd_host_f32       = nullptr; // [n_embd * n_tokens]
    const void *              mask_global         = nullptr; // [n_kv * n_tokens] F16 (FA) or F32 (STD)
    size_t                    mask_global_bytes   = 0;
    const NativeKvCache *     kv_contig           = nullptr;
    const PagedKvCache *      kv_paged            = nullptr;
    RecurrentStateStore *     recr_store          = nullptr;
    const qsa::QsaKpoolPlan * qsa_plan            = nullptr;
    uint64_t                  step_id             = 0;
    const int32_t *           out_ids             = nullptr; // optional subset in [0, n_tokens); nullptr => all n_tokens
    int32_t                   n_out               = 0;       // 0 when out_ids == nullptr
    bool                      want_gpu_argmax     = false;
    float *                   logits_host_out     = nullptr; // [eff_n_out * n_vocab]
    int32_t *                 argmax_host_out     = nullptr; // optional [eff_n_out]
    float *                   logits_sum_host_out = nullptr; // optional [eff_n_out]
    float *                   hidden_out_host     = nullptr; // optional S2 hook: [n_embd * eff_n_out] final norm/hc_head output
    std::vector<HybridHiddenCaptureSpec> * hidden_capture = nullptr; // optional general HiddenTapId capture
    const std::atomic<bool> * cancel_flag         = nullptr;
};

struct HybridSplitBatchResult {
    bool        ok                  = false;
    bool        aborted             = false;
    bool        state_mutated       = false;
    bool        fallback_monolithic = false;
    int32_t     argmax_token        = -1;    // last selected output's argmax if want_gpu_argmax
    float       logits_sum          = 0.0f;  // last selected output's logits_sum if want_gpu_argmax
    uint64_t    hits                = 0;     // total (token, expert) hit pairs
    uint64_t    misses              = 0;     // total (token, expert) miss pairs
    uint64_t    unique_hit_experts  = 0;     // unique cached GPU experts evaluated across layers
    uint64_t    unique_miss_experts = 0;     // unique CPU miss experts evaluated across layers
    uint64_t    sync_calls          = 0;
    std::string error;
};

struct HybridSplitStepInput {
    int32_t                   token_id          = 0;
    const int32_t *           prev_tokens       = nullptr; // [ngram_size - 1], oldest-first (-1 missing)
    int32_t                   n_kv              = 0;
    int32_t                   pos_val           = 0;
    int64_t                   kv_slot           = 0;
    int32_t                   rs_read_slot      = 0;
    int64_t                   rs_write_slot     = 0;
    const float *             embd_host_f32     = nullptr; // [n_embd]
    const void *              mask_global       = nullptr;
    size_t                    mask_global_bytes = 0;
    const NativeKvCache *     kv_contig         = nullptr;
    const PagedKvCache *      kv_paged          = nullptr;
    RecurrentStateStore *     recr_store        = nullptr;
    const qsa::QsaKpoolPlan * qsa_plan          = nullptr;
    uint64_t                  step_id           = 0;
    bool                      want_gpu_argmax   = true;
    float *                   logits_host_out   = nullptr;
    std::vector<HybridHiddenCaptureSpec> * hidden_capture = nullptr; // optional general HiddenTapId capture
    const std::atomic<bool> * cancel_flag       = nullptr;
};

struct HybridSplitStepResult {
    bool        ok                  = false;
    bool        aborted             = false;
    bool        state_mutated       = false;
    bool        fallback_monolithic = false;
    int32_t     argmax_token        = -1;
    float       logits_sum          = 0.0f;
    uint64_t    sync_calls          = 0;
    std::string error;
};

// Modular hybrid MoE split-tier decode executor.
// Coordinates:
//   1. Pre-blk.0 PLE row hash + PleStorageTable::prefetch_async_i32()
//   2. blk.0 HyperConn + GDN/QSA + split-tier MoE overlapping Layer-1 PLE SSD reads
//   3. blk.ple_layer_idx wait_and_gather() -> host dequant to F32 -> H2D upload + ple_ngram_conv
//   4. Per-layer ExpertCache GPU-hit / CPU-miss split execution (CPU_REPACK Q4_K safe)
//   5. hc_head mix -> lm_head -> optional GPU argmax + finite guard
class MoESplitHybridExecutor {
public:
    MoESplitHybridExecutor();
    ~MoESplitHybridExecutor();

    MoESplitHybridExecutor(const MoESplitHybridExecutor &) = delete;
    MoESplitHybridExecutor & operator=(const MoESplitHybridExecutor &) = delete;

    static uint64_t estimate_vram_bytes(
        const NativeWeightModel & model,
        int32_t                   max_mask_nkv,
        bool                      use_flash_attn);

    bool init(
        const NativeWeightModel & model,
        ExpertCache *             cache,
        PleStorageTable *         ple_table,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        int32_t                   max_mask_nkv         = 0,
        bool                      qsa_active           = false,
        bool                      qsa_use_li_op        = false,
        bool                      qsa_use_topk_mask_op = false,
        std::string *             err_out              = nullptr);

    void destroy();
    void release_buffers();
    bool reacquire_buffers(std::string * err_out = nullptr);
    bool should_try_reacquire(uint64_t arena_gen, uint64_t glm_epoch = 0) const {
        return initialized_ && !ready_ &&
               (!has_failed_arena_gen_ || failed_arena_gen_ != arena_gen || failed_glm_epoch_ != glm_epoch);
    }
    bool has_buffers() const;

    bool                          ready() const { return ready_; }
    bool                          overlap() const { return overlap_cpu_gpu_; }
    void                          set_overlap(bool v) { overlap_cpu_gpu_ = v; }
    void                          set_time_phases(bool v) { time_phases_ = v; }
    const HybridSplitPlan &       plan() const { return plan_; }
    const HybridSplitDecodeTimers & timers() const { return timers_; }
    const SplitDecodeTimers &     split_timers() const { return split_timers_; }
    void                          reset_timers() { timers_ = HybridSplitDecodeTimers{}; split_timers_ = SplitDecodeTimers{}; }
    ggml_tensor *                 last_logits_tensor() const { return io_logits_; }
    ggml_tensor *                 last_batch_logits_tensor() const;
    int32_t                       max_mask_nkv() const { return max_mask_nkv_; }
    uint64_t                      io_vram_bytes() const;
    uint64_t                      owner_violations() const { return decode_owner_.violations(); }
    void                          set_fail_next_reacquire_for_test(bool v) { fail_next_reacquire_.store(v, std::memory_order_release); }
    bool                          cpu_pin_aliased() const {
        return cpu_pin_alias_buf_ != nullptr && c_moe_in_ != nullptr && c_miss_sum_ != nullptr &&
               c_moe_in_->data == static_cast<void *>(h_moe_in_) &&
               c_miss_sum_->data == static_cast<void *>(h_miss_sum_);
    }
    bool                          pre_moe_graphs_prebound() const { return pre_moe_graphs_prebound_; }
    bool                          static_graphs_prebound() const { return static_graphs_prebound_; }
    bool                          cpu_graphs_prebound() const { return cpu_graphs_prebound_; }

    bool compute_token_ple_rows(
        int32_t                token_id,
        const int32_t *        prev_tokens,
        std::vector<int32_t> & out_rows,
        std::string *          err_out = nullptr) const;

    ggml_tensor * build_layer_attn_stage(
        ggml_context *              ctx,
        ggml_cgraph *               gf,
        int32_t                     layer_idx,
        ggml_tensor *               res_hc,
        ggml_tensor *               ple_emb_raw,
        ggml_tensor *               inp_pos,
        ggml_tensor *               inp_kv_idxs,
        ggml_tensor *               inp_mask,
        ggml_tensor *               inp_rs_read,
        ggml_tensor *               inp_rs_write,
        ggml_tensor *               conv_states,
        ggml_tensor *               ssm_states,
        ggml_tensor *               ple_states,
        ggml_tensor *               k_cache,
        ggml_tensor *               v_cache,
        ggml_tensor *               k_read,
        ggml_tensor *               v_read,
        ggml_tensor *               k_rot,
        ggml_tensor *               v_rot,
        ggml_tensor *               qsa_kpool_slab,
        const qsa::QsaGraphInputs * qsa_inp,
        ggml_tensor *&              out_inject,
        ggml_tensor *&              out_attn_mixed) const;

    ggml_tensor * build_head_stage(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  res_hc,
        bool           want_gpu_argmax,
        ggml_tensor *& out_argmax,
        ggml_tensor *& out_logits_sum,
        ggml_tensor ** out_normed = nullptr) const;

    HybridSplitStepResult run_token(const HybridSplitStepInput & inp);

    // Small-batch (2 <= n_tokens <= 8) ExpertCache-aware single-sequence verify execution.
    // Reuses the same GPU/CPU expert split as run_token(), deduplicating unique cached GPU experts
    // per layer so each hit expert's weights are read once across all batch tokens routed to it.
    HybridSplitBatchResult run_batch(const HybridSplitBatchInput & inp);

private:
    struct Subgraph {
        ggml_context * ctx = nullptr;
        ggml_cgraph *  gf  = nullptr;
    };
    struct HybridBatchScratch;

    bool allocate_staging(std::string * err_out);
    void free_staging();
    void free_batch_scratch();
    bool ensure_capture_io();
    void free_capture_io();
    bool parity_trace_enabled() const;
    int  prepare_tok_capture(const std::vector<HybridHiddenCaptureSpec> * caps, std::string * err_out);
    void snapshot_tok_trace(uint8_t lmode, int32_t n_used);
    void capture_tok_layer_out(int32_t il, std::vector<HybridHiddenCaptureSpec> * caps, uint8_t lmode, int32_t n_used);
    void emit_layer_trace_json(const char * path, int32_t nt, int32_t il, const int32_t * topk, const float * topw, int32_t n_used, const float * lout_f32, size_t lout_elems) const;
    void dump_split_timers_if_env() const;
    void free_nkv_graphs();
    void free_static_subgraphs();
    bool reserve_and_bind_group(
        ggml_gallocr_t                     galloc,
        ggml_backend_buffer_type_t         buft,
        const std::vector<ggml_cgraph *> & graphs,
        size_t &                           out_buf_size,
        bool *                             out_all_prebound = nullptr);
    void emit_io_copy(ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * node, ggml_tensor * io_dst);
    ggml_tensor * build_layer_post_moe(ggml_context * ctx, int32_t il, int mode, bool has_mlp);
    ggml_tensor * build_layer_pre_moe(
        ggml_context *              ctx,
        ggml_cgraph *               gf,
        int32_t                     il,
        ggml_tensor *               h_in,
        int32_t                     n_kv,
        const qsa::QsaKpoolPlan *   qsa_plan,
        const NativeKvCache *       kv_contig,
        const PagedKvCache *        kv_paged,
        RecurrentStateStore *       recr_store);
    bool build_static_subgraphs();
    bool rebuild_nkv_graphs(
        int32_t                   n_kv,
        const qsa::QsaKpoolPlan * qsa_plan,
        const NativeKvCache *     kv_contig,
        const PagedKvCache *      kv_paged,
        RecurrentStateStore *     recr_store);
    bool gather_ram_resident_ple_rows(std::string * err_out);

    const NativeWeightModel * model_               = nullptr;
    ExpertCache *             cache_               = nullptr;
    PleStorageTable *         ple_table_           = nullptr;
    ggml_backend_dev_t        gpu_dev_             = nullptr;
    ggml_backend_t            gpu_backend_         = nullptr;
    ggml_backend_t            cpu_backend_         = nullptr;
    bool                      use_flash_attn_      = true;
    bool                      overlap_cpu_gpu_     = false;
    bool                      time_phases_         = false;
    bool                      qsa_active_          = false;
    bool                      qsa_use_li_op_       = false;
    bool                      qsa_use_topk_mask_op_ = false;
    bool                      initialized_         = false;
    bool                      ready_               = false;
    bool                      has_failed_arena_gen_ = false;
    uint64_t                  failed_arena_gen_    = 0;
    uint64_t                  failed_glm_epoch_    = 0;
    uint64_t                  built_arena_gen_     = 0;
    uint64_t                  built_glm_epoch_     = 0;
    uint64_t                  built_kv_fingerprint_ = 0;
    int32_t                   max_mask_nkv_        = 0;
    int32_t                   qsa_kpool_           = 0;
    int32_t                   qsa_max_n_pool_      = 0;
    int32_t                   qsa_max_n_new_       = 2;
    int32_t                   built_n_kv_          = 0;
    int32_t                   built_qsa_n_pool_    = 0;
    int32_t                   built_qsa_n_new_     = 0;
    const void *              built_kv_tag_        = nullptr;
    const void *              built_recr_tag_      = nullptr;
    int32_t                   n_embd_              = 0;
    int32_t                   n_vocab_             = 0;
    int64_t                   hc_                  = 1;
    HybridSplitPlan           plan_{};
    SingleThreadOwner         decode_owner_;
    std::atomic<bool>         fail_next_reacquire_{false};
    HybridSplitDecodeTimers   timers_{};
    SplitDecodeTimers         split_timers_{};
    double                    pre_only_ema_us_     = 0.0;
    double                    branch_no_cpu_ema_us_ = 0.0;

    // Persistent GPU IO staging.
    ggml_context *            io_ctx_              = nullptr;
    ggml_backend_buffer_t     io_buf_              = nullptr;
    ggml_tensor *             io_hc_state_         = nullptr;
    ggml_tensor *             io_ffn_inject_       = nullptr;
    ggml_tensor *             io_ple_raw_          = nullptr;
    ggml_tensor *             io_d2h_pkt_          = nullptr;
    ggml_tensor *             io_moe_in_           = nullptr;
    ggml_tensor *             io_topk_             = nullptr;
    ggml_tensor *             io_weights_          = nullptr;
    size_t                    d2h_pkt_bytes_       = 0;
    ggml_tensor *             io_mlp_out_          = nullptr;
    ggml_tensor *             io_hit_sum_          = nullptr;
    ggml_tensor *             io_miss_sum_         = nullptr;
    ggml_tensor *             io_pos_              = nullptr;
    ggml_tensor *             io_kv_idx_           = nullptr;
    ggml_tensor *             io_rs_read_          = nullptr;
    ggml_tensor *             io_rs_write_         = nullptr;
    ggml_tensor *             io_mask_             = nullptr;
    ggml_tensor *             io_qsa_pool_cells_   = nullptr;
    ggml_tensor *             io_qsa_pool_idxs_    = nullptr;
    ggml_tensor *             io_qsa_pool_mask_    = nullptr;
    ggml_tensor *             io_qsa_tail_idxs_    = nullptr;
    ggml_tensor *             io_qsa_new_idxs_     = nullptr;
    ggml_tensor *             io_qsa_new_rep_      = nullptr;
    ggml_tensor *             io_qsa_new_pos_      = nullptr;
    ggml_tensor *             io_logits_           = nullptr;
    ggml_tensor *             io_argmax_           = nullptr;
    ggml_tensor *             io_logits_sum_       = nullptr;
    std::vector<ggml_tensor *> io_hit_pkt_;
    std::vector<size_t>        hit_pkt_bytes_;
    std::vector<ggml_tensor *> io_hit_slots_;
    std::vector<ggml_tensor *> io_hit_weights_;
    size_t                     hit_slots_stride_b_ = 0;

    // Pinned host staging.
    ggml_backend_buffer_t     pin_buf_             = nullptr;
    uint8_t *                 pin_base_            = nullptr;
    std::vector<uint8_t>      pin_fallback_;
    float *                   h_hc_init_           = nullptr;
    uint8_t *                 h_d2h_pkt_           = nullptr;
    float *                   h_moe_in_            = nullptr;
    int32_t *                 h_topk_              = nullptr;
    float *                   h_weights_           = nullptr;
    uint8_t *                 h_hit_pkt_           = nullptr;
    int32_t *                 h_hit_slots_         = nullptr;
    float *                   h_hit_weights_       = nullptr;
    float *                   h_miss_sum_          = nullptr;
    int32_t *                 h_pos_               = nullptr;
    int64_t *                 h_kv_idx_            = nullptr;
    int32_t *                 h_rs_read_           = nullptr;
    int64_t *                 h_rs_write_          = nullptr;
    int32_t *                 h_argmax_            = nullptr;
    float *                   h_logits_sum_        = nullptr;
    std::vector<uint8_t>      ple_raw_host_;
    std::vector<float>        ple_f32_host_;
    std::vector<int32_t>      ple_rows_scratch_;

    // CPU-side IO context for cpu_miss[il][m].
    ggml_context *            cpu_io_ctx_          = nullptr;
    ggml_backend_buffer_t     cpu_io_buf_          = nullptr;
    ggml_backend_buffer_t     cpu_pin_alias_buf_   = nullptr;
    ggml_tensor *             c_moe_in_            = nullptr;
    ggml_tensor *             c_miss_sum_          = nullptr;
    std::vector<ggml_tensor *> c_miss_ids_;
    std::vector<ggml_tensor *> c_miss_weights_;

    // Transient allocators & subgraphs.
    ggml_gallocr_t            pre_moe_galloc_          = nullptr;
    ggml_gallocr_t            static_gpu_galloc_       = nullptr;
    ggml_gallocr_t            cpu_galloc_              = nullptr;
    size_t                    pre_moe_buf_size_        = 0;
    size_t                    static_gpu_buf_size_     = 0;
    bool                      pre_moe_graphs_prebound_ = false;
    bool                      static_graphs_prebound_  = false;
    bool                      cpu_graphs_prebound_     = false;

    Subgraph                              pre_0_{};
    std::vector<std::vector<Subgraph>>    post_pre_;
    std::vector<std::vector<Subgraph>>    branch_;
    std::vector<uint8_t>                  layer_has_shared_ffn_;
    std::vector<uint8_t>                  layer_is_dense_;
    std::vector<uint8_t>                  layer_mode_; // 0=Dense, 1=CachedMoe, 2=GpuDirectMoe, 3=CpuFallbackMoe
    std::vector<int32_t>                  layer_group_id_;
    std::vector<Subgraph>                 hit_experts_;
    std::vector<std::vector<Subgraph>>    hit_experts_g_;
    std::vector<std::vector<Subgraph>>    cpu_miss_;
    Subgraph                              post_lm_[3]{};
    std::unique_ptr<HybridBatchScratch>   batch_scratch_;
    ggml_context *                        cap_io_ctx_     = nullptr;
    ggml_backend_buffer_t                 cap_io_buf_     = nullptr;
    ggml_tensor *                         io_layer_out_   = nullptr;
    ggml_tensor *                         io_normed_out_  = nullptr;
    std::vector<float>                    h_cap_lout_;
    std::vector<float>                    h_cap_norm_;
    int32_t                               cap_trace_topk_[32]{};
    float                                 cap_trace_topw_[32]{};
    std::vector<uint8_t>                  last_mask_shadow_;
    mutable ZwaanPolicySnapshot           policy_snap_{};
};

} // namespace zwaan::native
