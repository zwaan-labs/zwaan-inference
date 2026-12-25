#pragma once
// Zwaan Modular Hybrid MoE Split-Tier Decode Executor (Z6.5).
//
// Zero llama.cpp dependencies (pure libggml compute + existing hybrid/qsa/ops primitives).
// Designed cleanly for hybrid MoE architectures such as Qwen4Exp (30 GDN recurrent layers +
// 10 QSA sparse attention layers + HyperConn hc_mix/hc_combine + blk.1 storage-backed PLE +
// Q4_K ExpertCache split-tier hit/miss decode), without touching zwaan_moe_split_exec.* or
// zwaan_qwen2_* until Z6.3+Z6.4 merge onto main.
//
// All architecture checks are capability-driven from ModelArchDesc (zero hardcoded model names).

#include "zwaan_arch_desc.h"
#include "zwaan_expert_cache.h"
#include "zwaan_kv_cache.h"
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
    const std::atomic<bool> * cancel_flag       = nullptr;
};

struct HybridSplitStepResult {
    bool        ok                  = false;
    bool        aborted             = false;
    bool        state_mutated       = false;
    bool        fallback_monolithic = false;
    int32_t     argmax_token        = -1;
    float       logits_sum          = 0.0f;
    std::string error;
};

// Modular hybrid MoE split-tier decode executor ready for post-Z6.3/Z6.4 runner wiring.
// Coordinates:
//   1. Pre-blk.0 PLE row hash + PleStorageTable::prefetch_async()
//   2. blk.0 HyperConn + GDN/QSA + split-tier MoE overlapping Layer-1 PLE SSD reads
//   3. blk.ple_layer_idx wait_and_gather() -> compact [head_dim, n_heads] quantized upload -> ple_ngram_conv
//   4. Per-layer ExpertCache GPU-hit / CPU-miss split execution
//   5. hc_head mix -> lm_head -> optional GPU argmax + sum
class MoESplitHybridExecutor {
public:
    MoESplitHybridExecutor() = default;
    ~MoESplitHybridExecutor();

    MoESplitHybridExecutor(const MoESplitHybridExecutor &) = delete;
    MoESplitHybridExecutor & operator=(const MoESplitHybridExecutor &) = delete;

    bool init(
        const NativeWeightModel & model,
        ExpertCache *             cache,
        PleStorageTable *         ple_table,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_backend,
        ggml_backend_t            cpu_backend,
        bool                      use_flash_attn,
        bool                      overlap_cpu_gpu,
        std::string *             err_out = nullptr);

    void destroy();

    bool                          ready() const { return ready_; }
    bool                          overlap() const { return overlap_cpu_gpu_; }
    void                          set_overlap(bool v) { overlap_cpu_gpu_ = v; }
    const HybridSplitPlan &       plan() const { return plan_; }
    const HybridSplitDecodeTimers & timers() const { return timers_; }
    void                          reset_timers() { timers_ = HybridSplitDecodeTimers{}; }
    uint64_t                      io_vram_bytes() const;
    uint64_t                      owner_violations() const { return decode_owner_.violations(); }

    // Computes exact Qwen4-style PLE n-gram row indices for one decode token.
    bool compute_token_ple_rows(
        int32_t                token_id,
        const int32_t *        prev_tokens,
        std::vector<int32_t> & out_rows,
        std::string *          err_out = nullptr) const;

    // Builds the reusable per-layer attention/GDN + HyperConn + optional PLE-conv subgraph
    // (exposes clean seam for post-Z6.3 runner integration and standalone graph verification).
    ggml_tensor * build_layer_attn_stage(
        ggml_context *         ctx,
        ggml_cgraph *          gf,
        int32_t                layer_idx,
        ggml_tensor *          res_hc,
        ggml_tensor *          ple_emb_raw,
        ggml_tensor *          inp_pos,
        ggml_tensor *          inp_kv_idxs,
        ggml_tensor *          inp_mask,
        ggml_tensor *          inp_rs_read,
        ggml_tensor *          inp_rs_write,
        ggml_tensor *          conv_states,
        ggml_tensor *          ssm_states,
        ggml_tensor *          ple_states,
        ggml_tensor *          k_cache,
        ggml_tensor *          v_cache,
        ggml_tensor *          k_read,
        ggml_tensor *          v_read,
        ggml_tensor *          k_rot,
        ggml_tensor *          v_rot,
        ggml_tensor *          qsa_kpool_slab,
        const qsa::QsaGraphInputs * qsa_inp,
        ggml_tensor * &        out_inject,
        ggml_tensor * &        out_attn_mixed) const;

    // Builds the HyperConn head mix + lm_head (+ optional argmax/sum) subgraph.
    ggml_tensor * build_head_stage(
        ggml_context * ctx,
        ggml_cgraph *  gf,
        ggml_tensor *  res_hc,
        bool           want_gpu_argmax,
        ggml_tensor *& out_argmax,
        ggml_tensor *& out_logits_sum) const;

    // Orchestrates one hybrid MoE split-tier decode step (fails closed with fallback_monolithic=true
    // before any state mutation if required runtime bindings are missing or unsupported).
    HybridSplitStepResult run_token(const HybridSplitStepInput & inp);

private:
    bool allocate_staging(std::string * err_out);
    void free_staging();

    const NativeWeightModel * model_           = nullptr;
    ExpertCache *             cache_           = nullptr;
    PleStorageTable *         ple_table_       = nullptr;
    ggml_backend_dev_t        gpu_dev_         = nullptr;
    ggml_backend_t            gpu_backend_     = nullptr;
    ggml_backend_t            cpu_backend_     = nullptr;
    bool                      use_flash_attn_  = true;
    bool                      overlap_cpu_gpu_ = false;
    bool                      ready_           = false;
    HybridSplitPlan           plan_{};
    SingleThreadOwner         decode_owner_;
    HybridSplitDecodeTimers   timers_{};

    // Compact per-token PLE staging buffer (e.g. 1,152 B for Qwen4-35B-A3B).
    std::vector<uint8_t>      ple_raw_host_;
    std::vector<int32_t>      ple_rows_scratch_;
    ggml_context *            io_ctx_          = nullptr;
    ggml_backend_buffer_t     io_buf_          = nullptr;
    ggml_tensor *             io_ple_raw_      = nullptr; // [head_dim, n_heads] exact quantized type
    ggml_tensor *             io_hc_state_     = nullptr; // [n_embd, hc, 1] F32
    ggml_tensor *             io_pos_          = nullptr;
    ggml_tensor *             io_kv_idx_       = nullptr;
    ggml_tensor *             io_rs_read_      = nullptr;
    ggml_tensor *             io_rs_write_     = nullptr;
};

} // namespace zwaan::native
