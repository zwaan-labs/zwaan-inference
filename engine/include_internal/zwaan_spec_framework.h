#pragma once
// Zwaan General Adaptive Speculative Execution Framework (Z10-Final Phase C, Track C2).
// Pure libggml internal interfaces (zero libllama / libgomp / libpython dependencies).
// Composes Prompt-Lookup N-gram, Native MTP/NextN (via factory hook), EAGLE-3,
// Gemma-4 Assistant, and DFlash2 under one capability-aware admission & control contract.

#include "zwaan_admission.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_spec.h"
#include "zwaan_spec_runner.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {
class NativeGgufModel;
class Qwen2Runner;
}

namespace zwaan::native::spec {

enum class SpecMethodId : uint8_t {
    None            = ZWAAN_SPEC_METHOD_NONE,
    Ngram           = ZWAAN_SPEC_METHOD_NGRAM,
    NativeMtp       = ZWAAN_SPEC_METHOD_NATIVE_MTP,
    Eagle3          = ZWAAN_SPEC_METHOD_EAGLE3,
    Gemma4Assistant = ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT,
    DFlash2         = ZWAAN_SPEC_METHOD_DFLASH2,
};

constexpr size_t kSpecMethodCount = 6u;

inline const char * spec_method_name(SpecMethodId id) {
    switch (id) {
        case SpecMethodId::None:            return "none";
        case SpecMethodId::Ngram:           return "ngram";
        case SpecMethodId::NativeMtp:       return "native_mtp";
        case SpecMethodId::Eagle3:          return "eagle3";
        case SpecMethodId::Gemma4Assistant: return "gemma4_assistant";
        case SpecMethodId::DFlash2:         return "dflash2";
    }
    return "unknown";
}

enum class SpecTapKind : uint8_t {
    None              = 0,
    ResultNorm        = 1,
    LayerOut          = 2,
    PreNormFinal      = 3,
    HyperConnResidual = 4,
};

enum class SpecDeviceAffinity : uint8_t {
    Cpu         = 0,
    Gpu         = 1,
    MatchTarget = 2,
};

struct SpecCapabilities {
    SpecMethodId         method                    = SpecMethodId::None;
    SpecTapKind          tap_kind                  = SpecTapKind::None;
    SpecDeviceAffinity   device_affinity           = SpecDeviceAffinity::Cpu;
    bool                 requires_hidden_capture   = false;
    bool                 supports_recurrent_target = false;
    bool                 requires_own_kv           = false;
    bool                 has_d2t                   = false;
    bool                 has_pairwise_selector     = false;
    int32_t              parallel_block_size       = 1;
    std::vector<int32_t> tap_layer_ids;
    uint64_t             estimated_weight_bytes    = 0;
    uint64_t             estimated_kv_bytes        = 0;
    uint64_t             estimated_scratch_bytes   = 0;
    bool                 admitted                  = false;
    std::string          reject_reason;
};

struct SpecAdmissionResult {
    bool        admitted = false;
    std::string reason;
};

struct StepCostTelemetry {
    uint64_t draft_us    = 0;
    uint64_t verify_us   = 0;
    uint64_t rollback_us = 0;
    uint64_t xfer_us     = 0;
    uint64_t sched_us    = 0;
    uint64_t total_us() const { return draft_us + verify_us + rollback_us + xfer_us + sched_us; }
};

class ISpecDrafter {
public:
    virtual ~ISpecDrafter() = default;

    virtual const SpecCapabilities & capabilities() const = 0;
    virtual SpecAdmissionResult admit(
        const ZwaanResourceBudget &     budget,
        const ZwaanHostMemorySnapshot & host_mem,
        size_t                          free_vram_bytes,
        size_t                          total_vram_bytes) const = 0;

    virtual SpecStatus on_target_commit(
        int32_t         seq_id,
        const int32_t * tokens,
        const int32_t * positions,
        size_t          n_tokens,
        const float *   target_hidden,
        size_t          target_hidden_width,
        std::string &   err_out) = 0;

    virtual SpecStatus propose(
        int32_t                      seq_id,
        const std::vector<int32_t> & history,
        int32_t                      next_tok,
        int32_t                      cur_pos,
        size_t                       max_k,
        std::vector<int32_t> &       out_draft,
        std::string &                err_out) = 0;

    virtual SpecStatus rollback(int32_t seq_id, int32_t n_past, std::string & err_out) = 0;
    virtual void       reset_seq(int32_t seq_id) = 0;
    virtual uint64_t   last_draft_us() const = 0;
    virtual uint64_t   last_xfer_us() const { return 0; }
    virtual BufferPoolStats pool_stats() const { return {}; }
};

using MtpDrafterFactoryFn = std::function<std::unique_ptr<ISpecDrafter>(
    Qwen2Runner * target, const SpecConfig & cfg, std::string & err_out)>;

struct AdaptiveSpecConfig {
    uint32_t mode              = ZWAAN_SPEC_MODE_OFF;
    uint32_t forced_method     = ZWAAN_SPEC_METHOD_NONE;
    uint32_t disabled_mask     = 0;
    int32_t  max_draft_tokens  = 4;
    int32_t  hysteresis_pct    = 5;
    int32_t  regression_pct    = 3;
    int32_t  compose_gain_pct  = 3;
    uint32_t window_tokens     = 12;
    uint32_t window_confirm    = 2;
    uint32_t explore_interval  = 16;
    uint32_t fallback_cooldown = 64;
    uint32_t warmup_steps      = 3;
    double   ema_alpha         = 0.2;
    bool     allow_composition = false;
};

struct AdaptiveDecision {
    SpecMethodId method  = SpecMethodId::None;
    int32_t      k       = 0;
    bool         compose_ngram_first = false;
};

// Pure deterministic policy optimizing committed output tokens/s (not acceptance rate).
class AdaptiveSpecController {
public:
    explicit AdaptiveSpecController(AdaptiveSpecConfig cfg = {});

    void set_admitted_methods(const std::vector<SpecMethodId> & methods);
    void set_method_enabled(SpecMethodId id, bool enabled);
    void disable_method_on_error(SpecMethodId id);
    bool is_allowed(SpecMethodId m) const;
    AdaptiveDecision choose(int32_t remaining_tokens, int32_t max_k_cap);

    void on_native_step(uint64_t emitted_tokens, uint64_t wall_us);
    void on_spec_step(
        SpecMethodId              method,
        int32_t                   k,
        uint64_t                  accepted_tokens,
        uint64_t                  proposed_tokens,
        const StepCostTelemetry & cost,
        bool                      from_composition = false);

    double native_baseline_tok_s() const { return native_baseline_tps_; }
    double bucket_ema_tok_s(SpecMethodId method, int32_t k) const;
    uint64_t method_switches() const { return method_switches_; }
    uint64_t fallback_events() const { return fallback_events_; }
    bool     in_fallback_cooldown() const { return cooldown_remaining_ > 0; }
    bool     composition_active() const { return composition_active_; }
    SpecMethodId active_method() const { return active_method_; }
    int32_t      active_k() const { return active_k_; }
    void     reset_runtime();

private:
    struct BucketKey {
        uint8_t method = 0;
        int32_t k      = 0;
        bool operator==(const BucketKey & o) const { return method == o.method && k == o.k; }
    };
    struct BucketKeyHash {
        size_t operator()(const BucketKey & b) const {
            return (static_cast<size_t>(b.method) << 16) ^ static_cast<size_t>(b.k * 2654435761u);
        }
    };
    struct BucketStats {
        double   ema_tok_s  = 0.0;
        uint64_t steps      = 0;
        uint64_t accepted   = 0;
        uint64_t proposed   = 0;
    };

    void maybe_advance_window(uint64_t emitted, uint64_t step_us, bool is_composed, bool is_spec);

    AdaptiveSpecConfig cfg_{};
    std::vector<SpecMethodId> admitted_;
    std::unordered_map<BucketKey, BucketStats, BucketKeyHash> buckets_;
    BucketStats comp_stats_{};

    SpecMethodId active_method_ = SpecMethodId::None;
    int32_t      active_k_      = 0;
    double       native_baseline_tps_ = 0.0;
    uint64_t     native_steps_  = 0;

    uint64_t     win_tokens_        = 0;
    uint64_t     win_us_            = 0;
    uint32_t     regress_wins_      = 0;
    uint32_t     switch_wins_       = 0;
    uint32_t     comp_wins_         = 0;
    uint32_t     comp_drop_wins_    = 0;
    SpecMethodId pending_method_    = SpecMethodId::None;
    int32_t      pending_k_         = 0;
    uint32_t     cooldown_remaining_ = 0;
    uint32_t     tokens_since_explore_ = 0;
    bool         composition_active_ = false;
    uint64_t     method_switches_   = 0;
    uint64_t     fallback_events_   = 0;
};

// Shared admission helper mapping draft bytes into ZwaanResourceBudget.
// Upstream llama.cpp (1579b02) captures res->t_layer_inp[il] at layer il entry:
// il == 0 -> HiddenTapId::InputEmbd (-4); il > 0 -> l_out-(il - 1).
inline int32_t resolve_layer_inp_tap_id(int32_t upstream_layer_id) {
    return (upstream_layer_id == 0) ? -4 : (upstream_layer_id - 1);
}

SpecAdmissionResult check_draft_budget_admission(
    const SpecCapabilities &        caps,
    size_t                          max_extra_vram_bytes,
    size_t                          max_extra_ram_bytes,
    const ZwaanHostMemorySnapshot & host_mem,
    size_t                          free_vram_bytes,
    size_t                          total_vram_bytes);

// Concrete drafter factories.
std::unique_ptr<ISpecDrafter> make_ngram_drafter(int32_t max_draft_tokens = 4);
std::unique_ptr<ISpecDrafter> make_sidecar_drafter(std::unique_ptr<SpecDraftRunner> runner);

// DFlash2 loader & drafter (pure libggml, zero libllama).
struct DFlash2Config {
    int32_t n_ctx                = 512;
    int32_t n_seq_max            = 1;
    int32_t n_threads            = 2;
    size_t  max_draft_vram_bytes = 0;
    size_t  max_draft_ram_bytes  = 0;
};

struct DFlash2Info {
    int32_t              n_embd            = 0;
    int32_t              n_vocab           = 0;
    int32_t              n_draft_vocab     = 0;
    int32_t              n_layers          = 0;
    int32_t              n_head            = 0;
    int32_t              n_head_kv         = 0;
    int32_t              head_dim          = 0;
    int32_t              n_ff              = 0;
    int32_t              block_size        = 0;
    int32_t              conv_kernel_size  = 0;
    int32_t              conv_group_size   = 0;
    int32_t              selector_rank     = 0;
    int32_t              selector_top_k    = 0;
    int32_t              mask_token_id     = -1;
    bool                 causal            = true;
    int32_t              sliding_window    = 0;
    int32_t              rope_sections[4]  = {0, 0, 0, 0};
    bool                 softcap_post      = false;
    bool                 has_own_tok_embd  = false;
    bool                 has_own_output    = false;
    bool                 has_d2t           = false;
    float                rms_eps           = 1e-5f;
    float                rope_freq_base    = 10000.0f;
    float                embd_scale        = 0.0f;
    float                attn_scale        = 0.0f;
    float                logit_scale       = 0.0f;
    float                logit_softcap     = 0.0f;
    int32_t              hidden_act        = 0; // 0=silu, 1=gelu
    uint64_t             weight_bytes      = 0;
    uint64_t             kv_bytes          = 0;
    uint64_t             scratch_bytes     = 0;
    std::vector<int32_t> target_layers;
    std::vector<uint8_t> is_swa_layer;
};

// Inspect DFlash2 GGUF header without loading tensor payloads.
SpecStatus inspect_dflash2_header(
    const NativeGgufModel & g,
    DFlash2Info &           out_info,
    std::string &           err_out);

SpecStatus make_dflash2_drafter(
    const std::string &             gguf_path,
    const DFlash2Config &           cfg,
    const ggml_tensor *             target_tok_embd,
    const ggml_tensor *             target_output,
    std::unique_ptr<ISpecDrafter> & out_drafter,
    std::string &                   err_out);

// Exposed for direct parity verification in test_zwaan_spec_dflash2.
std::vector<int32_t> dflash2_dp_path_walk(
    int32_t       block_size,
    int32_t       top_k,
    const float * cand_ids_f32, // [block_size * top_k]
    const float * pair_scores); // [block_size * top_k * top_k] (row 0 unused)

class SpecCapabilityRegistry {
public:
    static void set_mtp_factory(MtpDrafterFactoryFn factory);
    static SpecStatus probe(
        zwaan_context_t *               ctx,
        const char *                    draft_gguf_path,
        size_t                          max_extra_vram_bytes,
        size_t                          max_extra_ram_bytes,
        std::vector<SpecCapabilities> & out_caps,
        std::string &                   err_out);
    static MtpDrafterFactoryFn mtp_factory();
};

class SpecSession {
public:
    SpecSession() = default;
    ~SpecSession();

    SpecSession(const SpecSession &) = delete;
    SpecSession & operator=(const SpecSession &) = delete;

    static SpecStatus create(
        zwaan_context_t *                   ctx,
        const char *                        draft_gguf_path,
        const zwaan_spec_session_params_t & params,
        std::unique_ptr<SpecSession> &      out_session,
        std::string &                       err_out);

    zwaan_status_t generate(
        zwaan_seq_id_t               seq_id,
        const zwaan_token_t *        prompt_tokens,
        size_t                       n_prompt,
        size_t                       max_new_tokens,
        const zwaan_token_t *        stop_tokens,
        size_t                       n_stop_tokens,
        zwaan_token_t *              out_tokens,
        size_t                       out_tokens_cap,
        size_t *                     out_n_generated,
        zwaan_spec_session_stats_t * out_stats,
        std::string &                err_out);

    void get_stats(zwaan_spec_session_stats_t & out_stats) const;

private:
    zwaan_context_t *              ctx_ = nullptr;
    zwaan_spec_session_params_t    params_{};
    AdaptiveSpecController         controller_;
    std::vector<std::unique_ptr<ISpecDrafter>> drafters_;
    zwaan_spec_session_stats_t     stats_{};

    ISpecDrafter * find_drafter(SpecMethodId id) const;
};

} // namespace zwaan::native::spec
