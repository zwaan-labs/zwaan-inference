#pragma once
// Zwaan Native Embedded MTP / NextN Speculative Draft Executor (C3c).
//
// Zero llama.cpp dependencies (pure libggml + NativeGgufModel + ZwaanBufferPool).
// Supports:
//   - SharedHead (deepseek2, glm4, qwen35, mimo2, bailingmoe2, bailingmoe3, cohere2moe)
//   - Qwen4HyperConn (qwen4exp un-collapsed res_hc tap + nextn.hc_head_*)
// Strict invariants:
//   - Executes ONLY blk.{trunk_layers..block_count-1}; never executes MTP layers as trunk.
//   - Uses dedicated MTP-owned per-(seq_id, offset) KV slabs (never mutates trunk KV/recurrent state).
//   - Binds embedded MTP tensors zero-copy from NativeGgufModel mmap on CPU (mtp_vram_bytes == 0
//     when host-streaming), so blk.40 MoE MTP weights never steal trunk ExpertCache VRAM slots.
//   - Allocates reusable execution scratch from caller-owned ZwaanBufferPool (TempExecHost).

#include "zwaan_arch_desc.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native::spec {

enum class MtpLayoutKind : uint8_t {
    Unknown        = 0,
    SharedHead     = 1,
    Qwen4HyperConn = 2,
};

enum class MtpStatus : int32_t {
    Ok                = 0,
    InvalidArgument   = 1,
    Unsupported       = 2,
    AdmissionRejected = 3,
    OutOfMemory       = 4,
    InternalError     = 5,
};

inline const char * mtp_layout_kind_name(MtpLayoutKind kind) {
    switch (kind) {
        case MtpLayoutKind::SharedHead:     return "shared_head";
        case MtpLayoutKind::Qwen4HyperConn: return "qwen4_hyper_conn";
        case MtpLayoutKind::Unknown:        break;
    }
    return "unknown";
}

inline const char * mtp_status_name(MtpStatus st) {
    switch (st) {
        case MtpStatus::Ok:                return "ok";
        case MtpStatus::InvalidArgument:   return "invalid_argument";
        case MtpStatus::Unsupported:       return "unsupported";
        case MtpStatus::AdmissionRejected: return "admission_rejected";
        case MtpStatus::OutOfMemory:       return "out_of_memory";
        case MtpStatus::InternalError:     return "internal_error";
    }
    return "unknown";
}

struct MtpConfig {
    int32_t  n_ctx                   = 512;
    int32_t  n_seq_max               = 1;
    int32_t  n_threads               = 2;
    uint64_t max_mtp_ram_bytes       = 0;    // 0 = unlimited; caps owned KV + scratch pool bytes
    uint64_t max_mtp_vram_bytes      = 0;    // 0 = CPU zero-copy host-streaming
    bool     keep_moe_host_streaming = true; // keep embedded MoE MTP weights off GPU ExpertCache
};

struct MtpModelInfo {
    MtpLayoutKind layout_kind        = MtpLayoutKind::Unknown;
    std::string   arch_name;
    int32_t       trunk_layers       = 0;
    int32_t       n_nextn_layers     = 0;
    int32_t       n_embd             = 0;
    int32_t       hc_count           = 0;
    int32_t       n_vocab            = 0;
    int32_t       n_head             = 0;
    int32_t       n_head_kv          = 0;
    int32_t       head_dim           = 0;
    int32_t       n_ff               = 0;
    bool          has_moe_mtp        = false;
    uint64_t      mtp_weight_bytes   = 0; // total file-backed mmap bytes wrapped for MTP layers
    uint64_t      mtp_ram_bytes      = 0; // owned KV + scratch pool bytes (excludes mmap weights)
    uint64_t      mtp_vram_bytes     = 0; // always 0 when host-streaming
    uint64_t      kv_bytes           = 0;
    uint64_t      scratch_pool_bytes = 0;
    uint64_t      last_draft_us      = 0;
};

class NativeMtpExecutor {
public:
    NativeMtpExecutor() = default;
    ~NativeMtpExecutor();

    NativeMtpExecutor(const NativeMtpExecutor &) = delete;
    NativeMtpExecutor & operator=(const NativeMtpExecutor &) = delete;

    // `gguf` and `pool` must outlive the returned NativeMtpExecutor.
    static MtpStatus load(
        const NativeGgufModel &              gguf,
        const ModelArchDesc &                trunk_arch,
        const MtpConfig &                    cfg,
        ZwaanBufferPool &                    pool,
        std::unique_ptr<NativeMtpExecutor> & out,
        std::string &                        err_out);

    const MtpModelInfo & info() const { return info_; }
    const MtpConfig &    config() const { return cfg_; }

    // Execute one NextN block `il = trunk_layers + offset` over `n_tokens`.
    // - SharedHead expects `inp_h` shaped [n_embd, n_tokens] (h_dim == n_embd).
    // - Qwen4HyperConn expects un-collapsed `res_hc` shaped [n_embd * hc_count, n_tokens].
    // - Either or both `out_logits` ([n_vocab * n_tokens]) and `out_h_next` ([h_dim * n_tokens]) may be requested.
    MtpStatus draft_step(
        int32_t         seq_id,
        int32_t         offset,
        const int32_t * tokens,
        const int32_t * positions,
        int32_t         n_tokens,
        const float *   inp_h,
        int32_t         h_dim,
        float *         out_logits,
        size_t          out_logits_len,
        float *         out_h_next,
        size_t          out_h_next_len,
        std::string &   err_out);

    // Greedily chain offsets `0 .. min(max_k, n_nextn_layers) - 1` starting from `(start_tok, cur_pos, inp_h)`.
    MtpStatus draft_chain(
        int32_t                seq_id,
        int32_t                start_tok,
        int32_t                cur_pos,
        const float *          inp_h,
        int32_t                h_dim,
        int32_t                max_k,
        std::vector<int32_t> & out_tokens,
        std::string &          err_out);

    // Trim MTP-owned KV watermarks so valid positions are strictly `[0, n_past)`.
    MtpStatus rollback_seq(int32_t seq_id, int32_t n_past);
    void      reset_seq(int32_t seq_id);
    int32_t   seq_pos_max(int32_t seq_id) const;

private:
    struct MtpLayer {
        int32_t       layer_idx        = -1;
        bool          gated_q_proj     = false;
        ggml_tensor * enorm            = nullptr;
        ggml_tensor * hnorm            = nullptr;
        ggml_tensor * eh_proj          = nullptr;
        ggml_tensor * embed_tokens     = nullptr;
        ggml_tensor * shared_head_norm = nullptr;
        ggml_tensor * shared_head_head = nullptr;
        ggml_tensor * layer_out_norm   = nullptr;
        ggml_tensor * hc_head_norm     = nullptr;
        ggml_tensor * hc_head_down     = nullptr;
        ggml_tensor * hc_head_up       = nullptr;
        LayerWeights  block            = {};
        ggml_tensor * k_slab           = nullptr; // [n_embd_k_gqa, n_ctx * n_seq_max] F32
        ggml_tensor * v_slab           = nullptr; // [n_embd_v_gqa, n_ctx * n_seq_max] F32
    };

    MtpConfig                                cfg_{};
    ModelArchDesc                            trunk_arch_{};
    MtpModelInfo                             info_{};
    ZwaanBufferPool *                        pool_         = nullptr;
    ggml_backend_t                           cpu_be_       = nullptr;
    ggml_backend_buffer_type_t               cpu_buft_     = nullptr;
    ggml_context *                           meta_ctx_     = nullptr;
    std::vector<ggml_backend_buffer_t>       weight_wrappers_;
    std::vector<BufferHandle>                kv_handles_;
    std::vector<MtpLayer>                    layers_;
    std::vector<std::vector<int32_t>>        seq_pos_max_; // [n_seq_max][n_nextn_layers]
    ggml_tensor *                            fallback_tok_embd_    = nullptr;
    ggml_tensor *                            fallback_output_norm_ = nullptr;
    ggml_tensor *                            fallback_output_      = nullptr;
    int64_t                                  hd_k_                 = 0;
    int64_t                                  hd_v_                 = 0;
    int64_t                                  n_embd_k_gqa_         = 0;
    int64_t                                  n_embd_v_gqa_         = 0;
    size_t                                   base_scratch_bytes_   = 0;
};

} // namespace zwaan::native::spec
