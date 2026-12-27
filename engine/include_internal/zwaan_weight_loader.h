#pragma once
// Zwaan Native Weight Materializer (G3.2).
//
// Zero llama.cpp dependencies.
// Binds validated NativeGgufModel tensors directly onto GGML tensor headers owned by
// ModelWeightStore (immutable shared model weights) + ResidencyController:
//   - CPU weights: TRUE zero-copy pointer binding into NativeGgufModel's lazy mmap via
//     ggml_backend_cpu_buffer_from_ptr (zero memcpy, verifiable pointer equality).
//   - GPU weights: packed into ModelWeightStore::allocate_weight_buffer(ModelWeightGpu)
//     respecting ggml_backend_buft_get_alloc_size() + alignment, with pre-alloc VRAM
//     admission check, deterministic rollback on failure, and host page-cache reclaim.
//   - Mixed quantization: preserves every tensor's exact GGUF dtype (never upcasts to F16).

#include "zwaan_arch_desc.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_native_q40.h"
// [Z10F-C2-NATIVE-BEGIN]
#include "zwaan_native_q4k.h"
// [Z10F-C2-NATIVE-END]
#include "zwaan_residency.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native {

struct Z10fHybridExtraWeights;
// [Z10F-W4-DENSE-BEGIN]
struct Z10fW4Weights;
// [Z10F-W4-DENSE-END]

struct Qwen2LayerWeights {
    ggml_tensor * attn_norm          = nullptr;
    ggml_tensor * attn_norm_b        = nullptr;
    ggml_tensor * attn_q_norm        = nullptr;
    ggml_tensor * attn_k_norm        = nullptr;
    ggml_tensor * attn_post_norm     = nullptr;
// [Z10F-DENSE-BEGIN]
    ggml_tensor * attn_norm_2        = nullptr;
    ggml_tensor * attn_norm_2_b      = nullptr;
    ggml_tensor * attn_q_norm_b      = nullptr;
    ggml_tensor * attn_k_norm_b      = nullptr;
    ggml_tensor * ffn_norm_exps      = nullptr;
// [Z10F-DENSE-END]
    ggml_tensor * wqkv_dense         = nullptr; // fused attn_qkv.weight (phi3/phimoe/mistral3/openai-moe)
    ggml_tensor * bqkv_dense         = nullptr;
    ggml_tensor * wq                 = nullptr;
    ggml_tensor * bq                 = nullptr;
    ggml_tensor * wk                 = nullptr;
    ggml_tensor * bk                 = nullptr;
    ggml_tensor * wv                 = nullptr;
    ggml_tensor * bv                 = nullptr;
    ggml_tensor * wo                 = nullptr;
    ggml_tensor * bo                 = nullptr;
    ggml_tensor * attn_sinks         = nullptr; // openai-moe learned attention sinks [n_head]
    // MLA tensors (deepseek2)
    ggml_tensor * wq_a               = nullptr;
    ggml_tensor * wq_a_norm          = nullptr;
    ggml_tensor * wq_b               = nullptr;
    ggml_tensor * wkv_a_mqa          = nullptr;
    ggml_tensor * wkv_a_norm         = nullptr;
    ggml_tensor * wk_b               = nullptr;
    ggml_tensor * wv_b               = nullptr;
// [Z10F-C2-DENSE-BEGIN]
    ggml_tensor * wkv_b              = nullptr; // minicpm3 non-absorbed attn_kv_b.weight
// [Z10F-C2-DENSE-END]
    ggml_tensor * ffn_norm           = nullptr;
    ggml_tensor * ffn_norm_b         = nullptr;
    ggml_tensor * ffn_post_norm      = nullptr;
    ggml_tensor * ffn_gate           = nullptr;
    ggml_tensor * ffn_gate_b         = nullptr;
    ggml_tensor * ffn_up             = nullptr;
    ggml_tensor * ffn_up_b           = nullptr;
    ggml_tensor * ffn_down           = nullptr;
    ggml_tensor * ffn_down_b         = nullptr;
    ggml_tensor * rope_freqs          = nullptr;
    ggml_tensor * rope_long           = nullptr;
    ggml_tensor * rope_short          = nullptr;
    ggml_tensor * layer_out_scale     = nullptr;
    ggml_tensor * per_layer_inp_gate  = nullptr;
    ggml_tensor * per_layer_proj      = nullptr;
    ggml_tensor * per_layer_post_norm = nullptr;
    // MoE tensors (nullptr on dense layers)
    ggml_tensor * ffn_gate_inp       = nullptr;
    ggml_tensor * ffn_gate_inp_b     = nullptr;
    ggml_tensor * ffn_exp_probs_b    = nullptr; // DeepSeek V3 selection bias [n_expert]
    ggml_tensor * ffn_gate_inp_s     = nullptr; // Gemma 4 MoE router input scale
    ggml_tensor * ffn_gate_exps      = nullptr;
    ggml_tensor * ffn_gate_exps_b    = nullptr; // openai-moe [n_ff_exp, n_expert]
    ggml_tensor * ffn_up_exps        = nullptr;
    ggml_tensor * ffn_up_exps_b      = nullptr; // openai-moe [n_ff_exp, n_expert]
    ggml_tensor * ffn_down_exps      = nullptr;
    ggml_tensor * ffn_down_exps_b    = nullptr; // openai-moe [n_embd, n_expert]
    ggml_tensor * ffn_down_exps_s    = nullptr; // Gemma 4 per-expert down scale
    ggml_tensor * ffn_gate_up_exps   = nullptr;
    q40::CustomQ40MatMulCtx * ffn_gate_up_exps_z40 = nullptr; // D-04 native Q4_0x8
    q40::CustomQ40MatMulCtx * ffn_gate_exps_z40    = nullptr;
    q40::CustomQ40MatMulCtx * ffn_up_exps_z40      = nullptr;
    q40::CustomQ40MatMulCtx * ffn_down_exps_z40    = nullptr;
    // [Z10F-C2-NATIVE-BEGIN]
    q4k::CustomQ4KMatMulCtx * ffn_gate_up_exps_z4k = nullptr; // D-04 native Q4_Kx8
    q4k::CustomQ4KMatMulCtx * ffn_gate_exps_z4k    = nullptr;
    q4k::CustomQ4KMatMulCtx * ffn_up_exps_z4k      = nullptr;
    q4k::CustomQ4KMatMulCtx * ffn_down_exps_z4k    = nullptr;
    // [Z10F-C2-NATIVE-END]
    ggml_tensor * ffn_pre_norm_2     = nullptr; // Gemma 4 MoE expert branch pre-norm
    ggml_tensor * ffn_post_norm_1    = nullptr; // Gemma 4 MoE shared dense post-norm
    ggml_tensor * ffn_post_norm_2    = nullptr; // Gemma 4 MoE expert branch post-norm
    ggml_tensor * ffn_gate_shexp     = nullptr;
    ggml_tensor * ffn_up_shexp       = nullptr;
    ggml_tensor * ffn_down_shexp     = nullptr;
    ggml_tensor * ffn_gate_inp_shexp = nullptr;
// [Z10F-C2-DENSE-BEGIN]
    ggml_tensor * ffn_gate_chexps    = nullptr; // grovemoe chunk experts
    ggml_tensor * ffn_up_chexps      = nullptr;
    ggml_tensor * ffn_down_chexps    = nullptr;
// [Z10F-C2-DENSE-END]
    // Hybrid Gated DeltaNet / HyperConn / QSA / PLE-ngram tensors (Z4.2)
    ggml_tensor * wqkv_z             = nullptr; // attn_qkv_gate (flat [qkv | z])
    ggml_tensor * ssm_in             = nullptr; // legacy interleaved [qkvz]
    ggml_tensor * wqkv               = nullptr; // attn_qkv
    ggml_tensor * wqkv_gate          = nullptr; // attn_gate
    ggml_tensor * ssm_conv1d         = nullptr;
    ggml_tensor * ssm_dt             = nullptr; // ssm_dt.bias
    ggml_tensor * ssm_a              = nullptr;
    ggml_tensor * ssm_beta_alpha     = nullptr;
    ggml_tensor * ssm_beta           = nullptr;
    ggml_tensor * ssm_alpha          = nullptr;
    ggml_tensor * ssm_norm           = nullptr;
    ggml_tensor * ssm_out            = nullptr;
    ggml_tensor * hc_attn_norm       = nullptr;
    ggml_tensor * hc_attn_down_inj   = nullptr;
    ggml_tensor * hc_attn_down       = nullptr;
    ggml_tensor * hc_attn_inject     = nullptr;
    ggml_tensor * hc_attn_up         = nullptr;
    ggml_tensor * hc_ffn_norm        = nullptr;
    ggml_tensor * hc_ffn_down_inj    = nullptr;
    ggml_tensor * hc_ffn_down        = nullptr;
    ggml_tensor * hc_ffn_inject      = nullptr;
    ggml_tensor * hc_ffn_up          = nullptr;
    ggml_tensor * indexer_q_proj     = nullptr;
    ggml_tensor * indexer_k_proj     = nullptr;
    ggml_tensor * indexer_q_norm     = nullptr;
    ggml_tensor * indexer_k_norm     = nullptr;
    ggml_tensor * ple_key            = nullptr;
    ggml_tensor * ple_value          = nullptr;
    ggml_tensor * ple_norm_key       = nullptr;
    ggml_tensor * ple_norm_query     = nullptr;
    ggml_tensor * ple_norm_conv      = nullptr;
    ggml_tensor * ple_conv1d         = nullptr;
    bool          on_gpu             = false;
};

using LayerWeights = Qwen2LayerWeights;

struct WeightMaterializeOptions {
    int32_t             n_gpu_layers       = 0;       // 0 = pure CPU mmap; >= n_layers offloads layers (+ output if > n_layers)
    ggml_backend_dev_t  gpu_device         = nullptr; // nullptr = CPU only
    uint64_t            vram_budget_bytes  = 0;       // 0 = auto check against live free VRAM - reserve
    uint64_t            vram_reserve_bytes = 256ULL << 20; // minimum safety headroom for KV + compute workspace
    bool                use_mmap           = true;    // true = lazy mmap zero-copy on CPU; false = host alloc + pread
    bool                offload_tok_embd       = false; // kept on CPU by default unless tied & full offload
    bool                offload_routed_experts = true;  // false = keep routed *_exps tensors zero-copy on CPU mmap (for CPU-expert/streaming modes)
    bool                reclaim_offloaded        = true;  // advise OS to drop host page-cache after GPU upload
    bool                reclaim_repacked_sources = true;  // reclaim clean read-only mmap source pages after CPU_REPACK copy
    bool                defer_ple_table_binding  = false; // Z6.5 hook: skip CPU mmap/buffer binding of per_layer_token_embd.weight (header metadata kept)
    int32_t             repack_threads           = 0;     // 0 = auto physical P-cores; >0 = explicit cap (still clamped by headroom)
};

enum class RepackSkipReason : uint8_t {
    None                = 0,
    NotRequested        = 1,
    ExpertsOffloadedGpu = 2,
    BuftUnavailable     = 3,
    NoCandidates        = 4,
    SizeOverflow        = 5,
    MemoryPressure      = 6,
    AvailUnknown        = 7,
    InsufficientAvail   = 8,
    LayoutFailed        = 9,
    AllocFailed         = 10,
    MidLoopRollback     = 11,
};

inline const char * repack_skip_reason_name(RepackSkipReason r) {
    switch (r) {
        case RepackSkipReason::None:                return "none";
        case RepackSkipReason::NotRequested:        return "not_requested";
        case RepackSkipReason::ExpertsOffloadedGpu: return "experts_offloaded_gpu";
        case RepackSkipReason::BuftUnavailable:     return "buft_unavailable";
        case RepackSkipReason::NoCandidates:        return "no_candidates";
        case RepackSkipReason::SizeOverflow:        return "size_overflow";
        case RepackSkipReason::MemoryPressure:      return "memory_pressure";
        case RepackSkipReason::AvailUnknown:        return "avail_unknown";
        case RepackSkipReason::InsufficientAvail:   return "insufficient_avail";
        case RepackSkipReason::LayoutFailed:        return "layout_failed";
        case RepackSkipReason::AllocFailed:         return "alloc_failed";
        case RepackSkipReason::MidLoopRollback:     return "mid_loop_rollback";
    }
    return "unknown";
}

struct WeightMaterializeStats {
    uint32_t cpu_zero_copy_tensors  = 0;
    uint64_t cpu_zero_copy_bytes    = 0;
    uint32_t cpu_copied_tensors     = 0;
    uint64_t cpu_copied_bytes       = 0;
    uint32_t gpu_tensors            = 0;
    uint64_t gpu_alloc_bytes        = 0; // actual padded GPU buffer bytes
    uint64_t gpu_transfer_bytes     = 0; // raw tensor payload bytes copied H2D
    uint64_t host_reclaimed_bytes           = 0;
    uint64_t repack_anon_bytes              = 0;
    uint64_t repack_source_reclaimed_bytes  = 0;
    RepackSkipReason repack_skipped_reason  = RepackSkipReason::NotRequested;
    uint64_t repack_madv_requested_bytes    = 0;
    uint64_t repack_fadv_evicted_bytes      = 0;
    uint32_t repack_fadv_evicted_tensors    = 0;
    uint32_t repack_fadv_skipped_tensors    = 0;
    uint32_t repack_native_q40_tensors      = 0;
    // [Z10F-C2-NATIVE-BEGIN]
    uint32_t repack_native_q4k_tensors      = 0;
    // [Z10F-C2-NATIVE-END]
    uint32_t gpu_buffer_count       = 0;
    uint32_t offloaded_layers       = 0;
    bool     output_on_gpu          = false;
    bool     tok_embd_on_gpu        = false;
    bool     tied_output_weight     = false;
    double   materialize_ms         = 0.0;
};

struct NativeQ40Binding {
    q40::OwnedQ40Tensor     tensor;
    q40::CustomQ40MatMulCtx op_ctx;
};

// [Z10F-C2-NATIVE-BEGIN]
struct NativeQ4KBinding {
    q4k::OwnedQ4KTensor     tensor;
    q4k::CustomQ4KMatMulCtx op_ctx;
};
// [Z10F-C2-NATIVE-END]

struct MaterializeResult {
    bool        ok = false;
    std::string error;

    explicit operator bool() const { return ok; }
};

// Immutable loaded native model: safe for concurrent read-sharing across independent contexts.
// Destruction order matters: ggml_ctx_ & weight_store_ & residency_ are destroyed BEFORE gguf_ unmaps!
class NativeWeightModel {
public:
    NativeWeightModel() = default;
    ~NativeWeightModel();

    NativeWeightModel(const NativeWeightModel &) = delete;
    NativeWeightModel & operator=(const NativeWeightModel &) = delete;

    static MaterializeResult load(
        const std::string &                 model_path,
        const WeightMaterializeOptions &    options,
        std::unique_ptr<NativeWeightModel> & out_model);

    // Load from an already-opened NativeGgufModel (takes ownership).
    static MaterializeResult materialize(
        std::unique_ptr<NativeGgufModel>     gguf,
        const WeightMaterializeOptions &     options,
        std::unique_ptr<NativeWeightModel> & out_model);

    const NativeGgufModel &        gguf() const { return *gguf_; }
    const ModelArchDesc &          arch() const { return arch_; }
    const ModelWeightStore &       weight_store() const { return weight_store_; }
    const ResidencyController &    residency() const { return *residency_; }
    const WeightMaterializeStats & stats() const { return stats_; }
    ggml_backend_dev_t             gpu_device() const { return gpu_device_; }

    ggml_tensor * tok_embd() const { return tok_embd_; }
// [Z10F-DENSE-BEGIN]
    ggml_tensor * pos_embd() const { return pos_embd_; }
    ggml_tensor * tok_norm() const { return tok_norm_; }
    ggml_tensor * tok_norm_b() const { return tok_norm_b_; }
// [Z10F-DENSE-END]
    ggml_tensor * output_norm() const { return output_norm_; }
    ggml_tensor * output_norm_b() const { return output_norm_b_; }
    ggml_tensor * output() const { return output_; }
    ggml_tensor * output_b() const { return output_b_; }
    ggml_tensor * per_layer_tok_embd() const { return per_layer_tok_embd_; }
    ggml_tensor * per_layer_tok_embd_scale() const { return per_layer_tok_embd_s_; }
    ggml_tensor * per_layer_model_proj() const { return per_layer_model_proj_; }
    ggml_tensor * per_layer_proj_norm() const { return per_layer_proj_norm_; }
    ggml_tensor * hc_head_norm() const { return hc_head_norm_; }
    ggml_tensor * hc_head_down() const { return hc_head_down_; }
    ggml_tensor * hc_head_up() const { return hc_head_up_; }
    const std::vector<Qwen2LayerWeights> & layers() const { return layers_; }
    const Z10fHybridExtraWeights * hybrid_extra() const { return hybrid_extra_.get(); }
// [Z10F-W4-DENSE-BEGIN]
    const Z10fW4Weights * w4_weights() const { return w4_weights_.get(); }
// [Z10F-W4-DENSE-END]

private:
    // Member declaration order enforces safe reverse-destruction:
    // 1. ggml_ctx_ freed first (tensor metadata)
    // 2. residency_ freed second
    // 3. weight_store_ freed third (frees GPU buffers + CPU buffer-from-ptr wrappers)
    // 4. native_q40_store_ freed fourth (releases owned D-04 tile backing after wrappers)
    // 5. gguf_ freed LAST (munmaps file backing only after all wrappers are gone)
    std::unique_ptr<NativeGgufModel>                gguf_;
    std::vector<std::unique_ptr<NativeQ40Binding>>  native_q40_store_;
    // [Z10F-C2-NATIVE-BEGIN]
    std::vector<std::unique_ptr<NativeQ4KBinding>>  native_q4k_store_;
    // [Z10F-C2-NATIVE-END]
    ModelWeightStore                                weight_store_;
    std::unique_ptr<ResidencyController> residency_;
    ggml_context *                       ggml_ctx_   = nullptr;
    ggml_backend_dev_t                   gpu_device_ = nullptr;

    ModelArchDesc                        arch_;
    WeightMaterializeStats               stats_{};

    ggml_tensor *                        tok_embd_             = nullptr;
// [Z10F-DENSE-BEGIN]
    ggml_tensor *                        pos_embd_             = nullptr;
    ggml_tensor *                        tok_norm_             = nullptr;
    ggml_tensor *                        tok_norm_b_           = nullptr;
// [Z10F-DENSE-END]
    ggml_tensor *                        output_norm_          = nullptr;
    ggml_tensor *                        output_norm_b_        = nullptr;
    ggml_tensor *                        output_               = nullptr;
    ggml_tensor *                        output_b_             = nullptr;
    ggml_tensor *                        per_layer_tok_embd_   = nullptr;
    ggml_tensor *                        per_layer_tok_embd_s_ = nullptr;
    ggml_tensor *                        per_layer_model_proj_ = nullptr;
    ggml_tensor *                        per_layer_proj_norm_  = nullptr;
    ggml_tensor *                        hc_head_norm_         = nullptr;
    ggml_tensor *                        hc_head_down_         = nullptr;
    ggml_tensor *                        hc_head_up_           = nullptr;
    std::vector<Qwen2LayerWeights>       layers_;
    std::unique_ptr<Z10fHybridExtraWeights> hybrid_extra_;
// [Z10F-W4-DENSE-BEGIN]
    std::unique_ptr<Z10fW4Weights> w4_weights_;
// [Z10F-W4-DENSE-END]
};

} // namespace zwaan::native
