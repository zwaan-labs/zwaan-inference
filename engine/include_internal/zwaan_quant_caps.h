#pragma once
// Zwaan Quantization Capability Matrix & Anti-Amplification Guards (Z8.2).
//
// Strictly separates:
//   1. Weight quantization capability per ggml_type on CPU vs CUDA SM86
//   2. KV cache quantization policy (F16 lossless default, Q8_0 policy-gated, Q4_0 experimental opt-in)
//   3. Compute dtype & anti-amplification guard (refuse silent dequantization into F16/F32 RAM/VRAM)
//   4. Tied-embedding (`output.weight` -> `token_embd.weight`) compatibility validation
//   5. Mixed tensor quantization inspection & canonical llama.cpp `general.file_type` naming
//
// Zero llama.cpp / ggml.h leak across this header boundary (uses numeric ggml_type IDs).

#include "zwaan_gguf_loader.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace zwaan::native {

enum class QuantSupportStatus : uint8_t {
    Unsupported = 0,
    Experimental,
    PolicyGated,
    ImplementedUnverified,
    Verified,
};

const char * quant_support_status_name(QuantSupportStatus status);

enum class QuantBackend : uint8_t {
    Cpu = 0,
    CudaSm86,
};

const char * quant_backend_name(QuantBackend backend);

enum class QuantRole : uint8_t {
    Weight = 0,
    KvCache,
    Compute,
};

struct WeightQuantCap {
    int32_t            type_id                = -1;
    const char *       name                   = "";
    const char *       family                 = "";
    int64_t            block_size             = 0;
    size_t             type_size              = 0;
    bool               present_in_pinned_ggml = false;
    bool               is_quantized           = false;
    QuantSupportStatus cpu_status             = QuantSupportStatus::Unsupported;
    QuantSupportStatus cuda_sm86_status       = QuantSupportStatus::Unsupported;
    bool               cpu_get_rows           = false;
    bool               cuda_sm86_get_rows     = false;
    bool               has_to_float           = false;
    const char *       reason                 = "";
};

struct KvQuantPolicy {
    bool allow_q8_0              = false; // policy-gated; never silently enabled by default
    bool allow_q4_0_experimental = false; // explicit experimental opt-in only
    bool allow_f32_non_fa        = true;  // F32 KV only permitted when flash_attn == false
    bool flash_attn              = true;
};

struct KvQuantCap {
    int32_t            type_id             = -1;
    const char *       name                = "";
    QuantSupportStatus status              = QuantSupportStatus::Unsupported;
    bool               requires_flash_attn = false;
    bool               is_lossless_default = false;
    const char *       reason              = "";
};

struct ComputeDtypeCap {
    int32_t      type_id                              = -1;
    const char * name                                 = "";
    bool         valid_activation_dtype               = false;
    bool         forbid_silent_dequant_amplification  = true;
    const char * reason                               = "";
};

struct QuantCheckResult {
    bool               allowed                = false;
    QuantSupportStatus status                 = QuantSupportStatus::Unsupported;
    bool               silent_dequant_blocked = false;
    std::string        reason;
};

struct TiedEmbeddingCheckResult {
    bool        valid         = false;
    bool        is_tied       = false;
    int32_t     tok_embd_type = -1;
    int32_t     output_type   = -1;
    std::string reason;
};

struct DtypeBucket {
    int32_t            type_id          = -1;
    std::string        type_name;
    uint64_t           tensor_count     = 0;
    uint64_t           total_bytes      = 0;
    uint64_t           total_elements   = 0;
    QuantSupportStatus cpu_status       = QuantSupportStatus::Unsupported;
    QuantSupportStatus cuda_sm86_status = QuantSupportStatus::Unsupported;
};

struct MixedQuantSummary {
    uint64_t                   total_tensors             = 0;
    uint64_t                   total_bytes               = 0;
    uint64_t                   total_elements            = 0;
    uint32_t                   distinct_dtypes           = 0;
    uint32_t                   quantized_distinct_dtypes = 0;
    bool                       is_mixed_quant            = false;
    bool                       all_supported_cpu         = true;
    bool                       all_supported_cuda_sm86   = true;
    double                     estimated_bits_per_weight = 0.0;
    std::vector<DtypeBucket>   buckets;
    std::vector<std::string>   unsupported_cpu_tensors;
    std::vector<std::string>   unsupported_cuda_tensors;
};

// Capability table lookup (pointer has static storage duration; nullptr if unknown).
const WeightQuantCap * weight_quant_caps_table(size_t & out_count);
const WeightQuantCap * lookup_weight_quant_cap(int32_t ggml_type_id);
const WeightQuantCap * lookup_weight_quant_cap_by_name(const std::string & name);
const KvQuantCap *     kv_quant_caps_table(size_t & out_count);
const KvQuantCap *     lookup_kv_quant_cap(int32_t ggml_type_id);
const ComputeDtypeCap * lookup_compute_dtype_cap(int32_t ggml_type_id);

// Strict validators (fail-closed on unsupported, absent, removed, or policy-disallowed types).
QuantCheckResult validate_weight_quant(
    int32_t      ggml_type_id,
    QuantBackend backend,
    bool         require_get_rows = false);

QuantCheckResult validate_kv_quant(
    int32_t               ggml_type_id,
    const KvQuantPolicy & policy = KvQuantPolicy{});

// Anti-amplification compute guard:
// Refuses silently dequantizing weight dtypes into dense F16/F32 RAM/VRAM.
// Also rejects unsupported/removed weight dtypes even if allow_explicit_dequant_override=true.
QuantCheckResult validate_compute_dtype(
    int32_t      weight_type_id,
    int32_t      compute_type_id,
    QuantBackend backend,
    bool         allow_explicit_dequant_override = false);

// Byte amplification factor if `weight_type_id` were dequantized into `target_dense_type_id` (0.0 if invalid).
double weight_dequant_amplification_ratio(int32_t weight_type_id, int32_t target_dense_type_id);

// Validates tied (`output.weight` absent -> reuse `token_embd.weight`) and untied embedding/LM-head pairs.
// Never silently authorizes lossy LM-head requantization.
TiedEmbeddingCheckResult validate_tied_embeddings(
    const NativeGgufModel & model,
    QuantBackend            backend);

// Aggregates per-dtype tensor counts, bytes, average bpw, and backend support across all shards.
MixedQuantSummary inspect_mixed_quantization(const NativeGgufModel & model);

// Canonical llama.cpp `general.file_type` enum name (accurate past id 14 where deprecated ggml_ftype diverges).
const char * gguf_llama_file_type_name(uint32_t file_type);

} // namespace zwaan::native
