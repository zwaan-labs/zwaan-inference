#pragma once
// Zwaan D-10 4-Layer Format Compatibility & Execution Independence Boundary (Z10B-40b).
//
// Strictly decouples:
//   Layer 1 — Model Serialization        (`ISerializationReader`: GGUF, SafeTensors)
//   Layer 2 — Quantization Representation (`QuantRepDesc` bridging `zwaan_quant_caps.h`)
//   Layer 3 — Internal Tensor Layout      (`TensorLayoutDesc` in `zwaan_tensor_layout.h`)
//   Layer 4 — Execution Strategy          (`ExecutionStrategyDecision` + deterministic fallback)
//
// Hard invariants:
//   - Source model files are strictly read-only (`source_readonly == true`).
//   - Zero duplicate GGUF loaders (`GgufSerializationAdapter` wraps `NativeGgufModel`).
//   - Zero GGML/llama.cpp header leak.
//   - Never silently dequantizes or drops numerical quality.

#include "zwaan_gguf_loader.h"
#include "zwaan_quant_caps.h"
#include "zwaan_tensor_layout.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace zwaan::native {

// ---------------- Layer 1: Model Serialization ----------------

enum class ModelFormatKind : uint8_t {
    Unknown = 0,
    Gguf,
    SafeTensors,
};

inline const char * model_format_kind_name(ModelFormatKind f) {
    switch (f) {
        case ModelFormatKind::Unknown:     return "unknown";
        case ModelFormatKind::Gguf:        return "gguf";
        case ModelFormatKind::SafeTensors: return "safetensors";
    }
    return "unknown";
}

// Read-only container interface shared across GGUF and SafeTensors (zero writes).
class ISerializationReader {
public:
    virtual ~ISerializationReader() = default;

    virtual ModelFormatKind                  format() const = 0;
    virtual bool                             is_readonly() const = 0;
    virtual bool                             is_mapped() const = 0;
    virtual const std::vector<ShardInfo> &   shards() const = 0;
    virtual const std::vector<TensorDesc> &  tensors() const = 0;
    virtual const TensorDesc *               find_tensor(const std::string & name) const = 0;
    virtual const uint8_t *                  tensor_data(const TensorDesc & desc) const = 0;
    virtual LoaderError                      read_tensor_slice(
        const TensorDesc & desc, uint64_t offset, uint64_t nbytes, void * dst) const = 0;
    virtual uint64_t                         total_tensor_bytes() const = 0;
    virtual std::string                      metadata_string(const std::string & key) const = 0;
};

// Thin non-duplicating Layer-1 adapter over existing Z8 NativeGgufModel.
class GgufSerializationAdapter final : public ISerializationReader {
public:
    explicit GgufSerializationAdapter(const NativeGgufModel & model) : model_(model) {}

    ModelFormatKind                 format() const override { return ModelFormatKind::Gguf; }
    bool                            is_readonly() const override { return true; }
    bool                            is_mapped() const override { return model_.is_mapped(); }
    const std::vector<ShardInfo> &  shards() const override { return model_.shards(); }
    const std::vector<TensorDesc> & tensors() const override { return model_.tensors(); }
    const TensorDesc *              find_tensor(const std::string & name) const override {
        return model_.find_tensor(name);
    }
    const uint8_t *                 tensor_data(const TensorDesc & desc) const override {
        return model_.tensor_data(desc);
    }
    LoaderError                     read_tensor_slice(
        const TensorDesc & desc, uint64_t offset, uint64_t nbytes, void * dst) const override {
        return model_.read_tensor_slice(desc, offset, nbytes, dst);
    }
    uint64_t                        total_tensor_bytes() const override {
        return model_.total_tensor_bytes();
    }
    std::string                     metadata_string(const std::string & key) const override {
        auto v = model_.kv_string(key);
        return v.value_or(std::string{});
    }

private:
    const NativeGgufModel & model_;
};

// Read-only SafeTensors container reader (single-file or HF multi-shard .safetensors).
struct MappedSafeTensorsShard;

class SafeTensorsModel final : public ISerializationReader {
public:
    SafeTensorsModel();
    ~SafeTensorsModel() override;

    SafeTensorsModel(SafeTensorsModel && other) noexcept;
    SafeTensorsModel & operator=(SafeTensorsModel && other) noexcept;
    SafeTensorsModel(const SafeTensorsModel &) = delete;
    SafeTensorsModel & operator=(const SafeTensorsModel &) = delete;

    // Opens a single .safetensors file or HuggingFace model.safetensors.index.json (read-only).
    static LoaderError open(
        const std::string &                path,
        const LoaderOptions &              options,
        std::unique_ptr<SafeTensorsModel> & out_model);

    ModelFormatKind                 format() const override { return ModelFormatKind::SafeTensors; }
    bool                            is_readonly() const override { return true; }
    bool                            is_mapped() const override { return mapped_; }
    const std::vector<ShardInfo> &  shards() const override { return shards_; }
    const std::vector<TensorDesc> & tensors() const override { return tensors_; }
    const TensorDesc *              find_tensor(const std::string & name) const override;
    const uint8_t *                 tensor_data(const TensorDesc & desc) const override;
    LoaderError                     read_tensor_slice(
        const TensorDesc & desc, uint64_t offset, uint64_t nbytes, void * dst) const override;
    uint64_t                        total_tensor_bytes() const override { return total_tensor_bytes_; }
    std::string                     metadata_string(const std::string & key) const override;

    const std::unordered_map<std::string, std::string> & header_metadata() const { return header_meta_; }
    void unmap();

private:
    std::vector<ShardInfo>                               shards_;
    std::vector<TensorDesc>                              tensors_;
    std::unordered_map<std::string, size_t>              tensor_index_;
    std::unordered_map<std::string, std::string>         header_meta_;
    std::vector<std::unique_ptr<MappedSafeTensorsShard>> mappings_;
    uint64_t                                             total_tensor_bytes_ = 0;
    bool                                                 mapped_ = false;
};

// Format sniff via file header magic (read-only; rejects symlinks/non-regular via open_readonly).
ModelFormatKind detect_model_format_by_magic(const std::string & path, std::string * out_err = nullptr);

// ---------------- Layer 2: Quantization Representation ----------------

struct QuantRepDesc {
    int32_t            canonical_type_id = -1;
    std::string        canonical_name;
    int64_t            block_size        = 0;
    size_t             block_bytes       = 0;
    bool               is_quantized      = false;
    bool               lossless_supported = false;
    QuantSupportStatus cpu_status        = QuantSupportStatus::Unsupported;
    QuantSupportStatus gpu_sm86_status   = QuantSupportStatus::Unsupported;
    std::string        reason;
};

inline QuantRepDesc describe_quant_rep(const QuantInfo & qi) {
    QuantRepDesc out{};
    out.canonical_type_id = qi.type_id;
    out.canonical_name    = qi.type_name;
    out.block_size        = qi.block_size;
    out.block_bytes       = qi.type_size;
    out.is_quantized      = qi.quantized;
    if (const WeightQuantCap * cap = lookup_weight_quant_cap(qi.type_id)) {
        out.canonical_name     = cap->name;
        out.block_size         = cap->block_size;
        out.block_bytes        = cap->type_size;
        out.is_quantized       = cap->is_quantized;
        out.cpu_status         = cap->cpu_status;
        out.gpu_sm86_status    = cap->cuda_sm86_status;
        out.lossless_supported = (cap->cpu_status == QuantSupportStatus::Verified ||
                                  cap->cpu_status == QuantSupportStatus::ImplementedUnverified ||
                                  cap->cuda_sm86_status == QuantSupportStatus::Verified ||
                                  cap->cuda_sm86_status == QuantSupportStatus::ImplementedUnverified);
        out.reason             = cap->reason;
    } else {
        out.lossless_supported = false;
        out.reason             = "dtype unsupported by pinned compute capability matrix (fail-closed)";
    }
    return out;
}

// ---------------- Layer 4: Execution Strategy ----------------

enum class ExecutionStrategyKind : uint8_t {
    RejectUnsupported = 0,
    GgmlCpuDefault,       // canonical zero-copy mmap, unpatched GGML substrate
    ZwaanNativeQ40Simd,   // Zwaan-owned Q4_0_8x8 unsigned + AVX2/AVX-512/scalar (zero GGML patch!)
    GgmlCpuRepackInterim, // interim upstream CPU_REPACK (requires pr33386 patch)
    GpuResident,          // full discrete/UMA GPU residency
    HeteroMoeSplit,       // split-tier CPU experts + GPU attention/shared + cache
};

inline const char * execution_strategy_kind_name(ExecutionStrategyKind k) {
    switch (k) {
        case ExecutionStrategyKind::RejectUnsupported:    return "reject_unsupported";
        case ExecutionStrategyKind::GgmlCpuDefault:       return "ggml_cpu_default";
        case ExecutionStrategyKind::ZwaanNativeQ40Simd:   return "zwaan_native_q40_simd";
        case ExecutionStrategyKind::GgmlCpuRepackInterim: return "ggml_cpu_repack_interim";
        case ExecutionStrategyKind::GpuResident:          return "gpu_resident";
        case ExecutionStrategyKind::HeteroMoeSplit:       return "hetero_moe_split";
    }
    return "unknown";
}

struct ExecutionStrategyInput {
    QuantBackend backend                = QuantBackend::Cpu;
    int32_t      weight_type_id         = -1;
    int64_t      ne0                    = 0;
    int64_t      ne1                    = 0;
    bool         is_routed_moe_expert   = false;
    bool         prefer_zwaan_native    = true;
    bool         allow_repack_headroom  = false; // true ONLY when dynamic RAM/swap safety gate passed
    bool         has_avx2_or_avx512     = false;
    bool         interim_pr33386_active = false;
    bool         force_ggml_default     = false; // explicit deterministic fallback override
    bool         silent_dequant_allowed = false; // always false under D-10
};

struct ExecutionStrategyDecision {
    ExecutionStrategyKind strategy         = ExecutionStrategyKind::RejectUnsupported;
    TensorLayoutKind      preferred_layout = TensorLayoutKind::CanonicalRowMajor;
    bool                  uses_ggml_patch  = false;
    bool                  fallback_applied = false;
    const char *          reason           = "unset";
};

inline ExecutionStrategyDecision select_execution_strategy(const ExecutionStrategyInput & in) {
    ExecutionStrategyDecision out{};
    const auto cap = validate_weight_quant(in.weight_type_id, in.backend, false);
    if (!cap.allowed) {
        out.strategy = ExecutionStrategyKind::RejectUnsupported;
        out.reason   = "unsupported_quant_fail_closed";
        return out;
    }
    if (in.backend == QuantBackend::CudaSm86) {
        out.strategy         = in.is_routed_moe_expert
            ? ExecutionStrategyKind::HeteroMoeSplit
            : ExecutionStrategyKind::GpuResident;
        out.preferred_layout = TensorLayoutKind::DeviceOpaque;
        out.reason           = in.is_routed_moe_expert ? "cuda_hetero_moe" : "cuda_resident";
        return out;
    }
    if (in.force_ggml_default) {
        out.strategy         = ExecutionStrategyKind::GgmlCpuDefault;
        out.preferred_layout = TensorLayoutKind::CanonicalRowMajor;
        out.fallback_applied = true;
        out.reason           = "explicit_ggml_cpu_default_override";
        return out;
    }
    // D-04/D-10: Q4_0 CPU matrices aligned to 8x32 can use Zwaan-owned native unsigned repack
    // on unmodified GGML substrate when memory headroom permits.
    const bool q40_shape_ok = (in.weight_type_id == 2 /* Q4_0 */ &&
                               in.ne0 > 0 && (in.ne0 % 32) == 0 &&
                               in.ne1 > 0 && (in.ne1 % 8) == 0);
    if (in.prefer_zwaan_native && q40_shape_ok && in.allow_repack_headroom && in.has_avx2_or_avx512) {
        out.strategy         = ExecutionStrategyKind::ZwaanNativeQ40Simd;
        out.preferred_layout = TensorLayoutKind::ZwaanQ4_0_8x8_U4;
        out.uses_ggml_patch  = false;
        out.reason           = "zwaan_native_q40_unmodified_ggml";
        return out;
    }
    if (in.interim_pr33386_active && in.is_routed_moe_expert && in.allow_repack_headroom &&
        (in.weight_type_id == 2 /* Q4_0 */ || in.weight_type_id == 12 /* Q4_K */) &&
        in.ne1 > 0 && (in.ne1 % 8) == 0) {
        out.strategy         = ExecutionStrategyKind::GgmlCpuRepackInterim;
        out.preferred_layout = TensorLayoutKind::GgmlRepackLegacy;
        out.uses_ggml_patch  = true;
        out.fallback_applied = true;
        out.reason           = "interim_pr33386_repack";
        return out;
    }
    out.strategy         = ExecutionStrategyKind::GgmlCpuDefault;
    out.preferred_layout = TensorLayoutKind::CanonicalRowMajor;
    out.uses_ggml_patch  = false;
    out.fallback_applied = in.prefer_zwaan_native && q40_shape_ok;
    out.reason           = in.allow_repack_headroom ? "canonical_cpu_default"
                                                    : "headroom_or_isa_fallback_cpu_default";
    return out;
}

} // namespace zwaan::native
