// Thin C++ adapter over canonical Rust `zwaan-engine-core::capabilities` (R3b).
// Retains compile-time `static_assert` against pinned `ggml.h` enums and the two
// `NativeGgufModel` inspection helpers until R4a moves GGUF parsing to Rust.

#include "zwaan_quant_caps.h"

#include "ggml.h"

#include <map>
#include <sstream>
#include <vector>

namespace {

struct ZwaanWeightQuantCapC {
    int32_t      type_id;
    const char * name;
    const char * family;
    int64_t      block_size;
    size_t       type_size;
    uint8_t      present_in_pinned_ggml;
    uint8_t      is_quantized;
    uint8_t      cpu_status;
    uint8_t      cuda_sm86_status;
    uint8_t      cpu_get_rows;
    uint8_t      cuda_sm86_get_rows;
    uint8_t      has_to_float;
    const char * reason;
};

struct ZwaanKvQuantCapC {
    int32_t      type_id;
    const char * name;
    uint8_t      status;
    uint8_t      requires_flash_attn;
    uint8_t      is_lossless_default;
    const char * reason;
};

struct ZwaanComputeDtypeCapC {
    int32_t      type_id;
    const char * name;
    uint8_t      valid_activation_dtype;
    uint8_t      forbid_silent_dequant_amplification;
    const char * reason;
};

extern "C" {
const ZwaanWeightQuantCapC * zwaan_ec_quant_weight_caps(size_t * out_count);
const ZwaanKvQuantCapC *     zwaan_ec_quant_kv_caps(size_t * out_count);
const ZwaanComputeDtypeCapC * zwaan_ec_quant_compute_caps(size_t * out_count);
uint8_t zwaan_ec_quant_validate_weight(
    int32_t type_id, uint8_t backend, uint8_t require_get_rows,
    uint8_t * out_status, uint8_t * out_blocked, char * reason_buf, size_t reason_cap);
uint8_t zwaan_ec_quant_validate_kv(
    int32_t type_id, uint8_t allow_q8_0, uint8_t allow_q4_0_exp,
    uint8_t flash_attn, uint8_t allow_f32_non_fa,
    uint8_t * out_status, uint8_t * out_blocked, char * reason_buf, size_t reason_cap);
double zwaan_ec_quant_amplification_ratio(int32_t weight_type_id, int32_t target_dense_type_id);
uint8_t zwaan_ec_quant_validate_compute(
    int32_t weight_type_id, int32_t compute_type_id, uint8_t backend, uint8_t allow_override,
    uint8_t * out_status, uint8_t * out_blocked, char * reason_buf, size_t reason_cap);
const char * zwaan_ec_quant_gguf_file_type_name(uint32_t file_type);
}

static_assert(GGML_TYPE_F32 == 0 && GGML_TYPE_F16 == 1 && GGML_TYPE_Q4_0 == 2 &&
              GGML_TYPE_Q8_0 == 8 && GGML_TYPE_Q2_K == 10 && GGML_TYPE_Q4_K == 12 &&
              GGML_TYPE_Q6_K == 14 && GGML_TYPE_IQ4_NL == 20 && GGML_TYPE_BF16 == 30 &&
              GGML_TYPE_TQ1_0 == 34 && GGML_TYPE_TQ2_0 == 35 && GGML_TYPE_MXFP4 == 39 &&
              GGML_TYPE_NVFP4 == 40 && GGML_TYPE_Q1_0 == 41 && GGML_TYPE_Q2_0 == 42 &&
              GGML_TYPE_F8_E4M3 == 43 && GGML_TYPE_COUNT == 44,
              "zwaan_quant_caps table must match pinned ggml.h enum values");

} // namespace

namespace zwaan::native {

namespace {

using S = QuantSupportStatus;

bool status_allows_weight(S st) {
    return st == S::Verified || st == S::ImplementedUnverified;
}

const std::vector<WeightQuantCap> & cached_weight_caps() {
    static const std::vector<WeightQuantCap> kTable = []() {
        size_t n = 0;
        const ZwaanWeightQuantCapC * raw = zwaan_ec_quant_weight_caps(&n);
        std::vector<WeightQuantCap> out;
        if (!raw || n == 0) { return out; }
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(WeightQuantCap{
                raw[i].type_id,
                raw[i].name ? raw[i].name : "",
                raw[i].family ? raw[i].family : "",
                raw[i].block_size,
                raw[i].type_size,
                raw[i].present_in_pinned_ggml != 0,
                raw[i].is_quantized != 0,
                static_cast<S>(raw[i].cpu_status),
                static_cast<S>(raw[i].cuda_sm86_status),
                raw[i].cpu_get_rows != 0,
                raw[i].cuda_sm86_get_rows != 0,
                raw[i].has_to_float != 0,
                raw[i].reason ? raw[i].reason : "",
            });
        }
        return out;
    }();
    return kTable;
}

const std::vector<KvQuantCap> & cached_kv_caps() {
    static const std::vector<KvQuantCap> kTable = []() {
        size_t n = 0;
        const ZwaanKvQuantCapC * raw = zwaan_ec_quant_kv_caps(&n);
        std::vector<KvQuantCap> out;
        if (!raw || n == 0) { return out; }
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(KvQuantCap{
                raw[i].type_id,
                raw[i].name ? raw[i].name : "",
                static_cast<S>(raw[i].status),
                raw[i].requires_flash_attn != 0,
                raw[i].is_lossless_default != 0,
                raw[i].reason ? raw[i].reason : "",
            });
        }
        return out;
    }();
    return kTable;
}

const std::vector<ComputeDtypeCap> & cached_compute_caps() {
    static const std::vector<ComputeDtypeCap> kTable = []() {
        size_t n = 0;
        const ZwaanComputeDtypeCapC * raw = zwaan_ec_quant_compute_caps(&n);
        std::vector<ComputeDtypeCap> out;
        if (!raw || n == 0) { return out; }
        out.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            out.push_back(ComputeDtypeCap{
                raw[i].type_id,
                raw[i].name ? raw[i].name : "",
                raw[i].valid_activation_dtype != 0,
                raw[i].forbid_silent_dequant_amplification != 0,
                raw[i].reason ? raw[i].reason : "",
            });
        }
        return out;
    }();
    return kTable;
}

} // namespace

const char * quant_support_status_name(QuantSupportStatus status) {
    switch (status) {
        case S::Unsupported:           return "unsupported";
        case S::Experimental:          return "experimental";
        case S::PolicyGated:           return "policy_gated";
        case S::ImplementedUnverified: return "implemented_unverified";
        case S::Verified:              return "verified";
    }
    return "unknown";
}

const char * quant_backend_name(QuantBackend backend) {
    switch (backend) {
        case QuantBackend::Cpu:      return "cpu";
        case QuantBackend::CudaSm86: return "cuda_sm86";
    }
    return "unknown";
}

const WeightQuantCap * weight_quant_caps_table(size_t & out_count) {
    const auto & t = cached_weight_caps();
    out_count = t.size();
    return t.data();
}

const WeightQuantCap * lookup_weight_quant_cap(int32_t ggml_type_id) {
    const auto & t = cached_weight_caps();
    if (ggml_type_id < 0 || static_cast<size_t>(ggml_type_id) >= t.size()) {
        return nullptr;
    }
    return &t[static_cast<size_t>(ggml_type_id)];
}

const WeightQuantCap * lookup_weight_quant_cap_by_name(const std::string & name) {
    for (const auto & c : cached_weight_caps()) {
        if (name == c.name) { return &c; }
    }
    return nullptr;
}

const KvQuantCap * kv_quant_caps_table(size_t & out_count) {
    const auto & t = cached_kv_caps();
    out_count = t.size();
    return t.data();
}

const KvQuantCap * lookup_kv_quant_cap(int32_t ggml_type_id) {
    for (const auto & c : cached_kv_caps()) {
        if (c.type_id == ggml_type_id) { return &c; }
    }
    return nullptr;
}

const ComputeDtypeCap * lookup_compute_dtype_cap(int32_t ggml_type_id) {
    for (const auto & c : cached_compute_caps()) {
        if (c.type_id == ggml_type_id) { return &c; }
    }
    return nullptr;
}

QuantCheckResult validate_weight_quant(
        int32_t      ggml_type_id,
        QuantBackend backend,
        bool         require_get_rows) {
    uint8_t st = 0, blk = 0;
    char reason[512] = {};
    const uint8_t ok = zwaan_ec_quant_validate_weight(
        ggml_type_id, static_cast<uint8_t>(backend), require_get_rows ? 1u : 0u,
        &st, &blk, reason, sizeof(reason));
    return {ok != 0, static_cast<S>(st), blk != 0, reason};
}

QuantCheckResult validate_kv_quant(
        int32_t               ggml_type_id,
        const KvQuantPolicy & policy) {
    uint8_t st = 0, blk = 0;
    char reason[512] = {};
    const uint8_t ok = zwaan_ec_quant_validate_kv(
        ggml_type_id,
        policy.allow_q8_0 ? 1u : 0u,
        policy.allow_q4_0_experimental ? 1u : 0u,
        policy.flash_attn ? 1u : 0u,
        policy.allow_f32_non_fa ? 1u : 0u,
        &st, &blk, reason, sizeof(reason));
    return {ok != 0, static_cast<S>(st), blk != 0, reason};
}

double weight_dequant_amplification_ratio(int32_t weight_type_id, int32_t target_dense_type_id) {
    return zwaan_ec_quant_amplification_ratio(weight_type_id, target_dense_type_id);
}

QuantCheckResult validate_compute_dtype(
        int32_t      weight_type_id,
        int32_t      compute_type_id,
        QuantBackend backend,
        bool         allow_explicit_dequant_override) {
    uint8_t st = 0, blk = 0;
    char reason[512] = {};
    const uint8_t ok = zwaan_ec_quant_validate_compute(
        weight_type_id, compute_type_id, static_cast<uint8_t>(backend),
        allow_explicit_dequant_override ? 1u : 0u,
        &st, &blk, reason, sizeof(reason));
    return {ok != 0, static_cast<S>(st), blk != 0, reason};
}

TiedEmbeddingCheckResult validate_tied_embeddings(
        const NativeGgufModel & model,
        QuantBackend            backend) {
    TiedEmbeddingCheckResult out{};
    const TensorDesc * tok = model.find_tensor("token_embd.weight");
    if (!tok) {
        out.reason = "missing required 'token_embd.weight' tensor";
        return out;
    }
    if (tok->n_dims != 2 || tok->ne[0] <= 0 || tok->ne[1] <= 0) {
        out.reason = "'token_embd.weight' must be a valid 2D tensor [n_embd, n_vocab]";
        return out;
    }
    out.tok_embd_type = tok->quant.type_id;

    const TensorDesc * lm_head = model.find_tensor("output.weight");
    if (!lm_head) {
        out.is_tied = true;
        out.output_type = tok->quant.type_id;
        const auto gr_ok = validate_weight_quant(tok->quant.type_id, backend, true);
        if (!gr_ok.allowed) {
            out.reason = "tied embedding/LM head 'token_embd.weight' incompatible on " +
                         std::string(quant_backend_name(backend)) + ": " + gr_ok.reason +
                         " (implicit lossy LM-head requantization is rejected)";
            return out;
        }
        out.valid = true;
        out.reason = "tied embeddings valid (output.weight aliases token_embd.weight without requantization)";
        return out;
    }

    out.is_tied = false;
    out.output_type = lm_head->quant.type_id;
    if (lm_head->n_dims != 2 || lm_head->ne[0] != tok->ne[0] || lm_head->ne[1] != tok->ne[1]) {
        std::ostringstream oss;
        oss << "untied 'output.weight' shape [" << lm_head->ne[0] << "," << lm_head->ne[1]
            << "] mismatches 'token_embd.weight' [" << tok->ne[0] << "," << tok->ne[1] << "]";
        out.reason = oss.str();
        return out;
    }
    const auto tok_ok = validate_weight_quant(tok->quant.type_id, backend, true);
    if (!tok_ok.allowed) {
        out.reason = "'token_embd.weight' incompatible on " + std::string(quant_backend_name(backend)) +
                     ": " + tok_ok.reason;
        return out;
    }
    const auto out_ok = validate_weight_quant(lm_head->quant.type_id, backend, false);
    if (!out_ok.allowed) {
        out.reason = "'output.weight' incompatible on " + std::string(quant_backend_name(backend)) +
                     ": " + out_ok.reason + " (implicit lossy LM-head requantization is rejected)";
        return out;
    }
    out.valid = true;
    out.reason = "untied embedding and LM head valid";
    return out;
}

MixedQuantSummary inspect_mixed_quantization(const NativeGgufModel & model) {
    MixedQuantSummary out{};
    std::map<int32_t, DtypeBucket> by_type;

    for (const auto & td : model.tensors()) {
        ++out.total_tensors;
        out.total_bytes += td.nbytes;
        out.total_elements += td.n_elements;

        auto & b = by_type[td.quant.type_id];
        if (b.tensor_count == 0) {
            b.type_id = td.quant.type_id;
            b.type_name = td.quant.type_name;
            if (const WeightQuantCap * cap = lookup_weight_quant_cap(td.quant.type_id)) {
                b.cpu_status = cap->cpu_status;
                b.cuda_sm86_status = cap->cuda_sm86_status;
            }
        }
        ++b.tensor_count;
        b.total_bytes += td.nbytes;
        b.total_elements += td.n_elements;

        if (!status_allows_weight(b.cpu_status)) {
            out.all_supported_cpu = false;
            out.unsupported_cpu_tensors.push_back(td.name + ":" + td.quant.type_name);
        }
        if (!status_allows_weight(b.cuda_sm86_status)) {
            out.all_supported_cuda_sm86 = false;
            out.unsupported_cuda_tensors.push_back(td.name + ":" + td.quant.type_name);
        }
    }

    out.buckets.reserve(by_type.size());
    for (auto & [tid, bucket] : by_type) {
        if (const WeightQuantCap * cap = lookup_weight_quant_cap(tid); cap && cap->is_quantized) {
            ++out.quantized_distinct_dtypes;
        }
        out.buckets.push_back(std::move(bucket));
    }
    out.distinct_dtypes = static_cast<uint32_t>(out.buckets.size());
    out.is_mixed_quant = (out.quantized_distinct_dtypes > 1u) ||
                         (out.quantized_distinct_dtypes >= 1u && out.distinct_dtypes > 2u);
    if (out.total_elements > 0) {
        out.estimated_bits_per_weight =
            (static_cast<double>(out.total_bytes) * 8.0) / static_cast<double>(out.total_elements);
    }
    return out;
}

const char * gguf_file_type_name(uint32_t file_type) {
    return zwaan_ec_quant_gguf_file_type_name(file_type);
}

} // namespace zwaan::native
