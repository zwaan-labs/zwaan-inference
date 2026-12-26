// Zwaan Quantization Capability Matrix & Anti-Amplification Guards (Z8.2).
// Capability entries below are empirically grounded in scratch/z8-results/format/ggml_quant_probe.json
// measured against pinned GGML 1.2.0 (commit 5000a2e / llama.cpp 1579b02):
//   CPU:  libggml-cpu-icelake.so (11th Gen Intel Core i5-11300H)
//   CUDA: libggml-cuda.so (NVIDIA GeForce RTX 3050 Ti Laptop GPU, SM86)

#include "zwaan_quant_caps.h"

#include "ggml.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <sstream>

namespace zwaan::native {

namespace {

static_assert(GGML_TYPE_F32 == 0 && GGML_TYPE_F16 == 1 && GGML_TYPE_Q4_0 == 2 &&
              GGML_TYPE_Q8_0 == 8 && GGML_TYPE_Q2_K == 10 && GGML_TYPE_Q4_K == 12 &&
              GGML_TYPE_Q6_K == 14 && GGML_TYPE_IQ4_NL == 20 && GGML_TYPE_BF16 == 30 &&
              GGML_TYPE_TQ1_0 == 34 && GGML_TYPE_TQ2_0 == 35 && GGML_TYPE_MXFP4 == 39 &&
              GGML_TYPE_NVFP4 == 40 && GGML_TYPE_Q1_0 == 41 && GGML_TYPE_Q2_0 == 42 &&
              GGML_TYPE_F8_E4M3 == 43 && GGML_TYPE_COUNT == 44,
              "zwaan_quant_caps table must match pinned ggml.h enum values");

using S = QuantSupportStatus;

// Exact weight quantization matrix for standard non-scaled ggml_mul_mat() graph execution.
// NVFP4 (40) and F8_E4M3 (43) set ggml_needs_scale(t)==true and ABORT plain ggml_mul_mat();
// they remain fail-closed (Unsupported) until graph builders wire ggml_mul_mat_ext + scale tensor.
constexpr WeightQuantCap kWeightCaps[] = {
    { 0, "f32",     "dense",        1,   4, true,  false, S::Verified,              S::Verified,              true,  true,  false, "dense FP32 baseline (CPU+SM86 verified; SM86 mm_n8 uses TF32 cuBLAS)"},
    { 1, "f16",     "dense",        1,   2, true,  false, S::Verified,              S::Verified,              true,  true,  true,  "dense FP16 baseline (CPU+SM86 verified)"},
    { 2, "q4_0",    "legacy",       32,  18, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "legacy Q4_0 verified (synthetic + real models)"},
    { 3, "q4_1",    "legacy",       32,  20, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "legacy Q4_1 verified (synthetic + real models)"},
    { 4, "q4_2",    "removed",      0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed from pinned GGML"},
    { 5, "q4_3",    "removed",      0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed from pinned GGML"},
    { 6, "q5_0",    "legacy",       32,  22, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "legacy Q5_0 verified (synthetic + real models)"},
    { 7, "q5_1",    "legacy",       32,  24, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "legacy Q5_1 verified"},
    { 8, "q8_0",    "legacy",       32,  34, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "legacy Q8_0 verified (CPU/SM86 d=1.91e-06 + real models)"},
    { 9, "q8_1",    "internal",     32,  36, true, true,  S::Unsupported,           S::Unsupported,           false, false, false, "internal activation dot-product format; no CUDA mul_mat or to_float"},
    {10, "q2_K",    "k-quant",      256, 84, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "K-quant Q2_K verified (synthetic + real olmoe)"},
    {11, "q3_K",    "k-quant",      256, 110,true, true,  S::Verified,              S::Verified,              true,  true,  true,  "K-quant Q3_K verified (synthetic + real olmoe)"},
    {12, "q4_K",    "k-quant",      256, 144,true, true,  S::Verified,              S::Verified,              true,  true,  true,  "K-quant Q4_K verified (synthetic + real models)"},
    {13, "q5_K",    "k-quant",      256, 176,true, true,  S::Verified,              S::Verified,              true,  true,  true,  "K-quant Q5_K verified (synthetic + real gemma-4-E4B)"},
    {14, "q6_K",    "k-quant",      256, 210,true, true,  S::Verified,              S::Verified,              true,  true,  true,  "K-quant Q6_K verified (synthetic + real models)"},
    {15, "q8_K",    "internal",     256, 292,true, true,  S::Unsupported,           S::Unsupported,           false, false, false, "internal activation dot-product format; no to_float or CUDA get_rows"},
    {16, "iq2_xxs", "i-quant",      256, 66, true, true,  S::ImplementedUnverified, S::ImplementedUnverified, true,  true,  true,  "kernels execute on CPU+SM86; no imatrix/real model validation locally"},
    {17, "iq2_xs",  "i-quant",      256, 74, true, true,  S::ImplementedUnverified, S::ImplementedUnverified, true,  true,  true,  "kernels execute on CPU+SM86; no imatrix/real model validation locally"},
    {18, "iq3_xxs", "i-quant",      256, 98, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "I-quant IQ3_XXS synthetic mul_mat/get_rows verified on CPU+SM86"},
    {19, "iq1_s",   "i-quant",      256, 50, true, true,  S::ImplementedUnverified, S::ImplementedUnverified, true,  true,  true,  "kernels execute on CPU+SM86; no imatrix/real model validation locally"},
    {20, "iq4_nl",  "i-quant",      32,  18, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "I-quant IQ4_NL verified (CPU/SM86 d=1.43e-06 + real Qwen4 PLE header)"},
    {21, "iq3_s",   "i-quant",      256, 110,true, true,  S::Verified,              S::Verified,              true,  true,  true,  "I-quant IQ3_S synthetic mul_mat/get_rows verified on CPU+SM86"},
    {22, "iq2_s",   "i-quant",      256, 82, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "I-quant IQ2_S synthetic mul_mat/get_rows verified on CPU+SM86"},
    {23, "iq4_xs",  "i-quant",      256, 136,true, true,  S::Verified,              S::Verified,              true,  true,  true,  "I-quant IQ4_XS synthetic mul_mat/get_rows verified on CPU+SM86"},
    {24, "i8",      "int",          1,   1,  true, false, S::Unsupported,           S::Unsupported,           false, false, false, "integer tensor type (not a weight matmul dtype)"},
    {25, "i16",     "int",          1,   2,  true, false, S::Unsupported,           S::Unsupported,           false, false, false, "integer tensor type (not a weight matmul dtype)"},
    {26, "i32",     "int",          1,   4,  true, false, S::Unsupported,           S::Unsupported,           false, false, false, "integer index/ID tensor type (not a weight matmul dtype)"},
    {27, "i64",     "int",          1,   8,  true, false, S::Unsupported,           S::Unsupported,           false, false, false, "integer index/ID tensor type (not a weight matmul dtype)"},
    {28, "f64",     "dense",        1,   8,  true, false, S::Unsupported,           S::Unsupported,           false, false, false, "double tensor type (no CUDA mul_mat support)"},
    {29, "iq1_m",   "i-quant",      256, 56, true, true,  S::ImplementedUnverified, S::ImplementedUnverified, true,  true,  true,  "kernels execute on CPU+SM86; no imatrix/real model validation locally"},
    {30, "bf16",    "dense",        1,   2,  true, false, S::Verified,              S::Verified,              true,  true,  true,  "dense BF16 verified (synthetic + real Qwen4/gemma-4/mmproj)"},
    {31, "q4_0_4_4","removed",      0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed GGUF type; use Q4_0 with runtime repacking"},
    {32, "q4_0_4_8","removed",      0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed GGUF type; use Q4_0 with runtime repacking"},
    {33, "q4_0_8_8","removed",      0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed GGUF type; use Q4_0 with runtime repacking"},
    {34, "tq1_0",   "ternary",      256, 54, true, true,  S::Verified,              S::Unsupported,           true,  false, true,  "BitNet ternary TQ1_0: CPU mul_mat+get_rows verified; UNSUPPORTED on SM86 CUDA"},
    {35, "tq2_0",   "ternary",      256, 66, true, true,  S::Verified,              S::Unsupported,           true,  false, true,  "BitNet ternary TQ2_0: CPU mul_mat+get_rows verified; UNSUPPORTED on SM86 CUDA"},
    {36, "iq4_nl_4_4","removed",    0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed GGUF type; use IQ4_NL with runtime repacking"},
    {37, "iq4_nl_4_8","removed",    0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed GGUF type; use IQ4_NL with runtime repacking"},
    {38, "iq4_nl_8_8","removed",    0,   0,  false, false, S::Unsupported,          S::Unsupported,           false, false, false, "removed GGUF type; use IQ4_NL with runtime repacking"},
    {39, "mxfp4",   "microscaling", 32,  17, true, true,  S::Verified,              S::Verified,              true,  true,  true,  "MXFP4 synthetic mul_mat(N=1/8)+get_rows verified CPU+SM86 (d=9.54e-07); no real MXFP4 model locally; mul_mat_id unprobed"},
    {40, "nvfp4",   "microscaling", 64,  36, true, true,  S::Unsupported,           S::Unsupported,           true,  false, true,  "ggml_needs_scale=true: plain ggml_mul_mat aborts (requires ggml_mul_mat_ext + scale tensor); SM86 lacks get_rows"},
    {41, "q1_0",    "ternary",      128, 18, true, true,  S::ImplementedUnverified, S::ImplementedUnverified, true,  true,  true,  "synthetic mul_mat+get_rows execute CPU+SM86 (d<=1.91e-06); no real model validation locally"},
    {42, "q2_0",    "ternary",      64,  18, true, true,  S::ImplementedUnverified, S::ImplementedUnverified, true,  true,  true,  "synthetic mul_mat+get_rows execute CPU+SM86 (d<=3.81e-06); no real model validation locally"},
    {43, "f8_e4m3", "fp8",          1,   1,  true, false, S::Unsupported,           S::Unsupported,           true,  true,  true,  "ggml_needs_scale=true: plain ggml_mul_mat aborts (requires ggml_mul_mat_ext + scale tensor); SM86 lacks FP8 MMA"},
};

constexpr KvQuantCap kKvCaps[] = {
    { 1, "f16",  S::Verified,     false, true,  "lossless default KV cache dtype"},
    { 8, "q8_0", S::PolicyGated,  false, false, "policy-gated KV quantization (enable via allow_q8_0)"},
    { 2, "q4_0", S::Experimental, true,  false, "experimental opt-in only (requires allow_q4_0_experimental and flash_attn=true)"},
    { 0, "f32",  S::PolicyGated,  false, false, "allowed only when flash_attn=false (rejected by FlashAttention kernels)"},
};

constexpr ComputeDtypeCap kComputeCaps[] = {
    { 0, "f32",  true,  true, "canonical FP32 activation/accumulation compute dtype"},
    { 1, "f16",  true,  true, "FP16 compute dtype; silent dequantization of quantized weights into F16 RAM/VRAM is forbidden"},
    {30, "bf16", true,  true, "BF16 compute dtype; silent dequantization of quantized weights into BF16 RAM/VRAM is forbidden"},
};

bool is_dense_float_type(int32_t tid) {
    return tid == 0 || tid == 1 || tid == 30;
}

double bits_per_weight_for_type(const WeightQuantCap & cap) {
    if (cap.block_size <= 0 || cap.type_size == 0) {
        return 0.0;
    }
    return (static_cast<double>(cap.type_size) * 8.0) / static_cast<double>(cap.block_size);
}

bool status_allows_weight(S st) {
    return st == S::Verified || st == S::ImplementedUnverified;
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
    out_count = sizeof(kWeightCaps) / sizeof(kWeightCaps[0]);
    return kWeightCaps;
}

const WeightQuantCap * lookup_weight_quant_cap(int32_t ggml_type_id) {
    size_t n = 0;
    const WeightQuantCap * tbl = weight_quant_caps_table(n);
    if (ggml_type_id < 0 || static_cast<size_t>(ggml_type_id) >= n) {
        return nullptr;
    }
    return &tbl[ggml_type_id];
}

const WeightQuantCap * lookup_weight_quant_cap_by_name(const std::string & name) {
    size_t n = 0;
    const WeightQuantCap * tbl = weight_quant_caps_table(n);
    for (size_t i = 0; i < n; ++i) {
        if (name == tbl[i].name) {
            return &tbl[i];
        }
    }
    return nullptr;
}

const KvQuantCap * kv_quant_caps_table(size_t & out_count) {
    out_count = sizeof(kKvCaps) / sizeof(kKvCaps[0]);
    return kKvCaps;
}

const KvQuantCap * lookup_kv_quant_cap(int32_t ggml_type_id) {
    size_t n = 0;
    const KvQuantCap * tbl = kv_quant_caps_table(n);
    for (size_t i = 0; i < n; ++i) {
        if (tbl[i].type_id == ggml_type_id) {
            return &tbl[i];
        }
    }
    return nullptr;
}

const ComputeDtypeCap * lookup_compute_dtype_cap(int32_t ggml_type_id) {
    for (const auto & c : kComputeCaps) {
        if (c.type_id == ggml_type_id) {
            return &c;
        }
    }
    return nullptr;
}

QuantCheckResult validate_weight_quant(
        int32_t      ggml_type_id,
        QuantBackend backend,
        bool         require_get_rows) {
    const WeightQuantCap * cap = lookup_weight_quant_cap(ggml_type_id);
    if (!cap) {
        return {false, S::Unsupported, false,
                "unknown ggml_type_id=" + std::to_string(ggml_type_id) + " (outside pinned GGML 0..43)"};
    }
    const S st = (backend == QuantBackend::CudaSm86) ? cap->cuda_sm86_status : cap->cpu_status;
    if (!status_allows_weight(st)) {
        return {false, st, false,
                std::string("weight dtype '") + cap->name + "' unsupported on " +
                quant_backend_name(backend) + ": " + cap->reason};
    }
    if (require_get_rows) {
        const bool has_gr = (backend == QuantBackend::CudaSm86) ? cap->cuda_sm86_get_rows : cap->cpu_get_rows;
        if (!has_gr) {
            return {false, S::Unsupported, false,
                    std::string("weight dtype '") + cap->name + "' lacks get_rows support on " +
                    quant_backend_name(backend)};
        }
    }
    return {true, st, false, cap->reason};
}

QuantCheckResult validate_kv_quant(
        int32_t               ggml_type_id,
        const KvQuantPolicy & policy) {
    const KvQuantCap * cap = lookup_kv_quant_cap(ggml_type_id);
    if (!cap) {
        return {false, S::Unsupported, false,
                "KV cache dtype id=" + std::to_string(ggml_type_id) +
                " is unsupported (fail-closed; allowed set: F16 default, Q8_0 policy-gated, Q4_0 experimental opt-in, F32 non-FA)"};
    }
    if (cap->type_id == GGML_TYPE_F16) {
        return {true, S::Verified, false, cap->reason};
    }
    if (cap->type_id == GGML_TYPE_Q8_0) {
        if (!policy.allow_q8_0) {
            return {false, S::PolicyGated, false,
                    "KV cache Q8_0 is policy-gated; pass allow_q8_0=true to opt in"};
        }
        return {true, S::PolicyGated, false, cap->reason};
    }
    if (cap->type_id == GGML_TYPE_Q4_0) {
        if (!policy.allow_q4_0_experimental) {
            return {false, S::Experimental, false,
                    "KV cache Q4_0 is experimental opt-in only; pass allow_q4_0_experimental=true"};
        }
        if (!policy.flash_attn) {
            return {false, S::Unsupported, false,
                    "KV cache Q4_0 requires flash_attn=true"};
        }
        return {true, S::Experimental, false, cap->reason};
    }
    if (cap->type_id == GGML_TYPE_F32) {
        if (policy.flash_attn || !policy.allow_f32_non_fa) {
            return {false, S::PolicyGated, false,
                    "KV cache F32 is disallowed when flash_attn=true or allow_f32_non_fa=false"};
        }
        return {true, S::PolicyGated, false, cap->reason};
    }
    return {false, S::Unsupported, false, cap->reason};
}

double weight_dequant_amplification_ratio(int32_t weight_type_id, int32_t target_dense_type_id) {
    const WeightQuantCap * w = lookup_weight_quant_cap(weight_type_id);
    const WeightQuantCap * d = lookup_weight_quant_cap(target_dense_type_id);
    if (!w || !d || !is_dense_float_type(target_dense_type_id)) {
        return 0.0;
    }
    const double wb = bits_per_weight_for_type(*w);
    const double db = bits_per_weight_for_type(*d);
    if (wb <= 0.0 || db <= 0.0) {
        return 0.0;
    }
    return db / wb;
}

QuantCheckResult validate_compute_dtype(
        int32_t      weight_type_id,
        int32_t      compute_type_id,
        QuantBackend backend,
        bool         allow_explicit_dequant_override) {
    const WeightQuantCap * wcap = lookup_weight_quant_cap(weight_type_id);
    if (!wcap) {
        return {false, S::Unsupported, true,
                "unknown weight ggml_type_id=" + std::to_string(weight_type_id) +
                "; refusing silent dequantization"};
    }
    // Native-kernel path: compute directly in the weight's resident dtype (no materialization copy).
    if (weight_type_id == compute_type_id) {
        return validate_weight_quant(weight_type_id, backend, false);
    }
    const ComputeDtypeCap * ccap = lookup_compute_dtype_cap(compute_type_id);
    if (!ccap || !ccap->valid_activation_dtype) {
        return {false, S::Unsupported, false,
                "invalid compute dtype id=" + std::to_string(compute_type_id) +
                " (expected native weight dtype or F32/F16/BF16)"};
    }

    const QuantCheckResult wcheck = validate_weight_quant(weight_type_id, backend, false);
    if (!wcheck.allowed) {
        // Never silently dequantize an unsupported weight dtype to F16/F32 — even if override is requested.
        return {false, S::Unsupported, true,
                "anti-amplification guard: refused dequantizing unsupported weight dtype '" +
                std::string(wcap->name) + "' on " + quant_backend_name(backend) + " into '" +
                ccap->name + "' (" + wcheck.reason + ")"};
    }

    const double ratio = weight_dequant_amplification_ratio(weight_type_id, compute_type_id);
    if (!allow_explicit_dequant_override && ratio > 1.0 + 1e-9) {
        std::ostringstream oss;
        oss.precision(2);
        oss << std::fixed
            << "anti-amplification guard: refused silent dequant/upcast of '" << wcap->name
            << "' into '" << ccap->name << "' (" << ratio << "x RAM/VRAM expansion)";
        return {false, S::PolicyGated, true, oss.str()};
    }

    if (wcap->is_quantized && !wcap->has_to_float) {
        return {false, S::Unsupported, true,
                "anti-amplification guard: weight dtype '" + std::string(wcap->name) +
                "' has no to_float dequantizer"};
    }
    return {true, wcheck.status, false, "explicit compute dtype conversion authorized"};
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

const char * gguf_llama_file_type_name(uint32_t file_type) {
    switch (file_type) {
        case 0:    return "ALL_F32";
        case 1:    return "MOSTLY_F16";
        case 2:    return "MOSTLY_Q4_0";
        case 3:    return "MOSTLY_Q4_1";
        case 7:    return "MOSTLY_Q8_0";
        case 8:    return "MOSTLY_Q5_0";
        case 9:    return "MOSTLY_Q5_1";
        case 10:   return "MOSTLY_Q2_K";
        case 11:   return "MOSTLY_Q3_K_S";
        case 12:   return "MOSTLY_Q3_K_M";
        case 13:   return "MOSTLY_Q3_K_L";
        case 14:   return "MOSTLY_Q4_K_S";
        case 15:   return "MOSTLY_Q4_K_M";
        case 16:   return "MOSTLY_Q5_K_S";
        case 17:   return "MOSTLY_Q5_K_M";
        case 18:   return "MOSTLY_Q6_K";
        case 19:   return "MOSTLY_IQ2_XXS";
        case 20:   return "MOSTLY_IQ2_XS";
        case 21:   return "MOSTLY_Q2_K_S";
        case 22:   return "MOSTLY_IQ3_XS";
        case 23:   return "MOSTLY_IQ3_XXS";
        case 24:   return "MOSTLY_IQ1_S";
        case 25:   return "MOSTLY_IQ4_NL";
        case 26:   return "MOSTLY_IQ3_S";
        case 27:   return "MOSTLY_IQ3_M";
        case 28:   return "MOSTLY_IQ2_S";
        case 29:   return "MOSTLY_IQ2_M";
        case 30:   return "MOSTLY_IQ4_XS";
        case 31:   return "MOSTLY_IQ1_M";
        case 32:   return "MOSTLY_BF16";
        case 36:   return "MOSTLY_TQ1_0";
        case 37:   return "MOSTLY_TQ2_0";
        case 38:   return "MOSTLY_MXFP4_MOE";
        case 39:   return "MOSTLY_NVFP4";
        case 40:   return "MOSTLY_Q1_0";
        case 41:   return "MOSTLY_Q2_0";
        case 42:   return "MOSTLY_F8_E4M3";
        case 1024: return "GUESSED";
        default:   return "UNKNOWN";
    }
}

} // namespace zwaan::native
