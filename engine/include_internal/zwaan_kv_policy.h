#pragma once
// Geometry-driven per-layer KV dtype resolution & shared KV validation helpers (Z6.4).
// Zero llama.cpp dependencies.
//
// In pinned GGML 1579b02, ggml-cuda/fattn.cu:789 caps can_use_vector_kernel at head_dim <= 256;
// quantized KV with head_dim > 256 falls through to BEST_FATTN_KERNEL_MMA_F16 and dequantizes the
// entire K+V cache to F16 scratch on every decode step (2.22x slower at hd=512, nkv=4096).
// Promoting only layers with head_dim_k > 256 || head_dim_v > 256 to F16 eliminates that cliff
// while preserving quantized KV speed/savings on head_dim <= 256 layers (e.g. Gemma-4 SWA).

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace zwaan::native {

inline constexpr int64_t kGpuFaQuantMaxHeadDim = 256;

inline bool is_supported_kv_dtype(ggml_type t) {
    return t == GGML_TYPE_F32
        || t == GGML_TYPE_F16
        || t == GGML_TYPE_Q8_0
        || t == GGML_TYPE_Q5_0
        || t == GGML_TYPE_Q4_0;
}

// Normalized orthogonal Sylvester Walsh-Hadamard matrix H_n (H^T H = I, H^T = H).
inline std::vector<float> generate_sylvester_hadamard(int32_t n) {
    std::vector<float> h(static_cast<size_t>(n) * static_cast<size_t>(n), 0.0f);
    h[0] = 1.0f / std::sqrt(static_cast<float>(n));
    for (int32_t s = 1; s < n; s *= 2) {
        for (int32_t i = 0; i < s; ++i) {
            for (int32_t j = 0; j < s; ++j) {
                const float v = h[static_cast<size_t>(i) * n + j];
                h[static_cast<size_t>(i) * n + (j + s)]     =  v;
                h[static_cast<size_t>(i + s) * n + j]       =  v;
                h[static_cast<size_t>(i + s) * n + (j + s)] = -v;
            }
        }
    }
    return h;
}

// Resolve effective (type_k, type_v) for a single KV-owning attention layer.
// Both K and V are promoted together because fattn.cu:902-906 sets need_f16_K = need_f16_V = true
// whenever MMA_F16 handles a quantized K/V layer with head_dim > 256.
inline std::pair<ggml_type, ggml_type> resolve_layer_kv_dtypes(
        ggml_type req_k,
        ggml_type req_v,
        int64_t   head_dim_k,
        int64_t   head_dim_v,
        bool      on_gpu,
        bool      flash_attn,
        bool      enable_mixed_promote) {
    if (enable_mixed_promote && on_gpu && flash_attn &&
        (ggml_is_quantized(req_k) || ggml_is_quantized(req_v)) &&
        (head_dim_k > kGpuFaQuantMaxHeadDim || head_dim_v > kGpuFaQuantMaxHeadDim)) {
        return {GGML_TYPE_F16, GGML_TYPE_F16};
    }
    return {req_k, req_v};
}

// Populate per-layer effective KV dtypes across `n_layers`.
// Shared KV layers (kv_source >= 0) inherit their source layer's resolved dtypes.
// Recurrent layers (kv_source == -2) retain the requested dtypes (no KV allocated).
// Returns the number of KV-owning layers promoted from quantized to F16.
inline uint32_t resolve_mixed_kv_dtypes(
        int64_t                      n_layers,
        ggml_type                    req_k,
        ggml_type                    req_v,
        int64_t                      default_hd_k,
        int64_t                      default_hd_v,
        const std::vector<int64_t> & hd_k_per_layer,
        const std::vector<int64_t> & hd_v_per_layer,
        const std::vector<int32_t> & kv_source_layer,
        bool                         on_gpu,
        bool                         flash_attn,
        bool                         enable_mixed_promote,
        std::vector<ggml_type> &     out_k,
        std::vector<ggml_type> &     out_v) {
    const size_t n = n_layers > 0 ? static_cast<size_t>(n_layers) : 0u;
    out_k.assign(n, req_k);
    out_v.assign(n, req_v);
    uint32_t promoted = 0;
    auto src_at = [&](int64_t il) -> int32_t {
        return (il >= 0 && il < static_cast<int64_t>(kv_source_layer.size()))
            ? kv_source_layer[static_cast<size_t>(il)] : -1;
    };
    auto hd_at = [&](const std::vector<int64_t> & v, int64_t dflt, int64_t il) -> int64_t {
        return (il >= 0 && il < static_cast<int64_t>(v.size())) ? v[static_cast<size_t>(il)] : dflt;
    };
    for (int64_t il = 0; il < n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        const int32_t src = src_at(il);
        if (src == -2) { continue; }
        if (src >= 0 && src < il) {
            out_k[i] = out_k[static_cast<size_t>(src)];
            out_v[i] = out_v[static_cast<size_t>(src)];
            continue;
        }
        const auto [ek, ev] = resolve_layer_kv_dtypes(
            req_k, req_v,
            hd_at(hd_k_per_layer, default_hd_k, il),
            hd_at(hd_v_per_layer, default_hd_v, il),
            on_gpu, flash_attn, enable_mixed_promote);
        out_k[i] = ek;
        out_v[i] = ev;
        if (ek != req_k || ev != req_v) { ++promoted; }
    }
    return promoted;
}

inline bool validate_kv_per_layer_dtypes(
        int64_t                      n_layers,
        ggml_type                    default_k,
        ggml_type                    default_v,
        int64_t                      default_hd_k,
        int64_t                      default_hd_v,
        const std::vector<int64_t> & hd_k_per_layer,
        const std::vector<int64_t> & hd_v_per_layer,
        const std::vector<int32_t> & kv_source_layer,
        const std::vector<ggml_type> & type_k_per_layer,
        const std::vector<ggml_type> & type_v_per_layer,
        bool                         flash_attn,
        std::string *                err_out,
        int64_t                      default_nh_kv = 0,
        const std::vector<int64_t> & nh_kv_per_layer = {}) {
    auto fail = [&](const std::string & msg) {
        if (err_out) { *err_out = msg; }
        return false;
    };
    if (!type_k_per_layer.empty() && static_cast<int64_t>(type_k_per_layer.size()) != n_layers) {
        return fail("type_k_per_layer size mismatch vs n_layers");
    }
    if (!type_v_per_layer.empty() && static_cast<int64_t>(type_v_per_layer.size()) != n_layers) {
        return fail("type_v_per_layer size mismatch vs n_layers");
    }
    auto tk_at = [&](int64_t il) { return !type_k_per_layer.empty() ? type_k_per_layer[static_cast<size_t>(il)] : default_k; };
    auto tv_at = [&](int64_t il) { return !type_v_per_layer.empty() ? type_v_per_layer[static_cast<size_t>(il)] : default_v; };
    auto hk_at = [&](int64_t il) { return !hd_k_per_layer.empty() ? hd_k_per_layer[static_cast<size_t>(il)] : default_hd_k; };
    auto hv_at = [&](int64_t il) { return !hd_v_per_layer.empty() ? hd_v_per_layer[static_cast<size_t>(il)] : default_hd_v; };
    auto nh_at = [&](int64_t il) { return !nh_kv_per_layer.empty() ? nh_kv_per_layer[static_cast<size_t>(il)] : default_nh_kv; };
    for (int64_t il = 0; il < n_layers; ++il) {
        const int32_t src = !kv_source_layer.empty() ? kv_source_layer[static_cast<size_t>(il)] : -1;
        if (src == -2) { continue; }
        const ggml_type tk = tk_at(il);
        const ggml_type tv = tv_at(il);
        if (!is_supported_kv_dtype(tk)) {
            return fail(std::string("unsupported KV K dtype at layer ") + std::to_string(il) + ": " + ggml_type_name(tk));
        }
        if (!is_supported_kv_dtype(tv)) {
            return fail(std::string("unsupported KV V dtype at layer ") + std::to_string(il) + ": " + ggml_type_name(tv));
        }
        const int64_t bk = ggml_blck_size(tk);
        const int64_t bv = ggml_blck_size(tv);
        const int64_t hk = hk_at(il);
        const int64_t hv = hv_at(il);
        const bool is_latent = (default_nh_kv > 0 && hv == 0 && nh_at(il) == 1);
        if (bk <= 0 || hk <= 0 || (hk % bk) != 0) {
            return fail("KV head_dim_k not divisible by K dtype block size at layer " + std::to_string(il));
        }
        if (!is_latent && (bv <= 0 || hv <= 0 || (hv % bv) != 0)) {
            return fail("KV head_dim_v not divisible by V dtype block size at layer " + std::to_string(il));
        }
        if (src != -1) {
            if (src < 0 || src >= il || kv_source_layer[static_cast<size_t>(src)] != -1) {
                return fail("invalid kv_source_layer mapping at layer " + std::to_string(il) + " -> " + std::to_string(src));
            }
            if (hk_at(src) != hk || hv_at(src) != hv) {
                return fail("kv_source_layer head_dim mismatch at layer " + std::to_string(il) + " -> " + std::to_string(src));
            }
            if (tk_at(src) != tk || tv_at(src) != tv) {
                return fail("kv_source_layer dtype mismatch at layer " + std::to_string(il) + " -> " + std::to_string(src));
            }
        }
        if (!is_latent && !flash_attn && ggml_is_quantized(tv)) {
            return fail("quantized V KV cache (" + std::string(ggml_type_name(tv)) + ") requires flash_attn=true");
        }
        if (flash_attn && (tk == GGML_TYPE_F32 || (!is_latent && tv == GGML_TYPE_F32))) {
            return fail("F32 KV cache is unsupported with flash_attn=true (use F16, Q8_0, Q5_0, or Q4_0)");
        }
    }
    return true;
}

} // namespace zwaan::native
