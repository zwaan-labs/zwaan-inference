// Zwaan Native Contiguous KV Cache implementation (G3.3).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_kv_cache.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace zwaan::native {

namespace {

constexpr int32_t kKvPadQuantum = 256;

inline size_t align_up(size_t val, size_t alignment) {
    if (alignment <= 1) { return val; }
    const size_t rem = val % alignment;
    return rem == 0 ? val : (val + (alignment - rem));
}

inline int32_t pad_up_i32(int32_t v, int32_t q) {
    if (v <= 0) { return q; }
    return ((v + q - 1) / q) * q;
}

bool is_supported_kv_dtype(ggml_type t) {
    return t == GGML_TYPE_F32
        || t == GGML_TYPE_F16
        || t == GGML_TYPE_Q8_0
        || t == GGML_TYPE_Q4_0;
}

// Generate normalized orthogonal Sylvester Walsh-Hadamard matrix H_n (H^T H = I, H^T = H).
// Matches GGML's warp-register FWHT (GGML_HINT_SRC0_IS_HADAMARD) sign convention identically.
std::vector<float> generate_sylvester_hadamard(int32_t n) {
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

} // namespace

bool validate_kv_config(const KvCacheConfig & cfg, std::string * err_out) {
    auto fail = [&](const std::string & msg) {
        if (err_out) { *err_out = msg; }
        return false;
    };
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim_k <= 0 || cfg.head_dim_v <= 0) {
        return fail("invalid KV geometry dimensions");
    }
    if (cfg.n_ctx <= 0 || cfg.n_ctx > (1 << 20)) {
        return fail("invalid KV context length: " + std::to_string(cfg.n_ctx));
    }
    if (cfg.n_seq_max <= 0 || cfg.n_seq_max > 256) {
        return fail("invalid KV n_seq_max: " + std::to_string(cfg.n_seq_max));
    }
    if (!is_supported_kv_dtype(cfg.type_k)) {
        return fail(std::string("unsupported KV K dtype: ") + ggml_type_name(cfg.type_k));
    }
    if (!is_supported_kv_dtype(cfg.type_v)) {
        return fail(std::string("unsupported KV V dtype: ") + ggml_type_name(cfg.type_v));
    }
    const int64_t blck_k = ggml_blck_size(cfg.type_k);
    const int64_t blck_v = ggml_blck_size(cfg.type_v);
    if (blck_k <= 0 || (cfg.head_dim_k % blck_k) != 0) {
        return fail("KV head_dim_k not divisible by K dtype block size");
    }
    if (blck_v <= 0 || (cfg.head_dim_v % blck_v) != 0) {
        return fail("KV head_dim_v not divisible by V dtype block size");
    }
    if (!cfg.n_head_kv_per_layer.empty() && static_cast<int64_t>(cfg.n_head_kv_per_layer.size()) != cfg.n_layers) {
        return fail("n_head_kv_per_layer size mismatch vs n_layers");
    }
    if (!cfg.head_dim_k_per_layer.empty() && static_cast<int64_t>(cfg.head_dim_k_per_layer.size()) != cfg.n_layers) {
        return fail("head_dim_k_per_layer size mismatch vs n_layers");
    }
    if (!cfg.head_dim_v_per_layer.empty() && static_cast<int64_t>(cfg.head_dim_v_per_layer.size()) != cfg.n_layers) {
        return fail("head_dim_v_per_layer size mismatch vs n_layers");
    }
    if (!cfg.kv_source_layer.empty() && static_cast<int64_t>(cfg.kv_source_layer.size()) != cfg.n_layers) {
        return fail("kv_source_layer size mismatch vs n_layers");
    }
    if (!cfg.is_swa_layer.empty() && static_cast<int64_t>(cfg.is_swa_layer.size()) != cfg.n_layers) {
        return fail("is_swa_layer size mismatch vs n_layers");
    }
    auto hd_k_for = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_k_per_layer.empty() ? cfg.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg.head_dim_k;
    };
    auto hd_v_for = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_v_per_layer.empty() ? cfg.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg.head_dim_v;
    };
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const int64_t hk = hd_k_for(il);
        const int64_t hv = hd_v_for(il);
        if (hk <= 0 || (hk % blck_k) != 0) {
            return fail("KV head_dim_k not divisible by K dtype block size at layer " + std::to_string(il));
        }
        if (hv <= 0 || (hv % blck_v) != 0) {
            return fail("KV head_dim_v not divisible by V dtype block size at layer " + std::to_string(il));
        }
        if (!cfg.kv_source_layer.empty()) {
            const int32_t src = cfg.kv_source_layer[static_cast<size_t>(il)];
            if (src == -2) {
                continue; // recurrent / non-attention layer owns no KV cache
            }
            if (src != -1) {
                if (src < 0 || src >= il || cfg.kv_source_layer[static_cast<size_t>(src)] != -1) {
                    return fail("invalid kv_source_layer mapping at layer " + std::to_string(il) +
                                " -> " + std::to_string(src));
                }
                if (hd_k_for(src) != hk || hd_v_for(src) != hv) {
                    return fail("kv_source_layer head_dim mismatch at layer " + std::to_string(il) +
                                " -> " + std::to_string(src));
                }
            }
        }
    }
    // Standard attention requires ggml_cont(ggml_transpose(V)) when v_trans=false, which GGML
    // cannot perform on quantized V tensors; FlashAttention supports quantized K/V directly.
    if (!cfg.flash_attn && ggml_is_quantized(cfg.type_v)) {
        return fail("quantized V KV cache (" + std::string(ggml_type_name(cfg.type_v)) +
                    ") requires flash_attn=true");
    }
    // ggml_flash_attn_ext rejects F32 K/V without casting; require F16/Q8_0/Q4_0 for FA.
    if (cfg.flash_attn && (cfg.type_k == GGML_TYPE_F32 || cfg.type_v == GGML_TYPE_F32)) {
        return fail("F32 KV cache is unsupported with flash_attn=true (use F16, Q8_0, or Q4_0)");
    }
    return true;
}

NativeKvCache::~NativeKvCache() {
    destroy();
}

void NativeKvCache::destroy() {
    if (pool_) {
        for (const auto & h : pool_handles_) {
            if (h.valid()) {
                pool_->release(h, nullptr);
            }
        }
    }
    pool_handles_.clear();
    k_layers_.clear();
    v_layers_.clear();
    k_rot_   = nullptr;
    v_rot_   = nullptr;
    n_rot_k_ = 0;
    n_rot_v_ = 0;
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    pool_             = nullptr;
    kv_size_pad_      = 0;
    n_used_           = 0;
    total_cells_used_ = 0;
    free_cursor_      = 0;
    total_bytes_      = 0;
    on_gpu_           = false;
    allocated_        = false;
    cell_seq_id_.clear();
    cell_pos_.clear();
    swa_ring_active_ = false;
    swa_cap_         = 0;
    layer_swa_ring_.clear();
    swa_cell_pos_.clear();
    seq_active_.clear();
    seq_n_used_.clear();
    seq_cells_.clear();
}

bool NativeKvCache::allocate(
        ZwaanBufferPool &     pool,
        ggml_backend_dev_t    gpu_device,
        const KvCacheConfig & cfg,
        std::string *         err_out) {
    destroy();
    if (!validate_kv_config(cfg, err_out)) {
        return false;
    }

    const bool use_gpu = cfg.kv_offload && (gpu_device != nullptr);
    ggml_backend_buffer_type_t buft = use_gpu
        ? ggml_backend_dev_buffer_type(gpu_device)
        : ggml_backend_cpu_buffer_type();
    if (!buft) {
        if (err_out) { *err_out = "null buffer type for KV cache allocation"; }
        return false;
    }

    cfg_         = cfg;
    kv_size_pad_ = pad_up_i32(cfg.n_ctx, kKvPadQuantum);
    on_gpu_      = use_gpu;
    pool_        = &pool;

    // Enable SWA circular ring buffer only in single-seq contiguous mode when capacity shrinks
    // strictly below global kv_size_pad_ and no global layer shares a KV slab with an SWA layer.
    swa_ring_active_ = false;
    swa_cap_ = 0;
    layer_swa_ring_.assign(static_cast<size_t>(cfg.n_layers), 0u);
    if (cfg.enable_swa_ring && cfg.n_seq_max == 1 && cfg.sliding_window > 0 && !cfg.is_swa_layer.empty()) {
        const int64_t raw_cap = cfg.sliding_window + static_cast<int64_t>(std::max<int32_t>(cfg.n_ubatch, 1));
        if (raw_cap > 0 && raw_cap < kv_size_pad_) {
            const int32_t cand_cap = std::min<int32_t>(kv_size_pad_, pad_up_i32(static_cast<int32_t>(raw_cap), kKvPadQuantum));
            if (cand_cap < kv_size_pad_) {
                bool any_swa_owner = false;
                bool mixed_share = false;
                for (int64_t il = 0; il < cfg.n_layers; ++il) {
                    const int32_t src = kv_source_at(static_cast<int32_t>(il));
                    if (src == -1 && cfg.is_swa_layer[static_cast<size_t>(il)] != 0) {
                        layer_swa_ring_[static_cast<size_t>(il)] = 1u;
                        any_swa_owner = true;
                    }
                }
                for (int64_t il = 0; il < cfg.n_layers; ++il) {
                    const int32_t src = kv_source_at(static_cast<int32_t>(il));
                    if (src >= 0 && src < cfg.n_layers) {
                        const bool cur_swa = (cfg.is_swa_layer[static_cast<size_t>(il)] != 0);
                        const bool own_swa = (layer_swa_ring_[static_cast<size_t>(src)] != 0);
                        if (cur_swa != own_swa) {
                            mixed_share = true;
                            break;
                        }
                        layer_swa_ring_[static_cast<size_t>(il)] = own_swa ? 1u : 0u;
                    }
                }
                if (any_swa_owner && !mixed_share) {
                    swa_ring_active_ = true;
                    swa_cap_ = cand_cap;
                } else {
                    std::fill(layer_swa_ring_.begin(), layer_swa_ring_.end(), 0u);
                }
            }
        }
    }

    const size_t n_tensors = static_cast<size_t>(cfg.n_layers) * 2u + 2u;
    ggml_init_params gp{};
    gp.mem_size   = ggml_tensor_overhead() * (n_tensors + 4) + 2048;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = true;
    ggml_ctx_     = ggml_init(gp);
    if (!ggml_ctx_) {
        destroy();
        if (err_out) { *err_out = "ggml_init failed for KV metadata context"; }
        return false;
    }

    // Capability-based Walsh-Hadamard rotation sizing for quantized KV (P8).
    // Rotates channel outliers across 64-dim (or power-of-2) blocks dividing every KV-owning layer's head_dim.
    auto compute_common_rot = [&](bool is_k) -> int32_t {
        int64_t base_hd = is_k ? cfg.head_dim_k : cfg.head_dim_v;
        if ((base_hd % 64) != 0) { return 0; }
        int32_t rot = 64;
        while ((base_hd % (2 * rot)) == 0) {
            rot *= 2;
        }
        while (rot >= 64) {
            bool all_ok = true;
            for (int64_t il = 0; il < cfg.n_layers; ++il) {
                if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
                const int64_t hd = is_k ? head_dim_k_at(static_cast<int32_t>(il))
                                        : head_dim_v_at(static_cast<int32_t>(il));
                if ((hd % rot) != 0) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) { return rot; }
            rot /= 2;
        }
        return 0;
    };
    if (cfg.enable_kv_rotation && ggml_is_quantized(cfg.type_k)) {
        n_rot_k_ = compute_common_rot(true);
    }
    if (cfg.enable_kv_rotation && ggml_is_quantized(cfg.type_v)) {
        const int32_t common_v = compute_common_rot(false);
        n_rot_v_ = (common_v >= 64) ? 64 : 0;
    }

    size_t rot_total = 0;
    size_t k_rot_off = 0;
    size_t v_rot_off = 0;
    const size_t align_rot = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);
    if (n_rot_k_ > 0) {
        k_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_k_, n_rot_k_);
        ggml_set_name(k_rot_, "zwaan_kv_rot_k");
        k_rot_off = 0;
        rot_total = align_up(ggml_backend_buft_get_alloc_size(buft, k_rot_), align_rot);
    }
    if (n_rot_v_ > 0) {
        if (k_rot_ && n_rot_v_ == n_rot_k_) {
            // Share single 16 KiB orthogonal matrix tensor across both K and V and all layers!
            v_rot_ = k_rot_;
        } else {
            v_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_v_, n_rot_v_);
            ggml_set_name(v_rot_, "zwaan_kv_rot_v");
            v_rot_off = align_up(rot_total, align_rot);
            rot_total = align_up(v_rot_off + ggml_backend_buft_get_alloc_size(buft, v_rot_), align_rot);
        }
    }

    const size_t  align        = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);

    k_layers_.resize(static_cast<size_t>(cfg.n_layers), nullptr);
    v_layers_.resize(static_cast<size_t>(cfg.n_layers), nullptr);
    std::vector<size_t> k_offs(static_cast<size_t>(cfg.n_layers), 0);
    std::vector<size_t> v_offs(static_cast<size_t>(cfg.n_layers), 0);

    size_t k_total = 0;
    size_t v_total = 0;
    char name_buf[64];
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        if (kv_source_at(static_cast<int32_t>(il)) != -1) {
            continue; // shared KV layer aliases earlier layer; -2 = recurrent layer (no KV)
        }
        const int64_t hkv_l      = n_head_kv_at(static_cast<int32_t>(il));
        const int64_t n_embd_k_l = hkv_l * head_dim_k_at(static_cast<int32_t>(il));
        const int64_t n_embd_v_l = hkv_l * head_dim_v_at(static_cast<int32_t>(il));
        const int32_t cap_l = layer_kv_capacity(static_cast<int32_t>(il));
        ggml_tensor * tk = ggml_new_tensor_2d(ggml_ctx_, cfg.type_k, n_embd_k_l, cap_l);
        ggml_tensor * tv = ggml_new_tensor_2d(ggml_ctx_, cfg.type_v, n_embd_v_l, cap_l);
        if (!tk || !tv) {
            destroy();
            if (err_out) { *err_out = "failed to allocate KV tensor headers"; }
            return false;
        }
        std::snprintf(name_buf, sizeof(name_buf), "zwaan_k_cache-%lld", static_cast<long long>(il));
        ggml_set_name(tk, name_buf);
        std::snprintf(name_buf, sizeof(name_buf), "zwaan_v_cache-%lld", static_cast<long long>(il));
        ggml_set_name(tv, name_buf);

        k_layers_[static_cast<size_t>(il)] = tk;
        v_layers_[static_cast<size_t>(il)] = tv;

        k_offs[static_cast<size_t>(il)] = align_up(k_total, align);
        k_total = align_up(k_offs[static_cast<size_t>(il)] + ggml_backend_buft_get_alloc_size(buft, tk), align);

        v_offs[static_cast<size_t>(il)] = align_up(v_total, align);
        v_total = align_up(v_offs[static_cast<size_t>(il)] + ggml_backend_buft_get_alloc_size(buft, tv), align);
    }

    const BufferClass cls = use_gpu ? BufferClass::ContextMutableGpu : BufferClass::ContextMutableHost;
    std::vector<BatchAllocSpec> specs(rot_total > 0 ? 3 : 2);
    specs[0].cls        = cls;
    specs[0].buft       = buft;
    specs[0].size_bytes = k_total;
    specs[0].label      = "kv_cache_k";
    specs[1].cls        = cls;
    specs[1].buft       = buft;
    specs[1].size_bytes = v_total;
    specs[1].label      = "kv_cache_v";
    if (rot_total > 0) {
        specs[2].cls        = cls;
        specs[2].buft       = buft;
        specs[2].size_bytes = rot_total;
        specs[2].label      = "kv_rot_hadamard";
    }

    std::string batch_err;
    if (!pool.acquire_batch(specs, pool_handles_, &batch_err)) {
        destroy();
        if (err_out) { *err_out = "KV cache ZwaanBufferPool allocation failed: " + batch_err; }
        return false;
    }

    // Bind every layer's K and V tensor header into the pooled buffers and zero-initialize.
    uint8_t * k_base = static_cast<uint8_t *>(pool_handles_[0].base);
    uint8_t * v_base = static_cast<uint8_t *>(pool_handles_[1].base);
    ggml_backend_buffer_clear(pool_handles_[0].buffer, 0);
    ggml_backend_buffer_clear(pool_handles_[1].buffer, 0);

    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        if (kv_source_at(static_cast<int32_t>(il)) != -1) {
            continue;
        }
        if (ggml_backend_tensor_alloc(pool_handles_[0].buffer, k_layers_[i], k_base + k_offs[i]) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(pool_handles_[1].buffer, v_layers_[i], v_base + v_offs[i]) != GGML_STATUS_SUCCESS) {
            destroy();
            if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for KV cache layer " + std::to_string(il); }
            return false;
        }
    }
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const int32_t src = kv_source_at(static_cast<int32_t>(il));
        if (src >= 0 && src < cfg.n_layers) {
            k_layers_[static_cast<size_t>(il)] = k_layers_[static_cast<size_t>(src)];
            v_layers_[static_cast<size_t>(il)] = v_layers_[static_cast<size_t>(src)];
        }
    }

    if (rot_total > 0) {
        ggml_backend_buffer_set_usage(pool_handles_[2].buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t * rot_base = static_cast<uint8_t *>(pool_handles_[2].base);
        if (k_rot_) {
            if (ggml_backend_tensor_alloc(pool_handles_[2].buffer, k_rot_, rot_base + k_rot_off) != GGML_STATUS_SUCCESS) {
                destroy();
                if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for k_rot"; }
                return false;
            }
            const auto h = generate_sylvester_hadamard(n_rot_k_);
            ggml_backend_tensor_set(k_rot_, h.data(), 0, h.size() * sizeof(float));
        }
        if (v_rot_ && v_rot_ != k_rot_) {
            if (ggml_backend_tensor_alloc(pool_handles_[2].buffer, v_rot_, rot_base + v_rot_off) != GGML_STATUS_SUCCESS) {
                destroy();
                if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for v_rot"; }
                return false;
            }
            const auto h = generate_sylvester_hadamard(n_rot_v_);
            ggml_backend_tensor_set(v_rot_, h.data(), 0, h.size() * sizeof(float));
        }
    }

    total_bytes_ = pool_handles_[0].capacity + pool_handles_[1].capacity +
                   (rot_total > 0 ? pool_handles_[2].capacity : 0);
    n_used_           = 0;
    total_cells_used_ = 0;
    free_cursor_      = 0;
    cell_seq_id_.assign(static_cast<size_t>(kv_size_pad_), -1);
    cell_pos_.assign(static_cast<size_t>(kv_size_pad_), -1);
    if (swa_ring_active_) {
        swa_cell_pos_.assign(static_cast<size_t>(swa_cap_), -1);
    } else {
        swa_cell_pos_.clear();
    }
    seq_active_.assign(static_cast<size_t>(cfg_.n_seq_max), false);
    seq_active_[0] = true;
    seq_n_used_.assign(static_cast<size_t>(cfg_.n_seq_max), 0);
    seq_cells_.assign(static_cast<size_t>(cfg_.n_seq_max), {});
    allocated_        = true;
    return true;
}

bool NativeKvCache::create_seq(int32_t requested_seq_id, int32_t & out_seq_id, std::string * err_out) {
    if (!allocated_) {
        if (err_out) { *err_out = "KV cache is not allocated"; }
        return false;
    }
    int32_t chosen = requested_seq_id;
    if (chosen < 0) {
        if (chosen != -1) {
            if (err_out) { *err_out = "invalid negative seq_id"; }
            return false;
        }
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (!seq_active_[static_cast<size_t>(s)]) {
                chosen = s;
                break;
            }
        }
        if (chosen < 0) {
            if (err_out) { *err_out = "no free sequence slots (n_seq_max=" + std::to_string(cfg_.n_seq_max) + ")"; }
            return false;
        }
    } else {
        if (chosen >= cfg_.n_seq_max) {
            if (err_out) { *err_out = "seq_id exceeds n_seq_max=" + std::to_string(cfg_.n_seq_max); }
            return false;
        }
        if (seq_active_[static_cast<size_t>(chosen)]) {
            if (err_out) { *err_out = "seq_id " + std::to_string(chosen) + " is already active"; }
            return false;
        }
    }
    seq_active_[static_cast<size_t>(chosen)] = true;
    seq_n_used_[static_cast<size_t>(chosen)] = 0;
    seq_cells_[static_cast<size_t>(chosen)].clear();
    if (swa_ring_active_ && chosen == 0) {
        std::fill(swa_cell_pos_.begin(), swa_cell_pos_.end(), -1);
    }
    out_seq_id = chosen;
    return true;
}

bool NativeKvCache::destroy_seq(int32_t seq_id, std::string * err_out) {
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seq_active_[static_cast<size_t>(seq_id)]) {
        if (err_out) { *err_out = "cannot destroy inactive or out-of-range seq_id " + std::to_string(seq_id); }
        return false;
    }
    for (int32_t c : seq_cells_[static_cast<size_t>(seq_id)]) {
        if (c >= 0 && c < kv_size_pad_) {
            cell_seq_id_[static_cast<size_t>(c)] = -1;
            cell_pos_[static_cast<size_t>(c)]    = -1;
            total_cells_used_ = std::max<int32_t>(0, total_cells_used_ - 1);
            free_cursor_      = std::min<int32_t>(free_cursor_, c);
        }
    }
    seq_cells_[static_cast<size_t>(seq_id)].clear();
    seq_n_used_[static_cast<size_t>(seq_id)] = 0;
    seq_active_[static_cast<size_t>(seq_id)] = false;
    if (swa_ring_active_ && seq_id == 0) {
        std::fill(swa_cell_pos_.begin(), swa_cell_pos_.end(), -1);
    }
    n_used_ = total_cells_used_;
    return true;
}

bool NativeKvCache::reset_seq(int32_t seq_id, std::string * err_out) {
    if (!allocated_ || seq_id < 0 || seq_id >= cfg_.n_seq_max || !seq_active_[static_cast<size_t>(seq_id)]) {
        if (err_out) { *err_out = "cannot reset inactive or out-of-range seq_id " + std::to_string(seq_id); }
        return false;
    }
    for (int32_t c : seq_cells_[static_cast<size_t>(seq_id)]) {
        if (c >= 0 && c < kv_size_pad_) {
            cell_seq_id_[static_cast<size_t>(c)] = -1;
            cell_pos_[static_cast<size_t>(c)]    = -1;
            total_cells_used_ = std::max<int32_t>(0, total_cells_used_ - 1);
            free_cursor_      = std::min<int32_t>(free_cursor_, c);
        }
    }
    seq_cells_[static_cast<size_t>(seq_id)].clear();
    seq_n_used_[static_cast<size_t>(seq_id)] = 0;
    if (swa_ring_active_ && seq_id == 0) {
        std::fill(swa_cell_pos_.begin(), swa_cell_pos_.end(), -1);
    }
    n_used_ = total_cells_used_;
    return true;
}

bool NativeKvCache::is_seq_active(int32_t seq_id) const {
    return allocated_ && seq_id >= 0 && seq_id < cfg_.n_seq_max && seq_active_[static_cast<size_t>(seq_id)];
}

int32_t NativeKvCache::seq_n_used(int32_t seq_id) const {
    if (!is_seq_active(seq_id)) { return 0; }
    return seq_n_used_[static_cast<size_t>(seq_id)];
}

int32_t NativeKvCache::seq_pos_max(int32_t seq_id) const {
    if (!is_seq_active(seq_id)) { return -1; }
    const int32_t used = seq_n_used_[static_cast<size_t>(seq_id)];
    return used > 0 ? (used - 1) : -1;
}

bool NativeKvCache::is_contiguous_single_seq() const {
    return allocated_ && cfg_.n_seq_max == 1 && seq_active_[0];
}

bool NativeKvCache::prepare_batch_write(
        const int32_t * seq_ids,
        const int32_t * positions,
        size_t          n_tokens,
        BatchKvPlan &   plan) {
    plan = BatchKvPlan{};
    if (!allocated_) {
        plan.error = "KV cache is not allocated";
        return false;
    }
    if (!positions || n_tokens == 0) {
        plan.error = "empty batch or null positions";
        return false;
    }
    plan.saved_seq_n_used = seq_n_used_;
    plan.kv_idxs.reserve(n_tokens);
    plan.seq_ids.reserve(n_tokens);
    plan.positions.reserve(n_tokens);

    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t s = seq_ids ? seq_ids[i] : 0;
        const int32_t p = positions[i];
        if (s < 0 || s >= cfg_.n_seq_max || !seq_active_[static_cast<size_t>(s)]) {
            abort_batch_write(plan);
            plan.invalid_seq = true;
            plan.error = "invalid or inactive seq_id " + std::to_string(s);
            return false;
        }
        if (p < 0 || p >= cfg_.n_ctx) {
            const bool is_ovf = (p >= cfg_.n_ctx);
            abort_batch_write(plan);
            plan.overflow = is_ovf;
            plan.error = is_ovf
                ? ("context overflow: pos=" + std::to_string(p) + " >= n_ctx=" + std::to_string(cfg_.n_ctx))
                : ("invalid negative pos=" + std::to_string(p));
            return false;
        }
        for (size_t k = 0; k < i; ++k) {
            if (plan.seq_ids[k] == s && plan.positions[k] == p) {
                abort_batch_write(plan);
                plan.error = "duplicate (seq_id, pos) in batch: (" + std::to_string(s) + ", " + std::to_string(p) + ")";
                return false;
            }
        }
        const size_t su = static_cast<size_t>(s);
        if (p > seq_n_used_[su]) {
            abort_batch_write(plan);
            plan.error = "non-contiguous KV gap for seq_id " + std::to_string(s) +
                         ": pos=" + std::to_string(p) + " > n_used=" + std::to_string(seq_n_used_[su]);
            return false;
        }
        if (swa_ring_active_) {
            const int32_t prev_max = seq_n_used_[su] - 1;
            const int32_t max_retained_back = swa_cap_ - static_cast<int32_t>(cfg_.sliding_window) + 1;
            if (p < seq_n_used_[su] && prev_max >= swa_cap_ && (prev_max - p) >= max_retained_back) {
                abort_batch_write(plan);
                plan.error = "SWA ring overwrite reaches evicted history at pos=" + std::to_string(p);
                return false;
            }
            const int32_t sslot = p % swa_cap_;
            for (const auto & sv : plan.saved_swa_slots) {
                if (sv.first == sslot) {
                    abort_batch_write(plan);
                    plan.error = "SWA ring slot collision inside batch at pos=" + std::to_string(p);
                    return false;
                }
            }
            plan.saved_swa_slots.emplace_back(sslot, swa_cell_pos_[static_cast<size_t>(sslot)]);
            swa_cell_pos_[static_cast<size_t>(sslot)] = p;
        }

        int32_t phys = -1;
        if (p < seq_n_used_[su]) {
            plan.is_overwrite = true;
            phys = seq_cells_[su][static_cast<size_t>(p)];
        } else {
            if (total_cells_used_ >= cfg_.n_ctx) {
                abort_batch_write(plan);
                plan.overflow = true;
                plan.error = "context overflow: KV pool capacity exhausted (n_ctx=" + std::to_string(cfg_.n_ctx) + ")";
                return false;
            }
            while (free_cursor_ < kv_size_pad_ && cell_seq_id_[static_cast<size_t>(free_cursor_)] != -1) {
                ++free_cursor_;
            }
            if (free_cursor_ >= kv_size_pad_) {
                free_cursor_ = 0;
                while (free_cursor_ < kv_size_pad_ && cell_seq_id_[static_cast<size_t>(free_cursor_)] != -1) {
                    ++free_cursor_;
                }
            }
            if (free_cursor_ >= kv_size_pad_) {
                abort_batch_write(plan);
                plan.overflow = true;
                plan.error = "KV physical pool full";
                return false;
            }
            phys = free_cursor_;
            cell_seq_id_[static_cast<size_t>(phys)] = s;
            cell_pos_[static_cast<size_t>(phys)]    = p;
            seq_cells_[su].push_back(phys);
            seq_n_used_[su] = p + 1;
            ++total_cells_used_;
            ++free_cursor_;
            plan.allocated_cells.push_back(phys);
        }
        plan.kv_idxs.push_back(static_cast<int64_t>(phys));
        plan.seq_ids.push_back(s);
        plan.positions.push_back(p);
    }

    int32_t hi = kv_size_pad_ - 1;
    while (hi > 0 && cell_seq_id_[static_cast<size_t>(hi)] == -1) {
        --hi;
    }
    plan.active_kv_pad = active_kv_padded(hi + 1);
    n_used_            = total_cells_used_;
    plan.ok            = true;
    return true;
}

void NativeKvCache::commit_batch_write(const BatchKvPlan & /*plan*/) {
    n_used_ = total_cells_used_;
}

void NativeKvCache::abort_batch_write(const BatchKvPlan & plan) {
    for (auto it = plan.allocated_cells.rbegin(); it != plan.allocated_cells.rend(); ++it) {
        const int32_t c = *it;
        if (c >= 0 && c < kv_size_pad_) {
            cell_seq_id_[static_cast<size_t>(c)] = -1;
            cell_pos_[static_cast<size_t>(c)]    = -1;
            total_cells_used_ = std::max<int32_t>(0, total_cells_used_ - 1);
            free_cursor_      = std::min<int32_t>(free_cursor_, c);
        }
    }
    for (auto it = plan.saved_swa_slots.rbegin(); it != plan.saved_swa_slots.rend(); ++it) {
        if (it->first >= 0 && it->first < static_cast<int32_t>(swa_cell_pos_.size())) {
            swa_cell_pos_[static_cast<size_t>(it->first)] = it->second;
        }
    }
    if (plan.saved_seq_n_used.size() == seq_n_used_.size()) {
        seq_n_used_ = plan.saved_seq_n_used;
        for (size_t s = 0; s < seq_cells_.size(); ++s) {
            seq_cells_[s].resize(static_cast<size_t>(seq_n_used_[s]));
        }
    }
    n_used_ = total_cells_used_;
}

int32_t NativeKvCache::active_kv_padded(int32_t pos_end_exclusive) const {
    const int32_t padded = pad_up_i32(std::max<int32_t>(pos_end_exclusive, 1), kKvPadQuantum);
    return std::min<int32_t>(padded, kv_size_pad_);
}

KvCacheView NativeKvCache::view() const {
    KvCacheView v{};
    v.k_layers    = k_layers_.empty() ? nullptr : k_layers_.data();
    v.v_layers    = v_layers_.empty() ? nullptr : v_layers_.data();
    v.n_layers    = cfg_.n_layers;
    v.n_head_kv   = cfg_.n_head_kv;
    v.head_dim_k  = cfg_.head_dim_k;
    v.head_dim_v  = cfg_.head_dim_v;
    v.n_ctx       = cfg_.n_ctx;
    v.kv_size_pad = kv_size_pad_;
    v.n_used      = n_used_;
    v.type_k      = cfg_.type_k;
    v.type_v      = cfg_.type_v;
    v.page_size   = 0;
    v.on_gpu      = on_gpu_;
    return v;
}

KvWriteCheck NativeKvCache::check_write_range(int32_t pos_start, int32_t n_tokens) const {
    if (!allocated_) {
        return {false, false, "KV cache is not allocated"};
    }
    if (pos_start < 0 || n_tokens <= 0) {
        return {false, false, "invalid KV write range (pos_start=" + std::to_string(pos_start) +
                              ", n_tokens=" + std::to_string(n_tokens) + ")"};
    }
    if (pos_start > cfg_.n_ctx || n_tokens > cfg_.n_ctx - pos_start) {
        std::ostringstream oss;
        oss << "context overflow: write [" << pos_start << ", " << (static_cast<int64_t>(pos_start) + n_tokens)
            << ") exceeds n_ctx=" << cfg_.n_ctx;
        return {false, false, oss.str()};
    }
    const int32_t cur_used = seq_n_used(0);
    if (pos_start > cur_used) {
        std::ostringstream oss;
        oss << "non-contiguous KV gap: pos_start=" << pos_start << " > n_used=" << cur_used;
        return {false, false, oss.str()};
    }
    return {true, pos_start < cur_used, {}};
}

void NativeKvCache::commit_write(int32_t pos_start, int32_t n_tokens) {
    if (!is_seq_active(0)) { return; }
    const int32_t end_pos = pos_start + n_tokens;
    for (int32_t p = seq_n_used_[0]; p < end_pos && p < kv_size_pad_; ++p) {
        cell_seq_id_[static_cast<size_t>(p)] = 0;
        cell_pos_[static_cast<size_t>(p)]    = p;
        if (swa_ring_active_) {
            swa_cell_pos_[static_cast<size_t>(p % swa_cap_)] = p;
        }
        seq_cells_[0].push_back(p);
        ++total_cells_used_;
        free_cursor_ = std::max<int32_t>(free_cursor_, p + 1);
    }
    if (end_pos > seq_n_used_[0]) {
        seq_n_used_[0] = end_pos;
    }
    n_used_ = total_cells_used_;
}

void NativeKvCache::clear() {
    for (size_t s = 0; s < seq_cells_.size(); ++s) {
        for (int32_t c : seq_cells_[s]) {
            if (c >= 0 && c < kv_size_pad_) {
                cell_seq_id_[static_cast<size_t>(c)] = -1;
                cell_pos_[static_cast<size_t>(c)]    = -1;
            }
        }
        seq_cells_[s].clear();
        seq_n_used_[s] = 0;
    }
    total_cells_used_ = 0;
    if (swa_ring_active_) {
        std::fill(swa_cell_pos_.begin(), swa_cell_pos_.end(), -1);
    }
    n_used_           = 0;
    free_cursor_      = 0;
}

bool NativeKvCache::truncate(int32_t new_n_used) {
    if (!is_seq_active(0) || new_n_used < 0 || new_n_used > seq_n_used_[0]) {
        return false;
    }
    if (swa_ring_active_ && new_n_used < seq_n_used_[0]) {
        const int32_t prev_max = seq_n_used_[0] - 1;
        const int32_t max_retained_back = swa_cap_ - static_cast<int32_t>(cfg_.sliding_window) + 1;
        if (prev_max >= swa_cap_ && (prev_max - new_n_used) >= max_retained_back) {
            return false;
        }
        for (int32_t p = new_n_used; p < seq_n_used_[0]; ++p) {
            swa_cell_pos_[static_cast<size_t>(p % swa_cap_)] = -1;
        }
    }
    while (static_cast<int32_t>(seq_cells_[0].size()) > new_n_used) {
        const int32_t c = seq_cells_[0].back();
        seq_cells_[0].pop_back();
        if (c >= 0 && c < kv_size_pad_) {
            cell_seq_id_[static_cast<size_t>(c)] = -1;
            cell_pos_[static_cast<size_t>(c)]    = -1;
            total_cells_used_ = std::max<int32_t>(0, total_cells_used_ - 1);
            free_cursor_      = std::min<int32_t>(free_cursor_, c);
        }
    }
    seq_n_used_[0] = new_n_used;
    n_used_        = total_cells_used_;
    return true;
}

KvRollbackStatus NativeKvCache::rollback_range(int32_t pos_min, int32_t pos_max) {
    return rollback_seq_range(0, pos_min, pos_max);
}

KvRollbackStatus NativeKvCache::rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max) {
    if (!allocated_) { return KvRollbackStatus::InvalidRange; }
    if (seq_id == -1) {
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (!seq_active_[static_cast<size_t>(s)]) { continue; }
            const KvRollbackStatus st = rollback_seq_range(s, pos_min, pos_max);
            if (st != KvRollbackStatus::Ok) { return st; }
        }
        return KvRollbackStatus::Ok;
    }
    if (!is_seq_active(seq_id)) { return KvRollbackStatus::InvalidRange; }
    const size_t su = static_cast<size_t>(seq_id);
    const int32_t cur_used = seq_n_used_[su];
    const int32_t p0 = std::max<int32_t>(0, pos_min);
    const int32_t p1 = (pos_max < 0 || pos_max > cur_used) ? cur_used : pos_max;
    if (pos_max >= 0 && pos_max < p0) {
        return KvRollbackStatus::InvalidRange;
    }
    if (p0 >= cur_used || p0 >= p1) {
        return KvRollbackStatus::Ok;
    }
    if (p1 >= cur_used) {
        if (swa_ring_active_ && seq_id == 0) {
            const int32_t prev_max = cur_used - 1;
            const int32_t max_retained_back = swa_cap_ - static_cast<int32_t>(cfg_.sliding_window) + 1;
            if (prev_max >= swa_cap_ && (prev_max - p0) >= max_retained_back) {
                return KvRollbackStatus::NonContiguousHole;
            }
            for (int32_t p = p0; p < cur_used; ++p) {
                swa_cell_pos_[static_cast<size_t>(p % swa_cap_)] = -1;
            }
        }
        while (static_cast<int32_t>(seq_cells_[su].size()) > p0) {
            const int32_t c = seq_cells_[su].back();
            seq_cells_[su].pop_back();
            if (c >= 0 && c < kv_size_pad_) {
                cell_seq_id_[static_cast<size_t>(c)] = -1;
                cell_pos_[static_cast<size_t>(c)]    = -1;
                total_cells_used_ = std::max<int32_t>(0, total_cells_used_ - 1);
                free_cursor_      = std::min<int32_t>(free_cursor_, c);
            }
        }
        seq_n_used_[su] = p0;
        n_used_         = total_cells_used_;
        return KvRollbackStatus::Ok;
    }
    return KvRollbackStatus::NonContiguousHole;
}

ggml_tensor * NativeKvCache::build_k_write_view(
        ggml_context * ctx, int32_t il, int32_t pos_start, int32_t n_tokens) const {
    ggml_tensor * k = k_layers_[static_cast<size_t>(il)];
    const size_t offset = static_cast<size_t>(pos_start) * k->nb[1];
    return ggml_view_2d(ctx, k, k->ne[0], n_tokens, k->nb[1], offset);
}

ggml_tensor * NativeKvCache::build_v_write_view(
        ggml_context * ctx, int32_t il, int32_t pos_start, int32_t n_tokens) const {
    ggml_tensor * v = v_layers_[static_cast<size_t>(il)];
    const size_t offset = static_cast<size_t>(pos_start) * v->nb[1];
    return ggml_view_2d(ctx, v, v->ne[0], n_tokens, v->nb[1], offset);
}

ggml_tensor * NativeKvCache::build_k_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
    const int32_t eff = (kv_source_at(il) >= 0) ? kv_source_at(il) : il;
    ggml_tensor * k = k_layers_[static_cast<size_t>(eff)];
    const int64_t hkv = n_head_kv_at(eff);
    const int64_t hd_k = head_dim_k_at(eff);
    const int64_t n_embd_k = hkv * hd_k;
    const int32_t cap = layer_kv_capacity(eff);
    const int32_t eff_n_kv = std::min<int32_t>(n_kv, cap);
    return ggml_view_4d(
        ctx, k,
        hd_k, hkv, eff_n_kv, 1,
        ggml_row_size(cfg_.type_k, hd_k),
        ggml_row_size(cfg_.type_k, n_embd_k),
        ggml_row_size(cfg_.type_k, n_embd_k * cap),
        0);
}

ggml_tensor * NativeKvCache::build_v_read_view(ggml_context * ctx, int32_t il, int32_t n_kv) const {
    const int32_t eff = (kv_source_at(il) >= 0) ? kv_source_at(il) : il;
    ggml_tensor * v = v_layers_[static_cast<size_t>(eff)];
    const int64_t hkv = n_head_kv_at(eff);
    const int64_t hd_v = head_dim_v_at(eff);
    const int64_t n_embd_v = hkv * hd_v;
    const int32_t cap = layer_kv_capacity(eff);
    const int32_t eff_n_kv = std::min<int32_t>(n_kv, cap);
    return ggml_view_4d(
        ctx, v,
        hd_v, hkv, eff_n_kv, 1,
        ggml_row_size(cfg_.type_v, hd_v),
        ggml_row_size(cfg_.type_v, n_embd_v),
        ggml_row_size(cfg_.type_v, n_embd_v * cap),
        0);
}

bool NativeKvCache::copy_layer_k_to_host(int32_t il, int32_t n_rows, std::vector<uint8_t> & out) const {
    if (!allocated_ || il < 0 || il >= cfg_.n_layers || n_rows < 0 || n_rows > layer_kv_capacity(il)) {
        return false;
    }
    ggml_tensor * k = k_layers_[static_cast<size_t>(il)];
    const size_t nbytes = static_cast<size_t>(n_rows) * k->nb[1];
    out.resize(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(k, out.data(), 0, nbytes);
    }
    return true;
}

bool NativeKvCache::copy_layer_v_to_host(int32_t il, int32_t n_rows, std::vector<uint8_t> & out) const {
    if (!allocated_ || il < 0 || il >= cfg_.n_layers || n_rows < 0 || n_rows > layer_kv_capacity(il)) {
        return false;
    }
    ggml_tensor * v = v_layers_[static_cast<size_t>(il)];
    const size_t nbytes = static_cast<size_t>(n_rows) * v->nb[1];
    out.resize(nbytes);
    if (nbytes > 0) {
        ggml_backend_tensor_get(v, out.data(), 0, nbytes);
    }
    return true;
}

} // namespace zwaan::native
