// Zwaan Native Heterogeneous Paged KV Cache — Allocation & Ownership (Z2.1).
// Zero llama.cpp dependencies (wraps ZwaanBufferPool + libggml directly).

#include "zwaan_paged_kv.h"
#include "zwaan_kv_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <sstream>

namespace zwaan::native {

namespace {

inline bool checked_align_up_sz(size_t val, size_t alignment, size_t & out) {
    if (alignment <= 1) {
        out = val;
        return true;
    }
    const size_t rem = val % alignment;
    if (rem == 0) {
        out = val;
        return true;
    }
    const size_t pad = alignment - rem;
    if (val > std::numeric_limits<size_t>::max() - pad) {
        return false;
    }
    out = val + pad;
    return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checked_mul_sz(size_t a, size_t b, size_t & out) {
    uint64_t tmp = 0;
    if (!checked_mul_u64(a, b, tmp) || tmp > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out = static_cast<size_t>(tmp);
    return true;
}

inline uint32_t next_generation(uint32_t gen) {
    const uint32_t ng = gen + 1u;
    return ng == 0u ? 1u : ng;
}

std::vector<float> make_sylvester_hadamard(int32_t n) {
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

inline uint64_t fnv1a_update(uint64_t h, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool set_err(std::string * err_out, const std::string & msg) {
    if (err_out) { *err_out = msg; }
    return false;
}

} // namespace

const char * paged_kv_status_name(PagedKvStatus st) {
    switch (st) {
        case PagedKvStatus::Ok:                 return "ok";
        case PagedKvStatus::InvalidArgument:    return "invalid_argument";
        case PagedKvStatus::InvalidHandle:      return "invalid_handle";
        case PagedKvStatus::StaleHandle:        return "stale_handle";
        case PagedKvStatus::InactiveSequence:   return "inactive_sequence";
        case PagedKvStatus::OutOfMemory:        return "out_of_memory";
        case PagedKvStatus::ContextOverflow:    return "context_overflow";
        case PagedKvStatus::RefCountOverflow:   return "refcount_overflow";
        case PagedKvStatus::RefCountUnderflow:  return "refcount_underflow";
        case PagedKvStatus::BlockPinned:        return "block_pinned";
        case PagedKvStatus::TransferIncomplete: return "transfer_incomplete";
        case PagedKvStatus::TransferFailed:     return "transfer_failed";
        case PagedKvStatus::IntegrityMismatch:  return "integrity_mismatch";
        case PagedKvStatus::IntegerOverflow:    return "integer_overflow";
        case PagedKvStatus::Unsupported:        return "unsupported";
        case PagedKvStatus::InternalError:      return "internal_error";
        default:                                return "unknown";
    }
}

bool validate_paged_kv_config(const PagedKvConfig & cfg, bool has_gpu_device, std::string * err_out) {
    if (cfg.n_layers <= 0 || cfg.n_head_kv <= 0 || cfg.head_dim_k <= 0 || cfg.head_dim_v < 0) {
        return set_err(err_out, "invalid paged KV geometry dimensions");
    }
    if (cfg.head_dim_v == 0 && cfg.n_head_kv != 1 && cfg.head_dim_v_per_layer.empty()) {
        return set_err(err_out, "paged KV head_dim_v=0 requires n_head_kv=1 or per-layer overrides");
    }
    if (cfg.n_ctx <= 0 || cfg.n_ctx > (1 << 20)) {
        return set_err(err_out, "invalid paged KV context length: " + std::to_string(cfg.n_ctx));
    }
    if (cfg.n_seq_max <= 0 || cfg.n_seq_max > 256) {
        return set_err(err_out, "invalid paged KV n_seq_max: " + std::to_string(cfg.n_seq_max));
    }
    if (cfg.block_size == 0 || cfg.block_size > 1024) {
        return set_err(err_out, "invalid paged KV block_size: " + std::to_string(cfg.block_size));
    }
    if (!is_supported_kv_dtype(cfg.type_k) || !is_supported_kv_dtype(cfg.type_v)) {
        return set_err(err_out, "unsupported paged KV dtype");
    }
    const int64_t blck_k = ggml_blck_size(cfg.type_k);
    const int64_t blck_v = ggml_blck_size(cfg.type_v);
    if (blck_k <= 0 || (cfg.head_dim_k % blck_k) != 0) {
        return set_err(err_out, "paged KV head_dim_k not divisible by K dtype block size");
    }
    if (cfg.head_dim_v > 0 && (blck_v <= 0 || (cfg.head_dim_v % blck_v) != 0)) {
        return set_err(err_out, "paged KV head_dim_v not divisible by V dtype block size");
    }
    if (cfg.head_dim_v > 0 && !cfg.flash_attn && ggml_is_quantized(cfg.type_v)) {
        return set_err(err_out, "quantized V paged KV requires flash_attn=true");
    }
    if (cfg.flash_attn && (cfg.type_k == GGML_TYPE_F32 || (cfg.head_dim_v > 0 && cfg.type_v == GGML_TYPE_F32))) {
        return set_err(err_out, "F32 paged KV is unsupported with flash_attn=true");
    }
    if (cfg.gpu_blocks > 0 && (!cfg.kv_offload || !has_gpu_device)) {
        return set_err(err_out, "gpu_blocks requested without available GPU device or kv_offload");
    }
    uint64_t total_blocks = 0;
    if (!checked_add_u64(cfg.gpu_blocks, cfg.host_blocks, total_blocks) || total_blocks == 0) {
        return set_err(err_out, "paged KV requires at least one physical block");
    }
    if (total_blocks > static_cast<uint64_t>(std::numeric_limits<int32_t>::max() / 2)) {
        return set_err(err_out, "paged KV total block count overflow");
    }

    if (!cfg.head_dim_k_per_layer.empty() && static_cast<int64_t>(cfg.head_dim_k_per_layer.size()) != cfg.n_layers) {
        return set_err(err_out, "paged KV head_dim_k_per_layer size mismatch");
    }
    if (!cfg.head_dim_v_per_layer.empty() && static_cast<int64_t>(cfg.head_dim_v_per_layer.size()) != cfg.n_layers) {
        return set_err(err_out, "paged KV head_dim_v_per_layer size mismatch");
    }
    if (!cfg.n_head_kv_per_layer.empty() && static_cast<int64_t>(cfg.n_head_kv_per_layer.size()) != cfg.n_layers) {
        return set_err(err_out, "paged KV n_head_kv_per_layer size mismatch");
    }
    if (!cfg.kv_source_layer.empty() && static_cast<int64_t>(cfg.kv_source_layer.size()) != cfg.n_layers) {
        return set_err(err_out, "paged KV kv_source_layer size mismatch");
    }
    if (!cfg.is_swa_layer.empty() && static_cast<int64_t>(cfg.is_swa_layer.size()) != cfg.n_layers) {
        return set_err(err_out, "paged KV is_swa_layer size mismatch");
    }
    if (!validate_paged_kv_latent_geometry(cfg, nullptr, err_out)) {
        return false;
    }
    if (!validate_kv_per_layer_dtypes(
            cfg.n_layers, cfg.type_k, cfg.type_v,
            cfg.head_dim_k, cfg.head_dim_v,
            cfg.head_dim_k_per_layer, cfg.head_dim_v_per_layer,
            cfg.kv_source_layer, cfg.type_k_per_layer, cfg.type_v_per_layer,
            cfg.flash_attn, err_out,
            cfg.n_head_kv, cfg.n_head_kv_per_layer)) {
        return false;
    }
    auto hd_k_for = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_k_per_layer.empty() ? cfg.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg.head_dim_k;
    };
    auto hd_v_for = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_v_per_layer.empty() ? cfg.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg.head_dim_v;
    };
    auto nh_kv_for = [&](int64_t il) -> int64_t {
        return !cfg.n_head_kv_per_layer.empty() ? cfg.n_head_kv_per_layer[static_cast<size_t>(il)] : cfg.n_head_kv;
    };
    auto tk_for = [&](int64_t il) -> ggml_type {
        return !cfg.type_k_per_layer.empty() ? cfg.type_k_per_layer[static_cast<size_t>(il)] : cfg.type_k;
    };
    auto tv_for = [&](int64_t il) -> ggml_type {
        return !cfg.type_v_per_layer.empty() ? cfg.type_v_per_layer[static_cast<size_t>(il)] : cfg.type_v;
    };

    uint64_t row_all_layers = 0;
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const int32_t src = !cfg.kv_source_layer.empty() ? cfg.kv_source_layer[static_cast<size_t>(il)] : -1;
        if (src == -2) { continue; } // recurrent layer (no attention KV)
        const int64_t hk = hd_k_for(il);
        const int64_t hv = hd_v_for(il);
        const int64_t nh = nh_kv_for(il);
        const ggml_type tkl = tk_for(il);
        const ggml_type tvl = tv_for(il);
        const int64_t bk_l = ggml_blck_size(tkl);
        const int64_t bv_l = ggml_blck_size(tvl);
        const bool is_lat = (hv == 0 && nh == 1);
        if (hk <= 0 || hv < 0 || nh <= 0 || bk_l <= 0 || (hk % bk_l) != 0 ||
            (!is_lat && (bv_l <= 0 || hv == 0 || (hv % bv_l) != 0))) {
            return set_err(err_out, "paged KV per-layer geometry invalid or unaligned at layer " + std::to_string(il));
        }
        if (src != -1) {
            if (src < 0 || src >= il || cfg.kv_source_layer[static_cast<size_t>(src)] != -1) {
                return set_err(err_out, "paged KV invalid kv_source_layer at layer " + std::to_string(il));
            }
            if (hd_k_for(src) != hk || hd_v_for(src) != hv || nh_kv_for(src) != nh) {
                return set_err(err_out, "paged KV shared layer shape mismatch at layer " + std::to_string(il));
            }
            continue;
        }
        uint64_t n_embd_k = 0, n_embd_v = 0;
        if (!checked_mul_u64(static_cast<uint64_t>(nh), static_cast<uint64_t>(hk), n_embd_k) ||
            (!is_lat && !checked_mul_u64(static_cast<uint64_t>(nh), static_cast<uint64_t>(hv), n_embd_v))) {
            return set_err(err_out, "paged KV embedding dimension overflow");
        }
        const uint64_t kr = static_cast<uint64_t>(ggml_type_size(tkl)) * (n_embd_k / static_cast<uint64_t>(bk_l));
        const uint64_t vr = is_lat ? 0ULL : static_cast<uint64_t>(ggml_type_size(tvl)) * (n_embd_v / static_cast<uint64_t>(bv_l));
        uint64_t kvr = 0;
        if (!checked_add_u64(kr, vr, kvr) || !checked_add_u64(row_all_layers, kvr, row_all_layers)) {
            return set_err(err_out, "paged KV row byte overflow");
        }
    }
    uint64_t blk_all = 0;
    uint64_t gpu_slots = 0;
    uint64_t host_slots = 0;
    if (!checked_mul_u64(row_all_layers, cfg.block_size, blk_all) ||
        !checked_mul_u64(cfg.gpu_blocks, cfg.block_size, gpu_slots) ||
        !checked_mul_u64(cfg.host_blocks, cfg.block_size, host_slots) ||
        gpu_slots > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
        host_slots > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return set_err(err_out, "paged KV allocation byte/slot calculation overflow");
    }
    uint64_t gpu_bytes = 0;
    uint64_t host_bytes = 0;
    if (!checked_mul_u64(blk_all, cfg.gpu_blocks, gpu_bytes) ||
        !checked_mul_u64(blk_all, cfg.host_blocks, host_bytes)) {
        return set_err(err_out, "paged KV total byte calculation overflow");
    }
    return true;
}

PagedKvCache::~PagedKvCache() {
    destroy();
}

void PagedKvCache::destroy_locked() {
    for (auto & b : blocks_) {
        if (b.mig_event) {
            // Production destruction always synchronizes pending DMA before freeing slab buffers.
            // `skip_transfer_completion` is a test-only negative-control bypass (never set in production ABI).
            if (b.mig_pending && !fault_.skip_transfer_completion) {
                ggml_backend_event_synchronize(b.mig_event);
            }
            ggml_backend_event_free(b.mig_event);
            b.mig_event = nullptr;
            b.mig_pending = false;
        }
    }
    glm_on_destroy_all_locked();
    if (pool_) {
        if (!gpu_slab_.external_glm_slab) {
            for (const auto & h : gpu_slab_.handles) {
                if (h.valid()) { pool_->release(h, nullptr); }
            }
        }
        if (!host_slab_.external_glm_slab) {
            for (const auto & h : host_slab_.handles) {
                if (h.valid()) { pool_->release(h, nullptr); }
            }
        }
        for (const auto & h : rot_handles_) {
            if (h.valid()) { pool_->release(h, nullptr); }
        }
    }
    gpu_slab_ = {};
    host_slab_ = {};
    rot_handles_.clear();
    k_rot_ = nullptr;
    v_rot_ = nullptr;
    n_rot_k_ = 0;
    n_rot_v_ = 0;
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    pool_ = nullptr;
    gpu_dev_ = nullptr;
    gpu_backend_ = nullptr;
    cpu_backend_ = nullptr;
    allocated_ = false;
    ++allocation_generation_;
    has_gpu_ = false;
    swa_reclaim_active_ = false;
    has_latent_kv_ = false;
    n_latent_layers_ = 0u;
    geometry_digest_ = 0u;
    k_row_bytes_ = 0;
    v_row_bytes_ = 0;
    row_bytes_all_layers_ = 0;
    k_row_bytes_layer_.clear();
    v_row_bytes_layer_.clear();
    block_bytes_all_layers_ = 0;
    alloc_calls_ = 0;
    copy_calls_ = 0;
    blocks_.clear();
    free_block_ids_.clear();
    seqs_.clear();
    prefix_index_.clear();
    counters_ = {};
}

void PagedKvCache::destroy() {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();
}

PagedKvStatus PagedKvCache::allocate(
        ZwaanBufferPool &     pool,
        ggml_backend_dev_t    gpu_device,
        ggml_backend_t        gpu_backend,
        ggml_backend_t        cpu_backend,
        const PagedKvConfig & cfg,
        std::string *         err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    const bool dev_gpu = (gpu_device != nullptr);
    std::string val_err;
    if (!validate_paged_kv_config(cfg, dev_gpu, &val_err)) {
        if (err_out) { *err_out = val_err; }
        return val_err.find("overflow") != std::string::npos
            ? PagedKvStatus::IntegerOverflow
            : PagedKvStatus::InvalidArgument;
    }

    cfg_         = cfg;
    has_gpu_     = (cfg.gpu_blocks > 0) && cfg.kv_offload && dev_gpu;
    pool_        = &pool;
    gpu_dev_     = has_gpu_ ? gpu_device : nullptr;
    gpu_backend_ = has_gpu_ ? gpu_backend : nullptr;
    cpu_backend_ = cpu_backend;

    auto hd_k_at = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_k_per_layer.empty() ? cfg.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg.head_dim_k;
    };
    auto hd_v_at = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_v_per_layer.empty() ? cfg.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg.head_dim_v;
    };
    auto nh_kv_at = [&](int64_t il) -> int64_t {
        return !cfg.n_head_kv_per_layer.empty() ? cfg.n_head_kv_per_layer[static_cast<size_t>(il)] : cfg.n_head_kv;
    };
    k_row_bytes_ = ggml_row_size(cfg.type_k, cfg.n_head_kv * cfg.head_dim_k);
    v_row_bytes_ = (cfg.head_dim_v > 0) ? ggml_row_size(cfg.type_v, cfg.n_head_kv * cfg.head_dim_v) : 0u;
    k_row_bytes_layer_.assign(static_cast<size_t>(cfg.n_layers), 0);
    v_row_bytes_layer_.assign(static_cast<size_t>(cfg.n_layers), 0);
    row_bytes_all_layers_ = 0;
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
        k_row_bytes_layer_[i] = ggml_row_size(type_k_at(static_cast<int32_t>(il)), nh_kv_at(il) * hd_k_at(il));
        v_row_bytes_layer_[i] = (hd_v_at(il) > 0)
            ? ggml_row_size(type_v_at(static_cast<int32_t>(il)), nh_kv_at(il) * hd_v_at(il))
            : 0u;
        row_bytes_all_layers_ += static_cast<uint64_t>(k_row_bytes_layer_[i] + v_row_bytes_layer_[i]);
    }
    block_bytes_all_layers_ = row_bytes_all_layers_ * static_cast<uint64_t>(cfg.block_size);
    validate_paged_kv_latent_geometry(cfg_, &n_latent_layers_, nullptr);
    has_latent_kv_ = (n_latent_layers_ > 0u);
    geometry_digest_ = compute_paged_kv_geometry_digest(cfg_);

    swa_reclaim_active_ = false;
    if (cfg.enable_swa_reclaim && cfg.sliding_window > 0 && !cfg.is_swa_layer.empty()) {
        int64_t owners = 0, swa_owners = 0;
        bool mixed_alias = false;
        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            const int32_t src = kv_source_at(static_cast<int32_t>(il));
            const bool is_swa_l = cfg.is_swa_layer[static_cast<size_t>(il)] != 0;
            if (src == -1) {
                ++owners;
                if (is_swa_l) { ++swa_owners; }
            } else if (src >= 0 && src < cfg.n_layers) {
                if ((cfg.is_swa_layer[static_cast<size_t>(src)] != 0) != is_swa_l) {
                    mixed_alias = true;
                }
            }
        }
        swa_reclaim_active_ = (owners > 0 && swa_owners == owners && !mixed_alias);
    }

    const size_t n_tier_tensors = (cfg.gpu_blocks > 0 ? static_cast<size_t>(cfg.n_layers) * 2u : 0u) +
                                  (cfg.host_blocks > 0 ? static_cast<size_t>(cfg.n_layers) * 2u : 0u) + 2u;
    ggml_init_params gp{};
    gp.mem_size   = ggml_tensor_overhead() * (n_tier_tensors + 8) + 4096;
    gp.mem_buffer = nullptr;
    gp.no_alloc   = true;
    ggml_ctx_     = ggml_init(gp);
    if (!ggml_ctx_) {
        destroy_locked();
        set_err(err_out, "ggml_init failed for paged KV metadata");
        return PagedKvStatus::OutOfMemory;
    }

    auto alloc_slab = [&](KvTier tier, uint32_t n_blocks, ggml_backend_buffer_type_t buft, BufferClass cls, TierSlab & out) -> PagedKvStatus {
        if (n_blocks == 0) { return PagedKvStatus::Ok; }
        if (!buft) {
            set_err(err_out, "null buffer type for paged KV tier");
            return PagedKvStatus::InternalError;
        }
        size_t total_slots = 0;
        if (!checked_mul_sz(n_blocks, cfg.block_size, total_slots)) {
            set_err(err_out, "paged KV tier slot overflow");
            return PagedKvStatus::IntegerOverflow;
        }
        const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(buft), 32);
        out.total_blocks = n_blocks;
        out.slot_used.assign(n_blocks, false);
        out.free_slots.resize(n_blocks);
        for (uint32_t i = 0; i < n_blocks; ++i) {
            out.free_slots[i] = i; // ascending array satisfies std::greater min-heap invariant
        }
        out.k_layers.resize(static_cast<size_t>(cfg.n_layers), nullptr);
        out.v_layers.resize(static_cast<size_t>(cfg.n_layers), nullptr);
        std::vector<size_t> k_offs(static_cast<size_t>(cfg.n_layers), 0);
        std::vector<size_t> v_offs(static_cast<size_t>(cfg.n_layers), 0);
        size_t k_total = 0;
        size_t v_total = 0;
        char name_buf[64];
        const char * tag = (tier == KvTier::Gpu) ? "g" : "h";

        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
            const int64_t n_embd_k_l = nh_kv_at(il) * hd_k_at(il);
            const int64_t hd_v_l = hd_v_at(il);
            ggml_tensor * tk = ggml_new_tensor_2d(ggml_ctx_, type_k_at(static_cast<int32_t>(il)), n_embd_k_l, static_cast<int64_t>(total_slots));
            if (!tk) {
                set_err(err_out, "failed to create paged KV K tensor header");
                return PagedKvStatus::OutOfMemory;
            }
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_pk_%s-%lld", tag, static_cast<long long>(il));
            ggml_set_name(tk, name_buf);
            const size_t i = static_cast<size_t>(il);
            out.k_layers[i] = tk;

            const size_t ksz = ggml_backend_buft_get_alloc_size(buft, tk);
            if (!checked_align_up_sz(k_total, align, k_offs[i]) ||
                ksz > std::numeric_limits<size_t>::max() - k_offs[i] ||
                !checked_align_up_sz(k_offs[i] + ksz, align, k_total)) {
                set_err(err_out, "paged KV K slab size overflow");
                return PagedKvStatus::IntegerOverflow;
            }
            if (hd_v_l > 0) {
                const int64_t n_embd_v_l = nh_kv_at(il) * hd_v_l;
                ggml_tensor * tv = ggml_new_tensor_2d(ggml_ctx_, type_v_at(static_cast<int32_t>(il)), n_embd_v_l, static_cast<int64_t>(total_slots));
                if (!tv) {
                    set_err(err_out, "failed to create paged KV V tensor header");
                    return PagedKvStatus::OutOfMemory;
                }
                std::snprintf(name_buf, sizeof(name_buf), "zwaan_pv_%s-%lld", tag, static_cast<long long>(il));
                ggml_set_name(tv, name_buf);
                out.v_layers[i] = tv;
                const size_t vsz = ggml_backend_buft_get_alloc_size(buft, tv);
                if (!checked_align_up_sz(v_total, align, v_offs[i]) ||
                    vsz > std::numeric_limits<size_t>::max() - v_offs[i] ||
                    !checked_align_up_sz(v_offs[i] + vsz, align, v_total)) {
                    set_err(err_out, "paged KV V slab size overflow");
                    return PagedKvStatus::IntegerOverflow;
                }
            }
        }

        if (k_total == 0 && v_total == 0) {
            out.total_bytes = 0;
            return PagedKvStatus::Ok;
        }
        std::vector<BatchAllocSpec> specs;
        int k_idx = -1, v_idx = -1;
        if (k_total > 0) {
            k_idx = static_cast<int>(specs.size());
            BatchAllocSpec ks{};
            ks.cls = cls;
            ks.buft = buft;
            ks.size_bytes = k_total;
            ks.label = (tier == KvTier::Gpu) ? "paged_kv_gpu_k" : "paged_kv_host_k";
            specs.push_back(ks);
        }
        if (v_total > 0) {
            v_idx = static_cast<int>(specs.size());
            BatchAllocSpec vs{};
            vs.cls = cls;
            vs.buft = buft;
            vs.size_bytes = v_total;
            vs.label = (tier == KvTier::Gpu) ? "paged_kv_gpu_v" : "paged_kv_host_v";
            specs.push_back(vs);
        }

        std::string berr;
        if (!pool.acquire_batch(specs, out.handles, &berr)) {
            set_err(err_out, "paged KV slab allocation failed: " + berr);
            return PagedKvStatus::OutOfMemory;
        }
        for (auto & h : out.handles) {
            ggml_backend_buffer_clear(h.buffer, 0);
        }
        uint8_t * k_base = (k_idx >= 0) ? static_cast<uint8_t *>(out.handles[static_cast<size_t>(k_idx)].base) : nullptr;
        uint8_t * v_base = (v_idx >= 0) ? static_cast<uint8_t *>(out.handles[static_cast<size_t>(v_idx)].base) : nullptr;
        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            const size_t i = static_cast<size_t>(il);
            if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
            if (out.k_layers[i] &&
                ggml_backend_tensor_alloc(out.handles[static_cast<size_t>(k_idx)].buffer, out.k_layers[i], k_base + k_offs[i]) != GGML_STATUS_SUCCESS) {
                set_err(err_out, "ggml_backend_tensor_alloc failed for paged KV K slab");
                return PagedKvStatus::OutOfMemory;
            }
            if (out.v_layers[i] &&
                ggml_backend_tensor_alloc(out.handles[static_cast<size_t>(v_idx)].buffer, out.v_layers[i], v_base + v_offs[i]) != GGML_STATUS_SUCCESS) {
                set_err(err_out, "ggml_backend_tensor_alloc failed for paged KV V slab");
                return PagedKvStatus::OutOfMemory;
            }
        }
        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            const int32_t src = kv_source_at(static_cast<int32_t>(il));
            if (src >= 0 && src < cfg.n_layers) {
                out.k_layers[static_cast<size_t>(il)] = out.k_layers[static_cast<size_t>(src)];
                out.v_layers[static_cast<size_t>(il)] = out.v_layers[static_cast<size_t>(src)];
            }
        }
        out.total_bytes = 0;
        for (const auto & h : out.handles) {
            out.total_bytes += h.capacity;
        }
        return PagedKvStatus::Ok;
    };

    if (has_gpu_) {
        ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
        const PagedKvStatus st = alloc_slab(KvTier::Gpu, cfg.gpu_blocks, gpu_buft, BufferClass::ContextMutableGpu, gpu_slab_);
        if (st != PagedKvStatus::Ok) {
            destroy_locked();
            return st;
        }
    }
    if (cfg.host_blocks > 0) {
        ggml_backend_buffer_type_t host_buft = ggml_backend_cpu_buffer_type();
        BufferClass host_cls = BufferClass::ContextMutableHost;
        if (has_gpu_ && cfg.use_pinned_host) {
            ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(gpu_dev_);
            if (pinned) {
                host_buft = pinned;
                host_cls = BufferClass::ContextMutableHost;
            }
        }
        const PagedKvStatus st = alloc_slab(KvTier::Host, cfg.host_blocks, host_buft, host_cls, host_slab_);
        if (st != PagedKvStatus::Ok && has_gpu_ && cfg.use_pinned_host && host_buft != ggml_backend_cpu_buffer_type()) {
            // Fall back cleanly from pinned host buffer type to regular host memory (explicit, same tier/dtype).
            for (const auto & h : host_slab_.handles) {
                if (h.valid()) { pool.release(h, nullptr); }
            }
            host_slab_ = {};
            const PagedKvStatus st2 = alloc_slab(KvTier::Host, cfg.host_blocks, ggml_backend_cpu_buffer_type(), BufferClass::ContextMutableHost, host_slab_);
            if (st2 != PagedKvStatus::Ok) {
                destroy_locked();
                return st2;
            }
        } else if (st != PagedKvStatus::Ok) {
            destroy_locked();
            return st;
        }
    }

    // Orthogonal Sylvester Hadamard rotation tensors for quantized KV (divides every quantized KV-owning layer).
    auto common_rot = [&](bool is_k) -> int32_t {
        int64_t base_hd = 0;
        for (int64_t il = 0; il < cfg.n_layers; ++il) {
            if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
            if (!is_k && hd_v_at(il) == 0) { continue; }
            const ggml_type t = is_k ? type_k_at(static_cast<int32_t>(il)) : type_v_at(static_cast<int32_t>(il));
            if (!ggml_is_quantized(t)) { continue; }
            base_hd = is_k ? hd_k_at(il) : hd_v_at(il);
            break;
        }
        if (base_hd <= 0 || (base_hd % 64) != 0) { return 0; }
        int32_t rot = 64;
        while ((base_hd % (2 * rot)) == 0) { rot *= 2; }
        while (rot >= 64) {
            bool ok = true;
            for (int64_t il = 0; il < cfg.n_layers; ++il) {
                if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
                if (!is_k && hd_v_at(il) == 0) { continue; }
                const ggml_type t = is_k ? type_k_at(static_cast<int32_t>(il)) : type_v_at(static_cast<int32_t>(il));
                if (!ggml_is_quantized(t)) { continue; }
                const int64_t hd = is_k ? hd_k_at(il) : hd_v_at(il);
                if ((hd % rot) != 0) { ok = false; break; }
            }
            if (ok) { return rot; }
            rot /= 2;
        }
        return 0;
    };
    if (cfg.enable_kv_rotation) {
        n_rot_k_ = common_rot(true);
        n_rot_v_ = (common_rot(false) >= 64) ? 64 : 0;
    }
    if (n_rot_k_ > 0 || n_rot_v_ > 0) {
        ggml_backend_buffer_type_t rot_buft = has_gpu_ ? ggml_backend_dev_buffer_type(gpu_dev_) : ggml_backend_cpu_buffer_type();
        const size_t align_rot = std::max<size_t>(ggml_backend_buft_get_alignment(rot_buft), 32);
        size_t rot_total = 0;
        size_t k_rot_off = 0;
        size_t v_rot_off = 0;
        if (n_rot_k_ > 0) {
            k_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_k_, n_rot_k_);
            ggml_set_name(k_rot_, "zwaan_pkv_rot_k");
            k_rot_off = 0;
            if (!checked_align_up_sz(ggml_backend_buft_get_alloc_size(rot_buft, k_rot_), align_rot, rot_total)) {
                destroy_locked();
                set_err(err_out, "paged KV rotation tensor size overflow");
                return PagedKvStatus::IntegerOverflow;
            }
        }
        if (n_rot_v_ > 0) {
            if (k_rot_ && n_rot_v_ == n_rot_k_) {
                v_rot_ = k_rot_;
            } else {
                v_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_v_, n_rot_v_);
                ggml_set_name(v_rot_, "zwaan_pkv_rot_v");
                const size_t v_rot_sz = ggml_backend_buft_get_alloc_size(rot_buft, v_rot_);
                if (!checked_align_up_sz(rot_total, align_rot, v_rot_off) ||
                    v_rot_sz > std::numeric_limits<size_t>::max() - v_rot_off ||
                    !checked_align_up_sz(v_rot_off + v_rot_sz, align_rot, rot_total)) {
                    destroy_locked();
                    set_err(err_out, "paged KV V rotation tensor size overflow");
                    return PagedKvStatus::IntegerOverflow;
                }
            }
        }
        std::vector<BatchAllocSpec> rspec(1);
        rspec[0].cls = has_gpu_ ? BufferClass::ContextMutableGpu : BufferClass::ContextMutableHost;
        rspec[0].buft = rot_buft;
        rspec[0].size_bytes = rot_total;
        rspec[0].label = "paged_kv_rot";
        std::string rerr;
        if (!pool.acquire_batch(rspec, rot_handles_, &rerr)) {
            destroy_locked();
            set_err(err_out, "paged KV rotation alloc failed: " + rerr);
            return PagedKvStatus::OutOfMemory;
        }
        ggml_backend_buffer_set_usage(rot_handles_[0].buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t * rbase = static_cast<uint8_t *>(rot_handles_[0].base);
        if (k_rot_) {
            if (ggml_backend_tensor_alloc(rot_handles_[0].buffer, k_rot_, rbase + k_rot_off) != GGML_STATUS_SUCCESS) {
                destroy_locked();
                return PagedKvStatus::OutOfMemory;
            }
            const auto h = make_sylvester_hadamard(n_rot_k_);
            ggml_backend_tensor_set(k_rot_, h.data(), 0, h.size() * sizeof(float));
        }
        if (v_rot_ && v_rot_ != k_rot_) {
            if (ggml_backend_tensor_alloc(rot_handles_[0].buffer, v_rot_, rbase + v_rot_off) != GGML_STATUS_SUCCESS) {
                destroy_locked();
                return PagedKvStatus::OutOfMemory;
            }
            const auto h = make_sylvester_hadamard(n_rot_v_);
            ggml_backend_tensor_set(v_rot_, h.data(), 0, h.size() * sizeof(float));
        }
        // Account for pooled Hadamard rotation tensor bytes in the backing tier total (matches NativeKvCache).
        if (has_gpu_) { gpu_slab_.total_bytes += rot_handles_[0].capacity; }
        else          { host_slab_.total_bytes += rot_handles_[0].capacity; }
    }

    const uint32_t total_blocks = cfg.gpu_blocks + cfg.host_blocks;
    blocks_.assign(total_blocks, BlockEntry{});
    free_block_ids_.reserve(total_blocks);
    for (uint32_t i = total_blocks; i > 0; --i) {
        free_block_ids_.push_back(i - 1);
    }
    seqs_.assign(static_cast<size_t>(cfg.n_seq_max), SeqState{});
    seqs_[0].active = true;
    seqs_[0].seq_gen = 1;
    allocated_ = true;
    ++allocation_generation_;
    return PagedKvStatus::Ok;
}

void PagedKvCache::set_fault_config(const PagedKvFaultConfig & fc) {
    std::lock_guard<std::mutex> lk(mu_);
    fault_ = fc;
    alloc_calls_ = 0;
    copy_calls_ = 0;
}

PagedKvFaultConfig PagedKvCache::fault_config() const {
    std::lock_guard<std::mutex> lk(mu_);
    return fault_;
}

int32_t PagedKvCache::tier_slot_capacity(KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    return static_cast<int32_t>(s.total_blocks * cfg_.block_size);
}

ggml_tensor * PagedKvCache::k_layer(int32_t il, KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    if (il < 0 || static_cast<size_t>(il) >= s.k_layers.size()) { return nullptr; }
    return s.k_layers[static_cast<size_t>(il)];
}

ggml_tensor * PagedKvCache::v_layer(int32_t il, KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    if (il < 0 || static_cast<size_t>(il) >= s.v_layers.size()) { return nullptr; }
    return s.v_layers[static_cast<size_t>(il)];
}

ggml_tensor * PagedKvCache::build_k_read_view(ggml_context * ctx, int32_t il, KvTier tier, int32_t n_kv) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    ggml_tensor * base = s.k_layers[static_cast<size_t>(il)];
    if (!base) { return nullptr; }
    const int32_t src = (kv_source_at(il) >= 0) ? kv_source_at(il) : il;
    const int64_t nh = (src >= 0 && static_cast<size_t>(src) < cfg_.n_head_kv_per_layer.size() && cfg_.n_head_kv_per_layer[static_cast<size_t>(src)] > 0)
        ? cfg_.n_head_kv_per_layer[static_cast<size_t>(src)] : cfg_.n_head_kv;
    const int64_t hd = (src >= 0 && static_cast<size_t>(src) < cfg_.head_dim_k_per_layer.size() && cfg_.head_dim_k_per_layer[static_cast<size_t>(src)] > 0)
        ? cfg_.head_dim_k_per_layer[static_cast<size_t>(src)] : cfg_.head_dim_k;
    if (hd <= 0 || nh <= 0) { return nullptr; }
    const int32_t cap = static_cast<int32_t>(s.total_blocks * cfg_.block_size);
    const int32_t rows = std::min(n_kv, cap);
    return ggml_view_3d(ctx, base, hd, nh, rows, ggml_row_size(base->type, hd), base->nb[1], 0);
}

ggml_tensor * PagedKvCache::build_v_read_view(ggml_context * ctx, int32_t il, KvTier tier, int32_t n_kv) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    ggml_tensor * base = s.v_layers[static_cast<size_t>(il)];
    if (!base) { return nullptr; }
    const int32_t src = (kv_source_at(il) >= 0) ? kv_source_at(il) : il;
    const int64_t nh = (src >= 0 && static_cast<size_t>(src) < cfg_.n_head_kv_per_layer.size() && cfg_.n_head_kv_per_layer[static_cast<size_t>(src)] > 0)
        ? cfg_.n_head_kv_per_layer[static_cast<size_t>(src)] : cfg_.n_head_kv;
    const int64_t hd = (src >= 0 && static_cast<size_t>(src) < cfg_.head_dim_v_per_layer.size())
        ? cfg_.head_dim_v_per_layer[static_cast<size_t>(src)] : cfg_.head_dim_v;
    if (hd <= 0 || nh <= 0) { return nullptr; }
    const int32_t cap = static_cast<int32_t>(s.total_blocks * cfg_.block_size);
    const int32_t rows = std::min(n_kv, cap);
    return ggml_view_3d(ctx, base, hd, nh, rows, ggml_row_size(base->type, hd), base->nb[1], 0);
}

std::string PagedKvCache::default_private_domain(int32_t seq_id, uint32_t seq_gen) const {
    return "__private_seq_" + std::to_string(seq_id) + "_g" + std::to_string(seq_gen);
}

PagedKvCache::BlockEntry * PagedKvCache::lookup_block_locked(BlockHandle h, PagedKvStatus & st_out) {
    if (!allocated_ || !h.valid() || h.id >= blocks_.size()) {
        st_out = PagedKvStatus::InvalidHandle;
        return nullptr;
    }
    BlockEntry & b = blocks_[h.id];
    if (b.generation != h.generation || b.state == BlockState::Free) {
        st_out = PagedKvStatus::StaleHandle;
        return nullptr;
    }
    st_out = PagedKvStatus::Ok;
    return &b;
}

const PagedKvCache::BlockEntry * PagedKvCache::lookup_block_locked(BlockHandle h, PagedKvStatus & st_out) const {
    if (!allocated_ || !h.valid() || h.id >= blocks_.size()) {
        st_out = PagedKvStatus::InvalidHandle;
        return nullptr;
    }
    const BlockEntry & b = blocks_[h.id];
    if (b.generation != h.generation || b.state == BlockState::Free) {
        st_out = PagedKvStatus::StaleHandle;
        return nullptr;
    }
    st_out = PagedKvStatus::Ok;
    return &b;
}

PagedKvStatus PagedKvCache::alloc_tier_slot_locked(KvTier tier, uint32_t & out_slot) {
    TierSlab & s = slab(tier);
    if (s.total_blocks == 0) { return PagedKvStatus::Unsupported; }
    if (tier == KvTier::Gpu && fault_.force_gpu_exhaustion) {
        return PagedKvStatus::OutOfMemory;
    }
    while (!s.free_slots.empty()) {
        std::pop_heap(s.free_slots.begin(), s.free_slots.end(), std::greater<uint32_t>{});
        const uint32_t slot = s.free_slots.back();
        s.free_slots.pop_back();
        if (slot < s.slot_used.size() && !s.slot_used[slot]) {
            s.slot_used[slot] = true;
            ++layout_epoch_;
            out_slot = slot;
            return PagedKvStatus::Ok;
        }
    }
    return PagedKvStatus::OutOfMemory;
}

void PagedKvCache::free_tier_slot_locked(KvTier tier, uint32_t slot) {
    TierSlab & s = slab(tier);
    if (slot < s.slot_used.size() && s.slot_used[slot]) {
        s.slot_used[slot] = false;
        s.free_slots.push_back(slot);
        std::push_heap(s.free_slots.begin(), s.free_slots.end(), std::greater<uint32_t>{});
        ++layout_epoch_;
    }
}

void PagedKvCache::unindex_prefix_locked(uint32_t block_id) {
    if (block_id >= blocks_.size()) { return; }
    BlockEntry & b = blocks_[block_id];
    if (!b.has_prefix_key) { return; }
    auto it = prefix_index_.find(b.prefix_hash);
    if (it != prefix_index_.end()) {
        auto & vec = it->second;
        vec.erase(std::remove(vec.begin(), vec.end(), block_id), vec.end());
        if (vec.empty()) {
            prefix_index_.erase(it);
        }
    }
    b.has_prefix_key = false;
    b.prefix_hash = 0;
    b.prev_block_id = std::numeric_limits<uint32_t>::max();
    b.prev_block_gen = 0;
    b.prefix_key = {};
}

uint32_t PagedKvCache::reclaim_unused_locked(KvTier tier, uint32_t max_count) {
    if (max_count == 0) { return 0; }
    // Collect unreferenced, unpinned, non-migrating SharedImmutable blocks on `tier` in LRU order.
    std::vector<uint32_t> victims;
    for (uint32_t i = 0; i < static_cast<uint32_t>(blocks_.size()); ++i) {
        const BlockEntry & b = blocks_[i];
        if (b.tier == tier && b.state == BlockState::SharedImmutable && b.ref_count == 0 && b.exec_pins == 0 && !b.mig_pending) {
            victims.push_back(i);
        }
    }
    std::sort(victims.begin(), victims.end(), [&](uint32_t a, uint32_t c) {
        return blocks_[a].last_access_tick < blocks_[c].last_access_tick;
    });
    uint32_t reclaimed = 0;
    for (uint32_t id : victims) {
        if (reclaimed >= max_count) { break; }
        BlockEntry & b = blocks_[id];
        glm_on_free_block_locked(b);
        unindex_prefix_locked(id);
        free_tier_slot_locked(b.tier, b.slot_index);
        b.state = BlockState::Free;
        b.sealed_prefix = false;
        b.valid_tokens = 0;
        b.has_checksum = false;
        b.checksum = 0;
        b.slot_index = 0;
        b.generation = next_generation(b.generation);
        free_block_ids_.push_back(id);
        counters_.reclaims += 1;
        reclaimed += 1;
    }
    return reclaimed;
}

uint32_t PagedKvCache::reclaim_unused_blocks(KvTier tier, uint32_t max_count) {
    std::lock_guard<std::mutex> lk(mu_);
    return reclaim_unused_locked(tier, max_count);
}

} // namespace zwaan::native
