// Zwaan Native PagedKvCache — Opt-In GLM Tier-B/C Hooks & Interleaved Bipolar Slab Binding (ZAEF R4.1).
// All hooks are zero-cost no-ops when glm_coord_ == nullptr (default OFF).
// Lock ordering invariant: callers hold PagedKvCache::mu_ before calling GlmElasticCoordinator.

#include "zwaan_paged_kv.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace zwaan::native {

namespace {

inline bool checked_mul_u64_pkvg(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
    out = a * b;
    return true;
}

inline bool checked_align_up_u64_pkvg(uint64_t val, uint64_t align, uint64_t & out) {
    if (align <= 1u) { out = val; return true; }
    const uint64_t rem = val % align;
    if (rem == 0u) { out = val; return true; }
    const uint64_t pad = align - rem;
    if (val > std::numeric_limits<uint64_t>::max() - pad) { return false; }
    out = val + pad;
    return true;
}

inline bool kv_dtype_ok_for_interleaved_gpu(ggml_type t) {
    switch (t) {
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

std::vector<float> make_sylvester_hadamard_pkvg(int32_t n) {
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

PagedKvInterleavedPlan compute_interleaved_kv_plan(
        const PagedKvConfig &      cfg,
        ggml_backend_buffer_type_t buft,
        uint64_t                   buf_align,
        double                     max_overhead_frac,
        bool                       is_gpu_tier) {
    PagedKvInterleavedPlan out{};
    if (!buft || cfg.n_layers <= 0 || cfg.block_size == 0) {
        out.reason = "invalid_kv_config";
        return out;
    }
    const uint64_t eff_align = std::max<uint64_t>(buf_align, std::max<uint64_t>(16u, ggml_backend_buft_get_alignment(buft)));
    auto hd_k_at = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_k_per_layer.empty() ? cfg.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg.head_dim_k;
    };
    auto hd_v_at = [&](int64_t il) -> int64_t {
        return !cfg.head_dim_v_per_layer.empty() ? cfg.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg.head_dim_v;
    };
    auto nh_at = [&](int64_t il) -> int64_t {
        return !cfg.n_head_kv_per_layer.empty() ? cfg.n_head_kv_per_layer[static_cast<size_t>(il)] : cfg.n_head_kv;
    };
    auto tk_at = [&](int64_t il) -> ggml_type {
        return !cfg.type_k_per_layer.empty() ? cfg.type_k_per_layer[static_cast<size_t>(il)] : cfg.type_k;
    };
    auto tv_at = [&](int64_t il) -> ggml_type {
        return !cfg.type_v_per_layer.empty() ? cfg.type_v_per_layer[static_cast<size_t>(il)] : cfg.type_v;
    };
    auto src_at = [&](int64_t il) -> int32_t {
        return !cfg.kv_source_layer.empty() ? cfg.kv_source_layer[static_cast<size_t>(il)] : -1;
    };

    out.k_offs.assign(static_cast<size_t>(cfg.n_layers), 0);
    out.v_offs.assign(static_cast<size_t>(cfg.n_layers), 0);
    uint64_t cursor = 0;
    uint64_t raw_row = 0;
    uint64_t lcm_stride = std::max<uint64_t>(16u, eff_align / std::gcd(eff_align, static_cast<uint64_t>(cfg.block_size)));
    uint64_t min_ts = UINT64_MAX;
    uint64_t max_pad = 0;

    // Temporary metadata context for exact ggml_backend_buft_get_alloc_size padding query.
    ggml_context * probe_ctx = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(cfg.n_layers * 2 + 4) + 1024, nullptr, true});

    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        if (src_at(il) != -1) { continue; }
        const size_t i = static_cast<size_t>(il);
        const int64_t nh = nh_at(il);
        const int64_t hk = hd_k_at(il);
        const int64_t hv = hd_v_at(il);
        const ggml_type tk = tk_at(il);
        const ggml_type tv = tv_at(il);
        if (is_gpu_tier && (!kv_dtype_ok_for_interleaved_gpu(tk) || (hv > 0 && !kv_dtype_ok_for_interleaved_gpu(tv)))) {
            if (probe_ctx) { ggml_free(probe_ctx); }
            out.reason = "kv_dtype_unsupported_for_interleaved_slab";
            return out;
        }
        const uint64_t tsk = static_cast<uint64_t>(ggml_type_size(tk));
        const uint64_t krb = static_cast<uint64_t>(ggml_row_size(tk, nh * hk));
        min_ts = std::min(min_ts, std::max<uint64_t>(1u, tsk));
        lcm_stride = std::lcm(lcm_stride, std::max<uint64_t>(1u, tsk));
        uint64_t koff = 0;
        if (!checked_align_up_u64_pkvg(cursor, std::max<uint64_t>(16u, tsk), koff) ||
            koff > std::numeric_limits<uint64_t>::max() - krb) {
            if (probe_ctx) { ggml_free(probe_ctx); }
            out.reason = "kv_interleaved_offset_overflow";
            return out;
        }
        out.k_offs[i] = koff;
        cursor = koff + krb;
        raw_row += krb;
        if (probe_ctx && ggml_is_quantized(tk)) {
            ggml_tensor * tmp = ggml_new_tensor_2d(probe_ctx, tk, nh * hk, 1);
            const size_t nb = ggml_nbytes(tmp);
            const size_t as = ggml_backend_buft_get_alloc_size(buft, tmp);
            if (as > nb) { max_pad = std::max<uint64_t>(max_pad, as - nb); }
        }
        if (hv > 0) {
            const uint64_t tsv = static_cast<uint64_t>(ggml_type_size(tv));
            const uint64_t vrb = static_cast<uint64_t>(ggml_row_size(tv, nh * hv));
            min_ts = std::min(min_ts, std::max<uint64_t>(1u, tsv));
            lcm_stride = std::lcm(lcm_stride, std::max<uint64_t>(1u, tsv));
            uint64_t voff = 0;
            if (!checked_align_up_u64_pkvg(cursor, std::max<uint64_t>(16u, tsv), voff) ||
                voff > std::numeric_limits<uint64_t>::max() - vrb) {
                if (probe_ctx) { ggml_free(probe_ctx); }
                out.reason = "kv_interleaved_offset_overflow";
                return out;
            }
            out.v_offs[i] = voff;
            cursor = voff + vrb;
            raw_row += vrb;
            if (probe_ctx && ggml_is_quantized(tv)) {
                ggml_tensor * tmp = ggml_new_tensor_2d(probe_ctx, tv, nh * hv, 1);
                const size_t nb = ggml_nbytes(tmp);
                const size_t as = ggml_backend_buft_get_alloc_size(buft, tmp);
                if (as > nb) { max_pad = std::max<uint64_t>(max_pad, as - nb); }
            }
        }
    }
    if (probe_ctx) { ggml_free(probe_ctx); }

    if (raw_row == 0 || cursor == 0 || min_ts == UINT64_MAX) {
        out.reason = "no_kv_owning_layers";
        return out;
    }
    uint64_t stride = 0, blk_bytes = 0, tail_pad = 0;
    if (!checked_align_up_u64_pkvg(cursor, lcm_stride, stride) ||
        !checked_mul_u64_pkvg(stride, static_cast<uint64_t>(cfg.block_size), blk_bytes) ||
        !checked_align_up_u64_pkvg(max_pad, eff_align, tail_pad)) {
        out.reason = "kv_interleaved_stride_overflow";
        return out;
    }
    if ((stride / min_ts) > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        out.reason = "kv_interleaved_stride_exceeds_i32";
        return out;
    }
    const double ov = static_cast<double>(stride - raw_row) / static_cast<double>(raw_row);
    if (ov > max_overhead_frac) {
        out.reason = "geometry_alignment_overhead_exceeded";
        return out;
    }
    out.ok                   = true;
    out.reason               = "ok";
    out.raw_row_bytes        = raw_row;
    out.row_stride_bytes     = stride;
    out.block_bytes          = blk_bytes;
    out.tail_pad_bytes       = tail_pad;
    out.stride_overhead_frac = ov;
    return out;
}

PagedKvStatus PagedKvCache::allocate_on_glm_slab(
        ZwaanBufferPool &              pool,
        ggml_backend_dev_t             gpu_device,
        ggml_backend_t                 gpu_backend,
        ggml_backend_t                 cpu_backend,
        const PagedKvConfig &          cfg,
        GlmElasticCoordinator &        coord,
        KvTier                         tracked_tier,
        const PagedKvInterleavedPlan & plan,
        std::string *                  err_out) {
    std::lock_guard<std::mutex> lk(mu_);
    destroy_locked();

    if (!coord.is_initialized() || !coord.is_bipolar_physical() || !plan.ok ||
        !coord.slab_buffer() || !coord.slab_base_ptr()) {
        if (err_out) { *err_out = "invalid GLM bipolar coordinator or interleaved plan"; }
        return PagedKvStatus::InvalidArgument;
    }
    const GlmBipolarSlabConfig bcfg = coord.bipolar_config();
    if (bcfg.kv_block_bytes != plan.block_bytes || bcfg.max_kv_blocks == 0) {
        if (err_out) { *err_out = "GLM bipolar KV block geometry mismatch"; }
        return PagedKvStatus::InvalidArgument;
    }

    PagedKvConfig eff_cfg = cfg;
    if (tracked_tier == KvTier::Gpu) {
        eff_cfg.gpu_blocks = bcfg.max_kv_blocks;
    } else {
        eff_cfg.host_blocks = bcfg.max_kv_blocks;
        eff_cfg.gpu_blocks  = 0u;
    }
    const bool dev_gpu = (gpu_device != nullptr);
    std::string val_err;
    if (!validate_paged_kv_config(eff_cfg, dev_gpu, &val_err)) {
        if (err_out) { *err_out = val_err; }
        return PagedKvStatus::InvalidArgument;
    }

    cfg_         = eff_cfg;
    has_gpu_     = (eff_cfg.gpu_blocks > 0) && eff_cfg.kv_offload && dev_gpu;
    pool_        = &pool;
    gpu_dev_     = has_gpu_ ? gpu_device : nullptr;
    gpu_backend_ = has_gpu_ ? gpu_backend : nullptr;
    cpu_backend_ = cpu_backend;

    auto hd_k_at = [&](int64_t il) -> int64_t {
        return !cfg_.head_dim_k_per_layer.empty() ? cfg_.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg_.head_dim_k;
    };
    auto hd_v_at = [&](int64_t il) -> int64_t {
        return !cfg_.head_dim_v_per_layer.empty() ? cfg_.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg_.head_dim_v;
    };
    auto nh_kv_at = [&](int64_t il) -> int64_t {
        return !cfg_.n_head_kv_per_layer.empty() ? cfg_.n_head_kv_per_layer[static_cast<size_t>(il)] : cfg_.n_head_kv;
    };
    k_row_bytes_ = ggml_row_size(cfg_.type_k, cfg_.n_head_kv * cfg_.head_dim_k);
    v_row_bytes_ = (cfg_.head_dim_v > 0) ? ggml_row_size(cfg_.type_v, cfg_.n_head_kv * cfg_.head_dim_v) : 0u;
    k_row_bytes_layer_.assign(static_cast<size_t>(cfg_.n_layers), 0);
    v_row_bytes_layer_.assign(static_cast<size_t>(cfg_.n_layers), 0);
    row_bytes_all_layers_ = 0;
    for (int64_t il = 0; il < cfg_.n_layers; ++il) {
        const size_t i = static_cast<size_t>(il);
        if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
        k_row_bytes_layer_[i] = ggml_row_size(type_k_at(static_cast<int32_t>(il)), nh_kv_at(il) * hd_k_at(il));
        v_row_bytes_layer_[i] = (hd_v_at(il) > 0)
            ? ggml_row_size(type_v_at(static_cast<int32_t>(il)), nh_kv_at(il) * hd_v_at(il)) : 0u;
        row_bytes_all_layers_ += static_cast<uint64_t>(k_row_bytes_layer_[i] + v_row_bytes_layer_[i]);
    }
    block_bytes_all_layers_ = row_bytes_all_layers_ * static_cast<uint64_t>(cfg_.block_size);
    validate_paged_kv_latent_geometry(cfg_, &n_latent_layers_, nullptr);
    has_latent_kv_   = (n_latent_layers_ > 0u);
    geometry_digest_ = compute_paged_kv_geometry_digest(cfg_);
    swa_reclaim_active_ = false;

    const size_t n_tier_tensors = static_cast<size_t>(cfg_.n_layers) * 4u + 4u;
    ggml_ctx_ = ggml_init({ggml_tensor_overhead() * n_tier_tensors + 4096, nullptr, true});
    if (!ggml_ctx_) {
        destroy_locked();
        if (err_out) { *err_out = "ggml_init failed for GLM-backed paged KV metadata"; }
        return PagedKvStatus::OutOfMemory;
    }

    // Bind interleaved K/V tensors directly inside GlmElasticCoordinator's physical slab buffer.
    TierSlab & ts = slab(tracked_tier);
    const uint32_t n_blocks = bcfg.max_kv_blocks;
    const int64_t max_rows = static_cast<int64_t>(n_blocks) * static_cast<int64_t>(cfg_.block_size);
    ts.total_blocks      = n_blocks;
    ts.external_glm_slab = true;
    ts.interleaved_glm   = true;
    ts.row_stride_bytes  = plan.row_stride_bytes;
    ts.total_bytes       = bcfg.shared_region_bytes;
    ts.slot_used.assign(n_blocks, false);
    ts.free_slots.resize(n_blocks);
    for (uint32_t i = 0; i < n_blocks; ++i) { ts.free_slots[i] = i; }
    std::make_heap(ts.free_slots.begin(), ts.free_slots.end(), std::greater<uint32_t>{});
    ts.k_layers.assign(static_cast<size_t>(cfg_.n_layers), nullptr);
    ts.v_layers.assign(static_cast<size_t>(cfg_.n_layers), nullptr);

    uint8_t * base = coord.slab_base_ptr();
    ggml_backend_buffer_t sbuf = coord.slab_buffer();
    const char * tag = (tracked_tier == KvTier::Gpu) ? "g" : "h";
    char name_buf[64];

    for (int64_t il = 0; il < cfg_.n_layers; ++il) {
        if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
        const size_t i = static_cast<size_t>(il);
        const int64_t n_embd_k_l = nh_kv_at(il) * hd_k_at(il);
        ggml_tensor * tk = ggml_new_tensor_2d(ggml_ctx_, type_k_at(static_cast<int32_t>(il)), n_embd_k_l, max_rows);
        if (!tk) { destroy_locked(); return PagedKvStatus::OutOfMemory; }
        tk->nb[1] = static_cast<size_t>(plan.row_stride_bytes);
        tk->nb[2] = tk->nb[1] * static_cast<size_t>(max_rows);
        tk->nb[3] = tk->nb[2];
        std::snprintf(name_buf, sizeof(name_buf), "zwaan_pk_%s-%lld", tag, static_cast<long long>(il));
        ggml_set_name(tk, name_buf);
        if (ggml_backend_tensor_alloc(sbuf, tk, base + plan.k_offs[i]) != GGML_STATUS_SUCCESS) {
            destroy_locked();
            if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for GLM interleaved K tensor"; }
            return PagedKvStatus::OutOfMemory;
        }
        ts.k_layers[i] = tk;

        const int64_t hd_v_l = hd_v_at(il);
        if (hd_v_l > 0) {
            const int64_t n_embd_v_l = nh_kv_at(il) * hd_v_l;
            ggml_tensor * tv = ggml_new_tensor_2d(ggml_ctx_, type_v_at(static_cast<int32_t>(il)), n_embd_v_l, max_rows);
            if (!tv) { destroy_locked(); return PagedKvStatus::OutOfMemory; }
            tv->nb[1] = static_cast<size_t>(plan.row_stride_bytes);
            tv->nb[2] = tv->nb[1] * static_cast<size_t>(max_rows);
            tv->nb[3] = tv->nb[2];
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_pv_%s-%lld", tag, static_cast<long long>(il));
            ggml_set_name(tv, name_buf);
            if (ggml_backend_tensor_alloc(sbuf, tv, base + plan.v_offs[i]) != GGML_STATUS_SUCCESS) {
                destroy_locked();
                if (err_out) { *err_out = "ggml_backend_tensor_alloc failed for GLM interleaved V tensor"; }
                return PagedKvStatus::OutOfMemory;
            }
            ts.v_layers[i] = tv;
        }
    }
    for (int64_t il = 0; il < cfg_.n_layers; ++il) {
        const int32_t src = kv_source_at(static_cast<int32_t>(il));
        if (src >= 0 && src < cfg_.n_layers) {
            ts.k_layers[static_cast<size_t>(il)] = ts.k_layers[static_cast<size_t>(src)];
            ts.v_layers[static_cast<size_t>(il)] = ts.v_layers[static_cast<size_t>(src)];
        }
    }

    if (tracked_tier == KvTier::Gpu && eff_cfg.host_blocks > 0) {
        ggml_backend_buffer_type_t host_buft = ggml_backend_cpu_buffer_type();
        if (has_gpu_ && eff_cfg.use_pinned_host) {
            if (ggml_backend_buffer_type_t pinned = ggml_backend_dev_host_buffer_type(gpu_dev_)) {
                host_buft = pinned;
            }
        }
        const uint64_t ha = std::max<uint64_t>(ggml_backend_buft_get_alignment(host_buft), 32u);
        const int64_t h_rows = static_cast<int64_t>(eff_cfg.host_blocks) * static_cast<int64_t>(eff_cfg.block_size);
        host_slab_.total_blocks = eff_cfg.host_blocks;
        host_slab_.slot_used.assign(eff_cfg.host_blocks, false);
        host_slab_.free_slots.resize(eff_cfg.host_blocks);
        for (uint32_t i = 0; i < eff_cfg.host_blocks; ++i) { host_slab_.free_slots[i] = i; }
        std::make_heap(host_slab_.free_slots.begin(), host_slab_.free_slots.end(), std::greater<uint32_t>{});
        host_slab_.k_layers.assign(static_cast<size_t>(eff_cfg.n_layers), nullptr);
        host_slab_.v_layers.assign(static_cast<size_t>(eff_cfg.n_layers), nullptr);
        std::vector<uint64_t> ko(static_cast<size_t>(eff_cfg.n_layers), 0), vo(static_cast<size_t>(eff_cfg.n_layers), 0);
        uint64_t kt = 0, vt = 0;
        for (int64_t il = 0; il < eff_cfg.n_layers; ++il) {
            if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
            const size_t i = static_cast<size_t>(il);
            ggml_tensor * tk = ggml_new_tensor_2d(ggml_ctx_, type_k_at(static_cast<int32_t>(il)), nh_kv_at(il) * hd_k_at(il), h_rows);
            if (!tk) { destroy_locked(); return PagedKvStatus::OutOfMemory; }
            std::snprintf(name_buf, sizeof(name_buf), "zwaan_pk_h-%lld", static_cast<long long>(il));
            ggml_set_name(tk, name_buf);
            host_slab_.k_layers[i] = tk;
            if (!checked_align_up_u64_pkvg(kt, ha, ko[i]) ||
                !checked_align_up_u64_pkvg(ko[i] + ggml_backend_buft_get_alloc_size(host_buft, tk), ha, kt)) {
                destroy_locked(); return PagedKvStatus::IntegerOverflow;
            }
            if (hd_v_at(il) > 0) {
                ggml_tensor * tv = ggml_new_tensor_2d(ggml_ctx_, type_v_at(static_cast<int32_t>(il)), nh_kv_at(il) * hd_v_at(il), h_rows);
                if (!tv) { destroy_locked(); return PagedKvStatus::OutOfMemory; }
                std::snprintf(name_buf, sizeof(name_buf), "zwaan_pv_h-%lld", static_cast<long long>(il));
                ggml_set_name(tv, name_buf);
                host_slab_.v_layers[i] = tv;
                if (!checked_align_up_u64_pkvg(vt, ha, vo[i]) ||
                    !checked_align_up_u64_pkvg(vo[i] + ggml_backend_buft_get_alloc_size(host_buft, tv), ha, vt)) {
                    destroy_locked(); return PagedKvStatus::IntegerOverflow;
                }
            }
        }
        std::vector<BatchAllocSpec> specs;
        int ki = -1, vi = -1;
        if (kt > 0) {
            ki = static_cast<int>(specs.size());
            BatchAllocSpec ks{};
            ks.cls = BufferClass::ContextMutableHost; ks.buft = host_buft;
            ks.size_bytes = static_cast<size_t>(kt); ks.label = "paged_kv_host_k";
            specs.push_back(ks);
        }
        if (vt > 0) {
            vi = static_cast<int>(specs.size());
            BatchAllocSpec vs{};
            vs.cls = BufferClass::ContextMutableHost; vs.buft = host_buft;
            vs.size_bytes = static_cast<size_t>(vt); vs.label = "paged_kv_host_v";
            specs.push_back(vs);
        }
        std::string herr;
        if (!specs.empty() && !pool.acquire_batch(specs, host_slab_.handles, &herr)) {
            destroy_locked();
            if (err_out) { *err_out = "secondary host KV slab alloc failed: " + herr; }
            return PagedKvStatus::OutOfMemory;
        }
        for (auto & hh : host_slab_.handles) { ggml_backend_buffer_clear(hh.buffer, 0); host_slab_.total_bytes += hh.capacity; }
        uint8_t * kb = (ki >= 0) ? static_cast<uint8_t *>(host_slab_.handles[static_cast<size_t>(ki)].base) : nullptr;
        uint8_t * vb = (vi >= 0) ? static_cast<uint8_t *>(host_slab_.handles[static_cast<size_t>(vi)].base) : nullptr;
        for (int64_t il = 0; il < eff_cfg.n_layers; ++il) {
            const size_t i = static_cast<size_t>(il);
            if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
            if (host_slab_.k_layers[i] && ggml_backend_tensor_alloc(host_slab_.handles[static_cast<size_t>(ki)].buffer, host_slab_.k_layers[i], kb + ko[i]) != GGML_STATUS_SUCCESS) {
                destroy_locked(); return PagedKvStatus::OutOfMemory;
            }
            if (host_slab_.v_layers[i] && ggml_backend_tensor_alloc(host_slab_.handles[static_cast<size_t>(vi)].buffer, host_slab_.v_layers[i], vb + vo[i]) != GGML_STATUS_SUCCESS) {
                destroy_locked(); return PagedKvStatus::OutOfMemory;
            }
        }
        for (int64_t il = 0; il < eff_cfg.n_layers; ++il) {
            const int32_t src = kv_source_at(static_cast<int32_t>(il));
            if (src >= 0 && src < eff_cfg.n_layers) {
                host_slab_.k_layers[static_cast<size_t>(il)] = host_slab_.k_layers[static_cast<size_t>(src)];
                host_slab_.v_layers[static_cast<size_t>(il)] = host_slab_.v_layers[static_cast<size_t>(src)];
            }
        }
    }

    // Optional orthogonal Hadamard rotation tensors for quantized KV (separate small immutable buffer).
    auto common_rot = [&](bool is_k) -> int32_t {
        int64_t base_hd = 0;
        for (int64_t il = 0; il < cfg_.n_layers; ++il) {
            if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
            if (!is_k && hd_v_at(il) == 0) { continue; }
            if (!ggml_is_quantized(is_k ? type_k_at(static_cast<int32_t>(il)) : type_v_at(static_cast<int32_t>(il)))) { continue; }
            base_hd = is_k ? hd_k_at(il) : hd_v_at(il);
            break;
        }
        if (base_hd <= 0 || (base_hd % 64) != 0) { return 0; }
        int32_t rot = 64;
        while ((base_hd % (2 * rot)) == 0) { rot *= 2; }
        while (rot >= 64) {
            bool ok = true;
            for (int64_t il = 0; il < cfg_.n_layers; ++il) {
                if (kv_source_at(static_cast<int32_t>(il)) != -1) { continue; }
                if (!is_k && hd_v_at(il) == 0) { continue; }
                if (!ggml_is_quantized(is_k ? type_k_at(static_cast<int32_t>(il)) : type_v_at(static_cast<int32_t>(il)))) { continue; }
                if (((is_k ? hd_k_at(il) : hd_v_at(il)) % rot) != 0) { ok = false; break; }
            }
            if (ok) { return rot; }
            rot /= 2;
        }
        return 0;
    };
    if (cfg_.enable_kv_rotation) {
        n_rot_k_ = common_rot(true);
        n_rot_v_ = (common_rot(false) >= 64) ? 64 : 0;
    }
    if (n_rot_k_ > 0 || n_rot_v_ > 0) {
        ggml_backend_buffer_type_t rot_buft = has_gpu_ ? ggml_backend_dev_buffer_type(gpu_dev_) : ggml_backend_cpu_buffer_type();
        const uint64_t ra = std::max<uint64_t>(ggml_backend_buft_get_alignment(rot_buft), 32u);
        uint64_t rot_total = 0, v_rot_off = 0;
        if (n_rot_k_ > 0) {
            k_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_k_, n_rot_k_);
            ggml_set_name(k_rot_, "zwaan_pkv_rot_k");
            checked_align_up_u64_pkvg(ggml_backend_buft_get_alloc_size(rot_buft, k_rot_), ra, rot_total);
        }
        if (n_rot_v_ > 0) {
            if (k_rot_ && n_rot_v_ == n_rot_k_) { v_rot_ = k_rot_; }
            else {
                v_rot_ = ggml_new_tensor_2d(ggml_ctx_, GGML_TYPE_F32, n_rot_v_, n_rot_v_);
                ggml_set_name(v_rot_, "zwaan_pkv_rot_v");
                checked_align_up_u64_pkvg(rot_total, ra, v_rot_off);
                checked_align_up_u64_pkvg(v_rot_off + ggml_backend_buft_get_alloc_size(rot_buft, v_rot_), ra, rot_total);
            }
        }
        std::vector<BatchAllocSpec> rspec(1);
        rspec[0].cls = has_gpu_ ? BufferClass::ContextMutableGpu : BufferClass::ContextMutableHost;
        rspec[0].buft = rot_buft;
        rspec[0].size_bytes = static_cast<size_t>(rot_total);
        rspec[0].label = "paged_kv_rot";
        std::string rerr;
        if (!pool.acquire_batch(rspec, rot_handles_, &rerr)) {
            destroy_locked();
            if (err_out) { *err_out = "GLM paged KV rotation alloc failed: " + rerr; }
            return PagedKvStatus::OutOfMemory;
        }
        ggml_backend_buffer_set_usage(rot_handles_[0].buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        uint8_t * rbase = static_cast<uint8_t *>(rot_handles_[0].base);
        if (k_rot_) {
            ggml_backend_tensor_alloc(rot_handles_[0].buffer, k_rot_, rbase);
            const auto h = make_sylvester_hadamard_pkvg(n_rot_k_);
            ggml_backend_tensor_set(k_rot_, h.data(), 0, h.size() * sizeof(float));
        }
        if (v_rot_ && v_rot_ != k_rot_) {
            ggml_backend_tensor_alloc(rot_handles_[0].buffer, v_rot_, rbase + v_rot_off);
            const auto h = make_sylvester_hadamard_pkvg(n_rot_v_);
            ggml_backend_tensor_set(v_rot_, h.data(), 0, h.size() * sizeof(float));
        }
    }

    glm_coord_        = &coord;
    glm_tracked_tier_ = tracked_tier;
    const uint32_t total_blocks = cfg_.gpu_blocks + cfg_.host_blocks;
    blocks_.assign(total_blocks, BlockEntry{});
    free_block_ids_.reserve(total_blocks);
    for (uint32_t i = total_blocks; i > 0; --i) { free_block_ids_.push_back(i - 1); }
    seqs_.assign(static_cast<size_t>(cfg_.n_seq_max), SeqState{});
    seqs_[0].active  = true;
    seqs_[0].seq_gen = 1;
    allocated_       = true;
    ++allocation_generation_;
    return PagedKvStatus::Ok;
}

void PagedKvCache::set_glm_coordinator(GlmElasticCoordinator * coord, KvTier tracked_tier) {
    std::lock_guard<std::mutex> lk(mu_);
    glm_coord_        = coord;
    glm_tracked_tier_ = tracked_tier;
}

GlmElasticCoordinator * PagedKvCache::glm_coordinator() const {
    std::lock_guard<std::mutex> lk(mu_);
    return glm_coord_;
}

const void * PagedKvCache::slab_base_ptr(KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    const TierSlab & s = slab(tier);
    for (ggml_tensor * t : s.k_layers) {
        if (t && t->data) {
            return t->data;
        }
    }
    return nullptr;
}

uint64_t PagedKvCache::graph_layout_fingerprint(KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint64_t v) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    const TierSlab & s = slab(tier);
    mix(allocation_generation_);
    mix(static_cast<uint64_t>(tier));
    mix(s.total_blocks);
    mix(cfg_.block_size);
    mix(geometry_digest_);
    mix(s.interleaved_glm ? 1u : 0u);
    mix(s.row_stride_bytes);
    auto mix_t = [&](const ggml_tensor * t) {
        if (!t) { mix(0u); return; }
        mix(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(t->data)));
        mix(static_cast<uint64_t>(t->type));
        mix(static_cast<uint64_t>(t->ne[0]));
        mix(static_cast<uint64_t>(t->ne[1]));
        mix(static_cast<uint64_t>(t->nb[0]));
        mix(static_cast<uint64_t>(t->nb[1]));
    };
    for (const ggml_tensor * tk : s.k_layers) { mix_t(tk); }
    for (const ggml_tensor * tv : s.v_layers) { mix_t(tv); }
    mix_t(k_rot_);
    mix_t(v_rot_);
    return h;
}

bool PagedKvCache::glm_acquire_slot_lease_locked(
        KvTier           tier,
        uint32_t         slot,
        int32_t          seq_id,
        GlmChunkHandle & out_ch,
        std::string *    err_out) {
    out_ch = {};
    if (!glm_coord_ || !glm_coord_->is_initialized() || tier != glm_tracked_tier_) {
        return true;
    }
    GlmChunkHandle ch{};
    const GlmStatus gst = glm_coord_->is_bipolar_physical()
        ? glm_coord_->acquire_kv_block_at(slot, seq_id, false, 0, &ch)
        : glm_coord_->alloc_kv_private(seq_id, false, 0, &ch);
    if (gst != GlmStatus::Ok) {
        if (err_out) { *err_out = std::string("GLM chunk lease denied: ") + glm_status_name(gst); }
        return false;
    }
    out_ch = ch;
    return true;
}

void PagedKvCache::glm_release_chunk_locked(GlmChunkHandle & ch) {
    if (!glm_coord_ || !ch.valid()) {
        ch = {};
        return;
    }
    (void)glm_coord_->set_migrating(ch, false);
    (void)glm_coord_->release_kv_ref(ch);
    ch = {};
}

bool PagedKvCache::glm_on_alloc_block_locked(KvTier tier, uint32_t slot, int32_t seq_id, BlockEntry & b, std::string * err_out) {
    return glm_acquire_slot_lease_locked(tier, slot, seq_id, b.glm_chunk, err_out);
}

void PagedKvCache::glm_on_free_block_locked(BlockEntry & b) {
    glm_release_chunk_locked(b.glm_chunk);
}

void PagedKvCache::glm_on_promote_shared_locked(BlockEntry & b) {
    if (!glm_coord_ || !b.glm_chunk.valid()) { return; }
    (void)glm_coord_->promote_kv_shared(b.glm_chunk);
}

void PagedKvCache::glm_on_pin_locked(BlockEntry & b, bool pin) {
    if (!glm_coord_ || !b.glm_chunk.valid()) { return; }
    if (pin) {
        (void)glm_coord_->pin_exec(b.glm_chunk, 0u, 0u);
    } else {
        (void)glm_coord_->unpin_exec(b.glm_chunk);
    }
}

void PagedKvCache::glm_on_migrating_locked(BlockEntry & b, bool migrating) {
    if (!glm_coord_ || !b.glm_chunk.valid()) { return; }
    (void)glm_coord_->set_migrating(b.glm_chunk, migrating);
}

void PagedKvCache::glm_on_destroy_all_locked() {
    if (!glm_coord_) { return; }
    for (auto & b : blocks_) {
        if (b.mig_dst_glm_chunk.valid()) {
            glm_release_chunk_locked(b.mig_dst_glm_chunk);
        }
        if (b.glm_chunk.valid()) {
            (void)glm_coord_->set_migrating(b.glm_chunk, false);
            for (uint32_t p = 0; p < b.exec_pins; ++p) {
                (void)glm_coord_->unpin_exec(b.glm_chunk);
            }
            (void)glm_coord_->release_kv_ref(b.glm_chunk);
            b.glm_chunk = {};
        }
    }
    (void)glm_coord_->poll_reclaim_fences(true);
}

} // namespace zwaan::native
