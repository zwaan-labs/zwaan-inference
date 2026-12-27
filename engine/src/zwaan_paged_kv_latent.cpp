// Zwaan Native Paged KV Cache — Latent MLA & Asymmetric Per-Layer Geometry Helpers (#51).
// Zero llama.cpp dependencies, zero GGML patches, zero C ABI changes.

#include "zwaan_paged_kv.h"
#include "zwaan_state_compat.h"

namespace zwaan::native {

namespace {

inline int64_t eff_nh_kv(const PagedKvConfig & cfg, int64_t il) {
    return (il >= 0 && il < static_cast<int64_t>(cfg.n_head_kv_per_layer.size()))
        ? cfg.n_head_kv_per_layer[static_cast<size_t>(il)] : cfg.n_head_kv;
}

inline int64_t eff_hd_k(const PagedKvConfig & cfg, int64_t il) {
    return (il >= 0 && il < static_cast<int64_t>(cfg.head_dim_k_per_layer.size()))
        ? cfg.head_dim_k_per_layer[static_cast<size_t>(il)] : cfg.head_dim_k;
}

inline int64_t eff_hd_v(const PagedKvConfig & cfg, int64_t il) {
    return (il >= 0 && il < static_cast<int64_t>(cfg.head_dim_v_per_layer.size()))
        ? cfg.head_dim_v_per_layer[static_cast<size_t>(il)] : cfg.head_dim_v;
}

inline int32_t eff_kv_src(const PagedKvConfig & cfg, int64_t il) {
    return (il >= 0 && il < static_cast<int64_t>(cfg.kv_source_layer.size()))
        ? cfg.kv_source_layer[static_cast<size_t>(il)] : -1;
}

inline ggml_type eff_tk(const PagedKvConfig & cfg, int64_t il) {
    return (il >= 0 && il < static_cast<int64_t>(cfg.type_k_per_layer.size()))
        ? cfg.type_k_per_layer[static_cast<size_t>(il)] : cfg.type_k;
}

inline ggml_type eff_tv(const PagedKvConfig & cfg, int64_t il) {
    return (il >= 0 && il < static_cast<int64_t>(cfg.type_v_per_layer.size()))
        ? cfg.type_v_per_layer[static_cast<size_t>(il)] : cfg.type_v;
}

inline uint64_t mix_u64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    return h;
}

} // namespace

bool paged_kv_layer_is_latent(const PagedKvConfig & cfg, int64_t il) {
    if (il < 0 || il >= cfg.n_layers) { return false; }
    if (eff_kv_src(cfg, il) == -2) { return false; }
    return eff_nh_kv(cfg, il) == 1 && eff_hd_v(cfg, il) == 0 && eff_hd_k(cfg, il) > 0;
}

bool validate_paged_kv_latent_geometry(
        const PagedKvConfig & cfg,
        uint32_t *            out_latent_count,
        std::string *         err_out) {
    if (out_latent_count) { *out_latent_count = 0u; }
    auto fail = [&](const std::string & msg) {
        if (err_out) { *err_out = msg; }
        return false;
    };
    if (cfg.n_layers <= 0) {
        return fail("invalid paged KV n_layers");
    }
    uint32_t latent_count = 0u;
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const int32_t src = eff_kv_src(cfg, il);
        if (src == -2) { continue; }
        const int64_t nh = eff_nh_kv(cfg, il);
        const int64_t hk = eff_hd_k(cfg, il);
        const int64_t hv = eff_hd_v(cfg, il);
        if (nh <= 0 || hk <= 0 || hv < 0) {
            return fail("paged KV per-layer geometry invalid at layer " + std::to_string(il));
        }
        if (hv == 0 && nh != 1) {
            return fail("paged KV latent K-only layer (head_dim_v=0) requires n_head_kv=1 at layer " +
                        std::to_string(il));
        }
        if (src != -1) {
            if (src < 0 || src >= il || eff_kv_src(cfg, src) != -1) {
                return fail("paged KV invalid kv_source_layer at layer " + std::to_string(il));
            }
            if (eff_nh_kv(cfg, src) != nh || eff_hd_k(cfg, src) != hk || eff_hd_v(cfg, src) != hv) {
                return fail("paged KV shared layer shape mismatch at layer " + std::to_string(il));
            }
            if (paged_kv_layer_is_latent(cfg, src) != paged_kv_layer_is_latent(cfg, il)) {
                return fail("paged KV cannot alias latent and non-latent layers at layer " + std::to_string(il));
            }
        }
        if (hv == 0 && nh == 1) {
            ++latent_count;
        }
    }
    if (out_latent_count) { *out_latent_count = latent_count; }
    return true;
}

uint64_t compute_paged_kv_geometry_digest(const PagedKvConfig & cfg) {
    uint64_t h = 14695981039346656037ULL;
    h = mix_u64(h, 0x5A57414E4C415431ULL); // domain tag "ZWANLAT1"
    h = mix_u64(h, static_cast<uint64_t>(cfg.n_layers));
    h = mix_u64(h, static_cast<uint64_t>(cfg.block_size));
    bool any_latent = false;
    bool any_asym = false;
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const int32_t src = eff_kv_src(cfg, il);
        const int64_t nh = (src == -2) ? 0 : eff_nh_kv(cfg, il);
        const int64_t hk = (src == -2) ? 0 : eff_hd_k(cfg, il);
        const int64_t hv = (src == -2) ? 0 : eff_hd_v(cfg, il);
        const bool is_lat = paged_kv_layer_is_latent(cfg, il);
        if (is_lat) { any_latent = true; }
        if (src != -2 && hk != hv) { any_asym = true; }
        h = mix_u64(h, static_cast<uint64_t>(src + 2));
        h = mix_u64(h, static_cast<uint64_t>(nh));
        h = mix_u64(h, static_cast<uint64_t>(hk));
        h = mix_u64(h, static_cast<uint64_t>(hv));
        h = mix_u64(h, is_lat ? 1ULL : 0ULL);
        h = mix_u64(h, (src == -2) ? 0ULL : static_cast<uint64_t>(eff_tk(cfg, il)));
        h = mix_u64(h, (src == -2 || is_lat) ? 0ULL : static_cast<uint64_t>(eff_tv(cfg, il)));
    }
    h = mix_u64(h, any_latent ? 1ULL : 0ULL);
    h = mix_u64(h, any_asym ? 1ULL : 0ULL);
    return h;
}

void fill_state_compat_kv_geometry(const PagedKvConfig & cfg, StateCompatDescriptor & desc) {
    uint32_t n_attn = 0u, n_shared = 0u, n_latent = 0u;
    bool hetero = false;
    for (int64_t il = 0; il < cfg.n_layers; ++il) {
        const int32_t src = eff_kv_src(cfg, il);
        if (src == -2) {
            hetero = true;
            continue;
        }
        ++n_attn;
        if (src >= 0) { ++n_shared; }
        if (paged_kv_layer_is_latent(cfg, il)) {
            ++n_latent;
            hetero = true;
        } else if (eff_hd_k(cfg, il) != eff_hd_v(cfg, il)) {
            hetero = true;
        }
    }
    desc.kv_type_k          = cfg.type_k;
    desc.kv_type_v          = cfg.type_v;
    desc.kv_block_size      = cfg.block_size;
    desc.has_hetero_kv      = desc.has_hetero_kv || hetero || n_shared > 0u;
    desc.has_latent_kv      = (n_latent > 0u);
    desc.n_attn_layers      = n_attn;
    desc.n_shared_kv_layers = n_shared;
    desc.n_latent_layers    = n_latent;
    desc.kv_geometry_digest = compute_paged_kv_geometry_digest(cfg);
}

bool PagedKvCache::is_latent_layer(int32_t il) const {
    std::lock_guard<std::mutex> lk(mu_);
    return allocated_ && paged_kv_layer_is_latent(cfg_, il);
}

size_t PagedKvCache::slab_handle_count(KvTier tier) const {
    std::lock_guard<std::mutex> lk(mu_);
    return slab(tier).handles.size();
}

} // namespace zwaan::native
