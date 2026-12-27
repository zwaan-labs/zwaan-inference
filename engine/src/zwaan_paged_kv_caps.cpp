// Explicit G4 Paged KV Architecture Capability Matrix & Fail-Closed Dispatch Policy (Z7.2a).
// Zero llama.cpp dependencies, zero C ABI changes.

#include "zwaan_paged_kv_caps.h"
#include "zwaan_kv_policy.h"

namespace zwaan::native {

const char * paged_kv_arch_family_name(PagedKvArchFamily family) {
    switch (family) {
        case PagedKvArchFamily::DenseFullAttn:   return "dense_full_attn";
        case PagedKvArchFamily::Moe:             return "moe";
        case PagedKvArchFamily::SwaHetero:       return "swa_hetero";
        case PagedKvArchFamily::HybridRecurrent: return "hybrid_recurrent";
        case PagedKvArchFamily::Unsupported:
        default:                                 return "unsupported";
    }
}

namespace {

PagedKvCapDecision reject(
        PagedKvCapDecision d,
        bool               explicit_req,
        bool               allow_auto_fallback,
        const std::string & reason) {
    d.allowed = false;
    d.fallback_to_contiguous = (!explicit_req && allow_auto_fallback);
    d.reason = reason;
    return d;
}

} // namespace

PagedKvCapDecision evaluate_paged_kv_capabilities(const PagedKvCapRequest & req) {
    PagedKvCapDecision out{};
    if (!req.arch) {
        return reject(out, req.explicit_paged_request, false, "null ModelArchDesc");
    }
    const ModelArchDesc & a = *req.arch;

    if (!is_native_supported_arch(a.kind) || a.n_layers <= 0) {
        return reject(out, req.explicit_paged_request, false,
                      "unsupported architecture for paged KV: " + a.arch_name);
    }

    // Classify family first for clear diagnostics.
    const bool is_hyb = is_hybrid_arch(a.kind);
    const bool is_moe = a.moe.enabled;
    const bool is_swa_or_hetero = a.any_swa_layer || a.has_hetero_kv || a.shared_kv_layers > 0;
    if (is_hyb) {
        out.family = PagedKvArchFamily::HybridRecurrent;
        out.requires_joint_recurrent_tx = true;
    } else if (is_moe) {
        out.family = PagedKvArchFamily::Moe;
    } else if (is_swa_or_hetero) {
        out.family = PagedKvArchFamily::SwaHetero;
    } else {
        out.family = PagedKvArchFamily::DenseFullAttn;
    }

    // Separate logical token page size (ne[1] axis) from GGML quant block alignment (ne[0] head_dim axis).
    if (req.block_size == 0 || req.block_size > 1024u) {
        return reject(out, req.explicit_paged_request, false,
                      "invalid logical paged KV block_size (must be in [1, 1024]): " +
                      std::to_string(req.block_size));
    }
    if (req.n_seq_max <= 0 || req.n_seq_max > 256) {
        return reject(out, req.explicit_paged_request, false,
                      "invalid paged KV n_seq_max: " + std::to_string(req.n_seq_max));
    }

    // Resolve per-layer KV dtypes (e.g. wide-head hd=512 global layers promoted to F16 on GPU FA)
    // while keeping hd<=256 layers quantized.
    const bool on_gpu_kv = req.kv_offload && req.has_gpu;
    out.promoted_mixed_layers = resolve_mixed_kv_dtypes(
        a.n_layers, req.type_k, req.type_v,
        a.head_dim_k, a.head_dim_v,
        a.head_dim_k_per_layer, a.head_dim_v_per_layer,
        a.kv_source_layer, on_gpu_kv, req.flash_attn,
        req.enable_mixed_kv_dtype, out.eff_type_k, out.eff_type_v);
    out.mixed_kv_dtype_supported = true;

    std::string dtype_err;
    if (!validate_kv_per_layer_dtypes(
            a.n_layers, req.type_k, req.type_v,
            a.head_dim_k, a.head_dim_v,
            a.head_dim_k_per_layer, a.head_dim_v_per_layer,
            a.kv_source_layer, out.eff_type_k, out.eff_type_v,
            req.flash_attn, &dtype_err,
            a.n_head_kv, a.n_head_kv_per_layer)) {
        return reject(out, req.explicit_paged_request, /*allow_auto_fallback=*/false, dtype_err);
    }

    // Analyze SWA ownership: whole-block reclamation is valid ONLY when every KV-owning layer
    // is sliding-window and no global layer aliases an SWA slab.
    int64_t n_kv_owners = 0;
    int64_t n_swa_owners = 0;
    bool mixed_alias = false;
    for (int64_t il = 0; il < a.n_layers; ++il) {
        const int32_t src = a.kv_source_at(il);
        const bool is_swa_l = a.any_swa_layer &&
                              il < static_cast<int64_t>(a.is_swa_layer.size()) &&
                              a.is_swa_layer[static_cast<size_t>(il)] != 0;
        if (src == -1) {
            ++n_kv_owners;
            if (is_swa_l) { ++n_swa_owners; }
        } else if (src >= 0 && src < a.n_layers) {
            const bool src_swa = a.any_swa_layer &&
                                 src < static_cast<int64_t>(a.is_swa_layer.size()) &&
                                 a.is_swa_layer[static_cast<size_t>(src)] != 0;
            if (src_swa != is_swa_l) {
                mixed_alias = true;
            }
        }
    }
    out.all_kv_owners_swa = (a.sliding_window > 0 && n_kv_owners > 0 && n_swa_owners == n_kv_owners && !mixed_alias);
    out.swa_reclaim_supported = req.enable_swa_reclaim && out.all_kv_owners_swa;

    // G3 C ABI boundary keeps MoE paged execution fail-closed until G4 MoE routing unifies behind ABI.
    if (req.g3_abi_boundary && is_moe) {
        return reject(out, req.explicit_paged_request, /*allow_auto_fallback=*/true,
                      "MoE paged KV is unsupported in G3 dense native ABI runtime: " + a.arch_name);
    }

    // Hybrid/Recurrent joint ownership invariant: multi-seq paged execution requires active
    // recurrent schema and transactional backups so KV + recurrent state roll back atomically.
    if (is_hyb) {
        if (!a.recurrent.active()) {
            return reject(out, req.explicit_paged_request, /*allow_auto_fallback=*/true,
                          "hybrid architecture lacks active RecurrentStateSchema for paged KV: " + a.arch_name);
        }
        if (req.n_seq_max > 1 && !req.enable_recurrent_tx_backups) {
            return reject(out, req.explicit_paged_request, /*allow_auto_fallback=*/true,
                          "multi-sequence hybrid paged KV requires enable_recurrent_tx_backups=true");
        }
    }

    out.allowed = true;
    out.fallback_to_contiguous = false;
    out.reason = "supported";
    return out;
}

} // namespace zwaan::native
