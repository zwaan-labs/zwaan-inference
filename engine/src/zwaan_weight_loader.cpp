// Zwaan Native Weight Materializer implementation (G3.2).
// Zero llama.cpp dependencies (reuses NativeGgufModel, ModelWeightStore, ResidencyController, libggml).

#include "zwaan_weight_loader.h"
#include "zwaan_admission.h"
#include "zwaan_hybrid_dispatch.h"
#include "zwaan_ple_storage.h"
#include "zwaan_repack_loader.h"
// [Z10F-W4-DENSE-BEGIN]
#include "zwaan_w4_dense.h"
// [Z10F-W4-DENSE-END]

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>
#include <unordered_set>

namespace zwaan::native {

namespace {

inline bool checked_align_up(size_t val, size_t alignment, size_t & out) {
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

inline bool checked_mul_add_size(size_t a, size_t b, size_t add, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return false;
    }
    const size_t prod = a * b;
    if (prod > std::numeric_limits<size_t>::max() - add) {
        return false;
    }
    out = prod + add;
    return true;
}

struct PendingTensor {
    const TensorDesc * desc    = nullptr;
    ggml_tensor *      tensor  = nullptr;
    bool               on_gpu  = false;
};

int64_t parse_blk_layer_idx(const std::string & name) {
    if (name.compare(0, 4, "blk.") != 0) { return -1; }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) { return -1; }
    char * end = nullptr;
    const long v = std::strtol(name.c_str() + 4, &end, 10);
    return (end && end == name.c_str() + dot && v >= 0) ? static_cast<int64_t>(v) : -1;
}

bool should_defer_ple_binding(
        const NativeGgufModel &          gguf,
        const TensorDesc &               ple_td,
        const WeightMaterializeOptions & options,
        bool                             has_gpu,
        int64_t                          gpu_layers,
        bool                             offload_output,
        bool                             offload_tok) {
    if (options.defer_ple_table_binding) { return true; }
    const PleStorageOverride ov = parse_ple_storage_override_env();
    if (ov == PleStorageOverride::ForceStorage) { return true; }
    if (ov == PleStorageOverride::ForceRam) { return false; }

    uint64_t non_ple_host = 0;
    uint64_t moe_host = 0;
    for (const auto & td : gguf.tensors()) {
        if (is_engram_table_tensor_name(td.name)) { continue; }
        const int64_t il = parse_blk_layer_idx(td.name);
        const bool is_exp = (il >= 0 && td.name.find("_exps") != std::string::npos);
        bool on_gpu = false;
        if (il >= 0) {
            on_gpu = has_gpu && (il < gpu_layers) && (!is_exp || options.offload_routed_experts);
        } else if (td.name == "token_embd.weight") {
            on_gpu = offload_tok;
        } else if (td.name == "rope_freqs.weight") {
            on_gpu = (gpu_layers > 0);
        } else if (td.name == "output.weight" || td.name == "output.bias" ||
                   td.name == "output_norm.weight" || td.name == "output_hc_norm.weight" ||
                   td.name == "output_hc_down.weight" || td.name == "output_hc_up.weight" ||
                   td.name == "hc_head_norm.weight" || td.name == "hc_head_down.weight" ||
                   td.name == "hc_head_up.weight" || td.name == "per_layer_model_proj.weight" ||
                   td.name == "per_layer_proj_norm.weight") {
            on_gpu = offload_output;
        }
        if (on_gpu) { continue; }
        if (is_exp) { moe_host += td.nbytes; }
        else { non_ple_host += td.nbytes; }
    }
    const uint64_t explicit_cache = parse_ple_cache_mib_env();
    const PleResidencyDecision dec = select_ple_residency_policy(
        zwaan_probe_host_memory(), ple_td.nbytes, non_ple_host, moe_host, explicit_cache);
    return dec.policy == PleResidencyPolicy::StorageBackedBoundedCache;
}

ggml_tensor * create_ggml_tensor_from_desc(ggml_context * ctx, const TensorDesc & desc) {
    const auto gtype = static_cast<ggml_type>(desc.quant.type_id);
    ggml_tensor * t = nullptr;
    switch (desc.n_dims) {
        case 1: t = ggml_new_tensor_1d(ctx, gtype, desc.ne[0]); break;
        case 2: t = ggml_new_tensor_2d(ctx, gtype, desc.ne[0], desc.ne[1]); break;
        case 3: t = ggml_new_tensor_3d(ctx, gtype, desc.ne[0], desc.ne[1], desc.ne[2]); break;
        case 4: t = ggml_new_tensor_4d(ctx, gtype, desc.ne[0], desc.ne[1], desc.ne[2], desc.ne[3]); break;
        default: return nullptr;
    }
    if (t) {
        ggml_set_name(t, desc.name.c_str());
    }
    return t;
}

} // namespace

NativeWeightModel::~NativeWeightModel() {
    if (ggml_ctx_) {
        ggml_free(ggml_ctx_);
        ggml_ctx_ = nullptr;
    }
    residency_.reset();
    weight_store_.release_all();
    native_q40_store_.clear();
    // [Z10F-C2-NATIVE-BEGIN]
    native_q4k_store_.clear();
    // [Z10F-C2-NATIVE-END]
    gguf_.reset();
}

MaterializeResult NativeWeightModel::load(
        const std::string &                  model_path,
        const WeightMaterializeOptions &     options,
        std::unique_ptr<NativeWeightModel> & out_model) {
    out_model.reset();
    LoaderOptions lopt{};
    lopt.map_tensors = options.use_mmap;
    std::unique_ptr<NativeGgufModel> gguf;
    LoaderError lerr = NativeGgufModel::open(model_path, lopt, gguf);
    if (!lerr) {
        return {false, "GGUF open failed: " + lerr.message};
    }
    return materialize(std::move(gguf), options, out_model);
}

MaterializeResult NativeWeightModel::materialize(
        std::unique_ptr<NativeGgufModel>     gguf,
        const WeightMaterializeOptions &     options,
        std::unique_ptr<NativeWeightModel> & out_model) {
    out_model.reset();
    if (!gguf) {
        return {false, "null NativeGgufModel"};
    }
    const auto t0 = std::chrono::steady_clock::now();

    ModelArchDesc arch;
    auto val = extract_and_validate_arch(*gguf, arch);
    if (!val) {
        return {false, "architecture validation failed: " + val.error};
    }

    auto model = std::make_unique<NativeWeightModel>();
    model->gguf_ = std::move(gguf);
    model->arch_ = arch;
    model->gpu_device_ = (options.n_gpu_layers > 0) ? options.gpu_device : nullptr;

    // Count exact tensor metadata objects required (no_alloc ggml_context).
    // Global: tok_embd + output_norm + optional output + optional output_b + PLE (<= 8)
    // Per layer: up to 28 tensors (dense + Q/K norms + post-norms + biases + PLE + out_scale + MoE)
    size_t max_tensors = 0;
    size_t meta_mem_size = 0;
    if (arch.n_layers < 0 ||
        !checked_mul_add_size(static_cast<size_t>(arch.n_layers), 56u, 32u, max_tensors) ||
        !checked_mul_add_size(ggml_tensor_overhead(), max_tensors, 4096u, meta_mem_size)) {
        return {false, "weight tensor metadata size overflow"};
    }
    ggml_init_params gparams{};
    gparams.mem_size   = meta_mem_size;
    gparams.mem_buffer = nullptr;
    gparams.no_alloc   = true;
    model->ggml_ctx_   = ggml_init(gparams);
    if (!model->ggml_ctx_) {
        return {false, "ggml_init failed for weight tensor metadata context"};
    }

    const bool has_gpu = (model->gpu_device_ != nullptr && options.n_gpu_layers > 0);
    const int64_t gpu_layers = has_gpu ? std::min<int64_t>(options.n_gpu_layers, arch.n_layers) : 0;
    // Match standard offload convention: ngl > n_layers also offloads output_norm + output head.
    const bool offload_output = has_gpu && (options.n_gpu_layers > arch.n_layers);
    const bool offload_tok = has_gpu && (options.offload_tok_embd || (arch.tie_word_embeddings && offload_output));

    std::vector<PendingTensor> pending;
    pending.reserve(max_tensors);

    auto register_tensor = [&](const std::string & name, bool on_gpu, ggml_tensor *& slot) -> MaterializeResult {
        const TensorDesc * td = model->gguf_->find_tensor(name);
        if (!td) {
            return {false, "internal error: validated tensor missing: " + name};
        }
        ggml_tensor * t = create_ggml_tensor_from_desc(model->ggml_ctx_, *td);
        if (!t) {
            return {false, "failed to create ggml_tensor header for '" + name + "'"};
        }
        if (ggml_nbytes(t) != td->nbytes) {
            std::ostringstream oss;
            oss << "ggml_nbytes mismatch for '" << name << "': ggml=" << ggml_nbytes(t)
                << " vs gguf=" << td->nbytes;
            return {false, oss.str()};
        }
        slot = t;
        pending.push_back(PendingTensor{td, t, on_gpu});
        return {true, {}};
    };

    auto bind_ple_table_tensor = [&]() -> MaterializeResult {
        const TensorDesc * ple_td = nullptr;
        for (const char * nm : {"per_layer_token_embd.weight", "engram_embd.weight", "gemma3n.per_layer_token_embd.weight"}) {
            if ((ple_td = model->gguf_->find_tensor(nm)) != nullptr) { break; }
        }
        if (!ple_td) {
            return {false, "internal error: validated tensor missing: per_layer_token_embd.weight / engram_embd.weight"};
        }
        const bool defer_ple = should_defer_ple_binding(
            *model->gguf_, *ple_td, options, has_gpu, gpu_layers, offload_output, offload_tok);
        if (defer_ple) {
            model->per_layer_tok_embd_ = create_ggml_tensor_from_desc(model->ggml_ctx_, *ple_td);
            if (!model->per_layer_tok_embd_) {
                return {false, "failed to create ggml_tensor header for '" + ple_td->name + "'"};
            }
            if (ggml_nbytes(model->per_layer_tok_embd_) != ple_td->nbytes) {
                return {false, "ggml_nbytes mismatch for deferred '" + ple_td->name + "'"};
            }
            return {true, {}};
        }
        return register_tensor(ple_td->name, false, model->per_layer_tok_embd_);
    };

    // Global tensors
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_custom_arch(arch.kind)) {
        model->w4_weights_ = std::make_unique<Z10fW4Weights>();
        bool tied = false;
        MaterializeResult wr = register_w4_dense_weights(
            *model->gguf_, arch, gpu_layers, offload_output, offload_tok,
            register_tensor, model->tok_embd_, model->output_norm_, model->output_,
            model->per_layer_tok_embd_, model->layers_, *model->w4_weights_, tied);
        if (!wr) { return wr; }
        if (!model->per_layer_tok_embd_ &&
            (model->gguf_->find_tensor("per_layer_token_embd.weight") ||
             model->gguf_->find_tensor("engram_embd.weight") ||
             model->gguf_->find_tensor("gemma3n.per_layer_token_embd.weight"))) {
            if (auto r = bind_ple_table_tensor(); !r) { return r; }
        }
        model->stats_.tied_output_weight = tied;
        if (tied) { model->arch_.tie_word_embeddings = true; }
    } else
// [Z10F-W4-DENSE-END]
    if (is_z10f_wired_hybrid_arch(arch.kind)) {
        model->hybrid_extra_ = std::make_unique<Z10fHybridExtraWeights>();
        bool tied = false;
        MaterializeResult hr = register_z10f_hybrid_weights(
            *model->gguf_, arch, gpu_layers, offload_output, offload_tok,
            register_tensor,
            model->tok_embd_, model->tok_norm_, model->tok_norm_b_,
            model->output_norm_, model->output_norm_b_, model->output_,
            model->layers_, *model->hybrid_extra_, tied);
        if (!hr) { return hr; }
        model->stats_.tied_output_weight = tied;
        if (tied) { model->arch_.tie_word_embeddings = true; }
    } else {
// [Z10F-DENSE-BEGIN]
    if (arch.tok_embd_fallback_out && !model->gguf_->find_tensor("token_embd.weight")) {
        if (auto r = register_tensor("output.weight", offload_tok, model->tok_embd_); !r) { return r; }
    } else {
        if (auto r = register_tensor("token_embd.weight", offload_tok, model->tok_embd_); !r) { return r; }
    }
    if (arch.has_pos_embd) {
        if (auto r = register_tensor("position_embd.weight", offload_tok, model->pos_embd_); !r) { return r; }
    }
    if (arch.has_tok_norm) {
        if (auto r = register_tensor("token_embd_norm.weight", offload_tok, model->tok_norm_); !r) { return r; }
        if (auto r = register_tensor("token_embd_norm.bias", offload_tok, model->tok_norm_b_); !r) { return r; }
    }
// [Z10F-DENSE-END]
    if (arch.hc.enabled) {
        const std::string p_hc_n = model->gguf_->find_tensor("output_hc_norm.weight") ? "output_hc_norm.weight" : "hc_head_norm.weight";
        const std::string p_hc_d = model->gguf_->find_tensor("output_hc_down.weight") ? "output_hc_down.weight" : "hc_head_down.weight";
        const std::string p_hc_u = model->gguf_->find_tensor("output_hc_up.weight")   ? "output_hc_up.weight"   : "hc_head_up.weight";
        if (auto r = register_tensor(p_hc_n, offload_output, model->hc_head_norm_); !r) { return r; }
        if (auto r = register_tensor(p_hc_d, offload_output, model->hc_head_down_); !r) { return r; }
        if (auto r = register_tensor(p_hc_u, offload_output, model->hc_head_up_); !r) { return r; }
    } else if (arch.has_output_norm) {
        if (auto r = register_tensor("output_norm.weight", offload_output, model->output_norm_); !r) { return r; }
        if (arch.has_output_norm_bias) {
            if (auto r = register_tensor("output_norm.bias", offload_output, model->output_norm_b_); !r) { return r; }
        }
    }

    if (arch.tie_word_embeddings) {
        model->output_ = model->tok_embd_;
        model->stats_.tied_output_weight = true;
    } else {
        if (auto r = register_tensor("output.weight", offload_output, model->output_); !r) { return r; }
    }
    if (arch.has_output_bias) {
        if (auto r = register_tensor("output.bias", offload_output, model->output_b_); !r) { return r; }
    }
    if (arch.ple_dim > 0 || arch.ple_ngram.enabled) {
        if (!model->per_layer_tok_embd_) {
            if (auto r = bind_ple_table_tensor(); !r) { return r; }
        }
        if (arch.ple_dim > 0) {
            if (auto r = register_tensor("per_layer_model_proj.weight", offload_output, model->per_layer_model_proj_); !r) { return r; }
            if (auto r = register_tensor("per_layer_proj_norm.weight", offload_output, model->per_layer_proj_norm_); !r) { return r; }
        } else if (model->gguf_->find_tensor("per_layer_token_embd.scale")) {
            if (auto r = register_tensor("per_layer_token_embd.scale", false, model->per_layer_tok_embd_s_); !r) { return r; }
        }
    }
    ggml_tensor * shared_rope_freqs = nullptr;
    if (model->gguf_->find_tensor("rope_freqs.weight") != nullptr) {
        // Placed on CPU or first GPU layer so ggml_rope_ext reads it directly.
        if (auto r = register_tensor("rope_freqs.weight", gpu_layers > 0, shared_rope_freqs); !r) { return r; }
    }
    ggml_tensor * shared_rope_long  = nullptr;
    ggml_tensor * shared_rope_short = nullptr;
    if (arch.rope_scaling.has_longrope_factors) {
        if (model->gguf_->find_tensor("rope_factors_long.weight") != nullptr) {
            if (auto r = register_tensor("rope_factors_long.weight", gpu_layers > 0, shared_rope_long); !r) { return r; }
        }
        if (model->gguf_->find_tensor("rope_factors_short.weight") != nullptr) {
            if (auto r = register_tensor("rope_factors_short.weight", gpu_layers > 0, shared_rope_short); !r) { return r; }
        }
    }

    // Per-layer tensors
    model->layers_.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool lgpu = has_gpu && (il < gpu_layers);
        auto & lw = model->layers_[static_cast<size_t>(il)];
        const auto & bf = arch.layer_biases[static_cast<size_t>(il)];
        lw.on_gpu = lgpu;
// [Z10F-C2-DENSE-BEGIN]
        if (arch.n_loops > 1 && arch.n_phys_layers > 0 && il >= arch.n_phys_layers) {
            lw = model->layers_[static_cast<size_t>(il % arch.n_phys_layers)];
            lw.on_gpu = lgpu;
            continue;
        }
        const bool skip_attn_l = arch.allow_zero_attn_or_ffn && arch.head_at(il) == 0;
        const bool lin_attn_l  = arch.allow_zero_attn_or_ffn && arch.head_at(il) > 0 && arch.head_kv_at(il) == 0;
// [Z10F-C2-DENSE-END]

        if (arch.hc.enabled) {
            if (auto r = register_tensor(p + "hc_attn_norm.weight", lgpu, lw.hc_attn_norm); !r) { return r; }
            if (bf.has_hc_down_inject) {
                if (auto r = register_tensor(p + "hc_attn_down_inject.weight", lgpu, lw.hc_attn_down_inj); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "hc_attn_down.weight", lgpu, lw.hc_attn_down); !r) { return r; }
                if (auto r = register_tensor(p + "hc_attn_inject.weight", lgpu, lw.hc_attn_inject); !r) { return r; }
            }
            if (auto r = register_tensor(p + "hc_attn_up.weight", lgpu, lw.hc_attn_up); !r) { return r; }
            if (auto r = register_tensor(p + "hc_ffn_norm.weight", lgpu, lw.hc_ffn_norm); !r) { return r; }
            if (model->gguf_->find_tensor(p + "hc_ffn_down_inject.weight")) {
                if (auto r = register_tensor(p + "hc_ffn_down_inject.weight", lgpu, lw.hc_ffn_down_inj); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "hc_ffn_down.weight", lgpu, lw.hc_ffn_down); !r) { return r; }
                if (auto r = register_tensor(p + "hc_ffn_inject.weight", lgpu, lw.hc_ffn_inject); !r) { return r; }
            }
            if (auto r = register_tensor(p + "hc_ffn_up.weight", lgpu, lw.hc_ffn_up); !r) { return r; }
            if (bf.has_ple_ngram) {
                if (auto r = register_tensor(p + "ple_key.weight", lgpu, lw.ple_key); !r) { return r; }
                if (auto r = register_tensor(p + "ple_value.weight", lgpu, lw.ple_value); !r) { return r; }
                if (auto r = register_tensor(p + "ple_norm_key.weight", lgpu, lw.ple_norm_key); !r) { return r; }
                if (auto r = register_tensor(p + "ple_norm_query.weight", lgpu, lw.ple_norm_query); !r) { return r; }
                if (auto r = register_tensor(p + "ple_norm_conv.weight", lgpu, lw.ple_norm_conv); !r) { return r; }
                if (auto r = register_tensor(p + "ple_conv1d.weight", lgpu, lw.ple_conv1d); !r) { return r; }
            }
        }
        if (bf.has_attn_norm) {
            if (auto r = register_tensor(p + "attn_norm.weight", lgpu, lw.attn_norm); !r) { return r; }
            if (bf.has_attn_norm_bias) {
                if (auto r = register_tensor(p + "attn_norm.bias", lgpu, lw.attn_norm_b); !r) { return r; }
            }
        }
// [Z10F-DENSE-BEGIN]
        if (bf.has_attn_norm_2) {
            if (auto r = register_tensor(p + "attn_norm_2.weight", lgpu, lw.attn_norm_2); !r) { return r; }
            if (bf.has_attn_norm_2_bias) {
                if (auto r = register_tensor(p + "attn_norm_2.bias", lgpu, lw.attn_norm_2_b); !r) { return r; }
            }
        }
// [Z10F-DENSE-END]
        if (skip_attn_l) {
            // deci attention-free layer: no attn_norm or projections
        } else if (lin_attn_l) {
            if (auto r = register_tensor(p + "attn_output.weight", lgpu, lw.wo); !r) { return r; }
            if (bf.has_o_bias) {
                if (auto r = register_tensor(p + "attn_output.bias", lgpu, lw.bo); !r) { return r; }
            }
        } else if (bf.is_recurrent) {
            if (bf.has_fused_qkv_gate) {
                if (auto r = register_tensor(p + "attn_qkv_gate.weight", lgpu, lw.wqkv_z); !r) { return r; }
            } else if (bf.has_ssm_in) {
                if (auto r = register_tensor(p + "ssm_in.weight", lgpu, lw.ssm_in); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "attn_qkv.weight", lgpu, lw.wqkv); !r) { return r; }
                if (auto r = register_tensor(p + "attn_gate.weight", lgpu, lw.wqkv_gate); !r) { return r; }
            }
            if (auto r = register_tensor(p + "ssm_conv1d.weight", lgpu, lw.ssm_conv1d); !r) { return r; }
            if (auto r = register_tensor(p + "ssm_dt.bias", lgpu, lw.ssm_dt); !r) { return r; }
            if (auto r = register_tensor(p + "ssm_a", lgpu, lw.ssm_a); !r) { return r; }
            if (bf.has_ssm_beta_alpha) {
                const std::string ba_name = model->gguf_->find_tensor(p + "ssm_beta_alpha.weight")
                    ? (p + "ssm_beta_alpha.weight") : (p + "ssm_ba.weight");
                if (auto r = register_tensor(ba_name, lgpu, lw.ssm_beta_alpha); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "ssm_beta.weight", lgpu, lw.ssm_beta); !r) { return r; }
                if (auto r = register_tensor(p + "ssm_alpha.weight", lgpu, lw.ssm_alpha); !r) { return r; }
            }
            if (auto r = register_tensor(p + "ssm_norm.weight", lgpu, lw.ssm_norm); !r) { return r; }
            if (auto r = register_tensor(p + "ssm_out.weight", lgpu, lw.ssm_out); !r) { return r; }
        } else if (arch.is_mla_arch()) {
            if (bf.has_mla_q_a) {
                if (auto r = register_tensor(p + "attn_q_a.weight", lgpu, lw.wq_a); !r) { return r; }
                if (auto r = register_tensor(p + "attn_q_a_norm.weight", lgpu, lw.wq_a_norm); !r) { return r; }
                if (auto r = register_tensor(p + "attn_q_b.weight", lgpu, lw.wq_b); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "attn_q.weight", lgpu, lw.wq); !r) { return r; }
            }
            if (auto r = register_tensor(p + "attn_kv_a_mqa.weight", lgpu, lw.wkv_a_mqa); !r) { return r; }
            if (auto r = register_tensor(p + "attn_kv_a_norm.weight", lgpu, lw.wkv_a_norm); !r) { return r; }
            if (bf.has_mla_unsplit_kv_b) {
                if (auto r = register_tensor(p + "attn_kv_b.weight", lgpu, lw.wkv_b); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "attn_k_b.weight", lgpu, lw.wk_b); !r) { return r; }
                if (auto r = register_tensor(p + "attn_v_b.weight", lgpu, lw.wv_b); !r) { return r; }
            }
            if (auto r = register_tensor(p + "attn_output.weight", lgpu, lw.wo); !r) { return r; }
        } else if (bf.has_fused_qkv) {
            if (auto r = register_tensor(p + "attn_qkv.weight", lgpu, lw.wqkv_dense); !r) { return r; }
            if (bf.has_q_bias) {
                if (auto r = register_tensor(p + "attn_qkv.bias", lgpu, lw.bqkv_dense); !r) { return r; }
            }
            if (auto r = register_tensor(p + "attn_output.weight", lgpu, lw.wo); !r) { return r; }
            if (bf.has_o_bias) {
                if (auto r = register_tensor(p + "attn_output.bias", lgpu, lw.bo); !r) { return r; }
            }
        } else {
            if (auto r = register_tensor(p + "attn_q.weight", lgpu, lw.wq); !r) { return r; }
            if (bf.has_q_bias) {
                if (auto r = register_tensor(p + "attn_q.bias", lgpu, lw.bq); !r) { return r; }
            }
            if (bf.has_kv) {
                if (auto r = register_tensor(p + "attn_k.weight", lgpu, lw.wk); !r) { return r; }
                if (bf.has_k_bias) {
                    if (auto r = register_tensor(p + "attn_k.bias", lgpu, lw.bk); !r) { return r; }
                }
                if (bf.has_v_weight) {
                    if (auto r = register_tensor(p + "attn_v.weight", lgpu, lw.wv); !r) { return r; }
                    if (bf.has_v_bias) {
                        if (auto r = register_tensor(p + "attn_v.bias", lgpu, lw.bv); !r) { return r; }
                    }
                }
            }
            if (auto r = register_tensor(p + "attn_output.weight", lgpu, lw.wo); !r) { return r; }
            if (bf.has_o_bias) {
                if (auto r = register_tensor(p + "attn_output.bias", lgpu, lw.bo); !r) { return r; }
            }
            if (bf.has_qsa_indexer) {
                if (auto r = register_tensor(p + "indexer.q_proj.weight", lgpu, lw.indexer_q_proj); !r) { return r; }
                if (auto r = register_tensor(p + "indexer.k_proj.weight", lgpu, lw.indexer_k_proj); !r) { return r; }
                if (auto r = register_tensor(p + "indexer.q_norm.weight", lgpu, lw.indexer_q_norm); !r) { return r; }
                if (auto r = register_tensor(p + "indexer.k_norm.weight", lgpu, lw.indexer_k_norm); !r) { return r; }
            }
        }
        if (bf.has_attn_sinks) {
            if (auto r = register_tensor(p + "attn_sinks.weight", lgpu, lw.attn_sinks); !r) { return r; }
        }
// [Z10F-C2-DENSE-BEGIN]
        if (bf.has_attn_gate) {
            if (auto r = register_tensor(p + "attn_gate.weight", lgpu, lw.wqkv_gate); !r) { return r; }
        }
// [Z10F-C2-DENSE-END]
        if (bf.has_q_norm) {
            if (auto r = register_tensor(p + "attn_q_norm.weight", lgpu, lw.attn_q_norm); !r) { return r; }
// [Z10F-DENSE-BEGIN]
            if (bf.has_q_norm_bias) {
                if (auto r = register_tensor(p + "attn_q_norm.bias", lgpu, lw.attn_q_norm_b); !r) { return r; }
            }
// [Z10F-DENSE-END]
        }
        if (bf.has_k_norm) {
            if (auto r = register_tensor(p + "attn_k_norm.weight", lgpu, lw.attn_k_norm); !r) { return r; }
// [Z10F-DENSE-BEGIN]
            if (bf.has_k_norm_bias) {
                if (auto r = register_tensor(p + "attn_k_norm.bias", lgpu, lw.attn_k_norm_b); !r) { return r; }
            }
// [Z10F-DENSE-END]
        }
        if (bf.has_rope_freqs && shared_rope_freqs) {
            lw.rope_freqs = shared_rope_freqs;
        }
        lw.rope_long  = shared_rope_long;
        lw.rope_short = shared_rope_short;
        if (bf.has_out_scale) {
            if (auto r = register_tensor(p + "layer_output_scale.weight", lgpu, lw.layer_out_scale); !r) { return r; }
        }
        if (bf.has_attn_post_norm) {
            const std::string apn = bf.has_attn_out_norm_as_post
                ? (p + "attn_output_norm.weight")
                : (p + "post_attention_norm.weight");
            if (auto r = register_tensor(apn, lgpu, lw.attn_post_norm); !r) { return r; }
        }
        if (bf.has_ffn_norm) {
            const std::string fn = bf.has_attn_out_norm_as_ffn
                ? (p + "attn_output_norm.weight")
                : (p + "ffn_norm.weight");
            if (auto r = register_tensor(fn, lgpu, lw.ffn_norm); !r) { return r; }
            if (bf.has_ffn_norm_bias) {
                if (auto r = register_tensor(p + "ffn_norm.bias", lgpu, lw.ffn_norm_b); !r) { return r; }
            }
        }
// [Z10F-DENSE-BEGIN]
        if (bf.has_ffn_norm_exps) {
            if (auto r = register_tensor(p + "ffn_norm_exps.weight", lgpu, lw.ffn_norm_exps); !r) { return r; }
        }
// [Z10F-DENSE-END]
        if (bf.has_moe) {
            const bool exp_gpu = lgpu && options.offload_routed_experts;
            if (auto r = register_tensor(p + "ffn_gate_inp.weight", lgpu, lw.ffn_gate_inp); !r) { return r; }
            if (bf.has_moe_router_bias) {
                if (auto r = register_tensor(p + "ffn_gate_inp.bias", lgpu, lw.ffn_gate_inp_b); !r) { return r; }
            }
            if (bf.has_moe_exp_probs_b) {
                if (auto r = register_tensor(p + "exp_probs_b.bias", lgpu, lw.ffn_exp_probs_b); !r) { return r; }
            }
            if (bf.has_moe_router_scale) {
                if (auto r = register_tensor(p + "ffn_gate_inp.scale", lgpu, lw.ffn_gate_inp_s); !r) { return r; }
            }
            if (bf.has_fused_gate_up_exps) {
                if (auto r = register_tensor(p + "ffn_gate_up_exps.weight", exp_gpu, lw.ffn_gate_up_exps); !r) { return r; }
            } else {
                if (auto r = register_tensor(p + "ffn_gate_exps.weight", exp_gpu, lw.ffn_gate_exps); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_up_exps.weight", exp_gpu, lw.ffn_up_exps); !r) { return r; }
            }
            if (bf.has_moe_gate_exp_bias) {
                if (auto r = register_tensor(p + "ffn_gate_exps.bias", exp_gpu, lw.ffn_gate_exps_b); !r) { return r; }
            }
            if (bf.has_moe_up_exp_bias) {
                if (auto r = register_tensor(p + "ffn_up_exps.bias", exp_gpu, lw.ffn_up_exps_b); !r) { return r; }
            }
            if (auto r = register_tensor(p + "ffn_down_exps.weight", exp_gpu, lw.ffn_down_exps); !r) { return r; }
            if (bf.has_moe_down_exp_bias) {
                if (auto r = register_tensor(p + "ffn_down_exps.bias", exp_gpu, lw.ffn_down_exps_b); !r) { return r; }
            }
            if (bf.has_down_exps_scale) {
                if (auto r = register_tensor(p + "ffn_down_exps.scale", exp_gpu, lw.ffn_down_exps_s); !r) { return r; }
            }
            if (bf.has_gemma4_moe_norms) {
                if (auto r = register_tensor(p + "pre_ffw_norm_2.weight", lgpu, lw.ffn_pre_norm_2); !r) { return r; }
                if (auto r = register_tensor(p + "post_ffw_norm_1.weight", lgpu, lw.ffn_post_norm_1); !r) { return r; }
                if (auto r = register_tensor(p + "post_ffw_norm_2.weight", lgpu, lw.ffn_post_norm_2); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_gate.weight", lgpu, lw.ffn_gate); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_up.weight", lgpu, lw.ffn_up); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_down.weight", lgpu, lw.ffn_down); !r) { return r; }
            }
            if (bf.has_shared_expert) {
                if (!bf.has_fused_shexp_up) {
                    if (auto r = register_tensor(p + "ffn_gate_shexp.weight", lgpu, lw.ffn_gate_shexp); !r) { return r; }
                }
                if (auto r = register_tensor(p + "ffn_up_shexp.weight", lgpu, lw.ffn_up_shexp); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_down_shexp.weight", lgpu, lw.ffn_down_shexp); !r) { return r; }
                if (bf.has_shared_expert_gate) {
                    if (auto r = register_tensor(p + "ffn_gate_inp_shexp.weight", lgpu, lw.ffn_gate_inp_shexp); !r) { return r; }
                }
            }
// [Z10F-C2-DENSE-BEGIN]
            if (bf.has_chexps) {
                if (auto r = register_tensor(p + "ffn_gate_chexps.weight", exp_gpu, lw.ffn_gate_chexps); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_up_chexps.weight", exp_gpu, lw.ffn_up_chexps); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_down_chexps.weight", exp_gpu, lw.ffn_down_chexps); !r) { return r; }
            }
// [Z10F-C2-DENSE-END]
// [Z10F-DENSE-BEGIN]
            if (bf.has_dense_ffn_with_moe) {
                if (auto r = register_tensor(p + "ffn_gate.weight", lgpu, lw.ffn_gate); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_up.weight", lgpu, lw.ffn_up); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_down.weight", lgpu, lw.ffn_down); !r) { return r; }
            }
// [Z10F-DENSE-END]
        } else if (arch.allow_zero_attn_or_ffn && arch.ff_at(il) == 0) {
            // deci FFN-free layer
        } else {
            if (!bf.has_fused_ffn_up && model->gguf_->find_tensor(p + "ffn_gate.weight")) {
                if (auto r = register_tensor(p + "ffn_gate.weight", lgpu, lw.ffn_gate); !r) { return r; }
                if (bf.has_ffn_gate_bias) {
                    if (auto r = register_tensor(p + "ffn_gate.bias", lgpu, lw.ffn_gate_b); !r) { return r; }
                }
            }
            if (auto r = register_tensor(p + "ffn_up.weight", lgpu, lw.ffn_up); !r) { return r; }
            if (bf.has_ffn_up_bias) {
                if (auto r = register_tensor(p + "ffn_up.bias", lgpu, lw.ffn_up_b); !r) { return r; }
            }
            if (auto r = register_tensor(p + "ffn_down.weight", lgpu, lw.ffn_down); !r) { return r; }
            if (bf.has_ffn_down_bias) {
                if (auto r = register_tensor(p + "ffn_down.bias", lgpu, lw.ffn_down_b); !r) { return r; }
            }
        }
        if (bf.has_ffn_post_norm) {
            const std::string fpn = bf.has_layer_out_norm_as_post
                ? (p + "layer_out_norm.weight")
                : (p + "post_ffw_norm.weight");
            if (auto r = register_tensor(fpn, lgpu, lw.ffn_post_norm); !r) { return r; }
        }
        if (bf.has_ple) {
            if (auto r = register_tensor(p + "inp_gate.weight", lgpu, lw.per_layer_inp_gate); !r) { return r; }
            if (auto r = register_tensor(p + "proj.weight", lgpu, lw.per_layer_proj); !r) { return r; }
            if (auto r = register_tensor(p + "post_norm.weight", lgpu, lw.per_layer_post_norm); !r) { return r; }
        }
    }
    } // !is_z10f_wired_hybrid_arch

    // Separate CPU and GPU placement lists.
    std::vector<PendingTensor *> gpu_list;
    std::vector<PendingTensor *> cpu_list;
    std::unordered_set<std::string> gpu_names;
    std::unordered_set<std::string> anon_host_names;
    for (auto & pt : pending) {
        if (pt.on_gpu) {
            gpu_list.push_back(&pt);
            gpu_names.insert(pt.desc->name);
        } else {
            cpu_list.push_back(&pt);
        }
    }

    // ---- 1. Materialize GPU weights (packed with exact backend alloc_size + alignment) ----
    if (!gpu_list.empty()) {
        ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(model->gpu_device_);
        if (!gpu_buft) {
            return {false, "GPU device returned null default buffer type"};
        }
        const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 32);
        const size_t max_buf = ggml_backend_buft_get_max_size(gpu_buft);

        // Partition GPU tensors into one or more buffers respecting max_buf and calculate exact VRAM needed.
        struct ChunkPlan {
            std::vector<std::pair<PendingTensor *, size_t>> placements;
            size_t total_bytes = 0;
        };
        std::vector<ChunkPlan> chunks;
        chunks.emplace_back();
        uint64_t total_gpu_alloc = 0;

        for (PendingTensor * pt : gpu_list) {
            const size_t sz = ggml_backend_buft_get_alloc_size(gpu_buft, pt->tensor);
            if (sz == 0) {
                return {false, "zero GPU alloc size for tensor '" + pt->desc->name + "'"};
            }
            if (max_buf > 0 && sz > max_buf) {
                return {false, "tensor '" + pt->desc->name + "' exceeds GPU max buffer size"};
            }
            size_t off = 0;
            if (!checked_align_up(chunks.back().total_bytes, align, off)) {
                return {false, "GPU weight buffer offset overflow for '" + pt->desc->name + "'"};
            }
            if (max_buf > 0 && !chunks.back().placements.empty() &&
                (sz > max_buf || off > max_buf - sz)) {
                if (chunks.back().total_bytes > std::numeric_limits<uint64_t>::max() - total_gpu_alloc) {
                    return {false, "GPU weight total allocation size overflow"};
                }
                total_gpu_alloc += chunks.back().total_bytes;
                chunks.emplace_back();
                off = 0;
            }
            size_t next_end = 0;
            if (sz > std::numeric_limits<size_t>::max() - off ||
                !checked_align_up(off + sz, align, next_end)) {
                return {false, "GPU weight chunk size overflow for '" + pt->desc->name + "'"};
            }
            chunks.back().placements.emplace_back(pt, off);
            chunks.back().total_bytes = next_end;
        }
        if (chunks.back().total_bytes > std::numeric_limits<uint64_t>::max() - total_gpu_alloc) {
            return {false, "GPU weight total allocation size overflow"};
        }
        total_gpu_alloc += chunks.back().total_bytes;

        // Pre-allocation VRAM admission check against live device free memory and explicit cap.
        size_t dev_free = 0, dev_total = 0;
        ggml_backend_dev_memory(model->gpu_device_, &dev_free, &dev_total);
        if (options.vram_budget_bytes > 0 && total_gpu_alloc > options.vram_budget_bytes) {
            std::ostringstream oss;
            oss << "GPU weight admission rejected: required " << (total_gpu_alloc >> 20)
                << " MiB > configured vram_budget " << (options.vram_budget_bytes >> 20) << " MiB";
            return {false, oss.str()};
        }
        if (dev_free > 0) {
            const uint64_t usable = (dev_free > options.vram_reserve_bytes)
                                    ? (dev_free - options.vram_reserve_bytes) : 0;
            if (total_gpu_alloc > usable) {
                std::ostringstream oss;
                oss << "GPU weight admission rejected: required " << (total_gpu_alloc >> 20)
                    << " MiB > usable VRAM " << (usable >> 20) << " MiB (free="
                    << (dev_free >> 20) << " MiB, reserve=" << (options.vram_reserve_bytes >> 20) << " MiB)";
                return {false, oss.str()};
            }
        }
        if (options.vram_budget_bytes > 0) {
            model->weight_store_.set_budget_cap_bytes(options.vram_budget_bytes);
        }

        // Allocate GPU buffers (with full rollback on any partial failure).
        std::vector<uint8_t> staging_read_buf;
        for (const auto & ch : chunks) {
            if (ch.placements.empty()) { continue; }
            std::string alloc_err;
            BufferHandle h = model->weight_store_.allocate_weight_buffer(
                BufferClass::ModelWeightGpu, gpu_buft, ch.total_bytes, &alloc_err);
            if (!h.valid()) {
                model->weight_store_.release_all();
                return {false, "GPU weight allocation failed (rolled back): " + alloc_err};
            }
            model->stats_.gpu_buffer_count++;
            uint8_t * gpu_base = static_cast<uint8_t *>(h.base);

            for (const auto & [pt, off] : ch.placements) {
                const enum ggml_status st = ggml_backend_tensor_alloc(h.buffer, pt->tensor, gpu_base + off);
                if (st != GGML_STATUS_SUCCESS) {
                    model->weight_store_.release_all();
                    return {false, "ggml_backend_tensor_alloc failed on GPU for '" + pt->desc->name + "'"};
                }
                const uint8_t * src = model->gguf_->tensor_data(*pt->desc);
                if (src) {
                    ggml_backend_tensor_set(pt->tensor, src, 0, pt->desc->nbytes);
                } else {
                    staging_read_buf.resize(pt->desc->nbytes);
                    LoaderError rerr = model->gguf_->read_tensor_bytes(
                        *pt->desc, staging_read_buf.data(), staging_read_buf.size());
                    if (!rerr) {
                        model->weight_store_.release_all();
                        return {false, "read_tensor_bytes failed for '" + pt->desc->name + "': " + rerr.message};
                    }
                    ggml_backend_tensor_set(pt->tensor, staging_read_buf.data(), 0, pt->desc->nbytes);
                }
                model->stats_.gpu_tensors++;
                model->stats_.gpu_transfer_bytes += pt->desc->nbytes;
            }
            model->stats_.gpu_alloc_bytes += h.capacity;
        }
    }

    // ---- 2. Materialize CPU weights (TRUE zero-copy mmap when mapped; optional parallel CPU_REPACK for routed MoE experts) ----
    if (!cpu_list.empty()) {
        std::vector<PendingCpuTensor> repack_input;
        repack_input.reserve(cpu_list.size());
        for (PendingTensor * pt : cpu_list) {
            repack_input.push_back(PendingCpuTensor{pt->desc, pt->tensor});
        }
        std::vector<PendingCpuTensor> rem_cpu;
        std::unordered_map<const ggml_tensor *, q40::CustomQ40MatMulCtx *> native_q40_map;
        // [Z10F-C2-NATIVE-BEGIN]
        std::unordered_map<const ggml_tensor *, q4k::CustomQ4KMatMulCtx *> native_q4k_map;
        // [Z10F-C2-NATIVE-END]
        materialize_cpu_repack_tensors(
            *model->gguf_, model->weight_store_, options,
            repack_input, anon_host_names, model->stats_, rem_cpu,
            &model->native_q40_store_, &native_q40_map,
            &model->native_q4k_store_, &native_q4k_map);
        if (!native_q40_map.empty()) {
            auto lookup_z40 = [&](const ggml_tensor * t) -> q40::CustomQ40MatMulCtx * {
                auto it = native_q40_map.find(t);
                return (it != native_q40_map.end()) ? it->second : nullptr;
            };
            for (auto & lw : model->layers_) {
                lw.ffn_gate_up_exps_z40 = lookup_z40(lw.ffn_gate_up_exps);
                lw.ffn_gate_exps_z40    = lookup_z40(lw.ffn_gate_exps);
                lw.ffn_up_exps_z40      = lookup_z40(lw.ffn_up_exps);
                lw.ffn_down_exps_z40    = lookup_z40(lw.ffn_down_exps);
            }
        }
        // [Z10F-C2-NATIVE-BEGIN]
        if (!native_q4k_map.empty()) {
            auto lookup_z4k = [&](const ggml_tensor * t) -> q4k::CustomQ4KMatMulCtx * {
                auto it = native_q4k_map.find(t);
                return (it != native_q4k_map.end()) ? it->second : nullptr;
            };
            for (auto & lw : model->layers_) {
                lw.ffn_gate_up_exps_z4k = lookup_z4k(lw.ffn_gate_up_exps);
                lw.ffn_gate_exps_z4k    = lookup_z4k(lw.ffn_gate_exps);
                lw.ffn_up_exps_z4k      = lookup_z4k(lw.ffn_up_exps);
                lw.ffn_down_exps_z4k    = lookup_z4k(lw.ffn_down_exps);
            }
        }
        // [Z10F-C2-NATIVE-END]
        if (!rem_cpu.empty() && model->gguf_->is_mapped()) {
            // Create one zero-copy ggml_backend_cpu_buffer_from_ptr wrapper per shard that holds CPU tensors.
            const size_t n_shards = model->gguf_->shards().size();
            std::vector<ggml_backend_buffer_t> shard_bufs(n_shards, nullptr);
            for (const auto & pt : rem_cpu) {
                const uint32_t sidx = pt.desc->shard_index;
                if (sidx >= n_shards) {
                    model->weight_store_.release_all();
                    return {false, "invalid shard index for tensor '" + pt.desc->name + "'"};
                }
                if (model->gguf_->is_tensor_transcoded(*pt.desc)) {
                    const uint8_t * tptr = model->gguf_->tensor_data(*pt.desc);
                    const size_t tsz = static_cast<size_t>(pt.desc->nbytes);
                    if (!tptr || tsz == 0) {
                        model->weight_store_.release_all();
                        return {false, "null transcoded tensor_data for '" + pt.desc->name + "'"};
                    }
                    ggml_backend_buffer_t tbuf = ggml_backend_cpu_buffer_from_ptr(const_cast<uint8_t *>(tptr), tsz);
                    if (!tbuf) {
                        model->weight_store_.release_all();
                        return {false, "ggml_backend_cpu_buffer_from_ptr failed for transcoded '" + pt.desc->name + "'"};
                    }
                    model->weight_store_.register_file_mapped_view(tptr, tsz, pt.desc->name + ".tq2_0", tbuf);
                    const enum ggml_status st = ggml_backend_tensor_alloc(tbuf, pt.tensor, const_cast<uint8_t *>(tptr));
                    if (st != GGML_STATUS_SUCCESS) {
                        model->weight_store_.release_all();
                        return {false, "ggml_backend_tensor_alloc failed (transcoded) for '" + pt.desc->name + "'"};
                    }
                    model->stats_.cpu_zero_copy_tensors++;
                    model->stats_.cpu_zero_copy_bytes += pt.desc->nbytes;
                    continue;
                }
                if (!shard_bufs[sidx]) {
                    const uint8_t * sbase = model->gguf_->shard_base(sidx);
                    const uint64_t  ssize = model->gguf_->shards()[sidx].file_size;
                    if (!sbase || ssize == 0 || ssize > std::numeric_limits<size_t>::max()) {
                        model->weight_store_.release_all();
                        return {false, "mapped shard base null or size out of range for shard " + std::to_string(sidx)};
                    }
                    ggml_backend_buffer_t wbuf = ggml_backend_cpu_buffer_from_ptr(
                        const_cast<uint8_t *>(sbase), static_cast<size_t>(ssize));
                    if (!wbuf) {
                        model->weight_store_.release_all();
                        return {false, "ggml_backend_cpu_buffer_from_ptr failed"};
                    }
                    model->weight_store_.register_file_mapped_view(
                        sbase, static_cast<size_t>(ssize), model->gguf_->shards()[sidx].path, wbuf);
                    shard_bufs[sidx] = wbuf;
                }
                const uint8_t * ptr = model->gguf_->tensor_data(*pt.desc);
                if (!ptr) {
                    model->weight_store_.release_all();
                    return {false, "null mmap tensor_data for '" + pt.desc->name + "'"};
                }
                const enum ggml_status st = ggml_backend_tensor_alloc(
                    shard_bufs[sidx], pt.tensor, const_cast<uint8_t *>(ptr));
                if (st != GGML_STATUS_SUCCESS) {
                    model->weight_store_.release_all();
                    return {false, "ggml_backend_tensor_alloc failed (mmap) for '" + pt.desc->name + "'"};
                }
                model->stats_.cpu_zero_copy_tensors++;
                model->stats_.cpu_zero_copy_bytes += pt.desc->nbytes;
            }
        } else if (!rem_cpu.empty()) {
            // Non-mmap mode: allocate packed CPU host weight buffer and pread directly.
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(cpu_buft), 32);
            std::vector<std::pair<PendingCpuTensor, size_t>> placements;
            size_t total_cpu = 0;
            for (const auto & pt : rem_cpu) {
                const size_t sz = ggml_backend_buft_get_alloc_size(cpu_buft, pt.tensor);
                size_t off = 0;
                size_t next_total = 0;
                if (!checked_align_up(total_cpu, align, off) ||
                    sz > std::numeric_limits<size_t>::max() - off ||
                    !checked_align_up(off + sz, align, next_total)) {
                    model->weight_store_.release_all();
                    return {false, "CPU weight buffer size overflow for '" + pt.desc->name + "'"};
                }
                placements.emplace_back(pt, off);
                total_cpu = next_total;
            }
            std::string alloc_err;
            BufferHandle h = model->weight_store_.allocate_weight_buffer(
                BufferClass::ModelWeightHost, cpu_buft, total_cpu, &alloc_err);
            if (!h.valid()) {
                model->weight_store_.release_all();
                return {false, "CPU weight allocation failed: " + alloc_err};
            }
            uint8_t * host_base = static_cast<uint8_t *>(h.base);
            for (const auto & [pt, off] : placements) {
                const enum ggml_status st = ggml_backend_tensor_alloc(h.buffer, pt.tensor, host_base + off);
                if (st != GGML_STATUS_SUCCESS) {
                    model->weight_store_.release_all();
                    return {false, "ggml_backend_tensor_alloc failed (CPU) for '" + pt.desc->name + "'"};
                }
                LoaderError rerr = model->gguf_->read_tensor_bytes(*pt.desc, host_base + off, pt.desc->nbytes);
                if (!rerr) {
                    model->weight_store_.release_all();
                    return {false, "read_tensor_bytes failed for '" + pt.desc->name + "': " + rerr.message};
                }
                anon_host_names.insert(pt.desc->name);
                model->stats_.cpu_copied_tensors++;
                model->stats_.cpu_copied_bytes += pt.desc->nbytes;
            }
        }
    }

    // ---- 3. Configure ResidencyController & reclaim offloaded process PTEs (evict OS page cache ONLY under RAM pressure) ----
    model->residency_ = std::make_unique<ResidencyController>(*model->gguf_);
    model->residency_->configure_placement(gpu_names, anon_host_names, 0, false);
    if (options.reclaim_offloaded && !gpu_names.empty() && model->gguf_->is_mapped()) {
        const ZwaanHostMemorySnapshot host = zwaan_probe_host_memory();
        const bool evict_page_cache =
            (host.pressure_level() != ZWAAN_PRESSURE_NORMAL) ||
            (host.mem_available_bytes > 0 && model->stats_.gpu_alloc_bytes > host.mem_available_bytes / 2u);
        model->stats_.host_reclaimed_bytes += model->residency_->reclaim_offloaded_file_pages(evict_page_cache);
    }

    model->stats_.offloaded_layers = static_cast<uint32_t>(gpu_layers);
    model->stats_.output_on_gpu    = offload_output;
    model->stats_.tok_embd_on_gpu  = offload_tok;

    const auto t1 = std::chrono::steady_clock::now();
    model->stats_.materialize_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    out_model = std::move(model);
    return {true, {}};
}

} // namespace zwaan::native
