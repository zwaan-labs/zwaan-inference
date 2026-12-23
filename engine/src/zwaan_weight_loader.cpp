// Zwaan Native Weight Materializer implementation (G3.2).
// Zero llama.cpp dependencies (reuses NativeGgufModel, ModelWeightStore, ResidencyController, libggml).

#include "zwaan_weight_loader.h"
#include "zwaan_admission.h"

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
        !checked_mul_add_size(static_cast<size_t>(arch.n_layers), 44u, 24u, max_tensors) ||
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

    // Global tensors
    if (auto r = register_tensor("token_embd.weight", offload_tok, model->tok_embd_); !r) { return r; }
    if (arch.hc.enabled) {
        const std::string p_hc_n = model->gguf_->find_tensor("output_hc_norm.weight") ? "output_hc_norm.weight" : "hc_head_norm.weight";
        const std::string p_hc_d = model->gguf_->find_tensor("output_hc_down.weight") ? "output_hc_down.weight" : "hc_head_down.weight";
        const std::string p_hc_u = model->gguf_->find_tensor("output_hc_up.weight")   ? "output_hc_up.weight"   : "hc_head_up.weight";
        if (auto r = register_tensor(p_hc_n, offload_output, model->hc_head_norm_); !r) { return r; }
        if (auto r = register_tensor(p_hc_d, offload_output, model->hc_head_down_); !r) { return r; }
        if (auto r = register_tensor(p_hc_u, offload_output, model->hc_head_up_); !r) { return r; }
    } else {
        if (auto r = register_tensor("output_norm.weight", offload_output, model->output_norm_); !r) { return r; }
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
    if (arch.ple_dim > 0) {
        // Keep large per_layer_token_embd lazily mmapped on CPU (matches gemma4.cpp:72 TENSOR_READ_LAZY).
        if (auto r = register_tensor("per_layer_token_embd.weight", false, model->per_layer_tok_embd_); !r) { return r; }
        if (auto r = register_tensor("per_layer_model_proj.weight", offload_output, model->per_layer_model_proj_); !r) { return r; }
        if (auto r = register_tensor("per_layer_proj_norm.weight", offload_output, model->per_layer_proj_norm_); !r) { return r; }
    } else if (arch.ple_ngram.enabled) {
        if (auto r = register_tensor("per_layer_token_embd.weight", false, model->per_layer_tok_embd_); !r) { return r; }
        if (model->gguf_->find_tensor("per_layer_token_embd.scale")) {
            if (auto r = register_tensor("per_layer_token_embd.scale", false, model->per_layer_tok_embd_s_); !r) { return r; }
        }
    }
    ggml_tensor * shared_rope_freqs = nullptr;
    if (model->gguf_->find_tensor("rope_freqs.weight") != nullptr) {
        // Placed on CPU or first GPU layer so ggml_rope_ext reads it directly.
        if (auto r = register_tensor("rope_freqs.weight", gpu_layers > 0, shared_rope_freqs); !r) { return r; }
    }

    // Per-layer tensors
    model->layers_.resize(static_cast<size_t>(arch.n_layers));
    for (int64_t il = 0; il < arch.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool lgpu = has_gpu && (il < gpu_layers);
        auto & lw = model->layers_[static_cast<size_t>(il)];
        const auto & bf = arch.layer_biases[static_cast<size_t>(il)];
        lw.on_gpu = lgpu;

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
        }
        if (bf.is_recurrent) {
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
        if (bf.has_q_norm) {
            if (auto r = register_tensor(p + "attn_q_norm.weight", lgpu, lw.attn_q_norm); !r) { return r; }
        }
        if (bf.has_k_norm) {
            if (auto r = register_tensor(p + "attn_k_norm.weight", lgpu, lw.attn_k_norm); !r) { return r; }
        }
        if (bf.has_rope_freqs && shared_rope_freqs) {
            lw.rope_freqs = shared_rope_freqs;
        }
        if (bf.has_out_scale) {
            if (auto r = register_tensor(p + "layer_output_scale.weight", lgpu, lw.layer_out_scale); !r) { return r; }
        }
        if (bf.has_attn_post_norm) {
            if (auto r = register_tensor(p + "post_attention_norm.weight", lgpu, lw.attn_post_norm); !r) { return r; }
        }
        if (bf.has_ffn_norm) {
            if (auto r = register_tensor(p + "ffn_norm.weight", lgpu, lw.ffn_norm); !r) { return r; }
        }
        if (bf.has_moe) {
            const bool exp_gpu = lgpu && options.offload_routed_experts;
            if (auto r = register_tensor(p + "ffn_gate_inp.weight", lgpu, lw.ffn_gate_inp); !r) { return r; }
            if (bf.has_moe_router_bias) {
                if (auto r = register_tensor(p + "ffn_gate_inp.bias", lgpu, lw.ffn_gate_inp_b); !r) { return r; }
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
            if (auto r = register_tensor(p + "ffn_down_exps.weight", exp_gpu, lw.ffn_down_exps); !r) { return r; }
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
                if (auto r = register_tensor(p + "ffn_gate_shexp.weight", lgpu, lw.ffn_gate_shexp); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_up_shexp.weight", lgpu, lw.ffn_up_shexp); !r) { return r; }
                if (auto r = register_tensor(p + "ffn_down_shexp.weight", lgpu, lw.ffn_down_shexp); !r) { return r; }
                if (bf.has_shared_expert_gate) {
                    if (auto r = register_tensor(p + "ffn_gate_inp_shexp.weight", lgpu, lw.ffn_gate_inp_shexp); !r) { return r; }
                }
            }
        } else {
            if (auto r = register_tensor(p + "ffn_gate.weight", lgpu, lw.ffn_gate); !r) { return r; }
            if (bf.has_ffn_gate_bias) {
                if (auto r = register_tensor(p + "ffn_gate.bias", lgpu, lw.ffn_gate_b); !r) { return r; }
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
            if (auto r = register_tensor(p + "post_ffw_norm.weight", lgpu, lw.ffn_post_norm); !r) { return r; }
        }
        if (bf.has_ple) {
            if (auto r = register_tensor(p + "inp_gate.weight", lgpu, lw.per_layer_inp_gate); !r) { return r; }
            if (auto r = register_tensor(p + "proj.weight", lgpu, lw.per_layer_proj); !r) { return r; }
            if (auto r = register_tensor(p + "post_norm.weight", lgpu, lw.per_layer_post_norm); !r) { return r; }
        }
    }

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

    // ---- 2. Materialize CPU weights (TRUE zero-copy mmap when mapped; optional CPU_REPACK for routed MoE experts) ----
    if (!cpu_list.empty()) {
        // Optional Z5 Experiment E4: route CPU-resident MoE *_exps tensors through libggml-cpu's
        // native CPU_REPACK buffer type (e.g. Q4_0_8x8 / Q4_K_8x8) strictly when opted in via
        // ZWAAN_CPU_REPACK=1 and host RAM headroom stays safe.
        ggml_backend_buffer_type_t repack_buft = nullptr;
        const char * env_repack = std::getenv("ZWAAN_CPU_REPACK");
        const bool repack_env_on = env_repack && std::strcmp(env_repack, "1") == 0;
        const bool want_repack = repack_env_on && !options.offload_routed_experts;
        if (!repack_env_on) {
            model->stats_.repack_skipped_reason = RepackSkipReason::NotRequested;
        } else if (options.offload_routed_experts) {
            model->stats_.repack_skipped_reason = RepackSkipReason::ExpertsOffloadedGpu;
        }
        if (want_repack) {
            ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            ggml_backend_reg_t cpu_reg = cpu_dev ? ggml_backend_dev_backend_reg(cpu_dev) : nullptr;
            auto get_extra = cpu_reg
                ? reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
                    ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts"))
                : nullptr;
            if (get_extra) {
                for (ggml_backend_buffer_type_t * it = get_extra(cpu_dev); it && *it; ++it) {
                    const char * bname = ggml_backend_buft_name(*it);
                    if (bname && std::strcmp(bname, "CPU_REPACK") == 0) {
                        repack_buft = *it;
                        break;
                    }
                }
            }
            if (!repack_buft) {
                model->stats_.repack_skipped_reason = RepackSkipReason::BuftUnavailable;
            }
        }
        auto is_repack_candidate = [&](const PendingTensor * pt) -> bool {
            if (!repack_buft || pt->tensor->ne[2] <= 1 || (pt->tensor->ne[1] % 8) != 0) { return false; }
            if (pt->desc->name.find("_exps.weight") == std::string::npos) { return false; }
            const ggml_type tt = pt->tensor->type;
            if (tt == GGML_TYPE_Q4_0) { return (pt->tensor->ne[0] % 32) == 0; }
            if (tt == GGML_TYPE_Q4_K) { return (pt->tensor->ne[0] % 256) == 0; }
            return false;
        };
        std::vector<PendingTensor *> repack_list;
        std::vector<PendingTensor *> std_cpu_list;
        uint64_t total_repack_bytes = 0;
        uint64_t max_source_bytes = 0;
        constexpr uint64_t kRepackReserveBytes = 4ULL << 30;
        bool repack_overflow = false;
        if (repack_buft) {
            for (PendingTensor * pt : cpu_list) {
                if (is_repack_candidate(pt)) {
                    const uint64_t rsz = static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(repack_buft, pt->tensor));
                    if (rsz > std::numeric_limits<uint64_t>::max() - total_repack_bytes) {
                        repack_overflow = true;
                        break;
                    }
                    repack_list.push_back(pt);
                    total_repack_bytes += rsz;
                    max_source_bytes = std::max<uint64_t>(max_source_bytes, pt->desc->nbytes);
                } else {
                    std_cpu_list.push_back(pt);
                }
            }
            const ZwaanHostMemorySnapshot hsnap = zwaan_probe_host_memory();
            const uint64_t eff_avail = static_cast<uint64_t>(hsnap.effective_available_bytes());
            const bool min_free_overflow =
                repack_overflow ||
                max_source_bytes > std::numeric_limits<uint64_t>::max() - total_repack_bytes ||
                kRepackReserveBytes > std::numeric_limits<uint64_t>::max() - (total_repack_bytes + max_source_bytes);
            const uint64_t min_free = min_free_overflow
                ? std::numeric_limits<uint64_t>::max()
                : (total_repack_bytes + max_source_bytes + kRepackReserveBytes);
            // Fail closed when host/cgroup available memory is unknown (0) or under swap/PSI pressure.
            // Because entry into the repack loop below guarantees ZWAAN_PRESSURE_NORMAL and
            // eff_avail >= kRepackReserveBytes, global OS cache eviction (POSIX_FADV_DONTNEED) is
            // checked only dynamically per tensor inside the loop.
            if (repack_list.empty()) {
                model->stats_.repack_skipped_reason = RepackSkipReason::NoCandidates;
                std_cpu_list = cpu_list;
                total_repack_bytes = 0;
            } else if (min_free_overflow) {
                model->stats_.repack_skipped_reason = RepackSkipReason::SizeOverflow;
                repack_list.clear();
                std_cpu_list = cpu_list;
                total_repack_bytes = 0;
            } else if (hsnap.pressure_level() != ZWAAN_PRESSURE_NORMAL) {
                model->stats_.repack_skipped_reason = RepackSkipReason::MemoryPressure;
                repack_list.clear();
                std_cpu_list = cpu_list;
                total_repack_bytes = 0;
            } else if (eff_avail == 0) {
                model->stats_.repack_skipped_reason = RepackSkipReason::AvailUnknown;
                repack_list.clear();
                std_cpu_list = cpu_list;
                total_repack_bytes = 0;
            } else if (eff_avail < min_free) {
                model->stats_.repack_skipped_reason = RepackSkipReason::InsufficientAvail;
                repack_list.clear();
                std_cpu_list = cpu_list;
                total_repack_bytes = 0;
            }
        } else {
            std_cpu_list = cpu_list;
        }
        if (!repack_list.empty()) {
            const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(repack_buft), 32);
            std::vector<std::pair<PendingTensor *, size_t>> placements;
            placements.reserve(repack_list.size());
            size_t total_rp = 0;
            bool layout_ok = true;
            for (PendingTensor * pt : repack_list) {
                const size_t sz = ggml_backend_buft_get_alloc_size(repack_buft, pt->tensor);
                const size_t r = total_rp % align;
                const size_t pad = (r == 0) ? 0 : (align - r);
                if (total_rp > std::numeric_limits<size_t>::max() - pad ||
                    sz > std::numeric_limits<size_t>::max() - (total_rp + pad)) {
                    layout_ok = false;
                    break;
                }
                const size_t off = total_rp + pad;
                const size_t end = off + sz;
                const size_t r2 = end % align;
                const size_t pad2 = (r2 == 0) ? 0 : (align - r2);
                if (end > std::numeric_limits<size_t>::max() - pad2) {
                    layout_ok = false;
                    break;
                }
                placements.emplace_back(pt, off);
                total_rp = end + pad2;
            }
            std::string alloc_err;
            BufferHandle h{};
            if (layout_ok && total_rp > 0) {
                h = model->weight_store_.allocate_weight_buffer(
                    BufferClass::ModelWeightHost, repack_buft, total_rp, &alloc_err);
            }
            if (h.valid()) {
                uint8_t * rp_base = static_cast<uint8_t *>(h.base);
                std::vector<uint8_t> tmp_read;
                std::vector<PendingTensor *> touched;
                touched.reserve(placements.size());
                bool ok_rp = true;
                uint64_t madv_repack_bytes = 0;
                uint64_t fadv_evicted_bytes = 0;
                uint32_t fadv_evicted_tensors = 0;
                uint32_t fadv_skipped_tensors = 0;
                const size_t ps_rp = platform::page_size();
                auto overlaps_non_repacked = [&](const TensorDesc & td) -> bool {
                    if (ps_rp == 0 || (ps_rp & (ps_rp - 1)) != 0 || td.nbytes == 0) { return true; }
                    if (td.file_offset > UINT64_MAX - td.nbytes || td.file_offset > UINT64_MAX - (ps_rp - 1)) { return true; }
                    const uint64_t ibeg = (td.file_offset + ps_rp - 1) & ~(static_cast<uint64_t>(ps_rp) - 1);
                    const uint64_t iend = (td.file_offset + td.nbytes) & ~(static_cast<uint64_t>(ps_rp) - 1);
                    if (iend <= ibeg) { return true; }
                    for (const PendingTensor * other : std_cpu_list) {
                        const TensorDesc & otd = *other->desc;
                        if (otd.shard_index == td.shard_index && otd.nbytes > 0 &&
                            otd.file_offset <= UINT64_MAX - otd.nbytes &&
                            !(iend <= otd.file_offset || otd.file_offset + otd.nbytes <= ibeg)) {
                            return true;
                        }
                    }
                    return false;
                };
                for (const auto & [pt, off] : placements) {
                    if (ggml_backend_tensor_alloc(h.buffer, pt->tensor, rp_base + off) != GGML_STATUS_SUCCESS) {
                        ok_rp = false;
                        break;
                    }
                    touched.push_back(pt);
                    const uint8_t * src = model->gguf_->tensor_data(*pt->desc);
                    if (src) {
                        ggml_backend_tensor_set(pt->tensor, src, 0, pt->desc->nbytes);
                        if (options.reclaim_repacked_sources && model->gguf_->is_mapped() &&
                            !overlaps_non_repacked(*pt->desc)) {
                            // Always drop process PTEs via MADV_DONTNEED (in reclaim_mapped_file_range_detailed);
                            // re-check live pressure per tensor before firing POSIX_FADV_DONTNEED.
                            const ZwaanHostMemorySnapshot live_h = zwaan_probe_host_memory();
                            const bool evict_now = should_evict_repack_os_cache(live_h, kRepackReserveBytes);
                            const ReclaimRangeStats rs = reclaim_mapped_file_range_detailed(
                                src, pt->desc->nbytes,
                                model->gguf_->shard_fd(pt->desc->shard_index),
                                pt->desc->file_offset, evict_now);
                            madv_repack_bytes += rs.madv_requested_bytes;
                            fadv_evicted_bytes += rs.fadv_evicted_bytes;
                            if (rs.fadv_evicted) { fadv_evicted_tensors++; }
                            else { fadv_skipped_tensors++; }
                        }
                    } else {
                        tmp_read.resize(pt->desc->nbytes);
                        if (!model->gguf_->read_tensor_bytes(*pt->desc, tmp_read.data(), tmp_read.size())) {
                            ok_rp = false;
                            break;
                        }
                        ggml_backend_tensor_set(pt->tensor, tmp_read.data(), 0, pt->desc->nbytes);
                    }
                }
                model->stats_.repack_madv_requested_bytes = madv_repack_bytes;
                model->stats_.repack_fadv_evicted_bytes = fadv_evicted_bytes;
                model->stats_.repack_fadv_evicted_tensors = fadv_evicted_tensors;
                model->stats_.repack_fadv_skipped_tensors = fadv_skipped_tensors;
                if (ok_rp) {
                    for (const auto & [pt, _] : placements) {
                        anon_host_names.insert(pt->desc->name);
                        const uint64_t rsz = static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(repack_buft, pt->tensor));
                        model->stats_.cpu_copied_tensors++;
                        model->stats_.cpu_copied_bytes += rsz;
                        model->stats_.repack_anon_bytes += rsz;
                    }
                    model->stats_.repack_skipped_reason = RepackSkipReason::None;
                    model->stats_.repack_source_reclaimed_bytes = madv_repack_bytes;
                    model->stats_.host_reclaimed_bytes += madv_repack_bytes;
                } else {
                    // Roll back only the CPU_REPACK buffer and fall back cleanly to zero-copy mmap.
                    // Clean source pages reclaimed above remain reloadable on demand from the GGUF file.
                    for (PendingTensor * pt : touched) {
                        pt->tensor->buffer = nullptr;
                        pt->tensor->data   = nullptr;
                    }
                    model->weight_store_.release(h);
                    model->stats_.repack_skipped_reason = RepackSkipReason::MidLoopRollback;
                    model->stats_.host_reclaimed_bytes += madv_repack_bytes;
                    std_cpu_list.insert(std_cpu_list.end(), repack_list.begin(), repack_list.end());
                }
            } else {
                // Non-fatal fallback to standard mmap when CPU_REPACK layout/allocation fails.
                model->stats_.repack_skipped_reason = (layout_ok && total_rp > 0)
                    ? RepackSkipReason::AllocFailed
                    : RepackSkipReason::LayoutFailed;
                std_cpu_list = cpu_list;
            }
        }
        cpu_list = std::move(std_cpu_list);
        if (!cpu_list.empty() && model->gguf_->is_mapped()) {
            // Create one zero-copy ggml_backend_cpu_buffer_from_ptr wrapper per shard that holds CPU tensors.
            const size_t n_shards = model->gguf_->shards().size();
            std::vector<ggml_backend_buffer_t> shard_bufs(n_shards, nullptr);
            for (PendingTensor * pt : cpu_list) {
                const uint32_t sidx = pt->desc->shard_index;
                if (sidx >= n_shards) {
                    model->weight_store_.release_all();
                    return {false, "invalid shard index for tensor '" + pt->desc->name + "'"};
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
                const uint8_t * ptr = model->gguf_->tensor_data(*pt->desc);
                if (!ptr) {
                    model->weight_store_.release_all();
                    return {false, "null mmap tensor_data for '" + pt->desc->name + "'"};
                }
                const enum ggml_status st = ggml_backend_tensor_alloc(
                    shard_bufs[sidx], pt->tensor, const_cast<uint8_t *>(ptr));
                if (st != GGML_STATUS_SUCCESS) {
                    model->weight_store_.release_all();
                    return {false, "ggml_backend_tensor_alloc failed (mmap) for '" + pt->desc->name + "'"};
                }
                model->stats_.cpu_zero_copy_tensors++;
                model->stats_.cpu_zero_copy_bytes += pt->desc->nbytes;
            }
        } else if (!cpu_list.empty()) {
            // Non-mmap mode: allocate packed CPU host weight buffer and pread directly.
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
            const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(cpu_buft), 32);
            std::vector<std::pair<PendingTensor *, size_t>> placements;
            size_t total_cpu = 0;
            for (PendingTensor * pt : cpu_list) {
                const size_t sz = ggml_backend_buft_get_alloc_size(cpu_buft, pt->tensor);
                size_t off = 0;
                size_t next_total = 0;
                if (!checked_align_up(total_cpu, align, off) ||
                    sz > std::numeric_limits<size_t>::max() - off ||
                    !checked_align_up(off + sz, align, next_total)) {
                    model->weight_store_.release_all();
                    return {false, "CPU weight buffer size overflow for '" + pt->desc->name + "'"};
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
                const enum ggml_status st = ggml_backend_tensor_alloc(h.buffer, pt->tensor, host_base + off);
                if (st != GGML_STATUS_SUCCESS) {
                    model->weight_store_.release_all();
                    return {false, "ggml_backend_tensor_alloc failed (CPU) for '" + pt->desc->name + "'"};
                }
                LoaderError rerr = model->gguf_->read_tensor_bytes(*pt->desc, host_base + off, pt->desc->nbytes);
                if (!rerr) {
                    model->weight_store_.release_all();
                    return {false, "read_tensor_bytes failed for '" + pt->desc->name + "': " + rerr.message};
                }
                anon_host_names.insert(pt->desc->name);
                model->stats_.cpu_copied_tensors++;
                model->stats_.cpu_copied_bytes += pt->desc->nbytes;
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
