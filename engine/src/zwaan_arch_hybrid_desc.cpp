// Zwaan Native Hybrid Architecture Metadata & Tensor Layout Validator (Z4.2 / #27).
// Zero llama.cpp dependencies (links against zwaan_native_core + libggml-base only).
//
// Validates Qwen3.5 dense/MoE, Qwen3-Next, and Qwen4-Exp (HyperConn + Gated DeltaNet +
// QSA sparse indexer + n-gram PLE dilated conv) strictly from actual GGUF KV metadata
// and tensor shapes matching pinned llama.cpp (1579b02).

#include "zwaan_arch_desc.h"
#include "zwaan_arch_inkling.h"
#include "zwaan_arch_kimi.h"
#include "zwaan_arch_lfm3.h"
#include "zwaan_arch_lightning.h"
#include "zwaan_ssm_ops.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>

namespace zwaan::native::detail {

namespace {

ArchValidationResult fail(const std::string & msg) {
    return ArchValidationResult{false, msg};
}

bool valid_weight_dtype(int32_t type_id) {
    if (type_id < 0 || type_id >= static_cast<int32_t>(GGML_TYPE_COUNT)) { return false; }
    const auto t = static_cast<ggml_type>(type_id);
    if (t == GGML_TYPE_MXFP4) { return false; }
    return ggml_type_size(t) > 0 && ggml_blck_size(t) > 0;
}

bool valid_norm_dtype(int32_t type_id) {
    if (!valid_weight_dtype(type_id)) { return false; }
    const auto t = static_cast<ggml_type>(type_id);
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
}

ArchValidationResult chk1d(
        const NativeGgufModel & model, const std::string & name, int64_t ne0,
        bool required, bool dense_float, bool & present, std::map<std::string, uint32_t> & dtypes) {
    present = false;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) { return required ? fail("missing required tensor '" + name + "'") : ArchValidationResult{true, {}}; }
    if (td->n_dims != 1 || td->ne[0] != ne0) {
        return fail("tensor '" + name + "' shape mismatch: expected [" + std::to_string(ne0) + "] (1D), got n_dims=" +
                    std::to_string(td->n_dims) + " [" + std::to_string(td->ne[0]) + "]");
    }
    if (dense_float ? !valid_norm_dtype(td->quant.type_id) : !valid_weight_dtype(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    present = true;
    dtypes[td->quant.type_name]++;
    return {true, {}};
}

ArchValidationResult chk2d(
        const NativeGgufModel & model, const std::string & name, int64_t ne0, int64_t ne1,
        bool required, bool & present, int32_t & out_dtype, std::map<std::string, uint32_t> & dtypes) {
    present = false;
    out_dtype = -1;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) { return required ? fail("missing required tensor '" + name + "'") : ArchValidationResult{true, {}}; }
    if (td->n_dims != 2 || td->ne[0] != ne0 || td->ne[1] != ne1) {
        return fail("tensor '" + name + "' shape mismatch: expected [" + std::to_string(ne0) + ", " +
                    std::to_string(ne1) + "] (2D), got n_dims=" + std::to_string(td->n_dims) +
                    " [" + std::to_string(td->ne[0]) + ", " + std::to_string(td->ne[1]) + "]");
    }
    if (!valid_weight_dtype(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (ne0 % blck) != 0) {
        return fail("tensor '" + name + "' ne[0]=" + std::to_string(ne0) + " not divisible by block size " + std::to_string(blck));
    }
    present = true;
    out_dtype = td->quant.type_id;
    dtypes[td->quant.type_name]++;
    return {true, {}};
}

ArchValidationResult chk3d(
        const NativeGgufModel & model, const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2,
        bool required, bool & present, std::map<std::string, uint32_t> & dtypes) {
    present = false;
    const TensorDesc * td = model.find_tensor(name);
    if (!td) { return required ? fail("missing required tensor '" + name + "'") : ArchValidationResult{true, {}}; }
    if (td->n_dims != 3 || td->ne[0] != ne0 || td->ne[1] != ne1 || td->ne[2] != ne2) {
        return fail("tensor '" + name + "' shape mismatch: expected [" + std::to_string(ne0) + ", " +
                    std::to_string(ne1) + ", " + std::to_string(ne2) + "] (3D)");
    }
    if (!valid_weight_dtype(td->quant.type_id)) {
        return fail("tensor '" + name + "' has unsupported dtype '" + td->quant.type_name + "'");
    }
    const int64_t blck = ggml_blck_size(static_cast<ggml_type>(td->quant.type_id));
    if (blck <= 0 || (ne0 % blck) != 0) {
        return fail("tensor '" + name + "' ne[0]=" + std::to_string(ne0) + " not divisible by block size " + std::to_string(blck));
    }
    present = true;
    dtypes[td->quant.type_name]++;
    return {true, {}};
}

uint64_t fnv1a_u64(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFu;
        h *= 1099511628211ULL;
    }
    return h;
}

} // namespace

ArchValidationResult validate_hybrid_arch_and_tensors(
        const NativeGgufModel & model,
        ModelArchDesc &         d) {
    const auto & meta = model.metadata();
    const bool is_qwen4 = (d.kind == ArchKind::Qwen4Exp);
    const bool is_qwen3next = (d.kind == ArchKind::Qwen3Next);

    // 1. Validate Gated DeltaNet / SSM hyperparameters strictly from metadata.
    if (meta.ssm_conv_kernel < 2 || meta.ssm_inner_size <= 0 || meta.ssm_state_size <= 0 ||
        meta.ssm_time_step_rank <= 0 || meta.ssm_group_count <= 0) {
        return fail(meta.architecture + " requires valid ssm.{conv_kernel>=2,inner_size,state_size,time_step_rank,group_count}");
    }
    const int64_t head_k_dim  = meta.ssm_state_size;
    const int64_t head_v_dim  = meta.ssm_state_size;
    const int64_t n_k_heads   = meta.ssm_group_count;
    const int64_t n_v_heads   = meta.ssm_time_step_rank;
    if (n_v_heads % n_k_heads != 0) {
        return fail(meta.architecture + " requires ssm.time_step_rank divisible by ssm.group_count");
    }
    if (head_v_dim * n_v_heads != meta.ssm_inner_size) {
        return fail(meta.architecture + " requires ssm.state_size * ssm.time_step_rank == ssm.inner_size");
    }
    const int64_t key_dim   = head_k_dim * n_k_heads;
    const int64_t value_dim = head_v_dim * n_v_heads;
    const int64_t conv_dim  = key_dim * 2 + value_dim;
    const int64_t qkvz_dim  = key_dim * 2 + value_dim * 2;
    const int64_t ba_dim    = n_v_heads * 2;

    d.hybrid.enabled            = true;
    d.hybrid.gated_q_proj       = true;
    d.hybrid.interleaved_ba     = is_qwen3next;
    d.hybrid.ssm_conv_kernel    = meta.ssm_conv_kernel;
    d.hybrid.ssm_inner_size     = meta.ssm_inner_size;
    d.hybrid.ssm_state_size     = meta.ssm_state_size;
    d.hybrid.ssm_time_step_rank = meta.ssm_time_step_rank;
    d.hybrid.ssm_group_count    = meta.ssm_group_count;
    d.hybrid.full_attn_interval = meta.full_attention_interval > 0 ? meta.full_attention_interval : 4;
    if (!meta.rope_dimension_sections.empty()) {
        for (size_t i = 0; i < 4 && i < meta.rope_dimension_sections.size(); ++i) {
            d.hybrid.rope_sections[i] = meta.rope_dimension_sections[i];
        }
    }

    // Determine per-layer recurrent mask strictly from metadata (never hardcoded).
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    if (!meta.recurrent_layers.empty()) {
        if (static_cast<int64_t>(meta.recurrent_layers.size()) < d.n_layers) {
            return fail(meta.architecture + " attention.recurrent_layers shorter than n_layers");
        }
        for (int64_t il = 0; il < d.n_layers; ++il) {
            d.hybrid.is_recurrent_layer[static_cast<size_t>(il)] = meta.recurrent_layers[static_cast<size_t>(il)] != 0 ? 1u : 0u;
        }
    } else {
        for (int64_t il = 0; il < d.n_layers; ++il) {
            d.hybrid.is_recurrent_layer[static_cast<size_t>(il)] = (((il + 1) % d.hybrid.full_attn_interval) != 0) ? 1u : 0u;
        }
    }

    // Recurrent layers have NO attention KV cache (kv_source_layer = -2).
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);
    uint32_t n_recr_layers = 0;
    for (int64_t il = 0; il < d.n_layers; ++il) {
        if (d.hybrid.is_recurrent_layer[static_cast<size_t>(il)]) {
            d.kv_source_layer[static_cast<size_t>(il)] = -2;
            n_recr_layers++;
        }
    }
    if (n_recr_layers == 0) {
        return fail(meta.architecture + " declares zero recurrent layers");
    }

    // 2. Optional Qwen4 Hyper-Connections, QSA sparse indexer, and n-gram PLE.
    int64_t hc = 1;
    int64_t hc_dim = d.n_embd;
    int64_t hc_lr = 0;
    if (is_qwen4) {
        if (meta.hc_count <= 1 || meta.hc_low_rank <= 0) {
            return fail("qwen4exp requires hyper_connection.count > 1 and low_rank > 0 (got " +
                        std::to_string(meta.hc_count) + "/" + std::to_string(meta.hc_low_rank) + ")");
        }
        d.hc.enabled = true;
        d.hc.count = meta.hc_count;
        d.hc.low_rank = meta.hc_low_rank;
        hc = meta.hc_count;
        hc_dim = hc * d.n_embd;
        hc_lr = meta.hc_low_rank;

        if (meta.indexer_head_count <= 0 || meta.indexer_key_length <= 0 || meta.indexer_top_k <= 0) {
            return fail("qwen4exp requires positive attention.indexer.{head_count,key_length,top_k}");
        }
        d.indexer.enabled = true;
        d.indexer.n_head = meta.indexer_head_count;
        d.indexer.head_size = meta.indexer_key_length;
        d.indexer.top_k = meta.indexer_top_k;
        d.indexer.compress_ratios.assign(static_cast<size_t>(d.n_layers), 0);
        int64_t kpool = 0;
        for (int64_t il = 0; il < d.n_layers && il < static_cast<int64_t>(meta.compress_ratios.size()); ++il) {
            const int64_t r = meta.compress_ratios[static_cast<size_t>(il)];
            d.indexer.compress_ratios[static_cast<size_t>(il)] = r;
            if (r == 0) { continue; }
            if (kpool != 0 && r != kpool) {
                return fail("qwen4exp QSA layers must share one compress_ratio");
            }
            kpool = r;
        }
        if (kpool == 1 || (kpool > 0 && (d.indexer.top_k % kpool) != 0)) {
            return fail("qwen4exp QSA requires compress_ratio > 1 dividing indexer.top_k (got " +
                        std::to_string(kpool) + "/" + std::to_string(d.indexer.top_k) + ")");
        }
        d.indexer.kpool = kpool;

        // PLE n-gram hash embeddings (optional if absent; validated strictly if present).
        if (!meta.ple_layers.empty()) {
            if (meta.ple_layers.size() != 1) {
                return fail("qwen4exp supports exactly one PLE layer in Z4.2 (got " + std::to_string(meta.ple_layers.size()) + ")");
            }
            const int64_t ple_il = meta.ple_layers[0];
            if (ple_il < 0 || ple_il >= d.n_layers || !d.hybrid.is_recurrent_layer[static_cast<size_t>(ple_il)]) {
                return fail("qwen4exp PLE layer " + std::to_string(ple_il) + " out of range or not a recurrent layer");
            }
            if (meta.ple_ngram_size < 2 || meta.ple_heads_per_ngram <= 0 ||
                meta.ple_conv_kernel < 2 || meta.embd_length_per_layer <= 0) {
                return fail("qwen4exp invalid PLE metadata dimensions");
            }
            const int64_t n_heads = (meta.ple_ngram_size - 1) * meta.ple_heads_per_ngram;
            if (static_cast<int64_t>(meta.ple_layer_multipliers.size()) < meta.ple_ngram_size ||
                static_cast<int64_t>(meta.ple_head_offsets.size()) < n_heads ||
                static_cast<int64_t>(meta.ple_head_vocab_sizes.size()) < n_heads) {
                return fail("qwen4exp PLE hash arrays shorter than required");
            }
            int64_t min_rows = 0;
            for (int64_t h = 0; h < n_heads; ++h) {
                if (meta.ple_head_vocab_sizes[static_cast<size_t>(h)] == 0 ||
                    meta.ple_head_offsets[static_cast<size_t>(h)] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
                    meta.ple_head_vocab_sizes[static_cast<size_t>(h)] > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
                    return fail("qwen4exp PLE head range overflow");
                }
                const int64_t end_r = static_cast<int64_t>(meta.ple_head_offsets[static_cast<size_t>(h)]) +
                                      static_cast<int64_t>(meta.ple_head_vocab_sizes[static_cast<size_t>(h)]);
                min_rows = std::max(min_rows, end_r);
            }
            d.ple_ngram.enabled = true;
            d.ple_ngram.layer_idx = static_cast<int32_t>(ple_il);
            d.ple_ngram.ngram_size = meta.ple_ngram_size;
            d.ple_ngram.heads_per_ngram = meta.ple_heads_per_ngram;
            d.ple_ngram.n_heads = n_heads;
            d.ple_ngram.conv_kernel = meta.ple_conv_kernel;
            d.ple_ngram.head_dim = meta.embd_length_per_layer;
            d.ple_ngram.eos_token_id = meta.ple_eos_token_id;
            d.ple_ngram.image_token_id = meta.ple_image_token_id > 0 ? meta.ple_image_token_id : meta.ple_eos_token_id;
            d.ple_ngram.layer_multipliers = meta.ple_layer_multipliers;
            d.ple_ngram.head_offsets = meta.ple_head_offsets;
            d.ple_ngram.head_vocab_sizes = meta.ple_head_vocab_sizes;
            d.ple_ngram.is_ple_layer.assign(static_cast<size_t>(d.n_layers), 0u);
            d.ple_ngram.is_ple_layer[static_cast<size_t>(ple_il)] = 1u;

            // Validate lazy n-gram table tensor (rows >= min_rows).
            const TensorDesc * ple_td = model.find_tensor("per_layer_token_embd.weight");
            if (!ple_td) { return fail("missing required tensor 'per_layer_token_embd.weight'"); }
            if (ple_td->n_dims != 2 || ple_td->ne[0] != d.ple_ngram.head_dim || ple_td->ne[1] < min_rows) {
                return fail("tensor 'per_layer_token_embd.weight' shape mismatch: expected [" +
                            std::to_string(d.ple_ngram.head_dim) + ", >=" + std::to_string(min_rows) + "]");
            }
            if (!valid_weight_dtype(ple_td->quant.type_id)) {
                return fail("tensor 'per_layer_token_embd.weight' has unsupported dtype '" + ple_td->quant.type_name + "'");
            }
            d.tensor_dtype_counts[ple_td->quant.type_name]++;
            bool present_s = false;
            auto rs = chk1d(model, "per_layer_token_embd.scale", 1, false, true, present_s, d.tensor_dtype_counts);
            if (!rs) { return rs; }
        }
    }

    // 3. Populate RecurrentStateSchema with exact per-sequence byte costs & map digest.
    auto & rs = d.recurrent;
    rs.kind             = RecurrentStateKind::DeltaNet;
    rs.state_layout_ver = 1;
    rs.state_dtype      = GGML_TYPE_F32;
    rs.recurrent_layers = n_recr_layers;
    rs.conv_kernel      = static_cast<uint64_t>(meta.ssm_conv_kernel);
    rs.state_size       = static_cast<uint64_t>(meta.ssm_state_size);
    rs.inner_size       = static_cast<uint64_t>(meta.ssm_inner_size);
    rs.group_count      = static_cast<uint64_t>(meta.ssm_group_count);
    rs.time_step_rank   = static_cast<uint64_t>(meta.ssm_time_step_rank);
    rs.hc_count         = static_cast<uint64_t>(d.hc.enabled ? d.hc.count : 0);
    rs.qsa_kpool        = static_cast<uint64_t>(d.indexer.enabled ? d.indexer.kpool : 0);
    rs.qsa_top_k        = static_cast<uint64_t>(d.indexer.enabled ? d.indexer.top_k : 0);
    rs.conv_bytes_seq   = static_cast<uint64_t>(n_recr_layers) * static_cast<uint64_t>(meta.ssm_conv_kernel - 1) *
                          static_cast<uint64_t>(conv_dim) * sizeof(float);
    rs.ssm_bytes_seq    = static_cast<uint64_t>(n_recr_layers) * static_cast<uint64_t>(head_v_dim * head_v_dim * n_v_heads) * sizeof(float);
    if (d.ple_ngram.enabled) {
        rs.ple_layers = 1;
        rs.ple_conv_kernel = static_cast<uint64_t>(d.ple_ngram.conv_kernel);
        rs.ple_ngram_size = static_cast<uint64_t>(d.ple_ngram.ngram_size);
        rs.ple_hist_bytes_seq = static_cast<uint64_t>(d.ple_ngram.conv_kernel - 1) *
                                static_cast<uint64_t>(d.ple_ngram.ngram_size) *
                                static_cast<uint64_t>(hc_dim) * sizeof(float);
    }
    rs.state_bytes_seq = rs.conv_bytes_seq + rs.ssm_bytes_seq + rs.ple_hist_bytes_seq;
    uint64_t dig = 14695981039346656037ULL;
    for (int64_t il = 0; il < d.n_layers; ++il) {
        dig = fnv1a_u64(dig, static_cast<uint64_t>(d.hybrid.is_recurrent_layer[static_cast<size_t>(il)]));
        dig = fnv1a_u64(dig, static_cast<uint64_t>(d.is_ple_at(il) ? 1 : 0));
        dig = fnv1a_u64(dig, static_cast<uint64_t>(d.indexer.enabled && il < static_cast<int64_t>(d.indexer.compress_ratios.size())
                                                   ? d.indexer.compress_ratios[static_cast<size_t>(il)] : 0));
    }
    rs.layer_map_digest = dig;

    // 4. Validate global tensors.
    bool present = false;
    int32_t dtype_tmp = -1;
    auto r = chk2d(model, "token_embd.weight", d.n_embd, d.n_vocab, true, present, d.token_embd_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    if (is_qwen4) {
        // Real Qwen4-35B-A3B uses output_hc_{norm,down,up}; synthetic fixtures may also use it.
        const std::string p_hc_n = model.find_tensor("output_hc_norm.weight") ? "output_hc_norm.weight" : "hc_head_norm.weight";
        const std::string p_hc_d = model.find_tensor("output_hc_down.weight") ? "output_hc_down.weight" : "hc_head_down.weight";
        const std::string p_hc_u = model.find_tensor("output_hc_up.weight")   ? "output_hc_up.weight"   : "hc_head_up.weight";
        r = chk1d(model, p_hc_n, hc_dim, true, true, present, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = chk2d(model, p_hc_d, hc_dim, hc_lr, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = chk2d(model, p_hc_u, hc_lr, hc_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
        if (!r) { return r; }
    } else {
        r = chk1d(model, "output_norm.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
        if (!r) { return r; }
    }
    bool has_out = false;
    r = chk2d(model, "output.weight", d.n_embd, d.n_vocab, false, has_out, d.output_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    if (!has_out) { d.tie_word_embeddings = true; d.output_dtype = d.token_embd_dtype; }

    // 5. Validate every transformer layer.
    d.layer_biases.resize(static_cast<size_t>(d.n_layers));
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        auto & bf = d.layer_biases[static_cast<size_t>(il)];
        const bool is_recr = d.hybrid.is_recurrent_layer[static_cast<size_t>(il)] != 0;
        bf.is_recurrent = is_recr;
        bf.has_kv = !is_recr;

        if (is_qwen4) {
            r = chk1d(model, p + "hc_attn_norm.weight", hc_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "hc_attn_down_inject.weight", hc_dim, hc_lr + hc, false, bf.has_hc_down_inject, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_hc_down_inject) {
                r = chk2d(model, p + "hc_attn_down.weight", hc_dim, hc_lr, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "hc_attn_inject.weight", hc_dim, hc, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = chk2d(model, p + "hc_attn_up.weight", hc_lr, hc_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "hc_ffn_norm.weight", hc_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            bool ffn_di = false;
            r = chk2d(model, p + "hc_ffn_down_inject.weight", hc_dim, hc_lr + hc, false, ffn_di, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!ffn_di) {
                r = chk2d(model, p + "hc_ffn_down.weight", hc_dim, hc_lr, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "hc_ffn_inject.weight", hc_dim, hc, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = chk2d(model, p + "hc_ffn_up.weight", hc_lr, hc_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }

            if (d.is_ple_at(il)) {
                bf.has_ple_ngram = true;
                const int64_t ple_in = d.ple_ngram.head_dim * d.ple_ngram.n_heads;
                r = chk2d(model, p + "ple_key.weight", ple_in, hc_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ple_value.weight", ple_in, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "ple_norm_key.weight", hc_dim, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "ple_norm_query.weight", hc_dim, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "ple_norm_conv.weight", hc_dim, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ple_conv1d.weight", d.ple_ngram.conv_kernel, hc_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
        } else {
            r = chk1d(model, p + "attn_norm.weight", d.n_embd, true, true, bf.has_attn_norm, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "post_attention_norm.weight", d.n_embd, true, true, bf.has_attn_post_norm, d.tensor_dtype_counts);
            if (!r) { return r; }
        }

        if (!is_recr) {
            const int64_t qg_dim = d.n_head * d.head_dim_k * 2;
            const int64_t kv_dim = d.n_head_kv * d.head_dim_k;
            r = chk2d(model, p + "attn_q.weight", d.n_embd, qg_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "attn_k.weight", d.n_embd, kv_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "attn_v.weight", d.n_embd, kv_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "attn_output.weight", d.n_head * d.head_dim_k, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "attn_q_norm.weight", d.head_dim_k, true, true, bf.has_q_norm, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "attn_k_norm.weight", d.head_dim_k, true, true, bf.has_k_norm, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (is_qwen4 && d.indexer.enabled && d.indexer.compress_ratios[static_cast<size_t>(il)] > 0) {
                bf.has_qsa_indexer = true;
                r = chk2d(model, p + "indexer.q_proj.weight", d.n_embd, d.indexer.n_head * d.indexer.head_size, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "indexer.k_proj.weight", d.n_embd, d.indexer.head_size, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "indexer.q_norm.weight", d.indexer.head_size, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "indexer.k_norm.weight", d.indexer.head_size, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
        } else {
            // QKV+Z projections: merged attn_qkv_gate OR legacy ssm_in OR separate attn_qkv + attn_gate.
            r = chk2d(model, p + "attn_qkv_gate.weight", d.n_embd, qkvz_dim, false, bf.has_fused_qkv_gate, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_fused_qkv_gate) {
                r = chk2d(model, p + "ssm_in.weight", d.n_embd, qkvz_dim, false, bf.has_ssm_in, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                if (!bf.has_ssm_in) {
                    r = chk2d(model, p + "attn_qkv.weight", d.n_embd, conv_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
                    if (!r) { return r; }
                    r = chk2d(model, p + "attn_gate.weight", d.n_embd, value_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
                    if (!r) { return r; }
                }
            }
            r = chk2d(model, p + "ssm_conv1d.weight", meta.ssm_conv_kernel, conv_dim, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "ssm_dt.bias", n_v_heads, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "ssm_a", n_v_heads, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "ssm_beta_alpha.weight", d.n_embd, ba_dim, false, bf.has_ssm_beta_alpha, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_ssm_beta_alpha) {
                r = chk2d(model, p + "ssm_ba.weight", d.n_embd, ba_dim, false, bf.has_ssm_beta_alpha, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (!bf.has_ssm_beta_alpha) {
                r = chk2d(model, p + "ssm_beta.weight", d.n_embd, n_v_heads, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_alpha.weight", d.n_embd, n_v_heads, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = chk1d(model, p + "ssm_norm.weight", head_v_dim, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "ssm_out.weight", value_dim, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
        }

        // FFN (MoE or dense).
        if (d.moe.enabled) {
            bf.has_moe = true;
            r = chk2d(model, p + "ffn_gate_inp.weight", d.n_embd, d.moe.n_expert, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk3d(model, p + "ffn_gate_up_exps.weight", d.n_embd, d.moe.n_ff_exp * 2, d.moe.n_expert, false, bf.has_fused_gate_up_exps, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!bf.has_fused_gate_up_exps) {
                r = chk3d(model, p + "ffn_gate_exps.weight", d.n_embd, d.moe.n_ff_exp, d.moe.n_expert, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk3d(model, p + "ffn_up_exps.weight", d.n_embd, d.moe.n_ff_exp, d.moe.n_expert, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = chk3d(model, p + "ffn_down_exps.weight", d.moe.n_ff_exp, d.n_embd, d.moe.n_expert, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (d.moe.has_shared_expert && d.moe.n_ff_shexp > 0) {
                r = chk2d(model, p + "ffn_gate_shexp.weight", d.n_embd, d.moe.n_ff_shexp, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ffn_up_shexp.weight", d.n_embd, d.moe.n_ff_shexp, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ffn_down_shexp.weight", d.moe.n_ff_shexp, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
                if (!r) { return r; }
                bf.has_shared_expert = true;
                if (d.moe.has_shared_expert_gate) {
                    r = chk1d(model, p + "ffn_gate_inp_shexp.weight", d.n_embd, true, true, bf.has_shared_expert_gate, d.tensor_dtype_counts);
                    if (!r) { return r; }
                }
            }
        } else {
            r = chk2d(model, p + "ffn_gate.weight", d.n_embd, d.n_ff, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "ffn_up.weight", d.n_embd, d.n_ff, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "ffn_down.weight", d.n_ff, d.n_embd, true, present, dtype_tmp, d.tensor_dtype_counts);
            if (!r) { return r; }
        }
    }
    return {true, {}};
}

} // namespace zwaan::native::detail

namespace zwaan::native {

const char * hybrid_arch_kind_name(ArchKind kind) {
    switch (kind) {
        case ArchKind::Mamba:         return "mamba";
        case ArchKind::Mamba2:        return "mamba2";
        case ArchKind::Jamba:         return "jamba";
        case ArchKind::FalconH1:      return "falcon-h1";
        case ArchKind::NemotronH:     return "nemotron_h";
        case ArchKind::NemotronHMoe:  return "nemotron_h_moe";
        case ArchKind::GraniteHybrid: return "granitehybrid";
        case ArchKind::Lfm2:          return "lfm2";
        case ArchKind::Lfm2Moe:       return "lfm2moe";
        case ArchKind::KimiLinear:    return "kimi-linear";
        case ArchKind::Rwkv6:         return "rwkv6";
        case ArchKind::Rwkv6Qwen2:    return "rwkv6qwen2";
        case ArchKind::Rwkv7:         return "rwkv7";
        case ArchKind::Arwkv7:        return "arwkv7";
        case ArchKind::Plamo2:        return "plamo2";
        case ArchKind::Inkling2:      return "inkling2";
        case ArchKind::Inkling2Loop:  return "inkling2_loop";
        case ArchKind::Lfm3:          return "lfm3";
        case ArchKind::KimiK3:        return "kimi-k3";
        case ArchKind::KimiK31:       return "kimi-k31";
        case ArchKind::MiniMax01:     return "minimax-01";
        case ArchKind::MiniMaxM1:     return "minimax-m1";
        case ArchKind::BitNet:        return "bitnet";
        case ArchKind::Bert:          return "bert";
        case ArchKind::NomicBert:     return "nomic-bert";
        case ArchKind::JinaBertV2:    return "jina-bert-v2";
        case ArchKind::ModernBert:    return "modern-bert";
        case ArchKind::GritLm:        return "gritlm";
        default:                      return nullptr;
    }
}

ArchValidationResult validate_ssm_rwkv_bitnet_encoder_arch(
        const NativeGgufModel & model,
        ModelArchDesc &         d) {
    using detail::chk1d;
    using detail::chk2d;
    using detail::chk3d;
    using detail::fail;
    using detail::fnv1a_u64;

    d = ModelArchDesc{};
    const auto & m = model.metadata();
    const std::string & a = m.architecture;
    d.arch_name = a;

    if (a == "mamba")              { d.kind = ArchKind::Mamba; }
    else if (a == "mamba2")        { d.kind = ArchKind::Mamba2; }
    else if (a == "jamba")         { d.kind = ArchKind::Jamba; }
    else if (a == "falcon-h1")     { d.kind = ArchKind::FalconH1; }
    else if (a == "nemotron_h")    { d.kind = ArchKind::NemotronH; }
    else if (a == "nemotron_h_moe"){ d.kind = ArchKind::NemotronHMoe; }
    else if (a == "granitehybrid") { d.kind = ArchKind::GraniteHybrid; }
    else if (a == "lfm2")          { d.kind = ArchKind::Lfm2; }
    else if (a == "lfm2moe")       { d.kind = ArchKind::Lfm2Moe; }
    else if (a == "kimi-linear" || a == "kimi-k3" || a == "kimi-k31") {
        return kimi::validate_kimi_arch(model, d);
    }
    else if (a == "inkling2" || a == "inkling2_loop") {
        return inkling::validate_inkling_arch(model, d);
    }
    else if (a == "lfm3") {
        return lfm3::validate_lfm3_arch(model, d);
    }
    else if (a == "minimax-01" || a == "minimax-m1") {
        return lightning::validate_lightning_arch(model, d);
    }
    else if (a == "rwkv6")         { d.kind = ArchKind::Rwkv6; }
    else if (a == "rwkv6qwen2")    { d.kind = ArchKind::Rwkv6Qwen2; }
    else if (a == "rwkv7")         { d.kind = ArchKind::Rwkv7; }
    else if (a == "arwkv7")        { d.kind = ArchKind::Arwkv7; }
    else if (a == "plamo2")        { d.kind = ArchKind::Plamo2; }
    else if (a == "bitnet" || a == "bitnet-b1.58") { d.kind = ArchKind::BitNet; }
    else if (a == "bert")          { d.kind = ArchKind::Bert; }
    else if (a == "nomic-bert")    { d.kind = ArchKind::NomicBert; }
    else if (a == "jina-bert-v2")  { d.kind = ArchKind::JinaBertV2; }
    else if (a == "modern-bert")   { d.kind = ArchKind::ModernBert; }
    else if (a == "gritlm")        { d.kind = ArchKind::GritLm; }
    else {
        return fail("unrecognized Z10F hybrid/SSM/RWKV/encoder/bitnet architecture '" + a + "'");
    }

    bool present = false;
    int32_t dt = -1;
    ArchValidationResult r{true, {}};

    // 1. RWKV-6 / RWKV-6-Qwen2 / RWKV-7 / ARWKV-7
    if (d.kind == ArchKind::Rwkv6 || d.kind == ArchKind::Rwkv6Qwen2 ||
        d.kind == ArchKind::Rwkv7 || d.kind == ArchKind::Arwkv7) {
        const bool is_v7         = (d.kind == ArchKind::Rwkv7 || d.kind == ArchKind::Arwkv7);
        const bool is_hybrid_mlp = (d.kind == ArchKind::Rwkv6Qwen2 || d.kind == ArchKind::Arwkv7);
        rwkv::RwkvConfig rc;
        r = rwkv::extract_rwkv_config(model, d.kind, rc);
        if (!r) { return r; }
        d.n_layers = rc.n_layers;
        d.n_embd   = rc.n_embd;
        d.n_vocab  = rc.n_vocab;
        d.n_ff     = rc.n_ff;
        d.n_ctx_train = m.context_length > 0 ? m.context_length : 0;
        d.norm_eps = rc.norm_eps;
        d.norm_kind = is_hybrid_mlp ? NormKind::RmsNorm : NormKind::LayerNorm;
        d.rope_mode = RopeMode::None;
        d.hybrid.enabled = true;
        d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(d.n_layers), 1u);
        d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -2);
        auto & rs = d.recurrent;
        rs.kind = is_v7 ? RecurrentStateKind::Rwkv7 : RecurrentStateKind::Rwkv6;
        rs.recurrent_layers  = static_cast<uint32_t>(d.n_layers);
        rs.wkv_head_size     = static_cast<uint64_t>(rc.wkv_head_size);
        rs.shortconv_l_cache = static_cast<uint64_t>(rc.token_shift_count);
        rs.conv_bytes_seq    = static_cast<uint64_t>(d.n_layers) * static_cast<uint64_t>(rc.token_shift_count * d.n_embd) * sizeof(float);
        rs.ssm_bytes_seq     = static_cast<uint64_t>(d.n_layers) * static_cast<uint64_t>(d.n_embd * rc.wkv_head_size) * sizeof(float);
        rs.state_bytes_seq   = rs.conv_bytes_seq + rs.ssm_bytes_seq;
        r = chk2d(model, "token_embd.weight", d.n_embd, d.n_vocab, true, present, d.token_embd_dtype, d.tensor_dtype_counts);
        if (!r) { return r; }
        if (!is_hybrid_mlp) {
            r = chk1d(model, "token_embd_norm.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
        }
        r = chk1d(model, "output_norm.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
        if (!r) { return r; }
        bool has_out = false;
        r = chk2d(model, "output.weight", d.n_embd, d.n_vocab, !is_hybrid_mlp, has_out, d.output_dtype, d.tensor_dtype_counts);
        if (!r) { return r; }
        if (!has_out) { d.tie_word_embeddings = true; d.output_dtype = d.token_embd_dtype; }
        uint64_t dig = 14695981039346656037ULL;
        for (int64_t il = 0; il < d.n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            r = chk2d(model, p + "time_mix_key.weight", d.n_embd, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "time_mix_value.weight", d.n_embd, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "time_mix_receptance.weight", d.n_embd, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "time_mix_output.weight", d.n_embd, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (is_v7) {
                r = chk1d(model, p + "time_mix_k_k.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "time_mix_r_k.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            if (is_hybrid_mlp) {
                r = chk2d(model, p + "ffn_gate.weight", d.n_embd, d.n_ff, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ffn_up.weight", d.n_embd, d.n_ff, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ffn_down.weight", d.n_ff, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            dig = fnv1a_u64(dig, 1u);
        }
        rs.layer_map_digest = dig;
        return {true, {}};
    }

    // 2. Bidirectional Encoders (bert, nomic-bert, jina-bert-v2, modern-bert, gritlm)
    if (is_encoder_primitive_arch(d.kind)) {
        encoder::EncoderConfig ec;
        r = encoder::extract_encoder_config(model, d.kind, ec);
        if (!r) { return r; }
        d.n_layers = ec.n_layers; d.n_embd = ec.n_embd; d.n_ff = ec.n_ff;
        d.n_head = ec.n_head; d.n_head_kv = ec.n_head_kv; d.head_dim_k = ec.head_dim; d.head_dim_v = ec.head_dim;
        d.n_vocab = ec.n_vocab; d.n_ctx_train = ec.n_ctx_train; d.norm_eps = ec.norm_eps;
        d.norm_kind = ec.norm_kind;
        r = chk2d(model, "token_embd.weight", d.n_embd, d.n_vocab, true, present, d.token_embd_dtype, d.tensor_dtype_counts);
        if (!r) { return r; }
        if (ec.use_pos_embd) {
            r = chk2d(model, "position_embd.weight", d.n_embd, d.n_ctx_train, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
        }
        for (int64_t il = 0; il < d.n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            bool has_qkv = false;
            r = chk2d(model, p + "attn_qkv.weight", d.n_embd, d.n_embd + 2 * d.n_head_kv * ec.head_dim, false, has_qkv, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            if (!has_qkv) {
                r = chk2d(model, p + "attn_q.weight", d.n_embd, d.n_head * ec.head_dim, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "attn_k.weight", d.n_embd, d.n_head_kv * ec.head_dim, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "attn_v.weight", d.n_embd, d.n_head_kv * ec.head_dim, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
            }
            r = chk2d(model, p + "attn_output.weight", d.n_head * ec.head_dim, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "ffn_down.weight", d.n_ff, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
        }
        return {true, {}};
    }

    // 3. BitNet (CPU TQ1_0/TQ2_0 + attn_sub_norm / ffn_sub_norm)
    if (d.kind == ArchKind::BitNet) {
        std::string lerr;
        if (!resolve_trunk_layers(m, d.n_layers, lerr)) { return fail(lerr); }
        if (m.embedding_length <= 0 || m.feed_forward_length <= 0 ||
            m.head_count <= 0 || m.vocab_size <= 0 || m.key_length <= 0) {
            return fail("bitnet requires positive embedding_length, feed_forward_length, head_count, key_length, vocab_size");
        }
        d.n_embd = m.embedding_length; d.n_ff = m.feed_forward_length;
        d.n_ctx_train = m.context_length > 0 ? m.context_length : 0;
        d.n_head = m.head_count; d.n_head_kv = m.head_count_kv > 0 ? m.head_count_kv : m.head_count;
        d.head_dim_k = m.key_length; d.head_dim_v = m.key_length; d.n_vocab = m.vocab_size;
        d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_k);
        d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_v);
        d.n_head_kv_per_layer.assign(static_cast<size_t>(d.n_layers), d.n_head_kv);
        d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
        d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);
        d.rope_mode = RopeMode::Neox; // llama.cpp-v240/src/llama-model.cpp:3892
        d.rope_dim = m.rope_dim_count > 0 ? m.rope_dim_count : m.key_length;
        d.rope_freq_base = m.rope_freq_base > 0.0f ? m.rope_freq_base : 10000.0f;
        d.rope_freq_scale = 1.0f;
        d.norm_eps = m.rms_norm_eps > 0.0f ? m.rms_norm_eps : 1e-5f;
        r = chk2d(model, "token_embd.weight", d.n_embd, d.n_vocab, true, present, d.token_embd_dtype, d.tensor_dtype_counts);
        if (!r) { return r; }
        r = chk1d(model, "output_norm.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
        if (!r) { return r; }
        bool has_out = false;
        r = chk2d(model, "output.weight", d.n_embd, d.n_vocab, false, has_out, d.output_dtype, d.tensor_dtype_counts);
        if (!r) { return r; }
        if (!has_out) { d.tie_word_embeddings = true; d.output_dtype = d.token_embd_dtype; }
        for (int64_t il = 0; il < d.n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            r = chk1d(model, p + "attn_sub_norm.weight", d.n_embd, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk1d(model, p + "ffn_sub_norm.weight", d.n_ff, true, true, present, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "attn_q.weight", d.n_embd, d.n_head * d.head_dim_k, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "attn_output.weight", d.n_head * d.head_dim_k, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
            r = chk2d(model, p + "ffn_down.weight", d.n_ff, d.n_embd, true, present, dt, d.tensor_dtype_counts);
            if (!r) { return r; }
        }
        return {true, {}};
    }

    // 4. SSM / Hybrid families (mamba, mamba2, jamba, falcon-h1, nemotron_h, nemotron_h_moe, granitehybrid, lfm2, lfm2moe, kimi-linear)
    ssm::SsmHybridConfig sc;
    r = ssm::extract_ssm_hybrid_config(model, d.kind, sc);
    if (!r) { return r; }
    d.n_layers = sc.n_layers; d.n_embd = sc.n_embd; d.n_vocab = sc.n_vocab; d.n_ff = sc.n_ff;
    d.n_ctx_train = m.context_length > 0 ? m.context_length : 0;
    d.n_head = sc.n_head; d.n_head_kv = sc.n_head_kv; d.head_dim_k = sc.head_dim_k; d.head_dim_v = sc.head_dim_v;
    for (int64_t h : sc.n_head_per_layer)    { if (h > d.n_head)    { d.n_head = h; } }
    for (int64_t h : sc.n_head_kv_per_layer) { if (h > d.n_head_kv) { d.n_head_kv = h; } }
    d.head_dim_k_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_k);
    d.head_dim_v_per_layer.assign(static_cast<size_t>(d.n_layers), d.head_dim_v);
    d.is_swa_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.rope_mode       = sc.rope_mode;
    d.rope_dim        = sc.use_rope ? sc.rope_dim : 0;
    d.rope_freq_base  = sc.rope_freq_base;
    d.rope_freq_scale = sc.rope_freq_scale;
    d.norm_eps = sc.norm_eps;
    d.moe = sc.moe;
    d.n_head_kv_per_layer = sc.n_head_kv_per_layer;
    d.hybrid.enabled = true;
    d.hybrid.ssm_conv_kernel = sc.ssm_conv_kernel;
    d.hybrid.ssm_inner_size = sc.ssm_inner_size;
    d.hybrid.ssm_state_size = sc.ssm_state_size;
    d.hybrid.ssm_time_step_rank = sc.ssm_time_step_rank;
    d.hybrid.ssm_group_count = sc.ssm_group_count;
    d.hybrid.is_recurrent_layer.assign(static_cast<size_t>(d.n_layers), 0u);
    d.kv_source_layer.assign(static_cast<size_t>(d.n_layers), -1);

    auto & rs = d.recurrent;
    const bool is_m1     = (d.kind == ArchKind::Mamba || d.kind == ArchKind::Jamba || d.kind == ArchKind::Plamo2);
    const bool is_plamo2 = (d.kind == ArchKind::Plamo2);
    const bool is_lfm  = (d.kind == ArchKind::Lfm2 || d.kind == ArchKind::Lfm2Moe);
    const bool is_kimi = (d.kind == ArchKind::KimiLinear);
    rs.kind = is_lfm ? RecurrentStateKind::ShortConv : (is_kimi ? RecurrentStateKind::DeltaNet : RecurrentStateKind::SsmMamba);
    rs.conv_kernel       = static_cast<uint64_t>(sc.ssm_conv_kernel);
    rs.inner_size        = static_cast<uint64_t>(sc.ssm_inner_size);
    rs.state_size        = static_cast<uint64_t>(is_kimi ? sc.kda_head_dim : sc.ssm_state_size);
    rs.time_step_rank    = static_cast<uint64_t>(sc.ssm_time_step_rank);
    rs.group_count       = static_cast<uint64_t>(sc.ssm_group_count);
    rs.shortconv_l_cache = static_cast<uint64_t>(sc.shortconv_l_cache);

    r = chk2d(model, "token_embd.weight", d.n_embd, d.n_vocab, true, present, d.token_embd_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    const std::string out_norm_name = is_lfm ? "token_embd_norm.weight" : "output_norm.weight";
    r = chk1d(model, out_norm_name, d.n_embd, true, true, present, d.tensor_dtype_counts);
    if (!r) { return r; }
    bool has_out = false;
    r = chk2d(model, "output.weight", d.n_embd, d.n_vocab, false, has_out, d.output_dtype, d.tensor_dtype_counts);
    if (!r) { return r; }
    if (!has_out) { d.tie_word_embeddings = true; d.output_dtype = d.token_embd_dtype; }

    uint64_t dig = 14695981039346656037ULL;
    for (int64_t il = 0; il < d.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const auto lk = sc.layer_kinds[static_cast<size_t>(il)];
        const bool is_recr = (lk == ssm::HybridLayerKind::Mamba1 || lk == ssm::HybridLayerKind::Mamba2 ||
                              lk == ssm::HybridLayerKind::ShortConv || lk == ssm::HybridLayerKind::Kda ||
                              lk == ssm::HybridLayerKind::ParallelAttnMamba2);
        d.hybrid.is_recurrent_layer[static_cast<size_t>(il)] = is_recr ? 1u : 0u;
        if (is_recr && lk != ssm::HybridLayerKind::ParallelAttnMamba2) {
            d.kv_source_layer[static_cast<size_t>(il)] = -2;
        } else if (lk == ssm::HybridLayerKind::FfnOnly) {
            d.kv_source_layer[static_cast<size_t>(il)] = -2;
        }
        if (is_recr) {
            rs.recurrent_layers += 1;
            if (is_lfm) {
                if (sc.shortconv_l_cache < 2) { return fail(a + " requires shortconv.l_cache >= 2"); }
                r = chk2d(model, p + "shortconv.conv.weight", sc.shortconv_l_cache, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "shortconv.in_proj.weight", d.n_embd, 3 * d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "shortconv.out_proj.weight", d.n_embd, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                rs.conv_bytes_seq += static_cast<uint64_t>((sc.shortconv_l_cache - 1) * d.n_embd) * sizeof(float);
            } else if (is_kimi) {
                if (sc.ssm_conv_kernel < 2 || sc.kda_head_dim <= 0) { return fail("kimi-linear requires ssm.conv_kernel>=2 and kda.head_dim>0"); }
                const int64_t d_in = sc.kda_head_dim * sc.n_head;
                r = chk2d(model, p + "ssm_f_a.weight", d.n_embd, sc.kda_head_dim, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_beta.weight", d.n_embd, sc.n_head, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                rs.conv_bytes_seq += static_cast<uint64_t>(3 * (sc.ssm_conv_kernel - 1) * d_in) * sizeof(float);
                rs.ssm_bytes_seq  += static_cast<uint64_t>(sc.kda_head_dim * sc.kda_head_dim * sc.n_head) * sizeof(float);
            } else if (is_plamo2) {
                if (sc.ssm_conv_kernel < 2 || sc.ssm_inner_size <= 0 || sc.ssm_state_size <= 0 || sc.ssm_time_step_rank <= 0) {
                    return fail("plamo2 requires valid ssm.{conv_kernel>=2,inner_size,state_size,time_step_rank}");
                }
                const int64_t dt_dim = std::max<int64_t>(64, d.n_embd / 16);
                r = chk2d(model, p + "ssm_in.weight", d.n_embd, 2 * sc.ssm_inner_size, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_conv1d.weight", sc.ssm_conv_kernel, sc.ssm_inner_size, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_x.weight", sc.ssm_inner_size, dt_dim + 2 * sc.ssm_state_size, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_dt.weight", dt_dim, sc.ssm_time_step_rank, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "ssm_a", sc.ssm_time_step_rank, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk1d(model, p + "ssm_d", sc.ssm_time_step_rank, true, true, present, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_out.weight", sc.ssm_inner_size, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                rs.conv_bytes_seq += static_cast<uint64_t>((sc.ssm_conv_kernel - 1) * sc.ssm_inner_size) * sizeof(float);
                rs.ssm_bytes_seq  += static_cast<uint64_t>(sc.ssm_state_size * sc.ssm_inner_size) * sizeof(float);
            } else if (is_m1) {
                if (sc.ssm_conv_kernel < 2 || sc.ssm_inner_size <= 0 || sc.ssm_state_size <= 0 || sc.ssm_time_step_rank <= 0) {
                    return fail(a + " requires valid ssm.{conv_kernel>=2,inner_size,state_size,time_step_rank}");
                }
                r = chk2d(model, p + "ssm_in.weight", d.n_embd, 2 * sc.ssm_inner_size, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_conv1d.weight", sc.ssm_conv_kernel, sc.ssm_inner_size, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_a", sc.ssm_state_size, sc.ssm_inner_size, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_out.weight", sc.ssm_inner_size, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                rs.conv_bytes_seq += static_cast<uint64_t>((sc.ssm_conv_kernel - 1) * sc.ssm_inner_size) * sizeof(float);
                rs.ssm_bytes_seq  += static_cast<uint64_t>(sc.ssm_state_size * sc.ssm_inner_size) * sizeof(float);
            } else {
                if (sc.ssm_conv_kernel < 2 || sc.ssm_inner_size <= 0 || sc.ssm_state_size <= 0 || sc.ssm_time_step_rank <= 0 || sc.ssm_group_count <= 0) {
                    return fail(a + " requires valid mamba2 ssm.{conv_kernel>=2,inner_size,state_size,time_step_rank,group_count}");
                }
                const int64_t cdim = sc.ssm_inner_size + 2 * sc.ssm_group_count * sc.ssm_state_size;
                const int64_t d_ip = sc.ssm_inner_size + cdim + sc.ssm_time_step_rank;
                r = chk2d(model, p + "ssm_in.weight", d.n_embd, d_ip, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_conv1d.weight", sc.ssm_conv_kernel, cdim, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_a", 1, sc.ssm_time_step_rank, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                r = chk2d(model, p + "ssm_out.weight", sc.ssm_inner_size, d.n_embd, true, present, dt, d.tensor_dtype_counts);
                if (!r) { return r; }
                rs.conv_bytes_seq += static_cast<uint64_t>((sc.ssm_conv_kernel - 1) * cdim) * sizeof(float);
                rs.ssm_bytes_seq  += static_cast<uint64_t>(sc.ssm_state_size * sc.ssm_inner_size) * sizeof(float);
            }
        }
        dig = fnv1a_u64(dig, static_cast<uint64_t>(lk));
    }
    rs.state_bytes_seq  = rs.conv_bytes_seq + rs.ssm_bytes_seq;
    rs.layer_map_digest = dig;
    return {true, {}};
}

} // namespace zwaan::native
