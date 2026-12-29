// Zwaan Native Layer-Major MoE Streaming Execution Path (Z4.3 / #28).
// Zero llama.cpp dependencies (pure libggml compute + NativeMoEStreamer event-synced ring).
//
// Executes transformer layers sequentially (il = 0 .. n_layers - 1), grouping all
// `n_tokens` tokens of the batch against each layer's staged experts so every layer's
// expert weights cross PCIe at most ONCE per chunk, while prefetching layer `next_moe`
// asynchronously over a dedicated transfer stream overlapped with layer `il` compute.

#include "zwaan_arch_ops.h"
#include "zwaan_hybrid_ops.h"
#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace zwaan::native {

namespace {

inline uint16_t f32_to_f16_lm(float v) {
    if (v == 0.0f) { return 0x0000u; }
    if (std::isinf(v) && v < 0.0f) { return 0xFC00u; }
    return ggml_fp32_to_fp16(v);
}

inline uint64_t elapsed_us_lm(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

} // namespace

ExecResult Qwen2Runner::eval_ubatch_layer_major(
        const int32_t *              tokens,
        const int32_t *              positions,
        const int32_t *              seq_ids,
        int32_t                      n_tokens,
        int32_t                      n_kv,
        const std::vector<int32_t> & out_ids,
        int32_t                      n_seqs,
        const int32_t *              rs_slots,
        const qsa::QsaKpoolPlan *    qsa_plan) {
    if (!moe_streamer_ || !moe_streamer_->enabled()) {
        return {ExecStatus::Unsupported, "layer-major execution requires enabled NativeMoEStreamer"};
    }
    if (!sched_) {
        return {ExecStatus::OutOfMemory, "compute scheduler not initialized"};
    }
    const auto & arch = model_->arch();
    const int32_t eff_n_seqs = is_hybrid_ ? std::max<int32_t>(1, n_seqs) : 1;
    const int32_t n_seq_tokens = is_hybrid_ ? (n_tokens / eff_n_seqs) : n_tokens;
    n_kv = std::max<int32_t>(1, n_kv);
    const int32_t n_outputs = static_cast<int32_t>(out_ids.size());
    const bool slice_last_layer = (n_outputs > 0 && n_outputs < n_tokens);
    const bool use_hc = is_hybrid_ && arch.hc.enabled;
    const int64_t h_dim = use_hc ? (arch.n_embd * arch.hc.count) : arch.n_embd;

    // 1. Pre-prepare host inputs once (reused across all per-layer graphs).
    std::vector<int32_t> pos_buf;
    if (arch.rope_mode == RopeMode::Imrope) {
        pos_buf.resize(static_cast<size_t>(n_tokens) * 4u, 0);
        for (int32_t i = 0; i < n_tokens; ++i) {
            pos_buf[static_cast<size_t>(i)] = positions[i];
            pos_buf[static_cast<size_t>(n_tokens) + i] = positions[i];
            pos_buf[static_cast<size_t>(2 * n_tokens) + i] = positions[i];
        }
    } else {
        pos_buf.assign(positions, positions + n_tokens);
    }

    const bool swa_ring = !cfg_.paged_kv && kv_.is_swa_ring_active();
    const int32_t n_kv_swa = swa_ring ? std::min<int32_t>(n_kv, kv_.swa_kv_capacity()) : n_kv;
    std::vector<int64_t> kv_idxs(static_cast<size_t>(n_tokens), 0);
    std::vector<int64_t> kv_idxs_swa;
    if (!cfg_.paged_kv) {
        for (int32_t i = 0; i < n_tokens; ++i) {
            kv_idxs[static_cast<size_t>(i)] = static_cast<int64_t>(positions[i]);
        }
        if (swa_ring) {
            kv_idxs_swa.resize(static_cast<size_t>(n_tokens), 0);
            for (int32_t i = 0; i < n_tokens; ++i) {
                kv_idxs_swa[static_cast<size_t>(i)] = static_cast<int64_t>(kv_.swa_kv_slot(positions[i]));
            }
        }
    } else {
        const uint32_t bs = pkv_.block_size();
        for (int32_t i = 0; i < n_tokens; ++i) {
            const int32_t s = seq_ids ? seq_ids[i] : 0;
            std::vector<uint32_t> slots;
            pkv_.seq_block_slots(s, slots);
            const size_t lb = static_cast<size_t>(positions[i]) / bs;
            if (lb < slots.size() && slots[lb] != std::numeric_limits<uint32_t>::max()) {
                kv_idxs[static_cast<size_t>(i)] = static_cast<int64_t>(slots[lb] * bs + (static_cast<uint32_t>(positions[i]) % bs));
            }
        }
    }

    std::vector<int32_t> rs_read(static_cast<size_t>(eff_n_seqs), 0);
    std::vector<int64_t> rs_write(static_cast<size_t>(eff_n_seqs), 0);
    if (is_hybrid_) {
        for (int32_t s = 0; s < eff_n_seqs; ++s) {
            const int32_t sid = rs_slots ? rs_slots[s] : (seq_ids ? seq_ids[static_cast<size_t>(s * n_seq_tokens)] : 0);
            rs_read[static_cast<size_t>(s)] = sid;
            rs_write[static_cast<size_t>(s)] = static_cast<int64_t>(sid);
        }
    }

    // Build causal (+ optional SWA) masks once.
    std::vector<uint16_t> mask_f16, mask_swa_f16;
    std::vector<float>    mask_f32, mask_swa_f32;
    auto build_mask = [&](std::vector<uint16_t> & mf16, std::vector<float> & mf32, int64_t swa_w, int32_t eff_n_kv, bool use_ring) {
        const size_t mask_elems = static_cast<size_t>(eff_n_kv) * static_cast<size_t>(n_tokens);
        if (use_flash_attn_) { mf16.assign(mask_elems, f32_to_f16_lm(-INFINITY)); }
        else                 { mf32.assign(mask_elems, -INFINITY); }
        for (int32_t i = 0; i < n_tokens; ++i) {
            const int32_t p_i = positions[i];
            const int32_t p_min = (swa_w > 0) ? std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_w) + 1) : 0;
            if (use_ring) {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cp = kv_.swa_cell_pos(c);
                    if (cp >= 0 && cp >= p_min && cp <= p_i) {
                        if (use_flash_attn_) { mf16[static_cast<size_t>(i) * eff_n_kv + c] = 0; }
                        else                 { mf32[static_cast<size_t>(i) * eff_n_kv + c] = 0.0f; }
                    }
                }
            } else if (!cfg_.paged_kv) {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    if (c >= p_min && c <= p_i) {
                        if (use_flash_attn_) { mf16[static_cast<size_t>(i) * eff_n_kv + c] = 0; }
                        else                 { mf32[static_cast<size_t>(i) * eff_n_kv + c] = 0.0f; }
                    }
                }
            } else {
                const int32_t s = seq_ids ? seq_ids[i] : 0;
                const uint32_t bs = pkv_.block_size();
                std::vector<uint32_t> slots;
                pkv_.seq_block_slots(s, slots);
                for (int32_t cp = p_min; cp <= p_i; ++cp) {
                    const size_t lb = static_cast<size_t>(cp) / bs;
                    if (lb >= slots.size() || slots[lb] == std::numeric_limits<uint32_t>::max()) { continue; }
                    const int32_t c = static_cast<int32_t>(slots[lb] * bs + (static_cast<uint32_t>(cp) % bs));
                    if (c >= 0 && c < eff_n_kv) {
                        if (use_flash_attn_) { mf16[static_cast<size_t>(i) * eff_n_kv + c] = 0; }
                        else                 { mf32[static_cast<size_t>(i) * eff_n_kv + c] = 0.0f; }
                    }
                }
            }
        }
    };
    build_mask(mask_f16, mask_f32, 0, n_kv, false);
    if (arch.any_swa_layer) { build_mask(mask_swa_f16, mask_swa_f32, arch.sliding_window, n_kv_swa, swa_ring); }

    // 2. Compute initial embeddings (+ optional Gemma4 PLE / Qwen4 n-gram PLE) on host.
    std::vector<float> h_cur(static_cast<size_t>(h_dim) * static_cast<size_t>(n_tokens), 0.0f);
    std::vector<float> embd_tmp(static_cast<size_t>(arch.n_embd) * static_cast<size_t>(n_tokens), 0.0f);
    if (!dequant_tokens_to_host(tokens, n_tokens, embd_tmp.data())) {
        return {ExecStatus::InternalError, "layer-major token embedding lookup failed"};
    }
    if (use_hc) {
        for (int32_t t = 0; t < n_tokens; ++t) {
            const float * src_t = embd_tmp.data() + static_cast<size_t>(t) * arch.n_embd;
            for (int64_t c = 0; c < arch.hc.count; ++c) {
                std::memcpy(h_cur.data() + static_cast<size_t>(t) * h_dim + c * arch.n_embd,
                            src_t, static_cast<size_t>(arch.n_embd) * sizeof(float));
            }
        }
    } else {
        h_cur = std::move(embd_tmp);
    }

    // Prepare optional Qwen4 n-gram PLE rows once.
    std::vector<int32_t> ple_rows;
    if (is_hybrid_ && arch.ple_ngram.enabled) {
        const int64_t n_prev = arch.ple_ngram.ngram_size - 1;
        std::vector<int32_t> prev(static_cast<size_t>(n_tokens) * static_cast<size_t>(n_prev), -1);
        for (int32_t s = 0; s < eff_n_seqs; ++s) {
            const auto hist = recr_.seq_tokens(rs_read[static_cast<size_t>(s)]);
            for (int32_t t = 0; t < n_seq_tokens; ++t) {
                const int32_t it = s * n_seq_tokens + t;
                for (int64_t k = 0; k < n_prev; ++k) {
                    const int64_t back = n_prev - k;
                    int32_t ptok = -1;
                    if (t >= back) { ptok = tokens[s * n_seq_tokens + (t - static_cast<int32_t>(back))]; }
                    else {
                        const int64_t hi = static_cast<int64_t>(hist.size()) - (back - t);
                        if (hi >= 0) { ptok = hist[static_cast<size_t>(hi)]; }
                    }
                    prev[static_cast<size_t>(it) * n_prev + k] = ptok;
                }
            }
        }
        hybrid::compute_qwen4_ple_rows(arch.ple_ngram, tokens, prev.data(), n_tokens, ple_rows);
    }

    // Helper: find next MoE layer needing async streaming.
    auto find_next_stream_moe = [&](int64_t after_il) -> int32_t {
        for (int64_t jl = after_il + 1; jl < arch.n_layers; ++jl) {
            const auto & l = model_->layers()[static_cast<size_t>(jl)];
            if (l.ffn_gate_inp != nullptr && !moe_streamer_->is_layer_pinned_on_gpu(static_cast<int32_t>(jl))) {
                return static_cast<int32_t>(jl);
            }
        }
        return -1;
    };

    const auto t_all0 = std::chrono::steady_clock::now();
    // Pre-issue prefetch for the first streamed MoE layer before layer 0 begins.
    if (const int32_t first_moe = find_next_stream_moe(-1); first_moe >= 0) {
        std::string serr;
        const MoEStreamStatus pst = moe_streamer_->prefetch_layer(first_moe, &serr);
        if (pst != MoEStreamStatus::Ok) {
            return {pst == MoEStreamStatus::Cancelled ? ExecStatus::Cancelled : ExecStatus::InternalError, serr};
        }
    }

    // 3. Execute transformer layers one at a time with double-buffered expert prefetch overlap.
    int32_t cur_n_tokens = n_tokens;
    std::vector<uint8_t> layer_meta(std::max<size_t>(1 << 20, graph_meta_buf_.size() / 2));

    for (int64_t il = 0; il < arch.n_layers; ++il) {
        if (check_aborted()) {
            moe_streamer_->reset();
            return {ExecStatus::Cancelled, "layer-major execution cancelled"};
        }
        const auto & lw = model_->layers()[static_cast<size_t>(il)];
        const int32_t layer_idx = static_cast<int32_t>(il);
        const bool is_moe_l = (lw.ffn_gate_inp != nullptr);
        const bool is_stream_l = is_moe_l && !moe_streamer_->is_layer_pinned_on_gpu(layer_idx);

        ggml_tensor * st_gate = nullptr, * st_up = nullptr, * st_down = nullptr, * st_gu = nullptr, * st_ds = nullptr;
        if (is_stream_l) {
            std::string serr;
            const MoEStreamStatus wst = moe_streamer_->wait_layer(layer_idx, st_gate, st_up, st_down, st_gu, &serr);
            if (wst != MoEStreamStatus::Ok) {
                return {wst == MoEStreamStatus::Cancelled ? ExecStatus::Cancelled : ExecStatus::InternalError, serr};
            }
            st_ds = moe_streamer_->staged_down_scale(layer_idx);
            // Immediately overlap DMA of the NEXT streamed MoE layer with this layer's compute!
            if (cfg_.moe_async_prefetch) {
                if (const int32_t next_moe = find_next_stream_moe(il); next_moe >= 0) {
                    std::string perr;
                    const MoEStreamStatus npst = moe_streamer_->prefetch_layer(next_moe, &perr);
                    if (npst != MoEStreamStatus::Ok) {
                        moe_streamer_->release_layer(layer_idx);
                        moe_streamer_->reset();
                        return {npst == MoEStreamStatus::Cancelled ? ExecStatus::Cancelled :
                                npst == MoEStreamStatus::OutOfBudget || npst == MoEStreamStatus::SwapPressure ? ExecStatus::OutOfMemory :
                                ExecStatus::InternalError,
                                perr.empty() ? "layer-major overlapped prefetch failed" : perr};
                    }
                }
            }
        }

        ggml_init_params gp{layer_meta.size(), layer_meta.data(), true};
        ggml_context * ctx = ggml_init(gp);
        if (!ctx) {
            if (is_stream_l) { moe_streamer_->release_layer(layer_idx); }
            return {ExecStatus::InternalError, "ggml_init failed for layer-major block"};
        }
        const size_t cap_nodes = std::max<size_t>(1024, 512 + static_cast<size_t>(arch.moe.n_expert_used) * 16);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, cap_nodes, false);

        ggml_tensor * inp_h = use_hc
            ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, arch.n_embd, arch.hc.count, cur_n_tokens)
            : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, arch.n_embd, cur_n_tokens);
        ggml_set_input(inp_h);
        ggml_tensor * inp_pos = ggml_new_tensor_1d(
            ctx, GGML_TYPE_I32, static_cast<int64_t>(n_tokens) * (arch.rope_mode == RopeMode::Imrope ? 4 : 1));
        ggml_set_input(inp_pos);
        ggml_tensor * inp_kvi = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
        ggml_set_input(inp_kvi);
        const bool is_swa = arch.any_swa_layer && il < static_cast<int64_t>(arch.is_swa_layer.size()) &&
                            arch.is_swa_layer[static_cast<size_t>(il)] != 0;
        const bool layer_is_ring = is_swa && swa_ring && kv_.layer_is_swa_ring(layer_idx);
        const int32_t layer_n_kv = layer_is_ring ? n_kv_swa : n_kv;
        const ggml_type mtype = use_flash_attn_ ? GGML_TYPE_F16 : GGML_TYPE_F32;
        ggml_tensor * inp_m = ggml_new_tensor_4d(ctx, mtype, layer_n_kv, n_tokens, 1, 1);
        ggml_set_input(inp_m);
        ggml_build_forward_expand(gf, inp_m);
        ggml_tensor * inp_oid = nullptr;
        if (il == arch.n_layers - 1 && slice_last_layer) {
            inp_oid = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_outputs);
            ggml_set_input(inp_oid);
        }
        ggml_tensor * inp_rs_r = nullptr, * inp_rs_w = nullptr, * inp_ple = nullptr, * inp_ple_raw = nullptr;
        if (is_hybrid_) {
            inp_rs_r = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, eff_n_seqs);
            inp_rs_w = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, eff_n_seqs);
            ggml_set_input(inp_rs_r); ggml_set_input(inp_rs_w);
            if (arch.is_ple_at(il)) {
                if (ple_storage_active_ && model_->per_layer_tok_embd()) {
                    inp_ple_raw = ggml_new_tensor_2d(
                        ctx, GGML_TYPE_F32,
                        arch.ple_ngram.head_dim, arch.ple_ngram.n_heads * n_tokens);
                    ggml_set_input(inp_ple_raw);
                } else {
                    inp_ple = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, arch.ple_ngram.n_heads * n_tokens);
                    ggml_set_input(inp_ple);
                }
            }
        }
        qsa::QsaGraphInputs qsa_inp{};
        const bool use_qsa_l = qsa_active_ && qsa_plan != nullptr && lw.indexer_q_proj != nullptr;
        if (use_qsa_l) {
            qsa_inp = qsa::create_qsa_graph_inputs(
                ctx, gf, static_cast<int32_t>(qsa_plan->kpool), static_cast<int32_t>(arch.indexer.top_k),
                static_cast<int32_t>(qsa_plan->n_pool), static_cast<int32_t>(qsa_plan->n_new),
                n_kv, n_tokens, use_flash_attn_ && qsa_use_li_op_);
        }

        ggml_tensor * out_h = nullptr;
        if (is_hybrid_) {
            const bool is_recr = arch.is_recurrent_at(il);
            if (use_hc) {
                ggml_tensor * res_hc = inp_h;
                if (arch.is_ple_at(il) && model_->per_layer_tok_embd() && (inp_ple_raw || inp_ple)) {
                    ggml_tensor * ple_emb = nullptr;
                    if (inp_ple_raw) {
                        ple_emb = inp_ple_raw;
                    } else {
                        if (!model_->per_layer_tok_embd()->data) {
                            ggml_free(ctx);
                            if (is_stream_l) { moe_streamer_->release_layer(layer_idx); }
                            return {ExecStatus::InternalError, "unbound per_layer_token_embd.weight in layer-major path"};
                        }
                        ple_emb = ggml_get_rows(ctx, model_->per_layer_tok_embd(), inp_ple);
                    }
                    if (model_->per_layer_tok_embd_scale()) {
                        ple_emb = ggml_mul(ctx, ple_emb, model_->per_layer_tok_embd_scale());
                    }
                    ple_emb = ggml_reshape_2d(ctx, ple_emb, arch.ple_ngram.head_dim * arch.ple_ngram.n_heads, n_tokens);
                    res_hc = hybrid::build_ple_ngram_conv(
                        ctx, gf, ple_emb, res_hc, lw, arch,
                        recr_.ple_conv_layer(layer_idx), inp_rs_r, inp_rs_w, n_seq_tokens, eff_n_seqs, layer_idx);
                }
                auto attn_mix = hybrid::build_hc_mix(
                    ctx, res_hc, lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                    lw.hc_attn_inject, lw.hc_attn_down_inj, arch.n_embd, arch.hc.count, arch.norm_eps, layer_idx);
                ggml_tensor * cur = attn_mix.mixed;
                if (is_recr) {
                    cur = hybrid::build_gated_delta_net_layer(
                        ctx, gf, cur, lw, arch, recr_.conv_layer(layer_idx), recr_.ssm_layer(layer_idx),
                        inp_rs_r, inp_rs_w, n_seq_tokens, eff_n_seqs, layer_idx);
                } else {
                    ggml_tensor * qsa_sel = use_qsa_l
                        ? qsa::build_qsa_sel_mask(ctx, gf, cur, inp_pos, inp_kvi, recr_.qsa_kpool_layer(layer_idx),
                                                  qsa_inp, lw, arch, use_flash_attn_, qsa_use_li_op_, qsa_use_topk_mask_op_,
                                                  n_tokens, layer_idx)
                        : nullptr;
                    cur = hybrid::build_qwen_gated_attention(
                        ctx, gf, cur, lw, arch, inp_pos, inp_kvi, inp_m,
                        kv_k_layer(layer_idx), kv_v_layer(layer_idx),
                        kv_build_k_read_view(ctx, layer_idx, n_kv), kv_build_v_read_view(ctx, layer_idx, n_kv),
                        kv_k_rot_at(layer_idx), kv_v_rot_at(layer_idx), use_flash_attn_, n_tokens, layer_idx, qsa_sel);
                }
                if (inp_oid) {
                    cur = ggml_get_rows(ctx, cur, inp_oid);
                    attn_mix.inject = ggml_get_rows(ctx, attn_mix.inject, inp_oid);
                    res_hc = ggml_reshape_3d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, res_hc, h_dim, cur_n_tokens), inp_oid),
                                             arch.n_embd, arch.hc.count, n_outputs);
                }
                res_hc = hybrid::build_hc_combine(ctx, res_hc, cur, attn_mix.inject, arch.n_embd, arch.hc.count, layer_idx);
                auto ffn_mix = hybrid::build_hc_mix(
                    ctx, res_hc, lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up,
                    lw.hc_ffn_inject, lw.hc_ffn_down_inj, arch.n_embd, arch.hc.count, arch.norm_eps, layer_idx);
                cur = is_moe_l
                    ? ops::build_moe_ffn(ctx, gf, ffn_mix.mixed, lw, arch.moe, arch.ffn_act, layer_idx,
                                         nullptr, st_gate, st_up, st_down, st_gu, st_ds)
                    : ops::build_dense_ffn(ctx, ffn_mix.mixed, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, layer_idx);
                out_h = hybrid::build_hc_combine(ctx, res_hc, cur, ffn_mix.inject, arch.n_embd, arch.hc.count, layer_idx);
            } else {
                ggml_tensor * inpSA = inp_h;
                ggml_tensor * cur = ops::build_norm(ctx, inp_h, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps);
                if (is_recr) {
                    cur = hybrid::build_gated_delta_net_layer(
                        ctx, gf, cur, lw, arch, recr_.conv_layer(layer_idx), recr_.ssm_layer(layer_idx),
                        inp_rs_r, inp_rs_w, n_seq_tokens, eff_n_seqs, layer_idx);
                } else {
                    cur = hybrid::build_qwen_gated_attention(
                        ctx, gf, cur, lw, arch, inp_pos, inp_kvi, inp_m,
                        kv_k_layer(layer_idx), kv_v_layer(layer_idx),
                        kv_build_k_read_view(ctx, layer_idx, n_kv), kv_build_v_read_view(ctx, layer_idx, n_kv),
                        kv_k_rot_at(layer_idx), kv_v_rot_at(layer_idx), use_flash_attn_, n_tokens, layer_idx);
                }
                if (inp_oid) {
                    cur = ggml_get_rows(ctx, cur, inp_oid);
                    inpSA = ggml_get_rows(ctx, inpSA, inp_oid);
                }
                ggml_tensor * ffn_res = ggml_add(ctx, cur, inpSA);
                ggml_tensor * pn = ops::build_norm(ctx, ffn_res, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps);
                cur = is_moe_l
                    ? ops::build_moe_ffn(ctx, gf, pn, lw, arch.moe, arch.ffn_act, layer_idx,
                                         nullptr, st_gate, st_up, st_down, st_gu, st_ds)
                    : ops::build_dense_ffn(ctx, pn, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, layer_idx);
                out_h = ggml_add(ctx, cur, ffn_res);
            }
        } else {
            const int64_t hd_k = arch.head_dim_k_at(il);
            const int64_t hd_v = arch.head_dim_v_at(il);
            const int64_t nh_l = arch.head_at(il);
            const int64_t hkv_l = arch.head_kv_at(il);
            const int64_t rope_dim = (is_swa && arch.rope_dim_swa > 0) ? arch.rope_dim_swa : arch.rope_dim;
            const float rope_base = is_swa ? arch.rope_freq_base_swa : arch.rope_freq_base;
            const float attn_scale = (arch.attn_scale > 0.0f) ? arch.attn_scale : (1.0f / std::sqrt(static_cast<float>(hd_k)));
            const float kq_scale = arch.prescale_q ? 1.0f : attn_scale;
            const bool has_kv_l = (lw.wk != nullptr);
            ggml_tensor * inpSA = inp_h;
            ggml_tensor * cur = lw.attn_norm ? ops::build_norm(ctx, inp_h, lw.attn_norm, nullptr, arch.norm_kind, arch.norm_eps) : inp_h;
            ggml_tensor * Qcur = ggml_mul_mat(ctx, lw.wq, cur);
            if (lw.bq) { Qcur = ggml_add(ctx, Qcur, lw.bq); }
            Qcur = ggml_reshape_3d(ctx, Qcur, hd_k, nh_l, cur_n_tokens);
            ggml_tensor * Kcur = nullptr, * Vcur = nullptr;
            if (has_kv_l) {
                Kcur = ggml_mul_mat(ctx, lw.wk, cur);
                if (lw.bk) { Kcur = ggml_add(ctx, Kcur, lw.bk); }
                Vcur = lw.wv ? ggml_mul_mat(ctx, lw.wv, cur) : Kcur;
                if (lw.bv) { Vcur = ggml_add(ctx, Vcur, lw.bv); }
                Kcur = ggml_reshape_3d(ctx, Kcur, hd_k, hkv_l, cur_n_tokens);
            }
            if (arch.use_qk_norm) {
                Qcur = ops::build_qk_norm(ctx, Qcur, lw.attn_q_norm, arch.norm_kind, arch.norm_eps, hd_k, nh_l, cur_n_tokens);
                if (has_kv_l) {
                    Kcur = ops::build_qk_norm(ctx, Kcur, lw.attn_k_norm, arch.norm_kind, arch.norm_eps, hd_k, hkv_l, cur_n_tokens);
                }
            }
            if (has_kv_l && arch.v_unscaled_rms_norm) {
                Vcur = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, Vcur, hd_v, hkv_l, cur_n_tokens), arch.norm_eps);
            }
            Qcur = ops::build_rope(ctx, Qcur, inp_pos, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
            if (has_kv_l) {
                Kcur = ops::build_rope(ctx, Kcur, inp_pos, lw.rope_freqs, arch.rope_mode, rope_dim, arch.n_ctx_train, rope_base, arch.rope_freq_scale);
            }
            if (arch.prescale_q) { Qcur = ggml_scale(ctx, Qcur, attn_scale); }
            if (ggml_tensor * k_rot = kv_k_rot_at(layer_idx)) {
                Qcur = ops::apply_hadamard_rot(ctx, Qcur, k_rot);
                if (has_kv_l) { Kcur = ops::apply_hadamard_rot(ctx, Kcur, k_rot); }
            }
            if (has_kv_l) {
                if (ggml_tensor * v_rot = kv_v_rot_at(layer_idx)) { Vcur = ops::apply_hadamard_rot(ctx, Vcur, v_rot); }
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_k_layer(layer_idx),
                    ggml_view_2d(ctx, Kcur, hd_k * hkv_l, cur_n_tokens, Kcur->nb[2], 0), inp_kvi));
                ggml_build_forward_expand(gf, ggml_set_rows(ctx, kv_v_layer(layer_idx),
                    ggml_reshape_2d(ctx, Vcur, hd_v * hkv_l, cur_n_tokens), inp_kvi));
            }
            ggml_tensor * q4 = ggml_view_4d(ctx, Qcur, Qcur->ne[0], Qcur->ne[1], cur_n_tokens, 1,
                                            Qcur->nb[1], Qcur->nb[2], Qcur->nb[2] * cur_n_tokens, 0);
            ggml_tensor * qp = ggml_permute(ctx, q4, 0, 2, 1, 3);
            ggml_tensor * kp = ggml_permute(ctx, kv_build_k_read_view(ctx, layer_idx, layer_n_kv), 0, 2, 1, 3);
            ggml_tensor * vp = ggml_permute(ctx, kv_build_v_read_view(ctx, layer_idx, layer_n_kv), 0, 2, 1, 3);
            if (use_flash_attn_) {
                cur = ggml_flash_attn_ext(ctx, qp, kp, vp, inp_m, kq_scale, 0.0f, arch.attn_logit_softcap);
                const int32_t fa_n_kv_max = (is_swa && arch.sliding_window > 0)
                    ? static_cast<int32_t>(std::min<int64_t>(arch.sliding_window, layer_n_kv))
                    : 0;
                ggml_flash_attn_ext_set_n_kv_max(cur, fa_n_kv_max);
                ggml_prec_set_acc(cur, GGML_PREC_F32);
                if (ggml_tensor * v_rot = kv_v_rot_at(layer_idx)) { cur = ops::apply_hadamard_rot(ctx, cur, v_rot); }
                cur = ggml_reshape_2d(ctx, cur, hd_v * nh_l, cur_n_tokens);
            } else {
                ggml_tensor * kq = ggml_mul_mat(ctx, kp, qp);
                ggml_prec_set_acc(kq, GGML_PREC_F32);
                if (arch.attn_logit_softcap > 0.0f) {
                    kq = ops::build_softcap(ctx, ggml_scale(ctx, kq, kq_scale), arch.attn_logit_softcap);
                    kq = ggml_soft_max_ext(ctx, kq, inp_m, 1.0f, 0.0f);
                } else {
                    kq = ggml_soft_max_ext(ctx, kq, inp_m, kq_scale, 0.0f);
                }
                cur = ggml_cont_2d(ctx, ggml_permute(ctx, ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, vp)), kq), 0, 2, 1, 3),
                                   hd_v * nh_l, cur_n_tokens);
            }
            cur = ggml_mul_mat(ctx, lw.wo, cur);
            if (lw.bo) { cur = ggml_add(ctx, cur, lw.bo); }
            if (inp_oid) {
                cur = ggml_get_rows(ctx, cur, inp_oid);
                inpSA = ggml_get_rows(ctx, inpSA, inp_oid);
            }
            if (lw.attn_post_norm) { cur = ops::build_norm(ctx, cur, lw.attn_post_norm, nullptr, arch.norm_kind, arch.norm_eps); }
            ggml_tensor * ffn_inp = ggml_add(ctx, cur, inpSA);
            if (arch.kind == ArchKind::Gemma4Moe && is_moe_l) {
                ggml_tensor * mlp = ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps);
                mlp = ops::build_dense_ffn(ctx, mlp, lw.ffn_gate, nullptr, lw.ffn_up, nullptr, lw.ffn_down, nullptr, arch.ffn_act, layer_idx);
                mlp = ops::build_norm(ctx, mlp, lw.ffn_post_norm_1, nullptr, arch.norm_kind, arch.norm_eps);
                ggml_tensor * cm = ops::build_norm(ctx, ffn_inp, lw.ffn_pre_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
                ggml_tensor * ri = ggml_mul(ctx, ggml_scale(ctx, ggml_rms_norm(ctx, ffn_inp, arch.norm_eps),
                                                            1.0f / std::sqrt(static_cast<float>(arch.n_embd))), lw.ffn_gate_inp_s);
                cm = ops::build_moe_ffn(ctx, gf, cm, lw, arch.moe, arch.ffn_act, layer_idx,
                                        ggml_mul_mat(ctx, lw.ffn_gate_inp, ri), st_gate, st_up, st_down, st_gu, st_ds);
                cm = ops::build_norm(ctx, cm, lw.ffn_post_norm_2, nullptr, arch.norm_kind, arch.norm_eps);
                cur = ggml_add(ctx, mlp, cm);
            } else {
                cur = lw.ffn_norm ? ops::build_norm(ctx, ffn_inp, lw.ffn_norm, nullptr, arch.norm_kind, arch.norm_eps) : ffn_inp;
                cur = is_moe_l
                    ? ops::build_moe_ffn(ctx, gf, cur, lw, arch.moe, arch.ffn_act, layer_idx,
                                         nullptr, st_gate, st_up, st_down, st_gu, st_ds)
                    : ops::build_dense_ffn(ctx, cur, lw.ffn_gate, lw.ffn_gate_b, lw.ffn_up, lw.ffn_up_b,
                                           lw.ffn_down, lw.ffn_down_b, arch.ffn_act, layer_idx);
            }
            if (lw.ffn_post_norm) { cur = ops::build_norm(ctx, cur, lw.ffn_post_norm, nullptr, arch.norm_kind, arch.norm_eps); }
            out_h = ggml_add(ctx, cur, ffn_inp);
            if (lw.layer_out_scale) { out_h = ggml_mul(ctx, out_h, lw.layer_out_scale); }
        }

        // Attach LM head on final layer directly to avoid extra hidden-state roundtrip.
        ggml_tensor * out_logits = nullptr;
        if (il == arch.n_layers - 1 && n_outputs > 0) {
            ggml_tensor * hn = use_hc
                ? hybrid::build_hc_mix(ctx, out_h, model_->hc_head_norm(), model_->hc_head_down(), model_->hc_head_up(),
                                       nullptr, nullptr, arch.n_embd, arch.hc.count, arch.norm_eps, -1).mixed
                : ops::build_norm(ctx, out_h, model_->output_norm(), nullptr, arch.norm_kind, arch.norm_eps);
            out_logits = ggml_mul_mat(ctx, model_->output(), hn);
            if (model_->output_b()) { out_logits = ggml_add(ctx, out_logits, model_->output_b()); }
            if (arch.final_logit_softcap > 0.0f) { out_logits = ops::build_softcap(ctx, out_logits, arch.final_logit_softcap); }
            ggml_set_output(out_logits);
            ggml_build_forward_expand(gf, out_logits);
        } else {
            ggml_set_output(out_h);
            ggml_build_forward_expand(gf, out_h);
        }

        ggml_backend_sched_reset(sched_);
        if (!ggml_backend_sched_alloc_graph(sched_, gf)) {
            ggml_free(ctx);
            if (is_stream_l) { moe_streamer_->release_layer(layer_idx); }
            return {ExecStatus::OutOfMemory, "layer-major sched_alloc_graph failed at layer " + std::to_string(il)};
        }

        auto set_if_alloc = [&](ggml_tensor * dst, const void * src, size_t nb) {
            if (dst && dst->buffer && nb > 0) {
                ggml_backend_tensor_set(dst, src, 0, nb);
            }
        };
        set_if_alloc(inp_h, h_cur.data(), h_cur.size() * sizeof(float));
        set_if_alloc(inp_pos, pos_buf.data(), pos_buf.size() * sizeof(int32_t));
        const auto & eff_kvi = layer_is_ring ? kv_idxs_swa : kv_idxs;
        set_if_alloc(inp_kvi, eff_kvi.data(), eff_kvi.size() * sizeof(int64_t));
        if (use_flash_attn_) {
            const auto & mv = is_swa ? mask_swa_f16 : mask_f16;
            set_if_alloc(inp_m, mv.data(), mv.size() * sizeof(uint16_t));
        } else {
            const auto & mv = is_swa ? mask_swa_f32 : mask_f32;
            set_if_alloc(inp_m, mv.data(), mv.size() * sizeof(float));
        }
        set_if_alloc(inp_oid, out_ids.data(), out_ids.size() * sizeof(int32_t));
        set_if_alloc(inp_rs_r, rs_read.data(), rs_read.size() * sizeof(int32_t));
        set_if_alloc(inp_rs_w, rs_write.data(), rs_write.size() * sizeof(int64_t));
        if (inp_ple_raw && inp_ple_raw->buffer && !ple_rows.empty()) {
            const ggml_tensor * pt = model_->per_layer_tok_embd();
            const size_t raw_b = ple_rows.size() * static_cast<size_t>(ple_table_.row_bytes());
            const size_t f32_b = ple_rows.size() * static_cast<size_t>(pt->ne[0]) * sizeof(float);
            ple_raw_tmp_.resize(raw_b);
            std::string perr;
            if (!pinned_ple_raw_.ensure_bytes(f32_b) ||
                !ple_table_.gather_batch_i32(ple_rows.data(), ple_rows.size(),
                                             ple_raw_tmp_.data(), raw_b, n_tokens > 1, &perr)) {
                ggml_free(ctx);
                if (is_stream_l) { moe_streamer_->release_layer(layer_idx); }
                return {ExecStatus::InternalError, perr.empty() ? "layer-major PLE gather failed" : perr};
            }
            if (pt->type == GGML_TYPE_F32) {
                std::memcpy(pinned_ple_raw_.data(), ple_raw_tmp_.data(), f32_b);
            } else {
                const ggml_type_traits * tr = ggml_get_type_traits(pt->type);
                if (!tr || !tr->to_float) {
                    ggml_free(ctx);
                    if (is_stream_l) { moe_streamer_->release_layer(layer_idx); }
                    return {ExecStatus::Unsupported, "missing CPU dequantizer for PLE type"};
                }
                tr->to_float(ple_raw_tmp_.data(), pinned_ple_raw_.as<float>(),
                             static_cast<int64_t>(ple_rows.size()) * pt->ne[0]);
            }
            set_if_alloc(inp_ple_raw, pinned_ple_raw_.data(), f32_b);
        } else {
            set_if_alloc(inp_ple, ple_rows.data(), ple_rows.size() * sizeof(int32_t));
        }
        if (use_qsa_l && qsa_inp.pool_cells) {
            set_if_alloc(qsa_inp.pool_cells, qsa_plan->pool_cells.data(), qsa_plan->pool_cells.size() * sizeof(int32_t));
            set_if_alloc(qsa_inp.pool_idxs,  qsa_plan->pool_idxs.data(),  qsa_plan->pool_idxs.size() * sizeof(int32_t));
            if (qsa_inp.pool_mask && qsa_inp.pool_mask->type == GGML_TYPE_F16) {
                set_if_alloc(qsa_inp.pool_mask, qsa_plan->pool_mask_f16.data(), qsa_plan->pool_mask_f16.size() * sizeof(uint16_t));
            } else {
                set_if_alloc(qsa_inp.pool_mask, qsa_plan->pool_mask_f32.data(), qsa_plan->pool_mask_f32.size() * sizeof(float));
            }
            set_if_alloc(qsa_inp.tail_idxs,     qsa_plan->tail_idxs.data(),     qsa_plan->tail_idxs.size() * sizeof(int32_t));
            set_if_alloc(qsa_inp.new_pool_idxs, qsa_plan->new_pool_idxs.data(), qsa_plan->new_pool_idxs.size() * sizeof(int32_t));
            set_if_alloc(qsa_inp.new_pool_rep,  qsa_plan->new_pool_rep.data(),  qsa_plan->new_pool_rep.size() * sizeof(int64_t));
            set_if_alloc(qsa_inp.new_pool_pos,  qsa_plan->new_pool_pos.data(),  qsa_plan->new_pool_pos.size() * sizeof(int32_t));
        }

        const enum ggml_status cst = ggml_backend_sched_graph_compute_async(sched_, gf);
        ggml_backend_sched_synchronize(sched_);
        stats_.sync_calls++;
        if (is_stream_l) {
            moe_streamer_->release_layer(layer_idx);
        }
        if (cst != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            return {cst == GGML_STATUS_ABORTED ? ExecStatus::Cancelled : ExecStatus::InternalError,
                    "layer-major compute failed at layer " + std::to_string(il)};
        }

        if (out_logits) {
            const size_t lbytes = static_cast<size_t>(n_outputs) * static_cast<size_t>(arch.n_vocab) * sizeof(float);
            pinned_logits_.ensure_bytes(lbytes);
            ggml_backend_tensor_get(out_logits, pinned_logits_.data(), 0, lbytes);
            logits_host_valid_ = true;
            gpu_argmax_ready_ = false;
            last_logits_tensor_ = nullptr;
            n_outputs_ = n_outputs;
            output_seq_ids_.clear();
            for (int32_t oid : out_ids) {
                output_seq_ids_.push_back(seq_ids ? seq_ids[static_cast<size_t>(oid)] : 0);
            }
        } else {
            if (inp_oid) { cur_n_tokens = n_outputs; }
            h_cur.resize(static_cast<size_t>(h_dim) * static_cast<size_t>(cur_n_tokens));
            ggml_backend_tensor_get(out_h, h_cur.data(), 0, h_cur.size() * sizeof(float));
        }
        ggml_free(ctx);
    }

    stats_.last_compute_us = elapsed_us_lm(t_all0, std::chrono::steady_clock::now());
    stats_.last_n_outputs = static_cast<uint32_t>(n_outputs);
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
