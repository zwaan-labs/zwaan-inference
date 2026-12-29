// Zwaan Native Qwen2 Runner — Mask Upload, Routing Trace & Opt-In Hidden Capture Helpers.
// Extracted from zwaan_qwen2_eval.cpp to keep hot-path TU well below the 1000-line ceiling.

#include "zwaan_qwen2_runner.h"
#include "zwaan_repack_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace zwaan::native {

namespace {

constexpr uint16_t kMaskF16Zero   = 0x0000u;
constexpr uint16_t kMaskF16NegInf = 0xFC00u;

inline uint64_t elapsed_us_h(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

} // namespace

void Qwen2Runner::upload_attention_mask(
        ggml_tensor *                target,
        PinnedHostBuf &              buf,
        int64_t                      swa_window,
        int32_t                      eff_n_kv,
        bool                         use_ring,
        bool                         allow_delta,
        int32_t                      n_tokens,
        bool                         reusing_cached,
        bool                         can_cache_decode,
        bool                         plan_is_overwrite,
        bool                         single_seq_fast,
        const std::vector<int32_t> & plan_seq_ids,
        const std::vector<int32_t> & plan_positions,
        const std::vector<int64_t> & plan_kv_idxs,
        ggml_backend_t               gpu_be) {
    if (!target) { return; }
    const auto & arch = model_->arch();
    auto set_input = [&](const void * src, size_t nbytes, bool pinned) {
        if (!target->buffer || nbytes == 0) { return; }
        ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_, target);
        if (be && be == gpu_be && pinned) {
            ggml_backend_tensor_set_async(be, target, src, 0, nbytes);
        } else {
            ggml_backend_tensor_set(target, src, 0, nbytes);
        }
    };
    auto fill_paged_mask_rows = [&](auto * mptr, auto ninf_val) {
        using ElemT = std::remove_pointer_t<decltype(mptr)>;
        const uint32_t bs = pkv_.block_size();
        const size_t n_seq_cap = static_cast<size_t>(std::max<int32_t>(1, cfg_.n_seq_max));
        if (pkv_slot_cache_.size() != n_seq_cap) {
            pkv_slot_cache_.assign(n_seq_cap, {});
            pkv_slot_cached_.assign(n_seq_cap, 0u);
        } else {
            std::fill(pkv_slot_cached_.begin(), pkv_slot_cached_.end(), 0u);
        }
        for (int32_t i = 0; i < n_tokens; ++i) {
            ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(eff_n_kv);
            std::fill_n(row, static_cast<size_t>(eff_n_kv), ninf_val);
            const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            if (s_i < 0 || static_cast<size_t>(s_i) >= n_seq_cap || p_i < 0) { continue; }
            const int32_t p_min = (swa_window > 0)
                ? (arch.swa_chunked
                    ? (p_i / static_cast<int32_t>(swa_window)) * static_cast<int32_t>(swa_window)
                    : std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1))
                : 0;
            auto & slots = pkv_slot_cache_[static_cast<size_t>(s_i)];
            if (!pkv_slot_cached_[static_cast<size_t>(s_i)]) {
                pkv_.seq_block_slots(s_i, slots);
                pkv_slot_cached_[static_cast<size_t>(s_i)] = 1u;
            }
            const size_t min_lb = static_cast<size_t>(p_min) / bs;
            const size_t max_lb = static_cast<size_t>(p_i) / bs;
            int32_t run_start = -1, run_end = -1;
            for (size_t lb = min_lb; lb <= max_lb && lb < slots.size(); ++lb) {
                const uint32_t slot = slots[lb];
                if (slot == std::numeric_limits<uint32_t>::max()) { continue; }
                const int32_t b_start = static_cast<int32_t>(lb * bs);
                const int32_t off_lo  = std::max<int32_t>(0, p_min - b_start);
                const int32_t off_hi  = std::min<int32_t>(static_cast<int32_t>(bs), p_i - b_start + 1);
                const int32_t base    = static_cast<int32_t>(slot * bs) + off_lo;
                const int32_t end     = std::min<int32_t>(static_cast<int32_t>(slot * bs) + off_hi, eff_n_kv);
                if (base >= end) { continue; }
                if (run_start < 0) { run_start = base; run_end = end; }
                else if (base == run_end) { run_end = end; }
                else {
                    std::memset(row + run_start, 0, static_cast<size_t>(run_end - run_start) * sizeof(ElemT));
                    run_start = base; run_end = end;
                }
            }
            if (run_start >= 0 && run_start < run_end) {
                std::memset(row + run_start, 0, static_cast<size_t>(run_end - run_start) * sizeof(ElemT));
            }
        }
    };
    auto fill_contig_mask_rows = [&](auto * mptr, auto zero_val, auto ninf_val) {
        using ElemT = std::remove_pointer_t<decltype(mptr)>;
        for (int32_t i = 0; i < n_tokens; ++i) {
            ElemT * row = mptr + static_cast<size_t>(i) * static_cast<size_t>(eff_n_kv);
            const int32_t p_i = plan_positions[static_cast<size_t>(i)];
            const int32_t p_min = (swa_window > 0)
                ? (arch.swa_chunked
                    ? (p_i / static_cast<int32_t>(swa_window)) * static_cast<int32_t>(swa_window)
                    : std::max<int32_t>(0, p_i - static_cast<int32_t>(swa_window) + 1))
                : 0;
            if (use_ring) {
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cp = kv_.swa_cell_pos(c);
                    row[c] = (cp >= 0 && cp >= p_min && cp <= p_i) ? zero_val : ninf_val;
                }
            } else if (single_seq_fast) {
                const int32_t lo = std::min<int32_t>(std::max<int32_t>(0, p_min), eff_n_kv);
                const int32_t hi = std::min<int32_t>(std::max<int32_t>(lo, p_i + 1), eff_n_kv);
                if (lo > 0) { std::fill_n(row, static_cast<size_t>(lo), ninf_val); }
                if (hi > lo) { std::memset(row + lo, 0, static_cast<size_t>(hi - lo) * sizeof(ElemT)); }
                if (hi < eff_n_kv) { std::fill_n(row + hi, static_cast<size_t>(eff_n_kv - hi), ninf_val); }
            } else {
                const int32_t s_i = plan_seq_ids[static_cast<size_t>(i)];
                for (int32_t c = 0; c < eff_n_kv; ++c) {
                    const int32_t cs = kv_.cell_seq_id(c);
                    const int32_t cp = kv_.cell_pos(c);
                    row[c] = (cs == s_i && cp >= p_min && cp <= p_i) ? zero_val : ninf_val;
                }
            }
        }
    };

    if ((target->type != GGML_TYPE_F16 && target->type != GGML_TYPE_F32) ||
        eff_n_kv <= 0 || n_tokens <= 0 || eff_n_kv > target->ne[0] || n_tokens > target->ne[1]) {
        return;
    }
    const bool mask_is_f16 = (target->type == GGML_TYPE_F16);
    const size_t mask_elems = static_cast<size_t>(eff_n_kv) * static_cast<size_t>(n_tokens);
    if (mask_is_f16) {
        buf.ensure_bytes(mask_elems * sizeof(uint16_t));
        uint16_t * mptr = buf.as<uint16_t>();
        const bool contig_delta = allow_delta && use_flash_attn_ && !cfg_.paged_kv && !use_ring && single_seq_fast &&
            reusing_cached && n_tokens == 1 && cached_mask_nkv_ == eff_n_kv &&
            plan_positions[0] == cached_mask_pos_ + 1 &&
            plan_positions[0] >= 0 && plan_positions[0] < eff_n_kv;
        const uint64_t cur_pkv_epoch = cfg_.paged_kv ? pkv_.layout_epoch() : 0u;
        const bool paged_delta = allow_delta && use_flash_attn_ && cfg_.paged_kv && !use_ring && swa_window == 0 &&
            !plan_is_overwrite && reusing_cached && n_tokens == 1 &&
            cached_mask_nkv_ == eff_n_kv &&
            cached_mask_seq_id_ == plan_seq_ids[0] &&
            cached_mask_paged_epoch_ == cur_pkv_epoch &&
            plan_positions[0] == cached_mask_pos_ + 1 &&
            plan_kv_idxs[0] >= 0 && plan_kv_idxs[0] < eff_n_kv;
        if (contig_delta) {
            mptr[static_cast<size_t>(plan_positions[0])] = kMaskF16Zero;
            cached_mask_pos_ = plan_positions[0];
        } else if (paged_delta) {
            mptr[static_cast<size_t>(plan_kv_idxs[0])] = kMaskF16Zero;
            cached_mask_pos_ = plan_positions[0];
        } else {
            if (cfg_.paged_kv) { fill_paged_mask_rows(mptr, kMaskF16NegInf); }
            else { fill_contig_mask_rows(mptr, kMaskF16Zero, kMaskF16NegInf); }
            if (allow_delta) {
                if (use_flash_attn_ && !use_ring && can_cache_decode && n_tokens == 1 &&
                    ((!cfg_.paged_kv && single_seq_fast) || (cfg_.paged_kv && swa_window == 0))) {
                    cached_mask_pos_ = plan_positions[0];
                    cached_mask_nkv_ = eff_n_kv;
                    cached_mask_seq_id_ = plan_seq_ids[0];
                    cached_mask_paged_epoch_ = cur_pkv_epoch;
                } else {
                    cached_mask_pos_ = -2;
                    cached_mask_nkv_ = 0;
                    cached_mask_seq_id_ = -1;
                    cached_mask_paged_epoch_ = 0;
                }
            }
        }
        set_input(mptr, mask_elems * sizeof(uint16_t), buf.is_pinned());
    } else {
        buf.ensure_bytes(mask_elems * sizeof(float));
        float * mptr = buf.as<float>();
        if (cfg_.paged_kv) { fill_paged_mask_rows(mptr, -INFINITY); }
        else { fill_contig_mask_rows(mptr, 0.0f, -INFINITY); }
        if (allow_delta) {
            cached_mask_pos_ = -2;
            cached_mask_nkv_ = 0;
            cached_mask_seq_id_ = -1;
            cached_mask_paged_epoch_ = 0;
        }
        set_input(mptr, mask_elems * sizeof(float), buf.is_pinned());
    }
}

void Qwen2Runner::capture_routing_trace(const GraphHandles & gh, int32_t n_tokens, bool time_phases) {
    if (!routing_trace_enabled_ || gh.topk_nodes.empty()) { return; }
    const auto t_rc0 = time_phases ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const uint8_t phase = (n_tokens == 1) ? kRoutingPhaseDecode : kRoutingPhasePrefill;
    const uint16_t nb = static_cast<uint16_t>(std::min<int32_t>(n_tokens, 65535));
    const auto & layers = model_->layers();
    for (const auto & ref : gh.topk_nodes) {
        const ggml_tensor * t = ref.node;
        if (!t || t->type != GGML_TYPE_I32) { continue; }
        const int64_t k_dim = std::min<int64_t>(t->ne[0], 32);
        const int64_t n_tok = std::max<int64_t>(1, t->ne[1]);
        const size_t n_elem = static_cast<size_t>(ggml_nelements(t));
        if (n_elem == 0) { continue; }
        const int32_t * src_ids = nullptr;
        if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
            topk_scratch_.resize(n_elem);
            ggml_backend_tensor_get(t, topk_scratch_.data(), 0, n_elem * sizeof(int32_t));
            src_ids = topk_scratch_.data();
        } else if (t->data) {
            src_ids = static_cast<const int32_t *>(t->data);
        } else {
            continue;
        }
        const size_t tok_idx = (phase == kRoutingPhasePrefill) ? static_cast<size_t>(n_tok - 1) : 0u;
        uint8_t bkind = 0u;
        if (ref.layer < layers.size()) {
            const auto & lw = layers[ref.layer];
            const ggml_tensor * ew = lw.ffn_down_exps ? lw.ffn_down_exps : lw.ffn_gate_exps;
            if (ew && ew->buffer && !is_host_or_cpu_repack_buffer(ew->buffer)) { bkind = 1u; }
        }
        RoutingRingEntry rec{};
        rec.step           = routing_step_;
        rec.layer          = ref.layer;
        rec.k              = static_cast<uint8_t>(k_dim);
        rec.phase          = phase;
        rec.n_tokens_batch = nb;
        rec.backend_kind   = bkind;
        for (int64_t j = 0; j < k_dim; ++j) {
            rec.ids[j] = src_ids[tok_idx * static_cast<size_t>(t->ne[0]) + static_cast<size_t>(j)];
        }
        routing_ring_.push(rec);
    }
    routing_step_++;
    if (time_phases) {
        stats_.phase_routing_capture_us += elapsed_us_h(t_rc0, std::chrono::steady_clock::now());
    }
}

bool Qwen2Runner::set_hidden_capture_layers(const std::vector<int32_t> & layer_ids) {
    std::vector<int32_t> uniq;
    uniq.reserve(layer_ids.size());
    for (int32_t id : layer_ids) {
        if (id >= static_cast<int32_t>(HiddenTapId::InputEmbd) &&
            std::find(uniq.begin(), uniq.end(), id) == uniq.end()) {
            uniq.push_back(id);
        }
    }
    if (uniq == hidden_capture_layers_ && hidden_capture_enabled_ == !uniq.empty()) {
        return true;
    }
    if (sched_) {
        if (!recreate_sched(cur_op_offload_)) { return false; }
    } else {
        release_last_temp_graph();
        invalidate_cached_graph();
    }
    hidden_capture_layers_ = std::move(uniq);
    hidden_capture_enabled_ = !hidden_capture_layers_.empty();
    hidden_capture_bufs_.clear();
    if (!hidden_capture_enabled_) {
        hidden_capture_bufs_.shrink_to_fit();
    }
    return true;
}

const float * Qwen2Runner::captured_hidden(
        int32_t   layer_idx,
        int32_t & out_n_embd,
        int32_t & out_n_tokens) const {
    out_n_embd = 0;
    out_n_tokens = 0;
    if (!hidden_capture_enabled_) { return nullptr; }
    for (const auto & b : hidden_capture_bufs_) {
        if (b.layer == layer_idx && !b.data.empty()) {
            out_n_embd = b.n_embd;
            out_n_tokens = b.n_tokens;
            return b.data.data();
        }
    }
    return nullptr;
}

size_t Qwen2Runner::hidden_capture_buffer_bytes() const {
    size_t total = 0;
    for (const auto & b : hidden_capture_bufs_) {
        total += b.data.size() * sizeof(float);
    }
    return total;
}

void Qwen2Runner::capture_hidden_states(const GraphHandles & gh) {
    if (!hidden_capture_enabled_ || gh.hidden_nodes.empty()) { return; }
    hidden_capture_bufs_.resize(gh.hidden_nodes.size());
    for (size_t i = 0; i < gh.hidden_nodes.size(); ++i) {
        const auto & ref = gh.hidden_nodes[i];
        const ggml_tensor * t = ref.node;
        auto & dst = hidden_capture_bufs_[i];
        dst.layer = ref.layer;
        if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) <= 0) {
            dst.n_embd = 0;
            dst.n_tokens = 0;
            dst.data.clear();
            continue;
        }
        if (t->ne[2] > 1 && t->ne[3] == 1) {
            dst.n_embd = static_cast<int32_t>(t->ne[0] * t->ne[1]);
            dst.n_tokens = static_cast<int32_t>(t->ne[2]);
        } else {
            dst.n_embd = static_cast<int32_t>(t->ne[0]);
            dst.n_tokens = static_cast<int32_t>(t->ne[1]);
        }
        const size_t n_elem = static_cast<size_t>(dst.n_embd) * static_cast<size_t>(dst.n_tokens);
        dst.data.resize(n_elem);
        if (t->buffer) {
            ggml_backend_tensor_get(t, dst.data.data(), 0, n_elem * sizeof(float));
        } else if (t->data) {
            std::memcpy(dst.data.data(), t->data, n_elem * sizeof(float));
        }
    }
}

bool Qwen2Runner::prepare_hybrid_hidden_capture(std::vector<HybridHiddenCaptureSpec> & out_specs) {
    out_specs.clear();
    if (!hidden_capture_enabled_ || hidden_capture_layers_.empty()) { return true; }
    const auto & arch = model_->arch();
    hidden_capture_bufs_.resize(hidden_capture_layers_.size());
    out_specs.reserve(hidden_capture_layers_.size());
    for (size_t i = 0; i < hidden_capture_layers_.size(); ++i) {
        const int32_t id = hidden_capture_layers_[i];
        if (id < static_cast<int32_t>(HiddenTapId::InputEmbd) || id >= arch.n_layers) { return false; }
        if (id == static_cast<int32_t>(HiddenTapId::HyperConnResidual) && (!arch.hc.enabled || arch.hc.count <= 0)) { return false; }
        auto & buf = hidden_capture_bufs_[i];
        buf.layer = id;
        buf.n_embd = 0;
        buf.n_tokens = 0;
        buf.data.clear();
        out_specs.push_back({id, 0, 0, &buf.data});
    }
    return true;
}

void Qwen2Runner::commit_hybrid_hidden_capture(const std::vector<HybridHiddenCaptureSpec> & specs) {
    const size_t n = std::min(specs.size(), hidden_capture_bufs_.size());
    for (size_t i = 0; i < n; ++i) {
        hidden_capture_bufs_[i].layer = specs[i].layer;
        hidden_capture_bufs_[i].n_embd = specs[i].n_embd;
        hidden_capture_bufs_[i].n_tokens = specs[i].n_tokens;
    }
}

bool Qwen2Runner::parity_trace_layers_enabled() {
    const char * e = std::getenv("ZWAAN_PARITY_TRACE_LAYERS");
    return e && std::strcmp(e, "1") == 0;
}

void Qwen2Runner::tag_parity_trace_nodes(const GraphHandles & gh) {
    if (!gh.gf) { return; }
    const int n_nodes = ggml_graph_n_nodes(gh.gf);
    for (int ni = 0; ni < n_nodes; ++ni) {
        ggml_tensor * node = ggml_graph_node(gh.gf, ni);
        if (!node) { continue; }
        if (std::strncmp(node->name, "l_out-", 6) == 0 ||
            std::strncmp(node->name, "ffn_moe_topk-", 13) == 0 ||
            std::strncmp(node->name, "ffn_moe_weights-", 16) == 0) {
            ggml_set_output(node);
        }
    }
}

void Qwen2Runner::emit_parity_trace_layers(const GraphHandles & gh, int32_t n_tokens) {
    if (!gh.gf || n_tokens <= 0) { return; }
    const int32_t n_layers = static_cast<int32_t>(model_->arch().n_layers);
    if (n_layers <= 0) { return; }
    struct TraceNodes {
        ggml_tensor * lout = nullptr;
        ggml_tensor * topk = nullptr;
        ggml_tensor * topw = nullptr;
    };
    std::vector<TraceNodes> layers(static_cast<size_t>(n_layers));
    const int n_nodes = ggml_graph_n_nodes(gh.gf);
    for (int ni = 0; ni < n_nodes; ++ni) {
        ggml_tensor * node = ggml_graph_node(gh.gf, ni);
        if (!node) { continue; }
        int32_t il = -1;
        if (std::strncmp(node->name, "l_out-", 6) == 0) {
            il = std::atoi(node->name + 6);
            if (il >= 0 && il < n_layers) { layers[static_cast<size_t>(il)].lout = node; }
        } else if (std::strncmp(node->name, "ffn_moe_topk-", 13) == 0) {
            il = std::atoi(node->name + 13);
            if (il >= 0 && il < n_layers) { layers[static_cast<size_t>(il)].topk = node; }
        } else if (std::strncmp(node->name, "ffn_moe_weights-", 16) == 0) {
            il = std::atoi(node->name + 16);
            if (il >= 0 && il < n_layers) { layers[static_cast<size_t>(il)].topw = node; }
        }
    }
    auto read_t = [](const ggml_tensor * t, void * dst, size_t nbytes) -> bool {
        if (!t || nbytes == 0) { return false; }
        if (t->buffer) { ggml_backend_tensor_get(t, dst, 0, nbytes); return true; }
        if (t->data) { std::memcpy(dst, t->data, nbytes); return true; }
        return false;
    };
    std::vector<float> fbuf, wbuf;
    std::vector<int32_t> ibuf;
    for (int32_t il = 0; il < n_layers; ++il) {
        const auto & tn = layers[static_cast<size_t>(il)];
        if (!tn.lout && !tn.topk) { continue; }
        double sum_sq = 0.0, max_abs = 0.0;
        if (tn.lout && tn.lout->type == GGML_TYPE_F32 && ggml_nelements(tn.lout) > 0) {
            const size_t ne = static_cast<size_t>(ggml_nelements(tn.lout));
            size_t tok_elems = ne;
            if (n_tokens > 1) {
                if (ggml_n_dims(tn.lout) >= 3 && tn.lout->ne[2] == n_tokens) {
                    tok_elems = static_cast<size_t>(tn.lout->ne[0]) * static_cast<size_t>(tn.lout->ne[1]);
                } else if (ggml_n_dims(tn.lout) >= 2 && tn.lout->ne[1] == n_tokens) {
                    tok_elems = static_cast<size_t>(tn.lout->ne[0]);
                }
            }
            tok_elems = std::min(tok_elems, ne);
            fbuf.resize(tok_elems);
            if (read_t(tn.lout, fbuf.data(), tok_elems * sizeof(float))) {
                for (size_t i = 0; i < tok_elems; ++i) {
                    const double v = static_cast<double>(fbuf[i]);
                    sum_sq += v * v;
                    const double av = std::fabs(v);
                    if (av > max_abs) { max_abs = av; }
                }
            }
        }
        std::fprintf(stderr, "{\"type\":\"layer_trace\",\"path\":\"monolithic\",\"nt\":%d,\"tok_idx\":0,\"il\":%d,\"topk\":[", n_tokens, il);
        if (tn.topk && tn.topk->type == GGML_TYPE_I32 && ggml_nelements(tn.topk) > 0) {
            const size_t ne = static_cast<size_t>(ggml_nelements(tn.topk));
            const size_t k = std::min(ne, std::max<size_t>(1, static_cast<size_t>(tn.topk->ne[0])));
            ibuf.resize(k);
            if (read_t(tn.topk, ibuf.data(), k * sizeof(int32_t))) {
                for (size_t j = 0; j < k; ++j) {
                    std::fprintf(stderr, "%s%d", j ? "," : "", ibuf[j]);
                }
            }
        }
        std::fprintf(stderr, "],\"topw\":[");
        if (tn.topw && tn.topw->type == GGML_TYPE_F32 && ggml_nelements(tn.topw) > 0) {
            const size_t ne = static_cast<size_t>(ggml_nelements(tn.topw));
            const size_t raw_k = (tn.topw->ne[0] == 1 && ggml_n_dims(tn.topw) >= 2)
                ? static_cast<size_t>(tn.topw->ne[1])
                : static_cast<size_t>(tn.topw->ne[0]);
            const size_t k = std::min(ne, std::max<size_t>(1, raw_k));
            wbuf.resize(k);
            if (read_t(tn.topw, wbuf.data(), k * sizeof(float))) {
                for (size_t j = 0; j < k; ++j) {
                    std::fprintf(stderr, "%s%.6g", j ? "," : "", static_cast<double>(wbuf[j]));
                }
            }
        }
        std::fprintf(stderr, "],\"out_l2\":%.8g,\"out_max_abs\":%.8g}\n", std::sqrt(sum_sq), max_abs);
    }
    std::fflush(stderr);
}

} // namespace zwaan::native
