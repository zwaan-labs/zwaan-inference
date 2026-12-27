// Zwaan Z10-Final Wave 1.5 Per-Runner Mutable State & Host Input Builders.
// Zero llama.cpp dependencies (pure libggml + ZwaanBufferPool).

#include "zwaan_w4_dense.h"
#include "zwaan_sparse_indexer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace zwaan::native {

namespace {

constexpr int64_t kEngramDead = -1;

ggml_tensor * alloc_state_tensor_1d_or_2d(
        ggml_context *             ctx,
        ZwaanBufferPool &          pool,
        std::vector<BufferHandle>& handles,
        ggml_backend_buffer_type_t buft,
        BufferClass                cls,
        bool                       on_gpu,
        int64_t                    ne0,
        int64_t                    ne1,
        const char *               name,
        std::string &              err) {
    ggml_tensor * t = (ne1 <= 0)
        ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0)
        : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
    ggml_set_name(t, name);
    const size_t nbytes = ggml_backend_buft_get_alloc_size(buft, t);
    BufferHandle h = pool.acquire(cls, buft, nbytes, nullptr, !on_gpu, &err);
    if (!h.valid()) {
        return nullptr;
    }
    if (ggml_backend_tensor_alloc(h.buffer, t, h.base) != GGML_STATUS_SUCCESS) {
        pool.release(h);
        err = std::string("ggml_backend_tensor_alloc failed for ") + name;
        return nullptr;
    }
    std::vector<uint8_t> zeros(ggml_nbytes(t), 0u);
    ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
    handles.push_back(h);
    return t;
}

void zero_tensor(ggml_tensor * t) {
    if (!t || !t->buffer) { return; }
    std::vector<uint8_t> zeros(ggml_nbytes(t), 0u);
    ggml_backend_tensor_set(t, zeros.data(), 0, zeros.size());
}

void append_blob(std::vector<float> & dst, ggml_tensor * t) {
    if (!t || !t->buffer) { return; }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    const size_t off = dst.size();
    dst.resize(off + n);
    ggml_backend_tensor_get(t, dst.data() + off, 0, n * sizeof(float));
}

void restore_blob(const std::vector<float> & src, size_t & off, ggml_tensor * t) {
    if (!t || !t->buffer) { return; }
    const size_t n = static_cast<size_t>(ggml_nelements(t));
    if (off + n > src.size()) { return; }
    ggml_backend_tensor_set(t, src.data() + off, 0, n * sizeof(float));
    off += n;
}

} // namespace

bool Z10fW4RunnerState::init(
        const NativeWeightModel & model,
        ZwaanBufferPool &         pool,
        ggml_backend_dev_t        gpu_dev,
        ggml_backend_t            gpu_be,
        ggml_backend_t            cpu_be,
        int32_t                   n_ctx,
        int32_t                   n_seq_max,
        std::string &             err_out) {
    destroy(pool);
    const auto & arch = model.arch();
    const auto * w4 = model.w4_weights();
    if (!w4 || n_ctx <= 0 || n_seq_max <= 0) {
        err_out = "invalid Z10fW4RunnerState init parameters";
        return false;
    }

    is_granite_switch_ = (arch.kind == ArchKind::GraniteSwitch);
    // Keep W4 mutable sidecar state on CPU buffer when no GPU backend or for guaranteed
    // cross-backend safety with host KDA snapshots / zero VRAM OOM during small tests.
    (void) gpu_dev; (void) gpu_be;
    on_gpu_ = false;
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(cpu_be);
    BufferClass cls = BufferClass::ContextMutableHost;

    kv_cap_    = std::max<int32_t>(32, ((n_ctx + 31) / 32) * 32);
    n_seq_max_ = n_seq_max;
    has_kda_   = false;
    for (uint8_t f : w4->is_kda_layer) { if (f) { has_kda_ = true; break; } }

    const size_t n_tensors = static_cast<size_t>(arch.n_layers) * 8u + 8u;
    ggml_init_params gp{n_tensors * ggml_tensor_overhead() + 4096u, nullptr, true};
    ctx_ = ggml_init(gp);
    if (!ctx_) {
        err_out = "ggml_init failed for Z10fW4RunnerState";
        return false;
    }

    auto fail = [&](const std::string & msg) {
        err_out = msg;
        destroy(pool);
        return false;
    };

    layers_.assign(static_cast<size_t>(arch.n_layers), Z10fW4LayerState{});
    if (is_granite_switch_) {
        router_k_ = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, 1, kv_cap_, "gs_rk", err_out);
        router_v_ = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, 1, kv_cap_, "gs_rv", err_out);
        if (!router_k_ || !router_v_) { return fail(err_out); }
        const int64_t kv_dim = arch.n_head_kv * arch.head_dim_k;
        for (int64_t il = 0; il < arch.n_layers; ++il) {
            auto & ls = layers_[static_cast<size_t>(il)];
            std::string kn = "w4_k_" + std::to_string(il);
            std::string vn = "w4_v_" + std::to_string(il);
            ls.k_lat = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, kv_dim, kv_cap_, kn.c_str(), err_out);
            ls.v_lat = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, kv_dim, kv_cap_, vn.c_str(), err_out);
            if (!ls.k_lat || !ls.v_lat) { return fail(err_out); }
        }
    } else {
        const bool is_raw_mla = (arch.kind == ArchKind::DeepSeek4 || arch.kind == ArchKind::DeepSeek41);
        const bool is_gqa_msa = (arch.kind == ArchKind::MiniMaxM3);
        const int64_t n_rot   = arch.rope_dim;
        const int64_t hd_k    = is_gqa_msa ? arch.head_dim_k : w4->hd_k_mla;
        const int64_t hd_v    = is_gqa_msa ? arch.head_dim_v : w4->hd_v_mla;

        if (w4->idx_head_size > 0) {
            hadamard_idx_ = alloc_state_tensor_1d_or_2d(
                ctx_, pool, handles_, buft, cls, on_gpu_, w4->idx_head_size, w4->idx_head_size, "w4_had_idx", err_out);
            if (!hadamard_idx_) { return fail(err_out); }
            std::vector<float> hm(static_cast<size_t>(w4->idx_head_size * w4->idx_head_size));
            idx::fill_hadamard_matrix(w4->idx_head_size, hm.data());
            ggml_backend_tensor_set(hadamard_idx_, hm.data(), 0, hm.size() * sizeof(float));
        }

        for (int64_t il = 0; il < arch.n_layers; ++il) {
            const size_t i = static_cast<size_t>(il);
            auto & ls = layers_[i];
            const auto & wl = w4->layers[i];
            const int64_t hkv_l = arch.head_kv_at(il);
            const std::string si = std::to_string(il);

            if (w4->is_kda_layer[i]) {
                const int64_t dq = wl.wq ? wl.wq->ne[1] : 0;
                const int64_t dk = wl.wk ? wl.wk->ne[1] : dq;
                const int64_t dv = wl.wv ? wl.wv->ne[1] : dq;
                const int64_t nh_l = arch.head_at(il);
                const int64_t kda_hd = (nh_l > 0) ? (dq / nh_l) : hd_k;
                const int64_t ck = wl.kda_conv_q
                    ? std::min<int64_t>(wl.kda_conv_q->ne[0], wl.kda_conv_q->ne[1])
                    : 4;
                const int64_t hist = std::max<int64_t>(1, ck - 1);
                ls.conv_q = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, dq * hist, n_seq_max, ("w4_cq_" + si).c_str(), err_out);
                ls.conv_k = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, dk * hist, n_seq_max, ("w4_ck_" + si).c_str(), err_out);
                ls.conv_v = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, dv * hist, n_seq_max, ("w4_cv_" + si).c_str(), err_out);
                ls.ssm_s  = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, kda_hd * kda_hd * nh_l, n_seq_max, ("w4_ss_" + si).c_str(), err_out);
                if (!ls.conv_q || !ls.conv_k || !ls.conv_v || !ls.ssm_s) { return fail(err_out); }
            } else if (w4->kv_source_layer[i] < 0) {
                if (is_gqa_msa) {
                    ls.k_lat = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, hkv_l * hd_k, kv_cap_, ("w4_k_" + si).c_str(), err_out);
                    ls.v_lat = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, hkv_l * hd_v, kv_cap_, ("w4_v_" + si).c_str(), err_out);
                    if (!ls.k_lat || !ls.v_lat) { return fail(err_out); }
                } else if (is_raw_mla) {
                    ls.k_lat = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, hd_k, kv_cap_, ("w4_kv_" + si).c_str(), err_out);
                    if (!ls.k_lat) { return fail(err_out); }
                } else {
                    ls.k_lat = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, w4->kv_lora_rank + n_rot, kv_cap_, ("w4_mlak_" + si).c_str(), err_out);
                    if (!ls.k_lat) { return fail(err_out); }
                }
            }

            if (w4->is_indexer_full[i] && w4->idx_top_k > 0 && w4->idx_head_size > 0 && !is_gqa_msa) {
                ls.idx_k = alloc_state_tensor_1d_or_2d(ctx_, pool, handles_, buft, cls, on_gpu_, w4->idx_head_size, kv_cap_, ("w4_ik_" + si).c_str(), err_out);
                if (!ls.idx_k) { return fail(err_out); }
            }
        }
    }

    seqs_.assign(static_cast<size_t>(n_seq_max), Z10fW4SeqSlot{});
    seqs_[0].active = true;
    cell_seq_.assign(static_cast<size_t>(kv_cap_), -1);
    cell_pos_.assign(static_cast<size_t>(kv_cap_), -1);
    kda_snaps_.assign(static_cast<size_t>(n_seq_max), {});
    return true;
}

void Z10fW4RunnerState::destroy(ZwaanBufferPool & pool) {
    for (const auto & h : handles_) { pool.release(h); }
    handles_.clear();
    if (ctx_) { ggml_free(ctx_); ctx_ = nullptr; }
    layers_.clear();
    router_k_ = router_v_ = hadamard_idx_ = hadamard_attn_ = nullptr;
    seqs_.clear();
    cell_seq_.clear();
    cell_pos_.clear();
    kda_snaps_.clear();
}

void Z10fW4RunnerState::clear_all() {
    zero_tensor(router_k_);
    zero_tensor(router_v_);
    for (auto & ls : layers_) {
        zero_tensor(ls.k_lat);
        zero_tensor(ls.v_lat);
        zero_tensor(ls.comp_score);
        zero_tensor(ls.idx_k);
        zero_tensor(ls.conv_q);
        zero_tensor(ls.conv_k);
        zero_tensor(ls.conv_v);
        zero_tensor(ls.ssm_s);
    }
    for (size_t s = 0; s < seqs_.size(); ++s) {
        seqs_[s].tokens.clear();
        seqs_[s].positions.clear();
        seqs_[s].cells.clear();
        seqs_[s].n_used = 0;
        kda_snaps_[s].clear();
    }
    std::fill(cell_seq_.begin(), cell_seq_.end(), -1);
    std::fill(cell_pos_.begin(), cell_pos_.end(), -1);
}

bool Z10fW4RunnerState::create_seq(int32_t req_id, int32_t & out_id, std::string & err) {
    int32_t chosen = req_id;
    if (chosen < 0) {
        for (int32_t s = 0; s < n_seq_max_; ++s) {
            if (!seqs_[static_cast<size_t>(s)].active) { chosen = s; break; }
        }
    }
    if (chosen < 0 || chosen >= n_seq_max_) {
        err = "no free sequence slots";
        return false;
    }
    if (seqs_[static_cast<size_t>(chosen)].active) {
        err = "sequence id already active";
        return false;
    }
    seqs_[static_cast<size_t>(chosen)] = Z10fW4SeqSlot{};
    seqs_[static_cast<size_t>(chosen)].active = true;
    kda_snaps_[static_cast<size_t>(chosen)].clear();
    out_id = chosen;
    return true;
}

bool Z10fW4RunnerState::destroy_seq(int32_t seq_id, std::string & err) {
    if (seq_id < 0 || seq_id >= n_seq_max_ || !seqs_[static_cast<size_t>(seq_id)].active) {
        err = "invalid or inactive seq_id";
        return false;
    }
    for (int32_t c : seqs_[static_cast<size_t>(seq_id)].cells) {
        if (c >= 0 && c < kv_cap_) { cell_seq_[static_cast<size_t>(c)] = -1; cell_pos_[static_cast<size_t>(c)] = -1; }
    }
    seqs_[static_cast<size_t>(seq_id)] = Z10fW4SeqSlot{};
    kda_snaps_[static_cast<size_t>(seq_id)].clear();
    return true;
}

bool Z10fW4RunnerState::reset_seq(int32_t seq_id, std::string & err) {
    if (seq_id < 0 || seq_id >= n_seq_max_ || !seqs_[static_cast<size_t>(seq_id)].active) {
        err = "invalid or inactive seq_id";
        return false;
    }
    for (int32_t c : seqs_[static_cast<size_t>(seq_id)].cells) {
        if (c >= 0 && c < kv_cap_) { cell_seq_[static_cast<size_t>(c)] = -1; cell_pos_[static_cast<size_t>(c)] = -1; }
    }
    seqs_[static_cast<size_t>(seq_id)].tokens.clear();
    seqs_[static_cast<size_t>(seq_id)].positions.clear();
    seqs_[static_cast<size_t>(seq_id)].cells.clear();
    seqs_[static_cast<size_t>(seq_id)].n_used = 0;
    kda_snaps_[static_cast<size_t>(seq_id)].clear();
    if (has_kda_ && n_seq_max_ == 1) {
        for (auto & ls : layers_) {
            zero_tensor(ls.conv_q); zero_tensor(ls.conv_k); zero_tensor(ls.conv_v); zero_tensor(ls.ssm_s);
        }
    }
    return true;
}

bool Z10fW4RunnerState::is_seq_active(int32_t seq_id) const {
    return seq_id >= 0 && seq_id < n_seq_max_ && seqs_[static_cast<size_t>(seq_id)].active;
}

int32_t Z10fW4RunnerState::seq_n_used(int32_t seq_id) const {
    return is_seq_active(seq_id) ? seqs_[static_cast<size_t>(seq_id)].n_used : 0;
}

int32_t Z10fW4RunnerState::seq_pos_max(int32_t seq_id) const {
    if (!is_seq_active(seq_id) || seqs_[static_cast<size_t>(seq_id)].positions.empty()) { return -1; }
    int32_t mx = -1;
    for (int32_t p : seqs_[static_cast<size_t>(seq_id)].positions) { mx = std::max(mx, p); }
    return mx;
}

int32_t Z10fW4RunnerState::total_n_used() const {
    int32_t sum = 0;
    for (const auto & s : seqs_) { if (s.active) { sum += s.n_used; } }
    return sum;
}

bool Z10fW4RunnerState::prepare_batch(
        const int32_t *   tokens,
        const int32_t *   seq_ids,
        const int32_t *   positions,
        int32_t           n_tokens,
        Z10fW4BatchPlan & out_plan) {
    (void) tokens;
    out_plan = Z10fW4BatchPlan{};
    out_plan.seq_ids.resize(static_cast<size_t>(n_tokens));
    out_plan.positions.resize(static_cast<size_t>(n_tokens));
    out_plan.kv_idxs.resize(static_cast<size_t>(n_tokens));
    out_plan.prev_n_used.resize(static_cast<size_t>(n_seq_max_));
    for (int32_t s = 0; s < n_seq_max_; ++s) {
        out_plan.prev_n_used[static_cast<size_t>(s)] = seqs_[static_cast<size_t>(s)].n_used;
    }

    int32_t max_cell = 0;
    for (int32_t c = 0; c < kv_cap_; ++c) {
        if (cell_seq_[static_cast<size_t>(c)] >= 0) { max_cell = c + 1; }
    }

    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t s = seq_ids ? seq_ids[i] : 0;
        const int32_t p = positions[i];
        if (!is_seq_active(s) || p < 0 || p >= kv_cap_) {
            out_plan.error = "invalid seq_id or position out of context range";
            abort_batch(out_plan);
            return false;
        }
        out_plan.seq_ids[static_cast<size_t>(i)] = s;
        out_plan.positions[static_cast<size_t>(i)] = p;

        // Reuse existing cell on exact (seq_id, pos) overwrite; else allocate first free cell.
        int32_t found = -1;
        for (int32_t c = 0; c < kv_cap_; ++c) {
            if (cell_seq_[static_cast<size_t>(c)] == s && cell_pos_[static_cast<size_t>(c)] == p) {
                found = c; out_plan.is_overwrite = true; break;
            }
        }
        if (found < 0) {
            for (int32_t c = 0; c < kv_cap_; ++c) {
                if (cell_seq_[static_cast<size_t>(c)] < 0) { found = c; break; }
            }
            if (found < 0) {
                out_plan.error = "W4 KV cell capacity exhausted";
                abort_batch(out_plan);
                return false;
            }
            cell_seq_[static_cast<size_t>(found)] = s;
            cell_pos_[static_cast<size_t>(found)] = p;
            out_plan.added_cells.push_back(found);
        }
        out_plan.kv_idxs[static_cast<size_t>(i)] = static_cast<int64_t>(found);
        max_cell = std::max(max_cell, found + 1);
    }
    out_plan.active_kv_pad = std::max<int32_t>(1, max_cell);
    return true;
}

void Z10fW4RunnerState::commit_batch(const Z10fW4BatchPlan & plan, const int32_t * tokens) {
    for (size_t i = 0; i < plan.seq_ids.size(); ++i) {
        const int32_t s = plan.seq_ids[i];
        const int32_t p = plan.positions[i];
        const int32_t c = static_cast<int32_t>(plan.kv_idxs[i]);
        auto & slot = seqs_[static_cast<size_t>(s)];
        bool replaced = false;
        for (size_t j = 0; j < slot.positions.size(); ++j) {
            if (slot.positions[j] == p) {
                slot.tokens[j] = tokens[i];
                slot.cells[j]  = c;
                replaced = true;
                break;
            }
        }
        if (!replaced) {
            slot.tokens.push_back(tokens[i]);
            slot.positions.push_back(p);
            slot.cells.push_back(c);
            slot.n_used = static_cast<int32_t>(slot.positions.size());
        }
    }
    if (has_kda_) {
        for (int32_t s = 0; s < n_seq_max_; ++s) {
            if (seqs_[static_cast<size_t>(s)].active && seqs_[static_cast<size_t>(s)].n_used > 0) {
                save_kda_checkpoint(s, seq_pos_max(s) + 1);
            }
        }
    }
}

void Z10fW4RunnerState::abort_batch(const Z10fW4BatchPlan & plan) {
    for (int32_t c : plan.added_cells) {
        if (c >= 0 && c < kv_cap_) { cell_seq_[static_cast<size_t>(c)] = -1; cell_pos_[static_cast<size_t>(c)] = -1; }
    }
}

bool Z10fW4RunnerState::rollback_seq_range(int32_t seq_id, int32_t pos_min, int32_t pos_max, std::string & err) {
    if (!is_seq_active(seq_id) || pos_min < 0) {
        err = "invalid seq_id or negative pos_min";
        return false;
    }
    if (pos_max >= 0) {
        err = "interior range deletion unsupported on W4 state";
        return false;
    }
    if (has_kda_) {
        if (!restore_kda_checkpoint(seq_id, pos_min, err)) {
            return false;
        }
    }
    auto & slot = seqs_[static_cast<size_t>(seq_id)];
    std::vector<int32_t> nt, np, nc;
    for (size_t i = 0; i < slot.positions.size(); ++i) {
        if (slot.positions[i] < pos_min) {
            nt.push_back(slot.tokens[i]);
            np.push_back(slot.positions[i]);
            nc.push_back(slot.cells[i]);
        } else {
            const int32_t c = slot.cells[i];
            if (c >= 0 && c < kv_cap_) { cell_seq_[static_cast<size_t>(c)] = -1; cell_pos_[static_cast<size_t>(c)] = -1; }
        }
    }
    slot.tokens.swap(nt);
    slot.positions.swap(np);
    slot.cells.swap(nc);
    slot.n_used = static_cast<int32_t>(slot.positions.size());
    return true;
}

int32_t Z10fW4RunnerState::find_prev_token(int32_t seq_id, int32_t pos) const {
    if (!is_seq_active(seq_id) || pos < 0) { return -1; }
    const auto & slot = seqs_[static_cast<size_t>(seq_id)];
    for (size_t i = 0; i < slot.positions.size(); ++i) {
        if (slot.positions[i] == pos) { return slot.tokens[i]; }
    }
    return -1;
}

void Z10fW4RunnerState::fill_granite_switch_inputs(
        const Z10fW4Weights &  w4,
        const int32_t *        tokens,
        int32_t                n_tokens,
        std::vector<int32_t> & out_sub_tokens,
        std::vector<float> &   out_ksig,
        std::vector<float> &   out_vval,
        std::vector<float> &   out_q) const {
    out_sub_tokens.resize(static_cast<size_t>(n_tokens));
    out_ksig.resize(static_cast<size_t>(n_tokens));
    out_vval.resize(static_cast<size_t>(n_tokens));
    out_q.assign(static_cast<size_t>(n_tokens), 1.0f);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t tok = tokens[i];
        int32_t found = -1;
        for (size_t a = 0; a < w4.gs_activate_ids.size(); ++a) {
            if (w4.gs_activate_ids[a] == tok) { found = static_cast<int32_t>(a); break; }
        }
        if (found >= 0) {
            out_sub_tokens[static_cast<size_t>(i)] = w4.gs_substitute_ids[static_cast<size_t>(found)];
            out_ksig[static_cast<size_t>(i)]       = w4.gs_router_gain;
            out_vval[static_cast<size_t>(i)]       = static_cast<float>(found + 1);
        } else {
            out_sub_tokens[static_cast<size_t>(i)] = tok;
            out_ksig[static_cast<size_t>(i)]       = -w4.gs_router_gain;
            out_vval[static_cast<size_t>(i)]       = 0.0f;
        }
    }
}

void Z10fW4RunnerState::fill_engram_inputs(
        const Z10fW4Weights &  w4,
        int32_t                engram_idx,
        const int32_t *        tokens,
        const int32_t *        seq_ids,
        const int32_t *        positions,
        int32_t                n_tokens,
        std::vector<int32_t> & out_ids,
        std::vector<float> &   out_valid) const {
    const int64_t n_gram = w4.ple_ngram_size;
    const int64_t n_head = w4.ple_heads_per_ngram > 0 ? w4.ple_heads_per_ngram : 1;
    const int64_t n_cols = w4.ple_n_heads;
    out_ids.assign(static_cast<size_t>(n_tokens * n_cols), 0);
    out_valid.assign(static_cast<size_t>(n_tokens * n_cols), 0.0f);
    if (n_gram < 2 || n_cols <= 0 || w4.engram_token_map.empty()) { return; }

    const auto cid = [&](int32_t t) -> int64_t {
        return (t < 0 || t >= static_cast<int32_t>(w4.engram_token_map.size()))
            ? kEngramDead : w4.engram_token_map[static_cast<size_t>(t)];
    };
    const int64_t pad = w4.engram_token_map[static_cast<size_t>(w4.engram_pad_id)];
    const size_t m_off = static_cast<size_t>(engram_idx) * static_cast<size_t>(n_gram);
    const size_t c_off = static_cast<size_t>(engram_idx) * static_cast<size_t>(n_cols);
    std::vector<uint64_t> toks(static_cast<size_t>(n_gram));

    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t sid = seq_ids ? seq_ids[i] : 0;
        const int32_t pos = positions[i];
        int64_t c0 = cid(tokens[i]);
        const bool dead = (c0 == kEngramDead);
        toks[0] = static_cast<uint64_t>(dead ? pad : c0);
        for (int64_t s = 1; s < n_gram; ++s) {
            const int32_t target_p = pos - static_cast<int32_t>(s);
            int32_t pt = -1;
            if (target_p >= 0) {
                for (int32_t j = 0; j < n_tokens; ++j) {
                    if ((seq_ids ? seq_ids[j] : 0) == sid && positions[j] == target_p) { pt = tokens[j]; break; }
                }
                if (pt < 0) { pt = find_prev_token(sid, target_p); }
            }
            const int64_t cp = (target_p < 0) ? kEngramDead : cid(pt);
            toks[static_cast<size_t>(s)] = static_cast<uint64_t>(cp == kEngramDead ? pad : cp);
        }

        const uint64_t m0 = (m_off < w4.ple_layer_multipliers.size()) ? w4.ple_layer_multipliers[m_off] : 1315423911ULL;
        uint64_t rolling = toks[0] * m0;
        for (int64_t o = 1; o < n_gram; ++o) {
            const uint64_t mo = (m_off + static_cast<size_t>(o) < w4.ple_layer_multipliers.size())
                ? w4.ple_layer_multipliers[m_off + static_cast<size_t>(o)] : (0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(o));
            rolling ^= toks[static_cast<size_t>(o)] * mo;
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1) * n_head + h;
                if (col >= n_cols) { break; }
                const uint32_t prime = (c_off + static_cast<size_t>(col) < w4.ple_head_vocab_sizes.size() &&
                                        w4.ple_head_vocab_sizes[c_off + static_cast<size_t>(col)] > 0)
                    ? w4.ple_head_vocab_sizes[c_off + static_cast<size_t>(col)] : 1u;
                const uint32_t off = (c_off + static_cast<size_t>(col) < w4.ple_head_offsets.size())
                    ? w4.ple_head_offsets[c_off + static_cast<size_t>(col)] : 0u;
                out_ids[static_cast<size_t>(i * n_cols + col)]   = static_cast<int32_t>(rolling % prime + off);
                out_valid[static_cast<size_t>(i * n_cols + col)] = dead ? 0.0f : 1.0f;
            }
        }
    }
}

void Z10fW4RunnerState::save_kda_checkpoint(int32_t seq_id, int32_t pos_end) {
    if (!has_kda_ || seq_id < 0 || seq_id >= n_seq_max_) { return; }
    auto & snaps = kda_snaps_[static_cast<size_t>(seq_id)];
    for (auto & s : snaps) {
        if (s.pos_end == pos_end) {
            s.layer_blobs.clear();
            for (const auto & ls : layers_) {
                if (!ls.ssm_s) { continue; }
                std::vector<float> blob;
                append_blob(blob, ls.conv_q);
                append_blob(blob, ls.conv_k);
                append_blob(blob, ls.conv_v);
                append_blob(blob, ls.ssm_s);
                s.layer_blobs.push_back(std::move(blob));
            }
            return;
        }
    }
    KdaSnap snap{};
    snap.pos_end = pos_end;
    for (const auto & ls : layers_) {
        if (!ls.ssm_s) { continue; }
        std::vector<float> blob;
        append_blob(blob, ls.conv_q);
        append_blob(blob, ls.conv_k);
        append_blob(blob, ls.conv_v);
        append_blob(blob, ls.ssm_s);
        snap.layer_blobs.push_back(std::move(blob));
    }
    snaps.push_back(std::move(snap));
    if (snaps.size() > 32u) { snaps.erase(snaps.begin()); }
}

bool Z10fW4RunnerState::restore_kda_checkpoint(int32_t seq_id, int32_t pos_min, std::string & err) {
    if (pos_min == 0) {
        for (auto & ls : layers_) {
            if (!ls.ssm_s) { continue; }
            zero_tensor(ls.conv_q); zero_tensor(ls.conv_k); zero_tensor(ls.conv_v); zero_tensor(ls.ssm_s);
        }
        kda_snaps_[static_cast<size_t>(seq_id)].clear();
        return true;
    }
    auto & snaps = kda_snaps_[static_cast<size_t>(seq_id)];
    for (auto it = snaps.rbegin(); it != snaps.rend(); ++it) {
        if (it->pos_end == pos_min) {
            size_t bi = 0;
            for (auto & ls : layers_) {
                if (!ls.ssm_s) { continue; }
                if (bi >= it->layer_blobs.size()) { break; }
                size_t off = 0;
                restore_blob(it->layer_blobs[bi], off, ls.conv_q);
                restore_blob(it->layer_blobs[bi], off, ls.conv_k);
                restore_blob(it->layer_blobs[bi], off, ls.conv_v);
                restore_blob(it->layer_blobs[bi], off, ls.ssm_s);
                ++bi;
            }
            snaps.erase(it.base(), snaps.end());
            return true;
        }
    }
    err = "no KDA checkpoint found for rollback pos_min=" + std::to_string(pos_min);
    return false;
}

} // namespace zwaan::native
