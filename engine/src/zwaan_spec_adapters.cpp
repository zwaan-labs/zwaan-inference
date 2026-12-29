// Zwaan Speculative Drafter Adapters & Target Shared-KV Provider (S0-E2).
// Extracted from zwaan_spec_registry.cpp to keep both TUs well under the 1000L ceiling.
// Zero libllama / libgomp / libpython dependencies.

#include "zwaan_spec_framework.h"
#include "zwaan_spec_mtp.h"
#include "zwaan_qwen2_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace zwaan::native::spec {

namespace {

inline uint64_t a_elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

inline int64_t per_layer_or(const std::vector<int64_t> & v, int32_t il, int64_t fallback) {
    return (il >= 0 && static_cast<size_t>(il) < v.size()) ? v[static_cast<size_t>(il)] : fallback;
}

inline bool is_supported_shared_kv_dtype(ggml_type t) {
    return t == GGML_TYPE_F32 || t == GGML_TYPE_F16;
}

inline size_t shared_kv_elem_bytes(ggml_type t) {
    return (t == GGML_TYPE_F32) ? sizeof(float) : sizeof(ggml_fp16_t);
}

void unpack_kv_rows_to_f32(ggml_type t, const uint8_t * src, int32_t n_elems, int32_t n_rows, float * dst) {
    const size_t total = static_cast<size_t>(n_elems) * static_cast<size_t>(n_rows);
    if (total == 0) { return; }
    if (t == GGML_TYPE_F32) {
        std::memcpy(dst, src, total * sizeof(float));
        return;
    }
    const auto * h = reinterpret_cast<const ggml_fp16_t *>(src);
    for (size_t i = 0; i < total; ++i) {
        dst[i] = ggml_fp16_to_fp32(h[i]);
    }
}

bool copy_kv_rows_to_f32(
        ggml_tensor *          t,
        int32_t                phys_row,
        int32_t                n_rows,
        int32_t                n_elems,
        float *                dst,
        std::vector<uint8_t> & scratch) {
    if (!t || !t->buffer || n_rows <= 0 || n_elems <= 0 || !dst) { return false; }
    if (!is_supported_shared_kv_dtype(t->type)) { return false; }
    if (t->ne[0] != n_elems || phys_row < 0 || static_cast<int64_t>(phys_row) + n_rows > t->ne[1]) {
        return false;
    }
    const size_t row_bytes = static_cast<size_t>(n_elems) * shared_kv_elem_bytes(t->type);
    if (t->nb[1] < row_bytes) { return false; }
    const bool on_host = detail::tensor_on_host(t);
    const auto * base = on_host ? static_cast<const uint8_t *>(t->data) : nullptr;
    const bool contiguous_rows = (t->nb[1] == row_bytes);

    if (t->type == GGML_TYPE_F32) {
        if (contiguous_rows) {
            const size_t off = static_cast<size_t>(phys_row) * row_bytes;
            const size_t nb  = static_cast<size_t>(n_rows) * row_bytes;
            if (on_host) { std::memcpy(dst, base + off, nb); }
            else         { ggml_backend_tensor_get(t, dst, off, nb); }
            return true;
        }
        for (int32_t r = 0; r < n_rows; ++r) {
            const size_t off = static_cast<size_t>(phys_row + r) * t->nb[1];
            float * dr = dst + static_cast<size_t>(r) * static_cast<size_t>(n_elems);
            if (on_host) { std::memcpy(dr, base + off, row_bytes); }
            else         { ggml_backend_tensor_get(t, dr, off, row_bytes); }
        }
        return true;
    }

    if (contiguous_rows) {
        const size_t off = static_cast<size_t>(phys_row) * row_bytes;
        const size_t nb  = static_cast<size_t>(n_rows) * row_bytes;
        if (on_host) {
            unpack_kv_rows_to_f32(t->type, base + off, n_elems, n_rows, dst);
        } else {
            if (scratch.size() < nb) { scratch.resize(nb); }
            ggml_backend_tensor_get(t, scratch.data(), off, nb);
            unpack_kv_rows_to_f32(t->type, scratch.data(), n_elems, n_rows, dst);
        }
        return true;
    }
    if (scratch.size() < row_bytes) { scratch.resize(row_bytes); }
    for (int32_t r = 0; r < n_rows; ++r) {
        const size_t off = static_cast<size_t>(phys_row + r) * t->nb[1];
        float * dr = dst + static_cast<size_t>(r) * static_cast<size_t>(n_elems);
        if (on_host) {
            unpack_kv_rows_to_f32(t->type, base + off, n_elems, 1, dr);
        } else {
            ggml_backend_tensor_get(t, scratch.data(), off, row_bytes);
            unpack_kv_rows_to_f32(t->type, scratch.data(), n_elems, 1, dr);
        }
    }
    return true;
}

bool read_paged_target_shared_kv(
        const PagedKvCache &   pkv,
        int32_t                seq_id,
        bool                   is_swa,
        int32_t                expect_hkv,
        int32_t                expect_hd,
        std::vector<float> &   k_out,
        std::vector<float> &   v_out,
        std::vector<uint8_t> & scratch,
        SharedKvLayerView &    out) {
    if (!pkv.is_allocated()) { return false; }
    const auto & pcfg = pkv.config();
    const int32_t n_layers = static_cast<int32_t>(pcfg.n_layers);
    // Match upstream llama.cpp (llama-model.cpp:3564-3572): SWA borrows n_layer-2, global borrows n_layer-1.
    const int32_t raw_tgt = is_swa ? (n_layers - 2) : (n_layers - 1);
    if (raw_tgt < 0 || raw_tgt >= n_layers) { return false; }
    const int32_t src = pkv.kv_source_at(raw_tgt);
    const int32_t eff_tgt = (src >= 0) ? src : raw_tgt;
    if (eff_tgt < 0 || eff_tgt >= n_layers || pkv.is_latent_layer(eff_tgt)) { return false; }

    const int64_t thkv = per_layer_or(pcfg.n_head_kv_per_layer, eff_tgt, pcfg.n_head_kv);
    const int64_t thdk = per_layer_or(pcfg.head_dim_k_per_layer, eff_tgt, pcfg.head_dim_k);
    const int64_t thdv = per_layer_or(pcfg.head_dim_v_per_layer, eff_tgt, pcfg.head_dim_v);
    if (thkv != expect_hkv || thdk != expect_hd || thdv != expect_hd) { return false; }

    const ggml_type tk = pkv.type_k_at(eff_tgt);
    const ggml_type tv = pkv.type_v_at(eff_tgt);
    if (!is_supported_shared_kv_dtype(tk) || !is_supported_shared_kv_dtype(tv)) { return false; }

    const int32_t n_elems = expect_hkv * expect_hd;
    if (pkv.k_row_bytes_at(eff_tgt) != static_cast<size_t>(n_elems) * shared_kv_elem_bytes(tk) ||
        pkv.v_row_bytes_at(eff_tgt) != static_cast<size_t>(n_elems) * shared_kv_elem_bytes(tv)) {
        return false;
    }
    const int32_t n_used = pkv.seq_n_used(seq_id);
    const uint32_t bs = pkv.block_size();
    if (n_used <= 0 || bs == 0u) { return false; }

    const uint32_t evicted = pkv.seq_swa_evicted_blocks(seq_id);
    const auto handles = pkv.seq_block_handles(seq_id);
    const size_t total_elems = static_cast<size_t>(n_used) * static_cast<size_t>(n_elems);
    k_out.assign(total_elems, 0.0f);
    v_out.assign(total_elems, 0.0f);

    const size_t k_rb = pkv.k_row_bytes_at(eff_tgt);
    const size_t v_rb = pkv.v_row_bytes_at(eff_tgt);
    int32_t max_written_end = static_cast<int32_t>(evicted * bs);
    for (size_t lb = 0; lb < handles.size(); ++lb) {
        const int32_t lpos = static_cast<int32_t>((evicted + static_cast<uint32_t>(lb)) * bs);
        if (lpos >= n_used) { break; }
        PagedBlockInfo bi{};
        if (pkv.inspect_block(handles[lb], bi) != PagedKvStatus::Ok || bi.migration_active) {
            return false;
        }
        const int32_t rows = std::min<int32_t>(
            static_cast<int32_t>(std::min<uint32_t>(bi.valid_tokens, bs)), n_used - lpos);
        if (rows <= 0) { return false; }
        // copy_block_{k,v}_to_host locks PagedKvCache::mu_ and uses ggml_backend_tensor_get on GPU tiers.
        if (!pkv.copy_block_k_to_host(handles[lb], eff_tgt, scratch) ||
            scratch.size() < static_cast<size_t>(rows) * k_rb) {
            return false;
        }
        unpack_kv_rows_to_f32(tk, scratch.data(), n_elems, rows, k_out.data() + static_cast<size_t>(lpos) * n_elems);
        if (!pkv.copy_block_v_to_host(handles[lb], eff_tgt, scratch) ||
            scratch.size() < static_cast<size_t>(rows) * v_rb) {
            return false;
        }
        unpack_kv_rows_to_f32(tv, scratch.data(), n_elems, rows, v_out.data() + static_cast<size_t>(lpos) * n_elems);
        max_written_end = std::max(max_written_end, lpos + rows);
    }
    if (max_written_end != n_used) { return false; }
    out = {k_out.data(), v_out.data(), n_used, expect_hkv, expect_hd};
    return true;
}

bool read_contig_target_shared_kv(
        const NativeKvCache &  kv,
        int32_t                seq_id,
        bool                   is_swa,
        int32_t                expect_hkv,
        int32_t                expect_hd,
        std::vector<float> &   k_out,
        std::vector<float> &   v_out,
        std::vector<uint8_t> & scratch,
        SharedKvLayerView &    out) {
    if (!kv.is_allocated()) { return false; }
    const int32_t n_layers = static_cast<int32_t>(kv.view().n_layers);
    const int32_t raw_tgt = is_swa ? (n_layers - 2) : (n_layers - 1);
    if (raw_tgt < 0 || raw_tgt >= n_layers) { return false; }
    const int32_t src = kv.kv_source_at(raw_tgt);
    const int32_t eff_tgt = (src >= 0) ? src : raw_tgt;
    if (eff_tgt < 0 || eff_tgt >= n_layers) { return false; }

    if (kv.n_head_kv_at(eff_tgt) != expect_hkv ||
        kv.head_dim_k_at(eff_tgt) != expect_hd ||
        kv.head_dim_v_at(eff_tgt) != expect_hd) {
        return false;
    }
    if (!is_supported_shared_kv_dtype(kv.type_k_at(eff_tgt)) ||
        !is_supported_shared_kv_dtype(kv.type_v_at(eff_tgt))) {
        return false;
    }
    ggml_tensor * kt = kv.k_layer(eff_tgt);
    ggml_tensor * vt = kv.v_layer(eff_tgt);
    if (!kt || !vt || !kt->buffer || !vt->buffer) { return false; }

    const int32_t n_elems = expect_hkv * expect_hd;
    const int32_t n_used = kv.seq_n_used(seq_id);
    if (n_used <= 0 || n_elems <= 0) { return false; }
    const int32_t cap = kv.layer_kv_capacity(eff_tgt);
    const size_t total_elems = static_cast<size_t>(n_used) * static_cast<size_t>(n_elems);
    k_out.assign(total_elems, 0.0f);
    v_out.assign(total_elems, 0.0f);

    if (kv.layer_is_swa_ring(eff_tgt)) {
        if (seq_id != 0) { return false; }
        const int32_t min_retained = std::max<int32_t>(0, n_used - cap);
        int32_t seen = 0;
        for (int32_t c = 0; c < cap; ++c) {
            const int32_t p = kv.swa_cell_pos(c);
            if (p < min_retained || p >= n_used) { continue; }
            if (!copy_kv_rows_to_f32(kt, c, 1, n_elems, k_out.data() + static_cast<size_t>(p) * n_elems, scratch) ||
                !copy_kv_rows_to_f32(vt, c, 1, n_elems, v_out.data() + static_cast<size_t>(p) * n_elems, scratch)) {
                return false;
            }
            seen++;
        }
        if (seen != (n_used - min_retained)) { return false; }
        out = {k_out.data(), v_out.data(), n_used, expect_hkv, expect_hd};
        return true;
    }

    const int32_t kv_pad = kv.kv_size_padded();
    bool all_contig = true;
    int32_t seen = 0;
    for (int32_t c = 0; c < kv_pad && seen < n_used; ++c) {
        if (kv.cell_seq_id(c) != seq_id) { continue; }
        const int32_t p = kv.cell_pos(c);
        if (p < 0 || p >= n_used) { continue; }
        if (c != p) { all_contig = false; }
        seen++;
    }
    if (seen != n_used) { return false; }
    if (all_contig) {
        if (!copy_kv_rows_to_f32(kt, 0, n_used, n_elems, k_out.data(), scratch) ||
            !copy_kv_rows_to_f32(vt, 0, n_used, n_elems, v_out.data(), scratch)) {
            return false;
        }
    } else {
        for (int32_t c = 0; c < kv_pad; ++c) {
            if (kv.cell_seq_id(c) != seq_id) { continue; }
            const int32_t p = kv.cell_pos(c);
            if (p < 0 || p >= n_used) { continue; }
            if (!copy_kv_rows_to_f32(kt, c, 1, n_elems, k_out.data() + static_cast<size_t>(p) * n_elems, scratch) ||
                !copy_kv_rows_to_f32(vt, c, 1, n_elems, v_out.data() + static_cast<size_t>(p) * n_elems, scratch)) {
                return false;
            }
        }
    }
    out = {k_out.data(), v_out.data(), n_used, expect_hkv, expect_hd};
    return true;
}

class SidecarDrafter final : public ISpecDrafter {
public:
    SidecarDrafter(std::unique_ptr<SpecDraftRunner> runner, const Qwen2Runner * target_runner)
        : runner_(std::move(runner)), target_runner_(target_runner) {
        const auto & info = runner_->info();
        caps_.method = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? SpecMethodId::Eagle3 : SpecMethodId::Gemma4Assistant;
        caps_.tap_kind = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? SpecTapKind::LayerOut : SpecTapKind::ResultNorm;
        caps_.device_affinity           = runner_->using_gpu() ? SpecDeviceAffinity::Gpu : SpecDeviceAffinity::Cpu;
        caps_.requires_hidden_capture   = true;
        caps_.supports_recurrent_target = true;
        caps_.requires_own_kv           = true;
        caps_.has_d2t                   = info.has_d2t;
        caps_.parallel_block_size       = 1;
        if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
            caps_.tap_layer_ids.clear();
            for (int32_t i = 0; i < info.n_extract_layers; ++i) {
                caps_.tap_layer_ids.push_back(resolve_layer_inp_tap_id(info.extract_layers[i]));
            }
        } else {
            caps_.tap_layer_ids = {-1};
        }
        caps_.estimated_weight_bytes  = info.weight_bytes;
        caps_.estimated_kv_bytes      = info.kv_bytes;
        caps_.estimated_scratch_bytes = static_cast<uint64_t>(std::max(1, info.n_embd)) * 64u * sizeof(float);
        caps_.admitted                = true;

        bool any_shared = false;
        for (uint8_t own : info.layer_has_own_kv) {
            if (own == 0u) { any_shared = true; break; }
        }
        is_mem_shared_ = (info.arch == ZWAAN_SPEC_ARCH_GEMMA4_ASSISTANT) && any_shared;
        if (is_mem_shared_ && target_runner_) {
            kv_provider_.fn   = &SidecarDrafter::shared_kv_cb;
            kv_provider_.user = this;
        }
        const size_t n_seq = static_cast<size_t>(std::max<int32_t>(1, runner_->config().n_seq_max));
        eagle3_seqs_.resize(n_seq);
        g4_last_h_.resize(n_seq);
    }

    const SpecCapabilities & capabilities() const override { return caps_; }

    SpecAdmissionResult admit(
            const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot & host_mem,
            size_t free_vram, size_t total_vram) const override {
        return check_draft_budget_admission(caps_, runner_->config().max_draft_vram_bytes, 0,
                                            host_mem, free_vram, total_vram);
    }

    SpecStatus on_target_commit(
            int32_t seq_id, const int32_t * tokens, const int32_t * positions, size_t n_tokens,
            const float * target_hidden, size_t width, std::string & err_out) override {
        if (!tokens || !positions || !target_hidden || n_tokens == 0) {
            return SpecStatus::Ok;
        }
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= eagle3_seqs_.size()) {
            err_out = "invalid seq_id in SidecarDrafter::on_target_commit";
            return SpecStatus::InvalidArgument;
        }
        active_seq_id_ = seq_id;
        const auto & info = runner_->info();
        const size_t gw = (info.arch == ZWAAN_SPEC_ARCH_EAGLE3)
            ? static_cast<size_t>(info.n_embd) : static_cast<size_t>(info.n_embd_target);
        g_last_.resize(n_tokens * gw);
        SpecStatus st = runner_->encode_features(seq_id, target_hidden, n_tokens, width, g_last_.data(), g_last_.size(), err_out);
        if (st != SpecStatus::Ok) { return st; }

        if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
            if (positions[0] < 0) {
                err_out = "EAGLE-3 negative position in on_target_commit";
                return SpecStatus::InvalidArgument;
            }
            for (size_t k = 1; k < n_tokens; ++k) {
                if (positions[k] != positions[k - 1] + 1) {
                    err_out = "EAGLE-3 non-contiguous positions in on_target_commit";
                    return SpecStatus::InvalidArgument;
                }
            }
            auto & est = eagle3_seqs_[static_cast<size_t>(seq_id)];
            // Match upstream llama.cpp (common/speculative.cpp:738-937) shifted pairing (token[P+1], g[P]).
            if (positions[0] == 0) {
                st = runner_->reset_seq(seq_id, err_out);
                if (st != SpecStatus::Ok) { return st; }
                est = {};
                if (n_tokens > 1) {
                    const size_t np = n_tokens - 1u;
                    std::vector<int32_t> pair_toks(np);
                    std::vector<int32_t> pair_pos(np);
                    std::vector<float>   pair_g(np * gw);
                    for (size_t k = 0; k < np; ++k) {
                        pair_toks[k] = tokens[k + 1u];
                        pair_pos[k]  = positions[k];
                        std::memcpy(pair_g.data() + k * gw, g_last_.data() + k * gw, gw * sizeof(float));
                    }
                    st = runner_->draft_step(seq_id, pair_toks.data(), pair_pos.data(), np,
                                             pair_g.data(), pair_g.size(), nullptr, 0, nullptr, 0, err_out, nullptr);
                    if (st != SpecStatus::Ok) { return st; }
                    est.kv_committed = pair_pos.back() + 1;
                }
            } else {
                if (!est.has_pending || est.pending_pos + 1 != positions[0] || est.pending_g.size() != gw) {
                    est.has_pending = false;
                    est.pending_pos = -1;
                    est.pending_g.clear();
                    err_out = "EAGLE-3 pending hidden boundary missing or misaligned";
                    return SpecStatus::Unsupported;
                }
                st = runner_->rollback_seq(seq_id, est.pending_pos, nullptr, err_out);
                if (st != SpecStatus::Ok) { return st; }
                std::vector<int32_t> pair_toks(n_tokens);
                std::vector<int32_t> pair_pos(n_tokens);
                std::vector<float>   pair_g(n_tokens * gw);
                // Bridge pair 0: (tokens[0], pending_pos, pending_g).
                pair_toks[0] = tokens[0];
                pair_pos[0]  = est.pending_pos;
                std::memcpy(pair_g.data(), est.pending_g.data(), gw * sizeof(float));
                for (size_t k = 1; k < n_tokens; ++k) {
                    pair_toks[k] = tokens[k];
                    pair_pos[k]  = positions[k - 1u];
                    std::memcpy(pair_g.data() + k * gw, g_last_.data() + (k - 1u) * gw, gw * sizeof(float));
                }
                st = runner_->draft_step(seq_id, pair_toks.data(), pair_pos.data(), n_tokens,
                                         pair_g.data(), pair_g.size(), nullptr, 0, nullptr, 0, err_out, nullptr);
                if (st != SpecStatus::Ok) { return st; }
                est.kv_committed = pair_pos.back() + 1;
            }
            est.has_pending = true;
            est.pending_pos = positions[n_tokens - 1u];
            est.pending_g.assign(g_last_.end() - static_cast<std::ptrdiff_t>(gw), g_last_.end());
            return SpecStatus::Ok;
        }

        auto & last_h = g4_last_h_[static_cast<size_t>(seq_id)];
        // Upstream llama.cpp (common/speculative.cpp:2129-2130): shared-KV assistants skip catch-up decode.
        if (is_mem_shared_) {
            last_h.assign(g_last_.end() - static_cast<std::ptrdiff_t>(gw), g_last_.end());
            return SpecStatus::Ok;
        }
        const size_t out_v = info.has_d2t ? static_cast<size_t>(info.n_vocab) : static_cast<size_t>(info.n_draft_vocab);
        std::vector<float> lg(out_v * n_tokens);
        std::vector<float> hnext(gw * n_tokens);
        st = runner_->draft_step(seq_id, tokens, positions, n_tokens, g_last_.data(), g_last_.size(),
                                 lg.data(), lg.size(), hnext.data(), hnext.size(), err_out, nullptr);
        if (st == SpecStatus::Ok) {
            last_h.assign(hnext.end() - static_cast<std::ptrdiff_t>(hnext.size() / n_tokens), hnext.end());
        }
        return st;
    }

    SpecStatus propose(
            int32_t seq_id, const std::vector<int32_t> &, int32_t next_tok, int32_t cur_pos,
            size_t max_k, std::vector<int32_t> & out_draft, std::string & err_out) override {
        const auto t0 = std::chrono::steady_clock::now();
        out_draft.clear();
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= eagle3_seqs_.size()) {
            err_out = "invalid seq_id in SidecarDrafter::propose";
            return SpecStatus::InvalidArgument;
        }
        if (max_k == 0) {
            last_draft_us_ = a_elapsed_us(t0, std::chrono::steady_clock::now());
            return SpecStatus::Ok;
        }
        active_seq_id_ = seq_id;
        const auto & info = runner_->info();
        const size_t out_v = info.has_d2t ? static_cast<size_t>(info.n_vocab) : static_cast<size_t>(info.n_draft_vocab);
        auto pick_best = [&](const std::vector<float> & lg) -> int32_t {
            int32_t best = -1;
            float best_v = -INFINITY;
            for (size_t v = 0; v < out_v; ++v) {
                if (std::isfinite(lg[v]) && (best < 0 || lg[v] > best_v)) {
                    best = static_cast<int32_t>(v);
                    best_v = lg[v];
                }
            }
            return best;
        };

        if (info.arch == ZWAAN_SPEC_ARCH_EAGLE3) {
            const auto & est = eagle3_seqs_[static_cast<size_t>(seq_id)];
            if (!est.has_pending || est.pending_g.size() != static_cast<size_t>(info.n_embd) || est.pending_pos < 0) {
                last_draft_us_ = a_elapsed_us(t0, std::chrono::steady_clock::now());
                return SpecStatus::Ok;
            }
            if (est.pending_pos + 1 != cur_pos) {
                err_out = "EAGLE-3 cur_pos desynced from pending hidden boundary";
                return SpecStatus::Unsupported;
            }
            SpecStatus rbst = runner_->rollback_seq(seq_id, est.pending_pos, nullptr, err_out);
            if (rbst != SpecStatus::Ok) { return rbst; }
            std::vector<float> lg(out_v);
            std::vector<float> hcur = est.pending_g;
            std::vector<float> hnext(est.pending_g.size());
            int32_t tok = next_tok;
            for (size_t i = 0; i < max_k; ++i) {
                const int32_t pos = est.pending_pos + static_cast<int32_t>(i);
                if (pos < 0 || pos >= runner_->config().n_ctx) { break; }
                SpecStatus st = runner_->draft_step(
                    seq_id, &tok, &pos, 1u, hcur.data(), hcur.size(),
                    lg.data(), lg.size(), hnext.data(), hnext.size(), err_out, nullptr);
                if (st != SpecStatus::Ok) {
                    out_draft.clear();
                    std::string ignored;
                    (void)runner_->rollback_seq(seq_id, est.pending_pos, nullptr, ignored);
                    return st;
                }
                const int32_t best = pick_best(lg);
                if (best < 0) { break; }
                out_draft.push_back(best);
                tok = best;
                hcur.swap(hnext);
            }
            last_draft_us_ = a_elapsed_us(t0, std::chrono::steady_clock::now());
            return SpecStatus::Ok;
        }

        const auto & last_h = g4_last_h_[static_cast<size_t>(seq_id)];
        if (last_h.empty() || (is_mem_shared_ && cur_pos <= 0)) {
            last_draft_us_ = a_elapsed_us(t0, std::chrono::steady_clock::now());
            return SpecStatus::Ok;
        }
        const SharedKvProvider * kvp = (is_mem_shared_ && kv_provider_.fn) ? &kv_provider_ : nullptr;
        std::vector<float> lg(out_v);
        std::vector<float> hcur = last_h;
        std::vector<float> hnext(last_h.size());
        int32_t tok = next_tok;
        for (size_t i = 0; i < max_k; ++i) {
            // Shared-KV Gemma 4 assistant reuses the last cached target position (common/speculative.cpp:2278,2378).
            const int32_t pos = is_mem_shared_ ? (cur_pos - 1) : (cur_pos + static_cast<int32_t>(i));
            if (pos < 0 || pos >= runner_->config().n_ctx) { break; }
            SpecStatus st = runner_->draft_step(
                seq_id, &tok, &pos, 1u, hcur.data(), hcur.size(),
                lg.data(), lg.size(), hnext.data(), hnext.size(), err_out, kvp);
            if (st != SpecStatus::Ok) { return st; }
            const int32_t best = pick_best(lg);
            if (best < 0) { break; }
            out_draft.push_back(best);
            tok = best;
            hcur.swap(hnext);
        }
        last_draft_us_ = a_elapsed_us(t0, std::chrono::steady_clock::now());
        return SpecStatus::Ok;
    }

    SpecStatus rollback(int32_t seq_id, int32_t n_past, std::string & err_out) override {
        if (seq_id < 0 || static_cast<size_t>(seq_id) >= eagle3_seqs_.size() || n_past < 0) {
            err_out = "invalid args in SidecarDrafter::rollback";
            return SpecStatus::InvalidArgument;
        }
        if (runner_->info().arch == ZWAAN_SPEC_ARCH_EAGLE3) {
            auto & est = eagle3_seqs_[static_cast<size_t>(seq_id)];
            const int32_t kv_cut = (est.has_pending && est.pending_pos >= 0)
                ? std::min(n_past, est.pending_pos) : n_past;
            SpecStatus st = runner_->rollback_seq(seq_id, kv_cut, nullptr, err_out);
            if (st != SpecStatus::Ok) { return st; }
            if (est.has_pending && n_past <= est.pending_pos) {
                est.has_pending = false;
                est.pending_pos = -1;
                est.pending_g.clear();
            }
            est.kv_committed = std::min(est.kv_committed, kv_cut);
            return SpecStatus::Ok;
        }
        return runner_->rollback_seq(seq_id, n_past, nullptr, err_out);
    }

    void reset_seq(int32_t seq_id) override {
        std::string ignored;
        runner_->reset_seq(seq_id, ignored);
        if (seq_id == -1) {
            for (auto & s : eagle3_seqs_) { s = {}; }
            for (auto & h : g4_last_h_) { h.clear(); }
        } else if (seq_id >= 0 && static_cast<size_t>(seq_id) < eagle3_seqs_.size()) {
            eagle3_seqs_[static_cast<size_t>(seq_id)] = {};
            g4_last_h_[static_cast<size_t>(seq_id)].clear();
        }
    }

    uint64_t last_draft_us() const override { return last_draft_us_; }
    BufferPoolStats pool_stats() const override { return runner_->pool_stats(); }

private:
    static bool shared_kv_cb(void * user, int32_t layer_idx, SharedKvLayerView & out) {
        auto * self = static_cast<SidecarDrafter *>(user);
        if (!self || !self->target_runner_ || self->target_runner_->is_invalid() ||
            !self->target_runner_->is_seq_active(self->active_seq_id_)) {
            return false;
        }
        const auto & info = self->runner_->info();
        if (layer_idx < 0 || layer_idx >= info.n_layers ||
            static_cast<size_t>(layer_idx) >= info.is_swa_layer.size() ||
            static_cast<size_t>(layer_idx) >= info.layer_head_dims.size()) {
            return false;
        }
        const bool is_swa = (info.is_swa_layer[static_cast<size_t>(layer_idx)] != 0);
        const int32_t hd = info.layer_head_dims[static_cast<size_t>(layer_idx)];
        if (self->target_runner_->uses_paged_kv()) {
            return read_paged_target_shared_kv(
                self->target_runner_->paged_kv_cache(), self->active_seq_id_,
                is_swa, info.n_head_kv, hd,
                self->shared_k_buf_, self->shared_v_buf_, self->kv_scratch_, out);
        }
        return read_contig_target_shared_kv(
            self->target_runner_->kv_cache(), self->active_seq_id_,
            is_swa, info.n_head_kv, hd,
            self->shared_k_buf_, self->shared_v_buf_, self->kv_scratch_, out);
    }

    struct Eagle3SeqState {
        bool               has_pending  = false;
        int32_t            pending_pos  = -1;
        std::vector<float> pending_g;
        int32_t            kv_committed = 0;
    };

    std::unique_ptr<SpecDraftRunner> runner_;
    const Qwen2Runner *              target_runner_ = nullptr;
    SpecCapabilities                 caps_{};
    bool                             is_mem_shared_ = false;
    int32_t                          active_seq_id_ = 0;
    SharedKvProvider                 kv_provider_{};
    std::vector<float>               shared_k_buf_;
    std::vector<float>               shared_v_buf_;
    std::vector<uint8_t>             kv_scratch_;
    std::vector<float>               g_last_;
    std::vector<Eagle3SeqState>      eagle3_seqs_;
    std::vector<std::vector<float>>  g4_last_h_;
    uint64_t                         last_draft_us_ = 0;
};

class NativeMtpDrafter final : public ISpecDrafter {
public:
    NativeMtpDrafter() = default;

    static SpecStatus create(
            const NativeGgufModel &         gguf,
            const ModelArchDesc &           trunk_arch,
            const MtpConfig &               cfg,
            std::unique_ptr<ISpecDrafter> & out_drafter,
            std::string &                   err_out) {
        out_drafter.reset();
        auto d = std::make_unique<NativeMtpDrafter>();
        const MtpStatus mst = NativeMtpExecutor::load(gguf, trunk_arch, cfg, d->pool_, d->exec_, err_out);
        if (mst != MtpStatus::Ok || !d->exec_) {
            switch (mst) {
                case MtpStatus::InvalidArgument:   return SpecStatus::InvalidArgument;
                case MtpStatus::Unsupported:       return SpecStatus::Unsupported;
                case MtpStatus::AdmissionRejected: return SpecStatus::AdmissionRejected;
                case MtpStatus::OutOfMemory:       return SpecStatus::OutOfMemory;
                default:                           return SpecStatus::InternalError;
            }
        }
        const auto & info = d->exec_->info();
        const bool is_hc = (info.layout_kind == MtpLayoutKind::Qwen4HyperConn);
        d->expected_h_dim_ = is_hc ? (info.n_embd * info.hc_count) : info.n_embd;
        d->caps_.method                    = SpecMethodId::NativeMtp;
        d->caps_.tap_kind                  = is_hc ? SpecTapKind::HyperConnResidual : SpecTapKind::PreNormFinal;
        d->caps_.device_affinity           = SpecDeviceAffinity::Cpu;
        d->caps_.requires_hidden_capture   = true;
        d->caps_.supports_recurrent_target = true;
        d->caps_.requires_own_kv           = true;
        d->caps_.parallel_block_size       = 1;
        d->caps_.tap_layer_ids = {static_cast<int32_t>(
            is_hc ? Qwen2Runner::HiddenTapId::HyperConnResidual : Qwen2Runner::HiddenTapId::PreNormFinal)};
        d->caps_.estimated_weight_bytes  = 0;
        d->caps_.estimated_kv_bytes      = info.kv_bytes;
        d->caps_.estimated_scratch_bytes = info.scratch_pool_bytes;
        d->caps_.admitted                = true;
        out_drafter = std::move(d);
        return SpecStatus::Ok;
    }

    const SpecCapabilities & capabilities() const override { return caps_; }

    SpecAdmissionResult admit(
            const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot & host_mem,
            size_t free_vram, size_t total_vram) const override {
        return check_draft_budget_admission(
            caps_, 0, static_cast<size_t>(exec_->config().max_mtp_ram_bytes),
            host_mem, free_vram, total_vram);
    }

    SpecStatus on_target_commit(
            int32_t, const int32_t *, const int32_t *, size_t n_tokens,
            const float * target_hidden, size_t width, std::string & err_out) override {
        if (!target_hidden || n_tokens == 0) { return SpecStatus::Ok; }
        if (expected_h_dim_ <= 0 || width != static_cast<size_t>(expected_h_dim_)) {
            err_out = "NativeMtpDrafter target_hidden width mismatch";
            return SpecStatus::InvalidArgument;
        }
        const float * last_row = target_hidden + (n_tokens - 1u) * width;
        last_h_.assign(last_row, last_row + width);
        return SpecStatus::Ok;
    }

    SpecStatus propose(
            int32_t seq_id, const std::vector<int32_t> &, int32_t next_tok, int32_t cur_pos,
            size_t max_k, std::vector<int32_t> & out_draft, std::string & err_out) override {
        out_draft.clear();
        if (last_h_.empty() || max_k == 0) {
            last_draft_us_ = 0;
            return SpecStatus::Ok;
        }
        const MtpStatus mst = exec_->draft_chain(
            seq_id, next_tok, cur_pos, last_h_.data(), static_cast<int32_t>(last_h_.size()),
            static_cast<int32_t>(max_k), out_draft, err_out);
        last_draft_us_ = exec_->info().last_draft_us;
        if (mst != MtpStatus::Ok) {
            out_draft.clear();
            return (mst == MtpStatus::InvalidArgument) ? SpecStatus::InvalidArgument : SpecStatus::InternalError;
        }
        return SpecStatus::Ok;
    }

    SpecStatus rollback(int32_t seq_id, int32_t n_past, std::string &) override {
        return (exec_->rollback_seq(seq_id, n_past) == MtpStatus::Ok)
            ? SpecStatus::Ok : SpecStatus::InvalidArgument;
    }

    void reset_seq(int32_t seq_id) override {
        if (exec_) { exec_->reset_seq(seq_id); }
        last_h_.clear();
    }

    uint64_t last_draft_us() const override { return last_draft_us_; }
    BufferPoolStats pool_stats() const override { return pool_.stats(); }

private:
    ZwaanBufferPool                    pool_{0}; // strictly outlives exec_
    std::unique_ptr<NativeMtpExecutor> exec_;
    SpecCapabilities                   caps_{};
    int32_t                            expected_h_dim_ = 0;
    std::vector<float>                 last_h_;
    uint64_t                           last_draft_us_ = 0;
};

} // namespace

std::unique_ptr<ISpecDrafter> make_sidecar_drafter(std::unique_ptr<SpecDraftRunner> runner) {
    return std::make_unique<SidecarDrafter>(std::move(runner), nullptr);
}

std::unique_ptr<ISpecDrafter> make_sidecar_drafter_with_target(
        std::unique_ptr<SpecDraftRunner> runner,
        const Qwen2Runner *              target_runner) {
    return std::make_unique<SidecarDrafter>(std::move(runner), target_runner);
}

SpecStatus make_native_mtp_drafter(
        const NativeGgufModel &         gguf,
        const ModelArchDesc &           trunk_arch,
        const MtpConfig &               cfg,
        std::unique_ptr<ISpecDrafter> & out_drafter,
        std::string &                   err_out) {
    return NativeMtpDrafter::create(gguf, trunk_arch, cfg, out_drafter, err_out);
}

} // namespace zwaan::native::spec
