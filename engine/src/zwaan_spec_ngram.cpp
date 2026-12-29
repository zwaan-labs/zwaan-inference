// Zwaan Opt-In Prompt-Lookup N-gram Speculative Drafter (Wave 2.5b).
// Zero libllama dependency; reuses frozen C99 zwaan_eval_batch / zwaan_kv_rollback.

#include "zwaan_spec_ngram.h"
#include "zwaan_spec_framework.h"
#include "zwaan_native_abi_internal.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace zwaan::native::spec {

namespace {

constexpr int32_t kMaxNgram    = 16;
constexpr int32_t kMaxDraft    = 32;
constexpr size_t  kDefWindow   = 4096u;

inline uint64_t elapsed_us(
        std::chrono::steady_clock::time_point t0,
        std::chrono::steady_clock::time_point t1) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count());
}

inline bool is_stop_token(zwaan_token_t tok, const zwaan_token_t * stops, size_t n_stops) {
    if (!stops || n_stops == 0) { return false; }
    for (size_t i = 0; i < n_stops; ++i) {
        if (stops[i] == tok) { return true; }
    }
    return false;
}

// Exact greedy argmax matching Qwen2Runner::sample_greedy (ignores NaN, fails closed on non-finite).
bool greedy_argmax_view(
        const zwaan_context_t * ctx,
        int32_t                 output_index,
        zwaan_token_t &         out_tok,
        zwaan_status_t &        out_st,
        std::string &           err_out) {
    zwaan_logits_view_t lv{};
    out_st = zwaan_context_get_logits_view(ctx, output_index, &lv);
    if (out_st != ZWAAN_STATUS_OK || !lv.data || lv.vocab_size <= 0) {
        err_out = std::string("zwaan_context_get_logits_view failed: ") + zwaan_last_error_message();
        if (out_st == ZWAAN_STATUS_OK) { out_st = ZWAAN_STATUS_INTERNAL_ERROR; }
        return false;
    }
    zwaan_token_t best_id = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < lv.vocab_size; ++i) {
        const float v = lv.data[i];
        if (!std::isnan(v) && v > best_v) {
            best_v  = v;
            best_id = i;
        }
    }
    if (!std::isfinite(best_v)) {
        out_st = ZWAAN_STATUS_INTERNAL_ERROR;
        err_out = "non-finite logits encountered during speculative greedy verification";
        return false;
    }
    out_tok = best_id;
    return true;
}

} // namespace

bool validate_ngram_params(const zwaan_spec_ngram_params_t & p, std::string & err_out) {
    if (p.n_gram_min < 1 || p.n_gram_max < p.n_gram_min || p.n_gram_max > kMaxNgram) {
        err_out = "invalid n_gram range (require 1 <= n_gram_min <= n_gram_max <= 16)";
        return false;
    }
    if (p.max_draft_tokens < 1 || p.max_draft_tokens > kMaxDraft) {
        err_out = "invalid max_draft_tokens (require 1 <= max_draft_tokens <= 32)";
        return false;
    }
    return true;
}

size_t ngram_draft_tokens(
        const zwaan_token_t *             history,
        size_t                            history_len,
        const zwaan_spec_ngram_params_t & p,
        zwaan_token_t *                   out_draft,
        size_t                            out_draft_cap) {
    if (!p.enabled || !history || !out_draft || out_draft_cap == 0) {
        return 0;
    }
    const size_t max_k = std::min<size_t>(out_draft_cap, static_cast<size_t>(p.max_draft_tokens));
    const size_t win   = (p.max_lookup_window > 0) ? p.max_lookup_window : kDefWindow;
    const size_t search_start = (history_len > win) ? (history_len - win) : 0u;

    for (int32_t n = p.n_gram_max; n >= p.n_gram_min; --n) {
        const size_t nu = static_cast<size_t>(n);
        if (history_len <= nu) { continue; }
        const size_t needle_pos = history_len - nu;
        // Scan backwards from needle_pos - 1 so the most recent matching context wins.
        // Require at least 1 continuation token strictly before history_len (pos + nu < history_len).
        if (needle_pos == 0) { continue; }
        size_t pos = needle_pos - 1;
        for (;;) {
            if (pos < search_start) { break; }
            if (pos + nu < history_len &&
                std::memcmp(history + pos, history + needle_pos, nu * sizeof(zwaan_token_t)) == 0) {
                const size_t avail = history_len - (pos + nu);
                const size_t take  = std::min<size_t>(max_k, avail);
                std::memcpy(out_draft, history + pos + nu, take * sizeof(zwaan_token_t));
                return take;
            }
            if (pos == 0) { break; }
            --pos;
        }
    }
    return 0;
}

zwaan_status_t ngram_generate(
        zwaan_context_t *                 ctx,
        zwaan_seq_id_t                    seq_id,
        const zwaan_token_t *             prompt_tokens,
        size_t                            n_prompt,
        size_t                            max_new_tokens,
        const zwaan_token_t *             stop_tokens,
        size_t                            n_stop_tokens,
        const zwaan_spec_ngram_params_t & p,
        zwaan_token_t *                   out_tokens,
        size_t                            out_tokens_cap,
        size_t *                          out_n_generated,
        zwaan_spec_ngram_stats_t *        out_stats,
        std::string &                     err_out) {
    if (!ctx || !ctx->runner || !prompt_tokens || n_prompt == 0 || !out_n_generated) {
        err_out = "invalid arguments to zwaan_spec_ngram_generate";
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }
    if (max_new_tokens > 0 && (!out_tokens || out_tokens_cap < max_new_tokens)) {
        err_out = "out_tokens buffer too small for max_new_tokens";
        return ZWAAN_STATUS_BUFFER_TOO_SMALL;
    }
    if (!validate_ngram_params(p, err_out)) {
        return ZWAAN_STATUS_INVALID_ARGUMENT;
    }

    const auto t_start = std::chrono::steady_clock::now();
    *out_n_generated = 0;
    zwaan_spec_ngram_stats_t stats{};
    stats.struct_size = sizeof(zwaan_spec_ngram_stats_t);
    stats.abi_version = ZWAAN_SPEC_ABI_VERSION;
    size_t generated = 0;

    struct StatsGuard {
        std::chrono::steady_clock::time_point t0;
        zwaan_spec_ngram_stats_t &            st;
        const size_t &                        gen;
        zwaan_spec_ngram_stats_t *            out;
        ~StatsGuard() {
            if (!out) { return; }
            const uint64_t total_us = elapsed_us(t0, std::chrono::steady_clock::now());
            st.total_us        = total_us;
            st.output_tokens   = gen;
            st.acceptance_rate = (st.draft_proposals > 0)
                ? (static_cast<double>(st.draft_accepted) / static_cast<double>(st.draft_proposals))
                : 0.0;
            st.effective_tok_s = (total_us > 0)
                ? (static_cast<double>(gen) * 1e6 / static_cast<double>(total_us))
                : 0.0;
            *out = st;
        }
    } stats_guard{t_start, stats, generated, out_stats};

    auto * runner = ctx->runner.get();
    const bool is_recurrent = runner->has_recurrent_state();

    zwaan_pos_t pos_max = -1;
    zwaan_status_t st = zwaan_kv_seq_pos_max(ctx, seq_id, &pos_max);
    if (st != ZWAAN_STATUS_OK) {
        err_out = std::string("zwaan_kv_seq_pos_max failed: ") + zwaan_last_error_message();
        return st;
    }
    // Fail closed before mutating seq_id when a QSA paged_kv tail block is migrating, corrupt, or out of k-pool capacity.
    if (p.enabled && is_recurrent && runner->has_shared_qsa_partial_tail(seq_id)) {
        err_out = "speculative n-gram decode unsupported on QSA paged_kv sequence with uncopied or invalid partial tail block";
        return ZWAAN_STATUS_UNSUPPORTED;
    }
    zwaan_pos_t cur_pos = (pos_max >= 0) ? (pos_max + 1) : 0;

    st = zwaan_eval_prefill(ctx, seq_id, prompt_tokens, n_prompt, cur_pos, max_new_tokens > 0);
    if (st != ZWAAN_STATUS_OK) {
        err_out = std::string("zwaan_eval_prefill failed: ") + zwaan_last_error_message();
        return st;
    }
    cur_pos += static_cast<zwaan_pos_t>(n_prompt);

    if (max_new_tokens == 0) {
        return ZWAAN_STATUS_OK;
    }

    std::vector<zwaan_token_t> history(prompt_tokens, prompt_tokens + n_prompt);
    std::vector<zwaan_token_t> draft(static_cast<size_t>(p.max_draft_tokens));
    std::vector<zwaan_token_t> verify_toks;
    std::vector<zwaan_pos_t>   verify_pos;
    std::vector<zwaan_seq_id_t> verify_sids;
    std::vector<uint8_t>       verify_mask;
    zwaan::native::RecurrentTxHandle recr_tx{};

    zwaan_token_t next_tok = 0;
    if (!greedy_argmax_view(ctx, -1, next_tok, st, err_out)) {
        return st;
    }

    while (generated < max_new_tokens) {
        out_tokens[generated++] = next_tok;
        history.push_back(next_tok);
        if (is_stop_token(next_tok, stop_tokens, n_stop_tokens) || generated == max_new_tokens) {
            break;
        }

        const size_t remaining = max_new_tokens - generated;
        const size_t k = p.enabled
            ? ngram_draft_tokens(history.data(), history.size(), p,
                                 draft.data(), std::min(draft.size(), remaining))
            : 0u;

        if (k == 0) {
            st = zwaan_eval_decode(ctx, seq_id, next_tok, cur_pos, true);
            if (st != ZWAAN_STATUS_OK) {
                err_out = std::string("zwaan_eval_decode failed: ") + zwaan_last_error_message();
                return st;
            }
            cur_pos += 1;
            if (!greedy_argmax_view(ctx, -1, next_tok, st, err_out)) {
                return st;
            }
            continue;
        }

        // Verify [next_tok, draft[0..k-1]] in a single batched forward pass.
        const size_t len = k + 1u;
        verify_toks.resize(len);
        verify_pos.resize(len);
        verify_sids.assign(len, seq_id);
        verify_mask.assign(len, 1u);
        verify_toks[0] = next_tok;
        verify_pos[0]  = cur_pos;
        for (size_t j = 0; j < k; ++j) {
            verify_toks[j + 1u] = draft[j];
            verify_pos[j + 1u]  = cur_pos + static_cast<zwaan_pos_t>(j + 1u);
        }

        zwaan_batch_view_t bv{};
        bv.struct_size = sizeof(zwaan_batch_view_t);
        bv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        bv.tokens      = verify_toks.data();
        bv.positions   = verify_pos.data();
        bv.seq_ids     = verify_sids.data();
        bv.logits_mask = verify_mask.data();
        bv.n_tokens    = len;

        if (is_recurrent) {
            std::string serr;
            const auto rst = runner->begin_recurrent_tx(seq_id, recr_tx, &serr);
            if (rst != zwaan::native::RecurrentStatus::Ok) {
                err_out = std::string("begin_recurrent_tx failed: ") +
                          (serr.empty() ? zwaan::native::recurrent_status_name(rst) : serr);
                return (rst == zwaan::native::RecurrentStatus::Unsupported)
                    ? ZWAAN_STATUS_UNSUPPORTED
                    : ZWAAN_STATUS_INTERNAL_ERROR;
            }
        }
        struct TxGuard {
            zwaan::native::Qwen2Runner *       r;
            zwaan::native::RecurrentTxHandle & t;
            zwaan_pos_t                        pos;
            bool                               active;
            ~TxGuard() { if (active) { (void)r->rollback_recurrent_tx(t, pos); } }
        } tx_guard{runner, recr_tx, cur_pos, is_recurrent};

        const auto tv0 = std::chrono::steady_clock::now();
        st = zwaan_eval_batch(ctx, &bv);
        stats.verify_us += elapsed_us(tv0, std::chrono::steady_clock::now());
        stats.verify_steps++;
        if (st != ZWAAN_STATUS_OK) {
            err_out = std::string("zwaan_eval_batch verify failed: ") + zwaan_last_error_message();
            return st;
        }

        size_t n_acc = 0;
        bool stopped = false;
        zwaan_token_t corr_tok = 0;
        for (size_t j = 0; j < k; ++j) {
            zwaan_token_t target_tok = 0;
            if (!greedy_argmax_view(ctx, static_cast<int32_t>(j), target_tok, st, err_out)) {
                return st;
            }
            if (target_tok == draft[j]) {
                out_tokens[generated++] = draft[j];
                history.push_back(draft[j]);
                n_acc++;
                if (is_stop_token(draft[j], stop_tokens, n_stop_tokens) || generated == max_new_tokens) {
                    stopped = true;
                    break;
                }
            } else {
                corr_tok = target_tok;
                break;
            }
        }

        stats.draft_proposals += k;
        stats.draft_accepted  += n_acc;

        auto rollback_after_verify = [&](size_t n_acc_cur, const char * ctx_label) -> zwaan_status_t {
            const zwaan_pos_t rb_pos = cur_pos + static_cast<zwaan_pos_t>(1u + n_acc_cur);
            if (!is_recurrent) {
                const zwaan_status_t rbs = zwaan_kv_rollback(ctx, seq_id, rb_pos, -1);
                if (rbs != ZWAAN_STATUS_OK) {
                    err_out = std::string("zwaan_kv_rollback failed ") + ctx_label + ": " + zwaan_last_error_message();
                    return rbs;
                }
                stats.rollback_calls++;
                return ZWAAN_STATUS_OK;
            }
            tx_guard.active = false;
            const auto rr = runner->rollback_recurrent_tx(recr_tx, cur_pos);
            if (!rr.ok()) {
                err_out = std::string("recurrent tx rollback failed ") + ctx_label + ": " + rr.error;
                return zwaan_native_abi_detail::map_exec_status(rr.status);
            }
            stats.rollback_calls++;
            const size_t replay_len = 1u + n_acc_cur;
            if (replay_len == 1u) {
                const zwaan_status_t rs = zwaan_eval_decode(ctx, seq_id, verify_toks[0], cur_pos, false);
                if (rs != ZWAAN_STATUS_OK) {
                    err_out = std::string("recurrent rollback replay decode failed: ") + zwaan_last_error_message();
                    return rs;
                }
            } else {
                verify_mask.assign(replay_len, 0u);
                zwaan_batch_view_t rbv{};
                rbv.struct_size = sizeof(zwaan_batch_view_t);
                rbv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
                rbv.tokens      = verify_toks.data();
                rbv.positions   = verify_pos.data();
                rbv.seq_ids     = verify_sids.data();
                rbv.logits_mask = verify_mask.data();
                rbv.n_tokens    = replay_len;
                const zwaan_status_t rs = zwaan_eval_batch(ctx, &rbv);
                if (rs != ZWAAN_STATUS_OK) {
                    err_out = std::string("recurrent rollback replay batch failed: ") + zwaan_last_error_message();
                    return rs;
                }
            }
            return ZWAAN_STATUS_OK;
        };

        if (stopped) {
            if (n_acc < k) {
                st = rollback_after_verify(n_acc, "on stop trim");
                if (st != ZWAAN_STATUS_OK) { return st; }
            } else if (is_recurrent) {
                runner->commit_recurrent_tx(recr_tx);
                tx_guard.active = false;
            }
            break;
        }

        if (n_acc == k) {
            if (!greedy_argmax_view(ctx, static_cast<int32_t>(k), next_tok, st, err_out)) {
                return st;
            }
            if (is_recurrent) {
                runner->commit_recurrent_tx(recr_tx);
                tx_guard.active = false;
            }
            cur_pos += static_cast<zwaan_pos_t>(len);
        } else {
            st = rollback_after_verify(n_acc, "after draft mismatch");
            if (st != ZWAAN_STATUS_OK) { return st; }
            cur_pos  = cur_pos + static_cast<zwaan_pos_t>(1u + n_acc);
            next_tok = corr_tok;
        }
    }

    *out_n_generated = generated;
    return ZWAAN_STATUS_OK;
}

namespace {

class NgramDrafter final : public ISpecDrafter {
public:
    explicit NgramDrafter(int32_t max_draft_tokens) {
        params_.struct_size       = sizeof(zwaan_spec_ngram_params_t);
        params_.abi_version       = ZWAAN_SPEC_ABI_VERSION;
        params_.enabled           = true;
        params_.n_gram_min        = 2;
        params_.n_gram_max        = 4;
        params_.max_draft_tokens  = std::clamp(max_draft_tokens, 1, kMaxDraft);
        params_.max_lookup_window = kDefWindow;

        caps_.method                    = SpecMethodId::Ngram;
        caps_.tap_kind                  = SpecTapKind::None;
        caps_.device_affinity           = SpecDeviceAffinity::Cpu;
        caps_.requires_hidden_capture   = false;
        caps_.supports_recurrent_target = true;
        caps_.requires_own_kv           = false;
        caps_.parallel_block_size       = 1;
        caps_.admitted                  = true;
    }

    const SpecCapabilities & capabilities() const override { return caps_; }

    SpecAdmissionResult admit(
            const ZwaanResourceBudget &, const ZwaanHostMemorySnapshot &, size_t, size_t) const override {
        return {true, {}};
    }

    SpecStatus on_target_commit(
            int32_t, const int32_t *, const int32_t *, size_t, const float *, size_t, std::string &) override {
        return SpecStatus::Ok;
    }

    SpecStatus propose(
            int32_t                      seq_id,
            const std::vector<int32_t> & history,
            int32_t                      next_tok,
            int32_t,
            size_t                       max_k,
            std::vector<int32_t> &       out_draft,
            std::string &) override {
        (void)seq_id; (void)next_tok;
        const auto t0 = std::chrono::steady_clock::now();
        out_draft.assign(std::min<size_t>(max_k, static_cast<size_t>(params_.max_draft_tokens)), 0);
        if (out_draft.empty()) {
            last_draft_us_ = 0;
            return SpecStatus::Ok;
        }
        const size_t n = ngram_draft_tokens(
            history.data(), history.size(), params_, out_draft.data(), out_draft.size());
        out_draft.resize(n);
        last_draft_us_ = elapsed_us(t0, std::chrono::steady_clock::now());
        return SpecStatus::Ok;
    }

    SpecStatus rollback(int32_t, int32_t, std::string &) override { return SpecStatus::Ok; }
    void       reset_seq(int32_t) override {}
    uint64_t   last_draft_us() const override { return last_draft_us_; }

private:
    zwaan_spec_ngram_params_t params_{};
    SpecCapabilities          caps_{};
    uint64_t                  last_draft_us_ = 0;
};

} // namespace

std::unique_ptr<ISpecDrafter> make_ngram_drafter(int32_t max_draft_tokens) {
    return std::make_unique<NgramDrafter>(max_draft_tokens);
}

} // namespace zwaan::native::spec
