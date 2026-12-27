#pragma once
// Zwaan Opt-In Prompt-Lookup N-gram Speculative Drafter (Wave 2.5b).
// Zero libllama dependency; reuses frozen C99 zwaan_eval_batch / zwaan_kv_rollback.

#include "zwaan_spec.h"

#include <cstddef>
#include <string>

namespace zwaan::native::spec {

// Validates N-gram parameters (ABI checks happen at C boundary).
bool validate_ngram_params(const zwaan_spec_ngram_params_t & p, std::string & err_out);

// Bounded prompt-lookup suffix matcher: searches trailing max_lookup_window of history
// from n_gram_max down to n_gram_min, preferring the most recent matching occurrence.
// Returns 0 draft tokens when p.enabled == false or history is too short.
size_t ngram_draft_tokens(
    const zwaan_token_t *             history,
    size_t                            history_len,
    const zwaan_spec_ngram_params_t & p,
    zwaan_token_t *                   out_draft,
    size_t                            out_draft_cap);

// Greedy decode loop with opt-in prompt-lookup drafting + batched verify + rollback.
// Pure-KV models use zwaan_kv_rollback; hybrid/recurrent models snapshot & restore in place
// (and fail closed on QSA paged_kv sequences with a shared partial tail block).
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
    std::string &                     err_out);

} // namespace zwaan::native::spec
