// Zwaan Native Qwen2 Runner: Sampling, Multi-Sequence Lifecycle, Rollback & Observability (Z1.0 / Z1.1).

#include "zwaan_qwen2_runner.h"

#include <cmath>
#include <limits>
#include <thread>

namespace zwaan::native {

const float * Qwen2Runner::logits_data(int32_t output_index) const {
    if (n_outputs_ <= 0) { return nullptr; }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_) { return nullptr; }
    ensure_host_logits();
    if (!logits_host_valid_ || !pinned_logits_.data()) { return nullptr; }
    return pinned_logits_.as<float>() + static_cast<size_t>(idx) * static_cast<size_t>(model_->arch().n_vocab);
}

ExecResult Qwen2Runner::sample_greedy(int32_t output_index, int32_t & out_token) const {
    if (n_outputs_ <= 0) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int64_t n_vocab = model_->arch().n_vocab;
    // GPU-side greedy fast path: 0 B extra D2H, 0 CPU scan when all logits are finite!
    if (gpu_argmax_ready_ && idx == n_outputs_ - 1 &&
        gpu_argmax_token_ >= 0 && gpu_argmax_token_ < n_vocab &&
        std::isfinite(gpu_logits_sum_)) {
        out_token = gpu_argmax_token_;
        return {ExecStatus::Ok, {}};
    }
    const float * logits = logits_data(output_index);
    if (!logits) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    int32_t best_id = 0;
    float   best_v  = -std::numeric_limits<float>::infinity();
    for (int64_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isnan(v) && v > best_v) {
            best_v  = v;
            best_id = static_cast<int32_t>(i);
        }
    }
    if (!std::isfinite(best_v)) {
        return {ExecStatus::InternalError, "non-finite logits encountered during greedy sampling"};
    }
    out_token = best_id;
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::sample_next(
        int32_t                output_index,
        const SamplingConfig & cfg,
        const int32_t *        recent_tokens,
        size_t                 n_recent_tokens,
        int32_t &              out_token) const {
    std::string err;
    if (!cfg.validate(&err)) {
        return {ExecStatus::InvalidArgument, err};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    if (n_outputs_ <= 0) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int32_t idx = (output_index < 0) ? (n_outputs_ - 1) : output_index;
    if (idx < 0 || idx >= n_outputs_ || idx >= static_cast<int32_t>(output_seq_ids_.size())) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    const int32_t seq_id = output_seq_ids_[static_cast<size_t>(idx)];
    if (!is_seq_active(seq_id)) {
        return {ExecStatus::InvalidArgument, "output_index belongs to destroyed/inactive sequence"};
    }

    const bool use_gpu_fast_greedy =
        cfg.is_greedy() && (!cfg.has_penalties() || !recent_tokens || n_recent_tokens == 0);
    if (use_gpu_fast_greedy) {
        return sample_greedy(output_index, out_token);
    }

    const float * logits = logits_data(output_index);
    if (!logits) {
        return {ExecStatus::InvalidArgument, "no computed logits available at requested output_index"};
    }
    auto & st = samplers_[static_cast<size_t>(seq_id)];
    st.ensure_seeded(cfg.seed, static_cast<uint64_t>(seq_id) + 1u);
    if (!sample_logits(
            logits, vocab_size(), cfg, recent_tokens, n_recent_tokens,
            st.rng(), st.scratch(), out_token, err)) {
        return {ExecStatus::InternalError, err};
    }
    return {ExecStatus::Ok, {}};
}

int32_t Qwen2Runner::kv_n_used() const {
    if (!cfg_.paged_kv) { return kv_.n_used(); }
    return static_cast<int32_t>(pkv_.stats().total_logical_tokens);
}

ExecResult Qwen2Runner::reset() {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot be reset; recreate"};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    if (cfg_.paged_kv) {
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (pkv_.is_seq_active(s)) {
                std::string rerr;
                const PagedKvStatus rst = pkv_.reset_seq(s, &rerr);
                if (rst != PagedKvStatus::Ok) {
                    return {ExecStatus::InternalError, rerr.empty() ? paged_kv_status_name(rst) : rerr};
                }
            }
        }
        pkv_.reclaim_unused_blocks(KvTier::Gpu);
        pkv_.reclaim_unused_blocks(KvTier::Host);
    } else {
        kv_.clear();
    }
    for (size_t s = 0; s < samplers_.size(); ++s) {
        samplers_[s].reset(42u, static_cast<uint64_t>(s) + 1u);
    }
    n_outputs_ = 0;
    output_seq_ids_.clear();
    logits_generation_++;
    cancel_flag_.store(false, std::memory_order_release);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::kv_rollback(int32_t pos_min, int32_t pos_max) {
    return kv_rollback_seq(0, pos_min, pos_max);
}

ExecResult Qwen2Runner::kv_rollback_seq(int32_t seq_id, int32_t pos_min, int32_t pos_max) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot roll back KV"};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    n_outputs_ = 0;
    output_seq_ids_.clear();
    if (cfg_.paged_kv) {
        std::string err;
        const PagedKvStatus st = pkv_.rollback_seq_range(seq_id, pos_min, pos_max, &err);
        if (st == PagedKvStatus::Ok) { return {ExecStatus::Ok, {}}; }
        if (err.find("interior deletion") != std::string::npos) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, err};
        }
        return {ExecStatus::InvalidArgument, err};
    }
    const KvRollbackStatus st = kv_.rollback_seq_range(seq_id, pos_min, pos_max);
    if (st == KvRollbackStatus::Ok) {
        return {ExecStatus::Ok, {}};
    }
    if (st == KvRollbackStatus::NonContiguousHole) {
        invalidated_.store(true, std::memory_order_release);
        stats_.context_invalid = true;
        return {ExecStatus::ContextInvalid,
                "interior KV range deletion leaves a non-contiguous hole; context invalidated"};
    }
    return {ExecStatus::InvalidArgument, "invalid KV rollback range or inactive seq_id"};
}

ExecResult Qwen2Runner::seq_create(int32_t requested_seq_id, int32_t & out_seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot create sequences"};
    }
    std::string err;
    if (cfg_.paged_kv) {
        const PagedKvStatus st = pkv_.create_seq(requested_seq_id, out_seq_id, &err);
        if (st != PagedKvStatus::Ok) {
            return {st == PagedKvStatus::OutOfMemory ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument, err};
        }
    } else if (!kv_.create_seq(requested_seq_id, out_seq_id, &err)) {
        const bool full = (err.find("no free sequence slots") != std::string::npos);
        return {full ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument, err};
    }
    samplers_[static_cast<size_t>(out_seq_id)].reset(42u, static_cast<uint64_t>(out_seq_id) + 1u);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_destroy(int32_t seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot destroy sequences"};
    }
    std::string err;
    if (cfg_.paged_kv) {
        if (pkv_.destroy_seq(seq_id, &err) != PagedKvStatus::Ok) {
            return {ExecStatus::InvalidArgument, err};
        }
    } else if (!kv_.destroy_seq(seq_id, &err)) {
        return {ExecStatus::InvalidArgument, err};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
    for (int32_t & os : output_seq_ids_) {
        if (os == seq_id) { os = -1; }
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_reset(int32_t seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot reset sequence"};
    }
    std::string err;
    if (cfg_.paged_kv) {
        if (pkv_.reset_seq(seq_id, &err) != PagedKvStatus::Ok) {
            return {ExecStatus::InvalidArgument, err};
        }
    } else if (!kv_.reset_seq(seq_id, &err)) {
        return {ExecStatus::InvalidArgument, err};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
    for (int32_t & os : output_seq_ids_) {
        if (os == seq_id) { os = -1; }
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_set_seed(int32_t seq_id, uint32_t seed) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    if (!is_seq_active(seq_id)) {
        return {ExecStatus::InvalidArgument, "inactive or out-of-range seq_id " + std::to_string(seq_id)};
    }
    // Use canonical stream 1u for explicit seeds so continuous-batching slot assignment
    // never changes the stochastic sequence produced for an identical caller-provided seed.
    samplers_[static_cast<size_t>(seq_id)].set_explicit_seed(seed, 1u);
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_fork_prefix(int32_t src_seq_id, int32_t dst_seq_id, int32_t prefix_len, int32_t & out_reused_tokens) {
    out_reused_tokens = 0;
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "seq_fork_prefix requires paged_kv=true"};
    }
    std::string err;
    const PagedKvStatus st = pkv_.fork_seq_prefix(src_seq_id, dst_seq_id, prefix_len, out_reused_tokens, &err);
    if (st != PagedKvStatus::Ok) {
        return {st == PagedKvStatus::OutOfMemory ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument, err};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_set_isolation_domain(int32_t seq_id, const std::string & domain) {
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "isolation_domain requires paged_kv=true"};
    }
    std::string err;
    const PagedKvStatus st = pkv_.set_seq_isolation_domain(seq_id, domain, &err);
    return st == PagedKvStatus::Ok ? ExecResult{ExecStatus::Ok, {}} : ExecResult{ExecStatus::InvalidArgument, err};
}

ExecResult Qwen2Runner::seq_seal_prefix(int32_t seq_id, int32_t prefix_len) {
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "seal_prefix requires paged_kv=true"};
    }
    std::string err;
    const PagedKvStatus st = pkv_.seal_seq_prefix(seq_id, prefix_len, &err);
    return st == PagedKvStatus::Ok ? ExecResult{ExecStatus::Ok, {}} : ExecResult{ExecStatus::InvalidArgument, err};
}

ExecResult Qwen2Runner::seq_attach_prefix(int32_t seq_id, const std::vector<int32_t> & tokens, int32_t & out_reused_tokens) {
    out_reused_tokens = 0;
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "attach_prefix requires paged_kv=true"};
    }
    std::string err;
    const PagedKvStatus st = pkv_.attach_cached_prefix(seq_id, tokens, out_reused_tokens, &err);
    if (st != PagedKvStatus::Ok) {
        return {st == PagedKvStatus::IntegrityMismatch ? ExecStatus::InternalError : ExecStatus::InvalidArgument, err};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::kv_migrate_seq(int32_t seq_id, KvTier dst_tier, bool async_transfer) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "kv_migrate_seq requires paged_kv=true"};
    }
    std::string err;
    const PagedKvStatus st = pkv_.migrate_seq(seq_id, dst_tier, async_transfer, &err);
    if (st != PagedKvStatus::Ok) {
        if (st == PagedKvStatus::OutOfMemory) { return {ExecStatus::OutOfMemory, err}; }
        if (st == PagedKvStatus::Unsupported) { return {ExecStatus::Unsupported, err}; }
        if (st == PagedKvStatus::TransferIncomplete || st == PagedKvStatus::TransferFailed ||
            st == PagedKvStatus::IntegrityMismatch) {
            return {ExecStatus::InternalError, err};
        }
        return {ExecStatus::InvalidArgument, err};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    n_outputs_ = 0;
    output_seq_ids_.clear();
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

void Qwen2Runner::cancel() {
    cancel_flag_.store(true, std::memory_order_release);
}

void Qwen2Runner::reset_cancel() {
    cancel_flag_.store(false, std::memory_order_release);
}

void Qwen2Runner::set_abort_callback(NativeAbortCallbackFn cb, void * user_data) {
    {
        std::lock_guard<std::mutex> lk(cb_mu_);
        abort_cb_ = cb;
        abort_ud_ = user_data;
    }
    while (cb_inflight_.load(std::memory_order_acquire) > 0) {
        std::this_thread::yield();
    }
}

void Qwen2Runner::set_node_observer(NodeObserverFn observer, NodeFilterFn filter) {
    node_observer_ = std::move(observer);
    node_filter_   = std::move(filter);
}

RunnerStats Qwen2Runner::stats() const {
    RunnerStats s = stats_;
    s.context_invalid = invalidated_.load(std::memory_order_acquire);
    return s;
}


ExecResult Qwen2Runner::eval_tokens(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits) {
    return eval_seq_tokens(0, tokens, n_tokens, pos_start, compute_last_logits);
}

ExecResult Qwen2Runner::eval_seq_tokens(
        int32_t         seq_id,
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        bool            compute_last_logits) {
    if (!tokens || n_tokens == 0) {
        return {ExecStatus::InvalidArgument, "tokens pointer null or n_tokens == 0"};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }
    std::vector<int32_t> positions(n_tokens);
    std::vector<int32_t> seq_ids(n_tokens, seq_id);
    std::vector<uint8_t> logits_mask(n_tokens, 0u);
    for (size_t i = 0; i < n_tokens; ++i) {
        positions[i] = pos_start + static_cast<int32_t>(i);
    }
    if (compute_last_logits) {
        logits_mask[n_tokens - 1] = 1u;
    }
    return eval_batch(tokens, positions.data(), seq_ids.data(), logits_mask.data(), n_tokens);
}

ExecResult Qwen2Runner::eval_tokens_masked(
        const int32_t * tokens,
        size_t          n_tokens,
        int32_t         pos_start,
        const uint8_t * logits_mask) {
    if (!tokens || n_tokens == 0) {
        return {ExecStatus::InvalidArgument, "tokens pointer null or n_tokens == 0"};
    }
    std::vector<int32_t> positions(n_tokens);
    for (size_t i = 0; i < n_tokens; ++i) {
        positions[i] = pos_start + static_cast<int32_t>(i);
    }
    return eval_batch(tokens, positions.data(), nullptr, logits_mask, n_tokens);
}

ExecResult Qwen2Runner::eval_batch(
        const int32_t * tokens,
        const int32_t * positions,
        const int32_t * seq_ids,
        const uint8_t * logits_mask,
        size_t          n_tokens) {
    if (!tokens || !positions || n_tokens == 0) {
        return {ExecStatus::InvalidArgument, "tokens/positions pointer null or n_tokens == 0"};
    }
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "context is invalidated"};
    }

    // Track whole-batch overwrite check so a multi-ubatch failure rolls back cleanly across sequences.
    std::vector<int32_t> saved_used(static_cast<size_t>(cfg_.n_seq_max), 0);
    bool whole_is_overwrite = false;
    for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
        saved_used[static_cast<size_t>(s)] = seq_n_used(s);
    }
    for (size_t i = 0; i < n_tokens; ++i) {
        const int32_t s = seq_ids ? seq_ids[i] : 0;
        if (!is_seq_active(s)) {
            return {ExecStatus::InvalidArgument, "invalid or inactive seq_id " + std::to_string(s)};
        }
        if (positions[i] < saved_used[static_cast<size_t>(s)]) {
            whole_is_overwrite = true;
        }
    }

    uint64_t sum_build = 0, sum_alloc = 0, sum_comp = 0, sum_d2h = 0;
    size_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = static_cast<int32_t>(
            std::min<size_t>(n_tokens - offset, static_cast<size_t>(cfg_.n_ubatch)));
        std::vector<int32_t> out_ids;
        for (int32_t i = 0; i < chunk; ++i) {
            const bool want = logits_mask
                ? (logits_mask[offset + static_cast<size_t>(i)] != 0)
                : (offset + static_cast<size_t>(i) + 1 == n_tokens);
            if (want) { out_ids.push_back(i); }
        }
        auto r = eval_ubatch(
            tokens + offset,
            positions + offset,
            seq_ids ? (seq_ids + offset) : nullptr,
            chunk,
            out_ids);
        if (!r.ok()) {
            if (!whole_is_overwrite && !invalidated_.load(std::memory_order_acquire)) {
                release_last_temp_graph();
                invalidate_cached_graph();
                logits_generation_++;
                n_outputs_ = 0;
                output_seq_ids_.clear();
                for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
                    if (is_seq_active(s)) {
                        if (cfg_.paged_kv) { (void)pkv_.rollback_seq_range(s, saved_used[static_cast<size_t>(s)], -1); }
                        else               { (void)kv_.rollback_seq_range(s, saved_used[static_cast<size_t>(s)], -1); }
                    }
                }
            } else if (whole_is_overwrite && offset > 0) {
                // Earlier ubatches already mutated KV in place, so later failure cannot roll back cleanly.
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
            }
            return r;
        }
        sum_build += stats_.last_graph_build_us;
        sum_alloc += stats_.last_graph_alloc_us;
        sum_comp  += stats_.last_compute_us;
        sum_d2h   += stats_.last_logits_d2h_us;
        offset += static_cast<size_t>(chunk);
    }
    stats_.last_graph_build_us = sum_build;
    stats_.last_graph_alloc_us = sum_alloc;
    stats_.last_compute_us     = sum_comp;
    stats_.last_logits_d2h_us  = sum_d2h;

    if (n_tokens == 1) {
        stats_.eval_decode_calls++;
        stats_.tokens_decoded += 1;
    } else {
        stats_.eval_prefill_calls++;
        stats_.tokens_prefilled += n_tokens;
    }
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
