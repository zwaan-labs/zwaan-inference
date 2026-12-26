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

void Qwen2Runner::release_split_exec_buffers() {
    if (split_exec_) {
        if (last_logits_tensor_ && last_logits_tensor_ == split_exec_->last_logits_tensor()) {
            last_logits_tensor_ = nullptr;
            gpu_argmax_ready_ = false;
        }
        split_exec_->release_buffers();
    }
    if (hybrid_split_exec_) {
        if (last_logits_tensor_ && last_logits_tensor_ == hybrid_split_exec_->last_logits_tensor()) {
            last_logits_tensor_ = nullptr;
            gpu_argmax_ready_ = false;
        }
        hybrid_split_exec_->release_buffers();
    }
}

void Qwen2Runner::enforce_expert_cache_vram_reserve() {
    if (!expert_cache_) { return; }
    expert_cache_->enforce_vram_reserve();
    if (!expert_cache_->active() &&
        ((split_exec_ && split_exec_->has_buffers()) ||
         (hybrid_split_exec_ && hybrid_split_exec_->has_buffers()))) {
        release_split_exec_buffers();
    }
}

ExecResult Qwen2Runner::reset() {
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        return {ExecStatus::InternalError, "concurrent decode-thread ownership violation in Qwen2Runner::reset"};
    }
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
    if (is_hybrid_) {
        std::string rerr;
        if (recr_.clear_all(&rerr) != RecurrentStatus::Ok) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, rerr};
        }
        recr_.clear_checkpoints();
    }
    if (qsa_active_) { qsa_dirty_ = true; }
    for (size_t s = 0; s < samplers_.size(); ++s) {
        samplers_[s].reset(42u, static_cast<uint64_t>(s) + 1u);
    }
    n_outputs_ = 0;
    output_seq_ids_.clear();
    logits_generation_++;
    cancel_flag_.store(false, std::memory_order_release);
    if (ple_storage_active_) { ple_table_.reset_cancel(); }
    if (expert_cache_) {
        expert_cache_->flush_promotions();
        expert_cache_->reset_cancel();
        enforce_expert_cache_vram_reserve();
    }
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
    if (is_hybrid_) {
        if (pos_max >= 0) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid,
                    "interior range deletion unsupported on hybrid recurrent state; context invalidated"};
        }
        std::string rerr;
        const RecurrentStatus rst = recr_.rollback_seq_to_checkpoint(seq_id, pos_min, compat_desc_, &rerr);
        if (rst != RecurrentStatus::Ok) {
            if (rst == RecurrentStatus::IntegrityMismatch) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
                return {ExecStatus::ContextInvalid, rerr};
            }
            return {rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    rerr.empty() ? recurrent_status_name(rst) : rerr};
        }
    }
    if (qsa_active_) { qsa_dirty_ = true; }
    if (cfg_.paged_kv) {
        std::string err;
        const PagedKvStatus st = pkv_.rollback_seq_range(seq_id, pos_min, pos_max, &err);
        if (st == PagedKvStatus::Ok) { return {ExecStatus::Ok, {}}; }
        if (is_hybrid_ || err.find("interior deletion") != std::string::npos) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid,
                    is_hybrid_ ? ("KV rollback failed after recurrent rollback; context invalidated: " + err) : err};
        }
        return {ExecStatus::InvalidArgument, err};
    }
    const KvRollbackStatus st = kv_.rollback_seq_range(seq_id, pos_min, pos_max);
    if (st == KvRollbackStatus::Ok) {
        return {ExecStatus::Ok, {}};
    }
    if (is_hybrid_ || st == KvRollbackStatus::NonContiguousHole) {
        invalidated_.store(true, std::memory_order_release);
        stats_.context_invalid = true;
        return {ExecStatus::ContextInvalid,
                is_hybrid_
                    ? "KV rollback failed after recurrent rollback; context invalidated"
                    : "interior KV range deletion leaves a non-contiguous hole; context invalidated"};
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
    if (is_hybrid_) {
        int32_t rs_out = -1;
        const RecurrentStatus rst = recr_.create_seq(out_seq_id, rs_out, &err);
        if (rst != RecurrentStatus::Ok) {
            if (cfg_.paged_kv) { (void)pkv_.destroy_seq(out_seq_id, nullptr); }
            else               { (void)kv_.destroy_seq(out_seq_id, nullptr); }
            return {ExecStatus::InternalError, err.empty() ? recurrent_status_name(rst) : err};
        }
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
    if (is_hybrid_) {
        std::string rerr;
        if (recr_.destroy_seq(seq_id, &rerr) != RecurrentStatus::Ok) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, rerr.empty() ? "recurrent destroy_seq failed; context invalidated" : rerr};
        }
    }
    if (qsa_active_) { qsa_dirty_ = true; }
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
    if (is_hybrid_) {
        std::string rerr;
        if (recr_.reset_seq(seq_id, &rerr) != RecurrentStatus::Ok) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, rerr};
        }
    }
    if (qsa_active_) { qsa_dirty_ = true; }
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
    if (is_hybrid_) {
        const RecurrentStatus rst = recr_.fork_seq_state(src_seq_id, dst_seq_id, prefix_len, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    err.empty() ? recurrent_status_name(rst) : err};
        }
    }
    const PagedKvStatus st = pkv_.fork_seq_prefix(src_seq_id, dst_seq_id, prefix_len, out_reused_tokens, &err);
    if (st != PagedKvStatus::Ok || (is_hybrid_ && out_reused_tokens != prefix_len)) {
        if (is_hybrid_) {
            std::string rerr;
            if (recr_.reset_seq(dst_seq_id, &rerr) != RecurrentStatus::Ok) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
                return {ExecStatus::ContextInvalid,
                        rerr.empty() ? "recurrent rollback failed after KV fork failure; context invalidated" : rerr};
            }
            if (st == PagedKvStatus::Ok) {
                (void)pkv_.reset_seq(dst_seq_id, nullptr);
                out_reused_tokens = 0;
                return {ExecStatus::Unsupported, "atomic hybrid fork failed (KV/recurrent boundary mismatch)"};
            }
        }
        return {st == PagedKvStatus::OutOfMemory ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument, err};
    }
    if (qsa_active_) { qsa_dirty_ = true; }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_set_isolation_domain(int32_t seq_id, const std::string & domain) {
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "isolation_domain requires paged_kv=true"};
    }
    std::string err;
    if (is_hybrid_) {
        const std::string prev_domain = pkv_.seq_isolation_domain(seq_id);
        const PagedKvStatus st = pkv_.set_seq_isolation_domain(seq_id, domain, &err);
        if (st != PagedKvStatus::Ok) {
            return {ExecStatus::InvalidArgument, err};
        }
        std::string rerr;
        if (recr_.set_seq_isolation_domain(seq_id, domain, &rerr) != RecurrentStatus::Ok) {
            (void)pkv_.set_seq_isolation_domain(seq_id, prev_domain, nullptr);
            return {ExecStatus::InvalidArgument, rerr.empty() ? "recurrent set_seq_isolation_domain failed" : rerr};
        }
        return {ExecStatus::Ok, {}};
    }
    const PagedKvStatus st = pkv_.set_seq_isolation_domain(seq_id, domain, &err);
    if (st != PagedKvStatus::Ok) {
        return {ExecStatus::InvalidArgument, err};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_seal_prefix(int32_t seq_id, int32_t prefix_len) {
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "seal_prefix requires paged_kv=true"};
    }
    std::string err;
    if (is_hybrid_) {
        if (!recr_.is_seq_active(seq_id) || !pkv_.is_seq_active(seq_id)) {
            return {ExecStatus::InvalidArgument, "inactive or invalid seq_id"};
        }
        const int32_t cur_used = recr_.seq_n_used(seq_id);
        const int32_t kv_used  = pkv_.seq_n_used(seq_id);
        if (prefix_len < 0 || prefix_len > kv_used) {
            return {ExecStatus::InvalidArgument, "prefix_len out of sequence bounds"};
        }
        if (prefix_len > 0 && prefix_len != cur_used) {
            return {ExecStatus::Unsupported,
                    "recurrent checkpoint can only be sealed at the sequence's exact current boundary (" +
                    std::to_string(cur_used) + "), got " + std::to_string(prefix_len)};
        }
        if (cur_used != kv_used) {
            return {ExecStatus::InternalError, "KV/recurrent boundary mismatch on seq_seal_prefix"};
        }
        // Pre-validate KV blocks before creating the recurrent checkpoint so invalid KV state
        // never leaves an orphaned recurrent checkpoint, and seal recurrent before KV so OOM
        // never leaves an orphaned KV seal.
        const PagedKvStatus pre_kv = pkv_.can_seal_seq_prefix(seq_id, prefix_len, &err);
        if (pre_kv != PagedKvStatus::Ok) {
            return {ExecStatus::InvalidArgument, err};
        }
        const RecurrentStatus rst = recr_.seal_prefix_checkpoint(seq_id, prefix_len, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::OutOfMemory ? ExecStatus::OutOfMemory :
                    rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    err.empty() ? recurrent_status_name(rst) : err};
        }
    }
    const PagedKvStatus st = pkv_.seal_seq_prefix(seq_id, prefix_len, &err);
    if (st != PagedKvStatus::Ok) {
        return {ExecStatus::InvalidArgument, err};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_attach_prefix(int32_t seq_id, const std::vector<int32_t> & tokens, int32_t & out_reused_tokens) {
    out_reused_tokens = 0;
    if (!cfg_.paged_kv) {
        return {ExecStatus::Unsupported, "attach_prefix requires paged_kv=true"};
    }
    std::string err;
    if (is_hybrid_) {
        int32_t r_reused = 0;
        const RecurrentStatus rst = recr_.find_and_restore_prefix_checkpoint(seq_id, tokens, compat_desc_, r_reused, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::IntegrityMismatch ? ExecStatus::InternalError :
                    rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    err.empty() ? recurrent_status_name(rst) : err};
        }
        std::vector<int32_t> prefix_toks(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(r_reused));
        const PagedKvStatus st = pkv_.attach_cached_prefix(seq_id, prefix_toks, out_reused_tokens, &err);
        if (st != PagedKvStatus::Ok || out_reused_tokens != r_reused) {
            (void)recr_.reset_seq(seq_id, nullptr);
            (void)pkv_.reset_seq(seq_id, nullptr);
            out_reused_tokens = 0;
            return {st == PagedKvStatus::IntegrityMismatch ? ExecStatus::InternalError : ExecStatus::Unsupported,
                    err.empty() ? "atomic hybrid prefix attach failed (KV/recurrent boundary mismatch)" : err};
        }
        if (qsa_active_) { qsa_dirty_ = true; }
        return {ExecStatus::Ok, {}};
    }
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
    if (!pkv_.is_seq_active(seq_id)) {
        return {ExecStatus::InvalidArgument, "invalid or inactive seq_id"};
    }
    const bool migrate_recr = is_hybrid_ && recr_.is_allocated() && recr_.active_tier() != dst_tier;
    if (migrate_recr && pkv_.has_other_seq_tier_mismatch(seq_id, dst_tier)) {
        return {ExecStatus::Unsupported,
                "hybrid recurrent state is slab-scoped across sequences; cannot migrate single seq_id while another active sequence holds KV on a different tier"};
    }
    std::vector<std::pair<BlockHandle, KvTier>> saved_tiers;
    if (migrate_recr && !pkv_.seq_block_tiers(seq_id, saved_tiers)) {
        return {ExecStatus::InternalError, "failed to snapshot sequence KV tiers prior to migration"};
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
    if (migrate_recr) {
        std::string rerr;
        const RecurrentStatus rst = recr_.migrate_all_tier(dst_tier, /*verify_checksum=*/true, &rerr);
        if (rst != RecurrentStatus::Ok) {
            std::string rb_err;
            const PagedKvStatus rb_st = pkv_.restore_block_tiers(saved_tiers, &rb_err);
            if (rb_st != PagedKvStatus::Ok) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
                return {ExecStatus::ContextInvalid,
                        "recurrent migration failed and KV rollback failed; context invalidated"};
            }
            return {rst == RecurrentStatus::Unsupported ? ExecStatus::Unsupported :
                    rst == RecurrentStatus::OutOfMemory ? ExecStatus::OutOfMemory : ExecStatus::InternalError,
                    rerr.empty() ? recurrent_status_name(rst) : rerr};
        }
    }
    if (qsa_active_) { qsa_dirty_ = true; }
    release_last_temp_graph();
    invalidate_cached_graph();
    n_outputs_ = 0;
    output_seq_ids_.clear();
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

void Qwen2Runner::cancel() {
    cancel_flag_.store(true, std::memory_order_release);
    if (ple_storage_active_) { ple_table_.cancel(); }
    if (expert_cache_) {
        expert_cache_->cancel_promotions();
    }
}

void Qwen2Runner::reset_cancel() {
    cancel_flag_.store(false, std::memory_order_release);
    if (ple_storage_active_) { ple_table_.reset_cancel(); }
    if (expert_cache_) {
        expert_cache_->reset_cancel();
    }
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

void Qwen2Runner::set_routing_trace_enabled(bool enabled) {
    if (routing_trace_enabled_ == enabled) { return; }
    routing_trace_enabled_ = enabled;
    if (enabled) {
        routing_ring_.reserve(cfg_.routing_ring_capacity);
    }
    release_last_temp_graph();
    invalidate_cached_graph();
}

size_t Qwen2Runner::drain_routing_ring(std::vector<RoutingRingEntry> & out) {
    return routing_ring_.drain(out);
}

size_t Qwen2Runner::snapshot_routing_ring(std::vector<RoutingRingEntry> & out) const {
    return routing_ring_.snapshot(out);
}

void Qwen2Runner::clear_routing_ring() {
    routing_ring_.clear();
    routing_step_ = 0;
}

bool Qwen2Runner::write_routing_trace_argetrc_v1(
        const std::string & path,
        const std::string & model_fingerprint,
        uint32_t            flags) const {
    const auto & arch = model_->arch();
    return routing_ring_.write_argetrc_v1(
        path,
        static_cast<uint32_t>(arch.n_layers),
        static_cast<uint32_t>(arch.moe.n_expert),
        static_cast<uint32_t>(arch.moe.n_expert_used),
        model_fingerprint,
        flags);
}

void Qwen2Runner::reset_phase_timers() {
    stats_.phase_host_prep_us       = 0;
    stats_.phase_graph_build_us     = 0;
    stats_.phase_graph_alloc_us     = 0;
    stats_.phase_compute_sync_us    = 0;
    stats_.phase_logits_d2h_us      = 0;
    stats_.phase_routing_capture_us = 0;
    stats_.phase_eval_count         = 0;
}

RunnerStats Qwen2Runner::stats() const {
    RunnerStats s = stats_;
    s.graph_bucket_wraparounds = graph_bucket_wraparounds_;
    s.graph_bucket_count = static_cast<uint32_t>(graph_buckets_.size());
    s.context_invalid = invalidated_.load(std::memory_order_acquire);
    s.routing_ring_pushed  = routing_ring_.pushed();
    s.routing_ring_dropped = routing_ring_.dropped();
    s.routing_ring_bytes   = routing_ring_.bytes_allocated();
    if (ple_storage_active_) {
        const PleStorageStats ps = ple_table_.stats();
        s.ple_storage_backed  = true;
        s.ple_hits            = ps.hits;
        s.ple_misses          = ps.misses;
        s.ple_unique_misses   = ps.unique_misses;
        s.ple_disk_read_bytes = ps.disk_read_bytes;
        s.ple_cache_bytes     = ps.total_cache_bytes();
        s.ple_evictions       = ps.evictions;
        s.ple_io_errors       = ps.io_errors;
        s.ple_io_wait_us      = ps.io_wait_us;
        s.ple_read_amp        = ps.read_amp();
        s.ple_policy_reason   = ple_table_.decision().reason;
        s.ple_io_backend      = ple_io_backend_name(ps.io_backend);
    }
    s.hybrid_split_active = (hybrid_split_exec_ && hybrid_split_exec_->ready());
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
    SingleThreadOwner::ScopedGuard owner_guard(decode_owner_);
    if (!owner_guard) {
        return {ExecStatus::InternalError, "concurrent decode-thread ownership violation in Qwen2Runner::eval_batch"};
    }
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

    // Hybrid models (Gated DeltaNet / PLE conv) require per-sequence equal-length ubatches.
    // Group ragged continuous-batching calls by seq_id transparently with full atomic rollback.
    if (is_hybrid_) {
        struct SeqGroup {
            int32_t seq_id = 0;
            std::vector<int32_t> toks;
            std::vector<int32_t> pos;
            std::vector<int32_t> sids;
            std::vector<int32_t> out_local_ids;
            std::vector<int32_t> out_global_slot;
        };
        std::vector<SeqGroup> groups;
        std::vector<int32_t> g_of_seq(static_cast<size_t>(cfg_.n_seq_max), -1);
        int32_t total_out = 0;
        for (size_t i = 0; i < n_tokens; ++i) {
            const int32_t s = seq_ids ? seq_ids[i] : 0;
            if (g_of_seq[static_cast<size_t>(s)] < 0) {
                g_of_seq[static_cast<size_t>(s)] = static_cast<int32_t>(groups.size());
                SeqGroup g; g.seq_id = s;
                groups.push_back(std::move(g));
            }
            auto & g = groups[static_cast<size_t>(g_of_seq[static_cast<size_t>(s)])];
            const int32_t li = static_cast<int32_t>(g.toks.size());
            g.toks.push_back(tokens[i]);
            g.pos.push_back(positions[i]);
            g.sids.push_back(s);
            const bool want = logits_mask ? (logits_mask[i] != 0) : (i + 1 == n_tokens);
            if (want) {
                g.out_local_ids.push_back(li);
                g.out_global_slot.push_back(total_out++);
            }
        }
        bool uniform = (groups.size() > 1);
        const size_t n_st0 = groups[0].toks.size();
        for (size_t gi = 1; gi < groups.size(); ++gi) {
            if (groups[gi].toks.size() != n_st0) { uniform = false; break; }
        }
        const bool single_ubatch_call =
            (uniform && n_tokens <= static_cast<size_t>(cfg_.n_ubatch)) ||
            (groups.size() == 1 && n_tokens <= static_cast<size_t>(cfg_.n_ubatch));

        // Z4.3 memory optimization: NEVER take redundant double backups.
        // - Single-ubatch calls rely solely on eval_ubatch()'s internal rplan.backups.
        // - Multi-chunk / non-uniform calls take pre_snaps ONCE here and pass skip_tx_backups=true.
        std::vector<RecurrentStateSnapshot> pre_snaps;
        if (!single_ubatch_call) {
            pre_snaps.resize(groups.size());
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                std::string serr;
                if (recr_.save_seq_snapshot(groups[gi].seq_id, pre_snaps[gi], &serr) != RecurrentStatus::Ok) {
                    return {ExecStatus::InternalError, serr};
                }
            }
        }
        auto rollback_all_hybrid = [&]() {
            release_last_temp_graph();
            invalidate_cached_graph();
            logits_generation_++;
            n_outputs_ = 0;
            output_seq_ids_.clear();
            if (single_ubatch_call) { return; } // already rolled back atomically by eval_ubatch
            bool ok_rb = true;
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                const int32_t s = groups[gi].seq_id;
                if (cfg_.paged_kv) {
                    if (pkv_.rollback_seq_range(s, saved_used[static_cast<size_t>(s)], -1) != PagedKvStatus::Ok) {
                        ok_rb = false;
                    }
                } else {
                    if (kv_.rollback_seq_range(s, saved_used[static_cast<size_t>(s)], -1) != KvRollbackStatus::Ok) {
                        ok_rb = false;
                    }
                }
                std::string rerr;
                if (recr_.restore_seq_snapshot(s, pre_snaps[gi], compat_desc_,
                        StateTransitionKind::ReuseInPlace, false, &rerr) != RecurrentStatus::Ok) {
                    ok_rb = false;
                }
            }
            if (qsa_active_) { qsa_dirty_ = true; }
            if (!ok_rb) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
            }
        };

        if (uniform && (n_tokens <= static_cast<size_t>(cfg_.n_ubatch))) {
            std::vector<int32_t> packed_toks, packed_pos, packed_sids, rs_slots, packed_out_ids;
            packed_toks.reserve(n_tokens); packed_pos.reserve(n_tokens); packed_sids.reserve(n_tokens);
            rs_slots.reserve(groups.size());
            std::vector<int32_t> out_remap;
            std::vector<int32_t> out_sids;
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                const auto & g = groups[gi];
                const int32_t base = static_cast<int32_t>(packed_toks.size());
                rs_slots.push_back(g.seq_id);
                packed_toks.insert(packed_toks.end(), g.toks.begin(), g.toks.end());
                packed_pos.insert(packed_pos.end(), g.pos.begin(), g.pos.end());
                packed_sids.insert(packed_sids.end(), g.sids.begin(), g.sids.end());
                for (size_t k = 0; k < g.out_local_ids.size(); ++k) {
                    packed_out_ids.push_back(base + g.out_local_ids[k]);
                    out_remap.push_back(g.out_global_slot[k]);
                    out_sids.push_back(g.seq_id);
                }
            }
            auto r = eval_ubatch(packed_toks.data(), packed_pos.data(), packed_sids.data(),
                                 static_cast<int32_t>(n_tokens), packed_out_ids,
                                 static_cast<int32_t>(groups.size()), rs_slots.data());
            if (!r.ok()) {
                if (!invalidated_.load(std::memory_order_acquire)) { rollback_all_hybrid(); }
                return r;
            }
            if (total_out > 0) {
                ensure_host_logits();
                const int64_t nv = model_->arch().n_vocab;
                std::vector<float> reordered(static_cast<size_t>(total_out) * static_cast<size_t>(nv));
                output_seq_ids_.assign(static_cast<size_t>(total_out), -1);
                for (size_t k = 0; k < out_remap.size(); ++k) {
                    std::memcpy(reordered.data() + static_cast<size_t>(out_remap[k]) * nv,
                                pinned_logits_.as<float>() + k * nv, static_cast<size_t>(nv) * sizeof(float));
                    output_seq_ids_[static_cast<size_t>(out_remap[k])] = out_sids[k];
                }
                std::memcpy(pinned_logits_.data(), reordered.data(), reordered.size() * sizeof(float));
                logits_host_valid_ = true;
                gpu_argmax_ready_ = false;
                n_outputs_ = total_out;
            }
        } else {
            const int64_t nv = model_->arch().n_vocab;
            std::vector<float> gathered;
            if (total_out > 0) {
                gathered.assign(static_cast<size_t>(total_out) * static_cast<size_t>(nv), 0.0f);
            }
            std::vector<int32_t> gathered_sids(static_cast<size_t>(total_out), -1);
            for (const auto & g : groups) {
                size_t goff = 0;
                while (goff < g.toks.size()) {
                    const int32_t chunk = static_cast<int32_t>(
                        std::min<size_t>(g.toks.size() - goff, static_cast<size_t>(cfg_.n_ubatch)));
                    std::vector<int32_t> c_outs;
                    std::vector<int32_t> c_slots;
                    for (size_t k = 0; k < g.out_local_ids.size(); ++k) {
                        const int32_t lid = g.out_local_ids[k];
                        if (lid >= static_cast<int32_t>(goff) && lid < static_cast<int32_t>(goff) + chunk) {
                            c_outs.push_back(lid - static_cast<int32_t>(goff));
                            c_slots.push_back(g.out_global_slot[k]);
                        }
                    }
                    const int32_t sid_arr[1] = {g.seq_id};
                    auto r = eval_ubatch(g.toks.data() + goff, g.pos.data() + goff, g.sids.data() + goff,
                                         chunk, c_outs, 1, sid_arr, /*skip_tx_backups=*/!single_ubatch_call);
                    if (!r.ok()) {
                        if (!invalidated_.load(std::memory_order_acquire)) { rollback_all_hybrid(); }
                        return r;
                    }
                    if (!c_outs.empty()) {
                        ensure_host_logits();
                        for (size_t k = 0; k < c_outs.size(); ++k) {
                            std::memcpy(gathered.data() + static_cast<size_t>(c_slots[k]) * nv,
                                        pinned_logits_.as<float>() + k * nv, static_cast<size_t>(nv) * sizeof(float));
                            gathered_sids[static_cast<size_t>(c_slots[k])] = g.seq_id;
                        }
                    }
                    sum_build += stats_.last_graph_build_us;
                    sum_alloc += stats_.last_graph_alloc_us;
                    sum_comp  += stats_.last_compute_us;
                    sum_d2h   += stats_.last_logits_d2h_us;
                    goff += static_cast<size_t>(chunk);
                }
            }
            if (total_out > 0) {
                const size_t bytes = gathered.size() * sizeof(float);
                pinned_logits_.ensure_bytes(bytes);
                std::memcpy(pinned_logits_.data(), gathered.data(), bytes);
                logits_host_valid_ = true;
                gpu_argmax_ready_ = false;
                n_outputs_ = total_out;
                output_seq_ids_ = std::move(gathered_sids);
            } else {
                n_outputs_ = 0;
                output_seq_ids_.clear();
            }
            stats_.last_graph_build_us = sum_build;
            stats_.last_graph_alloc_us = sum_alloc;
            stats_.last_compute_us     = sum_comp;
            stats_.last_logits_d2h_us  = sum_d2h;
        }
        if (n_tokens == 1) { stats_.eval_decode_calls++; stats_.tokens_decoded += 1; }
        else               { stats_.eval_prefill_calls++; stats_.tokens_prefilled += n_tokens; }
        return {ExecStatus::Ok, {}};
    }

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
    if (cfg_.paged_kv && pkv_.swa_reclaim_active()) {
        (void)pkv_.reclaim_swa_blocks(-1);
    }

    if (n_tokens == 1) {
        stats_.eval_decode_calls++;
        stats_.tokens_decoded += 1;
    } else {
        stats_.eval_prefill_calls++;
        stats_.tokens_prefilled += n_tokens;
        // Free prefill-only oo=1 scheduler workspace immediately when no lazy GPU logits tensor is pending.
        if (cfg_.op_offload_mode == OpOffloadMode::Auto && cur_op_offload_ &&
            expert_cache_ && expert_cache_->active() && split_exec_ && !last_logits_tensor_) {
            if (recreate_sched(false)) {
                stats_.op_offload_switches++;
                if (gpu_backend_) { stats_.compute_workspace_gpu = ggml_backend_sched_get_buffer_size(sched_, gpu_backend_); }
                stats_.compute_workspace_cpu = ggml_backend_sched_get_buffer_size(sched_, cpu_backend_);
            }
        }
    }
    return {ExecStatus::Ok, {}};
}

} // namespace zwaan::native
