// Zwaan Native Qwen2 Runner: Sampling, Multi-Sequence Lifecycle, Rollback & Observability (Z1.0 / Z1.1).

#include "zwaan_qwen2_runner.h"
// [Z10F-W4-DENSE-BEGIN]
#include "zwaan_w4_dense.h"
// [Z10F-W4-DENSE-END]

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
            st.rng(), st.native_scratch(), out_token, err)) {
        return {ExecStatus::InternalError, err};
    }
    return {ExecStatus::Ok, {}};
}

int32_t Qwen2Runner::kv_pos_max(int32_t seq_id) const {
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) { return w4_state_ ? w4_state_->seq_pos_max(seq_id) : -1; }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) { return recr_.seq_n_used(seq_id) - 1; }
    return cfg_.paged_kv ? pkv_.seq_pos_max(seq_id) : kv_.seq_pos_max(seq_id);
}

bool Qwen2Runner::is_seq_active(int32_t seq_id) const {
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) { return w4_state_ ? w4_state_->is_seq_active(seq_id) : false; }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) { return recr_.is_seq_active(seq_id); }
    return cfg_.paged_kv ? pkv_.is_seq_active(seq_id) : kv_.is_seq_active(seq_id);
}

int32_t Qwen2Runner::seq_n_used(int32_t seq_id) const {
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) { return w4_state_ ? w4_state_->seq_n_used(seq_id) : 0; }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) { return recr_.seq_n_used(seq_id); }
    return cfg_.paged_kv ? pkv_.seq_n_used(seq_id) : kv_.seq_n_used(seq_id);
}

int32_t Qwen2Runner::kv_n_used() const {
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) { return w4_state_ ? w4_state_->total_n_used() : 0; }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) {
        int32_t total = 0;
        for (int32_t s = 0; s < cfg_.n_seq_max; ++s) {
            if (recr_.is_seq_active(s)) { total += recr_.seq_n_used(s); }
        }
        return total;
    }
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
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) {
        if (w4_state_) { w4_state_->clear_all(); }
        for (size_t s = 0; s < samplers_.size(); ++s) {
            samplers_[s].reset(42u, static_cast<uint64_t>(s) + 1u);
        }
        n_outputs_ = 0; output_seq_ids_.clear(); logits_generation_++;
        for (auto & b : hidden_capture_bufs_) { b.n_embd = 0; b.n_tokens = 0; b.data.clear(); }
        cancel_flag_.store(false, std::memory_order_release);
        return {ExecStatus::Ok, {}};
    }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) {
        // Pure-recurrent models have no KV cache to clear.
    } else if (cfg_.paged_kv) {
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
    for (auto & b : hidden_capture_bufs_) { b.n_embd = 0; b.n_tokens = 0; b.data.clear(); }
    logits_generation_++;
    cancel_flag_.store(false, std::memory_order_release);
    if (ple_storage_active_) { ple_table_.reset_cancel(); }
    if (expert_cache_) {
        expert_cache_->flush_promotions();
        expert_cache_->reset_cancel();
        enforce_expert_cache_vram_reserve();
    }
    if (glm_coord_) {
        glm_coord_->reset_cancel();
        (void)glm_coord_->poll_reclaim_fences(true);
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
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) {
        std::string werr;
        if (!w4_state_ || !w4_state_->rollback_seq_range(seq_id, pos_min, pos_max, werr)) {
            return {ExecStatus::InvalidArgument, werr.empty() ? "W4 rollback failed" : werr};
        }
        return {ExecStatus::Ok, {}};
    }
// [Z10F-W4-DENSE-END]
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
    if (!has_kv_) {
        release_last_temp_graph();
        invalidate_cached_graph();
        n_outputs_ = 0;
        output_seq_ids_.clear();
        logits_generation_++;
        return {ExecStatus::Ok, {}};
    }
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

RecurrentStatus Qwen2Runner::save_recurrent_snapshot(
        int32_t                  seq_id,
        RecurrentStateSnapshot & out_snap,
        std::string *            err_out) const {
    if (invalidated_.load(std::memory_order_acquire)) {
        if (err_out) { *err_out = "invalidated context cannot snapshot recurrent state"; }
        return RecurrentStatus::InternalError;
    }
    if (!is_hybrid_) {
        if (err_out) { *err_out = "context has no recurrent state"; }
        return RecurrentStatus::Unsupported;
    }
    return recr_.save_seq_snapshot(seq_id, out_snap, err_out);
}

RecurrentStatus Qwen2Runner::begin_recurrent_tx(int32_t seq_id, RecurrentTxHandle & tx, std::string * err_out) {
    if (invalidated_.load(std::memory_order_acquire)) {
        if (err_out) { *err_out = "invalidated context cannot open recurrent tx"; }
        return RecurrentStatus::InternalError;
    }
    if (!is_hybrid_) {
        if (err_out) { *err_out = "context has no recurrent state"; }
        return RecurrentStatus::Unsupported;
    }
    return recr_.begin_seq_tx(seq_id, tx, err_out);
}

void Qwen2Runner::commit_recurrent_tx(RecurrentTxHandle & tx) {
    recr_.commit_seq_tx(tx);
}

bool Qwen2Runner::has_shared_qsa_partial_tail(int32_t seq_id) const {
    if (!qsa_active_ || !cfg_.paged_kv || !pkv_.is_seq_active(seq_id)) { return false; }
    const int32_t used = pkv_.seq_n_used(seq_id);
    const uint32_t bs = pkv_.block_size();
    if (used <= 0 || bs == 0u || (static_cast<uint32_t>(used) % bs) == 0u) { return false; }
    const auto handles = pkv_.seq_block_handles(seq_id);
    if (handles.empty() || !handles.back().valid()) { return true; }
    PagedBlockInfo info{};
    if (pkv_.inspect_block(handles.back(), info) != PagedKvStatus::Ok) { return true; }
    if (info.migration_active) { return true; }
    const uint64_t end_row = static_cast<uint64_t>(info.slot_index) * bs + info.valid_tokens;
    return !recr_.has_qsa_kpool_capacity(end_row);
}

ExecResult Qwen2Runner::rollback_seq_with_recurrent_snapshot(
        int32_t                        seq_id,
        int32_t                        pos_min,
        const RecurrentStateSnapshot & snap) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot roll back recurrent snapshot"};
    }
    if (!is_hybrid_) {
        return {ExecStatus::Unsupported, "rollback_seq_with_recurrent_snapshot requires hybrid/recurrent context"};
    }
    if (!snap.valid || pos_min < 0 || pos_min != snap.prefix_len) {
        return {ExecStatus::InvalidArgument, "recurrent snapshot invalid or prefix_len mismatch"};
    }
    release_last_temp_graph();
    invalidate_cached_graph();
    logits_generation_++;
    n_outputs_ = 0;
    output_seq_ids_.clear();
    if (qsa_active_) { qsa_dirty_ = true; }
    std::string rerr;
    const RecurrentStatus rst = recr_.restore_seq_snapshot(
        seq_id, snap, compat_desc_, StateTransitionKind::ReuseInPlace, false, &rerr,
        /*allow_unverified_same_seq_live=*/true);
    if (rst != RecurrentStatus::Ok) {
        if (rst == RecurrentStatus::IntegrityMismatch) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid, rerr};
        }
        return {rst == RecurrentStatus::IncompatibleState ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                rerr.empty() ? recurrent_status_name(rst) : rerr};
    }
    if (!has_kv_) {
        return {ExecStatus::Ok, {}};
    }
    if (cfg_.paged_kv) {
        std::string err;
        const PagedKvStatus st = pkv_.rollback_seq_range(seq_id, pos_min, -1, &err);
        if (st != PagedKvStatus::Ok) {
            invalidated_.store(true, std::memory_order_release);
            stats_.context_invalid = true;
            return {ExecStatus::ContextInvalid,
                    "KV rollback failed after recurrent snapshot restore; context invalidated: " + err};
        }
        return {ExecStatus::Ok, {}};
    }
    const KvRollbackStatus st = kv_.rollback_seq_range(seq_id, pos_min, -1);
    if (st != KvRollbackStatus::Ok) {
        invalidated_.store(true, std::memory_order_release);
        stats_.context_invalid = true;
        return {ExecStatus::ContextInvalid,
                "KV rollback failed after recurrent snapshot restore; context invalidated"};
    }
    return {ExecStatus::Ok, {}};
}

ExecResult Qwen2Runner::seq_create(int32_t requested_seq_id, int32_t & out_seq_id) {
    if (invalidated_.load(std::memory_order_acquire)) {
        return {ExecStatus::ContextInvalid, "invalidated context cannot create sequences"};
    }
    std::string err;
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) {
        if (!w4_state_ || !w4_state_->create_seq(requested_seq_id, out_seq_id, err)) {
            return {ExecStatus::InvalidArgument, err};
        }
        samplers_[static_cast<size_t>(out_seq_id)].reset(42u, static_cast<uint64_t>(out_seq_id) + 1u);
        return {ExecStatus::Ok, {}};
    }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) {
        const RecurrentStatus rst = recr_.create_seq(requested_seq_id, out_seq_id, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::OutOfMemory ? ExecStatus::OutOfMemory : ExecStatus::InvalidArgument, err};
        }
        samplers_[static_cast<size_t>(out_seq_id)].reset(42u, static_cast<uint64_t>(out_seq_id) + 1u);
        return {ExecStatus::Ok, {}};
    }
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
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) {
        if (!w4_state_ || !w4_state_->destroy_seq(seq_id, err)) {
            return {ExecStatus::InvalidArgument, err};
        }
        samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
        for (int32_t & os : output_seq_ids_) { if (os == seq_id) { os = -1; } }
        return {ExecStatus::Ok, {}};
    }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) {
        std::string rerr;
        if (recr_.destroy_seq(seq_id, &rerr) != RecurrentStatus::Ok) {
            return {ExecStatus::InvalidArgument, rerr};
        }
        samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
        for (int32_t & os : output_seq_ids_) { if (os == seq_id) { os = -1; } }
        return {ExecStatus::Ok, {}};
    }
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
// [Z10F-W4-DENSE-BEGIN]
    if (is_z10f_w4_) {
        if (!w4_state_ || !w4_state_->reset_seq(seq_id, err)) {
            return {ExecStatus::InvalidArgument, err};
        }
        n_outputs_ = 0; output_seq_ids_.clear(); logits_generation_++;
        samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
        return {ExecStatus::Ok, {}};
    }
// [Z10F-W4-DENSE-END]
    if (!has_kv_) {
        std::string rerr;
        if (recr_.reset_seq(seq_id, &rerr) != RecurrentStatus::Ok) {
            return {ExecStatus::InvalidArgument, rerr};
        }
        release_last_temp_graph();
        invalidate_cached_graph();
        logits_generation_++;
        samplers_[static_cast<size_t>(seq_id)].reset(42u, static_cast<uint64_t>(seq_id) + 1u);
        for (int32_t & os : output_seq_ids_) { if (os == seq_id) { os = -1; } }
        return {ExecStatus::Ok, {}};
    }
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
    if (!has_kv_) {
        const RecurrentStatus rst = recr_.fork_seq_state(src_seq_id, dst_seq_id, prefix_len, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    err.empty() ? recurrent_status_name(rst) : err};
        }
        out_reused_tokens = prefix_len;
        return {ExecStatus::Ok, {}};
    }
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
    if (!has_kv_) {
        if (recr_.set_seq_isolation_domain(seq_id, domain, &err) != RecurrentStatus::Ok) {
            return {ExecStatus::InvalidArgument, err};
        }
        return {ExecStatus::Ok, {}};
    }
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
    if (!has_kv_) {
        if (!recr_.is_seq_active(seq_id)) { return {ExecStatus::InvalidArgument, "inactive or invalid seq_id"}; }
        const RecurrentStatus rst = recr_.seal_prefix_checkpoint(seq_id, prefix_len, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::OutOfMemory ? ExecStatus::OutOfMemory :
                    rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    err.empty() ? recurrent_status_name(rst) : err};
        }
        return {ExecStatus::Ok, {}};
    }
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
    if (!has_kv_) {
        const RecurrentStatus rst = recr_.find_and_restore_prefix_checkpoint(seq_id, tokens, compat_desc_, out_reused_tokens, &err);
        if (rst != RecurrentStatus::Ok) {
            return {rst == RecurrentStatus::IntegrityMismatch ? ExecStatus::InternalError :
                    rst == RecurrentStatus::NoCheckpoint ? ExecStatus::Unsupported : ExecStatus::InvalidArgument,
                    err.empty() ? recurrent_status_name(rst) : err};
        }
        return {ExecStatus::Ok, {}};
    }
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
    if (qsa_active_ && has_kv_ && cfg_.paged_kv && recr_.is_allocated()) {
        bind_qsa_paged_aux_mirror(pkv_, recr_, qsa_dirty_);
    }
    const bool migrate_recr = is_hybrid_ && recr_.is_allocated() && recr_.active_tier() != dst_tier;
    if (migrate_recr && pkv_.has_other_seq_tier_mismatch(seq_id, dst_tier)) {
        return {ExecStatus::Unsupported,
                "hybrid recurrent state is slab-scoped across sequences; cannot migrate single seq_id while another active sequence holds KV on a different tier"};
    }
    std::vector<std::pair<BlockHandle, KvTier>> saved_tiers;
    struct OrigBlockSlot {
        BlockHandle handle;
        uint32_t    slot_index   = 0;
        uint32_t    valid_tokens = 0;
    };
    std::vector<OrigBlockSlot> orig_slots;
    if (migrate_recr && !pkv_.seq_block_tiers(seq_id, saved_tiers)) {
        return {ExecStatus::InternalError, "failed to snapshot sequence KV tiers prior to migration"};
    }
    if (migrate_recr && qsa_active_) {
        for (const auto & [h, orig_tier] : saved_tiers) {
            (void)orig_tier;
            PagedBlockInfo info{};
            if (pkv_.inspect_block(h, info) != PagedKvStatus::Ok) {
                return {ExecStatus::InternalError, "failed to snapshot QSA block slots prior to migration"};
            }
            orig_slots.push_back({h, info.slot_index, info.valid_tokens});
        }
    }
    std::string err;
    // Hybrid rollback via restore_block_tiers requires completed (non-Migrating) KV blocks.
    const bool eff_kv_async = async_transfer && !migrate_recr;
    PagedKvStatus st = PagedKvStatus::Ok;
    if (migrate_recr) {
        ScopedCoordinatedAuxCrossTier guard(pkv_);
        st = pkv_.migrate_seq(seq_id, dst_tier, eff_kv_async, &err);
    } else {
        st = pkv_.migrate_seq(seq_id, dst_tier, eff_kv_async, &err);
    }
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
        const uint32_t bs = pkv_.block_size();
        std::vector<RecurrentStateStore::QsaSlotRemap> qsa_remap;
        if (qsa_active_) {
            qsa_remap.reserve(orig_slots.size());
            for (const auto & ob : orig_slots) {
                PagedBlockInfo post{};
                if (pkv_.inspect_block(ob.handle, post) != PagedKvStatus::Ok) {
                    ScopedCoordinatedAuxCrossTier guard(pkv_);
                    (void)pkv_.restore_block_tiers(saved_tiers, nullptr);
                    invalidated_.store(true, std::memory_order_release);
                    stats_.context_invalid = true;
                    return {ExecStatus::ContextInvalid, "failed to inspect migrated QSA block slot; context invalidated"};
                }
                const uint32_t n_rows = std::min(ob.valid_tokens, bs);
                if (post.slot_index != ob.slot_index && n_rows > 0) {
                    qsa_remap.push_back({ob.slot_index, post.slot_index, n_rows});
                }
            }
        }
        std::string rerr;
        const RecurrentStatus rst = recr_.migrate_all_tier(
            dst_tier, /*verify_checksum=*/true, &rerr, qsa_active_ ? &qsa_remap : nullptr, bs);
        if (rst != RecurrentStatus::Ok) {
            std::string rb_err;
            PagedKvStatus rb_st = PagedKvStatus::Ok;
            {
                ScopedCoordinatedAuxCrossTier guard(pkv_);
                rb_st = pkv_.restore_block_tiers(saved_tiers, &rb_err);
            }
            if (rb_st != PagedKvStatus::Ok) {
                invalidated_.store(true, std::memory_order_release);
                stats_.context_invalid = true;
                return {ExecStatus::ContextInvalid,
                        "recurrent migration failed and KV rollback failed; context invalidated"};
            }
            if (qsa_active_) {
                std::vector<RecurrentStateStore::QsaSlotRemap> rb_remap;
                for (const auto & ob : orig_slots) {
                    PagedBlockInfo rest{};
                    if (pkv_.inspect_block(ob.handle, rest) != PagedKvStatus::Ok) {
                        invalidated_.store(true, std::memory_order_release);
                        stats_.context_invalid = true;
                        return {ExecStatus::ContextInvalid, "failed to inspect restored QSA block slot; context invalidated"};
                    }
                    const uint32_t n_rows = std::min(ob.valid_tokens, bs);
                    if (rest.slot_index != ob.slot_index && n_rows > 0) {
                        rb_remap.push_back({ob.slot_index, rest.slot_index, n_rows});
                    }
                }
                std::string rm_err;
                if (!rb_remap.empty() && recr_.remap_qsa_kpool_slots(rb_remap, bs, &rm_err) != RecurrentStatus::Ok) {
                    invalidated_.store(true, std::memory_order_release);
                    stats_.context_invalid = true;
                    return {ExecStatus::ContextInvalid,
                            "QSA k-pool rollback slot remap failed; context invalidated: " + rm_err};
                }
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
    for (auto & b : hidden_capture_bufs_) { b.n_embd = 0; b.n_tokens = 0; b.data.clear(); }
    logits_generation_++;
    return {ExecStatus::Ok, {}};
}

void Qwen2Runner::cancel() {
    cancel_flag_.store(true, std::memory_order_release);
    if (ple_storage_active_) { ple_table_.cancel(); }
    if (expert_cache_) {
        expert_cache_->cancel_promotions();
    }
    if (glm_coord_) { glm_coord_->cancel(); }
}

void Qwen2Runner::reset_cancel() {
    cancel_flag_.store(false, std::memory_order_release);
    if (ple_storage_active_) { ple_table_.reset_cancel(); }
    if (expert_cache_) {
        expert_cache_->reset_cancel();
    }
    if (glm_coord_) { glm_coord_->reset_cancel(); }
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

bool Qwen2Runner::set_routing_trace_enabled(bool enabled) {
    if (routing_trace_enabled_ == enabled) { return true; }
    if (sched_) {
        if (!recreate_sched(cur_op_offload_)) { return false; }
    } else {
        release_last_temp_graph();
        invalidate_cached_graph();
    }
    routing_trace_enabled_ = enabled;
    if (enabled) { routing_ring_.reserve(cfg_.routing_ring_capacity); }
    return true;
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


#include "zwaan_qwen2_eval_batch.inl"


} // namespace zwaan::native
