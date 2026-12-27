// Zwaan Native Expert Residency Cache — ARGETRC Profile Loader, LFU Policy,
// Background Promoter Thread, and Dynamic Arena Resize (Z6.2 Phases A, D, E).
// Split out of zwaan_expert_cache.cpp to keep each translation unit cohesive and <1000 lines.

#include "zwaan_expert_cache.h"

#include <chrono>
#include <cstring>
#include <fstream>

namespace zwaan::native {

namespace {

inline uint64_t now_us_eclfu() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
}

} // namespace

bool load_argetrc_v1_profile(
        const std::string & path,
        uint32_t            expected_layers,
        uint32_t            expected_experts,
        const std::string & expected_fingerprint,
        ArgetrcProfile &    out,
        std::string *       err_out) {
    out = ArgetrcProfile{};
    if (path.empty()) {
        if (err_out) { *err_out = "empty ARGETRC profile path"; }
        return false;
    }
    std::ifstream fb(path, std::ios::binary);
    if (!fb) {
        if (err_out) { *err_out = "failed to open ARGETRC profile: " + path; }
        return false;
    }
    RoutingTraceFileHeader hdr{};
    fb.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (fb.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
        if (err_out) { *err_out = "truncated ARGETRC header"; }
        return false;
    }
    if (std::memcmp(hdr.magic, "ARGETRC\0", 8) != 0 ||
        hdr.version != 1u ||
        hdr.endian_magic != 0x01020304u ||
        hdr.header_bytes != sizeof(RoutingTraceFileHeader) ||
        hdr.record_bytes != sizeof(RoutingRingEntry)) {
        if (err_out) { *err_out = "invalid ARGETRC v1 header"; }
        return false;
    }
    if (expected_layers > 0 && hdr.n_layers != expected_layers) {
        if (err_out) { *err_out = "ARGETRC n_layers mismatch"; }
        return false;
    }
    if (expected_experts > 0 && hdr.n_experts != expected_experts) {
        if (err_out) { *err_out = "ARGETRC n_experts mismatch"; }
        return false;
    }
    char fp_buf[65]{};
    std::memcpy(fp_buf, hdr.model_fingerprint, 64);
    const std::string fp(fp_buf);
    if (!expected_fingerprint.empty() && !fp.empty()) {
        const size_t cmp_len = std::min<size_t>(fp.size(), expected_fingerprint.size());
        if (cmp_len < 8 || fp.compare(0, cmp_len, expected_fingerprint, 0, cmp_len) != 0) {
            if (err_out) { *err_out = "ARGETRC model_fingerprint mismatch"; }
            return false;
        }
    } else if (!expected_fingerprint.empty() && fp.empty()) {
        if (err_out) { *err_out = "ARGETRC missing model_fingerprint"; }
        return false;
    }
    const uint64_t total_pairs = static_cast<uint64_t>(hdr.n_layers) * static_cast<uint64_t>(hdr.n_experts);
    if (total_pairs == 0 || total_pairs > (1ULL << 24)) {
        if (err_out) { *err_out = "ARGETRC layer*expert count out of range"; }
        return false;
    }
    out.n_layers = hdr.n_layers;
    out.n_experts = hdr.n_experts;
    out.max_k = std::min<uint32_t>(hdr.max_k, 32u);
    out.model_fingerprint = fp;
    out.counts.assign(static_cast<size_t>(total_pairs), 0);

    RoutingRingEntry rec{};
    while (fb.read(reinterpret_cast<char *>(&rec), sizeof(rec))) {
        if (rec.phase != kRoutingPhaseDecode) { continue; }
        if (rec.layer >= hdr.n_layers) { continue; }
        const uint8_t k = std::min<uint8_t>(rec.k, 32u);
        for (uint8_t j = 0; j < k; ++j) {
            const int32_t eid = rec.ids[j];
            if (eid >= 0 && static_cast<uint32_t>(eid) < hdr.n_experts) {
                out.counts[static_cast<size_t>(rec.layer) * hdr.n_experts + static_cast<uint32_t>(eid)]++;
            }
        }
        out.decode_records++;
    }
    if (out.decode_records == 0) {
        if (err_out) { *err_out = "ARGETRC profile has zero decode records"; }
        return false;
    }
    out.ranked_global.reserve(static_cast<size_t>(total_pairs));
    for (uint32_t l = 0; l < hdr.n_layers; ++l) {
        for (uint32_t e = 0; e < hdr.n_experts; ++e) {
            out.ranked_global.emplace_back(static_cast<uint16_t>(l), static_cast<uint16_t>(e));
        }
    }
    const auto & cnts = out.counts;
    const uint32_t ne = hdr.n_experts;
    std::sort(out.ranked_global.begin(), out.ranked_global.end(),
              [&](const std::pair<uint16_t, uint16_t> & a, const std::pair<uint16_t, uint16_t> & b) {
                  const uint64_t ca = cnts[static_cast<size_t>(a.first) * ne + a.second];
                  const uint64_t cb = cnts[static_cast<size_t>(b.first) * ne + b.second];
                  if (ca != cb) { return ca > cb; }
                  if (a.first != b.first) { return a.first < b.first; }
                  return a.second < b.second;
              });
    return true;
}

float ExpertCache::decayed_lfu_score_mut(size_t idx, uint64_t step) {
    if (idx >= lfu_scores_.size()) { return 0.0f; }
    if (idx < lfu_last_decay_step_.size() && cfg_.lfu_decay > 0.0 && cfg_.lfu_decay < 1.0) {
        const uint32_t s32 = static_cast<uint32_t>(step);
        const uint32_t last = lfu_last_decay_step_[idx];
        if (s32 > last) {
            const uint32_t dt = std::min<uint32_t>(s32 - last, 100000u);
            lfu_scores_[idx] *= std::pow(static_cast<float>(cfg_.lfu_decay), static_cast<float>(dt));
            if (lfu_scores_[idx] < 1e-4f) { lfu_scores_[idx] = 0.0f; }
            lfu_last_decay_step_[idx] = s32;
        }
    }
    return lfu_scores_[idx];
}

void ExpertCache::begin_decode_step(uint64_t step) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    if (!active_.load(std::memory_order_acquire)) { return; }
    cur_step_ = step;
    promos_this_step_ = 0;
    tokens_obs_.fetch_add(1, std::memory_order_relaxed);
    // Z10B-14: lazy O(k) decay replaces the eager O(L*E) float sweep in begin_decode_step.
}

void ExpertCache::observe_layer_decode(
        int32_t         layer,
        const int32_t * topk_ids,
        int32_t         k,
        int32_t         n_hits,
        uint64_t        step) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    if (!active_.load(std::memory_order_acquire) || !topk_ids || k <= 0 || layer < 0 || static_cast<uint32_t>(layer) >= n_layers_) { return; }
    hits_.fetch_add(static_cast<uint64_t>(n_hits), std::memory_order_relaxed);
    misses_.fetch_add(static_cast<uint64_t>(k - n_hits), std::memory_order_relaxed);
    if (n_hits == k) { all_k_hits_.fetch_add(1, std::memory_order_relaxed); }
    else if (n_hits == 0) { zero_hits_.fetch_add(1, std::memory_order_relaxed); }
    else { partial_hits_.fetch_add(1, std::memory_order_relaxed); }

    if (cfg_.mode != ExpertCacheMode::Lfu || !raw_descs_[static_cast<size_t>(layer)].valid) { return; }
    for (int32_t j = 0; j < k; ++j) {
        const int32_t eid = topk_ids[j];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts_) { continue; }
        const size_t idx = static_cast<size_t>(layer) * n_experts_ + static_cast<uint32_t>(eid);
        lfu_scores_[idx] = decayed_lfu_score_mut(idx, step) + 1.0f;
        if (idx < lfu_last_decay_step_.size()) { lfu_last_decay_step_[idx] = static_cast<uint32_t>(step); }
    }
    const uint32_t max_promos = cfg_.meta_controller_enabled
        ? meta_ctrl_.current_params().promotion_budget_per_tok
        : cfg_.lfu_max_promos_per_tok;
    if (promos_this_step_ >= max_promos || cancel_flag_.load(std::memory_order_acquire)) { return; }
    // Z10B-01 (P2): fair round-robin rotating layer window eliminates L0-L5 promotion starvation.
    if (cfg_.lfu_fair_layer_rr && n_layers_ > 0) {
        const uint32_t mp = std::max<uint32_t>(1u, max_promos);
        const uint32_t start_l = static_cast<uint32_t>((step * mp) % n_layers_);
        const uint32_t dist = (static_cast<uint32_t>(layer) + n_layers_ - start_l) % n_layers_;
        if (dist >= mp * std::max<uint32_t>(1u, cfg_.lfu_fair_window_mult)) { return; }
    }
    // Consider the highest-scored missed expert in this layer for low-churn promotion.
    int32_t best_eid = -1;
    float best_sc = static_cast<float>(cfg_.lfu_min_admit_score);
    for (int32_t j = 0; j < k; ++j) {
        const int32_t eid = topk_ids[j];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts_) { continue; }
        const size_t idx = static_cast<size_t>(layer) * n_experts_ + static_cast<uint32_t>(eid);
        if (lookup_[idx].load(std::memory_order_acquire) >= 0) { continue; }
        const float sc = decayed_lfu_score_mut(idx, step);
        if (sc >= best_sc) {
            best_sc = sc;
            best_eid = eid;
        }
    }
    if (best_eid >= 0) {
        maybe_schedule_lfu_promo(layer, best_eid, step);
    }
}

void ExpertCache::maybe_schedule_lfu_promo(int32_t layer, int32_t expert_id, uint64_t step) {
    const size_t cand_idx = static_cast<size_t>(layer) * n_experts_ + static_cast<uint32_t>(expert_id);
    const float cand_sc = decayed_lfu_score_mut(cand_idx, step);

    // Prevent queueing the same (layer, expert_id) into two slots concurrently.
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        if (cand_idx < in_flight_promo_.size() && in_flight_promo_[cand_idx]) {
            return;
        }
    }

    // Z10B-32: never evict reserved zero-eviction shadow scratch tail slots.
    const uint32_t main_cap = main_capacity();
    if (main_cap == 0u) { return; }

    // Z10B-32: when shadow slots exist, check total capacity so free main slots aren't missed.
    const bool may_have_free = (shadow_slots_ > 0u)
        ? (resident_slots_.load(std::memory_order_acquire) < arena_.capacity)
        : (resident_slots_.load(std::memory_order_acquire) < main_cap);
    const uint32_t n_scan = may_have_free ? main_cap : std::min<uint32_t>(main_cap, 16u);
    const uint32_t start = victim_scan_cursor_ % main_cap;
    int32_t victim_slot = -1;
    float victim_sc = std::numeric_limits<float>::max();
    uint32_t scanned = 0u;
    for (; scanned < n_scan; ++scanned) {
        const uint32_t si = (start + scanned) % main_cap;
        SlotEntry & s = slots_[si];
        const auto st = static_cast<ExpertSlotState>(s.state.load(std::memory_order_acquire));
        if (st == ExpertSlotState::Free) {
            victim_slot = static_cast<int32_t>(si);
            victim_sc = -1.0f;
            ++scanned;
            break;
        }
        if (st != ExpertSlotState::Ready || s.refcount.load(std::memory_order_acquire) != 0) { continue; }
        if (step >= s.last_promo_step && (step - s.last_promo_step) < cfg_.lfu_cooldown_tokens) { continue; }
        const float ps = (s.layer >= 0 && s.expert_id >= 0)
            ? decayed_lfu_score_mut(static_cast<size_t>(s.layer) * n_experts_ + static_cast<uint32_t>(s.expert_id), step)
            : 0.0f;
        if (ps < victim_sc) {
            victim_sc = ps;
            victim_slot = static_cast<int32_t>(si);
        }
    }
    victim_scan_cursor_ = (start + std::max<uint32_t>(1u, scanned)) % main_cap;
    if (victim_slot < 0) {
        promos_busy_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const double eff_hyst = cfg_.meta_controller_enabled
        ? meta_ctrl_.current_params().admission_aggressiveness
        : cfg_.lfu_hysteresis;
    if (victim_sc >= 0.0f && cand_sc <= static_cast<float>(eff_hyst) * std::max(victim_sc, 1e-6f)) {
        return;
    }

    SlotEntry & vs = slots_[static_cast<size_t>(victim_slot)];
    if (vs.refcount.load(std::memory_order_acquire) != 0) {
        promos_busy_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    int32_t old_l = -1;
    int32_t old_e = -1;
    const auto cur_st = static_cast<ExpertSlotState>(vs.state.load(std::memory_order_acquire));
    if (cur_st == ExpertSlotState::Ready) {
        // Read occupant identity strictly AFTER acquire-loading Ready state (happens-before
        // synchronization with promoter_loop's state.store(Ready, release)).
        old_l = vs.layer;
        old_e = vs.expert_id;
        if (old_l < 0 || old_e < 0) {
            return;
        }
        // Transition Ready -> Evicting and atomically delist from lookup BEFORE queueing overwrite.
        uint8_t exp_ready = static_cast<uint8_t>(ExpertSlotState::Ready);
        if (!vs.state.compare_exchange_strong(exp_ready, static_cast<uint8_t>(ExpertSlotState::Evicting),
                                              std::memory_order_acq_rel, std::memory_order_relaxed)) {
            promos_busy_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        // Re-check refcount after state swap to close lookup/evict race window.
        if (vs.refcount.load(std::memory_order_acquire) != 0) {
            vs.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            promos_busy_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        int32_t exp_slot = victim_slot;
        const bool delisted = lookup_[static_cast<size_t>(old_l) * n_experts_ + static_cast<uint32_t>(old_e)]
            .compare_exchange_strong(exp_slot, -1, std::memory_order_acq_rel, std::memory_order_relaxed);
        if (delisted) {
            resident_slots_.fetch_sub(1, std::memory_order_acq_rel);
            evictions_.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (cur_st == ExpertSlotState::Free) {
        uint8_t exp_free = static_cast<uint8_t>(ExpertSlotState::Free);
        if (!vs.state.compare_exchange_strong(exp_free, static_cast<uint8_t>(ExpertSlotState::Promoting),
                                              std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    } else {
        return;
    }

    PromoJob job{};
    job.slot = static_cast<uint32_t>(victim_slot);
    job.layer = layer;
    job.expert_id = expert_id;
    job.old_layer = old_l;
    job.old_exp = old_e;
    job.step = step;
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        if (cand_idx < in_flight_promo_.size()) {
            in_flight_promo_[cand_idx] = 1;
        }
        promo_q_.push_back(job);
    }
    promos_this_step_++;
    promos_enq_.fetch_add(1, std::memory_order_relaxed);
    promo_cv_.notify_one();
}

void ExpertCache::start_promoter() {
    if (promoter_thread_.joinable()) { return; }
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        stop_promoter_ = false;
    }
    promoter_thread_ = std::thread([this]() { promoter_loop(); });
}

void ExpertCache::stop_promoter() {
    if (promoter_thread_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            stop_promoter_ = true;
        }
        promo_cv_.notify_all();
        promoter_thread_.join();
    }
    // Release any unstarted queued jobs cleanly so resize/teardown never leave stale jobs.
    std::lock_guard<std::mutex> lk(promo_mu_);
    while (!promo_q_.empty()) {
        const PromoJob dropped = promo_q_.front();
        promo_q_.pop_front();
        if (slots_ && dropped.slot < slots_count_) {
            SlotEntry & s = slots_[dropped.slot];
            s.layer = -1;
            s.expert_id = -1;
            s.last_use_event = nullptr;
            s.needs_compute_sync.store(false, std::memory_order_relaxed);
            s.use_pending.store(false, std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
        }
    }
    std::fill(in_flight_promo_.begin(), in_flight_promo_.end(), static_cast<uint8_t>(0));
    promo_inflight_ = 0;
    promo_done_cv_.notify_all();
}

void ExpertCache::flush_promotions() {
    std::unique_lock<std::mutex> lk(promo_mu_);
    promo_done_cv_.wait(lk, [&]() { return (promo_q_.empty() && promo_inflight_ == 0) || stop_promoter_; });
}

uint32_t ExpertCache::try_fill_free_slots_for_prefill(
        int32_t         layer,
        const int32_t * expert_ids,
        int32_t         n_ids,
        uint64_t        step) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return 0; }
    const uint32_t total = n_layers_ * n_experts_;
    if (!active_.load(std::memory_order_acquire) || !expert_ids || n_ids <= 0 ||
        layer < 0 || static_cast<uint32_t>(layer) >= n_layers_ ||
        !raw_descs_[static_cast<size_t>(layer)].valid || !xfer_backend_ || !stage_ptr_ ||
        arena_.capacity < total || resident_slots_.load(std::memory_order_acquire) >= total) {
        return 0;
    }
    if (cancel_flag_.load(std::memory_order_acquire)) { return 0; }
    // Ensure background promoter is completely idle before touching xfer_backend_ / stage_ptr_.
    flush_promotions();

    uint32_t filled = 0;
    uint32_t free_cursor = 0;
    for (int32_t i = 0; i < n_ids; ++i) {
        if (cancel_flag_.load(std::memory_order_acquire)) { break; }
        const int32_t eid = expert_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= n_experts_) { continue; }
        const size_t idx = static_cast<size_t>(layer) * n_experts_ + static_cast<uint32_t>(eid);
        if (lookup_[idx].load(std::memory_order_acquire) >= 0) { continue; }

        int32_t slot = -1;
        while (free_cursor < arena_.capacity) {
            SlotEntry & cand = slots_[free_cursor];
            uint8_t exp_free = static_cast<uint8_t>(ExpertSlotState::Free);
            if (cand.state.compare_exchange_strong(
                    exp_free, static_cast<uint8_t>(ExpertSlotState::Promoting),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                slot = static_cast<int32_t>(free_cursor++);
                break;
            }
            free_cursor++;
        }
        if (slot < 0) { break; }

        SlotEntry & s = slots_[static_cast<size_t>(slot)];
        uint64_t bytes = 0;
        std::string cerr;
        // sync_after=true keeps stage_ptr_ safe across consecutive synchronous fills.
        const bool ok = copy_expert_sync_on_backend(
            xfer_backend_, static_cast<uint32_t>(slot), layer, eid, stage_ptr_, stage_cap_, bytes, &cerr, true);
        if (ok) {
            s.layer = layer;
            s.expert_id = eid;
            s.last_promo_step = step;
            s.last_use_step = step;
            resident_slots_.fetch_add(1, std::memory_order_acq_rel);
            lookup_[idx].store(slot, std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            if (cfg_.mode == ExpertCacheMode::Lfu) {
                lfu_scores_[idx] = std::max(lfu_scores_[idx], 1.0f);
            }
            promo_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            promos_done_.fetch_add(1, std::memory_order_relaxed);
            filled++;
        } else {
            s.layer = -1;
            s.expert_id = -1;
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            promos_fail_.fetch_add(1, std::memory_order_relaxed);
            break;
        }
    }
    return filled;
}

int32_t ExpertCache::try_stage_shadow_expert(int32_t layer, int32_t expert_id, uint64_t step) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return -1; }
    const uint32_t sh_cap = shadow_capacity();
    if (sh_cap == 0u || !active_.load(std::memory_order_acquire) || !xfer_backend_ || !stage_ptr_ ||
        layer < 0 || static_cast<uint32_t>(layer) >= n_layers_ || !raw_descs_[static_cast<size_t>(layer)].valid ||
        expert_id < 0 || static_cast<uint32_t>(expert_id) >= n_experts_) {
        return -1;
    }
    const size_t idx = static_cast<size_t>(layer) * n_experts_ + static_cast<uint32_t>(expert_id);
    if (lookup_[idx].load(std::memory_order_acquire) >= 0) {
        return lookup_[idx].load(std::memory_order_acquire);
    }
    flush_promotions();
    const uint32_t base = main_capacity();
    for (uint32_t k = 0; k < sh_cap; ++k) {
        const uint32_t slot = base + ((shadow_cursor_ + k) % sh_cap);
        SlotEntry & s = slots_[slot];
        if (s.refcount.load(std::memory_order_acquire) != 0) { continue; }
        const auto st = static_cast<ExpertSlotState>(s.state.load(std::memory_order_acquire));
        if (st != ExpertSlotState::Free && st != ExpertSlotState::Ready) { continue; }
        const int32_t old_l = s.layer;
        const int32_t old_e = s.expert_id;
        uint8_t exp_st = static_cast<uint8_t>(st);
        if (!s.state.compare_exchange_strong(exp_st, static_cast<uint8_t>(ExpertSlotState::Promoting),
                                             std::memory_order_acq_rel, std::memory_order_relaxed)) {
            continue;
        }
        // Wait for any in-flight GPU compute reading the previous shadow occupant before overwrite.
        if (s.use_pending.load(std::memory_order_acquire)) {
            const bool force_sync = s.needs_compute_sync.load(std::memory_order_acquire);
            if (!force_sync && s.use_event) {
                ggml_backend_event_synchronize(s.use_event);
            } else if (!force_sync && s.last_use_event) {
                ggml_backend_event_synchronize(s.last_use_event);
            } else if (compute_backend_) {
                ggml_backend_synchronize(compute_backend_);
                null_event_sync_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
            s.last_use_event = nullptr;
            s.needs_compute_sync.store(false, std::memory_order_relaxed);
            s.use_pending.store(false, std::memory_order_release);
        }
        if (st == ExpertSlotState::Ready && old_l >= 0 && old_e >= 0) {
            int32_t exp_slot = static_cast<int32_t>(slot);
            if (lookup_[static_cast<size_t>(old_l) * n_experts_ + static_cast<uint32_t>(old_e)]
                    .compare_exchange_strong(exp_slot, -1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                resident_slots_.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
        uint64_t bytes = 0;
        if (!copy_expert_sync_on_backend(xfer_backend_, slot, layer, expert_id, stage_ptr_, stage_cap_, bytes, nullptr, true)) {
            s.layer = -1;
            s.expert_id = -1;
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            promos_fail_.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        s.layer = layer;
        s.expert_id = expert_id;
        s.last_promo_step = step;
        s.last_use_step = step;
        resident_slots_.fetch_add(1, std::memory_order_acq_rel);
        lookup_[idx].store(static_cast<int32_t>(slot), std::memory_order_release);
        s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
        promo_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        promos_done_.fetch_add(1, std::memory_order_relaxed);
        shadow_cursor_ = (shadow_cursor_ + k + 1u) % sh_cap;
        return static_cast<int32_t>(slot);
    }
    return -1;
}

void ExpertCache::promoter_loop() {
    while (true) {
        PromoJob job{};
        {
            std::unique_lock<std::mutex> lk(promo_mu_);
            promo_cv_.wait(lk, [&]() { return stop_promoter_ || !promo_q_.empty(); });
            if (stop_promoter_) { return; }
            job = promo_q_.front();
            promo_q_.pop_front();
            promo_inflight_++;
        }

        SlotEntry & s = slots_[job.slot];
        // Wait for any in-flight GPU compute reading the evicted occupant before overwriting slot.
        // If backend event creation failed (use_event==nullptr and no caller event), fail closed
        // with a full compute-backend stream synchronization rather than skipping the wait.
        if (s.use_pending.load(std::memory_order_acquire)) {
            const uint64_t tw0 = now_us_eclfu();
            const bool force_sync = s.needs_compute_sync.load(std::memory_order_acquire);
            if (!force_sync && s.use_event) {
                ggml_backend_event_synchronize(s.use_event);
            } else if (!force_sync && s.last_use_event) {
                ggml_backend_event_synchronize(s.last_use_event);
            } else if (compute_backend_) {
                ggml_backend_synchronize(compute_backend_);
                null_event_sync_fallbacks_.fetch_add(1, std::memory_order_relaxed);
            }
            s.last_use_event = nullptr;
            s.needs_compute_sync.store(false, std::memory_order_relaxed);
            s.use_pending.store(false, std::memory_order_release);
            promo_wait_evict_us_.fetch_add(now_us_eclfu() - tw0, std::memory_order_relaxed);
        }

        // Preserve exclusive slot ownership throughout Evicting -> Promoting -> Ready!
        // Never publish Free before checking cancel/fail; only transition to Free when
        // abandoning this slot on cancel, injected failure, or DMA error.
        s.layer = -1;
        s.expert_id = -1;

        if (cancel_flag_.load(std::memory_order_acquire) || fail_next_promo_.exchange(false, std::memory_order_acq_rel)) {
            s.last_promo_step = 0;
            s.last_use_step = 0;
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            promos_fail_.fetch_add(1, std::memory_order_relaxed);
        } else {
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Promoting), std::memory_order_release);
            const uint64_t td0 = now_us_eclfu();
            uint64_t bytes = 0;
            std::string cerr;
            const bool ok = copy_expert_sync_on_backend(
                xfer_backend_, job.slot, job.layer, job.expert_id, stage_ptr_, stage_cap_, bytes, &cerr,
                /*sync_after=*/(s.ready_event == nullptr));
            if (ok) {
                if (s.ready_event) {
                    ggml_backend_event_record(s.ready_event, xfer_backend_);
                    ggml_backend_event_synchronize(s.ready_event);
                }
                const uint64_t dt = now_us_eclfu() - td0;
                promo_dma_us_.fetch_add(dt, std::memory_order_relaxed);
                promo_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                s.layer = job.layer;
                s.expert_id = job.expert_id;
                s.last_promo_step = job.step;
                s.last_use_step = job.step;
                // Publication ordering invariant:
                //   1. Occupant metadata (layer, expert_id, step) written first.
                //   2. resident_slots_ incremented and lookup_[l, e] published BEFORE state=Ready.
                //      Any lookup_and_acquire seeing lookup_ before Ready still checks state==Ready
                //      and safely treats it as a miss.
                //   3. state.store(Ready, release) is the SINGLE linearization point enabling
                //      both decode hits and future eviction, guaranteeing lookup_[l, e] is ALREADY
                //      populated before any evictor can observe Ready and CAS-delist it.
                resident_slots_.fetch_add(1, std::memory_order_acq_rel);
                lookup_[static_cast<size_t>(job.layer) * n_experts_ + static_cast<uint32_t>(job.expert_id)]
                    .store(static_cast<int32_t>(job.slot), std::memory_order_release);
                s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
                promos_done_.fetch_add(1, std::memory_order_relaxed);
            } else {
                s.last_promo_step = 0;
                s.last_use_step = 0;
                s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
                promos_fail_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            const size_t idx = static_cast<size_t>(job.layer) * n_experts_ + static_cast<uint32_t>(job.expert_id);
            if (idx < in_flight_promo_.size()) {
                in_flight_promo_[idx] = 0;
            }
            promo_inflight_--;
        }
        promo_done_cv_.notify_all();
    }
}

bool ExpertCache::resize_slots(uint32_t new_slots, std::string * err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::resize_slots"; }
        return false;
    }
    if (!model_ || !gpu_dev_ || !compute_backend_ || !xfer_backend_ || !lookup_ || !stage_ptr_) {
        if (err_out) { *err_out = "expert cache not initialized for resize"; }
        return false;
    }
    stop_promoter();
    ggml_backend_synchronize(compute_backend_);
    if (xfer_backend_ != compute_backend_) {
        ggml_backend_synchronize(xfer_backend_);
    }

    // Preserve currently resident experts (sorted by highest LFU score) if shrinking or growing.
    struct SavedExpert {
        float    score;
        int32_t  layer;
        int32_t  expert_id;
        uint64_t last_use_step;
        uint64_t last_promo_step;
    };
    std::vector<SavedExpert> saved;
    if (slots_ && new_slots > 0) {
        saved.reserve(slots_count_);
        for (size_t i = 0; i < slots_count_; ++i) {
            const auto st = static_cast<ExpertSlotState>(slots_[i].state.load(std::memory_order_acquire));
            if ((st == ExpertSlotState::Ready || st == ExpertSlotState::InUse) &&
                slots_[i].layer >= 0 && slots_[i].expert_id >= 0) {
                const float sc = decayed_lfu_score_mut(
                    static_cast<size_t>(slots_[i].layer) * n_experts_ + static_cast<uint32_t>(slots_[i].expert_id),
                    cur_step_);
                saved.push_back({sc, slots_[i].layer, slots_[i].expert_id,
                                 slots_[i].last_use_step, slots_[i].last_promo_step});
            }
        }
        std::stable_sort(saved.begin(), saved.end(), [](const SavedExpert & a, const SavedExpert & b) {
            return a.score > b.score;
        });
    }

    const size_t total_pairs = static_cast<size_t>(n_layers_) * static_cast<size_t>(n_experts_);
    for (size_t i = 0; i < total_pairs; ++i) {
        lookup_[i].store(-1, std::memory_order_release);
    }
    free_arena();
    auto sync_layout_after_resize = [&](uint32_t cap) {
        shadow_slots_ = (cfg_.shadow_scratch_slots > 0u && cap > 1u)
            ? std::min<uint32_t>(cfg_.shadow_scratch_slots, cap - 1u)
            : 0u;
        shadow_cursor_ = 0u;
        victim_scan_cursor_ = 0u;
        if (cfg_.meta_controller_enabled) {
            ExpertCacheControlBounds b{};
            b.max_capacity_slots = (cap > shadow_slots_) ? (cap - shadow_slots_) : 0u;
            meta_ctrl_.set_capacity_bounds(b);
        }
    };
    if (new_slots == 0) {
        sync_layout_after_resize(0u);
        active_.store(false, std::memory_order_release);
        status_reason_.store("resized_to_zero", std::memory_order_release);
        return true;
    }
    if (!allocate_arena(new_slots, err_out)) {
        sync_layout_after_resize(0u);
        active_.store(false, std::memory_order_release);
        status_reason_.store("resize_alloc_failed", std::memory_order_release);
        return false;
    }
    sync_layout_after_resize(arena_.capacity);
    uint32_t placed = 0;
    for (const auto & se : saved) {
        if (placed >= new_slots) { break; }
        uint64_t bytes = 0;
        if (copy_expert_sync_on_backend(xfer_backend_, placed, se.layer, se.expert_id, stage_ptr_, stage_cap_, bytes, nullptr)) {
            slots_[placed].layer = se.layer;
            slots_[placed].expert_id = se.expert_id;
            slots_[placed].last_use_step = se.last_use_step;
            slots_[placed].last_promo_step = se.last_promo_step;
            lookup_[static_cast<size_t>(se.layer) * n_experts_ + static_cast<uint32_t>(se.expert_id)]
                .store(static_cast<int32_t>(placed), std::memory_order_release);
            slots_[placed].state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            placed++;
        }
    }
    if (placed > 0) { ggml_backend_synchronize(xfer_backend_); }
    resident_slots_.store(placed, std::memory_order_release);
    status_reason_.store("resized", std::memory_order_release);
    active_.store(true, std::memory_order_release);
    if (cfg_.mode == ExpertCacheMode::Lfu) {
        start_promoter();
    }
    return true;
}

bool ExpertCache::enforce_vram_reserve(std::string * err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::enforce_vram_reserve"; }
        return false;
    }
    if (!active_.load(std::memory_order_acquire) || !gpu_dev_ || arena_.capacity == 0 || slot_bytes_ == 0 || cfg_.vram_reserve_bytes == 0) {
        return false;
    }
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gpu_dev_, &free_vram, &total_vram);
    if (total_vram == 0 || static_cast<uint64_t>(free_vram) >= cfg_.vram_reserve_bytes) {
        return false;
    }
    constexpr uint64_t kHysteresisBytes = 16ULL << 20;
    const uint32_t cur_cap = arena_.capacity;
    const uint32_t target = compute_vram_pressure_target_slots(
        static_cast<uint64_t>(free_vram),
        cfg_.vram_reserve_bytes,
        kHysteresisBytes,
        slot_bytes_,
        cur_cap);
    if (target >= cur_cap) {
        return false;
    }
    std::string rerr;
    const bool ok = resize_slots(target, &rerr);
    vram_pressure_shrinks_.fetch_add(1, std::memory_order_relaxed);
    if (!ok || target == 0) {
        status_reason_.store("vram_pressure_released", std::memory_order_release);
        if (!ok && err_out) { *err_out = rerr; }
        return true;
    }
    // Verify post-shrink headroom (guards against driver pool fragmentation or a
    // second external GPU allocation arriving during resize). Bounded to one retry.
    size_t post_free = 0, post_total = 0;
    ggml_backend_dev_memory(gpu_dev_, &post_free, &post_total);
    if (post_total > 0 && static_cast<uint64_t>(post_free) < cfg_.vram_reserve_bytes) {
        const uint32_t target2 = compute_vram_pressure_target_slots(
            static_cast<uint64_t>(post_free),
            cfg_.vram_reserve_bytes,
            kHysteresisBytes,
            slot_bytes_,
            arena_.capacity);
        const uint32_t final_target = (target2 < arena_.capacity) ? target2 : 0u;
        const bool ok2 = resize_slots(final_target, &rerr);
        vram_pressure_shrinks_.fetch_add(1, std::memory_order_relaxed);
        if (!ok2 && err_out) { *err_out = rerr; }
        status_reason_.store(active_.load(std::memory_order_acquire) ? "vram_pressure_shrunk" : "vram_pressure_released",
                             std::memory_order_release);
        return true;
    }
    status_reason_.store("vram_pressure_shrunk", std::memory_order_release);
    return true;
}

MetaPolicyDecision ExpertCache::update_meta_controller(const MetaCacheSignals & sig) {
    MetaPolicyDecision out{};
    out.policy = meta_ctrl_.current_policy();
    out.params = meta_ctrl_.current_params();
    if (!cfg_.meta_controller_enabled) {
        out.reason = "meta_controller_disabled";
        return out;
    }
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        out.reason = "decode_owner_violation";
        return out;
    }
    ExpertCacheControlBounds b{};
    b.max_capacity_slots = main_capacity();
    meta_ctrl_.set_capacity_bounds(b);
    return meta_ctrl_.update(sig);
}

} // namespace zwaan::native
