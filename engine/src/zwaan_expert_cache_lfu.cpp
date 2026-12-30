// Zwaan Native Expert Residency Cache — ARGETRC Profile Loader, Group-Isolated LFU Policy,
// Background Promoter Thread, and Byte-Budgeted Dynamic Arena Resize (Z6.2 / Z10F).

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

void ExpertCache::sync_meta_and_shadow_after_resize() {
    uint32_t total_shadow = 0;
    uint32_t total_main = 0;
    for (auto & gp : groups_) {
        if (!gp) { continue; }
        const uint32_t cap = gp->active ? gp->capacity.load(std::memory_order_acquire) : 0u;
        const uint32_t sh = (cfg_.shadow_scratch_slots > 0u && cap > 1u)
            ? std::min<uint32_t>(cfg_.shadow_scratch_slots, cap - 1u)
            : 0u;
        gp->shadow_slots.store(sh, std::memory_order_release);
        const uint32_t mc = (cap > sh) ? (cap - sh) : 0u;
        gp->main_cap.store(mc, std::memory_order_release);
        gp->shadow_cursor = 0u;
        gp->victim_scan_cursor = 0u;
        total_shadow += sh;
        total_main += mc;
    }
    shadow_slots_.store(total_shadow, std::memory_order_release);
    if (cfg_.meta_controller_enabled) {
        ExpertCacheControlBounds b{};
        b.max_capacity_slots = total_main;
        meta_ctrl_.set_capacity_bounds(b);
    }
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
    const uint64_t now = now_us_eclfu();
    if (last_step_t_us_ > 0 && step == cur_step_ + 1u && now > last_step_t_us_) {
        const uint64_t dt = now - last_step_t_us_;
        if (dt < 10000000ULL) {
            step_ema_us_ = (step_ema_us_ <= 0.0)
                ? static_cast<double>(dt)
                : (0.8 * step_ema_us_ + 0.2 * static_cast<double>(dt));
        }
    }
    last_step_t_us_ = now;
    cur_step_ = step;
    promos_this_step_ = 0;
    tokens_obs_.fetch_add(1, std::memory_order_relaxed);
    if (adaptive_promo_active()) {
        update_adaptive_promo_budget();
    }
}

void ExpertCache::observe_layer_decode(
        int32_t         layer,
        const int32_t * topk_ids,
        int32_t         k,
        int32_t         n_hits,
        uint64_t        step) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    if (!active_.load(std::memory_order_acquire) || !topk_ids || k <= 0 || layer < 0 ||
        static_cast<uint32_t>(layer) >= n_layers_) {
        return;
    }
    const size_t li = static_cast<size_t>(layer);
    const uint64_t uh = static_cast<uint64_t>(std::max<int32_t>(0, n_hits));
    const uint64_t um = static_cast<uint64_t>(std::max<int32_t>(0, k - n_hits));
    hits_.fetch_add(uh, std::memory_order_relaxed);
    misses_.fetch_add(um, std::memory_order_relaxed);
    if (layer_hits_)   { layer_hits_[li].fetch_add(uh, std::memory_order_relaxed); }
    if (layer_misses_) { layer_misses_[li].fetch_add(um, std::memory_order_relaxed); }
    if (n_hits == k)      { all_k_hits_.fetch_add(1, std::memory_order_relaxed); }
    else if (n_hits == 0) { zero_hits_.fetch_add(1, std::memory_order_relaxed); }
    else                  { partial_hits_.fetch_add(1, std::memory_order_relaxed); }

    const int32_t gid = group_for_layer(layer);
    if (gid >= 0 && static_cast<size_t>(gid) < groups_.size()) {
        auto & gs = *groups_[static_cast<size_t>(gid)];
        const uint64_t sb = gs.key.slot_bytes();
        gs.hits.fetch_add(uh, std::memory_order_relaxed);
        gs.misses.fetch_add(um, std::memory_order_relaxed);
        gs.hit_bytes.fetch_add(uh * sb, std::memory_order_relaxed);
        gs.miss_bytes.fetch_add(um * sb, std::memory_order_relaxed);
        hit_bytes_.fetch_add(uh * sb, std::memory_order_relaxed);
        miss_bytes_.fetch_add(um * sb, std::memory_order_relaxed);
    }
    if (cfg_.mode != ExpertCacheMode::Lfu || gid < 0 || !raw_descs_[li].valid) { return; }

    const uint32_t layer_ne = layer_n_experts_[li];
    for (int32_t j = 0; j < k; ++j) {
        const int32_t eid = topk_ids[j];
        if (eid < 0 || static_cast<uint32_t>(eid) >= layer_ne) { continue; }
        const size_t idx = pair_index(layer, eid);
        lfu_scores_[idx] = decayed_lfu_score_mut(idx, step) + 1.0f;
        if (idx < lfu_last_decay_step_.size()) { lfu_last_decay_step_[idx] = static_cast<uint32_t>(step); }
    }
    const bool adapt = adaptive_promo_active();
    uint32_t max_promos = cfg_.lfu_max_promos_per_tok;
    if (cfg_.meta_controller_enabled) {
        std::lock_guard<std::mutex> lk(promo_mu_);
        max_promos = meta_ctrl_.current_params().promotion_budget_per_tok;
    } else if (adapt) {
        max_promos = last_adaptive_budget_.load(std::memory_order_relaxed);
    }
    if (promos_this_step_ >= max_promos || cancel_flag_.load(std::memory_order_acquire)) { return; }
    if (cfg_.lfu_fair_layer_rr && n_layers_ > 0) {
        const uint32_t mp = std::max<uint32_t>(1u, max_promos);
        const uint32_t start_l = static_cast<uint32_t>((step * mp) % n_layers_);
        const uint32_t dist = (static_cast<uint32_t>(layer) + n_layers_ - start_l) % n_layers_;
        if (dist >= mp * std::max<uint32_t>(1u, cfg_.lfu_fair_window_mult)) { return; }
    }
    bool grp_has_free = false;
    if (adapt) {
        std::lock_guard<std::mutex> lk(promo_mu_);
        grp_has_free = !groups_[static_cast<size_t>(gid)]->free_slots.empty();
    }
    int32_t best_eid = -1;
    // Admit first-sight misses into free slots in adaptive mode so cold caches fill VRAM instead of idling.
    float best_sc = (adapt && grp_has_free) ? 1.0f : static_cast<float>(cfg_.lfu_min_admit_score);
    for (int32_t j = 0; j < k; ++j) {
        const int32_t eid = topk_ids[j];
        if (eid < 0 || static_cast<uint32_t>(eid) >= layer_ne) { continue; }
        const size_t idx = pair_index(layer, eid);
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
    std::lock_guard<std::mutex> elastic_lk(elastic_op_mu_);
    const int32_t gid = group_for_layer(layer);
    if (gid < 0 || static_cast<size_t>(gid) >= groups_.size()) { return; }
    GroupState & gs = *groups_[static_cast<size_t>(gid)];
    const uint32_t main_cap = gs.main_cap.load(std::memory_order_acquire);
    if (!gs.active || main_cap == 0u) { return; }

    const size_t cand_idx = pair_index(layer, expert_id);
    const float cand_sc = decayed_lfu_score_mut(cand_idx, step);
    {
        // O(1) free-slot fast path: pop directly from per-group freelist without scanning main_cap.
        bool enqueued = false;
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            if (cand_idx < in_flight_promo_.size() && in_flight_promo_[cand_idx]) {
                return;
            }
            while (!gs.free_slots.empty()) {
                const uint32_t si = gs.free_slots.back();
                gs.free_slots.pop_back();
                if (si < gs.slot_base || si >= gs.slot_base + main_cap || si >= slots_count_) { continue; }
                SlotEntry & s = slots_[si];
                if (s.refcount.load(std::memory_order_acquire) != 0) { continue; }
                uint8_t exp_free = static_cast<uint8_t>(ExpertSlotState::Free);
                if (s.state.compare_exchange_strong(exp_free, static_cast<uint8_t>(ExpertSlotState::Promoting),
                                                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    PromoJob job{si, layer, expert_id, -1, -1, step};
                    if (cand_idx < in_flight_promo_.size()) { in_flight_promo_[cand_idx] = 1; }
                    promo_q_.push_back(job);
                    enqueued = true;
                    break;
                }
            }
        }
        if (enqueued) {
            promos_this_step_++;
            promos_enq_.fetch_add(1, std::memory_order_relaxed);
            promo_cv_.notify_one();
            return;
        }
    }

    // Freelist empty: bounded O(1) (<=16 slots) eviction scan over main arena.
    const uint32_t n_scan = std::min<uint32_t>(main_cap, 16u);
    const uint32_t start = gs.victim_scan_cursor % main_cap;
    int32_t victim_slot = -1;
    float victim_sc = std::numeric_limits<float>::max();
    uint32_t scanned = 0u;
    for (; scanned < n_scan; ++scanned) {
        const uint32_t si = gs.slot_base + ((start + scanned) % main_cap);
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
        const int32_t sl = s.layer.load(std::memory_order_acquire);
        const int32_t se = s.expert_id.load(std::memory_order_acquire);
        const float ps = (sl >= 0 && se >= 0) ? decayed_lfu_score_mut(pair_index(sl, se), step) : 0.0f;
        if (ps < victim_sc) {
            victim_sc = ps;
            victim_slot = static_cast<int32_t>(si);
        }
    }
    gs.victim_scan_cursor = (start + std::max<uint32_t>(1u, scanned)) % main_cap;
    if (victim_slot < 0) {
        promos_busy_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const double eff_hyst = cfg_.meta_controller_enabled
        ? [&]() { std::lock_guard<std::mutex> lk(promo_mu_); return meta_ctrl_.current_params().admission_aggressiveness; }()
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
        old_l = vs.layer.load(std::memory_order_acquire);
        old_e = vs.expert_id.load(std::memory_order_acquire);
        if (old_l < 0 || old_e < 0) { return; }
        uint8_t exp_ready = static_cast<uint8_t>(ExpertSlotState::Ready);
        if (!vs.state.compare_exchange_strong(exp_ready, static_cast<uint8_t>(ExpertSlotState::Evicting),
                                              std::memory_order_acq_rel, std::memory_order_relaxed)) {
            promos_busy_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (vs.refcount.load(std::memory_order_acquire) != 0) {
            vs.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            promos_busy_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        int32_t exp_slot = victim_slot;
        const bool delisted = lookup_[pair_index(old_l, old_e)]
            .compare_exchange_strong(exp_slot, -1, std::memory_order_acq_rel, std::memory_order_relaxed);
        if (delisted) {
            gs.resident_slots.fetch_sub(1, std::memory_order_acq_rel);
            gs.evictions.fetch_add(1, std::memory_order_relaxed);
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
    std::lock_guard<std::mutex> lk(promo_mu_);
    while (!promo_q_.empty()) {
        const PromoJob dropped = promo_q_.front();
        promo_q_.pop_front();
        if (slots_ && dropped.slot < slots_count_) {
            SlotEntry & s = slots_[dropped.slot];
            s.layer.store(-1, std::memory_order_release);
            s.expert_id.store(-1, std::memory_order_release);
            s.last_use_event = nullptr;
            s.needs_compute_sync.store(false, std::memory_order_relaxed);
            s.use_pending.store(false, std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            if (s.group_id >= 0 && static_cast<size_t>(s.group_id) < groups_.size()) {
                auto & gs = *groups_[static_cast<size_t>(s.group_id)];
                if (dropped.slot >= gs.slot_base && dropped.slot < gs.slot_base + gs.main_cap.load(std::memory_order_acquire)) {
                    gs.free_slots.push_back(dropped.slot);
                }
            }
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
    std::lock_guard<std::mutex> elastic_lk(elastic_op_mu_);
    if (!active_.load(std::memory_order_acquire) || !expert_ids || n_ids <= 0 ||
        layer < 0 || static_cast<uint32_t>(layer) >= n_layers_ ||
        !raw_descs_[static_cast<size_t>(layer)].valid || !xfer_backend_ || !stage_ptr_) {
        return 0;
    }
    const int32_t gid = group_for_layer(layer);
    if (gid < 0 || static_cast<size_t>(gid) >= groups_.size()) { return 0; }
    GroupState & gs = *groups_[static_cast<size_t>(gid)];
    const uint32_t gs_cap = gs.capacity.load(std::memory_order_acquire);
    if (!gs.active || gs_cap < gs.total_experts ||
        gs.resident_slots.load(std::memory_order_acquire) >= gs.total_experts ||
        cancel_flag_.load(std::memory_order_acquire)) {
        return 0;
    }
    flush_promotions();

    const uint32_t layer_ne = layer_n_experts_[static_cast<size_t>(layer)];
    const uint32_t shadow_base = gs.slot_base + gs.main_cap.load(std::memory_order_acquire);
    const uint32_t end_slot = gs.slot_base + gs_cap;
    uint32_t filled = 0;
    uint32_t shadow_cursor = shadow_base;
    for (int32_t i = 0; i < n_ids; ++i) {
        if (cancel_flag_.load(std::memory_order_acquire)) { break; }
        const int32_t eid = expert_ids[i];
        if (eid < 0 || static_cast<uint32_t>(eid) >= layer_ne) { continue; }
        const size_t idx = pair_index(layer, eid);
        if (lookup_[idx].load(std::memory_order_acquire) >= 0) { continue; }

        int32_t slot = -1;
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            while (!gs.free_slots.empty()) {
                const uint32_t si = gs.free_slots.back();
                gs.free_slots.pop_back();
                if (si < gs.slot_base || si >= shadow_base || si >= slots_count_) { continue; }
                uint8_t exp_free = static_cast<uint8_t>(ExpertSlotState::Free);
                if (slots_[si].state.compare_exchange_strong(
                        exp_free, static_cast<uint8_t>(ExpertSlotState::Promoting),
                        std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    slot = static_cast<int32_t>(si);
                    break;
                }
            }
        }
        while (slot < 0 && shadow_cursor < end_slot) {
            SlotEntry & cand = slots_[shadow_cursor];
            uint8_t exp_free = static_cast<uint8_t>(ExpertSlotState::Free);
            if (cand.state.compare_exchange_strong(
                    exp_free, static_cast<uint8_t>(ExpertSlotState::Promoting),
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                slot = static_cast<int32_t>(shadow_cursor++);
                break;
            }
            shadow_cursor++;
        }
        if (slot < 0) { break; }

        SlotEntry & s = slots_[static_cast<size_t>(slot)];
        uint64_t bytes = 0;
        std::string cerr;
        const bool ok = copy_expert_sync_on_backend(
            xfer_backend_, static_cast<uint32_t>(slot), layer, eid, stage_ptr_, stage_cap_, bytes, &cerr, true);
        if (ok) {
            s.layer.store(layer, std::memory_order_release);
            s.expert_id.store(eid, std::memory_order_release);
            s.last_promo_step = step;
            s.last_use_step = step;
            gs.resident_slots.fetch_add(1, std::memory_order_acq_rel);
            resident_slots_.fetch_add(1, std::memory_order_acq_rel);
            lookup_[idx].store(slot, std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
            if (cfg_.mode == ExpertCacheMode::Lfu) {
                lfu_scores_[idx] = std::max(lfu_scores_[idx], 1.0f);
            }
            gs.promo_bytes.fetch_add(bytes, std::memory_order_relaxed);
            gs.promos_done.fetch_add(1, std::memory_order_relaxed);
            promo_bytes_.fetch_add(bytes, std::memory_order_relaxed);
            promos_done_.fetch_add(1, std::memory_order_relaxed);
            filled++;
        } else {
            s.layer.store(-1, std::memory_order_release);
            s.expert_id.store(-1, std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            if (static_cast<uint32_t>(slot) >= gs.slot_base && static_cast<uint32_t>(slot) < shadow_base) {
                std::lock_guard<std::mutex> lk(promo_mu_);
                gs.free_slots.push_back(static_cast<uint32_t>(slot));
            }
            gs.promos_fail.fetch_add(1, std::memory_order_relaxed);
            promos_fail_.fetch_add(1, std::memory_order_relaxed);
            break;
        }
    }
    return filled;
}

int32_t ExpertCache::try_stage_shadow_expert(int32_t layer, int32_t expert_id, uint64_t step) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return -1; }
    std::lock_guard<std::mutex> elastic_lk(elastic_op_mu_);
    if (!active_.load(std::memory_order_acquire) || !xfer_backend_ || !stage_ptr_ ||
        layer < 0 || static_cast<uint32_t>(layer) >= n_layers_ ||
        !raw_descs_[static_cast<size_t>(layer)].valid ||
        expert_id < 0 || static_cast<uint32_t>(expert_id) >= layer_n_experts_[static_cast<size_t>(layer)]) {
        return -1;
    }
    const int32_t gid = group_for_layer(layer);
    if (gid < 0 || static_cast<size_t>(gid) >= groups_.size()) { return -1; }
    GroupState & gs = *groups_[static_cast<size_t>(gid)];
    const uint32_t sh_cap = gs.shadow_slots.load(std::memory_order_acquire);
    if (!gs.active || sh_cap == 0u) { return -1; }

    const size_t idx = pair_index(layer, expert_id);
    if (lookup_[idx].load(std::memory_order_acquire) >= 0) {
        return lookup_[idx].load(std::memory_order_acquire);
    }
    flush_promotions();
    const uint32_t base = gs.slot_base + gs.main_cap.load(std::memory_order_acquire);
    for (uint32_t k = 0; k < sh_cap; ++k) {
        const uint32_t slot = base + ((gs.shadow_cursor + k) % sh_cap);
        SlotEntry & s = slots_[slot];
        if (s.refcount.load(std::memory_order_acquire) != 0) { continue; }
        const auto st = static_cast<ExpertSlotState>(s.state.load(std::memory_order_acquire));
        if (st != ExpertSlotState::Free && st != ExpertSlotState::Ready) { continue; }
        const int32_t old_l = s.layer.load(std::memory_order_acquire);
        const int32_t old_e = s.expert_id.load(std::memory_order_acquire);
        uint8_t exp_st = static_cast<uint8_t>(st);
        if (!s.state.compare_exchange_strong(exp_st, static_cast<uint8_t>(ExpertSlotState::Promoting),
                                             std::memory_order_acq_rel, std::memory_order_relaxed)) {
            continue;
        }
        wait_slot_use_complete(s);
        if (st == ExpertSlotState::Ready && old_l >= 0 && old_e >= 0) {
            int32_t exp_slot = static_cast<int32_t>(slot);
            if (lookup_[pair_index(old_l, old_e)]
                    .compare_exchange_strong(exp_slot, -1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                gs.resident_slots.fetch_sub(1, std::memory_order_acq_rel);
                resident_slots_.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
        uint64_t bytes = 0;
        if (!copy_expert_sync_on_backend(xfer_backend_, slot, layer, expert_id, stage_ptr_, stage_cap_, bytes, nullptr, true)) {
            s.layer.store(-1, std::memory_order_release);
            s.expert_id.store(-1, std::memory_order_release);
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            gs.promos_fail.fetch_add(1, std::memory_order_relaxed);
            promos_fail_.fetch_add(1, std::memory_order_relaxed);
            return -1;
        }
        s.layer.store(layer, std::memory_order_release);
        s.expert_id.store(expert_id, std::memory_order_release);
        s.last_promo_step = step;
        s.last_use_step = step;
        gs.resident_slots.fetch_add(1, std::memory_order_acq_rel);
        resident_slots_.fetch_add(1, std::memory_order_acq_rel);
        lookup_[idx].store(static_cast<int32_t>(slot), std::memory_order_release);
        s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
        gs.promo_bytes.fetch_add(bytes, std::memory_order_relaxed);
        gs.promos_done.fetch_add(1, std::memory_order_relaxed);
        promo_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        promos_done_.fetch_add(1, std::memory_order_relaxed);
        gs.shadow_cursor = (gs.shadow_cursor + k + 1u) % sh_cap;
        return static_cast<int32_t>(slot);
    }
    return -1;
}

void ExpertCache::promoter_loop() {
    while (true) {
        PromoJob job{};
        {
            std::unique_lock<std::mutex> lk(promo_mu_);
            promo_cv_.wait(lk, [&]() { return stop_promoter_ || (promo_pause_count_ == 0u && !promo_q_.empty()); });
            if (stop_promoter_) { return; }
            job = promo_q_.front();
            promo_q_.pop_front();
            promo_inflight_++;
        }

        SlotEntry & s = slots_[job.slot];
        GroupState * gs = (s.group_id >= 0 && static_cast<size_t>(s.group_id) < groups_.size())
            ? groups_[static_cast<size_t>(s.group_id)].get() : nullptr;
        const uint64_t twall0 = now_us_eclfu();
        uint64_t promo_done_bytes = 0u;

        if (s.use_pending.load(std::memory_order_acquire)) {
            const uint64_t tw0 = now_us_eclfu();
            wait_slot_use_complete(s);
            promo_wait_evict_us_.fetch_add(now_us_eclfu() - tw0, std::memory_order_relaxed);
        }

        s.layer.store(-1, std::memory_order_release);
        s.expert_id.store(-1, std::memory_order_release);

        bool returned_free = false;
        uint64_t dma_dt_us = 0u;
        if (cancel_flag_.load(std::memory_order_acquire) || fail_next_promo_.exchange(false, std::memory_order_acq_rel)) {
            s.last_promo_step = 0;
            s.last_use_step = 0;
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
            returned_free = true;
            if (gs) { gs->promos_fail.fetch_add(1, std::memory_order_relaxed); }
            promos_fail_.fetch_add(1, std::memory_order_relaxed);
        } else {
            s.state.store(static_cast<uint8_t>(ExpertSlotState::Promoting), std::memory_order_release);
            const uint64_t td0 = now_us_eclfu();
            uint64_t bytes = 0;
            std::string cerr;
            ggml_backend_event_t rev = ensure_slot_event(s.ready_event);
            const bool ok = copy_expert_sync_on_backend(
                xfer_backend_, job.slot, job.layer, job.expert_id, stage_ptr_, stage_cap_, bytes, &cerr,
                /*sync_after=*/(rev == nullptr));
            if (ok) {
                if (rev) {
                    ggml_backend_event_record(rev, xfer_backend_);
                    ggml_backend_event_synchronize(rev);
                }
                const uint64_t dt = now_us_eclfu() - td0;
                dma_dt_us = now_us_eclfu() - twall0; // full promo wall cost (evict wait + staging memcpy + DMA + sync)
                promo_done_bytes = bytes;
                promo_dma_us_.fetch_add(dt, std::memory_order_relaxed);
                promo_bytes_.fetch_add(bytes, std::memory_order_relaxed);
                if (gs) {
                    gs->promo_dma_us.fetch_add(dt, std::memory_order_relaxed);
                    gs->promo_bytes.fetch_add(bytes, std::memory_order_relaxed);
                }
                s.layer.store(job.layer, std::memory_order_release);
                s.expert_id.store(job.expert_id, std::memory_order_release);
                s.last_promo_step = job.step;
                s.last_use_step = job.step;
                if (gs) { gs->resident_slots.fetch_add(1, std::memory_order_acq_rel); }
                resident_slots_.fetch_add(1, std::memory_order_acq_rel);
                lookup_[pair_index(job.layer, job.expert_id)]
                    .store(static_cast<int32_t>(job.slot), std::memory_order_release);
                s.state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
                if (gs) { gs->promos_done.fetch_add(1, std::memory_order_relaxed); }
                promos_done_.fetch_add(1, std::memory_order_relaxed);
            } else {
                s.last_promo_step = 0;
                s.last_use_step = 0;
                s.state.store(static_cast<uint8_t>(ExpertSlotState::Free), std::memory_order_release);
                returned_free = true;
                if (gs) { gs->promos_fail.fetch_add(1, std::memory_order_relaxed); }
                promos_fail_.fetch_add(1, std::memory_order_relaxed);
            }
        }
        {
            std::lock_guard<std::mutex> lk(promo_mu_);
            if (returned_free && gs && job.slot >= gs->slot_base && job.slot < gs->slot_base + gs->main_cap.load(std::memory_order_acquire)) {
                gs->free_slots.push_back(job.slot);
            }
            if (dma_dt_us > 0u) {
                dma_per_promo_ema_us_ = (dma_per_promo_ema_us_ <= 0.0)
                    ? static_cast<double>(dma_dt_us)
                    : (0.8 * dma_per_promo_ema_us_ + 0.2 * static_cast<double>(dma_dt_us));
            }
            if (promo_done_bytes > 0u) {
                promo_bytes_ema_ = (promo_bytes_ema_ <= 0.0)
                    ? static_cast<double>(promo_done_bytes)
                    : (0.8 * promo_bytes_ema_ + 0.2 * static_cast<double>(promo_done_bytes));
            }
            const size_t idx = pair_index(job.layer, job.expert_id);
            if (idx < in_flight_promo_.size()) {
                in_flight_promo_[idx] = 0;
            }
            promo_inflight_--;
        }
        promo_done_cv_.notify_all();
    }
}

bool ExpertCache::resize_group_targets(const std::vector<uint32_t> & targets, std::string * err_out) {
    if (!owns_arena_buf_ && glm_coord_ && glm_coord_->is_initialized()) {
        return elastic_resize_group_targets(targets, err_out);
    }
    if (!model_ || !gpu_dev_ || !compute_backend_ || !xfer_backend_ || !lookup_ || !stage_ptr_ ||
        targets.size() != groups_.size()) {
        if (err_out) { *err_out = "expert cache not initialized for resize"; }
        return false;
    }
    stop_promoter();
    ggml_backend_synchronize(compute_backend_);
    if (xfer_backend_ != compute_backend_) {
        ggml_backend_synchronize(xfer_backend_);
    }

    struct SavedExpert {
        float    score;
        int32_t  layer;
        int32_t  expert_id;
        uint64_t last_use_step;
        uint64_t last_promo_step;
    };
    const size_t K = groups_.size();
    std::vector<std::vector<SavedExpert>> saved_by_grp(K);
    if (slots_) {
        for (size_t i = 0; i < slots_count_; ++i) {
            const auto st = static_cast<ExpertSlotState>(slots_[i].state.load(std::memory_order_acquire));
            const int32_t gid = slots_[i].group_id;
            const int32_t sl = slots_[i].layer.load(std::memory_order_acquire);
            const int32_t se = slots_[i].expert_id.load(std::memory_order_acquire);
            if ((st == ExpertSlotState::Ready || st == ExpertSlotState::InUse) &&
                gid >= 0 && static_cast<size_t>(gid) < K && targets[static_cast<size_t>(gid)] > 0 &&
                sl >= 0 && se >= 0) {
                const float sc = decayed_lfu_score_mut(pair_index(sl, se), cur_step_);
                saved_by_grp[static_cast<size_t>(gid)].push_back(
                    {sc, sl, se, slots_[i].last_use_step, slots_[i].last_promo_step});
            }
        }
        for (size_t g = 0; g < K; ++g) {
            std::stable_sort(saved_by_grp[g].begin(), saved_by_grp[g].end(),
                             [](const SavedExpert & a, const SavedExpert & b) { return a.score > b.score; });
        }
    }

    for (size_t i = 0; i < total_lookup_entries_; ++i) {
        lookup_[i].store(-1, std::memory_order_release);
    }
    free_arena();

    uint64_t sum_targets = 0;
    for (uint32_t t : targets) { sum_targets += t; }
    if (sum_targets == 0) {
        { std::lock_guard<std::mutex> lk(promo_mu_); sync_meta_and_shadow_after_resize(); }
        active_.store(false, std::memory_order_release);
        status_reason_.store("resized_to_zero", std::memory_order_release);
        return true;
    }
    if (!allocate_grouped_arena(targets, err_out)) {
        { std::lock_guard<std::mutex> lk(promo_mu_); sync_meta_and_shadow_after_resize(); }
        active_.store(false, std::memory_order_release);
        status_reason_.store("resize_alloc_failed", std::memory_order_release);
        return false;
    }
    { std::lock_guard<std::mutex> lk(promo_mu_); sync_meta_and_shadow_after_resize(); }

    uint32_t placed_total = 0;
    for (size_t g = 0; g < K; ++g) {
        auto & gs = *groups_[g];
        const uint32_t gs_cap = gs.capacity.load(std::memory_order_acquire);
        if (!gs.active || gs_cap == 0u) { continue; }
        uint32_t g_placed = 0;
        for (const auto & se : saved_by_grp[g]) {
            if (g_placed >= gs_cap) { break; }
            const uint32_t dst_slot = gs.slot_base + g_placed;
            uint64_t bytes = 0;
            if (copy_expert_sync_on_backend(xfer_backend_, dst_slot, se.layer, se.expert_id, stage_ptr_, stage_cap_, bytes, nullptr)) {
                slots_[dst_slot].layer.store(se.layer, std::memory_order_release);
                slots_[dst_slot].expert_id.store(se.expert_id, std::memory_order_release);
                slots_[dst_slot].last_use_step = se.last_use_step;
                slots_[dst_slot].last_promo_step = se.last_promo_step;
                lookup_[pair_index(se.layer, se.expert_id)].store(static_cast<int32_t>(dst_slot), std::memory_order_release);
                slots_[dst_slot].state.store(static_cast<uint8_t>(ExpertSlotState::Ready), std::memory_order_release);
                g_placed++;
                placed_total++;
            }
        }
        gs.resident_slots.store(g_placed, std::memory_order_release);
    }
    if (placed_total > 0) { ggml_backend_synchronize(xfer_backend_); }
    resident_slots_.store(placed_total, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        rebuild_free_slots_locked();
    }
    status_reason_.store("resized", std::memory_order_release);
    active_.store(true, std::memory_order_release);
    if (cfg_.mode == ExpertCacheMode::Lfu) {
        start_promoter();
    }
    return true;
}

bool ExpertCache::resize_slots(uint32_t new_slots, std::string * err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::resize_slots"; }
        return false;
    }
    const size_t K = groups_.size();
    std::vector<uint32_t> targets(K, 0u);
    if (K == 1 && new_slots > 0) {
        targets[0] = new_slots;
    } else if (K > 1 && new_slots > 0) {
        // Distribute new_slots proportionally to each group's total_experts (largest-remainder).
        uint64_t total_exp = 0;
        for (const auto & gp : groups_) { total_exp += gp->total_experts; }
        if (total_exp > 0) {
            uint64_t assigned = 0;
            std::vector<std::pair<long double, size_t>> rems;
            rems.reserve(K);
            for (size_t g = 0; g < K; ++g) {
                const long double exact =
                    (static_cast<long double>(new_slots) * static_cast<long double>(groups_[g]->total_experts)) /
                    static_cast<long double>(total_exp);
                const uint32_t fl = static_cast<uint32_t>(
                    std::min<uint64_t>(groups_[g]->total_experts, static_cast<uint64_t>(std::floor(exact))));
                targets[g] = fl;
                assigned += fl;
                rems.emplace_back(exact - static_cast<long double>(fl), g);
            }
            std::sort(rems.begin(), rems.end(), [](const auto & a, const auto & b) {
                if (a.first != b.first) { return a.first > b.first; }
                return a.second < b.second;
            });
            for (const auto & [rem, g] : rems) {
                (void)rem;
                if (assigned >= new_slots) { break; }
                if (targets[g] < groups_[g]->total_experts) {
                    targets[g]++;
                    assigned++;
                }
            }
        }
    }
    if (!owns_arena_buf_ && glm_coord_ && glm_coord_->is_initialized()) {
        return elastic_resize_group_targets(targets, err_out);
    }
    return resize_group_targets(targets, err_out);
}

bool ExpertCache::enforce_vram_reserve(std::string * err_out) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) {
        if (err_out) { *err_out = "concurrent decode-thread ownership violation in ExpertCache::enforce_vram_reserve"; }
        return false;
    }
    if (!active_.load(std::memory_order_acquire) || !gpu_dev_ || capacity_slots_.load(std::memory_order_acquire) == 0 ||
        groups_.empty() || cfg_.vram_reserve_bytes == 0) {
        return false;
    }
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(gpu_dev_, &free_vram, &total_vram);
    if (total_vram == 0 || static_cast<uint64_t>(free_vram) >= cfg_.vram_reserve_bytes) {
        return false;
    }
    constexpr uint64_t kHysteresisBytes = 16ULL << 20;
    auto compute_targets = [&](uint64_t cur_free, std::vector<uint32_t> & out_targets) -> bool {
        std::vector<ExpertGroupBudgetSpec> specs;
        std::vector<uint32_t> cur;
        specs.reserve(groups_.size());
        cur.reserve(groups_.size());
        for (const auto & gp : groups_) {
            specs.push_back({gp->key.slot_bytes(), gp->total_experts});
            cur.push_back(gp->active ? gp->capacity.load(std::memory_order_acquire) : 0u);
        }
        out_targets = compute_vram_pressure_group_targets(
            cur_free, cfg_.vram_reserve_bytes, kHysteresisBytes, specs, cur);
        for (size_t g = 0; g < cur.size(); ++g) {
            if (out_targets[g] < cur[g]) { return true; }
        }
        return false;
    };

    std::vector<uint32_t> targets;
    if (!compute_targets(static_cast<uint64_t>(free_vram), targets)) {
        return false;
    }
    uint64_t sum1 = 0;
    for (uint32_t t : targets) { sum1 += t; }
    std::string rerr;
    if (!owns_arena_buf_ && glm_coord_) {
        // Shared fixed-address bipolar slab cannot return VRAM to the CUDA driver;
        // record pressure without repeatedly shrinking EC capacity on every 16-step check.
        glm_coord_->record_external_driver_vram_pressure();
        return false;
    }
    const bool ok = (glm_coord_ && try_elastic_vram_pressure_shrink(targets, &rerr)) ||
                    resize_group_targets(targets, &rerr);
    vram_pressure_shrinks_.fetch_add(1, std::memory_order_relaxed);
    if (!ok || sum1 == 0) {
        status_reason_.store("vram_pressure_released", std::memory_order_release);
        if (!ok && err_out) { *err_out = rerr; }
        return true;
    }
    size_t post_free = 0, post_total = 0;
    ggml_backend_dev_memory(gpu_dev_, &post_free, &post_total);
    if (post_total > 0 && static_cast<uint64_t>(post_free) < cfg_.vram_reserve_bytes) {
        std::vector<uint32_t> targets2;
        if (!compute_targets(static_cast<uint64_t>(post_free), targets2)) {
            std::fill(targets2.begin(), targets2.end(), 0u);
        }
        const bool ok2 = resize_group_targets(targets2, &rerr);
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
    std::lock_guard<std::mutex> lk(promo_mu_);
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
    uint32_t total_main = 0;
    for (const auto & gp : groups_) {
        if (gp && gp->active) { total_main += gp->main_cap.load(std::memory_order_acquire); }
    }
    ExpertCacheControlBounds b{};
    b.max_capacity_slots = total_main;
    meta_ctrl_.set_capacity_bounds(b);
    return meta_ctrl_.update(sig);
}

} // namespace zwaan::native
