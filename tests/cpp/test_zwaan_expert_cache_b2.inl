// Included by tests/cpp/test_zwaan_expert_cache.cpp (Z10B-01/01b/14/32 tests + real trace replay).

#include <chrono>
#include <list>
#include <unordered_map>

namespace {

struct TraceStepRec {
    uint16_t layer = 0;
    uint8_t  phase = 0;
    std::vector<int32_t> ids;
};

struct LoadedTrace {
    uint32_t n_layers = 0;
    uint32_t n_experts = 0;
    std::vector<TraceStepRec> recs;
};

bool load_raw_argetrc_trace(const std::string & path, LoadedTrace & out) {
    out = LoadedTrace{};
    std::ifstream fb(path, std::ios::binary);
    if (!fb) { return false; }
    RoutingTraceFileHeader hdr{};
    fb.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (fb.gcount() != static_cast<std::streamsize>(sizeof(hdr))) { return false; }
    if (std::memcmp(hdr.magic, "ARGETRC\0", 8) != 0 || hdr.version != 1u ||
        hdr.endian_magic != 0x01020304u || hdr.header_bytes != sizeof(hdr) ||
        hdr.record_bytes != sizeof(RoutingRingEntry)) {
        return false;
    }
    out.n_layers = hdr.n_layers;
    out.n_experts = hdr.n_experts;
    RoutingRingEntry rec{};
    while (fb.read(reinterpret_cast<char *>(&rec), sizeof(rec))) {
        TraceStepRec t{};
        t.layer = rec.layer;
        t.phase = rec.phase;
        const uint8_t k = std::min<uint8_t>(rec.k, 32u);
        t.ids.reserve(k);
        for (uint8_t j = 0; j < k; ++j) {
            if (rec.ids[j] >= 0 && static_cast<uint32_t>(rec.ids[j]) < hdr.n_experts) {
                t.ids.push_back(rec.ids[j]);
            }
        }
        out.recs.push_back(std::move(t));
    }
    return !out.recs.empty();
}

struct TraceEvalResult {
    const char * name = "";
    double dec_hit = 0.0;
    double late_hit = 0.0;
    uint64_t promos = 0;
    uint64_t evicts = 0;
    double net_ser_ms = 0.0;
};

TraceEvalResult replay_policy_cpp(
        const char *           name,
        ExpertCachePolicy      policy,
        bool                   warm_start,
        bool                   fair_rr,
        const ArgetrcProfile * train_prof,
        const LoadedTrace &    eval_tr,
        uint32_t               cap,
        double                 expert_mib,
        double                 t_xfer_ms,
        double                 dt_hit_ms) {
    const uint32_t nl = eval_tr.n_layers;
    const uint32_t ne = eval_tr.n_experts;
    const size_t total = static_cast<size_t>(nl) * ne;
    std::vector<uint8_t> resident(total, 0u);
    std::vector<float> scores(total, 0.0f);
    std::vector<uint32_t> last_decay(total, 0u);
    std::vector<uint32_t> last_use(total, 0u);
    std::vector<uint32_t> last_promo(total, 0u);
    std::vector<float> ewma_rate(total, 0.02f);
    std::vector<uint32_t> last_miss(total, 0u);
    std::vector<uint32_t> evicted_at(total, 0u);
    std::vector<uint8_t>  was_evicted(total, 0u);
    std::vector<size_t>   res_list;
    std::vector<int32_t>  res_pos(total, -1);
    res_list.reserve(cap);
    std::list<size_t> lru_list;
    std::unordered_map<size_t, std::list<size_t>::iterator> lru_it;

    auto add_res = [&](size_t idx, uint32_t step) {
        if (resident[idx]) { return; }
        resident[idx] = 1u;
        res_pos[idx] = static_cast<int32_t>(res_list.size());
        res_list.push_back(idx);
        last_promo[idx] = step;
        last_use[idx] = step;
        if (policy == ExpertCachePolicy::BoundedLruCandidate) {
            lru_list.push_back(idx);
            lru_it[idx] = std::prev(lru_list.end());
        }
    };
    auto rem_res = [&](size_t idx, uint32_t step) {
        if (!resident[idx]) { return; }
        const int32_t p = res_pos[idx];
        const size_t back = res_list.back();
        res_list[static_cast<size_t>(p)] = back;
        res_pos[back] = p;
        res_list.pop_back();
        res_pos[idx] = -1;
        resident[idx] = 0u;
        evicted_at[idx] = step;
        was_evicted[idx] = 1u;
        if (policy == ExpertCachePolicy::BoundedLruCandidate) {
            if (auto it = lru_it.find(idx); it != lru_it.end()) {
                lru_list.erase(it->second);
                lru_it.erase(it);
            }
        }
    };

    if (train_prof && warm_start) {
        uint64_t max_c = 1u;
        if (!train_prof->ranked_global.empty()) {
            const auto & [tl, te] = train_prof->ranked_global[0];
            max_c = std::max<uint64_t>(1u, train_prof->counts[static_cast<size_t>(tl) * ne + te]);
        }
        uint32_t placed = 0;
        for (const auto & [l, e] : train_prof->ranked_global) {
            if (placed >= cap) { break; }
            const size_t idx = static_cast<size_t>(l) * ne + e;
            const uint64_t c = train_prof->counts[idx];
            if (c == 0) { break; }
            add_res(idx, 0u);
            scores[idx] = 1.5f * (1.0f + static_cast<float>(c) / static_cast<float>(max_c));
            ++placed;
        }
    }

    auto lazy_score = [&](size_t idx, uint32_t step) -> float {
        if (step > last_decay[idx]) {
            const uint32_t dt = std::min<uint32_t>(step - last_decay[idx], 100000u);
            scores[idx] *= std::pow(0.995f, static_cast<float>(dt));
            if (scores[idx] < 1e-4f) { scores[idx] = 0.0f; }
            last_decay[idx] = step;
        }
        return scores[idx];
    };

    ExpertCacheControlBounds b{};
    b.max_capacity_slots = cap;
    MetaAdaptiveExpertController meta({}, b, 32u, 0.03);
    const double breakeven_m = t_xfer_ms / std::max(1e-6, dt_hit_ms);

    uint32_t tok_step = 0u, prev_layer = 999999u, promos_tok = 0u;
    uint32_t win_hits = 0u, win_tot = 0u, win_evicts = 0u, win_reenter = 0u, win_toks = 0u;
    uint64_t dec_hits = 0u, dec_miss = 0u, late_hits = 0u, late_tot = 0u, promos = 0u, evicts = 0u;
    uint32_t scan_cur = 0u;
    const uint32_t late_beg = (nl * 4u) / 5u;

    struct Pending { uint32_t ready; size_t add_i; size_t old_i; bool has_old; };
    std::vector<Pending> inflight;

    auto flush_inflight = [&](uint32_t st) {
        size_t w = 0;
        for (size_t i = 0; i < inflight.size(); ++i) {
            if (st >= inflight[i].ready) {
                if (inflight[i].has_old) { rem_res(inflight[i].old_i, st); }
                add_res(inflight[i].add_i, st);
            } else {
                inflight[w++] = inflight[i];
            }
        }
        inflight.resize(w);
    };

    for (const auto & rec : eval_tr.recs) {
        if (rec.layer < prev_layer) {
            ++tok_step;
            promos_tok = 0u;
            ++win_toks;
            flush_inflight(tok_step);
            if (policy == ExpertCachePolicy::AdaptiveResidency && (tok_step % 32u == 0u)) {
                MetaCacheSignals sig{};
                sig.step = tok_step;
                sig.is_prefill_burst = (rec.phase == kRoutingPhasePrefill);
                sig.has_warm_profile = warm_start;
                sig.hit_rate_window = win_tot > 0 ? static_cast<double>(win_hits) / win_tot : 0.0;
                sig.baseline_hit_rate = warm_start ? 0.43 : 0.30;
                sig.churn_evicts_per_tok = win_toks > 0 ? static_cast<double>(win_evicts) / win_toks : 0.0;
                sig.reenter_lt50_frac = win_evicts > 0 ? static_cast<double>(win_reenter) / win_evicts : 0.0;
                sig.t_xfer_ms = t_xfer_ms;
                sig.dt_hit_ms = dt_hit_ms;
                sig.admitted_max_slots = cap;
                (void) meta.update(sig);
                win_hits = win_tot = win_evicts = win_reenter = win_toks = 0u;
            }
        }
        prev_layer = rec.layer;
        const bool is_pre = (rec.phase == kRoutingPhasePrefill);
        const bool freeze_pre = (policy == ExpertCachePolicy::PhaseSpecificPrefillDecode ||
                                 policy == ExpertCachePolicy::StaticResidency ||
                                 policy == ExpertCachePolicy::AdaptiveResidency);
        std::vector<int32_t> misses;
        for (int32_t eid : rec.ids) {
            const size_t idx = static_cast<size_t>(rec.layer) * ne + static_cast<uint32_t>(eid);
            const bool hit = resident[idx] != 0u;
            if (!is_pre) {
                ++win_tot;
                if (hit) { ++dec_hits; ++win_hits; } else { ++dec_miss; misses.push_back(eid); }
                if (rec.layer >= late_beg) { ++late_tot; if (hit) { ++late_hits; } }
                if (!hit && was_evicted[idx] && (tok_step - evicted_at[idx]) < 50u) {
                    ++win_reenter;
                    was_evicted[idx] = 0u;
                }
                if (!hit) {
                    if (last_miss[idx] > 0u && tok_step > last_miss[idx]) {
                        const float inst = 1.0f / static_cast<float>(tok_step - last_miss[idx]);
                        ewma_rate[idx] = 0.6f * ewma_rate[idx] + 0.4f * inst;
                    }
                    last_miss[idx] = tok_step;
                }
            }
            if (hit) {
                last_use[idx] = tok_step;
                if (policy == ExpertCachePolicy::BoundedLruCandidate) {
                    if (auto it = lru_it.find(idx); it != lru_it.end()) {
                        lru_list.splice(lru_list.end(), lru_list, it->second);
                    }
                }
            }
            if (!(is_pre && freeze_pre)) {
                scores[idx] = lazy_score(idx, tok_step) + 1.0f;
            }
        }
        if (policy == ExpertCachePolicy::StaticResidency || (is_pre && freeze_pre) || misses.empty()) { continue; }
        const uint32_t mp = (policy == ExpertCachePolicy::AdaptiveResidency)
            ? std::max<uint32_t>(1u, meta.current_params().promotion_budget_per_tok)
            : 2u;
        if (promos_tok >= mp) { continue; }
        if (fair_rr && nl > 0u) {
            const uint32_t start_l = (tok_step * mp) % nl;
            const uint32_t dist = (static_cast<uint32_t>(rec.layer) + nl - start_l) % nl;
            if (dist >= mp * 3u) { continue; }
        }
        if (policy == ExpertCachePolicy::BoundedLruCandidate) {
            for (int32_t eid : misses) {
                const size_t idx = static_cast<size_t>(rec.layer) * ne + static_cast<uint32_t>(eid);
                if (resident[idx]) { continue; }
                if (res_list.size() >= cap && !lru_list.empty()) {
                    rem_res(lru_list.front(), tok_step);
                    ++evicts; ++win_evicts;
                }
                add_res(idx, tok_step);
                ++promos; ++promos_tok;
            }
            continue;
        }
        int32_t best_eid = -1;
        float best_sc = 1.5f;
        for (int32_t eid : misses) {
            const size_t idx = static_cast<size_t>(rec.layer) * ne + static_cast<uint32_t>(eid);
            if (resident[idx]) { continue; }
            bool dup = false;
            for (const auto & pf : inflight) { if (pf.add_i == idx) { dup = true; break; } }
            if (dup) { continue; }
            float sc = lazy_score(idx, tok_step);
            if (policy == ExpertCachePolicy::RecencyFrequencyHybrid) {
                sc = 0.65f * sc + 0.35f * (1.0f / (1.0f + 0.05f * static_cast<float>(tok_step - last_miss[idx])));
            }
            if (sc >= best_sc) { best_sc = sc; best_eid = eid; }
        }
        if (best_eid < 0) { continue; }
        const size_t cand_i = static_cast<size_t>(rec.layer) * ne + static_cast<uint32_t>(best_eid);
        uint32_t free_pending = 0;
        for (const auto & pf : inflight) { if (!pf.has_old) { ++free_pending; } }
        if (res_list.size() + free_pending < cap) {
            inflight.push_back({tok_step + 1u, cand_i, 0u, false});
            ++promos; ++promos_tok;
            continue;
        }
        const uint32_t n_scan = std::min<uint32_t>(static_cast<uint32_t>(res_list.size()), 16u);
        size_t victim_i = total;
        float victim_sc = std::numeric_limits<float>::max();
        for (uint32_t k = 0; k < n_scan; ++k) {
            const size_t ri = res_list[(scan_cur + k) % res_list.size()];
            bool busy = false;
            for (const auto & pf : inflight) { if (pf.has_old && pf.old_i == ri) { busy = true; break; } }
            if (busy || (tok_step >= last_promo[ri] && (tok_step - last_promo[ri]) < 8u)) { continue; }
            float vsc = lazy_score(ri, tok_step);
            if (policy == ExpertCachePolicy::RecencyFrequencyHybrid) {
                vsc = 0.65f * vsc + 0.35f * (1.0f / (1.0f + 0.05f * static_cast<float>(tok_step - last_use[ri])));
            }
            if (vsc < victim_sc) { victim_sc = vsc; victim_i = ri; }
        }
        scan_cur = (scan_cur + n_scan) % std::max<uint32_t>(1u, static_cast<uint32_t>(res_list.size()));
        if (victim_i == total) { continue; }
        bool admit = false;
        if (policy == ExpertCachePolicy::CostAwareAdmissionEviction) {
            const double gain = static_cast<double>(ewma_rate[cand_i] - ewma_rate[victim_i]) * 64.0;
            admit = (gain > breakeven_m);
        } else {
            const float hyst = (policy == ExpertCachePolicy::AdaptiveResidency)
                ? static_cast<float>(meta.current_params().admission_aggressiveness)
                : 1.15f;
            admit = (best_sc > hyst * std::max(victim_sc, 1e-6f));
        }
        if (!admit) { continue; }
        inflight.push_back({tok_step + 1u, cand_i, victim_i, true});
        ++promos; ++evicts; ++win_evicts; ++promos_tok;
    }
    flush_inflight(tok_step + 100u);
    (void) expert_mib;
    const double tot = static_cast<double>(dec_hits + dec_miss);
    return {
        name,
        tot > 0.0 ? static_cast<double>(dec_hits) / tot : 0.0,
        late_tot > 0 ? static_cast<double>(late_hits) / static_cast<double>(late_tot) : 0.0,
        promos,
        evicts,
        static_cast<double>(dec_hits) * dt_hit_ms - static_cast<double>(promos) * t_xfer_ms,
    };
}

} // namespace

static void test_b2_meta_controller_and_traces(const ScopedTempDir & tmp) {
    // 1. D-02 Meta-Adaptive policy controller: bounds, clamps, overrides, dwell, fallback.
    ExpertCacheControlBounds b{};
    b.min_capacity_slots = 4u;
    b.max_capacity_slots = 256u;
    ExpertCacheControlParams bad{};
    bad.recency_weight = std::numeric_limits<double>::quiet_NaN();
    bad.frequency_weight = -5.0;
    bad.promotion_budget_per_tok = 999u;
    bad.layer_capacity_balance = 3.0;
    bad.min_profitable_reuse_m = 0.01;
    bad.admission_aggressiveness = 99.0;
    bad.capacity_slots = 9999u;
    bad.transfer_compute_breakeven_m = std::numeric_limits<double>::infinity();
    const auto cl = clamp_control_params(bad, b);
    ZWAAN_CHECK(cl.recency_weight == 0.0 && cl.frequency_weight == 1.0);
    ZWAAN_CHECK(cl.promotion_budget_per_tok == 8u);
    ZWAAN_CHECK(cl.layer_capacity_balance == 1.0);
    ZWAAN_CHECK(cl.min_profitable_reuse_m >= b.min_reuse_m);
    ZWAAN_CHECK(cl.admission_aggressiveness <= b.max_hysteresis);
    ZWAAN_CHECK(cl.capacity_slots == 256u);
    ZWAAN_CHECK(cl.transfer_compute_breakeven_m == b.min_breakeven_m);

    // Bounded LRU candidate blocked unless explicitly opted in.
    MetaCacheOverrides ov_lru{};
    ov_lru.pin_policy = true;
    ov_lru.pinned_policy = ExpertCachePolicy::BoundedLruCandidate;
    ov_lru.allow_bounded_lru_candidate = false;
    MetaAdaptiveExpertController c_lru(ov_lru, b);
    ZWAAN_CHECK(c_lru.current_policy() == ExpertCachePolicy::LayerAwareFairPromo);
    MetaCacheSignals sig{};
    sig.admitted_max_slots = 200u;
    const auto d_lru = c_lru.update(sig);
    ZWAAN_CHECK(d_lru.policy == ExpertCachePolicy::LayerAwareFairPromo && d_lru.fallback_used);

    // Critical pressure triggers deterministic StaticResidency zero-DMA fallback.
    MetaAdaptiveExpertController c_meta({}, b, 64u, 0.03);
    sig.host_pressure = ZWAAN_PRESSURE_CRITICAL;
    const auto d_crit = c_meta.update(sig);
    ZWAAN_CHECK(d_crit.policy == ExpertCachePolicy::StaticResidency && d_crit.fallback_used);
    ZWAAN_CHECK(d_crit.params.promotion_budget_per_tok == 0u && d_crit.params.capacity_slots == 0u);

    // Minimum dwell blocks premature switching on non-urgent signals.
    sig.host_pressure = ZWAAN_PRESSURE_NORMAL;
    sig.step = 10u;
    sig.has_warm_profile = true;
    const auto d_hold = c_meta.update(sig);
    ZWAAN_CHECK(d_hold.policy == ExpertCachePolicy::StaticResidency && !d_hold.switched);
    sig.step = 80u;
    const auto d_go = c_meta.update(sig);
    ZWAAN_CHECK(d_go.policy == ExpertCachePolicy::DomainProfileInit && d_go.switched);

    // Prefill burst freezes decode residency immediately.
    sig.step = 82u;
    sig.is_prefill_burst = true;
    const auto d_pre = c_meta.update(sig);
    ZWAAN_CHECK(d_pre.policy == ExpertCachePolicy::PhaseSpecificPrefillDecode);
    ZWAAN_CHECK(d_pre.params.promotion_budget_per_tok == 0u);

    // All 9 enum names are distinct non-"unknown".
    for (int i = 0; i < 9; ++i) {
        const std::string nm = expert_cache_policy_name(static_cast<ExpertCachePolicy>(i));
        ZWAAN_CHECK(!nm.empty() && nm != "unknown");
    }

    // 2. Z10B-32 opt-in zero-eviction shadow scratch slots test on synthetic TinyMoeFixture.
    {
        ggml_backend_dev_t cpu_dev = find_cpu_dev();
        ZWAAN_CHECK(cpu_dev != nullptr);
        ggml_backend_t compute_be = ggml_backend_dev_init(cpu_dev, nullptr);
        const TinyMoeFixture spec{};
        const std::string gguf_path = tmp.file("tiny_olmoe_shadow.gguf");
        ZWAAN_CHECK(write_tiny_olmoe_gguf(spec, gguf_path));
        const std::string prof_path = tmp.file("tiny_olmoe_shadow.argetrc");
        {
            RoutingRingBuffer ring;
            ring.reserve(16);
            RoutingRingEntry e{};
            e.layer = 0; e.k = 2; e.phase = kRoutingPhaseDecode;
            e.ids[0] = 0; e.ids[1] = 1;
            ring.push(e);
            ZWAAN_CHECK(ring.write_argetrc_v1(prof_path, static_cast<uint32_t>(spec.n_layers), static_cast<uint32_t>(spec.n_expert), 2u, ""));
        }
        std::unique_ptr<NativeWeightModel> wm;
        WeightMaterializeOptions wcfg{};
        wcfg.use_mmap = false;
        wcfg.n_gpu_layers = 0;
        wcfg.offload_routed_experts = false;
        ZWAAN_CHECK(NativeWeightModel::load(gguf_path, wcfg, wm).ok);
        std::string err;
        ExpertCacheConfig scfg{};
        scfg.mode = ExpertCacheMode::Lfu;
        scfg.profile_path = prof_path;
        scfg.max_slots_cap = 4u;
        scfg.shadow_scratch_slots = 1u;
        scfg.vram_reserve_bytes = 0u;
        ExpertCache ec;
        ZWAAN_CHECK(ec.init(*wm, cpu_dev, compute_be, scfg, &err));
        ZWAAN_CHECK(ec.active() && ec.main_capacity() == 3u && ec.shadow_capacity() == 1u);
        const int32_t main_slot0 = ec.lookup_and_acquire(0, 0, false);
        ZWAAN_CHECK(main_slot0 >= 0 && static_cast<uint32_t>(main_slot0) < ec.main_capacity());
        const int32_t sh_slot = ec.try_stage_shadow_expert(1, 5, 10u);
        ZWAAN_CHECK(sh_slot == 3 && ec.lookup_and_acquire(1, 5, false) == 3);
        ZWAAN_CHECK(ec.lookup_and_acquire(0, 0, false) == main_slot0); // zero eviction of main slot!
        ec.destroy();
        ggml_backend_free(compute_be);
    }

    // 3. Offline replay on REAL ARGETRC v1 traces (set ZWAAN_TRACE_DIR to traces dir).
    const char * env_tr = std::getenv("ZWAAN_TRACE_DIR");
    const std::string tr_dir = (env_tr && env_tr[0]) ? env_tr : "";
    auto run_trace_suite = [&](const char * tag, const char * tr_file, const char * ev_file,
                               uint32_t nl, uint32_t ne, uint32_t cap,
                               double exp_mib, double t_xfer_ms, double dt_hit_ms, bool strict_late) {
        if (tr_dir.empty()) { return false; }
        ArgetrcProfile train{};
        LoadedTrace eval_tr{};
        std::string perr;
        if (!load_argetrc_v1_profile(tr_dir + "/" + tr_file, nl, ne, "", train, &perr) ||
            !load_raw_argetrc_trace(tr_dir + "/" + ev_file, eval_tr)) {
            return false;
        }
        const TraceEvalResult rows[] = {
            replay_policy_cpp("static_residency",         ExpertCachePolicy::StaticResidency,            true,  false, &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("lfu_seq_cold",             ExpertCachePolicy::Lfu,                        false, false, nullptr, eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("fair_rr_cold",             ExpertCachePolicy::LayerAwareFairPromo,        false, true,  nullptr, eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("lfu_seq_warm",             ExpertCachePolicy::Lfu,                        true,  false, &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("fair_rr_warm",             ExpertCachePolicy::LayerAwareFairPromo,        true,  true,  &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("bounded_lru_cand",         ExpertCachePolicy::BoundedLruCandidate,        false, false, nullptr, eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("recency_freq_hybrid_fair", ExpertCachePolicy::RecencyFrequencyHybrid,     true,  true,  &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("cost_aware_fair",          ExpertCachePolicy::CostAwareAdmissionEviction, true,  true,  &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("phase_spec_fair",          ExpertCachePolicy::PhaseSpecificPrefillDecode, true,  true,  &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("domain_profile_init_fair", ExpertCachePolicy::DomainProfileInit,          true,  true,  &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
            replay_policy_cpp("adaptive_residency_meta",  ExpertCachePolicy::AdaptiveResidency,          true,  true,  &train,  eval_tr, cap, exp_mib, t_xfer_ms, dt_hit_ms),
        };
        std::printf("  [z10b-01b %s REAL_ARGETRC_V1 disjoint eval, cap=%u]\n", tag, cap);
        for (const auto & r : rows) {
            std::printf("    %-26s dec=%.4f late=%.4f promos=%5llu evicts=%5llu net_ser=%+9.1f ms\n",
                        r.name, r.dec_hit, r.late_hit,
                        static_cast<unsigned long long>(r.promos),
                        static_cast<unsigned long long>(r.evicts),
                        r.net_ser_ms);
        }
        // Assert fair_rr eliminates late-layer starvation vs sequential LFU on cold start,
        // and even promo-capped bounded LRU loses badly vs static_residency and fair_rr_warm.
        ZWAAN_CHECK(rows[2].late_hit > rows[1].late_hit + (strict_late ? 0.15 : 0.05));
        ZWAAN_CHECK(rows[2].dec_hit > rows[1].dec_hit + 0.02);
        ZWAAN_CHECK(rows[5].net_ser_ms < rows[0].net_ser_ms && rows[4].net_ser_ms > rows[5].net_ser_ms);
        return true;
    };
    const bool ran_g = run_trace_suite("gemma26", "gemma26_train.bin", "gemma26_eval.bin", 30, 128, 400, 3.1903, 1.073, 0.155, true);
    const bool ran_o = run_trace_suite("olmoe",   "olmoe_train.bin",   "olmoe_eval.bin",   16,  64, 256, 2.1719, 0.731, 0.120, false);
    if (!ran_g && !ran_o) {
        std::puts("  [SKIP] real ARGETRC v1 traces (set ZWAAN_TRACE_DIR)");
    }
    std::puts("  [z10b-01b/32] meta_controller clamps/overrides/dwell/fallback + shadow_scratch OK");
}
