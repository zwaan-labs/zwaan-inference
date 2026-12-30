// Zwaan Native Expert Residency Cache — Heterogeneous Group Pools, Byte-Budget Admission,
// Contiguous Multi-Group Arena Allocation, Reason-Preserving Release & Telemetry Formatting.
// Zero llama.cpp dependencies (pure libggml + C++17 stdlib).

#include "zwaan_expert_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>

namespace zwaan::native {

namespace {

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
               ? std::numeric_limits<uint64_t>::max()
               : (a + b);
}

inline uint64_t sat_mul_u64(uint64_t a, uint64_t b) {
    return (a != 0 && b > std::numeric_limits<uint64_t>::max() / a)
               ? std::numeric_limits<uint64_t>::max()
               : (a * b);
}

inline bool checked_align_up_grp(uint64_t v, uint64_t align, uint64_t & out) {
    if (align <= 1) { out = v; return true; }
    const uint64_t r = v % align;
    if (r == 0) { out = v; return true; }
    const uint64_t pad = align - r;
    if (v > std::numeric_limits<uint64_t>::max() - pad) { return false; }
    out = v + pad;
    return true;
}

inline uint64_t mul_div_floor_u64(uint64_t a, uint64_t b, uint64_t denom) {
    if (denom == 0 || a == 0 || b == 0) { return 0; }
    if (a <= std::numeric_limits<uint64_t>::max() / b) {
        return (a * b) / denom;
    }
    const long double prod = static_cast<long double>(a) * static_cast<long double>(b);
    return static_cast<uint64_t>(std::floor(prod / static_cast<long double>(denom)));
}

} // namespace

bool ExpertGroupKey::operator==(const ExpertGroupKey & o) const {
    return fused == o.fused &&
           t_gu == o.t_gu && ne_gu0 == o.ne_gu0 && ne_gu1 == o.ne_gu1 &&
           t_g == o.t_g && ne_g0 == o.ne_g0 && ne_g1 == o.ne_g1 &&
           t_u == o.t_u && ne_u0 == o.ne_u0 && ne_u1 == o.ne_u1 &&
           t_d == o.t_d && ne_d0 == o.ne_d0 && ne_d1 == o.ne_d1 &&
           has_ds == o.has_ds && t_ds == o.t_ds &&
           gu_stride == o.gu_stride && g_stride == o.g_stride &&
           u_stride == o.u_stride && d_stride == o.d_stride &&
           ds_stride == o.ds_stride;
}

uint32_t compute_adaptive_promo_budget(const AdaptivePromoInput & in) {
    if (in.total_main_cap == 0u || in.num_cached_layers == 0u) {
        return 0u;
    }
    constexpr uint32_t kSteadyMax = 2u;
    // General cold-fill burst ceiling: avoids runaway bursts on large empty arenas starving CPU miss threads.
    const uint32_t cold_max = std::clamp<uint32_t>(in.num_cached_layers / 8u, 2u, 6u);
    const double free_ratio = static_cast<double>(in.total_free_slots) /
                              static_cast<double>(in.total_main_cap);
    uint32_t byte_cap = cold_max;
    if (in.promo_bytes_ema > 0.0 && in.max_bytes_per_tok > 0u) {
        const double by_bytes = std::floor(static_cast<double>(in.max_bytes_per_tok) / in.promo_bytes_ema);
        byte_cap = static_cast<uint32_t>(std::clamp(by_bytes, 1.0, static_cast<double>(cold_max)));
    }
    const uint32_t eff_max = std::min<uint32_t>(cold_max, byte_cap);
    uint32_t dma_cap = eff_max;
    if (in.dma_per_promo_ema_us > 0.0 && in.step_ema_us > 0.0) {
        const double frac = std::clamp(in.target_dma_frac, 0.05, 0.35);
        const double est = std::floor((in.step_ema_us * frac) / in.dma_per_promo_ema_us);
        dma_cap = static_cast<uint32_t>(std::clamp(est, 1.0, static_cast<double>(eff_max)));
    }
    const uint32_t ref_prev = (in.prev_budget > 0u) ? in.prev_budget : dma_cap;
    if (in.promo_queue_depth > ref_prev) {
        dma_cap = (ref_prev > 1u) ? (ref_prev - 1u) : 1u;
    }
    if (free_ratio > 0.15) {
        return dma_cap;
    }
    if (free_ratio > 0.05) {
        const double alpha = (free_ratio - 0.05) / 0.10;
        const uint32_t lo = std::min(kSteadyMax, dma_cap);
        const double target = static_cast<double>(lo) + alpha * static_cast<double>(dma_cap - lo);
        return std::clamp<uint32_t>(static_cast<uint32_t>(std::lround(target)), 1u, dma_cap);
    }
    if (in.dma_per_promo_ema_us > 0.0 && in.step_ema_us > 0.0 &&
        in.dma_per_promo_ema_us > in.step_ema_us * 0.5) {
        return 1u;
    }
    return std::min(kSteadyMax, eff_max);
}

void ExpertCache::rebuild_free_slots_locked() {
    for (auto & gp : groups_) {
        if (!gp) { continue; }
        gp->free_slots.clear();
        const uint32_t mc = gp->main_cap.load(std::memory_order_acquire);
        if (!gp->active || !slots_ || mc == 0u) { continue; }
        gp->free_slots.reserve(mc);
        // Push in reverse order so pop_back() hands out lowest main slot indices first.
        for (uint32_t j = mc; j > 0u; --j) {
            const uint32_t si = gp->slot_base + (j - 1u);
            if (si < slots_count_ &&
                static_cast<ExpertSlotState>(slots_[si].state.load(std::memory_order_acquire)) == ExpertSlotState::Free) {
                gp->free_slots.push_back(si);
            }
        }
    }
}

uint32_t ExpertCache::group_free_slots_count(int32_t group_id) const {
    if (group_id < 0 || static_cast<size_t>(group_id) >= groups_.size() || !groups_[static_cast<size_t>(group_id)]) {
        return 0u;
    }
    std::lock_guard<std::mutex> lk(promo_mu_);
    return static_cast<uint32_t>(groups_[static_cast<size_t>(group_id)]->free_slots.size());
}

void ExpertCache::update_adaptive_promo_budget() {
    uint32_t total_free = 0u;
    uint32_t total_main = 0u;
    uint32_t cached_layers = 0u;
    for (uint32_t il = 0; il < n_layers_; ++il) {
        if (group_for_layer(static_cast<int32_t>(il)) >= 0) { cached_layers++; }
    }
    double dma_ema = 0.0;
    double bytes_ema = 0.0;
    uint32_t qdepth = 0u;
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        for (const auto & gp : groups_) {
            if (gp && gp->active) {
                total_free += static_cast<uint32_t>(gp->free_slots.size());
                total_main += gp->main_cap.load(std::memory_order_acquire);
            }
        }
        dma_ema = dma_per_promo_ema_us_;
        bytes_ema = promo_bytes_ema_;
        qdepth = static_cast<uint32_t>(promo_q_.size()) + promo_inflight_;
    }
    AdaptivePromoInput ain{};
    ain.step_ema_us = step_ema_us_;
    ain.dma_per_promo_ema_us = dma_ema;
    ain.promo_bytes_ema = bytes_ema;
    ain.total_free_slots = total_free;
    ain.total_main_cap = total_main;
    ain.num_cached_layers = cached_layers;
    ain.prev_budget = last_adaptive_budget_.load(std::memory_order_relaxed);
    ain.promo_queue_depth = qdepth;
    last_adaptive_budget_.store(compute_adaptive_promo_budget(ain), std::memory_order_relaxed);
}

ExpertCacheGroupBudgetOutput compute_grouped_expert_cache_budget(const ExpertCacheGroupBudgetInput & in) {
    ExpertCacheGroupBudgetOutput out{};
    const size_t K = in.groups.size();
    out.groups.assign(K, {});
    if (in.host_pressure == ZWAAN_PRESSURE_CRITICAL) {
        out.reason = "host_pressure_critical";
        out.detail_reason = "host memory pressure critical";
        return out;
    }
    if (K == 0) {
        out.reason = "no_cpu_moe_layers";
        out.detail_reason = "no cacheable CPU MoE groups";
        return out;
    }

    // Fast path: uniform single group preserves bit-identical math and reason strings.
    if (K == 1) {
        ExpertCacheBudgetInput u{};
        u.free_vram_bytes         = in.free_vram_bytes;
        u.total_vram_bytes        = in.total_vram_bytes;
        u.extra_ws_reserved_bytes = in.extra_ws_reserved_bytes;
        u.kv_growth_reserve_bytes = in.kv_growth_reserve_bytes;
        u.device_staging_bytes    = in.device_staging_bytes;
        u.vram_reserve_bytes      = in.vram_reserve_bytes;
        u.single_expert_bytes     = in.groups[0].slot_bytes;
        u.total_model_experts     = in.groups[0].total_experts;
        u.max_slots_cap           = in.max_slots_cap;
        u.alloc_overhead_frac     = in.alloc_overhead_frac;
        u.host_pressure           = in.host_pressure;
        const ExpertCacheBudget b = compute_expert_cache_budget(u);
        out.gross_available_bytes = b.gross_available_bytes;
        out.net_available_bytes   = b.net_available_bytes;
        out.reserved_total_bytes  = b.reserved_total_bytes;
        out.groups[0].admitted_slots = b.admitted_slots;
        out.groups[0].allocated_bytes = sat_mul_u64(b.admitted_slots, in.groups[0].slot_bytes);
        out.total_admitted_slots  = b.admitted_slots;
        out.used_bytes            = out.groups[0].allocated_bytes;
        out.unused_vram_bytes     = (out.net_available_bytes > out.used_bytes)
                                        ? (out.net_available_bytes - out.used_bytes) : 0u;
        out.active_groups         = (b.admitted_slots > 0) ? 1u : 0u;
        out.reason                = b.reason;
        if (b.admitted_slots == 0) { out.detail_reason = b.reason; }
        return out;
    }

    uint64_t reserved = in.extra_ws_reserved_bytes;
    reserved = sat_add_u64(reserved, in.kv_growth_reserve_bytes);
    reserved = sat_add_u64(reserved, in.device_staging_bytes);
    reserved = sat_add_u64(reserved, in.vram_reserve_bytes);
    out.reserved_total_bytes = reserved;
    if (reserved == std::numeric_limits<uint64_t>::max() || in.free_vram_bytes <= reserved) {
        out.reason = "insufficient_vram";
        out.detail_reason = "free VRAM does not exceed reserve budget";
        return out;
    }
    const uint64_t gross = in.free_vram_bytes - reserved;
    const double ov = std::clamp(in.alloc_overhead_frac, 0.0, 0.50);
    const uint64_t net = static_cast<uint64_t>(std::floor(static_cast<double>(gross) * (1.0 - ov)));
    out.gross_available_bytes = gross;
    out.net_available_bytes   = net;

    std::vector<uint64_t> demand(K, 0);
    uint64_t total_demand = 0;
    uint64_t total_experts = 0;
    for (size_t g = 0; g < K; ++g) {
        if (in.groups[g].slot_bytes == 0 || in.groups[g].total_experts == 0) { continue; }
        demand[g] = sat_mul_u64(in.groups[g].total_experts, in.groups[g].slot_bytes);
        total_demand = sat_add_u64(total_demand, demand[g]);
        total_experts = sat_add_u64(total_experts, in.groups[g].total_experts);
    }
    if (total_demand == 0 || total_experts == 0) {
        out.reason = "no_cpu_moe_layers";
        out.detail_reason = "all groups empty";
        return out;
    }

    // Proportional per-group slot ceiling when max_slots_cap > 0.
    std::vector<uint32_t> eff_cap(K, 0);
    for (size_t g = 0; g < K; ++g) { eff_cap[g] = in.groups[g].total_experts; }
    bool user_capped = false;
    if (in.max_slots_cap > 0 && static_cast<uint64_t>(in.max_slots_cap) < total_experts) {
        user_capped = true;
        uint64_t assigned = 0;
        std::vector<std::pair<long double, size_t>> rems;
        rems.reserve(K);
        for (size_t g = 0; g < K; ++g) {
            if (in.groups[g].total_experts == 0 || in.groups[g].slot_bytes == 0) {
                eff_cap[g] = 0;
                continue;
            }
            const long double exact =
                (static_cast<long double>(in.max_slots_cap) * static_cast<long double>(in.groups[g].total_experts)) /
                static_cast<long double>(total_experts);
            const uint32_t fl = static_cast<uint32_t>(
                std::min<uint64_t>(in.groups[g].total_experts, static_cast<uint64_t>(std::floor(exact))));
            eff_cap[g] = fl;
            assigned += fl;
            rems.emplace_back(exact - static_cast<long double>(fl), g);
        }
        std::sort(rems.begin(), rems.end(), [](const auto & a, const auto & b) {
            if (a.first != b.first) { return a.first > b.first; }
            return a.second < b.second;
        });
        for (const auto & [rem, g] : rems) {
            (void)rem;
            if (assigned >= in.max_slots_cap) { break; }
            if (eff_cap[g] < in.groups[g].total_experts) {
                eff_cap[g]++;
                assigned++;
            }
        }
    }

    // Iterative byte-proportional allocation with leftover redistribution.
    // Groups that cannot fit even 1 slot in the remaining budget are skipped so smaller groups still admit.
    uint64_t remaining_bytes = net;
    std::vector<uint32_t> slots(K, 0);
    while (remaining_bytes > 0) {
        uint64_t rem_demand = 0;
        size_t eligible = 0;
        for (size_t g = 0; g < K; ++g) {
            const uint64_t sb = in.groups[g].slot_bytes;
            if (sb == 0 || slots[g] >= eff_cap[g] || sb > remaining_bytes) { continue; }
            rem_demand = sat_add_u64(rem_demand, sat_mul_u64(eff_cap[g] - slots[g], sb));
            eligible++;
        }
        if (eligible == 0 || rem_demand == 0) { break; }

        uint64_t added_total = 0;
        uint64_t spent_pass = 0;
        std::vector<uint64_t> add_g(K, 0);
        std::vector<std::pair<long double, size_t>> frac;
        frac.reserve(eligible);
        for (size_t g = 0; g < K; ++g) {
            const uint64_t sb = in.groups[g].slot_bytes;
            if (sb == 0 || slots[g] >= eff_cap[g] || sb > remaining_bytes) { continue; }
            const uint64_t g_rem_dem = sat_mul_u64(eff_cap[g] - slots[g], sb);
            const uint64_t share_b = (remaining_bytes >= rem_demand)
                ? g_rem_dem
                : mul_div_floor_u64(remaining_bytes, g_rem_dem, rem_demand);
            uint64_t add = std::min<uint64_t>(eff_cap[g] - slots[g], share_b / sb);
            if (add > 0) {
                add_g[g] = add;
                spent_pass += add * sb;
                added_total += add;
            }
            const long double exact =
                (static_cast<long double>(std::min(remaining_bytes, rem_demand)) * static_cast<long double>(g_rem_dem)) /
                (static_cast<long double>(rem_demand) * static_cast<long double>(sb));
            frac.emplace_back(exact - std::floor(exact), g);
        }
        if (added_total == 0) {
            // No group crossed 1 slot proportionally; give 1 slot to the best-remainder fitting group
            // (tie-break smallest slot_bytes so tighter budgets still utilize smaller groups).
            std::sort(frac.begin(), frac.end(), [&](const auto & a, const auto & b) {
                if (a.first != b.first) { return a.first > b.first; }
                return in.groups[a.second].slot_bytes < in.groups[b.second].slot_bytes;
            });
            bool placed_one = false;
            for (const auto & [rf, g] : frac) {
                (void)rf;
                if (in.groups[g].slot_bytes <= remaining_bytes && slots[g] < eff_cap[g]) {
                    slots[g]++;
                    remaining_bytes -= in.groups[g].slot_bytes;
                    placed_one = true;
                    break;
                }
            }
            if (!placed_one) { break; }
            continue;
        }
        for (size_t g = 0; g < K; ++g) { slots[g] += static_cast<uint32_t>(add_g[g]); }
        remaining_bytes = (remaining_bytes > spent_pass) ? (remaining_bytes - spent_pass) : 0u;
    }

    uint64_t used = 0;
    uint32_t total_slots = 0;
    uint32_t active_groups = 0;
    std::ostringstream dropped;
    for (size_t g = 0; g < K; ++g) {
        out.groups[g].admitted_slots = slots[g];
        out.groups[g].allocated_bytes = sat_mul_u64(slots[g], in.groups[g].slot_bytes);
        used += out.groups[g].allocated_bytes;
        total_slots += slots[g];
        if (slots[g] > 0) {
            active_groups++;
        } else if (in.groups[g].total_experts > 0) {
            if (!dropped.str().empty()) { dropped << ","; }
            dropped << "g" << g << "(0/" << in.groups[g].total_experts
                    << ",slot=" << (in.groups[g].slot_bytes >> 10) << "KiB)";
        }
    }
    out.used_bytes           = used;
    out.unused_vram_bytes    = (net > used) ? (net - used) : 0u;
    out.total_admitted_slots = total_slots;
    out.active_groups        = active_groups;

    if (total_slots == 0) {
        out.reason = "below_one_slot";
        out.detail_reason = "no group fits >=1 slot in net VRAM budget";
    } else if (active_groups < K) {
        out.reason = "admitted_partial_fallback";
        out.detail_reason = "fallback_groups=" + dropped.str();
    } else if (user_capped && total_slots == in.max_slots_cap) {
        out.reason = "capped_by_user";
    } else {
        out.reason = "admitted";
    }
    return out;
}

std::vector<uint32_t> compute_vram_pressure_group_targets(
        uint64_t                                   free_vram_bytes,
        uint64_t                                   reserve_bytes,
        uint64_t                                   hysteresis_bytes,
        const std::vector<ExpertGroupBudgetSpec> & active_groups,
        const std::vector<uint32_t> &              cur_slots) {
    const size_t K = std::min(active_groups.size(), cur_slots.size());
    std::vector<uint32_t> targets(cur_slots);
    if (K == 0 || reserve_bytes == 0 || free_vram_bytes >= reserve_bytes) {
        return targets;
    }
    if (K == 1) {
        targets[0] = compute_vram_pressure_target_slots(
            free_vram_bytes, reserve_bytes, hysteresis_bytes, active_groups[0].slot_bytes, cur_slots[0]);
        return targets;
    }
    const uint64_t deficit = reserve_bytes - free_vram_bytes;
    const uint64_t release_target = sat_add_u64(deficit, hysteresis_bytes);
    uint64_t total_bytes = 0;
    for (size_t g = 0; g < K; ++g) {
        total_bytes = sat_add_u64(total_bytes, sat_mul_u64(cur_slots[g], active_groups[g].slot_bytes));
    }
    if (total_bytes == 0 || release_target >= total_bytes) {
        std::fill(targets.begin(), targets.end(), 0u);
        return targets;
    }
    // Proportional drop across active groups, then top up greedily until freed >= release_target.
    uint64_t freed = 0;
    for (size_t g = 0; g < K; ++g) {
        const uint64_t sb = active_groups[g].slot_bytes;
        if (cur_slots[g] == 0 || sb == 0) { continue; }
        const uint64_t g_bytes = sat_mul_u64(cur_slots[g], sb);
        const uint64_t g_drop_b = mul_div_floor_u64(release_target, g_bytes, total_bytes);
        const uint32_t drop = static_cast<uint32_t>(std::min<uint64_t>(cur_slots[g], g_drop_b / sb));
        targets[g] = cur_slots[g] - drop;
        freed = sat_add_u64(freed, sat_mul_u64(drop, sb));
    }
    while (freed < release_target) {
        size_t best_g = K;
        uint64_t best_bytes = 0;
        for (size_t g = 0; g < K; ++g) {
            if (targets[g] == 0 || active_groups[g].slot_bytes == 0) { continue; }
            const uint64_t gb = sat_mul_u64(targets[g], active_groups[g].slot_bytes);
            if (gb > best_bytes) { best_bytes = gb; best_g = g; }
        }
        if (best_g == K) { break; }
        targets[best_g]--;
        freed = sat_add_u64(freed, active_groups[best_g].slot_bytes);
    }
    return targets;
}

bool ExpertCache::allocate_grouped_arena(const std::vector<uint32_t> & group_caps, std::string * err_out) {
    free_arena();
    if (!gpu_dev_ || !model_ || group_caps.size() != groups_.size()) { return true; }
    uint64_t total_slots = 0;
    size_t n_active = 0;
    for (size_t g = 0; g < groups_.size(); ++g) {
        if (group_caps[g] > 0) {
            total_slots += group_caps[g];
            n_active++;
        }
    }
    if (total_slots == 0 || n_active == 0) { return true; }

    ggml_backend_buffer_type_t gpu_buft = ggml_backend_dev_buffer_type(gpu_dev_);
    if (!gpu_buft) {
        if (err_out) { *err_out = "null GPU buffer type for expert cache"; }
        return false;
    }
    const size_t align = std::max<size_t>(ggml_backend_buft_get_alignment(gpu_buft), 32);
    const size_t meta_sz = ggml_tensor_overhead() * (n_active * 6u + 8u) + 1024u;
    arena_ctx_ = ggml_init({meta_sz, nullptr, true});
    if (!arena_ctx_) {
        if (err_out) { *err_out = "ggml_init failed for expert cache arena"; }
        return false;
    }

    struct GroupAllocPlan {
        ggml_tensor * t_gu = nullptr;
        ggml_tensor * t_g  = nullptr;
        ggml_tensor * t_u  = nullptr;
        ggml_tensor * t_d  = nullptr;
        ggml_tensor * t_ds = nullptr;
        uint64_t off_gu = 0, off_g = 0, off_u = 0, off_d = 0, off_ds = 0;
        uint64_t start_off = 0, end_off = 0;
        uint32_t cap = 0;
    };
    std::vector<GroupAllocPlan> plans(groups_.size());
    uint64_t total_sz = 0;
    const bool single_grp = (groups_.size() == 1);
    auto place = [&](ggml_tensor * t, uint64_t & out_off) -> bool {
        if (!t) { return true; }
        const uint64_t sz = static_cast<uint64_t>(ggml_backend_buft_get_alloc_size(gpu_buft, t));
        if (!checked_align_up_grp(total_sz, align, out_off)) { return false; }
        if (out_off > std::numeric_limits<uint64_t>::max() - sz) { return false; }
        total_sz = out_off + sz;
        return true;
    };

    for (size_t g = 0; g < groups_.size(); ++g) {
        const uint32_t cap = group_caps[g];
        if (cap == 0) { continue; }
        const ExpertGroupKey & k = groups_[g]->key;
        auto & gp = plans[g];
        gp.cap = cap;
        gp.start_off = total_sz;
        const std::string pfx = single_grp ? "ec_arena_" : ("ec_g" + std::to_string(g) + "_");
        if (k.fused) {
            gp.t_gu = ggml_new_tensor_3d(arena_ctx_, k.t_gu, k.ne_gu0, k.ne_gu1, cap);
            ggml_set_name(gp.t_gu, (pfx + "gu").c_str());
        } else {
            gp.t_g = ggml_new_tensor_3d(arena_ctx_, k.t_g, k.ne_g0, k.ne_g1, cap);
            gp.t_u = ggml_new_tensor_3d(arena_ctx_, k.t_u, k.ne_u0, k.ne_u1, cap);
            ggml_set_name(gp.t_g, (pfx + "g").c_str());
            ggml_set_name(gp.t_u, (pfx + "u").c_str());
        }
        gp.t_d = ggml_new_tensor_3d(arena_ctx_, k.t_d, k.ne_d0, k.ne_d1, cap);
        ggml_set_name(gp.t_d, (pfx + "d").c_str());
        if (k.has_ds) {
            gp.t_ds = ggml_new_tensor_1d(arena_ctx_, k.t_ds, cap);
            ggml_set_name(gp.t_ds, (pfx + "ds").c_str());
        }
        if (!place(gp.t_gu, gp.off_gu) || !place(gp.t_g, gp.off_g) || !place(gp.t_u, gp.off_u) ||
            !place(gp.t_d, gp.off_d) || !place(gp.t_ds, gp.off_ds)) {
            free_arena();
            if (err_out) { *err_out = "expert cache arena size overflow"; }
            return false;
        }
        gp.end_off = total_sz;
    }
    if (!checked_align_up_grp(total_sz, align, total_sz)) {
        free_arena();
        if (err_out) { *err_out = "expert cache arena tail align overflow"; }
        return false;
    }

    const size_t buft_max = ggml_backend_buft_get_max_size(gpu_buft);
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(gpu_dev_, &dev_free, &dev_total);
    if (total_sz > static_cast<uint64_t>(buft_max) ||
        (dev_total > 0 && total_sz > static_cast<uint64_t>(dev_total))) {
        free_arena();
        if (err_out) {
            *err_out = "requested expert cache arena (" + std::to_string(total_sz >> 20) +
                       " MiB) exceeds device/buffer capacity";
        }
        return false;
    }

    arena_buf_ = ggml_backend_buft_alloc_buffer(gpu_buft, static_cast<size_t>(total_sz));
    if (!arena_buf_) {
        free_arena();
        if (err_out) {
            *err_out = "failed to allocate GPU expert cache arena (" + std::to_string(total_sz >> 20) + " MiB)";
        }
        return false;
    }
    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(arena_buf_));
    auto bind = [&](ggml_tensor * t, uint64_t off) -> bool {
        return !t || ggml_backend_tensor_alloc(arena_buf_, t, base + off) == GGML_STATUS_SUCCESS;
    };

    uint32_t slot_cursor = 0;
    bool first_arena_set = false;
    for (size_t g = 0; g < groups_.size(); ++g) {
        auto & gs = *groups_[g];
        const auto & gp = plans[g];
        if (gp.cap == 0) {
            gs.active = false;
            gs.arena = ExpertArenaTensors{};
            gs.slot_base = slot_cursor;
            gs.capacity.store(0u, std::memory_order_release);
            gs.allocated_cap = 0;
            gs.main_cap.store(0u, std::memory_order_release);
            gs.shadow_slots.store(0u, std::memory_order_release);
            gs.arena_vram_bytes.store(0u, std::memory_order_release);
            gs.resident_slots.store(0, std::memory_order_release);
            continue;
        }
        if (!bind(gp.t_gu, gp.off_gu) || !bind(gp.t_g, gp.off_g) || !bind(gp.t_u, gp.off_u) ||
            !bind(gp.t_d, gp.off_d) || !bind(gp.t_ds, gp.off_ds)) {
            free_arena();
            if (err_out) { *err_out = "failed to bind expert cache arena tensors"; }
            return false;
        }
        gs.arena.gate_up    = gp.t_gu;
        gs.arena.gate       = gp.t_g;
        gs.arena.up         = gp.t_u;
        gs.arena.down       = gp.t_d;
        gs.arena.down_scale = gp.t_ds;
        gs.arena.fused      = gs.key.fused;
        gs.arena.capacity   = gp.cap;
        gs.active           = true;
        gs.slot_base        = slot_cursor;
        gs.capacity.store(gp.cap, std::memory_order_release);
        gs.allocated_cap    = gp.cap;
        gs.arena_vram_bytes.store(gp.end_off - gp.start_off, std::memory_order_release);
        gs.resident_slots.store(0, std::memory_order_release);
        slot_cursor += gp.cap;
        if (!first_arena_set) {
            arena_ = gs.arena;
            first_arena_set = true;
        }
    }

    capacity_slots_.store(static_cast<uint32_t>(total_slots), std::memory_order_release);
    arena_vram_bytes_.store(static_cast<uint64_t>(ggml_backend_buffer_get_size(arena_buf_)), std::memory_order_release);

    slots_.reset(new SlotEntry[total_slots]);
    slots_count_ = static_cast<size_t>(total_slots);
    events_allocated_.store(0u, std::memory_order_relaxed);
    for (size_t g = 0; g < groups_.size(); ++g) {
        const auto & gs = *groups_[g];
        const uint32_t gs_cap = gs.capacity.load(std::memory_order_acquire);
        for (uint32_t j = 0; j < gs_cap; ++j) {
            slots_[static_cast<size_t>(gs.slot_base + j)].group_id = static_cast<int32_t>(g);
        }
    }
    arena_generation_.fetch_add(1, std::memory_order_acq_rel);
    return true;
}

ggml_backend_event_t ExpertCache::ensure_slot_event(ggml_backend_event_t & ev) {
    if (ev) { return ev; }
    if (force_null_events_for_test_ || !gpu_dev_) { return nullptr; }
    const auto t0 = std::chrono::steady_clock::now();
    ev = ggml_backend_event_new(gpu_dev_);
    const uint64_t dt = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
    init_events_us_.fetch_add(dt, std::memory_order_relaxed);
    if (ev) { events_allocated_.fetch_add(1u, std::memory_order_relaxed); }
    return ev;
}

void ExpertCache::release_arena_with_reason(const char * reason, const std::string & detail) {
    ScopedDecodeOwner owner_guard(decode_owner_);
    if (!owner_guard) { return; }
    stop_promoter();
    if (compute_backend_) { ggml_backend_synchronize(compute_backend_); }
    if (xfer_backend_ && xfer_backend_ != compute_backend_) { ggml_backend_synchronize(xfer_backend_); }
    free_arena();
    if (stage_buf_) {
        ggml_backend_buffer_free(stage_buf_);
        stage_buf_ = nullptr;
    }
    stage_ptr_ = nullptr;
    stage_cap_ = 0;
    stage_fallback_.clear();
    stage_fallback_.shrink_to_fit();
    if (owns_xfer_be_ && xfer_backend_) {
        ggml_backend_free(xfer_backend_);
    }
    xfer_backend_ = nullptr;
    owns_xfer_be_ = false;
    if (lookup_) {
        for (size_t i = 0; i < total_lookup_entries_; ++i) {
            lookup_[i].store(-1, std::memory_order_release);
        }
    }
    for (auto & gp : groups_) {
        if (!gp) { continue; }
        gp->active = false;
        gp->arena = ExpertArenaTensors{};
        gp->capacity.store(0u, std::memory_order_release);
        gp->main_cap.store(0u, std::memory_order_release);
        gp->shadow_slots.store(0u, std::memory_order_release);
        gp->arena_vram_bytes.store(0u, std::memory_order_release);
        gp->resident_slots.store(0, std::memory_order_release);
    }
    {
        std::lock_guard<std::mutex> lk(promo_mu_);
        for (auto & gp : groups_) {
            if (gp) { gp->free_slots.clear(); }
        }
    }
    active_.store(false, std::memory_order_release);
    capacity_slots_.store(0, std::memory_order_release);
    arena_vram_bytes_.store(0, std::memory_order_release);
    resident_slots_.store(0, std::memory_order_release);
    status_reason_.store(reason ? reason : "arena_released", std::memory_order_release);
    detail_reason_ = detail;
    if (gpu_dev_) {
        size_t pf = 0, pt = 0;
        ggml_backend_dev_memory(gpu_dev_, &pf, &pt);
        post_init_free_vram_bytes_ = static_cast<uint64_t>(pf);
    }
}

uint32_t ExpertCache::layer_n_experts(int32_t layer) const {
    if (layer < 0 || static_cast<size_t>(layer) >= layer_n_experts_.size()) { return 0; }
    return layer_n_experts_[static_cast<size_t>(layer)];
}

int32_t ExpertCache::group_for_layer(int32_t layer) const {
    if (layer < 0 || static_cast<size_t>(layer) >= layer_group_.size()) { return -1; }
    const int32_t gid = layer_group_[static_cast<size_t>(layer)];
    if (gid < 0 || static_cast<size_t>(gid) >= groups_.size() || !groups_[static_cast<size_t>(gid)]->active ||
        groups_[static_cast<size_t>(gid)]->capacity.load(std::memory_order_acquire) == 0u) {
        return -1;
    }
    return gid;
}

ExpertLayerDisposition ExpertCache::layer_disposition(int32_t layer) const {
    if (layer < 0 || static_cast<size_t>(layer) >= layer_disp_.size()) {
        return ExpertLayerDisposition::DenseFfn;
    }
    return layer_disp_[static_cast<size_t>(layer)];
}

ExpertArenaTensors ExpertCache::arena_for_group(int32_t group_id) const {
    if (group_id < 0 || static_cast<size_t>(group_id) >= groups_.size()) { return {}; }
    return groups_[static_cast<size_t>(group_id)]->arena;
}

ExpertArenaTensors ExpertCache::arena_for_layer(int32_t layer) const {
    const int32_t gid = group_for_layer(layer);
    return (gid >= 0) ? arena_for_group(gid) : ExpertArenaTensors{};
}

uint32_t ExpertCache::arena_slot_index(int32_t global_slot) const {
    if (global_slot < 0) { return 0; }
    if (!slots_ || static_cast<size_t>(global_slot) >= slots_count_) {
        return static_cast<uint32_t>(global_slot);
    }
    const int32_t gid = slots_[static_cast<size_t>(global_slot)].group_id;
    if (gid < 0 || static_cast<size_t>(gid) >= groups_.size()) {
        return static_cast<uint32_t>(global_slot);
    }
    const GroupState & gs = *groups_[static_cast<size_t>(gid)];
    const uint32_t local = static_cast<uint32_t>(global_slot) - gs.slot_base;
    if (gs.reversed_arena_slots && gs.max_physical_slots > local) {
        return gs.max_physical_slots - 1u - local;
    }
    return local;
}

bool ExpertCache::layer_holds_all_experts(int32_t layer) const {
    const int32_t gid = group_for_layer(layer);
    if (gid < 0) { return false; }
    const auto & gs = *groups_[static_cast<size_t>(gid)];
    return gs.active && gs.total_experts > 0 && gs.capacity.load(std::memory_order_acquire) >= gs.total_experts;
}

bool ExpertCache::all_cached_groups_hold_all() const {
    if (!active_.load(std::memory_order_acquire) || groups_.empty()) { return false; }
    bool saw_active = false;
    for (const auto & gp : groups_) {
        if (!gp || gp->total_experts == 0) { continue; }
        if (!gp->active || gp->capacity.load(std::memory_order_acquire) < gp->total_experts) { return false; }
        saw_active = true;
    }
    return saw_active;
}

uint32_t ExpertCache::main_capacity_for_group(int32_t group_id) const {
    if (group_id < 0 || static_cast<size_t>(group_id) >= groups_.size()) { return 0; }
    std::lock_guard<std::mutex> lk(promo_mu_);
    return groups_[static_cast<size_t>(group_id)]->main_cap.load(std::memory_order_acquire);
}

uint32_t ExpertCache::shadow_capacity_for_group(int32_t group_id) const {
    if (group_id < 0 || static_cast<size_t>(group_id) >= groups_.size()) { return 0; }
    return groups_[static_cast<size_t>(group_id)]->shadow_slots.load(std::memory_order_acquire);
}

ExpertCacheStats ExpertCache::stats() const {
    ExpertCacheStats st{};
    st.active                    = active_.load(std::memory_order_acquire);
    st.mode                      = cfg_.mode;
    st.status_reason             = status_reason_.load(std::memory_order_acquire);
    st.detail_reason             = detail_reason_;
    st.capacity_slots            = capacity_slots_.load(std::memory_order_acquire);
    st.resident_slots            = resident_slots_.load(std::memory_order_acquire);
    st.pinned_on_load            = pinned_on_load_;
    st.arena_vram_bytes          = arena_vram_bytes_.load(std::memory_order_acquire);
    st.staging_host_bytes        = static_cast<uint64_t>(stage_cap_);
    st.single_expert_bytes       = slot_bytes_;
    st.min_slot_bytes            = min_slot_bytes_;
    st.max_slot_bytes            = max_slot_bytes_;
    st.gross_budget_bytes        = gross_budget_;
    st.net_budget_bytes          = net_budget_;
    st.unused_vram_bytes         = unused_vram_bytes_;
    st.post_init_free_vram_bytes = post_init_free_vram_bytes_;
    st.num_groups                = static_cast<uint32_t>(groups_.size());
    st.total_moe_layers          = total_moe_layers_;
    st.dense_layers              = dense_layers_;
    st.already_gpu_layers        = already_gpu_layers_;
    st.fallback_cpu_layers       = fallback_cpu_layers_;
    st.heterogeneous             = (groups_.size() > 1);
    st.load_pin_ms               = load_pin_ms_;
    st.hits                      = hits_.load(std::memory_order_relaxed);
    st.misses                    = misses_.load(std::memory_order_relaxed);
    st.hit_bytes                 = hit_bytes_.load(std::memory_order_relaxed);
    st.miss_bytes                = miss_bytes_.load(std::memory_order_relaxed);
    st.all_k_hit_layers          = all_k_hits_.load(std::memory_order_relaxed);
    st.partial_hit_layers        = partial_hits_.load(std::memory_order_relaxed);
    st.zero_hit_layers           = zero_hits_.load(std::memory_order_relaxed);
    st.promotions_enqueued       = promos_enq_.load(std::memory_order_relaxed);
    st.promotions_completed      = promos_done_.load(std::memory_order_relaxed);
    st.promotions_failed         = promos_fail_.load(std::memory_order_relaxed);
    st.promotions_skipped_busy   = promos_busy_.load(std::memory_order_relaxed);
    st.evictions                 = evictions_.load(std::memory_order_relaxed);
    st.promo_bytes               = promo_bytes_.load(std::memory_order_relaxed);
    st.promo_dma_us              = promo_dma_us_.load(std::memory_order_relaxed);
    st.promo_wait_evict_us       = promo_wait_evict_us_.load(std::memory_order_relaxed);
    st.null_event_sync_fallbacks = null_event_sync_fallbacks_.load(std::memory_order_relaxed);
    st.events_allocated          = events_allocated_.load(std::memory_order_relaxed);
    st.init_events_ms            = static_cast<double>(init_events_us_.load(std::memory_order_relaxed)) / 1000.0;
    st.vram_pressure_shrinks     = vram_pressure_shrinks_.load(std::memory_order_relaxed);
    st.owner_violations          = decode_owner_.violations();
    st.tokens_observed           = tokens_obs_.load(std::memory_order_relaxed);
    st.adaptive_promo_enabled    = adaptive_promo_active();
    st.adaptive_promo_budget = st.adaptive_promo_enabled
        ? last_adaptive_budget_.load(std::memory_order_relaxed)
        : (cfg_.meta_controller_enabled
               ? [&]() { std::lock_guard<std::mutex> lk(promo_mu_); return meta_ctrl_.current_params().promotion_budget_per_tok; }()
               : cfg_.lfu_max_promos_per_tok);

    st.groups.reserve(groups_.size());
    for (size_t g = 0; g < groups_.size(); ++g) {
        const auto & gs = *groups_[g];
        ExpertGroupStats out_g{};
        out_g.group_id             = static_cast<uint32_t>(g);
        out_g.active               = gs.active;
        out_g.fused                = gs.key.fused;
        out_g.t_gate_up            = gs.key.t_gu;
        out_g.t_gate               = gs.key.t_g;
        out_g.t_up                 = gs.key.t_u;
        out_g.t_down               = gs.key.t_d;
        out_g.t_down_scale         = gs.key.t_ds;
        out_g.has_down_scale       = gs.key.has_ds;
        out_g.n_layers             = gs.n_layers;
        out_g.total_experts        = gs.total_experts;
        out_g.slot_base            = gs.slot_base;
        out_g.capacity_slots       = gs.capacity.load(std::memory_order_acquire);
        out_g.resident_slots       = gs.resident_slots.load(std::memory_order_acquire);
        out_g.shadow_slots         = gs.shadow_slots.load(std::memory_order_acquire);
        out_g.slot_bytes           = gs.key.slot_bytes();
        out_g.arena_vram_bytes     = gs.arena_vram_bytes.load(std::memory_order_acquire);
        out_g.hits                 = gs.hits.load(std::memory_order_relaxed);
        out_g.misses               = gs.misses.load(std::memory_order_relaxed);
        out_g.hit_bytes            = gs.hit_bytes.load(std::memory_order_relaxed);
        out_g.miss_bytes           = gs.miss_bytes.load(std::memory_order_relaxed);
        out_g.evictions            = gs.evictions.load(std::memory_order_relaxed);
        out_g.promotions_completed = gs.promos_done.load(std::memory_order_relaxed);
        out_g.promotions_failed    = gs.promos_fail.load(std::memory_order_relaxed);
        out_g.promo_bytes          = gs.promo_bytes.load(std::memory_order_relaxed);
        out_g.promo_dma_us         = gs.promo_dma_us.load(std::memory_order_relaxed);
        if (gs.active && out_g.capacity_slots > 0u) { st.active_groups++; }
        st.groups.push_back(out_g);
    }

    st.layers.reserve(n_layers_);
    for (uint32_t il = 0; il < n_layers_; ++il) {
        ExpertLayerStats ls{};
        ls.layer_idx       = static_cast<int32_t>(il);
        ls.group_id        = (il < layer_group_.size()) ? layer_group_[il] : -1;
        ls.n_experts       = (il < layer_n_experts_.size()) ? layer_n_experts_[il] : 0u;
        ls.disposition     = (il < layer_disp_.size()) ? layer_disp_[il] : ExpertLayerDisposition::DenseFfn;
        ls.fallback_reason = (il < layer_fallback_reason_.size()) ? layer_fallback_reason_[il] : std::string{};
        ls.hits            = layer_hits_ ? layer_hits_[il].load(std::memory_order_relaxed) : 0u;
        ls.misses          = layer_misses_ ? layer_misses_[il].load(std::memory_order_relaxed) : 0u;
        if (ls.disposition == ExpertLayerDisposition::Cached && ls.group_id >= 0 &&
            static_cast<size_t>(ls.group_id) < st.groups.size() && st.groups[static_cast<size_t>(ls.group_id)].active) {
            st.cached_layers++;
        }
        st.layers.push_back(std::move(ls));
    }
    return st;
}

std::string format_expert_cache_summary(const ExpertCacheStats & st) {
    std::ostringstream os;
    os << "[zwaan-native] expert_cache: active=" << (st.active ? 1 : 0)
       << " mode=" << expert_cache_mode_name(st.mode)
       << " reason=" << (st.status_reason ? st.status_reason : "unknown");
    if (!st.detail_reason.empty()) {
        os << " detail=\"" << st.detail_reason << "\"";
    }
    os << " groups=" << st.active_groups << "/" << st.num_groups
       << " layers(cached=" << st.cached_layers
       << ",gpu=" << st.already_gpu_layers
       << ",cpu_fb=" << st.fallback_cpu_layers
       << ",dense=" << st.dense_layers << ")"
       << " slots=" << st.resident_slots << "/" << st.capacity_slots
       << " fill=" << st.fill_ratio()
       << " byte_hr=" << st.byte_weighted_hit_rate()
       << " amort=" << st.promo_amortization()
       << " arena_mib=" << (static_cast<double>(st.arena_vram_bytes) / (1024.0 * 1024.0))
       << " unused_mib=" << (static_cast<double>(st.unused_vram_bytes) / (1024.0 * 1024.0));
    return os.str();
}

void log_expert_cache_summary(const ExpertCacheStats & st) {
    if (const char * ql = std::getenv("ZWAAN_QUIET_LOGS"); ql && std::strcmp(ql, "1") == 0) {
        return;
    }
    const std::string line = format_expert_cache_summary(st);
    std::fprintf(stderr, "%s\n", line.c_str());
}

void emit_expert_cache_runtime_json_if_env(const ExpertCacheStats & st, bool hybrid_split_active) {
    const char * e = std::getenv("ZWAAN_SPLIT_TIMERS");
    if (!e || std::strcmp(e, "1") != 0) { return; }
    std::fprintf(stderr,
        "{\"type\":\"expert_cache_runtime\",\"active\":%d,\"mode\":\"%s\","
        "\"capacity_slots\":%u,\"cached_layers\":%u,\"hybrid_split_active\":%d,"
        "\"reason\":\"%s\"}\n",
        st.active ? 1 : 0,
        expert_cache_mode_name(st.mode),
        st.capacity_slots,
        st.cached_layers,
        hybrid_split_active ? 1 : 0,
        st.status_reason ? st.status_reason : "unknown");
    std::fflush(stderr);
}

} // namespace zwaan::native
