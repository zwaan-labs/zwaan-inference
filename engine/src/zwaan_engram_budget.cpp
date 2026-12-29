// Zwaan Joint Host RAM + VRAM 3-Tier Engram/PLE Budget Planner (Z10F Section 4 C1b).
//
// Zero llama.cpp dependencies and zero ggml.h exposure.
// Single pure-function arbitration order:
//   VRAM: non-EC required -> ExpertCache -> optional Tier 0 hot-row surplus
//   RAM:  OS/KV/non-PLE/MoE/ring floors -> Tier 1 RAM-head (commit/cgroup/zram/PSI/swap guarded)
//         -> Tier 2 SSD-tail CLOCK cache

#include "zwaan_ple_storage.h"

#include <algorithm>
#include <limits>

namespace zwaan::native {

namespace {

inline uint64_t sat_add_eb(uint64_t a, uint64_t b) {
    return (a > std::numeric_limits<uint64_t>::max() - b)
        ? std::numeric_limits<uint64_t>::max()
        : (a + b);
}

inline uint64_t sat_sub_eb(uint64_t a, uint64_t b) {
    return (a > b) ? (a - b) : 0u;
}

bool is_swap_thrash_risk(const ZwaanHostMemorySnapshot & h, uint64_t reserve) {
    if (h.psi_available && h.psi_full_avg10 >= zwaan_pressure_thresholds::kPsiFullCritEnter) {
        return true;
    }
    if (h.mem_total_bytes > 0 && h.zram_compr_bytes > (h.mem_total_bytes / 4u)) {
        return true;
    }
    if (h.swap_breakdown_available) {
        if (h.disk_swap_total_bytes > 0 && h.disk_swap_free_bytes < (h.disk_swap_total_bytes / 8u)) {
            return true;
        }
    } else if (h.swap_total_bytes > 0 && h.swap_free_bytes < (h.swap_total_bytes / 8u)) {
        return true;
    }
    if (h.win_commit_limit_bytes > 0 && h.win_commit_avail_bytes < sat_add_eb(reserve, reserve)) {
        return true;
    }
    if (h.darwin_pressure_level >= 4) {
        return true;
    }
    return false;
}

} // namespace

EngramTierPlan plan_joint_host_vram_tiers(const EngramTierInput & in) {
    EngramTierPlan out{};
    out.os_reserve_bytes = static_cast<uint64_t>(in.host_mem.dynamic_os_reserve_bytes());
    out.ring_slab_bytes  = in.ring_slab_bytes;

    // 1. VRAM arbitration: non-EC required -> ExpertCache -> optional Tier 0 Engram hot-row surplus.
    const uint64_t vram_after_base = sat_sub_eb(in.free_vram_bytes, in.vram_non_ec_required_bytes);
    out.vram_expert_cache_bytes = std::min(vram_after_base, in.expert_cache_demand_bytes);
    const uint64_t vram_surplus = sat_sub_eb(vram_after_base, out.vram_expert_cache_bytes);
    const bool ec_fully_served = (out.vram_expert_cache_bytes >= in.expert_cache_demand_bytes);
    if (in.engram_table_bytes > 0 && in.gpu_supports_raw_quant && ec_fully_served &&
        vram_surplus >= in.min_vram_hot_bytes) {
        const uint64_t want_v = (in.explicit_vram_bytes > 0)
            ? std::min(in.explicit_vram_bytes, in.engram_table_bytes)
            : std::min(vram_surplus / 2u, in.engram_table_bytes);
        if (want_v >= in.min_vram_hot_bytes && want_v <= vram_surplus) {
            out.vram_engram_hot_bytes = want_v;
        }
    }

    // 2. Host RAM floors: non-PLE + MoE + KV host reserve + async ring slabs + OS reserve.
    const uint64_t eff_avail = static_cast<uint64_t>(in.host_mem.effective_available_bytes());
    uint64_t host_floor = sat_add_eb(in.non_ple_host_bytes, in.moe_expert_host_bytes);
    host_floor = sat_add_eb(host_floor, in.kv_host_reserve_bytes);
    host_floor = sat_add_eb(host_floor, in.ring_slab_bytes);
    host_floor = sat_add_eb(host_floor, out.os_reserve_bytes);
    out.spare_ram_bytes = sat_sub_eb(eff_avail, host_floor);

    if (in.engram_table_bytes == 0) {
        out.policy = PleResidencyPolicy::RamResident;
        out.reason = "no_engram_table";
        return out;
    }
    const ZwaanPressureLevel pressure = in.has_active_pressure_override
        ? in.pressure_override
        : in.host_mem.pressure_level();
    const bool mf_demote = (in.major_faults_demote_thresh > 0 &&
                            in.major_faults_delta >= in.major_faults_demote_thresh);
    out.major_fault_demoted = mf_demote;
    out.swap_blocked_tier1  = is_swap_thrash_risk(in.host_mem, out.os_reserve_bytes);

    if (pressure == ZWAAN_PRESSURE_CRITICAL) {
        out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
        out.reason = "host_pressure_critical_uncached";
        return out;
    }
    if (eff_avail == 0) {
        out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
        out.ssd_cache_bytes = (in.explicit_cache_bytes > 0)
            ? std::min(in.explicit_cache_bytes, in.engram_table_bytes)
            : 0u;
        out.reason = "ram_availability_unknown";
        return out;
    }

    // Reserve at least 1 extra os_reserve_bytes margin above host_floor before pinning Tier 1 RAM-head.
    const uint64_t headroom_for_tiers = sat_sub_eb(out.spare_ram_bytes, out.os_reserve_bytes);
    if (pressure == ZWAAN_PRESSURE_NORMAL && !out.swap_blocked_tier1 && !mf_demote &&
        headroom_for_tiers >= in.engram_table_bytes &&
        in.explicit_head_bytes == 0 && in.explicit_cache_bytes == 0) {
        out.policy = PleResidencyPolicy::RamResident;
        out.ram_head_bytes = in.engram_table_bytes;
        out.reason = "ram_rich_resident";
        return out;
    }

    // 3. Tier 1 RAM-head pin (respect Win32 commit headroom, Linux cgroup/zram/PSI, and major faults).
    uint64_t max_head_room = headroom_for_tiers;
    if (in.host_mem.win_commit_limit_bytes > 0) {
        const uint64_t commit_margin = sat_add_eb(out.os_reserve_bytes, out.os_reserve_bytes);
        const uint64_t commit_spare = sat_sub_eb(
            static_cast<uint64_t>(in.host_mem.win_commit_avail_bytes), commit_margin);
        max_head_room = std::min(max_head_room, commit_spare);
    }
    const bool allow_tier1 = (pressure == ZWAAN_PRESSURE_NORMAL) && !out.swap_blocked_tier1 && !mf_demote;
    const uint64_t min_t2 = std::min(in.min_cache_bytes, in.engram_table_bytes);
    if (allow_tier1 && max_head_room > min_t2) {
        const uint64_t avail_for_head = sat_sub_eb(max_head_room, min_t2);
        const uint64_t want_head = (in.explicit_head_bytes > 0)
            ? std::min(in.explicit_head_bytes, in.engram_table_bytes)
            : std::min(avail_for_head / 2u, in.engram_table_bytes);
        out.ram_head_bytes = std::min(want_head, avail_for_head);
    }

    // 4. Tier 2 SSD-tail CLOCK cache from remaining spare RAM (shrunk on Elevated pressure).
    const uint64_t rem_table = sat_sub_eb(in.engram_table_bytes, out.ram_head_bytes);
    const uint64_t rem_spare = sat_sub_eb(out.spare_ram_bytes, out.ram_head_bytes);
    const uint64_t hi = std::max(in.min_cache_bytes, in.max_cache_bytes);
    uint64_t t2 = 0;
    if (in.explicit_cache_bytes > 0) {
        t2 = std::min(in.explicit_cache_bytes, rem_table);
    } else if (rem_spare >= in.min_cache_bytes) {
        t2 = std::clamp<uint64_t>(rem_spare / 16u, in.min_cache_bytes, hi);
    } else if (rem_spare > 0) {
        t2 = std::min(hi, rem_spare / 2u);
    }
    if (pressure == ZWAAN_PRESSURE_ELEVATED) {
        t2 /= 2u;
    }
    out.ssd_cache_bytes = std::min(t2, rem_table);
    out.policy = PleResidencyPolicy::StorageBackedBoundedCache;
    if (mf_demote) {
        out.reason = "major_fault_demoted_tier1";
    } else if (out.swap_blocked_tier1) {
        out.reason = "swap_guard_blocked_tier1";
    } else if (pressure == ZWAAN_PRESSURE_ELEVATED) {
        out.reason = "host_pressure_elevated_shrunk";
    } else if (out.ram_head_bytes > 0) {
        out.reason = "ram_head_plus_ssd_tail";
    } else if (out.ssd_cache_bytes > 0) {
        out.reason = "ssd_tail_bounded_cache";
    } else {
        out.reason = "oversubscribed_uncached";
    }
    return out;
}

} // namespace zwaan::native
