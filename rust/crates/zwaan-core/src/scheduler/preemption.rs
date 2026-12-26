//! Opt-in safe preemption & recomputation policy (Z7.3).
//!
//! Default scheduler mode keeps `conservative_output_reservation = true` so active requests
//! hold their full KV budget and never require mid-decode preemption.
//! When preemption is explicitly enabled under overcommit or safety-floor pressure:
//! - Hybrid / recurrent models without verified checkpoint support are strictly refused.
//! - Victim selection is 100% deterministic (never random or hash-map ordered).
//! - Per-request `max_preemptions_per_request` bounds retries to prevent livelock.
//! - Prefers `HostTierOffload` only when `paged_kv && host_blocks > 0`, else `RecomputeFromPrefix`.

use serde::{Deserialize, Serialize};

use super::types::{RequestId, SeqSlot};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreemptionMode {
    #[default]
    RecomputeFromPrefix,
    HostTierOffload,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreemptionPolicy {
    pub enabled: bool,
    pub preferred_mode: PreemptionMode,
    pub max_preemptions_per_request: u32,
    pub is_hybrid_recurrent: bool,
    pub hybrid_checkpoint_verified: bool,
}

impl Default for PreemptionPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            preferred_mode: PreemptionMode::RecomputeFromPrefix,
            max_preemptions_per_request: 2,
            is_hybrid_recurrent: false,
            hybrid_checkpoint_verified: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreemptionCandidate {
    pub req_id: RequestId,
    pub seq_slot: SeqSlot,
    pub priority: i32,
    pub preemption_count: u32,
    pub remaining_output_tokens: usize,
    pub arrival_seq: u64,
    pub committed_kv_tokens: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreemptionDecision {
    Victim {
        req_id: RequestId,
        action: PreemptionMode,
    },
    RefusedDisabled,
    RefusedHybridRecurrent,
    RefusedNoEligibleVictim,
    RefusedAllMaxPreemptions,
}

/// Choose the exact preemption action allowed for the current runtime configuration.
pub fn resolve_preemption_action(
    preferred: PreemptionMode,
    paged_kv: bool,
    paged_host_blocks: usize,
) -> PreemptionMode {
    match preferred {
        PreemptionMode::HostTierOffload if paged_kv && paged_host_blocks > 0 => {
            PreemptionMode::HostTierOffload
        }
        _ => PreemptionMode::RecomputeFromPrefix,
    }
}

/// Deterministically select a preemption victim without heap allocation.
///
/// Ordering (smallest tuple wins eviction):
/// 1. Lowest `priority` (never evict aged or already-boosted requests ahead of lower priority)
/// 2. Fewest `preemption_count` (spread pressure to avoid repeatedly targeting one request)
/// 3. Largest `remaining_output_tokens` (inverted: shed longest remaining work first)
/// 4. Youngest `arrival_seq` (inverted: minimize discarded progress)
/// 5. Highest `req_id` (inverted: deterministic tie-breaker)
pub fn select_preemption_victim(
    candidates: &[PreemptionCandidate],
    policy: &PreemptionPolicy,
    paged_kv: bool,
    paged_host_blocks: usize,
) -> PreemptionDecision {
    if !policy.enabled {
        return PreemptionDecision::RefusedDisabled;
    }
    if policy.is_hybrid_recurrent && !policy.hybrid_checkpoint_verified {
        return PreemptionDecision::RefusedHybridRecurrent;
    }
    if candidates.is_empty() {
        return PreemptionDecision::RefusedNoEligibleVictim;
    }

    let mut best: Option<&PreemptionCandidate> = None;
    let mut saw_capped = false;
    for cand in candidates {
        if cand.preemption_count >= policy.max_preemptions_per_request {
            saw_capped = true;
            continue;
        }
        let better = match best {
            None => true,
            Some(cur) => victim_key(cand) < victim_key(cur),
        };
        if better {
            best = Some(cand);
        }
    }

    match best {
        Some(v) => PreemptionDecision::Victim {
            req_id: v.req_id,
            action: resolve_preemption_action(policy.preferred_mode, paged_kv, paged_host_blocks),
        },
        None if saw_capped => PreemptionDecision::RefusedAllMaxPreemptions,
        None => PreemptionDecision::RefusedNoEligibleVictim,
    }
}

#[inline]
fn victim_key(c: &PreemptionCandidate) -> (i32, u32, usize, u64, u64) {
    (
        c.priority,
        c.preemption_count,
        usize::MAX - c.remaining_output_tokens,
        u64::MAX - c.arrival_seq,
        u64::MAX - c.req_id.0,
    )
}
