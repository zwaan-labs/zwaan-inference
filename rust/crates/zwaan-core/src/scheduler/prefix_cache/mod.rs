//! Z7.4a in-memory RadixAttention-style prefix cache (zero new C ABI symbols).

mod trie;
mod types;

use std::collections::HashMap;
use std::time::Instant;

use super::policy::PressureBand;
use super::types::{RequestId, SeqSlot};
use trie::{align_down, blocks_for, common_prefix_len, default_compat_hash, RadixTrie};
pub use types::{
    evaluate_prefix_cache_support, validate_isolation_domain, PrefixCacheCompatKey,
    PrefixCacheConfig, PrefixCacheError, PrefixCacheSupport, PrefixCacheTelemetry, PrefixLookupHit,
    RESERVED_PRIVATE_SEQ_PREFIX,
};

struct CacheEntry {
    id: u64,
    node_id: u64,
    compat: PrefixCacheCompatKey,
    compat_hash: u64,
    depth_tokens: usize,
    source_req_id: Option<RequestId>,
    source_slot: SeqSlot,
    source_alive: bool,
    retained_by_cache: bool,
    ref_count: usize,
    last_access_tick: u64,
}

pub struct PrefixRadixCache {
    cfg: PrefixCacheConfig,
    base_compat: PrefixCacheCompatKey,
    support: PrefixCacheSupport,
    trie: RadixTrie,
    entries: HashMap<u64, CacheEntry>,
    next_entry_id: u64,
    access_tick: u64,
    private_scope_seq: u64,
    pressure_band: PressureBand,
    retention_frozen: bool,
    compat_hash_fn: fn(&PrefixCacheCompatKey) -> u64,
    telemetry: PrefixCacheTelemetry,
}

impl PrefixRadixCache {
    pub fn new(
        cfg: PrefixCacheConfig,
        base_compat: PrefixCacheCompatKey,
        support: PrefixCacheSupport,
    ) -> Result<Self, PrefixCacheError> {
        cfg.validate()?;
        base_compat.validate_domain()?;
        Ok(Self {
            cfg,
            base_compat,
            support,
            trie: RadixTrie::new(),
            entries: HashMap::new(),
            next_entry_id: 1,
            access_tick: 0,
            private_scope_seq: 0,
            pressure_band: PressureBand::Normal,
            retention_frozen: false,
            compat_hash_fn: default_compat_hash,
            telemetry: PrefixCacheTelemetry::default(),
        })
    }

    /// Override bucket hashers for deterministic hash-collision tests (never weakens exact match).
    #[doc(hidden)]
    pub fn set_hash_fns_for_test(
        &mut self,
        token_hash_fn: fn(i32) -> u64,
        compat_hash_fn: fn(&PrefixCacheCompatKey) -> u64,
    ) {
        self.trie.token_hash_fn = token_hash_fn;
        self.compat_hash_fn = compat_hash_fn;
    }

    pub fn config(&self) -> &PrefixCacheConfig {
        &self.cfg
    }

    pub fn base_compat(&self) -> &PrefixCacheCompatKey {
        &self.base_compat
    }

    pub fn support(&self) -> &PrefixCacheSupport {
        &self.support
    }

    pub fn set_support(&mut self, support: PrefixCacheSupport) {
        self.support = support;
    }

    pub fn pressure_band(&self) -> PressureBand {
        self.pressure_band
    }

    pub fn is_retention_frozen(&self) -> bool {
        self.retention_frozen
    }

    pub fn telemetry(&self) -> PrefixCacheTelemetry {
        self.telemetry
    }

    pub fn entry_ref_count(&self, entry_id: u64) -> Option<usize> {
        self.entries.get(&entry_id).map(|e| e.ref_count)
    }

    pub fn entry_source_alive(&self, entry_id: u64) -> Option<bool> {
        self.entries.get(&entry_id).map(|e| e.source_alive)
    }

    pub fn next_private_domain(&mut self) -> String {
        self.private_scope_seq = self.private_scope_seq.saturating_add(1);
        format!(
            "{RESERVED_PRIVATE_SEQ_PREFIX}scope_{}",
            self.private_scope_seq
        )
    }

    /// Resolve a request's effective compatibility key against `base_compat` and `spec` domain.
    pub fn resolve_compat_key(
        &self,
        req_domain: Option<&str>,
        override_key: Option<&PrefixCacheCompatKey>,
    ) -> Result<PrefixCacheCompatKey, PrefixCacheError> {
        validate_isolation_domain(req_domain)?;
        let mut key = override_key
            .cloned()
            .unwrap_or_else(|| self.base_compat.clone());
        key.validate_domain()?;
        match req_domain {
            Some(d) if !d.trim().is_empty() => {
                if !key.isolation_domain.is_empty()
                    && override_key.is_some()
                    && key.isolation_domain != d
                {
                    return Err(PrefixCacheError::ConflictingIsolationDomain {
                        request: d.to_string(),
                        compat: key.isolation_domain,
                    });
                }
                key.isolation_domain = d.to_string();
            }
            Some(_) => {
                key.isolation_domain.clear();
            }
            None => {
                if override_key.is_none() {
                    key.isolation_domain.clear();
                }
            }
        }
        Ok(key)
    }

    pub fn record_unsupported_fallback(&mut self) {
        self.telemetry.unsupported_fallbacks =
            self.telemetry.unsupported_fallbacks.saturating_add(1);
    }

    pub fn record_cow_fork_ok(&mut self, restore_us: u64) {
        self.telemetry.cow_forks = self.telemetry.cow_forks.saturating_add(1);
        self.telemetry.restore_us_total =
            self.telemetry.restore_us_total.saturating_add(restore_us);
    }

    /// Undo a speculative hit when `seq_fork_prefix` fails or returns an unexpected length.
    pub fn abort_lookup_hit(&mut self, entry_id: u64, matched_len: usize) -> Vec<SeqSlot> {
        self.telemetry.hits = self.telemetry.hits.saturating_sub(1);
        self.telemetry.compatible_hits = self.telemetry.compatible_hits.saturating_sub(1);
        self.telemetry.reused_tokens = self
            .telemetry
            .reused_tokens
            .saturating_sub(matched_len as u64);
        self.telemetry.saved_prefill_tokens = self
            .telemetry
            .saved_prefill_tokens
            .saturating_sub(matched_len as u64);
        self.telemetry.misses = self.telemetry.misses.saturating_add(1);
        self.release_pin(entry_id)
    }

    pub fn record_request_prefill_outcome(
        &mut self,
        is_warm: bool,
        uncached_prefill_tokens: u64,
        prefill_us: u64,
        ttft_us: u64,
    ) {
        if is_warm {
            self.telemetry.warm_requests = self.telemetry.warm_requests.saturating_add(1);
            self.telemetry.warm_prefill_tokens = self
                .telemetry
                .warm_prefill_tokens
                .saturating_add(uncached_prefill_tokens);
            self.telemetry.warm_prefill_us_total = self
                .telemetry
                .warm_prefill_us_total
                .saturating_add(prefill_us);
            self.telemetry.warm_ttft_us_total =
                self.telemetry.warm_ttft_us_total.saturating_add(ttft_us);
        } else {
            self.telemetry.cold_requests = self.telemetry.cold_requests.saturating_add(1);
            self.telemetry.cold_prefill_tokens = self
                .telemetry
                .cold_prefill_tokens
                .saturating_add(uncached_prefill_tokens);
            self.telemetry.cold_prefill_us_total = self
                .telemetry
                .cold_prefill_us_total
                .saturating_add(prefill_us);
            self.telemetry.cold_ttft_us_total =
                self.telemetry.cold_ttft_us_total.saturating_add(ttft_us);
        }
    }

    /// Apply live `PressureBand` updates: freeze new retention and proactively evict
    /// unreferenced (`ref_count == 0`) entries on `Elevated` or `Critical`.
    pub fn on_pressure_band(&mut self, band: PressureBand) -> Vec<SeqSlot> {
        self.pressure_band = band;
        match band {
            PressureBand::Normal => {
                self.retention_frozen = false;
                Vec::new()
            }
            PressureBand::Elevated | PressureBand::Critical => {
                self.retention_frozen = true;
                self.evict_all_unreferenced()
            }
        }
    }

    /// Lookup the longest compatible aligned prefix in the radix trie.
    /// Pins the matched entry (`ref_count += 1`) when found; caller must call `release_pin`.
    pub fn lookup_longest_prefix(
        &mut self,
        compat: &PrefixCacheCompatKey,
        tokens: &[i32],
        max_prefix_len: usize,
    ) -> Result<Option<PrefixLookupHit>, PrefixCacheError> {
        compat.validate_domain()?;
        if !self.cfg.enabled {
            return Ok(None);
        }
        if !self.support.is_supported() {
            self.record_unsupported_fallback();
            return Ok(None);
        }
        let t0 = Instant::now();
        // Empty/unspecified domain receives private per-request scope and never matches.
        if compat.isolation_domain.trim().is_empty() {
            self.telemetry.misses = self.telemetry.misses.saturating_add(1);
            self.telemetry.lookup_us_total = self
                .telemetry
                .lookup_us_total
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok(None);
        }
        let limit = align_down(
            max_prefix_len.min(tokens.len()),
            self.cfg.align_to_block_size,
            compat.block_size,
        );
        if limit < self.cfg.min_prefix_tokens || limit == 0 {
            self.telemetry.misses = self.telemetry.misses.saturating_add(1);
            self.telemetry.lookup_us_total = self
                .telemetry
                .lookup_us_total
                .saturating_add(t0.elapsed().as_micros() as u64);
            return Ok(None);
        }

        let req_compat_hash = (self.compat_hash_fn)(compat);
        let mut best: Option<(u64, usize)> = None;
        let mut cur = 0u64;
        let mut pos = 0usize;
        let mut collisions = 0u64;
        let mut rejections = 0u64;

        let mut skip_child: Option<u64> = None;
        loop {
            let cur_depth = self.trie.nodes[&cur].depth_tokens;
            let aligned_here =
                align_down(cur_depth, self.cfg.align_to_block_size, compat.block_size);
            if aligned_here >= self.cfg.min_prefix_tokens && aligned_here <= limit {
                let entry_ids = self.trie.nodes[&cur].entries.clone();
                if let Some(eid) = self.pick_compatible_entry(
                    &entry_ids,
                    compat,
                    req_compat_hash,
                    &mut collisions,
                    &mut rejections,
                ) {
                    best = Some((eid, aligned_here));
                }
            }

            if pos >= limit {
                break;
            }
            let h = (self.trie.token_hash_fn)(tokens[pos]);
            let Some(bucket) = self.trie.nodes[&cur].children.get(&h).cloned() else {
                break;
            };
            let mut matched_child: Option<(u64, usize, usize)> = None;
            for cid in bucket {
                let edge = &self.trie.nodes[&cid].edge_tokens;
                let lcp = common_prefix_len(edge, &tokens[pos..limit]);
                if lcp == 0 {
                    collisions = collisions.saturating_add(1);
                    continue;
                }
                matched_child = Some((cid, lcp, edge.len()));
                break;
            }
            let Some((cid, lcp, edge_len)) = matched_child else {
                break;
            };
            if lcp == edge_len {
                cur = cid;
                pos += lcp;
                continue;
            }
            // Partial edge match: check aligned subtree entries sharing `[0..pos + lcp)`.
            let partial_aligned =
                align_down(pos + lcp, self.cfg.align_to_block_size, compat.block_size);
            if partial_aligned >= self.cfg.min_prefix_tokens
                && partial_aligned > best.map_or(0, |(_, len)| len)
            {
                let mut subtree_entries = Vec::new();
                self.trie.collect_subtree_entries(cid, &mut subtree_entries);
                if let Some(eid) = self.pick_compatible_entry(
                    &subtree_entries,
                    compat,
                    req_compat_hash,
                    &mut collisions,
                    &mut rejections,
                ) {
                    best = Some((eid, partial_aligned));
                }
                skip_child = Some(cid);
            }
            break;
        }

        // Split internal nodes have empty `entries` and deeper compatible entries can shadow
        // an incompatible ancestor; walk back up scanning only unvisited sibling subtrees so
        // `cur.entries` and already-probed subtrees are never double-counted.
        let mut scan_node = cur;
        while scan_node != 0 {
            let depth = self.trie.nodes[&scan_node].depth_tokens;
            let aligned = align_down(depth, self.cfg.align_to_block_size, compat.block_size);
            if aligned < self.cfg.min_prefix_tokens || aligned <= best.map_or(0, |(_, len)| len) {
                break;
            }
            if aligned <= limit {
                let mut sibling_entries = Vec::new();
                if let Some(node) = self.trie.nodes.get(&scan_node) {
                    for bucket in node.children.values() {
                        for &cid in bucket {
                            if Some(cid) != skip_child {
                                self.trie.collect_subtree_entries(cid, &mut sibling_entries);
                            }
                        }
                    }
                }
                if let Some(eid) = self.pick_compatible_entry(
                    &sibling_entries,
                    compat,
                    req_compat_hash,
                    &mut collisions,
                    &mut rejections,
                ) {
                    best = Some((eid, aligned));
                    break;
                }
            }
            skip_child = Some(scan_node);
            scan_node = self.trie.nodes[&scan_node].parent.unwrap_or(0);
        }

        self.telemetry.hash_collisions = self.telemetry.hash_collisions.saturating_add(collisions);
        self.telemetry.incompatible_rejections = self
            .telemetry
            .incompatible_rejections
            .saturating_add(rejections);
        let elapsed_us = t0.elapsed().as_micros() as u64;
        self.telemetry.lookup_us_total = self.telemetry.lookup_us_total.saturating_add(elapsed_us);

        let Some((entry_id, matched_len)) = best else {
            self.telemetry.misses = self.telemetry.misses.saturating_add(1);
            return Ok(None);
        };
        self.access_tick = self.access_tick.saturating_add(1);
        let tick = self.access_tick;
        let entry = self
            .entries
            .get_mut(&entry_id)
            .expect("matched entry exists");
        entry.ref_count = entry.ref_count.saturating_add(1);
        entry.last_access_tick = tick;
        self.telemetry.hits = self.telemetry.hits.saturating_add(1);
        self.telemetry.compatible_hits = self.telemetry.compatible_hits.saturating_add(1);
        self.telemetry.reused_tokens = self
            .telemetry
            .reused_tokens
            .saturating_add(matched_len as u64);
        self.telemetry.saved_prefill_tokens = self
            .telemetry
            .saved_prefill_tokens
            .saturating_add(matched_len as u64);
        Ok(Some(PrefixLookupHit {
            entry_id,
            matched_len,
            source_req_id: entry.source_req_id,
            source_slot: entry.source_slot,
            retained_by_cache: entry.retained_by_cache,
        }))
    }

    /// Index a live sequence's exact aligned prompt prefix in the radix trie with `ref_count = 1`.
    /// Returns `(Some(entry_id), evicted_slots)` on success, or `(None, evicted_slots)` if skipped.
    pub fn insert_active(
        &mut self,
        compat: PrefixCacheCompatKey,
        tokens: &[i32],
        source_req_id: RequestId,
        source_slot: SeqSlot,
    ) -> Result<(Option<u64>, Vec<SeqSlot>), PrefixCacheError> {
        compat.validate_domain()?;
        if !self.cfg.enabled || !self.support.is_supported() || self.retention_frozen {
            return Ok((None, Vec::new()));
        }
        if compat.isolation_domain.trim().is_empty() {
            return Ok((None, Vec::new()));
        }
        let aligned = align_down(
            tokens.len(),
            self.cfg.align_to_block_size,
            compat.block_size,
        );
        if aligned < self.cfg.min_prefix_tokens || aligned == 0 {
            return Ok((None, Vec::new()));
        }
        let needed_blocks = blocks_for(aligned, compat.block_size);
        if self.cfg.max_retained_entries == 0
            || (self.cfg.max_cached_blocks > 0 && needed_blocks > self.cfg.max_cached_blocks)
        {
            return Ok((None, Vec::new()));
        }
        let evicted = self.ensure_capacity(1, aligned, compat.block_size);
        if self.entries.len() >= self.cfg.max_retained_entries
            || (self.cfg.max_cached_blocks > 0
                && self
                    .current_blocks(compat.block_size)
                    .saturating_add(needed_blocks)
                    > self.cfg.max_cached_blocks)
        {
            return Ok((None, evicted));
        }

        let node_id = self.trie.insert_path(&tokens[..aligned]);
        let entry_id = self.next_entry_id;
        self.next_entry_id = self.next_entry_id.saturating_add(1);
        self.access_tick = self.access_tick.saturating_add(1);
        let compat_hash = (self.compat_hash_fn)(&compat);
        self.entries.insert(
            entry_id,
            CacheEntry {
                id: entry_id,
                node_id,
                compat,
                compat_hash,
                depth_tokens: aligned,
                source_req_id: Some(source_req_id),
                source_slot,
                source_alive: true,
                retained_by_cache: false,
                ref_count: 1,
                last_access_tick: self.access_tick,
            },
        );
        self.trie
            .nodes
            .get_mut(&node_id)
            .expect("inserted node exists")
            .entries
            .push(entry_id);
        self.recompute_retained_metrics();
        Ok((Some(entry_id), evicted))
    }

    /// Decrement an active reader's pin on `entry_id`, removing dead entries immediately and
    /// draining unreferenced entries when retention is frozen under pressure.
    pub fn release_pin(&mut self, entry_id: u64) -> Vec<SeqSlot> {
        let mut evicted = Vec::new();
        let should_remove = if let Some(entry) = self.entries.get_mut(&entry_id) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
            entry.ref_count == 0 && !entry.source_alive
        } else {
            return evicted;
        };
        if should_remove {
            self.remove_entry_internal(entry_id, false);
        }
        if self.retention_frozen {
            evicted.extend(self.evict_all_unreferenced());
        }
        evicted
    }

    /// Called when the entry's owning active request finishes or tears down.
    /// When `retain == true` and capacity + pressure allow, ownership of `source_slot` transfers
    /// to the cache (`ref_count` drops by 1 and becomes evictable at `0`). Otherwise the entry is
    /// marked dead and removed as soon as `ref_count == 0`, returning `false` so caller destroys `source_slot`.
    pub fn finish_owner(&mut self, entry_id: u64, retain: bool) -> (bool, Vec<SeqSlot>) {
        let mut evicted = Vec::new();
        let can_retain = retain
            && self.cfg.enabled
            && self.cfg.retain_completed_seqs
            && self.support.is_supported()
            && !self.retention_frozen
            && self.cfg.max_retained_entries > 0;
        if let Some(entry) = self.entries.get_mut(&entry_id) {
            entry.ref_count = entry.ref_count.saturating_sub(1);
            entry.source_req_id = None;
            if can_retain && entry.source_alive {
                entry.retained_by_cache = true;
                self.access_tick = self.access_tick.saturating_add(1);
                entry.last_access_tick = self.access_tick;
                let bs = entry.compat.block_size;
                if self.cfg.max_cached_blocks > 0 {
                    evicted.extend(self.ensure_capacity(0, 0, bs));
                }
                return (true, evicted);
            }
            entry.source_alive = false;
            entry.retained_by_cache = false;
            if entry.ref_count == 0 {
                self.remove_entry_internal(entry_id, false);
            }
        }
        if self.retention_frozen {
            evicted.extend(self.evict_all_unreferenced());
        }
        (false, evicted)
    }

    /// Evict the single least-recently-used entry with `ref_count == 0`.
    pub fn evict_one_lru(&mut self) -> Option<SeqSlot> {
        let victim = self
            .entries
            .values()
            .filter(|e| e.ref_count == 0)
            .min_by_key(|e| (e.last_access_tick, e.id))
            .map(|e| e.id)?;
        let slot = self.remove_entry_internal(victim, true);
        self.telemetry.evictions = self.telemetry.evictions.saturating_add(1);
        slot
    }

    /// Evict all unreferenced (`ref_count == 0`) entries in exact LRU order.
    pub fn evict_all_unreferenced(&mut self) -> Vec<SeqSlot> {
        let mut victims: Vec<(u64, u64)> = self
            .entries
            .values()
            .filter(|e| e.ref_count == 0)
            .map(|e| (e.last_access_tick, e.id))
            .collect();
        victims.sort_unstable();
        let mut slots = Vec::new();
        for (_, eid) in victims {
            if let Some(slot) = self.remove_entry_internal(eid, true) {
                slots.push(slot);
            }
            self.telemetry.evictions = self.telemetry.evictions.saturating_add(1);
        }
        slots
    }

    /// Shrink retained unreferenced cache so total retained tokens stay within `max_tokens`.
    /// Sorts eligible victims once (`O(E log E)` instead of repeated `O(E)` scans per eviction).
    pub fn evict_to_token_budget(&mut self, max_tokens: usize) -> Vec<SeqSlot> {
        let mut evicted = Vec::new();
        if (self.telemetry.retained_tokens as usize) <= max_tokens {
            return evicted;
        }
        let mut victims: Vec<(u64, u64)> = self
            .entries
            .values()
            .filter(|e| e.ref_count == 0 && e.retained_by_cache)
            .map(|e| (e.last_access_tick, e.id))
            .collect();
        victims.sort_unstable();
        for (_, victim) in victims {
            if (self.telemetry.retained_tokens as usize) <= max_tokens {
                break;
            }
            if let Some(slot) = self.remove_entry_internal(victim, true) {
                evicted.push(slot);
            }
            self.telemetry.evictions = self.telemetry.evictions.saturating_add(1);
        }
        evicted
    }

    /// Clear all cached entries and return every cache-owned `SeqSlot` for caller reclamation.
    pub fn clear(&mut self) -> Vec<SeqSlot> {
        let slots: Vec<SeqSlot> = self
            .entries
            .values()
            .filter(|e| e.retained_by_cache && e.source_alive)
            .map(|e| e.source_slot)
            .collect();
        self.entries.clear();
        self.trie.clear();
        self.recompute_retained_metrics();
        slots
    }

    /// Rebuild exact token sequence for an entry by walking trie edges (used for debugging/tests).
    pub fn reconstruct_tokens(&self, entry_id: u64) -> Option<Vec<i32>> {
        let node_id = self.entries.get(&entry_id)?.node_id;
        self.trie.reconstruct_from_node(node_id)
    }

    fn current_blocks(&self, block_size: u32) -> usize {
        self.entries
            .values()
            .map(|e| blocks_for(e.depth_tokens, block_size))
            .sum()
    }

    fn ensure_capacity(
        &mut self,
        add_entries: usize,
        add_tokens: usize,
        block_size: u32,
    ) -> Vec<SeqSlot> {
        let add_blocks = blocks_for(add_tokens, block_size);
        let mut cur_blocks = if self.cfg.max_cached_blocks > 0 {
            self.current_blocks(block_size)
        } else {
            0
        };
        let mut evicted = Vec::new();
        let over_entries =
            self.entries.len().saturating_add(add_entries) > self.cfg.max_retained_entries;
        let over_blocks = self.cfg.max_cached_blocks > 0
            && cur_blocks.saturating_add(add_blocks) > self.cfg.max_cached_blocks;
        if !over_entries && !over_blocks {
            return evicted;
        }
        let mut victims: Vec<(u64, u64, usize)> = self
            .entries
            .values()
            .filter(|e| e.ref_count == 0)
            .map(|e| {
                (
                    e.last_access_tick,
                    e.id,
                    blocks_for(e.depth_tokens, block_size),
                )
            })
            .collect();
        victims.sort_unstable_by_key(|v| (v.0, v.1));
        for (_, victim, v_blocks) in victims {
            let still_over_entries =
                self.entries.len().saturating_add(add_entries) > self.cfg.max_retained_entries;
            let still_over_blocks = self.cfg.max_cached_blocks > 0
                && cur_blocks.saturating_add(add_blocks) > self.cfg.max_cached_blocks;
            if !still_over_entries && !still_over_blocks {
                break;
            }
            cur_blocks = cur_blocks.saturating_sub(v_blocks);
            if let Some(slot) = self.remove_entry_internal(victim, true) {
                evicted.push(slot);
            }
            self.telemetry.evictions = self.telemetry.evictions.saturating_add(1);
        }
        evicted
    }

    fn pick_compatible_entry(
        &self,
        entry_ids: &[u64],
        compat: &PrefixCacheCompatKey,
        req_compat_hash: u64,
        collisions: &mut u64,
        rejections: &mut u64,
    ) -> Option<u64> {
        let mut best: Option<(u64, u64)> = None;
        for &eid in entry_ids {
            let Some(entry) = self.entries.get(&eid) else {
                continue;
            };
            if !entry.source_alive {
                continue;
            }
            if let Some(_field) = compat.first_mismatch(&entry.compat) {
                if entry.compat_hash == req_compat_hash {
                    *collisions = collisions.saturating_add(1);
                }
                *rejections = rejections.saturating_add(1);
                continue;
            }
            if best.is_none_or(|(tick, _)| entry.last_access_tick >= tick) {
                best = Some((entry.last_access_tick, eid));
            }
        }
        best.map(|(_, eid)| eid)
    }

    fn remove_entry_internal(&mut self, entry_id: u64, _is_eviction: bool) -> Option<SeqSlot> {
        let entry = self.entries.remove(&entry_id)?;
        if let Some(node) = self.trie.nodes.get_mut(&entry.node_id) {
            node.entries.retain(|&id| id != entry_id);
        }
        self.trie.prune_and_compress(entry.node_id);
        self.recompute_retained_metrics();
        if entry.retained_by_cache && entry.source_alive {
            Some(entry.source_slot)
        } else {
            None
        }
    }

    fn recompute_retained_metrics(&mut self) {
        self.telemetry.retained_entries = self.entries.len() as u64;
        self.telemetry.retained_tokens = self.entries.values().map(|e| e.depth_tokens as u64).sum();
    }
}
