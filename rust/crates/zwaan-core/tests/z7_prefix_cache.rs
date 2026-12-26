//! Z7.4a RadixAttention-style in-memory prefix cache tests (zero C ABI additions).

#[path = "common/z7_prefix_mock.rs"]
mod mock;

use std::sync::atomic::Ordering;
use std::sync::Arc;

use mock::{
    base_compat, collide_compat, collide_tok, drain_completed, make_sched, make_spec, run_to_idle,
    seq_tokens, test_cfg, PrefixMockEngine,
};
use zwaan_core::scheduler::{
    evaluate_prefix_cache_support, AdmissionError, PrefixCacheCompatKey, PrefixCacheConfig,
    PrefixCacheError, PrefixCacheSupport, PrefixRadixCache, PressureBand, RequestId,
    SafetyFloorHeadroom, SafetyFloorHeadroomSnapshot, Scheduler, SchedulerConfig,
    SchedulerFaultConfig, SchedulerSnapshot, SeqSlot, SyncChannelSink,
};

#[test]
fn exact_longest_prefix_and_hash_collision_disambiguation() {
    let cfg = test_cfg(16, 0, false);
    let mut cache =
        PrefixRadixCache::new(cfg, base_compat("t1", 16), PrefixCacheSupport::Supported)
            .expect("cache");
    cache.set_hash_fns_for_test(collide_tok, collide_compat);

    let key = base_compat("t1", 16);
    let slot1 = SeqSlot {
        seq_id: 1,
        generation: 1,
    };
    let slot2 = SeqSlot {
        seq_id: 2,
        generation: 2,
    };
    let slot3 = SeqSlot {
        seq_id: 3,
        generation: 3,
    };
    let p1 = vec![10, 20, 30, 40];
    let p2 = vec![10, 20, 30, 40, 50, 60];
    let p3 = vec![99, 88, 77, 66];

    let (e1, _) = cache
        .insert_active(key.clone(), &p1, RequestId(1), slot1)
        .expect("insert p1");
    let (e2, _) = cache
        .insert_active(key.clone(), &p2, RequestId(2), slot2)
        .expect("insert p2");
    let (e3, _) = cache
        .insert_active(key.clone(), &p3, RequestId(3), slot3)
        .expect("insert p3");
    let (e1, e2, e3) = (e1.unwrap(), e2.unwrap(), e3.unwrap());

    // Exact longest match picks p2 (len 6) even when bucket hashes collide with p3.
    let q_long = vec![10, 20, 30, 40, 50, 60, 70];
    let hit = cache
        .lookup_longest_prefix(&key, &q_long, q_long.len() - 1)
        .expect("lookup")
        .expect("hit");
    assert_eq!(hit.entry_id, e2);
    assert_eq!(hit.matched_len, 6);
    assert_eq!(hit.source_slot, slot2);
    cache.release_pin(hit.entry_id);

    // Partial-edge divergence returns exact shared prefix (len 5 inside edge [50, 60]).
    let q_div = vec![10, 20, 30, 40, 50, 999];
    let hit = cache
        .lookup_longest_prefix(&key, &q_div, q_div.len() - 1)
        .expect("lookup")
        .expect("hit");
    assert_eq!(hit.matched_len, 5);
    assert_eq!(hit.entry_id, e2);
    cache.release_pin(hit.entry_id);

    // Query with same colliding hash (42) but completely disjoint tokens MUST miss.
    let q_disjoint = vec![777, 888, 999];
    assert!(cache
        .lookup_longest_prefix(&key, &q_disjoint, 2)
        .expect("lookup")
        .is_none());
    assert!(
        cache.telemetry().hash_collisions >= 1,
        "expected hash collision counter to record colliding bucket probe"
    );

    // Removing e1 prunes/compresses internal nodes while preserving exact sibling tokens.
    cache.finish_owner(e1, false);
    assert_eq!(cache.reconstruct_tokens(e2), Some(p2));
    assert_eq!(cache.reconstruct_tokens(e3), Some(p3));
}

#[test]
fn single_token_divergence_cow_fork_exact_isolation() {
    // Sub-test 1: exact token boundary (`align_to_block_size = false`), 1-token divergence at idx 17.
    let mut sched = make_sched(128, 4, true, 16, 128);
    let cfg = test_cfg(8, 32, false);
    sched
        .enable_prefix_cache(cfg, base_compat("", 16), false)
        .expect("enable");

    let mut p_parent = seq_tokens(1, 17);
    p_parent.push(111); // idx 17
    let mut p_child = seq_tokens(1, 17);
    p_child.push(222); // single-token divergence at idx 17

    let (sink1, rx1) = SyncChannelSink::channel(32);
    let (sink2, rx2) = SyncChannelSink::channel(32);
    sched
        .submit(
            make_spec(p_parent.clone(), 1, Some("tenant-cow")),
            Box::new(sink1),
        )
        .expect("submit parent");
    run_to_idle(&mut sched);
    let st1 = drain_completed(&rx1).expect("parent done");
    assert!(!st1.prefix_cache_hit);
    assert_eq!(st1.prefix_reused_tokens, 0);

    // Inspect retained parent KV sequence before child runs.
    let (parent_sid, parent_kv_before) = {
        let (&sid, toks) = sched.engine().seqs.iter().next().expect("retained parent");
        (sid, toks.clone())
    };
    assert_eq!(&parent_kv_before[..p_parent.len()], p_parent.as_slice());

    let eval_tokens_before = sched.engine().total_eval_tokens;
    sched
        .submit(
            make_spec(p_child.clone(), 1, Some("tenant-cow")),
            Box::new(sink2),
        )
        .expect("submit child");
    // Step once to admit + fork + eval child's single uncached token.
    assert!(sched.step());
    let st2 = drain_completed(&rx2).expect("child done");
    assert!(st2.prefix_cache_hit);
    assert_eq!(st2.prefix_reused_tokens, 17);
    assert_eq!(sched.engine().total_eval_tokens - eval_tokens_before, 1);
    assert_eq!(sched.engine().fork_calls.len(), 1);
    assert_eq!(sched.engine().fork_calls[0].0, parent_sid);
    assert_eq!(sched.engine().fork_calls[0].2, 17);

    // Both sequences retain exact isolated tokens after divergence.
    assert_eq!(sched.engine().seqs[&parent_sid], parent_kv_before);
    let child_sid = sched.engine().fork_calls[0].1;
    assert_eq!(
        &sched.engine().seqs[&child_sid][..p_child.len()],
        p_child.as_slice()
    );

    // Sub-test 2: block-aligned mode (`block_size = 16`), divergence at token 16 reuses 1 full block.
    let mut sched_aligned = make_sched(128, 4, true, 16, 128);
    let cfg_aligned = test_cfg(8, 32, true);
    sched_aligned
        .enable_prefix_cache(cfg_aligned, base_compat("", 16), false)
        .expect("enable");
    let mut a_parent = seq_tokens(10, 16);
    a_parent.extend_from_slice(&[500, 501, 502]);
    let mut a_child = seq_tokens(10, 16);
    a_child.extend_from_slice(&[600, 601, 602]);
    let (s1, _r1) = SyncChannelSink::channel(32);
    let (s2, r2) = SyncChannelSink::channel(32);
    sched_aligned
        .submit(make_spec(a_parent, 1, Some("tenant-cow")), Box::new(s1))
        .expect("submit");
    run_to_idle(&mut sched_aligned);
    let toks_before = sched_aligned.engine().total_eval_tokens;
    sched_aligned
        .submit(make_spec(a_child, 1, Some("tenant-cow")), Box::new(s2))
        .expect("submit");
    run_to_idle(&mut sched_aligned);
    let st_child = drain_completed(&r2).expect("child");
    assert_eq!(st_child.prefix_reused_tokens, 16);
    assert_eq!(sched_aligned.engine().total_eval_tokens - toks_before, 3);
}

#[test]
fn every_compat_key_field_mismatch_rejected() {
    let cfg = test_cfg(8, 32, false);
    let base = base_compat("tenant-a", 16);
    let mut cache =
        PrefixRadixCache::new(cfg, base.clone(), PrefixCacheSupport::Supported).expect("cache");
    let prompt = seq_tokens(1, 32);
    cache
        .insert_active(
            base.clone(),
            &prompt,
            RequestId(1),
            SeqSlot {
                seq_id: 0,
                generation: 1,
            },
        )
        .expect("insert");

    let mut variants: Vec<(&'static str, PrefixCacheCompatKey)> = Vec::new();
    let mut push = |field: &'static str, mutate: fn(&mut PrefixCacheCompatKey)| {
        let mut k = base.clone();
        mutate(&mut k);
        variants.push((field, k));
    };
    push("isolation_domain", |k| {
        k.isolation_domain = "tenant-b".into()
    });
    push("model_sha256", |k| k.model_sha256 = "bbb222".into());
    push("model_revision", |k| k.model_revision = "rev2".into());
    push("tokenizer_sha256", |k| k.tokenizer_sha256 = "tok222".into());
    push("arch_kind", |k| k.arch_kind = "llama".into());
    push("adapter_id", |k| k.adapter_id = "lora_v1".into());
    push("rope_config_digest", |k| {
        k.rope_config_digest = "rope_yarn".into()
    });
    push("kv_dtype_k", |k| k.kv_dtype_k = "q8_0".into());
    push("kv_dtype_v", |k| k.kv_dtype_v = "q8_0".into());
    push("exec_config_digest", |k| {
        k.exec_config_digest = "exec_fa_off".into()
    });
    push("block_size", |k| k.block_size = 32);
    push("position_semantics", |k| {
        k.position_semantics = "mrope".into()
    });
    assert_eq!(variants.len(), 12);

    for (expected_field, mutated) in variants {
        assert_eq!(base.first_mismatch(&mutated), Some(expected_field));
        let before_rej = cache.telemetry().incompatible_rejections;
        let hit = cache
            .lookup_longest_prefix(&mutated, &prompt, prompt.len() - 1)
            .expect("lookup");
        assert!(hit.is_none(), "mismatch on {expected_field} must not hit");
        assert_eq!(
            cache.telemetry().incompatible_rejections,
            before_rej + 1,
            "mismatch on {expected_field} must increment incompatible_rejections"
        );
    }
    assert_eq!(cache.telemetry().hits, 0);
    assert_eq!(cache.telemetry().incompatible_rejections, 12);

    // Also verify end-to-end through `Scheduler` via `RequestSpec::prefix_compat_key`.
    let mut sched = make_sched(128, 4, true, 16, 128);
    let scfg = test_cfg(8, 32, true);
    sched
        .enable_prefix_cache(scfg, base_compat("", 16), false)
        .expect("enable");
    let (s1, _r1) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(5, 32), 1, Some("tenant-x")),
            Box::new(s1),
        )
        .expect("s1");
    run_to_idle(&mut sched);

    let mut bad_adapter = base_compat("tenant-x", 16);
    bad_adapter.adapter_id = "lora_other".into();
    let mut spec2 = make_spec(seq_tokens(5, 33), 1, Some("tenant-x"));
    spec2.prefix_compat_key = Some(bad_adapter);
    let (s2, r2) = SyncChannelSink::channel(16);
    sched.submit(spec2, Box::new(s2)).expect("s2");
    run_to_idle(&mut sched);
    let st2 = drain_completed(&r2).expect("st2");
    assert!(!st2.prefix_cache_hit);
    assert_eq!(sched.snapshot().prefix_cache.hits, 0);
    assert_eq!(sched.snapshot().prefix_cache.incompatible_rejections, 1);
}

#[test]
fn strict_tenant_isolation_empty_private_and_reserved_prefix() {
    let mut sched = make_sched(128, 4, true, 16, 128);
    let cfg = test_cfg(8, 32, true);
    let mut cache = PrefixRadixCache::new(cfg, base_compat("", 16), PrefixCacheSupport::Supported)
        .expect("cache");
    cache.set_hash_fns_for_test(collide_tok, collide_compat);
    sched.set_prefix_cache(cache);

    let prompt = seq_tokens(1, 32);

    // Reserved `"__private_seq_"` prefix rejected fail-closed (including leading whitespace).
    for bad in [
        "__private_seq_0",
        "__private_seq_tenant",
        "  __private_seq_x",
    ] {
        let (sink, _rx) = SyncChannelSink::channel(8);
        let err = sched
            .submit(make_spec(prompt.clone(), 1, Some(bad)), Box::new(sink))
            .expect_err("reserved prefix must fail closed");
        assert!(matches!(err, AdmissionError::InvalidRequest(_)));
    }
    let mut bad_key = base_compat("__private_seq_smuggled", 16);
    assert!(matches!(
        bad_key.validate_domain(),
        Err(PrefixCacheError::ReservedIsolationDomain(_))
    ));
    bad_key.isolation_domain = "tenant-b".into();
    let mut conflict = make_spec(prompt.clone(), 1, Some("tenant-a"));
    conflict.prefix_compat_key = Some(bad_key);
    let (sc, _rc) = SyncChannelSink::channel(8);
    assert!(matches!(
        sched.submit(conflict, Box::new(sc)),
        Err(AdmissionError::InvalidRequest(_))
    ));

    // Tenant A caches prompt; Tenant B with identical tokens AND colliding hashes MUST NOT hit.
    let (sa, _ra) = SyncChannelSink::channel(16);
    sched
        .submit(make_spec(prompt.clone(), 1, Some("tenant-a")), Box::new(sa))
        .expect("tenant-a");
    run_to_idle(&mut sched);

    let (sb, rb) = SyncChannelSink::channel(16);
    let mut p_ext = prompt.clone();
    p_ext.push(999);
    sched
        .submit(make_spec(p_ext.clone(), 1, Some("tenant-b")), Box::new(sb))
        .expect("tenant-b");
    run_to_idle(&mut sched);
    let stb = drain_completed(&rb).expect("tenant-b done");
    assert!(!stb.prefix_cache_hit);
    assert_eq!(sched.engine().fork_calls.len(), 0);
    let tel = sched.snapshot().prefix_cache;
    assert_eq!(tel.hits, 0);
    assert!(tel.hash_collisions >= 1);
    assert!(tel.incompatible_rejections >= 1);

    // Empty/None/whitespace isolation_domain never matches another request or retains shared entries.
    let retained_before = sched.snapshot().prefix_cache.retained_entries;
    for dom in [None, Some(""), Some("   ")] {
        let (sp, rp) = SyncChannelSink::channel(16);
        sched
            .submit(make_spec(p_ext.clone(), 1, dom), Box::new(sp))
            .expect("private");
        run_to_idle(&mut sched);
        let stp = drain_completed(&rp).expect("private done");
        assert!(!stp.prefix_cache_hit);
    }
    assert_eq!(sched.snapshot().prefix_cache.hits, 0);
    assert_eq!(
        sched.snapshot().prefix_cache.retained_entries,
        retained_before
    );
}

#[test]
fn refcount_lru_and_pressure_band_eviction_and_freeze() {
    let cfg = PrefixCacheConfig {
        enabled: true,
        max_retained_entries: 2,
        max_cached_blocks: 4, // 4 * 16 = 64 tokens
        align_to_block_size: true,
        retain_completed_seqs: true,
        min_prefix_tokens: 1,
    };
    let mut cache = PrefixRadixCache::new(cfg, base_compat("t", 16), PrefixCacheSupport::Supported)
        .expect("cache");
    let key = base_compat("t", 16);

    let (a, _) = cache
        .insert_active(
            key.clone(),
            &seq_tokens(1, 32),
            RequestId(1),
            SeqSlot {
                seq_id: 0,
                generation: 1,
            },
        )
        .expect("a");
    let (b, _) = cache
        .insert_active(
            key.clone(),
            &seq_tokens(100, 32),
            RequestId(2),
            SeqSlot {
                seq_id: 1,
                generation: 2,
            },
        )
        .expect("b");
    let (a, b) = (a.unwrap(), b.unwrap());
    assert!(cache.finish_owner(a, true).0);
    assert!(cache.finish_owner(b, true).0);
    assert_eq!(cache.entry_ref_count(a), Some(0));
    assert_eq!(cache.entry_ref_count(b), Some(0));

    // Touch A so B becomes LRU; inserting C must evict B and keep A.
    let hit_a = cache
        .lookup_longest_prefix(&key, &seq_tokens(1, 33), 32)
        .expect("lookup a")
        .expect("hit a");
    assert_eq!(hit_a.entry_id, a);
    assert_eq!(cache.entry_ref_count(a), Some(1));
    cache.release_pin(a);

    let (c, evicted) = cache
        .insert_active(
            key.clone(),
            &seq_tokens(200, 32),
            RequestId(3),
            SeqSlot {
                seq_id: 2,
                generation: 3,
            },
        )
        .expect("c");
    let c = c.unwrap();
    assert_eq!(
        evicted,
        vec![SeqSlot {
            seq_id: 1,
            generation: 2
        }]
    );
    assert!(cache.entry_ref_count(a).is_some());
    assert!(cache.entry_ref_count(b).is_none());
    assert!(cache.finish_owner(c, true).0);

    // Pin A and enter Elevated pressure: C (ref_count==0) evicted, A (ref_count==1) protected!
    let _ = cache
        .lookup_longest_prefix(&key, &seq_tokens(1, 33), 32)
        .expect("pin a");
    let ev_elev = cache.on_pressure_band(PressureBand::Elevated);
    assert!(cache.is_retention_frozen());
    assert_eq!(
        ev_elev,
        vec![SeqSlot {
            seq_id: 2,
            generation: 3
        }]
    );
    assert_eq!(cache.entry_ref_count(a), Some(1));

    // New retention is frozen during Elevated.
    let (d, _) = cache
        .insert_active(
            key.clone(),
            &seq_tokens(300, 32),
            RequestId(4),
            SeqSlot {
                seq_id: 3,
                generation: 4,
            },
        )
        .expect("d");
    assert!(d.is_none());

    // Dropping the last pin on A while still Elevated immediately evicts A!
    let ev_after = cache.release_pin(a);
    assert_eq!(
        ev_after,
        vec![SeqSlot {
            seq_id: 0,
            generation: 1
        }]
    );
    assert_eq!(cache.telemetry().retained_entries, 0);
    assert_eq!(cache.telemetry().retained_tokens, 0);

    // Scheduler integration with SafetyFloorHeadroom Elevated & Critical bands.
    let mut sched = make_sched(128, 4, true, 16, 128);
    let headroom = Arc::new(SafetyFloorHeadroom::new());
    sched.set_safety_floor_headroom(Arc::clone(&headroom));
    sched
        .enable_prefix_cache(test_cfg(4, 32, true), base_compat("", 16), false)
        .expect("enable");
    let (s1, _r1) = SyncChannelSink::channel(16);
    sched
        .submit(make_spec(seq_tokens(1, 32), 1, Some("t-p")), Box::new(s1))
        .expect("s1");
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 1);

    headroom.update(SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Elevated,
        ..Default::default()
    });
    sched.step();
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 0);
    assert!(sched.snapshot().prefix_cache.evictions >= 1);
    assert_eq!(
        sched.snapshot().seq_alloc_count,
        sched.snapshot().seq_reclaim_count
    );
    // New request during Elevated completes without retaining.
    let (s2, _r2) = SyncChannelSink::channel(16);
    sched
        .submit(make_spec(seq_tokens(50, 32), 1, Some("t-p")), Box::new(s2))
        .expect("s2");
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 0);

    // Recovery to Normal unfreezes retention.
    headroom.update(SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Normal,
        ..Default::default()
    });
    let (s3, _r3) = SyncChannelSink::channel(16);
    sched
        .submit(make_spec(seq_tokens(90, 32), 1, Some("t-p")), Box::new(s3))
        .expect("s3");
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 1);

    // Critical pressure immediately reclaims unreferenced entries too.
    headroom.update(SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Critical,
        ..Default::default()
    });
    sched.step();
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 0);
    assert_eq!(
        sched.snapshot().seq_alloc_count,
        sched.snapshot().seq_reclaim_count
    );
}

#[test]
fn cancellation_step_failure_preemption_and_slot_exhaustion_cleanup() {
    // 1. Cancel warm child + parent, then fork failure rollback, then step failure.
    let mut sched = make_sched(128, 3, true, 16, 128);
    sched
        .enable_prefix_cache(test_cfg(4, 32, true), base_compat("", 16), false)
        .expect("enable");

    let parent_spec = make_spec(seq_tokens(1, 32), 5, Some("t-clean"));
    let parent_cancel = Arc::clone(&parent_spec.cancel_flag);
    let (sp, _rp) = SyncChannelSink::channel(16);
    let pid = sched.submit(parent_spec, Box::new(sp)).expect("parent");
    assert!(sched.step()); // parent prefilled & indexed, decoding
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 1);

    let mut child_spec = make_spec(seq_tokens(1, 33), 5, Some("t-clean"));
    let child_cancel = Arc::clone(&child_spec.cancel_flag);
    child_spec.max_tokens = 5;
    let (sc, _rc) = SyncChannelSink::channel(16);
    sched.submit(child_spec, Box::new(sc)).expect("child");
    assert!(sched.step()); // child hits live parent and forks
    assert_eq!(sched.snapshot().prefix_cache.hits, 1);
    assert_eq!(sched.snapshot().prefix_cache.cow_forks, 1);

    // Cancel child mid-decode, then cancel parent -> zero retained leaks, all seqs reclaimed.
    child_cancel.store(true, Ordering::Release);
    assert!(sched.step());
    parent_cancel.store(true, Ordering::Release);
    let _ = pid;
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 0);
    assert_eq!(sched.snapshot().prefix_cache.retained_tokens, 0);
    assert_eq!(
        sched.snapshot().seq_alloc_count,
        sched.snapshot().seq_reclaim_count
    );

    // Populate one retained entry, then inject `seq_fork_prefix` failure -> clean rollback.
    let (sr, _rr) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(1, 32), 1, Some("t-clean")),
            Box::new(sr),
        )
        .expect("retain");
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 1);
    sched.engine_mut().fail_next_fork = true;
    let (sf, rf) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(1, 33), 1, Some("t-clean")),
            Box::new(sf),
        )
        .expect("fork fail");
    run_to_idle(&mut sched);
    let stf = drain_completed(&rf).expect("completed cold");
    assert!(!stf.prefix_cache_hit);
    assert_eq!(sched.snapshot().prefix_cache.hits, 1); // unchanged from earlier
    assert_eq!(sched.snapshot().prefix_cache.misses, 3); // parent + retain + aborted fork

    // Inject eval_batch failure on a warm request -> pin dropped cleanly.
    sched.set_fault_config(SchedulerFaultConfig {
        fail_eval_on_step: Some(sched.snapshot().steps_executed),
        ..Default::default()
    });
    let (se, _re) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(1, 33), 1, Some("t-clean")),
            Box::new(se),
        )
        .expect("eval fail");
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().failed_total, 1);
    // All unreferenced entries clear cleanly via `clear_prefix_cache`.
    sched.clear_prefix_cache();
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 0);
    assert_eq!(
        sched.snapshot().seq_alloc_count,
        sched.snapshot().seq_reclaim_count
    );

    // 2. Context invalidation clears cache immediately.
    let (si, _ri) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(10, 32), 1, Some("t-clean")),
            Box::new(si),
        )
        .expect("si");
    run_to_idle(&mut sched);
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 1);
    sched.engine_mut().invalid = true;
    let (si2, _ri2) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(10, 33), 1, Some("t-clean")),
            Box::new(si2),
        )
        .expect("trigger recreate");
    assert_eq!(sched.snapshot().prefix_cache.retained_entries, 0);
    assert_eq!(sched.snapshot().context_recreations, 1);
    run_to_idle(&mut sched);

    // 3. Slot exhaustion (`n_seq_max = 2`): 2 retained entries; 3rd hits #1 (pinned) and evicts #2!
    let mut small = make_sched(128, 2, true, 16, 128);
    small
        .enable_prefix_cache(test_cfg(4, 32, true), base_compat("", 16), false)
        .expect("enable");
    let (a, _ra) = SyncChannelSink::channel(16);
    let (b, _rb) = SyncChannelSink::channel(16);
    let (c, rc) = SyncChannelSink::channel(16);
    small
        .submit(make_spec(seq_tokens(1, 32), 1, Some("t-s")), Box::new(a))
        .expect("a");
    run_to_idle(&mut small);
    small
        .submit(make_spec(seq_tokens(100, 32), 1, Some("t-s")), Box::new(b))
        .expect("b");
    run_to_idle(&mut small);
    assert_eq!(small.snapshot().prefix_cache.retained_entries, 2);

    small
        .submit(make_spec(seq_tokens(1, 33), 1, Some("t-s")), Box::new(c))
        .expect("c");
    run_to_idle(&mut small);
    let stc = drain_completed(&rc).expect("c done");
    assert!(stc.prefix_cache_hit);
    assert_eq!(stc.prefix_reused_tokens, 32);
    assert!(small.snapshot().prefix_cache.evictions >= 1);
    small.clear_prefix_cache();
    assert_eq!(
        small.snapshot().seq_alloc_count,
        small.snapshot().seq_reclaim_count
    );

    // 4. Preemption releases pin and detaches indexed entry cleanly.
    let eng_p = PrefixMockEngine::new(128, 3, true, 16);
    let cfg_p = SchedulerConfig {
        max_active_seqs: 3,
        max_batch_tokens: 128,
        prefill_chunk_size: 128,
        paged_kv: true,
        paged_block_size: 16,
        preemption_enabled: true,
        ..Default::default()
    };
    let mut sp_sched = Scheduler::new(eng_p, cfg_p).expect("sched");
    let headroom = Arc::new(SafetyFloorHeadroom::new());
    sp_sched.set_safety_floor_headroom(Arc::clone(&headroom));
    sp_sched
        .enable_prefix_cache(test_cfg(4, 32, true), base_compat("", 16), false)
        .expect("enable");
    let (p1, _rp1) = SyncChannelSink::channel(16);
    sp_sched
        .submit(make_spec(seq_tokens(1, 32), 4, Some("t-pre")), Box::new(p1))
        .expect("p1");
    assert!(sp_sched.step());
    assert_eq!(sp_sched.snapshot().prefix_cache.retained_entries, 1);
    headroom.update(SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Critical,
        ..Default::default()
    });
    assert!(sp_sched.step()); // triggers preemption + cleanup
    assert_eq!(sp_sched.snapshot().preemptions_total, 1);
    assert_eq!(sp_sched.snapshot().prefix_cache.retained_entries, 0);
    headroom.update(SafetyFloorHeadroomSnapshot {
        pressure_band: PressureBand::Normal,
        ..Default::default()
    });
    run_to_idle(&mut sp_sched);
    sp_sched.clear_prefix_cache();
    assert_eq!(
        sp_sched.snapshot().seq_alloc_count,
        sp_sched.snapshot().seq_reclaim_count
    );
}

#[test]
fn unsupported_arch_safe_fallback_to_uncached_prefill() {
    assert!(!evaluate_prefix_cache_support(false, false, false, false).is_supported());
    assert!(!evaluate_prefix_cache_support(true, true, false, false).is_supported());
    assert!(!evaluate_prefix_cache_support(true, false, false, true).is_supported());
    assert!(evaluate_prefix_cache_support(true, true, true, false).is_supported());
    assert!(evaluate_prefix_cache_support(true, false, false, false).is_supported());

    // Non-paged engine falls back cleanly to cold prefill with zero forks.
    let mut non_paged = make_sched(128, 2, false, 16, 128);
    non_paged
        .enable_prefix_cache(
            PrefixCacheConfig {
                enabled: true,
                ..Default::default()
            },
            base_compat("", 16),
            false,
        )
        .expect("enable");
    assert!(non_paged
        .prefix_cache()
        .unwrap()
        .support()
        .unsupported_reason()
        .is_some());

    let (s1, _r1) = SyncChannelSink::channel(16);
    let (s2, r2) = SyncChannelSink::channel(16);
    non_paged
        .submit(make_spec(seq_tokens(1, 32), 1, Some("t-fb")), Box::new(s1))
        .expect("s1");
    run_to_idle(&mut non_paged);
    non_paged
        .submit(make_spec(seq_tokens(1, 33), 1, Some("t-fb")), Box::new(s2))
        .expect("s2");
    run_to_idle(&mut non_paged);
    let st2 = drain_completed(&r2).expect("s2 done");
    assert!(!st2.prefix_cache_hit);
    let tel = non_paged.snapshot().prefix_cache;
    assert_eq!(tel.hits, 0);
    assert_eq!(tel.cow_forks, 0);
    assert_eq!(tel.unsupported_fallbacks, 2);

    // Unverified hybrid/recurrent engine also falls back safely.
    let eng_h = PrefixMockEngine::new(128, 2, true, 16);
    let cfg_h = SchedulerConfig {
        max_active_seqs: 2,
        max_batch_tokens: 128,
        prefill_chunk_size: 128,
        paged_kv: true,
        paged_block_size: 16,
        is_hybrid_recurrent: true,
        hybrid_checkpoint_verified: false,
        ..Default::default()
    };
    let mut hyb = Scheduler::new(eng_h, cfg_h).expect("hyb");
    hyb.enable_prefix_cache(
        PrefixCacheConfig {
            enabled: true,
            ..Default::default()
        },
        base_compat("", 16),
        false,
    )
    .expect("enable");
    let (sh1, _rh1) = SyncChannelSink::channel(16);
    let (sh2, rh2) = SyncChannelSink::channel(16);
    hyb.submit(make_spec(seq_tokens(1, 32), 1, Some("t-h")), Box::new(sh1))
        .expect("sh1");
    run_to_idle(&mut hyb);
    hyb.submit(make_spec(seq_tokens(1, 33), 1, Some("t-h")), Box::new(sh2))
        .expect("sh2");
    run_to_idle(&mut hyb);
    assert!(!drain_completed(&rh2).unwrap().prefix_cache_hit);
    assert_eq!(hyb.snapshot().prefix_cache.unsupported_fallbacks, 2);
}

#[test]
fn cold_vs_warm_telemetry_separation_and_serde_backward_compat() {
    let mut sched = make_sched(256, 4, true, 16, 256);
    sched
        .enable_prefix_cache(test_cfg(8, 32, true), base_compat("", 16), false)
        .expect("enable");

    let (s_cold, r_cold) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(1, 64), 2, Some("t-tel")),
            Box::new(s_cold),
        )
        .expect("cold");
    run_to_idle(&mut sched);
    let st_cold = drain_completed(&r_cold).expect("cold stats");
    assert!(!st_cold.prefix_cache_hit);
    assert_eq!(st_cold.prefix_reused_tokens, 0);

    let (s_warm, r_warm) = SyncChannelSink::channel(16);
    sched
        .submit(
            make_spec(seq_tokens(1, 80), 2, Some("t-tel")),
            Box::new(s_warm),
        )
        .expect("warm");
    run_to_idle(&mut sched);
    let st_warm = drain_completed(&r_warm).expect("warm stats");
    assert!(st_warm.prefix_cache_hit);
    assert_eq!(st_warm.prefix_reused_tokens, 64);

    let tel = sched.snapshot().prefix_cache;
    assert_eq!(tel.hits, 1);
    assert_eq!(tel.misses, 1);
    assert_eq!(tel.compatible_hits, 1);
    assert_eq!(tel.cow_forks, 1);
    assert_eq!(tel.reused_tokens, 64);
    assert_eq!(tel.saved_prefill_tokens, 64);
    assert_eq!(tel.cold_requests, 1);
    assert_eq!(tel.cold_prefill_tokens, 64);
    assert_eq!(tel.warm_requests, 1);
    assert_eq!(tel.warm_prefill_tokens, 16); // only uncached suffix, never blended with cold
    assert!(tel.retained_entries >= 1);
    assert!(tel.retained_tokens >= 64);
    assert_eq!(
        sched.snapshot().tokens_prefilled_total,
        64 + 16,
        "scheduler prefill total must reflect only actually evaluated tokens"
    );

    // Backward compatibility: older `SchedulerSnapshot` JSON without `prefix_cache` deserializes cleanly.
    let mut val = serde_json::to_value(sched.snapshot()).expect("serialize");
    val.as_object_mut().unwrap().remove("prefix_cache");
    let decoded: SchedulerSnapshot = serde_json::from_value(val).expect("deserialize legacy");
    assert_eq!(decoded.prefix_cache.hits, 0);
    assert_eq!(decoded.prefix_cache.misses, 0);
}

#[test]
fn split_node_three_siblings_and_multi_tenant_shadowing_regression() {
    let slot = |seq_id: i32, generation: u64| SeqSlot { seq_id, generation };
    // 1. Canonical 3-sibling split-node workload for both aligned and unaligned modes,
    //    covering all 3 exit paths: pos >= limit, missing child bucket, colliding hash bucket.
    for align in [true, false] {
        let cfg = test_cfg(16, 0, align);
        let key_a = base_compat("tenant-a", 16);
        let mut cache = PrefixRadixCache::new(cfg, key_a.clone(), PrefixCacheSupport::Supported)
            .expect("cache");
        let shared = seq_tokens(1, 16);
        let mut p1 = shared.clone();
        p1.extend(seq_tokens(101, 16));
        let mut p2 = shared.clone();
        p2.extend(seq_tokens(201, 16));
        let (e1, _) = cache
            .insert_active(key_a.clone(), &p1, RequestId(1), slot(1, 1))
            .unwrap();
        let (e2, _) = cache
            .insert_active(key_a.clone(), &p2, RequestId(2), slot(2, 2))
            .unwrap();
        assert!(e1.is_some() && e2.is_some());

        // Exit path A: pos >= limit at split node (limit = 16 for aligned, 16 for unaligned).
        let mut p3_short = shared.clone();
        p3_short.extend(seq_tokens(301, 16));
        let hit_limit = cache
            .lookup_longest_prefix(&key_a, &p3_short, 16)
            .unwrap()
            .expect("hit at limit");
        assert_eq!(hit_limit.matched_len, 16);
        cache.release_pin(hit_limit.entry_id);

        // Exit path B: missing child bucket at split node (limit = 32 > 16).
        let mut p3_long = shared.clone();
        p3_long.extend(seq_tokens(301, 32));
        let hit_miss_b = cache
            .lookup_longest_prefix(&key_a, &p3_long, 32)
            .unwrap()
            .expect("hit missing bucket");
        assert_eq!(hit_miss_b.matched_len, 16);
        cache.release_pin(hit_miss_b.entry_id);

        // Exit path C: colliding bucket hash with lcp == 0 at split node (set before inserts).
        let mut c_col = PrefixRadixCache::new(
            test_cfg(16, 0, align),
            key_a.clone(),
            PrefixCacheSupport::Supported,
        )
        .unwrap();
        c_col.set_hash_fns_for_test(collide_tok, collide_compat);
        c_col
            .insert_active(key_a.clone(), &p1, RequestId(1), slot(1, 1))
            .unwrap();
        c_col
            .insert_active(key_a.clone(), &p2, RequestId(2), slot(2, 2))
            .unwrap();
        let before_col = c_col.telemetry().hash_collisions;
        let hit_col = c_col
            .lookup_longest_prefix(&key_a, &p3_long, 32)
            .unwrap()
            .expect("hit colliding bucket");
        assert_eq!(hit_col.matched_len, 16);
        assert!(c_col.telemetry().hash_collisions > before_col);
        c_col.release_pin(hit_col.entry_id);
    }

    // 2. Multi-tenant shadowing: tenant-a at depth 32, tenant-b extending to depth 64;
    //    tenant-b query diverging after 32 hits tenant-b at 32 with zero double-counting.
    let cfg = test_cfg(16, 0, true);
    let key_a = base_compat("tenant-a", 16);
    let key_b = base_compat("tenant-b", 16);
    let mut cache =
        PrefixRadixCache::new(cfg, key_a.clone(), PrefixCacheSupport::Supported).unwrap();
    let p_a32 = seq_tokens(1, 32);
    let p_b64 = seq_tokens(1, 64);
    let (_, _) = cache
        .insert_active(key_a.clone(), &p_a32, RequestId(1), slot(0, 1))
        .unwrap();
    let (eb, _) = cache
        .insert_active(key_b.clone(), &p_b64, RequestId(2), slot(1, 2))
        .unwrap();
    let eb = eb.unwrap();

    let mut q_b = seq_tokens(1, 32);
    q_b.extend(seq_tokens(901, 32));
    let before_rej = cache.telemetry().incompatible_rejections;
    let hit_b = cache
        .lookup_longest_prefix(&key_b, &q_b, 63)
        .unwrap()
        .expect("tenant-b hit at 32");
    assert_eq!(hit_b.entry_id, eb);
    assert_eq!(hit_b.matched_len, 32);
    // Exactly one rejection for tenant-a at depth 32 (never double-counted by sibling scan).
    assert_eq!(cache.telemetry().incompatible_rejections - before_rej, 1);
    cache.release_pin(hit_b.entry_id);
}
