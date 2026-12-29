// Z10B-05b (D-11) C++ boundary alignment tests (zwaan.d11_boundary.v1).
// Included directly into tests/cpp/test_zwaan_expert_cache.cpp (zero CMakeLists.txt changes).

static void test_b4_d11_sequence_boundary(const ScopedTempDir & tmp) {
    // 1. Exact ABI/schema discriminant parity with Rust adaptive_control/sequence.rs.
    ZWAAN_CHECK(std::strcmp(zwaan_d11_boundary::kBoundaryCheckSchemaVersion, "zwaan.d11_boundary.v1") == 0);
    ZWAAN_CHECK(std::strcmp(
        zwaan_d11_boundary::kUnobservedIntervalsCaveat,
        "A sampled measurement is not proof that a resource floor was continuously maintained.") == 0);
    ZWAAN_CHECK(zwaan_d11_boundary::kDefaultReclaimTimeoutMs == 5000u);
    ZWAAN_CHECK(std::fabs(zwaan_d11_boundary::kHighFragmentationThreshold - 0.35) < 1e-12);
    ZWAAN_CHECK(zwaan_d11_boundary::kDefaultDeferBaseMs == 250u);
    ZWAAN_CHECK(zwaan_d11_boundary::kDefaultDeferCriticalMs == 1000u);

    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PreModelLoad)     == 0u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PostModelLoad)    == 1u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PreModelUnload)   == 2u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PostModelUnload)  == 3u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PreLargeAlloc)    == 4u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PreAsyncTransfer) == 5u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PostReclaim)      == 6u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanBoundaryEventKind::PreWorkloadAdmit) == 7u);

    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceAction::ProceedNormal)          == 0u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceAction::LowerMemoryStrategy)    == 1u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceAction::TrimOptionalCaches)     == 2u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceAction::DeferAdmission)         == 3u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceAction::ReclaimEngineResources) == 4u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceAction::RejectWithDiagnostics)  == 5u);

    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::None)                         == 0u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::ResidualPressure)             == 1u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::NegativeMemoryTrend)          == 2u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::SwapOrCompressedTrend)        == 3u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::HighFragmentation)            == 4u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::PendingAsyncInFlight)         == 5u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::ImmediateTightReclaimable)    == 6u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::ImmediateTightCacheTrimmable) == 7u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::ImmediateTightLowerStrategy)  == 8u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::RecoveryTimeoutExceeded)      == 9u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::ExceedsPostReclaimCapacity)   == 10u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::HardFloorBreached)            == 11u);
    ZWAAN_CHECK(static_cast<uint8_t>(ZwaanSequenceReason::ExplicitBoundConflict)        == 12u);

    constexpr uint64_t kMiB = 1024ULL * 1024ULL;
    constexpr uint64_t kGiB = 1024ULL * kMiB;

    // All 8 event kinds + admission gate classification.
    const ZwaanBoundaryEventKind all_events[8] = {
        ZwaanBoundaryEventKind::PreModelLoad,
        ZwaanBoundaryEventKind::PostModelLoad,
        ZwaanBoundaryEventKind::PreModelUnload,
        ZwaanBoundaryEventKind::PostModelUnload,
        ZwaanBoundaryEventKind::PreLargeAlloc,
        ZwaanBoundaryEventKind::PreAsyncTransfer,
        ZwaanBoundaryEventKind::PostReclaim,
        ZwaanBoundaryEventKind::PreWorkloadAdmit,
    };
    int gate_count = 0;
    for (auto ev : all_events) {
        ZWAAN_CHECK(zwaan_boundary_event_name(ev)[0] != '\0');
        if (zwaan_boundary_is_admission_gate(ev)) { ++gate_count; }
    }
    ZWAAN_CHECK(gate_count == 4);

    // 2. Unmeasurable vs exhausted cgroup(0) + UMA zero double-counting.
    {
        ZwaanHostMemorySnapshot unknown{};
        auto obs_u = ZwaanBoundaryObservation::from_host_snapshot(unknown, 100, /*unified=*/true, /*discrete=*/true, 2 * kGiB, 512 * kMiB);
        ZWAAN_CHECK(!obs_u.host_available_bytes.has_value());
        ZWAAN_CHECK(!obs_u.cgroup_available_bytes.has_value());
        ZWAAN_CHECK(!obs_u.vram_free_bytes.has_value());
        ZWAAN_CHECK(!obs_u.vram_floor_bytes.has_value());
        ZwaanSequenceTracker tr;
        ZwaanSequenceResourceContext ctx{};
        ctx.next_workload_peak_host_bytes = 1 * kGiB;
        auto d_u = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreModelLoad, obs_u, ctx, ZWAAN_PRESSURE_NORMAL);
        ZWAAN_CHECK(d_u.action == ZwaanSequenceAction::ProceedNormal);
        ZWAAN_CHECK(!d_u.observed_floor_violation && !d_u.predicted_floor_violation);
        ZWAAN_CHECK(!d_u.capacity.immediate_host_bytes.has_value());
        ZWAAN_CHECK(!d_u.capacity.immediate_vram_bytes.has_value());
        ZWAAN_CHECK(d_u.os_safe_only);

        // Exhausted cgroup (Some(0)) breaches floor!
        ZwaanHostMemorySnapshot cg0{};
        cg0.mem_available_bytes = 8 * kGiB;
        cg0.cgroup_limit_bytes = 4 * kGiB;
        cg0.cgroup_current_bytes = 4 * kGiB;
        auto obs_cg0 = ZwaanBoundaryObservation::from_host_snapshot(cg0, 200, false, false);
        ZWAAN_CHECK(obs_cg0.cgroup_available_bytes.has_value() && *obs_cg0.cgroup_available_bytes == 0u);
        auto d_cg0 = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreWorkloadAdmit, obs_cg0, ctx, ZWAAN_PRESSURE_CRITICAL);
        ZWAAN_CHECK(d_cg0.observed_floor_violation);
        ZWAAN_CHECK(d_cg0.action == ZwaanSequenceAction::RejectWithDiagnostics);
        ZWAAN_CHECK(d_cg0.reason == ZwaanSequenceReason::HardFloorBreached ||
                    d_cg0.reason == ZwaanSequenceReason::ExceedsPostReclaimCapacity);
    }

    // 3. All 6 actions, fragmentation haircut (including NaN ignored), trends, async defer, recovery timeout, and 8 audit fields.
    ZwaanSequenceTracker tr;
    ZwaanBoundaryObservation obs{};
    obs.timestamp_ms = 1000;
    obs.has_discrete_vram = true;
    obs.host_available_bytes = 10 * kGiB;
    obs.cgroup_available_bytes = 8 * kGiB; // min(10, 8) = 8 GiB
    obs.host_floor_bytes = 1 * kGiB;
    obs.vram_free_bytes = 3 * kGiB;
    obs.vram_floor_bytes = 512 * kMiB;
    obs.swap_total_bytes = 4 * kGiB;
    obs.swap_free_bytes = 4 * kGiB;
    obs.zram_compressed_bytes = 64 * kMiB;

    // Action 0: ProceedNormal.
    ZwaanSequenceResourceContext ctx{};
    ctx.next_workload_peak_host_bytes = 2 * kGiB;
    ctx.next_workload_peak_vram_bytes = 1 * kGiB;
    auto d0 = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreWorkloadAdmit, obs, ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d0.action == ZwaanSequenceAction::ProceedNormal);
    ZWAAN_CHECK(d0.capacity.immediate_host_bytes == 7 * kGiB);
    ZWAAN_CHECK(d0.capacity.immediate_vram_bytes == (3 * kGiB - 512 * kMiB));
    ZWAAN_CHECK(d0.eval_duration_ns < 5'000'000ULL);
    tr.update_from_observation(obs, ZWAAN_PRESSURE_NORMAL);

    // Trend tracking (rising swap/zram + negative RAM trend) -> Action 1: LowerMemoryStrategy.
    ZwaanBoundaryObservation obs2 = obs;
    obs2.timestamp_ms = 2000;
    obs2.cgroup_available_bytes = 7 * kGiB;
    obs2.swap_free_bytes = 4 * kGiB - 128 * kMiB;
    obs2.zram_compressed_bytes = 128 * kMiB;
    tr.update_from_observation(obs2, ZWAAN_PRESSURE_NORMAL);
    auto d1_swap = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreWorkloadAdmit, obs2, ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d1_swap.action == ZwaanSequenceAction::LowerMemoryStrategy);
    ZWAAN_CHECK(d1_swap.reason == ZwaanSequenceReason::SwapOrCompressedTrend);

    // Fragmentation haircut: frag=0.5 -> keep=0.75; NaN -> keep=1.0.
    ZwaanSequenceResourceContext fctx{};
    fctx.allocator_fragmentation_ratio = 0.5;
    fctx.optional_cache_host_bytes = 1 * kGiB;
    fctx.reclaimable_engine_host_bytes = 2 * kGiB;
    fctx.next_workload_peak_host_bytes = 6 * kGiB + 512 * kMiB;
    auto d_frag = tr.evaluate_boundary(ZwaanBoundaryEventKind::PostReclaim, obs2, fctx, ZWAAN_PRESSURE_NORMAL);
    // immediate = 7 GiB - 1 GiB = 6 GiB; scaled optional = 768 MiB; scaled reclaim = 1536 MiB -> post = 8448 MiB.
    ZWAAN_CHECK(d_frag.capacity.post_reclaim_expected_host_bytes == 8448ULL * kMiB);
    ZWAAN_CHECK(d_frag.action == ZwaanSequenceAction::TrimOptionalCaches); // Action 2
    ZWAAN_CHECK(d_frag.reason == ZwaanSequenceReason::ImmediateTightCacheTrimmable);
    ZWAAN_CHECK(d_frag.suggested_trim_cache_host_bytes == 512ULL * kMiB);

    ZwaanSequenceResourceContext nan_ctx = fctx;
    nan_ctx.allocator_fragmentation_ratio = std::numeric_limits<double>::quiet_NaN();
    auto d_nan = tr.evaluate_boundary(ZwaanBoundaryEventKind::PostReclaim, obs2, nan_ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d_nan.capacity.post_reclaim_expected_host_bytes == 9ULL * kGiB);

    // Action 3: DeferAdmission (in-flight async transfer reserves immediate headroom).
    ZwaanSequenceResourceContext defer_ctx{};
    defer_ctx.outstanding_async_transfer_bytes = 1 * kGiB;
    defer_ctx.next_workload_peak_host_bytes = 5 * kGiB + 512 * kMiB; // immediate = 6-1 = 5 GiB
    defer_ctx.optional_cache_host_bytes = 1 * kGiB;
    auto d3 = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreAsyncTransfer, obs2, defer_ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d3.action == ZwaanSequenceAction::DeferAdmission);
    ZWAAN_CHECK(d3.reason == ZwaanSequenceReason::PendingAsyncInFlight);
    ZWAAN_CHECK(d3.suggested_defer_ms == zwaan_d11_boundary::kDefaultDeferBaseMs);

    // Action 4: ReclaimEngineResources (deficit exceeds optional cache alone).
    ZwaanSequenceResourceContext rec_ctx{};
    rec_ctx.next_workload_peak_host_bytes = 7 * kGiB + 512 * kMiB; // deficit = 1.5 GiB
    rec_ctx.optional_cache_host_bytes = 512 * kMiB;
    rec_ctx.reclaimable_engine_host_bytes = 2 * kGiB;
    auto d4 = tr.evaluate_boundary(ZwaanBoundaryEventKind::PostReclaim, obs2, rec_ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d4.action == ZwaanSequenceAction::ReclaimEngineResources);
    ZWAAN_CHECK(d4.reason == ZwaanSequenceReason::ImmediateTightReclaimable);
    ZWAAN_CHECK(d4.suggested_trim_cache_host_bytes == 512ULL * kMiB);
    ZWAAN_CHECK(d4.suggested_reclaim_host_bytes == 1ULL * kGiB);

    // Action 5: RejectWithDiagnostics — ExplicitBoundConflict, ExceedsPostReclaimCapacity, RecoveryTimeoutExceeded.
    auto d5_cfg = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreModelLoad, obs2, ctx, ZWAAN_PRESSURE_NORMAL, false, true);
    ZWAAN_CHECK(d5_cfg.action == ZwaanSequenceAction::RejectWithDiagnostics);
    ZWAAN_CHECK(d5_cfg.reason == ZwaanSequenceReason::ExplicitBoundConflict);
    ZWAAN_CHECK(d5_cfg.watchdog_intervention);

    ZwaanSequenceResourceContext huge_ctx = rec_ctx;
    huge_ctx.next_workload_peak_host_bytes = 20 * kGiB;
    auto d5_cap = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreLargeAlloc, obs2, huge_ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d5_cap.action == ZwaanSequenceAction::RejectWithDiagnostics);
    ZWAAN_CHECK(d5_cap.reason == ZwaanSequenceReason::ExceedsPostReclaimCapacity);

    ZwaanSequenceLifecycleEvent rec_to{};
    rec_to.event = ZwaanBoundaryEventKind::PostReclaim;
    rec_to.timestamp_ms = 2500;
    rec_to.latency_ms = 6000; // > 5000ms default timeout
    tr.record_lifecycle_event(rec_to);
    tr.record_recovery_outcome(true, false, true);
    tr.record_recovery_outcome(true, true, false);
    tr.record_recovery_outcome(true, false, false);
    tr.record_recovery_outcome(false, false, false);
    ZwaanBoundaryObservation obs3 = obs2;
    obs3.timestamp_ms = 2700;
    auto d5_to = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreModelLoad, obs3, ctx, ZWAAN_PRESSURE_ELEVATED);
    ZWAAN_CHECK(d5_to.action == ZwaanSequenceAction::RejectWithDiagnostics);
    ZWAAN_CHECK(d5_to.reason == ZwaanSequenceReason::RecoveryTimeoutExceeded);

    // Detection latency reflects the gap since the previous observation (2700 - 2000 = 700 ms).
    auto d_gap = tr.evaluate_boundary(ZwaanBoundaryEventKind::PreLargeAlloc, obs3, huge_ctx, ZWAAN_PRESSURE_NORMAL);
    ZWAAN_CHECK(d_gap.predicted_floor_violation);

    // Verify all 8 observed-vs-enforced audit distinctions + sampling gap detection latency.
    const ZwaanBoundaryAuditCounters audit = tr.audit_counters();
    ZWAAN_CHECK(audit.configured_host_floor_bytes == 1ULL * kGiB);
    ZWAAN_CHECK(audit.configured_vram_floor_bytes == 512ULL * kMiB);
    ZWAAN_CHECK(audit.predicted_violations >= 4u);
    ZWAAN_CHECK(audit.enforced_admission_limits >= 6u);
    ZWAAN_CHECK(audit.watchdog_interventions >= 3u);
    ZWAAN_CHECK(audit.aborted_workloads >= 3u);
    ZWAAN_CHECK(audit.recovery_outcomes.succeeded == 1u);
    ZWAAN_CHECK(audit.recovery_outcomes.timed_out == 1u);
    ZWAAN_CHECK(audit.recovery_outcomes.failed == 1u);
    ZWAAN_CHECK(audit.recovery_outcomes.not_attempted == 1u);
    ZWAAN_CHECK(audit.unobserved_interval_count == 1u);
    ZWAAN_CHECK(audit.max_unobserved_interval_ms == 1000u);
    ZWAAN_CHECK(audit.max_detection_latency_ms == 700u);
    ZWAAN_CHECK(audit.max_eval_duration_ns < 5'000'000ULL);
    ZWAAN_CHECK(std::strcmp(audit.unobserved_intervals_caveat, zwaan_d11_boundary::kUnobservedIntervalsCaveat) == 0);

    // 4. Verify single embedded ZwaanSequenceTracker inside ResidencyController on a real model.
    const TinyMoeFixture spec{};
    const std::string gguf_path = tmp.file("d11_residency.gguf");
    ZWAAN_CHECK(write_tiny_olmoe_gguf(spec, gguf_path));
    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = false;
    wcfg.n_gpu_layers = 0;
    wcfg.offload_routed_experts = false;
    std::unique_ptr<NativeWeightModel> wm;
    ZWAAN_CHECK(NativeWeightModel::load(gguf_path, wcfg, wm).ok);
    ZwaanHostMemorySnapshot h{};
    h.mem_total_bytes = 16 * kGiB;
    h.mem_available_bytes = 12 * kGiB;
    ZwaanSequenceLifecycleEvent lev{};
    lev.event = ZwaanBoundaryEventKind::PostModelLoad;
    lev.timestamp_ms = 100;
    lev.cold_load = true;
    lev.latency_ms = 12;
    wm->residency().record_lifecycle_event(lev);
    ZwaanSequenceResourceContext rctx{};
    rctx.next_workload_peak_host_bytes = 1 * kGiB;
    auto rd = wm->residency().evaluate_boundary(ZwaanBoundaryEventKind::PreLargeAlloc, h, 250, rctx);
    ZWAAN_CHECK(rd.action == ZwaanSequenceAction::ProceedNormal);
    ZWAAN_CHECK(wm->residency().sequence_tracker().load_count() == 1u);
    ZWAAN_CHECK(wm->residency().sequence_tracker().consecutive_cold_loads() == 1u);
    ZWAAN_CHECK(wm->residency().sequence_tracker().audit_counters().total_boundary_checks == 1u);

    std::printf("  [z10b-05b-d11-boundary] actions=6/6 events=8/8 uma/cg0/frag/timeout/audit=OK max_eval_ns=%llu\n",
                static_cast<unsigned long long>(audit.max_eval_duration_ns));
}
