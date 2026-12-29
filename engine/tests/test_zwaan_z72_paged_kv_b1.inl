// Included directly by test_zwaan_z72_paged_kv.cpp (B.1 unit checks; zero CMakeLists change).

void test_b1_pressure_hysteresis_and_checked_math() {
    // Z10B-28 checked math helpers.
    uint64_t u64 = 0;
    size_t sz = 0;
    CHECK(zwaan::native::checked_add_u64(10, 20, u64) && u64 == 30);
    CHECK(!zwaan::native::checked_add_u64(UINT64_MAX, 1, u64));
    CHECK(zwaan::native::checked_mul_u64(12, 13, u64) && u64 == 156);
    CHECK(!zwaan::native::checked_mul_u64(UINT64_MAX / 2 + 1, 2, u64));
    CHECK(zwaan::native::checked_align_up(17, 16, sz) && sz == 32);
    CHECK(!zwaan::native::checked_align_up(SIZE_MAX, 16, sz));
    CHECK(zwaan::native::clamp_post_init_gpu_free_vram(1000, 200, 300) == 500);
    CHECK(zwaan::native::clamp_post_init_gpu_free_vram(100, 200, 300) == 0);

    // Z10B-05 canonical thresholds (35/15 crit, 15/5 elev) + hysteresis dwell/exit.
    constexpr size_t GiB = size_t(1) << 30;
    ZwaanHostMemorySnapshot s{};
    s.mem_total_bytes = 32 * GiB;
    s.mem_available_bytes = 24 * GiB;
    s.psi_available = true;
    s.psi_some_avg10 = 36.0;
    s.psi_full_avg10 = 2.0;
    CHECK(s.pressure_level() == ZWAAN_PRESSURE_CRITICAL);

    ZwaanPressureHysteresis h{};
    h.min_healthy_exit = 2;
    h.crit_to_elev_ms = 1000;
    h.elev_to_norm_ms = 1000;
    CHECK(h.update(s, 0) == ZWAAN_PRESSURE_CRITICAL);

    // Healthy sample below crit exit (15/5) does not drop until both dwell & min samples pass.
    s.psi_some_avg10 = 12.0;
    CHECK(h.update(s, 500) == ZWAAN_PRESSURE_CRITICAL);   // sample 1, dwell not met
    CHECK(h.update(s, 1500) == ZWAAN_PRESSURE_ELEVATED);  // sample 2, 1500 >= 0 + 1000
    s.psi_some_avg10 = 11.0; // between exit (10) and enter (15) -> must hold ELEVATED
    CHECK(h.update(s, 5000) == ZWAAN_PRESSURE_ELEVATED);
    s.psi_some_avg10 = 2.0;
    CHECK(h.update(s, 5100) == ZWAAN_PRESSURE_ELEVATED); // sample 1
    CHECK(h.update(s, 5200) == ZWAAN_PRESSURE_NORMAL);   // sample 2, 5200 >= 1500 + 1000
}
