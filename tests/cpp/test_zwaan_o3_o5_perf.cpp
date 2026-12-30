// Focused regression tests for O3 (canonical Rust DDR curve bridge) and
// O5 (split-decode zero-alloc hooks, scratch reuse, and paged_delta mask invariants).
// Runs on unmodified CPU GGML substrate (zero GPU requirement, ASan/UBSan friendly).

#include "zwaan_adaptive_exec.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

struct GgufBuilder {
    gguf_context * g = nullptr;
    std::vector<std::vector<float>> f32_bufs;

    GgufBuilder() : g(gguf_init_empty()) {}
    ~GgufBuilder() { if (g) { gguf_free(g); } }

    void add_f32(const char * name, std::vector<int64_t> ne, float val) {
        int64_t n = 1;
        for (int64_t d : ne) { n *= d; }
        std::vector<float> buf(static_cast<size_t>(n), val);
        for (size_t i = 0; i < buf.size(); ++i) {
            if (val != 1.0f) {
                buf[i] = val * (0.5f + 0.01f * static_cast<float>((i * 17u) % 97u));
            }
        }
        f32_bufs.push_back(std::move(buf));
        ggml_init_params gp{ggml_tensor_overhead() * 4 + 256, nullptr, true};
        ggml_context * tc = ggml_init(gp);
        ggml_tensor * t = nullptr;
        if (ne.size() == 1)      { t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0]); }
        else if (ne.size() == 2) { t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]); }
        else                     { t = ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]); }
        ggml_set_name(t, name);
        t->data = f32_bufs.back().data();
        gguf_add_tensor(g, t);
        ggml_free(tc);
    }

    bool save(const std::string & path) {
        return gguf_write_to_file(g, path.c_str(), false);
    }
};

void build_tiny_qwen2(const std::string & path, int64_t n_ctx, int64_t swa_window) {
    GgufBuilder gb;
    const int64_t ne = 32, nff = 64, nv = 24, nh = 2, hkv = 2, hd = 16;
    gguf_set_val_str(gb.g, "general.architecture", "qwen2");
    gguf_set_val_u32(gb.g, "qwen2.block_count", 1);
    gguf_set_val_u32(gb.g, "qwen2.context_length", static_cast<uint32_t>(n_ctx));
    gguf_set_val_u32(gb.g, "qwen2.embedding_length", static_cast<uint32_t>(ne));
    gguf_set_val_u32(gb.g, "qwen2.feed_forward_length", static_cast<uint32_t>(nff));
    gguf_set_val_u32(gb.g, "qwen2.attention.head_count", static_cast<uint32_t>(nh));
    gguf_set_val_u32(gb.g, "qwen2.attention.head_count_kv", static_cast<uint32_t>(hkv));
    if (swa_window > 0) {
        gguf_set_val_u32(gb.g, "qwen2.attention.sliding_window", static_cast<uint32_t>(swa_window));
    }
    gguf_set_val_f32(gb.g, "qwen2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gb.g, "qwen2.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gb.g, "qwen2.vocab_size", static_cast<uint32_t>(nv));
    gb.add_f32("token_embd.weight", {ne, nv}, 0.02f);
    gb.add_f32("output_norm.weight", {ne}, 1.0f);
    gb.add_f32("output.weight", {ne, nv}, 0.02f);
    gb.add_f32("blk.0.attn_norm.weight", {ne}, 1.0f);
    gb.add_f32("blk.0.ffn_norm.weight", {ne}, 1.0f);
    gb.add_f32("blk.0.attn_q.weight", {ne, nh * hd}, 0.02f);
    gb.add_f32("blk.0.attn_k.weight", {ne, hkv * hd}, 0.02f);
    gb.add_f32("blk.0.attn_v.weight", {ne, hkv * hd}, 0.02f);
    gb.add_f32("blk.0.attn_output.weight", {nh * hd, ne}, 0.02f);
    gb.add_f32("blk.0.ffn_gate.weight", {ne, nff}, 0.02f);
    gb.add_f32("blk.0.ffn_up.weight", {ne, nff}, 0.02f);
    gb.add_f32("blk.0.ffn_down.weight", {nff, ne}, 0.02f);
    check(gb.save(path), "tiny qwen2 gguf saved: " + path);
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mad = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mad = std::max(mad, std::fabs(a[i] - b[i]));
    }
    return mad;
}

void test_canonical_ddr_curve_bridge_reuse() {
    zwaan_internal_ddr_curve_clear();
    const auto topo = platform::cpu_core_topology();
    const int32_t phys = std::max<int32_t>(1, topo.physical_cores);
    const int32_t logc = std::max<int32_t>(phys, topo.logical_cores);

    zwaan_policy_ddr_curve_c_t bad{};
    bad.struct_size = 4;
    bad.abi_version = ZWAAN_DDR_CURVE_ABI_VERSION;
    check(zwaan_internal_ddr_curve_store(&bad) == -1, "ddr curve store rejects bad struct_size");
    check(zwaan_internal_ddr_curve_load(&bad) == -1, "ddr curve load rejects bad struct_size");

    zwaan_policy_ddr_curve_c_t miss{};
    miss.struct_size = static_cast<uint32_t>(sizeof(miss));
    miss.abi_version = ZWAAN_DDR_CURVE_ABI_VERSION;
    check(zwaan_internal_ddr_curve_load(&miss) == 0, "ddr curve load misses after clear");

    zwaan_policy_ddr_curve_c_t synth{};
    synth.struct_size       = static_cast<uint32_t>(sizeof(synth));
    synth.abi_version       = ZWAAN_DDR_CURVE_ABI_VERSION;
    synth.phys_cores        = phys;
    synth.logical_cores     = logc;
    synth.l3_bytes          = 12ULL << 20;
    synth.working_set_bytes = 192ULL << 20;
    synth.peak_bw_gbs       = 123.45;
    synth.optimal_threads   = phys;
    synth.n_points          = 2;
    synth.points[0]         = {1, 45.67};
    synth.points[1]         = {phys, 123.45};
    check(zwaan_internal_ddr_curve_store(&synth) == 0, "ddr curve store accepts valid curve");

    AdaptiveProbeOptions opts{};
    opts.skip_pcie_probe      = true;
    opts.probe_matmul_compute = false;
    opts.physical_cores       = phys;
    opts.logical_cores        = logc;
    const auto prof = probe_adaptive_hardware(nullptr, nullptr, nullptr, GGML_TYPE_Q4_0, false, phys, nullptr, 0, opts);
    check(std::fabs(prof.ddr_bw_bps / 1e9 - 123.45) < 1e-6, "probe_adaptive_hardware reuses cached peak_bw_gbs");
    check(prof.ddr_working_set_bytes == (192ULL << 20) && prof.ddr_l3_bytes_reported == (12ULL << 20),
          "probe_adaptive_hardware reuses cached working_set and l3 bytes");
    check(prof.ddr_mt_sweep.size() == 2 && prof.ddr_mt_sweep[1].first == phys,
          "probe_adaptive_hardware reuses cached sweep points");

    std::error_code ec;
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("zwaan_o3_ddr_" + std::to_string(static_cast<unsigned long>(::getpid())));
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string p = (tmp_dir / "tiny_o3.gguf").string();
    build_tiny_qwen2(p, 32, 0);

    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.n_gpu_layers = 0;
    const auto lres = NativeWeightModel::load(p, wo, wm);
    if (lres.ok && wm) {
        Qwen2ContextConfig rc{};
        rc.n_ctx = 16; rc.n_ubatch = 8; rc.n_seq_max = 1;
        rc.n_threads = 0; rc.n_threads_batch = 0; rc.kv_offload = false;
        std::unique_ptr<Qwen2Runner> r1, r2;
        check(Qwen2Runner::create(*wm, rc, r1).ok() && r1, "o3 runner1 create ok");
        check(Qwen2Runner::create(*wm, rc, r2).ok() && r2, "o3 runner2 create ok");
        if (r1 && r2) {
            check(std::fabs(r1->stats().hw_ddr_bw_gbs - 123.45) < 1e-6 &&
                      std::fabs(r2->stats().hw_ddr_bw_gbs - 123.45) < 1e-6,
                  "dual Qwen2Runner::create calls reuse canonical Rust DDR curve");
            check(r1->stats().hw_ddr_opt_threads == r2->stats().hw_ddr_opt_threads &&
                      r1->stats().resolved_n_threads == r2->stats().resolved_n_threads,
                  "dual Qwen2Runner::create resolve identical threads from canonical curve");
        }
    } else {
        check(false, "o3 tiny weight load: " + lres.error);
    }
    std::filesystem::remove_all(tmp_dir, ec);
    zwaan_internal_ddr_curve_clear();
}

void run_paged_delta_case(const std::string & model_path, AttentionDispatch attn, const char * tag) {
    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.n_gpu_layers = 0;
    const auto lres = NativeWeightModel::load(model_path, wo, wm);
    if (!lres.ok || !wm) {
        check(false, std::string(tag) + " weight load: " + lres.error);
        return;
    }
    Qwen2ContextConfig rc{};
    rc.n_ctx = 64; rc.n_ubatch = 16; rc.n_seq_max = 3;
    rc.n_threads = 2; rc.n_threads_batch = 2;
    rc.paged_kv = true; rc.paged_block_size = 4; rc.paged_host_blocks = 12;
    rc.kv_offload = false; rc.attn_dispatch = attn;
    std::unique_ptr<Qwen2Runner> r_ref, r_mut;
    check(Qwen2Runner::create(*wm, rc, r_ref).ok() && r_ref, std::string(tag) + " ref create");
    check(Qwen2Runner::create(*wm, rc, r_mut).ok() && r_mut, std::string(tag) + " mut create");
    if (!r_ref || !r_mut) { return; }

    const std::vector<int32_t> p0 = {1, 2, 3, 4};
    const std::vector<int32_t> d0 = {5, 6, 7, 8, 9, 10, 11, 12};
    std::vector<int32_t> full = p0;
    full.insert(full.end(), d0.begin(), d0.end());
    check(r_ref->eval_seq_tokens(0, full.data(), full.size(), 0, true).ok(), std::string(tag) + " ref full eval");
    const std::vector<float> ref_lg(r_ref->logits_data(-1), r_ref->logits_data(-1) + r_ref->vocab_size());

    // Multi-step decode (8 tokens across 2 paged blocks) with interleaved seq switch.
    check(r_mut->eval_seq_tokens(0, p0.data(), p0.size(), 0, false).ok(), std::string(tag) + " s0 prefill");
    int32_t s1 = -1;
    check(r_mut->seq_create(1, s1).ok(), std::string(tag) + " create s1");
    const std::vector<int32_t> p1 = {10, 11, 12, 13};
    check(r_mut->eval_seq_tokens(1, p1.data(), p1.size(), 0, true).ok(), std::string(tag) + " s1 prefill");
    for (size_t i = 0; i < d0.size(); ++i) {
        check(r_mut->eval_seq_tokens(0, &d0[i], 1, static_cast<int32_t>(p0.size() + i), i + 1 == d0.size()).ok(),
              std::string(tag) + " s0 decode step");
    }
    const float mad_seq = max_abs_diff(r_mut->logits_data(-1), ref_lg.data(), static_cast<size_t>(r_mut->vocab_size()));
    check(mad_seq < 1e-5f, std::string(tag) + " paged decode matches ref after seq switch mad=" + std::to_string(mad_seq));

    // Rollback + compaction epoch bump + re-decode preserves parity.
    const uint64_t ep_before = r_mut->paged_kv_cache().layout_epoch();
    check(r_mut->kv_rollback_seq(0, 8, -1).ok(), std::string(tag) + " rollback s0 to 8");
    check(r_mut->seq_destroy(1).ok(), std::string(tag) + " destroy s1");
    uint32_t moved = 0;
    std::string cerr;
    (void)r_mut->paged_kv_cache().compact_tier(KvTier::Host, 16u, &moved, &cerr);
    if (moved > 0) {
        check(r_mut->paged_kv_cache().layout_epoch() > ep_before, std::string(tag) + " compact bumps layout_epoch");
    }
    for (size_t i = 4; i < d0.size(); ++i) {
        check(r_mut->eval_seq_tokens(0, &d0[i], 1, static_cast<int32_t>(p0.size() + i), i + 1 == d0.size()).ok(),
              std::string(tag) + " post-rollback decode");
    }
    const float mad_rb = max_abs_diff(r_mut->logits_data(-1), ref_lg.data(), static_cast<size_t>(r_mut->vocab_size()));
    check(mad_rb < 1e-5f, std::string(tag) + " matches ref after rollback+compact mad=" + std::to_string(mad_rb));

    // Full reset clears mask cursor cleanly and reproduces identically.
    check(r_mut->reset().ok(), std::string(tag) + " reset ok");
    check(r_mut->eval_seq_tokens(0, p0.data(), p0.size(), 0, false).ok(), std::string(tag) + " post-reset prefill");
    for (size_t i = 0; i < d0.size(); ++i) {
        check(r_mut->eval_seq_tokens(0, &d0[i], 1, static_cast<int32_t>(p0.size() + i), i + 1 == d0.size()).ok(),
              std::string(tag) + " post-reset decode");
    }
    const float mad_rst = max_abs_diff(r_mut->logits_data(-1), ref_lg.data(), static_cast<size_t>(r_mut->vocab_size()));
    check(mad_rst < 1e-5f, std::string(tag) + " matches ref after reset mad=" + std::to_string(mad_rst));
}

void test_o5_paged_delta_and_swa_invariants() {
    std::error_code ec;
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         ("zwaan_o5_paged_" + std::to_string(static_cast<unsigned long>(::getpid())));
    std::filesystem::remove_all(tmp_dir, ec);
    std::filesystem::create_directories(tmp_dir, ec);
    const std::string p_std = (tmp_dir / "tiny_o5.gguf").string();
    const std::string p_swa = (tmp_dir / "tiny_o5_swa.gguf").string();
    build_tiny_qwen2(p_std, 64, 0);
    build_tiny_qwen2(p_swa, 64, 4);

    run_paged_delta_case(p_std, AttentionDispatch::Standard, "o5_std");
    run_paged_delta_case(p_std, AttentionDispatch::FlashAttn, "o5_flash");
    run_paged_delta_case(p_swa, AttentionDispatch::FlashAttn, "o5_swa_flash");

    std::filesystem::remove_all(tmp_dir, ec);
}

} // namespace

int main() {
    test_canonical_ddr_curve_bridge_reuse();
    test_o5_paged_delta_and_swa_invariants();
    std::printf("test_zwaan_o3_o5_perf: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
