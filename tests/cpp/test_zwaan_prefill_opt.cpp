// Z6.3 Prefill Optimization Verification Suite:
//   1. Adaptive op_offload dynamic crossover with measured_ws_delta_bytes (no hardcoded pp threshold).
//   2. ExpertCache-backed prefill parity (all-hit cold fill + partial-hit compacted zero-negative-ID path,
//      out_ids empty / multi-row / GPU-argmax).

#include "zwaan_adaptive_exec.h"
#include "zwaan_backend.h"
#include "zwaan_expert_cache.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace zwaan::native;

#define ZCHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        std::abort(); \
    } \
} while (0)

namespace {

struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
        const auto ns = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() /
              ("zwaan_pf_opt_" + std::to_string(static_cast<unsigned long long>(ns)));
        std::error_code ec;
        std::filesystem::create_directories(dir, ec);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        if (!dir.empty()) { std::filesystem::remove_all(dir, ec); }
    }
    std::string file(const std::string & n) const { return (dir / n).string(); }
};

bool write_tiny_olmoe_gguf(const std::string & out_path, int64_t n_layers = 2, int64_t n_expert = 8) {
    constexpr int64_t n_embd = 32, n_ff = 64, n_head = 4, n_head_kv = 4;
    constexpr int64_t n_vocab = 64, n_ctx = 256, n_used = 2;
    const size_t max_t = 16 + static_cast<size_t>(n_layers) * 16;
    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * max_t + 8192, nullptr, true});
    gguf_context * gctx = gguf_init_empty();
    if (!ctx || !gctx) {
        if (gctx) { gguf_free(gctx); }
        if (ctx)  { ggml_free(ctx); }
        return false;
    }
    gguf_set_val_str(gctx, "general.architecture", "olmoe");
    gguf_set_val_str(gctx, "general.name", "tiny-olmoe-prefill-opt");
    gguf_set_val_u32(gctx, "olmoe.block_count", static_cast<uint32_t>(n_layers));
    gguf_set_val_u32(gctx, "olmoe.context_length", static_cast<uint32_t>(n_ctx));
    gguf_set_val_u32(gctx, "olmoe.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gctx, "olmoe.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(gctx, "olmoe.attention.head_count", static_cast<uint32_t>(n_head));
    gguf_set_val_u32(gctx, "olmoe.attention.head_count_kv", static_cast<uint32_t>(n_head_kv));
    gguf_set_val_f32(gctx, "olmoe.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gctx, "olmoe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gctx, "olmoe.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(gctx, "olmoe.expert_count", static_cast<uint32_t>(n_expert));
    gguf_set_val_u32(gctx, "olmoe.expert_used_count", static_cast<uint32_t>(n_used));
    gguf_set_val_u32(gctx, "olmoe.expert_feed_forward_length", static_cast<uint32_t>(n_ff));

    std::vector<std::vector<float>> storage;
    storage.reserve(max_t);
    auto fill_det = [](std::vector<float> & v, uint32_t seed) {
        for (size_t i = 0; i < v.size(); ++i) {
            const uint32_t h = (seed * 2654435761u) ^ static_cast<uint32_t>(i * 2246822519u + 17u);
            v[i] = static_cast<float>(static_cast<int32_t>(h & 0xFFFFu) - 32768) / 65536.0f;
        }
    };
    auto add1 = [&](const std::string & name, int64_t n0, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0), 0.0f);
        fill_det(storage.back(), seed);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add2 = [&](const std::string & name, int64_t n0, int64_t n1, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1), 0.0f);
        fill_det(storage.back(), seed);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add3 = [&](const std::string & name, int64_t n0, int64_t n1, int64_t n2, uint32_t seed) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(n0 * n1 * n2), 0.0f);
        fill_det(storage.back(), seed);
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };

    uint32_t seed = 42;
    add2("token_embd.weight", n_embd, n_vocab, seed++);
    add1("output_norm.weight", n_embd, seed++);
    add2("output.weight", n_embd, n_vocab, seed++);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add1(p + "attn_norm.weight", n_embd, seed++);
        add1(p + "attn_q_norm.weight", n_embd, seed++);
        add1(p + "attn_k_norm.weight", n_embd, seed++);
        add2(p + "attn_q.weight", n_embd, n_embd, seed++);
        add2(p + "attn_k.weight", n_embd, n_embd, seed++);
        add2(p + "attn_v.weight", n_embd, n_embd, seed++);
        add2(p + "attn_output.weight", n_embd, n_embd, seed++);
        add1(p + "ffn_norm.weight", n_embd, seed++);
        add2(p + "ffn_gate_inp.weight", n_embd, n_expert, seed++);
        add3(p + "ffn_gate_exps.weight", n_embd, n_ff, n_expert, seed++);
        add3(p + "ffn_up_exps.weight", n_embd, n_ff, n_expert, seed++);
        add3(p + "ffn_down_exps.weight", n_ff, n_embd, n_expert, seed++);
    }
    const bool ok = gguf_write_to_file(gctx, out_path.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return ok;
}

ggml_backend_dev_t find_cpu_dev() {
    ensure_ggml_backends_loaded();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) { return d; }
    }
    return nullptr;
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) { mx = d; }
    }
    return mx;
}

void test_op_offload_measured_ws_gate() {
    constexpr uint64_t MiB = 1ULL << 20;
    OpOffloadModelInput in{};
    in.n_moe_layers                = 30;
    in.n_experts                   = 128;
    in.n_experts_used              = 8;
    in.cpu_exp_bytes               = 12288ULL * MiB;
    in.max_single_exp_tensor_bytes = 285ULL * MiB;
    in.exp_bytes_per_param         = 0.5625;
    in.vram_reserve_bytes          = 256ULL * MiB;
    // Free VRAM holds reserve (256 MiB) + measured oo=1 delta (206 MiB) + margin, < 256+285 MiB.
    in.free_vram_bytes             = 500ULL * MiB;
    in.pcie_h2d_bps                = 3.13e9;
    in.ddr_bw_bps                  = 35.0e9;
    in.cpu_moe_gflops              = 180.0;
    in.gpu_moe_gflops              = 3500.0;
    in.n_tokens                    = 512;

    // Without measured_ws_delta_bytes, conservative max_single_exp_tensor_bytes blocks oo=1.
    const auto d_old = estimate_op_offload(in);
    ZCHECK(!d_old.enable_offload);
    ZCHECK(std::strcmp(d_old.reason, "vram_insufficient_for_offload") == 0);

    // With measured oo=1 delta = 206 MiB, cost model switches cleanly at large pp and keeps oo=0 at small pp.
    in.measured_ws_delta_bytes = 206ULL * MiB;
    in.n_tokens = 1;
    ZCHECK(!estimate_op_offload(in).enable_offload);
    in.n_tokens = 16;
    ZCHECK(!estimate_op_offload(in).enable_offload);
    in.n_tokens = 512;
    const auto d_512 = estimate_op_offload(in);
    ZCHECK(d_512.enable_offload);
    ZCHECK(std::strcmp(d_512.reason, "cost_model_gpu_offload_faster") == 0);
    std::printf("  [op-offload-gate] old=%s new_512=%s (est_cpu=%.1fms est_gpu=%.1fms)\n",
                d_old.reason, d_512.reason, d_512.est_cpu_ms, d_512.est_gpu_offload_ms);
}

void test_split_prefill_parity() {
    ScopedTempDir tmp;
    const std::string gguf_path = tmp.file("tiny_olmoe_pf.gguf");
    ZCHECK(write_tiny_olmoe_gguf(gguf_path, 2, 8));

    ggml_backend_dev_t cpu_dev = find_cpu_dev();
    ZCHECK(cpu_dev != nullptr);
    ggml_backend_t be = ggml_backend_dev_init(cpu_dev, nullptr);
    ZCHECK(be != nullptr);

    WeightMaterializeOptions wopts{};
    wopts.use_mmap = false;
    wopts.gpu_device = cpu_dev;
    wopts.n_gpu_layers = 99;
    wopts.offload_routed_experts = true;
    std::unique_ptr<NativeWeightModel> model;
    const auto lr = NativeWeightModel::load(gguf_path, wopts, model);
    ZCHECK(lr.ok && model != nullptr);

    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29, 3, 7, 11, 15, 19, 23, 27, 31};
    const int32_t nt = static_cast<int32_t>(prompt.size());
    const int64_t n_vocab = model->arch().n_vocab;

    // 1. Reference monolithic prefill logits (all outputs via masked eval) + last-token logits.
    std::vector<float> ref_last(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<float> ref_multi(static_cast<size_t>(n_vocab) * 2u, 0.0f);
    {
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 128; cfg.n_ubatch = 64; cfg.n_threads = 2; cfg.n_threads_batch = 2;
        cfg.kv_type_k = GGML_TYPE_F32; cfg.kv_type_v = GGML_TYPE_F32;
        cfg.kv_offload = false; cfg.attn_dispatch = AttentionDispatch::Standard;
        cfg.expert_cache.mode = ExpertCacheMode::Off;
        std::unique_ptr<Qwen2Runner> ref_r;
        ZCHECK(Qwen2Runner::create(*model, cfg, ref_r).ok());
        std::vector<int32_t> pos(nt);
        std::vector<uint8_t> mask(nt, 0);
        for (int32_t i = 0; i < nt; ++i) { pos[i] = i; }
        mask[4] = 1; mask[nt - 1] = 1;
        ZCHECK(ref_r->eval_batch(prompt.data(), pos.data(), nullptr, mask.data(), nt).ok());
        ZCHECK(ref_r->n_outputs() == 2);
        std::memcpy(ref_multi.data(), ref_r->logits_data(0), ref_multi.size() * sizeof(float));
        std::memcpy(ref_last.data(), ref_r->logits_data(1), ref_last.size() * sizeof(float));
    }

    // Build shared kv/ec helper on CPU backend and test all-hit (cap=16), partial-hit overlap (cap=6), and partial-hit serial (cap=6).
    for (int test_case = 0; test_case < 3; ++test_case) {
        const uint32_t cap = (test_case == 0) ? 16u : 6u;
        const bool expect_all_hit = (test_case == 0);
        const bool overlap = (test_case == 1);

        ZwaanBufferPool pool;
        NativeKvCache kv;
        KvCacheConfig kcfg{};
        kcfg.n_layers   = model->arch().n_layers;
        kcfg.n_head_kv  = model->arch().n_head_kv;
        kcfg.head_dim_k = model->arch().head_dim_k;
        kcfg.head_dim_v = model->arch().head_dim_v;
        kcfg.n_ctx      = 128;
        kcfg.n_seq_max  = 1;
        kcfg.type_k     = GGML_TYPE_F32;
        kcfg.type_v     = GGML_TYPE_F32;
        kcfg.kv_offload = false;
        kcfg.flash_attn = false;
        std::string kverr;
        ZCHECK(kv.allocate(pool, nullptr, kcfg, &kverr));

        ExpertCacheConfig ecfg{};
        ecfg.mode = ExpertCacheMode::Lfu;
        ecfg.max_slots_cap = cap;
        ecfg.vram_reserve_bytes = 0;
        ecfg.lfu_warm_start = false;
        ecfg.overlap_cpu_gpu = overlap;
        ExpertCache ec;
        std::string ecerr;
        ZCHECK(ec.init(*model, cpu_dev, be, ecfg, &ecerr) && ec.active() && ec.capacity() == cap);
        if (!expect_all_hit) {
            // Seed a subset of experts so layer hits and misses both occur (tests compacted zero-neg-ID path).
            ec.begin_decode_step(1);
            int32_t seed_ids[2] = {0, 1};
            for (int32_t l = 0; l < 2; ++l) {
                for (int r = 0; r < 3; ++r) { ec.observe_layer_decode(l, seed_ids, 2, 0, 1); }
            }
            ec.flush_promotions();
        }

        MoESplitDecodeExecutor exec;
        std::string serr;
        if (!exec.init(*model, ec, cpu_dev, be, be, /*use_flash_attn=*/false, overlap, &serr, 128, 128)) {
            std::fprintf(stderr, "exec.init failed: %s\n", serr.c_str());
            std::abort();
        }

        std::vector<float> embd(static_cast<size_t>(nt) * static_cast<size_t>(model->arch().n_embd), 0.0f);
        const ggml_tensor * te = model->tok_embd();
        const auto * te_f = static_cast<const float *>(te->data);
        for (int32_t i = 0; i < nt; ++i) {
            std::memcpy(embd.data() + static_cast<size_t>(i) * 32u,
                        te_f + static_cast<size_t>(prompt[i]) * 32u, 32u * sizeof(float));
        }

        BatchKvPlan plan{};
        std::vector<int32_t> pos(nt);
        for (int32_t i = 0; i < nt; ++i) { pos[i] = i; }
        ZCHECK(kv.prepare_batch_write(nullptr, pos.data(), static_cast<size_t>(nt), plan));
        const int32_t n_kv = plan.active_kv_pad;
        std::vector<float> mask(static_cast<size_t>(n_kv) * static_cast<size_t>(nt), -INFINITY);
        for (int32_t i = 0; i < nt; ++i) {
            for (int32_t c = 0; c <= i; ++c) { mask[static_cast<size_t>(i) * n_kv + c] = 0.0f; }
        }

        if (!expect_all_hit) {
            kv.clear();
            ZCHECK(kv.prepare_batch_write(nullptr, pos.data(), static_cast<size_t>(nt), plan));
            std::atomic<bool> cancel_now{true};
            auto sr_cancel = exec.run_prefill(
                nt, n_kv, pos.data(), plan.kv_idxs.data(), embd.data(),
                mask.data(), mask.size() * sizeof(float), nullptr, 0,
                {nt - 1}, &kv, nullptr, 13, false, nullptr, &cancel_now);
            ZCHECK(!sr_cancel.ok && sr_cancel.aborted);
            for (uint32_t s = 0; s < ec.capacity(); ++s) { ZCHECK(ec.slot_refcount(s) == 0); }
        }
        // Case A: multi-row out_ids {4, nt-1}.
        std::vector<float> out_multi(static_cast<size_t>(n_vocab) * 2u, 0.0f);
        auto sr = exec.run_prefill(
            nt, n_kv, pos.data(), plan.kv_idxs.data(), embd.data(),
            mask.data(), mask.size() * sizeof(float), nullptr, 0,
            {4, nt - 1}, &kv, nullptr, 10, false, out_multi.data(), nullptr);
        ZCHECK(sr.ok && sr.kv_mutated);
        ZCHECK(sr.used_all_hit_fast == expect_all_hit);
        const float err_m = max_abs_diff(out_multi.data(), ref_multi.data(), out_multi.size());
        if (err_m > 1e-4f) {
            std::fprintf(stderr, "[case=%d] err_m=%.6e out[0..3]=%.5f,%.5f,%.5f,%.5f ref[0..3]=%.5f,%.5f,%.5f,%.5f\n",
                         test_case, err_m, out_multi[0], out_multi[1], out_multi[2], out_multi[3],
                         ref_multi[0], ref_multi[1], ref_multi[2], ref_multi[3]);
            std::fprintf(stderr, "  out_last[0..3]=%.5f,%.5f,%.5f,%.5f ref_last[0..3]=%.5f,%.5f,%.5f,%.5f\n",
                         out_multi[n_vocab], out_multi[n_vocab + 1], out_multi[n_vocab + 2], out_multi[n_vocab + 3],
                         ref_multi[n_vocab], ref_multi[n_vocab + 1], ref_multi[n_vocab + 2], ref_multi[n_vocab + 3]);
            std::abort();
        }
        if (expect_all_hit) { ZCHECK(sr.misses == 0 && ec.resident_slots() > 0); }
        else { ZCHECK(sr.misses > 0); }
        kv.commit_batch_write(plan);

        // Case B: empty out_ids + single-row GPU argmax on second chunk (re-uses populated slots).
        kv.clear();
        ZCHECK(kv.prepare_batch_write(nullptr, pos.data(), static_cast<size_t>(nt), plan));
        auto sr_empty = exec.run_prefill(
            nt, n_kv, pos.data(), plan.kv_idxs.data(), embd.data(),
            mask.data(), mask.size() * sizeof(float), nullptr, 0,
            {}, &kv, nullptr, 11, false, nullptr, nullptr);
        ZCHECK(sr_empty.ok);
        kv.commit_batch_write(plan);

        kv.clear();
        ZCHECK(kv.prepare_batch_write(nullptr, pos.data(), static_cast<size_t>(nt), plan));
        std::vector<float> out_lg(static_cast<size_t>(n_vocab), 0.0f);
        auto sr_am = exec.run_prefill(
            nt, n_kv, pos.data(), plan.kv_idxs.data(), embd.data(),
            mask.data(), mask.size() * sizeof(float), nullptr, 0,
            {nt - 1}, &kv, nullptr, 12, true, nullptr, nullptr);
        ZCHECK(sr_am.ok && sr_am.argmax_token >= 0);
        int32_t ref_am = static_cast<int32_t>(
            std::max_element(ref_last.begin(), ref_last.end()) - ref_last.begin());
        ZCHECK(sr_am.argmax_token == ref_am);
        kv.commit_batch_write(plan);

        std::printf("  [split-prefill %s%s] err=%.3e hits=%llu misses=%llu argmax=%d/%d\n",
                    expect_all_hit ? "all-hit" : "partial-hit",
                    overlap ? "-ov" : "-ser",
                    err_m,
                    static_cast<unsigned long long>(sr.hits),
                    static_cast<unsigned long long>(sr.misses),
                    sr_am.argmax_token, ref_am);
        exec.destroy();
        ZCHECK(!exec.has_buffers() && !exec.cpu_pin_aliased() &&
               !exec.pre_moe_graphs_prebound() && !exec.static_graphs_prebound() &&
               !exec.cpu_graphs_prebound());
        ec.destroy();
        kv.destroy();
    }
    ggml_backend_free(be);
}

} // namespace

int main() {
    test_op_offload_measured_ws_gate();
    test_split_prefill_parity();
    std::printf("ALL Z6.3 PREFILL OPT TESTS PASSED\n");
    return 0;
}
