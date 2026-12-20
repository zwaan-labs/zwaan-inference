// Zwaan Z2.5 Real-Model Paged KV Integration Tests (CPU + CUDA).
// Differentially validates paged KV directly against the verified contiguous oracle:
// - Single-sequence greedy & logits parity (F16, Q8_0, experimental Q4_0)
// - Block sizes 16 / 32 / 64 (never hardcoded)
// - Prefix fork + partial-block COW + suffix divergence isolation
// - Owner destruction / reset while forked reader continues generating
// - Multi-sequence batched eval_batch isolation across non-contiguous physical slots
// - Heterogeneous Host <-> Gpu migration followed by immediate decode parity
// - GPU greedy zero-D2H fast path preserved
// - Seeded stochastic sampling determinism preserved
// - Cancellation & rollback leaving valid state intact
// - Zero leaked blocks and check_invariants() after every scenario

#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace zwaan::native;

namespace {

int32_t default_test_threads() {
    if (const char * env = std::getenv("ZWAAN_TEST_THREADS"); env && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v > 0) { return std::min<int32_t>(64, v); }
    }
    const unsigned hc = std::thread::hardware_concurrency();
    return static_cast<int32_t>(std::min<unsigned>(4u, std::max<unsigned>(1u, hc)));
}

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char * expr, int line) {
    if (cond) { ++g_pass; }
    else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

struct DiffMetrics {
    double  max_abs = 0.0;
    double  rms     = 0.0;
    double  rel_l2  = 0.0;
    int32_t top1_a  = -1;
    int32_t top1_b  = -1;
    double  margin_a = 0.0;
    int     top5_overlap = 0;
};

DiffMetrics compare_logits(const float * a, const float * b, int32_t n) {
    DiffMetrics m{};
    double sum_sq = 0.0, ref_sq = 0.0;
    std::vector<std::pair<float, int32_t>> va, vb;
    va.reserve(5);
    vb.reserve(5);
    for (int32_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > m.max_abs) { m.max_abs = d; }
        sum_sq += d * d;
        ref_sq += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        auto push_top = [](std::vector<std::pair<float, int32_t>> & v, float val, int32_t id) {
            if (v.size() < 5 || val > v.back().first) {
                v.emplace_back(val, id);
                std::sort(v.begin(), v.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
                if (v.size() > 5) { v.pop_back(); }
            }
        };
        push_top(va, a[i], i);
        push_top(vb, b[i], i);
    }
    m.rms = std::sqrt(sum_sq / std::max<int32_t>(1, n));
    m.rel_l2 = ref_sq > 0.0 ? std::sqrt(sum_sq / ref_sq) : 0.0;
    if (!va.empty()) {
        m.top1_a = va[0].second;
        m.margin_a = va.size() > 1 ? static_cast<double>(va[0].first - va[1].first) : 0.0;
    }
    if (!vb.empty()) { m.top1_b = vb[0].second; }
    for (const auto & xa : va) {
        for (const auto & xb : vb) {
            if (xa.second == xb.second) { ++m.top5_overlap; break; }
        }
    }
    return m;
}

std::vector<int32_t> greedy_gen(Qwen2Runner & r, const std::vector<int32_t> & prompt, int32_t n_gen, int32_t seq_id = 0) {
    CHECK(r.eval_seq_tokens(seq_id, prompt.data(), prompt.size(), 0, true).ok());
    std::vector<int32_t> out;
    int32_t pos = static_cast<int32_t>(prompt.size());
    for (int32_t i = 0; i < n_gen; ++i) {
        int32_t tok = -1;
        CHECK(r.sample_greedy(-1, tok).ok());
        out.push_back(tok);
        if (i + 1 < n_gen) {
            CHECK(r.eval_seq_tokens(seq_id, &tok, 1, pos++, true).ok());
        }
    }
    return out;
}

void run_oracle_parity_suite(
        const NativeWeightModel & model,
        const std::vector<int32_t> & prompt,
        bool use_gpu,
        ggml_type kv_type,
        uint32_t block_size,
        const char * label) {
    Qwen2ContextConfig c_cfg{};
    c_cfg.n_ctx = 512;
    c_cfg.n_ubatch = 128;
    c_cfg.n_seq_max = 4;
    c_cfg.n_threads = default_test_threads();
    c_cfg.n_threads_batch = c_cfg.n_threads;
    c_cfg.kv_type_k = kv_type;
    c_cfg.kv_type_v = kv_type;
    c_cfg.kv_offload = use_gpu;
    c_cfg.paged_kv = false;

    Qwen2ContextConfig p_cfg = c_cfg;
    p_cfg.paged_kv = true;
    p_cfg.paged_block_size = block_size;
    p_cfg.paged_gpu_blocks = use_gpu ? static_cast<uint32_t>(512 / block_size) : 0u;
    p_cfg.paged_host_blocks = static_cast<uint32_t>(512 / block_size);
    p_cfg.paged_checksums = true;

    std::unique_ptr<Qwen2Runner> cont, paged;
    auto rc = Qwen2Runner::create(model, c_cfg, cont);
    auto rp = Qwen2Runner::create(model, p_cfg, paged);
    if (!rc.ok() || !rp.ok()) {
        std::fprintf(stderr, "[FAIL] %s create failed: cont=%s paged=%s\n", label, rc.error.c_str(), rp.error.c_str());
        ++g_fail;
        return;
    }

    // 1. Matched-shape prefill logits comparison.
    CHECK(cont->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok());
    CHECK(paged->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok());
    const float * lc = cont->logits_data(-1);
    const float * lp = paged->logits_data(-1);
    CHECK(lc != nullptr && lp != nullptr);
    const auto dm = compare_logits(lc, lp, cont->vocab_size());
    std::printf("[PARITY] %-26s max_abs=%.3e rms=%.3e rel_l2=%.3e top1=%d/%d margin=%.3f top5=%d/5\n",
                label, dm.max_abs, dm.rms, dm.rel_l2, dm.top1_a, dm.top1_b, dm.margin_a, dm.top5_overlap);
    // Strict predeclared exactness / tight bound: matched-shape contiguous vs paged same-slot-order
    // should be bit-exact (0.0) or within tiny FP rounding when FlashAttention sums identical rows!
    CHECK(dm.top1_a == dm.top1_b);
    CHECK(dm.max_abs <= 1e-4);

    // 2. Greedy continuation + GPU zero-D2H fast path check.
    CHECK(cont->reset().ok());
    CHECK(paged->reset().ok());
    auto gc = greedy_gen(*cont, prompt, 16, 0);
    auto gp = greedy_gen(*paged, prompt, 16, 0);
    CHECK(gc == gp);
    if (use_gpu) {
        CHECK(paged->stats().using_gpu_argmax);
        CHECK(paged->stats().last_logits_d2h_us == 0);
    }

    // 3. Seeded stochastic determinism preserved.
    SamplingConfig sc;
    sc.temperature = 0.8f;
    sc.top_k = 40;
    sc.top_p = 0.95f;
    sc.seed = 12345u;
    CHECK(cont->reset().ok());
    CHECK(paged->reset().ok());
    CHECK(cont->seq_set_seed(0, 12345u).ok());
    CHECK(paged->seq_set_seed(0, 12345u).ok());
    CHECK(cont->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok());
    CHECK(paged->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok());
    int32_t tc = -1, tp = -1;
    CHECK(cont->sample_next(-1, sc, prompt.data(), prompt.size(), tc).ok());
    CHECK(paged->sample_next(-1, sc, prompt.data(), prompt.size(), tp).ok());
    CHECK(tc == tp);

    // 4. Clean teardown invariant check & pool byte accounting (includes rotation tensor).
    const auto pst_alloc = paged->paged_kv_cache().stats();
    CHECK(pst_alloc.gpu_bytes_total + pst_alloc.host_bytes_total == paged->buffer_pool().stats().active_capacity_bytes);
    std::string err;
    CHECK(paged->reset().ok());
    CHECK(paged->paged_kv_cache().check_invariants(&err));
    const auto pst = paged->paged_kv_cache().stats();
    CHECK(pst.gpu_blocks_used == 0 && pst.host_blocks_used == 0);
}

void run_fork_cow_batch_migration_suite(
        const NativeWeightModel & model,
        const std::vector<int32_t> & prompt,
        bool use_gpu) {
    const uint32_t bs = 16;
    Qwen2ContextConfig p_cfg{};
    p_cfg.n_ctx = 512;
    p_cfg.n_ubatch = 128;
    p_cfg.n_seq_max = 4;
    p_cfg.n_threads = default_test_threads();
    p_cfg.n_threads_batch = p_cfg.n_threads;
    p_cfg.kv_type_k = GGML_TYPE_F16;
    p_cfg.kv_type_v = GGML_TYPE_F16;
    p_cfg.kv_offload = use_gpu;
    p_cfg.paged_kv = true;
    p_cfg.paged_block_size = bs;
    p_cfg.paged_gpu_blocks = use_gpu ? 32u : 0u;
    p_cfg.paged_host_blocks = 32u;
    p_cfg.paged_checksums = true;

    std::unique_ptr<Qwen2Runner> r;
    auto cr = Qwen2Runner::create(model, p_cfg, r);
    CHECK(cr.ok());
    if (!cr.ok()) { return; }

    // A. Prefix fork (including partial trailing block!) + diverging suffixes + owner destroy.
    std::vector<int32_t> cold_a = prompt;
    std::vector<int32_t> cold_b = prompt;
    cold_a.push_back(prompt.back()); // suffix A token
    cold_b.push_back(prompt.front()); // suffix B token
    auto ref_a = greedy_gen(*r, cold_a, 8, 0);
    CHECK(r->reset().ok());
    auto ref_b = greedy_gen(*r, cold_b, 8, 0);
    CHECK(r->reset().ok());

    int32_t s1 = -1;
    CHECK(r->seq_create(1, s1).ok());
    CHECK(r->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, false).ok());
    int32_t reused = 0;
    // Fork exact prompt length (includes partial final block if prompt.size() % 16 != 0!).
    CHECK(r->seq_fork_prefix(0, s1, static_cast<int32_t>(prompt.size()), reused).ok());
    CHECK(reused == static_cast<int32_t>(prompt.size()));
    const auto h_before = r->paged_kv_cache().seq_block_handles(0);
    const auto h1_before = r->paged_kv_cache().seq_block_handles(s1);
    CHECK(h_before == h1_before);

    // Batched diverging step across seq 0 and seq 1 (triggers COW on BOTH!).
    const int32_t b_toks[2] = { prompt.back(), prompt.front() };
    const int32_t b_pos[2]  = { static_cast<int32_t>(prompt.size()), static_cast<int32_t>(prompt.size()) };
    const int32_t b_sids[2] = { 0, s1 };
    const uint8_t b_mask[2] = { 1, 1 };
    CHECK(r->eval_batch(b_toks, b_pos, b_sids, b_mask, 2).ok());
    CHECK(r->paged_kv_cache().stats().cow_copies >= 1);
    int32_t ta = -1, tb = -1;
    CHECK(r->sample_greedy(0, ta).ok());
    CHECK(r->sample_greedy(1, tb).ok());
    CHECK(ta == ref_a[0] && tb == ref_b[0]);

    // Destroy original owner seq 0, ensure seq 1 continues identically!
    CHECK(r->seq_destroy(0).ok());
    std::vector<int32_t> got_b = { tb };
    int32_t p = static_cast<int32_t>(prompt.size()) + 1;
    for (int i = 1; i < 8; ++i) {
        CHECK(r->eval_seq_tokens(s1, &got_b.back(), 1, p++, true).ok());
        int32_t nt = -1;
        CHECK(r->sample_greedy(-1, nt).ok());
        got_b.push_back(nt);
    }
    CHECK(got_b == ref_b);

    // B. Heterogeneous Host <-> Gpu migration + immediate decode parity (on GPU build).
    if (use_gpu) {
        CHECK(r->kv_migrate_seq(s1, KvTier::Host, false).ok());
        CHECK(r->n_outputs() == 0);
        CHECK(r->paged_kv_cache().stats().mig_d2h_count >= 1);
        int32_t last_tok = got_b.back();
        // Immediate decode auto-promotes Host -> Gpu transparently without corrupting state!
        CHECK(r->eval_seq_tokens(s1, &last_tok, 1, p, true).ok());
        CHECK(r->paged_kv_cache().stats().mig_h2d_count >= 1);
        int32_t nt_mig = -1;
        CHECK(r->sample_greedy(-1, nt_mig).ok());
        std::vector<float> logits_mig(r->logits_data(-1), r->logits_data(-1) + r->vocab_size());

        // Compare against fresh contiguous run on same sequence tokens.
        int32_t s2 = -1;
        CHECK(r->seq_create(2, s2).ok());
        std::vector<int32_t> full_b = cold_b;
        full_b.insert(full_b.end(), got_b.begin(), got_b.end());
        CHECK(r->eval_seq_tokens(s2, full_b.data(), full_b.size(), 0, true).ok());
        int32_t nt_ref = -1;
        CHECK(r->sample_greedy(-1, nt_ref).ok());
        const auto mig_dm = compare_logits(logits_mig.data(), r->logits_data(-1), r->vocab_size());
        std::printf("[MIGRATE] gpu=%d post_mig_tok=%d ref_tok=%d max_abs=%.3e rms=%.3e h2d=%llu d2h=%llu cow=%llu\n",
                    use_gpu ? 1 : 0, nt_mig, nt_ref, mig_dm.max_abs, mig_dm.rms,
                    static_cast<unsigned long long>(r->paged_kv_cache().stats().mig_h2d_count),
                    static_cast<unsigned long long>(r->paged_kv_cache().stats().mig_d2h_count),
                    static_cast<unsigned long long>(r->paged_kv_cache().stats().cow_copies));
        CHECK(nt_mig == nt_ref);
    }

    // B2. Nested private fork (0 -> 1 -> 2) with owner destruction order & overwrite prepare-failure safety.
    CHECK(r->reset().ok());
    if (r->is_seq_active(1)) { CHECK(r->seq_destroy(1).ok()); }
    if (r->is_seq_active(2)) { CHECK(r->seq_destroy(2).ok()); }
    int32_t ns0 = 0, ns1 = -1, ns2 = -1;
    if (!r->is_seq_active(0)) { CHECK(r->seq_create(0, ns0).ok()); }
    CHECK(r->seq_create(1, ns1).ok());
    CHECK(r->seq_create(2, ns2).ok());
    CHECK(r->eval_seq_tokens(ns0, prompt.data(), prompt.size(), 0, false).ok());
    int32_t r_n1 = 0, r_n2 = 0;
    CHECK(r->seq_fork_prefix(ns0, ns1, static_cast<int32_t>(prompt.size()), r_n1).ok() && r_n1 == static_cast<int32_t>(prompt.size()));
    CHECK(r->seq_fork_prefix(ns1, ns2, static_cast<int32_t>(prompt.size()), r_n2).ok() && r_n2 == static_cast<int32_t>(prompt.size()));
    CHECK(r->seq_destroy(ns0).ok());
    CHECK(r->seq_destroy(ns1).ok());
    CHECK(r->eval_seq_tokens(ns2, &prompt.back(), 1, static_cast<int32_t>(prompt.size()), true).ok());
    int32_t t_nested = -1;
    CHECK(r->sample_greedy(-1, t_nested).ok() && t_nested == ref_a[0]);
    // Overwrite batch that fails during prepare_batch_write must NOT invalidate context.
    const int32_t bad_toks[2] = { prompt[0], prompt[0] };
    const int32_t bad_pos[2]  = { 0, 99999 };
    const int32_t bad_sids[2] = { ns2, ns2 };
    CHECK(!r->eval_batch(bad_toks, bad_pos, bad_sids, nullptr, 2).ok());
    CHECK(!r->is_invalid());
    CHECK(r->eval_seq_tokens(ns2, &t_nested, 1, static_cast<int32_t>(prompt.size()) + 1, true).ok());
    int32_t t_after = -1;
    CHECK(r->sample_greedy(-1, t_after).ok() && t_after == ref_a[1]);
    // Pre-launch cancel on overwrite must roll back without invalidating context.
    r->cancel();
    CHECK(r->eval_seq_tokens(ns2, &prompt[0], 1, 0, false).status == ExecStatus::Cancelled);
    CHECK(!r->is_invalid());
    r->reset_cancel();

    // C. Clean rollback & zero leaks.
    CHECK(r->paged_kv_cache().check_invariants(nullptr));
    CHECK(r->seq_create(0, s1).ok()); // reuse freed ID 0!
    CHECK(r->reset().ok());
    const auto pst = r->paged_kv_cache().stats();
    CHECK(pst.gpu_blocks_used == 0 && pst.host_blocks_used == 0);
}

} // namespace

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf";
    const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN");
    ggml_backend_load_all_from_path((ggml_dir && ggml_dir[0]) ? ggml_dir : "/tmp/z2-ggml-bin");
    ensure_ggml_backends_loaded();

    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto d = ggml_backend_dev_get(i);
        auto t = ggml_backend_dev_type(d);
        if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            gpu_dev = d;
            break;
        }
    }

    auto run_mode = [&](bool use_gpu) {
        WeightMaterializeOptions wopt{};
        wopt.n_gpu_layers = use_gpu ? 999 : 0;
        wopt.gpu_device = use_gpu ? gpu_dev : nullptr;
        wopt.use_mmap = true;
        std::unique_ptr<NativeWeightModel> model;
        auto wr = NativeWeightModel::load(model_path, wopt, model);
        CHECK(wr.ok);
        if (!wr.ok) {
            std::fprintf(stderr, "load failed: %s\n", wr.error.c_str());
            return;
        }
        std::unique_ptr<ZwaanTokenizer> tok;
        auto tr = ZwaanTokenizer::load(model->gguf(), tok);
        CHECK(tr.ok);
        if (!tr.ok) { return; }

        const std::string text = "The capital of France is";
        // Build a 37-token prompt (non-multiple of 16 and 32 to force partial trailing block!).
        auto prompt = tok->encode(
            "Answer concisely. Geography check: what is the capital of France, Germany, Italy, Spain, and Japan? Start with France. The capital of France is",
            true, false);
        (void)text;
        CHECK(prompt.size() > 16);
        std::printf("\n=== mode=%s prompt_len=%zu ===\n", use_gpu ? "CUDA" : "CPU", prompt.size());

        run_oracle_parity_suite(*model, prompt, use_gpu, GGML_TYPE_F16,  16, use_gpu ? "CUDA_F16_B16"  : "CPU_F16_B16");
        run_oracle_parity_suite(*model, prompt, use_gpu, GGML_TYPE_F16,  32, use_gpu ? "CUDA_F16_B32"  : "CPU_F16_B32");
        run_oracle_parity_suite(*model, prompt, use_gpu, GGML_TYPE_F16,  64, use_gpu ? "CUDA_F16_B64"  : "CPU_F16_B64");
        run_oracle_parity_suite(*model, prompt, use_gpu, GGML_TYPE_Q8_0, 16, use_gpu ? "CUDA_Q8_0_B16" : "CPU_Q8_0_B16");
        run_oracle_parity_suite(*model, prompt, use_gpu, GGML_TYPE_Q4_0, 16, use_gpu ? "CUDA_Q4_0_B16_EXP" : "CPU_Q4_0_B16_EXP");
        run_fork_cow_batch_migration_suite(*model, prompt, use_gpu);
    };

    run_mode(false);
    if (gpu_dev) {
        run_mode(true);
    } else {
        std::printf("[SKIP] CUDA integration tests (no GPU device)\n");
    }

    std::printf("\ntest_zwaan_z2_integration: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
