// Unit tests for Z6.7 persistent per-context GGML CPU thread pool, idle pause,
// dual decode/batch pool switching, probe cur_threads_ sync (BUG 1), mid-eval
// abort recovery, multi-context concurrency, cross-thread migration, and <= 0
// auto thread resolution (BUG 2).

#include "zwaan_adaptive_exec.h"
#include "zwaan_cpu_threadpool.h"
#include "zwaan_engine.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#  include <sys/resource.h>
#  include <unistd.h>
#endif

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

void set_env_var(const char * key, const char * val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) { setenv(key, val, 1); }
    else     { unsetenv(key); }
#endif
}

double process_cpu_ms() {
#if defined(_WIN32)
    FILETIME ct{}, et{}, kt{}, ut{};
    if (!GetProcessTimes(GetCurrentProcess(), &ct, &et, &kt, &ut)) { return 0.0; }
    ULARGE_INTEGER k{}, u{};
    k.LowPart = kt.dwLowDateTime; k.HighPart = kt.dwHighDateTime;
    u.LowPart = ut.dwLowDateTime; u.HighPart = ut.dwHighDateTime;
    return static_cast<double>(k.QuadPart + u.QuadPart) / 10000.0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) { return 0.0; }
    const double u_ms = ru.ru_utime.tv_sec * 1000.0 + ru.ru_utime.tv_usec / 1000.0;
    const double s_ms = ru.ru_stime.tv_sec * 1000.0 + ru.ru_stime.tv_usec / 1000.0;
    return u_ms + s_ms;
#endif
}

bool mask_has_only(const bool * mask, const std::vector<int32_t> & expected) {
    std::vector<bool> want(GGML_MAX_N_THREADS, false);
    for (int32_t id : expected) {
        if (id >= 0 && id < GGML_MAX_N_THREADS) { want[static_cast<size_t>(id)] = true; }
    }
    for (int i = 0; i < GGML_MAX_N_THREADS; ++i) {
        if (mask[i] != want[static_cast<size_t>(i)]) { return false; }
    }
    return true;
}

std::string write_tiny_moe_gguf(const std::string & dir) {
    const std::string path = dir + "/z67_tiny_qwen3moe.gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_layers = 4, n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 32;
    const int64_t n_exp = 4, n_used = 2, n_ff_exp = 64;

    gguf_set_val_str(gc, "general.architecture", "qwen3moe");
    gguf_set_val_str(gc, "general.name", "z67_tiny_qwen3moe");
    gguf_set_val_u32(gc, "qwen3moe.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen3moe.context_length", 128);
    gguf_set_val_u32(gc, "qwen3moe.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen3moe.feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen3moe.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen3moe.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen3moe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen3moe.vocab_size", n_vocab);
    gguf_set_val_u32(gc, "qwen3moe.expert_count", n_exp);
    gguf_set_val_u32(gc, "qwen3moe.expert_used_count", n_used);
    gguf_set_val_u32(gc, "qwen3moe.expert_feed_forward_length", n_ff_exp);

    std::vector<std::string> toks;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, 1);
    for (int i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (auto & s : toks) { tok_ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gc, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    const char * merges[1] = {"t0 t1"};
    gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), n_vocab);
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);

    ggml_init_params gp{16ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    uint64_t seed = 0x5EEDBEEF12345678ULL;
    auto next_f32 = [&](float amp) -> float {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    };
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float amp, bool ones = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = ones ? 1.0f : next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    std::vector<std::vector<uint8_t>> qbufs;
    auto add_q3d = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, float amp) {
        ggml_tensor * t = ggml_new_tensor_3d(tc, GGML_TYPE_Q4_0, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::vector<float> src(static_cast<size_t>(ne0 * ne1 * ne2));
        for (auto & v : src) { v = next_f32(amp); }
        qbufs.emplace_back(ggml_nbytes(t));
        ggml_quantize_chunk(GGML_TYPE_Q4_0, src.data(), qbufs.back().data(), 0, ne1 * ne2, ne0, nullptr);
        std::memcpy(t->data, qbufs.back().data(), qbufs.back().size());
        gguf_add_tensor(gc, t);
    };

    add_f32("token_embd.weight", {n_embd, n_vocab}, 0.15f);
    add_f32("output_norm.weight", {n_embd}, 0.0f, true);
    add_f32("output.weight", {n_embd, n_vocab}, 0.10f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_f32(p + "attn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "attn_q.weight", {n_embd, n_head * hd}, 0.08f);
        add_f32(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
        add_f32(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
        add_f32(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
        add_f32(p + "attn_q_norm.weight", {hd}, 0.0f, true);
        add_f32(p + "attn_k_norm.weight", {hd}, 0.0f, true);
        add_f32(p + "ffn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f);
        add_q3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_exp, 0.10f);
        add_q3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_exp, 0.10f);
        add_q3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_exp, 0.10f);
    }
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

std::string write_tiny_dense_gguf(const std::string & dir) {
    const std::string path = dir + "/z67_tiny_qwen2.gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_layers = 2, n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 32, n_ff = 64;

    gguf_set_val_str(gc, "general.architecture", "qwen2");
    gguf_set_val_str(gc, "general.name", "z67_tiny_qwen2");
    gguf_set_val_u32(gc, "qwen2.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen2.context_length", 128);
    gguf_set_val_u32(gc, "qwen2.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen2.feed_forward_length", n_ff);
    gguf_set_val_u32(gc, "qwen2.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen2.attention.head_count_kv", n_kv);
    gguf_set_val_f32(gc, "qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen2.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen2.vocab_size", n_vocab);

    std::vector<std::string> toks;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, 1);
    for (int i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (auto & s : toks) { tok_ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(gc, "tokenizer.ggml.pre", "default");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    const char * merges[1] = {"t0 t1"};
    gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), n_vocab);
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);

    ggml_init_params gp{8ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    uint64_t seed = 0xD15EA5E12345678ULL;
    auto next_f32 = [&](float amp) -> float {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    };
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float amp, bool ones = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = ones ? 1.0f : next_f32(amp); }
        gguf_add_tensor(gc, t);
    };

    add_f32("token_embd.weight", {n_embd, n_vocab}, 0.15f);
    add_f32("output_norm.weight", {n_embd}, 0.0f, true);
    add_f32("output.weight", {n_embd, n_vocab}, 0.10f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_f32(p + "attn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "attn_q.weight", {n_embd, n_head * hd}, 0.08f);
        add_f32(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
        add_f32(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
        add_f32(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
        add_f32(p + "ffn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "ffn_gate.weight", {n_embd, n_ff}, 0.08f);
        add_f32(p + "ffn_up.weight", {n_embd, n_ff}, 0.08f);
        add_f32(p + "ffn_down.weight", {n_ff, n_embd}, 0.08f);
    }
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

bool logits_all_finite(const float * lg, int32_t n) {
    if (!lg || n <= 0) { return false; }
    for (int32_t i = 0; i < n; ++i) {
        if (!std::isfinite(lg[i])) { return false; }
    }
    return true;
}

struct AbortCounter {
    std::atomic<int> calls{0};
    int              trip_at = 2;
};

bool abort_after_n(void * ud) {
    auto * ac = static_cast<AbortCounter *>(ud);
    return ac->calls.fetch_add(1, std::memory_order_acq_rel) + 1 >= ac->trip_at;
}

std::vector<int> g_recorded_threads;
void record_n_threads(ggml_backend_t /*be*/, int n_threads) {
    g_recorded_threads.push_back(n_threads);
}

void test_env_and_params() {
    bool is_explicit = true;
    set_env_var("ZWAAN_CPU_TP_POLL", nullptr);
    check(parse_threadpool_poll_env(&is_explicit) == kDefaultCpuThreadpoolPoll && !is_explicit,
          "poll unset returns default and explicit=false");
    set_env_var("ZWAAN_CPU_TP_POLL", "0");
    check(parse_threadpool_poll_env(&is_explicit) == 0u && is_explicit, "poll=0 parsed explicit=true");
    set_env_var("ZWAAN_CPU_TP_POLL", "50");
    check(parse_threadpool_poll_env(&is_explicit) == 50u && is_explicit, "poll=50 parsed explicit=true");
    set_env_var("ZWAAN_CPU_TP_POLL", "100");
    check(parse_threadpool_poll_env(&is_explicit) == 100u && is_explicit, "poll=100 parsed explicit=true");
    set_env_var("ZWAAN_CPU_TP_POLL", "-1");
    check(parse_threadpool_poll_env(&is_explicit) == kDefaultCpuThreadpoolPoll && !is_explicit,
          "poll=-1 falls back explicit=false");
    set_env_var("ZWAAN_CPU_TP_POLL", "101");
    check(parse_threadpool_poll_env(&is_explicit) == kDefaultCpuThreadpoolPoll && !is_explicit,
          "poll=101 falls back explicit=false");
    set_env_var("ZWAAN_CPU_TP_POLL", "abc");
    check(parse_threadpool_poll_env(&is_explicit) == kDefaultCpuThreadpoolPoll && !is_explicit,
          "poll=abc falls back explicit=false");
    set_env_var("ZWAAN_CPU_TP_POLL", "10x");
    check(parse_threadpool_poll_env(&is_explicit) == kDefaultCpuThreadpoolPoll && !is_explicit,
          "poll=10x falls back explicit=false");
    set_env_var("ZWAAN_CPU_TP_POLL", nullptr);

    platform::CpuCoreTopology hybrid{};
    hybrid.logical_cores = 8;
    hybrid.physical_cores = 4;
    hybrid.is_hybrid = true;
    hybrid.p_core_ids = {0, 1, 2, 3};

    const auto p_fit = build_threadpool_params(4, 10u, hybrid);
    check(p_fit.n_threads == 4, "params n_threads=4");
    check(p_fit.prio == GGML_SCHED_PRIO_NORMAL, "params prio=NORMAL");
    check(p_fit.poll == 10u, "params poll=10");
    check(!p_fit.strict_cpu, "params strict_cpu=false");
    check(p_fit.paused, "params paused=true on creation");
    check(mask_has_only(p_fit.cpumask, {0, 1, 2, 3}), "hybrid P-core cpumask populated when n<=p_cores");

    const auto p_wide = build_threadpool_params(6, 50u, hybrid);
    check(mask_has_only(p_wide.cpumask, {}), "cpumask zero when n_threads > p_core_ids.size()");

    const auto p_sat_auto = build_threadpool_params(8, kDefaultCpuThreadpoolPoll, hybrid, false);
    check(p_sat_auto.poll == 0u, "full logical saturation forces poll=0 when not explicit");
    const auto p_sat_explicit = build_threadpool_params(8, kDefaultCpuThreadpoolPoll, hybrid, true);
    check(p_sat_explicit.poll == kDefaultCpuThreadpoolPoll,
          "explicit poll overrides saturation poll=0");
    const auto p_unsat_auto = build_threadpool_params(4, kDefaultCpuThreadpoolPoll, hybrid, false);
    check(p_unsat_auto.poll == kDefaultCpuThreadpoolPoll,
          "eff_n < logical_cores keeps default poll");

    platform::CpuCoreTopology flat{};
    flat.logical_cores = 4;
    flat.physical_cores = 4;
    flat.p_core_ids = {0, 1, 2, 3};
    const auto p_flat = build_threadpool_params(4, 10u, flat);
    check(mask_has_only(p_flat.cpumask, {}), "cpumask zero when p_core_ids.size() == logical_cores");
    check(p_flat.poll == 10u, "flat non-SMT topology preserves poll=10 when not explicit (Z10B-04)");
}

void test_pool_lifecycle_idle_and_probe_sync() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    check(cpu_dev != nullptr, "CPU backend device available");
    if (!cpu_dev) { return; }
    ggml_backend_t cpu_be = ggml_backend_dev_init(cpu_dev, nullptr);
    check(cpu_be != nullptr, "CPU backend initialized");
    if (!cpu_be) { return; }

    platform::CpuCoreTopology topo{};
    topo.logical_cores = 4;
    topo.physical_cores = 4;
    topo.p_core_ids = {0, 1, 2, 3};

    CpuThreadpool tp;
    const bool has_tp = tp.init(cpu_dev, cpu_be);
    check(tp.initialized(), "CpuThreadpool initialized");

    if (has_tp) {
        // Equal thread counts share tp_decode_.
        tp.configure(2, 2, topo);
        check(tp.decode_pool() != nullptr && tp.batch_pool() == nullptr, "equal counts share tp_decode_");
        check(tp.boundary_paused(), "fresh pool paused on creation");

        // Distinct thread counts create separate tp_decode_ and tp_batch_.
        tp.configure(2, 4, topo);
        check(tp.decode_pool() != nullptr && tp.batch_pool() != nullptr &&
                  tp.decode_pool() != tp.batch_pool(),
              "distinct counts allocate separate decode and batch pools");
        tp.apply(2, false);
        check(tp.active_pool() == tp.decode_pool() && tp.active_threads() == 2, "apply(2, decode) attaches tp_decode_");
        tp.apply(4, true);
        check(tp.active_pool() == tp.batch_pool() && tp.active_threads() == 4, "apply(4, batch) switches to tp_batch_");
        check(tp.boundary_paused(), "switch leaves boundary paused");

        // Idle CPU check: 4-thread paused pool must not busy-spin.
        const double cpu0 = process_cpu_ms();
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
        const double cpu_idle_create = process_cpu_ms() - cpu0;
        check(cpu_idle_create < 30.0, "idle CPU after paused pool creation <30ms/150ms (got " +
                                          std::to_string(cpu_idle_create) + "ms)");

        // Execute a tiny CPU matmul graph under ScopedThreadpoolPause, then confirm idle 0% CPU after pause.
        ggml_init_params gp{ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 4096, nullptr, true};
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 16);
        ggml_tensor * c = ggml_mul_mat(ctx, a, b);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, c);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_be);
        check(buf != nullptr, "cpu compute test buffer allocated");
        if (buf) {
            std::vector<float> fa(64 * 64, 0.25f), fb(64 * 16, 0.5f);
            ggml_backend_tensor_set(a, fa.data(), 0, fa.size() * sizeof(float));
            ggml_backend_tensor_set(b, fb.data(), 0, fb.size() * sizeof(float));
            {
                ScopedThreadpoolPause pause_guard(tp);
                check(ggml_backend_graph_compute(cpu_be, gf) == GGML_STATUS_SUCCESS, "CPU graph compute with pool OK");
            }
            check(tp.boundary_paused(), "ScopedThreadpoolPause pauses on scope exit");
            const double cpu1 = process_cpu_ms();
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            const double cpu_idle_post = process_cpu_ms() - cpu1;
            check(cpu_idle_post < 30.0, "idle CPU after compute+pause <30ms/150ms (got " +
                                            std::to_string(cpu_idle_post) + "ms)");
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);

        // n_threads <= 1 fallback detaches pool cleanly.
        tp.apply(1, false);
        check(tp.active_pool() == nullptr && tp.active_threads() == 1, "n_threads=1 detaches pool");
    }

    // BUG 1 direct regression test: probe_adaptive_hardware restores decode threads when requested.
    g_recorded_threads.clear();
    (void) probe_adaptive_hardware(nullptr, nullptr, cpu_be, GGML_TYPE_Q4_0, false, 4, &record_n_threads, 2);
    check(g_recorded_threads.size() >= 2 && g_recorded_threads.front() == 4 && g_recorded_threads.back() == 2,
          "probe_adaptive_hardware sets probe threads (4) and restores decode threads (2)");

    tp.detach_backends();
    ggml_backend_free(cpu_be);
    tp.destroy();
}

void test_runner_abort_concurrency_migration_and_auto_threads(const NativeWeightModel & model) {
    const auto topo = platform::cpu_core_topology();
    auto make_cfg = [](int32_t nt, int32_t nb) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 64;
        cc.n_ubatch = 16;
        cc.n_threads = nt;
        cc.n_threads_batch = nb;
        cc.kv_offload = false;
        cc.paged_kv = false;
        cc.attn_dispatch = AttentionDispatch::Standard;
        return cc;
    };

    // 1. Decode/batch pool switch & cur_threads_ sync.
    std::unique_ptr<Qwen2Runner> r1;
    check(Qwen2Runner::create(model, make_cfg(2, 4), r1).ok() && r1, "r1 create OK");
    if (!r1) { return; }
    check(r1->cur_cpu_threads() == 2, "r1 initial cur_threads_ == 2");
    check(r1->cpu_threadpool().boundary_paused(), "r1 initial pool paused");
    if (r1->cpu_threadpool().available()) {
        check(r1->cpu_threadpool().active_pool() == r1->cpu_threadpool().decode_pool(), "r1 starts on tp_decode_");
        check(r1->cpu_threadpool().batch_pool() != nullptr, "r1 allocates distinct tp_batch_");
    }

    const std::vector<int32_t> prompt = {1, 5, 9, 13};
    check(r1->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), "r1 prefill OK");
    check(r1->cur_cpu_threads() == 4 && r1->cpu_threadpool().boundary_paused(), "r1 prefill ran at 4 and paused");
    if (r1->cpu_threadpool().available()) {
        check(r1->cpu_threadpool().active_pool() == r1->cpu_threadpool().batch_pool(), "r1 prefill used tp_batch_");
    }
    int32_t tok_ref = -1;
    check(r1->sample_greedy(-1, tok_ref).ok() && logits_all_finite(r1->logits_data(-1), r1->vocab_size()),
          "r1 prefill logits finite");
    check(r1->eval_tokens(&tok_ref, 1, 4, true).ok(), "r1 decode OK");
    check(r1->cur_cpu_threads() == 2 && r1->cpu_threadpool().boundary_paused(), "r1 decode switched to 2 and paused");
    if (r1->cpu_threadpool().available()) {
        check(r1->cpu_threadpool().active_pool() == r1->cpu_threadpool().decode_pool(), "r1 decode used tp_decode_");
    }

    // 2. Mid-eval abort leaves pool paused and reusable (no deadlock/hang).
    check(r1->reset().ok(), "r1 reset before abort test OK");
    AbortCounter ac{};
    ac.trip_at = 2;
    r1->set_abort_callback(&abort_after_n, &ac);
    const ExecResult ab = r1->eval_tokens(prompt.data(), prompt.size(), 0, true);
    check(ab.status == ExecStatus::Cancelled, "mid-eval abort returns Cancelled");
    check(r1->cpu_threadpool().boundary_paused(), "mid-eval abort leaves pool paused");
    r1->set_abort_callback(nullptr, nullptr);
    r1->reset_cancel();
    check(r1->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), "runner reusable after mid-eval abort");
    int32_t tok_post_abort = -1;
    check(r1->sample_greedy(-1, tok_post_abort).ok() && tok_post_abort == tok_ref,
          "post-abort greedy token matches clean reference");
    check(r1->cpu_threadpool().boundary_paused(), "post-abort eval leaves pool paused");

    // 3. Two-context concurrent execution.
    std::unique_ptr<Qwen2Runner> r2;
    check(Qwen2Runner::create(model, make_cfg(2, 4), r2).ok() && r2, "r2 create OK");
    if (r2) {
        check(r1->reset().ok(), "r1 reset for concurrency test OK");
        int32_t t1 = -1, t2 = -1;
        bool ok1 = false, ok2 = false;
        std::thread th1([&]() {
            ok1 = r1->eval_tokens(prompt.data(), prompt.size(), 0, true).ok() &&
                  r1->sample_greedy(-1, t1).ok();
        });
        std::thread th2([&]() {
            ok2 = r2->eval_tokens(prompt.data(), prompt.size(), 0, true).ok() &&
                  r2->sample_greedy(-1, t2).ok();
        });
        th1.join();
        th2.join();
        check(ok1 && ok2 && t1 == tok_ref && t2 == tok_ref, "2-context concurrent eval deterministic");
        check(r1->owner_violations() == 0 && r2->owner_violations() == 0, "zero owner violations");
        check(r1->cpu_threadpool().boundary_paused() && r2->cpu_threadpool().boundary_paused(),
              "both concurrent context pools paused");
    }

    // 4. Cross-thread context migration: create on A, eval on B, destroy on C.
    std::unique_ptr<Qwen2Runner> r3;
    std::thread th_a([&]() {
        check(Qwen2Runner::create(model, make_cfg(2, 4), r3).ok() && r3, "r3 create on thread A OK");
        if (r3) { check(r3->cpu_threadpool().boundary_paused(), "r3 paused immediately on thread A"); }
    });
    th_a.join();
    std::thread th_b([&]() {
        int32_t t3 = -1;
        const bool ok3 = r3 && r3->eval_tokens(prompt.data(), prompt.size(), 0, true).ok() &&
                         r3->sample_greedy(-1, t3).ok() &&
                         r3->eval_tokens(&t3, 1, 4, true).ok();
        check(ok3 && t3 == tok_ref, "r3 eval migrated to thread B OK");
        if (r3) { check(r3->cpu_threadpool().boundary_paused(), "r3 paused after thread B eval"); }
    });
    th_b.join();
    std::thread th_c([&]() { r3.reset(); });
    th_c.join();
    check(r3 == nullptr, "r3 destroyed on thread C OK");

    // 5. Auto thread resolution when caller passes <= 0.
    std::unique_ptr<Qwen2Runner> r_auto;
    check(Qwen2Runner::create(model, make_cfg(0, 0), r_auto).ok() && r_auto, "r_auto create(0,0) OK");
    if (r_auto) {
        const auto st = r_auto->stats();
        check(st.resolved_n_threads >= 1 && st.resolved_n_threads <= topo.logical_cores,
              "auto decode threads within [1, logical]");
        check(st.resolved_n_threads_batch >= 1 && st.resolved_n_threads_batch <= topo.logical_cores,
              "auto batch threads within [1, logical]");
        check(std::string(st.thread_policy_reason) != "explicit",
              "auto thread policy executed (reason=" + std::string(st.thread_policy_reason) + ")");
        check(r_auto->cur_cpu_threads() == st.resolved_n_threads,
              "cur_cpu_threads matches resolved_n_threads");
    }
}

void test_c_abi_auto_threads_optional(const std::string & model_path, const char * exe_path, const char * arg_lib) {
    std::vector<std::string> cands;
    if (arg_lib && arg_lib[0]) { cands.emplace_back(arg_lib); }
    if (exe_path) {
        const auto dir = std::filesystem::path(exe_path).parent_path();
#if defined(_WIN32)
        cands.push_back((dir / "zwaan_native_engine.dll").string());
        cands.push_back((dir / "out" / "zwaan_native_engine.dll").string());
#elif defined(__APPLE__)
        cands.push_back((dir / "libzwaan_native_engine.dylib").string());
        cands.push_back((dir / "out" / "libzwaan_native_engine.dylib").string());
#else
        cands.push_back((dir / "libzwaan_native_engine.so").string());
        cands.push_back((dir / "out" / "libzwaan_native_engine.so").string());
#endif
    }
    std::string found;
    for (const auto & c : cands) {
        if (std::filesystem::exists(c)) { found = c; break; }
    }
    if (found.empty()) {
        std::printf("INFO skipping optional C ABI dlopen check (libzwaan_native_engine not found beside binary)\n");
        return;
    }
#if defined(_WIN32)
    HMODULE h = LoadLibraryA(found.c_str());
    auto sym = [&](const char * n) -> void * { return reinterpret_cast<void *>(GetProcAddress(h, n)); };
#else
    void * h = dlopen(found.c_str(), RTLD_NOW | RTLD_LOCAL);
    auto sym = [&](const char * n) -> void * { return dlsym(h, n); };
#endif
    check(h != nullptr, "dlopen zwaan_native_engine OK");
    if (!h) { return; }

    auto eng_def = reinterpret_cast<zwaan_engine_params_t (*)()>(sym("zwaan_engine_default_params"));
    auto eng_new = reinterpret_cast<zwaan_status_t (*)(const zwaan_engine_params_t *, zwaan_engine_t **)>(sym("zwaan_engine_create"));
    auto eng_del = reinterpret_cast<void (*)(zwaan_engine_t *)>(sym("zwaan_engine_free"));
    auto mod_def = reinterpret_cast<zwaan_model_params_t (*)()>(sym("zwaan_model_default_params"));
    auto mod_new = reinterpret_cast<zwaan_status_t (*)(zwaan_engine_t *, const char *, const zwaan_model_params_t *, zwaan_model_t **)>(sym("zwaan_model_load"));
    auto mod_del = reinterpret_cast<void (*)(zwaan_model_t *)>(sym("zwaan_model_free"));
    auto ctx_def = reinterpret_cast<zwaan_context_params_t (*)()>(sym("zwaan_context_default_params"));
    auto ctx_new = reinterpret_cast<zwaan_status_t (*)(zwaan_model_t *, const zwaan_context_params_t *, zwaan_context_t **)>(sym("zwaan_context_create"));
    auto ctx_del = reinterpret_cast<void (*)(zwaan_context_t *)>(sym("zwaan_context_free"));
    auto eval_pp = reinterpret_cast<zwaan_status_t (*)(zwaan_context_t *, zwaan_seq_id_t, const zwaan_token_t *, size_t, zwaan_pos_t, bool)>(sym("zwaan_eval_prefill"));
    auto last_err = reinterpret_cast<const char * (*)()>(sym("zwaan_last_error_message"));
    check(eng_def && eng_new && eng_del && mod_def && mod_new && mod_del && ctx_def && ctx_new && ctx_del && eval_pp,
          "C ABI symbols resolved");
    if (eng_def && eng_new && eng_del && mod_def && mod_new && mod_del && ctx_def && ctx_new && ctx_del && eval_pp) {
        const zwaan_context_params_t def_cp = ctx_def();
        check(def_cp.n_threads == 4 && def_cp.n_threads_batch == 4, "default C ABI thread contract preserved (4/4)");
        zwaan_engine_t * eng = nullptr;
        zwaan_model_t * mod = nullptr;
        const zwaan_engine_params_t ep = eng_def();
        zwaan_model_params_t mp = mod_def();
        mp.n_gpu_layers = 0;
        check(eng_new(&ep, &eng) == ZWAAN_STATUS_OK && eng, "C ABI engine create OK");
        const zwaan_status_t mst = eng ? mod_new(eng, model_path.c_str(), &mp, &mod) : ZWAAN_STATUS_INVALID_HANDLE;
        check(mst == ZWAAN_STATUS_OK && mod,
              std::string("C ABI model load OK: ") + (last_err ? last_err() : ""));
        if (mod) {
            for (int pair_idx = 0; pair_idx < 2; ++pair_idx) {
                zwaan_context_params_t cp = ctx_def();
                cp.n_ctx = 64; cp.n_ubatch = 16; cp.kv_offload = false; cp.flash_attn = false;
                cp.n_threads       = (pair_idx == 0) ? 0 : -1;
                cp.n_threads_batch = (pair_idx == 0) ? 0 : -2;
                zwaan_context_t * ctx = nullptr;
                const zwaan_token_t tok[2] = {1, 5};
                check(ctx_new(mod, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "C ABI context_create accepts <=0 threads");
                if (ctx) {
                    check(eval_pp(ctx, 0, tok, 2, 0, true) == ZWAAN_STATUS_OK, "C ABI eval_prefill OK with <=0 threads");
                    ctx_del(ctx);
                }
            }
            mod_del(mod);
        }
        if (eng) { eng_del(eng); }
    }
#if defined(_WIN32)
    FreeLibrary(h);
#else
    dlclose(h);
#endif
}

} // namespace

int main(int argc, char ** argv) {
    ensure_ggml_backends_loaded();
    test_env_and_params();
    test_pool_lifecycle_idle_and_probe_sync();

    const std::string tmp_dir = (std::filesystem::temp_directory_path() /
                                 ("zwaan_z67_tp_test_" + std::to_string(
#if defined(_WIN32)
                                     GetCurrentProcessId()
#else
                                     getpid()
#endif
                                 ))).string();
    std::filesystem::create_directories(tmp_dir);
    const std::string model_path = write_tiny_moe_gguf(tmp_dir);

    {
        WeightMaterializeOptions wopt{};
        wopt.n_gpu_layers = 0;
        wopt.gpu_device = nullptr;
        wopt.use_mmap = true;
        std::unique_ptr<NativeWeightModel> model;
        const auto wres = NativeWeightModel::load(model_path, wopt, model);
        check(wres.ok && model, "load tiny MoE fixture: " + wres.error);
        if (model) {
            test_runner_abort_concurrency_migration_and_auto_threads(*model);
        }
    }

    const std::string dense_path = write_tiny_dense_gguf(tmp_dir);
    test_c_abi_auto_threads_optional(dense_path, argc > 0 ? argv[0] : nullptr, argc > 1 ? argv[1] : nullptr);

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("SUMMARY pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
