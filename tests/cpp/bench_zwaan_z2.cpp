// Zwaan Z2.6 — Nootxlm-Aligned Reproducible Benchmark (Contiguous Oracle vs Paged KV).
// Measures alternating baseline/candidate order across multiple trials (median, min, max),
// identical model/prompt hashes, warmup before timing, separated TTFT metrics (cold seq0 prefill,
// fork overhead, total time until all sequences have first token), and separated memory metrics
// (logical KV bytes, live block occupancy, reserved slab + rot bytes, compute workspace,
// idle-relative device VRAM delta, and process RSS delta).
// NOTE: Process restart is NOT reboot-cold; static multi-sequence eval_batch is NOT continuous batching.

#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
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

uint64_t now_us() {
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

uint64_t read_rss_bytes() {
    std::ifstream f("/proc/self/statm");
    uint64_t sz = 0, res = 0;
    if (f >> sz >> res) { return res * 4096ULL; }
    return 0;
}

std::string read_thermal() {
    std::ifstream f("/sys/class/thermal/thermal_zone0/temp");
    int t = -1;
    if (f >> t) { return std::to_string(t / 1000.0) + "C"; }
    return "unknown";
}

void get_vram(ggml_backend_dev_t dev, uint64_t & free_b, uint64_t & total_b) {
    free_b = 0; total_b = 0;
    if (!dev) { return; }
    size_t f = 0, t = 0;
    ggml_backend_dev_memory(dev, &f, &t);
    free_b = f; total_b = t;
}

std::vector<int32_t> make_prompt(const ZwaanTokenizer & tok, size_t n_tok) {
    const std::string base =
        "Zwaan inference benchmark text covering European geography, science, and engineering. "
        "Paris is the capital of France. Berlin is the capital of Germany. Rome is the capital of Italy. "
        "Water boils at one hundred degrees Celsius at sea level. Light travels fast in vacuum. ";
    std::string s;
    while (s.size() < n_tok * 7 + 128) { s += base; }
    auto ids = tok.encode(s, true, false);
    if (ids.size() > n_tok) { ids.resize(n_tok); }
    return ids;
}

uint64_t fnv64_i32(const std::vector<int32_t> & v) {
    uint64_t h = 14695981039346656037ULL;
    for (int32_t x : v) {
        for (int i = 0; i < 4; ++i) {
            h ^= static_cast<uint64_t>((x >> (i * 8)) & 0xFF);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

double median_val(std::vector<double> v) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct BenchRow {
    std::string name;
    bool paged = false;
    uint32_t block_size = 0;
    int32_t prompt_len = 0;
    int32_t shared_len = 0;
    int32_t decode_len = 0;
    int32_t n_seq = 1;
    double ttft_all_ms = 0.0;
    double ttft_all_min_ms = 0.0;
    double ttft_all_max_ms = 0.0;
    double seq0_prefill_ms = 0.0;
    double fork_overhead_ms = 0.0;
    double warm_reuse_first_tok_ms = 0.0;
    double agg_decode_tps = 0.0;
    double agg_decode_min_tps = 0.0;
    double agg_decode_max_tps = 0.0;
    double rss_delta_mib = 0.0;
    double vram_delta_mib = 0.0;
    uint64_t logical_kv_bytes = 0;
    uint64_t live_kv_bytes = 0;
    uint64_t reserved_kv_bytes = 0;
    uint64_t ws_gpu_bytes = 0;
    uint64_t ws_cpu_bytes = 0;
    uint64_t prefix_hits = 0;
    uint64_t cow_copies = 0;
    uint64_t out_hash = 0;
    uint64_t prompt_hash = 0;
    int trials = 0;
    std::string status = "PASS";
};

BenchRow run_single_trial(
        const NativeWeightModel & model,
        ggml_backend_dev_t gpu_dev,
        const std::vector<int32_t> & prompt,
        bool use_gpu,
        bool paged,
        uint32_t block_size,
        int32_t prompt_len,
        int32_t shared_len,
        int32_t decode_len,
        int32_t n_seq,
        const std::string & name) {
    BenchRow row{};
    row.name = name;
    row.paged = paged;
    row.block_size = block_size;
    row.prompt_len = prompt_len;
    row.shared_len = shared_len;
    row.decode_len = decode_len;
    row.n_seq = n_seq;
    row.prompt_hash = fnv64_i32(prompt);
    row.trials = 1;

    const int32_t per_seq = prompt_len + decode_len + 16;
    const int32_t suffix_len = prompt_len - shared_len;
    const int32_t n_ctx = (shared_len > 0 && paged && n_seq > 1)
        ? shared_len + n_seq * (suffix_len + decode_len + 32)
        : n_seq * per_seq;
    const int32_t cap_ctx = std::max<int32_t>(512, n_ctx);

    uint64_t vf0 = 0, vt0 = 0;
    get_vram(gpu_dev, vf0, vt0);
    const uint64_t rss0 = read_rss_bytes();

    Qwen2ContextConfig cfg{};
    cfg.n_ctx = cap_ctx;
    cfg.n_ubatch = std::min<int32_t>(512, cap_ctx);
    cfg.n_seq_max = std::max<int32_t>(1, n_seq);
    cfg.n_threads = default_test_threads();
    cfg.n_threads_batch = cfg.n_threads;
    cfg.kv_type_k = GGML_TYPE_F16;
    cfg.kv_type_v = GGML_TYPE_F16;
    cfg.kv_offload = use_gpu;
    cfg.paged_kv = paged;
    const uint32_t bs = std::max<uint32_t>(1u, block_size);
    cfg.paged_block_size = bs;
    const int32_t cap_aligned = (use_gpu ? (((cap_ctx + 255) / 256) * 256) : cap_ctx);
    const uint32_t blks = static_cast<uint32_t>((cap_aligned + static_cast<int32_t>(bs) - 1) / static_cast<int32_t>(bs));
    cfg.paged_gpu_blocks = use_gpu ? blks : 0u;
    cfg.paged_host_blocks = use_gpu ? 8u : blks;

    std::unique_ptr<Qwen2Runner> r;
    auto cr = Qwen2Runner::create(model, cfg, r);
    if (!cr.ok()) {
        row.status = (cr.status == ExecStatus::OutOfMemory) ? "OOM_SKIP" : ("ERR:" + cr.error);
        return row;
    }

    for (int32_t s = 1; s < n_seq; ++s) {
        int32_t id = -1;
        if (!r->seq_create(s, id).ok()) { row.status = "ERR:seq_create"; return row; }
    }

    std::vector<int32_t> cur_toks(static_cast<size_t>(n_seq), -1);
    std::vector<int32_t> cur_pos(static_cast<size_t>(n_seq), prompt_len);

    const uint64_t t0 = now_us();
    uint64_t t_seq0 = t0;
    uint64_t fork_us = 0;
    uint64_t warm_reuse_us = 0;

    if (shared_len > 0 && paged && n_seq > 1 && shared_len == prompt_len) {
        // Full shared prefix: evaluate once, fork across remaining sequences.
        auto rp = r->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true);
        if (!rp.ok()) { row.status = "ERR:" + rp.error; return row; }
        int32_t t_first = -1;
        r->sample_greedy(-1, t_first);
        cur_toks[0] = t_first;
        t_seq0 = now_us();
        const uint64_t tf0 = now_us();
        for (int32_t s = 1; s < n_seq; ++s) {
            int32_t reused = 0;
            if (!r->seq_fork_prefix(0, s, prompt_len, reused).ok()) {
                row.status = "ERR:fork"; return row;
            }
            cur_toks[static_cast<size_t>(s)] = t_first;
        }
        fork_us = now_us() - tf0;
        warm_reuse_us = fork_us / static_cast<uint64_t>(n_seq - 1);
    } else if (shared_len > 0 && paged && n_seq > 1 && shared_len < prompt_len) {
        // Partial shared prefix: prefill shared prefix once, fork, then prefill unique suffixes.
        auto rp0 = r->eval_seq_tokens(0, prompt.data(), static_cast<size_t>(shared_len), 0, false);
        if (!rp0.ok()) { row.status = "ERR:" + rp0.error; return row; }
        t_seq0 = now_us();
        const uint64_t tf0 = now_us();
        for (int32_t s = 1; s < n_seq; ++s) {
            int32_t reused = 0;
            if (!r->seq_fork_prefix(0, s, shared_len, reused).ok()) {
                row.status = "ERR:partial_fork"; return row;
            }
        }
        fork_us = now_us() - tf0;
        const uint64_t tw0 = now_us();
        for (int32_t s = 0; s < n_seq; ++s) {
            std::vector<int32_t> suf(prompt.begin() + shared_len, prompt.end());
            if (s > 0 && !suf.empty()) { suf.back() = (suf.back() + s) % r->vocab_size(); }
            auto rs = r->eval_seq_tokens(s, suf.data(), suf.size(), shared_len, true);
            if (!rs.ok()) { row.status = "ERR:" + rs.error; return row; }
            r->sample_greedy(-1, cur_toks[static_cast<size_t>(s)]);
        }
        warm_reuse_us = (now_us() - tw0) / static_cast<uint64_t>(n_seq);
    } else {
        for (int32_t s = 0; s < n_seq; ++s) {
            std::vector<int32_t> sp = prompt;
            if (shared_len < prompt_len && s > 0 && !sp.empty()) {
                sp.back() = (sp.back() + s) % r->vocab_size();
            }
            auto rp = r->eval_seq_tokens(s, sp.data(), sp.size(), 0, true);
            if (!rp.ok()) { row.status = (rp.status == ExecStatus::OutOfMemory ? "OOM_SKIP" : "ERR:" + rp.error); return row; }
            r->sample_greedy(-1, cur_toks[static_cast<size_t>(s)]);
            if (s == 0) { t_seq0 = now_us(); }
        }
    }
    const uint64_t t_prefill = now_us();
    row.ttft_all_ms = (t_prefill - t0) / 1000.0;
    row.seq0_prefill_ms = (t_seq0 - t0) / 1000.0;
    row.fork_overhead_ms = fork_us / 1000.0;
    row.warm_reuse_first_tok_ms = warm_reuse_us / 1000.0;

    std::vector<int32_t> gen_log = cur_toks;
    std::vector<int32_t> sids(static_cast<size_t>(n_seq));
    std::vector<uint8_t> mask(static_cast<size_t>(n_seq), 1u);
    for (int32_t s = 0; s < n_seq; ++s) { sids[static_cast<size_t>(s)] = s; }

    const uint64_t td0 = now_us();
    for (int32_t step = 0; step < decode_len; ++step) {
        auto rb = r->eval_batch(cur_toks.data(), cur_pos.data(), sids.data(), mask.data(), static_cast<size_t>(n_seq));
        if (!rb.ok()) { row.status = (rb.status == ExecStatus::OutOfMemory ? "OOM_SKIP" : "ERR:" + rb.error); return row; }
        for (int32_t s = 0; s < n_seq; ++s) {
            int32_t nt = -1;
            r->sample_greedy(s, nt);
            cur_toks[static_cast<size_t>(s)] = nt;
            cur_pos[static_cast<size_t>(s)] += 1;
            gen_log.push_back(nt);
        }
    }
    const uint64_t td1 = now_us();
    const double dec_s = std::max(1e-6, (td1 - td0) / 1e6);
    row.agg_decode_tps = (static_cast<double>(decode_len) * n_seq) / dec_s;
    row.out_hash = fnv64_i32(gen_log);

    uint64_t vf1 = 0, vt1 = 0;
    get_vram(gpu_dev, vf1, vt1);
    const uint64_t rss1 = read_rss_bytes();
    row.vram_delta_mib = (vf0 > vf1) ? static_cast<double>(vf0 - vf1) / (1024.0 * 1024.0) : 0.0;
    row.rss_delta_mib = (rss1 > rss0) ? static_cast<double>(rss1 - rss0) / (1024.0 * 1024.0) : 0.0;

    const auto rs = r->stats();
    row.ws_gpu_bytes = rs.compute_workspace_gpu;
    row.ws_cpu_bytes = rs.compute_workspace_cpu;
    if (paged) {
        const auto pst = r->paged_kv_cache().stats();
        row.logical_kv_bytes = pst.logical_kv_bytes;
        row.live_kv_bytes = pst.physical_kv_bytes_used;
        row.reserved_kv_bytes = pst.gpu_bytes_total + pst.host_bytes_total;
        row.prefix_hits = pst.prefix_hits;
        row.cow_copies = pst.cow_copies;
    } else {
        const uint64_t row_all = static_cast<uint64_t>(r->kv_cache().kv_size_padded() > 0 ? (r->kv_cache().total_bytes() / static_cast<uint64_t>(r->kv_cache().kv_size_padded())) : 0);
        row.logical_kv_bytes = static_cast<uint64_t>(r->kv_n_used()) * row_all;
        row.live_kv_bytes = row.logical_kv_bytes;
        row.reserved_kv_bytes = r->kv_cache().total_bytes();
    }
    return row;
}

BenchRow run_multi_trial(
        const NativeWeightModel & model,
        ggml_backend_dev_t gpu_dev,
        const std::vector<int32_t> & prompt,
        bool use_gpu,
        bool paged,
        uint32_t block_size,
        int32_t prompt_len,
        int32_t shared_len,
        int32_t decode_len,
        int32_t n_seq,
        int trials,
        const std::string & name) {
    std::vector<double> ttfts, seq0s, forks, warms, decs, vrams, rsss;
    BenchRow last{};
    for (int t = 0; t < trials; ++t) {
        last = run_single_trial(model, gpu_dev, prompt, use_gpu, paged, block_size, prompt_len, shared_len, decode_len, n_seq, name);
        if (last.status != "PASS") { return last; }
        ttfts.push_back(last.ttft_all_ms);
        seq0s.push_back(last.seq0_prefill_ms);
        forks.push_back(last.fork_overhead_ms);
        warms.push_back(last.warm_reuse_first_tok_ms);
        decs.push_back(last.agg_decode_tps);
        vrams.push_back(last.vram_delta_mib);
        rsss.push_back(last.rss_delta_mib);
    }
    last.trials = trials;
    last.ttft_all_ms = median_val(ttfts);
    last.ttft_all_min_ms = *std::min_element(ttfts.begin(), ttfts.end());
    last.ttft_all_max_ms = *std::max_element(ttfts.begin(), ttfts.end());
    last.seq0_prefill_ms = median_val(seq0s);
    last.fork_overhead_ms = median_val(forks);
    last.warm_reuse_first_tok_ms = median_val(warms);
    last.agg_decode_tps = median_val(decs);
    last.agg_decode_min_tps = *std::min_element(decs.begin(), decs.end());
    last.agg_decode_max_tps = *std::max_element(decs.begin(), decs.end());
    last.vram_delta_mib = median_val(vrams);
    last.rss_delta_mib = median_val(rsss);
    return last;
}

} // namespace

int main(int argc, char ** argv) {
    const char * model_path = argc > 1 ? argv[1] : "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf";
    const char * out_json   = argc > 2 ? argv[2] : "";
    bool force_cpu = false;
    int trials = 3;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) { force_cpu = true; }
        else if (std::strcmp(argv[i], "--trials") == 0 && i + 1 < argc) { trials = std::max(1, std::atoi(argv[++i])); }
    }
    const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN");
    ggml_backend_load_all_from_path((ggml_dir && ggml_dir[0]) ? ggml_dir : "/tmp/z2-ggml-bin");
    ensure_ggml_backends_loaded();

    ggml_backend_dev_t gpu_dev = nullptr;
    if (!force_cpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto d = ggml_backend_dev_get(i);
            auto t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_dev = d; break;
            }
        }
    }
    const bool use_gpu = (gpu_dev != nullptr);
    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = use_gpu ? 999 : 0;
    wopt.gpu_device = gpu_dev;
    wopt.use_mmap = true;
    std::unique_ptr<NativeWeightModel> model;
    auto wr = NativeWeightModel::load(model_path, wopt, model);
    if (!wr.ok) { std::fprintf(stderr, "load failed: %s\n", wr.error.c_str()); return 1; }
    std::unique_ptr<ZwaanTokenizer> tok;
    ZwaanTokenizer::load(model->gguf(), tok);

    // One-time untimed warmup to eliminate cuBLAS/VMM initialization skew from row 0.
    {
        auto wp = make_prompt(*tok, 64);
        (void)run_single_trial(*model, gpu_dev, wp, use_gpu, false, 0, 64, 0, 4, 1, "warmup");
        (void)run_single_trial(*model, gpu_dev, wp, use_gpu, true, 16, 64, 0, 4, 1, "warmup_p");
    }

    const std::string th_start = read_thermal();
    std::printf("thermal_start=%s gpu=%s trials=%d\n", th_start.c_str(), use_gpu ? ggml_backend_dev_description(gpu_dev) : "cpu", trials);
    std::vector<BenchRow> rows;

    auto add_pair = [&](int32_t p, int32_t sh, int32_t d, int32_t s, uint32_t bs, const char * tag) {
        auto prompt = make_prompt(*tok, static_cast<size_t>(p));
        if ((rows.size() / 2) % 2 == 0) {
            rows.push_back(run_multi_trial(*model, gpu_dev, prompt, use_gpu, false, 0,  p, sh, d, s, trials, std::string(tag) + "_cont"));
            rows.push_back(run_multi_trial(*model, gpu_dev, prompt, use_gpu, true,  bs, p, sh, d, s, trials, std::string(tag) + "_paged_B" + std::to_string(bs)));
        } else {
            rows.push_back(run_multi_trial(*model, gpu_dev, prompt, use_gpu, true,  bs, p, sh, d, s, trials, std::string(tag) + "_paged_B" + std::to_string(bs)));
            rows.push_back(run_multi_trial(*model, gpu_dev, prompt, use_gpu, false, 0,  p, sh, d, s, trials, std::string(tag) + "_cont"));
        }
    };

    add_pair(200,  0,   32, 1, 16, "p200_s1");
    add_pair(2000, 0,   32, 1, 16, "p2000_s1");
    add_pair(8000, 0,   16, 1, 16, "p8000_s1");
    add_pair(200,  0,   32, 2, 16, "p200_s2_div");
    add_pair(200,  0,   32, 4, 16, "p200_s4_div");
    add_pair(200,  100, 32, 4, 16, "p200_s4_partial50");
    add_pair(200,  200, 32, 4, 16, "p200_s4_shared");
    add_pair(200,  200, 32, 8, 16, "p200_s8_shared");

    std::ostringstream js;
    js << "{\n  \"gpu\": \"" << (use_gpu ? ggml_backend_dev_description(gpu_dev) : "cpu")
       << "\",\n  \"trials\": " << trials
       << ",\n  \"thermal_start\": \"" << th_start
       << "\",\n  \"thermal_end\": \"" << read_thermal()
       << "\",\n  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto & r = rows[i];
        std::printf("[BENCH] %-28s %-6s ttft=%7.2fms[%.1f..%.1f] fork=%5.2fms dec=%7.1f[%.1f..%.1f] vram=%5.1fMiB rss=%5.1fMiB resv=%5.2fMiB live=%5.2fMiB log=%5.2fMiB ws_g=%5.1fMiB hits=%llu cow=%llu h=%016llx\n",
                    r.name.c_str(), r.status.c_str(), r.ttft_all_ms, r.ttft_all_min_ms, r.ttft_all_max_ms,
                    r.fork_overhead_ms, r.agg_decode_tps, r.agg_decode_min_tps, r.agg_decode_max_tps,
                    r.vram_delta_mib, r.rss_delta_mib,
                    r.reserved_kv_bytes / 1048576.0, r.live_kv_bytes / 1048576.0, r.logical_kv_bytes / 1048576.0,
                    r.ws_gpu_bytes / 1048576.0,
                    static_cast<unsigned long long>(r.prefix_hits),
                    static_cast<unsigned long long>(r.cow_copies),
                    static_cast<unsigned long long>(r.out_hash));
        js << "    {\"name\":\"" << r.name << "\",\"paged\":" << (r.paged ? "true" : "false")
           << ",\"block_size\":" << r.block_size << ",\"prompt_len\":" << r.prompt_len
           << ",\"shared_len\":" << r.shared_len << ",\"decode_len\":" << r.decode_len
           << ",\"n_seq\":" << r.n_seq << ",\"trials\":" << r.trials
           << ",\"prompt_hash\":\"" << r.prompt_hash << "\""
           << ",\"ttft_all_ms\":" << r.ttft_all_ms
           << ",\"ttft_all_min_ms\":" << r.ttft_all_min_ms
           << ",\"ttft_all_max_ms\":" << r.ttft_all_max_ms
           << ",\"seq0_prefill_ms\":" << r.seq0_prefill_ms
           << ",\"fork_overhead_ms\":" << r.fork_overhead_ms
           << ",\"warm_reuse_first_tok_ms\":" << r.warm_reuse_first_tok_ms
           << ",\"agg_decode_tps\":" << r.agg_decode_tps
           << ",\"agg_decode_min_tps\":" << r.agg_decode_min_tps
           << ",\"agg_decode_max_tps\":" << r.agg_decode_max_tps
           << ",\"vram_delta_mib\":" << r.vram_delta_mib
           << ",\"rss_delta_mib\":" << r.rss_delta_mib
           << ",\"logical_kv_bytes\":" << r.logical_kv_bytes
           << ",\"live_kv_bytes\":" << r.live_kv_bytes
           << ",\"reserved_kv_bytes\":" << r.reserved_kv_bytes
           << ",\"ws_gpu_bytes\":" << r.ws_gpu_bytes
           << ",\"ws_cpu_bytes\":" << r.ws_cpu_bytes
           << ",\"prefix_hits\":" << r.prefix_hits
           << ",\"cow_copies\":" << r.cow_copies
           << ",\"out_hash\":\"" << r.out_hash << "\",\"status\":\"" << r.status << "\"}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (out_json && out_json[0]) {
        std::ofstream ofs(out_json);
        ofs << js.str();
    }
    return 0;
}
