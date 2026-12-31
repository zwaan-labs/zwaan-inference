// Zwaan Z5/Z6.1/Z6.2 Native Benchmark & Critical-Path Attribution Harness.
// Zero libllama dependency. Keeps profiling flags strictly separate from clean timing runs.

#include "zwaan_arch_desc.h"
#include "zwaan_moe_streamer.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_residency.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"
#include "z5_bench_telemetry.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace zwaan::native;

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0, Clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

uint64_t read_proc_kib(const char * path, const char * key) {
    std::ifstream f(path);
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, klen, key) == 0) {
            uint64_t val = 0;
            std::sscanf(line.c_str() + klen, " %llu", reinterpret_cast<unsigned long long *>(&val));
            return val;
        }
    }
    return 0;
}

double read_swap_used_mib() {
    const uint64_t tot = read_proc_kib("/proc/meminfo", "SwapTotal:");
    const uint64_t free = read_proc_kib("/proc/meminfo", "SwapFree:");
    return tot > free ? static_cast<double>(tot - free) / 1024.0 : 0.0;
}

double pct_sorted(const std::vector<double> & v, double p) {
    if (v.empty()) { return 0.0; }
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const double idx = (p / 100.0) * static_cast<double>(s.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, s.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return s[lo] * (1.0 - frac) + s[hi] * frac;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') { out += "\\n"; }
        else { out.push_back(c); }
    }
    return out;
}

void query_gpu_mem_mib(double & free_mib, double & total_mib, std::string & gpu_name) {
    free_mib = total_mib = 0.0;
    gpu_name = "none";
    ensure_ggml_backends_loaded();
    const size_t n = ggml_backend_dev_count();
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (!d) { continue; }
        const auto dt = ggml_backend_dev_type(d);
        if (dt == GGML_BACKEND_DEVICE_TYPE_GPU || dt == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(d, &f, &t);
            free_mib = static_cast<double>(f) / (1024.0 * 1024.0);
            total_mib = static_cast<double>(t) / (1024.0 * 1024.0);
            const char * desc = ggml_backend_dev_description(d);
            gpu_name = desc ? desc : ggml_backend_dev_name(d);
            return;
        }
    }
}

void probe_pcie_bw(std::ostream & os) {
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU)) {
            gpu_dev = d;
            break;
        }
    }
    if (!gpu_dev) {
        os << "{\"probe\":\"pcie_bw\",\"error\":\"no_gpu\"}\n";
        return;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(gpu_dev, nullptr);
    const size_t bytes = 128ULL * 1024ULL * 1024ULL;
    const int iters = 8;

    // Device buffer
    ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(gpu_dev);
    ggml_backend_buffer_t dev_buf = ggml_backend_buft_alloc_buffer(dev_buft, bytes);
    ggml_init_params gp{ggml_tensor_overhead() * 4, nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    ggml_tensor * dt = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(bytes));
    ggml_backend_tensor_alloc(dev_buf, dt, ggml_backend_buffer_get_base(dev_buf));

    // Pinned host buffer
    ggml_backend_buffer_type_t pin_buft = ggml_backend_dev_host_buffer_type(gpu_dev);
    ggml_backend_buffer_t pin_buf = pin_buft ? ggml_backend_buft_alloc_buffer(pin_buft, bytes) : nullptr;
    uint8_t * pin_ptr = pin_buf ? static_cast<uint8_t *>(ggml_backend_buffer_get_base(pin_buf)) : nullptr;
    if (pin_ptr) { std::memset(pin_ptr, 0x5A, bytes); }

    std::vector<uint8_t> pageable(bytes, 0x3C);

    auto measure_h2d = [&](uint8_t * src, bool async_xfer) -> double {
        ggml_backend_tensor_set(dt, src, 0, bytes);
        ggml_backend_synchronize(gpu);
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            if (async_xfer) { ggml_backend_tensor_set_async(gpu, dt, src, 0, bytes); }
            else            { ggml_backend_tensor_set(dt, src, 0, bytes); }
        }
        ggml_backend_synchronize(gpu);
        const double s = ms_since(t0, Clock::now()) / 1000.0;
        return (static_cast<double>(bytes) * iters) / 1e9 / std::max(s, 1e-6);
    };
    auto measure_d2h = [&](uint8_t * dst, bool async_xfer) -> double {
        ggml_backend_tensor_get(dt, dst, 0, bytes);
        ggml_backend_synchronize(gpu);
        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            if (async_xfer) { ggml_backend_tensor_get_async(gpu, dt, dst, 0, bytes); }
            else            { ggml_backend_tensor_get(dt, dst, 0, bytes); }
        }
        ggml_backend_synchronize(gpu);
        const double s = ms_since(t0, Clock::now()) / 1000.0;
        return (static_cast<double>(bytes) * iters) / 1e9 / std::max(s, 1e-6);
    };

    const double h2d_pin = pin_ptr ? measure_h2d(pin_ptr, true) : 0.0;
    const double d2h_pin = pin_ptr ? measure_d2h(pin_ptr, true) : 0.0;
    const double h2d_page = measure_h2d(pageable.data(), false);
    const double d2h_page = measure_d2h(pageable.data(), false);

    os << "{\"probe\":\"pcie_bw\",\"size_mib\":128,\"iters\":" << iters
       << ",\"h2d_pinned_gbs\":" << h2d_pin
       << ",\"d2h_pinned_gbs\":" << d2h_pin
       << ",\"h2d_pageable_gbs\":" << h2d_page
       << ",\"d2h_pageable_gbs\":" << d2h_page << "}\n";

    if (pin_buf) { ggml_backend_buffer_free(pin_buf); }
    ggml_backend_buffer_free(dev_buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
}

struct Options {
    std::string model;
    std::string mode = "gpu"; // cpu|gpu|moe-cpu|moe-stream|moe-mixed
    std::string tag = "baseline";
    std::string kv = "f16";
    std::string attn = "auto"; // auto|fa|std
    std::string op_offload = "env"; // env|auto|0|1|off|on
    std::string json_out;
    int32_t ngl = 99;
    int32_t n_ctx = 512;
    int32_t n_pp = 64;
    int32_t n_gen = 32;
    int32_t threads = 4;
    int32_t threads_batch = 8;
    int32_t trials = 3;
    int32_t ring_mib = 512;
    int32_t pin_mib = 512;
    int32_t ring_slots = 2;
    bool probe_bw = false;
    bool warmup = true;
    bool no_prefetch = false;
    bool profile_routing = false;
    bool routing_ring = false;
    bool phase_timers = false;
    int32_t ring_cap = 4096;
    std::string export_trace;
    bool print_prompt_ids = false;
    bool offload_tok_embd = false;
    bool paged_kv = false;
    int32_t vram_budget_mib = 0;
    std::string model_sha256;
    std::string expert_cache_mode = "off"; // off|static|lfu
    std::string expert_profile;
    std::string expert_cache_fp;
    int32_t expert_cache_slots = 0;
    int32_t expert_cache_overlap = 0;
    int32_t expert_cache_cooldown = 8;
    int32_t expert_cache_max_promos = -1; // -1 = measurement-driven adaptive auto mode; >=0 = explicit override
    double expert_cache_hyst = 1.15;
    double expert_cache_decay = 0.995;
    bool expert_cache_cold = false;
    int32_t fair_rr = 1;
    int32_t meta_ctrl = 0;
    std::string prompt_file;
    int32_t cancel_after_tokens = 0;
    int32_t dump_logits_topk = 0;
    bool emit_per_token_latency = false;
};

} // namespace

int main(int argc, char ** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if      (a == "--model")           opt.model = need();
        else if (a == "--mode")            opt.mode = need();
        else if (a == "--tag")             opt.tag = need();
        else if (a == "--kv")              opt.kv = need();
        else if (a == "--attn")            opt.attn = need();
        else if (a == "--op-offload")      opt.op_offload = need();
        else if (a == "--json-out")        opt.json_out = need();
        else if (a == "--ngl")             opt.ngl = std::atoi(need().c_str());
        else if (a == "--ctx")             opt.n_ctx = std::atoi(need().c_str());
        else if (a == "--pp")              opt.n_pp = std::atoi(need().c_str());
        else if (a == "--gen")             opt.n_gen = std::atoi(need().c_str());
        else if (a == "--threads")         opt.threads = std::atoi(need().c_str());
        else if (a == "--threads-batch")   opt.threads_batch = std::atoi(need().c_str());
        else if (a == "--trials")          opt.trials = std::atoi(need().c_str());
        else if (a == "--ring-mib")        opt.ring_mib = std::atoi(need().c_str());
        else if (a == "--pin-mib")         opt.pin_mib = std::atoi(need().c_str());
        else if (a == "--ring-slots")      opt.ring_slots = std::atoi(need().c_str());
        else if (a == "--vram-budget-mib") opt.vram_budget_mib = std::atoi(need().c_str());
        else if (a == "--sha256")          opt.model_sha256 = need();
        else if (a == "--probe-bw")        opt.probe_bw = true;
        else if (a == "--no-warmup")       opt.warmup = false;
        else if (a == "--no-prefetch")     opt.no_prefetch = true;
        else if (a == "--profile-routing") opt.profile_routing = true;
        else if (a == "--routing-ring")    opt.routing_ring = true;
        else if (a == "--phase-timers")    opt.phase_timers = true;
        else if (a == "--ring-cap")        opt.ring_cap = std::atoi(need().c_str());
        else if (a == "--export-trace")    opt.export_trace = need();
        else if (a == "--print-ids")       opt.print_prompt_ids = true;
        else if (a == "--offload-tok-embd") opt.offload_tok_embd = true;
        else if (a == "--paged-kv")        opt.paged_kv = true;
        else if (a == "--expert-cache")    opt.expert_cache_mode = need();
        else if (a == "--expert-profile")  opt.expert_profile = need();
        else if (a == "--expert-cache-fp") opt.expert_cache_fp = need();
        else if (a == "--expert-cache-slots") opt.expert_cache_slots = std::atoi(need().c_str());
        else if (a == "--expert-cache-overlap") opt.expert_cache_overlap = std::atoi(need().c_str());
        else if (a == "--expert-cache-cooldown") opt.expert_cache_cooldown = std::atoi(need().c_str());
        else if (a == "--expert-cache-max-promos") opt.expert_cache_max_promos = std::atoi(need().c_str());
        else if (a == "--expert-cache-hyst") opt.expert_cache_hyst = std::atof(need().c_str());
        else if (a == "--expert-cache-decay") opt.expert_cache_decay = std::atof(need().c_str());
        else if (a == "--expert-cache-cold") opt.expert_cache_cold = true;
        else if (a == "--fair-rr")           opt.fair_rr = std::atoi(need().c_str());
        else if (a == "--meta-ctrl")         opt.meta_ctrl = std::atoi(need().c_str());
        else if (a == "--prompt-file")       opt.prompt_file = need();
        else if (a == "--cancel-after-tokens") opt.cancel_after_tokens = std::atoi(need().c_str());
        else if (a == "--dump-logits-topk") opt.dump_logits_topk = std::atoi(need().c_str());
        else if (a == "--emit-per-token-latency") opt.emit_per_token_latency = true;
        else { std::fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }

    std::ofstream fout;
    if (!opt.json_out.empty()) {
        fout.open(opt.json_out, std::ios::app);
        if (!fout) { std::fprintf(stderr, "cannot open %s\n", opt.json_out.c_str()); return 2; }
    }
    std::ostream & out = fout.is_open() ? static_cast<std::ostream &>(fout) : static_cast<std::ostream &>(std::cout);

    if (opt.probe_bw) {
        probe_pcie_bw(out);
        return 0;
    }
    if (opt.model.empty()) {
        std::fprintf(stderr, "--model is required unless --probe-bw is set\n");
        return 2;
    }

    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu_dev = d;
            break;
        }
    }

    WeightMaterializeOptions wcfg{};
    wcfg.use_mmap = true;
    wcfg.gpu_device = (opt.mode == "cpu") ? nullptr : gpu_dev;
    wcfg.n_gpu_layers = (opt.mode == "cpu") ? 0 : opt.ngl;
    wcfg.offload_routed_experts = (opt.mode == "gpu");
    wcfg.offload_tok_embd = opt.offload_tok_embd;
    wcfg.vram_budget_bytes = opt.vram_budget_mib > 0
        ? (static_cast<uint64_t>(opt.vram_budget_mib) << 20) : 0;

    std::string gpu_name;
    double free0 = 0.0, tot0 = 0.0;
    query_gpu_mem_mib(free0, tot0, gpu_name);

    const auto tl0 = Clock::now();
    std::unique_ptr<NativeWeightModel> model;
    MaterializeResult lr = NativeWeightModel::load(opt.model, wcfg, model);
    if (!lr.ok) {
        std::fprintf(stderr, "load failed: %s\n", lr.error.c_str());
        return 1;
    }
    const double load_ms = ms_since(tl0, Clock::now());
    const auto & arch = model->arch();
    const auto & wstats = model->stats();

    // Deterministic synthetic prompt token IDs strictly inside vocab (excluding BOS/EOS specials),
    // or tokenized real prompt corpus when --prompt-file is given (splits on "\n%%%\n").
    std::vector<int32_t> prompt;
    if (!opt.prompt_file.empty()) {
        std::ifstream pf(opt.prompt_file);
        if (!pf) { std::fprintf(stderr, "cannot open --prompt-file %s\n", opt.prompt_file.c_str()); return 2; }
        std::ostringstream ss;
        ss << pf.rdbuf();
        const std::string body = ss.str();
        std::unique_ptr<ZwaanTokenizer> tok;
        auto tr = ZwaanTokenizer::load(model->gguf(), tok);
        if (!tr.ok || !tok) { std::fprintf(stderr, "tokenizer init failed: %s\n", tr.error.c_str()); return 1; }
        size_t pos_s = 0;
        const std::string delim = "\n%%%\n";
        while (pos_s <= body.size()) {
            size_t next_s = body.find(delim, pos_s);
            std::string seg = (next_s == std::string::npos) ? body.substr(pos_s) : body.substr(pos_s, next_s - pos_s);
            while (!seg.empty() && (seg.back() == '\n' || seg.back() == '\r' || seg.back() == ' ')) { seg.pop_back(); }
            if (!seg.empty()) {
                std::vector<int32_t> ids = tok->encode(seg, prompt.empty(), false);
                prompt.insert(prompt.end(), ids.begin(), ids.end());
            }
            if (next_s == std::string::npos) { break; }
            pos_s = next_s + delim.size();
        }
        if (prompt.empty()) { std::fprintf(stderr, "--prompt-file produced 0 tokens\n"); return 2; }
        if (opt.n_pp > 0 && static_cast<int32_t>(prompt.size()) > opt.n_pp) { prompt.resize(static_cast<size_t>(opt.n_pp)); }
        if (static_cast<int32_t>(prompt.size()) >= opt.n_ctx) { prompt.resize(static_cast<size_t>(std::max<int32_t>(1, opt.n_ctx - opt.n_gen - 1))); }
        opt.n_pp = static_cast<int32_t>(prompt.size());
    } else {
        const int32_t vlim = std::max<int32_t>(128, std::min<int32_t>(static_cast<int32_t>(arch.n_vocab), 50000));
        prompt.resize(static_cast<size_t>(opt.n_pp));
        for (int32_t i = 0; i < opt.n_pp; ++i) {
            prompt[static_cast<size_t>(i)] = 100 + ((i * 97 + 17) % (vlim - 100));
        }
    }
    if (opt.print_prompt_ids) {
        std::printf("prompt_ids=[");
        for (size_t i = 0; i < prompt.size(); ++i) { std::printf("%s%d", i ? "," : "", prompt[i]); }
        std::printf("]\n");
    }

    Qwen2ContextConfig ccfg{};
    ccfg.n_ctx = opt.n_ctx;
    ccfg.n_ubatch = std::min<int32_t>(512, opt.n_ctx);
    ccfg.n_seq_max = 1;
    ccfg.n_threads = opt.threads;
    ccfg.n_threads_batch = opt.threads_batch;
    ccfg.kv_type_k = (opt.kv == "q8_0") ? GGML_TYPE_Q8_0 : (opt.kv == "q4_0" ? GGML_TYPE_Q4_0 : GGML_TYPE_F16);
    ccfg.kv_type_v = ccfg.kv_type_k;
    ccfg.kv_offload = (opt.mode != "cpu");
    ccfg.paged_kv = opt.paged_kv;
    ccfg.attn_dispatch = (opt.attn == "fa") ? AttentionDispatch::FlashAttn
                        : (opt.attn == "std") ? AttentionDispatch::Standard
                        : AttentionDispatch::Auto;
    ccfg.moe_async_prefetch = !opt.no_prefetch;
    ccfg.moe_ring_slots = static_cast<uint32_t>(std::max<int32_t>(1, opt.ring_slots));
    ccfg.moe_vram_stage_budget_bytes = static_cast<uint64_t>(std::max<int32_t>(0, opt.ring_mib)) << 20;
    ccfg.moe_host_pin_budget_bytes = static_cast<uint64_t>(std::max<int32_t>(0, opt.pin_mib)) << 20;
    ccfg.enable_routing_trace = opt.routing_ring;
    ccfg.routing_ring_capacity = static_cast<uint32_t>(std::max<int32_t>(1, opt.ring_cap));
    ccfg.enable_phase_timers = opt.phase_timers;
    if      (opt.op_offload == "0" || opt.op_offload == "off") ccfg.op_offload_mode = OpOffloadMode::ForceOff;
    else if (opt.op_offload == "1" || opt.op_offload == "on")  ccfg.op_offload_mode = OpOffloadMode::ForceOn;
    else if (opt.op_offload == "auto")                         ccfg.op_offload_mode = OpOffloadMode::Auto;
    if      (opt.mode == "moe-cpu")    ccfg.moe_policy = MoEPlacementPolicy::CpuExperts;
    else if (opt.mode == "moe-stream") ccfg.moe_policy = MoEPlacementPolicy::GpuStreamLayerMajor;
    else if (opt.mode == "moe-mixed")  ccfg.moe_policy = MoEPlacementPolicy::Mixed;
    else                               ccfg.moe_policy = MoEPlacementPolicy::Default;
    if      (opt.expert_cache_mode == "static") ccfg.expert_cache.mode = ExpertCacheMode::Static;
    else if (opt.expert_cache_mode == "lfu")    ccfg.expert_cache.mode = ExpertCacheMode::Lfu;
    ccfg.expert_cache.profile_path          = opt.expert_profile;
    ccfg.expert_cache.expected_fingerprint  = opt.expert_cache_fp;
    ccfg.expert_cache.max_slots_cap         = static_cast<uint32_t>(std::max<int32_t>(0, opt.expert_cache_slots));
    ccfg.expert_cache.overlap_cpu_gpu       = (opt.expert_cache_overlap != 0);
    ccfg.expert_cache.lfu_hysteresis        = opt.expert_cache_hyst;
    ccfg.expert_cache.lfu_decay             = opt.expert_cache_decay;
    ccfg.expert_cache.lfu_cooldown_tokens   = static_cast<uint32_t>(std::max<int32_t>(0, opt.expert_cache_cooldown));
    if (opt.expert_cache_max_promos >= 0) {
        ccfg.expert_cache.lfu_explicit_max_promos = true;
        ccfg.expert_cache.lfu_max_promos_per_tok  = static_cast<uint32_t>(opt.expert_cache_max_promos);
    } else {
        ccfg.expert_cache.lfu_explicit_max_promos = false;
        ccfg.expert_cache.lfu_max_promos_per_tok  = 0u;
    }
    ccfg.expert_cache.lfu_warm_start        = !opt.expert_cache_cold;
    ccfg.expert_cache.lfu_fair_layer_rr     = (opt.fair_rr != 0);
    ccfg.expert_cache.meta_controller_enabled = (opt.meta_ctrl != 0);

    std::unique_ptr<Qwen2Runner> runner;
    ExecResult cr = Qwen2Runner::create(*model, ccfg, runner);
    if (!cr.ok()) {
        std::fprintf(stderr, "runner create failed: %s\n", cr.error.c_str());
        return 1;
    }

    const NativeMemoryEstimate mem = runner->memory_estimate();
    double free1 = 0.0, tot1 = 0.0;
    query_gpu_mem_mib(free1, tot1, gpu_name);

    // Optional separate routing observer (OFF by default to prevent distortion).
    uint64_t route_events = 0, route_unique_sum = 0, route_sel_sum = 0;
    if (opt.profile_routing && arch.moe.n_expert > 0) {
        runner->set_node_observer([&](const std::string & name, const ggml_tensor * t) {
            if (!t || name.rfind("ffn_moe_topk-", 0) != 0 || t->type != GGML_TYPE_I32) { return; }
            const size_t n = static_cast<size_t>(ggml_nelements(t));
            std::vector<int32_t> ids(n);
            if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
                ggml_backend_tensor_get(t, ids.data(), 0, n * sizeof(int32_t));
            } else if (t->data) {
                std::memcpy(ids.data(), t->data, n * sizeof(int32_t));
            } else { return; }
            std::vector<uint8_t> seen(static_cast<size_t>(arch.moe.n_expert), 0);
            uint64_t u = 0;
            for (int32_t id : ids) {
                if (id >= 0 && id < arch.moe.n_expert && !seen[static_cast<size_t>(id)]) {
                    seen[static_cast<size_t>(id)] = 1;
                    u++;
                }
            }
            route_events++;
            route_unique_sum += u;
            route_sel_sum += n;
        }, [](const std::string & nm) { return nm.rfind("ffn_moe_topk-", 0) == 0; });
    }

    int32_t trial_order_seq = 0;
    auto run_once = [&](int32_t trial_idx, bool is_warmup) {
        const int32_t cur_trial_order = trial_order_seq++;
        runner->reset();
        if (runner->moe_streamer()) { runner->moe_streamer()->reset(); }
        if (opt.routing_ring) { runner->clear_routing_ring(); }
        if (opt.phase_timers) { runner->reset_phase_timers(); }
        if (runner->expert_cache()) { runner->expert_cache()->reset_stats(); }
        if (runner->split_executor()) { runner->split_executor()->reset_timers(); }
        if (runner->hybrid_split_executor()) { runner->hybrid_split_executor()->reset_timers(); }
        route_events = route_unique_sum = route_sel_sum = 0;
        const auto mc_before = zwaan::bench::probe_shards_mincore_mib(model->gguf().shards());
        const bool has_ec = (runner->expert_cache() != nullptr);
        std::optional<uint32_t> ec_res_start;
        ExpertCacheStats ec0{};
        if (has_ec) { ec0 = runner->expert_cache()->stats(); ec_res_start = ec0.resident_slots; }
        const double swap0 = read_swap_used_mib();
        const RunnerStats st0 = runner->stats();
        const uint64_t z4k_mm0 = q4k::z4k_mul_mat_calls();
        const uint64_t z4k_mmid0 = q4k::z4k_mul_mat_id_calls();
        MoEStreamExtendedStats ms0{};
        if (runner->moe_streamer()) { ms0 = runner->moe_streamer()->extended_stats(); }

        double cancel_reclaim_ms = -1.0;
        if (!is_warmup && opt.cancel_after_tokens > 0) {
            const auto tc0 = Clock::now();
            ExecResult cer = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
            if (!cer.ok()) { std::fprintf(stderr, "cancel prefill failed: %s\n", cer.error.c_str()); std::exit(1); }
            int32_t ctok = 0;
            cer = runner->sample_greedy(-1, ctok);
            int32_t cpos = opt.n_pp;
            for (int32_t g = 1; g < opt.cancel_after_tokens; ++g) {
                if (!runner->eval_tokens(&ctok, 1, cpos++, true).ok() || !runner->sample_greedy(-1, ctok).ok()) { break; }
            }
            runner->cancel();
            ExecResult aborted = runner->eval_tokens(&ctok, 1, cpos++, true);
            if (aborted.ok()) { std::fprintf(stderr, "expected abort after cancel()\n"); std::exit(1); }
            runner->reset();
            cancel_reclaim_ms = ms_since(tc0, Clock::now());
        }

        auto capture_topk = [&](int32_t step_idx, std::vector<std::vector<std::pair<int32_t, float>>> & dst) {
            if (is_warmup || opt.dump_logits_topk <= 0 || step_idx > 1) { return; }
            const float * lp = runner->logits_data(-1);
            const int32_t nv = runner->vocab_size();
            if (!lp || nv <= 0) { return; }
            const int32_t k = std::min<int32_t>(opt.dump_logits_topk, nv);
            std::vector<std::pair<int32_t, float>> pairs;
            pairs.reserve(static_cast<size_t>(k));
            for (int32_t v = 0; v < nv; ++v) {
                const float lv = lp[v];
                if (static_cast<int32_t>(pairs.size()) < k) {
                    pairs.emplace_back(v, lv);
                    std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) {
                        return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                    });
                } else if (lv > pairs.back().second || (lv == pairs.back().second && v < pairs.back().first)) {
                    pairs.back() = {v, lv};
                    std::sort(pairs.begin(), pairs.end(), [](const auto & a, const auto & b) {
                        return (a.second != b.second) ? (a.second > b.second) : (a.first < b.first);
                    });
                }
            }
            dst.push_back(std::move(pairs));
        };
        std::vector<std::vector<std::pair<int32_t, float>>> topk_steps;

        const auto io0 = zwaan::bench::read_proc_self_io_read_bytes();
        struct rusage ru_pp0{}, ru_pp1{}, ru_dec0{}, ru_dec1{};
        getrusage(RUSAGE_SELF, &ru_pp0);
        const auto tp0 = Clock::now();
        ExecResult er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!er.ok()) {
            std::fprintf(stderr, "prefill failed: %s\n", er.error.c_str());
            std::exit(1);
        }
        int32_t tok = 0;
        er = runner->sample_greedy(-1, tok);
        if (!er.ok()) {
            std::fprintf(stderr, "sample_greedy failed: %s\n", er.error.c_str());
            std::exit(1);
        }
        capture_topk(0, topk_steps);
        const auto tp1 = Clock::now();
        getrusage(RUSAGE_SELF, &ru_pp1);
        const auto io1 = zwaan::bench::read_proc_self_io_read_bytes();
        const RunnerStats st_pp = runner->stats();
        const double ttft_ms = ms_since(tp0, tp1);

        std::vector<int32_t> gen;
        std::vector<double> itl_ms;
        gen.reserve(static_cast<size_t>(opt.n_gen));
        itl_ms.reserve(static_cast<size_t>(opt.n_gen));
        gen.push_back(tok);

        int32_t pos = opt.n_pp;
        getrusage(RUSAGE_SELF, &ru_dec0);
        const auto td0 = Clock::now();
        for (int32_t g = 1; g < opt.n_gen; ++g) {
            const auto ts0 = Clock::now();
            er = runner->eval_tokens(&tok, 1, pos++, true);
            if (!er.ok()) {
                std::fprintf(stderr, "decode failed at %d: %s\n", g, er.error.c_str());
                std::exit(1);
            }
            er = runner->sample_greedy(-1, tok);
            if (!er.ok()) {
                std::fprintf(stderr, "sample failed at %d: %s\n", g, er.error.c_str());
                std::exit(1);
            }
            capture_topk(g, topk_steps);
            const auto ts1 = Clock::now();
            itl_ms.push_back(ms_since(ts0, ts1));
            gen.push_back(tok);
        }
        const auto td1 = Clock::now();
        getrusage(RUSAGE_SELF, &ru_dec1);
        const auto io2 = zwaan::bench::read_proc_self_io_read_bytes();
        const auto mc_after = zwaan::bench::probe_shards_mincore_mib(model->gguf().shards());
        const double dec_ms = ms_since(td0, td1);
        const RunnerStats st1 = runner->stats();
        const double swap1 = read_swap_used_mib();

        if (is_warmup) { return; }

        auto rusage_tv_ms = [](const struct timeval & a, const struct timeval & b) -> double {
            return (b.tv_sec - a.tv_sec) * 1000.0 + (b.tv_usec - a.tv_usec) / 1000.0;
        };
        const double user_ms = rusage_tv_ms(ru_pp0.ru_utime, ru_pp1.ru_utime) +
                               rusage_tv_ms(ru_dec0.ru_utime, ru_dec1.ru_utime);
        const double sys_ms  = rusage_tv_ms(ru_pp0.ru_stime, ru_pp1.ru_stime) +
                               rusage_tv_ms(ru_dec0.ru_stime, ru_dec1.ru_stime);
        const double prefill_tps = (opt.n_pp * 1000.0) / std::max(ttft_ms, 1e-6);
        const int32_t dec_steps = std::max<int32_t>(0, opt.n_gen - 1);
        const double decode_tps = dec_steps > 0 ? (dec_steps * 1000.0) / std::max(dec_ms, 1e-6) : 0.0;
        const double total_ms = ttft_ms + dec_ms;
        const double agg_tps = (opt.n_gen * 1000.0) / std::max(total_ms, 1e-6);
        const double rss_mib = static_cast<double>(read_proc_kib("/proc/self/status", "VmRSS:")) / 1024.0;
        const double hwm_mib = static_cast<double>(read_proc_kib("/proc/self/status", "VmHWM:")) / 1024.0;
        const ProcessMemoryProbe pmem = probe_process_memory();

        MoEStreamExtendedStats ms1{};
        if (runner->moe_streamer()) { ms1 = runner->moe_streamer()->extended_stats(); }
        const uint64_t d_h2d = ms1.base.dma_bytes_h2d >= ms0.base.dma_bytes_h2d ? (ms1.base.dma_bytes_h2d - ms0.base.dma_bytes_h2d) : ms1.base.dma_bytes_h2d;
        const uint64_t d_xfer_us = ms1.total_transfer_us >= ms0.total_transfer_us ? (ms1.total_transfer_us - ms0.total_transfer_us) : ms1.total_transfer_us;
        const uint64_t d_wait_us = ms1.base.dma_wait_us >= ms0.base.dma_wait_us ? (ms1.base.dma_wait_us - ms0.base.dma_wait_us) : ms1.base.dma_wait_us;
        const uint64_t d_ov_us = ms1.overlap_us >= ms0.overlap_us ? (ms1.overlap_us - ms0.overlap_us) : ms1.overlap_us;
        const uint64_t d_hits = ms1.base.stage_hits >= ms0.base.stage_hits ? (ms1.base.stage_hits - ms0.base.stage_hits) : ms1.base.stage_hits;
        const uint64_t d_miss = ms1.base.stage_misses >= ms0.base.stage_misses ? (ms1.base.stage_misses - ms0.base.stage_misses) : ms1.base.stage_misses;

        const char * trial_phase = (!opt.warmup && trial_idx == 0)
            ? "cold_start"
            : "steady_state";
        std::ostringstream js;
        js << "{"
           << "\"engine\":\"zwaan_native\""
           << ",\"tag\":\"" << json_escape(opt.tag) << "\""
           << ",\"trial\":" << trial_idx
           << ",\"trial_phase\":\"" << trial_phase << "\""
           << ",\"gpu\":\"" << json_escape(gpu_name) << "\""
           << ",\"sha256\":\"" << json_escape(opt.model_sha256) << "\""
           << ",\"arch\":\"" << json_escape(arch.arch_name) << "\""
           << ",\"arch_kind\":\"" << json_escape(arch_kind_name(arch.kind)) << "\""
           << ",\"n_layers\":" << arch.n_layers
           << ",\"offloaded_layers\":" << wstats.offloaded_layers
           << ",\"gpu_alloc_mib\":" << (static_cast<double>(wstats.gpu_alloc_bytes) / (1024.0 * 1024.0))
           << ",\"cpu_mmap_mib\":" << (static_cast<double>(wstats.cpu_zero_copy_bytes) / (1024.0 * 1024.0))
           << ",\"n_embd\":" << arch.n_embd
           << ",\"n_experts\":" << arch.moe.n_expert
           << ",\"n_experts_used\":" << arch.moe.n_expert_used
           << ",\"vocab\":" << arch.n_vocab
           << ",\"mode\":\"" << json_escape(opt.mode) << "\""
           << ",\"ngl\":" << opt.ngl
           << ",\"kv\":\"" << json_escape(opt.kv) << "\""
           << ",\"paged_kv\":" << (opt.paged_kv ? 1 : 0)
           << ",\"attn\":\"" << json_escape(opt.attn) << "\""
           << ",\"using_fa\":" << (st1.using_flash_attn ? 1 : 0)
           << ",\"using_pinned_host\":" << (st1.using_pinned_host ? 1 : 0)
           << ",\"using_gpu_argmax\":" << (st1.using_gpu_argmax ? 1 : 0)
           << ",\"qsa_active\":" << (runner->qsa_active() ? 1 : 0)
           << ",\"n_ctx\":" << opt.n_ctx
           << ",\"n_pp\":" << opt.n_pp
           << ",\"n_gen\":" << opt.n_gen
           << ",\"threads\":" << opt.threads
           << ",\"threads_batch\":" << opt.threads_batch
           << ",\"ring_mib\":" << opt.ring_mib
           << ",\"pin_mib\":" << opt.pin_mib
           << ",\"ring_slots\":" << opt.ring_slots
           << ",\"prefetch\":" << (opt.no_prefetch ? 0 : 1)
           << ",\"load_ms\":" << load_ms
           << ",\"ttft_ms\":" << ttft_ms
           << ",\"prefill_tok_s\":" << prefill_tps
           << ",\"decode_ms\":" << dec_ms
           << ",\"decode_tok_s\":" << decode_tps
           << ",\"agg_tok_s\":" << agg_tps
           << ",\"itl_p50_ms\":" << pct_sorted(itl_ms, 50.0)
           << ",\"itl_p95_ms\":" << pct_sorted(itl_ms, 95.0)
           << ",\"itl_p99_ms\":" << pct_sorted(itl_ms, 99.0)
           << ",\"vram_delta_mib\":" << (free0 - free1)
           << ",\"vram_free_after_mib\":" << free1
           << ",\"vram_total_mib\":" << tot1
           << ",\"rss_mib\":" << rss_mib
           << ",\"hwm_mib\":" << hwm_mib
           << ",\"pss_mib\":" << (static_cast<double>(pmem.pss_bytes) / (1024.0 * 1024.0))
           << ",\"rss_anon_mib\":" << (static_cast<double>(pmem.rss_anon_bytes) / (1024.0 * 1024.0))
           << ",\"rss_file_mib\":" << (static_cast<double>(pmem.rss_file_bytes) / (1024.0 * 1024.0))
           << ",\"swap_proc_mib\":" << (static_cast<double>(pmem.swap_bytes) / (1024.0 * 1024.0))
           << ",\"swap_delta_mib\":" << (swap1 - swap0)
           << ",\"minflt\":" << ((ru_pp1.ru_minflt - ru_pp0.ru_minflt) + (ru_dec1.ru_minflt - ru_dec0.ru_minflt))
           << ",\"majflt\":" << ((ru_pp1.ru_majflt - ru_pp0.ru_majflt) + (ru_dec1.ru_majflt - ru_dec0.ru_majflt))
           << ",\"cpu_user_ms\":" << user_ms
           << ",\"cpu_sys_ms\":" << sys_ms
           << ",\"graph_builds\":" << (st1.graph_builds - st0.graph_builds)
           << ",\"graph_allocs\":" << (st1.graph_allocs - st0.graph_allocs)
           << ",\"graph_reuses\":" << (st1.graph_reuses - st0.graph_reuses)
           << ",\"sync_calls\":" << (st1.sync_calls - st0.sync_calls)
           << ",\"last_graph_build_us\":" << st1.last_graph_build_us
           << ",\"last_graph_alloc_us\":" << st1.last_graph_alloc_us
           << ",\"last_logits_d2h_us\":" << st1.last_logits_d2h_us
           << ",\"dma_h2d_mib\":" << (static_cast<double>(d_h2d) / (1024.0 * 1024.0))
           << ",\"dma_xfer_us\":" << d_xfer_us
           << ",\"dma_wait_us\":" << d_wait_us
           << ",\"dma_overlap_us\":" << d_ov_us
           << ",\"eff_h2d_gbps\":" << (d_xfer_us > 0 ? static_cast<double>(d_h2d) / 1e3 / static_cast<double>(d_xfer_us) : 0.0)
           << ",\"stage_hits\":" << d_hits
           << ",\"stage_misses\":" << d_miss
           << ",\"vram_stage_alloc_mib\":" << (static_cast<double>(ms1.vram_stage_bytes_alloc) / (1024.0 * 1024.0))
           << ",\"vram_pinned_alloc_mib\":" << (static_cast<double>(ms1.vram_pinned_bytes_alloc) / (1024.0 * 1024.0))
           << ",\"host_pin_alloc_mib\":" << (static_cast<double>(ms1.host_pin_bytes_alloc) / (1024.0 * 1024.0))
           << ",\"non_exp_gpu_mib\":" << (static_cast<double>(mem.non_expert_gpu_bytes) / (1024.0 * 1024.0))
           << ",\"exp_gpu_mib\":" << (static_cast<double>(mem.resident_experts_gpu) / (1024.0 * 1024.0))
           << ",\"exp_mmap_mib\":" << (static_cast<double>(mem.routed_experts_cpu_mmap) / (1024.0 * 1024.0))
           << ",\"exp_mmap_logical_mib\":" << (static_cast<double>(mem.exp_mmap_logical_bytes) / (1024.0 * 1024.0))
           << ",\"exp_mmap_resident_mib\":" << (static_cast<double>(mem.exp_mmap_resident_bytes) / (1024.0 * 1024.0))
           << ",\"exp_repack_anon_mib\":" << (static_cast<double>(mem.exp_repack_anon_bytes) / (1024.0 * 1024.0))
           << ",\"repack_anon_mib\":" << (static_cast<double>(wstats.repack_anon_bytes) / (1024.0 * 1024.0))
           << ",\"repack_reclaimed_mib\":" << (static_cast<double>(wstats.repack_source_reclaimed_bytes) / (1024.0 * 1024.0))
           << ",\"repack_skipped_reason\":\"" << repack_skip_reason_name(wstats.repack_skipped_reason) << "\""
           << ",\"repack_madv_mib\":" << (static_cast<double>(wstats.repack_madv_requested_bytes) / (1024.0 * 1024.0))
           << ",\"repack_fadv_mib\":" << (static_cast<double>(wstats.repack_fadv_evicted_bytes) / (1024.0 * 1024.0))
           << ",\"repack_fadv_evicted_tensors\":" << wstats.repack_fadv_evicted_tensors
           << ",\"repack_fadv_skipped_tensors\":" << wstats.repack_fadv_skipped_tensors
           << ",\"repack_native_q40_tensors\":" << wstats.repack_native_q40_tensors
           << ",\"repack_native_q4k_tensors\":" << wstats.repack_native_q4k_tensors
           << ",\"repack_active\":" << (wstats.repack_anon_bytes > 0 ? 1 : 0)
           << ",\"repack_q4k_tensors\":" << wstats.repack_native_q4k_tensors
           << ",\"repack_q40_tensors\":" << wstats.repack_native_q40_tensors
           << ",\"z4k_mul_mat_calls\":" << (q4k::z4k_mul_mat_calls() - z4k_mm0)
           << ",\"z4k_mul_mat_id_calls\":" << (q4k::z4k_mul_mat_id_calls() - z4k_mmid0)
           << ",\"ec_fair_rr\":" << (opt.fair_rr != 0 ? 1 : 0)
           << ",\"ec_meta_ctrl\":" << (opt.meta_ctrl != 0 ? 1 : 0)
           << ",\"host_reclaimed_mib\":" << (static_cast<double>(wstats.host_reclaimed_bytes) / (1024.0 * 1024.0));
        if (cancel_reclaim_ms >= 0.0) { js << ",\"cancel_reclaim_ms\":" << cancel_reclaim_ms; }
        js
           << ",\"routing_ring_pushed\":" << st1.routing_ring_pushed
           << ",\"routing_ring_dropped\":" << st1.routing_ring_dropped
           << ",\"routing_ring_bytes\":" << st1.routing_ring_bytes
           << ",\"phase_host_prep_us\":" << st1.phase_host_prep_us
           << ",\"phase_graph_build_us\":" << st1.phase_graph_build_us
           << ",\"phase_graph_alloc_us\":" << st1.phase_graph_alloc_us
           << ",\"phase_compute_sync_us\":" << st1.phase_compute_sync_us
           << ",\"phase_logits_d2h_us\":" << st1.phase_logits_d2h_us
           << ",\"phase_routing_capture_us\":" << st1.phase_routing_capture_us
           << ",\"phase_eval_count\":" << st1.phase_eval_count
           << ",\"op_offload_enabled\":" << (st1.last_op_offload_enabled ? 1 : 0)
           << ",\"prefill_op_offload_enabled\":" << (st1.last_prefill_op_offload_enabled ? 1 : 0)
           << ",\"op_offload_switches\":" << (st1.op_offload_switches - st0.op_offload_switches)
           << ",\"op_offload_reason\":\"" << (st1.last_op_offload_reason ? st1.last_op_offload_reason : "") << "\""
           << ",\"prefill_op_offload_reason\":\"" << (st1.last_prefill_op_offload_reason ? st1.last_prefill_op_offload_reason : "") << "\""
           << ",\"hw_pcie_h2d_gbs\":" << st1.hw_pcie_h2d_gbs
           << ",\"hw_ddr_bw_gbs\":" << st1.hw_ddr_bw_gbs
           << ",\"hw_cpu_moe_gflops\":" << st1.hw_cpu_moe_gflops
           << ",\"hw_gpu_moe_gflops\":" << st1.hw_gpu_moe_gflops
           << ",\"hw_pcie_h2d_rel_iqr\":" << st1.hw_pcie_h2d_rel_iqr
           << ",\"hw_cpu_moe_rel_iqr\":" << st1.hw_cpu_moe_rel_iqr
           << ",\"hw_gpu_moe_rel_iqr\":" << st1.hw_gpu_moe_rel_iqr
           << ",\"hw_probe_ms\":" << st1.hw_probe_ms
           << ",\"hw_probe_samples_cpu\":" << st1.hw_probe_samples_cpu
           << ",\"resolved_n_threads\":" << st1.resolved_n_threads
           << ",\"resolved_n_threads_batch\":" << st1.resolved_n_threads_batch
           << ",\"hw_cpu_phys_cores\":" << st1.hw_cpu_phys_cores
           << ",\"hw_cpu_logical_cores\":" << st1.hw_cpu_logical_cores
           << ",\"hw_ddr_opt_threads\":" << st1.hw_ddr_opt_threads
           << ",\"hw_cpu_temp_c\":" << st1.hw_cpu_temp_c
           << ",\"thread_policy_reason\":\"" << (st1.thread_policy_reason ? st1.thread_policy_reason : "") << "\""
           << ",\"kv_mib\":" << (static_cast<double>(mem.kv_cache_bytes) / (1024.0 * 1024.0))
           << ",\"recr_mib\":" << (static_cast<double>(mem.recurrent_state_bytes) / (1024.0 * 1024.0))
           << ",\"tx_backup_mib\":" << (static_cast<double>(mem.tx_backup_bytes) / (1024.0 * 1024.0))
           << ",\"qsa_mib\":" << (static_cast<double>(mem.qsa_kpool_bytes) / (1024.0 * 1024.0))
           << ",\"ws_gpu_mib\":" << (static_cast<double>(mem.compute_workspace_gpu) / (1024.0 * 1024.0))
           << ",\"route_events\":" << route_events
           << ",\"route_avg_unique\":" << (route_events > 0 ? static_cast<double>(route_unique_sum) / route_events : 0.0);
        if (runner->expert_cache()) {
            const auto ecs = runner->expert_cache()->stats();
            js << ",\"ec_active\":" << (ecs.active ? 1 : 0)
               << ",\"ec_mode\":\"" << expert_cache_mode_name(ecs.mode) << "\""
               << ",\"ec_reason\":\"" << (ecs.status_reason ? ecs.status_reason : "") << "\""
               << ",\"ec_detail_reason\":\"" << json_escape(ecs.detail_reason) << "\""
               << ",\"ec_cap\":" << ecs.capacity_slots
               << ",\"ec_res\":" << ecs.resident_slots
               << ",\"ec_pinned_load\":" << ecs.pinned_on_load
               << ",\"ec_groups\":" << ecs.num_groups
               << ",\"ec_active_groups\":" << ecs.active_groups
               << ",\"ec_cached_layers\":" << ecs.cached_layers
               << ",\"ec_fallback_cpu_layers\":" << ecs.fallback_cpu_layers
               << ",\"ec_already_gpu_layers\":" << ecs.already_gpu_layers
               << ",\"ec_dense_layers\":" << ecs.dense_layers
               << ",\"ec_arena_mib\":" << (static_cast<double>(ecs.arena_vram_bytes) / (1024.0 * 1024.0))
               << ",\"ec_unused_vram_mib\":" << (static_cast<double>(ecs.unused_vram_bytes) / (1024.0 * 1024.0))
               << ",\"ec_stg_host_mib\":" << (static_cast<double>(ecs.staging_host_bytes) / (1024.0 * 1024.0))
               << ",\"ec_load_pin_ms\":" << ecs.load_pin_ms
               << ",\"ec_hit_rate\":" << ecs.hit_rate()
               << ",\"ec_fill_ratio\":" << ecs.fill_ratio()
               << ",\"ec_byte_weighted_hit_rate\":" << ecs.byte_weighted_hit_rate()
               << ",\"ec_promo_amortization\":" << ecs.promo_amortization()
               << ",\"ec_hits\":" << ecs.hits
               << ",\"ec_misses\":" << ecs.misses
               << ",\"ec_hit_bytes\":" << ecs.hit_bytes
               << ",\"ec_miss_bytes\":" << ecs.miss_bytes
               << ",\"ec_allk\":" << ecs.all_k_hit_layers
               << ",\"ec_partial\":" << ecs.partial_hit_layers
               << ",\"ec_zero\":" << ecs.zero_hit_layers
               << ",\"ec_promos_enq\":" << ecs.promotions_enqueued
               << ",\"ec_promos_done\":" << ecs.promotions_completed
               << ",\"ec_promos_fail\":" << ecs.promotions_failed
               << ",\"ec_evictions\":" << ecs.evictions
               << ",\"ec_promo_tok\":" << ecs.promos_per_tok()
               << ",\"ec_effective_promos_per_tok\":" << ecs.effective_promos_per_tok()
               << ",\"ec_promo_budget\":" << ecs.adaptive_promo_budget
               << ",\"ec_promo_budget_mode\":\"" << (ecs.adaptive_promo_enabled ? "adaptive" : (opt.meta_ctrl ? "meta" : "explicit")) << "\""
               << ",\"ec_promo_bytes\":" << ecs.promo_bytes
               << ",\"ec_promo_dma_ms\":" << (static_cast<double>(ecs.promo_dma_us) / 1000.0)
               << ",\"ec_evict_wait_ms\":" << (static_cast<double>(ecs.promo_wait_evict_us) / 1000.0)
               << ",\"ec_promo_wait_evict_ms\":" << (static_cast<double>(ecs.promo_wait_evict_us) / 1000.0)
               << ",\"ec_null_sync_fallbacks\":" << ecs.null_event_sync_fallbacks
               << ",\"ec_event_count_allocated\":" << ecs.events_allocated
               << ",\"ec_init_events_ms\":" << ecs.init_events_ms
               << ",\"ec_free_vram_post_init_mib\":" << (static_cast<double>(ecs.post_init_free_vram_bytes) / (1024.0 * 1024.0))
               << ",\"ec_vram_shrinks\":" << ecs.vram_pressure_shrinks
               << ",\"ec_vram_pressure_shrinks\":" << ecs.vram_pressure_shrinks
               << ",\"ec_owner_violations\":" << ecs.owner_violations
               << ",\"ec_group_stats\":[";
            for (size_t g = 0; g < ecs.groups.size(); ++g) {
                const auto & gs = ecs.groups[g];
                if (g) js << ",";
                js << "{\"id\":" << gs.group_id
                   << ",\"active\":" << (gs.active ? 1 : 0)
                   << ",\"fused\":" << (gs.fused ? 1 : 0)
                   << ",\"layers\":" << gs.n_layers
                   << ",\"cap\":" << gs.capacity_slots
                   << ",\"res\":" << gs.resident_slots
                   << ",\"slot_bytes\":" << gs.slot_bytes
                   << ",\"arena_mib\":" << (static_cast<double>(gs.arena_vram_bytes) / (1024.0 * 1024.0))
                   << ",\"hits\":" << gs.hits
                   << ",\"misses\":" << gs.misses
                   << ",\"evictions\":" << gs.evictions
                   << ",\"promo_bytes\":" << gs.promo_bytes << "}";
            }
            js << "],\"ec_layer_hit_rates\":[";
            for (size_t li = 0; li < ecs.layers.size(); ++li) {
                const auto & ls = ecs.layers[li];
                const uint64_t ltot = ls.hits + ls.misses;
                const double lhr = ltot > 0 ? static_cast<double>(ls.hits) / static_cast<double>(ltot) : 0.0;
                if (li) js << ",";
                js << lhr;
            }
            js << "]";
        }
        if (runner->split_executor() || runner->hybrid_split_executor()) {
            const bool is_hs = (runner->split_executor() == nullptr);
            const auto sdt = is_hs ? runner->hybrid_split_executor()->split_timers()
                                   : runner->split_executor()->timers();
            const bool sd_ov = is_hs ? runner->hybrid_split_executor()->overlap()
                                     : runner->split_executor()->overlap();
            const uint64_t sd_io = is_hs ? runner->hybrid_split_executor()->io_vram_bytes()
                                         : runner->split_executor()->io_vram_bytes();
            js << ",\"sd_overlap\":" << (sd_ov ? 1 : 0)
               << ",\"sd_io_vram_mib\":" << (static_cast<double>(sd_io) / (1024.0 * 1024.0))
               << ",\"sd_tokens\":" << sdt.eval_tokens
               << ",\"sd_total_ms\":" << (static_cast<double>(sdt.total_decode_us) / 1000.0)
               << ",\"sd_embd_ms\":" << (static_cast<double>(sdt.embd_h2d_us) / 1000.0)
               << ",\"sd_router_ms\":" << (static_cast<double>(sdt.router_sync_us) / 1000.0)
               << ",\"sd_d2h_ms\":" << (static_cast<double>(sdt.act_d2h_us) / 1000.0)
               << ",\"sd_part_ms\":" << (static_cast<double>(sdt.partition_us) / 1000.0)
               << ",\"sd_gpu_launch_ms\":" << (static_cast<double>(sdt.gpu_branch_launch_us) / 1000.0)
               << ",\"sd_gpu_serial_ms\":" << (static_cast<double>(sdt.gpu_branch_serial_us) / 1000.0)
               << ",\"sd_cpu_miss_ms\":" << (static_cast<double>(sdt.cpu_miss_us) / 1000.0)
               << ",\"sd_join_ms\":" << (static_cast<double>(sdt.join_h2d_launch_us) / 1000.0)
               << ",\"sd_lm_head_ms\":" << (static_cast<double>(sdt.lm_head_sync_us) / 1000.0)
               << ",\"sd_ov_eff_num_ms\":" << (sdt.overlap_eff_num_us / 1000.0)
               << ",\"sd_ov_eff_den_ms\":" << (sdt.overlap_eff_den_us / 1000.0)
               << ",\"sd_syncs\":" << sdt.sync_calls;
        }
        if (runner->ple_storage_active()) {
            const auto pst = runner->ple_table().stats();
            js << ",\"ple_storage_backed\":1"
               << ",\"ple_policy_reason\":\"" << json_escape(runner->ple_table().decision().reason ? runner->ple_table().decision().reason : "") << "\""
               << ",\"ple_io_backend\":\"" << json_escape(ple_io_backend_name(pst.io_backend)) << "\""
               << ",\"ple_hits\":" << pst.hits
               << ",\"ple_misses\":" << pst.misses
               << ",\"ple_unique_misses\":" << pst.unique_misses
               << ",\"ple_hit_rate\":" << pst.hit_rate()
               << ",\"ple_disk_read_bytes\":" << pst.disk_read_bytes
               << ",\"ple_read_amp\":" << pst.read_amp()
               << ",\"ple_cache_mib\":" << (static_cast<double>(pst.total_cache_bytes()) / (1024.0 * 1024.0))
               << ",\"ple_evictions\":" << pst.evictions
               << ",\"ple_io_errors\":" << pst.io_errors
               << ",\"ple_io_wait_ms\":" << (static_cast<double>(pst.io_wait_us) / 1000.0);
        } else {
            js << ",\"ple_storage_backed\":0";
        }
        if (runner->hybrid_split_executor()) {
            const auto hdt = runner->hybrid_split_executor()->timers();
            js << ",\"hs_active\":" << (runner->hybrid_split_executor()->ready() ? 1 : 0)
               << ",\"hs_tokens\":" << hdt.eval_tokens
               << ",\"hs_total_ms\":" << (static_cast<double>(hdt.total_decode_us) / 1000.0)
               << ",\"hs_ple_prefetch_ms\":" << (static_cast<double>(hdt.ple_prefetch_us) / 1000.0)
               << ",\"hs_ple_wait_stall_ms\":" << (static_cast<double>(hdt.ple_wait_stall_us) / 1000.0)
               << ",\"hs_gdn_layers\":" << hdt.gdn_layers_exec
               << ",\"hs_qsa_layers\":" << hdt.qsa_layers_exec
               << ",\"hs_moe_hit_launches\":" << hdt.moe_hit_launches
               << ",\"hs_moe_miss_launches\":" << hdt.moe_miss_launches
               << ",\"hs_syncs\":" << hdt.sync_calls;
        }
        if (!topk_steps.empty()) {
            js << ",\"logits_topk\":[";
            for (size_t s = 0; s < topk_steps.size(); ++s) {
                if (s) js << ",";
                const auto & row = topk_steps[s];
                const double margin = (row.size() >= 2) ? (static_cast<double>(row[0].second) - static_cast<double>(row[1].second)) : 0.0;
                js << "{\"step\":" << s << ",\"margin\":" << margin << ",\"top\":[";
                for (size_t j = 0; j < row.size(); ++j) {
                    if (j) js << ",";
                    js << "{\"id\":" << row[j].first << ",\"logit\":" << row[j].second << "}";
                }
                js << "]}";
            }
            js << "]";
        }
        const auto rep = zwaan::bench::analyze_token_repetition(gen);
        const std::string in_hash = zwaan::bench::token_list_id_hash(prompt);
        const std::string out_hash = zwaan::bench::token_list_id_hash(gen);
        js << ",\"pid\":" << static_cast<long long>(getpid())
           << ",\"trial_order\":" << cur_trial_order
           << ",\"input_token_hash\":\"" << in_hash << "\""
           << ",\"output_token_hash\":\"" << out_hash << "\""
           << ",\"proc_io_read_bytes_prefill\":"; zwaan::bench::json_emit_opt_u64(js, zwaan::bench::delta_opt_u64(io0, io1));
        js << ",\"proc_io_read_bytes_decode\":";  zwaan::bench::json_emit_opt_u64(js, zwaan::bench::delta_opt_u64(io1, io2));
        js << ",\"proc_io_read_bytes_total\":";   zwaan::bench::json_emit_opt_u64(js, zwaan::bench::delta_opt_u64(io0, io2));
        js << ",\"host_page_residency_before_mib\":"; zwaan::bench::json_emit_opt_double(js, mc_before ? std::optional<double>(mc_before->resident_mib()) : std::nullopt);
        js << ",\"host_page_residency_after_mib\":";  zwaan::bench::json_emit_opt_double(js, mc_after ? std::optional<double>(mc_after->resident_mib()) : std::nullopt);
        js << ",\"prefill_sched_splits\":" << st_pp.last_sched_splits
           << ",\"decode_sched_splits\":" << st1.last_sched_splits
           << ",\"op_offload_switches_trial\":" << (st1.op_offload_switches - st0.op_offload_switches)
           << ",\"compute_workspace_gpu_after_prefill_mib\":" << (static_cast<double>(st_pp.compute_workspace_gpu) / (1024.0 * 1024.0))
           << ",\"compute_workspace_gpu_after_decode_mib\":" << (static_cast<double>(st1.compute_workspace_gpu) / (1024.0 * 1024.0))
           << ",\"ec_res_start\":"; zwaan::bench::json_emit_opt(js, ec_res_start);
        std::optional<uint64_t> d_ec_hits, d_ec_miss, d_ec_promo, d_ec_evict;
        if (has_ec) {
            const auto ec1 = runner->expert_cache()->stats();
            d_ec_hits  = ec1.hits >= ec0.hits ? (ec1.hits - ec0.hits) : ec1.hits;
            d_ec_miss  = ec1.misses >= ec0.misses ? (ec1.misses - ec0.misses) : ec1.misses;
            d_ec_promo = ec1.promotions_completed >= ec0.promotions_completed ? (ec1.promotions_completed - ec0.promotions_completed) : ec1.promotions_completed;
            d_ec_evict = ec1.evictions >= ec0.evictions ? (ec1.evictions - ec0.evictions) : ec1.evictions;
        }
        js << ",\"ec_trial_hits\":"; zwaan::bench::json_emit_opt_u64(js, d_ec_hits);
        js << ",\"ec_trial_misses\":"; zwaan::bench::json_emit_opt_u64(js, d_ec_miss);
        js << ",\"ec_trial_promos_done\":"; zwaan::bench::json_emit_opt_u64(js, d_ec_promo);
        js << ",\"ec_trial_evictions\":"; zwaan::bench::json_emit_opt_u64(js, d_ec_evict);
        js << ",\"max_token_run\":" << rep.max_run_length
           << ",\"unique_output_tokens\":" << rep.unique_tokens
           << ",\"degenerate_repetition\":" << (rep.degenerate_repetition ? "true" : "false")
           << ",\"cpu_freq_mhz\":"; zwaan::bench::json_emit_opt_double(js, zwaan::bench::read_cpu0_freq_mhz());
        js << ",\"gpu_clock_sm_mhz\":null,\"gpu_util_pct\":null";
        if (opt.emit_per_token_latency) {
            js << ",\"itl_ms\":[";
            for (size_t k = 0; k < itl_ms.size(); ++k) { if (k) js << ","; js << itl_ms[k]; }
            js << "]";
        }
        js << ",\"gen_tokens\":[";
        for (size_t k = 0; k < gen.size(); ++k) {
            if (k) js << ",";
            js << gen[k];
        }
        js << "]}\n";
        out << js.str();
        out.flush();
        if (fout.is_open()) {
            std::printf("[%s t%d] %s %s pp=%.2f t/s (%.1f ms) dec=%.2f t/s (p50=%.2f p95=%.2f ms) vram=%.0fM rss=%.0fM h2d=%.0fM\n",
                        opt.tag.c_str(), trial_idx, arch.arch_name.c_str(), opt.mode.c_str(),
                        prefill_tps, ttft_ms, decode_tps, pct_sorted(itl_ms, 50.0), pct_sorted(itl_ms, 95.0),
                        free0 - free1, rss_mib, static_cast<double>(d_h2d) / (1024.0 * 1024.0));
        }
    };

    if (opt.warmup) { run_once(-1, true); }
    for (int32_t t = 0; t < opt.trials; ++t) { run_once(t, false); }
    if (opt.routing_ring && !opt.export_trace.empty()) {
        const uint32_t tflags = (opt.mode == "moe-cpu") ? 1u : (opt.mode == "gpu" ? 2u : 0u);
        if (!runner->write_routing_trace_argetrc_v1(opt.export_trace, opt.model_sha256, tflags)) {
            std::fprintf(stderr, "failed to write routing trace to %s\n", opt.export_trace.c_str());
            return 1;
        }
    }
    return 0;
}
