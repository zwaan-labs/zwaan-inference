// Zwaan Z4.3 Matched Benchmark, True-Parity & Real Routing Telemetry Harness.
// Links libllama 1579b02 strictly as an independent differential oracle / reference comparator.

#include "zwaan_arch_desc.h"
#include "zwaan_moe_streamer.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
#include "llama.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <vector>

using namespace zwaan::native;

namespace {

uint64_t read_proc_mib(const char * key) {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(f, line)) {
        if (line.compare(0, klen, key) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str() + klen, " %llu", reinterpret_cast<unsigned long long *>(&kb));
            return kb / 1024u;
        }
    }
#else
    (void)key;
#endif
    return 0;
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return std::numeric_limits<float>::infinity(); }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

int32_t argmax_f32(const float * a, size_t n) {
    int32_t best = 0;
    for (size_t i = 1; i < n; ++i) {
        if (a[i] > a[best]) { best = static_cast<int32_t>(i); }
    }
    return best;
}

double cosine_sim(const float * a, const float * b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

struct RoutingCollector {
    int32_t n_layers = 0;
    int32_t n_experts = 0;
    std::vector<std::vector<uint64_t>> hist;
    uint64_t total_slots = 0;
    uint64_t unique_sum = 0;
    uint64_t layer_events = 0;
    uint64_t prev_overlap_sum = 0;
    uint64_t prev_denom_sum = 0;
    std::vector<std::set<int32_t>> prev_active;

    void reset(int32_t nl, int32_t ne) {
        n_layers = nl; n_experts = ne;
        hist.assign(static_cast<size_t>(nl), std::vector<uint64_t>(static_cast<size_t>(ne), 0));
        prev_active.assign(static_cast<size_t>(nl), {});
        total_slots = unique_sum = layer_events = prev_overlap_sum = prev_denom_sum = 0;
    }

    void observe(const std::string & name, const ggml_tensor * t) {
        if (!t || name.rfind("ffn_moe_topk-", 0) != 0 || t->type != GGML_TYPE_I32) { return; }
        const int32_t il = std::atoi(name.c_str() + 13);
        if (il < 0 || il >= n_layers) { return; }
        const size_t n_elem = static_cast<size_t>(ggml_nelements(t));
        std::vector<int32_t> ids(n_elem);
        if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
            ggml_backend_tensor_get(t, ids.data(), 0, n_elem * sizeof(int32_t));
        } else if (t->data) {
            std::memcpy(ids.data(), t->data, n_elem * sizeof(int32_t));
        } else {
            return;
        }
        std::set<int32_t> cur;
        for (int32_t id : ids) {
            if (id >= 0 && id < n_experts) {
                hist[static_cast<size_t>(il)][static_cast<size_t>(id)]++;
                cur.insert(id);
                total_slots++;
            }
        }
        unique_sum += cur.size();
        layer_events++;
        if (!prev_active[static_cast<size_t>(il)].empty()) {
            uint64_t ov = 0;
            for (int32_t id : cur) {
                if (prev_active[static_cast<size_t>(il)].count(id)) { ov++; }
            }
            prev_overlap_sum += ov;
            prev_denom_sum += cur.size();
        }
        prev_active[static_cast<size_t>(il)] = std::move(cur);
    }

    void print_summary(const std::string & tag) const {
        if (layer_events == 0) { return; }
        double avg_uniq = static_cast<double>(unique_sum) / static_cast<double>(layer_events);
        double avg_slots = static_cast<double>(total_slots) / static_cast<double>(layer_events);
        double step_reuse = prev_denom_sum > 0 ? 100.0 * static_cast<double>(prev_overlap_sum) / static_cast<double>(prev_denom_sum) : 0.0;
        // Compute top-10% concentration and touched experts averaged over layers
        double top10_share_sum = 0.0, touched_pct_sum = 0.0;
        int32_t used_layers = 0;
        for (int32_t il = 0; il < n_layers; ++il) {
            std::vector<uint64_t> c = hist[static_cast<size_t>(il)];
            uint64_t sum = std::accumulate(c.begin(), c.end(), uint64_t{0});
            if (sum == 0) { continue; }
            used_layers++;
            size_t touched = 0;
            for (uint64_t v : c) { if (v > 0) { touched++; } }
            touched_pct_sum += 100.0 * static_cast<double>(touched) / static_cast<double>(n_experts);
            std::sort(c.begin(), c.end(), std::greater<uint64_t>());
            size_t k10 = std::max<size_t>(1, static_cast<size_t>(n_experts) / 10);
            uint64_t t10 = std::accumulate(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(k10), uint64_t{0});
            top10_share_sum += 100.0 * static_cast<double>(t10) / static_cast<double>(sum);
        }
        std::printf("[ROUTING %s] layers=%d events=%llu avg_slots/ev=%.1f avg_uniq/ev=%.1f (%.1f%% of E=%d) touched=%.1f%% top10pct_mass=%.1f%% prev_step_reuse=%.1f%%\n",
                    tag.c_str(), used_layers,
                    static_cast<unsigned long long>(layer_events),
                    avg_slots, avg_uniq, 100.0 * avg_uniq / std::max(1, n_experts), n_experts,
                    used_layers ? touched_pct_sum / used_layers : 0.0,
                    used_layers ? top10_share_sum / used_layers : 0.0,
                    step_reuse);
    }
};

std::string build_long_prompt(int32_t target_tokens, const ZwaanTokenizer * tok, bool add_bos, std::vector<int32_t> & ids_out) {
    const std::string base =
        "Explain how memory bandwidth, PCIe transfer latency, double buffering, expert routing skew, "
        "and sparse attention pooling affect mixture-of-experts inference throughput on a 4 GB laptop GPU "
        "paired with 32 GB of host RAM. ";
    std::string text;
    while (true) {
        text += base;
        ids_out = tok->encode(text, add_bos, false);
        if (static_cast<int32_t>(ids_out.size()) >= target_tokens) {
            ids_out.resize(static_cast<size_t>(target_tokens));
            return text;
        }
    }
}

void run_oracle(const std::string & model_path, const std::vector<int32_t> & prompt_ids,
                int32_t n_ctx, int32_t n_gen, int32_t ngl, bool force_cpu_ops,
                const std::string & label,
                std::vector<float> & out_logits, std::vector<int32_t> & out_gen,
                double & out_pp_ms, double & out_dec_ms) {
#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    mp.use_extra_bufts = !force_cpu_ops;
    llama_model * lmodel = llama_model_load_from_file(model_path.c_str(), mp);
    if (!lmodel) { std::printf("[%s] llama_model_load failed\n", label.c_str()); return; }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx);
    cp.n_batch = 256;
    cp.n_ubatch = 256;
    cp.n_threads = 4;
    cp.n_threads_batch = 8;
    cp.flash_attn_type = force_cpu_ops ? LLAMA_FLASH_ATTN_TYPE_DISABLED : LLAMA_FLASH_ATTN_TYPE_AUTO;
    cp.offload_kqv = !force_cpu_ops;
    cp.op_offload = !force_cpu_ops;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    llama_context * lctx = llama_init_from_model(lmodel, cp);
    if (!lctx) { llama_model_free(lmodel); std::printf("[%s] llama_init failed\n", label.c_str()); return; }

    const int32_t np = static_cast<int32_t>(prompt_ids.size());
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(lmodel));
    llama_batch batch = llama_batch_init(std::max(np, 256), 0, 1);

    const auto tp0 = std::chrono::steady_clock::now();
    int32_t off = 0;
    while (off < np) {
        const int32_t chunk = std::min(256, np - off);
        batch.n_tokens = chunk;
        for (int32_t i = 0; i < chunk; ++i) {
            batch.token[i] = prompt_ids[static_cast<size_t>(off + i)];
            batch.pos[i] = off + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (off + i == np - 1) ? 1 : 0;
        }
        if (llama_decode(lctx, batch) != 0) {
            std::printf("[%s] prefill failed\n", label.c_str());
            llama_batch_free(batch); llama_free(lctx); llama_model_free(lmodel);
            return;
        }
        off += chunk;
    }
    out_pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    const float * lg = llama_get_logits_ith(lctx, -1);
    out_logits.assign(lg, lg + nv);
    out_gen.clear();
    int32_t tok = argmax_f32(out_logits.data(), out_logits.size());
    out_gen.push_back(tok);

    const auto td0 = std::chrono::steady_clock::now();
    int32_t pos = np;
    for (int32_t s = 0; s < n_gen - 1; ++s) {
        batch.n_tokens = 1;
        batch.token[0] = tok;
        batch.pos[0] = pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(lctx, batch) != 0) { break; }
        const float * lgs = llama_get_logits_ith(lctx, 0);
        tok = argmax_f32(lgs, static_cast<size_t>(nv));
        out_gen.push_back(tok);
    }
    out_dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    const double pp_tps = out_pp_ms > 0 ? np * 1000.0 / out_pp_ms : 0.0;
    const double dc_tps = (out_gen.size() > 1 && out_dec_ms > 0) ? (out_gen.size() - 1) * 1000.0 / out_dec_ms : 0.0;
    std::printf("[%s] pp=%d %.1fms (%.2f t/s) | dec=%zu %.1fms (%.2f t/s) | rss=%lluMiB | gen=[",
                label.c_str(), np, out_pp_ms, pp_tps, out_gen.size(), out_dec_ms, dc_tps,
                static_cast<unsigned long long>(read_proc_mib("VmRSS:")));
    for (size_t i = 0; i < std::min<size_t>(10, out_gen.size()); ++i) {
        std::printf("%s%d", i ? "," : "", out_gen[i]);
    }
    std::printf("]\n");

    llama_batch_free(batch);
    llama_free(lctx);
    llama_model_free(lmodel);
#else
    (void)model_path; (void)prompt_ids; (void)n_ctx; (void)n_gen; (void)ngl;
    (void)force_cpu_ops; (void)label; (void)out_logits; (void)out_gen; (void)out_pp_ms; (void)out_dec_ms;
#endif
}

void bench_one(const std::string & name, const std::string & path,
               int32_t n_ctx, int32_t prompt_len, int32_t n_gen,
               int32_t ngl_native, uint64_t stage_bytes, bool do_stream, bool do_routing,
               bool do_cpu_oracle, bool do_gpu_oracle, bool do_qsa_sweep,
               ggml_backend_dev_t gpu_dev) {
    std::printf("\n============================================================\n");
    std::printf("BENCH: %s (ctx=%d pp=%d gen=%d ngl=%d stage=%lluMiB)\n",
                name.c_str(), n_ctx, prompt_len, n_gen, ngl_native,
                static_cast<unsigned long long>(stage_bytes >> 20));
    std::printf("============================================================\n");

    WeightMaterializeOptions wo{};
    wo.gpu_device = (ngl_native > 0) ? gpu_dev : nullptr;
    wo.n_gpu_layers = ngl_native;
    wo.offload_routed_experts = false;
    wo.offload_tok_embd = false;
    std::unique_ptr<NativeWeightModel> model;
    auto lr = NativeWeightModel::load(path, wo, model);
    if (!lr.ok) { std::printf("[LOAD FAIL] %s\n", lr.error.c_str()); return; }
    const auto & arch = model->arch();

    std::unique_ptr<ZwaanTokenizer> tok;
    auto tr = ZwaanTokenizer::load(model->gguf(), tok);
    std::vector<int32_t> prompt_ids;
    if (tr.ok && tok) {
        build_long_prompt(prompt_len, tok.get(), arch.add_bos_token, prompt_ids);
    } else {
        for (int32_t i = 0; i < prompt_len; ++i) { prompt_ids.push_back(10 + (i % 100)); }
    }
    std::printf("[META] arch=%s L=%lld E=%lld k=%lld gpu_alloc=%.1fMiB mmap=%.1fMiB tok_on_gpu=%d out_on_gpu=%d\n",
                arch_kind_name(arch.kind),
                static_cast<long long>(arch.n_layers), static_cast<long long>(arch.moe.n_expert),
                static_cast<long long>(arch.moe.n_expert_used),
                model->stats().gpu_alloc_bytes / 1048576.0,
                model->stats().cpu_zero_copy_bytes / 1048576.0,
                model->stats().tok_embd_on_gpu ? 1 : 0,
                model->stats().output_on_gpu ? 1 : 0);

    std::vector<float> ref_base_logits;
    std::vector<int32_t> ref_base_gen;

    auto run_native = [&](const char * mlabel, MoEPlacementPolicy pol, uint64_t sb, bool observe_routing, bool save_base) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = n_ctx;
        cc.n_ubatch = std::min<int32_t>(n_ctx, 256);
        cc.paged_kv = true;
        cc.paged_block_size = 16;
        cc.n_threads = 4;
        cc.n_threads_batch = 8;
        cc.kv_type_k = GGML_TYPE_F16;
        cc.kv_type_v = GGML_TYPE_F16;
        cc.attn_dispatch = AttentionDispatch::Auto;
        cc.moe_policy = pol;
        cc.moe_vram_stage_budget_bytes = sb;
        cc.moe_host_pin_budget_bytes = sb;
        cc.moe_ring_slots = 2;
        cc.moe_async_prefetch = true;
        cc.vram_reserve_bytes = 256ULL << 20;

        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*model, cc, runner);
        if (!cr.ok()) {
            std::printf("[%s %s] REJECTED: %s\n", name.c_str(), mlabel, cr.error.c_str());
            return;
        }
        RoutingCollector rc;
        if (observe_routing && arch.moe.enabled) {
            rc.reset(static_cast<int32_t>(arch.n_layers), static_cast<int32_t>(arch.moe.n_expert));
            runner->set_node_observer(
                [&](const std::string & nm, const ggml_tensor * t) { rc.observe(nm, t); },
                [](const std::string & nm) { return nm.rfind("ffn_moe_topk-", 0) == 0; });
        }

        const auto est = runner->memory_estimate();
        size_t vf = 0, vt = 0;
        if (gpu_dev) { ggml_backend_dev_memory(gpu_dev, &vf, &vt); }

        const auto tp0 = std::chrono::steady_clock::now();
        auto pr = runner->eval_seq_tokens(0, prompt_ids.data(), prompt_ids.size(), 0, true);
        const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        if (!pr.ok()) {
            std::printf("[%s %s] PREFILL FAIL: %s\n", name.c_str(), mlabel, pr.error.c_str());
            return;
        }
        const int32_t nv = runner->vocab_size();
        const float * lg = runner->logits_data();
        std::vector<float> cur_logits(lg, lg + nv);
        int32_t next_tok = -1;
        runner->sample_greedy(-1, next_tok);
        if (save_base) { ref_base_logits = cur_logits; }

        std::vector<int32_t> gen;
        gen.push_back(next_tok);
        const auto td0 = std::chrono::steady_clock::now();
        int32_t pos = static_cast<int32_t>(prompt_ids.size());
        for (int32_t s = 0; s < n_gen - 1; ++s) {
            auto dr = runner->eval_seq_tokens(0, &next_tok, 1, pos++, true);
            if (!dr.ok()) { break; }
            runner->sample_greedy(-1, next_tok);
            gen.push_back(next_tok);
        }
        const double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (save_base) { ref_base_gen = gen; }

        const double pp_tps = pp_ms > 0 ? prompt_ids.size() * 1000.0 / pp_ms : 0.0;
        const double dc_tps = (gen.size() > 1 && dec_ms > 0) ? (gen.size() - 1) * 1000.0 / dec_ms : 0.0;
        std::printf("[%s %s] pp=%zu %.1fms (%.2f t/s) | dec=%zu %.1fms (%.2f t/s) | free_vram=%.0fMiB rss=%lluMiB hwm=%lluMiB ring=%.0fMiB qsa=%d | gen=[",
                    name.c_str(), mlabel, prompt_ids.size(), pp_ms, pp_tps, gen.size(), dec_ms, dc_tps,
                    vf / 1048576.0,
                    static_cast<unsigned long long>(read_proc_mib("VmRSS:")),
                    static_cast<unsigned long long>(read_proc_mib("VmHWM:")),
                    est.staging_vram_ring_bytes / 1048576.0,
                    runner->qsa_active() ? 1 : 0);
        for (size_t i = 0; i < std::min<size_t>(10, gen.size()); ++i) {
            std::printf("%s%d", i ? "," : "", gen[i]);
        }
        std::printf("]\n");
        if (!save_base && !ref_base_logits.empty()) {
            std::printf("  parity vs %s: max_abs=%.3e cos=%.6f argmax=%d vs %d\n",
                        "base", max_abs_diff(cur_logits.data(), ref_base_logits.data(), cur_logits.size()),
                        cosine_sim(cur_logits.data(), ref_base_logits.data(), cur_logits.size()),
                        argmax_f32(cur_logits.data(), cur_logits.size()),
                        argmax_f32(ref_base_logits.data(), ref_base_logits.size()));
        }
        if (tok && !gen.empty()) {
            std::string dec_txt = tok->decode(gen.data(), gen.size(), true);
            for (char & c : dec_txt) { if (c == '\n' || c == '\r') { c = ' '; } }
            std::printf("  text: \"%s\"\n", dec_txt.c_str());
        }
        if (runner->moe_streamer()) {
            auto xs = runner->moe_streamer()->extended_stats();
            if (xs.base.dma_bytes_h2d > 0) {
                const double tot_toks = static_cast<double>(prompt_ids.size() + (gen.size() > 1 ? gen.size() - 1 : 0));
                std::printf("  STREAMER h2d=%.1fMiB (%.1fMB/tok) xfer=%.1fms wait=%.2fms overlap=%.1fms bw=%.2fGB/s hits=%llu misses=%llu\n",
                            xs.base.dma_bytes_h2d / 1048576.0,
                            (xs.base.dma_bytes_h2d / 1048576.0) / std::max(1.0, tot_toks),
                            xs.total_transfer_us / 1000.0,
                            xs.base.dma_wait_us / 1000.0,
                            xs.overlap_us / 1000.0,
                            xs.effective_h2d_gbps,
                            static_cast<unsigned long long>(xs.base.stage_hits),
                            static_cast<unsigned long long>(xs.base.stage_misses));
            }
        }
        if (observe_routing) { rc.print_summary(name + " " + mlabel); }
    };

    if (do_qsa_sweep && arch.indexer.enabled) {
        const int32_t ctxs[] = {2048, 4096, 8192, 16384, 32768};
        for (int32_t cx : ctxs) {
            Qwen2ContextConfig cc{};
            cc.n_ctx = cx; cc.n_ubatch = 256; cc.paged_kv = true; cc.paged_block_size = 16;
            cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
            cc.moe_policy = MoEPlacementPolicy::CpuExperts;
            cc.vram_reserve_bytes = 256ULL << 20;
            std::unique_ptr<Qwen2Runner> r;
            auto cr = Qwen2Runner::create(*model, cc, r);
            if (cr.ok()) {
                auto est = r->memory_estimate();
                std::printf("[REAL QSA CTX=%d] OK qsa=%d kv=%.1fMiB recr=%.1fMiB qsa_kpool=%.1fMiB ws=%.1fMiB\n",
                            cx, r->qsa_active() ? 1 : 0,
                            est.kv_cache_bytes / 1048576.0, est.recurrent_state_bytes / 1048576.0,
                            est.qsa_kpool_bytes / 1048576.0, est.compute_workspace_gpu / 1048576.0);
            } else {
                std::printf("[REAL QSA CTX=%d] REJECTED: %s\n", cx, cr.error.c_str());
            }
        }
    }

    run_native("CpuExperts", MoEPlacementPolicy::CpuExperts, 0, do_routing, true);
    if (do_stream && gpu_dev) {
        run_native("GpuStreamLM", MoEPlacementPolicy::GpuStreamLayerMajor, stage_bytes, false, false);
        run_native("Mixed", MoEPlacementPolicy::Mixed, stage_bytes, false, false);
    }

    // Drop native model before loading oracle to keep peak RAM safe.
    model.reset();

    if (do_cpu_oracle && !ref_base_logits.empty()) {
        std::vector<float> ol; std::vector<int32_t> og; double op = 0, od = 0;
        run_oracle(path, prompt_ids, n_ctx, n_gen, 0, true, name + " ORACLE-CPU-PURE", ol, og, op, od);
        if (!ol.empty()) {
            size_t exact_g = 0;
            for (size_t i = 0; i < std::min(ref_base_gen.size(), og.size()); ++i) {
                if (ref_base_gen[i] == og[i]) { exact_g++; } else { break; }
            }
            std::printf("  diff vs ORACLE-CPU-PURE: max_abs=%.3e cos=%.6f argmax=%d vs %d greedy_prefix=%zu/%zu\n",
                        max_abs_diff(ref_base_logits.data(), ol.data(), ref_base_logits.size()),
                        cosine_sim(ref_base_logits.data(), ol.data(), ref_base_logits.size()),
                        argmax_f32(ref_base_logits.data(), ref_base_logits.size()),
                        argmax_f32(ol.data(), ol.size()), exact_g, ref_base_gen.size());
        }
    }
    if (do_gpu_oracle && !ref_base_logits.empty()) {
        std::vector<float> ol; std::vector<int32_t> og; double op = 0, od = 0;
        run_oracle(path, prompt_ids, n_ctx, n_gen, ngl_native, false, name + " ORACLE-ARGUS-HYBRID", ol, og, op, od);
        if (!ol.empty()) {
            size_t exact_g = 0;
            for (size_t i = 0; i < std::min(ref_base_gen.size(), og.size()); ++i) {
                if (ref_base_gen[i] == og[i]) { exact_g++; } else { break; }
            }
            std::printf("  diff vs ORACLE-ARGUS-HYBRID: max_abs=%.3e cos=%.6f argmax=%d vs %d greedy_prefix=%zu/%zu\n",
                        max_abs_diff(ref_base_logits.data(), ol.data(), ref_base_logits.size()),
                        cosine_sim(ref_base_logits.data(), ol.data(), ref_base_logits.size()),
                        argmax_f32(ref_base_logits.data(), ref_base_logits.size()),
                        argmax_f32(ol.data(), ol.size()), exact_g, ref_base_gen.size());
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    ensure_ggml_backends_loaded();
    std::string target = "all";
    int32_t n_ctx = 512, pp = 20, gen = 16;
    bool do_stream = true, do_routing = true, do_cpu_oracle = false, do_gpu_oracle = false, do_qsa_sweep = false;
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--model" && i + 1 < argc) { target = argv[++i]; }
        else if (a == "--ctx" && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if (a == "--pp" && i + 1 < argc) { pp = std::atoi(argv[++i]); }
        else if (a == "--gen" && i + 1 < argc) { gen = std::atoi(argv[++i]); }
        else if (a == "--no-stream") { do_stream = false; }
        else if (a == "--no-routing") { do_routing = false; }
        else if (a == "--cpu-oracle") { do_cpu_oracle = true; }
        else if (a == "--gpu-oracle") { do_gpu_oracle = true; }
        else if (a == "--qsa-sweep") { do_qsa_sweep = true; }
        else if (a == "--cpu-only") { cpu_only = true; do_stream = false; }
    }
    ggml_backend_dev_t gpu_dev = cpu_only ? nullptr : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev) { std::printf("[HW] GPU=%s\n", ggml_backend_dev_description(gpu_dev)); }

    if (target == "all" || target == "olmoe") {
        bench_one("OLMoE-1B-7B-Q2_K", "scratch/models/z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf",
                  n_ctx, pp, gen, cpu_only ? 0 : 99, 512ULL << 20, do_stream, do_routing,
                  do_cpu_oracle, do_gpu_oracle, false, gpu_dev);
    }
    if (target == "all" || target == "gemma26") {
        bench_one("Gemma4-26B-A4B-Q4_0", "scratch/models/gemma-4-26B_q4_0-it.gguf",
                  n_ctx, pp, gen, cpu_only ? 0 : 99, 1280ULL << 20, do_stream, do_routing,
                  do_cpu_oracle, do_gpu_oracle, false, gpu_dev);
    }
    if (target == "all" || target == "qwen4") {
        // Explicit ngl=40 keeps tok_embd (540 MiB) + output (540 MiB) on CPU so 2-slot 864 MiB ring fits 4 GB VRAM!
        bench_one("Qwen4-35B-A3B-Q4_K_M", "scratch/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                  n_ctx, pp, gen, cpu_only ? 0 : 40, 1024ULL << 20, do_stream, do_routing,
                  do_cpu_oracle, do_gpu_oracle, do_qsa_sweep, gpu_dev);
    }
    return 0;
}
