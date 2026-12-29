// Zwaan Z10-Final S2 Phase 2 Targeted Correctness Diagnostic Tool.
// Sub-modes: determinism | expert-bytes | z4k-parity | spec-div-diag.
// Emits structured JSONL; zero public ABI changes, zero GGML patches.

#include "zwaan_engine.h"
#include "zwaan_expert_cache.h"
#include "zwaan_native_abi_internal.h"
#include "zwaan_native_q4k.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_spec.h"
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
#include <string>
#include <utility>
#include <vector>

using namespace zwaan::native;

namespace {

FILE * g_out = nullptr;

void emit(const std::string & s) {
    std::fputs(s.c_str(), stdout); std::fputc('\n', stdout); std::fflush(stdout);
    if (g_out) { std::fputs(s.c_str(), g_out); std::fputc('\n', g_out); std::fflush(g_out); }
}

std::string jesc(const std::string & s) {
    std::string o("\"");
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(static_cast<char>(c)); }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if (c < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", c); o += b; }
        else o.push_back(static_cast<char>(c));
    }
    o.push_back('"'); return o;
}

uint64_t fnv1a_bytes(const void * data, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    const auto * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

std::string hex64(uint64_t h) {
    char b[17]; std::snprintf(b, sizeof(b), "%016llx", static_cast<unsigned long long>(h)); return b;
}

std::string fnv1a_toks(const std::vector<int32_t> & toks) {
    return hex64(fnv1a_bytes(toks.data(), toks.size() * sizeof(int32_t)));
}

std::string fmt_i32_vec(const std::vector<int32_t> & v, size_t limit = 0) {
    std::string s("[");
    const size_t n = (limit > 0 && limit < v.size()) ? limit : v.size();
    for (size_t i = 0; i < n; ++i) { if (i) s.push_back(','); s += std::to_string(v[i]); }
    return s + "]";
}

std::vector<std::pair<int32_t, float>> topk_logits(const float * d, int32_t nv, int k) {
    std::vector<std::pair<int32_t, float>> v;
    if (!d || nv <= 0 || k <= 0) { return v; }
    v.reserve(static_cast<size_t>(nv));
    for (int32_t i = 0; i < nv; ++i) {
        if (std::isfinite(d[i])) { v.emplace_back(i, d[i]); }
    }
    const size_t kk = std::min(static_cast<size_t>(k), v.size());
    std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(kk), v.end(),
                      [](const auto & a, const auto & b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    v.resize(kk);
    return v;
}

std::string fmt_tk(const std::vector<std::pair<int32_t, float>> & v) {
    std::string s("["); char b[48];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(b, sizeof(b), "%s[%d,%.6f]", i ? "," : "", v[i].first, v[i].second);
        s += b;
    }
    return s + "]";
}

double top_margin(const std::vector<std::pair<int32_t, float>> & v) {
    return (v.size() >= 2) ? (double(v[0].second) - double(v[1].second)) : -1.0;
}

uint32_t method_from_name(const std::string & nm) {
    if (nm == "ngram") return ZWAAN_SPEC_METHOD_NGRAM;
    if (nm == "native_mtp") return ZWAAN_SPEC_METHOD_NATIVE_MTP;
    if (nm == "eagle3") return ZWAAN_SPEC_METHOD_EAGLE3;
    if (nm == "gemma4_assistant") return ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT;
    if (nm == "dflash2") return ZWAAN_SPEC_METHOD_DFLASH2;
    return ZWAAN_SPEC_METHOD_NONE;
}

uint64_t hash_kv_state(const Qwen2Runner & r, const ModelArchDesc & arch, int32_t seq_id, int32_t pos_end_excl) {
    if (pos_end_excl <= 0) { return 0; }
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](const void * p, size_t n) {
        const auto * b = static_cast<const uint8_t *>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
    };
    std::vector<int32_t> owned_layers;
    for (int32_t il = 0; il < arch.n_layers; ++il) {
        if (arch.kv_source_at(il) == -1) { owned_layers.push_back(il); }
    }
    if (owned_layers.empty()) { return 0; }
    std::vector<int32_t> sample;
    sample.push_back(owned_layers.front());
    if (owned_layers.size() > 2) { sample.push_back(owned_layers[owned_layers.size() / 2]); }
    if (owned_layers.size() > 1) { sample.push_back(owned_layers.back()); }
    if (!r.uses_paged_kv()) {
        const auto & kv = r.kv_cache();
        std::vector<uint8_t> kb, vb;
        for (int32_t il : sample) {
            const int32_t cap = kv.is_swa_ring_active() ? kv.swa_kv_capacity() : kv.kv_size_padded();
            const int32_t nrows = std::min(pos_end_excl, cap);
            mix(&il, sizeof(il));
            if (kv.is_swa_ring_active()) {
                for (int32_t c = 0; c < cap; ++c) {
                    const int32_t cp = kv.swa_cell_pos(c);
                    if (cp >= 0 && cp < pos_end_excl) { mix(&c, sizeof(c)); mix(&cp, sizeof(cp)); }
                }
            }
            if (kv.copy_layer_k_to_host(il, nrows, kb)) { mix(kb.data(), kb.size()); }
            if (kv.copy_layer_v_to_host(il, nrows, vb)) { mix(vb.data(), vb.size()); }
        }
    } else {
        const auto & pkv = r.paged_kv_cache();
        std::vector<uint32_t> slots;
        pkv.seq_block_slots(seq_id, slots);
        const uint32_t bs = pkv.block_size();
        const KvTier tier = pkv.default_exec_tier();
        std::vector<uint8_t> buf;
        for (int32_t il : sample) {
            ggml_tensor * kt = pkv.k_layer(il, tier);
            ggml_tensor * vt = pkv.v_layer(il, tier);
            if (!kt || !vt) { continue; }
            mix(&il, sizeof(il));
            const size_t rb_k = kt->nb[1];
            const size_t rb_v = vt->nb[1];
            for (int32_t p = 0; p < pos_end_excl; ++p) {
                const size_t lb = static_cast<size_t>(p) / bs;
                if (lb >= slots.size() || slots[lb] == std::numeric_limits<uint32_t>::max()) { continue; }
                const size_t cell = static_cast<size_t>(slots[lb] * bs + (static_cast<uint32_t>(p) % bs));
                buf.resize(rb_k);
                ggml_backend_tensor_get(kt, buf.data(), cell * rb_k, rb_k);
                mix(buf.data(), rb_k);
                buf.resize(rb_v);
                ggml_backend_tensor_get(vt, buf.data(), cell * rb_v, rb_v);
                mix(buf.data(), rb_v);
            }
        }
    }
    return h;
}

uint64_t hash_recr_state(const Qwen2Runner & r, int32_t seq_id) {
    if (!r.has_recurrent_state()) { return 0; }
    uint64_t cs = 0;
    if (r.recurrent_state().compute_seq_checksum(seq_id, cs, nullptr) != RecurrentStatus::Ok) { return 0; }
    return cs;
}

void set_env_opt(const char * k, const std::string & v) {
    if (!v.empty()) { setenv(k, v.c_str(), 1); }
}

struct DiagArgs {
    std::string mode, model, draft, method, arm, workload, scenario = "matrix", jsonl_out;
    std::string repack = "native", ec_mode = "lfu", ec_slots = "2048", oo = "auto", ple_storage, hybrid_split, d2d = "1";
    int ngl = 99, cpu_moe = 1, fa = 1, paged_kv = 1, ctx = 512, pp = 64, gen = 64, trials = 3, threads = 4, topk = 5;
};

int run_determinism(const DiagArgs & a) {
    set_env_opt("ZWAAN_CPU_REPACK", a.repack);
    set_env_opt("ZWAAN_EXPERT_CACHE_MODE", a.ec_mode);
    set_env_opt("ZWAAN_EXPERT_CACHE_SLOTS", a.ec_slots);
    set_env_opt("ZWAAN_SCHED_OP_OFFLOAD", a.oo);
    set_env_opt("ZWAAN_PLE_STORAGE", a.ple_storage);
    set_env_opt("ZWAAN_HYBRID_SPLIT", a.hybrid_split);
    set_env_opt("ZWAAN_RECR_D2D_BACKUP", a.d2d);

    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr; zwaan_context_t * ctx = nullptr;
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    auto mp = zwaan_model_default_params();
    mp.n_gpu_layers = a.ngl; mp.n_cpu_moe = (a.ngl > 0 && a.cpu_moe) ? 99 : -1; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || zwaan_model_load(eng, a.model.c_str(), &mp, &mod) != ZWAAN_STATUS_OK) {
        emit("{\"type\":\"fatal\",\"mode\":\"determinism\",\"err\":" + jesc(zwaan_last_error_message()) + "}");
        if (eng) zwaan_engine_free(eng);
        return 1;
    }
    auto cp = zwaan_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(a.ctx); cp.n_batch = static_cast<uint32_t>(std::min(a.ctx, 512));
    cp.n_ubatch = cp.n_batch; cp.n_seq_max = 1; cp.n_threads = a.threads; cp.n_threads_batch = std::max(a.threads, 8);
    cp.kv_offload = (a.ngl > 0); cp.flash_attn = (a.fa != 0); cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_status_t crc = ZWAAN_STATUS_OK;
    if (a.paged_kv != 0) {
        auto pp = zwaan_paged_kv_default_params();
        crc = zwaan_context_create_paged(mod, &cp, &pp, &ctx);
    } else {
        crc = zwaan_context_create(mod, &cp, &ctx);
    }
    if (crc != ZWAAN_STATUS_OK || !ctx || !ctx->runner) {
        emit("{\"type\":\"fatal\",\"mode\":\"determinism\",\"err\":" + jesc(zwaan_last_error_message()) + "}");
        zwaan_model_free(mod); zwaan_engine_free(eng);
        return 1;
    }
    auto & runner = *ctx->runner;
    const auto & arch = mod->weights->arch();
    const auto & ws = mod->weights->stats();
    const int32_t vlim = std::max(128, std::min(static_cast<int32_t>(arch.n_vocab), 50000));
    std::vector<int32_t> prompt(static_cast<size_t>(a.pp));
    for (int i = 0; i < a.pp; ++i) prompt[static_cast<size_t>(i)] = 100 + ((i * 97 + 17) % (vlim - 100));

    struct TrialRec {
        std::vector<int32_t> toks;
        std::vector<std::vector<std::pair<int32_t, float>>> topks;
        std::vector<uint64_t> recr_cs, kv_cs;
    };
    std::vector<TrialRec> recs;
    for (int t = 0; t < a.trials; ++t) {
        TrialRec tr;
        runner.reset();
        const uint64_t zmm0 = q4k::z4k_mul_mat_calls(), zmmid0 = q4k::z4k_mul_mat_id_calls();
        if (!runner.eval_tokens(prompt.data(), prompt.size(), 0, true).ok()) {
            emit("{\"type\":\"fatal\",\"mode\":\"determinism\",\"err\":\"prefill failed\"}"); return 1;
        }
        int32_t tok = 0;
        const float * lp = runner.logits_data(-1);
        auto tk = topk_logits(lp, runner.vocab_size(), a.topk);
        tok = tk.empty() ? 0 : tk[0].first;
        tr.toks.push_back(tok); tr.topks.push_back(tk);
        tr.recr_cs.push_back(hash_recr_state(runner, 0));
        tr.kv_cs.push_back(hash_kv_state(runner, arch, 0, a.pp));
        for (int g = 1; g < a.gen; ++g) {
            const int32_t pos = a.pp + g - 1;
            if (!runner.eval_tokens(&tok, 1, pos, true).ok()) { break; }
            lp = runner.logits_data(-1);
            tk = topk_logits(lp, runner.vocab_size(), a.topk);
            tok = tk.empty() ? 0 : tk[0].first;
            tr.toks.push_back(tok); tr.topks.push_back(tk);
            tr.recr_cs.push_back(hash_recr_state(runner, 0));
            tr.kv_cs.push_back(hash_kv_state(runner, arch, 0, pos + 1));
        }
        const auto rst = runner.stats();
        const uint64_t d_mm = q4k::z4k_mul_mat_calls() - zmm0;
        const uint64_t d_mmid = q4k::z4k_mul_mat_id_calls() - zmmid0;
        const auto * ec = runner.expert_cache();
        const auto ecs = ec ? ec->stats() : ExpertCacheStats{};
        char b[768];
        std::snprintf(b, sizeof(b),
            "{\"type\":\"determinism_trial\",\"trial\":%d,\"repack_active\":%d,\"repack_q4k\":%u,\"repack_skip\":%s,"
            "\"ple_stg\":%d,\"pp_oo\":%d,\"oo\":%d,\"ec_active\":%d,\"ec_res\":%u,\"ec_hits\":%llu,\"ec_misses\":%llu,"
            "\"ec_ev\":%llu,\"ec_hr\":%.6f,\"z4k_mm\":%llu,\"z4k_mmid\":%llu,\"tokens_fnv1a\":%s,"
            "\"post_pp_recr\":%s,\"post_pp_kv\":%s,\"post_gen_recr\":%s,\"post_gen_kv\":%s,\"gen_tokens\":",
            t, ws.repack_anon_bytes > 0 ? 1 : 0, ws.repack_native_q4k_tensors, jesc(repack_skip_reason_name(ws.repack_skipped_reason)).c_str(),
            runner.ple_storage_active() ? 1 : 0, rst.last_prefill_op_offload_enabled ? 1 : 0, rst.last_op_offload_enabled ? 1 : 0,
            ecs.active ? 1 : 0, ecs.resident_slots, static_cast<unsigned long long>(ecs.hits), static_cast<unsigned long long>(ecs.misses),
            static_cast<unsigned long long>(ecs.evictions), ecs.hit_rate(),
            static_cast<unsigned long long>(d_mm), static_cast<unsigned long long>(d_mmid), jesc(fnv1a_toks(tr.toks)).c_str(),
            jesc(hex64(tr.recr_cs.front())).c_str(), jesc(hex64(tr.kv_cs.front())).c_str(),
            jesc(hex64(tr.recr_cs.back())).c_str(), jesc(hex64(tr.kv_cs.back())).c_str());
        emit(std::string(b) + fmt_i32_vec(tr.toks) + "}");
        recs.push_back(std::move(tr));
    }
    bool all_exact = true;
    for (size_t t = 1; t < recs.size(); ++t) {
        int div = -1;
        const size_t lim = std::min(recs[0].toks.size(), recs[t].toks.size());
        for (size_t s = 0; s < lim; ++s) {
            if (recs[0].toks[s] != recs[t].toks[s]) { div = static_cast<int>(s); break; }
        }
        if (div >= 0) {
            all_exact = false;
            const bool recr_eq = (div == 0) ? true : (recs[0].recr_cs[div - 1] == recs[t].recr_cs[div - 1]);
            const bool kv_eq = (div == 0) ? true : (recs[0].kv_cs[div - 1] == recs[t].kv_cs[div - 1]);
            std::vector<int32_t> pref(recs[0].toks.begin(), recs[0].toks.begin() + div);
            char b[512];
            std::snprintf(b, sizeof(b),
                "{\"type\":\"determinism_div\",\"trial_a\":0,\"trial_b\":%zu,\"step\":%d,"
                "\"recr_match_before\":%s,\"kv_match_before\":%s,\"margin_a\":%.6f,\"margin_b\":%.6f,"
                "\"prefix\":%s,\"top5_a\":%s,\"top5_b\":%s}",
                t, div, recr_eq ? "true" : "false", kv_eq ? "true" : "false",
                top_margin(recs[0].topks[div]), top_margin(recs[t].topks[div]),
                fmt_i32_vec(pref, 16).c_str(), fmt_tk(recs[0].topks[div]).c_str(), fmt_tk(recs[t].topks[div]).c_str());
            emit(b);
        }
    }
    emit(std::string("{\"type\":\"determinism_summary\",\"all_trials_exact\":") + (all_exact ? "true" : "false") +
         ",\"trials\":" + std::to_string(recs.size()) + ",\"ec_mode\":" + jesc(a.ec_mode) +
         ",\"repack\":" + jesc(a.repack) + ",\"oo\":" + jesc(a.oo) + ",\"ple_storage\":" + jesc(a.ple_storage) + "}");
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return 0;
}

int run_expert_bytes(const DiagArgs & a) {
    set_env_opt("ZWAAN_CPU_REPACK", "native");
    set_env_opt("ZWAAN_EXPERT_CACHE_MODE", "lfu");
    set_env_opt("ZWAAN_EXPERT_CACHE_SLOTS", a.ec_slots);
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr; zwaan_context_t * ctx = nullptr;
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    auto mp = zwaan_model_default_params();
    mp.n_gpu_layers = a.ngl; mp.n_cpu_moe = 99; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || zwaan_model_load(eng, a.model.c_str(), &mp, &mod) != ZWAAN_STATUS_OK) {
        emit("{\"type\":\"fatal\",\"mode\":\"expert_bytes\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return 1;
    }
    auto cp = zwaan_context_default_params();
    cp.n_ctx = 512; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = a.threads; cp.n_threads_batch = std::max(a.threads, 8);
    cp.kv_offload = true; cp.flash_attn = true; cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx || !ctx->runner) {
        emit("{\"type\":\"fatal\",\"mode\":\"expert_bytes\",\"err\":" + jesc(zwaan_last_error_message()) + "}");
        zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    auto & runner = *ctx->runner;
    const auto & wm = *mod->weights;
    const auto & arch = wm.arch();
    // Run short prefill + decode so LFU promotes real experts into GPU arena.
    std::vector<int32_t> pr(32); for (int i = 0; i < 32; ++i) pr[static_cast<size_t>(i)] = 100 + i * 7;
    if (runner.eval_tokens(pr.data(), pr.size(), 0, true).ok()) {
        int32_t tok = 0; (void)runner.sample_greedy(-1, tok);
        for (int g = 0; g < 16; ++g) {
            if (!runner.eval_tokens(&tok, 1, 32 + g, true).ok()) break;
            (void)runner.sample_greedy(-1, tok);
        }
    }
    auto * ec = runner.expert_cache();
    if (ec) { ec->flush_promotions(); }
    int checked = 0, mismatches = 0, z4k_checked = 0, gpu_checked = 0;
    std::vector<int32_t> layers = {0};
    if (arch.n_layers > 2) layers.push_back(static_cast<int32_t>(arch.n_layers / 2));
    if (arch.n_layers > 1) layers.push_back(static_cast<int32_t>(arch.n_layers - 1));
    for (int32_t il : layers) {
        const auto & lw = wm.layers()[static_cast<size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        struct Spec { const char * name; ggml_tensor * t; q4k::CustomQ4KMatMulCtx * z4k; bool is_gu; bool is_down; };
        Spec specs[2] = {
            {"ffn_gate_up_exps.weight", lw.ffn_gate_up_exps, lw.ffn_gate_up_exps_z4k, true, false},
            {"ffn_down_exps.weight", lw.ffn_down_exps, lw.ffn_down_exps_z4k, false, true},
        };
        for (const auto & sp : specs) {
            const TensorDesc * td = wm.gguf().find_tensor(p + sp.name);
            if (!td || !sp.t || td->n_dims < 3 || td->ne[2] <= 0) { continue; }
            const int64_t n_exp = td->ne[2];
            const size_t e_bytes = static_cast<size_t>(td->nbytes / static_cast<uint64_t>(n_exp));
            std::vector<uint8_t> raw_buf(e_bytes), z4k_buf(e_bytes), gpu_buf(e_bytes);
            int per_layer_gpu = 0;
            for (int64_t e = 0; e < n_exp && per_layer_gpu < 4; ++e) {
                const int32_t gslot = ec ? ec->lookup_and_acquire(il, static_cast<int32_t>(e), false) : -1;
                if (gslot < 0 && e >= 2) { continue; }
                if (!wm.gguf().read_tensor_slice(*td, static_cast<uint64_t>(e) * e_bytes, e_bytes, raw_buf.data()).ok()) { continue; }
                const uint64_t h_raw = fnv1a_bytes(raw_buf.data(), e_bytes);
                bool z_ok = true, g_ok = true;
                uint64_t h_z = 0, h_g = 0;
                if (sp.z4k && sp.z4k->weight) {
                    q4k::unpack_zwaan_8x8_to_q4_k(sp.z4k->weight->expert_tiles(e), z4k_buf.data(), sp.z4k->weight->k, sp.z4k->weight->m);
                    h_z = fnv1a_bytes(z4k_buf.data(), e_bytes);
                    z_ok = (h_z == h_raw); z4k_checked++;
                }
                if (ec && gslot >= 0) {
                    const auto ar = ec->arena_for_layer(il);
                    ggml_tensor * at = sp.is_gu ? ar.gate_up : (sp.is_down ? ar.down : nullptr);
                    if (at && at->buffer) {
                        const uint32_t aslot = ec->arena_slot_index(gslot);
                        const size_t stride = at->nb[2];
                        if (stride == e_bytes) {
                            ggml_backend_tensor_get(at, gpu_buf.data(), static_cast<size_t>(aslot) * stride, e_bytes);
                            h_g = fnv1a_bytes(gpu_buf.data(), e_bytes);
                            g_ok = (h_g == h_raw); gpu_checked++; per_layer_gpu++;
                        }
                    }
                }
                checked++;
                if (!z_ok || !g_ok) { mismatches++; }
                char b[384];
                std::snprintf(b, sizeof(b),
                    "{\"type\":\"expert_bytes\",\"il\":%d,\"tensor\":%s,\"eid\":%lld,\"gslot\":%d,\"bytes\":%zu,"
                    "\"raw\":%s,\"z4k\":%s,\"gpu\":%s,\"z4k_ok\":%s,\"gpu_ok\":%s}",
                    il, jesc(sp.name).c_str(), static_cast<long long>(e), gslot, e_bytes,
                    jesc(hex64(h_raw)).c_str(), jesc(hex64(h_z)).c_str(), jesc(hex64(h_g)).c_str(),
                    z_ok ? "true" : "false", g_ok ? "true" : "false");
                emit(b);
            }
        }
    }
    emit("{\"type\":\"expert_bytes_summary\",\"checked\":" + std::to_string(checked) +
         ",\"z4k_checked\":" + std::to_string(z4k_checked) + ",\"gpu_checked\":" + std::to_string(gpu_checked) +
         ",\"mismatches\":" + std::to_string(mismatches) + "}");
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return mismatches == 0 ? 0 : 1;
}

double vec_cos(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    double d = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) continue;
        d += double(a[i]) * double(b[i]); na += double(a[i]) * double(a[i]); nb += double(b[i]) * double(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? d / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

double vec_max_abs(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isfinite(a[i]) && std::isfinite(b[i])) m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
    }
    return m;
}

int run_z4k_parity(const DiagArgs & a) {
    // 1. Direct C ABI CPU oracle L=1: repack=0 vs repack=native (proves Z4K actually executed!)
    std::vector<float> lg_rp0, lg_rp1;
    uint64_t rp1_mm = 0, rp1_mmid = 0;
    uint32_t rp1_q4k = 0;
    bool rp1_active = false;
    std::string rp1_skip;
    for (int mode_rp = 0; mode_rp < 2; ++mode_rp) {
        setenv("ZWAAN_CPU_REPACK", mode_rp ? "native" : "0", 1);
        setenv("ZWAAN_EXPERT_CACHE_MODE", "off", 1);
        setenv("ZWAAN_SCHED_OP_OFFLOAD", "0", 1);
        zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr; zwaan_context_t * ctx = nullptr;
        auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
        auto mp = zwaan_model_default_params(); mp.n_gpu_layers = 0; mp.n_cpu_moe = -1; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
        if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || zwaan_model_load(eng, a.model.c_str(), &mp, &mod) != ZWAAN_STATUS_OK) {
            emit("{\"type\":\"fatal\",\"mode\":\"z4k_parity\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return 1;
        }
        const auto & ws = mod->weights->stats();
        auto cp = zwaan_context_default_params();
        cp.n_ctx = 256; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1; cp.n_threads = a.threads; cp.n_threads_batch = std::max(a.threads, 8);
        cp.kv_offload = false; cp.flash_attn = false; cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
        if (zwaan_context_create(mod, &cp, &ctx) == ZWAAN_STATUS_OK && ctx && ctx->runner) {
            if (mode_rp == 1) {
                rp1_active = (ws.repack_anon_bytes > 0);
                rp1_q4k = ws.repack_native_q4k_tensors;
                rp1_skip = repack_skip_reason_name(ws.repack_skipped_reason);
            }
            q4k::reset_z4k_kernel_counters();
            const zwaan_token_t pr[8] = {100, 197, 294, 391, 488, 585, 682, 779};
            if (zwaan_eval_prefill(ctx, 0, pr, 8, 0, true) == ZWAAN_STATUS_OK) {
                zwaan_logits_view_t lv{};
                if (zwaan_context_get_logits_view(ctx, -1, &lv) == ZWAAN_STATUS_OK && lv.data) {
                    (mode_rp ? lg_rp1 : lg_rp0).assign(lv.data, lv.data + lv.vocab_size);
                }
            }
            if (mode_rp == 1) { rp1_mm = q4k::z4k_mul_mat_calls(); rp1_mmid = q4k::z4k_mul_mat_id_calls(); }
            // Direct layer-0 Q4_K expert matmul comparison vs FP32 ref and GGML CPU.
            if (mode_rp == 1) {
                const auto & wm = *mod->weights;
                const auto & lw = wm.layers()[0];
                q4k::CustomQ4KMatMulCtx * zctx = lw.ffn_down_exps_z4k ? lw.ffn_down_exps_z4k : lw.ffn_gate_up_exps_z4k;
                const TensorDesc * td = wm.gguf().find_tensor(lw.ffn_down_exps_z4k ? "blk.0.ffn_down_exps.weight" : "blk.0.ffn_gate_up_exps.weight");
                if (zctx && zctx->weight && td) {
                    const int64_t k = zctx->weight->k, m = zctx->weight->m;
                    std::vector<float> x(static_cast<size_t>(k));
                    for (int64_t i = 0; i < k; ++i) x[static_cast<size_t>(i)] = std::sin(static_cast<float>(i) * 0.017f) * 0.25f;
                    const size_t e_bytes = static_cast<size_t>(td->nbytes / static_cast<uint64_t>(td->ne[2]));
                    std::vector<uint8_t> raw(e_bytes);
                    if (wm.gguf().read_tensor_slice(*td, 0, e_bytes, raw.data()).ok()) {
                        std::vector<float> y_ref(static_cast<size_t>(m)), y_z4k(static_cast<size_t>(m));
                        q4k::matmul_q4_k_ref_f32(raw.data(), x.data(), y_ref.data(), k, m, 1);
                        std::vector<q4k::ZwaanBlockQ8_K> xq(static_cast<size_t>(k / q4k::kQ4KBlockSize));
                        const auto isa = q4k::select_q4k_simd_backend();
                        q4k::quantize_f32_to_zwaan_q8_k_isa(x.data(), xq.data(), k, 1, isa);
                        q4k::matmul_zwaan_q4_kx8_q8_k_slice(zctx->weight->expert_tiles(0), xq.data(), y_z4k.data(), k, m, 1, 0, m / q4k::kQ4KTileRows, isa);
                        char mb[384];
                        std::snprintf(mb, sizeof(mb),
                            "{\"type\":\"z4k_matmul_parity\",\"tensor\":%s,\"isa\":%s,\"k\":%lld,\"m\":%lld,\"max_abs_vs_f32_ref\":%.6f,\"cos_vs_f32_ref\":%.8f}",
                            jesc(td->name).c_str(), jesc(q4k::q4k_simd_backend_name(isa)).c_str(),
                            static_cast<long long>(k), static_cast<long long>(m), vec_max_abs(y_ref, y_z4k), vec_cos(y_ref, y_z4k));
                        emit(mb);
                    }
                }
            }
            zwaan_context_free(ctx);
        }
        zwaan_model_free(mod); zwaan_engine_free(eng);
    }
    const auto t0 = topk_logits(lg_rp0.data(), static_cast<int32_t>(lg_rp0.size()), 5);
    const auto t1 = topk_logits(lg_rp1.data(), static_cast<int32_t>(lg_rp1.size()), 5);
    char b[640];
    std::snprintf(b, sizeof(b),
        "{\"type\":\"z4k_oracle_summary\",\"repack_active\":%s,\"q4k_tensors\":%u,\"skipped_reason\":%s,"
        "\"z4k_mul_mat_calls\":%llu,\"z4k_mul_mat_id_calls\":%llu,\"isa\":%s,"
        "\"max_abs_rp0_vs_rp1\":%.6f,\"cos_rp0_vs_rp1\":%.8f,\"margin_rp0\":%.6f,\"margin_rp1\":%.6f,\"top5_rp0\":%s,\"top5_rp1\":%s}",
        rp1_active ? "true" : "false", rp1_q4k, jesc(rp1_skip).c_str(),
        static_cast<unsigned long long>(rp1_mm), static_cast<unsigned long long>(rp1_mmid),
        jesc(q4k::q4k_simd_backend_name(q4k::select_q4k_simd_backend())).c_str(),
        vec_max_abs(lg_rp0, lg_rp1), vec_cos(lg_rp0, lg_rp1),
        top_margin(t0), top_margin(t1), fmt_tk(t0).c_str(), fmt_tk(t1).c_str());
    emit(b);
    return (rp1_active && rp1_q4k > 0 && (rp1_mm + rp1_mmid) > 0) ? 0 : 1;
}

int run_spec_div_diag(const DiagArgs & a) {
    set_env_opt("ZWAAN_CPU_REPACK", a.repack);
    set_env_opt("ZWAAN_EXPERT_CACHE_MODE", a.ec_mode);
    set_env_opt("ZWAAN_EXPERT_CACHE_SLOTS", a.ec_slots);
    set_env_opt("ZWAAN_SCHED_OP_OFFLOAD", a.oo);
    set_env_opt("ZWAAN_HYBRID_SPLIT", a.hybrid_split);
    set_env_opt("ZWAAN_RECR_D2D_BACKUP", a.d2d);

    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    auto mp = zwaan_model_default_params();
    mp.n_gpu_layers = a.ngl; mp.n_cpu_moe = (a.ngl > 0 && a.cpu_moe) ? 99 : -1; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK || zwaan_model_load(eng, a.model.c_str(), &mp, &mod) != ZWAAN_STATUS_OK) {
        emit("{\"type\":\"fatal\",\"mode\":\"spec_div_diag\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return 1;
    }
    const auto & arch = mod->weights->arch();
    const int32_t ubatch = (a.scenario == "multiturn") ? 8 : std::min(a.ctx, 256);
    auto make_ctx = [&]() -> zwaan_context_t * {
        auto cp = zwaan_context_default_params();
        cp.n_ctx = static_cast<uint32_t>(a.scenario == "multiturn" ? std::min(a.ctx, 192) : a.ctx);
        cp.n_batch = static_cast<uint32_t>(ubatch); cp.n_ubatch = static_cast<uint32_t>(ubatch);
        cp.n_seq_max = 1; cp.n_threads = a.threads; cp.n_threads_batch = std::max(a.threads, 8);
        cp.kv_offload = (a.ngl > 0); cp.flash_attn = (a.fa != 0); cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
        zwaan_context_t * c = nullptr;
        return zwaan_context_create(mod, &cp, &c) == ZWAAN_STATUS_OK ? c : nullptr;
    };
    zwaan_context_t * ctx = make_ctx();
    if (!ctx || !ctx->runner) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    auto & runner = *ctx->runner;

    std::string text = a.workload.empty() ? "Hello world, explain memory bandwidth briefly." : a.workload;
    zwaan_token_t pbuf[512] = {0}; size_t np = 0;
    if (a.scenario == "multiturn") {
        std::string exp = text;
        for (int tries = 0; tries < 4; ++tries) {
            np = 0;
            if (zwaan_tokenize(mod, exp.data(), exp.size(), true, false, pbuf, 512, &np) == ZWAAN_STATUS_OK && np >= 18) break;
            exp += " " + text;
        }
        np = std::min<size_t>(np, 22);
    } else {
        if (zwaan_tokenize(mod, text.data(), text.size(), true, false, pbuf, 512, &np) != ZWAAN_STATUS_OK || np == 0) {
            zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
    }

    struct StepRef { int32_t tok; uint64_t recr; uint64_t kv; std::vector<std::pair<int32_t, float>> top5; };
    auto record_native = [&](const zwaan_token_t * pr, size_t npr, int max_n) -> std::vector<StepRef> {
        std::vector<StepRef> out;
        if (!runner.eval_tokens(pr, npr, 0, true).ok()) { return out; }
        int32_t pos = static_cast<int32_t>(npr);
        for (int s = 0; s < max_n; ++s) {
            const float * lp = runner.logits_data(-1);
            auto tk = topk_logits(lp, runner.vocab_size(), a.topk);
            const int32_t tok = tk.empty() ? 0 : tk[0].first;
            out.push_back({tok, hash_recr_state(runner, 0), hash_kv_state(runner, arch, 0, pos), tk});
            if (s + 1 >= max_n) break;
            if (!runner.eval_tokens(&tok, 1, pos, true).ok()) break;
            pos++;
        }
        return out;
    };

    if (a.scenario == "multiturn") {
        const size_t t1_len = np - 4;
        const zwaan_token_t * t1 = pbuf;
        const zwaan_token_t * t2 = pbuf + t1_len;
        zwaan_context_reset(ctx);
        auto ref1 = record_native(t1, t1_len, 8);
        const zwaan_token_t stop_tok = ref1.size() >= 4 ? ref1[3].tok : -1;
        // Build native turn-1 (stop) + turn-2 reference state snapshots.
        zwaan_context_reset(ctx);
        auto spo = zwaan_spec_session_default_params(); spo.mode = ZWAAN_SPEC_MODE_OFF;
        spo.n_ctx = std::min(a.ctx, 192); spo.n_seq_max = 1; spo.n_threads = a.threads;
        zwaan_spec_session_t * so = nullptr;
        std::vector<zwaan_token_t> sref1(8), sref2(6); size_t ng1 = 0, ng2 = 0;
        if (zwaan_spec_session_create(ctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
            (void)zwaan_spec_session_generate(so, 0, t1, t1_len, 8, (stop_tok >= 0 ? &stop_tok : nullptr), (stop_tok >= 0 ? 1u : 0u), sref1.data(), 8, &ng1, nullptr);
            sref1.resize(ng1);
            const uint64_t t1_recr_ref = hash_recr_state(runner, 0);
            const uint64_t t1_kv_ref = hash_kv_state(runner, arch, 0, static_cast<int32_t>(t1_len + ng1));
            (void)zwaan_spec_session_generate(so, 0, t2, 4, 6, nullptr, 0, sref2.data(), 6, &ng2, nullptr);
            sref2.resize(ng2);
            zwaan_spec_session_free(so);

            // Run companion force turn-1 + turn-2.
            zwaan_context_reset(ctx);
            auto spf = spo; spf.mode = ZWAAN_SPEC_MODE_FORCE; spf.forced_method = method_from_name(a.method); spf.max_draft_tokens = 4;
            zwaan_spec_session_t * sf = nullptr;
            std::vector<zwaan_token_t> got1(8), got2(6); size_t gn1 = 0, gn2 = 0;
            zwaan_spec_session_stats_t st1{}, st2{};
            if (zwaan_spec_session_create(ctx, a.draft.empty() ? nullptr : a.draft.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf) {
                (void)zwaan_spec_session_generate(sf, 0, t1, t1_len, 8, (stop_tok >= 0 ? &stop_tok : nullptr), (stop_tok >= 0 ? 1u : 0u), got1.data(), 8, &gn1, &st1);
                got1.resize(gn1);
                const uint64_t t1_recr_got = hash_recr_state(runner, 0);
                const uint64_t t1_kv_got = hash_kv_state(runner, arch, 0, static_cast<int32_t>(t1_len + gn1));
                (void)zwaan_spec_session_generate(sf, 0, t2, 4, 6, nullptr, 0, got2.data(), 6, &gn2, &st2);
                got2.resize(gn2);
                zwaan_spec_session_free(sf);

                // Emit native L1 top5 + margins on exact turn-2 committed prefix to test numerical drift vs state corruption.
                zwaan_context_reset(ctx);
                std::vector<StepRef> t2_refs;
                std::vector<int32_t> full_pr(t1, t1 + t1_len);
                full_pr.insert(full_pr.end(), sref1.begin(), sref1.end());
                full_pr.insert(full_pr.end(), t2, t2 + 4);
                t2_refs = record_native(full_pr.data(), full_pr.size(), 6);
                int div_t2 = -1;
                for (size_t i = 0; i < std::min(sref2.size(), got2.size()); ++i) {
                    if (sref2[i] != got2[i]) { div_t2 = static_cast<int>(i); break; }
                }
                char b[640];
                std::snprintf(b, sizeof(b),
                    "{\"type\":\"spec_div_diag\",\"scenario\":\"multiturn\",\"method\":%s,\"d2d\":%s,\"ngl\":%d,"
                    "\"t1_eq\":%s,\"t1_recr_match\":%s,\"t1_kv_match\":%s,\"t2_eq\":%s,\"div_t2\":%d,"
                    "\"t1_recr_ref\":%s,\"t1_recr_got\":%s,\"t1_kv_ref\":%s,\"t1_kv_got\":%s,"
                    "\"sref2\":%s,\"got2\":%s,\"div_margin_l1\":%.6f,\"div_top5_l1\":%s}",
                    jesc(a.method).c_str(), jesc(a.d2d).c_str(), a.ngl,
                    (got1 == sref1) ? "true" : "false", (t1_recr_got == t1_recr_ref) ? "true" : "false",
                    (t1_kv_got == t1_kv_ref) ? "true" : "false", (got2 == sref2) ? "true" : "false", div_t2,
                    jesc(hex64(t1_recr_ref)).c_str(), jesc(hex64(t1_recr_got)).c_str(),
                    jesc(hex64(t1_kv_ref)).c_str(), jesc(hex64(t1_kv_got)).c_str(),
                    fmt_i32_vec(sref2).c_str(), fmt_i32_vec(got2).c_str(),
                    (div_t2 >= 0 && static_cast<size_t>(div_t2) < t2_refs.size()) ? top_margin(t2_refs[div_t2].top5) : -1.0,
                    (div_t2 >= 0 && static_cast<size_t>(div_t2) < t2_refs.size()) ? fmt_tk(t2_refs[div_t2].top5).c_str() : "[]");
                emit(b);
            }
        }
    } else {
        zwaan_context_reset(ctx);
        auto refs = record_native(pbuf, np, a.gen);
        zwaan_context_reset(ctx);
        auto spf = zwaan_spec_session_default_params();
        spf.mode = ZWAAN_SPEC_MODE_FORCE;
        spf.forced_method = (a.arm == "ngram_force") ? static_cast<uint32_t>(ZWAAN_SPEC_METHOD_NGRAM)
                          : (a.arm == "native_mtp_force") ? static_cast<uint32_t>(ZWAAN_SPEC_METHOD_NATIVE_MTP)
                          : method_from_name(a.method);
        spf.max_draft_tokens = 4; spf.n_ctx = a.ctx; spf.n_seq_max = 1; spf.n_threads = a.threads;
        zwaan_spec_session_t * sf = nullptr;
        std::vector<zwaan_token_t> got(static_cast<size_t>(a.gen)); size_t gn = 0;
        zwaan_spec_session_stats_t st{};
        const char * dp = (a.arm == "companion_force" && !a.draft.empty()) ? a.draft.c_str() : nullptr;
        auto sc = zwaan_spec_session_create(ctx, dp, &spf, &sf);
        if (sc != ZWAAN_STATUS_OK || !sf) {
            emit("{\"type\":\"spec_div_diag\",\"scenario\":\"matrix\",\"arm\":" + jesc(a.arm) +
                 ",\"status\":\"SESSION_CREATE_FAIL\",\"rc\":" + std::to_string(sc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}");
            zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
        }
        (void)zwaan_spec_session_generate(sf, 0, pbuf, np, static_cast<size_t>(a.gen), nullptr, 0, got.data(), got.size(), &gn, &st);
        got.resize(gn);
        zwaan_spec_session_free(sf);

        int div = -1;
        for (size_t i = 0; i < std::min(refs.size(), got.size()); ++i) {
            if (refs[i].tok != got[i]) { div = static_cast<int>(i); break; }
        }
        // Re-verify native L1 vs multi-token verify (L=2..5) right at the exact first divergent committed prefix!
        double l1_margin = -1.0;
        std::string l1_top5 = "[]";
        bool prefix_recr_match = true, prefix_kv_match = true;
        int32_t ref_tok = -1, got_tok = -1;
        if (div >= 0 && static_cast<size_t>(div) < refs.size()) {
            ref_tok = refs[div].tok; got_tok = got[div];
            l1_margin = top_margin(refs[div].top5); l1_top5 = fmt_tk(refs[div].top5);
            // Replay exact committed prefix on target and compare against single-pass native checksum.
            zwaan_context_reset(ctx);
            std::vector<int32_t> pref(pbuf, pbuf + np);
            for (int i = 0; i < div; ++i) pref.push_back(refs[i].tok);
            if (runner.eval_tokens(pref.data(), pref.size(), 0, true).ok()) {
                prefix_recr_match = (hash_recr_state(runner, 0) == refs[div].recr);
                prefix_kv_match = (hash_kv_state(runner, arch, 0, static_cast<int32_t>(pref.size())) == refs[div].kv);
            }
            // Also test verify L=4 starting at exact committed prefix with PARITY_TRACE_LAYERS=1!
            if (std::getenv("ZWAAN_PARITY_TRACE_LAYERS") && std::strcmp(std::getenv("ZWAAN_PARITY_TRACE_LAYERS"), "1") == 0) {
                const int32_t pos0 = static_cast<int32_t>(pref.size());
                const zwaan_token_t bt[4] = {refs[div].tok, (div + 1 < static_cast<int>(got.size()) ? got[div + 1] : 15), 15, 15};
                const zwaan_pos_t bp[4] = {pos0, pos0 + 1, pos0 + 2, pos0 + 3};
                const zwaan_seq_id_t bs[4] = {0, 0, 0, 0};
                const uint8_t bm[4] = {1, 1, 1, 1};
                zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, 4};
                (void)zwaan_eval_batch(ctx, &bv);
            }
        }
        char b[640];
        std::snprintf(b, sizeof(b),
            "{\"type\":\"spec_div_diag\",\"scenario\":\"matrix\",\"arm\":%s,\"fa\":%d,\"ec\":%s,\"hs\":%s,"
            "\"fd\":%d,\"ref_tok\":%d,\"got_tok\":%d,\"acc\":%llu,\"prop\":%llu,\"rb\":%llu,\"fb\":%llu,"
            "\"prefix_recr_match\":%s,\"prefix_kv_match\":%s,\"l1_margin\":%.6f,\"l1_top5\":%s}",
            jesc(a.arm).c_str(), a.fa, jesc(a.ec_mode).c_str(), jesc(a.hybrid_split).c_str(),
            div, ref_tok, got_tok,
            static_cast<unsigned long long>(st.draft_accepted), static_cast<unsigned long long>(st.draft_proposals),
            static_cast<unsigned long long>(st.rollback_calls), static_cast<unsigned long long>(st.fallback_events),
            prefix_recr_match ? "true" : "false", prefix_kv_match ? "true" : "false", l1_margin, l1_top5.c_str());
        emit(b);
    }
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    DiagArgs a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (k == "--mode") a.mode = next();
        else if (k == "--model") a.model = next();
        else if (k == "--draft") a.draft = next();
        else if (k == "--companion-method") a.method = next();
        else if (k == "--arm") a.arm = next();
        else if (k == "--workload") a.workload = next();
        else if (k == "--scenario") a.scenario = next();
        else if (k == "--jsonl-out") a.jsonl_out = next();
        else if (k == "--repack") a.repack = next();
        else if (k == "--ec") a.ec_mode = next();
        else if (k == "--ec-slots") a.ec_slots = next();
        else if (k == "--oo") a.oo = next();
        else if (k == "--ple-storage") a.ple_storage = next();
        else if (k == "--hybrid-split") a.hybrid_split = next();
        else if (k == "--d2d") a.d2d = next();
        else if (k == "--ngl") a.ngl = std::atoi(next().c_str());
        else if (k == "--cpu-moe") a.cpu_moe = std::atoi(next().c_str());
        else if (k == "--fa") a.fa = std::atoi(next().c_str());
        else if (k == "--paged-kv") a.paged_kv = std::atoi(next().c_str());
        else if (k == "--ctx") a.ctx = std::atoi(next().c_str());
        else if (k == "--pp") a.pp = std::atoi(next().c_str());
        else if (k == "--gen") a.gen = std::atoi(next().c_str());
        else if (k == "--trials") a.trials = std::max(1, std::atoi(next().c_str()));
        else if (k == "--threads") a.threads = std::max(1, std::atoi(next().c_str()));
        else if (k == "--topk") a.topk = std::max(1, std::atoi(next().c_str()));
    }
    if (a.mode.empty() || a.model.empty()) {
        std::fprintf(stderr, "usage: z10f_s2_diag --mode determinism|expert-bytes|z4k-parity|spec-div-diag --model <gguf> ...\n");
        return 2;
    }
    if (!a.jsonl_out.empty()) { g_out = std::fopen(a.jsonl_out.c_str(), "a"); }
    int rc = 2;
    if (a.mode == "determinism") rc = run_determinism(a);
    else if (a.mode == "expert-bytes") rc = run_expert_bytes(a);
    else if (a.mode == "z4k-parity") rc = run_z4k_parity(a);
    else if (a.mode == "spec-div-diag") rc = run_spec_div_diag(a);
    if (g_out) { std::fclose(g_out); }
    return rc;
}
