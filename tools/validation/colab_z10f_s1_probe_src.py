#!/usr/bin/env python3
"""Embedded C++ probe source for Phase S1/S2 Colab SM75 validation (extracted from colab_z10f_s1_probes.py)."""

S1_PROBE_CPP = r"""#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

static FILE * g_jf = nullptr;
static auto g_t0 = std::chrono::steady_clock::now();
static long long now_ms() { return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - g_t0).count(); }
static void emit(const std::string & ln) {
    std::fputs(ln.c_str(), stdout); std::fputc('\n', stdout); std::fflush(stdout);
    if (g_jf) { std::fputs(ln.c_str(), g_jf); std::fputc('\n', g_jf); std::fflush(g_jf); }
}
static std::string jesc(const char * s) {
    if (!s) return "\"\"";
    std::string o("\"");
    for (const unsigned char * p = (const unsigned char *)s; *p; ++p) {
        if (*p == '"' || *p == '\\') { o.push_back('\\'); o.push_back((char)*p); }
        else if (*p == '\n') o += "\\n"; else if (*p == '\r') o += "\\r"; else if (*p == '\t') o += "\\t";
        else if (*p < 0x20) { char b[8]; std::snprintf(b, sizeof(b), "\\u%04x", *p); o += b; }
        else o.push_back((char)*p);
    }
    o.push_back('"'); return o;
}
static long proc_kib(const char * key) {
    std::ifstream f("/proc/self/status"); std::string ln; size_t kl = std::strlen(key);
    while (std::getline(f, ln)) if (ln.compare(0, kl, key) == 0) {
        const char * p = ln.c_str() + kl; while (*p == ' ' || *p == '\t') ++p; return std::strtol(p, nullptr, 10);
    }
    return -1;
}
struct VramSnap {
    double smi_used_mib = -1.0;
    double smi_free_mib = -1.0;
    double smi_total_mib = -1.0;
    double tel_used_mib = -1.0;
    double tel_free_mib = -1.0;
    double tel_total_mib = -1.0;
};
static VramSnap sample_vram(const zwaan_context_t * ctx) {
    VramSnap v{};
    FILE * fp = popen("nvidia-smi --query-gpu=memory.used,memory.free,memory.total --format=csv,noheader,nounits 2>/dev/null", "r");
    if (fp) {
        char buf[128] = {0};
        if (std::fgets(buf, sizeof(buf), fp)) {
            double u = -1.0, fr = -1.0, tot = -1.0;
            if (std::sscanf(buf, "%lf, %lf, %lf", &u, &fr, &tot) == 3) {
                v.smi_used_mib = u; v.smi_free_mib = fr; v.smi_total_mib = tot;
            }
        }
        pclose(fp);
    }
    if (ctx) {
        zwaan_telemetry_t tel{};
        tel.struct_size = sizeof(zwaan_telemetry_t);
        tel.abi_version = ZWAAN_ENGINE_ABI_VERSION;
        if (zwaan_context_get_telemetry(ctx, &tel) == ZWAAN_STATUS_OK && tel.vram_total_bytes > 0) {
            v.tel_free_mib = (double)tel.vram_free_bytes / 1048576.0;
            v.tel_total_mib = (double)tel.vram_total_bytes / 1048576.0;
            v.tel_used_mib = (tel.vram_total_bytes >= tel.vram_free_bytes)
                ? (double)(tel.vram_total_bytes - tel.vram_free_bytes) / 1048576.0 : -1.0;
        }
    }
    return v;
}
static double pick_vram_used(const VramSnap & v) {
    return (v.smi_used_mib >= 0.0) ? v.smi_used_mib : v.tel_used_mib;
}
static void emit_mem_snap(const char * stage, const zwaan_context_t * ctx) {
    const VramSnap v = sample_vram(ctx);
    char b[320];
    std::snprintf(b, sizeof(b),
        "{\"type\":\"memory_snapshot\",\"stage\":%s,\"vram_smi_used_mib\":%.2f,\"vram_smi_free_mib\":%.2f,"
        "\"vram_smi_total_mib\":%.2f,\"vram_tel_used_mib\":%.2f,\"vram_tel_free_mib\":%.2f,"
        "\"rss_kib\":%ld,\"swap_kib\":%ld}",
        jesc(stage).c_str(), v.smi_used_mib, v.smi_free_mib, v.smi_total_mib,
        v.tel_used_mib, v.tel_free_mib, proc_kib("VmRSS:"), proc_kib("VmSwap:"));
    emit(b);
}
static std::string fnv1a(const zwaan_token_t * t, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) { uint32_t v = (uint32_t)t[i]; for (int b = 0; b < 4; ++b) { h ^= (v >> (b * 8)) & 0xFFu; h *= 1099511628211ULL; } }
    char buf[17]; std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)h); return buf;
}
static std::vector<std::pair<int32_t, float>> topk(const float * d, int32_t nv, int k) {
    std::vector<std::pair<int32_t, float>> v; if (!d || nv <= 0) return v; v.reserve((size_t)nv);
    for (int32_t i = 0; i < nv; ++i) if (std::isfinite(d[i])) v.emplace_back(i, d[i]);
    size_t kk = std::min((size_t)k, v.size());
    std::partial_sort(v.begin(), v.begin() + (std::ptrdiff_t)kk, v.end(),
                      [](const auto & a, const auto & b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    v.resize(kk); return v;
}
static std::string fmt_tk(const std::vector<std::pair<int32_t, float>> & v) {
    std::string s("["); char b[48];
    for (size_t i = 0; i < v.size(); ++i) { std::snprintf(b, sizeof(b), "%s[%d,%.6f]", i ? "," : "", v[i].first, v[i].second); s += b; }
    return s + "]";
}
static double max_abs_vec(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double m = 0.0;
    for (size_t i = 0; i < a.size(); ++i) if (std::isfinite(a[i]) && std::isfinite(b[i])) m = std::max(m, std::fabs((double)a[i] - (double)b[i]));
    return m;
}
static std::vector<float> read_bin(const char * p) {
    std::vector<float> v; if (!p || !p[0]) return v; std::ifstream f(p, std::ios::binary); if (!f) return v;
    f.seekg(0, std::ios::end); auto sz = f.tellg(); if (sz <= 0 || (sz % 4) != 0) return v;
    v.resize((size_t)(sz / 4)); f.seekg(0, std::ios::beg); f.read((char *)v.data(), sz); return v;
}
static void write_bin(const char * p, const std::vector<float> & v) {
    if (!p || !p[0] || v.empty()) return;
    std::ofstream f(p, std::ios::binary);
    if (f) f.write((const char *)v.data(), (std::streamsize)(v.size() * 4));
}
static std::vector<std::string> split_ch(const std::string & s, char ch) {
    std::vector<std::string> out; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ch)) out.push_back(tok);
    return out;
}
static uint32_t method_from_name(const char * nm) {
    if (!nm) return ZWAAN_SPEC_METHOD_NONE;
    if (!std::strcmp(nm, "ngram")) return ZWAAN_SPEC_METHOD_NGRAM;
    if (!std::strcmp(nm, "native_mtp")) return ZWAAN_SPEC_METHOD_NATIVE_MTP;
    if (!std::strcmp(nm, "eagle3")) return ZWAAN_SPEC_METHOD_EAGLE3;
    if (!std::strcmp(nm, "gemma4_assistant")) return ZWAAN_SPEC_METHOD_GEMMA4_ASSISTANT;
    if (!std::strcmp(nm, "dflash2")) return ZWAAN_SPEC_METHOD_DFLASH2;
    return ZWAAN_SPEC_METHOD_NONE;
}
static bool load_model(const char * grp, const char * mp, int ngl, int cpu_moe, zwaan_engine_t ** eng, zwaan_model_t ** mod) {
    emit("{\"type\":\"phase_mark\",\"grp\":" + jesc(grp) + ",\"stage\":\"load_start\",\"t_ms\":" + std::to_string(now_ms()) + "}");
    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    if (zwaan_engine_create(&ep, eng) != ZWAAN_STATUS_OK || !*eng) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return false; }
    auto mpar = zwaan_model_default_params(); mpar.n_gpu_layers = ngl; mpar.n_cpu_moe = (ngl > 0 && cpu_moe) ? 99 : -1; mpar.load_mode = ZWAAN_LOAD_MODE_MMAP;
    if (zwaan_model_load(*eng, mp, &mpar, mod) != ZWAAN_STATUS_OK || !*mod) { emit("{\"type\":\"load_fail\",\"grp\":" + jesc(grp) + ",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return false; }
    emit("{\"type\":\"phase_mark\",\"grp\":" + jesc(grp) + ",\"stage\":\"load_done\",\"t_ms\":" + std::to_string(now_ms()) + "}");
    return true;
}
static zwaan_context_t * make_ctx(zwaan_model_t * mod, int ngl, int n_ctx, int n_thr, int n_tb, bool fa, int n_ubatch_ovr = 0) {
    auto cp = zwaan_context_default_params(); cp.n_ctx = (uint32_t)n_ctx;
    cp.n_batch = (n_ubatch_ovr > 0) ? (uint32_t)n_ubatch_ovr : (uint32_t)std::min(n_ctx, 256);
    cp.n_ubatch = cp.n_batch; cp.n_seq_max = 1; cp.n_threads = n_thr; cp.n_threads_batch = n_tb;
    cp.kv_offload = (ngl > 0); cp.flash_attn = fa; cp.kv_type_k = ZWAAN_KV_DTYPE_F16; cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(mod, &cp, &ctx) != ZWAAN_STATUS_OK || !ctx) { emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_last_error_message()) + "}"); return nullptr; }
    return ctx;
}
static bool get_exec_stats(const zwaan_context_t * ctx, zwaan_exec_stats_t & es) {
    std::memset(&es, 0, sizeof(es));
    es.struct_size = sizeof(zwaan_exec_stats_t);
    es.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    return zwaan_context_get_exec_stats(ctx, &es) == ZWAAN_STATUS_OK;
}
static void emit_caps(zwaan_context_t * ctx, const char * lbl, const char * dp) {
    zwaan_spec_method_caps_t caps[8] = {}; size_t nc = 0;
    const auto st = zwaan_spec_probe_capabilities(ctx, dp, 0, 0, caps, 8, &nc);
    std::string s = "{\"type\":\"caps\",\"probe\":" + jesc(lbl) + ",\"rc\":" + std::to_string((int)st) +
        ",\"count\":" + std::to_string(nc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"caps\":[";
    for (size_t i = 0; i < nc; ++i) {
        const auto & c = caps[i]; if (i) s.push_back(',');
        s += "{\"method\":" + std::to_string(c.method) + ",\"name\":" + jesc(c.name) +
             ",\"admitted\":" + (c.admitted ? "true" : "false") +
             ",\"estimated_weight_bytes\":" + std::to_string((unsigned long long)c.estimated_weight_bytes) +
             ",\"estimated_kv_bytes\":" + std::to_string((unsigned long long)c.estimated_kv_bytes) +
             ",\"estimated_scratch_bytes\":" + std::to_string((unsigned long long)c.estimated_scratch_bytes) +
             ",\"reject_reason\":" + jesc(c.reject_reason) + "}";
    }
    emit(s + "]}");
}
static bool save_canonical_tokens(const char * p, const std::vector<zwaan_token_t> & pvec, zwaan_token_t tok0, const zwaan_token_t bt[6]) {
    if (!p || !p[0] || pvec.empty()) return false;
    std::ofstream f(p); if (!f) return false;
    f << pvec.size() << "\n";
    for (auto t : pvec) f << t << "\n";
    f << tok0 << "\n";
    for (int i = 0; i < 6; ++i) f << bt[i] << "\n";
    return f.good();
}
static bool load_canonical_tokens(const char * p, std::vector<zwaan_token_t> & pvec, zwaan_token_t & tok0, zwaan_token_t bt[6]) {
    if (!p || !p[0]) return false;
    std::ifstream f(p); if (!f) return false;
    size_t np = 0; if (!(f >> np) || np == 0 || np > 256) return false;
    pvec.resize(np);
    for (size_t i = 0; i < np; ++i) if (!(f >> pvec[i])) return false;
    if (!(f >> tok0)) return false;
    for (int i = 0; i < 6; ++i) if (!(f >> bt[i])) return false;
    return true;
}
static int run_ablation(const char * mp, const char * grp, const char * text, int ngl, int cpu_moe, int n_thr,
                        const std::vector<std::string> & subs, const char * save_l1, const char * ref_l1,
                        const char * save_toks, const char * load_toks) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model(grp, mp, ngl, cpu_moe, &eng, &mod)) return 1;
    std::vector<zwaan_token_t> pvec;
    zwaan_token_t tok0 = 0; zwaan_token_t bt[6] = {0, 15, 15, 15, 15, 15};
    bool have_canon = false;
    if (load_toks && load_toks[0]) {
        if (!load_canonical_tokens(load_toks, pvec, tok0, bt)) {
            emit("{\"type\":\"fatal\",\"grp\":" + jesc(grp) + ",\"err\":\"failed to load --load-tokens\"}");
            zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
        have_canon = true;
    } else {
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, text, std::strlen(text), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) {
            emit("{\"type\":\"fatal\",\"grp\":" + jesc(grp) + ",\"err\":\"zwaan_tokenize failed\"}");
            zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
        pvec.assign(pbuf, pbuf + np);
    }
    std::vector<float> ext_ref;
    if (ref_l1 && ref_l1[0]) {
        ext_ref = read_bin(ref_l1);
        if (ext_ref.empty()) {
            emit("{\"type\":\"fatal\",\"grp\":" + jesc(grp) + ",\"err\":\"failed to load --ref-l1\"}");
            zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
        }
    }
    const char * ec_mode = std::getenv("ZWAAN_EXPERT_CACHE_MODE") ? std::getenv("ZWAAN_EXPERT_CACHE_MODE") : "off";
    const char * ec_slots = std::getenv("ZWAAN_EXPERT_CACHE_SLOTS") ? std::getenv("ZWAAN_EXPERT_CACHE_SLOTS") : "0";
    for (const auto & spec : subs) {
        auto p = split_ch(spec, ':'); if (p.size() < 5) continue;
        bool fa = (std::atoi(p[1].c_str()) != 0); int tb = std::atoi(p[2].c_str()); bool do_save = (p[4] == "1");
        auto * ctx = make_ctx(mod, ngl, 512, n_thr, tb, fa); if (!ctx) return 1;
        if (!have_canon) {
            zwaan_context_reset(ctx);
            auto st0 = zwaan_eval_prefill(ctx, 0, pvec.data(), pvec.size(), 0, true);
            zwaan_logits_view_t lv0{}; if (st0 == ZWAAN_STATUS_OK) st0 = zwaan_context_get_logits_view(ctx, -1, &lv0);
            auto t0 = topk(lv0.data, lv0.vocab_size, 5); tok0 = t0.empty() ? 0 : t0[0].first;
            std::vector<zwaan_token_t> hist(pvec); hist.push_back(tok0);
            auto npp = zwaan_spec_ngram_default_params(); npp.enabled = true; npp.max_draft_tokens = 4;
            zwaan_token_t dt[4] = {15, 15, 15, 15}; size_t dl = 0;
            zwaan_spec_ngram_draft(hist.data(), hist.size(), &npp, dt, 4, &dl);
            bt[0] = tok0; for (int i = 0; i < 4; ++i) bt[i + 1] = ((size_t)i < dl) ? dt[i] : 15; bt[5] = 15;
            if (save_toks && save_toks[0]) save_canonical_tokens(save_toks, pvec, tok0, bt);
            have_canon = true;
        }
        std::string bt_json = "[";
        for (int i = 0; i < 6; ++i) bt_json += (i ? "," : "") + std::to_string(bt[i]);
        bt_json.push_back(']');
        const int pos0 = (int)pvec.size();
        std::vector<float> arm_l1;
        for (const auto & ls : split_ch(p[3], ',')) {
            int L = std::atoi(ls.c_str()); if (L < 1 || L > 6) continue;
            zwaan_context_reset(ctx); auto st = zwaan_eval_prefill(ctx, 0, pvec.data(), pvec.size(), 0, true);
            if (st == ZWAAN_STATUS_OK) {
                if (L == 1) st = zwaan_eval_decode(ctx, 0, tok0, (zwaan_pos_t)pos0, true);
                else {
                    zwaan_pos_t bp[6]; zwaan_seq_id_t bs[6] = {0}; uint8_t bm[6] = {1, 1, 1, 1, 1, 1};
                    for (int i = 0; i < L; ++i) bp[i] = (zwaan_pos_t)(pos0 + i);
                    zwaan_batch_view_t bv{sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, bt, bp, bs, bm, (size_t)L};
                    st = zwaan_eval_batch(ctx, &bv);
                }
            }
            zwaan_logits_view_t lv{}; if (st == ZWAAN_STATUS_OK) st = zwaan_context_get_logits_view(ctx, 0, &lv);
            std::vector<float> cur; if (st == ZWAAN_STATUS_OK && lv.data && lv.vocab_size > 0) cur.assign(lv.data, lv.data + lv.vocab_size);
            if (L == 1 && !cur.empty()) { arm_l1 = cur; if (do_save && save_l1 && save_l1[0]) { write_bin(save_l1, cur); ext_ref = cur; } }
            auto tk = topk(cur.data(), (int32_t)cur.size(), 5);
            char b[640];
            std::snprintf(b, sizeof(b),
                "{\"type\":\"ablation\",\"grp\":%s,\"arm\":%s,\"L\":%d,\"fa\":%d,\"tb\":%d,\"ngl\":%d,\"rc\":%d,"
                "\"prompt_len\":%d,\"pos0\":%d,\"tok0\":%d,\"bt\":%s,\"requested_ec_mode\":%s,\"requested_ec_slots\":%s,\"ec_mode\":%s,\"ec_slots\":%s,"
                "\"top1\":%d,\"logit_13\":%.6f,\"logit_15\":%.6f,\"max_abs_vs_arm_L1\":%.6f,\"max_abs_vs_ref_L1\":%.6f,"
                "\"hybrid_split\":%s,\"repack\":%s,\"oo\":%s,\"d2d\":%s,\"top5\":",
                jesc(grp).c_str(), jesc(p[0].c_str()).c_str(), L, fa ? 1 : 0, tb, ngl, (int)st,
                pos0, pos0, tok0, bt_json.c_str(), jesc(ec_mode).c_str(), jesc(ec_slots).c_str(), jesc(ec_mode).c_str(), jesc(ec_slots).c_str(),
                tk.empty() ? -1 : tk[0].first,
                cur.size() > 13 ? cur[13] : NAN, cur.size() > 15 ? cur[15] : NAN, max_abs_vec(cur, arm_l1), max_abs_vec(cur, ext_ref),
                jesc(std::getenv("ZWAAN_HYBRID_SPLIT") ? std::getenv("ZWAAN_HYBRID_SPLIT") : "").c_str(),
                jesc(std::getenv("ZWAAN_CPU_REPACK") ? std::getenv("ZWAAN_CPU_REPACK") : "").c_str(),
                jesc(std::getenv("ZWAAN_SCHED_OP_OFFLOAD") ? std::getenv("ZWAAN_SCHED_OP_OFFLOAD") : "auto").c_str(),
                jesc(std::getenv("ZWAAN_RECR_D2D_BACKUP") ? std::getenv("ZWAAN_RECR_D2D_BACKUP") : "1").c_str());
            emit(std::string(b) + fmt_tk(tk) + "}");
        }
        zwaan_context_free(ctx);
    }
    zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static void run_companion_edge_checks(zwaan_model_t * mod, const char * dp, const char * comp_nm, int ngl, int n_ctx, int n_thr, const std::string & text) {
    if (!dp || !dp[0] || !comp_nm || !comp_nm[0]) return;
    auto * cctx = make_ctx(mod, ngl, std::min(n_ctx, 192), n_thr, std::max(n_thr, 8), true, 8);
    if (!cctx) {
        emit("{\"type\":\"companion_checks_skip\",\"method\":" + jesc(comp_nm) + ",\"reason\":\"make_ctx_failed\",\"rc\":-1,\"np\":0}");
        return;
    }
    std::string expanded = text;
    zwaan_token_t pbuf[512] = {0}; size_t np = 0; zwaan_status_t trc = ZWAAN_STATUS_OK;
    for (int tries = 0; tries < 4; ++tries) {
        np = 0;
        trc = zwaan_tokenize(mod, expanded.data(), expanded.size(), true, false, pbuf, 512, &np);
        if (trc == ZWAAN_STATUS_OK && np >= 18) break;
        if (trc != ZWAAN_STATUS_OK) break;
        expanded += " " + text;
    }
    if (trc != ZWAAN_STATUS_OK || np < 18) {
        emit("{\"type\":\"companion_checks_skip\",\"method\":" + jesc(comp_nm) +
             ",\"reason\":\"tokenize_or_short\",\"rc\":" + std::to_string((int)trc) + ",\"np\":" + std::to_string(np) + "}");
        zwaan_context_free(cctx); return;
    }
    np = std::min<size_t>(np, 22);
    const size_t t1_len = np - 4;
    const zwaan_token_t * t1 = pbuf;
    const zwaan_token_t * t2 = pbuf + t1_len;
    auto run_turn = [&](zwaan_spec_session_t * s, const zwaan_token_t * pr, size_t npr, size_t max_new,
                        const zwaan_token_t * stops, size_t n_stops, std::vector<zwaan_token_t> & out, zwaan_pos_t & pos_end,
                        zwaan_spec_session_stats_t * st_out) -> zwaan_status_t {
        out.assign(max_new, 0); size_t ng = 0; zwaan_spec_session_stats_t st{};
        auto rc = zwaan_spec_session_generate(s, 0, pr, npr, max_new, stops, n_stops, out.data(), max_new, &ng, &st);
        out.resize(ng); pos_end = -1; (void)zwaan_kv_seq_pos_max(cctx, 0, &pos_end);
        if (st_out) *st_out = st;
        return rc;
    };
    auto spo = zwaan_spec_session_default_params(); spo.mode = ZWAAN_SPEC_MODE_OFF; spo.n_ctx = std::min(n_ctx, 192); spo.n_seq_max = 1; spo.n_threads = n_thr;
    auto spf = spo; spf.mode = ZWAAN_SPEC_MODE_FORCE; spf.forced_method = method_from_name(comp_nm); spf.max_draft_tokens = 4;
    // TTFT (native 1-token)
    zwaan_spec_session_t * so = nullptr; zwaan_spec_session_t * sf = nullptr;
    unsigned long long ttft_us = 0;
    std::vector<zwaan_token_t> ref1, got1, got2, rb_ref, rb_got;
    zwaan_pos_t rpos1 = -1, gpos1 = -1, gpos2 = -1, rb_rpos = -1, rb_gpos = -1;
    zwaan_spec_session_stats_t st1{}, st_s1{}, st_s2{}, st_rb{};
    zwaan_context_reset(cctx);
    if (zwaan_spec_session_create(cctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
        std::vector<zwaan_token_t> one; zwaan_pos_t op = -1; zwaan_spec_session_stats_t ost{};
        if (run_turn(so, t1, t1_len, 1, nullptr, 0, one, op, &ost) == ZWAAN_STATUS_OK) ttft_us = (unsigned long long)ost.total_us;
        zwaan_context_reset(cctx);
        (void)run_turn(so, t1, t1_len, 8, nullptr, 0, ref1, rpos1, nullptr);
        zwaan_token_t stp = (ref1.size() >= 4) ? ref1[3] : -1;
        std::vector<zwaan_token_t> sref1, sref2; zwaan_pos_t srp1 = -1, srp2 = -1;
        zwaan_context_reset(cctx);
        (void)run_turn(so, t1, t1_len, 8, (stp >= 0 ? &stp : nullptr), (stp >= 0 ? 1u : 0u), sref1, srp1, nullptr);
        (void)run_turn(so, t2, 4, 6, nullptr, 0, sref2, srp2, nullptr);
        zwaan_context_reset(cctx);
        (void)run_turn(so, t1, t1_len, 12, nullptr, 0, rb_ref, rb_rpos, nullptr);
        zwaan_spec_session_free(so);
        bool chunk_ok = false, stop_mt_ok = false, rb_ok = false;
        bool t1_eq = false, pos1_eq = false, t2_eq = false, pos2_eq = false;
        zwaan_context_reset(cctx);
        if (zwaan_spec_session_create(cctx, dp, &spf, &sf) == ZWAAN_STATUS_OK && sf) {
            auto rc_c = run_turn(sf, t1, t1_len, 8, nullptr, 0, got1, gpos1, &st1);
            chunk_ok = (rc_c == ZWAAN_STATUS_OK && got1 == ref1 && gpos1 == rpos1);
            zwaan_context_reset(cctx);
            auto rc_s1 = run_turn(sf, t1, t1_len, 8, (stp >= 0 ? &stp : nullptr), (stp >= 0 ? 1u : 0u), got1, gpos1, &st_s1);
            auto rc_s2 = run_turn(sf, t2, 4, 6, nullptr, 0, got2, gpos2, &st_s2);
            t1_eq = (got1 == sref1); pos1_eq = (gpos1 == srp1);
            t2_eq = (got2 == sref2); pos2_eq = (gpos2 == srp2);
            stop_mt_ok = (rc_s1 == ZWAAN_STATUS_OK && rc_s2 == ZWAAN_STATUS_OK && t1_eq && pos1_eq && t2_eq && pos2_eq);
            zwaan_context_reset(cctx);
            auto rc_r = run_turn(sf, t1, t1_len, 12, nullptr, 0, rb_got, rb_gpos, &st_rb);
            zwaan_spec_session_free(sf);
            // Post-rollback native decode parity at same sequence position
            zwaan_token_t nt_ref = -1, nt_got = -1;
            if (rc_r == ZWAAN_STATUS_OK && rb_got == rb_ref && rb_gpos == rb_rpos && !rb_got.empty()) {
                auto rc_nr = zwaan_eval_decode(cctx, 0, rb_got.back(), rb_gpos + 1, true);
                if (rc_nr == ZWAAN_STATUS_OK) {
                    zwaan_logits_view_t lv{};
                    if (zwaan_context_get_logits_view(cctx, -1, &lv) == ZWAAN_STATUS_OK && lv.data) {
                        auto tk = topk(lv.data, lv.vocab_size, 1); if (!tk.empty()) nt_got = tk[0].first;
                    }
                }
                zwaan_context_reset(cctx);
                if (zwaan_spec_session_create(cctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
                    std::vector<zwaan_token_t> ref_plus; zwaan_pos_t rp = -1;
                    if (run_turn(so, t1, t1_len, 13, nullptr, 0, ref_plus, rp, nullptr) == ZWAAN_STATUS_OK && ref_plus.size() == 13) nt_ref = ref_plus.back();
                    zwaan_spec_session_free(so);
                }
                rb_ok = (nt_got >= 0 && nt_got == nt_ref);
            }
        }
        auto fmt_vec = [](const std::vector<zwaan_token_t> & v) -> std::string {
            std::string o = "[";
            for (size_t i = 0; i < v.size(); ++i) o += (i ? "," : "") + std::to_string(v[i]);
            return o + "]";
        };
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
            "{\"type\":\"companion_checks\",\"method\":%s,\"ubatch\":8,\"prompt_len\":%zu,\"native_ttft_us\":%llu,"
            "\"chunked_prefill_exact\":%s,\"stop_multiturn_exact\":%s,\"post_rollback_native_exact\":%s,"
            "\"fallback_events_chunk\":%llu,\"fallback_events_mt\":%llu,\"draft_ngl\":%d,"
            "\"t1_eq\":%s,\"pos1_eq\":%s,\"t2_eq\":%s,\"pos2_eq\":%s,"
            "\"srp1\":%d,\"gpos1\":%d,\"srp2\":%d,\"gpos2\":%d,"
            "\"acc_s1\":%llu,\"prop_s1\":%llu,\"rb_s1\":%llu,\"acc_s2\":%llu,\"prop_s2\":%llu,\"rb_s2\":%llu",
            jesc(comp_nm).c_str(), t1_len, ttft_us,
            chunk_ok ? "true" : "false", stop_mt_ok ? "true" : "false", rb_ok ? "true" : "false",
            (unsigned long long)st1.fallback_events,
            (unsigned long long)(st_s1.fallback_events + st_s2.fallback_events),
            std::getenv("ZWAAN_DRAFT_NGL") ? std::atoi(std::getenv("ZWAAN_DRAFT_NGL")) : -1,
            t1_eq ? "true" : "false", pos1_eq ? "true" : "false",
            t2_eq ? "true" : "false", pos2_eq ? "true" : "false",
            (int)srp1, (int)gpos1, (int)srp2, (int)gpos2,
            (unsigned long long)st_s1.draft_accepted, (unsigned long long)st_s1.draft_proposals, (unsigned long long)st_s1.rollback_calls,
            (unsigned long long)st_s2.draft_accepted, (unsigned long long)st_s2.draft_proposals, (unsigned long long)st_s2.rollback_calls);
        std::string row = buf;
        if (!stop_mt_ok) {
            row += ",\"sref1\":" + fmt_vec(sref1) + ",\"got1\":" + fmt_vec(got1) +
                   ",\"sref2\":" + fmt_vec(sref2) + ",\"got2\":" + fmt_vec(got2);
        }
        emit(row + "}");
    }
    zwaan_context_free(cctx);
}
static int run_spec_matrix(const char * mp, const char * dp, const char * comp_nm, int ngl, int cpu_moe, int n_ctx,
                           int n_thr, int max_new, int repeats, const std::vector<std::pair<std::string, std::string>> & wls) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("spec_matrix", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    auto * ctx = make_ctx(mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    emit_caps(ctx, "null_draft", nullptr);
    if (dp && dp[0]) emit_caps(ctx, "companion_draft", dp);
    struct Arm { const char * name; uint32_t mode; uint32_t method; bool use_dp; };
    std::vector<Arm> arms = {
        {"native_off", ZWAAN_SPEC_MODE_OFF, ZWAAN_SPEC_METHOD_NONE, false},
        {"ngram_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NGRAM, false},
        {"native_mtp_force", ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_METHOD_NATIVE_MTP, false},
        {"adaptive_auto", ZWAAN_SPEC_MODE_AUTO, ZWAAN_SPEC_METHOD_NONE, (dp && dp[0])},
    };
    if (dp && dp[0] && comp_nm && comp_nm[0]) arms.insert(arms.begin() + 3, {"companion_force", ZWAAN_SPEC_MODE_FORCE, method_from_name(comp_nm), true});
    for (const auto & wl : wls) {
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) continue;
        for (const auto & arm : arms) {
            auto sp = zwaan_spec_session_default_params(); sp.mode = arm.mode; sp.forced_method = arm.method;
            sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
            zwaan_spec_session_t * sess = nullptr;
            auto sc = zwaan_spec_session_create(ctx, arm.use_dp ? dp : nullptr, &sp, &sess);
            if (sc != ZWAAN_STATUS_OK || !sess) {
                emit("{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                     ",\"status\":\"SESSION_CREATE_FAIL\",\"rc\":" + std::to_string((int)sc) + ",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}"); continue;
            }
            for (int rep = 0; rep < repeats; ++rep) {
                zwaan_context_reset(ctx); std::vector<zwaan_token_t> out((size_t)max_new); size_t ng = 0; zwaan_spec_session_stats_t st{};
                long r0 = proc_kib("VmRSS:"), s0 = proc_kib("VmSwap:");
                auto grc = zwaan_spec_session_generate(sess, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
                long r1 = proc_kib("VmRSS:"), s1 = proc_kib("VmSwap:");
                std::string ln = "{\"type\":\"run\",\"workload\":" + jesc(wl.first.c_str()) + ",\"arm\":" + jesc(arm.name) +
                    ",\"rep\":" + std::to_string(rep) + ",\"max_new\":" + std::to_string(max_new) + ",\"rc\":" + std::to_string((int)grc) +
                    ",\"err\":" + jesc(zwaan_spec_last_error_message()) + ",\"n_generated\":" + std::to_string(ng) +
                    ",\"tokens_fnv1a\":" + jesc(((grc == ZWAAN_STATUS_OK && ng > 0) ? fnv1a(out.data(), ng) : "").c_str()) + ",\"tokens\":[";
                for (size_t k = 0; k < ng; ++k) ln += (k ? "," : "") + std::to_string(out[k]);
                char tail[640];
                std::snprintf(tail, sizeof(tail),
                    "],\"active_method\":%u,\"active_k\":%d,\"output_tokens\":%llu,\"draft_proposals\":%llu,\"draft_accepted\":%llu,"
                    "\"verify_steps\":%llu,\"rollback_calls\":%llu,\"fallback_events\":%llu,\"method_switches\":%llu,\"composition_hits\":%llu,"
                    "\"draft_us\":%llu,\"verify_us\":%llu,\"rollback_us\":%llu,\"xfer_us\":%llu,\"total_us\":%llu,\"acceptance_rate\":%.6f,"
                    "\"committed_tok_s\":%.3f,\"native_baseline_tok_s\":%.3f,\"rss_kib_before\":%ld,\"rss_kib_after\":%ld,"
                    "\"swap_kib_before\":%ld,\"swap_kib_after\":%ld,\"draft_ngl\":%d}",
                    st.active_method, st.active_k, (unsigned long long)st.output_tokens, (unsigned long long)st.draft_proposals,
                    (unsigned long long)st.draft_accepted, (unsigned long long)st.verify_steps, (unsigned long long)st.rollback_calls,
                    (unsigned long long)st.fallback_events, (unsigned long long)st.method_switches, (unsigned long long)st.composition_hits,
                    (unsigned long long)st.draft_us, (unsigned long long)st.verify_us, (unsigned long long)st.rollback_us,
                    (unsigned long long)st.xfer_us, (unsigned long long)st.total_us, st.acceptance_rate, st.committed_tok_s,
                    st.native_baseline_tok_s, r0, r1, s0, s1, std::getenv("ZWAAN_DRAFT_NGL") ? std::atoi(std::getenv("ZWAAN_DRAFT_NGL")) : -1);
                emit(ln + tail);
            }
            zwaan_spec_session_free(sess);
        }
    }
    zwaan_context_free(ctx);
    if (dp && dp[0] && comp_nm && comp_nm[0] && !wls.empty() && max_new <= 64) {
        run_companion_edge_checks(mod, dp, comp_nm, ngl, n_ctx, n_thr, wls[0].second);
    }
    zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static int run_companion_checks_only(const char * mp, const char * dp, const char * comp_nm, int ngl, int cpu_moe, int n_ctx, int n_thr, const char * text) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("companion_checks", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    run_companion_edge_checks(mod, dp, comp_nm, ngl, n_ctx, n_thr, (text && text[0]) ? text : "Hello world, explain memory bandwidth briefly.");
    zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static int run_eval_tasks(const char * mp, int ngl, int cpu_moe, int n_ctx, int n_thr, int max_new,
                          const std::vector<std::pair<std::string, std::string>> & wls) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("eval_tasks", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    auto * ctx = make_ctx(mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    auto sp = zwaan_spec_session_default_params();
    sp.mode = ZWAAN_SPEC_MODE_OFF; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
    zwaan_spec_session_t * sess = nullptr;
    if (zwaan_spec_session_create(ctx, nullptr, &sp, &sess) != ZWAAN_STATUS_OK || !sess) {
        emit("{\"type\":\"fatal\",\"err\":" + jesc(zwaan_spec_last_error_message()) + "}");
        zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    for (const auto & wl : wls) {
        zwaan_token_t pbuf[256] = {0}; size_t np = 0;
        if (zwaan_tokenize(mod, wl.second.data(), wl.second.size(), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) continue;
        zwaan_context_reset(ctx);
        std::vector<zwaan_token_t> out((size_t)max_new); size_t ng = 0; zwaan_spec_session_stats_t st{};
        auto rc = zwaan_spec_session_generate(sess, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
        char txt[4096] = {0}; size_t tlen = 0;
        if (rc == ZWAAN_STATUS_OK && ng > 0) zwaan_detokenize(mod, out.data(), ng, true, false, txt, sizeof(txt) - 1, &tlen);
        std::string ln = "{\"type\":\"eval_task\",\"kind\":" + jesc(wl.first.c_str()) +
            ",\"rc\":" + std::to_string((int)rc) + ",\"n_generated\":" + std::to_string(ng) +
            ",\"total_us\":" + std::to_string((unsigned long long)st.total_us) +
            ",\"text\":" + jesc(txt) + ",\"tokens\":[";
        for (size_t k = 0; k < ng; ++k) ln += (k ? "," : "") + std::to_string(out[k]);
        emit(ln + "]}");
    }
    zwaan_spec_session_free(sess); zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 0;
}
static std::atomic<long long> g_abort_cb_calls{0};
static bool counting_abort_cb(void *) { g_abort_cb_calls.fetch_add(1, std::memory_order_relaxed); return false; }
static int run_sched_lifecycle(const char * mp, const char * dp, const char * comp_nm, int ngl, int cpu_moe,
                               int n_ctx, int n_thr, int max_new, int cycles, const char * text) {
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr;
    if (!load_model("sched_lifecycle", mp, ngl, cpu_moe, &eng, &mod)) return 1;
    auto * ctx = make_ctx(mod, ngl, n_ctx, n_thr, std::max(n_thr, 8), true);
    if (!ctx) { zwaan_model_free(mod); zwaan_engine_free(eng); return 1; }
    emit_mem_snap("after_load", ctx);
    zwaan_token_t pbuf[256] = {0}; size_t np = 0;
    const char * ptxt = (text && text[0]) ? text : "Hello world, explain memory bandwidth briefly.";
    if (zwaan_tokenize(mod, ptxt, std::strlen(ptxt), true, false, pbuf, 256, &np) != ZWAAN_STATUS_OK || np == 0) {
        emit("{\"type\":\"fatal\",\"err\":\"sched_lifecycle tokenize failed\"}");
        zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    auto run_off = [&](std::vector<zwaan_token_t> & out, size_t & ng, zwaan_exec_stats_t * es_before, zwaan_exec_stats_t * es_after) -> zwaan_status_t {
        zwaan_context_reset(ctx);
        if (es_before) get_exec_stats(ctx, *es_before);
        auto sp = zwaan_spec_session_default_params();
        sp.mode = ZWAAN_SPEC_MODE_OFF; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
        zwaan_spec_session_t * s = nullptr;
        auto sc = zwaan_spec_session_create(ctx, nullptr, &sp, &s);
        if (sc != ZWAAN_STATUS_OK || !s) return sc;
        out.assign((size_t)max_new, 0); ng = 0; zwaan_spec_session_stats_t st{};
        auto grc = zwaan_spec_session_generate(s, 0, pbuf, np, (size_t)max_new, nullptr, 0, out.data(), out.size(), &ng, &st);
        out.resize(ng); zwaan_spec_session_free(s);
        if (es_after) get_exec_stats(ctx, *es_after);
        return grc;
    };
    std::vector<zwaan_token_t> ref_toks; size_t ref_ng = 0;
    if (run_off(ref_toks, ref_ng, nullptr, nullptr) != ZWAAN_STATUS_OK || ref_ng == 0) {
        emit("{\"type\":\"fatal\",\"err\":\"sched_lifecycle baseline failed\"}");
        zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng); return 1;
    }
    emit_mem_snap("after_warmup", ctx);

    // 1. Abort callback preservation across real scheduler recreations (session create/free + trace 0->1->0).
    long long cb_spec = 0, cb_post_spec = 0, cb_trace_on = 0, cb_trace_off = 0;
    zwaan_context_set_abort_callback(ctx, counting_abort_cb, nullptr);
    {
        zwaan_context_reset(ctx);
        g_abort_cb_calls.store(0);
        auto sp = zwaan_spec_session_default_params();
        sp.mode = (dp && dp[0]) ? ZWAAN_SPEC_MODE_FORCE : ZWAAN_SPEC_MODE_OFF;
        sp.forced_method = (dp && dp[0]) ? method_from_name(comp_nm) : static_cast<uint32_t>(ZWAAN_SPEC_METHOD_NONE);
        sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
        zwaan_spec_session_t * s = nullptr;
        if (zwaan_spec_session_create(ctx, (dp && dp[0]) ? dp : nullptr, &sp, &s) == ZWAAN_STATUS_OK && s) {
            std::vector<zwaan_token_t> tmp((size_t)std::min(max_new, 8), 0); size_t ng = 0; zwaan_spec_session_stats_t st{};
            (void)zwaan_spec_session_generate(s, 0, pbuf, np, tmp.size(), nullptr, 0, tmp.data(), tmp.size(), &ng, &st);
            cb_spec = g_abort_cb_calls.load();
            zwaan_spec_session_free(s);
        }
        zwaan_context_reset(ctx);
        g_abort_cb_calls.store(0);
        if (zwaan_eval_prefill(ctx, 0, pbuf, np, 0, true) == ZWAAN_STATUS_OK) {
            (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)np, true);
        }
        cb_post_spec = g_abort_cb_calls.load();
        g_abort_cb_calls.store(0);
        setenv("ZWAAN_PARITY_TRACE_LAYERS", "1", 1);
        (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)(np + 1), true);
        cb_trace_on = g_abort_cb_calls.load();
        g_abort_cb_calls.store(0);
        setenv("ZWAAN_PARITY_TRACE_LAYERS", "0", 1);
        (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)(np + 2), true);
        cb_trace_off = g_abort_cb_calls.load();
    }
    zwaan_context_set_abort_callback(ctx, nullptr, nullptr);
    const bool abort_cb_preserved = (cb_spec > 0 && cb_post_spec > 0 && cb_trace_on > 0 && cb_trace_off > 0);

    // 2. Real CUDA Graph invalidation -> rebuild -> steady reuse recovery (no reset between decode steps).
    zwaan_exec_stats_t es0{}, es1{}, es2{}, es3{}, es4{}, es5{};
    zwaan_context_reset(ctx);
    (void)zwaan_eval_prefill(ctx, 0, pbuf, np, 0, true);
    get_exec_stats(ctx, es0);
    (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)np, true);
    get_exec_stats(ctx, es1);
    (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)(np + 1), true);
    get_exec_stats(ctx, es2);
    setenv("ZWAAN_PARITY_TRACE_LAYERS", "1", 1);
    (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)(np + 2), true);
    get_exec_stats(ctx, es3);
    setenv("ZWAAN_PARITY_TRACE_LAYERS", "0", 1);
    (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)(np + 3), true);
    get_exec_stats(ctx, es4);
    (void)zwaan_eval_decode(ctx, 0, ref_toks[0], (zwaan_pos_t)(np + 4), true);
    get_exec_stats(ctx, es5);
    const bool initial_reuse = (es2.graph_reuses > es1.graph_reuses) && (es2.graph_builds == es1.graph_builds);
    const bool recreation_proved = (es3.graph_builds > es2.graph_builds) && (es4.graph_builds > es3.graph_builds);
    const bool reuse_recovered = (es5.graph_reuses > es4.graph_reuses) && (es5.graph_builds == es4.graph_builds);

    // 3. Steady-state companion recreation cycles with per-phase GPU VRAM, RSS, swap, and fallback==0 gates.
    bool all_ok = abort_cb_preserved && initial_reuse && recreation_proved && reuse_recovered;
    double first_steady_vram = -1.0, last_steady_vram = -1.0, max_peak_vram = -1.0;
    for (int cyc = 0; cyc < std::max(1, cycles); ++cyc) {
        zwaan_context_reset(ctx);
        const VramSnap v0 = sample_vram(ctx);
        long r0 = proc_kib("VmRSS:"), s0 = proc_kib("VmSwap:");
        zwaan_exec_stats_t cyc_es0{}, cyc_es1{}, cyc_post0{}, cyc_post1{};
        get_exec_stats(ctx, cyc_es0);
        auto sp = zwaan_spec_session_default_params();
        sp.mode = (dp && dp[0]) ? ZWAAN_SPEC_MODE_FORCE : ZWAAN_SPEC_MODE_OFF;
        sp.forced_method = (dp && dp[0]) ? method_from_name(comp_nm) : static_cast<uint32_t>(ZWAAN_SPEC_METHOD_NONE);
        sp.max_draft_tokens = 4; sp.n_ctx = n_ctx; sp.n_seq_max = 1; sp.n_threads = n_thr;
        zwaan_spec_session_t * s = nullptr;
        auto sc = zwaan_spec_session_create(ctx, (dp && dp[0]) ? dp : nullptr, &sp, &s);
        std::vector<zwaan_token_t> got((size_t)max_new, 0); size_t ng = 0; zwaan_spec_session_stats_t st{};
        zwaan_status_t grc = sc;
        VramSnap vpk = v0;
        if (sc == ZWAAN_STATUS_OK && s) {
            grc = zwaan_spec_session_generate(s, 0, pbuf, np, (size_t)max_new, nullptr, 0, got.data(), got.size(), &ng, &st);
            got.resize(ng);
            vpk = sample_vram(ctx);
            zwaan_spec_session_free(s);
        }
        get_exec_stats(ctx, cyc_es1);
        std::vector<zwaan_token_t> post_toks; size_t post_ng = 0;
        const auto prc = run_off(post_toks, post_ng, &cyc_post0, &cyc_post1);
        const VramSnap v1 = sample_vram(ctx);
        long r1 = proc_kib("VmRSS:"), s1 = proc_kib("VmSwap:");
        const double vu0 = pick_vram_used(v0), vup = pick_vram_used(vpk), vu1 = pick_vram_used(v1);
        if (first_steady_vram < 0.0) first_steady_vram = vu1;
        last_steady_vram = vu1;
        if (vup > max_peak_vram) max_peak_vram = vup;
        const bool exact_spec = (grc == ZWAAN_STATUS_OK && got == ref_toks);
        const bool exact_post = (prc == ZWAAN_STATUS_OK && post_toks == ref_toks);
        const bool prop_ok = !(dp && dp[0]) || (st.draft_proposals > 0);
        const bool fb_ok = (st.fallback_events == 0);
        const long long g_reuses_post = (long long)cyc_post1.graph_reuses - (long long)cyc_post0.graph_reuses;
        if (!exact_spec || !exact_post || !prop_ok || !fb_ok) all_ok = false;
        char cbuf[768];
        std::snprintf(cbuf, sizeof(cbuf),
            "{\"type\":\"sched_lifecycle\",\"cycle\":%d,\"rc_spec\":%d,\"rc_post\":%d,"
            "\"exact_spec\":%s,\"exact_post\":%s,\"draft_proposals\":%llu,\"draft_accepted\":%llu,\"fallback_events\":%llu,"
            "\"graph_builds_delta\":%lld,\"graph_allocs_delta\":%lld,\"graph_reuses_post\":%lld,"
            "\"vram_before_mib\":%.2f,\"vram_peak_mib\":%.2f,\"vram_after_mib\":%.2f,"
            "\"rss_kib_before\":%ld,\"rss_kib_after\":%ld,\"swap_kib_before\":%ld,\"swap_kib_after\":%ld}",
            cyc, (int)grc, (int)prc, exact_spec ? "true" : "false", exact_post ? "true" : "false",
            (unsigned long long)st.draft_proposals, (unsigned long long)st.draft_accepted, (unsigned long long)st.fallback_events,
            (long long)cyc_es1.graph_builds - (long long)cyc_es0.graph_builds,
            (long long)cyc_es1.graph_allocs - (long long)cyc_es0.graph_allocs, g_reuses_post,
            vu0, vup, vu1, r0, r1, s0, s1);
        emit(cbuf);
    }
    const double drift_mib = (first_steady_vram >= 0.0 && last_steady_vram >= 0.0) ? (last_steady_vram - first_steady_vram) : -1.0;
    zwaan_context_free(ctx); zwaan_model_free(mod); zwaan_engine_free(eng);
    const VramSnap vt = sample_vram(nullptr);
    emit_mem_snap("after_teardown", nullptr);
    char sbuf[512];
    std::snprintf(sbuf, sizeof(sbuf),
        "{\"type\":\"sched_lifecycle_summary\",\"abort_cb_preserved\":%s,\"cb_spec\":%lld,\"cb_post_spec\":%lld,"
        "\"cb_trace_on\":%lld,\"cb_trace_off\":%lld,\"initial_reuse\":%s,\"recreation_proved\":%s,"
        "\"cuda_graph_reuse_recovered\":%s,\"steady_vram_first_mib\":%.2f,\"steady_vram_last_mib\":%.2f,"
        "\"steady_vram_drift_mib\":%.2f,\"peak_vram_mib\":%.2f,\"after_teardown_vram_mib\":%.2f}",
        abort_cb_preserved ? "true" : "false", cb_spec, cb_post_spec, cb_trace_on, cb_trace_off,
        initial_reuse ? "true" : "false", recreation_proved ? "true" : "false", reuse_recovered ? "true" : "false",
        first_steady_vram, last_steady_vram, drift_mib, max_peak_vram, pick_vram_used(vt));
    emit(sbuf);
    return all_ok ? 0 : 1;
}
int main(int argc, char ** argv) {
    const char * mode = ""; const char * mp = nullptr; const char * dp = nullptr; const char * comp_nm = "";
    const char * jo = nullptr; const char * grp = "grp"; const char * wlnl = ""; const char * save_l1 = ""; const char * ref_l1 = "";
    const char * save_toks = ""; const char * load_toks = "";
    int ngl = 99, cpu_moe = 1, n_ctx = 512, thr = 4, max_new = 128, reps = 3;
    std::vector<std::string> subs; std::vector<std::pair<std::string, std::string>> wls;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
        else if (!std::strcmp(argv[i], "--model") && i + 1 < argc) mp = argv[++i];
        else if (!std::strcmp(argv[i], "--draft") && i + 1 < argc) dp = argv[++i];
        else if (!std::strcmp(argv[i], "--companion-method") && i + 1 < argc) comp_nm = argv[++i];
        else if (!std::strcmp(argv[i], "--jsonl-out") && i + 1 < argc) jo = argv[++i];
        else if (!std::strcmp(argv[i], "--grp") && i + 1 < argc) grp = argv[++i];
        else if (!std::strcmp(argv[i], "--wl-nl") && i + 1 < argc) wlnl = argv[++i];
        else if (!std::strcmp(argv[i], "--sub") && i + 1 < argc) subs.push_back(argv[++i]);
        else if (!std::strcmp(argv[i], "--save-l1") && i + 1 < argc) save_l1 = argv[++i];
        else if (!std::strcmp(argv[i], "--ref-l1") && i + 1 < argc) ref_l1 = argv[++i];
        else if (!std::strcmp(argv[i], "--save-tokens") && i + 1 < argc) save_toks = argv[++i];
        else if (!std::strcmp(argv[i], "--load-tokens") && i + 1 < argc) load_toks = argv[++i];
        else if (!std::strcmp(argv[i], "--ngl") && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--cpu-moe") && i + 1 < argc) cpu_moe = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--ctx") && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) thr = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--max-new") && i + 1 < argc) max_new = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--repeats") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--wl") && i + 2 < argc) { std::string k = argv[++i]; wls.emplace_back(k, argv[++i]); }
    }
    if (!mp) return 2;
    if (jo) g_jf = std::fopen(jo, "a");
    int rc = 2;
    if (!std::strcmp(mode, "ablation_group")) rc = run_ablation(mp, grp, wlnl, ngl, cpu_moe, thr, subs, save_l1, ref_l1, save_toks, load_toks);
    else if (!std::strcmp(mode, "spec_matrix")) rc = run_spec_matrix(mp, dp, comp_nm, ngl, cpu_moe, n_ctx, thr, max_new, reps, wls);
    else if (!std::strcmp(mode, "eval_tasks")) rc = run_eval_tasks(mp, ngl, cpu_moe, n_ctx, thr, max_new, wls);
    else if (!std::strcmp(mode, "sched_lifecycle")) rc = run_sched_lifecycle(mp, dp, comp_nm, ngl, cpu_moe, n_ctx, thr, max_new, reps, wlnl);
    else if (!std::strcmp(mode, "companion_checks")) rc = run_companion_checks_only(mp, dp, comp_nm, ngl, cpu_moe, n_ctx, thr, wlnl);
    if (g_jf) std::fclose(g_jf);
    return rc;
}
"""
