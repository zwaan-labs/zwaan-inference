// Independent batch-order permutation, fixed-shape placeholder-row, changing-shape,
// physical row-placement, contiguous/paged KV, Graphs ON/OFF, and alpha.4-vs-Z3 audit probe.
// Uses strictly the shared C ABI v1 subset via dlopen (no production placeholder workaround).
#include "zwaan_engine.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct Pcg32 {
    uint64_t state = 0;
    uint64_t inc   = 0;
    void seed(uint64_t seed_val, uint64_t stream_seq) {
        state = 0u;
        inc   = (stream_seq << 1u) | 1u;
        (void)next_u32();
        state += seed_val;
        (void)next_u32();
    }
    uint32_t next_u32() {
        const uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        const uint32_t xs  = static_cast<uint32_t>(((old >> 18u) ^ old) >> 27u);
        const uint32_t rot = static_cast<uint32_t>(old >> 59u);
        return (xs >> rot) | (xs << ((-rot) & 31u));
    }
    double next_f01() {
        return static_cast<double>(next_u32()) * (1.0 / 4294967296.0);
    }
};

struct Api {
    void * handle = nullptr;
    zwaan_engine_params_t      (*engine_default)(void) = nullptr;
    zwaan_model_params_t       (*model_default)(void) = nullptr;
    zwaan_context_params_t     (*ctx_default)(void) = nullptr;
    zwaan_paged_kv_params_t    (*paged_default)(void) = nullptr;
    zwaan_sampling_ex_params_t (*samp_ex_default)(void) = nullptr;
    zwaan_status_t (*engine_create)(const zwaan_engine_params_t *, zwaan_engine_t **) = nullptr;
    void           (*engine_free)(zwaan_engine_t *) = nullptr;
    zwaan_status_t (*model_load)(zwaan_engine_t *, const char *, const zwaan_model_params_t *, zwaan_model_t **) = nullptr;
    void           (*model_free)(zwaan_model_t *) = nullptr;
    zwaan_status_t (*ctx_create)(zwaan_model_t *, const zwaan_context_params_t *, zwaan_context_t **) = nullptr;
    zwaan_status_t (*ctx_create_paged)(zwaan_model_t *, const zwaan_context_params_t *, const zwaan_paged_kv_params_t *, zwaan_context_t **) = nullptr;
    void           (*ctx_free)(zwaan_context_t *) = nullptr;
    zwaan_status_t (*ctx_reset)(zwaan_context_t *) = nullptr;
    zwaan_status_t (*seq_create)(zwaan_context_t *, zwaan_seq_id_t, zwaan_seq_id_t *) = nullptr;
    zwaan_status_t (*seq_destroy)(zwaan_context_t *, zwaan_seq_id_t) = nullptr;
    zwaan_status_t (*seq_set_seed)(zwaan_context_t *, zwaan_seq_id_t, uint32_t) = nullptr;
    zwaan_status_t (*eval_batch)(zwaan_context_t *, const zwaan_batch_view_t *) = nullptr;
    zwaan_status_t (*get_logits)(const zwaan_context_t *, int32_t, zwaan_logits_view_t *) = nullptr;
    zwaan_status_t (*sample_ex)(zwaan_context_t *, int32_t, const zwaan_sampling_ex_params_t *, const zwaan_token_t *, size_t, zwaan_token_t *) = nullptr;

    bool load(const char * so_path) {
        handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
            return false;
        }
        auto sym = [&](auto & fn, const char * name) -> bool {
            void * p = dlsym(handle, name);
            if (!p) { std::fprintf(stderr, "missing symbol %s\n", name); return false; }
            std::memcpy(&fn, &p, sizeof(fn));
            return true;
        };
        return sym(engine_default,   "zwaan_engine_default_params")
            && sym(model_default,    "zwaan_model_default_params")
            && sym(ctx_default,      "zwaan_context_default_params")
            && sym(paged_default,    "zwaan_paged_kv_default_params")
            && sym(samp_ex_default,  "zwaan_sampling_ex_default_params")
            && sym(engine_create,    "zwaan_engine_create")
            && sym(engine_free,      "zwaan_engine_free")
            && sym(model_load,       "zwaan_model_load")
            && sym(model_free,       "zwaan_model_free")
            && sym(ctx_create,       "zwaan_context_create")
            && sym(ctx_create_paged, "zwaan_context_create_paged")
            && sym(ctx_free,         "zwaan_context_free")
            && sym(ctx_reset,        "zwaan_context_reset")
            && sym(seq_create,       "zwaan_seq_create")
            && sym(seq_destroy,      "zwaan_seq_destroy")
            && sym(seq_set_seed,     "zwaan_seq_set_seed")
            && sym(eval_batch,       "zwaan_eval_batch")
            && sym(get_logits,       "zwaan_context_get_logits_view")
            && sym(sample_ex,        "zwaan_sample_next_ex");
    }
};

struct Cand {
    int32_t id;
    float   logit;
    double  prob;
    double  cdf_lo;
    double  cdf_hi;
};

struct TopInfo {
    std::vector<Cand> top5;
    float margin12 = 0.0f;
    int32_t selected = -1;
    double sel_cdf_lo = -1.0;
    double sel_cdf_hi = -1.0;
    double draw_f01 = 0.0;
    double dist_to_edge = -1.0;
};

static TopInfo analyze_logits(const std::vector<float> & logits, float temp, int32_t top_k, float top_p, double draw_f01, int32_t selected) {
    TopInfo info;
    info.selected = selected;
    info.draw_f01 = draw_f01;
    if (logits.empty()) return info;
    std::vector<std::pair<float, int32_t>> items;
    items.reserve(logits.size());
    for (int32_t i = 0; i < (int32_t)logits.size(); ++i) items.push_back({logits[i], i});
    const size_t k = std::min<size_t>(top_k > 0 ? (size_t)top_k : items.size(), items.size());
    std::partial_sort(items.begin(), items.begin() + k, items.end(), [](const auto & a, const auto & b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
    });
    items.resize(k);
    if (k >= 2) info.margin12 = items[0].first - items[1].first;
    const float inv_t = temp > 0.0f ? 1.0f / temp : 1.0f;
    const float mx = items[0].first;
    std::vector<double> w(k);
    double sum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        w[i] = std::exp(static_cast<double>((items[i].first - mx) * inv_t));
        sum += w[i];
    }
    for (size_t i = 0; i < k; ++i) w[i] /= (sum > 0.0 ? sum : 1.0);
    // Apply top_p nucleus truncation matching Zwaan sampling
    size_t keep = k;
    double cum = 0.0;
    for (size_t i = 0; i < k; ++i) {
        cum += w[i];
        if (cum >= static_cast<double>(top_p)) { keep = i + 1; break; }
    }
    double nsum = 0.0;
    for (size_t i = 0; i < keep; ++i) nsum += w[i];
    double cdf = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const double p = w[i] / (nsum > 0.0 ? nsum : 1.0);
        const double lo = cdf;
        cdf += p;
        if (i < 5) info.top5.push_back({items[i].second, items[i].first, p, lo, cdf});
        if (items[i].second == selected) {
            info.sel_cdf_lo = lo;
            info.sel_cdf_hi = cdf;
            info.dist_to_edge = std::min(std::fabs(draw_f01 - lo), std::fabs(cdf - draw_f01));
        }
    }
    return info;
}

struct SeqCfg {
    std::string label; // "A", "B", "C", "PAD"
    zwaan_seq_id_t sid;
    uint32_t seed;
    std::vector<zwaan_token_t> prompt;
    bool is_pad = false;
};

struct SeqTrace {
    std::string label;
    zwaan_seq_id_t sid = -1;
    std::vector<zwaan_token_t> toks;
    std::vector<std::vector<float>> logits_by_step;
};

struct DiffStats {
    int first_div_tok = -1;
    int first_div_logit_step = -1;
    float max_logit_abs = 0.0f;        // Free-running all steps (kept for backward comparison)
    float pre_div_max_logit_abs = 0.0f; // Max abs diff strictly before first_div_tok
    float at_div_max_logit_abs = 0.0f;  // Max abs diff at first_div_tok (same history)
    float at_div_max_logit_rel = 0.0f;  // Max rel diff at first_div_tok (|a-b|/max(|a|,|b|,1e-6))
    float tf_max_logit_abs = 0.0f;      // Teacher-forced identical history across all steps
    float tf_max_logit_rel = 0.0f;
    double tf_rms_logit_err = 0.0;
    int tf_first_div_step = -1;
    double rms_logit_err = 0.0;
    int step0_div_exact = 0;
    uint64_t rng_state_before_draw = 0;
    TopInfo ref_info;
    TopInfo cand_info;
};

static void accumulate_step_diff(
        const std::vector<float> & a,
        const std::vector<float> & b,
        float & out_max_abs,
        float & out_max_rel,
        double & out_sum_sq,
        size_t & out_count,
        int * out_exact_diff_count) {
    const size_t v = std::min(a.size(), b.size());
    for (size_t i = 0; i < v; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > out_max_abs) out_max_abs = d;
        const float denom = std::max({std::fabs(a[i]), std::fabs(b[i]), 1e-6f});
        const float rel = d / denom;
        if (rel > out_max_rel) out_max_rel = rel;
        if (d > 0.0f && out_exact_diff_count) ++(*out_exact_diff_count);
        out_sum_sq += static_cast<double>(d) * static_cast<double>(d);
    }
    out_count += v;
}

static DiffStats compare_traces(
        const SeqTrace & ref,
        const SeqTrace & cand,
        const SeqTrace * cand_tf,
        float temp,
        int32_t top_k,
        float top_p,
        uint32_t seed,
        uint64_t stream_seq) {
    DiffStats ds;
    const size_t n = std::min(ref.toks.size(), cand.toks.size());
    for (size_t s = 0; s < n; ++s) {
        if (ref.toks[s] != cand.toks[s]) { ds.first_div_tok = (int)s; break; }
    }
    const size_t ns = std::min(ref.logits_by_step.size(), cand.logits_by_step.size());
    double sum_sq = 0.0;
    size_t total_el = 0;
    for (size_t s = 0; s < ns; ++s) {
        float step_abs = 0.0f, step_rel = 0.0f;
        int step_exact = 0;
        accumulate_step_diff(
            ref.logits_by_step[s], cand.logits_by_step[s],
            step_abs, step_rel, sum_sq, total_el, &step_exact);
        if (step_abs > ds.max_logit_abs) ds.max_logit_abs = step_abs;
        if (s == 0) ds.step0_div_exact = step_exact;
        if (step_exact > 0 && ds.first_div_logit_step < 0) ds.first_div_logit_step = (int)s;
        if (ds.first_div_tok < 0 || (int)s < ds.first_div_tok) {
            if (step_abs > ds.pre_div_max_logit_abs) ds.pre_div_max_logit_abs = step_abs;
        } else if ((int)s == ds.first_div_tok) {
            ds.at_div_max_logit_abs = step_abs;
            ds.at_div_max_logit_rel = step_rel;
        }
    }
    ds.rms_logit_err = total_el > 0 ? std::sqrt(sum_sq / static_cast<double>(total_el)) : 0.0;

    // Separate teacher-forced comparison with identical token history across all steps.
    if (cand_tf) {
        const size_t ntf = std::min(ref.logits_by_step.size(), cand_tf->logits_by_step.size());
        double tf_sum_sq = 0.0;
        size_t tf_el = 0;
        for (size_t s = 0; s < ntf; ++s) {
            float step_abs = 0.0f, step_rel = 0.0f;
            int step_exact = 0;
            accumulate_step_diff(
                ref.logits_by_step[s], cand_tf->logits_by_step[s],
                step_abs, step_rel, tf_sum_sq, tf_el, &step_exact);
            if (step_abs > ds.tf_max_logit_abs) ds.tf_max_logit_abs = step_abs;
            if (step_rel > ds.tf_max_logit_rel) ds.tf_max_logit_rel = step_rel;
            if (step_exact > 0 && ds.tf_first_div_step < 0) ds.tf_first_div_step = (int)s;
        }
        ds.tf_rms_logit_err = tf_el > 0 ? std::sqrt(tf_sum_sq / static_cast<double>(tf_el)) : 0.0;
    }

    const int inspect_step = ds.first_div_tok >= 0 ? ds.first_div_tok : (ns > 0 ? 0 : -1);
    if (inspect_step >= 0 && (size_t)inspect_step < ns) {
        Pcg32 rng;
        rng.seed(seed, stream_seq);
        double draw = 0.0;
        for (int i = 0; i <= inspect_step; ++i) {
            if (i == inspect_step) ds.rng_state_before_draw = rng.state;
            draw = rng.next_f01();
        }
        ds.ref_info  = analyze_logits(ref.logits_by_step[inspect_step],  temp, top_k, top_p, draw, ref.toks[inspect_step]);
        ds.cand_info = analyze_logits(cand.logits_by_step[inspect_step], temp, top_k, top_p, draw, cand.toks[inspect_step]);
    }
    return ds;
}

static zwaan_context_t * make_ctx(Api & api, zwaan_model_t * model, bool paged, bool fa, bool use_gpu, int nt) {
    auto cp = api.ctx_default();
    cp.n_ctx = 1024;
    cp.n_ubatch = 128;
    cp.n_seq_max = 6;
    cp.n_threads = nt;
    cp.n_threads_batch = nt;
    cp.kv_offload = use_gpu;
    cp.flash_attn = fa;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F16;
    cp.kv_type_v = ZWAAN_KV_DTYPE_F16;
    zwaan_context_t * ctx = nullptr;
    zwaan_status_t st = ZWAAN_STATUS_OK;
    if (paged) {
        auto pkv = api.paged_default();
        pkv.block_size = 16;
        pkv.gpu_blocks = use_gpu ? 64u : 0u;
        pkv.host_blocks = use_gpu ? 8u : 64u;
        pkv.enable_checksums = true;
        st = api.ctx_create_paged(model, &cp, &pkv, &ctx);
    } else {
        st = api.ctx_create(model, &cp, &ctx);
    }
    if (st != ZWAAN_STATUS_OK || !ctx) {
        std::fprintf(stderr, "ctx_create failed st=%d paged=%d fa=%d gpu=%d\n", (int)st, (int)paged, (int)fa, (int)use_gpu);
        return nullptr;
    }
    // Destroy default pre-active seq 0 if present, or ignore error.
    (void)api.seq_destroy(ctx, 0);
    return ctx;
}

// Run a fixed list of sequences in exact given order at prefill AND every decode step.
static bool run_scenario(
        Api & api, zwaan_model_t * model, bool paged, bool fa, bool use_gpu, int nt,
        const std::vector<SeqCfg> & seqs, int n_gen, float temp, int32_t top_k, float top_p,
        int dummy_prefix_shift, std::vector<SeqTrace> & out_traces,
        const std::vector<zwaan_token_t> * forced_toks_A = nullptr) {
    out_traces.clear();
    zwaan_context_t * ctx = make_ctx(api, model, paged, fa, use_gpu, nt);
    if (!ctx) return false;

    // Optional physical row placement shift: insert dummy seq with dummy_prefix_shift tokens first!
    if (dummy_prefix_shift > 0) {
        zwaan_seq_id_t dsid = 5;
        if (api.seq_create(ctx, 5, &dsid) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
        std::vector<zwaan_token_t> dt(dummy_prefix_shift, 151643);
        std::vector<zwaan_pos_t> dp(dummy_prefix_shift);
        std::vector<zwaan_seq_id_t> ds(dummy_prefix_shift, dsid);
        std::vector<uint8_t> dm(dummy_prefix_shift, 0);
        for (int i = 0; i < dummy_prefix_shift; ++i) dp[i] = i;
        zwaan_batch_view_t bv{ sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, dt.data(), dp.data(), ds.data(), dm.data(), dt.size() };
        if (api.eval_batch(ctx, &bv) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
    }

    std::vector<zwaan_pos_t> next_pos(seqs.size(), 0);
    std::vector<zwaan_token_t> last_tok(seqs.size(), 0);
    out_traces.resize(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        zwaan_seq_id_t got = -1;
        if (api.seq_create(ctx, seqs[i].sid, &got) != ZWAAN_STATUS_OK || got != seqs[i].sid) {
            std::fprintf(stderr, "seq_create(%d) failed\n", seqs[i].sid);
            api.ctx_free(ctx);
            return false;
        }
        if (temp > 0.0f) {
            if (api.seq_set_seed(ctx, got, seqs[i].seed) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
        }
        out_traces[i].label = seqs[i].label;
        out_traces[i].sid   = got;
    }

    // Prefill all sequences in the exact order of `seqs`.
    std::vector<zwaan_token_t> toks;
    std::vector<zwaan_pos_t> poss;
    std::vector<zwaan_seq_id_t> sids;
    std::vector<uint8_t> mask;
    std::vector<int32_t> out_idx(seqs.size(), -1);
    int32_t oid = 0;
    for (size_t i = 0; i < seqs.size(); ++i) {
        const auto & s = seqs[i];
        for (size_t k = 0; k < s.prompt.size(); ++k) {
            toks.push_back(s.prompt[k]);
            poss.push_back((zwaan_pos_t)k);
            sids.push_back(s.sid);
            const bool want = (k + 1 == s.prompt.size());
            mask.push_back(want ? 1 : 0);
            if (want) out_idx[i] = oid++;
        }
        next_pos[i] = (zwaan_pos_t)s.prompt.size();
    }
    zwaan_batch_view_t bv{ sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, toks.data(), poss.data(), sids.data(), mask.data(), toks.size() };
    if (api.eval_batch(ctx, &bv) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }

    for (int step = 0; step < n_gen; ++step) {
        for (size_t i = 0; i < seqs.size(); ++i) {
            if (seqs[i].is_pad) {
                last_tok[i] = 151643;
                continue;
            }
            zwaan_logits_view_t lv{};
            if (api.get_logits(ctx, out_idx[i], &lv) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
            out_traces[i].logits_by_step.emplace_back(lv.data, lv.data + lv.vocab_size);
            auto sp = api.samp_ex_default();
            sp.base.temperature = temp;
            sp.base.top_k = top_k;
            sp.base.top_p = top_p;
            sp.base.seed = temp > 0.0f ? seqs[i].seed : 0u;
            zwaan_token_t t = 0;
            if (api.sample_ex(ctx, out_idx[i], &sp, nullptr, 0, &t) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
            out_traces[i].toks.push_back(t);
            last_tok[i] = (forced_toks_A && seqs[i].label == "A" && (size_t)step < forced_toks_A->size())
                ? (*forced_toks_A)[(size_t)step]
                : t;
        }
        if (step + 1 == n_gen) break;
        toks.clear(); poss.clear(); sids.clear(); mask.clear();
        oid = 0;
        for (size_t i = 0; i < seqs.size(); ++i) {
            toks.push_back(last_tok[i]);
            poss.push_back(next_pos[i]++);
            sids.push_back(seqs[i].sid);
            mask.push_back(seqs[i].is_pad ? 0 : 1);
            if (!seqs[i].is_pad) out_idx[i] = oid++;
        }
        zwaan_batch_view_t dv{ sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, toks.data(), poss.data(), sids.data(), mask.data(), toks.size() };
        if (api.eval_batch(ctx, &dv) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
    }
    api.ctx_free(ctx);
    return true;
}

// Dynamic changing batch shape: steps 0..3 [A], steps 4..7 [A, B], steps 8..11 [A, B, C].
static bool run_changing_shape(
        Api & api, zwaan_model_t * model, bool paged, bool fa, bool use_gpu, int nt,
        const SeqCfg & sA, const SeqCfg & sB, const SeqCfg & sC,
        float temp, int32_t top_k, float top_p, std::vector<SeqTrace> & out_traces,
        const std::vector<zwaan_token_t> * forced_toks_A = nullptr) {
    out_traces.clear();
    out_traces.resize(3);
    out_traces[0].label = "A"; out_traces[0].sid = sA.sid;
    out_traces[1].label = "B"; out_traces[1].sid = sB.sid;
    out_traces[2].label = "C"; out_traces[2].sid = sC.sid;
    zwaan_context_t * ctx = make_ctx(api, model, paged, fa, use_gpu, nt);
    if (!ctx) return false;
    std::vector<SeqCfg> all{sA, sB, sC};
    std::vector<int> active;
    std::vector<zwaan_pos_t> next_pos(3, 0);
    std::vector<zwaan_token_t> last_tok(3, 0);
    auto admit = [&](int idx) -> bool {
        zwaan_seq_id_t got = -1;
        if (api.seq_create(ctx, all[idx].sid, &got) != ZWAAN_STATUS_OK) return false;
        if (temp > 0.0f && api.seq_set_seed(ctx, got, all[idx].seed) != ZWAAN_STATUS_OK) return false;
        active.push_back(idx);
        return true;
    };
    if (!admit(0)) { api.ctx_free(ctx); return false; }
    for (int step = 0; step < 12; ++step) {
        if (step == 4 && !admit(1)) { api.ctx_free(ctx); return false; }
        if (step == 8 && !admit(2)) { api.ctx_free(ctx); return false; }
        std::vector<zwaan_token_t> toks;
        std::vector<zwaan_pos_t> poss;
        std::vector<zwaan_seq_id_t> sids;
        std::vector<uint8_t> mask;
        std::vector<int32_t> oids(3, -1);
        int32_t oid = 0;
        for (int idx : active) {
            if (next_pos[idx] == 0) {
                for (size_t k = 0; k < all[idx].prompt.size(); ++k) {
                    toks.push_back(all[idx].prompt[k]);
                    poss.push_back((zwaan_pos_t)k);
                    sids.push_back(all[idx].sid);
                    const bool want = (k + 1 == all[idx].prompt.size());
                    mask.push_back(want ? 1 : 0);
                    if (want) oids[idx] = oid++;
                }
                next_pos[idx] = (zwaan_pos_t)all[idx].prompt.size();
            } else {
                toks.push_back(last_tok[idx]);
                poss.push_back(next_pos[idx]++);
                sids.push_back(all[idx].sid);
                mask.push_back(1);
                oids[idx] = oid++;
            }
        }
        zwaan_batch_view_t bv{ sizeof(zwaan_batch_view_t), ZWAAN_ENGINE_ABI_VERSION, toks.data(), poss.data(), sids.data(), mask.data(), toks.size() };
        if (api.eval_batch(ctx, &bv) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
        for (int idx : active) {
            zwaan_logits_view_t lv{};
            if (api.get_logits(ctx, oids[idx], &lv) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
            out_traces[idx].logits_by_step.emplace_back(lv.data, lv.data + lv.vocab_size);
            auto sp = api.samp_ex_default();
            sp.base.temperature = temp;
            sp.base.top_k = top_k;
            sp.base.top_p = top_p;
            sp.base.seed = temp > 0.0f ? all[idx].seed : 0u;
            zwaan_token_t t = 0;
            if (api.sample_ex(ctx, oids[idx], &sp, nullptr, 0, &t) != ZWAAN_STATUS_OK) { api.ctx_free(ctx); return false; }
            out_traces[idx].toks.push_back(t);
            last_tok[idx] = (forced_toks_A && idx == 0 && (size_t)step < forced_toks_A->size())
                ? (*forced_toks_A)[(size_t)step]
                : t;
        }
    }
    api.ctx_free(ctx);
    return true;
}

static const SeqTrace * find_label(const std::vector<SeqTrace> & v, const std::string & lbl) {
    for (const auto & t : v) if (t.label == lbl) return &t;
    return nullptr;
}

static std::string json_toks(const std::vector<zwaan_token_t> & toks) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) oss << ",";
        oss << toks[i];
    }
    oss << "]";
    return oss.str();
}

static std::string json_topinfo(const TopInfo & ti) {
    std::ostringstream oss;
    oss << "{\"selected\":" << ti.selected
        << ",\"margin12\":" << ti.margin12
        << ",\"draw_f01\":" << ti.draw_f01
        << ",\"sel_cdf_lo\":" << ti.sel_cdf_lo
        << ",\"sel_cdf_hi\":" << ti.sel_cdf_hi
        << ",\"dist_to_edge\":" << ti.dist_to_edge
        << ",\"top5\":[";
    for (size_t i = 0; i < ti.top5.size(); ++i) {
        if (i) oss << ",";
        const auto & c = ti.top5[i];
        oss << "{\"id\":" << c.id << ",\"logit\":" << c.logit << ",\"p\":" << c.prob
            << ",\"lo\":" << c.cdf_lo << ",\"hi\":" << c.cdf_hi << "}";
    }
    oss << "]}";
    return oss.str();
}

} // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "Usage: %s <libzwaan_native_engine.so> <model.gguf> <gpu:0|1> <tag> [out.json]\n", argv[0]);
        return 2;
    }
    const char * so_path    = argv[1];
    const char * model_path = argv[2];
    const bool use_gpu      = (std::atoi(argv[3]) != 0);
    const char * tag        = argv[4];
    const char * out_json   = (argc > 5) ? argv[5] : nullptr;
    const bool is_alpha4    = (std::strstr(tag, "alpha4") != nullptr);
    const int n_gen         = 12;
    const float temp        = 0.8f;
    const int32_t top_k     = 40;
    const float top_p       = 0.95f;
    const int nt            = 4;

    Api api;
    if (!api.load(so_path)) return 3;

    auto ep = api.engine_default();
    ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (api.engine_create(&ep, &eng) != ZWAAN_STATUS_OK) return 4;

    auto mp = api.model_default();
    mp.n_gpu_layers = use_gpu ? 99 : 0;
    zwaan_model_t * model = nullptr;
    if (api.model_load(eng, model_path, &mp, &model) != ZWAAN_STATUS_OK) return 5;

    // Distinct logical inputs + independent per-sequence RNG seeds (A uses sid=0 => stream_seq=1 in both Z3 and alpha.4!).
    const SeqCfg sA{ "A", 0, 777u, {151644, 872, 198, 785, 6722, 315, 9625, 374}, false };
    const SeqCfg sB{ "B", 1, 888u, {785, 6722, 315, 4226, 374, 11, 323, 892}, false };
    const SeqCfg sC{ "C", 2, 999u, {32, 3691, 10870, 52129, 304, 12801, 315, 220}, false };
    const SeqCfg sP{ "PAD", 3, 123u, {151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643}, true };
    const SeqCfg sP2{ "PAD2", 4, 124u, {151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643}, true };

    std::ostringstream js;
    const char * gdis = std::getenv("GGML_CUDA_DISABLE_GRAPHS");
    js << "{\n  \"tag\": \"" << tag << "\",\n"
       << "  \"gpu\": " << (use_gpu ? "true" : "false") << ",\n"
       << "  \"graphs_disabled_env\": \"" << (gdis ? gdis : "unset") << "\",\n"
       << "  \"rng_note\": \"" << (is_alpha4 ? "alpha.4 stream_seq=seq_id+1 (sid=0 matches Z3 stream_seq=1)" : "Z3 canonical stream_seq=1") << "\",\n"
       << "  \"cells\": [\n";

    bool first_cell = true;
    int routing_failures = 0;
    for (bool paged : {false, true}) {
        for (bool fa : {false, true}) {
            if (!first_cell) js << ",\n";
            first_cell = false;

            std::vector<SeqTrace> soloA, soloB, soloC, permABC, permCAB, permCBA, phABP, phBAP, phAPP, phPAP, chg, shiftedA, soloAslot2;
            std::vector<SeqTrace> tfCAB, tfCBA, tfBAP, tfPAP, tfABC_vs_solo, tfChg_vs_solo, tfShift5_vs_solo;
            SeqCfg sAslot2 = sA; sAslot2.sid = 2;
            bool ok = true;
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA}, n_gen, temp, top_k, top_p, 0, soloA);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sB}, n_gen, temp, top_k, top_p, 0, soloB);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sC}, n_gen, temp, top_k, top_p, 0, soloC);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA, sB, sC}, n_gen, temp, top_k, top_p, 0, permABC);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sC, sA, sB}, n_gen, temp, top_k, top_p, 0, permCAB);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sC, sB, sA}, n_gen, temp, top_k, top_p, 0, permCBA);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA, sB, sP}, n_gen, temp, top_k, top_p, 0, phABP);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sB, sA, sP}, n_gen, temp, top_k, top_p, 0, phBAP);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA, sP, sP2}, n_gen, temp, top_k, top_p, 0, phAPP);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sP, sA, sP2}, n_gen, temp, top_k, top_p, 0, phPAP);
            ok &= run_changing_shape(api, model, paged, fa, use_gpu, nt, sA, sB, sC, temp, top_k, top_p, chg);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA}, n_gen, temp, top_k, top_p, 5, shiftedA);
            ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sAslot2}, n_gen, temp, top_k, top_p, 0, soloAslot2);
            // Teacher-forced identical-history replays (separating true kernel drift from post-divergence tokens).
            if (ok) {
                const auto & ref_abc  = find_label(permABC, "A")->toks;
                const auto & ref_abp  = find_label(phABP, "A")->toks;
                const auto & ref_app  = find_label(phAPP, "A")->toks;
                const auto & ref_solo = soloA[0].toks;
                ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sC, sA, sB}, n_gen, temp, top_k, top_p, 0, tfCAB, &ref_abc);
                ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sC, sB, sA}, n_gen, temp, top_k, top_p, 0, tfCBA, &ref_abc);
                ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sB, sA, sP}, n_gen, temp, top_k, top_p, 0, tfBAP, &ref_abp);
                ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sP, sA, sP2}, n_gen, temp, top_k, top_p, 0, tfPAP, &ref_app);
                ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA, sB, sC}, n_gen, temp, top_k, top_p, 0, tfABC_vs_solo, &ref_solo);
                ok &= run_changing_shape(api, model, paged, fa, use_gpu, nt, sA, sB, sC, temp, top_k, top_p, tfChg_vs_solo, &ref_solo);
                ok &= run_scenario(api, model, paged, fa, use_gpu, nt, {sA}, n_gen, temp, top_k, top_p, 5, tfShift5_vs_solo, &ref_solo);
            }
            if (!ok) {
                std::fprintf(stderr, "scenario failed paged=%d fa=%d\n", (int)paged, (int)fa);
                api.model_free(model); api.engine_free(eng);
                return 6;
            }

            // Greedy step-0 output routing verification (A, B, C must never cross-route).
            const int32_t gA = (int32_t)(std::max_element(soloA[0].logits_by_step[0].begin(), soloA[0].logits_by_step[0].end()) - soloA[0].logits_by_step[0].begin());
            const int32_t gB = (int32_t)(std::max_element(soloB[0].logits_by_step[0].begin(), soloB[0].logits_by_step[0].end()) - soloB[0].logits_by_step[0].begin());
            const int32_t gC = (int32_t)(std::max_element(soloC[0].logits_by_step[0].begin(), soloC[0].logits_by_step[0].end()) - soloC[0].logits_by_step[0].begin());
            auto check_route = [&](const std::vector<SeqTrace> & tr, const std::string & lbl, int32_t exp_g) -> bool {
                const auto * t = find_label(tr, lbl);
                if (!t || t->logits_by_step.empty()) return false;
                const int32_t got = (int32_t)(std::max_element(t->logits_by_step[0].begin(), t->logits_by_step[0].end()) - t->logits_by_step[0].begin());
                return got == exp_g;
            };
            const bool routing_ok =
                check_route(permABC, "A", gA) && check_route(permABC, "B", gB) && check_route(permABC, "C", gC) &&
                check_route(permCAB, "A", gA) && check_route(permCAB, "B", gB) && check_route(permCAB, "C", gC) &&
                check_route(permCBA, "A", gA) && check_route(permCBA, "B", gB) && check_route(permCBA, "C", gC) &&
                check_route(phABP,   "A", gA) && check_route(phABP,   "B", gB) &&
                check_route(phBAP,   "A", gA) && check_route(phBAP,   "B", gB) &&
                check_route(phAPP,   "A", gA) && check_route(phPAP,   "A", gA) &&
                check_route(chg,     "A", gA) && check_route(chg,     "B", gB) && check_route(chg,     "C", gC);
            if (!routing_ok) ++routing_failures;

            const uint64_t ssA = 1u;
            const auto d_abc_cab  = compare_traces(*find_label(permABC, "A"), *find_label(permCAB, "A"), find_label(tfCAB, "A"),           temp, top_k, top_p, sA.seed, ssA);
            const auto d_abc_cba  = compare_traces(*find_label(permABC, "A"), *find_label(permCBA, "A"), find_label(tfCBA, "A"),           temp, top_k, top_p, sA.seed, ssA);
            const auto d_abp_bap  = compare_traces(*find_label(phABP,   "A"), *find_label(phBAP,   "A"), find_label(tfBAP, "A"),           temp, top_k, top_p, sA.seed, ssA);
            const auto d_app_pap  = compare_traces(*find_label(phAPP,   "A"), *find_label(phPAP,   "A"), find_label(tfPAP, "A"),           temp, top_k, top_p, sA.seed, ssA);
            const auto d_solo_abc = compare_traces(soloA[0], *find_label(permABC, "A"),                  find_label(tfABC_vs_solo, "A"),   temp, top_k, top_p, sA.seed, ssA);
            const auto d_solo_chg = compare_traces(soloA[0], *find_label(chg,     "A"),                  find_label(tfChg_vs_solo, "A"),   temp, top_k, top_p, sA.seed, ssA);
            const auto d_solo_shf = compare_traces(soloA[0], shiftedA[0],                                &tfShift5_vs_solo[0],             temp, top_k, top_p, sA.seed, ssA);
            const auto d_solo_s2  = compare_traces(soloA[0], soloAslot2[0],                              &soloAslot2[0],                   temp, top_k, top_p, sA.seed, is_alpha4 ? 3u : 1u);

            std::printf("[%s gpu=%d gdis=%s paged=%d fa=%d] route=%d greedy=(%d,%d,%d) | "
                        "A_perm(ABC/CAB)=div:%d/tf:%.3e/free:%.3e A_perm(ABC/CBA)=div:%d/tf:%.3e/free:%.3e | "
                        "A_ph(ABP/BAP)=div:%d/tf:%.3e/free:%.3e A_ph(APP/PAP)=div:%d/tf:%.3e/free:%.3e | "
                        "A_chg=div:%d/tf:%.3e/free:%.3e A_shift5=div:%d/tf:%.3e/free:%.3e A_s0_vs_s2=div:%d/tf:%.3e/free:%.3e\n",
                        tag, (int)use_gpu, gdis ? gdis : "-", (int)paged, (int)fa, (int)routing_ok, gA, gB, gC,
                        d_abc_cab.first_div_tok, d_abc_cab.tf_max_logit_abs, d_abc_cab.max_logit_abs,
                        d_abc_cba.first_div_tok, d_abc_cba.tf_max_logit_abs, d_abc_cba.max_logit_abs,
                        d_abp_bap.first_div_tok, d_abp_bap.tf_max_logit_abs, d_abp_bap.max_logit_abs,
                        d_app_pap.first_div_tok, d_app_pap.tf_max_logit_abs, d_app_pap.max_logit_abs,
                        d_solo_chg.first_div_tok, d_solo_chg.tf_max_logit_abs, d_solo_chg.max_logit_abs,
                        d_solo_shf.first_div_tok, d_solo_shf.tf_max_logit_abs, d_solo_shf.max_logit_abs,
                        d_solo_s2.first_div_tok, d_solo_s2.tf_max_logit_abs, d_solo_s2.max_logit_abs);

            auto emit_ds = [&](const char * name, const DiffStats & d) {
                js << "        \"" << name << "\": {\"first_div_tok\":" << d.first_div_tok
                   << ",\"first_div_logit_step\":" << d.first_div_logit_step
                   << ",\"max_logit_abs\":" << d.max_logit_abs
                   << ",\"pre_div_max_logit_abs\":" << d.pre_div_max_logit_abs
                   << ",\"at_div_max_logit_abs\":" << d.at_div_max_logit_abs
                   << ",\"at_div_max_logit_rel\":" << d.at_div_max_logit_rel
                   << ",\"tf_max_logit_abs\":" << d.tf_max_logit_abs
                   << ",\"tf_max_logit_rel\":" << d.tf_max_logit_rel
                   << ",\"tf_rms_logit_err\":" << d.tf_rms_logit_err
                   << ",\"tf_first_div_step\":" << d.tf_first_div_step
                   << ",\"rms_logit_err\":" << d.rms_logit_err
                   << ",\"step0_div_exact\":" << d.step0_div_exact
                   << ",\"rng_state_before_draw\":" << d.rng_state_before_draw
                   << ",\"ref\":" << json_topinfo(d.ref_info)
                   << ",\"cand\":" << json_topinfo(d.cand_info) << "}";
            };
            js << "    {\n"
               << "      \"paged\": " << (paged ? "true" : "false") << ",\n"
               << "      \"flash_attn\": " << (fa ? "true" : "false") << ",\n"
               << "      \"routing_ok\": " << (routing_ok ? "true" : "false") << ",\n"
               << "      \"greedy0\": {\"A\":" << gA << ",\"B\":" << gB << ",\"C\":" << gC << "},\n"
               << "      \"tokens_A\": {\"solo\":" << json_toks(soloA[0].toks)
               << ",\"perm_ABC\":" << json_toks(find_label(permABC,"A")->toks)
               << ",\"perm_CAB\":" << json_toks(find_label(permCAB,"A")->toks)
               << ",\"perm_CBA\":" << json_toks(find_label(permCBA,"A")->toks)
               << ",\"ph_ABP\":"   << json_toks(find_label(phABP,"A")->toks)
               << ",\"ph_BAP\":"   << json_toks(find_label(phBAP,"A")->toks)
               << ",\"ph_APP\":"   << json_toks(find_label(phAPP,"A")->toks)
               << ",\"ph_PAP\":"   << json_toks(find_label(phPAP,"A")->toks)
               << ",\"changing\":" << json_toks(find_label(chg,"A")->toks)
               << ",\"shift5\":"   << json_toks(shiftedA[0].toks) << "},\n"
               << "      \"diffs\": {\n";
            emit_ds("perm_ABC_vs_CAB", d_abc_cab); js << ",\n";
            emit_ds("perm_ABC_vs_CBA", d_abc_cba); js << ",\n";
            emit_ds("ph_ABP_vs_BAP",   d_abp_bap); js << ",\n";
            emit_ds("ph_APP_vs_PAP",   d_app_pap); js << ",\n";
            emit_ds("solo_vs_permABC", d_solo_abc); js << ",\n";
            emit_ds("solo_vs_changing", d_solo_chg); js << ",\n";
            emit_ds("solo_vs_shift5",  d_solo_shf); js << ",\n";
            emit_ds("solo_s0_vs_s2",   d_solo_s2);  js << "\n      }\n    }";
        }
    }
    js << "\n  ],\n  \"routing_failures\": " << routing_failures << "\n}\n";
    if (out_json) {
        std::ofstream ofs(out_json);
        ofs << js.str();
    }
    api.model_free(model);
    api.engine_free(eng);
    return routing_failures == 0 ? 0 : 1;
}
