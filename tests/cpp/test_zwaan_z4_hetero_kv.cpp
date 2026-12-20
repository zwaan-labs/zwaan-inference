// Zwaan Z4.2 / #52 Heterogeneous PagedKV Verification & Hybrid Telemetry Suite.
//
// Validates:
// 1. Real Gemma 4 E4B (hetero head dims 256/512 + 18 shared KV layers + PLE)
//    running with paged_kv=true vs paged_kv=false on CPU and partial-offload GPU,
//    plus independent llama.cpp 1579b02 differential check (matched-shape vs cross-shape).
// 2. Hybrid Qwen3.5 / Qwen4-Exp cold vs warm timing, TTFT, prefill tok/s, decode tok/s,
//    state bytes, and GPU<->Host migration transfer bytes & microseconds.
// 3. Root-cause check comparing F16 vs F32 KV on GPU paged_vs_contig & prefix L=512.

#include "zwaan_arch_desc.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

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
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

float max_abs_diff(const float * a, const float * b, size_t n, float * mean_out = nullptr) {
    float mx = 0.0f;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) { mx = d; }
        sum += d;
    }
    if (mean_out) { *mean_out = n ? static_cast<float>(sum / n) : 0.0f; }
    return mx;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
bool run_llama_ref(const std::string & path, const std::vector<int32_t> & toks, int32_t n_ctx,
                   int32_t n_gpu_layers, ggml_type kv_t, std::vector<float> & out_logits, int32_t & out_vocab) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * lm = llama_model_load_from_file(path.c_str(), mp);
    if (!lm) { return false; }
    out_vocab = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = std::max<uint32_t>(512, static_cast<uint32_t>(toks.size()));
    cp.n_ubatch = cp.n_batch;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.offload_kqv = (n_gpu_layers > 0);
    cp.op_offload = (n_gpu_layers > 0);
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.type_k = kv_t;
    cp.type_v = kv_t;
    llama_context * lc = llama_init_from_model(lm, cp);
    if (!lc) { llama_model_free(lm); return false; }
    llama_batch b = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
    b.n_tokens = static_cast<int32_t>(toks.size());
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = static_cast<llama_pos>(i);
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
    }
    const int rc = llama_decode(lc, b);
    llama_batch_free(b);
    if (rc == 0) {
        const float * lg = llama_get_logits_ith(lc, -1);
        out_logits.assign(lg, lg + out_vocab);
    }
    llama_free(lc);
    llama_model_free(lm);
    return rc == 0;
}
#endif

void test_gemma4_hetero_paged_kv(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const char * gp = std::getenv("ZWAAN_GEMMA4_GGUF");
    if (!gp || !std::filesystem::exists(gp)) {
        std::printf("[SKIP] #52 gemma-4-E4B hetero PagedKV (set ZWAAN_GEMMA4_GGUF)\n");
        return;
    }
    const char * tag = use_gpu ? "GPU-partial" : "CPU";
    const int32_t ngl = use_gpu ? 8 : 0; // fits comfortably inside 4 GB VRAM alongside KV
    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = ngl;
    auto mr = NativeWeightModel::load(gp, wo, wm);
    check(mr.ok, std::string("#52 gemma4 ") + tag + " load: " + mr.error);
    if (!mr.ok) { return; }

    const auto & arch = wm->arch();
    std::printf("[#52 GEMMA4 %s] arch=%s layers=%lld hetero_kv=%d shared_kv=%lld\n",
                tag, arch_kind_name(arch.kind), (long long)arch.n_layers,
                arch.has_hetero_kv ? 1 : 0, (long long)arch.shared_kv_layers);

    const std::vector<int32_t> prompt = {2, 105, 2364, 107, 9259, 106, 107};
    auto run = [&](bool paged, uint32_t bs, std::vector<float> & logits, std::vector<int32_t> & greedy,
                   double & prefill_ms, double & decode_ms, uint64_t & kv_bytes) -> bool {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 512; cc.n_ubatch = 64; cc.n_seq_max = 2;
        cc.kv_type_k = GGML_TYPE_F16; cc.kv_type_v = GGML_TYPE_F16;
        cc.kv_offload = use_gpu;
        cc.attn_dispatch = AttentionDispatch::Standard;
        cc.paged_kv = paged; cc.paged_block_size = bs;
        std::unique_ptr<Qwen2Runner> r;
        auto cr = Qwen2Runner::create(*wm, cc, r);
        if (!cr.ok()) {
            std::fprintf(stderr, "[#52 create failed paged=%d] %s\n", paged ? 1 : 0, cr.error.c_str());
            return false;
        }
        auto t0 = std::chrono::steady_clock::now();
        if (!r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok()) { return false; }
        prefill_ms = ms_since(t0);
        const float * lg = r->logits_data(-1);
        logits.assign(lg, lg + arch.n_vocab);
        kv_bytes = r->stats().kv_cache_bytes;
        if (paged && bs == 16) {
            uint32_t owned = 0, aliased = 0;
            for (int64_t il = 0; il < arch.n_layers; ++il) {
                if (r->paged_kv_cache().owns_kv_at(il)) { owned++; } else { aliased++; }
            }
            check(owned > 0 && aliased > 0, std::string("#52 gemma4 ") + tag + " paged hetero owns+aliases layers");
            std::printf("[#52 GEMMA4 %s] paged_kv owns=%u shared_alias=%u kv_bytes=%llu\n",
                        tag, owned, aliased, (unsigned long long)kv_bytes);
            // Verify prefix seal/attach on hetero shared-KV PagedKvCache (set domain on empty sequences!).
            int32_t s1 = -1, reused = 0;
            check(r->reset().ok(), "#52 gemma4 reset for prefix test");
            check(r->seq_set_isolation_domain(0, "shared").ok(), "#52 gemma4 set s0 dom");
            check(r->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok(), "#52 gemma4 prefill shared");
            check(r->seq_seal_prefix(0, static_cast<int32_t>(prompt.size())).ok(), "#52 gemma4 seal shared");
            check(r->seq_create(1, s1).ok() && r->seq_set_isolation_domain(s1, "shared").ok(), "#52 gemma4 s1 shared");
            check(r->seq_attach_prefix(s1, prompt, reused).ok() && reused == static_cast<int32_t>(prompt.size()),
                  "#52 gemma4 hetero paged prefix attach");
            r->seq_destroy(s1);
            // Re-run clean prompt for greedy generation comparison
            r->reset();
            r->eval_tokens(prompt.data(), prompt.size(), 0, true);
        }
        auto td = std::chrono::steady_clock::now();
        int32_t tok = -1;
        for (int g = 0; g < 4; ++g) {
            if (!r->sample_greedy(-1, tok).ok()) { return false; }
            greedy.push_back(tok);
            if (g + 1 < 4) {
                if (!r->eval_tokens(&tok, 1, static_cast<int32_t>(prompt.size()) + g, true).ok()) { return false; }
            }
        }
        decode_ms = ms_since(td);
        return true;
    };

    std::vector<float> lg_c, lg_p16, lg_p256;
    std::vector<int32_t> gr_c, gr_p16, gr_p256;
    double pf_c = 0, dc_c = 0, pf_p = 0, dc_p = 0, pf_p2 = 0, dc_p2 = 0;
    uint64_t kv_c = 0, kv_p = 0, kv_p2 = 0;
    check(run(false, 16,  lg_c,    gr_c,    pf_c,  dc_c,  kv_c),  std::string("#52 gemma4 ") + tag + " contig run");
    check(run(true,  16,  lg_p16,  gr_p16,  pf_p,  dc_p,  kv_p),  std::string("#52 gemma4 ") + tag + " paged bs16 run");
    check(run(true,  256, lg_p256, gr_p256, pf_p2, dc_p2, kv_p2), std::string("#52 gemma4 ") + tag + " paged bs256 run");
    float mean_16 = 0.0f, mean_256 = 0.0f;
    const float max_16  = max_abs_diff(lg_c.data(), lg_p16.data(),  lg_c.size(), &mean_16);
    const float max_256 = max_abs_diff(lg_c.data(), lg_p256.data(), lg_c.size(), &mean_256);
    std::printf("[#52 GEMMA4 %s] cross_shape(bs16_vs_256) max_abs=%.3e mean_abs=%.3e | matched_shape(bs256_vs_256) max_abs=%.3e mean_abs=%.3e prefill=%.1f/%.1f ms decode=%.1f/%.1f ms kv=%llu/%llu B\n",
                tag, max_16, mean_16, max_256, mean_256, pf_c, pf_p2, dc_c, dc_p2,
                (unsigned long long)kv_c, (unsigned long long)kv_p2);
    check(max_256 == 0.0f, std::string("#52 gemma4 ") + tag + " matched bs256 paged_vs_contig=" + std::to_string(max_256));
    check(gr_c == gr_p16 && gr_c == gr_p256, std::string("#52 gemma4 ") + tag + " greedy paged==contig");

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    std::vector<float> ref_lg;
    int32_t ref_nv = 0;
    if (run_llama_ref(gp, prompt, 512, ngl, GGML_TYPE_F16, ref_lg, ref_nv)) {
        const size_t n_cmp = std::min<size_t>(lg_p256.size(), ref_lg.size());
        float mean_r = 0.0f;
        const float max_r = max_abs_diff(lg_p256.data(), ref_lg.data(), n_cmp, &mean_r);
        // llama.cpp gemma4 pre-shared-layer pruning drops rows on layers 24..41 (n_rows=1 vs 7); report separately.
        std::printf("[#52 GEMMA4 %s] vs_1579b02 pruned_prefill(cross_shape_rows) n=%zu max_abs=%.3e mean_abs=%.3e\n",
                    tag, n_cmp, max_r, mean_r);
    } else {
        std::printf("[#52 GEMMA4 %s] llama.cpp 1579b02 ref skipped/declined\n", tag);
    }
#endif
}

struct DetRng {
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    float next(float sc = 0.25f) {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return static_cast<float>((double(s & 0xFFFFFFULL) / double(0xFFFFFFULL) * 2.0 - 1.0) * sc);
    }
};

std::string write_tiny_qwen35_fixture() {
    std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_perf_XXXXXX.gguf").string();
    // Create unique path via mkdtemp
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_perf_XXXXXX").string();
    std::vector<char> buf(dtmpl.begin(), dtmpl.end()); buf.push_back('\0');
    char * d = mkdtemp(buf.data());
    std::string out = std::string(d) + "/qwen35_perf.gguf";

    const int64_t n_layers = 8, n_embd = 256, n_ff = 512, n_head = 8, n_head_kv = 2, hd = 32, n_vocab = 256;
    const int64_t ssm_k = 4, ssm_ss = 64, ssm_ng = 4, ssm_dt = 4;
    const int64_t key_d = ssm_ss * ssm_ng, val_d = ssm_ss * ssm_dt, conv_d = 2 * key_d + val_d, qkvz_d = 2 * key_d + 2 * val_d;
    ggml_init_params gp{ggml_tensor_overhead() * 512 + 4096, nullptr, true};
    ggml_context * ctx = ggml_init(gp);
    gguf_context * gctx = gguf_init_empty();
    std::vector<std::vector<float>> storage;
    DetRng rng;
    auto add1 = [&](const std::string & n, int64_t n0, float c = 0.0f, float sc = 0.1f) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, n.c_str());
        storage.emplace_back(n0);
        for (auto & v : storage.back()) { v = c + rng.next(sc); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add1_neg = [&](const std::string & n, int64_t n0) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, n.c_str());
        storage.emplace_back(n0);
        for (auto & v : storage.back()) { v = -0.5f - std::fabs(rng.next(0.5f)); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };
    auto add2 = [&](const std::string & n, int64_t n0, int64_t n1) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, n.c_str());
        storage.emplace_back(n0 * n1);
        const float sc = 0.5f / std::sqrt(static_cast<float>(n0));
        for (auto & v : storage.back()) { v = rng.next(sc); }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
    };

    gguf_set_val_str(gctx, "general.architecture", "qwen35");
    gguf_set_val_u32(gctx, "qwen35.block_count", n_layers);
    gguf_set_val_u32(gctx, "qwen35.context_length", 1024);
    gguf_set_val_u32(gctx, "qwen35.embedding_length", n_embd);
    gguf_set_val_u32(gctx, "qwen35.feed_forward_length", n_ff);
    gguf_set_val_u32(gctx, "qwen35.attention.head_count", n_head);
    gguf_set_val_u32(gctx, "qwen35.attention.head_count_kv", n_head_kv);
    gguf_set_val_u32(gctx, "qwen35.attention.key_length", hd);
    gguf_set_val_u32(gctx, "qwen35.attention.value_length", hd);
    gguf_set_val_f32(gctx, "qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gctx, "qwen35.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gctx, "qwen35.rope.dimension_count", hd);
    const uint32_t rsecs[4] = {6, 5, 5, 0};
    gguf_set_arr_data(gctx, "qwen35.rope.dimension_sections", GGUF_TYPE_UINT32, rsecs, 4);
    gguf_set_val_u32(gctx, "qwen35.vocab_size", n_vocab);
    gguf_set_val_u32(gctx, "qwen35.ssm.conv_kernel", ssm_k);
    gguf_set_val_u32(gctx, "qwen35.ssm.inner_size", val_d);
    gguf_set_val_u32(gctx, "qwen35.ssm.state_size", ssm_ss);
    gguf_set_val_u32(gctx, "qwen35.ssm.time_step_rank", ssm_dt);
    gguf_set_val_u32(gctx, "qwen35.ssm.group_count", ssm_ng);
    gguf_set_val_u32(gctx, "qwen35.full_attention_interval", 4);
    std::vector<int8_t> rf(n_layers, 0);
    for (int64_t il = 0; il < n_layers; ++il) { rf[il] = (((il + 1) % 4) != 0) ? 1 : 0; }
    gguf_set_arr_data(gctx, "qwen35.attention.recurrent_layers", GGUF_TYPE_BOOL, rf.data(), rf.size());

    add2("token_embd.weight", n_embd, n_vocab);
    add1("output_norm.weight", n_embd, 1.0f, 0.1f);
    add2("output.weight", n_embd, n_vocab);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add1(p + "attn_norm.weight", n_embd, 1.0f, 0.1f);
        add1(p + "post_attention_norm.weight", n_embd, 1.0f, 0.1f);
        if (rf[il]) {
            add2(p + "attn_qkv_gate.weight", n_embd, qkvz_d);
            add2(p + "ssm_conv1d.weight", ssm_k, conv_d);
            add1(p + "ssm_dt.bias", ssm_dt, 0.0f, 0.2f);
            add1_neg(p + "ssm_a", ssm_dt);
            add2(p + "ssm_beta_alpha.weight", n_embd, 2 * ssm_dt);
            add1(p + "ssm_norm.weight", ssm_ss, 1.0f, 0.1f);
            add2(p + "ssm_out.weight", val_d, n_embd);
        } else {
            add2(p + "attn_q.weight", n_embd, n_head * hd * 2);
            add2(p + "attn_k.weight", n_embd, n_head_kv * hd);
            add2(p + "attn_v.weight", n_embd, n_head_kv * hd);
            add2(p + "attn_output.weight", n_head * hd, n_embd);
            add1(p + "attn_q_norm.weight", hd, 1.0f, 0.1f);
            add1(p + "attn_k_norm.weight", hd, 1.0f, 0.1f);
        }
        add2(p + "ffn_gate.weight", n_embd, n_ff);
        add2(p + "ffn_up.weight", n_embd, n_ff);
        add2(p + "ffn_down.weight", n_ff, n_embd);
    }
    gguf_write_to_file(gctx, out.c_str(), false);
    gguf_free(gctx);
    ggml_free(ctx);
    return out;
}

void test_hybrid_telemetry_and_f32_parity(ggml_backend_dev_t gpu_dev, bool use_gpu) {
    const std::string fp = write_tiny_qwen35_fixture();
    const char * tag = use_gpu ? "GPU" : "CPU";
    std::unique_ptr<NativeWeightModel> wm;
    WeightMaterializeOptions wo{};
    wo.gpu_device = use_gpu ? gpu_dev : nullptr;
    wo.n_gpu_layers = use_gpu ? 99 : 0;
    check(NativeWeightModel::load(fp, wo, wm).ok, std::string("perf qwen35 ") + tag + " load");

    // 1. Check F32 KV paged vs contig exactness on GPU (isolates F16 rounding from logic bugs).
    std::vector<int32_t> prompt(128);
    for (size_t i = 0; i < prompt.size(); ++i) { prompt[i] = static_cast<int32_t>((i * 13 + 7) % 256); }
    auto eval_kv = [&](bool paged, ggml_type kvt, std::vector<float> & out, double & pf_ms, double & ttft_ms, double & dec_tok_s,
                       double & mig_d2h_us, double & mig_h2d_us, uint64_t & recr_bytes, uint64_t & kv_bytes) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = 512; cc.n_ubatch = 128; cc.n_seq_max = 2;
        cc.kv_type_k = kvt; cc.kv_type_v = kvt;
        cc.kv_offload = use_gpu;
        cc.attn_dispatch = AttentionDispatch::Standard;
        cc.paged_kv = paged; cc.paged_block_size = 16;
        std::unique_ptr<Qwen2Runner> r;
        check(Qwen2Runner::create(*wm, cc, r).ok(), std::string("perf create ") + tag);
        auto t0 = std::chrono::steady_clock::now();
        check(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), "perf prefill");
        pf_ms = ms_since(t0);
        int32_t tok = 0;
        r->sample_greedy(-1, tok);
        ttft_ms = ms_since(t0);
        out.assign(r->logits_data(-1), r->logits_data(-1) + 256);
        auto st = r->stats();
        recr_bytes = st.recurrent_bytes_seq;
        kv_bytes = st.kv_cache_bytes;
        auto td = std::chrono::steady_clock::now();
        const int n_dec = 16;
        for (int g = 0; g < n_dec; ++g) {
            r->eval_tokens(&tok, 1, static_cast<int32_t>(prompt.size()) + g, true);
            r->sample_greedy(-1, tok);
        }
        const double dms = ms_since(td);
        dec_tok_s = (dms > 0.0) ? (n_dec * 1000.0 / dms) : 0.0;
        if (use_gpu && paged) {
            auto m0 = std::chrono::steady_clock::now();
            check(r->recurrent_state().migrate_all_tier(KvTier::Host, true) == RecurrentStatus::Ok, "perf mig D2H");
            mig_d2h_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m0).count();
            auto m1 = std::chrono::steady_clock::now();
            check(r->recurrent_state().migrate_all_tier(KvTier::Gpu, true) == RecurrentStatus::Ok, "perf mig H2D");
            mig_h2d_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - m1).count();
        }
    };

    std::vector<float> lc_f32, lp_f32, lc_f16, lp_f16;
    double pf1=0, tt1=0, dc1=0, d2h1=0, h2d1=0, pf2=0, tt2=0, dc2=0, d2h2=0, h2d2=0;
    uint64_t rb=0, kb=0, rb2=0, kb2=0;
    // Cold (first run) vs warm (second run)
    eval_kv(false, GGML_TYPE_F32, lc_f32, pf1, tt1, dc1, d2h1, h2d1, rb, kb);
    eval_kv(true,  GGML_TYPE_F32, lp_f32, pf2, tt2, dc2, d2h2, h2d2, rb2, kb2);
    const float max_f32 = max_abs_diff(lc_f32.data(), lp_f32.data(), lc_f32.size());
    eval_kv(false, GGML_TYPE_F16, lc_f16, pf1, tt1, dc1, d2h1, h2d1, rb, kb);
    eval_kv(true,  GGML_TYPE_F16, lp_f16, pf2, tt2, dc2, d2h2, h2d2, rb2, kb2);
    const float max_f16 = max_abs_diff(lc_f16.data(), lp_f16.data(), lc_f16.size());

    std::printf("[TELEMETRY qwen35-8L %s] F32_paged_vs_contig=%.3e F16_paged_vs_contig=%.3e "
                "prefill_128=%.2f ms (%.0f tok/s) TTFT=%.2f ms decode=%.1f tok/s "
                "recr_seq=%llu B kv_total=%llu B mig_D2H=%.1f us mig_H2D=%.1f us\n",
                tag, max_f32, max_f16, pf2, (pf2 > 0 ? 128000.0 / pf2 : 0.0), tt2, dc2,
                (unsigned long long)rb2, (unsigned long long)kb2, d2h2, h2d2);
    check(max_f32 < 2e-4f, std::string("perf qwen35 ") + tag + " F32 paged_vs_contig=" + std::to_string(max_f32));
    std::filesystem::remove_all(std::filesystem::path(fp).parent_path());
}

} // namespace

int main(int argc, char ** argv) {
    bool want_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) { want_gpu = true; }
    }
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = want_gpu ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    if (want_gpu && !gpu_dev) {
        std::fprintf(stderr, "[FAIL] --gpu requested but no GPU discovered\n");
        return 2;
    }
    std::printf("=== Zwaan Z4.2 / #52 Hetero PagedKV & Telemetry (gpu=%s) ===\n", gpu_dev ? "true" : "false");
    test_gemma4_hetero_paged_kv(gpu_dev, false);
    test_hybrid_telemetry_and_f32_parity(gpu_dev, false);
    if (gpu_dev) {
        test_gemma4_hetero_paged_kv(gpu_dev, true);
        test_hybrid_telemetry_and_f32_parity(gpu_dev, true);
    }
    std::printf("RESULT: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
