// Regression tests for #127 reset determinism, creation-order invariance,
// hidden-capture clearing on reset(), and optional --gpu cross-backend MUL_MAT_ID characterization.

#include "zwaan_qwen2_runner.h"
#include "zwaan_weight_loader.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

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

struct DetRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next_f32(float amp) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const uint32_t u = static_cast<uint32_t>((s * 2685821657736338717ULL) >> 40);
        return amp * (static_cast<float>(u) / 8388608.0f - 1.0f);
    }
};

std::string write_hybrid_moe_fixture(const std::string & path) {
    gguf_context * gc = gguf_init_empty();
    const int64_t n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 48, n_ff = 128;
    const int64_t n_layers = 4, hc = 4, hc_lr = 16, n_exp = 4, n_used = 2, n_ff_exp = 32;
    const int64_t ssm_k = 4, ssm_d = 16, ssm_nv = 2, ssm_nk = 2;
    const int64_t key_dim = ssm_d * ssm_nk, val_dim = ssm_d * ssm_nv, conv_dim = 2 * key_dim + val_dim;

    gguf_set_val_str(gc, "general.architecture", "qwen4exp");
    gguf_set_val_str(gc, "general.name", "tiny-reset-det-qwen4");
    gguf_set_val_u32(gc, "qwen4exp.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen4exp.context_length", 256);
    gguf_set_val_u32(gc, "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen4exp.feed_forward_length", n_ff);
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen4exp.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen4exp.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen4exp.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen4exp.rope.dimension_count", hd);
    const uint32_t rsec[4] = {4, 4, 0, 0};
    gguf_set_arr_data(gc, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rsec, 4);
    gguf_set_val_u32(gc, "qwen4exp.vocab_size", n_vocab);
    gguf_set_val_u32(gc, "qwen4exp.expert_count", n_exp);
    gguf_set_val_u32(gc, "qwen4exp.expert_used_count", n_used);
    gguf_set_val_u32(gc, "qwen4exp.expert_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen4exp.expert_shared_feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen4exp.ssm.conv_kernel", ssm_k);
    gguf_set_val_u32(gc, "qwen4exp.ssm.inner_size", val_dim);
    gguf_set_val_u32(gc, "qwen4exp.ssm.state_size", ssm_d);
    gguf_set_val_u32(gc, "qwen4exp.ssm.time_step_rank", ssm_nv);
    gguf_set_val_u32(gc, "qwen4exp.ssm.group_count", ssm_nk);
    gguf_set_val_u32(gc, "qwen4exp.full_attention_interval", 4);
    const int8_t rflags[4] = {1, 1, 1, 0};
    gguf_set_arr_data(gc, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, rflags, 4);
    gguf_set_val_u32(gc, "qwen4exp.hyper_connection.count", hc);
    gguf_set_val_u32(gc, "qwen4exp.hyper_connection.low_rank", hc_lr);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.head_count", 4);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.key_length", 16);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.top_k", 16);
    const int32_t cr[4] = {0, 0, 0, 0};
    gguf_set_arr_data(gc, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr, 4);

    std::vector<std::string> toks;
    std::vector<const char *> tok_ptrs;
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> ttypes(n_vocab, 1);
    for (int i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (auto & s : toks) { tok_ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), n_vocab);
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gc, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);

    ggml_init_params gp{64ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    DetRng rng;
    auto add_t = [&](const std::string & name, std::vector<int64_t> ne, float amp = 0.08f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    add_t("token_embd.weight", {n_embd, n_vocab});
    add_t("output.weight", {n_embd, n_vocab});
    add_t("output_hc_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
    add_t("output_hc_down.weight", {n_embd * hc, hc_lr});
    add_t("output_hc_up.weight", {hc_lr, n_embd * hc});
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_t(p + "hc_attn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add_t(p + "hc_attn_down_inject.weight", {n_embd * hc, hc_lr + hc});
        add_t(p + "hc_attn_up.weight", {hc_lr, n_embd * hc});
        add_t(p + "hc_ffn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add_t(p + "hc_ffn_down_inject.weight", {n_embd * hc, hc_lr + hc});
        add_t(p + "hc_ffn_up.weight", {hc_lr, n_embd * hc});
        if (il < 3) {
            add_t(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim});
            add_t(p + "ssm_conv1d.weight", {ssm_k, conv_dim});
            add_t(p + "ssm_dt.bias", {ssm_nv}, 0.0f, 0.1f, true);
            add_t(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            add_t(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv});
            add_t(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            add_t(p + "ssm_out.weight", {val_dim, n_embd});
        } else {
            add_t(p + "attn_q.weight", {n_embd, n_head * hd * 2});
            add_t(p + "attn_k.weight", {n_embd, n_kv * hd});
            add_t(p + "attn_v.weight", {n_embd, n_kv * hd});
            add_t(p + "attn_output.weight", {n_head * hd, n_embd});
            add_t(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_t(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
        }
        add_t(p + "ffn_gate_inp.weight", {n_embd, n_exp});
        add_t(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp});
        add_t(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp});
        add_t(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp});
        add_t(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp});
        add_t(p + "ffn_up_shexp.weight", {n_embd, n_ff_exp});
        add_t(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd});
        add_t(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.0f, 0.25f, true);
    }
    const bool ok = gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    check(ok, "write_hybrid_moe_fixture ok");
    return path;
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mad = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        mad = std::max(mad, std::fabs(a[i] - b[i]));
    }
    return mad;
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

std::vector<float> run_trial(Qwen2Runner & r, const std::vector<int32_t> & prompt, int n_dec, std::vector<int32_t> & out_toks) {
    check(r.reset().ok(), "runner reset ok");
    int32_t ne = 0, nt = 0;
    check(r.captured_hidden(-1, ne, nt) == nullptr, "captured_hidden cleared by reset()");
    check(r.eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true).ok(), "prefill ok");
    const int32_t v = r.vocab_size();
    const std::vector<float> prefill_lg(r.logits_data(-1), r.logits_data(-1) + v);
    out_toks.clear();
    int32_t pos = static_cast<int32_t>(prompt.size());
    int32_t tok = static_cast<int32_t>(std::max_element(prefill_lg.begin(), prefill_lg.end()) - prefill_lg.begin());
    out_toks.push_back(tok);
    for (int i = 1; i < n_dec; ++i) {
        check(r.eval_seq_tokens(0, &tok, 1, pos++, true).ok(), "decode ok");
        const float * lg = r.logits_data(-1);
        tok = static_cast<int32_t>(std::max_element(lg, lg + v) - lg);
        out_toks.push_back(tok);
    }
    return prefill_lg;
}

void test_reset_and_order_determinism(NativeWeightModel & wm, bool use_gpu, const char * tag) {
    Qwen2ContextConfig c64{};
    c64.n_ctx = 64; c64.n_ubatch = 32; c64.n_seq_max = 1;
    c64.n_threads = 2; c64.n_threads_batch = 2;
    c64.kv_offload = use_gpu;
    c64.attn_dispatch = use_gpu ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
    c64.expert_cache.mode = ExpertCacheMode::Off;
    c64.op_offload_mode = use_gpu ? OpOffloadMode::ForceOn : OpOffloadMode::ForceOff;

    Qwen2ContextConfig c128 = c64;
    c128.n_ctx = 128;

    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 25, 29};
    std::vector<int32_t> t_af, t_ar1, t_ar2, t_bf, t_128, t_64_after;

    std::unique_ptr<Qwen2Runner> ra, rb;
    check(Qwen2Runner::create(wm, c64, ra).ok() && ra, std::string(tag) + " create A");
    if (!ra) { return; }
    ra->set_hidden_capture_layers({static_cast<int32_t>(Qwen2Runner::HiddenTapId::ResultNorm)});

    const auto lg_af  = run_trial(*ra, prompt, 12, t_af);
    int32_t ne = 0, nt = 0;
    check(ra->captured_hidden(-1, ne, nt) != nullptr, std::string(tag) + " captured_hidden populated after eval");
    const auto lg_ar1 = run_trial(*ra, prompt, 12, t_ar1);
    const auto lg_ar2 = run_trial(*ra, prompt, 12, t_ar2);

    check(Qwen2Runner::create(wm, c64, rb).ok() && rb, std::string(tag) + " create B");
    const auto lg_bf = run_trial(*rb, prompt, 12, t_bf);

    check(t_af == t_ar1 && t_af == t_ar2 && t_af == t_bf, std::string(tag) + " tokens identical across reset and fresh ctx");
    check(max_abs_diff(lg_af.data(), lg_ar1.data(), lg_af.size()) == 0.0f &&
              max_abs_diff(lg_af.data(), lg_ar2.data(), lg_af.size()) == 0.0f &&
              max_abs_diff(lg_af.data(), lg_bf.data(), lg_af.size()) == 0.0f,
          std::string(tag) + " logits bit-exact (mad=0.0) across reset and fresh ctx");

    // Creation-order invariance: 64 -> 128 vs 128 -> 64.
    ra.reset();
    rb.reset();
    std::unique_ptr<Qwen2Runner> r1, r2, r3, r4;
    check(Qwen2Runner::create(wm, c64, r1).ok() && Qwen2Runner::create(wm, c128, r2).ok(),
          std::string(tag) + " order 64->128 create");
    const auto lg_128_a = run_trial(*r2, prompt, 8, t_128);
    r1.reset();
    r2.reset();
    check(Qwen2Runner::create(wm, c128, r3).ok() && Qwen2Runner::create(wm, c64, r4).ok(),
          std::string(tag) + " order 128->64 create");
    const auto lg_128_b = run_trial(*r3, prompt, 8, t_64_after);
    check(max_abs_diff(lg_128_a.data(), lg_128_b.data(), lg_128_a.size()) == 0.0f,
          std::string(tag) + " creation-order 64->128 vs 128->64 bit-exact");
    check(t_128 == t_64_after, std::string(tag) + " creation-order tokens identical");
}

} // namespace

int main(int argc, char ** argv) {
    bool want_gpu = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--gpu") == 0) { want_gpu = true; }
    }
    std::error_code ec;
    const auto tmp = std::filesystem::temp_directory_path() /
                     ("zwaan_reset_det_" + std::to_string(static_cast<unsigned long>(::getpid())));
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    const std::string p = write_hybrid_moe_fixture((tmp / "hybrid_moe.gguf").string());

    WeightMaterializeOptions wo_cpu{};
    wo_cpu.n_gpu_layers = 0;
    std::unique_ptr<NativeWeightModel> wm_cpu;
    const auto lres_cpu = NativeWeightModel::load(p, wo_cpu, wm_cpu);
    if (lres_cpu.ok && wm_cpu) {
        test_reset_and_order_determinism(*wm_cpu, false, "cpu_ec_off");
    } else {
        check(false, "cpu hybrid moe fixture load: " + lres_cpu.error);
    }

    if (want_gpu) {
        WeightMaterializeOptions wo_gpu{};
        wo_gpu.n_gpu_layers = 99;
        wo_gpu.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> wm_gpu;
        if (NativeWeightModel::load(p, wo_gpu, wm_gpu).ok && wm_gpu) {
            test_reset_and_order_determinism(*wm_gpu, true, "gpu_ec_off");
            // Cross-backend CPU vs GPU characterization (MUL_MAT_ID).
            Qwen2ContextConfig cc0{}, cc1{};
            cc0.n_ctx = 64; cc0.n_ubatch = 32; cc0.n_seq_max = 1; cc0.kv_offload = true;
            cc0.attn_dispatch = AttentionDispatch::FlashAttn; cc0.op_offload_mode = OpOffloadMode::ForceOff;
            cc0.expert_cache.mode = ExpertCacheMode::Off;
            cc1 = cc0; cc1.op_offload_mode = OpOffloadMode::ForceOn;
            std::unique_ptr<Qwen2Runner> r0, r1;
            if (Qwen2Runner::create(*wm_gpu, cc0, r0).ok() && Qwen2Runner::create(*wm_gpu, cc1, r1).ok()) {
                const std::vector<int32_t> pr = {1, 5, 9, 13, 17, 21, 25, 29};
                std::vector<int32_t> t0, t1;
                const auto l0 = run_trial(*r0, pr, 8, t0);
                const auto l1 = run_trial(*r1, pr, 8, t1);
                const float mad = max_abs_diff(l0.data(), l1.data(), l0.size());
                const double cos = cosine_sim(l0.data(), l1.data(), l0.size());
                std::printf("[gpu_mul_mat_id_char] oo0_vs_oo1 mad=%.6e cos=%.6f\n", static_cast<double>(mad), cos);
                check(std::isfinite(mad) && cos > 0.999, "gpu oo=0 vs oo=1 finite high cosine");
            }
        } else {
            std::printf("[gpu] skipped (no GPU device or load failed)\n");
        }
    }

    std::filesystem::remove_all(tmp, ec);
    std::printf("test_zwaan_reset_determinism: pass=%d fail=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
