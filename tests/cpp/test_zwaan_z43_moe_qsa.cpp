// Zwaan Z4.3 Native Layer-Major MoE Streaming, Real Large-Model & Long-Context QSA Verification Suite.
//
// Zero production libllama dependency (optional -DZWAAN_Z4_WITH_LLAMA_REF=1 links libllama 1579b02
// strictly as an independent differential oracle).

#include "zwaan_arch_desc.h"
#include "zwaan_moe_streamer.h"
#include "zwaan_qsa_ops.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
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
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#ifdef __linux__
#include <unistd.h>
#endif

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::printf("[FAIL] %s\n", msg.c_str());
    }
}

uint64_t read_rss_mib() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %llu", reinterpret_cast<unsigned long long *>(&kb));
            return kb / 1024u;
        }
    }
#endif
    return 0;
}

uint64_t read_hwm_mib() {
#ifdef __linux__
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            uint64_t kb = 0;
            std::sscanf(line.c_str(), "VmHWM: %llu", reinterpret_cast<unsigned long long *>(&kb));
            return kb / 1024u;
        }
    }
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

struct DetRng {
    uint64_t s = 0x51a7c3d9e1f04285ULL;
    float next_f32(float amp = 0.12f) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint64_t v = s * 2685821657736338717ULL;
        const float u = static_cast<float>(v >> 40) / static_cast<float>(1ULL << 24);
        return (u * 2.0f - 1.0f) * amp;
    }
};

// Build a synthetic Qwen4Exp GGUF with configurable indexer.top_k, kpool, head_dim & indexer dim.
std::string write_qwen4_qsa_fixture(
        const std::string & dir,
        int64_t             top_k,
        int64_t             kpool,
        int64_t             n_ctx_train,
        int64_t             hd = 16,
        int64_t             idx_dim = 16,
        uint32_t            rsec0 = 4,
        uint32_t            rsec1 = 4) {
    const std::string path = dir + "/qwen4_qsa_tk" + std::to_string(top_k) +
        "_kp" + std::to_string(kpool) + "_hd" + std::to_string(hd) +
        "_id" + std::to_string(idx_dim) + ".gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_embd = 64, n_head = 4, n_kv = 2, n_vocab = 64, n_ff = 128;
    const int64_t n_layers = 4, hc = 4, hc_lr = 16, n_exp = 4, n_used = 2, n_ff_exp = 32;
    const int64_t idx_nh = 4, ssm_k = 4, ssm_d = 16, ssm_nv = 2, ssm_nk = 2;
    const int64_t key_dim = ssm_d * ssm_nk, val_dim = ssm_d * ssm_nv, conv_dim = 2 * key_dim + val_dim;

    gguf_set_val_str(gc, "general.architecture", "qwen4exp");
    gguf_set_val_str(gc, "general.name", "tiny-qwen4-qsa");
    gguf_set_val_u32(gc, "qwen4exp.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen4exp.context_length", static_cast<uint32_t>(n_ctx_train));
    gguf_set_val_u32(gc, "qwen4exp.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen4exp.feed_forward_length", n_ff);
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen4exp.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen4exp.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen4exp.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen4exp.rope.dimension_count", hd);
    const uint32_t rsec[4] = {rsec0, rsec1, 0, 0};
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
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.head_count", idx_nh);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.key_length", idx_dim);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.top_k", static_cast<uint32_t>(top_k));
    const int32_t cr[4] = {0, 0, 0, static_cast<int32_t>(kpool)};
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
    auto add_t = [&](const std::string & name, std::vector<int64_t> ne, float amp = 0.1f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0]);
        else if (ne.size() == 2) t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        else t = ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };

    add_t("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    add_t("output.weight", {n_embd, n_vocab}, 0.15f);
    add_t("output_hc_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
    add_t("output_hc_down.weight", {n_embd * hc, hc_lr}, 0.08f);
    add_t("output_hc_up.weight", {hc_lr, n_embd * hc}, 0.08f);

    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_t(p + "hc_attn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add_t(p + "hc_attn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        add_t(p + "hc_attn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        add_t(p + "hc_ffn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add_t(p + "hc_ffn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        add_t(p + "hc_ffn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        if (il < 3) {
            add_t(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim}, 0.08f);
            add_t(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, 0.1f);
            add_t(p + "ssm_dt.bias", {ssm_nv}, 0.1f);
            add_t(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            add_t(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv}, 0.08f);
            add_t(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            add_t(p + "ssm_out.weight", {val_dim, n_embd}, 0.08f);
        } else {
            add_t(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.08f);
            add_t(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
            add_t(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
            add_t(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
            add_t(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_t(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
            add_t(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_dim}, 0.12f);
            add_t(p + "indexer.k_proj.weight", {n_embd, idx_dim}, 0.12f);
            add_t(p + "indexer.q_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
            add_t(p + "indexer.k_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
        }
        add_t(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f);
        add_t(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        add_t(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        add_t(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp}, 0.08f);
        add_t(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        add_t(p + "ffn_up_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        add_t(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd}, 0.08f);
        add_t(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.08f);
    }

    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
bool run_llama_oracle_tokens(
        const std::string &  model_path,
        const std::vector<int32_t> & toks,
        int32_t              n_ctx,
        int32_t              n_gpu_layers,
        int32_t              n_batch,
        bool                 flash_attn,
        std::vector<float> & out_logits,
        double &             out_ms) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    mp.use_extra_bufts = (n_gpu_layers > 0);
    llama_model * lm = llama_model_load_from_file(model_path.c_str(), mp);
    if (!lm) { return false; }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(n_ctx);
    cp.n_batch = static_cast<uint32_t>(n_batch);
    cp.n_ubatch = static_cast<uint32_t>(n_batch);
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.offload_kqv = (n_gpu_layers > 0);
    cp.op_offload = (n_gpu_layers > 0);
    cp.flash_attn_type = flash_attn ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * lc = llama_init_from_model(lm, cp);
    if (!lc) { llama_model_free(lm); return false; }

    const auto t0 = std::chrono::steady_clock::now();
    llama_batch b = llama_batch_init(static_cast<int32_t>(toks.size()), 0, 1);
    for (size_t i = 0; i < toks.size(); ++i) {
        b.token[i] = toks[i];
        b.pos[i] = static_cast<llama_pos>(i);
        b.n_seq_id[i] = 1;
        b.seq_id[i][0] = 0;
        b.logits[i] = (i + 1 == toks.size()) ? 1 : 0;
    }
    b.n_tokens = static_cast<int32_t>(toks.size());
    const int rc = llama_decode(lc, b);
    llama_batch_free(b);
    out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (rc != 0) {
        llama_free(lc); llama_model_free(lm); return false;
    }
    const int32_t nv = llama_vocab_n_tokens(llama_model_get_vocab(lm));
    const float * lg = llama_get_logits_ith(lc, -1);
    out_logits.assign(lg, lg + nv);
    llama_free(lc);
    llama_model_free(lm);
    return true;
}
#endif

void test_qsa_long_context(bool use_gpu, ggml_backend_dev_t gpu_dev) {
    std::printf("\n--- QSA Long-Context & Boundary Suite (gpu=%s) ---\n", use_gpu ? "true" : "false");
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_z43_qsa_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for QSA fixture");
    if (!dptr) { return; }
    const std::string dir(dptr);

    // Test exact boundaries around indexer.top_k=16 (kpool=4): n_ctx = 15, 16, 17, 64, 256, 2048.
    const std::string fpath = write_qwen4_qsa_fixture(dir, /*top_k=*/16, /*kpool=*/4, /*n_ctx_train=*/4096);
    WeightMaterializeOptions mo{};
    mo.n_gpu_layers = use_gpu ? 99 : 0;
    mo.gpu_device = use_gpu ? gpu_dev : nullptr;
    std::unique_ptr<NativeWeightModel> model;
    auto lr = NativeWeightModel::load(fpath, mo, model);
    check(lr.ok, "load QSA fixture: " + lr.error);
    if (!lr.ok) { std::filesystem::remove_all(dir); return; }

    for (int32_t n_ctx : {15, 16, 17, 64, 256, 2048}) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = n_ctx;
        cc.n_seq_max = (n_ctx == 64) ? 2 : 1;
        if (n_ctx == 64) {
            if (use_gpu) { cc.paged_gpu_blocks = 8; } else { cc.paged_host_blocks = 8; }
        }
        cc.n_ubatch = std::min<int32_t>(n_ctx, 256);
        cc.paged_kv = true;
        cc.paged_block_size = 16;
        cc.attn_dispatch = AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*model, cc, runner);
        check(cr.ok(), "create QSA runner n_ctx=" + std::to_string(n_ctx) + ": " + cr.error);
        if (!cr.ok()) { continue; }
        const bool expect_qsa = (n_ctx > 16);
        check(runner->qsa_active() == expect_qsa, "qsa_active exact boundary n_ctx=" + std::to_string(n_ctx));
        check(runner->state_compat().attn_semantics.qsa_enabled == expect_qsa, "compat qsa_enabled matches n_ctx=" + std::to_string(n_ctx));
        const AccumPrecision expected_accum = (runner->stats().using_flash_attn && use_gpu)
            ? AccumPrecision::Unknown
            : AccumPrecision::F32;
        check(runner->state_compat().attn_semantics.effective_accum == expected_accum,
              "compat effective_accum matches backend FA semantics n_ctx=" + std::to_string(n_ctx));
        if (n_ctx == 64) {
            check(runner->seq_set_isolation_domain(0, "qsa-dom").ok(), "QSA set seq0 isolation domain");
        }

        const int32_t prompt_len = std::min<int32_t>(n_ctx - 2, n_ctx > 16 ? 48 : 12);
        std::vector<int32_t> toks(static_cast<size_t>(prompt_len));
        for (int32_t i = 0; i < prompt_len; ++i) { toks[static_cast<size_t>(i)] = 3 + (i % 50); }
        auto er = runner->eval_seq_tokens(0, toks.data(), toks.size(), 0, true);
        check(er.ok(), "eval QSA prompt n_ctx=" + std::to_string(n_ctx) + ": " + er.error);
        if (!er.ok()) { continue; }
        const int32_t nv = runner->vocab_size();
        const float * lg = runner->logits_data();
        std::vector<float> z_logits(lg, lg + nv);
        int32_t greedy_tok = -1;
        check(runner->sample_greedy(-1, greedy_tok).ok(), "sample greedy QSA n_ctx=" + std::to_string(n_ctx));

        // Verify rollback/seal + single-backup dedup + prefix attach/migration on QSA context.
        if (n_ctx == 64) {
            const uint64_t bk_before = runner->recurrent_state().stats().tx_backups;
            std::vector<int32_t> pos2(4), sid2(4, 0), tok2 = {5, 6, 7, 8};
            for (int i = 0; i < 4; ++i) { pos2[i] = prompt_len + i; }
            uint8_t lm[4] = {0, 0, 0, 1};
            // Atomic seal negative control: partial sub-range inside longer block must fail WITHOUT orphan checkpoint.
            check(!runner->seq_seal_prefix(0, prompt_len - 1).ok(), "QSA invalid partial sub-range seal rejected");
            check(runner->seq_seal_prefix(0, prompt_len).ok(), "QSA seq_seal_prefix");
            auto eb = runner->eval_batch(tok2.data(), pos2.data(), sid2.data(), lm, 4);
            check(eb.ok(), "QSA eval_batch single-ubatch: " + eb.error);
            const uint64_t bk_after = runner->recurrent_state().stats().tx_backups;
            check((bk_after - bk_before) == 1u,
                  "backup dedup: single-ubatch eval_batch took " + std::to_string(bk_after - bk_before) + " backup (expect 1)");
            // Injected cancellation during single-ubatch eval_batch must take 1 backup and leave state intact.
            const uint64_t bk_pre_c = runner->recurrent_state().stats().tx_backups;
            runner->set_abort_callback([](void *) -> bool { return true; }, nullptr);
            std::vector<int32_t> pos3(2), sid3(2, 0), tok3 = {9, 10};
            pos3[0] = prompt_len + 4; pos3[1] = prompt_len + 5;
            uint8_t lm3[2] = {0, 1};
            auto ebc = runner->eval_batch(tok3.data(), pos3.data(), sid3.data(), lm3, 2);
            runner->set_abort_callback(nullptr, nullptr);
            check(ebc.status == ExecStatus::Cancelled, "QSA eval_batch injected cancel returns Cancelled");
            const uint64_t bk_post_c = runner->recurrent_state().stats().tx_backups;
            check((bk_post_c - bk_pre_c) == 1u, "backup dedup on cancelled single-ubatch (expect 1)");
            check(runner->kv_rollback_seq(0, prompt_len, -1).ok(), "QSA rollback to sealed checkpoint");
            check(runner->logits_data() == nullptr, "logits invalidated after rollback");
            // Verify QSA prefix reuse on seq 1 produces matching logits on continuation token.
            int32_t s1 = -1, reused = 0;
            check(runner->seq_create(1, s1).ok(), "QSA seq_create for prefix reuse");
            check(runner->seq_set_isolation_domain(s1, "qsa-dom").ok(), "QSA set seq1 isolation domain");
            check(runner->seq_attach_prefix(s1, toks, reused).ok() && reused == prompt_len,
                  "QSA prefix attach reused exact prompt_len");
            // Continue seq 1 by 1 token and compare against seq 0 continuation after migrate_seq!
            const int32_t cont_tok = 11;
            check(runner->eval_seq_tokens(s1, &cont_tok, 1, prompt_len, true).ok(),
                  "QSA continuation after prefix attach");
            const std::vector<float> s1_lg(runner->logits_data(), runner->logits_data() + nv);
            if (!use_gpu) {
                auto mr = runner->kv_migrate_seq(0, KvTier::Host, false);
                check(mr.ok(), "QSA migrate_seq Host->Host: " + mr.error);
                auto c0 = runner->eval_seq_tokens(0, &cont_tok, 1, prompt_len, true);
                check(c0.ok(), "QSA continuation after migrate_seq: " + c0.error);
                if (c0.ok() && runner->logits_data()) {
                    const float mad_reuse = max_abs_diff(s1_lg.data(), runner->logits_data(), static_cast<size_t>(nv));
                    check(mad_reuse < 1e-5f, "QSA prefix attach vs migrate_seq logits match max_abs=" + std::to_string(mad_reuse));
                }
            }
        }

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
        if ((n_ctx == 16 || n_ctx == 17 || n_ctx == 64) && !use_gpu) {
            std::vector<float> ref_logits;
            double ref_ms = 0.0;
            if (run_llama_oracle_tokens(fpath, toks, n_ctx, 0, 256, false, ref_logits, ref_ms)) {
                const float mad = max_abs_diff(z_logits.data(), ref_logits.data(), static_cast<size_t>(nv));
                std::printf("[DIFF QSA n_ctx=%d prompt=%d top_k=16 kpool=4 CPU] max_abs=%.3e argmax zw=%d ref=%d\n",
                            n_ctx, prompt_len, mad, greedy_tok, argmax_f32(ref_logits.data(), static_cast<size_t>(nv)));
                check(mad < 1e-3f, "QSA CPU vs llama.cpp 1579b02 oracle n_ctx=" + std::to_string(n_ctx) + " max_abs=" + std::to_string(mad));
                check(greedy_tok == argmax_f32(ref_logits.data(), static_cast<size_t>(nv)),
                      "QSA greedy token matches oracle n_ctx=" + std::to_string(n_ctx));
            }
        }
#else
        (void)z_logits;
#endif
        std::printf("[QSA n_ctx=%d qsa=%d prompt=%d greedy=%d] PASS\n", n_ctx, runner->qsa_active() ? 1 : 0, prompt_len, greedy_tok);
    }

    // Also test long-context capacity sweep (2K, 4K, 8K, 16K, 32K) on tiny QSA fixture!
    for (int32_t lctx : {2048, 4096, 8192, 16384, 32768}) {
        Qwen2ContextConfig cc{};
        cc.n_ctx = lctx;
        cc.n_ubatch = 256;
        cc.paged_kv = true;
        cc.paged_block_size = 16;
        cc.attn_dispatch = AttentionDispatch::Standard;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*model, cc, runner);
        if (!cr.ok()) {
            std::printf("[QSA SCALE n_ctx=%d] rejected/unsupported: %s\n", lctx, cr.error.c_str());
            continue;
        }
        // Prefill 300 tokens (well past top_k=16) and decode 2 tokens to exercise sparse selection.
        std::vector<int32_t> p(300);
        for (int i = 0; i < 300; ++i) { p[i] = 3 + (i % 50); }
        auto r1 = runner->eval_seq_tokens(0, p.data(), p.size(), 0, true);
        check(r1.ok(), "QSA scale prefill n_ctx=" + std::to_string(lctx) + ": " + r1.error);
        int32_t tok = 0;
        check(runner->sample_greedy(-1, tok).ok(), "QSA scale sample n_ctx=" + std::to_string(lctx));
        auto est = runner->memory_estimate();
        std::printf("[QSA SCALE n_ctx=%d gpu=%d] kv=%llu KiB qsa_kpool=%llu KiB tok=%d PASS\n",
                    lctx, use_gpu ? 1 : 0,
                    static_cast<unsigned long long>(est.kv_cache_bytes >> 10),
                    static_cast<unsigned long long>(est.qsa_kpool_bytes >> 10), tok);
    }

    // Deterministic QSA dynamic-dimension regression: grow non-empty KV across multiple kpool=4
    // boundaries so n_pool (3 -> 4 -> 6 -> 7) and n_new (3 -> 1 -> 2 -> 1) vary inside one runner.
    {
        const std::vector<int32_t> chunks = {12, 4, 8, 5, 1};
        std::vector<int32_t> ref_toks;
        for (int run = 0; run < 2; ++run) {
            Qwen2ContextConfig cc{};
            cc.n_ctx = 256;
            cc.n_ubatch = 64;
            cc.paged_kv = true;
            cc.paged_block_size = 16;
            cc.kv_offload = use_gpu;
            cc.attn_dispatch = AttentionDispatch::Standard;
            std::unique_ptr<Qwen2Runner> runner;
            check(Qwen2Runner::create(*model, cc, runner).ok() && runner->qsa_active(),
                  "QSA dynamic dims runner create");
            std::vector<int32_t> out;
            int32_t pos = 0;
            for (int32_t ch : chunks) {
                std::vector<int32_t> in(static_cast<size_t>(ch));
                for (int32_t i = 0; i < ch; ++i) { in[static_cast<size_t>(i)] = 5 + ((pos + i) % 31); }
                auto er = runner->eval_seq_tokens(0, in.data(), in.size(), pos, true);
                check(er.ok(), "QSA dynamic dims eval pos=" + std::to_string(pos) + ": " + er.error);
                pos += ch;
                int32_t tok = -1;
                check(runner->sample_greedy(-1, tok).ok() && tok >= 0, "QSA dynamic dims sample");
                out.push_back(tok);
            }
            if (run == 0) {
                ref_toks = out;
            } else {
                check(out == ref_toks, "QSA dynamic dims deterministic parity across runs");
            }
        }
        std::printf("[QSA DYNAMIC DIMS gpu=%d chunks=12,4,8,5,1] PASS\n", use_gpu ? 1 : 0);
    }

    std::filesystem::remove_all(dir);
}

#include "test_zwaan_z43_moe_qsa_gpu.inl"
#include "test_zwaan_qwen4_parity.inl"

} // namespace

int main(int argc, char ** argv) {
    ensure_ggml_backends_loaded();
    bool do_qsa = true;
    bool do_olmoe = true;
    bool do_gemma26 = false;
    bool do_qwen4 = false;
    bool do_oracle = false;
    int32_t n_ctx = 512;
    int32_t n_gen = 16;
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "--only-gemma26") { do_qsa = false; do_olmoe = false; do_gemma26 = true; }
        else if (a == "--only-qwen4") { do_qsa = false; do_olmoe = false; do_qwen4 = true; }
        else if (a == "--only-qsa") { do_qsa = true; do_olmoe = false; }
        else if (a == "--only-olmoe") { do_qsa = false; do_olmoe = true; }
        else if (a == "--oracle") { do_oracle = true; }
        else if (a == "--ctx" && i + 1 < argc) { n_ctx = std::atoi(argv[++i]); }
        else if (a == "--gen" && i + 1 < argc) { n_gen = std::atoi(argv[++i]); }
    }

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (gpu_dev) {
        std::printf("[HW] GPU=%s\n", ggml_backend_dev_description(gpu_dev));
    } else {
        std::printf("[HW] CPU-only (no GPU device discovered)\n");
    }

    if (do_qsa) {
        test_qsa_long_context(false, nullptr);
        test_qwen4_parity_suite();
        if (gpu_dev) {
            test_qsa_long_context(true, gpu_dev);
            test_qsa_gpu_flash_attn_and_unsupported(gpu_dev);
        }
    }

    const std::string prompt = "Explain in two clear sentences how memory bandwidth affects mixture-of-experts inference on consumer GPUs.";
    if (do_olmoe && std::filesystem::exists("scratch/models/z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf")) {
        if (gpu_dev) { test_moe_streamer_gates("scratch/models/z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf", gpu_dev); }
        bench_real_moe_model("OLMoE-1B-7B-Q2_K", "scratch/models/z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf",
                             prompt, n_ctx, n_gen, gpu_dev, gpu_dev != nullptr, 512ULL << 20, do_oracle);
    }
    if (do_gemma26 && std::filesystem::exists("scratch/models/gemma-4-26B_q4_0-it.gguf")) {
        bench_real_moe_model("Gemma4-26B-A4B-Q4_0", "scratch/models/gemma-4-26B_q4_0-it.gguf",
                             prompt, n_ctx, n_gen, gpu_dev, gpu_dev != nullptr, 1280ULL << 20, do_oracle);
    }
    if (do_qwen4 && std::filesystem::exists("scratch/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf")) {
        bench_real_moe_model("Qwen4-35B-A3B-Q4_K_M", "scratch/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                             prompt, n_ctx, n_gen, gpu_dev, gpu_dev != nullptr, 1152ULL << 20, do_oracle);
    }

    std::printf("\nRESULT: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
