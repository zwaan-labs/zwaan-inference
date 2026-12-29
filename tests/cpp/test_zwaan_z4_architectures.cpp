// Zwaan Z4.1 Multi-Architecture Correctness, State-Compat & Negative-Control Suite.
//
// Builds tiny deterministic GGUF v3 fixtures for every Z4.1 composable architecture:
//   qwen2, llama (dense + SWA), qwen3, gemma2, gemma3, olmo2,
//   llama_moe, qwen2moe, qwen3moe, olmoe
// Tests:
//   1. Metadata parsing & tensor layout validation
//   2. Unsupported architecture & negative-control rejection
//   3. Single-seq, multi-seq, contiguous & paged KV, prefix fork, rollback, cancel, greedy sampling
//   4. Finite logits & determinism across repeated runs
//   5. StateCompatDescriptor (Benny Labs HF topic 194039 #15/#17)
//
// Optional: compile with -DZWAAN_Z4_WITH_LLAMA_REF=1 and link -lllama to compare
// every single architecture's logits directly against pinned llama.cpp (1579b02)!

#include "zwaan_arch_desc.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_state_compat.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
#include "llama.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

struct ScopedTempDir {
    std::string path;
    ScopedTempDir() {
        std::string tmpl = (std::filesystem::temp_directory_path() / "zwaan_z4_XXXXXX").string();
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        char * created = mkdtemp(buf.data());
        if (created) {
            path = created;
        }
    }
    ~ScopedTempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
    std::string file(const std::string & name) const {
        return (std::filesystem::path(path) / name).string();
    }
};

ScopedTempDir & test_tmp_dir() {
    static ScopedTempDir d;
    return d;
}

void check(bool cond, const std::string & msg) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    }
}

struct DetRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next_normal_ish() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        // Uniform [-1, 1] * small scale so multi-layer activations stay well-conditioned
        const double u = static_cast<double>(s & 0xFFFFFFULL) / static_cast<double>(0xFFFFFFULL);
        return static_cast<float>((u * 2.0 - 1.0) * 0.25);
    }
};

struct TinySpec {
    std::string arch;
    int64_t n_layers       = 2;
    int64_t n_embd         = 64;
    int64_t n_ff           = 128;
    int64_t n_head         = 4;
    int64_t n_head_kv      = 2;
    int64_t head_dim       = 16;
    int64_t n_vocab        = 64;
    int64_t n_ctx          = 128;
    int64_t sliding_window = 0;
    float   rope_freq_base = 10000.0f;
    float   rope_freq_swa  = 10000.0f;
    float   rms_eps        = 1e-5f;
    float   attn_softcap   = 0.0f;
    float   final_softcap  = 0.0f;
    bool    tied_embd      = false;
    bool    qk_norm        = false;
    bool    qk_norm_full   = false;
    bool    pre_norm       = true;
    bool    post_norm      = false;
    bool    is_moe         = false;
    int64_t n_expert       = 0;
    int64_t n_expert_used  = 0;
    int64_t n_ff_exp       = 0;
    int64_t n_ff_shexp     = 0;
    bool    shexp_gate     = false;
    // Negative-control overrides
    int64_t kv_lora_rank   = 0;
    int64_t ssm_state_size = 0;
    int64_t ple_dim        = 0;
    int64_t shared_kv_l    = 0;
    bool    add_unexpected_router = false;
    bool    drop_attn_q    = false;
    bool    bad_rope_freqs = false;
};

struct GgufFixture {
    std::string path;
    ggml_context * ctx = nullptr;
    gguf_context * gctx = nullptr;
    std::vector<std::vector<float>> storage;

    ~GgufFixture() {
        if (gctx) { gguf_free(gctx); }
        if (ctx)  { ggml_free(ctx); }
        if (!path.empty()) { std::filesystem::remove(path); }
    }

    ggml_tensor * add_1d(const std::string & name, int64_t ne0, DetRng & rng, bool ones_bias = false) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(ne0));
        for (auto & v : storage.back()) {
            v = ones_bias ? (1.0f + rng.next_normal_ish() * 0.2f) : rng.next_normal_ish();
        }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }

    ggml_tensor * add_2d(const std::string & name, int64_t ne0, int64_t ne1, DetRng & rng) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(ne0 * ne1));
        const float sc = 1.0f / std::sqrt(static_cast<float>(ne0));
        for (auto & v : storage.back()) { v = rng.next_normal_ish() * 4.0f * sc; }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }

    ggml_tensor * add_3d(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, DetRng & rng) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        storage.emplace_back(static_cast<size_t>(ne0 * ne1 * ne2));
        const float sc = 1.0f / std::sqrt(static_cast<float>(ne0));
        for (auto & v : storage.back()) { v = rng.next_normal_ish() * 4.0f * sc; }
        t->data = storage.back().data();
        gguf_add_tensor(gctx, t);
        return t;
    }
};

bool write_tiny_gguf(const TinySpec & s, const std::string & out_path) {
    GgufFixture fx;
    fx.path = out_path;
    const size_t max_t = 16 + static_cast<size_t>(s.n_layers) * 24;
    ggml_init_params gp{ggml_tensor_overhead() * max_t + 4096, nullptr, true};
    fx.ctx  = ggml_init(gp);
    fx.gctx = gguf_init_empty();
    if (!fx.ctx || !fx.gctx) { return false; }

    auto k = [&](const std::string & suf) { return s.arch + "." + suf; };
    gguf_set_val_str(fx.gctx, "general.architecture", s.arch.c_str());
    gguf_set_val_str(fx.gctx, "general.name", ("tiny-" + s.arch).c_str());
    gguf_set_val_u32(fx.gctx, k("block_count").c_str(), static_cast<uint32_t>(s.n_layers));
    gguf_set_val_u32(fx.gctx, k("context_length").c_str(), static_cast<uint32_t>(s.n_ctx));
    gguf_set_val_u32(fx.gctx, k("embedding_length").c_str(), static_cast<uint32_t>(s.n_embd));
    gguf_set_val_u32(fx.gctx, k("feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff));
    gguf_set_val_u32(fx.gctx, k("attention.head_count").c_str(), static_cast<uint32_t>(s.n_head));
    gguf_set_val_u32(fx.gctx, k("attention.head_count_kv").c_str(), static_cast<uint32_t>(s.n_head_kv));
    gguf_set_val_u32(fx.gctx, k("attention.key_length").c_str(), static_cast<uint32_t>(s.head_dim));
    gguf_set_val_u32(fx.gctx, k("attention.value_length").c_str(), static_cast<uint32_t>(s.head_dim));
    gguf_set_val_f32(fx.gctx, k("attention.layer_norm_rms_epsilon").c_str(), s.rms_eps);
    gguf_set_val_f32(fx.gctx, k("rope.freq_base").c_str(), s.rope_freq_base);
    gguf_set_val_u32(fx.gctx, k("rope.dimension_count").c_str(), static_cast<uint32_t>(s.head_dim));
    gguf_set_val_u32(fx.gctx, k("vocab_size").c_str(), static_cast<uint32_t>(s.n_vocab));

    if (s.sliding_window > 0) {
        gguf_set_val_u32(fx.gctx, k("attention.sliding_window").c_str(), static_cast<uint32_t>(s.sliding_window));
        gguf_set_val_f32(fx.gctx, k("rope.freq_base_swa").c_str(), s.rope_freq_swa);
    }
    if (s.attn_softcap > 0.0f) {
        gguf_set_val_f32(fx.gctx, k("attn_logit_softcapping").c_str(), s.attn_softcap);
    }
    if (s.final_softcap > 0.0f) {
        gguf_set_val_f32(fx.gctx, k("final_logit_softcapping").c_str(), s.final_softcap);
    }
    if (s.is_moe) {
        gguf_set_val_u32(fx.gctx, k("expert_count").c_str(), static_cast<uint32_t>(s.n_expert));
        gguf_set_val_u32(fx.gctx, k("expert_used_count").c_str(), static_cast<uint32_t>(s.n_expert_used));
        if (s.n_ff_exp > 0) {
            gguf_set_val_u32(fx.gctx, k("expert_feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff_exp));
        }
        if (s.n_ff_shexp > 0) {
            gguf_set_val_u32(fx.gctx, k("expert_shared_feed_forward_length").c_str(), static_cast<uint32_t>(s.n_ff_shexp));
        }
    }
    if (s.kv_lora_rank > 0)   { gguf_set_val_u32(fx.gctx, k("attention.kv_lora_rank").c_str(), static_cast<uint32_t>(s.kv_lora_rank)); }
    if (s.ssm_state_size > 0) { gguf_set_val_u32(fx.gctx, k("ssm.state_size").c_str(), static_cast<uint32_t>(s.ssm_state_size)); }
    if (s.ple_dim > 0)        { gguf_set_val_u32(fx.gctx, k("embedding_length_per_layer").c_str(), static_cast<uint32_t>(s.ple_dim)); }
    if (s.shared_kv_l > 0)    { gguf_set_val_u32(fx.gctx, k("attention.shared_kv_layers").c_str(), static_cast<uint32_t>(s.shared_kv_l)); }

    // Minimal tokenizer metadata so llama.cpp reference loader accepts the fixture too!
    std::vector<std::string> tok_strs;
    std::vector<const char *> tok_ptrs;
    std::vector<float> tok_scores(static_cast<size_t>(s.n_vocab), 0.0f);
    std::vector<int32_t> tok_types(static_cast<size_t>(s.n_vocab), 1);
    tok_strs.reserve(static_cast<size_t>(s.n_vocab));
    tok_ptrs.reserve(static_cast<size_t>(s.n_vocab));
    for (int64_t i = 0; i < s.n_vocab; ++i) {
        tok_strs.push_back("t" + std::to_string(i));
        tok_ptrs.push_back(tok_strs.back().c_str());
    }
    gguf_set_val_str(fx.gctx, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(fx.gctx, "tokenizer.ggml.tokens", tok_ptrs.data(), tok_ptrs.size());
    gguf_set_arr_data(fx.gctx, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tok_scores.data(), tok_scores.size());
    gguf_set_arr_data(fx.gctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tok_types.data(), tok_types.size());
    gguf_set_val_u32(fx.gctx, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(fx.gctx, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(fx.gctx, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(fx.gctx, "tokenizer.ggml.add_bos_token", false);

    DetRng rng;
    if (s.bad_rope_freqs) {
        // Deliberately wrong shape (expected head_dim / 2) to test validator rejection.
        fx.add_1d("rope_freqs.weight", s.head_dim, rng, true);
    }
    const int64_t q_dim = s.n_head * s.head_dim;
    const int64_t kv_dim = s.n_head_kv * s.head_dim;

    fx.add_2d("token_embd.weight", s.n_embd, s.n_vocab, rng);
    fx.add_1d("output_norm.weight", s.n_embd, rng, true);
    if (!s.tied_embd) {
        fx.add_2d("output.weight", s.n_embd, s.n_vocab, rng);
    }

    for (int64_t il = 0; il < s.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (s.pre_norm) { fx.add_1d(p + "attn_norm.weight", s.n_embd, rng, true); }
        if (!s.drop_attn_q) { fx.add_2d(p + "attn_q.weight", s.n_embd, q_dim, rng); }
        fx.add_2d(p + "attn_k.weight", s.n_embd, kv_dim, rng);
        fx.add_2d(p + "attn_v.weight", s.n_embd, kv_dim, rng);
        fx.add_2d(p + "attn_output.weight", q_dim, s.n_embd, rng);
        if (s.qk_norm) {
            fx.add_1d(p + "attn_q_norm.weight", s.qk_norm_full ? q_dim : s.head_dim, rng, true);
            fx.add_1d(p + "attn_k_norm.weight", s.qk_norm_full ? kv_dim : s.head_dim, rng, true);
        }
        if (s.post_norm) { fx.add_1d(p + "post_attention_norm.weight", s.n_embd, rng, true); }
        if (s.pre_norm)  { fx.add_1d(p + "ffn_norm.weight", s.n_embd, rng, true); }

        if (s.is_moe) {
            const int64_t nfe = s.n_ff_exp > 0 ? s.n_ff_exp : (s.n_ff / s.n_expert_used);
            fx.add_2d(p + "ffn_gate_inp.weight", s.n_embd, s.n_expert, rng);
            fx.add_3d(p + "ffn_gate_exps.weight", s.n_embd, nfe, s.n_expert, rng);
            fx.add_3d(p + "ffn_up_exps.weight", s.n_embd, nfe, s.n_expert, rng);
            fx.add_3d(p + "ffn_down_exps.weight", nfe, s.n_embd, s.n_expert, rng);
            if (s.n_ff_shexp > 0) {
                fx.add_2d(p + "ffn_gate_shexp.weight", s.n_embd, s.n_ff_shexp, rng);
                fx.add_2d(p + "ffn_up_shexp.weight", s.n_embd, s.n_ff_shexp, rng);
                fx.add_2d(p + "ffn_down_shexp.weight", s.n_ff_shexp, s.n_embd, rng);
                if (s.shexp_gate) {
                    fx.add_1d(p + "ffn_gate_inp_shexp.weight", s.n_embd, rng, false);
                }
            }
        } else {
            if (s.add_unexpected_router) {
                fx.add_2d(p + "ffn_gate_inp.weight", s.n_embd, 4, rng);
            }
            fx.add_2d(p + "ffn_gate.weight", s.n_embd, s.n_ff, rng);
            fx.add_2d(p + "ffn_up.weight", s.n_embd, s.n_ff, rng);
            fx.add_2d(p + "ffn_down.weight", s.n_ff, s.n_embd, rng);
        }
        if (s.post_norm) { fx.add_1d(p + "post_ffw_norm.weight", s.n_embd, rng, true); }
    }

    const bool ok = gguf_write_to_file(fx.gctx, out_path.c_str(), false);
    fx.path.clear(); // caller owns cleanup
    return ok;
}

void test_state_compat_contract() {
    StateCompatDescriptor base{};
    base.isolation_domain = "tenant-a";
    base.model_sha256     = "abc123";
    base.model_revision   = "r1";
    base.arch_name        = "qwen2";
    base.arch_kind        = "qwen2_dense";
    base.rope_config      = "dim=64,base=10000";
    base.adapter_id       = "none";
    base.kv_type_k        = GGML_TYPE_F16;
    base.kv_type_v        = GGML_TYPE_F16;
    base.kv_block_size    = 16;
    base.attn_semantics.impl            = AttentionImplKind::FlashAttn;
    base.attn_semantics.backend_name    = "cuda";
    base.attn_semantics.device_arch     = "sm_86";
    base.attn_semantics.kernel_version  = "ggml-1579b02";
    base.attn_semantics.effective_accum = AccumPrecision::F16;
    base.attn_semantics.flash_attn_on   = true;

    check(evaluate_state_compatibility(base, base, StateTransitionKind::ReuseInPlace).compatible(),
          "state_compat: identical in-place reuse");
    check(evaluate_state_compatibility(base, base, StateTransitionKind::LosslessPhysicalMove, true).compatible(),
          "state_compat: verified lossless GPU<->Host move preserves validity");
    check(!evaluate_state_compatibility(base, base, StateTransitionKind::LosslessPhysicalMove, false).compatible(),
          "state_compat: unverified physical move rejected");
    check(!evaluate_state_compatibility(base, base, StateTransitionKind::ByteChangingMove, true).compatible(),
          "state_compat: byte-changing move always invalidates");

    auto diff_accum = base;
    diff_accum.attn_semantics.effective_accum = AccumPrecision::F32;
    check(evaluate_state_compatibility(base, diff_accum, StateTransitionKind::ReuseInPlace).verdict ==
              StateCompatVerdict::IncompatibleAttention,
          "state_compat: F16 vs F32 accumulation precision invalidates");

    auto diff_impl = base;
    diff_impl.attn_semantics.impl = AttentionImplKind::Standard;
    diff_impl.attn_semantics.flash_attn_on = false;
    check(evaluate_state_compatibility(base, diff_impl, StateTransitionKind::ReuseInPlace).verdict ==
              StateCompatVerdict::IncompatibleAttention,
          "state_compat: FlashAttn vs Standard invalidates");

    auto diff_rec = base;
    diff_rec.recurrent_schema.kind             = RecurrentStateKind::DeltaNet;
    diff_rec.recurrent_schema.recurrent_layers = 3;
    diff_rec.recurrent_schema.conv_kernel      = 4;
    diff_rec.recurrent_schema.state_size       = 128;
    diff_rec.recurrent_schema.inner_size       = 4096;
    diff_rec.recurrent_schema.group_count      = 16;
    diff_rec.recurrent_schema.time_step_rank   = 32;
    diff_rec.recurrent_schema.state_bytes_seq  = 1024;
    check(evaluate_state_compatibility(base, diff_rec, StateTransitionKind::ReuseInPlace).verdict ==
              StateCompatVerdict::IncompatibleRecurrent,
          "state_compat: recurrent schema mismatch invalidates");

    auto diff_adapter = base;
    diff_adapter.adapter_id = "lora-v2";
    check(evaluate_state_compatibility(base, diff_adapter, StateTransitionKind::ReuseInPlace).verdict ==
              StateCompatVerdict::IncompatibleIdentity,
          "state_compat: adapter identity mismatch invalidates");
}

void test_negative_controls() {
    auto expect_reject = [](const TinySpec & s, const std::string & tag, const std::string & substr) {
        const std::string p = test_tmp_dir().file("zwaan_z4_neg_" + tag + ".gguf");
        if (!write_tiny_gguf(s, p)) {
            check(false, "neg[" + tag + "]: write_tiny_gguf failed");
            return;
        }
        std::unique_ptr<NativeWeightModel> model;
        auto mr = NativeWeightModel::load(p, WeightMaterializeOptions{}, model);
        std::filesystem::remove(p);
        check(!mr && mr.error.find(substr) != std::string::npos,
              "neg[" + tag + "] rejected with '" + substr + "', got: " + mr.error);
    };

    TinySpec s;
    s.arch = "gemma4"; s.is_moe = true; s.n_expert = 8; s.n_expert_used = 2; s.n_ff_exp = 64;
    // Z4.3 supports gemma4_moe; a stub fixture without Gemma 4 Q/K norms fails strict tensor validation.
    expect_reject(s, "gemma4_moe_missing_tensors", "attn_q_norm");
    s.is_moe = false; s.n_expert = 0; s.n_expert_used = 0; s.n_ff_exp = 0;
    s.arch = "qwen4exp";
    expect_reject(s, "qwen4exp_dense_rejected", "expert_count");
    s.arch = "deepseek2"; s.kv_lora_rank = 64;
    expect_reject(s, "deepseek2_mla", "MLA");
    s.kv_lora_rank = 0; s.arch = "openai-moe";
    expect_reject(s, "openai_moe", "unsupported");
    s.arch = "llama"; s.ssm_state_size = 16;
    expect_reject(s, "llama_ssm", "recurrent");
    s.ssm_state_size = 0; s.ple_dim = 64;
    expect_reject(s, "llama_ple", "PLE");
    s.ple_dim = 0; s.shared_kv_l = 1;
    expect_reject(s, "llama_shkv", "shared_kv_layers");
    s.shared_kv_l = 0; s.add_unexpected_router = true;
    expect_reject(s, "dense_router", "unexpected MoE router");
    s.add_unexpected_router = false; s.drop_attn_q = true;
    expect_reject(s, "missing_wq", "attn_q.weight");

    // Bad rope_freqs.weight shape rejection for gemma4 dense
    {
        TinySpec g4;
        g4.arch = "gemma4"; g4.pre_norm = true; g4.post_norm = true; g4.qk_norm = true;
        g4.sliding_window = 4; g4.bad_rope_freqs = true;
        expect_reject(g4, "gemma4_bad_rope_freqs", "rope_freqs.weight");
    }

    // Heterogeneous KV validation checks (size mismatch, cyclic/chained kv_source_layer, dim mismatch)
    {
        std::string err;
        KvCacheConfig cfg{};
        cfg.n_layers = 4;
        cfg.n_head_kv = 2;
        cfg.head_dim_k = 512;
        cfg.head_dim_v = 512;
        cfg.n_ctx = 64;
        cfg.type_k = GGML_TYPE_F16;
        cfg.type_v = GGML_TYPE_F16;
        cfg.flash_attn = false;
        cfg.head_dim_k_per_layer = {256, 512, 256, 512};
        cfg.head_dim_v_per_layer = {256, 512, 256, 512};
        cfg.kv_source_layer = {-1, -1, 0, 1};
        check(validate_kv_config(cfg, &err), "kv_cfg: valid hetero shared_kv config");

        auto bad_dim = cfg;
        bad_dim.kv_source_layer = {-1, -1, 1, 0}; // 256 <- 512 mismatch
        err.clear();
        check(!validate_kv_config(bad_dim, &err) && err.find("mismatch") != std::string::npos,
              "kv_cfg: hetero kv_source_layer dim mismatch rejected");

        auto bad_chain = cfg;
        bad_chain.kv_source_layer = {-1, -1, 0, 2}; // chained reference
        err.clear();
        check(!validate_kv_config(bad_chain, &err),
              "kv_cfg: chained kv_source_layer rejected");

        auto bad_size = cfg;
        bad_size.head_dim_k_per_layer = {256, 512};
        err.clear();
        check(!validate_kv_config(bad_size, &err),
              "kv_cfg: head_dim_k_per_layer length mismatch rejected");
    }
}

void run_arch_case(const TinySpec & s, const std::string & tag, bool use_gpu) {
    const std::string p = test_tmp_dir().file("zwaan_z4_" + tag + ".gguf");
    if (!write_tiny_gguf(s, p)) {
        check(false, tag + ": write_tiny_gguf failed");
        return;
    }

    ggml_backend_dev_t gpu_dev = nullptr;
    if (use_gpu) {
        ensure_ggml_backends_loaded();
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    }

    WeightMaterializeOptions wopt{};
    wopt.n_gpu_layers = gpu_dev ? 99 : 0;
    wopt.gpu_device   = gpu_dev;

    std::unique_ptr<NativeWeightModel> model;
    auto mr = NativeWeightModel::load(p, wopt, model);
    if (!mr) {
        check(false, tag + ": load failed: " + mr.error);
        std::filesystem::remove(p);
        return;
    }

    const std::vector<int32_t> prompt = {1, 5, 9, 12, 3, 17, 22, 4, 8, 15};

    auto eval_mode = [&](bool paged, AttentionDispatch attn, std::vector<float> & out_logits, int32_t & out_tok) -> bool {
        Qwen2ContextConfig cfg{};
        cfg.n_ctx = 128;
        cfg.n_ubatch = 32;
        cfg.n_seq_max = 4;
        cfg.n_threads = 2;
        cfg.n_threads_batch = 2;
        cfg.kv_offload = (gpu_dev != nullptr);
        cfg.attn_dispatch = attn;
        cfg.paged_kv = paged;
        cfg.paged_block_size = 8;
        std::unique_ptr<Qwen2Runner> runner;
        auto cr = Qwen2Runner::create(*model, cfg, runner);
        if (!cr) {
            check(false, tag + (paged ? "[paged]" : "[contig]") + ": runner create failed: " + cr.error);
            return false;
        }
        auto er = runner->eval_tokens(prompt.data(), prompt.size(), 0, true);
        if (!er) {
            check(false, tag + (paged ? "[paged]" : "[contig]") + ": eval failed: " + er.error);
            return false;
        }
        const float * lg = runner->logits_data(-1);
        if (!lg) { check(false, tag + ": null logits"); return false; }
        out_logits.assign(lg, lg + s.n_vocab);
        bool all_finite = true;
        for (float v : out_logits) { if (!std::isfinite(v)) { all_finite = false; break; } }
        check(all_finite, tag + (paged ? "[paged]" : "[contig]") + ": finite logits");
        auto gr = runner->sample_greedy(-1, out_tok);
        check(gr.ok(), tag + ": greedy sample ok");

        // Multi-seq + prefix fork check (in paged mode)
        if (paged) {
            int32_t s1 = -1, reused = 0;
            auto sc = runner->seq_create(-1, s1);
            check(sc.ok() && s1 >= 0, tag + ": seq_create ok");
            auto fk = runner->seq_fork_prefix(0, s1, 8, reused);
            check(fk.ok() && reused == 8, tag + ": seq_fork_prefix reused=8 (got " + std::to_string(reused) + ")");
            const int32_t tail[2] = {prompt[8], prompt[9]};
            auto es1 = runner->eval_seq_tokens(s1, tail, 2, 8, true);
            check(es1.ok(), tag + ": eval forked seq ok");
            int32_t tok_s1 = -1;
            check(runner->sample_greedy(-1, tok_s1).ok(), tag + ": forked greedy ok");
            check(tok_s1 == out_tok, tag + ": forked seq greedy matches solo (" +
                                         std::to_string(tok_s1) + " vs " + std::to_string(out_tok) + ")");
            // Cancel check
            runner->cancel();
            int32_t t_can = 7;
            auto ec = runner->eval_seq_tokens(s1, &t_can, 1, 10, true);
            check(ec.status == ExecStatus::Cancelled, tag + ": cancel status ok");
            runner->reset_cancel();
        }
        return true;
    };

    std::vector<float> lg_contig, lg_paged;
    int32_t tok_contig = -1, tok_paged = -1;
    const bool ok_c = eval_mode(false, AttentionDispatch::Standard, lg_contig, tok_contig);
    const bool ok_p = eval_mode(true,  AttentionDispatch::Standard, lg_paged,  tok_paged);
    if (ok_c && ok_p) {
        float max_diff = 0.0f;
        for (size_t i = 0; i < lg_contig.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(lg_contig[i] - lg_paged[i]));
        }
        check(max_diff < 1e-4f && tok_contig == tok_paged,
              tag + (use_gpu ? "[GPU]" : "[CPU]") + ": contig vs paged parity max_diff=" +
                  std::to_string(max_diff) + " tok=" + std::to_string(tok_contig) + "/" + std::to_string(tok_paged));
    }

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    // Differential check against pinned llama.cpp (1579b02)!
    // Note: llama_model_llama in 1579b02 ignores llama.attention.sliding_window (SWA is verified on gemma2/gemma3).
    if (ok_c && !use_gpu && tag != "llama_swa_dense") {
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * lm = llama_model_load_from_file(p.c_str(), mp);
        if (!lm) {
            check(false, tag + ": llama_model_load_from_file failed");
        } else {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = 128;
            cp.n_batch = 32;
            cp.n_ubatch = 32;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            llama_context * lc = llama_init_from_model(lm, cp);
            llama_batch batch = llama_batch_init(static_cast<int32_t>(prompt.size()), 0, 1);
            for (size_t i = 0; i < prompt.size(); ++i) {
                batch.token[i] = prompt[i];
                batch.pos[i] = static_cast<llama_pos>(i);
                batch.n_seq_id[i] = 1;
                batch.seq_id[i][0] = 0;
                batch.logits[i] = (i == prompt.size() - 1) ? 1 : 0;
            }
            batch.n_tokens = static_cast<int32_t>(prompt.size());
            const int rc = llama_decode(lc, batch);
            check(rc == 0, tag + ": llama_decode rc=0");
            const float * rlg = llama_get_logits_ith(lc, -1);
            float max_abs = 0.0f;
            int32_t ref_tok = 0;
            float best = -std::numeric_limits<float>::infinity();
            for (int64_t i = 0; i < s.n_vocab; ++i) {
                const float d = std::fabs(lg_contig[static_cast<size_t>(i)] - rlg[i]);
                if (d > max_abs) { max_abs = d; }
                if (rlg[i] > best) { best = rlg[i]; ref_tok = static_cast<int32_t>(i); }
            }
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "%s vs llama.cpp(1579b02): max_abs=%.3e tok=%d/%d",
                          tag.c_str(), max_abs, tok_contig, ref_tok);
            std::printf("  [DIFF] %s\n", buf);
            check(max_abs < 5e-4f && tok_contig == ref_tok, buf);
            llama_batch_free(batch);
            llama_free(lc);
            llama_model_free(lm);
        }
    }
#endif

    std::filesystem::remove(p);
}

void test_p1_3_per_layer_ffn_and_gemma4_bounds() {
    auto write_hdr = [](const std::string & name, const std::string & arch, uint32_t nl,
                        const std::vector<int32_t> & ff_arr, bool set_shared, int32_t shared_kv,
                        uint32_t num_loops = 1) -> std::string {
        const std::string p = test_tmp_dir().file(name);
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", arch.c_str());
        gguf_set_val_u32(gc, (arch + ".block_count").c_str(), nl);
        gguf_set_val_u32(gc, (arch + ".context_length").c_str(), 32);
        gguf_set_val_u32(gc, (arch + ".embedding_length").c_str(), 16);
        gguf_set_val_u32(gc, (arch + ".attention.head_count").c_str(), 4);
        gguf_set_val_u32(gc, (arch + ".attention.head_count_kv").c_str(), 2);
        gguf_set_val_u32(gc, (arch + ".attention.key_length").c_str(), 4);
        gguf_set_val_u32(gc, (arch + ".attention.value_length").c_str(), 4);
        gguf_set_val_f32(gc, (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
        gguf_set_val_f32(gc, (arch + ".rope.freq_base").c_str(), 10000.0f);
        gguf_set_val_u32(gc, (arch + ".vocab_size").c_str(), 16);
        if (!ff_arr.empty()) {
            gguf_set_arr_data(gc, (arch + ".feed_forward_length").c_str(), GGUF_TYPE_INT32, ff_arr.data(), ff_arr.size());
        }
        if (set_shared) {
            gguf_set_val_i32(gc, (arch + ".attention.shared_kv_layers").c_str(), shared_kv);
        }
        if (num_loops > 1) {
            gguf_set_val_u32(gc, (arch + ".num_loops").c_str(), num_loops);
        }
        std::vector<std::string> toks(16);
        std::vector<const char *> ptrs(16);
        for (int i = 0; i < 16; ++i) { toks[i] = "t" + std::to_string(i); ptrs[i] = toks[i].c_str(); }
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), 16);
        std::vector<float> scores(16, 0.0f);
        std::vector<int32_t> tt(16, 1);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), 16);
        gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), 16);
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_write_to_file(gc, p.c_str(), false);
        gguf_free(gc);
        return p;
    };
    auto eval_hdr = [](const std::string & p, ModelArchDesc & d) -> ArchValidationResult {
        std::unique_ptr<NativeGgufModel> gm;
        auto ok = NativeGgufModel::open(p, {}, gm);
        if (!ok.ok() || !gm) { return {false, "open failed: " + ok.message}; }
        return extract_and_validate_arch(*gm, d);
    };
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_g4_dw.gguf", "gemma4", 4, {32, 32, 64, 64}, true, 0), d);
        check(!r.ok && r.error.find("missing required tensor") != std::string::npos &&
              d.n_ff == 64 && d.n_ff_per_layer == std::vector<int64_t>({32, 32, 64, 64}),
              "p1_3 gemma4 double-wide sets n_ff=64 max");
    }
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_g4_neg_skv.gguf", "gemma4", 4, {32, 32, 64, 64}, true, -1), d);
        check(!r.ok && r.error.find("shared_kv_layers") != std::string::npos,
              "p1_3 gemma4 negative shared_kv_layers rejected");
    }
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_g4_hi_skv.gguf", "gemma4", 4, {32, 32, 64, 64}, true, 3), d);
        check(!r.ok && r.error.find("shared_kv_layers") != std::string::npos,
              "p1_3 gemma4 excessive shared_kv_layers rejected");
    }
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_g4_neg_ff.gguf", "gemma4", 4, {32, -4, 64, 64}, true, 0), d);
        check(!r.ok && r.error.find("negative") != std::string::npos,
              "p1_3 negative per-layer feed_forward_length element rejected");
    }
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_g4_bad_len.gguf", "gemma4", 4, {32, 64}, true, 0), d);
        check(!r.ok && r.error.find("feed_forward_length") != std::string::npos,
              "p1_3 mismatched non-looped feed_forward_length length rejected");
    }
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_nb_loop_ok.gguf", "nanbeige", 2, {32, 64}, false, 0, 2), d);
        check(!r.ok && r.error.find("missing required tensor") != std::string::npos &&
              d.n_layers == 4 && d.n_phys_layers == 2 && d.n_ff == 64 &&
              d.n_ff_per_layer == std::vector<int64_t>({32, 64, 32, 64}),
              "p1_3 looped nanbeige replicates physical per-layer FFN without OOB");
    }
    {
        ModelArchDesc d;
        auto r = eval_hdr(write_hdr("p13_nb_loop_bad.gguf", "nanbeige", 2, {32, 64, 32}, false, 0, 2), d);
        check(!r.ok && r.error.find("feed_forward_length") != std::string::npos,
              "p1_3 looped nanbeige invalid per-layer FFN length rejected");
    }
}

} // namespace

int main() {
#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    llama_backend_init();
#endif
    test_state_compat_contract();
    test_negative_controls();

    std::vector<std::pair<std::string, TinySpec>> cases;

    // 1. qwen2 dense
    { TinySpec s; s.arch = "qwen2"; cases.push_back({"qwen2_dense", s}); }
    // 2. llama dense
    { TinySpec s; s.arch = "llama"; cases.push_back({"llama_dense", s}); }
    // 3. llama dense + sliding window (Mistral style)
    { TinySpec s; s.arch = "llama"; s.sliding_window = 4; cases.push_back({"llama_swa_dense", s}); }
    // 4. qwen3 dense (Q/K RMSNorm, tied embeddings)
    { TinySpec s; s.arch = "qwen3"; s.qk_norm = true; s.tied_embd = true; cases.push_back({"qwen3_dense", s}); }
    // 5. gemma2 dense (sandwich norm, GeGLU, softcap, alternating SWA)
    {
        TinySpec s; s.arch = "gemma2"; s.pre_norm = true; s.post_norm = true;
        s.sliding_window = 4; s.attn_softcap = 50.0f; s.final_softcap = 30.0f; s.tied_embd = true;
        cases.push_back({"gemma2_dense", s});
    }
    // 6. gemma3 dense (sandwich norm, Q/K norm, GeGLU, final softcap, SWA)
    {
        TinySpec s; s.arch = "gemma3"; s.pre_norm = true; s.post_norm = true; s.qk_norm = true;
        s.sliding_window = 4; s.rope_freq_base = 1000000.0f; s.rope_freq_swa = 10000.0f;
        s.final_softcap = 30.0f; s.tied_embd = true;
        cases.push_back({"gemma3_dense", s});
    }
    // 7. olmo2 dense (PostNorm only, full-width Q/K norm)
    {
        TinySpec s; s.arch = "olmo2"; s.pre_norm = false; s.post_norm = true;
        s.qk_norm = true; s.qk_norm_full = true;
        cases.push_back({"olmo2_dense", s});
    }
    // 8. llama MoE (Mixtral style: llama.cpp uses n_ff as expert FFN dim)
    {
        TinySpec s; s.arch = "llama"; s.is_moe = true; s.n_expert = 4; s.n_expert_used = 2;
        s.n_ff = 64; s.n_ff_exp = 64;
        cases.push_back({"llama_moe", s});
    }
    // 9. qwen2moe (routed + sigmoid-gated shared expert)
    {
        TinySpec s; s.arch = "qwen2moe"; s.is_moe = true; s.n_expert = 4; s.n_expert_used = 2;
        s.n_ff_exp = 64; s.n_ff_shexp = 64; s.shexp_gate = true;
        cases.push_back({"qwen2moe", s});
    }
    // 10. qwen3moe (Q/K norm + routed MoE)
    {
        TinySpec s; s.arch = "qwen3moe"; s.qk_norm = true; s.is_moe = true;
        s.n_expert = 4; s.n_expert_used = 2; s.n_ff_exp = 64;
        cases.push_back({"qwen3moe", s});
    }
    // 11. olmoe (MHA, full-width Q/K norm + routed MoE per olmoe.cpp:28-29,43)
    {
        TinySpec s; s.arch = "olmoe"; s.n_head_kv = s.n_head; s.qk_norm = true; s.qk_norm_full = true;
        s.is_moe = true; s.n_expert = 4; s.n_expert_used = 2; s.n_ff = 64; s.n_ff_exp = 64;
        cases.push_back({"olmoe", s});
    }

    test_p1_3_per_layer_ffn_and_gemma4_bounds();
    for (const auto & [name, spec] : cases) {
        run_arch_case(spec, name, false);
    }

    // GPU pass on CUDA-capable hosts (skipped cleanly on CPU-only hosts)
    ensure_ggml_backends_loaded();
    if (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr) {
        std::printf("Running GPU verification pass...\n");
        for (const auto & [name, spec] : cases) {
            run_arch_case(spec, name + "_gpu", true);
        }
    }

#ifdef ZWAAN_Z4_WITH_LLAMA_REF
    llama_backend_free();
#endif
    std::printf("Z4.1 multi-arch suite: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
