// Zwaan Track C2 Unit & Synthetic Verification: AdaptiveSpecController + SpecSession v2 ABI.
// Status: VERIFIED_SYNTHETIC (CPU-only; zero real model benchmarking).

#include "zwaan_spec.h"
#include "zwaan_spec_framework.h"
#include "zwaan_native_abi_internal.h"
#include "zwaan_backend_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace zwaan::native;
using namespace zwaan::native::spec;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::printf("[FAIL] %s\n", msg.c_str()); }
}

struct TinyRng {
    uint64_t s = 0x123456789abcdef1ULL;
    float f32(float amp = 0.08f) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const float u = static_cast<float>((s * 2685821657736338717ULL) >> 40) / static_cast<float>(1ULL << 24);
        return (u * 2.0f - 1.0f) * amp;
    }
};

std::string write_tiny_llama_gguf(const std::string & dir, int64_t nextn = 0) {
    const std::string p = dir + "/tiny_llama_n" + std::to_string(nextn) + ".gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_embd = 32, n_head = 4, n_kv = 2, hd = 8, n_ff = 64, n_vocab = 32;
    const int64_t n_trunk = 2, n_total = n_trunk + nextn;
    gguf_set_val_str(gc, "general.architecture", "llama");
    gguf_set_val_u32(gc, "llama.block_count", static_cast<uint32_t>(n_total));
    if (nextn > 0) { gguf_set_val_i32(gc, "llama.nextn_predict_layers", static_cast<int32_t>(nextn)); }
    gguf_set_val_u32(gc, "llama.context_length", 128);
    gguf_set_val_u32(gc, "llama.embedding_length", n_embd);
    gguf_set_val_u32(gc, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(gc, "llama.attention.head_count", n_head);
    gguf_set_val_u32(gc, "llama.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "llama.attention.key_length", hd);
    gguf_set_val_u32(gc, "llama.attention.value_length", hd);
    gguf_set_val_f32(gc, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gc, "llama.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "llama.rope.dimension_count", hd);
    gguf_set_val_u32(gc, "llama.vocab_size", n_vocab);
    std::vector<std::string> toks; std::vector<const char *> ptrs;
    for (int i = 0; i < n_vocab; ++i) { toks.push_back("w" + std::to_string(i)); }
    for (auto & s : toks) { ptrs.push_back(s.c_str()); }
    std::vector<float> scores(n_vocab, 0.0f); std::vector<int32_t> tt(n_vocab, 1);
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), n_vocab);
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);

    ggml_context * tc = ggml_init({16ULL << 20, nullptr, false});
    TinyRng rng;
    auto add_t = [&](const std::string & name, std::vector<int64_t> ne, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.f32(); }
        gguf_add_tensor(gc, t);
    };
    add_t("token_embd.weight", {n_embd, n_vocab});
    add_t("output.weight", {n_embd, n_vocab});
    add_t("output_norm.weight", {n_embd}, 1.0f, true);
    for (int64_t i = 0; i < n_total; ++i) {
        const std::string pf = "blk." + std::to_string(i) + ".";
        add_t(pf + "attn_norm.weight", {n_embd}, 1.0f, true);
        add_t(pf + "attn_q.weight", {n_embd, n_head * hd});
        add_t(pf + "attn_k.weight", {n_embd, n_kv * hd});
        add_t(pf + "attn_v.weight", {n_embd, n_kv * hd});
        add_t(pf + "attn_output.weight", {n_head * hd, n_embd});
        add_t(pf + "ffn_norm.weight", {n_embd}, 1.0f, true);
        add_t(pf + "ffn_gate.weight", {n_embd, n_ff});
        add_t(pf + "ffn_up.weight", {n_embd, n_ff});
        add_t(pf + "ffn_down.weight", {n_ff, n_embd});
        if (i >= n_trunk) {
            add_t(pf + "nextn.enorm.weight", {n_embd}, 1.0f, true);
            add_t(pf + "nextn.hnorm.weight", {n_embd}, 1.0f, true);
            add_t(pf + "nextn.eh_proj.weight", {n_embd * 2, n_embd});
        }
    }
    gguf_write_to_file(gc, p.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return p;
}

void test_controller_policies() {
    // 1. Default OFF returns None, k=0.
    {
        AdaptiveSpecController ctrl{};
        ctrl.set_admitted_methods({SpecMethodId::Ngram, SpecMethodId::Eagle3});
        auto d = ctrl.choose(32, 8);
        check(d.method == SpecMethodId::None && d.k == 0, "OFF mode stays disabled");
    }
    // 2. Hysteresis anti-oscillation + method switch only after >=5% over 2x16-tok windows.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.max_draft_tokens = 4;
        cfg.hysteresis_pct = 5;
        cfg.window_tokens = 16;
        cfg.window_confirm = 2;
        cfg.warmup_steps = 2;
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::Ngram, SpecMethodId::Eagle3});
        for (int i = 0; i < 6; ++i) { ctrl.on_native_step(1, 10000); } // 100 tok/s
        // Incumbent Ngram k=2 at ~100 tok/s (2 tokens / 20000 us).
        StepCostTelemetry c_base{1000, 18000, 1000, 0, 0};
        for (int i = 0; i < 4; ++i) { ctrl.on_spec_step(SpecMethodId::Ngram, 2, 1, 2, c_base); }
        // Slight challenger +2% (<5% hysteresis) must NOT switch.
        StepCostTelemetry c_small{1000, 18600, 0, 0, 0};
        for (int i = 0; i < 20; ++i) { ctrl.on_spec_step(SpecMethodId::Eagle3, 2, 1, 2, c_small); }
        check(ctrl.active_method() == SpecMethodId::Ngram, "hysteresis blocks +2% churn");
        // Strong challenger +50% (3 tokens / 20000 us = 150 tok/s) MUST switch after confirmation.
        StepCostTelemetry c_fast{1000, 19000, 0, 0, 0};
        for (int i = 0; i < 16; ++i) { ctrl.on_spec_step(SpecMethodId::Eagle3, 3, 2, 3, c_fast); }
        check(ctrl.active_method() == SpecMethodId::Eagle3 && ctrl.method_switches() >= 1,
              "controller switches to faster Eagle3 after hysteresis confirmation");
    }
    // 3. Regression-triggered native k=0 fallback with cooldown.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.max_draft_tokens = 4;
        cfg.regression_pct = 3;
        cfg.window_tokens = 16;
        cfg.window_confirm = 2;
        cfg.fallback_cooldown = 128;
        cfg.warmup_steps = 2;
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::Ngram});
        for (int i = 0; i < 6; ++i) { ctrl.on_native_step(1, 1000); } // 1000 tok/s baseline
        // Spec runs at 500 tok/s (1 token / 2000 us) -> 50% regression.
        StepCostTelemetry slow{200, 1400, 400, 0, 0};
        for (int i = 0; i < 40; ++i) { ctrl.on_spec_step(SpecMethodId::Ngram, 2, 0, 2, slow); }
        auto d = ctrl.choose(32, 4);
        check(ctrl.fallback_events() >= 1 && ctrl.in_fallback_cooldown() && d.method == SpecMethodId::None && d.k == 0,
              "regression triggers native k=0 fallback with cooldown");
        for (int i = 0; i < 128; ++i) { ctrl.on_native_step(1, 1000); }
        check(!ctrl.in_fallback_cooldown(), "cooldown expires after 128 native tokens");
    }
    // 4. Budget admission reject.
    {
        SpecCapabilities big{};
        big.method = SpecMethodId::DFlash2;
        big.device_affinity = SpecDeviceAffinity::Gpu;
        big.estimated_weight_bytes = 512ULL << 20;
        big.estimated_kv_bytes = 128ULL << 20;
        ZwaanHostMemorySnapshot hm{};
        hm.mem_total_bytes = 16ULL << 30; hm.mem_available_bytes = 8ULL << 30;
        auto r = check_draft_budget_admission(big, 64ULL << 20, 0, hm, 4ULL << 30, 4ULL << 30);
        check(!r.admitted && !r.reason.empty(), "admission rejects draft exceeding max_extra_vram_bytes");
    }
    // 5. Composition gate requires >=3% net gain over best single method.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.allow_composition = true;
        cfg.compose_gain_pct = 3;
        cfg.window_tokens = 16;
        cfg.window_confirm = 2;
        cfg.warmup_steps = 2;
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::Ngram, SpecMethodId::Eagle3});
        for (int i = 0; i < 6; ++i) { ctrl.on_native_step(1, 10000); }
        StepCostTelemetry c_single{500, 19500, 0, 0, 0}; // 100 tok/s
        for (int i = 0; i < 6; ++i) { ctrl.on_spec_step(SpecMethodId::Ngram, 2, 1, 2, c_single, false); }
        StepCostTelemetry c_comp_fast{500, 14500, 0, 0, 0}; // 133 tok/s (+33%)
        for (int i = 0; i < 20; ++i) { ctrl.on_spec_step(SpecMethodId::Eagle3, 2, 1, 2, c_comp_fast, true); }
        check(ctrl.composition_active(), "composition activates after verified net gain >=3%");
    }
    // 6. Disabled mask + FORCE rejection of unavailable method.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::Ngram});
        check(ctrl.choose(16, 4).method == SpecMethodId::None, "disabled mask suppresses method");
    }
    // 7. AUTO collects native warmup baseline before speculating, enabling xfer_us regression fallback.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.max_draft_tokens = 2;
        cfg.regression_pct = 3;
        cfg.window_tokens = 8;
        cfg.window_confirm = 2;
        cfg.fallback_cooldown = 32;
        cfg.warmup_steps = 2;
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::NativeMtp});
        check(ctrl.choose(16, 2).method == SpecMethodId::None, "AUTO warms up natively before step 1");
        ctrl.on_native_step(1, 10000); // 100 tok/s
        check(ctrl.choose(16, 2).method == SpecMethodId::None, "AUTO warms up natively before step 2");
        ctrl.on_native_step(1, 10000); // warmup complete
        check(ctrl.choose(16, 2).method == SpecMethodId::NativeMtp, "AUTO enables speculation after warmup");
        // Snapshot xfer_us dominates cost -> 2 tokens / 30000 us = 66.7 tok/s (<97 tok/s floor).
        StepCostTelemetry xfer_heavy{2000, 12000, 0, 16000, 0};
        for (int i = 0; i < 16; ++i) {
            ctrl.on_spec_step(SpecMethodId::NativeMtp, 2, 1, 2, xfer_heavy);
        }
        check(ctrl.fallback_events() >= 1 && ctrl.in_fallback_cooldown(),
              "xfer_us recurrent snapshot overhead triggers AUTO native regression fallback");
    }
    // 8. Default AUTO config triggers regression fallback cleanly inside 128 tokens.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.max_draft_tokens = 4;
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::NativeMtp});
        int32_t emitted = 0;
        int32_t first_fb_tok = -1;
        while (emitted < 128) {
            auto d = ctrl.choose(128 - emitted, 4);
            if (d.method == SpecMethodId::None || d.k == 0) {
                ctrl.on_native_step(1, 10000); // 100 tok/s
                emitted += 1;
            } else {
                // Speculative regresses to 2 tok / 24000 us = 83.3 tok/s (-16.7% vs native).
                StepCostTelemetry slow{2000, 14000, 2000, 6000, 0};
                ctrl.on_spec_step(d.method, d.k, 1, static_cast<uint64_t>(d.k), slow);
                emitted += 2;
                if (first_fb_tok < 0 && ctrl.fallback_events() >= 1) { first_fb_tok = emitted; }
            }
        }
        check(first_fb_tok > 0 && first_fb_tok <= 128 && ctrl.fallback_events() >= 1 && ctrl.fallback_events() <= 2,
              "default AUTO triggers bounded regression fallback within 128-token horizon");
    }
    // 9. Default AUTO config switches to faster drafter inside 128 tokens and stays stable to 256.
    {
        AdaptiveSpecConfig cfg{};
        cfg.mode = ZWAAN_SPEC_MODE_AUTO;
        cfg.max_draft_tokens = 4;
        AdaptiveSpecController ctrl(cfg);
        ctrl.set_admitted_methods({SpecMethodId::Ngram, SpecMethodId::Eagle3});
        int32_t emitted = 0;
        uint64_t sw_at_128 = 0;
        SpecMethodId m_at_128 = SpecMethodId::None;
        bool checked_128 = false;
        while (emitted < 256) {
            auto d = ctrl.choose(256 - emitted, 4);
            if (d.method == SpecMethodId::None || d.k == 0) {
                ctrl.on_native_step(1, 14286); // ~70 tok/s
                emitted += 1;
            } else if (d.method == SpecMethodId::Ngram) {
                // 2 tok / 25000 us = 80 tok/s.
                StepCostTelemetry c_ng{500, 24000, 500, 0, 0};
                ctrl.on_spec_step(d.method, d.k, 1, static_cast<uint64_t>(d.k), c_ng);
                emitted += 2;
            } else {
                // 3 tok / 22222 us = 135 tok/s (+68.7% over Ngram).
                StepCostTelemetry c_e3{1500, 20722, 0, 0, 0};
                ctrl.on_spec_step(d.method, d.k, 2, static_cast<uint64_t>(d.k), c_e3);
                emitted += 3;
            }
            if (!checked_128 && emitted >= 128) {
                checked_128 = true;
                sw_at_128 = ctrl.method_switches();
                m_at_128 = ctrl.active_method();
            }
        }
        check(m_at_128 == SpecMethodId::Eagle3 && sw_at_128 == 1,
              "default AUTO switches from Ngram to faster Eagle3 within 128 tokens");
        check(ctrl.active_method() == SpecMethodId::Eagle3 && ctrl.method_switches() == 1 && ctrl.fallback_events() == 0,
              "default AUTO remains stable on Eagle3 through 256 tokens with zero thrash");
    }
}

std::string write_ctxmix_dflash2_gguf(const std::string & dir) {
    const std::string p = dir + "/ctxmix_dflash2.gguf";
    gguf_context * gc = gguf_init_empty();
    gguf_set_val_str(gc, "general.architecture", "dflash");
    gguf_set_val_u32(gc, "dflash.embedding_length", 32);
    gguf_set_val_u32(gc, "dflash.block_count", 1);
    gguf_set_val_u32(gc, "dflash.attention.head_count", 4);
    gguf_set_val_u32(gc, "dflash.block_size", 4);
    gguf_set_val_u32(gc, "dflash.conv_kernel_size", 2);
    gguf_set_val_u32(gc, "dflash.conv_group_size", 8);
    gguf_set_val_u32(gc, "dflash.selector_rank", 8);
    gguf_set_val_u32(gc, "dflash.selector_top_k", 4);
    ggml_context * tc = ggml_init({1ULL << 20, nullptr, false});
    ggml_tensor * sh = ggml_new_tensor_2d(tc, GGML_TYPE_F32, 32, 8);
    ggml_set_name(sh, "selector_hidden.weight");
    ggml_tensor * cm = ggml_new_tensor_2d(tc, GGML_TYPE_F32, 32, 32);
    ggml_set_name(cm, "blk.0.ctx_mix.weight");
    gguf_add_tensor(gc, sh);
    gguf_add_tensor(gc, cm);
    gguf_write_to_file(gc, p.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return p;
}

void test_session_c99_v2_abi() {
    ensure_ggml_backends_loaded();
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_spec_ctrl_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for spec session test");
    if (!dptr) { return; }
    const std::string dir(dptr);
    const std::string mpath = write_tiny_llama_gguf(dir, 1);

    zwaan_engine_params_t ep = zwaan_engine_default_params();
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng, "create engine");
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * mod = nullptr;
    check(zwaan_model_load(eng, mpath.c_str(), &mp, &mod) == ZWAAN_STATUS_OK && mod, "load tiny llama+nextn=1");
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 128; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_threads = 2;
    zwaan_context_t * ctx = nullptr;
    check(zwaan_context_create(mod, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "create context");

    // ABI mismatch negative control.
    zwaan_spec_session_params_t bad = zwaan_spec_session_default_params();
    bad.abi_version = 99u;
    zwaan_spec_session_t * s_bad = nullptr;
    check(zwaan_spec_session_create(ctx, nullptr, &bad, &s_bad) == ZWAAN_STATUS_ABI_MISMATCH, "v2 ABI mismatch rejected");

    // Probe detects Ngram (admitted) + NativeMtp (auto-wired, admitted with PreNormFinal=-3 tap, 0 B weight).
    zwaan_spec_method_caps_t caps[4]{};
    size_t n_caps = 0;
    check(zwaan_spec_probe_capabilities(ctx, nullptr, 0, 0, caps, 4, &n_caps) == ZWAAN_STATUS_OK && n_caps >= 2,
          "probe returns Ngram + NativeMtp metadata");
    bool saw_ngram = false, saw_mtp = false;
    for (size_t i = 0; i < std::min<size_t>(n_caps, 4); ++i) {
        if (caps[i].method == ZWAAN_SPEC_METHOD_NGRAM && caps[i].admitted) { saw_ngram = true; }
        if (caps[i].method == ZWAAN_SPEC_METHOD_NATIVE_MTP &&
            caps[i].admitted &&
            caps[i].tap_layer_count == 1 &&
            caps[i].tap_layers[0] == -3 &&
            caps[i].estimated_weight_bytes == 0) { saw_mtp = true; }
    }
    check(saw_ngram && saw_mtp, "Ngram and NativeMtp admitted (PreNormFinal=-3, mmap 0 B weights)");

    // Tight max_extra_ram_bytes rejects NativeMtp in both probe and FORCE create.
    zwaan_spec_method_caps_t caps_tight[4]{};
    size_t n_caps_tight = 0;
    check(zwaan_spec_probe_capabilities(ctx, nullptr, 0, 64, caps_tight, 4, &n_caps_tight) == ZWAAN_STATUS_OK && n_caps_tight >= 2,
          "probe under tight RAM budget succeeds");
    bool mtp_rejected = false;
    for (size_t i = 0; i < std::min<size_t>(n_caps_tight, 4); ++i) {
        if (caps_tight[i].method == ZWAAN_SPEC_METHOD_NATIVE_MTP && !caps_tight[i].admitted) {
            mtp_rejected = true;
        }
    }
    check(mtp_rejected, "probe rejects NativeMtp under tight max_extra_ram_bytes");

    zwaan_spec_session_params_t fp_tight = zwaan_spec_session_default_params();
    fp_tight.mode = ZWAAN_SPEC_MODE_FORCE;
    fp_tight.forced_method = ZWAAN_SPEC_METHOD_NATIVE_MTP;
    fp_tight.max_extra_ram_bytes = 64;
    fp_tight.n_ctx = 128;
    check(zwaan_spec_session_create(ctx, nullptr, &fp_tight, &s_bad) == ZWAAN_STATUS_ADMISSION_REJECTED,
          "FORCE NativeMtp rejected under tight max_extra_ram_bytes");

    // Forced unavailable method rejected.
    zwaan_spec_session_params_t fp = zwaan_spec_session_default_params();
    fp.mode = ZWAAN_SPEC_MODE_FORCE;
    fp.forced_method = ZWAAN_SPEC_METHOD_DFLASH2;
    check(zwaan_spec_session_create(ctx, nullptr, &fp, &s_bad) == ZWAAN_STATUS_ADMISSION_REJECTED,
          "FORCE unavailable DFlash2 rejected");

    // ctx_mix DFlash2 rejected by probe() and skipped cleanly by AUTO while failing closed under FORCE.
    {
        const std::string p_cm = write_ctxmix_dflash2_gguf(dir);
        zwaan_spec_method_caps_t cc[6]{};
        size_t ncc = 0;
        check(zwaan_spec_probe_capabilities(ctx, p_cm.c_str(), 0, 0, cc, 6, &ncc) == ZWAAN_STATUS_OK && ncc >= 3,
              "probe with ctx_mix DFlash2 succeeds");
        bool cm_rejected = false;
        for (size_t i = 0; i < std::min<size_t>(ncc, 6); ++i) {
            if (cc[i].method == ZWAAN_SPEC_METHOD_DFLASH2 && !cc[i].admitted &&
                std::strncmp(cc[i].reject_reason, "dflash2_ctx_mix_unsupported:", 28) == 0) {
                cm_rejected = true;
            }
        }
        check(cm_rejected, "probe marks ctx_mix DFlash2 unadmitted with exact reason");

        auto p_force_cm = zwaan_spec_session_default_params();
        p_force_cm.mode = ZWAAN_SPEC_MODE_FORCE;
        p_force_cm.forced_method = ZWAAN_SPEC_METHOD_DFLASH2;
        check(zwaan_spec_session_create(ctx, p_cm.c_str(), &p_force_cm, &s_bad) == ZWAAN_STATUS_UNSUPPORTED,
              "FORCE ctx_mix DFlash2 fails closed with UNSUPPORTED");

        auto p_auto_cm = zwaan_spec_session_default_params();
        p_auto_cm.mode = ZWAAN_SPEC_MODE_AUTO;
        p_auto_cm.max_draft_tokens = 2;
        p_auto_cm.n_ctx = 128;
        zwaan_spec_session_t * s_cm = nullptr;
        check(zwaan_spec_session_create(ctx, p_cm.c_str(), &p_auto_cm, &s_cm) == ZWAAN_STATUS_OK && s_cm,
              "AUTO skips unsupported ctx_mix DFlash2 companion and admits Ngram+NativeMtp");
        if (s_cm) {
            check(ctx->runner->hidden_capture_enabled(), "hidden capture active during MTP-capable AUTO session");
            zwaan_spec_session_free(s_cm);
            check(!ctx->runner->hidden_capture_enabled(), "~SpecSession clears hidden_capture_enabled()");
        }
    }

    // OFF vs FORCE NativeMtp vs AUTO greedy parity (including EOS stop & ctx limit).
    const zwaan_token_t prompt[8] = {1, 4, 5, 6, 4, 5, 6, 4};
    std::vector<zwaan_token_t> out_off(16, -1), out_mtp(16, -1), out_auto(16, -1);
    size_t n_off = 0, n_mtp = 0, n_auto = 0;
    zwaan_spec_session_stats_t st_off{}, st_mtp{}, st_auto{};
    {
        auto p = zwaan_spec_session_default_params();
        p.mode = ZWAAN_SPEC_MODE_OFF;
        zwaan_spec_session_t * s = nullptr;
        check(zwaan_spec_session_create(ctx, nullptr, &p, &s) == ZWAAN_STATUS_OK && s, "create OFF session");
        check(zwaan_spec_session_generate(s, 0, prompt, 8, 16, nullptr, 0, out_off.data(), 16, &n_off, &st_off) == ZWAAN_STATUS_OK,
              "generate OFF ok");
        check(n_off == 16 && st_off.verify_steps == 0 && st_off.rollback_calls == 0, "OFF has zero spec overhead");
        zwaan_spec_session_free(s);
    }
    check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, "reset seq 0 for FORCE NativeMtp");
    {
        auto p = zwaan_spec_session_default_params();
        p.mode = ZWAAN_SPEC_MODE_FORCE;
        p.forced_method = ZWAAN_SPEC_METHOD_NATIVE_MTP;
        p.max_draft_tokens = 2;
        p.n_ctx = 128;
        zwaan_spec_session_t * s = nullptr;
        check(zwaan_spec_session_create(ctx, nullptr, &p, &s) == ZWAAN_STATUS_OK && s, "create FORCE NativeMtp session");
        check(zwaan_spec_session_generate(s, 0, prompt, 8, 16, nullptr, 0, out_mtp.data(), 16, &n_mtp, &st_mtp) == ZWAAN_STATUS_OK,
              "generate FORCE NativeMtp ok");
        check(n_mtp == n_off && out_mtp == out_off && st_mtp.verify_steps > 0 && st_mtp.draft_proposals > 0,
              "FORCE NativeMtp matches OFF verbatim and executed verify steps");
        check(ctx->runner->hidden_capture_enabled(), "hidden capture active during FORCE NativeMtp");
        zwaan_spec_session_free(s);
        check(!ctx->runner->hidden_capture_enabled(), "~SpecSession clears hidden capture after FORCE NativeMtp");
    }
    check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, "reset seq 0");
    {
        auto p = zwaan_spec_session_default_params();
        p.mode = ZWAAN_SPEC_MODE_AUTO;
        p.max_draft_tokens = 3;
        zwaan_spec_session_t * s = nullptr;
        check(zwaan_spec_session_create(ctx, nullptr, &p, &s) == ZWAAN_STATUS_OK && s, "create AUTO session");
        check(zwaan_spec_session_generate(s, 0, prompt, 8, 16, nullptr, 0, out_auto.data(), 16, &n_auto, &st_auto) == ZWAAN_STATUS_OK,
              "generate AUTO ok");
        check(n_auto == n_off && out_auto == out_off, "AUTO greedy tokens match OFF verbatim");
        zwaan_spec_session_stats_t st_get{};
        check(zwaan_spec_session_get_stats(s, &st_get) == ZWAAN_STATUS_OK && st_get.output_tokens == 16,
              "get_stats reports emitted tokens");
        // EOS stop-token parity + negative buffer check.
        check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, "reset seq 0 for EOS test");
        const zwaan_token_t stop_tok = out_off[5];
        size_t expected_n = 6;
        for (size_t i = 0; i < 6; ++i) {
            if (out_off[i] == stop_tok) { expected_n = i + 1; break; }
        }
        std::vector<zwaan_token_t> out_eos(16, -1);
        size_t n_eos = 0;
        check(zwaan_spec_session_generate(s, 0, prompt, 8, 16, &stop_tok, 1, out_eos.data(), 16, &n_eos, &st_auto) == ZWAAN_STATUS_OK &&
              n_eos == expected_n && std::equal(out_eos.begin(), out_eos.begin() + static_cast<std::ptrdiff_t>(expected_n), out_off.begin()),
              "AUTO stops cleanly at first EOS token matching OFF prefix");
        check(zwaan_spec_session_generate(s, 0, prompt, 8, 16, nullptr, 0, out_eos.data(), 4, &n_eos, &st_auto) == ZWAAN_STATUS_BUFFER_TOO_SMALL,
              "session_generate rejects undersized out_tokens buffer");
        // Near context-limit clamping (n_ctx=128, prompt_len=120, max_draft=16).
        check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK, "reset seq 0 for ctx-limit test");
        std::vector<zwaan_token_t> long_p(120, 4);
        long_p[0] = 1;
        for (size_t i = 1; i < long_p.size(); ++i) { long_p[i] = 4 + static_cast<zwaan_token_t>(i % 5); }
        std::vector<zwaan_token_t> out_lim(6, -1);
        size_t n_lim = 0;
        check(zwaan_spec_session_generate(s, 0, long_p.data(), long_p.size(), 6, nullptr, 0, out_lim.data(), 6, &n_lim, &st_auto) == ZWAAN_STATUS_OK &&
              n_lim == 6,
              "AUTO clamps k cleanly near n_ctx boundary");
        zwaan_spec_session_free(s);
    }

    zwaan_context_free(ctx);
    zwaan_model_free(mod);
    zwaan_engine_free(eng);
    std::filesystem::remove_all(dir);
}

void test_dflash2_chunked_multiturn_and_capture_cleanup() {
    ensure_ggml_backends_loaded();
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_spec_df2_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for dflash2 chunked test");
    if (!dptr) { return; }
    const std::string dir(dptr);
    const std::string p_lfm = dir + "/lfm3_chunk.gguf";
    auto write_df = [&](const std::string & tag, int32_t tl0, int32_t tl1) -> std::string {
        const std::string p = dir + "/df2_" + tag + ".gguf";
        const int64_t ne = 32, n_layer = 2, nh = 4, nkv = 2, hd = 8, nff = 64, nv = 24, bsz = 4, cks = 2, cgs = 8, rank = 8, tk = 4;
        const int64_t proj_dim = 2 * cks * (ne / cgs);
        const int32_t tl[2] = {tl0, tl1};
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", "dflash");
        gguf_set_val_u32(gc, "dflash.embedding_length", ne);
        gguf_set_val_u32(gc, "dflash.block_count", n_layer);
        gguf_set_val_u32(gc, "dflash.attention.head_count", nh);
        gguf_set_val_u32(gc, "dflash.attention.head_count_kv", nkv);
        gguf_set_val_u32(gc, "dflash.attention.key_length", hd);
        gguf_set_val_u32(gc, "dflash.feed_forward_length", nff);
        gguf_set_val_u32(gc, "dflash.vocab_size", nv);
        gguf_set_val_u32(gc, "dflash.block_size", bsz);
        gguf_set_val_u32(gc, "dflash.conv_kernel_size", cks);
        gguf_set_val_u32(gc, "dflash.conv_group_size", cgs);
        gguf_set_val_u32(gc, "dflash.selector_rank", rank);
        gguf_set_val_u32(gc, "dflash.selector_top_k", tk);
        gguf_set_val_f32(gc, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_f32(gc, "dflash.rope.freq_base", 10000.0f);
        gguf_set_val_bool(gc, "dflash.attention.causal", true);
        gguf_set_val_i32(gc, "tokenizer.ggml.mask_token_id", 3);
        gguf_set_arr_data(gc, "dflash.target_layers", GGUF_TYPE_INT32, tl, 2);
        ggml_context * tc = ggml_init({16ULL << 20, nullptr, false});
        TinyRng rng;
        auto af = [&](const std::string & nm, std::vector<int64_t> sh, float fill = 0.0f, bool is_fill = false) {
            ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                            : (sh.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1])
                                               : ggml_new_tensor_3d(tc, GGML_TYPE_F32, sh[0], sh[1], sh[2]);
            ggml_set_name(t, nm.c_str());
            float * d = static_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.f32(0.08f); }
            gguf_add_tensor(gc, t);
        };
        af("token_embd_norm.weight", {ne}, 1.0f, true);
        af("fc.weight", {ne * 2, ne});
        af("enc.output_norm.weight", {ne}, 1.0f, true);
        af("output_norm.weight", {ne}, 1.0f, true);
        af("selector_predecessor.weight", {rank, nv});
        af("selector_successor.weight", {rank, nv});
        af("selector_hidden.weight", {ne, rank});
        for (int64_t i = 0; i < n_layer; ++i) {
            const std::string pf = "blk." + std::to_string(i) + ".";
            af(pf + "attn_norm.weight", {ne}, 1.0f, true);
            af(pf + "attn_q_norm.weight", {hd}, 1.0f, true);
            af(pf + "attn_k_norm.weight", {hd}, 1.0f, true);
            af(pf + "attn_q.weight", {ne, nh * hd});
            af(pf + "attn_k.weight", {ne, nkv * hd});
            af(pf + "attn_v.weight", {ne, nkv * hd});
            af(pf + "attn_output.weight", {nh * hd, ne});
            af(pf + "ffn_norm.weight", {ne}, 1.0f, true);
            af(pf + "ffn_gate.weight", {ne, nff});
            af(pf + "ffn_up.weight", {ne, nff});
            af(pf + "ffn_down.weight", {nff, ne});
            af(pf + "attn_conv_base", {ne, cks, 2}, 0.5f, true);
            af(pf + "attn_conv_proj.weight", {ne, proj_dim});
            af(pf + "ffn_conv_base", {ne, cks, 2}, 0.5f, true);
            af(pf + "ffn_conv_proj.weight", {ne, proj_dim});
        }
        gguf_write_to_file(gc, p.c_str(), false);
        ggml_free(tc); gguf_free(gc);
        return p;
    };
    {
        const int64_t nl = 3, ne = 32, nff = 64, nv = 24, nh = 4, hkv = 2, hd = 8, lc = 3;
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", "lfm3");
        gguf_set_val_u32(gc, "lfm3.block_count", nl);
        gguf_set_val_u32(gc, "lfm3.embedding_length", ne);
        gguf_set_val_u32(gc, "lfm3.context_length", 64);
        gguf_set_val_u32(gc, "lfm3.feed_forward_length", nff);
        gguf_set_val_u32(gc, "lfm3.attention.head_count", nh);
        const uint32_t hkv_a[3] = {0, static_cast<uint32_t>(hkv), static_cast<uint32_t>(hkv)};
        const uint32_t swa_a[3] = {0, 1, 0};
        gguf_set_arr_data(gc, "lfm3.attention.head_count_kv", GGUF_TYPE_UINT32, hkv_a, 3);
        gguf_set_val_u32(gc, "lfm3.attention.key_length", hd);
        gguf_set_val_u32(gc, "lfm3.attention.value_length", hd);
        gguf_set_val_u32(gc, "lfm3.rope.dimension_count", hd);
        gguf_set_val_f32(gc, "lfm3.rope.freq_base", 10000.0f);
        gguf_set_val_f32(gc, "lfm3.rope.freq_base_swa", 10000.0f);
        gguf_set_val_f32(gc, "lfm3.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gc, "lfm3.shortconv.l_cache", lc);
        gguf_set_val_u32(gc, "lfm3.attention.sliding_window", 4);
        gguf_set_arr_data(gc, "lfm3.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_a, 3);
        gguf_set_val_u32(gc, "lfm3.vocab_size", nv);
        std::vector<std::string> toks; std::vector<const char *> ptrs;
        for (int64_t i = 0; i < nv; ++i) { toks.push_back("t" + std::to_string(i)); }
        for (const auto & tk : toks) { ptrs.push_back(tk.c_str()); }
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "default");
        const char * dm[] = {"t0 t1"}; gguf_set_arr_str(gc, "tokenizer.ggml.merges", dm, 1);
        std::vector<float> scores(static_cast<size_t>(nv), 0.0f);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(nv), 1);
        gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
        ggml_context * tc = ggml_init({16ULL << 20, nullptr, false});
        TinyRng rng;
        auto af = [&](const std::string & nm, std::vector<int64_t> sh, bool ones = false) {
            ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                                               : ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1]);
            ggml_set_name(t, nm.c_str());
            float * d = static_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = ones ? 1.0f : rng.f32(0.12f); }
            gguf_add_tensor(gc, t);
        };
        af("token_embd.weight", {ne, nv}); af("output_norm.weight", {ne}, true);
        for (int64_t il = 0; il < nl; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            af(p + "attn_norm.weight", {ne}, true); af(p + "ffn_norm.weight", {ne}, true);
            af(p + "post_attention_norm.weight", {ne}, true); af(p + "post_ffw_norm.weight", {ne}, true);
            af(p + "ffn_gate.weight", {ne, nff}); af(p + "ffn_up.weight", {ne, nff}); af(p + "ffn_down.weight", {nff, ne});
            if (il == 0) {
                af(p + "shortconv.conv.weight", {lc, ne}); af(p + "shortconv.in_proj.weight", {ne, 3 * ne}); af(p + "shortconv.out_proj.weight", {ne, ne});
            } else {
                af(p + "attn_q.weight", {ne, nh * hd}); af(p + "attn_k.weight", {ne, hkv * hd});
                af(p + "attn_v.weight", {ne, hkv * hd}); af(p + "attn_output.weight", {nh * hd, ne});
                af(p + "attn_q_norm.weight", {hd}, true); af(p + "attn_k_norm.weight", {hd}, true);
                af(p + "attn_gate.weight", {ne, nh});
                if (il == 2) { af(p + "rope_freqs.weight", {hd / 2}, true); }
            }
        }
        gguf_write_to_file(gc, p_lfm.c_str(), false);
        ggml_free(tc); gguf_free(gc);
    }
    const std::string p_ok = write_df("ok", 1, 2);
    const std::string p_bad = write_df("bad", 0, 99);

    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr; zwaan_model_t * mod = nullptr; zwaan_context_t * ctx = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng, "df2_chunk engine");
    auto mp = zwaan_model_default_params(); mp.n_gpu_layers = 0;
    check(eng && zwaan_model_load(eng, p_lfm.c_str(), &mp, &mod) == ZWAAN_STATUS_OK && mod, "df2_chunk model");
    auto cp = zwaan_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 4; cp.n_ubatch = 4; cp.n_seq_max = 2; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.kv_offload = false; cp.flash_attn = false; cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    check(mod && zwaan_context_create(mod, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "df2_chunk ctx");
    if (ctx) {
        auto run_t = [&](zwaan_spec_session_t * s, zwaan_seq_id_t sid, const std::vector<zwaan_token_t> & pr,
                         size_t mn, const zwaan_token_t * stp, size_t nst, std::vector<zwaan_token_t> & out,
                         zwaan_spec_session_stats_t * st, zwaan_pos_t & pmax) {
            out.assign(mn, -1); size_t ng = 0;
            const auto rc = zwaan_spec_session_generate(s, sid, pr.data(), pr.size(), mn, stp, nst, out.data(), out.size(), &ng, st);
            out.resize(ng); (void)zwaan_kv_seq_pos_max(ctx, sid, &pmax); return rc;
        };
        auto spo = zwaan_spec_session_default_params();
        spo.mode = ZWAAN_SPEC_MODE_OFF; spo.max_draft_tokens = 3; spo.n_ctx = 64; spo.n_seq_max = 2; spo.n_threads = 2;
        auto spf = spo; spf.mode = ZWAAN_SPEC_MODE_FORCE; spf.forced_method = ZWAAN_SPEC_METHOD_DFLASH2;
        spf.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);

        for (size_t plen : {size_t(3), size_t(4), size_t(5), size_t(9)}) {
            std::vector<zwaan_token_t> pr(plen);
            for (size_t i = 0; i < plen; ++i) { pr[i] = static_cast<zwaan_token_t>(1 + (i % 7)); }
            zwaan_spec_session_t * so = nullptr, * sf = nullptr;
            std::vector<zwaan_token_t> oo, of; zwaan_pos_t po = -1, pf = -1; zwaan_spec_session_stats_t stf{};
            zwaan_context_reset(ctx);
            check(zwaan_spec_session_create(ctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so &&
                  run_t(so, 0, pr, 6, nullptr, 0, oo, nullptr, po) == ZWAAN_STATUS_OK, "df2_chunk OFF plen=" + std::to_string(plen));
            if (so) { zwaan_spec_session_free(so); }
            zwaan_context_reset(ctx);
            check(zwaan_spec_session_create(ctx, p_ok.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf &&
                  run_t(sf, 0, pr, 6, nullptr, 0, of, &stf, pf) == ZWAAN_STATUS_OK, "df2_chunk FORCE plen=" + std::to_string(plen));
            check(of == oo && pf == po && stf.draft_proposals > 0 && stf.fallback_events == 0,
                  "df2_chunk parity/pos/no-gap plen=" + std::to_string(plen));
            if (sf) { zwaan_spec_session_free(sf); }
        }
        // Multi-turn continuation + stop token + interleaved seq 0/1 on recurrent LFM3 + DFlash2.
        const std::vector<zwaan_token_t> t1 = {1, 2, 3, 4, 5}, t2 = {6, 7}, s1p = {2, 3, 4};
        std::vector<zwaan_token_t> oo1, oo2, os1, of1, of2, osf1;
        zwaan_pos_t po1 = -1, po2 = -1, pos1 = -1, pf1 = -1, pf2 = -1, psf1 = -1;
        zwaan_spec_session_stats_t st1{}, st2{}, sts{};
        zwaan_spec_session_t * so = nullptr, * sf = nullptr;
        zwaan_context_reset(ctx);
        zwaan_seq_id_t s1_id = -1;
        check(zwaan_seq_create(ctx, 1, &s1_id) == ZWAAN_STATUS_OK && s1_id == 1, "df2_mt OFF create seq1");
        if (zwaan_spec_session_create(ctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
            check(run_t(so, 0, t1, 5, nullptr, 0, oo1, nullptr, po1) == ZWAAN_STATUS_OK &&
                  run_t(so, 1, s1p, 4, nullptr, 0, os1, nullptr, pos1) == ZWAAN_STATUS_OK &&
                  run_t(so, 0, t2, 4, nullptr, 0, oo2, nullptr, po2) == ZWAAN_STATUS_OK, "df2_mt OFF turns");
            zwaan_spec_session_free(so);
        }
        zwaan_context_reset(ctx);
        if (zwaan_spec_session_create(ctx, p_ok.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf) {
            check(run_t(sf, 0, t1, 5, nullptr, 0, of1, &st1, pf1) == ZWAAN_STATUS_OK &&
                  run_t(sf, 1, s1p, 4, nullptr, 0, osf1, &sts, psf1) == ZWAAN_STATUS_OK &&
                  run_t(sf, 0, t2, 4, nullptr, 0, of2, &st2, pf2) == ZWAAN_STATUS_OK, "df2_mt FORCE turns");
            check(of1 == oo1 && pf1 == po1 && osf1 == os1 && psf1 == pos1 && of2 == oo2 && pf2 == po2 &&
                  st1.fallback_events == 0 && st2.fallback_events == 0 && sts.fallback_events == 0,
                  "df2_mt multi-turn + interleaved seq0/1 parity+pos");
            zwaan_spec_session_free(sf);
        }
        // Stop-token exit + Turn 2 continuation without reset on recurrent LFM3 + DFlash2.
        if (!oo1.empty()) {
            const zwaan_token_t stp = oo1.size() > 1 ? oo1[1] : oo1[0];
            std::vector<zwaan_token_t> oo_s1, oo_s2, of_s1, of_s2;
            zwaan_pos_t po_s1 = -1, po_s2 = -1, pf_s1 = -1, pf_s2 = -1;
            zwaan_spec_session_stats_t sts1{}, sts2{};
            zwaan_context_reset(ctx);
            if (zwaan_spec_session_create(ctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
                check(run_t(so, 0, t1, 5, &stp, 1, oo_s1, nullptr, po_s1) == ZWAAN_STATUS_OK &&
                      run_t(so, 0, t2, 4, nullptr, 0, oo_s2, nullptr, po_s2) == ZWAAN_STATUS_OK, "df2_stop OFF turns");
                zwaan_spec_session_free(so);
            }
            zwaan_context_reset(ctx);
            if (zwaan_spec_session_create(ctx, p_ok.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf) {
                check(run_t(sf, 0, t1, 5, &stp, 1, of_s1, &sts1, pf_s1) == ZWAAN_STATUS_OK &&
                      run_t(sf, 0, t2, 4, nullptr, 0, of_s2, &sts2, pf_s2) == ZWAAN_STATUS_OK, "df2_stop FORCE turns");
                check(of_s1 == oo_s1 && pf_s1 == po_s1 && of_s2 == oo_s2 && pf_s2 == po_s2 &&
                      sts1.fallback_events == 0 && sts2.fallback_events == 0,
                      "df2_stop exit + Turn 2 continuation parity+pos");
                zwaan_spec_session_free(sf);
            }
        }
        // Selective seq_reset(0) preserves seq 1 state on recurrent LFM3 + DFlash2.
        {
            const std::vector<zwaan_token_t> t3 = {3, 5, 1};
            std::vector<zwaan_token_t> oo_r0, oo_c1, of_r0, of_c1;
            zwaan_pos_t po_r0 = -1, po_c1 = -1, pf_r0 = -1, pf_c1 = -1;
            zwaan_spec_session_stats_t str0{}, stc1{};
            zwaan_context_reset(ctx);
            if (zwaan_spec_session_create(ctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
                (void)run_t(so, 0, t1, 5, nullptr, 0, oo1, nullptr, po1);
                (void)run_t(so, 1, s1p, 4, nullptr, 0, os1, nullptr, pos1);
                check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK &&
                      run_t(so, 0, t3, 4, nullptr, 0, oo_r0, nullptr, po_r0) == ZWAAN_STATUS_OK &&
                      run_t(so, 1, t2, 4, nullptr, 0, oo_c1, nullptr, po_c1) == ZWAAN_STATUS_OK, "df2_selrst OFF");
                zwaan_spec_session_free(so);
            }
            zwaan_context_reset(ctx);
            if (zwaan_spec_session_create(ctx, p_ok.c_str(), &spf, &sf) == ZWAAN_STATUS_OK && sf) {
                (void)run_t(sf, 0, t1, 5, nullptr, 0, of1, &st1, pf1);
                (void)run_t(sf, 1, s1p, 4, nullptr, 0, osf1, &sts, psf1);
                check(zwaan_seq_reset(ctx, 0) == ZWAAN_STATUS_OK &&
                      run_t(sf, 0, t3, 4, nullptr, 0, of_r0, &str0, pf_r0) == ZWAAN_STATUS_OK &&
                      run_t(sf, 1, t2, 4, nullptr, 0, of_c1, &stc1, pf_c1) == ZWAAN_STATUS_OK, "df2_selrst FORCE");
                check(of_r0 == oo_r0 && pf_r0 == po_r0 && of_c1 == oo_c1 && pf_c1 == po_c1 &&
                      str0.fallback_events == 0 && stc1.fallback_events == 0,
                      "df2_selrst seq0 reset preserves seq1 parity+pos");
                zwaan_spec_session_free(sf);
            }
        }
        // P2-1: disabling the only hidden-capture companion clears runner capture immediately before ~SpecSession().
        zwaan_context_reset(ctx);
        zwaan_spec_session_t * sb = nullptr; zwaan_spec_session_stats_t stb{};
        std::vector<zwaan_token_t> ob, oo_ref; zwaan_pos_t pb = -1, pr_ref = -1;
        if (zwaan_spec_session_create(ctx, nullptr, &spo, &so) == ZWAAN_STATUS_OK && so) {
            (void)run_t(so, 0, t1, 5, nullptr, 0, oo_ref, nullptr, pr_ref);
            zwaan_spec_session_free(so);
        }
        zwaan_context_reset(ctx);
        check(zwaan_spec_session_create(ctx, p_bad.c_str(), &spf, &sb) == ZWAAN_STATUS_OK && sb, "df2_bad sess");
        if (sb) {
            check(ctx->runner->hidden_capture_enabled(), "df2_bad capture initially ON");
            check(run_t(sb, 0, t1, 5, nullptr, 0, ob, &stb, pb) == ZWAAN_STATUS_OK && ob == oo_ref && pb == pr_ref &&
                  stb.fallback_events >= 1 && stb.draft_proposals == 0, "df2_bad fails closed with exact target parity");
            check(!ctx->runner->hidden_capture_enabled(), "P2-1 disabling last hidden companion turns capture OFF immediately");
            zwaan_spec_session_free(sb);
        }
        zwaan_context_free(ctx);
    }
    if (mod) { zwaan_model_free(mod); }
    if (eng) { zwaan_engine_free(eng); }
    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    test_controller_policies();
    test_session_c99_v2_abi();
    test_dflash2_chunked_multiturn_and_capture_cleanup();
    std::printf("RESULT test_zwaan_spec_controller (VERIFIED_SYNTHETIC): %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
