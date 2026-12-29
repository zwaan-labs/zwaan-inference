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

} // namespace

int main() {
    test_controller_policies();
    test_session_c99_v2_abi();
    std::printf("RESULT test_zwaan_spec_controller (VERIFIED_SYNTHETIC): %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
