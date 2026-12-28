// Zwaan Track C2 Unit & Synthetic Verification: DFlash2Drafter (block-local conv + selector + DP).
// Status: VERIFIED_SYNTHETIC (CPU-only; no real Qwen3.8/Qwen4 DFlash2 checkpoint run locally).

#include "zwaan_spec_framework.h"
#include "zwaan_backend_loader.h"
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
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

struct DetRng {
    uint64_t s = 0xfeedfacecafebeefULL;
    float f32(float amp = 0.08f) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const float u = static_cast<float>((s * 2685821657736338717ULL) >> 40) / static_cast<float>(1ULL << 24);
        return (u * 2.0f - 1.0f) * amp;
    }
};

std::string write_dflash2_fixture(
        const std::string & dir,
        const std::string & tag,
        int64_t n_embd = 32,
        int64_t bsz = 4,
        int64_t cks = 2,
        int64_t cgs = 8,
        int64_t rank = 8,
        int64_t top_k = 4,
        bool include_selector = true,
        bool include_conv = true,
        bool with_d2t = false,
        bool softcap_post = false) {
    const std::string p = dir + "/dflash2_" + tag + ".gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_layer = 2, n_head = 4, n_kv = 2, hd = n_embd / n_head, n_ff = n_embd * 2;
    const int64_t n_vocab = 32, n_draft_vocab = with_d2t ? 16 : 32;
    const int64_t n_groups = n_embd / cgs;
    const int64_t proj_dim = 2 * cks * n_groups;
    const int32_t tl[2] = {0, 1};

    gguf_set_val_str(gc, "general.architecture", "dflash");
    gguf_set_val_u32(gc, "dflash.embedding_length", static_cast<uint32_t>(n_embd));
    gguf_set_val_u32(gc, "dflash.block_count", static_cast<uint32_t>(n_layer));
    gguf_set_val_u32(gc, "dflash.attention.head_count", static_cast<uint32_t>(n_head));
    gguf_set_val_u32(gc, "dflash.attention.head_count_kv", static_cast<uint32_t>(n_kv));
    gguf_set_val_u32(gc, "dflash.attention.key_length", static_cast<uint32_t>(hd));
    gguf_set_val_u32(gc, "dflash.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(gc, "dflash.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(gc, "dflash.block_size", static_cast<uint32_t>(bsz));
    gguf_set_val_u32(gc, "dflash.conv_kernel_size", static_cast<uint32_t>(cks));
    gguf_set_val_u32(gc, "dflash.conv_group_size", static_cast<uint32_t>(cgs));
    gguf_set_val_u32(gc, "dflash.selector_rank", static_cast<uint32_t>(rank));
    gguf_set_val_u32(gc, "dflash.selector_top_k", static_cast<uint32_t>(top_k));
    gguf_set_val_f32(gc, "dflash.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gc, "dflash.rope.freq_base", 10000.0f);
    gguf_set_val_f32(gc, "dflash.final_logit_softcapping", 30.0f);
    gguf_set_val_bool(gc, "dflash.selector_softcap_after_correction", softcap_post);
    gguf_set_arr_data(gc, "dflash.target_layers", GGUF_TYPE_INT32, tl, 2);

    ggml_context * tc = ggml_init({32ULL << 20, nullptr, false});
    DetRng rng;
    auto add_f = [&](const std::string & name, std::vector<int64_t> ne, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) { t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0]); }
        else if (ne.size() == 2) { t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]); }
        else { t = ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]); }
        ggml_set_name(t, name.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.f32(); }
        gguf_add_tensor(gc, t);
    };

    add_f("token_embd.weight", {n_embd, n_vocab});
    add_f("token_embd_norm.weight", {n_embd}, 1.0f, true);
    add_f("fc.weight", {n_embd * 2, n_embd});
    add_f("enc_output_norm.weight", {n_embd}, 1.0f, true);
    add_f("output_norm.weight", {n_embd}, 1.0f, true);
    add_f("output.weight", {n_embd, n_draft_vocab});
    if (with_d2t) {
        ggml_tensor * dt = ggml_new_tensor_1d(tc, GGML_TYPE_I64, n_draft_vocab);
        ggml_set_name(dt, "d2t");
        auto * p = static_cast<int64_t *>(dt->data);
        for (int64_t i = 0; i < n_draft_vocab; ++i) { p[i] = i * 2; }
        gguf_add_tensor(gc, dt);
    }
    if (include_selector) {
        add_f("selector_predecessor.weight", {rank, n_vocab});
        add_f("selector_successor.weight", {rank, n_vocab});
        add_f("selector_hidden.weight", {n_embd, rank});
    }
    for (int64_t i = 0; i < n_layer; ++i) {
        const std::string pf = "blk." + std::to_string(i) + ".";
        add_f(pf + "attn_norm.weight", {n_embd}, 1.0f, true);
        add_f(pf + "attn_q_norm.weight", {hd}, 1.0f, true);
        add_f(pf + "attn_k_norm.weight", {hd}, 1.0f, true);
        add_f(pf + "attn_q.weight", {n_embd, n_head * hd});
        add_f(pf + "attn_k.weight", {n_embd, n_kv * hd});
        add_f(pf + "attn_v.weight", {n_embd, n_kv * hd});
        add_f(pf + "attn_output.weight", {n_head * hd, n_embd});
        add_f(pf + "ffn_norm.weight", {n_embd}, 1.0f, true);
        add_f(pf + "ffn_gate.weight", {n_embd, n_ff});
        add_f(pf + "ffn_up.weight", {n_embd, n_ff});
        add_f(pf + "ffn_down.weight", {n_ff, n_embd});
        if (include_conv) {
            add_f(pf + "attn_conv_base", {n_embd, cks, 2}, 0.5f, true);
            add_f(pf + "attn_conv_proj.weight", {n_embd, proj_dim});
            add_f(pf + "ffn_conv_base", {n_embd, cks, 2}, 0.5f, true);
            add_f(pf + "ffn_conv_proj.weight", {n_embd, proj_dim});
        }
    }
    gguf_write_to_file(gc, p.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return p;
}

void test_dp_path_walk() {
    // 3 slots (p=0 unused, p=1 anchor->cand, p=2 prev_cand->cand), top_k=2.
    // Cand IDs: p=1 -> {10, 11}, p=2 -> {20, 21}.
    const float cand[6] = {0, 0, 10, 11, 20, 21};
    // Make path 10 -> 21 strictly highest (1.0 + 9.0 = 10.0) even though unary(11)=3.0 > unary(10)=1.0.
    const float scores[12] = {
        0, 0, 0, 0,
        1.0f, 3.0f, 1.0f, 3.0f,
        0.5f, 9.0f, 0.5f, 0.5f
    };
    auto path = dflash2_dp_path_walk(3, 2, cand, scores);
    check(path.size() == 2 && path[0] == 10 && path[1] == 21, "Viterbi DP selects globally optimal pairwise path");
}

void test_dflash2_load_and_run() {
    ensure_ggml_backends_loaded();
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_dflash2_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for dflash2");
    if (!dptr) { return; }
    const std::string dir(dptr);

    // Positive: standard DFlash2 + d2t + post-softcap.
    const std::string p_ok = write_dflash2_fixture(dir, "ok", 32, 4, 2, 8, 8, 4, true, true, false, false);
    const std::string p_d2t = write_dflash2_fixture(dir, "d2t", 32, 4, 2, 8, 8, 4, true, true, true, true);
    // Negative controls.
    const std::string p_nosel = write_dflash2_fixture(dir, "nosel", 32, 4, 2, 8, 8, 4, false, true);
    const std::string p_noconv = write_dflash2_fixture(dir, "noconv", 32, 4, 2, 8, 8, 4, true, false);
    const std::string p_badgrp = write_dflash2_fixture(dir, "badgrp", 32, 4, 2, 7, 8, 4, true, true);
    const std::string p_badlat = write_dflash2_fixture(dir, "badlat", 32, 4, 2, 8, 8, 6, true, true); // 6*7=42 > 32

    DFlash2Config cfg{};
    cfg.n_ctx = 64; cfg.n_seq_max = 1; cfg.n_threads = 2;
    std::unique_ptr<ISpecDrafter> d;
    std::string err;
    check(make_dflash2_drafter(p_nosel, cfg, nullptr, nullptr, d, err) == SpecStatus::Unsupported,
          "reject dflash missing selector_hidden.weight");
    // ctx_mix DFlash2 (real unsloth Qwen4 layout): rejected identically by inspect_dflash2_header and load.
    {
        const std::string p_ctxmix = dir + "/dflash2_ctxmix.gguf";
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
        gguf_write_to_file(gc, p_ctxmix.c_str(), false);
        ggml_free(tc);
        gguf_free(gc);

        std::unique_ptr<NativeGgufModel> gm;
        LoaderOptions lo{}; lo.map_tensors = false;
        check(NativeGgufModel::open(p_ctxmix, lo, gm).ok() && gm, "open ctx_mix fixture");
        DFlash2Info di{};
        std::string herr, lerr;
        const SpecStatus hst = inspect_dflash2_header(*gm, di, herr);
        const SpecStatus lst = make_dflash2_drafter(p_ctxmix, cfg, nullptr, nullptr, d, lerr);
        const std::string want_pref = "dflash2_ctx_mix_unsupported:";
        check(hst == SpecStatus::Unsupported && lst == SpecStatus::Unsupported &&
              herr == lerr && herr.rfind(want_pref, 0) == 0,
              "ctx_mix DFlash2 rejected identically by probe header and load");
    }
    check(make_dflash2_drafter(p_noconv, cfg, nullptr, nullptr, d, err) == SpecStatus::InvalidArgument,
          "reject DFlash2 missing conv tensors");
    // Probe header must also fail closed on missing required tensors (no false admission).
    {
        std::unique_ptr<NativeGgufModel> gm;
        LoaderOptions lo{}; lo.map_tensors = false;
        check(NativeGgufModel::open(p_noconv, lo, gm).ok() && gm, "open noconv fixture");
        DFlash2Info di{};
        std::string herr;
        check(inspect_dflash2_header(*gm, di, herr) == SpecStatus::InvalidArgument &&
              herr.find("missing DFlash2 tensor:") == 0,
              "inspect_dflash2_header rejects missing conv tensors identically to load");
    }
    check(make_dflash2_drafter(p_badgrp, cfg, nullptr, nullptr, d, err) == SpecStatus::InvalidArgument,
          "reject DFlash2 indivisible conv_group_size");
    check(make_dflash2_drafter(p_badlat, cfg, nullptr, nullptr, d, err) == SpecStatus::InvalidArgument,
          "reject DFlash2 lattice overflow top_k*(top_k+1) > n_embd");
    DFlash2Config tiny_cap = cfg; tiny_cap.max_draft_vram_bytes = 128;
    check(make_dflash2_drafter(p_ok, tiny_cap, nullptr, nullptr, d, err) == SpecStatus::AdmissionRejected,
          "reject DFlash2 exceeding admission cap");

    for (const auto & fp : {p_ok, p_d2t}) {
        check(make_dflash2_drafter(fp, cfg, nullptr, nullptr, d, err) == SpecStatus::Ok && d,
              "load DFlash2 fixture: " + err);
        if (!d) { continue; }
        check(d->capabilities().method == SpecMethodId::DFlash2 &&
              d->capabilities().has_pairwise_selector &&
              d->capabilities().parallel_block_size == 4,
              "DFlash2 capabilities populated");

        const int32_t pos[4] = {0, 1, 2, 3};
        const int32_t tok[4] = {1, 2, 3, 4};
        std::vector<float> hid(4 * 64, 0.1f);
        check(d->on_target_commit(0, tok, pos, 4, hid.data(), 64, err) == SpecStatus::Ok,
              "DFlash2 inject target features: " + err);

        std::vector<int32_t> draft1, draft2;
        check(d->propose(0, {1, 2, 3, 4}, 5, 4, 3, draft1, err) == SpecStatus::Ok && draft1.size() == 3,
              "DFlash2 propose block draft len=3: " + err);
        check(d->propose(0, {1, 2, 3, 4}, 5, 4, 3, draft2, err) == SpecStatus::Ok && draft1 == draft2,
              "DFlash2 deterministic repeated draft (does not mutate injected KV)");
        for (int32_t tid : draft1) {
            check(tid >= 0 && tid < 32, "DFlash2 draft token in vocab bounds");
        }
        check(d->pool_stats().pool_hits > 0, "DFlash2 reuses ZwaanBufferPool slots");
        check(d->rollback(0, 2, err) == SpecStatus::Ok, "DFlash2 rollback ok");
        d->reset_seq(0);
    }

    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    test_dp_path_walk();
    test_dflash2_load_and_run();
    std::printf("RESULT test_zwaan_spec_dflash2 (VERIFIED_SYNTHETIC): %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
