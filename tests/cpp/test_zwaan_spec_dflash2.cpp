// Zwaan Track C2 Unit & Synthetic Verification: DFlash2Drafter (block-local conv + selector + DP).
// Status: VERIFIED_SYNTHETIC (CPU-only; no real Qwen3.8/Qwen4 DFlash2 checkpoint run locally).

#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include "zwaan_native_abi_internal.h"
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
        bool softcap_post = false,
        bool use_underscore_enc_norm = false,
        int32_t mask_token_id = 3,
        bool include_mask_token = true,
        bool causal = true,
        int32_t sliding_window = 0,
        bool with_mrope_sections = false,
        int32_t target_layer0 = 0,
        int32_t target_layer1 = 1,
        int64_t n_vocab_override = 32,
        bool own_tok_embd = true) {
    const std::string p = dir + "/dflash2_" + tag + ".gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_layer = 2, n_head = 4, n_kv = 2, hd = n_embd / n_head, n_ff = n_embd * 2;
    const int64_t n_vocab = n_vocab_override, n_draft_vocab = with_d2t ? 16 : n_vocab_override;
    const int64_t n_groups = n_embd / cgs;
    const int64_t proj_dim = 2 * cks * n_groups;
    const int32_t tl[2] = {target_layer0, target_layer1};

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
    gguf_set_val_bool(gc, "dflash.attention.causal", causal);
    if (sliding_window > 0) {
        gguf_set_val_u32(gc, "dflash.attention.sliding_window", static_cast<uint32_t>(sliding_window));
    }
    if (with_mrope_sections) {
        const int32_t rsec[4] = {static_cast<int32_t>(hd / 2), 0, 0, 0};
        gguf_set_arr_data(gc, "dflash.rope.dimension_sections", GGUF_TYPE_INT32, rsec, 4);
    }
    if (include_mask_token) {
        gguf_set_val_i32(gc, "tokenizer.ggml.mask_token_id", mask_token_id);
    }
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

    if (own_tok_embd) {
        add_f("token_embd.weight", {n_embd, n_vocab});
        add_f("output.weight", {n_embd, n_draft_vocab});
    }
    add_f("token_embd_norm.weight", {n_embd}, 1.0f, true);
    add_f("fc.weight", {n_embd * 2, n_embd});
    add_f(use_underscore_enc_norm ? "enc_output_norm.weight" : "enc.output_norm.weight", {n_embd}, 1.0f, true);
    add_f("output_norm.weight", {n_embd}, 1.0f, true);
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

    // Positive: standard DFlash2 + d2t + post-softcap + non-causal/SWA/mrope.
    const std::string p_ok = write_dflash2_fixture(dir, "ok", 32, 4, 2, 8, 8, 4, true, true, false, false);
    const std::string p_d2t = write_dflash2_fixture(dir, "d2t", 32, 4, 2, 8, 8, 4, true, true, true, true);
    const std::string p_nc = write_dflash2_fixture(dir, "nc_swa", 32, 4, 2, 8, 8, 4, true, true, false, false, false, 7, true, false, 2, true);
    // Negative controls.
    const std::string p_nosel = write_dflash2_fixture(dir, "nosel", 32, 4, 2, 8, 8, 4, false, true);
    const std::string p_noconv = write_dflash2_fixture(dir, "noconv", 32, 4, 2, 8, 8, 4, true, false);
    const std::string p_badgrp = write_dflash2_fixture(dir, "badgrp", 32, 4, 2, 7, 8, 4, true, true);
    const std::string p_badlat = write_dflash2_fixture(dir, "badlat", 32, 4, 2, 8, 8, 6, true, true); // 6*7=42 > 32
    const std::string p_badnorm = write_dflash2_fixture(dir, "badnorm", 32, 4, 2, 8, 8, 4, true, true, false, false, true);
    const std::string p_nomask = write_dflash2_fixture(dir, "nomask", 32, 4, 2, 8, 8, 4, true, true, false, false, false, 0, false);
    const std::string p_oobmask = write_dflash2_fixture(dir, "oobmask", 32, 4, 2, 8, 8, 4, true, true, false, false, false, 99, true);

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
    check(make_dflash2_drafter(p_badnorm, cfg, nullptr, nullptr, d, err) == SpecStatus::InvalidArgument &&
          err.find("enc.output_norm.weight") != std::string::npos,
          "reject legacy underscore enc_output_norm.weight typo");
    check(make_dflash2_drafter(p_nomask, cfg, nullptr, nullptr, d, err) == SpecStatus::InvalidArgument &&
          err.find("mask_token_id") != std::string::npos,
          "reject DFlash2 missing tokenizer.ggml.mask_token_id");
    check(make_dflash2_drafter(p_oobmask, cfg, nullptr, nullptr, d, err) == SpecStatus::InvalidArgument &&
          err.find("mask_token_id") != std::string::npos,
          "reject DFlash2 OOB tokenizer.ggml.mask_token_id");
    DFlash2Config tiny_cap = cfg; tiny_cap.max_draft_vram_bytes = 128;
    check(make_dflash2_drafter(p_ok, tiny_cap, nullptr, nullptr, d, err) == SpecStatus::AdmissionRejected,
          "reject DFlash2 exceeding admission cap");

    for (const auto & fp : {p_ok, p_d2t, p_nc}) {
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

void test_safe_tensor_and_backend_helpers() {
    using namespace zwaan::native::spec::detail;
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_be != nullptr, "init cpu backend for helper tests");
    if (!cpu_be) { return; }

    // CPU-only environment selects CPU cleanly (zero VRAM impact); GPU env picks GPU when unset.
    const bool has_gpu = (ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr);
    ggml_backend_dev_t sel_dev = nullptr;
    ggml_backend_t sel_be = nullptr;
    bool on_gpu = true, owns_be = true;
    const bool picked_gpu = select_draft_backend(
        1024, 1024, 1024, 0, 2, cpu_dev, cpu_be, sel_dev, sel_be, on_gpu, owns_be);
    if (!has_gpu) {
        check(!picked_gpu && !on_gpu && !owns_be && sel_be == cpu_be,
              "select_draft_backend falls back cleanly to CPU when no GPU available");
    } else {
        check(picked_gpu && on_gpu && sel_be != nullptr,
              "select_draft_backend picks GPU when available and ZWAAN_DRAFT_NGL unset");
        if (owns_be && sel_be && sel_be != cpu_be) {
            ggml_backend_free(sel_be);
        }
    }

    // ZWAAN_DRAFT_NGL=0 forces CPU selection deterministically even when a GPU is present.
    {
        const char * prev = std::getenv("ZWAAN_DRAFT_NGL");
        const std::string saved = prev ? prev : "";
        const bool had_prev = (prev != nullptr);
        setenv("ZWAAN_DRAFT_NGL", "0", 1);
        on_gpu = true; owns_be = true; sel_dev = nullptr; sel_be = nullptr;
        const bool forced_gpu = select_draft_backend(
            1024, 1024, 1024, 0, 2, cpu_dev, cpu_be, sel_dev, sel_be, on_gpu, owns_be);
        if (had_prev) { setenv("ZWAAN_DRAFT_NGL", saved.c_str(), 1); }
        else { unsetenv("ZWAAN_DRAFT_NGL"); }
        check(!forced_gpu && !on_gpu && !owns_be && sel_be == cpu_be,
              "ZWAAN_DRAFT_NGL=0 forces select_draft_backend to CPU");
    }

    ggml_context * ctx = ggml_init({ggml_tensor_overhead() * 16u + 4096u, nullptr, true});
    ggml_tensor * unalloc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 8);
    ggml_tensor * emb_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 8);
    ggml_tensor * emb_q80 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, 32, 8);
    ggml_tensor * out_f32 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 6);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu_be);
    // Keep unalloc explicitly unbacked to verify fail-closed null check.
    unalloc->buffer = nullptr;
    unalloc->data = nullptr;
    check(buf != nullptr, "alloc cpu buffer for helper tests");
    if (buf) {
        std::vector<float> rows(32 * 8);
        for (size_t i = 0; i < rows.size(); ++i) { rows[i] = static_cast<float>(i) * 0.05f - 2.0f; }
        ggml_backend_tensor_set(emb_f32, rows.data(), 0, rows.size() * sizeof(float));

        const ggml_type_traits * qtr = ggml_get_type_traits(GGML_TYPE_Q8_0);
        std::vector<uint8_t> qbuf(ggml_nbytes(emb_q80));
        qtr->from_float_ref(rows.data(), qbuf.data(), 32 * 8);
        ggml_backend_tensor_set(emb_q80, qbuf.data(), 0, qbuf.size());

        std::vector<float> wout(32 * 6);
        for (size_t i = 0; i < wout.size(); ++i) { wout[i] = std::sin(static_cast<float>(i) * 0.13f); }
        ggml_backend_tensor_set(out_f32, wout.data(), 0, wout.size() * sizeof(float));

        check(tensor_on_host(emb_f32) && tensor_matches_backend(emb_f32, cpu_be),
              "host tensor backend predicates true for CPU buffer");

        std::vector<float> out_r;
        std::string err;
        const int32_t ids[2] = {2, 5};
        check(!read_tok_embd_rows(nullptr, ids, 2, 32, out_r, err), "reject null embd tensor");
        check(!read_tok_embd_rows(unalloc, ids, 2, 32, out_r, err), "reject unallocated embd tensor");
        check(!read_tok_embd_rows(emb_f32, ids, 2, 16, out_r, err), "reject embd width mismatch");
        const int32_t bad_neg[1] = {-1};
        const int32_t bad_oob[1] = {8};
        check(!read_tok_embd_rows(emb_f32, bad_neg, 1, 32, out_r, err), "reject negative token ID");
        check(!read_tok_embd_rows(emb_f32, bad_oob, 1, 32, out_r, err), "reject OOB token ID");

        check(read_tok_embd_rows(emb_f32, ids, 2, 32, out_r, err) && out_r.size() == 64 &&
              std::fabs(out_r[0] - rows[2 * 32]) < 1e-6f &&
              std::fabs(out_r[32 + 7] - rows[5 * 32 + 7]) < 1e-6f,
              "read_tok_embd_rows matches F32 rows verbatim");

        std::vector<float> q_out;
        check(read_tok_embd_rows(emb_q80, ids, 2, 32, q_out, err) && q_out.size() == 64 &&
              std::fabs(q_out[0] - rows[2 * 32]) < 0.05f &&
              std::fabs(q_out[32 + 7] - rows[5 * 32 + 7]) < 0.05f,
              "read_tok_embd_rows dequantizes Q8_0 rows accurately");

        std::vector<float> rn(3 * 32, 0.0f);
        for (size_t i = 0; i < rn.size(); ++i) { rn[i] = std::cos(static_cast<float>(i) * 0.07f); }
        std::vector<float> lg(3 * 6, 0.0f);
        ZwaanBufferPool pool(0);
        check(!project_external_output(out_f32, rn.data(), 16, 3, lg.data(), cpu_be, nullptr, &pool, err),
              "project_external_output rejects width mismatch");
        check(project_external_output(out_f32, rn.data(), 32, 3, lg.data(), cpu_be, nullptr, &pool, err),
              "project_external_output succeeds on host tensor: " + err);
        float max_diff = 0.0f;
        for (size_t t = 0; t < 3; ++t) {
            for (size_t v = 0; v < 6; ++v) {
                float ref = 0.0f;
                for (size_t d = 0; d < 32; ++d) { ref += wout[v * 32 + d] * rn[t * 32 + d]; }
                max_diff = std::max(max_diff, std::fabs(lg[t * 6 + v] - ref));
            }
        }
        check(max_diff < 1e-4f, "project_external_output matches reference matmul");
        pool.destroy_all();
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    ggml_backend_free(cpu_be);
}

void test_gemma4_shared_kv_provider() {
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_g4_skv_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for gemma4 shared kv test");
    if (!dptr) { return; }
    const std::string dir(dptr);
    const std::string p = dir + "/g4_shared_kv.gguf";
    const int64_t ne = 16, ntgt = 32, nv = 24;
    gguf_context * gc = gguf_init_empty();
    gguf_set_val_str(gc, "general.architecture", "gemma4-assistant");
    gguf_set_val_u32(gc, "gemma4-assistant.block_count", 2);
    gguf_set_val_u32(gc, "gemma4-assistant.embedding_length", ne);
    gguf_set_val_u32(gc, "gemma4-assistant.embedding_length_out", ntgt);
    gguf_set_val_u32(gc, "gemma4-assistant.feed_forward_length", ne * 2);
    gguf_set_val_u32(gc, "gemma4-assistant.vocab_size", nv);
    gguf_set_val_u32(gc, "gemma4-assistant.attention.head_count", 2);
    gguf_set_val_u32(gc, "gemma4-assistant.attention.head_count_kv", 1);
    gguf_set_val_u32(gc, "gemma4-assistant.attention.key_length", 16);
    gguf_set_val_u32(gc, "gemma4-assistant.attention.key_length_swa", 8);
    gguf_set_val_u32(gc, "gemma4-assistant.attention.sliding_window", 4);
    const int32_t swa[2] = {1, 0};
    gguf_set_arr_data(gc, "gemma4-assistant.attention.sliding_window_pattern", GGUF_TYPE_INT32, swa, 2);
    gguf_set_val_f32(gc, "gemma4-assistant.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gc, "gemma4-assistant.rope.freq_base", 10000.0f);
    gguf_set_val_f32(gc, "gemma4-assistant.rope.freq_base_swa", 1000.0f);
    ggml_context * tc = ggml_init({8ULL << 20, nullptr, false});
    DetRng rng;
    auto add_f = [&](const std::string & nm, std::vector<int64_t> sh, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1]);
        ggml_set_name(t, nm.c_str());
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = is_fill ? fill : rng.f32(); }
        gguf_add_tensor(gc, t);
    };
    add_f("token_embd.weight", {ne, nv});
    add_f("output_norm.weight", {ne}, 1.0f, true);
    add_f("rope_freqs.weight", {8}, 1.0f, true);
    add_f("nextn.pre_projection.weight", {ntgt * 2, ne});
    add_f("nextn.post_projection.weight", {ne, ntgt});
    for (int i = 0; i < 2; ++i) {
        const int64_t lhd = (i == 0) ? 8 : 16;
        const std::string pf = "blk." + std::to_string(i) + ".";
        add_f(pf + "attn_norm.weight", {ne}, 1.0f, true);
        add_f(pf + "attn_q.weight", {ne, lhd * 2});
        add_f(pf + "attn_q_norm.weight", {lhd}, 1.0f, true);
        add_f(pf + "post_attention_norm.weight", {ne}, 1.0f, true);
        add_f(pf + "attn_output.weight", {lhd * 2, ne});
        add_f(pf + "ffn_norm.weight", {ne}, 1.0f, true);
        add_f(pf + "ffn_gate.weight", {ne, ne * 2});
        add_f(pf + "ffn_up.weight", {ne, ne * 2});
        add_f(pf + "ffn_down.weight", {ne * 2, ne});
        add_f(pf + "post_ffw_norm.weight", {ne}, 1.0f, true);
        add_f(pf + "layer_output_scale.weight", {1}, 1.0f, true);
    }
    gguf_write_to_file(gc, p.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);

    ggml_context * ect = ggml_init({ggml_tensor_overhead() * 4u + 4096u, nullptr, false});
    ggml_tensor * tgt_emb = ggml_new_tensor_2d(ect, GGML_TYPE_F32, ntgt, nv);
    {
        float * d = static_cast<float *>(tgt_emb->data);
        for (int64_t i = 0; i < ggml_nelements(tgt_emb); ++i) { d[i] = rng.f32(); }
    }
    SpecConfig cfg{}; cfg.n_ctx = 32; cfg.n_seq_max = 1; cfg.n_threads = 2;
    std::unique_ptr<SpecDraftRunner> sr;
    std::string err;
    check(SpecDraftRunner::load(p, cfg, tgt_emb, nullptr, sr, err) == SpecStatus::Ok && sr,
          "load hetero head_dim shared-KV gemma4-assistant: " + err);
    if (sr) {
        check(sr->info().layer_head_dims.size() == 2 && sr->info().layer_head_dims[0] == 8 && sr->info().layer_head_dims[1] == 16,
              "gemma4-assistant reports hetero per-layer head_dims [8, 16]");
        const int32_t tok = 1, pos = 0;
        std::vector<float> inp_h(ntgt, 0.1f), lg(nv, 0.0f), hn(ntgt, 0.0f);
        check(sr->draft_step(0, &tok, &pos, 1, inp_h.data(), inp_h.size(), lg.data(), lg.size(), hn.data(), hn.size(), err, nullptr) == SpecStatus::Unsupported,
              "gemma4-assistant fails closed without SharedKvProvider when wk/wv absent");
        struct MockKv { std::vector<float> k0, v0, k1, v1; } mk;
        mk.k0.assign(8, 0.1f); mk.v0.assign(8, 0.2f);
        mk.k1.assign(16, 0.1f); mk.v1.assign(16, 0.2f);
        SharedKvProvider prov{};
        prov.user = &mk;
        prov.fn = [](void * u, int32_t il, SharedKvLayerView & out) -> bool {
            auto * m = static_cast<MockKv *>(u);
            out.n_kv_total = 1; out.n_head_kv = 1;
            if (il == 0) { out.k = m->k0.data(); out.v = m->v0.data(); out.head_dim = 8; return true; }
            if (il == 1) { out.k = m->k1.data(); out.v = m->v1.data(); out.head_dim = 16; return true; }
            return false;
        };
        check(sr->draft_step(0, &tok, &pos, 1, inp_h.data(), inp_h.size(), lg.data(), lg.size(), hn.data(), hn.size(), err, &prov) == SpecStatus::Ok &&
              spec::detail::check_finite(lg.data(), lg.size()) && spec::detail::check_finite(hn.data(), hn.size()),
              "gemma4-assistant succeeds with mock SharedKvProvider: " + err);
    }
    ggml_free(ect);
    std::filesystem::remove_all(dir);
}

void test_yarn_attn_factor_parity_and_mask_bounds() {
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_yarn_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for yarn parity test");
    if (!dptr) { return; }
    const std::string dir(dptr);

    auto make_e3_yarn = [&](const std::string & tag, float factor, float ext, float log_mul, float raw_yaf, float base_af, uint32_t rdim = 0) {
        const std::string p = dir + "/" + tag + ".gguf";
        const int64_t ne = 16, nv = 16;
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", "eagle3");
        gguf_set_val_u32(gc, "eagle3.block_count", 1);
        gguf_set_val_u32(gc, "eagle3.embedding_length", ne);
        gguf_set_val_u32(gc, "eagle3.target_hidden_size", ne);
        gguf_set_val_u32(gc, "eagle3.feed_forward_length", ne * 2);
        gguf_set_val_u32(gc, "eagle3.context_length", 128);
        gguf_set_val_u32(gc, "eagle3.vocab_size", nv);
        gguf_set_val_u32(gc, "eagle3.attention.head_count", 2);
        gguf_set_val_u32(gc, "eagle3.attention.head_count_kv", 2);
        if (rdim > 0) { gguf_set_val_u32(gc, "eagle3.rope.dimension_count", rdim); }
        gguf_set_val_str(gc, "eagle3.rope.scaling.type", "yarn");
        gguf_set_val_f32(gc, "eagle3.rope.scaling.factor", factor);
        gguf_set_val_f32(gc, "eagle3.rope.scaling.yarn_ext_factor", ext);
        gguf_set_val_f32(gc, "eagle3.rope.scaling.yarn_log_multiplier", log_mul);
        if (raw_yaf >= 0.0f) { gguf_set_val_f32(gc, "eagle3.rope.scaling.yarn_attn_factor", raw_yaf); }
        gguf_set_val_f32(gc, "eagle3.rope.scaling.attn_factor", base_af);
        const int32_t el[3] = {0, 1, 2};
        gguf_set_arr_data(gc, "eagle3.target_layers", GGUF_TYPE_INT32, el, 3);
        ggml_context * tc = ggml_init({4ULL << 20, nullptr, false});
        auto af = [&](const char * nm, std::vector<int64_t> sh) {
            ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                                               : ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1]);
            ggml_set_name(t, nm);
            std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), 0.05f);
            gguf_add_tensor(gc, t);
        };
        af("fc.weight", {ne * 3, ne}); af("output_norm.weight", {ne});
        af("token_embd.weight", {ne, nv}); af("output.weight", {ne, nv});
        af("blk.0.attn_norm.weight", {ne}); af("blk.0.attn_norm_2.weight", {ne});
        af("blk.0.attn_q.weight", {ne * 2, ne}); af("blk.0.attn_k.weight", {ne * 2, ne});
        af("blk.0.attn_v.weight", {ne * 2, ne}); af("blk.0.attn_output.weight", {ne, ne});
        af("blk.0.ffn_norm.weight", {ne}); af("blk.0.ffn_gate.weight", {ne, ne * 2});
        af("blk.0.ffn_up.weight", {ne, ne * 2}); af("blk.0.ffn_down.weight", {ne * 2, ne});
        gguf_write_to_file(gc, p.c_str(), false);
        ggml_free(tc); gguf_free(gc);
        return p;
    };

    SpecConfig cfg{}; cfg.n_ctx = 32; cfg.n_seq_max = 1; cfg.n_threads = 2;
    std::unique_ptr<SpecDraftRunner> sr; std::string err;
    const float inv_ggml_m = 1.0f / (1.0f + 0.1f * std::log(32.0f));
    // Case 1: factor=32, ext=1.0, log_mul=1.0, base_af=1.0 -> cancels ggml_rope_ext's internal multiplier to 1.0x.
    check(SpecDraftRunner::load(make_e3_yarn("y1", 32.0f, 1.0f, 1.0f, -1.0f, 1.0f), cfg, nullptr, nullptr, sr, err) == SpecStatus::Ok &&
          sr && std::fabs(sr->info().rope_attn_factor - inv_ggml_m) < 1e-5f && sr->info().rope_n_ctx_orig == 128,
          "YaRN ext=1 log_mul=1 cancels ggml_rope_ext internal scale and falls back orig_ctx");
    // Case 2: factor=32, ext=1.0, log_mul=0.0, base_af=1.0 -> net multiplier 1.0.
    check(SpecDraftRunner::load(make_e3_yarn("y2", 32.0f, 1.0f, 0.0f, -1.0f, 1.0f), cfg, nullptr, nullptr, sr, err) == SpecStatus::Ok &&
          sr && std::fabs(sr->info().rope_attn_factor - 1.0f) < 1e-5f,
          "YaRN ext=1 log_mul=0 yields rope_attn_factor=1.0");
    // Case 3: ext=0.0 uses yarn_attn_factor * base_af without cancellation.
    check(SpecDraftRunner::load(make_e3_yarn("y3", 32.0f, 0.0f, 1.0f, 0.75f, 2.0f), cfg, nullptr, nullptr, sr, err) == SpecStatus::Ok &&
          sr && std::fabs(sr->info().rope_attn_factor - 1.5f) < 1e-5f,
          "YaRN ext=0 applies yarn_attn_factor * attn_factor directly");
    // Odd rope.dimension_count rejected.
    check(SpecDraftRunner::load(make_e3_yarn("y_odd", 32.0f, 1.0f, 0.0f, -1.0f, 1.0f, 5u), cfg, nullptr, nullptr, sr, err) == SpecStatus::InvalidArgument,
          "reject odd draft rope.dimension_count");

    // DFlash2 mask_token_id > INT32_MAX rejected directly by inspect_dflash2_header.
    const std::string p_bigm = write_dflash2_fixture(dir, "bigmask", 32, 4, 2, 8, 8, 4);
    {
        // Rewrite mask_token_id > INT32_MAX in a minimal header-only fixture.
        const std::string pm = dir + "/df_bigmask_u32.gguf";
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
        const int32_t tl[2] = {0, 1};
        gguf_set_arr_data(gc, "dflash.target_layers", GGUF_TYPE_INT32, tl, 2);
        gguf_set_val_u32(gc, "tokenizer.ggml.mask_token_id", 0x80000001u);
        ggml_context * tc = ggml_init({4ULL << 20, nullptr, false});
        auto af = [&](const std::string & nm, std::vector<int64_t> sh) {
            ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                            : (sh.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1])
                                               : ggml_new_tensor_3d(tc, GGML_TYPE_F32, sh[0], sh[1], sh[2]);
            ggml_set_name(t, nm.c_str());
            std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), 0.1f);
            gguf_add_tensor(gc, t);
        };
        for (const char * nm : {"fc.weight", "enc.output_norm.weight", "output_norm.weight",
                                "selector_predecessor.weight", "selector_successor.weight", "selector_hidden.weight"}) {
            af(nm, {32});
        }
        for (const char * nm : {"attn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                "attn_q.weight", "attn_k.weight", "attn_output.weight",
                                "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                                "attn_conv_base", "attn_conv_proj.weight", "ffn_conv_base", "ffn_conv_proj.weight"}) {
            af(std::string("blk.0.") + nm, {32});
        }
        gguf_write_to_file(gc, pm.c_str(), false);
        ggml_free(tc); gguf_free(gc);
        std::unique_ptr<NativeGgufModel> gm; LoaderOptions lo{}; lo.map_tensors = false;
        DFlash2Info di{};
        check(NativeGgufModel::open(pm, lo, gm).ok() && gm &&
              inspect_dflash2_header(*gm, di, err) == SpecStatus::InvalidArgument &&
              err.find("INT32") != std::string::npos,
              "inspect_dflash2_header rejects mask_token_id > INT32_MAX");
    }
    (void)p_bigm;
    std::filesystem::remove_all(dir);
}

void test_dflash2_layer_inp_and_fail_closed() {
    ensure_ggml_backends_loaded();
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_df2_e2e_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for dflash2 e2e");
    if (!dptr) { return; }
    const std::string dir(dptr);

    // 1. Tap mapping & DFlash2 KV/n_ctx guards.
    {
        const std::string p_map = write_dflash2_fixture(dir, "tap01", 32, 4, 2, 8, 8, 4, true, true, false, false, false, 3, true, true, 0, false, 0, 1);
        DFlash2Config dcfg{}; dcfg.n_ctx = 8; dcfg.n_seq_max = 1; dcfg.n_threads = 2;
        std::unique_ptr<ISpecDrafter> d; std::string err;
        check(make_dflash2_drafter(p_map, dcfg, nullptr, nullptr, d, err) == SpecStatus::Ok && d, "load tap01 dflash2");
        if (d) {
            const auto & taps = d->capabilities().tap_layer_ids;
            check(taps.size() == 2 && taps[0] == -4 && taps[1] == 0, "DFlash2 target_layers={0,1} maps to {-4,0}");
            std::vector<int32_t> draft;
            check(d->propose(0, {}, 1, 2, 3, draft, err) == SpecStatus::Unsupported && draft.empty(),
                  "DFlash2 propose fails closed when KV missing for cur_pos>0");
            check(d->propose(0, {}, 1, 6, 3, draft, err) == SpecStatus::Ok && draft.empty(),
                  "DFlash2 propose returns empty Ok when cur_pos+bsz > n_ctx");
            std::vector<float> hh(2 * 32 * 2, 0.1f);
            const int32_t t2[2] = {1, 2}, p_nc[2] = {0, 2}, p_gap[2] = {2, 3};
            check(d->on_target_commit(0, t2, p_nc, 2, hh.data(), 64, err) == SpecStatus::InvalidArgument,
                  "DFlash2 rejects non-contiguous positions in on_target_commit");
            check(d->on_target_commit(0, t2, p_gap, 2, hh.data(), 64, err) == SpecStatus::Unsupported &&
                  d->propose(0, {}, 1, 4, 3, draft, err) == SpecStatus::Unsupported && draft.empty(),
                  "DFlash2 rejects position gap and blocks zero-filled prefix KV");
        }
    }

    // 2. Build minimal synthetic LFM3 (z10f_hybrid) target matching test_zwaan_arch_dsub4_internal.cpp.
    const std::string p_lfm = dir + "/lfm3_target.gguf";
    {
        const int64_t n_layers = 3, n_embd = 32, n_ff = 64, n_vocab = 24, nh = 4, hkv = 2, hd = 8, lc = 3;
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", "lfm3");
        gguf_set_val_u32(gc, "lfm3.block_count", n_layers);
        gguf_set_val_u32(gc, "lfm3.embedding_length", n_embd);
        gguf_set_val_u32(gc, "lfm3.context_length", 64);
        gguf_set_val_u32(gc, "lfm3.feed_forward_length", n_ff);
        gguf_set_val_u32(gc, "lfm3.attention.head_count", nh);
        const uint32_t hkv_a[3] = {0, static_cast<uint32_t>(hkv), static_cast<uint32_t>(hkv)};
        const uint32_t swa_a[3] = {0, 1, 0};
        gguf_set_arr_data(gc, "lfm3.attention.head_count_kv", GGUF_TYPE_UINT32, hkv_a, 3);
        gguf_set_val_u32(gc, "lfm3.attention.key_length", hd);
        gguf_set_val_u32(gc, "lfm3.attention.value_length", hd);
        gguf_set_val_u32(gc, "lfm3.rope.dimension_count", hd);
        gguf_set_val_f32(gc, "lfm3.rope.freq_base", 10000.0f);
        gguf_set_val_f32(gc, "lfm3.rope.freq_base_swa", 1000.0f);
        gguf_set_val_f32(gc, "lfm3.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gc, "lfm3.shortconv.l_cache", lc);
        gguf_set_val_u32(gc, "lfm3.attention.sliding_window", 4);
        gguf_set_arr_data(gc, "lfm3.attention.sliding_window_pattern", GGUF_TYPE_UINT32, swa_a, 3);
        gguf_set_val_u32(gc, "lfm3.vocab_size", n_vocab);
        std::vector<std::string> toks;
        std::vector<const char *> ptrs;
        for (int64_t i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
        for (const auto & tk : toks) { ptrs.push_back(tk.c_str()); }
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "default");
        const char * dm[] = {"t0 t1"};
        gguf_set_arr_str(gc, "tokenizer.ggml.merges", dm, 1);
        std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
        std::vector<int32_t> tt(static_cast<size_t>(n_vocab), 1);
        gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt.data(), tt.size());
        gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
        gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
        ggml_context * tc = ggml_init({16ULL << 20, nullptr, false});
        DetRng rng;
        auto add_t = [&](const std::string & nm, std::vector<int64_t> sh, bool ones = false) {
            ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                                               : ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1]);
            ggml_set_name(t, nm.c_str());
            auto * d = static_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = ones ? 1.0f : rng.f32(0.12f); }
            gguf_add_tensor(gc, t);
        };
        add_t("token_embd.weight", {n_embd, n_vocab});
        add_t("output_norm.weight", {n_embd}, true);
        for (int64_t il = 0; il < n_layers; ++il) {
            const std::string p = "blk." + std::to_string(il) + ".";
            add_t(p + "attn_norm.weight", {n_embd}, true);
            add_t(p + "ffn_norm.weight", {n_embd}, true);
            add_t(p + "post_attention_norm.weight", {n_embd}, true);
            add_t(p + "post_ffw_norm.weight", {n_embd}, true);
            add_t(p + "ffn_gate.weight", {n_embd, n_ff});
            add_t(p + "ffn_up.weight", {n_embd, n_ff});
            add_t(p + "ffn_down.weight", {n_ff, n_embd});
            if (il == 0) {
                add_t(p + "shortconv.conv.weight", {lc, n_embd});
                add_t(p + "shortconv.in_proj.weight", {n_embd, 3 * n_embd});
                add_t(p + "shortconv.out_proj.weight", {n_embd, n_embd});
            } else {
                add_t(p + "attn_q.weight", {n_embd, nh * hd});
                add_t(p + "attn_k.weight", {n_embd, hkv * hd});
                add_t(p + "attn_v.weight", {n_embd, hkv * hd});
                add_t(p + "attn_output.weight", {nh * hd, n_embd});
                add_t(p + "attn_q_norm.weight", {hd}, true);
                add_t(p + "attn_k_norm.weight", {hd}, true);
                add_t(p + "attn_gate.weight", {n_embd, nh});
                if (il == 2) { add_t(p + "rope_freqs.weight", {hd / 2}, true); }
            }
        }
        gguf_write_to_file(gc, p_lfm.c_str(), false);
        ggml_free(tc); gguf_free(gc);
    }

    const std::string p_df_ok = write_dflash2_fixture(dir, "lfm_ok", 32, 4, 2, 8, 8, 4, true, true, false, false, false, 3, true, true, 0, false, 1, 2, 24, false);
    const std::string p_df_bad = write_dflash2_fixture(dir, "lfm_bad", 32, 4, 2, 8, 8, 4, true, true, false, false, false, 3, true, true, 0, false, 0, 99, 24, false);

    auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    zwaan_model_t * mdl = nullptr;
    zwaan_context_t * ctx = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng, "lfm3 engine create");
    auto mp = zwaan_model_default_params(); mp.n_gpu_layers = 0; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
    check(zwaan_model_load(eng, p_lfm.c_str(), &mp, &mdl) == ZWAAN_STATUS_OK && mdl, "lfm3 model load");
    auto cp = zwaan_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2; cp.kv_offload = false; cp.flash_attn = false;
    cp.kv_type_k = ZWAAN_KV_DTYPE_F32; cp.kv_type_v = ZWAAN_KV_DTYPE_F32;
    check(zwaan_context_create(mdl, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "lfm3 ctx create");

    if (ctx) {
        const zwaan_token_t pr[4] = {1, 2, 3, 4};
        std::vector<zwaan_token_t> o_off(6), o_df1(6), o_df2(6), o_fb(6);
        size_t g_off = 0, g_df1 = 0, g_df2 = 0, g_fb = 0;
        std::string err;

        zwaan_spec_session_params_t sp{};
        sp.struct_size = sizeof(sp);
        sp.abi_version = ZWAAN_SPEC_SESSION_ABI_VERSION;
        sp.mode = ZWAAN_SPEC_MODE_OFF;
        sp.max_draft_tokens = 3; sp.n_ctx = 64; sp.n_seq_max = 1; sp.n_threads = 2;

        // Verify non-aliased multi-layer hidden capture on z10f_hybrid (lfm3) after runner creation.
        ctx->runner->set_hidden_capture_layers({-4, 0, 1});
        check(zwaan_eval_prefill(ctx, 0, pr, 4, 0, true) == ZWAAN_STATUS_OK, "lfm3 prefill capture ON");
        int32_t ne_m4 = 0, nt_m4 = 0, ne_0 = 0, nt_0 = 0, ne_1 = 0, nt_1 = 0;
        const float * hm4 = ctx->runner->captured_hidden(-4, ne_m4, nt_m4);
        const float * h0  = ctx->runner->captured_hidden(0, ne_0, nt_0);
        const float * h1  = ctx->runner->captured_hidden(1, ne_1, nt_1);
        auto diff_vec = [](const float * a, const float * b, size_t n) {
            if (!a || !b) { return false; }
            for (size_t i = 0; i < n; ++i) { if (std::fabs(a[i] - b[i]) > 1e-5f) { return true; } }
            return false;
        };
        check(hm4 && ne_m4 == 32 && nt_m4 == 4 && spec::detail::check_finite(hm4, 128), "lfm3 captured InputEmbd (-4) valid");
        check(h0  && ne_0  == 32 && nt_0  == 4 && spec::detail::check_finite(h0,  128), "lfm3 captured l_out-0 valid");
        check(h1  && ne_1  == 32 && nt_1  == 4 && spec::detail::check_finite(h1,  128), "lfm3 captured l_out-1 valid");
        check(diff_vec(hm4, h0, 128) && diff_vec(h0, h1, 128) && diff_vec(hm4, h1, 128), "lfm3 multi-layer captures pairwise distinct");
        ctx->runner->set_hidden_capture_layers({});
        zwaan_context_reset(ctx);

        std::unique_ptr<SpecSession> s_off;
        check(SpecSession::create(ctx, nullptr, sp, s_off, err) == SpecStatus::Ok && s_off, "lfm3 OFF session");
        check(s_off->generate(0, pr, 4, 6, nullptr, 0, o_off.data(), o_off.size(), &g_off, nullptr, err) == ZWAAN_STATUS_OK && g_off == 6,
              "lfm3 OFF generate");
        s_off.reset();

        // FORCE DFlash2 on synthetic LFM3 (z10f_hybrid).
        zwaan_context_reset(ctx);
        sp.mode = ZWAAN_SPEC_MODE_FORCE;
        sp.forced_method = ZWAAN_SPEC_METHOD_DFLASH2;
        sp.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);
        std::unique_ptr<SpecSession> s_df;
        zwaan_spec_session_stats_t st1{}, st2{};
        check(SpecSession::create(ctx, p_df_ok.c_str(), sp, s_df, err) == SpecStatus::Ok && s_df, "lfm3 DFlash2 session: " + err);
        if (s_df) {
            check(s_df->generate(0, pr, 4, 6, nullptr, 0, o_df1.data(), o_df1.size(), &g_df1, &st1, err) == ZWAAN_STATUS_OK, "lfm3 DFlash2 gen1: " + err);
            check(st1.draft_proposals > 0 && st1.fallback_events == 0, "lfm3 DFlash2 drafted with 0 fallbacks");
            check(g_df1 == g_off && o_df1 == o_off, "lfm3 DFlash2 greedy parity == MODE_OFF");

            // Repeat after reset: cur_pos==0 must reset drafter cleanly.
            zwaan_context_reset(ctx);
            check(s_df->generate(0, pr, 4, 6, nullptr, 0, o_df2.data(), o_df2.size(), &g_df2, &st2, err) == ZWAAN_STATUS_OK, "lfm3 DFlash2 gen2: " + err);
            check(st2.draft_proposals > 0 && g_df2 == g_off && o_df2 == o_off, "lfm3 DFlash2 repeated gen deterministic");
            s_df.reset();
        }

        // Fail-closed missing hidden state (target_layers={0,99}) under FORCE and AUTO.
        for (uint32_t m : {ZWAAN_SPEC_MODE_FORCE, ZWAAN_SPEC_MODE_AUTO}) {
            zwaan_context_reset(ctx);
            sp.mode = m;
            sp.forced_method = (m == ZWAAN_SPEC_MODE_FORCE) ? ZWAAN_SPEC_METHOD_DFLASH2 : ZWAAN_SPEC_METHOD_NONE;
            sp.disabled_mask = (1u << ZWAAN_SPEC_METHOD_NGRAM);
            std::unique_ptr<SpecSession> s_bad;
            zwaan_spec_session_stats_t sb{};
            check(SpecSession::create(ctx, p_df_bad.c_str(), sp, s_bad, err) == SpecStatus::Ok && s_bad, "lfm3 bad-tap session: " + err);
            if (s_bad) {
                const auto rc = s_bad->generate(0, pr, 4, 6, nullptr, 0, o_fb.data(), o_fb.size(), &g_fb, &sb, err);
                check(rc == ZWAAN_STATUS_OK && g_fb == g_off && o_fb == o_off,
                      std::string("lfm3 missing hidden fails closed cleanly (mode=") + std::to_string(m) + ")");
                check(sb.fallback_events >= 1 && sb.draft_proposals == 0,
                      std::string("lfm3 missing hidden disables companion without proposals (mode=") + std::to_string(m) + ")");
                s_bad.reset();
            }
        }
    }
    if (ctx) { zwaan_context_free(ctx); }
    if (mdl) { zwaan_model_free(mdl); }
    if (eng) { zwaan_engine_free(eng); }
    std::filesystem::remove_all(dir);
}

void test_eagle3_shifted_pairing_and_lifecycle() {
    ensure_ggml_backends_loaded();
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_e3pair_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end()); dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for eagle3 shifted pairing");
    if (!dptr) { return; }
    const std::string dir(dptr);
    const std::string p = dir + "/e3.gguf";
    const int64_t ne = 16, nv = 16;
    gguf_context * gc = gguf_init_empty();
    gguf_set_val_str(gc, "general.architecture", "eagle3");
    gguf_set_val_u32(gc, "eagle3.block_count", 1);
    gguf_set_val_u32(gc, "eagle3.embedding_length", ne);
    gguf_set_val_u32(gc, "eagle3.target_hidden_size", ne);
    gguf_set_val_u32(gc, "eagle3.feed_forward_length", ne * 2);
    gguf_set_val_u32(gc, "eagle3.context_length", 64);
    gguf_set_val_u32(gc, "eagle3.vocab_size", nv);
    gguf_set_val_u32(gc, "eagle3.attention.head_count", 2);
    gguf_set_val_u32(gc, "eagle3.attention.head_count_kv", 2);
    gguf_set_val_f32(gc, "eagle3.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(gc, "eagle3.rope.freq_base", 10000.0f);
    const int32_t el[3] = {0, 1, 2};
    gguf_set_arr_data(gc, "eagle3.target_layers", GGUF_TYPE_INT32, el, 3);
    ggml_context * tc = ggml_init({4ULL << 20, nullptr, false});
    DetRng rng;
    auto af = [&](const char * nm, std::vector<int64_t> sh, bool ones = false) {
        ggml_tensor * t = (sh.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, sh[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, sh[0], sh[1]);
        ggml_set_name(t, nm);
        auto * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { d[i] = ones ? 1.0f : rng.f32(0.15f); }
        gguf_add_tensor(gc, t);
    };
    af("fc.weight", {ne * 3, ne}); af("output_norm.weight", {ne}, true);
    af("token_embd.weight", {ne, nv}); af("output.weight", {ne, nv});
    af("blk.0.attn_norm.weight", {ne}, true); af("blk.0.attn_norm_2.weight", {ne}, true);
    af("blk.0.attn_q.weight", {ne * 2, ne}); af("blk.0.attn_k.weight", {ne * 2, ne});
    af("blk.0.attn_v.weight", {ne * 2, ne}); af("blk.0.attn_output.weight", {ne, ne});
    af("blk.0.ffn_norm.weight", {ne}, true); af("blk.0.ffn_gate.weight", {ne, ne * 2});
    af("blk.0.ffn_up.weight", {ne, ne * 2}); af("blk.0.ffn_down.weight", {ne * 2, ne});
    gguf_write_to_file(gc, p.c_str(), false);
    ggml_free(tc); gguf_free(gc);

    SpecConfig scfg{}; scfg.n_ctx = 64; scfg.n_seq_max = 2; scfg.n_threads = 2;
    std::unique_ptr<SpecDraftRunner> ra, rb; std::string serr;
    check(SpecDraftRunner::load(p, scfg, nullptr, nullptr, ra, serr) == SpecStatus::Ok && ra &&
          SpecDraftRunner::load(p, scfg, nullptr, nullptr, rb, serr) == SpecStatus::Ok && rb, "e3 dual runners");
    if (ra && rb) {
        auto drafter = make_sidecar_drafter(std::move(ra));
        const size_t w = ne * 3, gw = ne;
        std::vector<float> H(3 * w), H_step(2 * w), H1(w), g(3 * gw), gs(2 * gw), g1(gw), lg(nv), hn(gw);
        for (float & v : H) { v = rng.f32(0.2f); }
        for (float & v : H_step) { v = rng.f32(0.2f); }
        for (float & v : H1) { v = rng.f32(0.2f); }
        auto am = [](const std::vector<float> & v) {
            int32_t b = -1; float bv = -INFINITY;
            for (size_t i = 0; i < v.size(); ++i) { if (std::isfinite(v[i]) && (b < 0 || v[i] > bv)) { b = static_cast<int32_t>(i); bv = v[i]; } }
            return b;
        };
        const int32_t pt[3] = {1, 2, 3}, pp[3] = {0, 1, 2};
        check(drafter->on_target_commit(0, pt, pp, 3, H.data(), w, serr) == SpecStatus::Ok, "e3 commit 3");
        std::vector<int32_t> da, da2, db;
        check(drafter->propose(0, {}, 4, 3, 3, da, serr) == SpecStatus::Ok && da.size() == 3, "e3 propose A");
        check(rb->encode_features(0, H.data(), 3, w, g.data(), g.size(), serr) == SpecStatus::Ok, "e3 ref encode");
        const int32_t st_t[2] = {2, 3}, st_p[2] = {0, 1};
        check(rb->draft_step(0, st_t, st_p, 2, g.data(), 2 * gw, nullptr, 0, nullptr, 0, serr, nullptr) == SpecStatus::Ok, "e3 ref prefill");
        int32_t ct = 4; std::vector<float> hc(g.data() + 2 * gw, g.data() + 3 * gw);
        for (int32_t s = 0; s < 3; ++s) {
            const int32_t pos = 2 + s;
            check(rb->draft_step(0, &ct, &pos, 1, hc.data(), gw, lg.data(), nv, hn.data(), gw, serr, nullptr) == SpecStatus::Ok, "e3 ref step");
            ct = am(lg); db.push_back(ct); hc.swap(hn);
        }
        check(da == db, "eagle3 shifted-pairing matches direct runner exactly");
        check(drafter->propose(0, {}, 4, 3, 3, da2, serr) == SpecStatus::Ok && da2 == da, "eagle3 repeated propose idempotent");
        check(drafter->rollback(0, 5, serr) == SpecStatus::Ok, "eagle3 rollback > pending_pos preserves boundary");
        const int32_t bt[2] = {4, da[0]}, bp[2] = {3, 4}, bpos[2] = {2, 3};
        check(drafter->on_target_commit(0, bt, bp, 2, H_step.data(), w, serr) == SpecStatus::Ok, "eagle3 bridge commit");
        std::vector<int32_t> bda, bdb;
        check(drafter->propose(0, {}, 5, 5, 2, bda, serr) == SpecStatus::Ok && bda.size() == 2, "eagle3 bridge propose");
        check(rb->rollback_seq(0, 2, nullptr, serr) == SpecStatus::Ok &&
              rb->encode_features(0, H_step.data(), 2, w, gs.data(), gs.size(), serr) == SpecStatus::Ok, "eagle3 ref bridge prep");
        std::vector<float> bg(2 * gw);
        std::memcpy(bg.data(), g.data() + 2 * gw, gw * sizeof(float));
        std::memcpy(bg.data() + gw, gs.data(), gw * sizeof(float));
        check(rb->draft_step(0, bt, bpos, 2, bg.data(), bg.size(), nullptr, 0, nullptr, 0, serr, nullptr) == SpecStatus::Ok, "eagle3 ref bridge");
        ct = 5; hc.assign(gs.data() + gw, gs.data() + 2 * gw);
        for (int32_t s = 0; s < 2; ++s) {
            const int32_t pos = 4 + s;
            check(rb->draft_step(0, &ct, &pos, 1, hc.data(), gw, lg.data(), nv, hn.data(), gw, serr, nullptr) == SpecStatus::Ok, "eagle3 ref bridge step");
            ct = am(lg); bdb.push_back(ct); hc.swap(hn);
        }
        check(bda == bdb, "eagle3 cross-batch bridge matches direct runner exactly");
        const int32_t pt1 = 2, pp1 = 0;
        check(drafter->on_target_commit(0, &pt1, &pp1, 1, H1.data(), w, serr) == SpecStatus::Ok, "eagle3 1-tok commit");
        std::vector<int32_t> d1a, d1b;
        check(drafter->propose(0, {}, 6, 1, 2, d1a, serr) == SpecStatus::Ok && d1a.size() == 2, "eagle3 1-tok propose");
        check(rb->reset_seq(0, serr) == SpecStatus::Ok &&
              rb->encode_features(0, H1.data(), 1, w, g1.data(), gw, serr) == SpecStatus::Ok, "eagle3 ref 1-tok prep");
        ct = 6; hc = g1;
        for (int32_t s = 0; s < 2; ++s) {
            const int32_t pos = s;
            check(rb->draft_step(0, &ct, &pos, 1, hc.data(), gw, lg.data(), nv, hn.data(), gw, serr, nullptr) == SpecStatus::Ok, "eagle3 ref 1-tok step");
            ct = am(lg); d1b.push_back(ct); hc.swap(hn);
        }
        check(d1a == d1b, "eagle3 1-tok prompt matches direct runner exactly");
        check(drafter->on_target_commit(1, pt, pp, 3, H.data(), w, serr) == SpecStatus::Ok, "eagle3 seq1 commit");
        std::vector<int32_t> s1b, s1a, s0a;
        check(drafter->propose(1, {}, 4, 3, 2, s1b, serr) == SpecStatus::Ok && s1b.size() == 2, "eagle3 seq1 propose");
        drafter->reset_seq(0);
        check(drafter->propose(0, {}, 4, 3, 2, s0a, serr) == SpecStatus::Ok && s0a.empty(), "eagle3 seq0 empty after reset(0)");
        check(drafter->propose(1, {}, 4, 3, 2, s1a, serr) == SpecStatus::Ok && s1a == s1b, "eagle3 seq1 preserved after reset(0)");
        check(drafter->rollback(1, 2, serr) == SpecStatus::Ok &&
              drafter->propose(1, {}, 4, 3, 2, s1a, serr) == SpecStatus::Ok && s1a.empty(), "eagle3 rollback <= pending invalidates boundary");
    }
    std::filesystem::remove_all(dir);
}

} // namespace

int main() {
    test_dp_path_walk();
    test_safe_tensor_and_backend_helpers();
    test_gemma4_shared_kv_provider();
    test_yarn_attn_factor_parity_and_mask_bounds();
    test_dflash2_load_and_run();
    test_dflash2_layer_inp_and_fail_closed();
    test_eagle3_shifted_pairing_and_lifecycle();
    std::printf("RESULT test_zwaan_spec_dflash2 (VERIFIED_SYNTHETIC): %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
