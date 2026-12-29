// Synthetic Qwen4Exp parity regression suite (Wave 3C Track 2):
//   1. nextn_predict_layers=1 poisoned MTP block vs clean trunk + negative controls.
//   2. pp=64/256/512 chunked vs single-shot vs 1-by-1 decode parity with PLE + DeltaNet + HC + IMRoPE.
//   3. QSA above/below sparse threshold (top_k=16, kpool=4) with paged_kv={false,true}.
//   4. ZWAAN_CPU_REPACK=0 vs native on Q4_K and mixed Q4_K+Q8_0 routed experts.
//
// Included inside anonymous namespace in tests/cpp/test_zwaan_z43_moe_qsa.cpp.

struct Qwen4ParityCfg {
    int64_t n_trunk_layers    = 4;
    int64_t nextn_layers      = 0;
    bool    poison_mtp        = false;
    bool    per_layer_ff_exp  = false;
    bool    enable_ple        = true;
    int64_t n_embd            = 64;
    int64_t n_head            = 4;
    int64_t n_kv              = 2;
    int64_t hd                = 16;
    int64_t idx_dim           = 16;
    int64_t top_k             = 16;
    int64_t kpool             = 4;
    int64_t n_ctx_train       = 1024;
    int64_t n_exp             = 4;
    int64_t n_used            = 2;
    int64_t n_ff_exp          = 32;
    int64_t ssm_d             = 16;
    int64_t ssm_nv            = 2;
    int64_t ssm_nk            = 2;
    bool    mixed_q4k_q80     = false;
};

static std::string write_qwen4_parity_fixture(
        const std::string &    dir,
        const std::string &    tag,
        const Qwen4ParityCfg & cfg) {
    const std::string path = dir + "/qwen4_parity_" + tag + ".gguf";
    gguf_context * gc = gguf_init_empty();
    const int64_t n_total = cfg.n_trunk_layers + std::max<int64_t>(0, cfg.nextn_layers);
    const int64_t n_vocab = 64, n_ff = std::max<int64_t>(128, cfg.n_embd * 2);
    const int64_t hc = 4, hc_lr = 16, idx_nh = 4, ssm_k = 4;
    const int64_t key_dim = cfg.ssm_d * cfg.ssm_nk;
    const int64_t val_dim = cfg.ssm_d * cfg.ssm_nv;
    const int64_t conv_dim = 2 * key_dim + val_dim;

    gguf_set_val_str(gc, "general.architecture", "qwen4exp");
    gguf_set_val_str(gc, "general.name", ("qwen4-parity-" + tag).c_str());
    gguf_set_val_u32(gc, "qwen4exp.block_count", static_cast<uint32_t>(n_total));
    if (cfg.nextn_layers != 0) {
        gguf_set_val_i32(gc, "qwen4exp.nextn_predict_layers", static_cast<int32_t>(cfg.nextn_layers));
    }
    gguf_set_val_u32(gc, "qwen4exp.context_length", static_cast<uint32_t>(cfg.n_ctx_train));
    gguf_set_val_u32(gc, "qwen4exp.embedding_length", static_cast<uint32_t>(cfg.n_embd));
    gguf_set_val_u32(gc, "qwen4exp.feed_forward_length", static_cast<uint32_t>(n_ff));
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count", static_cast<uint32_t>(cfg.n_head));
    gguf_set_val_u32(gc, "qwen4exp.attention.head_count_kv", static_cast<uint32_t>(cfg.n_kv));
    gguf_set_val_u32(gc, "qwen4exp.attention.key_length", static_cast<uint32_t>(cfg.hd));
    gguf_set_val_u32(gc, "qwen4exp.attention.value_length", static_cast<uint32_t>(cfg.hd));
    gguf_set_val_f32(gc, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen4exp.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen4exp.rope.dimension_count", static_cast<uint32_t>(cfg.hd));
    const uint32_t rsec_half = static_cast<uint32_t>(cfg.hd / 4);
    const uint32_t rsec[4] = {rsec_half, rsec_half, 0, 0};
    gguf_set_arr_data(gc, "qwen4exp.rope.dimension_sections", GGUF_TYPE_UINT32, rsec, 4);
    gguf_set_val_u32(gc, "qwen4exp.vocab_size", static_cast<uint32_t>(n_vocab));
    gguf_set_val_u32(gc, "qwen4exp.expert_count", static_cast<uint32_t>(cfg.n_exp));
    gguf_set_val_u32(gc, "qwen4exp.expert_used_count", static_cast<uint32_t>(cfg.n_used));
    if (cfg.per_layer_ff_exp) {
        std::vector<int32_t> ffe(static_cast<size_t>(n_total), static_cast<int32_t>(cfg.n_ff_exp));
        if (n_total > cfg.n_trunk_layers) { ffe.back() = static_cast<int32_t>(cfg.n_ff_exp * 2); }
        gguf_set_arr_data(gc, "qwen4exp.expert_feed_forward_length", GGUF_TYPE_INT32, ffe.data(), ffe.size());
    } else {
        gguf_set_val_u32(gc, "qwen4exp.expert_feed_forward_length", static_cast<uint32_t>(cfg.n_ff_exp));
    }
    gguf_set_val_u32(gc, "qwen4exp.expert_shared_feed_forward_length", static_cast<uint32_t>(cfg.n_ff_exp));
    gguf_set_val_u32(gc, "qwen4exp.ssm.conv_kernel", static_cast<uint32_t>(ssm_k));
    gguf_set_val_u32(gc, "qwen4exp.ssm.inner_size", static_cast<uint32_t>(val_dim));
    gguf_set_val_u32(gc, "qwen4exp.ssm.state_size", static_cast<uint32_t>(cfg.ssm_d));
    gguf_set_val_u32(gc, "qwen4exp.ssm.time_step_rank", static_cast<uint32_t>(cfg.ssm_nv));
    gguf_set_val_u32(gc, "qwen4exp.ssm.group_count", static_cast<uint32_t>(cfg.ssm_nk));
    gguf_set_val_u32(gc, "qwen4exp.full_attention_interval", 4);
    std::vector<int8_t> rflags(static_cast<size_t>(n_total), 0);
    std::vector<int32_t> cr(static_cast<size_t>(n_total), 0);
    for (int64_t il = 0; il < n_total; ++il) {
        const bool is_recr = (il < cfg.n_trunk_layers) ? (((il + 1) % 4) != 0) : false;
        rflags[static_cast<size_t>(il)] = is_recr ? 1 : 0;
        cr[static_cast<size_t>(il)] = is_recr ? 0 : static_cast<int32_t>(cfg.kpool);
    }
    gguf_set_arr_data(gc, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, rflags.data(), rflags.size());
    gguf_set_val_u32(gc, "qwen4exp.hyper_connection.count", static_cast<uint32_t>(hc));
    gguf_set_val_u32(gc, "qwen4exp.hyper_connection.low_rank", static_cast<uint32_t>(hc_lr));
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.head_count", static_cast<uint32_t>(idx_nh));
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.key_length", static_cast<uint32_t>(cfg.idx_dim));
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.top_k", static_cast<uint32_t>(cfg.top_k));
    gguf_set_arr_data(gc, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr.data(), cr.size());

    const int64_t ple_dim = 8, ple_ngram = 3, ple_hpn = 2, ple_k = 4;
    const int64_t ple_nh = (ple_ngram - 1) * ple_hpn;
    const int64_t ple_rows = 256;
    if (cfg.enable_ple) {
        const int32_t ple_layers[1] = {1};
        const uint64_t ple_mult[3] = {1000003ULL, 1000033ULL, 1000037ULL};
        const uint64_t ple_off[4] = {0ULL, 64ULL, 128ULL, 192ULL};
        const uint64_t ple_vs[4] = {64ULL, 64ULL, 64ULL, 64ULL};
        gguf_set_arr_data(gc, "qwen4exp.ple.layers", GGUF_TYPE_INT32, ple_layers, 1);
        gguf_set_val_u32(gc, "qwen4exp.ple.ngram_size", static_cast<uint32_t>(ple_ngram));
        gguf_set_val_u32(gc, "qwen4exp.ple.heads_per_ngram", static_cast<uint32_t>(ple_hpn));
        gguf_set_val_u32(gc, "qwen4exp.ple.conv_kernel", static_cast<uint32_t>(ple_k));
        gguf_set_val_u32(gc, "qwen4exp.embedding_length_per_layer", static_cast<uint32_t>(ple_dim));
        gguf_set_val_u32(gc, "qwen4exp.ple.eos_token_id", 2);
        gguf_set_val_u32(gc, "qwen4exp.ple.image_token_id", 3);
        gguf_set_arr_data(gc, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, ple_mult, 3);
        gguf_set_arr_data(gc, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, ple_off, 4);
        gguf_set_arr_data(gc, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, ple_vs, 4);
    }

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

    ggml_init_params gp{128ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    DetRng rng;
    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne,
                       float amp = 0.08f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = nullptr;
        if (ne.size() == 1) { t = ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0]); }
        else if (ne.size() == 2) { t = ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]); }
        else { t = ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]); }
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };
    auto add_q3d = [&](const std::string & name, ggml_type qt, int64_t ne0, int64_t ne1, int64_t ne2, float amp) {
        std::vector<float> src(static_cast<size_t>(ne0 * ne1 * ne2));
        for (float & v : src) { v = rng.next_f32(amp); }
        ggml_tensor * t = ggml_new_tensor_3d(tc, qt, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        ggml_quantize_chunk(qt, src.data(), t->data, 0, ne1 * ne2, ne0, nullptr);
        gguf_add_tensor(gc, t);
    };

    const int64_t hc_dim = cfg.n_embd * hc;
    add_f32("token_embd.weight", {cfg.n_embd, n_vocab}, 0.22f);
    add_f32("output.weight", {cfg.n_embd, n_vocab}, 0.14f);
    add_f32("output_hc_norm.weight", {hc_dim}, 0.0f, 1.0f, true);
    add_f32("output_hc_down.weight", {hc_dim, hc_lr}, 0.06f);
    add_f32("output_hc_up.weight", {hc_lr, hc_dim}, 0.06f);
    if (cfg.enable_ple) {
        add_f32("per_layer_token_embd.weight", {ple_dim, ple_rows}, 0.15f);
        add_f32("per_layer_token_embd.scale", {1}, 0.0f, 0.5f, true);
    }

    for (int64_t il = 0; il < n_total; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool is_mtp = (il >= cfg.n_trunk_layers);
        const float amp = (is_mtp && cfg.poison_mtp) ? 50.0f : 0.06f;
        const float nval = (is_mtp && cfg.poison_mtp) ? 25.0f : 1.0f;
        const bool is_recr = (rflags[static_cast<size_t>(il)] != 0);
        const int64_t ff_exp = (cfg.per_layer_ff_exp && is_mtp) ? cfg.n_ff_exp * 2 : cfg.n_ff_exp;

        add_f32(p + "hc_attn_norm.weight", {hc_dim}, 0.0f, nval, true);
        add_f32(p + "hc_attn_down_inject.weight", {hc_dim, hc_lr + hc}, amp);
        add_f32(p + "hc_attn_up.weight", {hc_lr, hc_dim}, amp);
        add_f32(p + "hc_ffn_norm.weight", {hc_dim}, 0.0f, nval, true);
        add_f32(p + "hc_ffn_down_inject.weight", {hc_dim, hc_lr + hc}, amp);
        add_f32(p + "hc_ffn_up.weight", {hc_lr, hc_dim}, amp);
        if (cfg.enable_ple && il == 1) {
            const int64_t ple_in = ple_dim * ple_nh;
            add_f32(p + "ple_key.weight", {ple_in, hc_dim}, amp);
            add_f32(p + "ple_value.weight", {ple_in, cfg.n_embd}, amp);
            add_f32(p + "ple_norm_key.weight", {hc_dim}, 0.0f, 1.0f, true);
            add_f32(p + "ple_norm_query.weight", {hc_dim}, 0.0f, 1.0f, true);
            add_f32(p + "ple_norm_conv.weight", {hc_dim}, 0.0f, 1.0f, true);
            add_f32(p + "ple_conv1d.weight", {ple_k, hc_dim}, amp);
        }
        if (is_recr) {
            add_f32(p + "attn_qkv_gate.weight", {cfg.n_embd, conv_dim + val_dim}, amp);
            add_f32(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, amp);
            add_f32(p + "ssm_dt.bias", {cfg.ssm_nv}, amp);
            add_f32(p + "ssm_a", {cfg.ssm_nv}, 0.0f, -0.5f, true);
            add_f32(p + "ssm_beta_alpha.weight", {cfg.n_embd, 2 * cfg.ssm_nv}, amp);
            add_f32(p + "ssm_norm.weight", {cfg.ssm_d}, 0.0f, nval, true);
            add_f32(p + "ssm_out.weight", {val_dim, cfg.n_embd}, amp);
        } else {
            add_f32(p + "attn_q.weight", {cfg.n_embd, cfg.n_head * cfg.hd * 2}, amp);
            add_f32(p + "attn_k.weight", {cfg.n_embd, cfg.n_kv * cfg.hd}, amp);
            add_f32(p + "attn_v.weight", {cfg.n_embd, cfg.n_kv * cfg.hd}, amp);
            add_f32(p + "attn_output.weight", {cfg.n_head * cfg.hd, cfg.n_embd}, amp);
            add_f32(p + "attn_q_norm.weight", {cfg.hd}, 0.0f, nval, true);
            add_f32(p + "attn_k_norm.weight", {cfg.hd}, 0.0f, nval, true);
            add_f32(p + "indexer.q_proj.weight", {cfg.n_embd, idx_nh * cfg.idx_dim}, amp);
            add_f32(p + "indexer.k_proj.weight", {cfg.n_embd, cfg.idx_dim}, amp);
            add_f32(p + "indexer.q_norm.weight", {cfg.idx_dim}, 0.0f, nval, true);
            add_f32(p + "indexer.k_norm.weight", {cfg.idx_dim}, 0.0f, nval, true);
        }
        if (is_mtp) {
            add_f32(p + "nextn.enorm.weight", {cfg.n_embd}, 0.0f, nval, true);
            add_f32(p + "nextn.hnorm.weight", {cfg.n_embd}, 0.0f, nval, true);
            add_f32(p + "nextn.eh_proj.weight", {cfg.n_embd * 2, cfg.n_embd}, amp);
        }
        add_f32(p + "ffn_gate_inp.weight", {cfg.n_embd, cfg.n_exp}, 0.12f);
        if (cfg.mixed_q4k_q80 && !is_mtp) {
            const ggml_type gu_type = ((il % 2) == 0) ? GGML_TYPE_Q4_K : GGML_TYPE_Q8_0;
            add_q3d(p + "ffn_gate_exps.weight", gu_type, cfg.n_embd, ff_exp, cfg.n_exp, amp);
            add_q3d(p + "ffn_up_exps.weight", gu_type, cfg.n_embd, ff_exp, cfg.n_exp, amp);
            add_q3d(p + "ffn_down_exps.weight", GGML_TYPE_Q4_K, ff_exp, cfg.n_embd, cfg.n_exp, amp);
        } else {
            add_f32(p + "ffn_gate_exps.weight", {cfg.n_embd, ff_exp, cfg.n_exp}, amp);
            add_f32(p + "ffn_up_exps.weight", {cfg.n_embd, ff_exp, cfg.n_exp}, amp);
            add_f32(p + "ffn_down_exps.weight", {ff_exp, cfg.n_embd, cfg.n_exp}, amp);
        }
        add_f32(p + "ffn_gate_shexp.weight", {cfg.n_embd, ff_exp}, amp);
        add_f32(p + "ffn_up_shexp.weight", {cfg.n_embd, ff_exp}, amp);
        add_f32(p + "ffn_down_shexp.weight", {ff_exp, cfg.n_embd}, amp);
        add_f32(p + "ffn_gate_inp_shexp.weight", {cfg.n_embd}, amp);
    }

    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

static std::vector<int32_t> make_qwen4_prompt(int32_t len) {
    std::vector<int32_t> toks(static_cast<size_t>(len));
    for (int32_t i = 0; i < len; ++i) {
        // Include periodic EOS token (2) and repeating n-grams to exercise PLE resets & hashing.
        if (i > 0 && (i % 73) == 0) { toks[static_cast<size_t>(i)] = 2; }
        else if ((i % 11) < 3) { toks[static_cast<size_t>(i)] = 4 + (i % 3); }
        else { toks[static_cast<size_t>(i)] = 5 + ((i * 7) % 50); }
    }
    return toks;
}

static bool eval_prefill_and_decode(
        const NativeWeightModel & model,
        const std::vector<int32_t> & prompt,
        int32_t n_ctx,
        int32_t n_ubatch,
        bool paged_kv,
        bool one_by_one,
        int32_t n_decode,
        std::vector<float> & out_logits,
        std::vector<int32_t> & out_toks,
        std::string & err) {
    Qwen2ContextConfig cc{};
    cc.n_ctx = n_ctx;
    cc.n_ubatch = n_ubatch;
    cc.paged_kv = paged_kv;
    cc.paged_block_size = 16;
    cc.attn_dispatch = AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(model, cc, runner);
    if (!cr.ok()) { err = "create: " + cr.error; return false; }

    if (one_by_one) {
        for (size_t i = 0; i < prompt.size(); ++i) {
            const bool want_lg = (i + 1 == prompt.size());
            auto er = runner->eval_seq_tokens(0, &prompt[i], 1, static_cast<int32_t>(i), want_lg);
            if (!er.ok()) { err = "eval1 pos=" + std::to_string(i) + ": " + er.error; return false; }
        }
    } else {
        auto er = runner->eval_seq_tokens(0, prompt.data(), prompt.size(), 0, true);
        if (!er.ok()) { err = "eval: " + er.error; return false; }
    }
    const int32_t nv = runner->vocab_size();
    out_logits.assign(runner->logits_data(), runner->logits_data() + nv);
    out_toks.clear();
    int32_t pos = static_cast<int32_t>(prompt.size());
    for (int32_t d = 0; d < n_decode; ++d) {
        int32_t tok = -1;
        auto sr = runner->sample_greedy(-1, tok);
        if (!sr.ok()) { err = "sample: " + sr.error; return false; }
        out_toks.push_back(tok);
        if (d + 1 < n_decode) {
            auto er = runner->eval_seq_tokens(0, &tok, 1, pos++, true);
            if (!er.ok()) { err = "decode: " + er.error; return false; }
        }
    }
    return true;
}

static void test_qwen4_parity_suite() {
    std::printf("\n--- Qwen4Exp Parity Regression Suite (NextN/PLE/Chunk/QSA/Q4_K) ---\n");
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_qwen4_parity_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end());
    dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for qwen4 parity");
    if (!dptr) { return; }
    const std::string dir(dptr);

    // 1. nextn_predict_layers=1 poisoned MTP block vs clean trunk + negative controls.
    {
        Qwen4ParityCfg clean_cfg{};
        Qwen4ParityCfg mtp_cfg{};
        mtp_cfg.nextn_layers = 1;
        mtp_cfg.poison_mtp = true;
        Qwen4ParityCfg mtp_arr_cfg = mtp_cfg;
        mtp_arr_cfg.per_layer_ff_exp = true;
        const std::string p_clean = write_qwen4_parity_fixture(dir, "clean", clean_cfg);
        const std::string p_mtp = write_qwen4_parity_fixture(dir, "mtp_poison", mtp_cfg);
        const std::string p_mtp_arr = write_qwen4_parity_fixture(dir, "mtp_arr", mtp_arr_cfg);
        // Build exact block_count=4, nextn_predict_layers=4 and nextn_predict_layers=-1 negative controls.
        const auto write_bad_nextn = [&](const std::string & tag, int32_t bad_nextn) {
            Qwen4ParityCfg bad{};
            bad.nextn_layers = 0;
            const std::string p = write_qwen4_parity_fixture(dir, tag, bad);
            gguf_init_params gp{true, nullptr};
            gguf_context * r = gguf_init_from_file(p.c_str(), gp);
            gguf_set_val_i32(r, "qwen4exp.nextn_predict_layers", bad_nextn);
            const std::string out_p = dir + "/qwen4_bad_" + tag + ".gguf";
            gguf_write_to_file(r, out_p.c_str(), true);
            gguf_free(r);
            return out_p;
        };
        const std::string p_bad_eq = write_bad_nextn("eq4", 4);
        const std::string p_bad_neg = write_bad_nextn("neg1", -1);

        WeightMaterializeOptions mo{};
        std::unique_ptr<NativeWeightModel> m_clean, m_mtp, m_mtp_arr, m_bad;
        check(NativeWeightModel::load(p_clean, mo, m_clean).ok, "load clean qwen4+PLE fixture");
        check(NativeWeightModel::load(p_mtp, mo, m_mtp).ok, "load poisoned MTP qwen4+PLE fixture");
        check(NativeWeightModel::load(p_mtp_arr, mo, m_mtp_arr).ok, "load MTP per-layer expert_ff fixture");
        check(!NativeWeightModel::load(p_bad_eq, mo, m_bad).ok, "reject nextn_predict_layers == block_count");
        check(!NativeWeightModel::load(p_bad_neg, mo, m_bad).ok, "reject nextn_predict_layers < 0");

        if (m_clean && m_mtp && m_mtp_arr) {
            check(m_clean->arch().n_layers == 4, "clean arch.n_layers == 4");
            check(m_mtp->arch().n_layers == 4, "poisoned MTP arch.n_layers == 4 (excludes blk.4)");
            check(m_mtp_arr->arch().n_layers == 4, "MTP per-layer array arch.n_layers == 4");
            for (int32_t pp : {64, 256, 512}) {
                const auto prompt = make_qwen4_prompt(pp);
                std::vector<float> lc, lm;
                std::vector<int32_t> tc, tm;
                std::string err;
                check(eval_prefill_and_decode(*m_clean, prompt, 640, 64, true, false, 8, lc, tc, err),
                      "clean eval pp=" + std::to_string(pp) + ": " + err);
                check(eval_prefill_and_decode(*m_mtp, prompt, 640, 64, true, false, 8, lm, tm, err),
                      "mtp eval pp=" + std::to_string(pp) + ": " + err);
                if (!lc.empty() && lc.size() == lm.size()) {
                    const float mad = max_abs_diff(lc.data(), lm.data(), lc.size());
                    check(mad < 1e-6f && tc == tm,
                          "MTP poisoned blk.4 matches clean trunk pp=" + std::to_string(pp) +
                          " max_abs=" + std::to_string(mad));
                }
            }

            // 2 & 3. Chunking, 1-by-1, paged_kv={false,true}, and QSA sparse/dense boundary parity.
            const auto p12 = make_qwen4_prompt(12);
            for (bool paged : {false, true}) {
                std::vector<float> l_dense, l_qsa;
                std::vector<int32_t> t_dense, t_qsa;
                std::string err;
                check(eval_prefill_and_decode(*m_clean, p12, 16, 16, paged, false, 4, l_dense, t_dense, err),
                      "qsa=0 eval paged=" + std::to_string(paged) + ": " + err);
                check(eval_prefill_and_decode(*m_clean, p12, 64, 64, paged, false, 4, l_qsa, t_qsa, err),
                      "qsa=1 under-topk eval paged=" + std::to_string(paged) + ": " + err);
                if (!l_dense.empty() && l_dense.size() == l_qsa.size()) {
                    const float mad = max_abs_diff(l_dense.data(), l_qsa.data(), l_dense.size());
                    check(mad < 1e-4f && t_dense == t_qsa,
                          "QSA under-topk matches dense paged=" + std::to_string(paged) +
                          " max_abs=" + std::to_string(mad));
                }
            }

            const auto p64 = make_qwen4_prompt(64);
            std::vector<float> l64_ref;
            std::vector<int32_t> t64_ref;
            for (bool paged : {false, true}) {
                std::vector<float> l_ss, l_ch, l_1b1;
                std::vector<int32_t> t_ss, t_ch, t_1b1;
                std::string err;
                check(eval_prefill_and_decode(*m_clean, p64, 640, 64, paged, false, 6, l_ss, t_ss, err),
                      "pp=64 single-shot paged=" + std::to_string(paged) + ": " + err);
                check(eval_prefill_and_decode(*m_clean, p64, 640, 16, paged, false, 6, l_ch, t_ch, err),
                      "pp=64 chunk16 paged=" + std::to_string(paged) + ": " + err);
                check(eval_prefill_and_decode(*m_clean, p64, 640, 64, paged, true, 6, l_1b1, t_1b1, err),
                      "pp=64 1-by-1 paged=" + std::to_string(paged) + ": " + err);
                if (!l_ss.empty() && l_ss.size() == l_ch.size() && l_ss.size() == l_1b1.size()) {
                    const float mad_ch = max_abs_diff(l_ss.data(), l_ch.data(), l_ss.size());
                    const float mad_1 = max_abs_diff(l_ss.data(), l_1b1.data(), l_ss.size());
                    check(mad_ch < 1e-4f && t_ss == t_ch,
                          "pp=64 chunk16 vs single-shot paged=" + std::to_string(paged) +
                          " max_abs=" + std::to_string(mad_ch));
                    check(mad_1 < 1e-4f && t_ss == t_1b1,
                          "pp=64 1-by-1 vs single-shot paged=" + std::to_string(paged) +
                          " max_abs=" + std::to_string(mad_1));
                    if (!paged) { l64_ref = l_ss; t64_ref = t_ss; }
                    else if (!l64_ref.empty()) {
                        const float mad_pg = max_abs_diff(l64_ref.data(), l_ss.data(), l_ss.size());
                        check(mad_pg < 1e-5f && t64_ref == t_ss,
                              "pp=64 paged=true vs false max_abs=" + std::to_string(mad_pg));
                    }
                }
            }

            for (int32_t pp : {256, 512}) {
                const auto prompt = make_qwen4_prompt(pp);
                std::vector<float> l_np, l_pg_ss, l_pg_ch;
                std::vector<int32_t> t_np, t_pg_ss, t_pg_ch;
                std::string err;
                check(eval_prefill_and_decode(*m_clean, prompt, 640, 512, false, false, 6, l_np, t_np, err),
                      "pp=" + std::to_string(pp) + " non-paged single-shot: " + err);
                check(eval_prefill_and_decode(*m_clean, prompt, 640, 512, true, false, 6, l_pg_ss, t_pg_ss, err),
                      "pp=" + std::to_string(pp) + " paged single-shot: " + err);
                check(eval_prefill_and_decode(*m_clean, prompt, 640, 64, true, false, 6, l_pg_ch, t_pg_ch, err),
                      "pp=" + std::to_string(pp) + " paged chunk64: " + err);
                if (!l_np.empty() && l_np.size() == l_pg_ss.size() && l_np.size() == l_pg_ch.size()) {
                    const float mad_pg = max_abs_diff(l_np.data(), l_pg_ss.data(), l_np.size());
                    const float mad_ch = max_abs_diff(l_pg_ss.data(), l_pg_ch.data(), l_pg_ss.size());
                    std::printf("[QWEN4 PARITY pp=%d PLE+QSA+DeltaNet] paged_mad=%.3e chunk64_mad=%.3e\n",
                                pp, mad_pg, mad_ch);
                    check(mad_pg < 1e-5f && t_np == t_pg_ss,
                          "pp=" + std::to_string(pp) + " paged vs non-paged max_abs=" + std::to_string(mad_pg));
                    check(mad_ch < 1e-4f && t_pg_ss == t_pg_ch,
                          "pp=" + std::to_string(pp) + " chunk64 vs single-shot max_abs=" + std::to_string(mad_ch));
                }
            }
        }
    }

    // 4. ZWAAN_CPU_REPACK=0 vs native on Q4_K + mixed Q4_K/Q8_0 routed experts.
    {
        Qwen4ParityCfg qcfg{};
        qcfg.enable_ple = false;
        qcfg.n_embd = 256;
        qcfg.n_head = 4;
        qcfg.n_kv = 2;
        qcfg.hd = 64;
        qcfg.idx_dim = 64;
        qcfg.n_ff_exp = 256;
        qcfg.ssm_d = 32;
        qcfg.ssm_nv = 4;
        qcfg.ssm_nk = 2;
        qcfg.mixed_q4k_q80 = true;
        const std::string p_q = write_qwen4_parity_fixture(dir, "mixed_q4k_q80", qcfg);

        WeightMaterializeOptions mo{};
        mo.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> m_off, m_nat;
        setenv("ZWAAN_CPU_REPACK", "0", 1);
        check(NativeWeightModel::load(p_q, mo, m_off).ok, "load mixed Q4_K+Q8_0 repack=0");
        setenv("ZWAAN_CPU_REPACK", "native", 1);
        check(NativeWeightModel::load(p_q, mo, m_nat).ok, "load mixed Q4_K+Q8_0 repack=native");
        unsetenv("ZWAAN_CPU_REPACK");

        if (m_off && m_nat) {
            check(m_off->stats().repack_native_q4k_tensors == 0u, "repack=0 has 0 native Q4_K tensors");
            check(m_nat->stats().repack_native_q4k_tensors == 8u,
                  "repack=native converted 8 Q4_K expert tensors (got " +
                  std::to_string(m_nat->stats().repack_native_q4k_tensors) + ")");
            for (int32_t pp : {64, 256}) {
                const auto prompt = make_qwen4_prompt(pp);
                std::vector<float> l0, ln;
                std::vector<int32_t> t0, tn;
                std::string err;
                check(eval_prefill_and_decode(*m_off, prompt, 320, 64, true, false, 4, l0, t0, err),
                      "mixed q4k repack=0 pp=" + std::to_string(pp) + ": " + err);
                check(eval_prefill_and_decode(*m_nat, prompt, 320, 64, true, false, 4, ln, tn, err),
                      "mixed q4k repack=native pp=" + std::to_string(pp) + ": " + err);
                if (!l0.empty() && l0.size() == ln.size()) {
                    const float mad = max_abs_diff(l0.data(), ln.data(), l0.size());
                    std::printf("[QWEN4 REPACK Q4_K+Q8_0 pp=%d] max_abs=%.3e argmax off=%d nat=%d\n",
                                pp, mad, t0.empty() ? -1 : t0[0], tn.empty() ? -1 : tn[0]);
                    check(mad < 5e-2f && t0 == tn,
                          "mixed Q4_K+Q8_0 repack=0 vs native pp=" + std::to_string(pp) +
                          " max_abs=" + std::to_string(mad));
                }
            }
        }
    }

    std::filesystem::remove_all(dir);
}
