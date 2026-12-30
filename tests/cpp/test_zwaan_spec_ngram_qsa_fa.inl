// Extracted from test_zwaan_spec_ngram.cpp to keep that TU strictly < 1,000 lines.
{
    zwaan::native::Qwen2ContextConfig rc_fa = rc;
    rc_fa.kv_type_k = GGML_TYPE_F16;
    rc_fa.kv_type_v = GGML_TYPE_F16;
    rc_fa.attn_dispatch = zwaan::native::AttentionDispatch::FlashAttn;
    std::unique_ptr<zwaan::native::Qwen2Runner> r_fa;
    const auto cr_fa = zwaan::native::Qwen2Runner::create(*model->weights, rc_fa, r_fa);
    check(cr_fa.ok() && r_fa && r_fa->qsa_active(), "q4e cow FA runner created");
    if (cr_fa.ok() && r_fa) {
        check(r_fa->eval_seq_tokens(0, full_p.data(), full_p.size(), 0, true).ok(), "q4e FA base eval ok");
        const std::vector<float> bl_fa(r_fa->logits_data(-1), r_fa->logits_data(-1) + r_fa->vocab_size());
        check(r_fa->reset().ok(), "q4e FA reset ok");
        check(r_fa->eval_seq_tokens(0, p9.data(), p9.size(), 0, false).ok(), "q4e FA p9 ok");
        int32_t fs1 = -1, freused = 0;
        check(r_fa->seq_create(-1, fs1).ok() && fs1 == 1, "q4e FA seq1 create ok");
        check(r_fa->seq_fork_prefix(0, fs1, 9, freused).ok() && freused == 9, "q4e FA fork ok");
        const uint64_t fcow0 = r_fa->paged_kv_cache().stats().cow_copies;
        check(r_fa->eval_seq_tokens(0, ext.data(), ext.size(), 9, true).ok(), "q4e FA seq0 ext ok");
        float fmad0 = 0.0f;
        for (int32_t v = 0; v < r_fa->vocab_size(); ++v) {
            fmad0 = std::max(fmad0, std::fabs(r_fa->logits_data(-1)[v] - bl_fa[static_cast<size_t>(v)]));
        }
        check(r_fa->eval_seq_tokens(fs1, ext.data(), ext.size(), 9, true).ok(), "q4e FA seq1 ext ok");
        float fmad1 = 0.0f;
        for (int32_t v = 0; v < r_fa->vocab_size(); ++v) {
            fmad1 = std::max(fmad1, std::fabs(r_fa->logits_data(-1)[v] - bl_fa[static_cast<size_t>(v)]));
        }
        const uint64_t fcow1 = r_fa->paged_kv_cache().stats().cow_copies;
        char fbuf[96];
        std::snprintf(fbuf, sizeof(fbuf), "%.3e/%.3e", static_cast<double>(fmad0), static_cast<double>(fmad1));
        check(fcow1 > fcow0 && fmad0 == 0.0f && fmad1 == 0.0f,
              std::string("q4e partial-block COW FA bit-exact logits (mad=") + fbuf + ")");
    }
}
