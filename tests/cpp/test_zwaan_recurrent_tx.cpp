// Zwaan Phase S0-A — Device-Resident Recurrent Transaction & Hidden Capture Freshness Suite.
// Covers:
//   - Direct RecurrentStateStore tx lifecycle (Host scratch reuse + CPU-backed shadow-tier path):
//       zero double backup via prepare_batch_write/abort_batch_write outer_tx_owned,
//       zero per-step heap realloc on Host scratch buffers, commit O(1) release,
//       double-open reject, seq_gen mismatch, isolation_domain mismatch, foreign store,
//       fork-into-active-tx reject, tier migration tx invalidation, mixed-seq isolation.
//   - End-to-end Qwen2Runner + QSA + PagedKV (qwen4exp hybrid fixture, paged_kv={false,true}):
//       full accept, partial accept, full reject, QSA COW + tx consistency,
//       context limit fail-closed rollback, multi-seq isolation,
//       EOS stop (both commit and rollback trim) via zwaan_spec_ngram_generate & SpecSession,
//       hidden_capture freshness across n_tokens > 1 and n_tokens == 1 evals.

#include "zwaan_engine.h"
#include "zwaan_spec.h"
#include "zwaan_buffer_pool.h"
#include "zwaan_internal_policy_abi.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_recurrent_state.h"
#include "zwaan_native_abi_internal.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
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

void check(bool cond, const std::string & msg) {
    if (cond) { g_pass++; }
    else { g_fail++; std::fprintf(stderr, "[FAIL] %s\n", msg.c_str()); }
}

float max_abs_diff(const float * a, const float * b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<float>::infinity();
        }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

bool finite_nz(const float * a, size_t n) {
    bool nz = false;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i])) { return false; }
        if (std::fabs(a[i]) > 1e-8f) { nz = true; }
    }
    return nz;
}

struct ScopedTmpDir {
    std::string path;
    ScopedTmpDir() {
        std::string t = (std::filesystem::temp_directory_path() / "zwaan_rtx_XXXXXX").string();
        std::vector<char> b(t.begin(), t.end());
        b.push_back('\0');
        if (char * p = mkdtemp(b.data())) { path = p; }
    }
    ~ScopedTmpDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }
    std::string file(const std::string & name) const {
        return (std::filesystem::path(path) / name).string();
    }
};

struct DetRng {
    uint64_t s = 0x9e3779b97f4a7c15ULL;
    float next_f32(float amp = 0.12f) {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        const uint64_t v = s * 2685821657736338717ULL;
        const float u = static_cast<float>(v >> 40) / static_cast<float>(1ULL << 24);
        return (u * 2.0f - 1.0f) * amp;
    }
};

void fill_seq_pattern(RecurrentStateStore & st, int32_t seq_id, float seed) {
    const auto & layers = st.config().layers;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & ls = layers[i];
        if (ggml_tensor * c = st.conv_layer(ls.layer_idx)) {
            const size_t n = static_cast<size_t>(ls.conv_cols * ls.conv_channels);
            std::vector<float> buf(n);
            for (size_t j = 0; j < n; ++j) { buf[j] = seed + static_cast<float>(j) * 0.125f; }
            ggml_backend_tensor_set(c, buf.data(), static_cast<size_t>(seq_id) * n * sizeof(float), n * sizeof(float));
        }
        if (ggml_tensor * s = st.ssm_layer(ls.layer_idx)) {
            const size_t n = static_cast<size_t>(ls.ssm_elems);
            std::vector<float> buf(n);
            for (size_t j = 0; j < n; ++j) { buf[j] = seed * 2.0f - static_cast<float>(j) * 0.25f; }
            ggml_backend_tensor_set(s, buf.data(), static_cast<size_t>(seq_id) * n * sizeof(float), n * sizeof(float));
        }
        if (ggml_tensor * p = st.ple_conv_layer(ls.layer_idx)) {
            const size_t n = static_cast<size_t>(ls.ple_hist_cols * ls.ple_channels);
            std::vector<float> buf(n);
            for (size_t j = 0; j < n; ++j) { buf[j] = seed * 0.5f + static_cast<float>(j) * 0.0625f; }
            ggml_backend_tensor_set(p, buf.data(), static_cast<size_t>(seq_id) * n * sizeof(float), n * sizeof(float));
        }
    }
}

RecurrentStoreConfig make_store_cfg(bool offload_to_gpu) {
    RecurrentStoreConfig cfg{};
    cfg.n_seq_max = 4;
    cfg.offload_to_gpu = offload_to_gpu;
    cfg.use_pinned_host = false;
    cfg.enable_tx_backups = true;
    RecurrentLayerSpec l0{};
    l0.layer_idx = 0;
    l0.is_recurrent = true;
    l0.conv_cols = 3;
    l0.conv_channels = 8;
    l0.ssm_elems = 16;
    l0.is_ple_conv = true;
    l0.ple_hist_cols = 2;
    l0.ple_channels = 4;
    cfg.layers.push_back(l0);
    cfg.compat.arch_name = "qwen4exp";
    return cfg;
}

void test_store_tx_host_and_shadow() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_t cpu_be = cpu_dev ? ggml_backend_dev_init(cpu_dev, nullptr) : nullptr;
    check(cpu_dev != nullptr && cpu_be != nullptr, "cpu backend init");
    if (!cpu_dev || !cpu_be) { return; }

    // 1) Host path: scratch pointer/capacity stability, single backup, abort/rollback, fail-closed checks.
    {
        ZwaanBufferPool pool;
        RecurrentStateStore st;
        RecurrentStateStore foreign;
        std::string err;
        check(st.allocate(pool, nullptr, nullptr, cpu_be, make_store_cfg(false), &err) == RecurrentStatus::Ok,
              "host store allocate: " + err);
        check(foreign.allocate(pool, nullptr, nullptr, cpu_be, make_store_cfg(false), &err) == RecurrentStatus::Ok,
              "foreign store allocate: " + err);
        check(!st.d2d_backup_active(), "host store d2d_backup_active is false");

        int32_t s1 = -1;
        check(st.create_seq(1, s1, &err) == RecurrentStatus::Ok && s1 == 1, "create seq 1");
        fill_seq_pattern(st, 0, 1.5f);
        fill_seq_pattern(st, 1, 7.25f);
        uint64_t cs0_init = 0, cs1_init = 0;
        check(st.compute_seq_checksum(0, cs0_init, &err) == RecurrentStatus::Ok, "cs0 init");
        check(st.compute_seq_checksum(1, cs1_init, &err) == RecurrentStatus::Ok, "cs1 init");

        RecurrentTxHandle tx{};
        const uint8_t * p_conv = nullptr;
        const uint8_t * p_ssm  = nullptr;
        const uint8_t * p_ple  = nullptr;
        size_t cap_conv = 0, cap_ssm = 0, cap_ple = 0;

        for (int iter = 0; iter < 8; ++iter) {
            const uint64_t bk_before = st.stats().tx_backups;
            const uint64_t rb_before = st.stats().tx_rollbacks;
            check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok && tx.valid && !tx.on_gpu_shadow && tx.has_host_payload,
                  "host begin_seq_tx iter " + std::to_string(iter));
            if (iter == 0) {
                p_conv = tx.conv_scratch.data(); cap_conv = tx.conv_scratch.capacity();
                p_ssm  = tx.ssm_scratch.data();  cap_ssm  = tx.ssm_scratch.capacity();
                p_ple  = tx.ple_scratch.data();  cap_ple  = tx.ple_scratch.capacity();
            } else {
                check(tx.conv_scratch.data() == p_conv && tx.conv_scratch.capacity() == cap_conv,
                      "conv scratch reused zero-realloc iter " + std::to_string(iter));
                check(tx.ssm_scratch.data() == p_ssm && tx.ssm_scratch.capacity() == cap_ssm,
                      "ssm scratch reused zero-realloc iter " + std::to_string(iter));
                check(tx.ple_scratch.data() == p_ple && tx.ple_scratch.capacity() == cap_ple,
                      "ple scratch reused zero-realloc iter " + std::to_string(iter));
            }
            const int32_t tok[2] = {3, 4};
            const int32_t sid[2] = {0, 0};
            const int32_t pos[2] = {0, 1};
            RecurrentBatchPlan bp{};
            check(st.prepare_batch_write(tok, sid, pos, 2, bp, false) == RecurrentStatus::Ok, "prepare_batch_write under tx");
            check(bp.backups.size() == 1 && bp.backups[0].outer_tx_owned, "outer_tx_owned set on seq 0");
            check(st.stats().tx_backups == bk_before + 1u, "no double backup in prepare_batch_write");
            fill_seq_pattern(st, 0, 99.0f + static_cast<float>(iter));
            if (iter % 2 == 0) {
                check(st.abort_batch_write(bp, &err) == RecurrentStatus::Ok, "abort_batch_write under outer tx");
                check(st.stats().tx_rollbacks == rb_before, "abort_batch_write does not double-rollback outer tx");
                check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::Ok && !tx.valid, "rollback_seq_tx host");
                check(st.stats().tx_rollbacks == rb_before + 1u, "rollback_seq_tx bumps tx_rollbacks once");
                uint64_t cs0_after = 0;
                check(st.compute_seq_checksum(0, cs0_after, &err) == RecurrentStatus::Ok && cs0_after == cs0_init,
                      "host rollback restores exact bytes");
            } else {
                st.commit_batch_write(bp);
                check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::Ok && !tx.valid, "rollback after commit");
                check(st.seq_n_used(0) == 0 && st.seq_tokens(0).empty(), "rollback truncates committed tokens");
                uint64_t cs0_after = 0;
                check(st.compute_seq_checksum(0, cs0_after, &err) == RecurrentStatus::Ok && cs0_after == cs0_init,
                      "host rollback after batch commit restores exact bytes");
            }
        }

        // Mixed-seq batch write: seq 0 owned by outer tx, seq 1 owned by batch plan.
        {
            check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok, "mixed begin tx seq 0");
            const uint64_t bk_before = st.stats().tx_backups;
            const int32_t toks[2] = {5, 6};
            const int32_t sids[2] = {0, 1};
            const int32_t poss[2] = {0, 0};
            RecurrentBatchPlan bp{};
            check(st.prepare_batch_write(toks, sids, poss, 2, bp, false) == RecurrentStatus::Ok, "mixed prepare");
            check(bp.backups.size() == 2 && bp.backups[0].outer_tx_owned && !bp.backups[1].outer_tx_owned,
                  "mixed outer_tx_owned flags accurate");
            check(st.stats().tx_backups == bk_before + 1u, "mixed prepare backs up only unowned seq 1");
            fill_seq_pattern(st, 0, 55.0f);
            fill_seq_pattern(st, 1, 66.0f);
            check(st.abort_batch_write(bp, &err) == RecurrentStatus::Ok, "mixed abort");
            uint64_t cs1_after = 0;
            check(st.compute_seq_checksum(1, cs1_after, &err) == RecurrentStatus::Ok && cs1_after == cs1_init,
                  "mixed abort restores seq 1 immediately");
            check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::Ok, "mixed outer rollback seq 0");
            uint64_t cs0_after = 0;
            check(st.compute_seq_checksum(0, cs0_after, &err) == RecurrentStatus::Ok && cs0_after == cs0_init,
                  "mixed outer rollback restores seq 0");
        }

        // Fail-closed: double begin, foreign store, seq_gen mismatch, domain mismatch, fork into active tx.
        {
            RecurrentTxHandle tx2{};
            check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok, "open tx for negative tests");
            check(st.begin_seq_tx(0, tx2, &err) == RecurrentStatus::InvalidArgument, "double begin on same seq rejected");
            check(st.begin_seq_tx(1, tx, &err) == RecurrentStatus::InvalidArgument, "double begin on live handle rejected");
            int32_t s2 = -1;
            check(st.create_seq(2, s2, &err) == RecurrentStatus::Ok, "create seq 2");
            check(st.begin_seq_tx(2, tx2, &err) == RecurrentStatus::Ok, "open tx on empty seq 2");
            check(st.fork_seq_state(0, 2, 0, &err) == RecurrentStatus::InvalidArgument, "fork into active tx dst rejected");
            st.commit_seq_tx(tx2);
            check(!tx2.valid, "commit clears tx2.valid");

            check(foreign.rollback_seq_tx(tx, &err) == RecurrentStatus::IncompatibleState && !tx.valid,
                  "foreign store rollback invalidates tx");
            // Re-open on st (note tx was marked invalid locally on foreign call, so reset seq 0 to clear owner).
            check(st.reset_seq(0, &err) == RecurrentStatus::Ok, "reset seq 0 after foreign test");

            check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok, "open tx for seq_gen mismatch");
            check(st.reset_seq(0, &err) == RecurrentStatus::Ok, "reset seq 0 bumps gen");
            check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::IncompatibleState && !tx.valid,
                  "seq_gen mismatch invalidates tx");
            check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok, "new tx allowed after gen invalidation");
            check(st.set_seq_isolation_domain(0, "tenant_b", &err) == RecurrentStatus::Ok, "change empty seq domain");
            check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::IncompatibleState && !tx.valid,
                  "isolation domain mismatch invalidates tx");
        }
        st.destroy();
        foreign.destroy();
    }

    // 2) Device-shadow path (CPU backend standing in as gpu_backend_ to exercise exact shadow code path on CPU-only).
    {
        ZwaanBufferPool pool;
        RecurrentStateStore st;
        std::string err;
        check(st.allocate(pool, cpu_dev, cpu_be, cpu_be, make_store_cfg(true), &err) == RecurrentStatus::Ok,
              "shadow store allocate: " + err);
        check(st.active_tier() == KvTier::Gpu && st.d2d_backup_active(), "shadow tier + d2d_backup_active");
        fill_seq_pattern(st, 0, 3.75f);
        uint64_t cs0 = 0;
        check(st.compute_seq_checksum(0, cs0, &err) == RecurrentStatus::Ok, "shadow cs0");

        RecurrentTxHandle tx{};
        const uint64_t bk0 = st.stats().tx_backups;
        check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok && tx.valid && tx.on_gpu_shadow && !tx.has_host_payload,
              "shadow begin_seq_tx uses on_gpu_shadow");
        const int32_t tok[1] = {9};
        const int32_t sid[1] = {0};
        const int32_t pos[1] = {0};
        RecurrentBatchPlan bp{};
        check(st.prepare_batch_write(tok, sid, pos, 1, bp, false) == RecurrentStatus::Ok, "shadow prepare");
        check(bp.backups.size() == 1 && bp.backups[0].outer_tx_owned, "shadow outer_tx_owned skips double D2D");
        check(st.stats().tx_backups == bk0 + 1u, "shadow no double backup count");
        fill_seq_pattern(st, 0, 88.0f);
        check(st.abort_batch_write(bp, &err) == RecurrentStatus::Ok, "shadow abort_batch_write skips outer tx");
        check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::Ok && !tx.valid, "shadow rollback_seq_tx");
        uint64_t cs0_rb = 0;
        check(st.compute_seq_checksum(0, cs0_rb, &err) == RecurrentStatus::Ok && cs0_rb == cs0,
              "shadow rollback restores exact state");

        // Commit O(1) release + tier migration invalidation.
        check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok && tx.on_gpu_shadow, "shadow begin for commit");
        st.commit_seq_tx(tx);
        check(!tx.valid, "shadow commit clears tx.valid");

        check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok && tx.on_gpu_shadow, "shadow begin for migration");
        check(st.migrate_all_tier(KvTier::Host, true, &err) == RecurrentStatus::Ok, "migrate Gpu->Host");
        check(st.rollback_seq_tx(tx, &err) == RecurrentStatus::IncompatibleState && !tx.valid,
              "tier migration invalidates active tx");
        check(st.begin_seq_tx(0, tx, &err) == RecurrentStatus::Ok && !tx.on_gpu_shadow && tx.has_host_payload,
              "post-migration begin_seq_tx falls back to host scratch");
        st.commit_seq_tx(tx);
        st.destroy();
    }

    ggml_backend_free(cpu_be);
}

void add_tok_meta(gguf_context * gc, int64_t n_vocab) {
    std::vector<std::string> toks;
    std::vector<const char *> ptrs;
    std::vector<float> scores(static_cast<size_t>(n_vocab), 0.0f);
    std::vector<int32_t> ttypes(static_cast<size_t>(n_vocab), 1);
    for (int64_t i = 0; i < n_vocab; ++i) { toks.push_back("t" + std::to_string(i)); }
    for (const auto & s : toks) { ptrs.push_back(s.c_str()); }
    gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gc, "tokenizer.ggml.tokens", ptrs.data(), static_cast<size_t>(n_vocab));
    gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), static_cast<size_t>(n_vocab));
    gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), static_cast<size_t>(n_vocab));
    gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(gc, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_u32(gc, "tokenizer.ggml.padding_token_id", 0);
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);
}

std::string write_qwen4_qsa_fixture(const std::string & path, uint32_t n_ctx = 64) {
    gguf_context * gc = gguf_init_empty();
    ggml_context * tc = ggml_init({64ULL << 20, nullptr, false});
    DetRng rng;
    auto add = [&](const std::string & name, std::vector<int64_t> ne, float amp = 0.08f, float fill = 0.0f, bool is_fill = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = is_fill ? fill : rng.next_f32(amp); }
        gguf_add_tensor(gc, t);
    };

    const int64_t n_embd = 64, n_head = 4, n_kv = 2, hd = 16, n_vocab = 64, n_ff = 128, n_layers = 4;
    const int64_t hc = 4, hc_lr = 16, n_exp = 4, n_used = 2, n_ff_exp = 32;
    const int64_t idx_nh = 4, idx_dim = 16, top_k = 16, kpool = 4;
    const int64_t ssm_k = 4, ssm_d = 16, ssm_nv = 2, ssm_nk = 2;
    const int64_t key_dim = ssm_d * ssm_nk, val_dim = ssm_d * ssm_nv, conv_dim = 2 * key_dim + val_dim;

    gguf_set_val_str(gc, "general.architecture", "qwen4exp");
    gguf_set_val_u32(gc, "qwen4exp.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen4exp.context_length", n_ctx);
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
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.head_count", idx_nh);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.key_length", idx_dim);
    gguf_set_val_u32(gc, "qwen4exp.attention.indexer.top_k", top_k);
    const int32_t cr[4] = {0, 0, 0, kpool};
    gguf_set_arr_data(gc, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, cr, 4);
    add_tok_meta(gc, n_vocab);

    add("token_embd.weight", {n_embd, n_vocab}, 0.25f);
    add("output.weight", {n_embd, n_vocab}, 0.15f);
    add("output_hc_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
    add("output_hc_down.weight", {n_embd * hc, hc_lr}, 0.08f);
    add("output_hc_up.weight", {hc_lr, n_embd * hc}, 0.08f);

    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "hc_attn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add(p + "hc_attn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        add(p + "hc_attn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        add(p + "hc_ffn_norm.weight", {n_embd * hc}, 0.0f, 1.0f, true);
        add(p + "hc_ffn_down_inject.weight", {n_embd * hc, hc_lr + hc}, 0.08f);
        add(p + "hc_ffn_up.weight", {hc_lr, n_embd * hc}, 0.08f);
        if (il < 3) {
            add(p + "attn_qkv_gate.weight", {n_embd, conv_dim + val_dim}, 0.08f);
            add(p + "ssm_conv1d.weight", {ssm_k, conv_dim}, 0.1f);
            add(p + "ssm_dt.bias", {ssm_nv}, 0.1f);
            add(p + "ssm_a", {ssm_nv}, 0.0f, -0.5f, true);
            add(p + "ssm_beta_alpha.weight", {n_embd, 2 * ssm_nv}, 0.08f);
            add(p + "ssm_norm.weight", {ssm_d}, 0.0f, 1.0f, true);
            add(p + "ssm_out.weight", {val_dim, n_embd}, 0.08f);
        } else {
            add(p + "attn_q.weight", {n_embd, n_head * hd * 2}, 0.08f);
            add(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.08f);
            add(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.08f);
            add(p + "attn_output.weight", {n_head * hd, n_embd}, 0.08f);
            add(p + "attn_q_norm.weight", {hd}, 0.0f, 1.0f, true);
            add(p + "attn_k_norm.weight", {hd}, 0.0f, 1.0f, true);
            add(p + "indexer.q_proj.weight", {n_embd, idx_nh * idx_dim}, 0.12f);
            add(p + "indexer.k_proj.weight", {n_embd, idx_dim}, 0.12f);
            add(p + "indexer.q_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
            add(p + "indexer.k_norm.weight", {idx_dim}, 0.0f, 1.0f, true);
        }
        add(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.12f);
        add(p + "ffn_gate_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        add(p + "ffn_up_exps.weight", {n_embd, n_ff_exp, n_exp}, 0.08f);
        add(p + "ffn_down_exps.weight", {n_ff_exp, n_embd, n_exp}, 0.08f);
        add(p + "ffn_gate_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        add(p + "ffn_up_shexp.weight", {n_embd, n_ff_exp}, 0.08f);
        add(p + "ffn_down_shexp.weight", {n_ff_exp, n_embd}, 0.08f);
        add(p + "ffn_gate_inp_shexp.weight", {n_embd}, 0.08f);
    }
    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

void test_runner_tx_and_qsa(zwaan_engine_t * eng, const std::string & model_path, bool paged_kv) {
    const std::string tag = paged_kv ? "[paged]" : "[contig]";
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * model = nullptr;
    check(zwaan_model_load(eng, model_path.c_str(), &mp, &model) == ZWAAN_STATUS_OK && model, tag + " model load");
    if (!model) { return; }

    auto make_ctx = [&](uint32_t n_ctx, uint32_t n_seq_max) -> zwaan_context_t * {
        zwaan_context_params_t cp = zwaan_context_default_params();
        cp.n_ctx = n_ctx;
        cp.n_batch = n_ctx;
        cp.n_ubatch = n_ctx;
        cp.n_seq_max = n_seq_max;
        cp.n_threads = 2;
        cp.n_threads_batch = 2;
        cp.kv_offload = false;
        zwaan_context_t * ctx = nullptr;
        if (paged_kv) {
            // G3 C ABI blocks MoE paged KV; construct runner directly with g3_abi_boundary=false to test QSA + PagedKV COW + tx.
            Qwen2ContextConfig rc{};
            rc.n_ctx = cp.n_ctx; rc.n_ubatch = cp.n_ubatch; rc.n_seq_max = cp.n_seq_max;
            rc.n_threads = cp.n_threads; rc.n_threads_batch = cp.n_threads_batch;
            rc.kv_type_k = GGML_TYPE_F32; rc.kv_type_v = GGML_TYPE_F32;
            rc.kv_offload = false; rc.attn_dispatch = AttentionDispatch::Standard;
            rc.paged_kv = true; rc.g3_abi_boundary = false;
            rc.paged_block_size = 4; rc.paged_host_blocks = std::max<uint32_t>(16u, (n_ctx * n_seq_max) / 2u);
            std::unique_ptr<Qwen2Runner> runner;
            const auto cr = Qwen2Runner::create(*model->weights, rc, runner);
            check(cr.ok() && runner, tag + " create paged runner: " + cr.error);
            if (!cr.ok() || !runner) { return nullptr; }
            auto * c = new zwaan_context{};
            c->model = model;
            c->runner = std::move(runner);
            ctx = c;
        } else {
            const zwaan_status_t cst = zwaan_context_create(model, &cp, &ctx);
            check(cst == ZWAAN_STATUS_OK && ctx, tag + " create contig ctx: " + zwaan_last_error_message());
        }
        return ctx;
    };

    const int32_t prompt[] = {1, 5, 7, 9, 11, 13, 15, 17};
    const int32_t draft[]  = {19, 21, 23, 25};
    const int32_t n_vocab  = 64;

    // Ground-truth single-token logits at len 1, 2, 4 after prompt.
    zwaan_context_t * ref_ctx = make_ctx(64, 2);
    if (!ref_ctx) { zwaan_model_free(model); return; }
    check(zwaan_eval_prefill(ref_ctx, 0, prompt, 8, 0, false) == ZWAAN_STATUS_OK, tag + " ref prefill");
    auto eval_1 = [&](zwaan_context_t * c, int32_t sid, int32_t tok, int32_t pos) {
        return zwaan_eval_decode(c, sid, tok, pos, true) == ZWAAN_STATUS_OK;
    };
    check(eval_1(ref_ctx, 0, draft[0], 8), tag + " ref d0");
    std::vector<float> ref_l1(n_vocab);
    std::memcpy(ref_l1.data(), ref_ctx->runner->logits_data(-1), n_vocab * sizeof(float));
    check(eval_1(ref_ctx, 0, draft[1], 9), tag + " ref d1");
    std::vector<float> ref_l2(n_vocab);
    std::memcpy(ref_l2.data(), ref_ctx->runner->logits_data(-1), n_vocab * sizeof(float));
    check(eval_1(ref_ctx, 0, draft[2], 10) && eval_1(ref_ctx, 0, draft[3], 11), tag + " ref d2..d3");
    std::vector<float> ref_l4(n_vocab);
    std::memcpy(ref_l4.data(), ref_ctx->runner->logits_data(-1), n_vocab * sizeof(float));

    // Full accept, partial accept (2), full reject (1), plus multi-seq isolation & QSA COW fork.
    zwaan_context_t * ctx = make_ctx(64, 2);
    if (!ctx) { zwaan_context_free(ref_ctx); zwaan_model_free(model); return; }
    auto * r = ctx->runner.get();
    check(zwaan_eval_prefill(ctx, 0, prompt, 8, 0, false) == ZWAAN_STATUS_OK, tag + " test prefill");
    zwaan_seq_id_t s1 = -1;
    check(zwaan_seq_create(ctx, 1, &s1) == ZWAAN_STATUS_OK && s1 == 1, tag + " seq create 1");
    if (paged_kv) {
        int32_t reused = 0;
        check(zwaan_seq_fork_prefix(ctx, 0, 1, 8, &reused) == ZWAAN_STATUS_OK && reused == 8, tag + " qsa fork 0->1");
    } else {
        check(zwaan_eval_prefill(ctx, 1, prompt, 8, 0, false) == ZWAAN_STATUS_OK, tag + " seq1 prefill");
    }
    uint64_t s1_cs_before = 0;
    check(r->recurrent_state().compute_seq_checksum(1, s1_cs_before) == RecurrentStatus::Ok, tag + " seq1 cs before");

    RecurrentTxHandle tx{};
    const int32_t p4[4] = {8, 9, 10, 11};
    const int32_t sid0[4] = {0, 0, 0, 0};
    const uint8_t m4[4] = {1, 1, 1, 1};

    // Full reject -> replay 1.
    uint64_t bk0 = r->recurrent_state().stats().tx_backups;
    uint64_t rb0 = r->recurrent_state().stats().tx_rollbacks;
    check(r->begin_recurrent_tx(0, tx) == RecurrentStatus::Ok, tag + " begin full-reject tx");
    check(r->eval_batch(draft, p4, sid0, m4, 4).ok(), tag + " verify batch 4 (reject)");
    check(r->recurrent_state().stats().tx_backups == bk0 + 1u, tag + " no double backup on verify");
    check(r->rollback_recurrent_tx(tx, 8).ok(), tag + " rollback full reject");
    check(r->recurrent_state().stats().tx_rollbacks == rb0 + 1u, tag + " tx_rollbacks +1");
    check(eval_1(ctx, 0, draft[0], 8), tag + " replay 1");
    check(max_abs_diff(r->logits_data(-1), ref_l1.data(), n_vocab) <= 1e-4f, tag + " full reject parity");

    // Partial accept (1 accepted -> replay 2 total: draft[1] after draft[0]).
    check(r->begin_recurrent_tx(0, tx) == RecurrentStatus::Ok, tag + " begin partial tx");
    const int32_t p3[3] = {9, 10, 11};
    const uint8_t m3[3] = {1, 1, 1};
    check(r->eval_batch(draft + 1, p3, sid0, m3, 3).ok(), tag + " verify batch 3 (partial)");
    check(r->rollback_recurrent_tx(tx, 9).ok(), tag + " rollback partial");
    check(eval_1(ctx, 0, draft[1], 9), tag + " replay partial d1");
    check(max_abs_diff(r->logits_data(-1), ref_l2.data(), n_vocab) <= 1e-4f, tag + " partial accept parity");

    // Full accept (commit 2 remaining: draft[2], draft[3]).
    check(r->begin_recurrent_tx(0, tx) == RecurrentStatus::Ok, tag + " begin full-accept tx");
    const int32_t p2[2] = {10, 11};
    const uint8_t m2[2] = {1, 1};
    check(r->eval_batch(draft + 2, p2, sid0, m2, 2).ok(), tag + " verify batch 2 (accept)");
    r->commit_recurrent_tx(tx);
    check(!tx.valid, tag + " commit clears tx");
    check(max_abs_diff(r->logits_data(-1), ref_l4.data(), n_vocab) <= 1e-4f, tag + " full accept parity");

    // Multi-seq isolation: seq 1 completely untouched; then run QSA tx + rollback on seq 1.
    uint64_t s1_cs_after = 0;
    check(r->recurrent_state().compute_seq_checksum(1, s1_cs_after) == RecurrentStatus::Ok && s1_cs_after == s1_cs_before,
          tag + " seq 1 isolated from seq 0 tx/rollback/commit");
    const int32_t sid1[4] = {1, 1, 1, 1};
    check(r->begin_recurrent_tx(1, tx) == RecurrentStatus::Ok, tag + " seq 1 begin tx");
    check(r->eval_batch(draft, p4, sid1, m4, 4).ok(), tag + " seq 1 verify 4");
    check(r->rollback_recurrent_tx(tx, 8).ok(), tag + " seq 1 rollback");
    check(eval_1(ctx, 1, draft[0], 8), tag + " seq 1 replay 1");
    check(max_abs_diff(r->logits_data(-1), ref_l1.data(), n_vocab) <= 1e-4f, tag + " seq 1 QSA COW + tx parity");

    // Context limit fail-closed rollback.
    zwaan_context_t * tight_ctx = make_ctx(12, 1);
    auto * tr = tight_ctx->runner.get();
    check(zwaan_eval_prefill(tight_ctx, 0, prompt, 8, 0, true) == ZWAAN_STATUS_OK, tag + " tight prefill 8");
    const int32_t extra_pos[6] = {8, 9, 10, 11, 12, 13};
    const int32_t extra_tok[6] = {19, 21, 23, 25, 27, 29};
    const int32_t extra_sid[6] = {0, 0, 0, 0, 0, 0};
    const uint8_t extra_msk[6] = {1, 1, 1, 1, 1, 1};
    check(tr->begin_recurrent_tx(0, tx) == RecurrentStatus::Ok, tag + " tight begin tx");
    check(!tr->eval_batch(extra_tok, extra_pos, extra_sid, extra_msk, 6).ok(), tag + " tight overflow rejected");
    check(tr->rollback_recurrent_tx(tx, 8).ok() && tr->seq_n_used(0) == 8, tag + " tight rollback leaves pos=8");
    check(eval_1(tight_ctx, 0, draft[0], 8), tag + " tight post-rollback decode works");
    check(max_abs_diff(tr->logits_data(-1), ref_l1.data(), n_vocab) <= 1e-4f, tag + " tight post-rollback parity");

    // Speculative n-gram + SpecSession parity & EOS stop (both commit and rollback trim paths).
    const int32_t rep_prompt[] = {1, 5, 7, 5, 7, 5, 7, 5};
    zwaan_context_t * ng_ref = make_ctx(64, 1);
    zwaan_context_t * ng_on  = make_ctx(64, 1);
    zwaan_context_t * ss_ctx = make_ctx(64, 1);
    std::vector<zwaan_token_t> out_ref(16), out_on(16), out_ss(16);
    size_t g_ref = 0, g_on = 0, g_ss = 0;
    zwaan_spec_ngram_params_t np_off = zwaan_spec_ngram_default_params();
    zwaan_spec_ngram_params_t np_on  = zwaan_spec_ngram_default_params();
    np_on.enabled = true; np_on.n_gram_min = 2; np_on.n_gram_max = 3; np_on.max_draft_tokens = 3;
    zwaan_spec_ngram_stats_t ns_ref{}, ns_on{};
    check(zwaan_spec_ngram_generate(ng_ref, 0, rep_prompt, 8, 12, nullptr, 0, &np_off, out_ref.data(), out_ref.size(), &g_ref, &ns_ref) == ZWAAN_STATUS_OK,
          tag + " ngram off generate");
    check(zwaan_spec_ngram_generate(ng_on, 0, rep_prompt, 8, 12, nullptr, 0, &np_on, out_on.data(), out_on.size(), &g_on, &ns_on) == ZWAAN_STATUS_OK,
          tag + " ngram on generate");
    check(g_ref == g_on && std::equal(out_ref.begin(), out_ref.begin() + g_ref, out_on.begin()),
          tag + " ngram tx greedy parity");

    // EOS stop test using the first generated token as stop token.
    const zwaan_token_t stop_tok = (g_ref > 2) ? out_ref[2] : out_ref[0];
    zwaan_context_t * eos_ref = make_ctx(64, 1);
    zwaan_context_t * eos_on  = make_ctx(64, 1);
    size_t ge_ref = 0, ge_on = 0;
    std::vector<zwaan_token_t> oe_ref(16), oe_on(16);
    check(zwaan_spec_ngram_generate(eos_ref, 0, rep_prompt, 8, 12, &stop_tok, 1, &np_off, oe_ref.data(), oe_ref.size(), &ge_ref, nullptr) == ZWAAN_STATUS_OK,
          tag + " ngram eos off");
    check(zwaan_spec_ngram_generate(eos_on, 0, rep_prompt, 8, 12, &stop_tok, 1, &np_on, oe_on.data(), oe_on.size(), &ge_on, nullptr) == ZWAAN_STATUS_OK,
          tag + " ngram eos on");
    check(ge_ref == ge_on && std::equal(oe_ref.begin(), oe_ref.begin() + ge_ref, oe_on.begin()),
          tag + " ngram tx EOS parity");

    zwaan_spec_session_params_t sp = zwaan_spec_session_default_params();
    sp.mode = ZWAAN_SPEC_MODE_FORCE;
    sp.forced_method = ZWAAN_SPEC_METHOD_NGRAM;
    sp.max_draft_tokens = 3;
    zwaan_spec_session_t * sess = nullptr;
    zwaan_spec_session_stats_t sstat{};
    check(zwaan_spec_session_create(ss_ctx, nullptr, &sp, &sess) == ZWAAN_STATUS_OK && sess, tag + " spec session create");
    if (sess) {
        check(zwaan_spec_session_generate(sess, 0, rep_prompt, 8, 12, nullptr, 0, out_ss.data(), out_ss.size(), &g_ss, &sstat) == ZWAAN_STATUS_OK,
              tag + " spec session generate");
        check(g_ss == g_ref && std::equal(out_ref.begin(), out_ref.begin() + g_ref, out_ss.begin()),
              tag + " spec session tx greedy parity");
        zwaan_spec_session_free(sess);
    }

    zwaan_context_free(eos_on);
    zwaan_context_free(eos_ref);
    zwaan_context_free(ss_ctx);
    zwaan_context_free(ng_on);
    zwaan_context_free(ng_ref);
    zwaan_context_free(tight_ctx);
    zwaan_context_free(ctx);
    zwaan_context_free(ref_ctx);
    zwaan_model_free(model);
}

void test_hidden_capture_freshness(zwaan_engine_t * eng, const std::string & model_path) {
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = 0;
    zwaan_model_t * model = nullptr;
    check(zwaan_model_load(eng, model_path.c_str(), &mp, &model) == ZWAAN_STATUS_OK && model, "hc model load");
    if (!model) { return; }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = 32; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.kv_offload = false;
    zwaan_context_t * ctx = nullptr;
    check(zwaan_context_create(model, &cp, &ctx) == ZWAAN_STATUS_OK && ctx, "hc ctx create");
    if (!ctx) { zwaan_model_free(model); return; }
    auto * r = ctx->runner.get();
    r->set_hidden_capture_layers({-1, 0});
    check(r->hidden_capture_enabled(), "hidden_capture_enabled true");

    const int32_t pa[4] = {1, 2, 3, 4};
    const int32_t pb[4] = {9, 10, 11, 12};
    int32_t ne = 0, nt = 0;
    check(zwaan_eval_prefill(ctx, 0, pa, 4, 0, true) == ZWAAN_STATUS_OK, "hc prefill A");
    const float * ha = r->captured_hidden(-1, ne, nt);
    check(ha && ne == 64 && nt == 4 && finite_nz(ha, static_cast<size_t>(ne * nt)), "hc prefill A result_norm fresh");
    std::vector<float> va(ha, ha + ne * nt);
    const float * ha0 = r->captured_hidden(0, ne, nt);
    check(ha0 && ne == 64 && nt == 4 && finite_nz(ha0, static_cast<size_t>(ne * nt)), "hc prefill A l_out-0 fresh");
    std::vector<float> va0(ha0, ha0 + ne * nt);

    check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK, "hc reset");
    check(zwaan_eval_prefill(ctx, 0, pb, 4, 0, true) == ZWAAN_STATUS_OK, "hc prefill B");
    const float * hb = r->captured_hidden(-1, ne, nt);
    check(hb && ne == 64 && nt == 4 && finite_nz(hb, static_cast<size_t>(ne * nt)), "hc prefill B result_norm fresh");
    check(max_abs_diff(va.data(), hb, va.size()) > 1e-4f, "hc prefill B result_norm differs from A (not stale)");
    const float * hb0 = r->captured_hidden(0, ne, nt);
    check(hb0 && ne == 64 && nt == 4 && finite_nz(hb0, static_cast<size_t>(ne * nt)), "hc prefill B l_out-0 fresh");
    check(max_abs_diff(va0.data(), hb0, va0.size()) > 1e-4f, "hc prefill B l_out-0 differs from A (not stale)");

    check(zwaan_eval_decode(ctx, 0, 5, 4, true) == ZWAAN_STATUS_OK, "hc decode X");
    const float * hx = r->captured_hidden(-1, ne, nt);
    check(hx && ne == 64 && nt == 1 && finite_nz(hx, static_cast<size_t>(ne)), "hc decode X fresh");
    std::vector<float> vx(hx, hx + ne);

    check(zwaan_eval_decode(ctx, 0, 17, 5, true) == ZWAAN_STATUS_OK, "hc decode Y");
    const float * hy = r->captured_hidden(-1, ne, nt);
    check(hy && ne == 64 && nt == 1 && finite_nz(hy, static_cast<size_t>(ne)), "hc decode Y fresh");
    check(max_abs_diff(vx.data(), hy, vx.size()) > 1e-4f, "hc decode Y differs from X (not stale)");

    // P2-2: switching between two non-empty tap sets clears stale capture buffers immediately.
    check(r->set_hidden_capture_layers({-1}), "hc switch { -1, 0 } -> { -1 }");
    int32_t sne = -1, snt = -1;
    check(r->captured_hidden(0, sne, snt) == nullptr && sne == 0 && snt == 0,
          "hc stale l_out-0 buffer cleared on tap-set switch");

    // P0-2: transactional scheduler replacement under injected allocation failure.
    check(r->set_hidden_capture_layers({}), "hc reset to empty");
    r->set_sched_create_fail_next_for_test(true);
    check(!r->set_hidden_capture_layers({0}), "hc enable fails closed on sched alloc failure");
    check(!r->hidden_capture_enabled() && r->has_valid_scheduler(),
          "hc failure preserves old config and valid scheduler");
    check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK && zwaan_eval_prefill(ctx, 0, pa, 4, 0, true) == ZWAAN_STATUS_OK,
          "eval succeeds on preserved scheduler after hc failure");

    r->set_sched_create_fail_next_for_test(true);
    check(!r->set_routing_trace_enabled(true), "routing trace enable fails closed on sched alloc failure");
    check(!r->routing_trace_enabled() && r->has_valid_scheduler(),
          "routing trace failure preserves old config and valid scheduler");

    // P0-2: trace flip under injected failure returns OOM and preserves scheduler;
    // trace flip on success preserves both node_observer_ and abort_cb_.
    setenv("ZWAAN_PARITY_TRACE_LAYERS", "1", 1);
    zwaan_internal_policy_invalidate_cache();
    r->set_sched_create_fail_next_for_test(true);
    check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK, "reset before trace-flip fail");
    check(zwaan_eval_prefill(ctx, 0, pa, 4, 0, true) == ZWAAN_STATUS_OUT_OF_MEMORY,
          "trace flip alloc failure returns OOM");
    check(r->has_valid_scheduler(), "trace flip failure preserves valid scheduler");

    int obs_hits = 0;
    int abort_hits = 0;
    r->set_node_observer([&](const std::string &, const ggml_tensor *) { obs_hits++; });
    auto abort_fn = [](void * ud) -> bool {
        (*static_cast<int *>(ud))++;
        return false;
    };
    r->set_abort_callback(abort_fn, &abort_hits);
    const std::string tr_log = (std::filesystem::path(model_path).parent_path() / "rec_trace.log").string();
    std::fflush(stderr);
    const int saved_err = dup(STDERR_FILENO);
    FILE * trf = std::fopen(tr_log.c_str(), "w");
    if (trf) { dup2(fileno(trf), STDERR_FILENO); }
    check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK && zwaan_eval_prefill(ctx, 0, pa, 4, 0, true) == ZWAAN_STATUS_OK,
          "trace flip succeeds after clearing failure injection");
    std::fflush(stderr);
    if (saved_err >= 0) { dup2(saved_err, STDERR_FILENO); close(saved_err); }
    if (trf) { std::fclose(trf); }
    check(obs_hits > 0 && abort_hits > 0,
          "trace flip preserves node_observer_ and abort_cb_ on first eval");
    // P1-1: verify monolithic layer_trace emits full n_used topk & topw weights for [1, n_used, n_tokens].
    {
        auto parse_cnt = [](const std::string & line, const char * key) -> size_t {
            const size_t p = line.find(key);
            if (p == std::string::npos) { return 0u; }
            const size_t b = p + std::strlen(key);
            const size_t e = line.find(']', b);
            if (e == std::string::npos || e == b) { return 0u; }
            return static_cast<size_t>(std::count(line.begin() + static_cast<std::ptrdiff_t>(b),
                                                  line.begin() + static_cast<std::ptrdiff_t>(e), ',')) + 1u;
        };
        size_t n_tk = 0, n_tw = 0;
        if (FILE * f = std::fopen(tr_log.c_str(), "r")) {
            char line[1024];
            while (std::fgets(line, sizeof(line), f)) {
                std::string s(line);
                if (s.find("\"layer_trace\"") != std::string::npos &&
                    s.find("\"path\":\"monolithic\"") != std::string::npos &&
                    s.find("\"il\":0,") != std::string::npos) {
                    n_tk = parse_cnt(s, "\"topk\":[");
                    n_tw = parse_cnt(s, "\"topw\":[");
                    break;
                }
            }
            std::fclose(f);
        }
        check(n_tk == 2u && n_tw == 2u,
              "P1-1 monolithic layer_trace emits full topw (count=" + std::to_string(n_tw) + " vs topk=" + std::to_string(n_tk) + ")");
    }
    r->set_abort_callback(nullptr, nullptr);
    r->set_node_observer({});
    unsetenv("ZWAAN_PARITY_TRACE_LAYERS");
    zwaan_internal_policy_invalidate_cache();

    // P0-4 & P1-6: Qwen4 HC n_outputs==0 replay expands res_hc & computes full-row ResultNorm without lm_head;
    // eval_mixed_embeddings rejects hidden capture fail-closed.
    const int32_t last_il = static_cast<int32_t>(ctx->model->weights->arch().n_layers - 1);
    check(r->set_hidden_capture_layers({-4, 0, last_il, -1, -2, -3}), "hc enable full tap set for P0-4");
    const uint8_t m_all[4] = {1u, 1u, 1u, 1u};
    const uint8_t m_zero[4] = {0u, 0u, 0u, 0u};
    check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK && r->eval_tokens_masked(pa, 4, 0, m_all).ok(),
          "P0-4 ref eval n_outputs=4");
    std::vector<float> ref_m1, ref_m2, ref_m3, ref_last;
    int32_t rne = 0, rnt = 0;
    auto snap = [&](int32_t id, std::vector<float> & dst) {
        const float * p = r->captured_hidden(id, rne, rnt);
        if (p && rne > 0 && rnt == 4) { dst.assign(p, p + static_cast<size_t>(rne * rnt)); }
    };
    snap(-1, ref_m1); snap(-2, ref_m2); snap(-3, ref_m3); snap(last_il, ref_last);
    check(!ref_m1.empty() && !ref_m2.empty() && !ref_m3.empty() && !ref_last.empty(),
          "P0-4 ref full-row captures populated");

    check(zwaan_context_reset(ctx) == ZWAAN_STATUS_OK && r->eval_tokens_masked(pa, 4, 0, m_zero).ok(),
          "P0-4 replay eval n_outputs=0");
    auto chk_match = [&](int32_t id, const std::vector<float> & ref, const char * label) {
        int32_t cne = 0, cnt = 0;
        const float * p = r->captured_hidden(id, cne, cnt);
        check(p && cnt == 4 && static_cast<size_t>(cne * cnt) == ref.size() &&
              finite_nz(p, ref.size()) && max_abs_diff(p, ref.data(), ref.size()) < 1e-4f, label);
    };
    chk_match(last_il, ref_last, "P0-4 n_outputs=0 preserves l_out-(n_layers-1)");
    chk_match(-1, ref_m1, "P0-4 n_outputs=0 computes full-row ResultNorm without lm_head");
    chk_match(-2, ref_m2, "P0-4 n_outputs=0 preserves HyperConnResidual (-2)");
    chk_match(-3, ref_m3, "P0-4 n_outputs=0 computes collapsed PreNormFinal (-3)");

    // P1-6: eval_mixed_embeddings rejects hidden capture explicitly.
    std::vector<float> fake_emb(static_cast<size_t>(4 * 64), 0.1f);
    const int32_t fake_pos[4] = {0, 1, 2, 3};
    Qwen2Runner::MixedEmbeddingsInput mi{};
    mi.seq_id = 0; mi.tokens = pa; mi.embeddings = fake_emb.data();
    mi.kv_positions = fake_pos; mi.n_tokens = 4; mi.compute_last_logits = true;
    const auto mres = r->eval_mixed_embeddings(mi);
    check(mres.status == ExecStatus::Unsupported, "P1-6 eval_mixed_embeddings rejects hidden capture");

    zwaan_context_free(ctx);

    // P2-3: ZWAAN_EXPERT_CACHE_MODE / SLOTS validation rejects bad values.
    struct EnvCase { const char * k; const char * v; };
    const EnvCase bad_envs[] = {
        {"ZWAAN_EXPERT_CACHE_MODE", "bogus"},
        {"ZWAAN_EXPERT_CACHE_SLOTS", "-1"},
        {"ZWAAN_EXPERT_CACHE_SLOTS", "4294967296"},
        {"ZWAAN_EXPERT_CACHE_SLOTS", "12x"},
    };
    for (const auto & ec : bad_envs) {
        setenv(ec.k, ec.v, 1);
        zwaan_context_t * bctx = nullptr;
        const auto bst = zwaan_context_create(model, &cp, &bctx);
        check(bst == ZWAAN_STATUS_INVALID_ARGUMENT && bctx == nullptr,
              std::string("bad env rejected: ") + ec.k + "=" + ec.v);
        if (bctx) { zwaan_context_free(bctx); }
        unsetenv(ec.k);
    }

    zwaan_model_free(model);
}

} // namespace

int main() {
    ScopedTmpDir td;
    const std::string qsa_path = write_qwen4_qsa_fixture(td.file("qwen4_rtx_qsa.gguf"), 64);

    zwaan_engine_params_t ep{};
    ep.struct_size = sizeof(zwaan_engine_params_t);
    ep.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    zwaan_engine_t * eng = nullptr;
    check(zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK && eng, "engine create");
    if (eng) {
        test_store_tx_host_and_shadow();
        test_runner_tx_and_qsa(eng, qsa_path, false);
        test_runner_tx_and_qsa(eng, qsa_path, true);
        test_hidden_capture_freshness(eng, qsa_path);
        zwaan_engine_free(eng);
    }

    std::printf("test_zwaan_recurrent_tx: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
