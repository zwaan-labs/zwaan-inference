// Deterministic test-only mid-loop CPU_REPACK allocation failure & rollback verification.
// Uses GNU ld --wrap=ggml_backend_tensor_alloc so ZERO production fault-injection interfaces exist.

#include "zwaan_qwen2_runner.h"
#include "zwaan_residency.h"
#include "zwaan_routing_trace.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace zwaan::native;

namespace {

int  g_pass = 0;
int  g_fail = 0;
bool g_inject_repack_fail = false;
bool g_inject_native_fail = false;
int  g_fail_on_repack_call = 0;
int  g_repack_alloc_calls = 0;
int  g_repack_injected_fails = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

uint64_t fnv1a_bytes(const uint8_t * p, uint64_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

std::string write_q4_0_moe_fixture(const std::string & dir) {
    const std::string path = dir + "/tiny_qwen3moe_q4_0.gguf";
    gguf_context * gc = gguf_init_empty();
    // Sized so every *_exps.weight tensor is 72 KiB (>> 4 KiB page) to guarantee interior mmap reclaim.
    const int64_t n_embd = 256, n_head = 4, n_kv = 2, hd = 64, n_vocab = 64;
    const int64_t n_layers = 2, n_exp = 4, n_used = 2, n_ff_exp = 128;

    gguf_set_val_str(gc, "general.architecture", "qwen3moe");
    gguf_set_val_str(gc, "general.name", "tiny-q4-0-moe-rollback");
    gguf_set_val_u32(gc, "qwen3moe.block_count", n_layers);
    gguf_set_val_u32(gc, "qwen3moe.context_length", 256);
    gguf_set_val_u32(gc, "qwen3moe.embedding_length", n_embd);
    gguf_set_val_u32(gc, "qwen3moe.feed_forward_length", n_ff_exp);
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count", n_head);
    gguf_set_val_u32(gc, "qwen3moe.attention.head_count_kv", n_kv);
    gguf_set_val_u32(gc, "qwen3moe.attention.key_length", hd);
    gguf_set_val_u32(gc, "qwen3moe.attention.value_length", hd);
    gguf_set_val_f32(gc, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(gc, "qwen3moe.rope.freq_base", 10000.0f);
    gguf_set_val_u32(gc, "qwen3moe.vocab_size", n_vocab);
    gguf_set_val_u32(gc, "qwen3moe.expert_count", n_exp);
    gguf_set_val_u32(gc, "qwen3moe.expert_used_count", n_used);
    gguf_set_val_u32(gc, "qwen3moe.expert_feed_forward_length", n_ff_exp);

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
    gguf_set_val_bool(gc, "tokenizer.ggml.add_bos_token", false);

    ggml_init_params gp{16ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    uint64_t seed = 0x123456789ABCDEF0ULL;
    auto next_f32 = [&](float amp) -> float {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    };

    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float amp, bool fill_one = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                        : (ne.size() == 2) ? ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1])
                                           : ggml_new_tensor_3d(tc, GGML_TYPE_F32, ne[0], ne[1], ne[2]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; ++i) { p[i] = fill_one ? 1.0f : next_f32(amp); }
        gguf_add_tensor(gc, t);
    };

    std::vector<std::vector<uint8_t>> qbufs;
    auto add_q4_0_3d = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, float amp) {
        ggml_tensor * t = ggml_new_tensor_3d(tc, GGML_TYPE_Q4_0, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::vector<float> src(static_cast<size_t>(ne0 * ne1 * ne2));
        for (auto & v : src) { v = next_f32(amp); }
        const size_t qsz = ggml_nbytes(t);
        qbufs.emplace_back(qsz);
        const size_t written = ggml_quantize_chunk(
            GGML_TYPE_Q4_0, src.data(), qbufs.back().data(), 0, ne1 * ne2, ne0, nullptr);
        check(written == qsz, "ggml_quantize_chunk size for " + name);
        std::memcpy(t->data, qbufs.back().data(), qsz);
        gguf_add_tensor(gc, t);
    };

    add_f32("token_embd.weight", {n_embd, n_vocab}, 0.15f);
    add_f32("output_norm.weight", {n_embd}, 0.0f, true);
    add_f32("output.weight", {n_embd, n_vocab}, 0.10f);
    for (int64_t il = 0; il < n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add_f32(p + "attn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "attn_q.weight", {n_embd, n_head * hd}, 0.05f);
        add_f32(p + "attn_k.weight", {n_embd, n_kv * hd}, 0.05f);
        add_f32(p + "attn_v.weight", {n_embd, n_kv * hd}, 0.05f);
        add_f32(p + "attn_output.weight", {n_head * hd, n_embd}, 0.05f);
        add_f32(p + "attn_q_norm.weight", {hd}, 0.0f, true);
        add_f32(p + "attn_k_norm.weight", {hd}, 0.0f, true);
        add_f32(p + "ffn_norm.weight", {n_embd}, 0.0f, true);
        add_f32(p + "ffn_gate_inp.weight", {n_embd, n_exp}, 0.10f);
        add_q4_0_3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_exp, 0.08f);
        add_q4_0_3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_exp, 0.08f);
        add_q4_0_3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_exp, 0.08f);
    }

    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

bool run_forward(const NativeWeightModel & model, std::vector<float> & out_logits, int32_t & out_tok) {
    Qwen2ContextConfig cc{};
    cc.n_ctx = 64;
    cc.n_ubatch = 32;
    cc.n_threads = 2;
    cc.n_threads_batch = 2;
    cc.kv_offload = false;
    cc.paged_kv = true;
    cc.paged_block_size = 16;
    cc.attn_dispatch = AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> r;
    if (!Qwen2Runner::create(model, cc, r).ok() || !r) { return false; }
    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21};
    if (!r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok()) { return false; }
    const float * lg = r->logits_data(-1);
    if (!lg) { return false; }
    const int32_t nv = r->vocab_size();
    out_logits.assign(lg, lg + nv);
    for (float v : out_logits) {
        if (!std::isfinite(v)) { return false; }
    }
    return r->sample_greedy(-1, out_tok).ok() && out_tok >= 0;
}

void verify_model_exps_mmap(
        const NativeWeightModel & model,
        const std::unordered_map<std::string, uint64_t> & ref_csums,
        const std::string & tag) {
    size_t seen = 0;
    for (const auto & lw : model.layers()) {
        for (ggml_tensor * t : {lw.ffn_gate_exps, lw.ffn_up_exps, lw.ffn_down_exps}) {
            check(t != nullptr && t->buffer != nullptr, tag + ": expert tensor allocated");
            if (!t || !t->buffer) { continue; }
            const char * bname = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
            check(bname && std::strcmp(bname, "CPU_REPACK") != 0,
                  tag + ": rolled-back tensor must NOT stay on CPU_REPACK (" + t->name + ")");
            const TensorDesc * td = model.gguf().find_tensor(t->name);
            const uint8_t * mp = td ? model.gguf().tensor_data(*td) : nullptr;
            check(td && mp && t->data == mp, tag + ": tensor owns original mmap pointer (" + t->name + ")");
            if (td && mp) {
                const uint64_t csum = fnv1a_bytes(mp, td->nbytes);
                check(csum == ref_csums.at(t->name), tag + ": mmap bytes intact after reclaim/rollback (" + t->name + ")");
            }
            ++seen;
        }
    }
    check(seen == ref_csums.size(), tag + ": checked all expert tensors");
}

} // namespace

extern "C" enum ggml_status __real_ggml_backend_tensor_alloc(
        ggml_backend_buffer_t buffer,
        struct ggml_tensor *  tensor,
        void *                addr);

extern "C" enum ggml_status __wrap_ggml_backend_tensor_alloc(
        ggml_backend_buffer_t buffer,
        struct ggml_tensor *  tensor,
        void *                addr) {
    if (g_inject_repack_fail && buffer) {
        const char * bname = ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
        const bool is_repack = (g_inject_repack_fail && bname && std::strcmp(bname, "CPU_REPACK") == 0);
        const bool is_native_exps = (g_inject_native_fail && tensor && tensor->name[0] != '\0' &&
                                     std::strstr(tensor->name, "_exps.weight") != nullptr &&
                                     bname && std::strcmp(bname, "CPU_Mapped") == 0);
        if (is_repack || is_native_exps) {
            ++g_repack_alloc_calls;
            if (g_repack_alloc_calls == g_fail_on_repack_call) {
                ++g_repack_injected_fails;
                if (is_native_exps) { g_inject_native_fail = false; }
                return GGML_STATUS_ALLOC_FAILED;
            }
        }
    }
    return __real_ggml_backend_tensor_alloc(buffer, tensor, addr);
}

int main() {
    ensure_ggml_backends_loaded();
    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_rp_rb_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end());
    dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp for repack rollback fixture");
    if (!dptr) { return 1; }
    const std::string dir(dptr);
    const std::string fpath = write_q4_0_moe_fixture(dir);

    // 1. Baseline non-repack mmap load + checksums + reference inference.
    std::unordered_map<std::string, uint64_t> ref_csums;
    std::vector<float> ref_logits;
    int32_t ref_tok = -1;
    {
        unsetenv("ZWAAN_CPU_REPACK");
        WeightMaterializeOptions opt{};
        opt.use_mmap = true;
        opt.n_gpu_layers = 0;
        opt.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> m;
        auto lr = NativeWeightModel::load(fpath, opt, m);
        check(lr.ok && m != nullptr, "baseline mmap load: " + lr.error);
        if (!lr.ok || !m) { std::filesystem::remove_all(dir); return 1; }
        for (const auto & td : m->gguf().tensors()) {
            if (td.name.find("_exps.weight") != std::string::npos) {
                const uint8_t * mp = m->gguf().tensor_data(td);
                check(mp != nullptr, "baseline mmap ptr");
                ref_csums[td.name] = fnv1a_bytes(mp, td.nbytes);
            }
        }
        check(ref_csums.size() == 6u, "expected 6 Q4_0 MoE expert tensors");
        check(run_forward(*m, ref_logits, ref_tok), "baseline forward pass");
    }

    // 2. Inject mid-loop CPU_REPACK alloc failure on call #2 (after tensor #0 repacked & reclaimed!).
    setenv("ZWAAN_CPU_REPACK", "1", 1);
    {
        g_inject_repack_fail = true;
        g_fail_on_repack_call = 2;
        g_repack_alloc_calls = 0;
        g_repack_injected_fails = 0;

        WeightMaterializeOptions opt{};
        opt.use_mmap = true;
        opt.n_gpu_layers = 0;
        opt.offload_routed_experts = false;
        opt.reclaim_repacked_sources = true;
        std::unique_ptr<NativeWeightModel> m;
        auto lr = NativeWeightModel::load(fpath, opt, m);
        g_inject_repack_fail = false;

        check(lr.ok && m != nullptr, "rollback load must succeed via mmap fallback: " + lr.error);
        check(g_repack_alloc_calls == 2 && g_repack_injected_fails == 1,
              "fault injection must fire exactly on CPU_REPACK call #2");
        if (lr.ok && m) {
            const auto & st = m->stats();
            check(st.repack_anon_bytes == 0, "rollback repack_anon_bytes must be 0");
            check(st.repack_source_reclaimed_bytes == 0, "rollback repack_source_reclaimed_bytes must be 0");
            check(st.repack_skipped_reason == RepackSkipReason::MidLoopRollback,
                  "rollback must report MidLoopRollback skip reason");
            check(st.repack_madv_requested_bytes > 0, "rollback must record madv_requested_bytes for tensor #0");
            check(st.repack_fadv_evicted_tensors + st.repack_fadv_skipped_tensors >= 1u,
                  "rollback must record per-tensor fadvise outcome");
            check(st.cpu_copied_tensors == 0 && st.cpu_copied_bytes == 0, "rollback cpu_copied_* must be 0");
            check(st.host_reclaimed_bytes > 0, "tensor #0 source mmap reclaim must be credited to host_reclaimed_bytes");
            check(st.cpu_zero_copy_tensors > 0, "rollback must bind zero-copy mmap tensors");

            const ResidencySnapshot rsnap = m->residency().snapshot(zwaan_probe_host_memory());
            check(rsnap.anon_repacked_bytes == 0, "residency anon_repacked_bytes must be 0 after rollback");
            const uint64_t domain_sum = rsnap.file_lazy_total_bytes + rsnap.file_streaming_total_bytes +
                                        rsnap.anon_repacked_bytes + rsnap.device_offloaded_bytes;
            check(domain_sum == m->gguf().total_tensor_bytes(), "residency domain_sum must stay exact after rollback");

            verify_model_exps_mmap(*m, ref_csums, "rollback");

            std::vector<float> rb_logits;
            int32_t rb_tok = -1;
            check(run_forward(*m, rb_logits, rb_tok), "inference after rollback must succeed");
            check(rb_tok == ref_tok && rb_logits == ref_logits,
                  "rolled-back mmap inference must match baseline bit-for-bit");
        }
    }

    // 3. Subsequent clean retry with ZWAAN_CPU_REPACK=1 must succeed on CPU_REPACK.
    {
        WeightMaterializeOptions opt{};
        opt.use_mmap = true;
        opt.n_gpu_layers = 0;
        opt.offload_routed_experts = false;
        opt.reclaim_repacked_sources = true;
        std::unique_ptr<NativeWeightModel> m;
        auto lr = NativeWeightModel::load(fpath, opt, m);
        check(lr.ok && m != nullptr, "retry repack load: " + lr.error);
        if (lr.ok && m) {
            const auto & st = m->stats();
            check(st.repack_anon_bytes > 0, "retry must allocate CPU_REPACK anon buffer");
            check(st.repack_source_reclaimed_bytes > 0, "retry must reclaim repacked source mmap pages");
            check(st.repack_skipped_reason == RepackSkipReason::None, "retry must report skip reason none");
            check(st.repack_madv_requested_bytes == st.repack_source_reclaimed_bytes,
                  "retry madv_requested_bytes matches repack_source_reclaimed_bytes");
            const ResidencySnapshot rsnap = m->residency().snapshot(zwaan_probe_host_memory());
            check(rsnap.anon_repacked_bytes > 0, "retry residency must classify repacked experts as AnonRepacked");

            std::vector<float> rp_logits;
            int32_t rp_tok = -1;
            check(run_forward(*m, rp_logits, rp_tok), "inference after retry repack must succeed");
            float mad = 0.0f;
            for (size_t i = 0; i < rp_logits.size(); ++i) {
                mad = std::max(mad, std::fabs(rp_logits[i] - ref_logits[i]));
            }
            check(mad < 1e-2f, "retry CPU_REPACK logits close to baseline (mad=" + std::to_string(mad) + ")");
        }
    }

    // 4. Repeated rollback + retry load/unload lifecycle (5 cycles).
    for (int cyc = 0; cyc < 5; ++cyc) {
        g_inject_repack_fail = true;
        g_fail_on_repack_call = 2 + (cyc % 3); // vary failure tensor across cycles
        g_repack_alloc_calls = 0;
        g_repack_injected_fails = 0;
        WeightMaterializeOptions opt{};
        opt.use_mmap = true;
        opt.n_gpu_layers = 0;
        opt.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> m_rb;
        auto lr_rb = NativeWeightModel::load(fpath, opt, m_rb);
        g_inject_repack_fail = false;
        check(lr_rb.ok && m_rb && g_repack_injected_fails == 1 && m_rb->stats().repack_anon_bytes == 0,
              "lifecycle rollback cycle " + std::to_string(cyc));
        verify_model_exps_mmap(*m_rb, ref_csums, "cyc_rb_" + std::to_string(cyc));
        m_rb.reset();

        std::unique_ptr<NativeWeightModel> m_ok;
        auto lr_ok = NativeWeightModel::load(fpath, opt, m_ok);
        check(lr_ok.ok && m_ok && m_ok->stats().repack_anon_bytes > 0,
              "lifecycle retry cycle " + std::to_string(cyc));
    }

    // 4b. D-04 native ZwaanBlockQ4_0x8 mid-loop tensor_alloc failure rollback.
    {
        setenv("ZWAAN_CPU_REPACK", "native", 1);
        g_inject_repack_fail = true;
        g_inject_native_fail = true;
        g_fail_on_repack_call = 2;
        g_repack_alloc_calls = 0;
        g_repack_injected_fails = 0;
        WeightMaterializeOptions opt{};
        opt.use_mmap = true;
        opt.n_gpu_layers = 0;
        opt.offload_routed_experts = false;
        opt.reclaim_repacked_sources = true;
        std::unique_ptr<NativeWeightModel> m_nrb;
        auto lr_nrb = NativeWeightModel::load(fpath, opt, m_nrb);
        g_inject_repack_fail = false;
        g_inject_native_fail = false;
        check(lr_nrb.ok && m_nrb && g_repack_injected_fails == 1 &&
              m_nrb->stats().repack_native_q40_tensors == 0 &&
              m_nrb->stats().repack_anon_bytes == 0 &&
              m_nrb->stats().repack_skipped_reason == RepackSkipReason::MidLoopRollback,
              "D-04 native mid-loop rollback restores zero-copy mmap cleanly");
        if (lr_nrb.ok && m_nrb) {
            verify_model_exps_mmap(*m_nrb, ref_csums, "native_rollback");
            std::vector<float> nrb_logits;
            int32_t nrb_tok = -1;
            check(run_forward(*m_nrb, nrb_logits, nrb_tok) && nrb_tok == ref_tok && nrb_logits == ref_logits,
                  "D-04 native rolled-back inference matches baseline bit-exact");
        }
        unsetenv("ZWAAN_CPU_REPACK");
    }

    unsetenv("ZWAAN_CPU_REPACK");

    // 5. Phase A.1/A.2/A.3 checks: not_requested reason, routing ring wrap/boundedness, ARGETRC v1 header.
    {
        WeightMaterializeOptions opt{};
        opt.use_mmap = true;
        opt.n_gpu_layers = 0;
        opt.offload_routed_experts = false;
        std::unique_ptr<NativeWeightModel> m_nr;
        auto lr_nr = NativeWeightModel::load(fpath, opt, m_nr);
        check(lr_nr.ok && m_nr && m_nr->stats().repack_skipped_reason == RepackSkipReason::NotRequested,
              "unset ZWAAN_CPU_REPACK reports not_requested");

        RoutingRingBuffer rb;
        check(rb.bytes_allocated() == 0 && rb.capacity() == 0, "disabled ring allocates 0 bytes");
        rb.reserve(3);
        check(rb.capacity() == 3 && rb.bytes_allocated() == 3u * sizeof(RoutingRingEntry),
              "ring buffer bounded allocation");
        for (uint32_t i = 0; i < 5; ++i) {
            RoutingRingEntry e{};
            e.step = i;
            e.layer = static_cast<uint16_t>(i % 2);
            e.k = 2;
            e.phase = kRoutingPhaseDecode;
            e.ids[0] = static_cast<int32_t>(i * 10);
            e.ids[1] = static_cast<int32_t>(i * 10 + 1);
            rb.push(e);
        }
        check(rb.size() == 3 && rb.pushed() == 5 && rb.dropped() == 2,
              "ring overwrites oldest and tracks dropped count");
        std::vector<RoutingRingEntry> snap;
        rb.snapshot(snap);
        check(snap.size() == 3 && snap[0].step == 2 && snap[1].step == 3 && snap[2].step == 4,
              "ring snapshot preserves chronological order after wrap");
        const std::string tpath = dir + "/ring_test.bin";
        check(rb.write_argetrc_v1(tpath, 2, 4, 2, "test-fp", 1u), "write_argetrc_v1 succeeds");
        check(std::filesystem::file_size(tpath) == sizeof(RoutingTraceFileHeader) + 3u * sizeof(RoutingRingEntry),
              "ARGETRC v1 file size exact");

        check(RoutingRingBuffer::clamp_capacity(0) == 1u, "clamp lower bound");
        check(RoutingRingBuffer::clamp_capacity(kRoutingRingMaxCap + 99u) == kRoutingRingMaxCap, "clamp upper bound");

        // Verify disabled-mode vs enabled-mode routing ring parity on synthetic Q4_0 MoE model.
        if (lr_nr.ok && m_nr) {
            Qwen2ContextConfig cc{};
            cc.n_ctx = 64; cc.n_ubatch = 32; cc.n_threads = 2; cc.n_threads_batch = 2;
            cc.kv_offload = false; cc.paged_kv = true; cc.paged_block_size = 16;
            cc.attn_dispatch = AttentionDispatch::Standard;
            cc.enable_routing_trace = true; cc.routing_ring_capacity = 64; cc.enable_phase_timers = true;
            std::unique_ptr<Qwen2Runner> r;
            check(Qwen2Runner::create(*m_nr, cc, r).ok() && r, "create runner with ring+timers");
            if (r) {
                const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21};
                check(r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok(), "ring eval prefill");
                int32_t tok = -1;
                check(r->sample_greedy(-1, tok).ok(), "ring sample greedy");
                const float * lg = r->logits_data(-1);
                std::vector<float> rt_logits(lg, lg + r->vocab_size());
                check(tok == ref_tok && rt_logits == ref_logits, "routing ring + timers bit-exact parity");
                const RunnerStats rst = r->stats();
                check(rst.routing_ring_pushed == 2u && rst.routing_ring_dropped == 0u && rst.routing_ring_bytes > 0,
                      "routing ring captured 2 layer entries");
                check(rst.phase_eval_count == 1u && rst.phase_compute_sync_us > 0,
                      "phase timers incremented eval count");
                std::vector<RoutingRingEntry> drained;
                check(r->drain_routing_ring(drained) == 2u && drained[0].layer == 0 && drained[1].layer == 1,
                      "drained routing entries cover layers 0 and 1");
            }
        }
    }

    std::filesystem::remove_all(dir);
    std::printf("RESULT test_zwaan_repack_rollback: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
