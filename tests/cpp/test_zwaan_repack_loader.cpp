// Unit tests for Z6.4 parallel selective CPU_REPACK loader, dynamic headroom planner,
// Q2_K rejection, ExpertCache raw-slice coexistence, and Z6.5 PLE defer hook.

#include "zwaan_engine.h"
#include "zwaan_expert_cache.h"
#include "zwaan_native_abi_internal.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_repack_loader.h"
#include "zwaan_residency.h"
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
#include <vector>

#if !defined(_WIN32)
#  include <unistd.h>
#endif

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

uint64_t fnv1a(const uint8_t * p, uint64_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (uint64_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

std::string write_moe_fixture(const std::string & dir, const std::string & fname, ggml_type exp_type, int64_t n_layers) {
    const std::string path = dir + "/" + fname;
    gguf_context * gc = gguf_init_empty();
    const int64_t n_embd = 256, n_head = 4, n_kv = 2, hd = 64, n_vocab = 64;
    const int64_t n_exp = 4, n_used = 2, n_ff_exp = 256;

    gguf_set_val_str(gc, "general.architecture", "qwen3moe");
    gguf_set_val_str(gc, "general.name", fname.c_str());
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

    ggml_init_params gp{64ULL << 20, nullptr, false};
    ggml_context * tc = ggml_init(gp);
    uint64_t seed = 0xCAFEBABE12345678ULL;
    auto next_f32 = [&](float amp) -> float {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return (static_cast<float>(seed & 0xFFFFu) / 32768.0f - 1.0f) * amp;
    };

    auto add_f32 = [&](const std::string & name, std::vector<int64_t> ne, float amp, bool fill_one = false) {
        ggml_tensor * t = (ne.size() == 1) ? ggml_new_tensor_1d(tc, GGML_TYPE_F32, ne[0])
                                           : ggml_new_tensor_2d(tc, GGML_TYPE_F32, ne[0], ne[1]);
        ggml_set_name(t, name.c_str());
        float * p = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) { p[i] = fill_one ? 1.0f : next_f32(amp); }
        gguf_add_tensor(gc, t);
    };

    std::vector<std::vector<uint8_t>> qbufs;
    auto add_q3d = [&](const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2, float amp) {
        ggml_tensor * t = ggml_new_tensor_3d(tc, exp_type, ne0, ne1, ne2);
        ggml_set_name(t, name.c_str());
        std::vector<float> src(static_cast<size_t>(ne0 * ne1 * ne2));
        for (auto & v : src) { v = next_f32(amp); }
        const size_t qsz = ggml_nbytes(t);
        qbufs.emplace_back(qsz);
        const bool ok_q = (ne0 % ggml_blck_size(exp_type)) == 0;
        check(ok_q, "ne0 divisible by blck_size for " + name);
        if (ok_q) {
            const size_t written = ggml_quantize_chunk(exp_type, src.data(), qbufs.back().data(), 0, ne1 * ne2, ne0, nullptr);
            check(written == qsz, "quantize chunk size for " + name);
            std::memcpy(t->data, qbufs.back().data(), qsz);
        }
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
        add_q3d(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_exp, 0.08f);
        add_q3d(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_exp, 0.08f);
        add_q3d(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_exp, 0.08f);
    }

    gguf_write_to_file(gc, path.c_str(), false);
    ggml_free(tc);
    gguf_free(gc);
    return path;
}

bool run_forward(const NativeWeightModel & model, std::vector<float> & out_logits) {
    Qwen2ContextConfig cc{};
    cc.n_ctx = 64; cc.n_ubatch = 32; cc.n_threads = 2; cc.n_threads_batch = 2;
    cc.kv_offload = false; cc.paged_kv = true; cc.paged_block_size = 16;
    cc.attn_dispatch = AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> r;
    if (!Qwen2Runner::create(model, cc, r).ok() || !r) { return false; }
    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21};
    if (!r->eval_tokens(prompt.data(), prompt.size(), 0, true).ok()) { return false; }
    const float * lg = r->logits_data(-1);
    if (!lg) { return false; }
    out_logits.assign(lg, lg + r->vocab_size());
    return true;
}

} // namespace

int main() {
    ensure_ggml_backends_loaded();

    // 1. Dynamic headroom planner unit tests (no hardcoded 4 GiB constant).
    {
        ZwaanHostMemorySnapshot ok{};
        ok.mem_total_bytes     = 32ULL << 30;
        ok.mem_available_bytes = 16ULL << 30;
        ok.swap_total_bytes    = 4ULL << 30;
        ok.swap_free_bytes     = 4ULL << 30;
        // 12 GiB repack footprint: dynamic reserve = max(6%*32GiB = 1.92 GiB, 12GiB/16 = 0.75 GiB) < 4 GiB!
        const auto p = plan_cpu_repack_headroom(ok, 12ULL << 30, 256ULL << 20, 4, 60, false);
        check(p.allowed && p.skip_reason == RepackSkipReason::None, "headroom allows 12 GiB repack in 16 GiB avail");
        check(p.reserve_bytes < (4ULL << 30), "dynamic reserve replaces hardcoded 4 GiB floor");
        check(p.workers == 4, "headroom allows full 4 parallel workers when slack suffices");

        // Tight slack clamps workers down to fit concurrent source pages safely.
        ok.mem_available_bytes = (12ULL << 30) + p.reserve_bytes + (512ULL << 20);
        const auto p_clamp = plan_cpu_repack_headroom(ok, 12ULL << 30, 256ULL << 20, 8, 60, false);
        check(p_clamp.allowed && p_clamp.workers == 2, "tight slack clamps workers from 8 to 2");

        // Fail closed on swap/memory pressure.
        ZwaanHostMemorySnapshot press = ok;
        press.swap_free_bytes = 0;
        check(!plan_cpu_repack_headroom(press, 1ULL << 30, 64ULL << 20, 4, 12, false).allowed &&
              plan_cpu_repack_headroom(press, 1ULL << 30, 64ULL << 20, 4, 12, false).skip_reason == RepackSkipReason::MemoryPressure,
              "pressure fails closed with MemoryPressure");

        // Fail closed on unknown avail RAM.
        ZwaanHostMemorySnapshot unk{};
        check(plan_cpu_repack_headroom(unk, 1ULL << 30, 64ULL << 20, 4, 12, false).skip_reason == RepackSkipReason::AvailUnknown,
              "unknown avail RAM fails closed with AvailUnknown");

        // Overflow and empty candidate list.
        check(plan_cpu_repack_headroom(ok, 1ULL << 30, 64ULL << 20, 4, 0, false).skip_reason == RepackSkipReason::NoCandidates,
              "empty candidates returns NoCandidates");
        check(plan_cpu_repack_headroom(ok, UINT64_MAX - 16, 64ULL << 20, 4, 4, false).skip_reason == RepackSkipReason::SizeOverflow,
              "overflow returns SizeOverflow");
        check(plan_cpu_repack_headroom(ok, 1024, 1024, 4, 4, true).skip_reason == RepackSkipReason::SizeOverflow,
              "repack_overflow flag returns SizeOverflow");
    }

    std::string dtmpl = (std::filesystem::temp_directory_path() / "zwaan_rp_par_XXXXXX").string();
    std::vector<char> dbuf(dtmpl.begin(), dtmpl.end());
    dbuf.push_back('\0');
    char * dptr = mkdtemp(dbuf.data());
    check(dptr != nullptr, "mkdtemp");
    if (!dptr) { return 1; }
    const std::string dir(dptr);

    const std::string q4_0_path = write_moe_fixture(dir, "q4_0_6l.gguf", GGML_TYPE_Q4_0, 6);
    const std::string q4_k_path = write_moe_fixture(dir, "q4_k_4l.gguf", GGML_TYPE_Q4_K, 4);
    const std::string q2_k_path = write_moe_fixture(dir, "q2_k_2l.gguf", GGML_TYPE_Q2_K, 2);

    // 2. Only run live CPU_REPACK test when host is not under memory/swap pressure (fail-closed verified above).
    const ZwaanHostMemorySnapshot live = zwaan_probe_host_memory();
    const bool host_normal = (live.pressure_level() == ZWAAN_PRESSURE_NORMAL && live.effective_available_bytes() > 0);
    setenv("ZWAAN_CPU_REPACK", "1", 1);

    if (host_normal) {
        // 1T vs 4T parallel Q4_0 repack must be bit-exact and reclaim clean mmap source pages.
        std::vector<float> logits_1t, logits_4t;
        uint64_t raw_hash_before = 0;
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            opt.reclaim_repacked_sources = true;
            opt.repack_threads = 1;
            std::unique_ptr<NativeWeightModel> m1;
            auto r1 = NativeWeightModel::load(q4_0_path, opt, m1);
            check(r1.ok && m1 && m1->stats().repack_anon_bytes > 0, "1T Q4_0 repack load ok");
            if (m1) {
                const TensorDesc * td = m1->gguf().find_tensor("blk.0.ffn_gate_exps.weight");
                const uint8_t * mp = td ? m1->gguf().tensor_data(*td) : nullptr;
                if (td && mp) { raw_hash_before = fnv1a(mp, td->nbytes); }
                check(run_forward(*m1, logits_1t), "1T forward ok");
            }
        }
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            opt.reclaim_repacked_sources = true;
            opt.repack_threads = 4;
            std::unique_ptr<NativeWeightModel> m4;
            auto r4 = NativeWeightModel::load(q4_0_path, opt, m4);
            check(r4.ok && m4 && m4->stats().repack_anon_bytes > 0, "4T parallel Q4_0 repack load ok");
            if (m4) {
                check(m4->stats().repack_source_reclaimed_bytes > 0, "4T repack reclaimed mmap source pages");
                check(!m4->layers().empty() && m4->layers()[0].ffn_gate_exps != nullptr &&
                          is_host_or_cpu_repack_buffer(m4->layers()[0].ffn_gate_exps->buffer),
                      "CPU_REPACK buffer recognized as CPU-resident host buffer");
                check(!m4->layers().empty() && m4->layers()[0].ffn_gate_exps != nullptr &&
                          !ggml_backend_buffer_is_host(m4->layers()[0].ffn_gate_exps->buffer),
                      "regression guard: GGML CPU_REPACK reports is_host()==false");
                // Verify raw un-repacked GGUF slice remains readable for ExpertCache coexistence!
                const TensorDesc * td = m4->gguf().find_tensor("blk.0.ffn_gate_exps.weight");
                if (td) {
                    std::vector<uint8_t> raw_buf(static_cast<size_t>(td->nbytes));
                    const auto rerr = m4->gguf().read_tensor_slice(*td, 0, td->nbytes, raw_buf.data());
                    check(rerr.ok(), "raw slice read succeeds while CPU_REPACK active (ExpertCache coexistence)");
                    check(fnv1a(raw_buf.data(), raw_buf.size()) == raw_hash_before,
                          "raw GGUF slice bytes match original hash after reclaim");
                }
                check(run_forward(*m4, logits_4t), "4T forward ok");
                check(logits_1t == logits_4t, "4T parallel repack logits bit-exact vs 1T");
            }
        }

        // Q4_K must be accepted by CPU_REPACK.
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            opt.repack_threads = 4;
            std::unique_ptr<NativeWeightModel> mk;
            auto rk = NativeWeightModel::load(q4_k_path, opt, mk);
            check(rk.ok && mk && mk->stats().repack_anon_bytes > 0, "Q4_K parallel repack accepted");
        }

        // Q2_K MUST remain strictly rejected!
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            opt.repack_threads = 4;
            std::unique_ptr<NativeWeightModel> m2;
            auto r2 = NativeWeightModel::load(q2_k_path, opt, m2);
            check(r2.ok && m2 && m2->stats().repack_anon_bytes == 0 &&
                  m2->stats().repack_skipped_reason == RepackSkipReason::NoCandidates,
                  "Q2_K must stay rejected by CPU_REPACK (NoCandidates)");
        }
    } else {
        // Host currently under pressure (e.g. full swap): verify live loader fails closed cleanly!
        WeightMaterializeOptions opt{};
        opt.offload_routed_experts = false;
        opt.repack_threads = 4;
        std::unique_ptr<NativeWeightModel> mp;
        auto rp = NativeWeightModel::load(q4_0_path, opt, mp);
        check(rp.ok && mp && mp->stats().repack_anon_bytes == 0 &&
              mp->stats().repack_skipped_reason == RepackSkipReason::MemoryPressure,
              "live loader fails closed with MemoryPressure when host pressure != NORMAL");
        std::printf("INFO skipped live repack execution (host pressure=%d, swap_free=%zu MiB)\n",
                    static_cast<int>(live.pressure_level()), live.swap_free_bytes >> 20);
    }

    unsetenv("ZWAAN_CPU_REPACK");

    // 2b. D-04 Native ZwaanBlockQ4_0x8 path (ZWAAN_CPU_REPACK=native) on unmodified GGML.
    if (host_normal) {
        std::vector<float> logits_mmap, logits_nat1, logits_nat4;
        uint64_t raw_hash_orig = 0;
        {
            setenv("ZWAAN_CPU_REPACK", "0", 1);
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            std::unique_ptr<NativeWeightModel> mm;
            auto rm = NativeWeightModel::load(q4_0_path, opt, mm);
            check(rm.ok && mm && mm->stats().repack_native_q40_tensors == 0, "D-04 native off baseline load ok");
            if (mm) {
                const TensorDesc * td = mm->gguf().find_tensor("blk.0.ffn_gate_exps.weight");
                const uint8_t * mp = td ? mm->gguf().tensor_data(*td) : nullptr;
                if (td && mp) { raw_hash_orig = fnv1a(mp, td->nbytes); }
                check(run_forward(*mm, logits_mmap), "D-04 mmap baseline forward ok");
            }
        }
        auto cos_vec = [](const std::vector<float> & a, const std::vector<float> & b) -> double {
            if (a.size() != b.size() || a.empty()) { return 0.0; }
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                dot += double(a[i]) * double(b[i]); na += double(a[i]) * double(a[i]); nb += double(b[i]) * double(b[i]);
            }
            return (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
        };
        auto argmax = [](const std::vector<float> & v) -> size_t {
            size_t bi = 0;
            for (size_t i = 1; i < v.size(); ++i) { if (v[i] > v[bi]) { bi = i; } }
            return bi;
        };
        setenv("ZWAAN_CPU_REPACK", "native", 1);
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            opt.reclaim_repacked_sources = true;
            opt.repack_threads = 1;
            std::unique_ptr<NativeWeightModel> mn1;
            auto rn1 = NativeWeightModel::load(q4_0_path, opt, mn1);
            check(rn1.ok && mn1 && mn1->stats().repack_native_q40_tensors == 18 &&
                  mn1->stats().repack_anon_bytes > 0 && mn1->stats().repack_skipped_reason == RepackSkipReason::None,
                  "D-04 native 1T Q4_0 load ok (18 tensors)");
            if (mn1) { check(run_forward(*mn1, logits_nat1), "D-04 native 1T forward ok"); }
        }
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            opt.reclaim_repacked_sources = true;
            opt.repack_threads = 4;
            std::unique_ptr<NativeWeightModel> mn4;
            auto rn4 = NativeWeightModel::load(q4_0_path, opt, mn4);
            check(rn4.ok && mn4 && mn4->stats().repack_native_q40_tensors == 18 &&
                  mn4->stats().repack_source_reclaimed_bytes > 0 &&
                  mn4->layers()[0].ffn_gate_exps_z40 != nullptr &&
                  mn4->layers()[0].ffn_down_exps_z40 != nullptr,
                  "D-04 native 4T Q4_0 load + reclaim + layer ctx pointers ok");
            if (mn4) {
                const TensorDesc * td = mn4->gguf().find_tensor("blk.0.ffn_gate_exps.weight");
                if (td) {
                    std::vector<uint8_t> raw_buf(static_cast<size_t>(td->nbytes));
                    const auto rerr = mn4->gguf().read_tensor_slice(*td, 0, td->nbytes, raw_buf.data());
                    check(rerr.ok() && fnv1a(raw_buf.data(), raw_buf.size()) == raw_hash_orig,
                          "D-04 native preserves raw GGUF slice bytes for ExpertCache");
                }
                check(run_forward(*mn4, logits_nat4), "D-04 native 4T forward ok");
                check(logits_nat1 == logits_nat4, "D-04 native 4T logits bit-exact vs 1T");
                check(cos_vec(logits_mmap, logits_nat4) >= 0.9999 &&
                      argmax(logits_mmap) == argmax(logits_nat4),
                      "D-04 native logits match mmap (cos>=0.9999, top-1 exact)");
            }
        }
        {
            WeightMaterializeOptions opt_q4k{};
            opt_q4k.offload_routed_experts = false;
            opt_q4k.repack_threads = 1;
            std::unique_ptr<NativeWeightModel> mk_mmap;
            std::unique_ptr<NativeWeightModel> mk_nat;
            unsetenv("ZWAAN_CPU_REPACK");
            auto rm = NativeWeightModel::load(q4_k_path, opt_q4k, mk_mmap);
            setenv("ZWAAN_CPU_REPACK", "native", 1);
            auto rn = NativeWeightModel::load(q4_k_path, opt_q4k, mk_nat);
            check(rm.ok && mk_mmap && rn.ok && mk_nat, "D-04 native Q4_K fixture load ok");
            if (rm.ok && mk_mmap && rn.ok && mk_nat) {
                check(mk_nat->stats().repack_native_q40_tensors == 0 &&
                      mk_nat->stats().repack_native_q4k_tensors == 12 &&
                      mk_nat->stats().repack_skipped_reason == RepackSkipReason::None,
                      "D-04 native packs all 12 Q4_K expert tensors");
                std::vector<float> logits_k_mmap, logits_k_nat;
                check(run_forward(*mk_mmap, logits_k_mmap), "D-04 mmap Q4_K forward ok");
                check(run_forward(*mk_nat, logits_k_nat), "D-04 native Q4_K forward ok");
                check(cos_vec(logits_k_mmap, logits_k_nat) >= 0.9999 &&
                      argmax(logits_k_mmap) == argmax(logits_k_nat),
                      "D-04 native Q4_K logits match mmap (cos>=0.9999, top-1 exact)");
                // Verify unpacked Z4K tile bytes match raw GGUF bytes bit-for-bit (FNV-1a).
                const auto * z4k_ctx = mk_nat->layers()[0].ffn_gate_exps_z4k;
                const TensorDesc * td_k = mk_nat->gguf().find_tensor("blk.0.ffn_gate_exps.weight");
                if (z4k_ctx && z4k_ctx->weight && td_k) {
                    const auto & wt = *z4k_ctx->weight;
                    std::vector<uint8_t> raw_orig(static_cast<size_t>(td_k->nbytes));
                    std::vector<uint8_t> raw_rt(static_cast<size_t>(td_k->nbytes));
                    const auto rerr = mk_nat->gguf().read_tensor_slice(*td_k, 0, td_k->nbytes, raw_orig.data());
                    const size_t exp_raw_bytes = static_cast<size_t>(td_k->nbytes) / static_cast<size_t>(wt.n_experts);
                    const size_t exp_tiles = static_cast<size_t>(wt.m / q4k::kQ4KTileRows) * static_cast<size_t>(wt.k / q4k::kQ4KBlockSize);
                    for (int64_t e = 0; e < wt.n_experts; ++e) {
                        q4k::unpack_zwaan_8x8_to_q4_k(
                            wt.tiles.data() + static_cast<size_t>(e) * exp_tiles,
                            raw_rt.data() + static_cast<size_t>(e) * exp_raw_bytes,
                            wt.k, wt.m);
                    }
                    check(rerr.ok() && fnv1a(raw_orig.data(), raw_orig.size()) == fnv1a(raw_rt.data(), raw_rt.size()),
                          "D-04 native Q4_K unpack round-trip matches raw GGUF bytes");
                } else {
                    check(false, "D-04 native Q4_K z4k_ctx or tensor desc missing");
                }
                // Verify fixed-config reset determinism (3 identical forward passes).
                {
                    Qwen2ContextConfig cc{};
                    cc.n_ctx = 64; cc.n_ubatch = 32; cc.n_threads = 2; cc.n_threads_batch = 2;
                    cc.kv_offload = false; cc.paged_kv = true; cc.paged_block_size = 16;
                    cc.attn_dispatch = AttentionDispatch::Standard;
                    std::unique_ptr<Qwen2Runner> dr;
                    const bool cok = Qwen2Runner::create(*mk_nat, cc, dr).ok() && dr;
                    check(cok, "Q4_K determinism runner create");
                    if (cok) {
                        const std::vector<int32_t> pr = {1, 5, 9, 13, 17, 21};
                        std::vector<float> lg0, lg1, lg2;
                        auto run_det = [&](std::vector<float> & out) -> bool {
                            dr->reset();
                            if (!dr->eval_tokens(pr.data(), pr.size(), 0, true).ok()) { return false; }
                            const float * p = dr->logits_data(-1);
                            if (!p) { return false; }
                            out.assign(p, p + dr->vocab_size());
                            return true;
                        };
                        check(run_det(lg0) && run_det(lg1) && run_det(lg2) && lg0 == lg1 && lg1 == lg2,
                              "Q4_K fixed-config reset determinism bit-exact");
                    }
                }
            }
        }
        // S2 regression: C ABI ngl=0, n_cpu_moe=-1 MUST keep repack active AND execute Z4K kernels.
        {
            setenv("ZWAAN_CPU_REPACK", "native", 1);
            zwaan_engine_t * eng = nullptr;
            zwaan_model_t * mdl = nullptr;
            zwaan_context_t * ctx = nullptr;
            auto ep = zwaan_engine_default_params(); ep.quiet_logs = true;
            auto mp = zwaan_model_default_params(); mp.n_gpu_layers = 0; mp.n_cpu_moe = -1; mp.load_mode = ZWAAN_LOAD_MODE_MMAP;
            const bool lok = zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK &&
                             zwaan_model_load(eng, q4_k_path.c_str(), &mp, &mdl) == ZWAAN_STATUS_OK && mdl && mdl->weights;
            check(lok, "C ABI ngl=0 n_cpu_moe=-1 Q4_K load ok");
            if (lok) {
                const auto & ws = mdl->weights->stats();
                check(ws.repack_native_q4k_tensors == 12 &&
                      ws.repack_anon_bytes > 0 &&
                      ws.repack_skipped_reason == RepackSkipReason::None,
                      "C ABI CPU-only Q4_K keeps repack active (not skipped as ExpertsOffloadedGpu)");
                auto cp = zwaan_context_default_params();
                cp.n_ctx = 64; cp.n_batch = 32; cp.n_ubatch = 32; cp.n_seq_max = 1;
                cp.n_threads = 2; cp.n_threads_batch = 2; cp.kv_offload = false; cp.flash_attn = false;
                if (zwaan_context_create(mdl, &cp, &ctx) == ZWAAN_STATUS_OK && ctx) {
                    q4k::reset_z4k_kernel_counters();
                    const zwaan_token_t pr[6] = {1, 5, 9, 13, 17, 21};
                    const auto est = zwaan_eval_prefill(ctx, 0, pr, 6, 0, true);
                    check(est == ZWAAN_STATUS_OK && q4k::z4k_mul_mat_id_calls() > 0,
                          "C ABI CPU-only Q4_K oracle executes Z4K mul_mat_id kernels");
                    zwaan_context_free(ctx);
                } else {
                    check(false, "C ABI CPU-only Q4_K context create");
                }
            }
            if (mdl) { zwaan_model_free(mdl); }
            if (eng) { zwaan_engine_free(eng); }
        }
        {
            WeightMaterializeOptions opt{};
            opt.offload_routed_experts = false;
            std::unique_ptr<NativeWeightModel> ms;
            auto rs = NativeWeightModel::load(q2_k_path, opt, ms);
            check(rs.ok && ms && ms->stats().repack_native_q40_tensors == 0 &&
                  ms->stats().repack_native_q4k_tensors == 0 &&
                  ms->stats().repack_skipped_reason == RepackSkipReason::NoCandidates,
                  "D-04 native skips Q2_K fixture cleanly: " + q2_k_path);
        }
        unsetenv("ZWAAN_CPU_REPACK");
    }

    std::filesystem::remove_all(dir);

    // Z6.6: should_evict_repack_os_cache_during_repack unit checks (never self-evict on read-in PSI).
    {
        constexpr uint64_t GiB = 1ULL << 30;
        constexpr uint64_t MiB = 1ULL << 20;
        constexpr uint64_t kRes = 2ULL * GiB;

        ZwaanHostMemorySnapshot psi_only{};
        psi_only.mem_total_bytes = 32 * GiB;
        psi_only.mem_available_bytes = 18 * GiB;
        psi_only.psi_available = true;
        psi_only.psi_some_avg10 = 40.0;
        psi_only.psi_full_avg10 = 15.0;
        check(!should_evict_repack_os_cache_during_repack(psi_only, kRes),
              "ample RAM + transient read-in PSI must not self-evict clean OS page cache");

        ZwaanHostMemorySnapshot low_avail = psi_only;
        low_avail.mem_available_bytes = 1536 * MiB;
        check(should_evict_repack_os_cache_during_repack(low_avail, kRes),
              "eff_avail < reserve must evict OS page cache");

        ZwaanHostMemorySnapshot zram_hi = psi_only;
        zram_hi.swap_breakdown_available = true;
        zram_hi.zram_compr_bytes = 9 * GiB;
        check(should_evict_repack_os_cache_during_repack(zram_hi, kRes),
              "zram_compr > 25% host RAM must evict OS page cache");

        ZwaanHostMemorySnapshot disk_low = psi_only;
        disk_low.swap_breakdown_available = true;
        disk_low.disk_swap_total_bytes = 512 * MiB;
        disk_low.disk_swap_free_bytes = 16 * MiB;
        check(should_evict_repack_os_cache_during_repack(disk_low, kRes),
              "disk_swap critical must evict OS page cache");

        ZwaanHostMemorySnapshot vmswap_hi = psi_only;
        vmswap_hi.proc_vmswap_bytes = 512 * MiB;
        check(should_evict_repack_os_cache_during_repack(vmswap_hi, kRes),
              "proc_vmswap elevated must evict OS page cache");

        ZwaanHostMemorySnapshot cg_full{};
        cg_full.cgroup_limit_bytes = 8 * GiB;
        cg_full.cgroup_current_bytes = 8 * GiB;
        check(should_evict_repack_os_cache_during_repack(cg_full, kRes),
              "exhausted cgroup must evict OS page cache");

        ZwaanHostMemorySnapshot unknown{};
        check(!should_evict_repack_os_cache_during_repack(unknown, kRes),
              "unknown host memory must not blindly evict OS page cache");
    }

    std::printf("RESULT test_zwaan_repack_loader: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
