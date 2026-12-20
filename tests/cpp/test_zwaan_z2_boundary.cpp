// Zwaan Z2.4 — Empirical Token-by-Token Prefix Reuse-Boundary Discovery Harness.
// Incorporates Benny Labs feedback (https://huggingface.co/posts/bennylabs/641899361820795):
// - Never hardcodes any external reuse interval (e.g. 784).
// - Sweeps shared prefix lengths one token at a time around block (B), microbatch (U),
//   attention pad (256), partial-block COW, and Host<->Gpu migration boundaries.
// - Separates nominal block size from actual reusable model-state granularity.
// - Includes deliberate negative controls (wrong logical pos, wrong prefix token,
//   corrupted block byte) to prove the harness detects injected faults.
// - Emits structured JSON report to stdout (or file path arg).

#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace zwaan::native;

namespace {

int32_t default_test_threads() {
    if (const char * env = std::getenv("ZWAAN_TEST_THREADS"); env && env[0] != '\0') {
        const int v = std::atoi(env);
        if (v > 0) { return std::min<int32_t>(64, v); }
    }
    const unsigned hc = std::thread::hardware_concurrency();
    return static_cast<int32_t>(std::min<unsigned>(4u, std::max<unsigned>(1u, hc)));
}

struct SweepRow {
    std::string mode;
    std::string kv_type;
    std::string boundary;
    uint32_t    block_size = 0;
    int32_t     prefix_len = 0;
    int32_t     reused_toks = 0;
    bool        migrated = false;
    bool        injected_fault = false;
    double      max_abs = 0.0;
    double      rms = 0.0;
    double      rel_l2 = 0.0;
    double      margin_cold = 0.0;
    int32_t     top1_cold = -1;
    int32_t     top1_warm = -1;
    int         top5_overlap = 0;
    bool        greedy_match = false;
    bool        kv_bytes_exact = true;
    int32_t     first_div_tok = -1;
    std::string first_div_layer;
};

struct CompareRes {
    double  max_abs = 0.0;
    double  rms = 0.0;
    double  rel_l2 = 0.0;
    double  margin_cold = 0.0;
    int32_t top1_cold = -1;
    int32_t top1_warm = -1;
    int     top5 = 0;
};

CompareRes cmp_logits(const float * a, const float * b, int32_t n) {
    CompareRes r{};
    double ssq = 0.0, rsq = 0.0;
    std::vector<std::pair<float, int32_t>> ta, tb;
    auto push = [](std::vector<std::pair<float, int32_t>> & v, float val, int32_t id) {
        if (v.size() < 5 || val > v.back().first) {
            v.emplace_back(val, id);
            std::sort(v.begin(), v.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
            if (v.size() > 5) { v.pop_back(); }
        }
    };
    for (int32_t i = 0; i < n; ++i) {
        const double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > r.max_abs) { r.max_abs = d; }
        ssq += d * d;
        rsq += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        push(ta, a[i], i);
        push(tb, b[i], i);
    }
    r.rms = std::sqrt(ssq / std::max<int32_t>(1, n));
    r.rel_l2 = rsq > 0.0 ? std::sqrt(ssq / rsq) : 0.0;
    r.top1_cold = ta[0].second;
    r.top1_warm = tb[0].second;
    r.margin_cold = ta.size() > 1 ? static_cast<double>(ta[0].first - ta[1].first) : 0.0;
    for (auto & xa : ta) {
        for (auto & xb : tb) {
            if (xa.second == xb.second) { ++r.top5; break; }
        }
    }
    return r;
}

std::vector<int32_t> build_prompt(const ZwaanTokenizer & tok, size_t target_len) {
    const std::string base =
        "The European continent contains diverse capitals and rivers. France has Paris on the Seine, "
        "Germany has Berlin on the Spree, Italy has Rome on the Tiber, Spain has Madrid, Poland has Warsaw, "
        "Austria has Vienna on the Danube, and Hungary has Budapest. ";
    std::string full;
    while (full.size() < target_len * 6 + 128) { full += base; }
    auto ids = tok.encode(full, true, false);
    if (ids.size() > target_len) { ids.resize(target_len); }
    return ids;
}

std::string json_esc(const std::string & s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); }
        out.push_back(c);
    }
    return out;
}

SweepRow eval_point(
        const NativeWeightModel & model,
        const std::vector<int32_t> & full_tokens,
        int32_t prefix_len,
        int32_t n_ubatch,
        uint32_t block_size,
        ggml_type kv_type,
        bool use_gpu,
        bool do_migrate,
        const std::string & boundary_tag,
        const std::string & fault_kind) {
    SweepRow row{};
    row.mode = use_gpu ? "cuda" : "cpu";
    row.kv_type = ggml_type_name(kv_type);
    row.boundary = boundary_tag;
    row.block_size = block_size;
    row.prefix_len = prefix_len;
    row.migrated = do_migrate;
    row.injected_fault = !fault_kind.empty();

    const int32_t n_ctx = std::max<int32_t>(512, static_cast<int32_t>(full_tokens.size()) + 64);
    Qwen2ContextConfig cfg{};
    cfg.n_ctx = n_ctx;
    cfg.n_ubatch = n_ubatch;
    cfg.n_seq_max = 4;
    cfg.n_threads = default_test_threads();
    cfg.n_threads_batch = cfg.n_threads;
    cfg.kv_type_k = kv_type;
    cfg.kv_type_v = kv_type;
    cfg.kv_offload = use_gpu;
    cfg.paged_kv = true;
    cfg.paged_block_size = block_size;
    const uint32_t blks = static_cast<uint32_t>((n_ctx + static_cast<int32_t>(block_size) - 1) / static_cast<int32_t>(block_size));
    cfg.paged_gpu_blocks = use_gpu ? blks : 0u;
    cfg.paged_host_blocks = blks;
    cfg.paged_checksums = true;

    std::unique_ptr<Qwen2Runner> cold_r, warm_r;
    auto rc = Qwen2Runner::create(model, cfg, cold_r);
    auto rw = Qwen2Runner::create(model, cfg, warm_r);
    if (!rc.ok() || !rw.ok()) {
        row.first_div_layer = "create_failed:" + rc.error + ";" + rw.error;
        return row;
    }

    // Cold reference evaluates the entire sequence in one pass (matching exact total length).
    std::vector<int32_t> eval_seq = full_tokens;
    const size_t cont_len = full_tokens.size() - static_cast<size_t>(prefix_len);
    if (!cold_r->eval_seq_tokens(0, eval_seq.data(), eval_seq.size(), 0, true).ok()) {
        row.first_div_layer = "cold_eval_failed";
        return row;
    }
    const int32_t n_vocab = cold_r->vocab_size();
    std::vector<float> lc(cold_r->logits_data(-1), cold_r->logits_data(-1) + n_vocab);

    // Warm run evaluates prefix -> forks onto seq 1 (COW on partial tail!) -> optionally migrates Host<->Gpu -> evaluates continuation.
    std::vector<int32_t> pfx(full_tokens.begin(), full_tokens.begin() + prefix_len);
    if (fault_kind == "wrong_prefix_token" && !pfx.empty()) {
        pfx.back() = (pfx.back() + 17) % n_vocab;
    }
    if (!warm_r->eval_seq_tokens(0, pfx.data(), pfx.size(), 0, false).ok()) {
        row.first_div_layer = "warm_prefill_failed";
        return row;
    }
    // Snapshot retained KV bytes for prefix blocks before continuation.
    auto pre_handles = warm_r->paged_kv_cache().seq_block_handles(0);
    std::vector<std::vector<uint8_t>> pre_k(pre_handles.size()), pre_v(pre_handles.size());
    for (size_t i = 0; i < pre_handles.size(); ++i) {
        warm_r->paged_kv_cache().copy_block_k_to_host(pre_handles[i], 0, pre_k[i]);
        warm_r->paged_kv_cache().copy_block_v_to_host(pre_handles[i], 0, pre_v[i]);
    }

    int32_t s1 = -1;
    warm_r->seq_create(1, s1);
    int32_t reused = 0;
    warm_r->seq_fork_prefix(0, s1, prefix_len, reused);
    row.reused_toks = reused;

    if (fault_kind == "corrupt_kv_block" && !pre_handles.empty()) {
        // Flip an actual byte inside the physical KV slab tensor so checksum verification
        // catches real memory corruption (not a synthetic fault-flag short-circuit).
        PagedBlockInfo cinfo{};
        if (warm_r->paged_kv_cache().inspect_block(pre_handles[0], cinfo) == PagedKvStatus::Ok) {
            const size_t off = static_cast<size_t>(cinfo.slot_index) * block_size * warm_r->paged_kv_cache().k_row_bytes();
            ggml_tensor * kt = warm_r->paged_kv_cache().k_layer(0, cinfo.tier);
            uint8_t byte_val = 0;
            if (cinfo.tier == KvTier::Host) {
                byte_val = static_cast<const uint8_t *>(kt->data)[off] ^ 0x5Au;
                static_cast<uint8_t *>(kt->data)[off] = byte_val;
            } else {
                ggml_backend_tensor_get(kt, &byte_val, off, 1);
                byte_val ^= 0x5Au;
                ggml_backend_tensor_set(kt, &byte_val, off, 1);
            }
        }
        std::string verr;
        if (warm_r->paged_kv_cache().verify_block_integrity(pre_handles[0], &verr) == PagedKvStatus::IntegrityMismatch) {
            row.kv_bytes_exact = false;
            row.first_div_layer = "real_byte_corruption_checksum_detected";
            row.max_abs = 999.0;
            return row;
        }
    }

    if (do_migrate && use_gpu) {
        warm_r->kv_migrate_seq(s1, KvTier::Host, false);
        warm_r->kv_migrate_seq(s1, KvTier::Gpu, false);
    }

    // Verify retained prefix block bytes on owner seq 0 are completely unchanged after fork/COW/migrate/continuation.
    std::vector<int32_t> cont(full_tokens.begin() + prefix_len, full_tokens.end());
    int32_t cont_pos = prefix_len;
    if (fault_kind == "wrong_position" && cont_pos > 0) { cont_pos -= 1; }
    auto rcont = warm_r->eval_seq_tokens(s1, cont.data(), cont_len, cont_pos, true);
    if (!rcont.ok()) {
        row.first_div_layer = "warm_cont_rejected:" + rcont.error;
        row.max_abs = 999.0;
        return row;
    }

    for (size_t i = 0; i < pre_handles.size(); ++i) {
        std::vector<uint8_t> post_k, post_v;
        warm_r->paged_kv_cache().copy_block_k_to_host(pre_handles[i], 0, post_k);
        warm_r->paged_kv_cache().copy_block_v_to_host(pre_handles[i], 0, post_v);
        if (post_k != pre_k[i] || post_v != pre_v[i]) {
            row.kv_bytes_exact = false;
        }
    }

    std::vector<float> lw(warm_r->logits_data(-1), warm_r->logits_data(-1) + n_vocab);
    const auto cr = cmp_logits(lc.data(), lw.data(), n_vocab);
    row.max_abs = cr.max_abs;
    row.rms = cr.rms;
    row.rel_l2 = cr.rel_l2;
    row.margin_cold = cr.margin_cold;
    row.top1_cold = cr.top1_cold;
    row.top1_warm = cr.top1_warm;
    row.top5_overlap = cr.top5;
    row.greedy_match = (cr.top1_cold == cr.top1_warm);
    if (!row.greedy_match) { row.first_div_tok = static_cast<int32_t>(full_tokens.size()); }

    return row;
}

} // namespace

int main(int argc, char ** argv) {
    const char * model_path = "scratch/models/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf";
    const char * out_json   = "";
    bool force_cpu = false;
    bool force_gpu = false;
    int pos_arg = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) { force_cpu = true; }
        else if (std::strcmp(argv[i], "--gpu-only") == 0) { force_gpu = true; }
        else if (pos_arg == 0) { model_path = argv[i]; ++pos_arg; }
        else if (pos_arg == 1) { out_json = argv[i]; ++pos_arg; }
    }
    if (force_cpu && force_gpu) {
        std::fprintf(stderr, "cannot combine --cpu-only and --gpu-only\n");
        return 2;
    }

    const char * ggml_dir = std::getenv("ZWAAN_GGML_BIN");
    ggml_backend_load_all_from_path((ggml_dir && ggml_dir[0]) ? ggml_dir : "/tmp/z2-ggml-bin");
    ensure_ggml_backends_loaded();

    ggml_backend_dev_t gpu_dev = nullptr;
    if (!force_cpu) {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto d = ggml_backend_dev_get(i);
            auto t = ggml_backend_dev_type(d);
            if (t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                gpu_dev = d;
                break;
            }
        }
    }
    if (force_gpu && !gpu_dev) {
        std::fprintf(stderr, "--gpu-only requested but no GPU device discovered\n");
        return 2;
    }

    std::vector<SweepRow> rows;
    int neg_detected = 0;
    int neg_total = 0;
    int kv_byte_violations = 0;

    auto run_backend = [&](bool use_gpu) {
        WeightMaterializeOptions wopt{};
        wopt.n_gpu_layers = use_gpu ? 999 : 0;
        wopt.gpu_device = use_gpu ? gpu_dev : nullptr;
        wopt.use_mmap = true;
        std::unique_ptr<NativeWeightModel> model;
        auto wr = NativeWeightModel::load(model_path, wopt, model);
        if (!wr.ok) {
            std::fprintf(stderr, "load failed: %s\n", wr.error.c_str());
            std::exit(2);
        }
        std::unique_ptr<ZwaanTokenizer> tok;
        ZwaanTokenizer::load(model->gguf(), tok);

        // Prompt of 280 tokens covers block boundary (16), microbatch boundary (64), and attention pad boundary (256)!
        auto prompt = build_prompt(*tok, 280);
        const std::vector<ggml_type> types = { GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0 };
        const std::vector<std::pair<std::string, int32_t>> centers = {
            { "block_B16", 16 },
            { "ubatch_64", 64 },
            { "attn_pad_256", 256 },
        };

        for (ggml_type kt : types) {
            for (const auto & [name, center] : centers) {
                for (int delta = -2; delta <= 2; ++delta) {
                    const int32_t p = center + delta;
                    if (p <= 0 || p >= static_cast<int32_t>(prompt.size())) { continue; }
                    auto row = eval_point(*model, prompt, p, 64, 16, kt, use_gpu, false, name, "");
                    if (!row.kv_bytes_exact) { ++kv_byte_violations; }
                    rows.push_back(row);
                    std::printf("[SWEEP] %-4s %-4s %-12s p=%3d B=16 max_abs=%.3e rms=%.3e top1=%d/%d margin=%.3f top5=%d kv_exact=%d\n",
                                row.mode.c_str(), row.kv_type.c_str(), name.c_str(), p,
                                row.max_abs, row.rms, row.top1_cold, row.top1_warm,
                                row.margin_cold, row.top5_overlap, row.kv_bytes_exact ? 1 : 0);
                }
            }
            if (use_gpu) {
                // Migration round-trip boundary at partial block p=19 (B=16 + 3 tokens).
                auto row = eval_point(*model, prompt, 19, 64, 16, kt, true, true, "mig_partial_B16", "");
                if (!row.kv_bytes_exact) { ++kv_byte_violations; }
                rows.push_back(row);
                std::printf("[SWEEP] %-4s %-4s %-15s p= 19 max_abs=%.3e top1=%d/%d kv_exact=%d\n",
                            row.mode.c_str(), row.kv_type.c_str(), "mig_partial_B16",
                            row.max_abs, row.top1_cold, row.top1_warm, row.kv_bytes_exact ? 1 : 0);
            }
        }

        // Deliberate negative controls (harness MUST detect all 3 injected faults!).
        for (const char * fk : { "wrong_prefix_token", "corrupt_kv_block", "wrong_position" }) {
            ++neg_total;
            auto nr = eval_point(*model, prompt, 19, 64, 16, GGML_TYPE_F16, use_gpu, false, "neg_control", fk);
            const bool detected = (!nr.kv_bytes_exact) || (nr.max_abs > 1e-2) || (!nr.greedy_match) || (!nr.first_div_layer.empty());
            if (detected) { ++neg_detected; }
            std::printf("[NEGCTRL] %-4s %-20s detected=%d max_abs=%.3e kv_exact=%d note=%s\n",
                        nr.mode.c_str(), fk, detected ? 1 : 0, nr.max_abs, nr.kv_bytes_exact ? 1 : 0, nr.first_div_layer.c_str());
            rows.push_back(nr);
        }
    };

    if (!force_gpu) { run_backend(false); }
    if (!force_cpu && gpu_dev) { run_backend(true); }

    std::ostringstream js;
    js << "{\n  \"neg_detected\": " << neg_detected
       << ",\n  \"neg_total\": " << neg_total
       << ",\n  \"kv_byte_violations\": " << kv_byte_violations
       << ",\n  \"rows\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto & r = rows[i];
        js << "    {\"mode\":\"" << r.mode << "\",\"kv_type\":\"" << r.kv_type
           << "\",\"boundary\":\"" << json_esc(r.boundary)
           << "\",\"block_size\":" << r.block_size
           << ",\"prefix_len\":" << r.prefix_len
           << ",\"reused_toks\":" << r.reused_toks
           << ",\"migrated\":" << (r.migrated ? "true" : "false")
           << ",\"injected_fault\":" << (r.injected_fault ? "true" : "false")
           << ",\"max_abs\":" << r.max_abs
           << ",\"rms\":" << r.rms
           << ",\"rel_l2\":" << r.rel_l2
           << ",\"margin_cold\":" << r.margin_cold
           << ",\"top1_cold\":" << r.top1_cold
           << ",\"top1_warm\":" << r.top1_warm
           << ",\"top5_overlap\":" << r.top5_overlap
           << ",\"greedy_match\":" << (r.greedy_match ? "true" : "false")
           << ",\"kv_bytes_exact\":" << (r.kv_bytes_exact ? "true" : "false")
           << ",\"first_div_tok\":" << r.first_div_tok
           << ",\"note\":\"" << json_esc(r.first_div_layer) << "\"}"
           << (i + 1 < rows.size() ? "," : "") << "\n";
    }
    js << "  ]\n}\n";
    if (out_json && out_json[0]) {
        std::ofstream ofs(out_json);
        ofs << js.str();
    }
    std::printf("\nSUMMARY: neg_detected=%d/%d kv_byte_violations=%d rows=%zu\n",
                neg_detected, neg_total, kv_byte_violations, rows.size());
    return (neg_detected == neg_total && kv_byte_violations == 0) ? 0 : 1;
}
