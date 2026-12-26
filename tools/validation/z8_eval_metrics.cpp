// Zwaan Z8.4 Validation Metrics Runner (extends tools/validation/z4_arch_verify.cpp methodology).
// Dual-mode build:
//   - Default (pure native): links zwaan_native_{core,runtime,engine} + libggml (ZERO libllama/libgomp).
//   - -DZWAAN_ORACLE_ONLY=1: links isolated 1579b02 libllama.so for validation ONLY (never native libs).
//     ALWAYS sets mp.use_extra_bufts = false and cp.offload_kqv = cp.op_offload = (ngl > 0).

#if !defined(ZWAAN_ORACLE_ONLY)
#include "zwaan_arch_desc.h"
#include "zwaan_engine.h"
#include "zwaan_gguf_loader.h"
#include "zwaan_quant_caps.h"
#include "zwaan_qwen2_runner.h"
#include "zwaan_tokenizer.h"
#include "zwaan_weight_loader.h"
#include "ggml.h"
#include "gguf.h"
#else
#include "ggml.h"
#include "llama.h"
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <sys/resource.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::string json_esc(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '"') { o += "\\\""; }
        else if (c == '\\') { o += "\\\\"; }
        else if (c == '\n') { o += "\\n"; }
        else if (c == '\r') { o += "\\r"; }
        else if (c == '\t') { o += "\\t"; }
        else if (c < 0x20u) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", c);
            o += b;
        } else { o.push_back(static_cast<char>(c)); }
    }
    return o;
}

int64_t read_kv_kib(const char * path, const char * key) {
    std::ifstream ifs(path);
    std::string line;
    const size_t klen = std::strlen(key);
    while (std::getline(ifs, line)) {
        if (line.compare(0, klen, key) == 0) {
            const char * p = line.c_str() + klen;
            while (*p == ' ' || *p == '\t') { ++p; }
            return std::strtoll(p, nullptr, 10);
        }
    }
    return -1;
}

struct ProcIo { int64_t rchar = -1, read_bytes = -1; };

ProcIo read_proc_io() {
    ProcIo io;
    std::ifstream ifs("/proc/self/io");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.compare(0, 7, "rchar: ") == 0) { io.rchar = std::strtoll(line.c_str() + 7, nullptr, 10); }
        else if (line.compare(0, 12, "read_bytes: ") == 0) { io.read_bytes = std::strtoll(line.c_str() + 12, nullptr, 10); }
    }
    return io;
}

double peak_rss_mib() {
    int64_t hwm_kb = read_kv_kib("/proc/self/status", "VmHWM:");
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > hwm_kb) { hwm_kb = ru.ru_maxrss; }
    return hwm_kb > 0 ? static_cast<double>(hwm_kb) / 1024.0 : 0.0;
}

const char * kEvalEnglish =
    "In a harbour town facing the cold northern sea, engineers spent three winters measuring "
    "how salt spray weakens masonry walls built a century earlier. Each morning before dawn "
    "they recorded tide height, wind direction, and the temperature of the granite blocks at "
    "waterline. Over time the notebooks revealed a clear pattern: hairline cracks widened "
    "fastest when wet stone froze overnight and thawed under direct afternoon sun.\n\n"
    "Modern inference runtimes face an analogous constraint between compute and memory "
    "bandwidth. Arithmetic units finish matrix multiplications long before quantized weights "
    "arrive from DRAM or over a narrow PCIe link. Careful batching, reusable scratch buffers, "
    "and accurate cache placement reduce wasted movement without changing numerical results. "
    "When comparing two engines, holding the model bytes, prompt tokens, context length, and "
    "stopping rules fixed ensures that any difference reflects the runtime rather than noise.";

const char * kEvalTurkish =
    "İstanbul'daki gözlemevi ekibi, gece gökyüzündeki parlaklık değişimlerini ölçmek için her "
    "mevsim farklı filtrelerle uzun pozlamalı kayıtlar toplar. Rüzgâr hızı, nem oranı ve ışık "
    "kirliliği düzenli biçimde deftere işlenir; çünkü tek bir bulut geçişi bile ölçüm sonuçlarını "
    "belirgin şekilde etkileyebilir.\n\n"
    "Yerel dil modeli çalıştırma motorlarında ise bellek bant genişliği ve sayısal doğruluk birlikte "
    "değerlendirilmelidir. Öğrenciler şükür ki her deneyin aynı giriş belirteçleriyle tekrarlandığını "
    "gördüğünde sonuçları güvenle karşılaştırabilir; çağrı ve yanıt zincirindeki en küçük sapma bile "
    "hemen tespit edilir.";

const char * kPromptP1 = "What is the capital of Norway, and which sea lies to its west?";
const char * kPromptP2 =
    "A shop sells notebooks in packs of 6 for 4 dollars a pack. A school "
    "needs 100 notebooks and has 60 dollars. Can it buy enough, and if not, "
    "how many notebooks can it buy? Show the working in three short lines.";
const char * kPromptP3 =
    "Summarise in two sentences: The town council voted on Tuesday to "
    "repair the harbour wall before winter. The work is expected to take six "
    "weeks and will close the lower path. Fishermen will use the upper dock "
    "while the repairs last. The council said the cost will be met from the "
    "reserve fund, and a second vote will decide whether to repaint the "
    "lighthouse in spring.";

std::string build_prompt_p4() {
    std::string out;
    for (int i = 0; i < 12; ++i) {
        if (i > 0) { out.push_back(' '); }
        out += kPromptP3;
    }
    return out + " In one sentence, what will the second vote decide?";
}

double token_nll(const float * logits, int32_t n_vocab, int32_t target) {
    double max_l = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isfinite(v) && v > max_l) { max_l = v; }
    }
    if (!std::isfinite(max_l)) { return std::numeric_limits<double>::quiet_NaN(); }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        const double v = static_cast<double>(logits[i]);
        if (std::isfinite(v)) { sum_exp += std::exp(v - max_l); }
    }
    const double tgt = (target >= 0 && target < n_vocab) ? static_cast<double>(logits[target]) : max_l;
    return (max_l + std::log(sum_exp)) - tgt;
}

int32_t argmax_f32(const float * logits, int32_t n_vocab) {
    int32_t best = 0;
    float best_v = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return best;
}

struct DumpedPos {
    int32_t tag = 0, chunk_idx = 0, tok_pos = 0, next_tok = -1;
    std::vector<float> logits;
};

bool write_logits_dump(const std::string & path, int32_t n_vocab, const std::vector<DumpedPos> & entries) {
    if (path.empty()) { return true; }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.good()) { return false; }
    const char magic[4] = {'Z', '8', 'L', 'G'};
    const uint32_t ver = 1, n_pos = static_cast<uint32_t>(entries.size());
    ofs.write(magic, 4);
    ofs.write(reinterpret_cast<const char *>(&ver), 4);
    ofs.write(reinterpret_cast<const char *>(&n_vocab), 4);
    ofs.write(reinterpret_cast<const char *>(&n_pos), 4);
    for (const auto & e : entries) {
        ofs.write(reinterpret_cast<const char *>(&e.tag), 4);
        ofs.write(reinterpret_cast<const char *>(&e.chunk_idx), 4);
        ofs.write(reinterpret_cast<const char *>(&e.tok_pos), 4);
        ofs.write(reinterpret_cast<const char *>(&e.next_tok), 4);
        ofs.write(reinterpret_cast<const char *>(e.logits.data()), static_cast<std::streamsize>(n_vocab) * 4);
    }
    return ofs.good();
}

ggml_type parse_kv_type(const std::string & s) {
    if (s == "f32") { return GGML_TYPE_F32; }
    if (s == "q8_0") { return GGML_TYPE_Q8_0; }
    if (s == "q4_0") { return GGML_TYPE_Q4_0; }
    return GGML_TYPE_F16;
}

std::vector<int32_t> pick_sample_positions(int32_t chunk_len, int32_t max_pick) {
    std::vector<int32_t> out;
    if (chunk_len < 2) { return out; }
    const int32_t usable = chunk_len - 1, k = std::min(usable, max_pick);
    for (int32_t i = 0; i < k; ++i) {
        const int32_t p = (k == 1) ? (usable - 1) : ((i + 1) * usable / k - 1);
        if (out.empty() || out.back() != p) { out.push_back(p); }
    }
    return out;
}

struct Opts {
    std::string mode = "eval", model, dump_logits, cache_state = "warm_no_cache_drop", kv_k = "f16", kv_v = "f16";
    int32_t ngl = 0, fa = 1, n_ctx = 512, ubatch = 128, chunk_len = 64, n_threads = 4, n_gen = 256;
    int32_t n_cpu_moe = -1, p3 = 0, use_c_abi = 0, eval_ppl = 1, eval_nootxlm = 0, eval_chat = 0;
    int32_t smoke_pp = 0, dump_p4_last = 0, max_chunks_lang = 2;
};

Opts parse_opts(int argc, char ** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto ns = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        auto ni = [&]() -> int32_t { return (i + 1 < argc) ? std::atoi(argv[++i]) : 0; };
        if (a == "--mode") { o.mode = ns(); }
        else if (a == "--model") { o.model = ns(); }
        else if (a == "--dump-logits") { o.dump_logits = ns(); }
        else if (a == "--cache-state") { o.cache_state = ns(); }
        else if (a == "--kv-k") { o.kv_k = ns(); }
        else if (a == "--kv-v") { o.kv_v = ns(); }
        else if (a == "--ngl") { o.ngl = ni(); }
        else if (a == "--fa") { o.fa = ni(); }
        else if (a == "--n-ctx") { o.n_ctx = ni(); }
        else if (a == "--ubatch") { o.ubatch = ni(); }
        else if (a == "--chunk-len") { o.chunk_len = ni(); }
        else if (a == "--n-threads") { o.n_threads = ni(); }
        else if (a == "--n-gen") { o.n_gen = ni(); }
        else if (a == "--n-cpu-moe") { o.n_cpu_moe = ni(); }
        else if (a == "--p3") { o.p3 = ni(); }
        else if (a == "--use-c-abi") { o.use_c_abi = ni(); }
        else if (a == "--eval-ppl") { o.eval_ppl = ni(); }
        else if (a == "--eval-nootxlm") { o.eval_nootxlm = ni(); }
        else if (a == "--eval-chat") { o.eval_chat = ni(); }
        else if (a == "--smoke-pp") { o.smoke_pp = ni(); }
        else if (a == "--dump-p4-last") { o.dump_p4_last = ni(); }
        else if (a == "--max-chunks-lang") { o.max_chunks_lang = ni(); }
    }
    return o;
}

struct PromptResult {
    std::string id, gen_text;
    std::vector<int32_t> prompt_tokens, gen_tokens;
    double ttft_ms = 0, prefill_tok_s = 0, decode_all_ms = 0, decode_all_tok_s = 0, span_ms = 0, span_tok_s = 0;
    int32_t span_start = 0, span_end = 0;
    bool stopped_eog = false;
};

void print_prompt_json(const PromptResult & pr, bool comma) {
    std::printf("    {\"id\":\"%s\",\"n_prompt\":%zu,\"n_gen\":%zu,\"stopped_eog\":%s,"
                "\"ttft_ms\":%.3f,\"prefill_tok_s\":%.3f,\"decode_all_ms\":%.3f,\"decode_all_tok_s\":%.3f,"
                "\"sustained_span_start\":%d,\"sustained_span_end\":%d,\"sustained_span_ms\":%.3f,"
                "\"sustained_tok_s\":%.3f,\"prompt_tokens\":[",
                pr.id.c_str(), pr.prompt_tokens.size(), pr.gen_tokens.size(), pr.stopped_eog ? "true" : "false",
                pr.ttft_ms, pr.prefill_tok_s, pr.decode_all_ms, pr.decode_all_tok_s,
                pr.span_start, pr.span_end, pr.span_ms, pr.span_tok_s);
    for (size_t i = 0; i < pr.prompt_tokens.size(); ++i) { std::printf("%s%d", i ? "," : "", pr.prompt_tokens[i]); }
    std::printf("],\"gen_tokens\":[");
    for (size_t i = 0; i < pr.gen_tokens.size(); ++i) { std::printf("%s%d", i ? "," : "", pr.gen_tokens[i]); }
    std::printf("],\"gen_text\":\"%s\"}%s\n", json_esc(pr.gen_text).c_str(), comma ? "," : "");
}

void print_ppl_summary(int32_t en_n, double en_s, int32_t en_c, int32_t tr_n, double tr_s, int32_t tr_c) {
    const int32_t tot = en_n + tr_n;
    const double tot_nll = tot > 0 ? (en_s + tr_s) / tot : 0.0;
    const double en_nll = en_n > 0 ? en_s / en_n : 0.0;
    const double tr_nll = tr_n > 0 ? tr_s / tr_n : 0.0;
    std::printf("  \"ppl\":{\"n_chunks\":%d,\"n_scored\":%d,\"mean_nll\":%.6f,\"ppl\":%.4f,"
                "\"en_chunks\":%d,\"en_scored\":%d,\"en_mean_nll\":%.6f,\"en_ppl\":%.4f,"
                "\"tr_chunks\":%d,\"tr_scored\":%d,\"tr_mean_nll\":%.6f,\"tr_ppl\":%.4f},\n",
                en_c + tr_c, tot, tot_nll, tot > 0 ? std::exp(tot_nll) : 0.0,
                en_c, en_n, en_nll, en_n > 0 ? std::exp(en_nll) : 0.0,
                tr_c, tr_n, tr_nll, tr_n > 0 ? std::exp(tr_nll) : 0.0);
}

#if !defined(ZWAAN_ORACLE_ONLY)

using namespace zwaan::native;

int run_header_only(const Opts & o) {
    LoaderOptions lopt{}; lopt.map_tensors = false;
    std::unique_ptr<NativeGgufModel> gguf;
    auto err = NativeGgufModel::open(o.model, lopt, gguf);
    if (!err) { std::printf("{\"mode\":\"header-only\",\"ok\":false,\"error\":\"%s\"}\n", json_esc(err.message).c_str()); return 1; }
    std::unique_ptr<ZwaanTokenizer> tok;
    auto tr = ZwaanTokenizer::load(*gguf, tok);
    std::vector<int32_t> en_ids, tr_ids, th_ids;
    std::string tr_dec;
    const std::string tr_probe = "İstanbul'da hava güneşli mi?";
    if (tr.ok) {
        en_ids = tok->encode(kPromptP1, true, false);
        tr_ids = tok->encode(tr_probe, false, false);
        tr_dec = tok->decode(tr_ids.data(), tr_ids.size(), false, false);
        th_ids = tok->encode("<think>2+2=4</think>", false, true);
    }
    const auto & md = gguf->metadata();
    std::printf("{\"mode\":\"header-only\",\"ok\":true,\"model\":\"%s\",\"arch\":\"%s\",\"shards\":%zu,"
                "\"total_tensors\":%zu,\"total_tensor_bytes\":%llu,\"mapped_bytes\":%llu,\"file_type\":\"%s\","
                "\"tokenizer_ok\":%s,\"tokenizer_model\":\"%s\",\"pre_type\":\"%s\",\"vocab_size\":%d,"
                "\"en_tok_count\":%zu,\"tr_tok_count\":%zu,\"think_tok_count\":%zu,\"tr_roundtrip_ok\":%s,\"shard_info\":[",
                json_esc(fs::path(o.model).filename().string()).c_str(), json_esc(md.architecture).c_str(),
                gguf->shards().size(), gguf->tensor_count(),
                static_cast<unsigned long long>(gguf->total_tensor_bytes()),
                static_cast<unsigned long long>(gguf->total_mapped_bytes()),
                gguf_llama_file_type_name(md.file_type), tr.ok ? "true" : "false",
                tr.ok ? json_esc(tok->tokenizer_model()).c_str() : "", tr.ok ? json_esc(tok->pre_type()).c_str() : "",
                tr.ok ? tok->vocab_size() : 0, en_ids.size(), tr_ids.size(), th_ids.size(),
                (tr.ok && tr_dec == tr_probe) ? "true" : "false");
    for (size_t i = 0; i < gguf->shards().size(); ++i) {
        const auto & s = gguf->shards()[i];
        std::printf("%s{\"split_no\":%u,\"file\":\"%s\",\"file_size\":%llu,\"tensors\":%llu,\"tensor_bytes\":%llu}",
                    i ? "," : "", s.split_no, json_esc(fs::path(s.path).filename().string()).c_str(),
                    static_cast<unsigned long long>(s.file_size),
                    static_cast<unsigned long long>(s.tensor_count),
                    static_cast<unsigned long long>(s.tensor_bytes));
    }
    std::printf("]}\n");
    return tr.ok ? 0 : 1;
}

static void put_u32(std::vector<uint8_t> & b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back((v >> (i * 8)) & 0xFFu); }
static void put_u64(std::vector<uint8_t> & b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back((v >> (i * 8)) & 0xFFu); }
static void put_str(std::vector<uint8_t> & b, const std::string & s) { put_u64(b, s.size()); b.insert(b.end(), s.begin(), s.end()); }

int run_fail_closed(const Opts & o) {
    struct FcCase { std::string name; bool rejected; std::string detail; };
    std::vector<FcCase> cases;
    const std::string td = "/tmp/zwaan_z8_fc_" + std::to_string(static_cast<long>(getpid()));
    fs::create_directories(td);
    {
        const std::string p = td + "/corrupt.gguf";
        { std::ofstream f(p, std::ios::binary); f << "NOT_A_GGUF_HEADER_BYTES"; }
        std::unique_ptr<NativeGgufModel> g;
        auto e = NativeGgufModel::open(p, {}, g);
        cases.push_back({"corrupt_gguf", !e.ok(), e.message});
    }
    {
        const std::string p = td + "/mamba.gguf";
        std::vector<uint8_t> b = {'G', 'G', 'U', 'F'};
        put_u32(b, 3); put_u64(b, 0); put_u64(b, 1);
        put_str(b, "general.architecture"); put_u32(b, 8); put_str(b, "mamba");
        while (b.size() % 32 != 0) { b.push_back(0); }
        { std::ofstream f(p, std::ios::binary); f.write(reinterpret_cast<const char *>(b.data()), b.size()); }
        std::unique_ptr<NativeGgufModel> g;
        auto oe = NativeGgufModel::open(p, {}, g);
        ModelArchDesc d;
        auto ar = oe.ok() ? extract_and_validate_arch(*g, d) : ArchValidationResult{false, oe.message};
        cases.push_back({"unsupported_arch_mamba", !ar.ok, ar.error});
    }
    auto r_nv_c = validate_weight_quant(40, QuantBackend::Cpu, false);
    auto r_nv_g = validate_weight_quant(40, QuantBackend::CudaSm86, false);
    cases.push_back({"nvfp4_non_scaled_cpu_cuda", !r_nv_c.allowed && !r_nv_g.allowed, r_nv_c.reason});
    auto r_f8_c = validate_weight_quant(43, QuantBackend::Cpu, false);
    auto r_f8_g = validate_weight_quant(43, QuantBackend::CudaSm86, false);
    cases.push_back({"f8_e4m3_non_scaled_cpu_cuda", !r_f8_c.allowed && !r_f8_g.allowed, r_f8_c.reason});
    KvQuantPolicy pol{}; pol.allow_q4_0_experimental = false;
    auto rq = validate_kv_quant(2, pol);
    cases.push_back({"q4_0_kv_policy_without_optin", !rq.allowed, rq.reason});
    if (!o.model.empty() && fs::exists(o.model)) {
        zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
        zwaan_engine_t * eng = nullptr;
        if (zwaan_engine_create(&ep, &eng) == ZWAAN_STATUS_OK) {
            zwaan_model_params_t mp_ov = zwaan_model_default_params();
            const char * ovs[1] = {"blk\\.0\\..*=CPU"};
            mp_ov.n_gpu_layers = 0; mp_ov.tensor_overrides = ovs; mp_ov.n_tensor_overrides = 1;
            zwaan_model_t * m_ov = nullptr;
            const auto st_ov = zwaan_model_load(eng, o.model.c_str(), &mp_ov, &m_ov);
            cases.push_back({"c_abi_n_tensor_overrides", st_ov == ZWAAN_STATUS_UNSUPPORTED, zwaan_last_error_message()});
            if (m_ov) { zwaan_model_free(m_ov); }
            zwaan_model_params_t mp = zwaan_model_default_params(); mp.n_gpu_layers = 0;
            zwaan_model_t * m = nullptr;
            if (zwaan_model_load(eng, o.model.c_str(), &mp, &m) == ZWAAN_STATUS_OK) {
                zwaan_context_params_t cp = zwaan_context_default_params();
                cp.n_ctx = 128; cp.n_ubatch = 64; cp.adaptive_mtp = true;
                zwaan_context_t * ctx = nullptr;
                const auto st_mtp = zwaan_context_create(m, &cp, &ctx);
                cases.push_back({"c_abi_adaptive_mtp", st_mtp == ZWAAN_STATUS_UNSUPPORTED, zwaan_last_error_message()});
                if (ctx) { zwaan_context_free(ctx); }
                zwaan_context_params_t cpq = zwaan_context_default_params();
                cpq.n_ctx = 128; cpq.n_ubatch = 64; cpq.kv_offload = false; cpq.flash_attn = false;
                cpq.kv_type_k = ZWAAN_KV_DTYPE_Q4_0; cpq.kv_type_v = ZWAAN_KV_DTYPE_Q4_0;
                zwaan_context_t * ctxq = nullptr;
                const auto st_q4 = zwaan_context_create(m, &cpq, &ctxq);
                cases.push_back({"c_abi_q4_0_kv_non_fa_rejected", st_q4 != ZWAAN_STATUS_OK, zwaan_last_error_message()});
                if (ctxq) { zwaan_context_free(ctxq); }
                zwaan_model_free(m);
            }
            zwaan_engine_free(eng);
        }
    }
    {
        const std::string p = td + "/tok_nfc.gguf";
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", "qwen2");
        gguf_set_val_str(gc, "tokenizer.ggml.model", "t5");
        gguf_set_val_bool(gc, "tokenizer.ggml.normalizer.nfc", true);
        const char * toks[4] = {"<unk>", "a", "b", "c"};
        float scores[4] = {0.0f, -1.0f, -2.0f, -3.0f};
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 4);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores, 4 * sizeof(float));
        gguf_write_to_file(gc, p.c_str(), true); gguf_free(gc);
        std::unique_ptr<NativeGgufModel> g;
        auto oe = NativeGgufModel::open(p, {}, g);
        std::unique_ptr<ZwaanTokenizer> tok;
        auto tr = oe.ok() ? ZwaanTokenizer::load(*g, tok) : TokenizerResult{false, oe.message};
        cases.push_back({"tokenizer_normalizer_nfc_true", !tr.ok, tr.error});
    }
    if (!o.model.empty() && fs::exists(o.model)) {
        LoaderOptions lopt{}; lopt.map_tensors = false;
        std::unique_ptr<NativeGgufModel> g; std::unique_ptr<ZwaanTokenizer> tok;
        if (NativeGgufModel::open(o.model, lopt, g).ok() && ZwaanTokenizer::load(*g, tok).ok) {
            std::string rendered;
            auto cr = tok->apply_chat_template({{"user", "hi"}}, true,
                "{% for m in messages %}{% if m.magic %}{{ m.content | upper }}{% endif %}{% endfor %}", rendered);
            cases.push_back({"arbitrary_jinja_override", !cr.ok, cr.error});
        }
    }
    fs::remove_all(td);
    int n_pass = 0;
    std::printf("{\"mode\":\"fail-closed\",\"cases\":[");
    for (size_t i = 0; i < cases.size(); ++i) {
        if (cases[i].rejected) { ++n_pass; }
        std::printf("%s{\"name\":\"%s\",\"fail_closed\":%s,\"detail\":\"%s\"}",
                    i ? "," : "", json_esc(cases[i].name).c_str(),
                    cases[i].rejected ? "true" : "false", json_esc(cases[i].detail).c_str());
    }
    std::printf("],\"passed\":%d,\"total\":%zu}\n", n_pass, cases.size());
    return (n_pass == static_cast<int>(cases.size())) ? 0 : 1;
}

int run_eval_native_c_abi(const Opts & o) {
    const ProcIo io0 = read_proc_io();
    const int64_t swap0 = read_kv_kib("/proc/self/status", "VmSwap:");
    zwaan_engine_params_t ep = zwaan_engine_default_params(); ep.quiet_logs = true;
    zwaan_engine_t * eng = nullptr;
    if (zwaan_engine_create(&ep, &eng) != ZWAAN_STATUS_OK) { return 1; }
    zwaan_model_params_t mp = zwaan_model_default_params();
    mp.n_gpu_layers = o.ngl; mp.n_cpu_moe = o.n_cpu_moe;
    zwaan_model_t * model = nullptr;
    const auto t0 = std::chrono::steady_clock::now();
    if (zwaan_model_load(eng, o.model.c_str(), &mp, &model) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "C ABI load failed: %s\n", zwaan_last_error_message());
        zwaan_engine_free(eng); return 1;
    }
    zwaan_context_params_t cp = zwaan_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(o.n_ctx); cp.n_ubatch = static_cast<uint32_t>(o.ubatch);
    cp.n_threads = o.n_threads; cp.n_threads_batch = o.n_threads;
    cp.kv_offload = (o.ngl > 0); cp.flash_attn = (o.fa != 0);
    cp.prefill_mode = o.p3 ? ZWAAN_PREFILL_MODE_LAYER_MAJOR_P3 : ZWAAN_PREFILL_MODE_AUTO;
    zwaan_context_t * ctx = nullptr;
    if (zwaan_context_create(model, &cp, &ctx) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "C ABI ctx failed: %s\n", zwaan_last_error_message());
        zwaan_model_free(model); zwaan_engine_free(eng); return 1;
    }
    const double load_ms = ms_since(t0);
    zwaan_model_info_t info{}; info.struct_size = sizeof(info); info.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    zwaan_model_get_info(model, &info);
    std::vector<zwaan_token_t> ptoks(512); size_t n_pt = 0;
    zwaan_tokenize(model, kPromptP1, std::strlen(kPromptP1), true, false, ptoks.data(), ptoks.size(), &n_pt);
    ptoks.resize(n_pt);
    const auto tp0 = std::chrono::steady_clock::now();
    if (zwaan_eval_prefill(ctx, 0, ptoks.data(), n_pt, 0, true) != ZWAAN_STATUS_OK) {
        std::fprintf(stderr, "C ABI prefill failed: %s\n", zwaan_last_error_message());
        zwaan_context_free(ctx); zwaan_model_free(model); zwaan_engine_free(eng); return 1;
    }
    const double ttft_ms = ms_since(tp0);
    zwaan_logits_view_t lv{}; lv.struct_size = sizeof(lv); lv.abi_version = ZWAAN_ENGINE_ABI_VERSION;
    zwaan_context_get_logits_view(ctx, -1, &lv);
    std::vector<int32_t> gen;
    int32_t cur = lv.data ? argmax_f32(lv.data, lv.vocab_size) : 0;
    double dec_ms = 0.0;
    const int32_t n_gen = std::max(1, o.n_gen);
    for (int32_t s = 0; s < n_gen; ++s) {
        gen.push_back(cur);
        if (zwaan_token_is_eog(model, cur) || s + 1 >= n_gen) { break; }
        const auto td0 = std::chrono::steady_clock::now();
        if (zwaan_eval_decode(ctx, 0, cur, static_cast<zwaan_pos_t>(n_pt) + s, true) != ZWAAN_STATUS_OK) { break; }
        zwaan_context_get_logits_view(ctx, -1, &lv);
        cur = argmax_f32(lv.data, lv.vocab_size);
        dec_ms += ms_since(td0);
    }
    const ProcIo io1 = read_proc_io();
    const int64_t swap1 = read_kv_kib("/proc/self/status", "VmSwap:");
    std::printf("{\"engine\":\"zwaan_native_c_abi\",\"model\":\"%s\",\"arch\":\"%s\",\"ngl\":%d,"
                "\"n_cpu_moe\":%d,\"p3\":%s,\"fa\":%s,\"n_ctx\":%d,\"cache_state\":\"%s\","
                "\"load_ms\":%.3f,\"ttft_ms\":%.3f,\"prefill_tok_s\":%.3f,\"decode_tok_s\":%.3f,"
                "\"peak_rss_mib\":%.2f,\"swap_delta_kib\":%lld,\"read_bytes_delta\":%lld,\"n_prompt\":%zu,\"gen_tokens\":[",
                json_esc(fs::path(o.model).filename().string()).c_str(), json_esc(info.arch_name).c_str(),
                o.ngl, o.n_cpu_moe, o.p3 ? "true" : "false", o.fa ? "true" : "false", o.n_ctx,
                json_esc(o.cache_state).c_str(), load_ms, ttft_ms, ttft_ms > 0 ? 1000.0 * n_pt / ttft_ms : 0.0,
                (dec_ms > 0 && gen.size() > 1) ? 1000.0 * (gen.size() - 1) / dec_ms : 0.0, peak_rss_mib(),
                static_cast<long long>((swap1 >= 0 && swap0 >= 0) ? (swap1 - swap0) : 0),
                static_cast<long long>((io1.read_bytes >= 0 && io0.read_bytes >= 0) ? (io1.read_bytes - io0.read_bytes) : -1), n_pt);
    for (size_t i = 0; i < gen.size(); ++i) { std::printf("%s%d", i ? "," : "", gen[i]); }
    std::printf("]}\n");
    zwaan_context_free(ctx); zwaan_model_free(model); zwaan_engine_free(eng);
    return 0;
}

int run_eval_native(const Opts & o) {
    if (o.use_c_abi) { return run_eval_native_c_abi(o); }
    ensure_ggml_backends_loaded();
    ggml_backend_dev_t gpu_dev = (o.ngl > 0) ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) : nullptr;
    size_t vram_free_idle = 0, vram_total = 0;
    if (gpu_dev) { ggml_backend_dev_memory(gpu_dev, &vram_free_idle, &vram_total); }
    const ProcIo io0 = read_proc_io();
    const int64_t swap0 = read_kv_kib("/proc/self/status", "VmSwap:");
    const auto t_load0 = std::chrono::steady_clock::now();
    WeightMaterializeOptions wopt{}; wopt.n_gpu_layers = gpu_dev ? o.ngl : 0; wopt.gpu_device = gpu_dev;
    std::unique_ptr<NativeWeightModel> nm;
    if (!NativeWeightModel::load(o.model, wopt, nm)) { std::fprintf(stderr, "NATIVE load failed\n"); return 1; }
    std::unique_ptr<ZwaanTokenizer> tok;
    if (!ZwaanTokenizer::load(nm->gguf(), tok).ok) { std::fprintf(stderr, "NATIVE tok load failed\n"); return 1; }
    Qwen2ContextConfig cfg{};
    cfg.n_ctx = o.n_ctx; cfg.n_ubatch = o.ubatch; cfg.n_seq_max = 1;
    cfg.n_threads = o.n_threads; cfg.n_threads_batch = o.n_threads;
    cfg.kv_type_k = parse_kv_type(o.kv_k); cfg.kv_type_v = parse_kv_type(o.kv_v);
    cfg.kv_offload = (gpu_dev != nullptr);
    cfg.attn_dispatch = o.fa ? AttentionDispatch::FlashAttn : AttentionDispatch::Standard;
    std::unique_ptr<Qwen2Runner> runner;
    auto cr = Qwen2Runner::create(*nm, cfg, runner);
    if (!cr) { std::fprintf(stderr, "NATIVE runner create failed: %s\n", cr.error.c_str()); return 1; }
    const double load_ms = ms_since(t_load0);
    size_t vram_free_min = vram_free_idle;
    auto sample_vram = [&]() {
        if (!gpu_dev) { return; }
        size_t f = 0, t = 0; ggml_backend_dev_memory(gpu_dev, &f, &t);
        if (f < vram_free_min) { vram_free_min = f; }
    };
    sample_vram();
    const int32_t n_vocab = runner->vocab_size();
    std::vector<DumpedPos> dumped;
    if (o.smoke_pp > 0) {
        auto ids = tok->encode(kEvalEnglish, true, false);
        const size_t len = std::min<size_t>(ids.size(), static_cast<size_t>(o.smoke_pp));
        ids.resize(len);
        std::vector<uint8_t> mask(len, 0);
        const auto picks = pick_sample_positions(static_cast<int32_t>(len), 4);
        for (int32_t p : picks) { mask[static_cast<size_t>(p)] = 1; }
        runner->reset();
        if (!runner->eval_tokens_masked(ids.data(), len, 0, mask.data())) { return 1; }
        sample_vram();
        for (size_t oi = 0; oi < picks.size(); ++oi) {
            const float * lg = runner->logits_data(static_cast<int32_t>(oi));
            DumpedPos dp{2, 0, picks[oi], ids[static_cast<size_t>(picks[oi] + 1)], {}};
            dp.logits.assign(lg, lg + n_vocab); dumped.push_back(std::move(dp));
        }
    }
    int32_t en_n = 0, tr_n = 0, en_c = 0, tr_c = 0;
    double en_s = 0.0, tr_s = 0.0;
    if (o.eval_ppl) {
        auto eval_lang = [&](const char * text, int32_t tag, int32_t & ns, double & nl, int32_t & nc) {
            const auto all_ids = tok->encode(text, tag == 0, false);
            const int32_t clen = std::min(o.chunk_len, o.ubatch);
            for (size_t off = 0; off + 4 <= all_ids.size() && nc < o.max_chunks_lang; off += static_cast<size_t>(clen)) {
                const size_t len = std::min<size_t>(static_cast<size_t>(clen), all_ids.size() - off);
                if (len < 4) { break; }
                std::vector<uint8_t> mask(len, 1); mask[len - 1] = 0;
                runner->reset();
                auto er = runner->eval_tokens_masked(all_ids.data() + off, len, 0, mask.data());
                if (!er) { std::fprintf(stderr, "NATIVE PPL failed: %s\n", er.error.c_str()); return false; }
                sample_vram();
                const auto picks = pick_sample_positions(static_cast<int32_t>(len), 2);
                for (size_t p = 0; p + 1 < len; ++p) {
                    const float * lg = runner->logits_data(static_cast<int32_t>(p));
                    const int32_t tgt = all_ids[off + p + 1];
                    nl += token_nll(lg, n_vocab, tgt); ++ns;
                    if (!o.dump_logits.empty() && std::find(picks.begin(), picks.end(), static_cast<int32_t>(p)) != picks.end()) {
                        DumpedPos dp{tag, nc, static_cast<int32_t>(p), tgt, {}};
                        dp.logits.assign(lg, lg + n_vocab); dumped.push_back(std::move(dp));
                    }
                }
                ++nc;
            }
            return true;
        };
        if (!eval_lang(kEvalEnglish, 0, en_n, en_s, en_c) || !eval_lang(kEvalTurkish, 1, tr_n, tr_s, tr_c)) { return 1; }
    }
    std::vector<PromptResult> prompts_out;
    if (o.eval_nootxlm) {
        const std::vector<std::pair<std::string, std::string>> plist = {
            {"P1", kPromptP1}, {"P2", kPromptP2}, {"P3", kPromptP3}, {"P4", build_prompt_p4()}
        };
        for (const auto & [pid, ptext] : plist) {
            PromptResult pr; pr.id = pid; pr.prompt_tokens = tok->encode(ptext, true, false);
            if (static_cast<int32_t>(pr.prompt_tokens.size()) + 4 >= o.n_ctx) { continue; }
            runner->reset();
            const auto tp0 = std::chrono::steady_clock::now();
            auto er = runner->eval_tokens(pr.prompt_tokens.data(), pr.prompt_tokens.size(), 0, true);
            pr.ttft_ms = ms_since(tp0);
            if (!er) { std::fprintf(stderr, "NATIVE %s prefill failed: %s\n", pid.c_str(), er.error.c_str()); return 1; }
            sample_vram();
            pr.prefill_tok_s = pr.ttft_ms > 0 ? 1000.0 * pr.prompt_tokens.size() / pr.ttft_ms : 0.0;
            const float * lg0 = runner->logits_data(-1);
            if (pid == "P4" && o.dump_p4_last && !o.dump_logits.empty()) {
                DumpedPos dp{3, 0, static_cast<int32_t>(pr.prompt_tokens.size()) - 1, -1, {}};
                dp.logits.assign(lg0, lg0 + n_vocab); dumped.push_back(std::move(dp));
            }
            int32_t cur = argmax_f32(lg0, n_vocab);
            const int32_t max_new = std::min(o.n_gen, o.n_ctx - static_cast<int32_t>(pr.prompt_tokens.size()) - 1);
            auto t_ds = std::chrono::steady_clock::now(), t_32 = t_ds;
            bool h32 = false;
            int32_t pos = static_cast<int32_t>(pr.prompt_tokens.size());
            for (int32_t step = 0; step < max_new; ++step) {
                pr.gen_tokens.push_back(cur);
                if (step == 31) { t_32 = std::chrono::steady_clock::now(); h32 = true; }
                if (tok->is_eog(cur)) { pr.stopped_eog = true; break; }
                if (step + 1 >= max_new) { break; }
                if (!runner->eval_tokens(&cur, 1, pos, true)) { return 1; }
                sample_vram(); runner->sample_greedy(-1, cur); ++pos;
            }
            const auto t_de = std::chrono::steady_clock::now();
            pr.decode_all_ms = std::chrono::duration<double, std::milli>(t_de - t_ds).count();
            pr.decode_all_tok_s = (pr.decode_all_ms > 0 && pr.gen_tokens.size() > 1) ? 1000.0 * (pr.gen_tokens.size() - 1) / pr.decode_all_ms : 0.0;
            if (h32 && pr.gen_tokens.size() > 32) {
                pr.span_start = 33; pr.span_end = static_cast<int32_t>(pr.gen_tokens.size());
                pr.span_ms = std::chrono::duration<double, std::milli>(t_de - t_32).count();
                pr.span_tok_s = pr.span_ms > 0 ? 1000.0 * (pr.span_end - 32) / pr.span_ms : 0.0;
            }
            pr.gen_text = tok->decode(pr.gen_tokens.data(), pr.gen_tokens.size(), false, false);
            prompts_out.push_back(std::move(pr));
        }
    }
    std::string chat_rendered; bool chat_ok = false;
    if (o.eval_chat) { chat_ok = tok->apply_chat_template({{"user", kPromptP1}}, true, "", chat_rendered).ok; }
    if (!o.dump_logits.empty() && !write_logits_dump(o.dump_logits, n_vocab, dumped)) { return 1; }
    const auto st = runner->stats();
    const ProcIo io1 = read_proc_io();
    const int64_t swap1 = read_kv_kib("/proc/self/status", "VmSwap:");
    auto mib = [](size_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::printf("{\n  \"engine\":\"zwaan_native\",\"model\":\"%s\",\"arch\":\"%s\",\"arch_kind\":\"%s\","
                "\"backend\":\"%s\",\"ngl\":%d,\"flash_attn\":%s,\"kv_k\":\"%s\",\"kv_v\":\"%s\","
                "\"kv_layers_promoted_f16\":%u,\"n_ctx\":%d,\"n_threads\":%d,\"vocab_size\":%d,"
                "\"cache_state\":\"%s\",\"oracle_use_extra_bufts\":null,\"load_ms\":%.3f,\"peak_rss_mib\":%.2f,"
                "\"vram_idle_mib\":%.2f,\"vram_raw_peak_mib\":%.2f,\"vram_delta_mib\":%.2f,"
                "\"swap_delta_kib\":%lld,\"read_bytes_delta\":%lld,\"rchar_delta\":%lld,"
                "\"kv_cache_bytes\":%llu,\"workspace_gpu_bytes\":%llu,\"workspace_cpu_bytes\":%llu,\"dumped_positions\":%zu,\n",
                json_esc(fs::path(o.model).filename().string()).c_str(), json_esc(nm->arch().arch_name).c_str(),
                arch_kind_name(nm->arch().kind), gpu_dev ? "cuda" : "cpu", gpu_dev ? o.ngl : 0,
                st.using_flash_attn ? "true" : "false", o.kv_k.c_str(), o.kv_v.c_str(), st.kv_layers_promoted_f16,
                o.n_ctx, o.n_threads, n_vocab, json_esc(o.cache_state).c_str(), load_ms, peak_rss_mib(),
                vram_total > vram_free_idle ? mib(vram_total - vram_free_idle) : 0.0,
                vram_total > vram_free_min ? mib(vram_total - vram_free_min) : 0.0,
                vram_free_idle > vram_free_min ? mib(vram_free_idle - vram_free_min) : 0.0,
                static_cast<long long>((swap1 >= 0 && swap0 >= 0) ? (swap1 - swap0) : 0),
                static_cast<long long>((io1.read_bytes >= 0 && io0.read_bytes >= 0) ? (io1.read_bytes - io0.read_bytes) : -1),
                static_cast<long long>((io1.rchar >= 0 && io0.rchar >= 0) ? (io1.rchar - io0.rchar) : -1),
                static_cast<unsigned long long>(st.kv_cache_bytes),
                static_cast<unsigned long long>(st.compute_workspace_gpu),
                static_cast<unsigned long long>(st.compute_workspace_cpu), dumped.size());
    print_ppl_summary(en_n, en_s, en_c, tr_n, tr_s, tr_c);
    std::printf("  \"chat_ok\":%s,\"chat_rendered\":\"%s\",\"prompts\":[\n", chat_ok ? "true" : "false", json_esc(chat_rendered).c_str());
    for (size_t i = 0; i < prompts_out.size(); ++i) { print_prompt_json(prompts_out[i], i + 1 < prompts_out.size()); }
    std::printf("  ]\n}\n");
    return 0;
}

#else // ZWAAN_ORACLE_ONLY (isolated 1579b02 libllama.so)

std::vector<int32_t> llama_tok_vec(const llama_vocab * vocab, const std::string & s, bool add_bos) {
    std::vector<int32_t> out(s.size() + 32);
    int32_t n = llama_tokenize(vocab, s.c_str(), static_cast<int32_t>(s.size()), out.data(), static_cast<int32_t>(out.size()), add_bos, false);
    if (n < 0) {
        out.resize(static_cast<size_t>(-n));
        n = llama_tokenize(vocab, s.c_str(), static_cast<int32_t>(s.size()), out.data(), static_cast<int32_t>(out.size()), add_bos, false);
    }
    out.resize(n > 0 ? static_cast<size_t>(n) : 0u);
    return out;
}

std::string llama_detok_vec(const llama_vocab * vocab, const std::vector<int32_t> & ids) {
    std::string out; char buf[256];
    for (int32_t id : ids) {
        int32_t n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, false);
        if (n > 0) { out.append(buf, static_cast<size_t>(n)); }
    }
    return out;
}

int run_eval_oracle(const Opts & o) {
    const ProcIo io0 = read_proc_io();
    const int64_t swap0 = read_kv_kib("/proc/self/status", "VmSwap:");
    llama_backend_init();
    const auto t_load0 = std::chrono::steady_clock::now();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = o.ngl; mp.use_extra_bufts = false;
    llama_model * lm = llama_model_load_from_file(o.model.c_str(), mp);
    if (!lm) { llama_backend_free(); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(lm);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = static_cast<uint32_t>(o.n_ctx); cp.n_batch = static_cast<uint32_t>(o.ubatch);
    cp.n_ubatch = static_cast<uint32_t>(o.ubatch); cp.n_threads = o.n_threads; cp.n_threads_batch = o.n_threads;
    cp.offload_kqv = (o.ngl > 0); cp.op_offload = (o.ngl > 0);
    cp.type_k = parse_kv_type(o.kv_k); cp.type_v = parse_kv_type(o.kv_v);
    cp.flash_attn_type = o.fa ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * lc = llama_init_from_model(lm, cp);
    if (!lc) { llama_model_free(lm); llama_backend_free(); return 1; }
    const double load_ms = ms_since(t_load0);
    llama_batch batch = llama_batch_init(o.ubatch, 0, 1);
    std::vector<DumpedPos> dumped;
    auto decode_chunk = [&](const int32_t * toks, int32_t n, int32_t pos0, bool all_logits) -> int {
        for (int32_t off = 0; off < n;) {
            const int32_t step = std::min(o.ubatch, n - off);
            batch.n_tokens = step;
            for (int32_t i = 0; i < step; ++i) {
                batch.token[i] = toks[off + i]; batch.pos[i] = pos0 + off + i;
                batch.n_seq_id[i] = 1; batch.seq_id[i][0] = 0;
                batch.logits[i] = all_logits ? 1 : ((off + i + 1 == n) ? 1 : 0);
            }
            const int rc = llama_decode(lc, batch);
            if (rc != 0) { return rc; }
            off += step;
        }
        return 0;
    };
    if (o.smoke_pp > 0) {
        auto ids = llama_tok_vec(vocab, kEvalEnglish, true);
        const int32_t len = static_cast<int32_t>(std::min<size_t>(ids.size(), static_cast<size_t>(o.smoke_pp)));
        ids.resize(static_cast<size_t>(len));
        llama_memory_clear(llama_get_memory(lc), true);
        if (decode_chunk(ids.data(), len, 0, true) != 0) { return 1; }
        for (int32_t p : pick_sample_positions(len, 4)) {
            const float * lg = llama_get_logits_ith(lc, p);
            DumpedPos dp{2, 0, p, ids[static_cast<size_t>(p + 1)], {}};
            dp.logits.assign(lg, lg + n_vocab); dumped.push_back(std::move(dp));
        }
    }
    int32_t en_n = 0, tr_n = 0, en_c = 0, tr_c = 0;
    double en_s = 0.0, tr_s = 0.0;
    if (o.eval_ppl) {
        auto eval_lang = [&](const char * text, int32_t tag, int32_t & ns, double & nl, int32_t & nc) {
            const auto all_ids = llama_tok_vec(vocab, text, tag == 0);
            const int32_t clen = std::min(o.chunk_len, o.ubatch);
            for (size_t off = 0; off + 4 <= all_ids.size() && nc < o.max_chunks_lang; off += static_cast<size_t>(clen)) {
                const int32_t len = static_cast<int32_t>(std::min<size_t>(static_cast<size_t>(clen), all_ids.size() - off));
                if (len < 4) { break; }
                llama_memory_clear(llama_get_memory(lc), true);
                if (decode_chunk(all_ids.data() + off, len, 0, true) != 0) { return false; }
                const auto picks = pick_sample_positions(len, 2);
                for (int32_t p = 0; p + 1 < len; ++p) {
                    const float * lg = llama_get_logits_ith(lc, p);
                    const int32_t tgt = all_ids[off + static_cast<size_t>(p + 1)];
                    nl += token_nll(lg, n_vocab, tgt); ++ns;
                    if (!o.dump_logits.empty() && std::find(picks.begin(), picks.end(), p) != picks.end()) {
                        DumpedPos dp{tag, nc, p, tgt, {}};
                        dp.logits.assign(lg, lg + n_vocab); dumped.push_back(std::move(dp));
                    }
                }
                ++nc;
            }
            return true;
        };
        if (!eval_lang(kEvalEnglish, 0, en_n, en_s, en_c) || !eval_lang(kEvalTurkish, 1, tr_n, tr_s, tr_c)) { return 1; }
    }
    std::vector<PromptResult> prompts_out;
    if (o.eval_nootxlm) {
        const std::vector<std::pair<std::string, std::string>> plist = {
            {"P1", kPromptP1}, {"P2", kPromptP2}, {"P3", kPromptP3}, {"P4", build_prompt_p4()}
        };
        for (const auto & [pid, ptext] : plist) {
            PromptResult pr; pr.id = pid; pr.prompt_tokens = llama_tok_vec(vocab, ptext, true);
            if (static_cast<int32_t>(pr.prompt_tokens.size()) + 4 >= o.n_ctx) { continue; }
            llama_memory_clear(llama_get_memory(lc), true);
            const auto tp0 = std::chrono::steady_clock::now();
            if (decode_chunk(pr.prompt_tokens.data(), static_cast<int32_t>(pr.prompt_tokens.size()), 0, false) != 0) { return 1; }
            pr.ttft_ms = ms_since(tp0);
            pr.prefill_tok_s = pr.ttft_ms > 0 ? 1000.0 * pr.prompt_tokens.size() / pr.ttft_ms : 0.0;
            const float * lg0 = llama_get_logits_ith(lc, -1);
            if (pid == "P4" && o.dump_p4_last && !o.dump_logits.empty()) {
                DumpedPos dp{3, 0, static_cast<int32_t>(pr.prompt_tokens.size()) - 1, -1, {}};
                dp.logits.assign(lg0, lg0 + n_vocab); dumped.push_back(std::move(dp));
            }
            int32_t cur = argmax_f32(lg0, n_vocab);
            const int32_t max_new = std::min(o.n_gen, o.n_ctx - static_cast<int32_t>(pr.prompt_tokens.size()) - 1);
            auto t_ds = std::chrono::steady_clock::now(), t_32 = t_ds;
            bool h32 = false;
            int32_t pos = static_cast<int32_t>(pr.prompt_tokens.size());
            for (int32_t step = 0; step < max_new; ++step) {
                pr.gen_tokens.push_back(cur);
                if (step == 31) { t_32 = std::chrono::steady_clock::now(); h32 = true; }
                if (llama_vocab_is_eog(vocab, cur)) { pr.stopped_eog = true; break; }
                if (step + 1 >= max_new) { break; }
                if (decode_chunk(&cur, 1, pos, false) != 0) { return 1; }
                cur = argmax_f32(llama_get_logits_ith(lc, -1), n_vocab); ++pos;
            }
            const auto t_de = std::chrono::steady_clock::now();
            pr.decode_all_ms = std::chrono::duration<double, std::milli>(t_de - t_ds).count();
            pr.decode_all_tok_s = (pr.decode_all_ms > 0 && pr.gen_tokens.size() > 1) ? 1000.0 * (pr.gen_tokens.size() - 1) / pr.decode_all_ms : 0.0;
            if (h32 && pr.gen_tokens.size() > 32) {
                pr.span_start = 33; pr.span_end = static_cast<int32_t>(pr.gen_tokens.size());
                pr.span_ms = std::chrono::duration<double, std::milli>(t_de - t_32).count();
                pr.span_tok_s = pr.span_ms > 0 ? 1000.0 * (pr.span_end - 32) / pr.span_ms : 0.0;
            }
            pr.gen_text = llama_detok_vec(vocab, pr.gen_tokens);
            prompts_out.push_back(std::move(pr));
        }
    }
    std::string chat_rendered; bool chat_ok = false;
    if (o.eval_chat) {
        const char * tmpl = llama_model_chat_template(lm, nullptr);
        if (tmpl && tmpl[0]) {
            llama_chat_message msg{"user", kPromptP1}; std::vector<char> buf(1024);
            int32_t n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
            if (n >= static_cast<int32_t>(buf.size())) {
                buf.resize(static_cast<size_t>(n) + 1);
                n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
            }
            if (n > 0) { chat_rendered.assign(buf.data(), static_cast<size_t>(n)); chat_ok = true; }
        }
    }
    if (!o.dump_logits.empty() && !write_logits_dump(o.dump_logits, n_vocab, dumped)) { return 1; }
    const ProcIo io1 = read_proc_io();
    const int64_t swap1 = read_kv_kib("/proc/self/status", "VmSwap:");
    std::printf("{\n  \"engine\":\"llama_oracle_1579b02\",\"model\":\"%s\",\"backend\":\"%s\",\"ngl\":%d,"
                "\"flash_attn\":%s,\"kv_k\":\"%s\",\"kv_v\":\"%s\",\"n_ctx\":%d,\"n_threads\":%d,"
                "\"vocab_size\":%d,\"cache_state\":\"%s\",\"oracle_use_extra_bufts\":false,"
                "\"oracle_offload_kqv\":%s,\"oracle_op_offload\":%s,\"load_ms\":%.3f,\"peak_rss_mib\":%.2f,"
                "\"swap_delta_kib\":%lld,\"read_bytes_delta\":%lld,\"dumped_positions\":%zu,\n",
                json_esc(fs::path(o.model).filename().string()).c_str(), o.ngl > 0 ? "cuda" : "cpu", o.ngl,
                o.fa ? "true" : "false", o.kv_k.c_str(), o.kv_v.c_str(), o.n_ctx, o.n_threads, n_vocab,
                json_esc(o.cache_state).c_str(), o.ngl > 0 ? "true" : "false", o.ngl > 0 ? "true" : "false",
                load_ms, peak_rss_mib(),
                static_cast<long long>((swap1 >= 0 && swap0 >= 0) ? (swap1 - swap0) : 0),
                static_cast<long long>((io1.read_bytes >= 0 && io0.read_bytes >= 0) ? (io1.read_bytes - io0.read_bytes) : -1),
                dumped.size());
    print_ppl_summary(en_n, en_s, en_c, tr_n, tr_s, tr_c);
    std::printf("  \"chat_ok\":%s,\"chat_rendered\":\"%s\",\"prompts\":[\n", chat_ok ? "true" : "false", json_esc(chat_rendered).c_str());
    for (size_t i = 0; i < prompts_out.size(); ++i) { print_prompt_json(prompts_out[i], i + 1 < prompts_out.size()); }
    std::printf("  ]\n}\n");
    llama_batch_free(batch); llama_free(lc); llama_model_free(lm); llama_backend_free();
    return 0;
}
#endif

} // namespace

int main(int argc, char ** argv) {
    const Opts o = parse_opts(argc, argv);
#if !defined(ZWAAN_ORACLE_ONLY)
    if (o.mode == "header-only") { return run_header_only(o); }
    if (o.mode == "fail-closed") { return run_fail_closed(o); }
    if (o.model.empty()) { std::fprintf(stderr, "missing --model\n"); return 2; }
    return run_eval_native(o);
#else
    if (o.model.empty()) { std::fprintf(stderr, "missing --model\n"); return 2; }
    return run_eval_oracle(o);
#endif
}
