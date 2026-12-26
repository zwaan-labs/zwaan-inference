// Z8.2 Format, GGUF Hardening, Sharding, Quantization Caps & Anti-Amplification Test Suite.
// Links ONLY against zwaan_native_core sources + libggml-base (ZERO libllama dependency).

#include "zwaan_gguf_loader.h"
#include "zwaan_quant_caps.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "FAIL: " << msg << "\n";
    }
}

int count_open_fds() {
    int count = 0;
    if (DIR * d = opendir("/proc/self/fd")) {
        while (struct dirent * ent = readdir(d)) {
            if (ent->d_name[0] != '.') { ++count; }
        }
        closedir(d);
    }
    return count;
}

struct BufWriter {
    std::vector<uint8_t> buf;
    void u8(uint8_t v)   { buf.push_back(v); }
    void u32(uint32_t v) { for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF)); }
    void i32(int32_t v)  { u32(static_cast<uint32_t>(v)); }
    void u64(uint64_t v) { for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFF)); }
    void i64(int64_t v)  { u64(static_cast<uint64_t>(v)); }
    void str(const std::string & s) {
        u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) { str(k); u32(8); str(v); }
    void kv_u32(const std::string & k, uint32_t v)            { str(k); u32(4); u32(v); }
    void kv_i32(const std::string & k, int32_t v)             { str(k); u32(5); i32(v); }
    void kv_u64(const std::string & k, uint64_t v)            { str(k); u32(10); u64(v); }
    void pad_to(size_t align) {
        while (align > 1 && (buf.size() % align) != 0) { buf.push_back(0); }
    }
    void write_file(const fs::path & p) const {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        check(f.good(), "open temp file for write: " + p.string());
        f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        check(f.good(), "write temp file: " + p.string());
    }
};

struct SynthTensor {
    std::string          name;
    std::vector<int64_t> dims;
    int32_t              type;
    uint64_t             offset;
    std::vector<uint8_t> payload;
};

struct KvEntry {
    std::string kind; // "str", "u32", "i32", "u64"
    std::string key;
    std::string sval;
    uint64_t    uval = 0;
    int32_t     ival = 0;
};

void write_custom_gguf(
        const fs::path &                 path,
        uint32_t                         version,
        const std::vector<KvEntry> &     kvs,
        const std::vector<SynthTensor> & tensors,
        uint32_t                         align = 32,
        bool                             truncate_tail = false) {
    BufWriter w;
    w.buf.insert(w.buf.end(), {'G', 'G', 'U', 'F'});
    w.u32(version);
    w.u64(tensors.size());
    w.u64(kvs.size());
    for (const auto & kv : kvs) {
        if (kv.kind == "str")      w.kv_str(kv.key, kv.sval);
        else if (kv.kind == "u32") w.kv_u32(kv.key, static_cast<uint32_t>(kv.uval));
        else if (kv.kind == "i32") w.kv_i32(kv.key, kv.ival);
        else if (kv.kind == "u64") w.kv_u64(kv.key, kv.uval);
    }
    for (const auto & t : tensors) {
        w.str(t.name);
        w.u32(static_cast<uint32_t>(t.dims.size()));
        for (int64_t d : t.dims) { w.i64(d); }
        w.i32(t.type);
        w.u64(t.offset);
    }
    if (!tensors.empty()) {
        w.pad_to(align);
        for (const auto & t : tensors) {
            w.buf.insert(w.buf.end(), t.payload.begin(), t.payload.end());
            w.pad_to(align);
        }
        if (truncate_tail && w.buf.size() > 8) {
            w.buf.resize(w.buf.size() - 8);
        }
    }
    w.write_file(path);
}

void expect_reject(const fs::path & p, LoaderErrorCode expected_code, const char * label) {
    std::unique_ptr<NativeGgufModel> m;
    const LoaderError err = NativeGgufModel::open(p.string(), LoaderOptions{}, m);
    check(!err.ok() && m == nullptr, std::string("reject:") + label + " must fail");
    if (expected_code != LoaderErrorCode::Ok) {
        check(err.code == expected_code,
              std::string("reject:") + label + " code=" + std::to_string(static_cast<int>(err.code)) +
              " expected=" + std::to_string(static_cast<int>(expected_code)) + " msg=" + err.message);
    }
}

void test_gguf_versions_and_hardening(const fs::path & tmp) {
    const int fd_before = count_open_fds();

    // 1. GGUF v1 rejected with explicit conversion diagnostic.
    {
        auto p = tmp / "v1.gguf";
        write_custom_gguf(p, 1, {{"str", "general.architecture", "qwen2", 0, 0}}, {});
        std::unique_ptr<NativeGgufModel> m;
        const LoaderError err = NativeGgufModel::open(p.string(), LoaderOptions{}, m);
        check(!err.ok() && err.code == LoaderErrorCode::InvalidMagicOrVersion, "GGUF v1 rejected");
        check(err.message.find("GGUF v1") != std::string::npos, "GGUF v1 message mentions GGUF v1");
    }

    // 2. Endianness-swapped version (0x03000000) gives hint.
    {
        auto p = tmp / "v_endian.gguf";
        write_custom_gguf(p, 0x03000000u, {}, {});
        std::unique_ptr<NativeGgufModel> m;
        const LoaderError err = NativeGgufModel::open(p.string(), LoaderOptions{}, m);
        check(!err.ok() && err.code == LoaderErrorCode::InvalidMagicOrVersion, "endian-swapped version rejected");
        check(err.message.find("endianness") != std::string::npos, "endianness hint present");
    }

    // 3. Valid GGUF v2 single-file with imatrix & file_type=15 (MOSTLY_Q4_K_M).
    {
        auto p = tmp / "v2_imatrix.gguf";
        write_custom_gguf(p, 2, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"u32", "general.file_type", "", 15, 0},
            {"u32", "general.quantization_version", "", 2, 0},
            {"str", "quantize.imatrix.file", "imatrix.gguf", 0, 0},
            {"str", "quantize.imatrix.dataset", "calib.txt", 0, 0},
            {"u32", "quantize.imatrix.entries_count", "", 42, 0},
            {"u32", "quantize.imatrix.chunks_count", "", 7, 0},
        }, {
            {"token_embd.weight", {32, 4}, 2 /* Q4_0 */, 0, std::vector<uint8_t>(72, 0)},
        });
        std::unique_ptr<NativeGgufModel> m;
        const LoaderError err = NativeGgufModel::open(p.string(), LoaderOptions{}, m);
        check(err.ok() && m != nullptr, "GGUF v2 valid open: " + err.message);
        if (m) {
            const auto & md = m->metadata();
            check(md.gguf_version == 2u, "v2 version reported");
            check(md.has_file_type && md.file_type == 15u, "file_type=15 parsed");
            check(std::string(gguf_llama_file_type_name(md.file_type)) == "MOSTLY_Q4_K_M", "file_type 15 name");
            check(std::string(gguf_llama_file_type_name(32u)) == "MOSTLY_BF16", "file_type 32 name");
            check(md.has_quant_version && md.quant_version == 2u, "quant_version=2 parsed");
            check(md.imatrix.present && md.imatrix.file == "imatrix.gguf" &&
                  md.imatrix.dataset == "calib.txt" &&
                  md.imatrix.has_entries_count && md.imatrix.entries_count == 42u &&
                  md.imatrix.has_chunks_count && md.imatrix.chunks_count == 7u,
                  "imatrix metadata populated");
        }
    }

    // 4. Malformed imatrix / oversized general.file_type (> UINT32_MAX) fail-safe (no truncation, no abort).
    {
        auto p = tmp / "bad_meta_types.gguf";
        write_custom_gguf(p, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"u64", "general.file_type", "", (1ULL << 32) + 15ULL, 0},
            {"str", "general.quantization_version", "not_an_int", 0, 0},
            {"str", "quantize.imatrix.entries_count", "bad", 0, 0},
            {"i32", "quantize.imatrix.chunks_count", "", 0, -5},
        }, {});
        std::unique_ptr<NativeGgufModel> m;
        const LoaderError err = NativeGgufModel::open(p.string(), LoaderOptions{}, m);
        check(err.ok() && m != nullptr, "malformed optional quant meta does not crash");
        if (m) {
            check(!m->metadata().has_file_type, "oversized file_type rejected without truncation");
            check(!m->metadata().has_quant_version, "string quant_version ignored safely");
            check(!m->metadata().imatrix.has_entries_count, "string imatrix entries_count ignored safely");
            check(!m->metadata().imatrix.has_chunks_count, "negative imatrix chunks_count ignored safely");
        }
    }

    // 5. Hardened split.* attacks.
    {
        auto bad0 = tmp / "badidx-00000-of-00002.gguf";
        write_custom_gguf(bad0, 3, {{"str", "general.architecture", "qwen2", 0, 0}}, {});
        expect_reject(bad0, LoaderErrorCode::InconsistentShardMetadata, "split_idx_zero");

        auto bad3 = tmp / "badidx-00003-of-00002.gguf";
        write_custom_gguf(bad3, 3, {{"str", "general.architecture", "qwen2", 0, 0}}, {});
        expect_reject(bad3, LoaderErrorCode::InconsistentShardMetadata, "split_idx_gt_total");

        auto trunc_sc = tmp / "trunc_sc.gguf";
        write_custom_gguf(trunc_sc, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"u64", "split.count", "", (1ULL << 32) + 1ULL, 0},
        }, {});
        expect_reject(trunc_sc, LoaderErrorCode::InconsistentShardMetadata, "split_count_u32_overflow");

        auto str_sc = tmp / "str_sc.gguf";
        write_custom_gguf(str_sc, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"str", "split.count", "2", 0, 0},
        }, {});
        expect_reject(str_sc, LoaderErrorCode::InconsistentShardMetadata, "split_count_wrong_type");

        auto neg_sn = tmp / "neg_sn.gguf";
        write_custom_gguf(neg_sn, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"i32", "split.no", "", 0, -1},
        }, {});
        expect_reject(neg_sn, LoaderErrorCode::InconsistentShardMetadata, "split_no_negative");

        auto single_nonzero_sn = tmp / "single_nonzero_sn.gguf";
        write_custom_gguf(single_nonzero_sn, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"u32", "split.count", "", 1, 0},
            {"u32", "split.no", "", 1, 0},
        }, {});
        expect_reject(single_nonzero_sn, LoaderErrorCode::InconsistentShardMetadata, "split_count_1_nonzero_no");

        // Secondary shard declares split.tensors.count while primary omits it.
        auto s1 = tmp / "asym-00001-of-00002.gguf";
        auto s2 = tmp / "asym-00002-of-00002.gguf";
        write_custom_gguf(s1, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"u32", "split.count", "", 2, 0},
            {"u32", "split.no", "", 0, 0},
        }, {{"a", {8}, 0, 0, std::vector<uint8_t>(32, 1)}});
        write_custom_gguf(s2, 3, {
            {"str", "general.architecture", "qwen2", 0, 0},
            {"u32", "split.count", "", 2, 0},
            {"u32", "split.no", "", 1, 0},
            {"u64", "split.tensors.count", "", 99, 0},
        }, {{"b", {8}, 0, 0, std::vector<uint8_t>(32, 2)}});
        expect_reject(s1, LoaderErrorCode::InconsistentShardMetadata, "secondary_extra_split_tensors_count");

        // Truncated tensor data & unsupported/removed quant types (4, 5, 31, 44, 999).
        auto tp = tmp / "trunc_data.gguf";
        write_custom_gguf(tp, 3, {{"str", "general.architecture", "qwen2", 0, 0}},
                          {{"w", {32, 4}, 0, 0, std::vector<uint8_t>(512, 3)}}, 32, true);
        expect_reject(tp, LoaderErrorCode::OutOfBoundsLayout, "truncated_tensor_data");

        for (int32_t bad_t : {4, 5, 31, 32, 33, 36, 37, 38, 44, 999}) {
            auto bp = tmp / ("badtype_" + std::to_string(bad_t) + ".gguf");
            write_custom_gguf(bp, 3, {{"str", "general.architecture", "qwen2", 0, 0}},
                              {{"w", {32, 2}, bad_t, 0, std::vector<uint8_t>(128, 0)}});
            expect_reject(bp, LoaderErrorCode::Ok, "removed_or_unknown_dtype");
        }
    }

    // 6. Zero FD leak across all rejections.
    check(count_open_fds() == fd_before, "zero FD leak in hardening tests");
}

void test_quant_caps_and_anti_amplification(const fs::path & tmp) {
    size_t wt_n = 0, kv_n = 0;
    const WeightQuantCap * wt = weight_quant_caps_table(wt_n);
    const KvQuantCap * kt = kv_quant_caps_table(kv_n);
    check(wt != nullptr && wt_n >= 40, "weight quant table populated");
    check(kt != nullptr && kv_n >= 4, "KV quant table populated");

    // Weight caps: verified common dtypes, MXFP4, ternary CPU-only, NVFP4/FP8 fail-closed.
    check(validate_weight_quant(0, QuantBackend::Cpu).allowed, "F32 CPU allowed");
    check(validate_weight_quant(1, QuantBackend::CudaSm86).allowed, "F16 CUDA allowed");
    check(validate_weight_quant(2, QuantBackend::CudaSm86, true).allowed, "Q4_0 CUDA+get_rows allowed");
    check(validate_weight_quant(12, QuantBackend::CudaSm86).allowed, "Q4_K CUDA allowed");
    check(validate_weight_quant(20, QuantBackend::CudaSm86).allowed, "IQ4_NL CUDA allowed");
    check(validate_weight_quant(30, QuantBackend::CudaSm86).allowed, "BF16 CUDA allowed");
    check(validate_weight_quant(34, QuantBackend::Cpu).allowed, "TQ1_0 CPU allowed");
    check(!validate_weight_quant(34, QuantBackend::CudaSm86).allowed, "TQ1_0 CUDA rejected fail-closed");
    check(validate_weight_quant(35, QuantBackend::Cpu).allowed, "TQ2_0 CPU allowed");
    check(!validate_weight_quant(35, QuantBackend::CudaSm86).allowed, "TQ2_0 CUDA rejected fail-closed");
    check(!validate_weight_quant(4, QuantBackend::Cpu).allowed, "removed Q4_2 rejected");
    check(!validate_weight_quant(31, QuantBackend::CudaSm86).allowed, "removed Q4_0_4_4 rejected");
    check(!validate_weight_quant(999, QuantBackend::Cpu).allowed, "unknown dtype 999 rejected");

    // Check MXFP4 matches empirically verified probe results on CPU+SM86.
    const auto * mxfp4 = lookup_weight_quant_cap(39);
    check(mxfp4 != nullptr && std::string(mxfp4->name) == "mxfp4", "MXFP4 entry present");
    check(mxfp4 && mxfp4->cpu_status == QuantSupportStatus::Verified &&
          mxfp4->cuda_sm86_status == QuantSupportStatus::Verified &&
          mxfp4->cpu_get_rows && mxfp4->cuda_sm86_get_rows,
          "MXFP4 verified for mul_mat+get_rows on CPU+SM86");
    check(validate_weight_quant(39, QuantBackend::Cpu, true).allowed, "MXFP4 CPU+get_rows allowed");
    check(validate_weight_quant(39, QuantBackend::CudaSm86, true).allowed, "MXFP4 SM86+get_rows allowed");
    const auto * nvfp4 = lookup_weight_quant_cap(40);
    check(nvfp4 != nullptr && std::string(nvfp4->name) == "nvfp4", "NVFP4 entry present");
    check(!validate_weight_quant(40, QuantBackend::CudaSm86).allowed, "NVFP4 requires scale -> fail-closed on standard matmul");
    check(!validate_weight_quant(40, QuantBackend::Cpu).allowed, "NVFP4 requires scale -> fail-closed on CPU standard matmul");
    const auto * fp8 = lookup_weight_quant_cap(43);
    check(fp8 != nullptr && std::string(fp8->name) == "f8_e4m3", "F8_E4M3 entry present");
    check(!validate_weight_quant(43, QuantBackend::CudaSm86).allowed, "F8_E4M3 requires scale -> fail-closed on standard matmul");
    check(!validate_weight_quant(43, QuantBackend::Cpu).allowed, "F8_E4M3 requires scale -> fail-closed on CPU standard matmul");
    check(validate_weight_quant(41, QuantBackend::CudaSm86).status == QuantSupportStatus::ImplementedUnverified,
          "Q1_0 marked ImplementedUnverified (synthetic only)");
    check(validate_weight_quant(42, QuantBackend::CudaSm86).status == QuantSupportStatus::ImplementedUnverified,
          "Q2_0 marked ImplementedUnverified (synthetic only)");

    // KV cache strict policy separation.
    KvQuantPolicy dflt{};
    check(validate_kv_quant(1 /* F16 */, dflt).allowed, "KV F16 lossless default allowed");
    check(!validate_kv_quant(8 /* Q8_0 */, dflt).allowed, "KV Q8_0 rejected by default (policy-gated)");
    check(!validate_kv_quant(2 /* Q4_0 */, dflt).allowed, "KV Q4_0 rejected by default (experimental opt-in)");
    check(!validate_kv_quant(0 /* F32 */, dflt).allowed, "KV F32 rejected with flash_attn=true");
    check(!validate_kv_quant(12 /* Q4_K */, dflt).allowed, "KV Q4_K unsupported");
    check(!validate_kv_quant(39 /* MXFP4 */, dflt).allowed, "KV MXFP4 rejected fail-closed");
    check(!validate_kv_quant(43 /* F8_E4M3 */, dflt).allowed, "KV F8_E4M3 rejected fail-closed");

    KvQuantPolicy pol_q8{}; pol_q8.allow_q8_0 = true;
    check(validate_kv_quant(8 /* Q8_0 */, pol_q8).allowed, "KV Q8_0 allowed when policy-enabled");
    check(!validate_kv_quant(2 /* Q4_0 */, pol_q8).allowed, "KV Q4_0 still blocked without experimental flag");

    KvQuantPolicy pol_q4{}; pol_q4.allow_q4_0_experimental = true;
    check(validate_kv_quant(2 /* Q4_0 */, pol_q4).allowed, "KV Q4_0 allowed with experimental opt-in");
    pol_q4.flash_attn = false;
    check(!validate_kv_quant(2 /* Q4_0 */, pol_q4).allowed, "KV Q4_0 blocked when flash_attn=false");
    check(validate_kv_quant(0 /* F32 */, pol_q4).allowed, "KV F32 allowed when flash_attn=false");

    // Compute dtype anti-amplification guard.
    const auto amp_q4_f16 = validate_compute_dtype(2 /* Q4_0 */, 1 /* F16 */, QuantBackend::CudaSm86, false);
    check(!amp_q4_f16.allowed && amp_q4_f16.silent_dequant_blocked, "silent Q4_0->F16 dequant blocked");
    check(weight_dequant_amplification_ratio(2, 1) > 3.0, "Q4_0->F16 amplification > 3x");
    check(weight_dequant_amplification_ratio(2, 0) > 6.0, "Q4_0->F32 amplification > 6x");

    const auto amp_tq_cuda = validate_compute_dtype(34 /* TQ1_0 */, 0 /* F32 */, QuantBackend::CudaSm86, false);
    check(!amp_tq_cuda.allowed && amp_tq_cuda.silent_dequant_blocked, "TQ1_0->F32 CUDA silent dequant blocked");
    const auto amp_tq_cuda_ov = validate_compute_dtype(34 /* TQ1_0 */, 0 /* F32 */, QuantBackend::CudaSm86, true);
    check(!amp_tq_cuda_ov.allowed, "unsupported backend weight refused even with override");

    check(validate_compute_dtype(2 /* Q4_0 */, 2 /* Q4_0 */, QuantBackend::CudaSm86).allowed,
          "native quantized Q4_0 kernel without dequant allowed");
    check(validate_compute_dtype(0 /* F32 */, 0 /* F32 */, QuantBackend::Cpu).allowed, "F32->F32 allowed");
    check(!validate_compute_dtype(1 /* F16 */, 0 /* F32 */, QuantBackend::Cpu, false).allowed,
          "silent F16->F32 upcast blocked without explicit override");
    check(validate_compute_dtype(1 /* F16 */, 0 /* F32 */, QuantBackend::Cpu, true).allowed,
          "explicit F16->F32 allowed with override");

    // Tied-embedding validator tests.
    {
        auto p_tied = tmp / "tied_ok.gguf";
        write_custom_gguf(p_tied, 3, {{"str", "general.architecture", "qwen2", 0, 0}},
                          {{"token_embd.weight", {32, 4}, 2 /* Q4_0 */, 0, std::vector<uint8_t>(72, 0)}});
        std::unique_ptr<NativeGgufModel> m;
        check(NativeGgufModel::open(p_tied.string(), LoaderOptions{}, m).ok(), "open tied_ok");
        auto r = validate_tied_embeddings(*m, QuantBackend::CudaSm86);
        check(r.valid && r.is_tied && r.tok_embd_type == 2 && r.output_type == 2, "tied Q4_0 valid on CUDA");
    }
    {
        auto p_tied_tq = tmp / "tied_tq.gguf";
        write_custom_gguf(p_tied_tq, 3, {{"str", "general.architecture", "bitnet", 0, 0}},
                          {{"token_embd.weight", {256, 2}, 34 /* TQ1_0 */, 0, std::vector<uint8_t>(108, 0)}});
        std::unique_ptr<NativeGgufModel> m;
        check(NativeGgufModel::open(p_tied_tq.string(), LoaderOptions{}, m).ok(), "open tied_tq");
        check(validate_tied_embeddings(*m, QuantBackend::Cpu).valid, "tied TQ1_0 valid on CPU");
        check(!validate_tied_embeddings(*m, QuantBackend::CudaSm86).valid, "tied TQ1_0 rejected on CUDA");
    }
    {
        auto p_untied_mismatch = tmp / "untied_mismatch.gguf";
        write_custom_gguf(p_untied_mismatch, 3, {{"str", "general.architecture", "qwen2", 0, 0}}, {
            {"token_embd.weight", {32, 4}, 2, 0, std::vector<uint8_t>(72, 0)},
            {"output.weight", {32, 8}, 8 /* Q8_0 */, 96, std::vector<uint8_t>(272, 0)},
        });
        std::unique_ptr<NativeGgufModel> m;
        check(NativeGgufModel::open(p_untied_mismatch.string(), LoaderOptions{}, m).ok(), "open untied_mismatch");
        check(!validate_tied_embeddings(*m, QuantBackend::CudaSm86).valid, "untied shape mismatch rejected");
    }
    {
        auto p_untied_ok = tmp / "untied_ok.gguf";
        write_custom_gguf(p_untied_ok, 3, {{"str", "general.architecture", "qwen2", 0, 0}}, {
            {"token_embd.weight", {32, 4}, 2 /* Q4_0 */, 0, std::vector<uint8_t>(72, 0)},
            {"output.weight", {32, 4}, 8 /* Q8_0 */, 96, std::vector<uint8_t>(136, 0)},
        });
        std::unique_ptr<NativeGgufModel> m;
        check(NativeGgufModel::open(p_untied_ok.string(), LoaderOptions{}, m).ok(), "open untied_ok");
        auto r = validate_tied_embeddings(*m, QuantBackend::CudaSm86);
        check(r.valid && !r.is_tied && r.tok_embd_type == 2 && r.output_type == 8, "untied mixed Q4_0/Q8_0 valid");
    }
}

void test_real_models_root(const fs::path & models_root) {
    if (!fs::exists(models_root)) {
        std::cerr << "SKIP: models_root missing: " << models_root << "\n";
        return;
    }
    const int fd_before = count_open_fds();
    const std::vector<std::pair<std::string, bool>> targets = {
        {"qwen2.5-0.5b/qwen2.5-0.5b-instruct-fp16.gguf", false},
        {"qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf", false},
        {"qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_k_m.gguf", false},
        {"z4-validation/SmolLM2-135M-Instruct-Q4_0.gguf", true},
        {"z4-validation/Qwen3-0.6B-Q4_0.gguf", true},
        {"z4-validation/Qwen3.5-0.8B-Q4_0.gguf", false},
        {"z4-validation/gemma-3-270m-it-Q4_0.gguf", true},
        {"z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf", false},
        {"gemma-4-E4B-it-Q4_K_M.gguf", true},
        {"gemma-4-26B_q4_0-it.gguf", false},
        {"Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", false},
        {"mmproj-gemma-4-E4B-BF16.gguf", false},
        {"mmproj-gemma-4-26B-BF16.gguf", false},
        {"mtp-gemma-4-E4B-it.gguf", false},
        {"mtp-gemma-4-26B-A4B-it.gguf", false},
        {"mtp-Qwen4-35B-A3B-Q4_0.gguf", false},
    };
    for (const auto & [rel, expect_imatrix] : targets) {
        const fs::path p = models_root / rel;
        if (!fs::exists(p)) {
            check(false, "missing expected local model: " + p.string());
            continue;
        }
        LoaderOptions opts;
        opts.map_tensors = false; // metadata + registry + shard validation only (no 31GB RSS fault)
        std::unique_ptr<NativeGgufModel> m;
        const LoaderError err = NativeGgufModel::open(p.string(), opts, m);
        check(err.ok() && m != nullptr, "open real model " + rel + ": " + err.message);
        if (!m) { continue; }
        const MixedQuantSummary mq = inspect_mixed_quantization(*m);
        check(mq.total_tensors == m->tensor_count() && mq.total_bytes == m->total_tensor_bytes(),
              "mixed quant summary matches model totals: " + rel);
        check(mq.all_supported_cpu && mq.all_supported_cuda_sm86,
              "all real tensor dtypes supported on CPU+SM86: " + rel);
        check(m->metadata().imatrix.present == expect_imatrix,
              "imatrix presence matches inventory: " + rel);
        if (rel == "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf") {
            check(m->shards().size() == 3u, "Qwen4 has 3 shards");
            check(m->shards()[0].tensor_count == 0u, "Qwen4 shard 0 is metadata-only");
            check(m->tensor_count() == 882u, "Qwen4 merged tensor count == 882");
            check(mq.is_mixed_quant && mq.buckets.size() == 5u, "Qwen4 has 5 mixed dtypes (BF16/F32/IQ4_NL/Q4_K/Q8_0)");
        }
        if (rel.find("mmproj-") != 0 && rel.find("mtp-") != 0) {
            const auto te = validate_tied_embeddings(*m, QuantBackend::CudaSm86);
            check(te.valid, "tied/untied embeddings valid on SM86: " + rel + " (" + te.reason + ")");
        }
        std::cout << "MODEL " << rel
                  << " arch=" << m->metadata().architecture
                  << " shards=" << m->shards().size()
                  << " tensors=" << m->tensor_count()
                  << " ftype=" << gguf_llama_file_type_name(m->metadata().file_type)
                  << " imatrix=" << (m->metadata().imatrix.present ? 1 : 0)
                  << " bpw=" << mq.estimated_bits_per_weight
                  << " dtypes=";
        for (size_t i = 0; i < mq.buckets.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << mq.buckets[i].type_name << ":" << mq.buckets[i].tensor_count;
        }
        std::cout << "\n";
    }
    check(count_open_fds() == fd_before, "zero FD leak across real model sweep");
}

} // namespace

int main(int argc, char ** argv) {
    const fs::path tmp = fs::temp_directory_path() / "zwaan_z8_format_quant_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    test_gguf_versions_and_hardening(tmp);
    test_quant_caps_and_anti_amplification(tmp);
    fs::remove_all(tmp);

    if (argc >= 2) {
        test_real_models_root(argv[1]);
    }
    std::printf("RESULT test_zwaan_z8_format_quant: %d PASS, %d FAIL\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
