// Zwaan Z8.3 Native Tokenizer Parity, SentencePiece, Chat Template & Fail-Closed Test Suite.
// Self-contained C++17. When compiled with -DZWAAN_HAS_LLAMA_ORACLE, also runs live differential
// parity checks against llama.cpp (1579b02) libllama.so (validation test ONLY; native libs stay
// 100% libllama-free).

#include "zwaan_gguf_loader.h"
#include "zwaan_tokenizer.h"

#include "gguf.h"

#ifdef ZWAAN_HAS_LLAMA_ORACLE
#include "llama.h"
#endif

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace zwaan::native;

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (cond) { ++g_pass; }                                                            \
        else { ++g_fail; std::cerr << "[FAIL] L" << __LINE__ << ": " << (msg) << "\n"; }   \
    } while (0)

std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n";  break;
            case '\r': o += "\\r";  break;
            case '\t': o += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", c);
                    o += b;
                } else {
                    o.push_back(static_cast<char>(c));
                }
        }
    }
    return o;
}

std::string tmp_gguf_path(const char * tag) {
    return "/tmp/zwaan_z8_tok_" + std::to_string(static_cast<long>(getpid())) + "_" + tag + ".gguf";
}

bool write_gguf_file(gguf_context * gc, const std::string & path) {
    return gguf_write_to_file(gc, path.c_str(), /*only_meta=*/true);
}

TokenizerResult load_from_path(const std::string & path, std::unique_ptr<ZwaanTokenizer> & out_tok) {
    out_tok.reset();
    LoaderOptions lopt{};
    lopt.map_tensors = false;
    std::unique_ptr<NativeGgufModel> gguf;
    auto lerr = NativeGgufModel::open(path, lopt, gguf);
    if (!lerr) { return {false, "open failed: " + lerr.message}; }
    return ZwaanTokenizer::load(*gguf, out_tok);
}

struct CorpusItem {
    std::string name;
    bool        parse_special;
    std::string text;
};

std::vector<CorpusItem> build_corpus() {
    return {
        {"empty", false, ""},
        {"en_basic", false, "Hello, world! How are you doing today?"},
        {"en_contractions", false, "I'm sure you'll say we've done what's right—they'd didn't I'M HE'LL."},
        {"turkish_caps_diacritics", false, "\xC4\xB0STANBUL \xC3\xA7" "a\xC4\x9Fr\xC4\xB1 \xC3\xB6\xC4\x9Frenci \xC4\xB1\xC5\x9F\xC4\xB1k \xC5\x9F\xC3\xBCk\xC3\xBCr \xC3\xBCzg\xC3\xBCn"},
        {"turkish_question", false, "\xC4\xB0stanbul'da hava g\xC3\xBCne\xC5\x9Fli mi?"},
        {"turkish_mixed", false, "T\xC3\xBCrkiye'nin ba\xC5\x9Fkenti Ankara'd\xC4\xB1r. \xC4\x9E\xC4\x9F\xC5\x9E\xC5\x9F\xC4\xB0\xC4\xB1\xC3\x96\xC3\xB6\xC3\x9C\xC3\xBC\xC3\x87\xC3\xA7 2026!"},
        {"cjk_ja_ko", false, "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C\xEF\xBC\x81\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF \xEC\x95\x88\xEB\x85\x95\xED\x95\x98\xEC\x84\xB8\xEC\x9A\x94"},
        {"emoji_zwj_flags", false, "Rocket \xF0\x9F\x9A\x80 party \xF0\x9F\x8E\x89 flag \xF0\x9F\x87\xB9\xF0\x9F\x87\xB7 family \xF0\x9F\x91\xA8\xE2\x80\x8D\xF0\x9F\x91\xA9\xE2\x80\x8D\xF0\x9F\x91\xA7 red \xE2\x9D\xA4\xEF\xB8\x8F"},
        {"combining_marks", false, "e\xCC\x81 i\xCC\x87 a\xCC\x82\xCC\x81 cafe\xCC\x81 vs caf\xC3\xA9"},
        {"whitespace_newlines", false, "  leading\t\tmid   \n\n\r\n   indented\n    trailing   "},
        {"numbers_digits", false, "0 42 123 1234 9876543210 3.14159 -1e-5 0xDEAD_BEEF"},
        {"code_cpp_py", false, "for (int i = 0; i < n; ++i) { out[i] = a[i] * 2.5f; }\ndef fn(x: int) -> str:\n    return f\"{x:04d}\"\n"},
        {"punct_symbols", false, "!!! ??? ... --- === -> => :: // /* */ @#$%^&*()[]{}<>|~`\"'"},
        {"special_chatml_parse", true, "<|im_start|>user\nMerhaba<|im_end|>\n<|im_start|>assistant\n"},
        {"special_chatml_noparse", false, "<|im_start|>user\nMerhaba<|im_end|>"},
        {"think_tool_parse", true, "<think>\n2+2=4\n</think>\n<tool_call>\n{\"name\":\"f\"}\n</tool_call>\n<tool_response>ok</tool_response>"},
        {"think_tool_noparse", false, "<think>reasoning</think><tool_call>{}</tool_call><|tool_response>ok"},
        {"gemma_turns_parse", true, "<start_of_turn>user\nSelam<end_of_turn>\n<start_of_turn>model\n<|turn>user\nHi<turn|>\n"},
        {"gemma4_special_parse", true, "<|turn>user\n\xC4\xB0stanbul?<turn|>\n<|turn>model\n<|channel>thought\n<channel|><|tool_call>x<tool_call|><|tool_response>y<tool_response|><turn|>\n"},
        {"lead_trailing_spaces", false, "   "},
        {"single_space", false, " "},
        {"single_newline", false, "\n"},
        {"multi_newline", false, "\n\n\n"},
        {"double_space_words", false, "a  b   c    d\te\nf"},
        {"clean_spaces_cases", false, "Hello , world ! Yes ? Wait . It ' s ' m ' re ' ve ' t ' d ' !"},
        {"cyrillic_arabic_latin", false, "He's I'M 2026-12-26 caf\xC3\xA9 \xC3\xA9" "cole \xD0\xBF\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xD8\xA7\xD9\x84\xD8\xB3\xD9\x84\xD8\xA7\xD9\x85"},
    };
}

struct ModelParityStats {
    std::string label;
    std::string path;
    std::string tok_model;
    std::string pre_type;
    int32_t     vocab_size = 0;
    int32_t     bos = -1, eos = -1, eot = -1;
    double      load_ms = 0.0;
    int         cases_total = 0;
    int         cases_enc_exact = 0;
    int         cases_dec_exact = 0;
    int         cases_dec_rm_exact = 0;
    int         cases_stream_ok = 0;
    int         eog_mismatches = 0;
    int         ctrl_mismatches = 0;
    std::vector<std::string> mismatches;
};

#ifdef ZWAAN_HAS_LLAMA_ORACLE
ModelParityStats run_oracle_parity_model(
        const std::string &             label,
        const std::string &             path,
        const std::vector<CorpusItem> & corpus) {
    ModelParityStats st{};
    st.label = label;
    st.path  = path;

    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<ZwaanTokenizer> tok;
    auto res = load_from_path(path, tok);
    const auto t1 = std::chrono::steady_clock::now();
    st.load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (!res) {
        st.mismatches.push_back("NATIVE_LOAD_FAIL: " + res.error);
        CHECK(false, label + " native load failed: " + res.error);
        return st;
    }

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    mp.load_mode  = LLAMA_LOAD_MODE_NONE;
    llama_model * lmodel = llama_model_load_from_file(path.c_str(), mp);
    if (!lmodel) {
        st.mismatches.push_back("ORACLE_LOAD_FAIL");
        CHECK(false, label + " oracle vocab_only load failed");
        return st;
    }
    const llama_vocab * lvocab = llama_model_get_vocab(lmodel);

    st.tok_model  = tok->tokenizer_model();
    st.pre_type   = tok->pre_type();
    st.vocab_size = tok->vocab_size();
    st.bos = tok->bos_token();
    st.eos = tok->eos_token();
    st.eot = tok->eot_token();

    CHECK(tok->vocab_size() == llama_vocab_n_tokens(lvocab), label + " vocab_size");
    CHECK(tok->bos_token() == llama_vocab_bos(lvocab), label + " bos_token");
    CHECK(tok->eos_token() == llama_vocab_eos(lvocab), label + " eos_token");
    CHECK(tok->add_bos_default() == llama_vocab_get_add_bos(lvocab), label + " add_bos");
    CHECK(tok->add_eos_default() == llama_vocab_get_add_eos(lvocab), label + " add_eos");

    const int32_t n_voc = llama_vocab_n_tokens(lvocab);
    for (int32_t id = 0; id < n_voc; ++id) {
        if (tok->is_eog(id) != llama_vocab_is_eog(lvocab, id)) {
            if (st.eog_mismatches < 5) {
                std::ostringstream oss;
                oss << "EOG mismatch id=" << id << " '" << llama_vocab_get_text(lvocab, id)
                    << "' native=" << tok->is_eog(id) << " oracle=" << llama_vocab_is_eog(lvocab, id);
                st.mismatches.push_back(oss.str());
            }
            ++st.eog_mismatches;
        }
        if (tok->is_control(id) != llama_vocab_is_control(lvocab, id)) {
            if (st.ctrl_mismatches < 5) {
                std::ostringstream oss;
                oss << "CTRL mismatch id=" << id << " '" << llama_vocab_get_text(lvocab, id)
                    << "' native=" << tok->is_control(id) << " oracle=" << llama_vocab_is_control(lvocab, id);
                st.mismatches.push_back(oss.str());
            }
            ++st.ctrl_mismatches;
        }
    }
    CHECK(st.eog_mismatches == 0, label + " eog parity mismatches=" + std::to_string(st.eog_mismatches));
    CHECK(st.ctrl_mismatches == 0, label + " ctrl parity mismatches=" + std::to_string(st.ctrl_mismatches));

    // Check thinking & tool-call tokens explicitly if present in vocab.
    for (const char * sp : {"<think>", "</think>", "<tool_call>", "</tool_call>", "<|tool_response>", "<|turn>", "<turn|>", "<start_of_turn>", "<end_of_turn>"}) {
        const int32_t nid = tok->find_token(sp);
        if (nid >= 0) {
            const auto n_enc = tok->encode(sp, false, true);
            CHECK(n_enc.size() == 1 && n_enc[0] == nid, label + std::string(" atomic special ") + sp);
        }
    }

    for (const auto & item : corpus) {
        for (bool add_sp : {false, true}) {
            ++st.cases_total;
            const auto n_ids = tok->encode(item.text, add_sp, item.parse_special);

            std::vector<llama_token> o_ids(std::max<size_t>(item.text.size() + 32, 64));
            int32_t rc = llama_tokenize(lvocab, item.text.data(), static_cast<int32_t>(item.text.size()),
                                        o_ids.data(), static_cast<int32_t>(o_ids.size()),
                                        add_sp, item.parse_special);
            if (rc < 0) {
                o_ids.resize(static_cast<size_t>(-rc));
                rc = llama_tokenize(lvocab, item.text.data(), static_cast<int32_t>(item.text.size()),
                                    o_ids.data(), static_cast<int32_t>(o_ids.size()),
                                    add_sp, item.parse_special);
            }
            o_ids.resize(static_cast<size_t>(std::max<int32_t>(0, rc)));

            const bool enc_eq = (n_ids == o_ids);
            if (enc_eq) { ++st.cases_enc_exact; }
            else if (st.mismatches.size() < 20) {
                std::ostringstream oss;
                oss << "ENC " << item.name << " add_sp=" << add_sp << " ps=" << item.parse_special
                    << " n_len=" << n_ids.size() << " o_len=" << o_ids.size();
                size_t k = 0;
                while (k < n_ids.size() && k < o_ids.size() && n_ids[k] == o_ids[k]) { ++k; }
                oss << " first_diff@" << k;
                if (k < n_ids.size()) { oss << " n=" << n_ids[k]; }
                if (k < o_ids.size()) { oss << " o=" << o_ids[k]; }
                st.mismatches.push_back(oss.str());
            }
            CHECK(enc_eq, label + " enc " + item.name + (add_sp ? "/add_sp" : "/raw"));

            auto oracle_detok = [&](const std::vector<int32_t> & ids, bool rm_sp, bool unp_sp) {
                if (ids.empty()) { return std::string{}; }
                std::string buf(std::max<size_t>(ids.size() * 16 + 64, 128), '\0');
                int32_t dl = llama_detokenize(lvocab, ids.data(), static_cast<int32_t>(ids.size()),
                                              buf.data(), static_cast<int32_t>(buf.size()), rm_sp, unp_sp);
                if (dl < 0) {
                    buf.resize(static_cast<size_t>(-dl));
                    dl = llama_detokenize(lvocab, ids.data(), static_cast<int32_t>(ids.size()),
                                          buf.data(), static_cast<int32_t>(buf.size()), rm_sp, unp_sp);
                }
                buf.resize(static_cast<size_t>(std::max<int32_t>(0, dl)));
                return buf;
            };

            const std::string n_dec = tok->decode(o_ids.data(), o_ids.size(), false, item.parse_special);
            const std::string o_dec = oracle_detok(o_ids, false, item.parse_special);
            if (n_dec == o_dec) { ++st.cases_dec_exact; }
            else if (st.mismatches.size() < 20) {
                st.mismatches.push_back("DEC " + item.name + " add_sp=" + std::to_string(add_sp));
            }
            CHECK(n_dec == o_dec, label + " dec " + item.name + (add_sp ? "/add_sp" : "/raw"));

            const std::string n_dec_rm = tok->decode(o_ids.data(), o_ids.size(), true, item.parse_special);
            const std::string o_dec_rm = oracle_detok(o_ids, true, item.parse_special);
            if (n_dec_rm == o_dec_rm) { ++st.cases_dec_rm_exact; }
            CHECK(n_dec_rm == o_dec_rm, label + " dec_rm " + item.name + (add_sp ? "/add_sp" : "/raw"));

            StreamingUtf8Decoder sdec;
            std::string streamed;
            for (int32_t id : n_ids) {
                streamed += sdec.push(tok->token_to_piece(id, item.parse_special));
            }
            streamed += sdec.flush();
            // Compare raw piece concatenation byte-for-byte only when clean_spaces is off (no post-pass).
            std::string raw_concat;
            for (int32_t id : n_ids) { raw_concat += tok->token_to_piece(id, item.parse_special); }
            if (streamed == raw_concat) { ++st.cases_stream_ok; }
            CHECK(streamed == raw_concat, label + " stream " + item.name + (add_sp ? "/add_sp" : "/raw"));
        }
    }

    llama_model_free(lmodel);
    return st;
}
#endif

// Build synthetic GGUF metadata for unit tests (pre-tokenizers, UGM Viterbi, malformed metadata).
void test_synthetic_families_and_fail_closed() {
    // 1. Malformed: missing tokenizer.ggml.model
    {
        const std::string p = tmp_gguf_path("no_model");
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "general.architecture", "llama");
        CHECK(write_gguf_file(gc, p), "write no_model");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        auto r = load_from_path(p, tok);
        CHECK(!r.ok && !r.error.empty(), "reject missing tokenizer.ggml.model");
        std::filesystem::remove(p);
    }
    // 2. Malformed: unsupported model name
    {
        const std::string p = tmp_gguf_path("bad_model");
        gguf_context * gc = gguf_init_empty();
        gguf_set_val_str(gc, "tokenizer.ggml.model", "unsupported_xyz");
        CHECK(write_gguf_file(gc, p), "write bad_model");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject unsupported tokenizer.ggml.model");
        std::filesystem::remove(p);
    }
    // 3. Malformed: unsupported pre-tokenizer name
    {
        const std::string p = tmp_gguf_path("bad_pre");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"a", "b"};
        const char * merges[] = {"a b"};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "unknown_pre_999");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 2);
        gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
        CHECK(write_gguf_file(gc, p), "write bad_pre");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject unknown tokenizer.ggml.pre");
        std::filesystem::remove(p);
    }
    // 4. Malformed: missing merges for gpt2
    {
        const std::string p = tmp_gguf_path("no_merges");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"a", "b"};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "qwen2");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 2);
        CHECK(write_gguf_file(gc, p), "write no_merges");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject missing merges");
        std::filesystem::remove(p);
    }
    // 5. Malformed: missing scores for SPM (llama)
    {
        const std::string p = tmp_gguf_path("spm_no_scores");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"<unk>", "<s>", "</s>", "a"};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 4);
        CHECK(write_gguf_file(gc, p), "write spm_no_scores");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject SPM missing scores");
        std::filesystem::remove(p);
    }
    // 6. Malformed: short scores array & NaN score & duplicate token & OOB bos_token_id & bad token_type
    {
        const std::string p = tmp_gguf_path("spm_short_scores");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"<unk>", "<s>", "</s>", "a"};
        const float sc[] = {0.0f, 0.0f};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 4);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc, 2);
        CHECK(write_gguf_file(gc, p), "write spm_short_scores");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject scores length < n_vocab");
        std::filesystem::remove(p);
    }
    {
        const std::string p = tmp_gguf_path("spm_nan_score");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"<unk>", "<s>", "</s>", "a"};
        const float sc[] = {0.0f, 0.0f, 0.0f, std::numeric_limits<float>::quiet_NaN()};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "llama");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 4);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc, 4);
        CHECK(write_gguf_file(gc, p), "write spm_nan_score");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject NaN score");
        std::filesystem::remove(p);
    }
    {
        const std::string p = tmp_gguf_path("dup_tok");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"a", "a"};
        const char * merges[] = {"a a"};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "qwen2");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 2);
        gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
        CHECK(write_gguf_file(gc, p), "write dup_tok");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject duplicate tokens");
        std::filesystem::remove(p);
    }
    {
        const std::string p = tmp_gguf_path("oob_bos");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"a", "b"};
        const char * merges[] = {"a b"};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "qwen2");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 2);
        gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
        gguf_set_val_u32(gc, "tokenizer.ggml.bos_token_id", 99);
        CHECK(write_gguf_file(gc, p), "write oob_bos");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject out-of-bounds bos_token_id");
        std::filesystem::remove(p);
    }
    {
        const std::string p = tmp_gguf_path("bad_ttype");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"a", "b"};
        const char * merges[] = {"a b"};
        const int32_t tt[] = {1};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(gc, "tokenizer.ggml.pre", "qwen2");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 2);
        gguf_set_arr_str(gc, "tokenizer.ggml.merges", merges, 1);
        gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt, 1);
        CHECK(write_gguf_file(gc, p), "write bad_ttype");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject short token_type array");
        std::filesystem::remove(p);
    }
    {
        const std::string p = tmp_gguf_path("ugm_bad_xcda");
        gguf_context * gc = gguf_init_empty();
        const char * toks[] = {"<pad>", "</s>", "<unk>", "a"};
        const float sc[] = {0.0f, 0.0f, 0.0f, -1.0f};
        const int32_t tt[] = {3, 3, 2, 1};
        const uint8_t bad_map[] = {0xFF, 0x00, 0x00, 0x00, 0x00}; // claims 255 bytes XCDA
        gguf_set_val_str(gc, "tokenizer.ggml.model", "t5");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 4);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc, 4);
        gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt, 4);
        gguf_set_arr_data(gc, "tokenizer.ggml.precompiled_charsmap", GGUF_TYPE_UINT8, bad_map, 5);
        CHECK(write_gguf_file(gc, p), "write ugm_bad_xcda");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        CHECK(!load_from_path(p, tok).ok, "reject corrupt UGM precompiled_charsmap");
        std::filesystem::remove(p);
    }
    // 7. Valid synthetic UGM (t5) Viterbi DP check (picks higher-score segmentation!)
    {
        const std::string p = tmp_gguf_path("ugm_viterbi");
        gguf_context * gc = gguf_init_empty();
        // Tokens: 0:<pad>, 1:</s>, 2:<unk>, 3:▁, 4:a, 5:b, 6:c, 7:ab, 8:bc, 9:▁a
        const char * toks[] = {"<pad>", "</s>", "<unk>", "\xE2\x96\x81", "a", "b", "c", "ab", "bc", "\xE2\x96\x81""a"};
        // Scores: ▁a(-0.5)+bc(-0.5)=-1.0 beats ▁(-1)+ab(-2)+c(-1)=-4.0
        const float sc[] = {0.0f, 0.0f, 0.0f, -1.0f, -2.0f, -2.0f, -1.0f, -2.0f, -0.5f, -0.5f};
        const int32_t tt[] = {3, 3, 2, 1, 1, 1, 1, 1, 1, 1};
        gguf_set_val_str(gc, "tokenizer.ggml.model", "t5");
        gguf_set_arr_str(gc, "tokenizer.ggml.tokens", toks, 10);
        gguf_set_arr_data(gc, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, sc, 10);
        gguf_set_arr_data(gc, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, tt, 10);
        gguf_set_val_bool(gc, "tokenizer.ggml.add_space_prefix", true);
        CHECK(write_gguf_file(gc, p), "write ugm_viterbi");
        gguf_free(gc);
        std::unique_ptr<ZwaanTokenizer> tok;
        auto r = load_from_path(p, tok);
        CHECK(r.ok, "load valid synthetic UGM: " + r.error);
        if (r.ok) {
            const auto ids = tok->encode("abc", /*add_special=*/true, /*parse_special=*/false);
            CHECK(ids.size() == 3 && ids[0] == 9 && ids[1] == 8 && ids[2] == 1,
                  "UGM Viterbi chose [▁a, bc, </s>]");
            const std::string dec = tok->decode(ids.data(), ids.size(), true, false);
            CHECK(dec == "abc", "UGM decode stripped space prefix & EOS");
        }
        std::filesystem::remove(p);
    }
    // 8. Synthetic pre-tokenizer smoke check (llama-bpe, deepseek-llm, deepseek-v3, tekken, glm4, olmo)
    for (const char * pre : {"llama-bpe", "deepseek-llm", "deepseek-v3", "tekken", "tekken-num3", "glm4", "olmo", "smollm", "qwen35", "qwen4"}) {
        std::vector<std::string> words;
        detail::PreKind pk = detail::PreKind::Default;
        bool im = false, ab = false, cs = false, ew = false, ru = false, bn = false;
        detail::MetaspacePrepend mp = detail::MetaspacePrepend::Never;
        CHECK(detail::resolve_bpe_pre_kind(pre, pk, im, ab, cs, ew, ru, bn, mp), std::string("resolve pre ") + pre);
        detail::pretokenize_family(pk, "Hello, 123456! \xC4\xB0stanbul'da \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80\n", false, words);
        std::string rejoined;
        for (const auto & w : words) { rejoined += w; }
        CHECK(rejoined == "Hello, 123456! \xC4\xB0stanbul'da \xE4\xBD\xA0\xE5\xA5\xBD \xF0\x9F\x9A\x80\n",
              std::string("lossless pretok partition for ") + pre);
    }
}

void test_chat_templates() {
    std::string out;
    const std::vector<ChatMessage> msgs = {
        {"system", "Sen yard\xC4\xB1mc\xC4\xB1 bir asistans\xC4\xB1n."},
        {"user", "Merhaba"},
        {"assistant", "Selam!"},
        {"user", "2+2?"},
    };
    auto check_tmpl = [&](const std::string & ov, const std::string & expect_sub, const char * label) {
        out.clear();
        auto r = detail::render_chat_template("", ov, "<bos>", "<eos>", msgs, true, out);
        CHECK(r.ok && out.find(expect_sub) != std::string::npos, std::string("chat tmpl ") + label + " err=" + r.error);
    };
    check_tmpl("chatml", "<|im_start|>assistant\n", "chatml");
    check_tmpl("qwen3", "<|im_start|>user\n2+2?<|im_end|>\n<|im_start|>assistant\n", "qwen3");
    check_tmpl("qwen4", "<|im_start|>assistant\n", "qwen4");
    check_tmpl("gemma3", "<start_of_turn>model\nSelam!<end_of_turn>\n<start_of_turn>user\n2+2?<end_of_turn>\n<start_of_turn>model\n", "gemma3");
    check_tmpl("gemma4", "<|turn>system\nSen yard", "gemma4_sys");
    check_tmpl("gemma4", "<|turn>model\n", "gemma4_gen");
    check_tmpl("llama3", "<|start_header_id|>assistant<|end_header_id|>\n\n", "llama3");
    check_tmpl("mistral-v3", "[INST] ", "mistral-v3");
    check_tmpl("mistral-v7", "[SYSTEM_PROMPT] ", "mistral-v7");
    check_tmpl("olmo", "<|assistant|>\nSelam!<eos>\n", "olmo");
    {
        std::string olmo_out;
        auto ro = detail::render_chat_template("", "olmo", "<bos>", "<eos>", msgs, true, olmo_out);
        const std::string suffix = "<|assistant|>";
        CHECK(ro.ok && olmo_out.size() >= suffix.size() &&
              olmo_out.compare(olmo_out.size() - suffix.size(), suffix.size(), suffix) == 0,
              "Z10B-55 olmo add_assistant has no trailing newline");
    }
    check_tmpl("phi3", "<|user|>\nMerhaba<|end|>\n", "phi3");
    check_tmpl("phi4", "<|im_start|>assistant<|im_sep|>", "phi4");
    check_tmpl("deepseek3", "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>", "deepseek3");

    // Tool role formatting for Qwen3 vs Qwen4 vs Gemma4
    const std::vector<ChatMessage> tool_msgs = {{"user", "weather?"}, {"tool", "{\"t\":22}"}};
    CHECK(detail::render_chat_template("", "qwen3", "", "", tool_msgs, true, out).ok &&
          out.find("<tool_response>\n{\"t\":22}\n</tool_response>") != std::string::npos, "qwen3 tool tag");
    CHECK(detail::render_chat_template("", "qwen4", "", "", tool_msgs, true, out).ok &&
          out.find("<|im_start|>tool\n{\"t\":22}\n<|im_end|>\n") != std::string::npos, "qwen4 tool role");
    CHECK(detail::render_chat_template("", "gemma4", "", "", tool_msgs, true, out).ok &&
          out.find("<|tool_response>{\"t\":22}<tool_response|>") != std::string::npos, "gemma4 tool tag");

    // Fail-closed on unsupported arbitrary Jinja override or unknown model template
    CHECK(!detail::render_chat_template("", "{% for m in messages %}{{ m }}{% endfor %}", "", "", msgs, true, out).ok,
          "reject arbitrary Jinja override");
    CHECK(!detail::render_chat_template("", "my_custom_unknown_fmt", "", "", msgs, true, out).ok,
          "reject unknown override name");
    CHECK(!detail::render_chat_template("", "bogus<|im_start|>partial", "", "", msgs, true, out).ok,
          "Z10B-10 reject partial ChatML override missing <|im_end|>");
    CHECK(!detail::render_chat_template("{% if foo %}bar{% endif %}", "", "", "", msgs, true, out).ok,
          "reject unknown model Jinja template");
    CHECK(!detail::render_chat_template("", "", "", "", msgs, true, out).ok,
          "reject empty template and override");

    // Streaming UTF-8 decoder split across single bytes (Turkish ğ, CJK 你, emoji 🚀)
    const std::string ref_utf8 = "a\xC4\x9F\xE4\xBD\xA0\xF0\x9F\x9A\x80z";
    StreamingUtf8Decoder sdec;
    std::string rebuilt;
    for (size_t i = 0; i < ref_utf8.size(); ++i) {
        rebuilt += sdec.push(ref_utf8.substr(i, 1));
    }
    rebuilt += sdec.flush();
    CHECK(rebuilt == ref_utf8, "byte-by-byte streaming UTF-8 reassembly");
    CHECK(sdec.push("\xC4").empty() && sdec.has_pending(), "holds incomplete Turkish lead byte");
    CHECK(sdec.flush() == "\xEF\xBF\xBD", "flushes incomplete tail as U+FFFD");
}

} // namespace

int main(int argc, char ** argv) {
    const std::string models_root = (argc >= 2) ? argv[1]
        : "/home/zwannfrederick/Masa\xC3\xBCst\xC3\xBC/Sektor/Coding/mamba fix/scratch/models";
    const std::string out_json = (argc >= 3) ? argv[2] : "";

    test_synthetic_families_and_fail_closed();
    test_chat_templates();

    const std::vector<std::pair<std::string, std::string>> real_models = {
        {"qwen2.5-0.5b", models_root + "/qwen2.5-0.5b/qwen2.5-0.5b-instruct-q4_0.gguf"},
        {"SmolLM2-135M", models_root + "/z4-validation/SmolLM2-135M-Instruct-Q4_0.gguf"},
        {"Qwen3-0.6B",   models_root + "/z4-validation/Qwen3-0.6B-Q4_0.gguf"},
        {"Qwen3.5-0.8B", models_root + "/z4-validation/Qwen3.5-0.8B-Q4_0.gguf"},
        {"gemma-3-270m", models_root + "/z4-validation/gemma-3-270m-it-Q4_0.gguf"},
        {"olmoe-1b-7b",  models_root + "/z4-validation/olmoe-1b-7b-0924-instruct-q2_k.gguf"},
        {"gemma-4-E4B",  models_root + "/gemma-4-E4B-it-Q4_K_M.gguf"},
        {"gemma-4-26B",  models_root + "/gemma-4-26B_q4_0-it.gguf"},
        {"Qwen4-35B-s1", models_root + "/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"},
    };

    const auto corpus = build_corpus();
    std::vector<ModelParityStats> stats;

#ifdef ZWAAN_HAS_LLAMA_ORACLE
    llama_backend_init();
    for (const auto & [label, path] : real_models) {
        if (!std::filesystem::exists(path)) {
            std::cerr << "[SKIP] missing model: " << path << "\n";
            continue;
        }
        auto s = run_oracle_parity_model(label, path, corpus);
        std::cout << "[MODEL] " << label << " (" << s.tok_model << "/" << s.pre_type << ")"
                  << " vocab=" << s.vocab_size
                  << " enc=" << s.cases_enc_exact << "/" << s.cases_total
                  << " dec=" << s.cases_dec_exact << "/" << s.cases_total
                  << " dec_rm=" << s.cases_dec_rm_exact << "/" << s.cases_total
                  << " stream=" << s.cases_stream_ok << "/" << s.cases_total
                  << " eog_diff=" << s.eog_mismatches
                  << " ctrl_diff=" << s.ctrl_mismatches
                  << " load_ms=" << std::fixed << std::setprecision(1) << s.load_ms << "\n";
        for (const auto & m : s.mismatches) { std::cout << "   -> " << m << "\n"; }
        stats.push_back(std::move(s));
    }
    llama_backend_free();
#else
    for (const auto & [label, path] : real_models) {
        if (!std::filesystem::exists(path)) { continue; }
        std::unique_ptr<ZwaanTokenizer> tok;
        auto r = load_from_path(path, tok);
        CHECK(r.ok, label + " native load: " + r.error);
        if (r.ok) {
            std::string prompt;
            auto cr = tok->apply_chat_template({{"user", "\xC4\xB0stanbul'da hava nas\xC4\xB1l?"}}, true, "", prompt);
            CHECK(cr.ok && !prompt.empty(), label + " model chat_template: " + cr.error);
            ModelParityStats s{};
            s.label = label; s.path = path; s.tok_model = tok->tokenizer_model(); s.pre_type = tok->pre_type();
            s.vocab_size = tok->vocab_size(); s.bos = tok->bos_token(); s.eos = tok->eos_token(); s.eot = tok->eot_token();
            for (const auto & item : corpus) {
                ++s.cases_total;
                const auto ids = tok->encode(item.text, false, item.parse_special);
                StreamingUtf8Decoder sdec;
                std::string streamed, raw;
                for (int32_t id : ids) {
                    const std::string p = tok->token_to_piece(id, item.parse_special);
                    raw += p;
                    streamed += sdec.push(p);
                }
                streamed += sdec.flush();
                if (streamed == raw) { ++s.cases_stream_ok; }
                CHECK(streamed == raw, label + " native stream " + item.name);
            }
            stats.push_back(std::move(s));
        }
    }
#endif

    if (!out_json.empty()) {
        std::ofstream jf(out_json);
        jf << std::fixed << std::setprecision(2);
        jf << "{\n  \"oracle_enabled\": "
#ifdef ZWAAN_HAS_LLAMA_ORACLE
           << "true"
#else
           << "false"
#endif
           << ",\n  \"checks_passed\": " << g_pass
           << ",\n  \"checks_failed\": " << g_fail
           << ",\n  \"models\": [\n";
        for (size_t i = 0; i < stats.size(); ++i) {
            const auto & s = stats[i];
            jf << "    {\"label\": \"" << json_escape(s.label)
               << "\", \"tokenizer_model\": \"" << json_escape(s.tok_model)
               << "\", \"pre_type\": \"" << json_escape(s.pre_type)
               << "\", \"vocab_size\": " << s.vocab_size
               << ", \"bos\": " << s.bos << ", \"eos\": " << s.eos << ", \"eot\": " << s.eot
               << ", \"load_ms\": " << s.load_ms
               << ", \"cases_total\": " << s.cases_total
               << ", \"enc_exact\": " << s.cases_enc_exact
               << ", \"dec_exact\": " << s.cases_dec_exact
               << ", \"dec_rm_exact\": " << s.cases_dec_rm_exact
               << ", \"stream_ok\": " << s.cases_stream_ok
               << ", \"eog_mismatches\": " << s.eog_mismatches
               << ", \"ctrl_mismatches\": " << s.ctrl_mismatches
               << ", \"mismatches\": [";
            for (size_t k = 0; k < s.mismatches.size(); ++k) {
                jf << (k ? ", " : "") << "\"" << json_escape(s.mismatches[k]) << "\"";
            }
            jf << "]}" << (i + 1 < stats.size() ? "," : "") << "\n";
        }
        jf << "  ]\n}\n";
    }

    std::cout << "test_zwaan_z8_tokenizer: " << g_pass << " passed, " << g_fail << " failed\n";
    return (g_fail == 0) ? 0 : 1;
}
