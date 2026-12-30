// Separate libllama reference tokenizer oracle for G3 M5 100% parity verification.
// NEVER linked into ARGUS native libraries or native executables.

#include "llama.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

static std::string json_escape(const std::string & s) {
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

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::cerr << "Usage: llama_oracle_tokenize <model.gguf> <corpus_file> <out_json>\n";
        return 2;
    }
    const std::string model_path  = argv[1];
    const std::string corpus_path = argv[2];
    const std::string out_json    = argv[3];

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::cerr << "FAIL ref vocab load\n"; return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    struct Case { std::string name; bool parse_special; std::string text; };
    std::vector<Case> cases;
    {
        std::ifstream cf(corpus_path);
        std::string line;
        while (std::getline(cf, line)) {
            if (line.empty()) { continue; }
            const auto t1p = line.find('\t');
            const auto t2p = line.find('\t', t1p + 1);
            if (t1p == std::string::npos || t2p == std::string::npos) { continue; }
            Case c{};
            c.name = line.substr(0, t1p);
            c.parse_special = (line.substr(t1p + 1, t2p - t1p - 1) == "1");
            const std::string hex = line.substr(t2p + 1);
            c.text.reserve(hex.size() / 2);
            for (size_t i = 0; i + 1 < hex.size(); i += 2) {
                const uint8_t b = static_cast<uint8_t>(std::stoi(hex.substr(i, 2), nullptr, 16));
                c.text.push_back(static_cast<char>(b));
            }
            cases.push_back(std::move(c));
        }
    }

    std::ofstream jf(out_json);
    jf << std::fixed << std::setprecision(4);
    jf << "{\n"
       << "  \"engine\": \"llama_reference\",\n"
       << "  \"vocab_size\": " << llama_vocab_n_tokens(vocab) << ",\n"
       << "  \"bos_token\": " << llama_vocab_bos(vocab) << ",\n"
       << "  \"eos_token\": " << llama_vocab_eos(vocab) << ",\n"
       << "  \"eog_151643_to_151665\": [";
    for (int32_t id = 151643; id <= 151665; ++id) {
        jf << (id > 151643 ? "," : "") << (llama_vocab_is_eog(vocab, id) ? "true" : "false");
    }
    jf << "],\n  \"cases\": [\n";

    double total_enc_us = 0.0;
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto & c = cases[i];
        std::vector<llama_token> buf(c.text.size() + 64);
        const auto te0 = std::chrono::steady_clock::now();
        int32_t n = llama_tokenize(vocab, c.text.data(), static_cast<int32_t>(c.text.size()),
                                   buf.data(), static_cast<int32_t>(buf.size()), true, c.parse_special);
        if (n < 0) {
            buf.resize(static_cast<size_t>(-n));
            n = llama_tokenize(vocab, c.text.data(), static_cast<int32_t>(c.text.size()),
                               buf.data(), static_cast<int32_t>(buf.size()), true, c.parse_special);
        }
        const auto te1 = std::chrono::steady_clock::now();
        const double enc_us = std::chrono::duration<double, std::micro>(te1 - te0).count();
        total_enc_us += enc_us;

        jf << "    {\"name\": \"" << json_escape(c.name) << "\", \"enc_us\": " << enc_us << ", \"ids\": [";
        for (int32_t k = 0; k < n; ++k) { jf << (k ? "," : "") << buf[static_cast<size_t>(k)]; }
        jf << "]}" << (i + 1 < cases.size() ? "," : "") << "\n";
    }
    jf << "  ],\n";

    // Also render reference chat template via llama_chat_apply_template for comparison
    const char * tmpl = llama_model_chat_template(model, nullptr);
    auto render_ref = [&](const std::vector<llama_chat_message> & msgs) -> std::string {
        std::vector<char> obuf(4096);
        int32_t len = llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, obuf.data(), static_cast<int32_t>(obuf.size()));
        if (len < 0) { return ""; }
        return std::string(obuf.data(), static_cast<size_t>(len));
    };
    const std::string cu  = render_ref({{"user", "Merhaba dünya!"}});
    const std::string csu = render_ref({{"system", "Be concise."}, {"user", "2+2?"}});
    const std::string cmt = render_ref({{"user", "Hi"}, {"assistant", "Hello!"}, {"user", "Summarize."}});
    jf << "  \"chat_templates\": {\n"
       << "    \"user_only\": \"" << json_escape(cu) << "\",\n"
       << "    \"sys_user\": \"" << json_escape(csu) << "\",\n"
       << "    \"multi_turn\": \"" << json_escape(cmt) << "\"\n"
       << "  },\n"
       << "  \"total_encode_us\": " << total_enc_us << "\n}\n";

    llama_model_free(model);
    llama_backend_free();
    std::cout << "REF_TOK ok: " << cases.size() << " cases in " << total_enc_us << " us\n";
    return 0;
}
