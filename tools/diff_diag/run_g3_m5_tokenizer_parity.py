#!/usr/bin/env python3
"""Zwaan G3 M5 Tokenizer 100% Parity Verification Suite.

Compares standalone zero-libllama `test_zwaan_g3_m5_tokenizer` against reference
`llama_oracle_tokenize` across Turkish, English, Chinese, Unicode, Emoji, source code,
math, whitespace/newlines, special/added tokens, chat template boundaries, and streaming UTF-8.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ZWAAN_REF_BIN", str(ROOT / "scratch" / "llama.cpp-v240" / "build-cuda" / "bin")))
NATIVE_BIN = Path(os.environ.get("ZWAAN_NATIVE_BIN", str(BIN)))
MODELS = Path(os.environ.get("ZWAAN_MODELS_DIR", str(ROOT / "scratch" / "models" / "qwen2.5-0.5b")))
MODEL = MODELS / "qwen2.5-0.5b-instruct-q4_k_m.gguf"
WORK = Path(os.environ.get("ZWAAN_WORK_DIR", str(ROOT / "scratch" / "g3-m5-tok")))
OUT_JSON = Path(os.environ.get("ZWAAN_OUT_JSON", os.environ.get("ZWAAN_OUT_JSON", str(ROOT / "docs" / "measurements" / "g3-native-inference" / "m5_tokenizer_parity.json"))))

CORPUS = [
    ("golden_en_prompt", 0, "Explain in one clear sentence why memory bandwidth limits LLM token generation:"),
    ("en_contractions", 0, "I'm sure he's right; they've said it'll work, we're ready, you'd agree, isn't IT'S WE'RE!"),
    ("turkish_full", 0, "İstanbul'da yağmur yağıyor; güneşli öğleden sonra çiçekçi çocuk çağrıya koştu! ĞÜŞİÖÇ ğüşiöç"),
    ("turkish_tech", 0, "Bellek bant genişliği, düşük VRAM'li ekran kartlarında token üretim hızını doğrudan sınırlar."),
    ("chinese_zh", 0, "大语言模型在低显存消费级显卡上的推理速度受限于内存带宽。测试数字2026与混合English文本！"),
    ("unicode_multilingual", 0, "Ελληνικά, Кириллица, العربية, 日本語ひらがなカタカナ, café naïve résumé — \u00A0NBSP"),
    ("emoji_zwj_flags", 0, "Hello 🚀🔥🧠 ARGUS! Family: 👨‍👩‍👧‍👦 Flag: 🇹🇷 Check: ✅ 100%"),
    ("source_code_cpp_rs_py", 0, "fn main() -> Result<(), Box<dyn Error>> {\n    let x = vec![1, 2, 3];\n    println!(\"{:?}\", x);\n}\nint* p = nullptr; // C++17\n"),
    ("math_expressions", 0, "∫_0^∞ e^{-x^2} dx = √π / 2; ∑_{i=1}^{n} 1/i² = π²/6; 3.141592653589793 + 1234567890 = ?"),
    ("whitespace_newlines", 0, "   leading   and\t\ttabs\n\n\r\n   multiple   spaces  \n  trailing   "),
    ("whitespace_edge", 0, "a  b   c    \n\n\n\r\nd\t e\n"),
    ("digits_and_punct", 0, "0 12 345 6789 1234567890 ... --- === != <= >= -> => :: && || ??"),
    ("special_literal_false", 0, "Hello <|im_start|>user\nTest<|im_end|>\n<|endoftext|> <tool_call>{\"a\":1}</tool_call>"),
    ("special_parsed_true", 1, "<|im_start|>system\nYou are Qwen.<|im_end|>\n<|im_start|>user\nMerhaba!<|im_end|>\n<|im_start|>assistant\n"),
    ("special_tool_and_fim", 1, "<|fim_prefix|>def add(a, b):<|fim_suffix|>return c<|fim_middle|>\n    c = a + b\n<tool_call>x</tool_call><|endoftext|>"),
    ("chat_boundary_full", 1, "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain in one clear sentence why memory bandwidth limits LLM token generation:<|im_end|>\n<|im_start|>assistant\n"),
    ("empty_string", 0, ""),
    ("single_space", 0, " "),
    ("only_newlines", 0, "\n\r\n\n"),
    ("turkish_dotted_i_edge", 0, "İSTANBUL istanbul IĞDIR ığdır Şanlıurfa Çanakkale ÖĞRENCİ üzgün"),
    ("json_nested_payload", 0, "{\"model\": \"Qwen2.5-0.5B\", \"temp\": 0.0, \"stop\": [\"<|im_end|>\", \"\\n\\n\"], \"ok\": true}"),
    ("markdown_table", 0, "| Metric | Native | Ref |\n|---|---:|---:|\n| Logit Diff | `0.000` | `0.000` |\n"),
]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    corpus_file = WORK / "corpus.tsv"
    with corpus_file.open("w") as f:
        for name, ps, text in CORPUS:
            f.write(f"{name}\t{ps}\t{text.encode('utf-8').hex()}\n")

    nat_json = WORK / "native.json"
    ref_json = WORK / "ref.json"
    subprocess.run([str(NATIVE_BIN / "test_zwaan_g3_m5_tokenizer"), str(MODEL), str(corpus_file), str(nat_json)], check=True)
    subprocess.run([str(BIN / "llama_oracle_tokenize"), str(MODEL), str(corpus_file), str(ref_json)], check=True)

    nat = json.loads(nat_json.read_text())
    ref = json.loads(ref_json.read_text())

    mismatches = []
    case_summaries = []
    for nc, rc in zip(nat["cases"], ref["cases"]):
        assert nc["name"] == rc["name"]
        exact = (nc["ids"] == rc["ids"])
        if not exact:
            mismatches.append({
                "name": nc["name"],
                "native_ids": nc["ids"],
                "ref_ids": rc["ids"],
            })
            print(f"  [MISMATCH] {nc['name']}:")
            print(f"    native ({len(nc['ids'])}): {nc['ids']}")
            print(f"    ref    ({len(rc['ids'])}): {rc['ids']}")
        case_summaries.append({
            "name": nc["name"],
            "parse_special": nc["parse_special"],
            "n_tokens": len(nc["ids"]),
            "exact_id_parity": exact,
            "roundtrip_exact": nc["roundtrip_exact"],
            "streaming_utf8_exact": nc["streaming_exact"],
            "native_enc_us": nc["enc_us"],
            "ref_enc_us": rc["enc_us"],
        })

    eog_match = (nat["eog_151643_to_151665"] == ref["eog_151643_to_151665"])
    if not eog_match:
        print("  [MISMATCH] EOG flags 151643..151665:")
        print("    native:", nat["eog_151643_to_151665"])
        print("    ref:   ", ref["eog_151643_to_151665"])

    chat_diff = {}
    for k in ("user_only", "sys_user", "multi_turn"):
        same = (nat["chat_templates"][k] == ref["chat_templates"][k])
        chat_diff[k] = same
        if not same:
            print(f"  [INFO] chat_template '{k}' differs vs llama_chat_apply_template:")
            print(f"    native: {nat['chat_templates'][k]!r}")
            print(f"    ref:    {ref['chat_templates'][k]!r}")

    report = {
        "schema": "argus_g3_m5_tokenizer_parity_v1",
        "model_filename": MODEL.name,
        "vocab_size": nat["vocab_size"],
        "vocab_size_match": nat["vocab_size"] == ref["vocab_size"],
        "bos_match": nat["bos_token"] == ref["bos_token"],
        "eos_match": nat["eos_token"] == ref["eos_token"],
        "eog_parity_151643_to_151665": eog_match,
        "cases_total": len(CORPUS),
        "cases_exact_match": len(CORPUS) - len(mismatches),
        "parity_percent": 100.0 * (len(CORPUS) - len(mismatches)) / len(CORPUS),
        "streaming_utf8_all_ok": nat["streaming_utf8_all_ok"],
        "rejected_unsupported_chat_override": nat["chat_templates"]["rejected_unsupported_override"],
        "chat_template_vs_llama_builtin": chat_diff,
        "native_load_ms": nat["load_ms"],
        "native_total_encode_us": nat["total_encode_us"],
        "ref_total_encode_us": ref["total_encode_us"],
        "mismatches": mismatches,
        "cases": case_summaries,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nM5 TOKENIZER PARITY: {report['cases_exact_match']}/{report['cases_total']} "
          f"({report['parity_percent']:.1f}%), eog_match={eog_match}, "
          f"streaming_utf8={nat['streaming_utf8_all_ok']}, "
          f"native_enc={nat['total_encode_us']:.1f} us vs ref={ref['total_encode_us']:.1f} us")
    return 0 if (not mismatches and eog_match and nat["streaming_utf8_all_ok"]) else 1


if __name__ == "__main__":
    sys.exit(main())
