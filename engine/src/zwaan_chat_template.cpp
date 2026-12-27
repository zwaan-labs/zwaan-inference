// Zwaan Native Family Chat Templates (Z8.3).
// Supports ChatML/Qwen2/3/3.5/4 (with thinking/tool tags), SmolLM2, Phi-3/4,
// Gemma 3/4, Llama 3, Mistral v1/v3/v3-tekken/v7/v7-tekken, OLMo/Zephyr, DeepSeek V2/V3.
// Strictly fails closed on unsupported arbitrary Jinja overrides or unknown model templates.

#include "zwaan_tokenizer.h"

namespace zwaan::native::detail {

namespace {

enum class ChatFamily {
    Unknown,
    ChatMl,
    ChatMlQwen4,
    Phi4,
    Gemma3,
    Gemma4,
    Llama3,
    MistralV1,
    MistralV3,
    MistralV3Tekken,
    MistralV7,
    MistralV7Tekken,
    Phi3,
    Olmo,
    Zephyr,
    DeepSeek2,
    DeepSeek3,
    Llama4,
    CommandR,
    ChatGlm4,
    Granite,
    Exaone3,
    Exaone4,
};

inline bool contains(const std::string & hay, const char * needle) {
    return hay.find(needle) != std::string::npos;
}

ChatFamily detect_family_override(const std::string & ov) {
    if (ov == "chatml" || ov == "qwen2" || ov == "qwen3" || ov == "qwen35" || ov == "smollm") {
        return ChatFamily::ChatMl;
    }
    if (ov == "qwen4")             { return ChatFamily::ChatMlQwen4; }
    if (ov == "phi4")              { return ChatFamily::Phi4; }
    if (ov == "gemma" || ov == "gemma3") { return ChatFamily::Gemma3; }
    if (ov == "gemma4")            { return ChatFamily::Gemma4; }
    if (ov == "llama3")            { return ChatFamily::Llama3; }
    if (ov == "mistral-v1")        { return ChatFamily::MistralV1; }
    if (ov == "mistral-v3")        { return ChatFamily::MistralV3; }
    if (ov == "mistral-v3-tekken") { return ChatFamily::MistralV3Tekken; }
    if (ov == "mistral-v7" || ov == "mistral") { return ChatFamily::MistralV7; }
    if (ov == "mistral-v7-tekken") { return ChatFamily::MistralV7Tekken; }
    if (ov == "phi3")              { return ChatFamily::Phi3; }
    if (ov == "olmo")              { return ChatFamily::Olmo; }
    if (ov == "zephyr")            { return ChatFamily::Zephyr; }
    if (ov == "deepseek2")         { return ChatFamily::DeepSeek2; }
    if (ov == "deepseek3")         { return ChatFamily::DeepSeek3; }
    if (ov == "llama4")            { return ChatFamily::Llama4; }
    if (ov == "command-r" || ov == "cohere2") { return ChatFamily::CommandR; }
    if (ov == "glm4" || ov == "chatglm4") { return ChatFamily::ChatGlm4; }
    if (ov == "granite")           { return ChatFamily::Granite; }
    if (ov == "exaone" || ov == "exaone3") { return ChatFamily::Exaone3; }
    if (ov == "exaone4")           { return ChatFamily::Exaone4; }
    return ChatFamily::Unknown;
}

ChatFamily detect_family_from_jinja(const std::string & tmpl) {
    const ChatFamily exact = detect_family_override(tmpl);
    if (exact != ChatFamily::Unknown) { return exact; }

    if (contains(tmpl, "<|im_start|>")) {
        if (contains(tmpl, "<|im_sep|>"))          { return ChatFamily::Phi4; }
        if (contains(tmpl, "<end_of_utterance>"))  { return ChatFamily::Unknown; } // SmolVLM != ChatML
        if (contains(tmpl, "<|im_start|>tool\\n") || contains(tmpl, "<|im_start|>tool\n")) {
            return ChatFamily::ChatMlQwen4;
        }
        return ChatFamily::ChatMl;
    }
    if (contains(tmpl, "<|turn>"))       { return ChatFamily::Gemma4; }
    if (contains(tmpl, "<start_of_turn>")) { return ChatFamily::Gemma3; }
    if (contains(tmpl, "<|start_header_id|>") && contains(tmpl, "<|end_header_id|>")) {
        return ChatFamily::Llama3;
    }
    if (contains(tmpl, "<|header_start|>") && contains(tmpl, "<|header_end|>")) {
        return ChatFamily::Llama4;
    }
    if (contains(tmpl, "<|START_OF_TURN_TOKEN|>") && contains(tmpl, "<|USER_TOKEN|>")) {
        return ChatFamily::CommandR;
    }
    if (contains(tmpl, "[gMASK]<sop>")) {
        return ChatFamily::ChatGlm4;
    }
    if (contains(tmpl, "<|start_of_role|>")) {
        return ChatFamily::Granite;
    }
    if (contains(tmpl, "[|system|]") && contains(tmpl, "[|assistant|]") && contains(tmpl, "[|endofturn|]")) {
        return contains(tmpl, "[|tool|]") ? ChatFamily::Exaone4 : ChatFamily::Exaone3;
    }
    if (tmpl.rfind("mistral", 0) == 0 || contains(tmpl, "[INST]")) {
        if (contains(tmpl, "[SYSTEM_PROMPT]")) {
            return contains(tmpl, "\"[INST]\"") ? ChatFamily::MistralV7Tekken : ChatFamily::MistralV7;
        }
        if (contains(tmpl, "' [INST] ' + system_message") || contains(tmpl, "[AVAILABLE_TOOLS]")) {
            if (contains(tmpl, " [INST]"))   { return ChatFamily::MistralV1; }
            if (contains(tmpl, "\"[INST]\"")) { return ChatFamily::MistralV3Tekken; }
            return ChatFamily::MistralV3;
        }
        return ChatFamily::Unknown;
    }
    if (contains(tmpl, "<|assistant|>") && contains(tmpl, "<|end|>")) {
        return ChatFamily::Phi3;
    }
    if (contains(tmpl, "<|user|>") && contains(tmpl, "<|endoftext|>")) {
        return ChatFamily::Zephyr;
    }
    if (contains(tmpl, "<|system|>") && contains(tmpl, "<|user|>") &&
        contains(tmpl, "<|assistant|>") && contains(tmpl, "eos_token")) {
        return ChatFamily::Olmo;
    }
    if (contains(tmpl, "\xEF\xBD\x9C" "Assistant" "\xEF\xBD\x9C") ||
        contains(tmpl, "<｜Assistant｜>")) {
        return ChatFamily::DeepSeek3;
    }
    if (contains(tmpl, "'Assistant: ' + message['content'] + eos_token")) {
        return ChatFamily::DeepSeek2;
    }
    return ChatFamily::Unknown;
}

void render_chatml(
        const std::string &              active_tmpl,
        bool                             qwen4_tool_role,
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        std::string &                    out) {
    const bool has_qwen_sys = contains(active_tmpl, "You are Qwen, created by Alibaba Cloud.");
    const bool has_smollm_sys = contains(active_tmpl, "You are a helpful AI assistant named SmolLM, trained by Hugging Face");

    size_t start_idx = 0;
    if (!messages.empty() && messages[0].role == "system") {
        out += "<|im_start|>system\n";
        out += messages[0].content;
        out += "<|im_end|>\n";
        start_idx = 1;
    } else if (has_qwen_sys) {
        out += "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n";
    } else if (has_smollm_sys) {
        out += "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n";
    }

    for (size_t i = start_idx; i < messages.size(); ++i) {
        const auto & m = messages[i];
        if (m.role == "tool") {
            if (qwen4_tool_role) {
                out += "<|im_start|>tool\n";
                out += m.content;
                out += "\n<|im_end|>\n";
            } else {
                if (i == 0 || messages[i - 1].role != "tool") {
                    out += "<|im_start|>user";
                }
                out += "\n<tool_response>\n";
                out += m.content;
                out += "\n</tool_response>";
                if (i + 1 == messages.size() || messages[i + 1].role != "tool") {
                    out += "<|im_end|>\n";
                }
            }
        } else {
            out += "<|im_start|>";
            out += m.role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
    }
    if (add_assistant) {
        out += "<|im_start|>assistant\n";
    }
}

void render_gemma3(const std::vector<ChatMessage> & messages, bool add_assistant, std::string & out) {
    std::string sys_prefix;
    for (const auto & m : messages) {
        if (m.role == "system") {
            sys_prefix += trim_ascii_ws(m.content);
            continue;
        }
        const std::string role = (m.role == "assistant") ? "model" : m.role;
        out += "<start_of_turn>" + role + "\n";
        if (!sys_prefix.empty() && role != "model") {
            out += sys_prefix + "\n\n";
            sys_prefix.clear();
        }
        out += trim_ascii_ws(m.content) + "<end_of_turn>\n";
    }
    if (add_assistant) {
        out += "<start_of_turn>model\n";
    }
}

void render_gemma4(const std::vector<ChatMessage> & messages, bool add_assistant, std::string & out) {
    for (const auto & m : messages) {
        if (m.role == "tool") {
            out += "<|turn>tool\n";
            if (!contains(m.content, "<|tool_response>")) {
                out += "<|tool_response>" + m.content + "<tool_response|>";
            } else {
                out += m.content;
            }
            out += "<turn|>\n";
        } else {
            const std::string role = (m.role == "assistant") ? "model" : m.role;
            out += "<|turn>" + role + "\n" + m.content + "<turn|>\n";
        }
    }
    if (add_assistant) {
        out += "<|turn>model\n";
    }
}

void render_mistral(ChatFamily fam, const std::vector<ChatMessage> & messages, std::string & out) {
    if (fam == ChatFamily::MistralV7 || fam == ChatFamily::MistralV7Tekken) {
        const char * sp = (fam == ChatFamily::MistralV7) ? " " : "";
        for (const auto & m : messages) {
            if (m.role == "system")    { out += std::string("[SYSTEM_PROMPT]") + sp + m.content + "[/SYSTEM_PROMPT]"; }
            else if (m.role == "user") { out += std::string("[INST]") + sp + m.content + "[/INST]"; }
            else                       { out += std::string(sp) + m.content + "</s>"; }
        }
        return;
    }
    const std::string lead_sp  = (fam == ChatFamily::MistralV1) ? " " : "";
    const std::string trail_sp = (fam == ChatFamily::MistralV3Tekken) ? "" : " ";
    const bool trim_asst = (fam == ChatFamily::MistralV3);
    bool in_turn = false;
    for (const auto & m : messages) {
        if (!in_turn) {
            out += lead_sp + "[INST]" + trail_sp;
            in_turn = true;
        }
        if (m.role == "system")    { out += m.content + "\n\n"; }
        else if (m.role == "user") { out += m.content + lead_sp + "[/INST]"; }
        else {
            out += trail_sp + (trim_asst ? trim_ascii_ws(m.content) : m.content) + "</s>";
            in_turn = false;
        }
    }
}

} // namespace

void apply_clean_spaces_inplace(std::string & out) {
    if (out.size() <= 1) { return; }
    // Exact llama-vocab.cpp:4275-4331 3-pass cleanup.
    size_t total = 1;
    for (size_t i = 1; i < out.size(); ++i) {
        const char x = out[i];
        if (out[i - 1] == ' ' && (x == '?' || x == '!' || x == '.' || x == ',')) { --total; }
        out[total++] = x;
    }
    out.resize(total);
    total = out.empty() ? 0 : 1;
    for (size_t i = 1; i < out.size(); ++i) {
        const char x = out[i];
        if (x == '\'' && i + 1 < out.size() && out[i - 1] == ' ' && out[i + 1] == ' ') {
            --total;
            out[++i] = '\0';
        }
        out[total++] = x;
    }
    out.resize(total);
    total = out.empty() ? 0 : 1;
    for (size_t i = 1; i < out.size(); ++i) {
        const char x = out[i];
        if (out[i - 1] == ' ' && x == '\'' && i + 1 < out.size()) {
            const char x1 = out[i + 1];
            if (x1 == 's' || x1 == 'm') {
                --total;
            } else if (i + 2 < out.size()) {
                const char x2 = out[i + 2];
                if ((x1 == 'r' && x2 == 'e') || (x1 == 'v' && x2 == 'e')) { --total; }
            }
        }
        out[total++] = x;
    }
    out.resize(total);
}

TokenizerResult render_chat_template(
        const std::string &              model_tmpl,
        const std::string &              tmpl_override,
        const std::string &              /*bos_str*/,
        const std::string &              eos_str,
        const std::vector<ChatMessage> & messages,
        bool                             add_assistant,
        std::string &                    out_prompt) {
    out_prompt.clear();
    if (!tmpl_override.empty()) {
        const ChatFamily fam = detect_family_override(tmpl_override);
        if (fam == ChatFamily::Unknown) {
            // Fail closed unless override is an explicit literal ChatML template with both markers and no Jinja.
            if (contains(tmpl_override, "{{") || contains(tmpl_override, "{%") ||
                !contains(tmpl_override, "<|im_start|>") || !contains(tmpl_override, "<|im_end|>")) {
                return {false, "unsupported custom chat template override '" + tmpl_override + "'"};
            }
        }
    }
    const std::string & active = tmpl_override.empty() ? model_tmpl : tmpl_override;
    if (active.empty()) {
        return {false, "model GGUF has no tokenizer.chat_template"};
    }
    const ChatFamily fam = detect_family_from_jinja(active);
    if (fam == ChatFamily::Unknown) {
        return {false, "unsupported chat template format in native runtime (no generic Jinja evaluator)"};
    }

    switch (fam) {
        case ChatFamily::ChatMl:
            render_chatml(active, false, messages, add_assistant, out_prompt);
            break;
        case ChatFamily::ChatMlQwen4:
            render_chatml(active, true, messages, add_assistant, out_prompt);
            break;
        case ChatFamily::Phi4:
            for (const auto & m : messages) {
                out_prompt += "<|im_start|>" + m.role + "<|im_sep|>" + m.content + "<|im_end|>";
            }
            if (add_assistant) { out_prompt += "<|im_start|>assistant<|im_sep|>"; }
            break;
        case ChatFamily::Gemma3:
            render_gemma3(messages, add_assistant, out_prompt);
            break;
        case ChatFamily::Gemma4:
            render_gemma4(messages, add_assistant, out_prompt);
            break;
        case ChatFamily::Llama3:
            for (const auto & m : messages) {
                out_prompt += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" +
                              trim_ascii_ws(m.content) + "<|eot_id|>";
            }
            if (add_assistant) { out_prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"; }
            break;
        case ChatFamily::MistralV1:
        case ChatFamily::MistralV3:
        case ChatFamily::MistralV3Tekken:
        case ChatFamily::MistralV7:
        case ChatFamily::MistralV7Tekken:
            render_mistral(fam, messages, out_prompt);
            break;
        case ChatFamily::Phi3:
            for (const auto & m : messages) {
                out_prompt += "<|" + m.role + "|>\n" + m.content + "<|end|>\n";
            }
            if (add_assistant) { out_prompt += "<|assistant|>\n"; }
            break;
        case ChatFamily::Olmo: {
            const std::string & e = eos_str.empty() ? std::string("<|endoftext|>") : eos_str;
            for (const auto & m : messages) {
                out_prompt += "<|" + m.role + "|>\n" + m.content;
                if (m.role == "assistant") { out_prompt += e; }
                out_prompt += "\n";
            }
            if (add_assistant) { out_prompt += "<|assistant|>"; }
            break;
        }
        case ChatFamily::Zephyr:
            for (const auto & m : messages) {
                out_prompt += "<|" + m.role + "|>\n" + m.content + "<|endoftext|>\n";
            }
            if (add_assistant) { out_prompt += "<|assistant|>\n"; }
            break;
        case ChatFamily::DeepSeek2:
            for (const auto & m : messages) {
                if (m.role == "system")    { out_prompt += m.content + "\n\n"; }
                else if (m.role == "user") { out_prompt += "User: " + m.content + "\n\n"; }
                else if (m.role == "assistant") {
                    out_prompt += "Assistant: " + m.content + "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
                }
            }
            if (add_assistant) { out_prompt += "Assistant:"; }
            break;
        case ChatFamily::DeepSeek3:
            for (const auto & m : messages) {
                if (m.role == "system")    { out_prompt += m.content + "\n\n"; }
                else if (m.role == "user") { out_prompt += "<\xEF\xBD\x9CUser\xEF\xBD\x9C>" + m.content; }
                else if (m.role == "assistant") {
                    out_prompt += "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>" + m.content +
                                  "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>";
                }
            }
            if (add_assistant) { out_prompt += "<\xEF\xBD\x9C" "Assistant\xEF\xBD\x9C>"; }
            break;
        case ChatFamily::Llama4:
            for (const auto & m : messages) {
                out_prompt += "<|header_start|>" + m.role + "<|header_end|>\n\n" +
                              trim_ascii_ws(m.content) + "<|eot|>";
            }
            if (add_assistant) { out_prompt += "<|header_start|>assistant<|header_end|>\n\n"; }
            break;
        case ChatFamily::CommandR:
            for (const auto & m : messages) {
                const char * tok = (m.role == "system") ? "<|SYSTEM_TOKEN|>"
                                 : (m.role == "user")   ? "<|USER_TOKEN|>"
                                 : (m.role == "assistant") ? "<|CHATBOT_TOKEN|>" : nullptr;
                if (tok) {
                    out_prompt += "<|START_OF_TURN_TOKEN|>";
                    out_prompt += tok;
                    out_prompt += trim_ascii_ws(m.content) + "<|END_OF_TURN_TOKEN|>";
                }
            }
            if (add_assistant) { out_prompt += "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"; }
            break;
        case ChatFamily::ChatGlm4:
            out_prompt += "[gMASK]<sop>";
            for (const auto & m : messages) {
                out_prompt += "<|" + m.role + "|>\n" + m.content;
            }
            if (add_assistant) { out_prompt += "<|assistant|>\n"; }
            break;
        case ChatFamily::Granite:
            for (const auto & m : messages) {
                out_prompt += "<|start_of_role|>" + m.role + "<|end_of_role|>";
                if (m.role == "assistant_tool_call") { out_prompt += "<|tool_call|>"; }
                out_prompt += m.content + "<|end_of_text|>\n";
            }
            if (add_assistant) { out_prompt += "<|start_of_role|>assistant<|end_of_role|>"; }
            break;
        case ChatFamily::Exaone3:
        case ChatFamily::Exaone4:
            for (const auto & m : messages) {
                if (m.role == "system")         { out_prompt += "[|system|]" + trim_ascii_ws(m.content) + "[|endofturn|]\n"; }
                else if (m.role == "user")      { out_prompt += "[|user|]" + trim_ascii_ws(m.content) + "\n"; }
                else if (m.role == "assistant") { out_prompt += "[|assistant|]" + trim_ascii_ws(m.content) + "[|endofturn|]\n"; }
                else if (m.role == "tool" && fam == ChatFamily::Exaone4) {
                    out_prompt += "[|tool|]" + trim_ascii_ws(m.content) + "[|endofturn|]\n";
                }
            }
            if (add_assistant) { out_prompt += "[|assistant|]"; }
            break;
        default:
            return {false, "unsupported chat template family"};
    }
    return {true, {}};
}

} // namespace zwaan::native::detail
