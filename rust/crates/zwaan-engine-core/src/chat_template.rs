//! Family chat templates & `clean_spaces` post-pass matching `engine/src/zwaan_chat_template.cpp`.
//!
//! Strictly fails closed on arbitrary Jinja overrides or unknown model templates.

#[derive(Debug, Clone, Copy)]
pub struct ChatMessage<'a> {
    pub role: &'a [u8],
    pub content: &'a [u8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChatFamily {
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
}

#[inline]
fn contains(hay: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    if needle.len() > hay.len() {
        return false;
    }
    hay.windows(needle.len()).any(|w| w == needle)
}

#[inline]
pub(crate) fn is_ascii_space_c(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | 0x0B | 0x0C | b'\r')
}

#[inline]
fn trim_ascii_ws(s: &[u8]) -> &[u8] {
    let mut a = 0usize;
    let mut b = s.len();
    while a < b && is_ascii_space_c(s[a]) {
        a += 1;
    }
    while b > a && is_ascii_space_c(s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

fn detect_family_override(ov: &[u8]) -> ChatFamily {
    match ov {
        b"chatml" | b"qwen2" | b"qwen3" | b"qwen35" | b"smollm" => ChatFamily::ChatMl,
        b"qwen4" => ChatFamily::ChatMlQwen4,
        b"phi4" => ChatFamily::Phi4,
        b"gemma" | b"gemma3" => ChatFamily::Gemma3,
        b"gemma4" => ChatFamily::Gemma4,
        b"llama3" => ChatFamily::Llama3,
        b"mistral-v1" => ChatFamily::MistralV1,
        b"mistral-v3" => ChatFamily::MistralV3,
        b"mistral-v3-tekken" => ChatFamily::MistralV3Tekken,
        b"mistral-v7" | b"mistral" => ChatFamily::MistralV7,
        b"mistral-v7-tekken" => ChatFamily::MistralV7Tekken,
        b"phi3" => ChatFamily::Phi3,
        b"olmo" => ChatFamily::Olmo,
        b"zephyr" => ChatFamily::Zephyr,
        b"deepseek2" => ChatFamily::DeepSeek2,
        b"deepseek3" => ChatFamily::DeepSeek3,
        b"llama4" => ChatFamily::Llama4,
        b"command-r" | b"cohere2" => ChatFamily::CommandR,
        b"glm4" | b"chatglm4" => ChatFamily::ChatGlm4,
        b"granite" => ChatFamily::Granite,
        b"exaone" | b"exaone3" => ChatFamily::Exaone3,
        b"exaone4" => ChatFamily::Exaone4,
        _ => ChatFamily::Unknown,
    }
}

fn detect_family_from_jinja(tmpl: &[u8]) -> ChatFamily {
    let exact = detect_family_override(tmpl);
    if exact != ChatFamily::Unknown {
        return exact;
    }
    if contains(tmpl, b"<|im_start|>") {
        if contains(tmpl, b"<|im_sep|>") {
            return ChatFamily::Phi4;
        }
        if contains(tmpl, b"<end_of_utterance>") {
            return ChatFamily::Unknown;
        }
        if contains(tmpl, b"<|im_start|>tool\\n") || contains(tmpl, b"<|im_start|>tool\n") {
            return ChatFamily::ChatMlQwen4;
        }
        return ChatFamily::ChatMl;
    }
    if contains(tmpl, b"<|turn>") {
        return ChatFamily::Gemma4;
    }
    if contains(tmpl, b"<start_of_turn>") {
        return ChatFamily::Gemma3;
    }
    if contains(tmpl, b"<|start_header_id|>") && contains(tmpl, b"<|end_header_id|>") {
        return ChatFamily::Llama3;
    }
    if contains(tmpl, b"<|header_start|>") && contains(tmpl, b"<|header_end|>") {
        return ChatFamily::Llama4;
    }
    if contains(tmpl, b"<|START_OF_TURN_TOKEN|>") && contains(tmpl, b"<|USER_TOKEN|>") {
        return ChatFamily::CommandR;
    }
    if contains(tmpl, b"[gMASK]<sop>") {
        return ChatFamily::ChatGlm4;
    }
    if contains(tmpl, b"<|start_of_role|>") {
        return ChatFamily::Granite;
    }
    if contains(tmpl, b"[|system|]")
        && contains(tmpl, b"[|assistant|]")
        && contains(tmpl, b"[|endofturn|]")
    {
        return if contains(tmpl, b"[|tool|]") {
            ChatFamily::Exaone4
        } else {
            ChatFamily::Exaone3
        };
    }
    if tmpl.starts_with(b"mistral") || contains(tmpl, b"[INST]") {
        if contains(tmpl, b"[SYSTEM_PROMPT]") {
            return if contains(tmpl, b"\"[INST]\"") {
                ChatFamily::MistralV7Tekken
            } else {
                ChatFamily::MistralV7
            };
        }
        if contains(tmpl, b"' [INST] ' + system_message") || contains(tmpl, b"[AVAILABLE_TOOLS]") {
            if contains(tmpl, b" [INST]") {
                return ChatFamily::MistralV1;
            }
            if contains(tmpl, b"\"[INST]\"") {
                return ChatFamily::MistralV3Tekken;
            }
            return ChatFamily::MistralV3;
        }
        return ChatFamily::Unknown;
    }
    if contains(tmpl, b"<|assistant|>") && contains(tmpl, b"<|end|>") {
        return ChatFamily::Phi3;
    }
    if contains(tmpl, b"<|user|>") && contains(tmpl, b"<|endoftext|>") {
        return ChatFamily::Zephyr;
    }
    if contains(tmpl, b"<|system|>")
        && contains(tmpl, b"<|user|>")
        && contains(tmpl, b"<|assistant|>")
        && contains(tmpl, b"eos_token")
    {
        return ChatFamily::Olmo;
    }
    if contains(tmpl, b"\xEF\xBD\x9CAssistant\xEF\xBD\x9C") {
        return ChatFamily::DeepSeek3;
    }
    if contains(tmpl, b"'Assistant: ' + message['content'] + eos_token") {
        return ChatFamily::DeepSeek2;
    }
    ChatFamily::Unknown
}

fn render_chatml(
    active_tmpl: &[u8],
    qwen4_tool_role: bool,
    messages: &[ChatMessage<'_>],
    add_assistant: bool,
    out: &mut Vec<u8>,
) {
    let has_qwen_sys = contains(active_tmpl, b"You are Qwen, created by Alibaba Cloud.");
    let has_smollm_sys = contains(
        active_tmpl,
        b"You are a helpful AI assistant named SmolLM, trained by Hugging Face",
    );

    let mut start_idx = 0usize;
    if let Some(first) = messages.first() {
        if first.role == b"system" {
            out.extend_from_slice(b"<|im_start|>system\n");
            out.extend_from_slice(first.content);
            out.extend_from_slice(b"<|im_end|>\n");
            start_idx = 1;
        } else if has_qwen_sys {
            out.extend_from_slice(
                b"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n",
            );
        } else if has_smollm_sys {
            out.extend_from_slice(
                b"<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n",
            );
        }
    } else if has_qwen_sys {
        out.extend_from_slice(
            b"<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n",
        );
    } else if has_smollm_sys {
        out.extend_from_slice(
            b"<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>\n",
        );
    }

    for (i, m) in messages.iter().enumerate().skip(start_idx) {
        if m.role == b"tool" {
            if qwen4_tool_role {
                out.extend_from_slice(b"<|im_start|>tool\n");
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"\n<|im_end|>\n");
            } else {
                if i == 0 || messages[i - 1].role != b"tool" {
                    out.extend_from_slice(b"<|im_start|>user");
                }
                out.extend_from_slice(b"\n<tool_response>\n");
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"\n</tool_response>");
                if i + 1 == messages.len() || messages[i + 1].role != b"tool" {
                    out.extend_from_slice(b"<|im_end|>\n");
                }
            }
        } else {
            out.extend_from_slice(b"<|im_start|>");
            out.extend_from_slice(m.role);
            out.push(b'\n');
            out.extend_from_slice(m.content);
            out.extend_from_slice(b"<|im_end|>\n");
        }
    }
    if add_assistant {
        out.extend_from_slice(b"<|im_start|>assistant\n");
    }
}

fn render_gemma3(messages: &[ChatMessage<'_>], add_assistant: bool, out: &mut Vec<u8>) {
    let mut sys_prefix = Vec::new();
    for m in messages {
        if m.role == b"system" {
            sys_prefix.extend_from_slice(trim_ascii_ws(m.content));
            continue;
        }
        let role: &[u8] = if m.role == b"assistant" {
            b"model"
        } else {
            m.role
        };
        out.extend_from_slice(b"<start_of_turn>");
        out.extend_from_slice(role);
        out.push(b'\n');
        if !sys_prefix.is_empty() && role != b"model" {
            out.extend_from_slice(&sys_prefix);
            out.extend_from_slice(b"\n\n");
            sys_prefix.clear();
        }
        out.extend_from_slice(trim_ascii_ws(m.content));
        out.extend_from_slice(b"<end_of_turn>\n");
    }
    if add_assistant {
        out.extend_from_slice(b"<start_of_turn>model\n");
    }
}

fn render_gemma4(messages: &[ChatMessage<'_>], add_assistant: bool, out: &mut Vec<u8>) {
    for m in messages {
        if m.role == b"tool" {
            out.extend_from_slice(b"<|turn>tool\n");
            if !contains(m.content, b"<|tool_response>") {
                out.extend_from_slice(b"<|tool_response>");
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"<tool_response|>");
            } else {
                out.extend_from_slice(m.content);
            }
            out.extend_from_slice(b"<turn|>\n");
        } else {
            let role: &[u8] = if m.role == b"assistant" {
                b"model"
            } else {
                m.role
            };
            out.extend_from_slice(b"<|turn>");
            out.extend_from_slice(role);
            out.push(b'\n');
            out.extend_from_slice(m.content);
            out.extend_from_slice(b"<turn|>\n");
        }
    }
    if add_assistant {
        out.extend_from_slice(b"<|turn>model\n");
    }
}

fn render_mistral(fam: ChatFamily, messages: &[ChatMessage<'_>], out: &mut Vec<u8>) {
    if matches!(fam, ChatFamily::MistralV7 | ChatFamily::MistralV7Tekken) {
        let sp: &[u8] = if fam == ChatFamily::MistralV7 {
            b" "
        } else {
            b""
        };
        for m in messages {
            if m.role == b"system" {
                out.extend_from_slice(b"[SYSTEM_PROMPT]");
                out.extend_from_slice(sp);
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"[/SYSTEM_PROMPT]");
            } else if m.role == b"user" {
                out.extend_from_slice(b"[INST]");
                out.extend_from_slice(sp);
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"[/INST]");
            } else {
                out.extend_from_slice(sp);
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"</s>");
            }
        }
        return;
    }
    let lead_sp: &[u8] = if fam == ChatFamily::MistralV1 {
        b" "
    } else {
        b""
    };
    let trail_sp: &[u8] = if fam == ChatFamily::MistralV3Tekken {
        b""
    } else {
        b" "
    };
    let trim_asst = fam == ChatFamily::MistralV3;
    let mut in_turn = false;
    for m in messages {
        if !in_turn {
            out.extend_from_slice(lead_sp);
            out.extend_from_slice(b"[INST]");
            out.extend_from_slice(trail_sp);
            in_turn = true;
        }
        if m.role == b"system" {
            out.extend_from_slice(m.content);
            out.extend_from_slice(b"\n\n");
        } else if m.role == b"user" {
            out.extend_from_slice(m.content);
            out.extend_from_slice(lead_sp);
            out.extend_from_slice(b"[/INST]");
        } else {
            out.extend_from_slice(trail_sp);
            out.extend_from_slice(if trim_asst {
                trim_ascii_ws(m.content)
            } else {
                m.content
            });
            out.extend_from_slice(b"</s>");
            in_turn = false;
        }
    }
}

/// Exact 3-pass `clean_spaces` matching `llama-vocab.cpp:4275-4331`.
pub fn apply_clean_spaces_inplace(out: &mut Vec<u8>) {
    if out.len() <= 1 {
        return;
    }
    // Pass 1: remove space before ?, !, ., ,
    let mut total = 1usize;
    for i in 1..out.len() {
        let x = out[i];
        if out[i - 1] == b' ' && matches!(x, b'?' | b'!' | b'.' | b',') {
            total -= 1;
        }
        out[total] = x;
        total += 1;
    }
    out.truncate(total);

    // Pass 2: collapse " ' " -> "'" (marks consumed trailing space with NUL like llama.cpp).
    let mut total = usize::from(!out.is_empty());
    let mut i = 1usize;
    while i < out.len() {
        let x = out[i];
        if x == b'\'' && i + 1 < out.len() && out[i - 1] == b' ' && out[i + 1] == b' ' {
            total -= 1;
            i += 1;
            out[i] = 0;
        }
        out[total] = x;
        total += 1;
        i += 1;
    }
    out.truncate(total);

    // Pass 3: remove space before 's, 'm, 're, 've
    let mut total = usize::from(!out.is_empty());
    for i in 1..out.len() {
        let x = out[i];
        if out[i - 1] == b' ' && x == b'\'' && i + 1 < out.len() {
            let x1 = out[i + 1];
            if x1 == b's' || x1 == b'm' {
                total -= 1;
            } else if i + 2 < out.len() {
                let x2 = out[i + 2];
                if (x1 == b'r' && x2 == b'e') || (x1 == b'v' && x2 == b'e') {
                    total -= 1;
                }
            }
        }
        out[total] = x;
        total += 1;
    }
    out.truncate(total);
}

pub fn render_chat_template(
    model_tmpl: &[u8],
    tmpl_override: &[u8],
    eos_str: &[u8],
    messages: &[ChatMessage<'_>],
    add_assistant: bool,
) -> Result<Vec<u8>, String> {
    if !tmpl_override.is_empty() {
        let fam = detect_family_override(tmpl_override);
        if fam == ChatFamily::Unknown
            && (contains(tmpl_override, b"{{")
                || contains(tmpl_override, b"{%")
                || !contains(tmpl_override, b"<|im_start|>")
                || !contains(tmpl_override, b"<|im_end|>"))
        {
            return Err(format!(
                "unsupported custom chat template override '{}'",
                String::from_utf8_lossy(tmpl_override)
            ));
        }
    }
    let active = if tmpl_override.is_empty() {
        model_tmpl
    } else {
        tmpl_override
    };
    if active.is_empty() {
        return Err("model GGUF has no tokenizer.chat_template".into());
    }
    let fam = detect_family_from_jinja(active);
    if fam == ChatFamily::Unknown {
        return Err(
            "unsupported chat template format in native runtime (no generic Jinja evaluator)"
                .into(),
        );
    }

    let mut out = Vec::new();
    match fam {
        ChatFamily::ChatMl => render_chatml(active, false, messages, add_assistant, &mut out),
        ChatFamily::ChatMlQwen4 => render_chatml(active, true, messages, add_assistant, &mut out),
        ChatFamily::Phi4 => {
            for m in messages {
                out.extend_from_slice(b"<|im_start|>");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"<|im_sep|>");
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"<|im_end|>");
            }
            if add_assistant {
                out.extend_from_slice(b"<|im_start|>assistant<|im_sep|>");
            }
        }
        ChatFamily::Gemma3 => render_gemma3(messages, add_assistant, &mut out),
        ChatFamily::Gemma4 => render_gemma4(messages, add_assistant, &mut out),
        ChatFamily::Llama3 => {
            for m in messages {
                out.extend_from_slice(b"<|start_header_id|>");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"<|end_header_id|>\n\n");
                out.extend_from_slice(trim_ascii_ws(m.content));
                out.extend_from_slice(b"<|eot_id|>");
            }
            if add_assistant {
                out.extend_from_slice(b"<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        }
        ChatFamily::MistralV1
        | ChatFamily::MistralV3
        | ChatFamily::MistralV3Tekken
        | ChatFamily::MistralV7
        | ChatFamily::MistralV7Tekken => render_mistral(fam, messages, &mut out),
        ChatFamily::Phi3 => {
            for m in messages {
                out.extend_from_slice(b"<|");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"|>\n");
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"<|end|>\n");
            }
            if add_assistant {
                out.extend_from_slice(b"<|assistant|>\n");
            }
        }
        ChatFamily::Olmo => {
            let e: &[u8] = if eos_str.is_empty() {
                b"<|endoftext|>"
            } else {
                eos_str
            };
            for m in messages {
                out.extend_from_slice(b"<|");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"|>\n");
                out.extend_from_slice(m.content);
                if m.role == b"assistant" {
                    out.extend_from_slice(e);
                }
                out.push(b'\n');
            }
            if add_assistant {
                out.extend_from_slice(b"<|assistant|>");
            }
        }
        ChatFamily::Zephyr => {
            for m in messages {
                out.extend_from_slice(b"<|");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"|>\n");
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"<|endoftext|>\n");
            }
            if add_assistant {
                out.extend_from_slice(b"<|assistant|>\n");
            }
        }
        ChatFamily::DeepSeek2 => {
            for m in messages {
                if m.role == b"system" {
                    out.extend_from_slice(m.content);
                    out.extend_from_slice(b"\n\n");
                } else if m.role == b"user" {
                    out.extend_from_slice(b"User: ");
                    out.extend_from_slice(m.content);
                    out.extend_from_slice(b"\n\n");
                } else if m.role == b"assistant" {
                    out.extend_from_slice(b"Assistant: ");
                    out.extend_from_slice(m.content);
                    out.extend_from_slice(
                        b"<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
                    );
                }
            }
            if add_assistant {
                out.extend_from_slice(b"Assistant:");
            }
        }
        ChatFamily::DeepSeek3 => {
            for m in messages {
                if m.role == b"system" {
                    out.extend_from_slice(m.content);
                    out.extend_from_slice(b"\n\n");
                } else if m.role == b"user" {
                    out.extend_from_slice(b"<\xEF\xBD\x9CUser\xEF\xBD\x9C>");
                    out.extend_from_slice(m.content);
                } else if m.role == b"assistant" {
                    out.extend_from_slice(b"<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>");
                    out.extend_from_slice(m.content);
                    out.extend_from_slice(
                        b"<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
                    );
                }
            }
            if add_assistant {
                out.extend_from_slice(b"<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>");
            }
        }
        ChatFamily::Llama4 => {
            for m in messages {
                out.extend_from_slice(b"<|header_start|>");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"<|header_end|>\n\n");
                out.extend_from_slice(trim_ascii_ws(m.content));
                out.extend_from_slice(b"<|eot|>");
            }
            if add_assistant {
                out.extend_from_slice(b"<|header_start|>assistant<|header_end|>\n\n");
            }
        }
        ChatFamily::CommandR => {
            for m in messages {
                let tok: Option<&[u8]> = match m.role {
                    b"system" => Some(b"<|SYSTEM_TOKEN|>"),
                    b"user" => Some(b"<|USER_TOKEN|>"),
                    b"assistant" => Some(b"<|CHATBOT_TOKEN|>"),
                    _ => None,
                };
                if let Some(t) = tok {
                    out.extend_from_slice(b"<|START_OF_TURN_TOKEN|>");
                    out.extend_from_slice(t);
                    out.extend_from_slice(trim_ascii_ws(m.content));
                    out.extend_from_slice(b"<|END_OF_TURN_TOKEN|>");
                }
            }
            if add_assistant {
                out.extend_from_slice(b"<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>");
            }
        }
        ChatFamily::ChatGlm4 => {
            out.extend_from_slice(b"[gMASK]<sop>");
            for m in messages {
                out.extend_from_slice(b"<|");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"|>\n");
                out.extend_from_slice(m.content);
            }
            if add_assistant {
                out.extend_from_slice(b"<|assistant|>\n");
            }
        }
        ChatFamily::Granite => {
            for m in messages {
                out.extend_from_slice(b"<|start_of_role|>");
                out.extend_from_slice(m.role);
                out.extend_from_slice(b"<|end_of_role|>");
                if m.role == b"assistant_tool_call" {
                    out.extend_from_slice(b"<|tool_call|>");
                }
                out.extend_from_slice(m.content);
                out.extend_from_slice(b"<|end_of_text|>\n");
            }
            if add_assistant {
                out.extend_from_slice(b"<|start_of_role|>assistant<|end_of_role|>");
            }
        }
        ChatFamily::Exaone3 | ChatFamily::Exaone4 => {
            for m in messages {
                if m.role == b"system" {
                    out.extend_from_slice(b"[|system|]");
                    out.extend_from_slice(trim_ascii_ws(m.content));
                    out.extend_from_slice(b"[|endofturn|]\n");
                } else if m.role == b"user" {
                    out.extend_from_slice(b"[|user|]");
                    out.extend_from_slice(trim_ascii_ws(m.content));
                    out.push(b'\n');
                } else if m.role == b"assistant" {
                    out.extend_from_slice(b"[|assistant|]");
                    out.extend_from_slice(trim_ascii_ws(m.content));
                    out.extend_from_slice(b"[|endofturn|]\n");
                } else if m.role == b"tool" && fam == ChatFamily::Exaone4 {
                    out.extend_from_slice(b"[|tool|]");
                    out.extend_from_slice(trim_ascii_ws(m.content));
                    out.extend_from_slice(b"[|endofturn|]\n");
                }
            }
            if add_assistant {
                out.extend_from_slice(b"[|assistant|]");
            }
        }
        ChatFamily::Unknown => return Err("unsupported chat template family".into()),
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_all_22_families_and_fails_closed() {
        let msgs = [
            ChatMessage {
                role: b"system",
                content: b"Be concise.",
            },
            ChatMessage {
                role: b"user",
                content: b"Hi",
            },
            ChatMessage {
                role: b"assistant",
                content: b"Hello!",
            },
        ];
        for (ov, must) in [
            ("chatml", "<|im_start|>assistant\n"),
            ("qwen4", "<|im_start|>assistant\n"),
            ("phi4", "<|im_start|>assistant<|im_sep|>"),
            ("gemma3", "<start_of_turn>model\n"),
            ("gemma4", "<|turn>model\n"),
            (
                "llama3",
                "<|start_header_id|>assistant<|end_header_id|>\n\n",
            ),
            ("mistral-v1", " [INST] "),
            ("mistral-v3", "[INST] "),
            ("mistral-v3-tekken", "[INST]"),
            ("mistral-v7", "[SYSTEM_PROMPT] "),
            ("mistral-v7-tekken", "[SYSTEM_PROMPT]"),
            ("phi3", "<|assistant|>\n"),
            ("olmo", "<|assistant|>"),
            ("zephyr", "<|assistant|>\n"),
            ("deepseek2", "Assistant:"),
            ("deepseek3", "<\u{FF5C}Assistant\u{FF5C}>"),
            ("llama4", "<|header_start|>assistant<|header_end|>\n\n"),
            ("command-r", "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"),
            ("glm4", "[gMASK]<sop>"),
            ("granite", "<|start_of_role|>assistant<|end_of_role|>"),
            ("exaone3", "[|assistant|]"),
            ("exaone4", "[|assistant|]"),
        ] {
            let out = render_chat_template(b"", ov.as_bytes(), b"<eos>", &msgs, true)
                .unwrap_or_else(|e| panic!("{ov}: {e}"));
            let s = String::from_utf8_lossy(&out);
            assert!(s.contains(must), "{ov} missing {must:?} in {s:?}");
        }
        assert!(render_chat_template(b"", b"{% for m in messages %}", b"", &msgs, true).is_err());
        assert!(render_chat_template(b"", b"bogus<|im_start|>x", b"", &msgs, true).is_err());
        assert!(
            render_chat_template(b"<|im_start|><end_of_utterance>", b"", b"", &msgs, true).is_err()
        );
        assert!(render_chat_template(b"", b"", b"", &msgs, true).is_err());
        let olmo = render_chat_template(b"", b"olmo", b"<eos>", &msgs, true).unwrap();
        assert!(olmo.ends_with(b"<|assistant|>"));
    }

    #[test]
    fn clean_spaces_matches_llama_cpp() {
        let mut v = b"Hello , world ! Yes ? Wait . It ' s ' m ' re ' ve ' !".to_vec();
        apply_clean_spaces_inplace(&mut v);
        assert_eq!(
            String::from_utf8_lossy(&v),
            "Hello, world! Yes? Wait. It's'm're've '!"
        );
    }
}
