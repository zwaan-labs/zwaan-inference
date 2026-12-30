//! Family pre-tokenizers matching llama.cpp `1579b02` (`unicode.cpp` & `llama-vocab.cpp`).
//!
//! Ported verbatim from `engine/src/zwaan_tokenizer_pretok.cpp` and UTF-8 helpers from
//! `engine/src/zwaan_tokenizer.cpp`. Zero regex dependencies.

use super::pretok_scanners::{
    is_crlf, is_ds_llm_cjk, is_ds_llm_letter, is_ds_llm_punct, is_ds_v3_cjk, split_ds_v3_range,
    split_gpt2_range, split_kimi_k2, split_opt_ws_class, split_qwen_llama_range, split_ranges_if,
    split_tekken_range,
};
use super::unicode_tables as unicode;

pub const ESCAPED_SPACE: &[u8] = b"\xE2\x96\x81";

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreKind {
    Default = 0,
    Qwen2 = 1,
    Qwen35 = 2,
    Llama3 = 3,
    Smollm = 4,
    Olmo = 5,
    Gpt2 = 6,
    DeepseekLlm = 7,
    DeepseekCoder = 8,
    DeepseekV3 = 9,
    Tekken = 10,
    TekkenNum3 = 11,
    ChatGlm4 = 12,
    Gemma4 = 13,
    Bloom = 14,
    Gpt4o = 15,
    KimiK2 = 16,
}

impl PreKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Default),
            1 => Some(Self::Qwen2),
            2 => Some(Self::Qwen35),
            3 => Some(Self::Llama3),
            4 => Some(Self::Smollm),
            5 => Some(Self::Olmo),
            6 => Some(Self::Gpt2),
            7 => Some(Self::DeepseekLlm),
            8 => Some(Self::DeepseekCoder),
            9 => Some(Self::DeepseekV3),
            10 => Some(Self::Tekken),
            11 => Some(Self::TekkenNum3),
            12 => Some(Self::ChatGlm4),
            13 => Some(Self::Gemma4),
            14 => Some(Self::Bloom),
            15 => Some(Self::Gpt4o),
            16 => Some(Self::KimiK2),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetaspacePrepend {
    Never = 0,
    First = 1,
    Always = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedPre {
    pub pre: PreKind,
    pub ignore_merges: bool,
    pub add_bos: bool,
    pub clean_spaces: bool,
    pub escape_ws: bool,
    pub raw_utf8: bool,
    pub bos_null: bool,
    pub prepend: MetaspacePrepend,
}

#[inline]
pub fn utf8_char_len(lead: u8) -> usize {
    const LEN: [u8; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LEN[(lead >> 4) as usize] as usize
}

/// Port of `detail::decode_utf8_with_offsets` (`zwaan_tokenizer.cpp:105-136`).
pub fn decode_utf8_with_offsets(bytes: &[u8], cpts: &mut Vec<u32>, offs: &mut Vec<usize>) {
    cpts.clear();
    offs.clear();
    let n = bytes.len();
    cpts.reserve(n);
    offs.reserve(n + 1);
    let mut i = 0usize;
    while i < n {
        offs.push(i);
        let b0 = bytes[i];
        if b0 < 0x80 {
            cpts.push(u32::from(b0));
            i += 1;
        } else if (b0 & 0xE0) == 0xC0 && i + 1 < n && (bytes[i + 1] & 0xC0) == 0x80 {
            cpts.push((u32::from(b0 & 0x1F) << 6) | u32::from(bytes[i + 1] & 0x3F));
            i += 2;
        } else if (b0 & 0xF0) == 0xE0
            && i + 2 < n
            && (bytes[i + 1] & 0xC0) == 0x80
            && (bytes[i + 2] & 0xC0) == 0x80
        {
            cpts.push(
                (u32::from(b0 & 0x0F) << 12)
                    | (u32::from(bytes[i + 1] & 0x3F) << 6)
                    | u32::from(bytes[i + 2] & 0x3F),
            );
            i += 3;
        } else if (b0 & 0xF8) == 0xF0
            && i + 3 < n
            && (bytes[i + 1] & 0xC0) == 0x80
            && (bytes[i + 2] & 0xC0) == 0x80
            && (bytes[i + 3] & 0xC0) == 0x80
        {
            cpts.push(
                (u32::from(b0 & 0x07) << 18)
                    | (u32::from(bytes[i + 1] & 0x3F) << 12)
                    | (u32::from(bytes[i + 2] & 0x3F) << 6)
                    | u32::from(bytes[i + 3] & 0x3F),
            );
            i += 4;
        } else {
            cpts.push(0xFFFD);
            i += 1;
        }
    }
    offs.push(n);
}

fn emit_ranges_cb(
    text: &[u8],
    offs: &[usize],
    ranges: &[(usize, usize)],
    emit: &mut impl FnMut(&[u8]),
) {
    for &(lo, hi) in ranges {
        if hi > lo {
            emit(&text[offs[lo]..offs[hi]]);
        }
    }
}

fn pretokenize_newlines_only(text: &[u8], emit: &mut impl FnMut(&[u8])) {
    let mut i = 0usize;
    let n = text.len();
    while i < n {
        let nl = text[i] == b'\n';
        let mut j = i + 1;
        while j < n && (text[j] == b'\n') == nl {
            j += 1;
        }
        emit(&text[i..j]);
        i = j;
    }
}

pub fn resolve_bpe_pre_kind(pre_name: &str) -> Option<ResolvedPre> {
    let mut r = ResolvedPre {
        pre: PreKind::Default,
        ignore_merges: false,
        add_bos: false,
        clean_spaces: true,
        escape_ws: false,
        raw_utf8: false,
        bos_null: false,
        prepend: MetaspacePrepend::Never,
    };
    match pre_name {
        "" | "default" | "falcon" => r.pre = PreKind::Default,
        "qwen2" | "deepseek-r1-qwen" | "kormo" | "f2llmv2" | "domyn-edge" | "bailingmoe"
        | "bailingmoe2" => {
            r.pre = PreKind::Qwen2;
            r.clean_spaces = false;
        }
        "stablelm2" | "hunyuan" | "solar-open" => {
            r.pre = PreKind::Qwen2;
            r.clean_spaces = pre_name == "stablelm2";
        }
        "megrez" => r.pre = PreKind::Qwen2,
        "qwen35" => {
            r.pre = PreKind::Qwen35;
            r.clean_spaces = false;
        }
        "qwen4" => {
            r.pre = PreKind::Qwen35;
            r.ignore_merges = true;
            r.clean_spaces = false;
        }
        "llama3" | "llama-v3" | "llama-bpe" | "falcon3" | "falcon-h1" | "midm-2.0"
        | "jina-v5-nano" => {
            r.pre = PreKind::Llama3;
            r.ignore_merges = true;
            r.add_bos = true;
        }
        "lfm2" => {
            r.pre = PreKind::Llama3;
            r.ignore_merges = true;
            r.add_bos = true;
            r.clean_spaces = false;
        }
        "dbrx" | "smaug-bpe" => {
            r.pre = PreKind::Llama3;
            r.clean_spaces = pre_name == "smaug-bpe";
        }
        "chatglm-bpe" | "glm4" | "glm5" => {
            r.pre = PreKind::ChatGlm4;
            r.bos_null = true;
            r.clean_spaces = false;
            r.ignore_merges = pre_name != "chatglm-bpe";
        }
        "tekken" | "pixtral" => {
            r.pre = PreKind::Tekken;
            r.clean_spaces = false;
            r.ignore_merges = true;
            r.add_bos = true;
        }
        "tekken-num3" => {
            r.pre = PreKind::TekkenNum3;
            r.clean_spaces = false;
            r.ignore_merges = true;
            r.add_bos = true;
        }
        "deepseek-llm" => {
            r.pre = PreKind::DeepseekLlm;
            r.clean_spaces = false;
        }
        "deepseek-coder" => {
            r.pre = PreKind::DeepseekCoder;
            r.clean_spaces = false;
        }
        "deepseek-v3" | "hunyuan-dense" | "joyai-llm" | "hy_v4" => {
            r.pre = PreKind::DeepseekV3;
            r.clean_spaces = false;
        }
        "smollm" | "command-r" | "mellum2" => {
            r.pre = PreKind::Smollm;
            r.clean_spaces = false;
        }
        "starcoder" | "refact" | "codeshell" | "exaone" | "minerva-7b" => {
            r.pre = PreKind::Smollm;
        }
        "olmo" => r.pre = PreKind::Olmo,
        "gpt-2" | "gpt2" | "phi-2" | "mpt" | "jais" | "jina-es" | "jina-de" | "gigachat"
        | "jina-v2-es" | "jina-v2-de" | "a.x-4.0" | "mellum" | "modern-bert" | "trillion"
        | "granite-docling" | "exaone4" => {
            r.pre = PreKind::Gpt2;
            r.clean_spaces = !matches!(pre_name, "trillion" | "granite-docling" | "exaone4");
        }
        "gemma4" | "sarvam-moe" | "domyn-small" | "granite-embed-multi-311m" => {
            r.pre = PreKind::Gemma4;
            r.escape_ws = true;
            r.raw_utf8 = true;
            r.clean_spaces = pre_name == "domyn-small";
        }
        "bloom" => r.pre = PreKind::Bloom,
        "gpt-4o" | "llama4" | "minimax-m2" => {
            r.pre = PreKind::Gpt4o;
            r.clean_spaces = false;
        }
        "inkling2" => {
            r.pre = PreKind::Gpt4o;
            r.bos_null = true;
            r.clean_spaces = false;
            r.ignore_merges = true;
        }
        "mmbert" => {
            r.pre = PreKind::Gemma4;
            r.escape_ws = true;
            r.raw_utf8 = true;
            r.prepend = MetaspacePrepend::Always;
        }
        "kimi-k2" => {
            r.pre = PreKind::KimiK2;
            r.clean_spaces = false;
        }
        _ => return None,
    }
    Some(r)
}

pub fn pretokenize_family_cb(
    pre: PreKind,
    text: &[u8],
    add_space_prefix: bool,
    mut emit: impl FnMut(&[u8]),
) {
    if text.is_empty() {
        return;
    }
    if pre == PreKind::Gemma4 {
        if add_space_prefix {
            let mut prefixed = Vec::with_capacity(text.len() + ESCAPED_SPACE.len());
            if !text.starts_with(ESCAPED_SPACE) {
                prefixed.extend_from_slice(ESCAPED_SPACE);
            }
            prefixed.extend_from_slice(text);
            pretokenize_newlines_only(&prefixed, &mut emit);
        } else {
            pretokenize_newlines_only(text, &mut emit);
        }
        return;
    }

    let mut cpts = Vec::new();
    let mut offs = Vec::new();
    decode_utf8_with_offsets(text, &mut cpts, &mut offs);
    let mut ranges = Vec::new();

    match pre {
        PreKind::Default => {
            fn is_def_punct(cp: u32) -> bool {
                unicode::is_punct(cp)
                    || matches!(
                        cp,
                        x if x == b'$' as u32
                            || x == b'+' as u32
                            || x == b'<' as u32
                            || x == b'=' as u32
                            || x == b'>' as u32
                            || x == b'^' as u32
                            || x == b'~' as u32
                            || x == b'|' as u32
                    )
            }
            fn is_ascii_digit(cp: u32) -> bool {
                (b'0' as u32..=b'9' as u32).contains(&cp)
            }
            let mut r = vec![(0, cpts.len())];
            split_ranges_if(&cpts, &mut r, is_def_punct, 0);
            for (lo, hi) in r {
                split_gpt2_range(&cpts, lo, hi, &mut ranges);
            }
            split_ranges_if(&cpts, &mut ranges, unicode::is_number, 0);
            split_ranges_if(&cpts, &mut ranges, is_ascii_digit, 3);
        }
        PreKind::Bloom => {
            let is_stop = |cp: u32| -> bool {
                unicode::is_whitespace(cp)
                    || matches!(
                        cp,
                        0x2E | 0x2C
                            | 0x21
                            | 0x3F
                            | 0x29
                            | 0x2026
                            | 0x3002
                            | 0xFF0C
                            | 0x3001
                            | 0x0964
                            | 0x06D4
                            | 0x060C
                    )
            };
            let mut i = 0usize;
            while i < cpts.len() {
                let mut j = i;
                if cpts[j] == b' ' as u32 && j + 1 < cpts.len() && !is_stop(cpts[j + 1]) {
                    j += 1;
                }
                if !is_stop(cpts[j]) {
                    while j < cpts.len() && !is_stop(cpts[j]) {
                        j += 1;
                    }
                    ranges.push((i, j));
                }
                i = if j > i { j } else { i + 1 };
            }
        }
        PreKind::DeepseekLlm => {
            let mut r = vec![(0, cpts.len())];
            split_ranges_if(&cpts, &mut r, is_crlf, 1);
            split_opt_ws_class(&cpts, &mut r, is_ds_llm_letter);
            split_opt_ws_class(&cpts, &mut r, is_ds_llm_punct);
            for (lo, hi) in r {
                let mut end_non_ws = hi;
                while end_non_ws > lo && unicode::is_whitespace(cpts[end_non_ws - 1]) {
                    end_non_ws -= 1;
                }
                if end_non_ws > lo {
                    ranges.push((lo, end_non_ws));
                }
                if end_non_ws < hi {
                    ranges.push((end_non_ws, hi));
                }
            }
            split_ranges_if(&cpts, &mut ranges, is_ds_llm_cjk, 0);
            split_ranges_if(&cpts, &mut ranges, unicode::is_number, 0);
        }
        PreKind::DeepseekCoder => {
            ranges.push((0, cpts.len()));
            split_ranges_if(&cpts, &mut ranges, is_crlf, 1);
            split_opt_ws_class(&cpts, &mut ranges, unicode::is_letter);
            split_opt_ws_class(&cpts, &mut ranges, unicode::is_punct);
            split_ranges_if(&cpts, &mut ranges, is_ds_llm_cjk, 0);
            split_ranges_if(&cpts, &mut ranges, unicode::is_number, 1);
        }
        PreKind::Qwen2 => split_qwen_llama_range(&cpts, 0, cpts.len(), false, 1, &mut ranges),
        PreKind::Qwen35 => split_qwen_llama_range(&cpts, 0, cpts.len(), true, 1, &mut ranges),
        PreKind::Llama3 | PreKind::ChatGlm4 => {
            split_qwen_llama_range(&cpts, 0, cpts.len(), false, 3, &mut ranges)
        }
        PreKind::Smollm => {
            let mut digits = vec![(0, cpts.len())];
            split_ranges_if(&cpts, &mut digits, unicode::is_number, 1);
            for (lo, hi) in digits {
                split_gpt2_range(&cpts, lo, hi, &mut ranges);
            }
        }
        PreKind::Olmo | PreKind::Gpt2 => split_gpt2_range(&cpts, 0, cpts.len(), &mut ranges),
        PreKind::Tekken => split_tekken_range(&cpts, 0, cpts.len(), false, &mut ranges, false),
        PreKind::TekkenNum3 => split_tekken_range(&cpts, 0, cpts.len(), true, &mut ranges, false),
        PreKind::Gpt4o => split_tekken_range(&cpts, 0, cpts.len(), false, &mut ranges, true),
        PreKind::KimiK2 => split_kimi_k2(&cpts, &mut ranges),
        PreKind::DeepseekV3 => {
            let mut r = vec![(0, cpts.len())];
            split_ranges_if(&cpts, &mut r, unicode::is_number, 3);
            split_ranges_if(&cpts, &mut r, is_ds_v3_cjk, 0);
            for (lo, hi) in r {
                split_ds_v3_range(&cpts, lo, hi, &mut ranges);
            }
        }
        PreKind::Gemma4 => unreachable!(),
    }

    emit_ranges_cb(text, &offs, &ranges, &mut emit);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_aliases_and_partitions_losslessly() {
        let sample = "Hello, 123456! İstanbul'da 你好 🚀\n".as_bytes();
        for name in [
            "",
            "default",
            "falcon",
            "qwen2",
            "qwen35",
            "qwen4",
            "llama3",
            "llama-bpe",
            "lfm2",
            "chatglm-bpe",
            "glm4",
            "tekken",
            "tekken-num3",
            "deepseek-llm",
            "deepseek-coder",
            "deepseek-v3",
            "smollm",
            "olmo",
            "gpt2",
            "gemma4",
            "gpt-4o",
            "llama4",
            "inkling2",
            "mmbert",
            "kimi-k2",
        ] {
            let rp = resolve_bpe_pre_kind(name).unwrap_or_else(|| panic!("alias {name}"));
            let mut rejoined = Vec::new();
            pretokenize_family_cb(rp.pre, sample, false, |w| rejoined.extend_from_slice(w));
            assert_eq!(rejoined, sample, "lossless round-trip failed for {name}");
        }
        assert!(resolve_bpe_pre_kind("unknown_pre_999").is_none());

        let mut kimi = Vec::new();
        pretokenize_family_cb(
            PreKind::KimiK2,
            "中文Hello'RE 1234567!\r\n  x".as_bytes(),
            false,
            |w| kimi.push(w.to_vec()),
        );
        assert_eq!(kimi[0], "中文".as_bytes());
        assert_eq!(kimi[1], b"Hello'RE");
        assert_eq!(kimi[2], b" ");
        assert_eq!(kimi[3], b"123");
        assert_eq!(kimi[4], b"456");
        assert_eq!(kimi[5], b"7");
        assert_eq!(kimi[6], b"!\r\n");

        let ink = resolve_bpe_pre_kind("inkling2").unwrap();
        assert!(ink.bos_null && ink.ignore_merges && !ink.clean_spaces);
        let mm = resolve_bpe_pre_kind("mmbert").unwrap();
        assert_eq!(mm.prepend, MetaspacePrepend::Always);
    }
}
