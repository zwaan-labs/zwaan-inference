//! Special-token markers and validated construction (`Tokenizer::from_input`).

use super::bpe::ByteTables;
use super::plamo2::Plamo2Model;
use super::pretok::{resolve_bpe_pre_kind, MetaspacePrepend, PreKind};
use super::ugm::UgmModel;
use super::{
    is_effective_type, FnvHashMap, FnvHashSet, TokenAttr, Tokenizer, TokenizerLoadInput, VocabKind,
    K_FLAG_CONTROL_OVERRIDE, K_FLAG_NORMAL_OVERRIDE, K_FLAG_RSTRIP, K_FLAG_UNUSED_OVERRIDE,
    K_FLAG_USER_DEF_OVERRIDE, K_GGUF_F32, K_GGUF_I32, K_GGUF_I8, K_GGUF_U8,
};

fn is_fim_control_marker(s: &[u8]) -> bool {
    matches!(
        s,
        b"<|fim_prefix|>"
            | b"<fim-prefix>"
            | b"<fim_prefix>"
            | b"<\xEF\xBD\x9Cfim\xE2\x96\x81begin\xEF\xBD\x9C>"
            | b"<PRE>"
            | b"\xE2\x96\x81<PRE>"
            | b"<|code_prefix|>"
            | b"<|prefix|>"
            | b"<|plamo:fim_prefix|>"
            | b"<|fim_suffix|>"
            | b"<fim-suffix>"
            | b"<fim_suffix>"
            | b"<\xEF\xBD\x9Cfim\xE2\x96\x81hole\xEF\xBD\x9C>"
            | b"<SUF>"
            | b"\xE2\x96\x81<SUF>"
            | b"<|code_suffix|>"
            | b"<|suffix|>"
            | b"<|plamo:fim_suffix|>"
            | b"<|fim_middle|>"
            | b"<fim-middle>"
            | b"<fim_middle>"
            | b"<\xEF\xBD\x9Cfim\xE2\x96\x81end\xEF\xBD\x9C>"
            | b"<MID>"
            | b"\xE2\x96\x81<MID>"
            | b"<|code_middle|>"
            | b"<|middle|>"
            | b"<|plamo:fim_middle|>"
    )
}

fn is_auto_eog_marker(s: &[u8]) -> bool {
    matches!(
        s,
        b"<|eot_id|>"
            | b"<|eot|>"
            | b"<|im_end|>"
            | b"<|end|>"
            | b"<|return|>"
            | b"<|call|>"
            | b"<|flush|>"
            | b"<|calls|>"
            | b"<end_of_turn>"
            | b"<|endoftext|>"
            | b"</s>"
            | b"<|eom_id|>"
            | b"<EOT>"
            | b"_<EOT>"
            | b"[EOT]"
            | b"[EOS]"
            | b"<|end_of_text|>"
            | b"<end_of_utterance>"
            | b"<eos>"
            | b"<turn|>"
            | b"<|tool_response>"
            | b"<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
            | b"[e~["
            | b"<|ifm|im_end|>"
            | b"<|fim_pad|>"
            | b"<fim-pad>"
            | b"<fim_pad>"
            | b"<PAD>"
            | b"[PAD]"
            | b"<|fim_repo|>"
            | b"<|repo_name|>"
            | b"<fim-repo>"
            | b"<REPO>"
            | b"<reponame>"
            | b"<|file_sep|>"
            | b"<|plamo:file_separator|>"
    )
}

fn is_auto_eot_marker(s: &[u8]) -> bool {
    matches!(
        s,
        b"<|eot_id|>"
            | b"<|im_end|>"
            | b"<|end|>"
            | b"<end_of_turn>"
            | b"<|endoftext|>"
            | b"<|end_of_text|>"
            | b"<EOT>"
            | b"_<EOT>"
            | b"[EOT]"
            | b"<end_of_utterance>"
            | b"<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>"
    )
}

impl Tokenizer {
    pub fn from_input(inp: TokenizerLoadInput<'_>) -> Result<Self, String> {
        let vocab_kind: VocabKind;
        let pre_kind: PreKind;
        let mut metaspace_prepend = MetaspacePrepend::Never;
        let mut add_bos_token = false;
        let mut add_eos_token = false;
        let mut add_space_prefix = false;
        let mut escape_whitespaces = false;
        let mut remove_extra_whitespaces = false;
        let mut treat_ws_as_suffix = false;
        let mut ignore_merges = false;
        let mut clean_spaces = false;
        let mut raw_utf8_bpe = false;
        let mut bos_token_id = -1i32;
        let mut eos_token_id = -1i32;
        let mut unk_token_id = -1i32;
        let mut eot_token_id = -1i32;
        let mut eom_token_id = -1i32;
        let mut pad_token_id = -1i32;
        let pre_type: Vec<u8>;

        match inp.tokenizer_model {
            b"gpt2" | b"gemma4" => {
                let effective_pre = if inp.tokenizer_model == b"gemma4" {
                    "gemma4"
                } else {
                    std::str::from_utf8(inp.pre_hint)
                        .map_err(|_| "invalid UTF-8 in tokenizer.ggml.pre".to_string())?
                };
                pre_type = if effective_pre.is_empty() {
                    b"default".to_vec()
                } else {
                    effective_pre.as_bytes().to_vec()
                };
                let rp = resolve_bpe_pre_kind(effective_pre)
                    .ok_or_else(|| format!("unsupported tokenizer.ggml.pre '{effective_pre}'"))?;
                pre_kind = rp.pre;
                ignore_merges = rp.ignore_merges;
                add_bos_token = rp.add_bos;
                clean_spaces = rp.clean_spaces;
                escape_whitespaces = rp.escape_ws;
                raw_utf8_bpe = rp.raw_utf8;
                metaspace_prepend = rp.prepend;
                vocab_kind = if raw_utf8_bpe {
                    VocabKind::RawSpmBpe
                } else {
                    VocabKind::Bpe
                };
                let is_g4 = inp.tokenizer_model == b"gemma4";
                bos_token_id = if is_g4 || rp.bos_null { -1 } else { 11 };
                eos_token_id = if is_g4 { -1 } else { 11 };
            }
            b"llama" => {
                vocab_kind = VocabKind::Spm;
                pre_kind = PreKind::Default;
                pre_type = if inp.pre_hint.is_empty() {
                    b"default".to_vec()
                } else {
                    inp.pre_hint.to_vec()
                };
                add_space_prefix = true;
                escape_whitespaces = true;
                add_bos_token = true;
                bos_token_id = 1;
                eos_token_id = 2;
                unk_token_id = 0;
            }
            b"t5" => {
                vocab_kind = VocabKind::Ugm;
                pre_kind = PreKind::Default;
                pre_type = if inp.pre_hint.is_empty() {
                    b"default".to_vec()
                } else {
                    inp.pre_hint.to_vec()
                };
                escape_whitespaces = true;
                add_eos_token = true;
                eos_token_id = 1;
                unk_token_id = 2;
                pad_token_id = 0;
            }
            b"plamo2" | b"plamo3" => {
                vocab_kind = VocabKind::Plamo2;
                pre_kind = PreKind::Default;
                pre_type = if inp.pre_hint.is_empty() {
                    b"default".to_vec()
                } else {
                    inp.pre_hint.to_vec()
                };
            }
            other => {
                return Err(format!(
                    "unsupported tokenizer.ggml.model '{}' (supports 'gpt2', 'gemma4', 'llama' SPM, 't5' UGM, 'plamo2', 'plamo3')",
                    String::from_utf8_lossy(other)
                ));
            }
        }

        if inp.tokens.is_empty() {
            return Err("GGUF 'tokenizer.ggml.tokens' array is empty".into());
        }
        let mut id_to_token = inp.tokens;
        let n_vocab = id_to_token.len();

        let mut merge_ranks: FnvHashMap<Vec<u8>, u32> = FnvHashMap::default();
        if matches!(vocab_kind, VocabKind::Bpe | VocabKind::RawSpmBpe) {
            match inp.merges {
                None => {
                    if pre_kind != PreKind::KimiK2 {
                        return Err(
                            "GGUF missing or invalid 'tokenizer.ggml.merges' string array for BPE"
                                .into(),
                        );
                    }
                }
                Some(merges) => {
                    merge_ranks.reserve(merges.len() * 2 + 16);
                    for (r, m) in merges.into_iter().enumerate() {
                        merge_ranks.entry(m).or_insert(r as u32);
                    }
                }
            }
        }

        let token_types: Vec<u8> = if inp.has_token_types {
            if inp.token_types_elem_type != K_GGUF_I32 || inp.token_types.len() < n_vocab {
                return Err(
                    "invalid 'tokenizer.ggml.token_type' type or length < vocab_size".into(),
                );
            }
            inp.token_types[..n_vocab]
                .iter()
                .map(|&v| v as u8)
                .collect()
        } else {
            vec![TokenAttr::Normal as u8; n_vocab]
        };
        let mut token_flags = vec![0u8; n_vocab];

        let scores: Vec<f32> = if inp.has_scores {
            if (inp.scores_elem_type != K_GGUF_F32 && inp.scores_elem_type != K_GGUF_I32)
                || inp.scores.len() < n_vocab
            {
                return Err("invalid 'tokenizer.ggml.scores' type or length < vocab_size".into());
            }
            let sc = inp.scores[..n_vocab].to_vec();
            if sc.iter().any(|s| !s.is_finite()) {
                return Err("non-finite value in 'tokenizer.ggml.scores'".into());
            }
            sc
        } else if matches!(
            vocab_kind,
            VocabKind::Spm | VocabKind::Ugm | VocabKind::Plamo2
        ) {
            return Err(
                "GGUF missing required 'tokenizer.ggml.scores' for SentencePiece/UGM/PLaMo2".into(),
            );
        } else {
            Vec::new()
        };

        if vocab_kind == VocabKind::Ugm
            && inp.has_charsmap
            && inp.charsmap_elem_type != K_GGUF_U8
            && inp.charsmap_elem_type != K_GGUF_I8
        {
            return Err("invalid type for 'tokenizer.ggml.precompiled_charsmap'".into());
        }

        let mut token_to_id: FnvHashMap<Vec<u8>, i32> = FnvHashMap::default();
        token_to_id.reserve(n_vocab * 2 + 16);
        for (i, tok) in id_to_token.iter_mut().enumerate() {
            if tok.is_empty() {
                *tok = format!("[EMPTY_{i}]").into_bytes();
            }
            if token_to_id.contains_key(tok.as_slice()) {
                return Err(format!(
                    "duplicate token in 'tokenizer.ggml.tokens': '{}'",
                    String::from_utf8_lossy(tok)
                ));
            }
            token_to_id.insert(tok.clone(), i as i32);
        }

        if let Some(b) = inp.add_space_prefix {
            add_space_prefix = b;
        }
        if let Some(b) = inp.remove_extra_whitespaces {
            remove_extra_whitespaces = b;
        }
        if let Some(b) = inp.clean_spaces {
            clean_spaces = b;
        }
        if let Some(b) = inp.escape_whitespaces {
            escape_whitespaces = b;
        }
        if let Some(b) = inp.treat_ws_as_suffix {
            treat_ws_as_suffix = b;
        }
        if let Some(b) = inp.add_bos_token {
            add_bos_token = b;
        }
        if let Some(b) = inp.add_eos_token {
            add_eos_token = b;
        }
        let normalizer_nfc = inp.normalizer_nfc.unwrap_or(false);
        if pre_kind == PreKind::Gemma4 && !add_bos_token {
            add_bos_token = true;
        }

        if let Some(sp) = inp.metaspace_prepend_scheme {
            metaspace_prepend = match sp {
                b"never" => MetaspacePrepend::Never,
                b"first" => MetaspacePrepend::First,
                b"always" => MetaspacePrepend::Always,
                other => {
                    return Err(format!(
                        "unknown tokenizer.ggml.metaspace_prepend_scheme '{}'",
                        String::from_utf8_lossy(other)
                    ));
                }
            };
        }

        let read_special = |opt: Option<i64>, target: &mut i32| -> Result<(), String> {
            if *target >= 0 && (*target as usize) >= n_vocab {
                *target = -1;
            }
            if let Some(v) = opt {
                if v < 0 || (v as u64) >= n_vocab as u64 {
                    return Err("special token ID out of vocab bounds".into());
                }
                *target = v as i32;
            }
            Ok(())
        };
        read_special(inp.bos_token_id, &mut bos_token_id)?;
        read_special(inp.eos_token_id, &mut eos_token_id)?;
        read_special(inp.eot_token_id, &mut eot_token_id)?;
        read_special(inp.eom_token_id, &mut eom_token_id)?;
        read_special(inp.unk_token_id, &mut unk_token_id)?;
        read_special(inp.pad_token_id, &mut pad_token_id)?;

        let mut eog_ids: FnvHashSet<i32> = FnvHashSet::default();
        let mark_control = |id: i32, flags: &mut [u8]| {
            if id >= 0
                && (id as usize) < n_vocab
                && token_types[id as usize] != TokenAttr::Control as u8
            {
                flags[id as usize] |= K_FLAG_CONTROL_OVERRIDE;
            }
        };
        let is_ctrl_at = |id: usize, flags: &[u8]| -> bool {
            if (flags[id] & (K_FLAG_NORMAL_OVERRIDE | K_FLAG_USER_DEF_OVERRIDE)) != 0 {
                return false;
            }
            token_types[id] == TokenAttr::Control as u8
                || (flags[id] & K_FLAG_CONTROL_OVERRIDE) != 0
        };

        for (i, text) in id_to_token.iter().enumerate().rev() {
            let id = i as i32;
            let bytes = text.as_slice();
            if eot_token_id < 0 && is_auto_eot_marker(bytes) {
                eot_token_id = id;
                mark_control(id, &mut token_flags);
            }
            if eom_token_id < 0 && bytes == b"<|eom_id|>" {
                eom_token_id = id;
                mark_control(id, &mut token_flags);
            }
            if is_fim_control_marker(bytes) {
                mark_control(id, &mut token_flags);
            }
            if is_auto_eog_marker(bytes) {
                eog_ids.insert(id);
                mark_control(id, &mut token_flags);
            }
            if matches!(
                bytes,
                b"<|channel|>" | b"<|message|>" | b"<|start|>" | b"<|constrain|>"
            ) {
                token_flags[i] &= !K_FLAG_CONTROL_OVERRIDE;
                token_flags[i] |= K_FLAG_USER_DEF_OVERRIDE;
            }
            if is_ctrl_at(i, &token_flags) && bytes.windows(6).any(|w| w == b"unused") {
                token_flags[i] |= K_FLAG_UNUSED_OVERRIDE;
            }
        }
        for id in [eos_token_id, eot_token_id, eom_token_id] {
            if id >= 0 && (id as usize) < n_vocab {
                eog_ids.insert(id);
            }
        }

        if let Some(&end_id) = token_to_id.get(&b"<|end|>"[..]) {
            let has_ret_call = token_to_id.contains_key(&b"<|return|>"[..])
                && token_to_id.contains_key(&b"<|call|>"[..]);
            let has_calls_flush = token_to_id.contains_key(&b"<|calls|>"[..])
                && token_to_id.contains_key(&b"<|flush|>"[..]);
            if has_ret_call || has_calls_flush {
                eog_ids.remove(&end_id);
                token_flags[end_id as usize] &= !K_FLAG_CONTROL_OVERRIDE;
                token_flags[end_id as usize] |= K_FLAG_USER_DEF_OVERRIDE;
            }
        }
        if let Some(&s_id) = token_to_id.get(&b"</s>"[..]) {
            if token_to_id.contains_key(&b"<|tool_response>"[..])
                || token_to_id.contains_key(&b"<|plamo:eos|>"[..])
                || token_to_id.contains_key(&b"<rfl:parameter name=\""[..])
            {
                eog_ids.remove(&s_id);
                token_flags[s_id as usize] &= !K_FLAG_CONTROL_OVERRIDE;
                token_flags[s_id as usize] |= K_FLAG_NORMAL_OVERRIDE;
            }
        }

        let mut special_ids_sorted = Vec::new();
        for i in 0..n_vocab {
            let is_ctrl = is_ctrl_at(i, &token_flags);
            let is_ud = is_effective_type(token_types[i], token_flags[i], TokenAttr::UserDefined);
            let is_unk = token_types[i] == TokenAttr::Unknown as u8;
            if is_ctrl || is_ud || is_unk {
                special_ids_sorted.push(i as i32);
            }
        }
        special_ids_sorted.sort_by(|&a, &b| {
            let la = id_to_token[a as usize].len();
            let lb = id_to_token[b as usize].len();
            lb.cmp(&la).then_with(|| a.cmp(&b))
        });

        let gname_lower: Vec<u8> = inp
            .general_name
            .iter()
            .map(|b| b.to_ascii_lowercase())
            .collect();
        if gname_lower.windows(5).any(|w| w == b"phi-3")
            || gname_lower.windows(4).any(|w| w == b"phi3")
        {
            for &sid in &special_ids_sorted {
                token_flags[sid as usize] |= K_FLAG_RSTRIP;
            }
            if let Some(&id) = token_to_id.get(&b"</s>"[..]) {
                token_flags[id as usize] |= K_FLAG_RSTRIP;
            }
            for keep in [&b"<unk>"[..], &b"<s>"[..], &b"<|endoftext|>"[..]] {
                if let Some(&id) = token_to_id.get(keep) {
                    token_flags[id as usize] &= !K_FLAG_RSTRIP;
                }
            }
        }

        let ugm = if vocab_kind == VocabKind::Ugm {
            if normalizer_nfc {
                return Err(
                    "UGM NFC normalization is not yet supported in native tokenizer".into(),
                );
            }
            Some(UgmModel::build(
                &id_to_token,
                &token_types,
                &token_flags,
                &scores,
                inp.precompiled_charsmap.to_vec(),
            )?)
        } else {
            None
        };
        let plamo2 = if vocab_kind == VocabKind::Plamo2 {
            let pre_seg = inp.tokenizer_model == b"plamo3";
            Some(Plamo2Model::build(
                &id_to_token,
                &token_types,
                &scores,
                pre_seg,
            )?)
        } else {
            None
        };

        Ok(Self {
            vocab_kind,
            pre_kind,
            metaspace_prepend,
            tokenizer_model: inp.tokenizer_model.to_vec(),
            pre_type,
            chat_template: inp.chat_template.to_vec(),
            id_to_token,
            token_types,
            token_flags,
            scores,
            token_to_id,
            merge_ranks,
            special_ids_sorted,
            eog_ids,
            ugm,
            plamo2,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            eot_token_id,
            eom_token_id,
            pad_token_id,
            add_bos_token,
            add_eos_token,
            add_space_prefix,
            escape_whitespaces,
            remove_extra_whitespaces,
            treat_ws_as_suffix,
            ignore_merges,
            clean_spaces,
            raw_utf8_bpe,
            normalizer_nfc,
            byte_tables: ByteTables::new(),
        })
    }
}
