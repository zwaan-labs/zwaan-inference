//! Canonical zero-dependency native tokenizer (`gpt2`, `gemma4`, `llama` SPM, `t5` UGM, `plamo2`/`plamo3`).

pub mod bpe;
pub mod ffi;
pub mod load;
pub mod plamo2;
pub mod pretok;
pub mod pretok_scanners;
pub mod spm;
pub mod ugm;
pub mod unicode_tables;

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use crate::chat_template::{
    apply_clean_spaces_inplace, is_ascii_space_c, render_chat_template, ChatMessage,
};
use bpe::{bpe_encode_word, BpeScratch, ByteTables};
use plamo2::Plamo2Model;
use pretok::{
    decode_utf8_with_offsets, pretokenize_family_cb, MetaspacePrepend, PreKind, ESCAPED_SPACE,
};
use spm::spm_encode_fragment;
use ugm::{ugm_encode_fragment, UgmModel, UgmNormalizeOpts};

#[derive(Default)]
pub struct FnvHasher(u64);

impl Hasher for FnvHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 {
            0xcbf29ce484222325u64
        } else {
            self.0
        };
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3u64);
        }
        self.0 = h;
    }

    #[inline]
    fn finish(&self) -> u64 {
        if self.0 == 0 {
            0xcbf29ce484222325u64
        } else {
            self.0
        }
    }
}

#[inline]
fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let first = *needle.first()?;
    let nlen = needle.len();
    if nlen > hay.len() {
        return None;
    }
    let end = hay.len() - nlen + 1;
    let mut off = 0usize;
    while off < end {
        let rel = hay[off..end].iter().position(|&b| b == first)?;
        let pos = off + rel;
        if nlen == 1 || &hay[pos..pos + nlen] == needle {
            return Some(pos);
        }
        off = pos + 1;
    }
    None
}

pub type FnvHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FnvHasher>>;
pub type FnvHashSet<K> = HashSet<K, BuildHasherDefault<FnvHasher>>;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenAttr {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VocabKind {
    Bpe,
    RawSpmBpe,
    Spm,
    Ugm,
    Plamo2,
}

pub const K_FLAG_CONTROL_OVERRIDE: u8 = 1 << 0;
pub const K_FLAG_LSTRIP: u8 = 1 << 1;
pub const K_FLAG_RSTRIP: u8 = 1 << 2;
pub const K_FLAG_UNUSED_OVERRIDE: u8 = 1 << 3;
pub const K_FLAG_USER_DEF_OVERRIDE: u8 = 1 << 4;
pub const K_FLAG_NORMAL_OVERRIDE: u8 = 1 << 5;

pub const K_GGUF_U8: u32 = 0;
pub const K_GGUF_I8: u32 = 1;
pub const K_GGUF_I32: u32 = 5;
pub const K_GGUF_F32: u32 = 6;

// Bitmask flags returned by `zwaan_ec_tok_token_flags`.
pub const TOK_FLAG_EOG: u8 = 1 << 0;
pub const TOK_FLAG_CONTROL: u8 = 1 << 1;
pub const TOK_FLAG_SPECIAL: u8 = 1 << 2;
pub const TOK_FLAG_USER_DEFINED: u8 = 1 << 3;
pub const TOK_FLAG_BYTE: u8 = 1 << 4;
pub const TOK_FLAG_UNUSED: u8 = 1 << 5;

#[inline]
pub fn is_effective_type(tt: u8, fl: u8, target: TokenAttr) -> bool {
    match target {
        TokenAttr::Control => tt == TokenAttr::Control as u8 || (fl & K_FLAG_CONTROL_OVERRIDE) != 0,
        TokenAttr::UserDefined => {
            if (fl & K_FLAG_USER_DEF_OVERRIDE) != 0 {
                return true;
            }
            if (fl & K_FLAG_NORMAL_OVERRIDE) != 0 {
                return false;
            }
            tt == TokenAttr::UserDefined as u8
        }
        TokenAttr::Unused => tt == TokenAttr::Unused as u8 || (fl & K_FLAG_UNUSED_OVERRIDE) != 0,
        TokenAttr::Normal => {
            if (fl & K_FLAG_NORMAL_OVERRIDE) != 0 {
                return true;
            }
            if (fl & K_FLAG_USER_DEF_OVERRIDE) != 0 {
                return false;
            }
            tt == TokenAttr::Normal as u8
        }
        _ => tt == target as u8,
    }
}

#[inline]
fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'A'..=b'F' => Some(b - b'A' + 10),
        b'a'..=b'f' => Some(b - b'a' + 10),
        _ => None,
    }
}

#[inline]
pub fn parse_byte_hex_token(s: &[u8]) -> Option<u8> {
    if s.len() != 6 || s[0] != b'<' || s[1] != b'0' || s[2] != b'x' || s[5] != b'>' {
        return None;
    }
    Some((hex_nibble(s[3])? << 4) | hex_nibble(s[4])?)
}

fn replace_all(input: &[u8], from: &[u8], to: &[u8]) -> Vec<u8> {
    if from.is_empty() || input.is_empty() {
        return input.to_vec();
    }
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0usize;
    while i + from.len() <= input.len() {
        if &input[i..i + from.len()] == from {
            out.extend_from_slice(to);
            i += from.len();
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    out.extend_from_slice(&input[i..]);
    out
}

pub struct TokenizerLoadInput<'a> {
    pub tokenizer_model: &'a [u8],
    pub pre_hint: &'a [u8],
    pub chat_template: &'a [u8],
    pub general_name: &'a [u8],
    pub tokens: Vec<Vec<u8>>,
    pub merges: Option<Vec<Vec<u8>>>,
    pub has_scores: bool,
    pub scores_elem_type: u32,
    pub scores: &'a [f32],
    pub has_token_types: bool,
    pub token_types_elem_type: u32,
    pub token_types: &'a [i32],
    pub has_charsmap: bool,
    pub charsmap_elem_type: u32,
    pub precompiled_charsmap: &'a [u8],
    pub add_space_prefix: Option<bool>,
    pub remove_extra_whitespaces: Option<bool>,
    pub clean_spaces: Option<bool>,
    pub escape_whitespaces: Option<bool>,
    pub treat_ws_as_suffix: Option<bool>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    pub normalizer_nfc: Option<bool>,
    pub metaspace_prepend_scheme: Option<&'a [u8]>,
    pub bos_token_id: Option<i64>,
    pub eos_token_id: Option<i64>,
    pub eot_token_id: Option<i64>,
    pub eom_token_id: Option<i64>,
    pub unk_token_id: Option<i64>,
    pub pad_token_id: Option<i64>,
}

pub struct Tokenizer {
    vocab_kind: VocabKind,
    pre_kind: PreKind,
    metaspace_prepend: MetaspacePrepend,
    tokenizer_model: Vec<u8>,
    pre_type: Vec<u8>,
    chat_template: Vec<u8>,
    id_to_token: Vec<Vec<u8>>,
    token_types: Vec<u8>,
    token_flags: Vec<u8>,
    scores: Vec<f32>,
    token_to_id: FnvHashMap<Vec<u8>, i32>,
    merge_ranks: FnvHashMap<Vec<u8>, u32>,
    special_ids_sorted: Vec<i32>,
    eog_ids: FnvHashSet<i32>,
    ugm: Option<UgmModel>,
    plamo2: Option<Plamo2Model>,
    bos_token_id: i32,
    eos_token_id: i32,
    unk_token_id: i32,
    eot_token_id: i32,
    eom_token_id: i32,
    pad_token_id: i32,
    add_bos_token: bool,
    add_eos_token: bool,
    add_space_prefix: bool,
    escape_whitespaces: bool,
    remove_extra_whitespaces: bool,
    treat_ws_as_suffix: bool,
    ignore_merges: bool,
    clean_spaces: bool,
    raw_utf8_bpe: bool,
    normalizer_nfc: bool,
    byte_tables: ByteTables,
}

impl Tokenizer {
    pub fn vocab_size(&self) -> i32 {
        self.id_to_token.len() as i32
    }
    pub fn bos_token(&self) -> i32 {
        self.bos_token_id
    }
    pub fn eos_token(&self) -> i32 {
        self.eos_token_id
    }
    pub fn unk_token(&self) -> i32 {
        self.unk_token_id
    }
    pub fn eot_token(&self) -> i32 {
        self.eot_token_id
    }
    pub fn eom_token(&self) -> i32 {
        self.eom_token_id
    }
    pub fn pad_token(&self) -> i32 {
        self.pad_token_id
    }
    pub fn add_bos_default(&self) -> bool {
        self.add_bos_token
    }
    pub fn add_eos_default(&self) -> bool {
        self.add_eos_token
    }
    pub fn has_chat_template(&self) -> bool {
        !self.chat_template.is_empty()
    }
    pub fn tokenizer_model(&self) -> &[u8] {
        &self.tokenizer_model
    }
    pub fn pre_type(&self) -> &[u8] {
        &self.pre_type
    }
    pub fn chat_template(&self) -> &[u8] {
        &self.chat_template
    }
    pub fn find_token(&self, text: &[u8]) -> i32 {
        self.token_to_id.get(text).copied().unwrap_or(-1)
    }
    pub fn is_eog(&self, id: i32) -> bool {
        self.eog_ids.contains(&id)
    }
    pub fn is_control(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.token_types.len() {
            return false;
        }
        let i = id as usize;
        if (self.token_flags[i] & (K_FLAG_NORMAL_OVERRIDE | K_FLAG_USER_DEF_OVERRIDE)) != 0 {
            return false;
        }
        self.token_types[i] == TokenAttr::Control as u8
            || (self.token_flags[i] & K_FLAG_CONTROL_OVERRIDE) != 0
    }
    pub fn is_unknown(&self, id: i32) -> bool {
        id >= 0
            && (id as usize) < self.token_types.len()
            && self.token_types[id as usize] == TokenAttr::Unknown as u8
    }
    pub fn is_user_defined(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.token_types.len() {
            return false;
        }
        is_effective_type(
            self.token_types[id as usize],
            self.token_flags[id as usize],
            TokenAttr::UserDefined,
        )
    }
    pub fn is_byte(&self, id: i32) -> bool {
        id >= 0
            && (id as usize) < self.token_types.len()
            && self.token_types[id as usize] == TokenAttr::Byte as u8
    }
    pub fn is_unused(&self, id: i32) -> bool {
        if id < 0 || (id as usize) >= self.token_types.len() {
            return false;
        }
        is_effective_type(
            self.token_types[id as usize],
            self.token_flags[id as usize],
            TokenAttr::Unused,
        )
    }
    pub fn is_special(&self, id: i32) -> bool {
        self.is_control(id) || self.is_unknown(id) || self.is_unused(id)
    }
    pub fn token_flag_bits(&self, id: i32) -> u8 {
        let mut bits = 0u8;
        if self.is_eog(id) {
            bits |= TOK_FLAG_EOG;
        }
        if self.is_control(id) {
            bits |= TOK_FLAG_CONTROL;
        }
        if self.is_special(id) {
            bits |= TOK_FLAG_SPECIAL;
        }
        if self.is_user_defined(id) {
            bits |= TOK_FLAG_USER_DEFINED;
        }
        if self.is_byte(id) {
            bits |= TOK_FLAG_BYTE;
        }
        if self.is_unused(id) {
            bits |= TOK_FLAG_UNUSED;
        }
        bits
    }

    pub fn encode(&self, text: &[u8], add_special: bool, parse_special: bool) -> Vec<i32> {
        let mut out = Vec::new();
        if add_special && self.add_bos_token && self.bos_token_id >= 0 {
            out.push(self.bos_token_id);
        }
        if text.is_empty() {
            if add_special && self.add_eos_token && self.eos_token_id >= 0 {
                out.push(self.eos_token_id);
            }
            return out;
        }

        #[derive(Clone, Copy)]
        struct Frag {
            is_token: bool,
            id: i32,
            off: usize,
            len: usize,
        }
        let mut frags = vec![Frag {
            is_token: false,
            id: -1,
            off: 0,
            len: text.len(),
        }];
        let mut next_frags = Vec::new();
        for &sid in &self.special_ids_sorted {
            if !parse_special && (self.is_control(sid) || self.is_unknown(sid)) {
                continue;
            }
            let needle = self.id_to_token[sid as usize].as_slice();
            if needle.is_empty() {
                continue;
            }
            let flags = self.token_flags[sid as usize];
            let mut changed = false;
            next_frags.clear();
            for &f in &frags {
                if f.is_token || f.len < needle.len() {
                    next_frags.push(f);
                    continue;
                }
                let mut off = f.off;
                let end = f.off + f.len;
                let Some(mut rel) = find_subslice(&text[off..end], needle) else {
                    next_frags.push(f);
                    continue;
                };
                changed = true;
                loop {
                    let match_pos = off + rel;
                    if match_pos > off {
                        let mut llen = match_pos - off;
                        if (flags & K_FLAG_LSTRIP) != 0 {
                            while llen > 0 && is_ascii_space_c(text[off + llen - 1]) {
                                llen -= 1;
                            }
                        }
                        if llen > 0 {
                            next_frags.push(Frag {
                                is_token: false,
                                id: -1,
                                off,
                                len: llen,
                            });
                        }
                    }
                    next_frags.push(Frag {
                        is_token: true,
                        id: sid,
                        off: 0,
                        len: 0,
                    });
                    let mut roff = match_pos + needle.len();
                    if roff >= end {
                        break;
                    }
                    if (flags & K_FLAG_RSTRIP) != 0 {
                        while roff < end && is_ascii_space_c(text[roff]) {
                            roff += 1;
                        }
                    }
                    off = roff;
                    if off >= end || end - off < needle.len() {
                        if off < end {
                            next_frags.push(Frag {
                                is_token: false,
                                id: -1,
                                off,
                                len: end - off,
                            });
                        }
                        break;
                    }
                    if let Some(nr) = find_subslice(&text[off..end], needle) {
                        rel = nr;
                    } else {
                        next_frags.push(Frag {
                            is_token: false,
                            id: -1,
                            off,
                            len: end - off,
                        });
                        break;
                    }
                }
            }
            if changed {
                std::mem::swap(&mut frags, &mut next_frags);
            }
        }

        let prepend_first = self.metaspace_prepend == MetaspacePrepend::First;
        let prepend_always = self.metaspace_prepend == MetaspacePrepend::Always;
        let mut spm_prepend = self.add_space_prefix;

        for (fi, &f) in frags.iter().enumerate() {
            if f.is_token {
                out.push(f.id);
                if self.vocab_kind == VocabKind::Spm {
                    spm_prepend = self.add_space_prefix && !prepend_first;
                }
                continue;
            }
            let raw_frag = &text[f.off..f.off + f.len];
            match self.vocab_kind {
                VocabKind::Spm => {
                    let mut frag = if self.escape_whitespaces {
                        replace_all(raw_frag, b" ", ESCAPED_SPACE)
                    } else {
                        raw_frag.to_vec()
                    };
                    if spm_prepend && (!prepend_first || !frag.starts_with(ESCAPED_SPACE)) {
                        let mut prefixed = Vec::with_capacity(frag.len() + ESCAPED_SPACE.len());
                        prefixed.extend_from_slice(ESCAPED_SPACE);
                        prefixed.extend_from_slice(&frag);
                        frag = prefixed;
                    }
                    spm_encode_fragment(&frag, &self.token_to_id, &self.scores, &mut out);
                    spm_prepend = false;
                }
                VocabKind::Ugm => {
                    if let Some(ugm) = &self.ugm {
                        let opts = UgmNormalizeOpts {
                            add_space_prefix: self.add_space_prefix,
                            escape_whitespaces: self.escape_whitespaces,
                            remove_extra_whitespaces: self.remove_extra_whitespaces,
                            treat_ws_as_suffix: self.treat_ws_as_suffix,
                            nfc: self.normalizer_nfc,
                        };
                        let _ = ugm_encode_fragment(
                            ugm,
                            raw_frag,
                            self.unk_token_id,
                            &self.scores,
                            &self.token_types,
                            &self.token_flags,
                            &opts,
                            &mut out,
                        );
                    }
                }
                VocabKind::Plamo2 => {
                    if let Some(p2) = &self.plamo2 {
                        p2.encode_fragment(raw_frag, &mut out);
                    }
                }
                VocabKind::Bpe | VocabKind::RawSpmBpe => {
                    let mut frag_owned;
                    let frag: &[u8] = if self.escape_whitespaces || (prepend_first && fi == 0) {
                        frag_owned = if self.escape_whitespaces {
                            replace_all(raw_frag, b" ", ESCAPED_SPACE)
                        } else {
                            raw_frag.to_vec()
                        };
                        if prepend_first && fi == 0 && !frag_owned.starts_with(ESCAPED_SPACE) {
                            let mut prefixed =
                                Vec::with_capacity(frag_owned.len() + ESCAPED_SPACE.len());
                            prefixed.extend_from_slice(ESCAPED_SPACE);
                            prefixed.extend_from_slice(&frag_owned);
                            frag_owned = prefixed;
                        }
                        &frag_owned
                    } else {
                        raw_frag
                    };

                    let mut bpe_scratch = BpeScratch::default();
                    if prepend_always {
                        let mut words = Vec::new();
                        pretokenize_family_cb(self.pre_kind, frag, false, |w| {
                            if w.iter().all(|&b| b == b'\n') {
                                words.push(w.to_vec());
                                return;
                            }
                            let mut ww = if w.starts_with(ESCAPED_SPACE) {
                                w.to_vec()
                            } else {
                                let mut p = Vec::with_capacity(w.len() + ESCAPED_SPACE.len());
                                p.extend_from_slice(ESCAPED_SPACE);
                                p.extend_from_slice(w);
                                p
                            };
                            let mut st = 0usize;
                            while st < ww.len() {
                                let en = ww[st + ESCAPED_SPACE.len().min(ww.len() - st)..]
                                    .windows(ESCAPED_SPACE.len())
                                    .position(|x| x == ESCAPED_SPACE)
                                    .map_or(ww.len(), |r| st + ESCAPED_SPACE.len() + r);
                                words.push(ww[st..en].to_vec());
                                st = en;
                            }
                            ww.clear();
                        });
                        for w in &words {
                            bpe_encode_word(
                                w,
                                self.raw_utf8_bpe,
                                self.ignore_merges,
                                self.pre_kind,
                                &self.byte_tables,
                                &self.token_to_id,
                                &self.merge_ranks,
                                &mut bpe_scratch,
                                &mut out,
                            );
                        }
                    } else {
                        pretokenize_family_cb(self.pre_kind, frag, false, |w| {
                            bpe_encode_word(
                                w,
                                self.raw_utf8_bpe,
                                self.ignore_merges,
                                self.pre_kind,
                                &self.byte_tables,
                                &self.token_to_id,
                                &self.merge_ranks,
                                &mut bpe_scratch,
                                &mut out,
                            );
                        });
                    }
                }
            }
        }

        if add_special && self.add_eos_token && self.eos_token_id >= 0 {
            out.push(self.eos_token_id);
        }
        out
    }

    fn token_to_piece_lstrip(&self, token_id: i32, lstrip: i32, special: bool) -> Vec<u8> {
        if token_id < 0 || (token_id as usize) >= self.id_to_token.len() {
            return Vec::new();
        }
        if !special && (self.is_control(token_id) || self.is_unknown(token_id)) {
            return Vec::new();
        }
        if self.is_unused(token_id) {
            return Vec::new();
        }
        let raw = &self.id_to_token[token_id as usize];
        let mut out = if self.is_control(token_id)
            || self.is_unknown(token_id)
            || self.is_user_defined(token_id)
        {
            raw.clone()
        } else if self.is_byte(token_id) {
            parse_byte_hex_token(raw).map_or_else(Vec::new, |b| vec![b])
        } else if self.vocab_kind == VocabKind::Plamo2 {
            raw.clone()
        } else if matches!(self.vocab_kind, VocabKind::Spm | VocabKind::Ugm)
            || self.escape_whitespaces
        {
            replace_all(raw, ESCAPED_SPACE, b" ")
        } else {
            let mut cpts = Vec::new();
            let mut offs = Vec::new();
            decode_utf8_with_offsets(raw, &mut cpts, &mut offs);
            let mut buf = Vec::with_capacity(raw.len());
            for (i, &cp) in cpts.iter().enumerate() {
                if (cp as usize) < self.byte_tables.gpt2_cp_to_byte.len()
                    && self.byte_tables.gpt2_cp_to_byte[cp as usize] >= 0
                {
                    buf.push(self.byte_tables.gpt2_cp_to_byte[cp as usize] as u8);
                } else {
                    buf.extend_from_slice(&raw[offs[i]..offs[i + 1]]);
                }
            }
            buf
        };
        let mut skip = 0usize;
        while (skip as i32) < lstrip && skip < out.len() && out[skip] == b' ' {
            skip += 1;
        }
        if skip > 0 {
            out.drain(..skip);
        }
        out
    }

    pub fn token_to_piece(&self, token_id: i32, special: bool) -> Vec<u8> {
        self.token_to_piece_lstrip(token_id, 0, special)
    }

    pub fn decode(&self, tokens: &[i32], remove_special: bool, unparse_special: bool) -> Vec<u8> {
        if tokens.is_empty() {
            return Vec::new();
        }
        let mut remove_space = self.add_space_prefix;
        let mut start = 0usize;
        let mut end = tokens.len();
        if remove_special && self.add_bos_token && start < end && tokens[start] == self.bos_token_id
        {
            remove_space = false;
            start += 1;
        }
        if remove_special
            && self.add_eos_token
            && start < end
            && tokens[end - 1] == self.eos_token_id
        {
            end -= 1;
        }
        let mut remove_first_space = matches!(
            self.vocab_kind,
            VocabKind::Bpe | VocabKind::RawSpmBpe | VocabKind::Spm
        ) && self.metaspace_prepend == MetaspacePrepend::First;
        let mut out = Vec::with_capacity((end - start) * 4);
        for &id in &tokens[start..end] {
            let lstrip = i32::from(remove_space || remove_first_space);
            out.extend_from_slice(&self.token_to_piece_lstrip(id, lstrip, unparse_special));
            remove_space = false;
            if unparse_special || !(self.is_control(id) || self.is_unknown(id)) {
                remove_first_space = false;
            }
        }
        if self.clean_spaces {
            apply_clean_spaces_inplace(&mut out);
        }
        out
    }

    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage<'_>],
        add_assistant: bool,
        tmpl_override: &[u8],
    ) -> Result<Vec<u8>, String> {
        let eos_s: &[u8] =
            if self.eos_token_id >= 0 && (self.eos_token_id as usize) < self.id_to_token.len() {
                &self.id_to_token[self.eos_token_id as usize]
            } else {
                &[]
            };
        render_chat_template(
            &self.chat_template,
            tmpl_override,
            eos_s,
            messages,
            add_assistant,
        )
    }
}
