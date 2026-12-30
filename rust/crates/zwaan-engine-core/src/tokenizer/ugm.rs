//! SentencePiece Unigram (`tokenizer.ggml.model == "t5"`) Viterbi DP + XCDA charsmap.

use super::pretok::{utf8_char_len, ESCAPED_SPACE};
use super::{is_effective_type, TokenAttr};

#[derive(Default)]
struct TrieNode {
    has_value: bool,
    value: i32,
    children: Vec<(u8, u32)>,
}

struct ByteTrie {
    nodes: Vec<TrieNode>,
}

impl ByteTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
        }
    }

    fn insert(&mut self, key: &[u8], val: i32) {
        let mut cur = 0usize;
        for &b in key {
            let next = match self.nodes[cur]
                .children
                .binary_search_by_key(&b, |&(k, _)| k)
            {
                Ok(pos) => self.nodes[cur].children[pos].1 as usize,
                Err(pos) => {
                    let id = self.nodes.len() as u32;
                    self.nodes.push(TrieNode::default());
                    self.nodes[cur].children.insert(pos, (b, id));
                    id as usize
                }
            };
            cur = next;
        }
        self.nodes[cur].has_value = true;
        self.nodes[cur].value = val;
    }

    #[inline]
    fn step(&self, node: usize, b: u8) -> Option<usize> {
        let ch = &self.nodes[node].children;
        if ch.len() <= 8 {
            for &(k, id) in ch {
                if k == b {
                    return Some(id as usize);
                }
                if k > b {
                    return None;
                }
            }
            None
        } else {
            ch.binary_search_by_key(&b, |&(k, _)| k)
                .ok()
                .map(|pos| ch[pos].1 as usize)
        }
    }

    fn longest_prefix_len(&self, key: &[u8]) -> usize {
        let mut cur = 0usize;
        let mut offset = 0usize;
        while offset < key.len() {
            let Some(next) = self.step(cur, key[offset]) else {
                break;
            };
            cur = next;
            offset += 1;
        }
        offset
    }
}

struct XcdaView<'a> {
    base: &'a [u8],
    entry_count: usize,
}

impl<'a> XcdaView<'a> {
    #[inline]
    fn node(&self, idx: usize) -> Option<u32> {
        if idx >= self.entry_count {
            return None;
        }
        let off = idx * 4;
        Some(u32::from_le_bytes([
            self.base[off],
            self.base[off + 1],
            self.base[off + 2],
            self.base[off + 3],
        ]))
    }
    #[inline]
    fn get_base(&self, idx: usize) -> Option<u32> {
        let p = self.node(idx)?;
        Some((p >> 10) << ((p & (1u32 << 9)) >> 6))
    }
    #[inline]
    fn get_lcheck(&self, idx: usize) -> Option<u32> {
        Some(self.node(idx)? & ((1u32 << 31) | 0xFF))
    }
    #[inline]
    fn get_leaf(&self, idx: usize) -> Option<bool> {
        Some(((self.node(idx)? >> 8) & 1) != 0)
    }
    #[inline]
    fn get_value(&self, idx: usize) -> Option<u32> {
        Some(self.node(idx)? & ((1u32 << 31) - 1))
    }
}

pub struct UgmModel {
    charsmap_buf: Vec<u8>,
    xcda_end: usize,
    xcda_entry_count: usize,
    repl_start: usize,
    token_matcher: ByteTrie,
    user_defined_matcher: ByteTrie,
    unknown_token_score: f32,
}

pub struct UgmNormalizeOpts {
    pub add_space_prefix: bool,
    pub escape_whitespaces: bool,
    pub remove_extra_whitespaces: bool,
    pub treat_ws_as_suffix: bool,
    pub nfc: bool,
}

impl UgmModel {
    pub fn build(
        id_to_token: &[Vec<u8>],
        token_types: &[u8],
        token_flags: &[u8],
        scores: &[f32],
        precompiled_charsmap: Vec<u8>,
    ) -> Result<Self, String> {
        let mut xcda_end = 0usize;
        let mut xcda_entry_count = 0usize;
        let mut repl_start = 0usize;
        if !precompiled_charsmap.is_empty() {
            if precompiled_charsmap.len() < 4 {
                return Err("UGM precompiled_charsmap too small for XCDA header".into());
            }
            let xcda_bytes = u32::from_le_bytes([
                precompiled_charsmap[0],
                precompiled_charsmap[1],
                precompiled_charsmap[2],
                precompiled_charsmap[3],
            ]) as usize;
            if !xcda_bytes.is_multiple_of(4)
                || (xcda_bytes as u64) + 4 >= precompiled_charsmap.len() as u64
            {
                return Err("UGM precompiled_charsmap XCDA size out of bounds".into());
            }
            xcda_end = 4 + xcda_bytes;
            xcda_entry_count = xcda_bytes / 4;
            repl_start = xcda_end;
        }

        let mut token_matcher = ByteTrie::new();
        let mut user_defined_matcher = ByteTrie::new();
        let mut min_score = f32::MAX;

        for (id, tok) in id_to_token.iter().enumerate() {
            let tt = token_types[id];
            let fl = token_flags[id];
            let is_norm = is_effective_type(tt, fl, TokenAttr::Normal);
            let is_ud = is_effective_type(tt, fl, TokenAttr::UserDefined);
            let is_un = is_effective_type(tt, fl, TokenAttr::Unused);
            if is_norm {
                min_score = min_score.min(scores[id]);
            }
            if is_norm || is_ud || is_un {
                token_matcher.insert(tok, id as i32);
            }
            if is_ud {
                user_defined_matcher.insert(tok, id as i32);
            }
        }
        if min_score == f32::MAX {
            min_score = 0.0;
        }
        let unknown_token_score = min_score - 10.0;

        Ok(Self {
            charsmap_buf: precompiled_charsmap,
            xcda_end,
            xcda_entry_count,
            repl_start,
            token_matcher,
            user_defined_matcher,
            unknown_token_score,
        })
    }

    fn norm_prefix<'a>(&'a self, text: &'a [u8], off: usize) -> Result<(&'a [u8], usize), String> {
        if off >= text.len() {
            return Ok((&[], 0));
        }
        let ud_len = self.user_defined_matcher.longest_prefix_len(&text[off..]);
        if ud_len > 0 {
            return Ok((&text[off..off + ud_len], ud_len));
        }
        let mut best_len = 0usize;
        let mut best_off = 0usize;
        if self.xcda_entry_count > 0 {
            let view = XcdaView {
                base: &self.charsmap_buf[4..self.xcda_end],
                entry_count: self.xcda_entry_count,
            };
            let mut node = view
                .get_base(0)
                .ok_or_else(|| "UGM XCDA root out of bounds".to_string())?
                as usize;
            for (rel, &c) in text[off..].iter().enumerate() {
                if c == 0 {
                    break;
                }
                node ^= c as usize;
                let Some(lcheck) = view.get_lcheck(node) else {
                    break;
                };
                if lcheck != u32::from(c) {
                    break;
                }
                let leaf = view
                    .get_leaf(node)
                    .ok_or_else(|| "UGM XCDA node out of bounds".to_string())?;
                let base = view
                    .get_base(node)
                    .ok_or_else(|| "UGM XCDA node out of bounds".to_string())?;
                node ^= base as usize;
                if leaf {
                    let val = view
                        .get_value(node)
                        .ok_or_else(|| "UGM XCDA leaf value out of bounds".to_string())?;
                    best_len = rel + 1;
                    best_off = val as usize;
                }
            }
        }
        if best_len > 0 {
            let repl_buf = &self.charsmap_buf[self.repl_start..];
            if best_off >= repl_buf.len() {
                return Err("UGM charsmap replacement offset out of bounds".into());
            }
            let tail = &repl_buf[best_off..];
            let nul_pos = tail
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| "UGM charsmap replacement string unterminated".to_string())?;
            return Ok((&tail[..nul_pos], best_len));
        }

        let clen = utf8_char_len(text[off]);
        if off + clen > text.len() {
            return Ok((b"\xEF\xBF\xBD", 1));
        }
        let p = &text[off..off + clen];
        let valid = match clen {
            1 => p[0] < 0x80,
            2 => p[0] >= 0xC2 && (p[1] & 0xC0) == 0x80,
            3 => {
                (p[1] & 0xC0) == 0x80
                    && (p[2] & 0xC0) == 0x80
                    && !(p[0] == 0xE0 && p[1] < 0xA0)
                    && !(p[0] == 0xED && p[1] >= 0xA0)
            }
            4 => {
                (p[1] & 0xC0) == 0x80
                    && (p[2] & 0xC0) == 0x80
                    && (p[3] & 0xC0) == 0x80
                    && !(p[0] == 0xF0 && p[1] < 0x90)
                    && !(p[0] == 0xF4 && p[1] > 0x8F)
            }
            _ => false,
        };
        if valid {
            Ok((p, clen))
        } else {
            Ok((b"\xEF\xBF\xBD", 1))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn ugm_encode_fragment(
    ugm: &UgmModel,
    text: &[u8],
    unk_id: i32,
    scores: &[f32],
    token_types: &[u8],
    token_flags: &[u8],
    opts: &UgmNormalizeOpts,
    out_ids: &mut Vec<i32>,
) -> Result<(), String> {
    if text.is_empty() {
        return Ok(());
    }
    if opts.nfc {
        return Err("UGM NFC normalization is not supported in native tokenizer".into());
    }

    let space: &[u8] = if opts.escape_whitespaces {
        ESCAPED_SPACE
    } else {
        b" "
    };
    let prepend_sp = !opts.treat_ws_as_suffix && opts.add_space_prefix;
    let append_sp = opts.treat_ws_as_suffix && opts.add_space_prefix;
    let merge_sp = opts.remove_extra_whitespaces;

    let mut norm = Vec::with_capacity(text.len() * 3 + 4);
    let mut space_prepended = false;
    let mut in_non_ws = false;
    let mut off = 0usize;
    while off < text.len() {
        let (ptr, consumed) = ugm.norm_prefix(text, off)?;
        for &b in ptr {
            if b != b' ' {
                if !in_non_ws {
                    in_non_ws = true;
                    if (prepend_sp && !space_prepended) || merge_sp {
                        norm.extend_from_slice(space);
                        space_prepended = true;
                    }
                }
                norm.push(b);
            } else {
                in_non_ws = false;
                if !merge_sp {
                    norm.extend_from_slice(space);
                }
            }
        }
        off += consumed.max(1);
    }
    if append_sp {
        norm.extend_from_slice(space);
    }
    if norm.is_empty() {
        return Ok(());
    }

    #[derive(Clone, Copy)]
    struct Best {
        token_id: i32,
        prev_off: usize,
        score_sum: f64,
    }
    let n = norm.len();
    let mut dp = vec![
        Best {
            token_id: unk_id,
            prev_off: 0,
            score_sum: -f64::MAX,
        };
        n + 1
    ];
    dp[0] = Best {
        token_id: unk_id,
        prev_off: 0,
        score_sum: 0.0,
    };

    let mut i = 0usize;
    while i < n {
        let clen = utf8_char_len(norm[i]).min(n - i);
        let mut single_cp_found = false;
        let cur_score = dp[i].score_sum;
        let mut p = i;
        let mut node_opt = ugm.token_matcher.step(0, norm[p]);
        p += 1;
        while p <= n {
            let Some(node) = node_opt else {
                break;
            };
            let tn = &ugm.token_matcher.nodes[node];
            if tn.has_value {
                if p - i == clen {
                    single_cp_found = true;
                }
                let tid = tn.value;
                let tid_u = tid as usize;
                let is_ud = is_effective_type(
                    token_types[tid_u],
                    token_flags[tid_u],
                    TokenAttr::UserDefined,
                );
                let tscore = if is_ud { 0.0 } else { f64::from(scores[tid_u]) };
                let cand = cur_score + tscore;
                if cand > dp[p].score_sum {
                    dp[p] = Best {
                        token_id: tid,
                        prev_off: i,
                        score_sum: cand,
                    };
                }
            }
            if p >= n {
                break;
            }
            node_opt = ugm.token_matcher.step(node, norm[p]);
            p += 1;
        }
        if !single_cp_found {
            let cand = cur_score + f64::from(ugm.unknown_token_score);
            if cand > dp[i + clen].score_sum {
                dp[i + clen] = Best {
                    token_id: unk_id,
                    prev_off: i,
                    score_sum: cand,
                };
            }
        }
        i += clen;
    }

    let start_sz = out_ids.len();
    let mut prev_unk = false;
    let mut pos = n;
    loop {
        let b = dp[pos];
        let is_unk = b.token_id == unk_id;
        if !(prev_unk && is_unk) && b.token_id >= 0 {
            out_ids.push(b.token_id);
        }
        if b.prev_off == 0 {
            break;
        }
        pos = b.prev_off;
        prev_unk = is_unk;
    }
    out_ids[start_sz..].reverse();
    Ok(())
}
