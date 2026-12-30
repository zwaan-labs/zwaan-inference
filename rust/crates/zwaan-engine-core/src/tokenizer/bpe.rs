//! Byte-level BPE and raw UTF-8 BPE encoder matching `zwaan_tokenizer.cpp:494-569`.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::fmt::Write as _;

use super::pretok::{utf8_char_len, PreKind};
use super::FnvHashMap;

pub struct ByteTables {
    pub byte_to_gpt2: [Vec<u8>; 256],
    pub gpt2_cp_to_byte: [i16; 512],
}

fn append_utf8(cp: u32, out: &mut Vec<u8>) {
    if cp <= 0x7F {
        out.push(cp as u8);
    } else if cp <= 0x7FF {
        out.push((0xC0 | (cp >> 6)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else if cp <= 0xFFFF {
        out.push((0xE0 | (cp >> 12)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else {
        out.push((0xF0 | (cp >> 18)) as u8);
        out.push((0x80 | ((cp >> 12) & 0x3F)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    }
}

impl ByteTables {
    pub fn new() -> Self {
        let mut gpt2_cp_to_byte = [-1i16; 512];
        let mut direct = [false; 256];
        direct[0x21..=0x7E].fill(true);
        direct[0xA1..=0xAC].fill(true);
        direct[0xAE..=0xFF].fill(true);
        let mut extra = 0x100u32;
        let byte_to_gpt2: [Vec<u8>; 256] = std::array::from_fn(|b| {
            let cp = if direct[b] {
                b as u32
            } else {
                let c = extra;
                extra += 1;
                c
            };
            let mut v = Vec::with_capacity(2);
            append_utf8(cp, &mut v);
            if (cp as usize) < gpt2_cp_to_byte.len() {
                gpt2_cp_to_byte[cp as usize] = b as i16;
            }
            v
        });
        Self {
            byte_to_gpt2,
            gpt2_cp_to_byte,
        }
    }
}

impl Default for ByteTables {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
struct Sym {
    off: usize,
    len: usize,
    prev: i32,
    next: i32,
}

#[derive(Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
struct Cand {
    rank: u32,
    left: i32,
    right: i32,
    size: usize,
}

#[derive(Default)]
pub struct BpeScratch {
    encoded_word: Vec<u8>,
    syms: Vec<Sym>,
    pq: BinaryHeap<Reverse<Cand>>,
    key_buf: Vec<u8>,
    hex_buf: String,
}

#[allow(clippy::too_many_arguments)]
pub fn bpe_encode_word(
    raw_word: &[u8],
    raw_utf8_bpe: bool,
    ignore_merges: bool,
    pre_kind: PreKind,
    byte_tables: &ByteTables,
    token_to_id: &FnvHashMap<Vec<u8>, i32>,
    merge_ranks: &FnvHashMap<Vec<u8>, u32>,
    sc: &mut BpeScratch,
    out_ids: &mut Vec<i32>,
) {
    if raw_word.is_empty() {
        return;
    }
    let word: &[u8] = if raw_utf8_bpe {
        raw_word
    } else {
        sc.encoded_word.clear();
        sc.encoded_word.reserve(raw_word.len() * 2);
        for &b in raw_word {
            sc.encoded_word
                .extend_from_slice(&byte_tables.byte_to_gpt2[b as usize]);
        }
        &sc.encoded_word
    };

    if ignore_merges {
        if let Some(&id) = token_to_id.get(word) {
            out_ids.push(id);
            return;
        }
    }
    if pre_kind == PreKind::Gemma4 && word.iter().all(|&b| b == b'\n') {
        if let Some(&id) = token_to_id.get(word) {
            out_ids.push(id);
            return;
        }
    }

    sc.syms.clear();
    let mut offs = 0usize;
    while offs < word.len() {
        let clen = utf8_char_len(word[offs]).min(word.len() - offs);
        let idx = sc.syms.len() as i32;
        sc.syms.push(Sym {
            off: offs,
            len: clen,
            prev: idx - 1,
            next: if offs + clen == word.len() {
                -1
            } else {
                idx + 1
            },
        });
        offs += clen;
    }

    if sc.syms.len() > 1 {
        sc.pq.clear();
        let syms = &mut sc.syms;
        let pq = &mut sc.pq;
        let key_buf = &mut sc.key_buf;
        let mut try_push = |l: i32, r: i32, syms: &[Sym], pq: &mut BinaryHeap<Reverse<Cand>>| {
            if l < 0 || r < 0 {
                return;
            }
            let ls = syms[l as usize];
            let rs = syms[r as usize];
            if ls.len == 0 || rs.len == 0 {
                return;
            }
            key_buf.clear();
            key_buf.extend_from_slice(&word[ls.off..ls.off + ls.len]);
            key_buf.push(b' ');
            key_buf.extend_from_slice(&word[rs.off..rs.off + rs.len]);
            if let Some(&rank) = merge_ranks.get(key_buf.as_slice()) {
                pq.push(Reverse(Cand {
                    rank,
                    left: l,
                    right: r,
                    size: ls.len + rs.len,
                }));
            }
        };
        for i in 1..syms.len() as i32 {
            try_push(i - 1, i, syms, pq);
        }
        while let Some(Reverse(c)) = pq.pop() {
            let l_idx = c.left as usize;
            let r_idx = c.right as usize;
            if syms[l_idx].len == 0
                || syms[r_idx].len == 0
                || syms[l_idx].len + syms[r_idx].len != c.size
            {
                continue;
            }
            let r_next = syms[r_idx].next;
            syms[l_idx].len += syms[r_idx].len;
            syms[r_idx].len = 0;
            syms[l_idx].next = r_next;
            if r_next >= 0 {
                syms[r_next as usize].prev = c.left;
            }
            let l_prev = syms[l_idx].prev;
            try_push(l_prev, c.left, syms, pq);
            try_push(c.left, r_next, syms, pq);
        }
    }

    let mut i = 0i32;
    while i != -1 {
        let s = sc.syms[i as usize];
        if s.len > 0 {
            let piece = &word[s.off..s.off + s.len];
            if let Some(&id) = token_to_id.get(piece) {
                out_ids.push(id);
            } else if raw_utf8_bpe {
                for &b in piece {
                    sc.hex_buf.clear();
                    let _ = write!(&mut sc.hex_buf, "<0x{b:02X}>");
                    if let Some(&bid) = token_to_id.get(sc.hex_buf.as_bytes()) {
                        out_ids.push(bid);
                    }
                }
            } else {
                let mut k = 0usize;
                while k < piece.len() {
                    let clen = utf8_char_len(piece[k]).min(piece.len() - k);
                    if let Some(&pid) = token_to_id.get(&piece[k..k + clen]) {
                        out_ids.push(pid);
                    }
                    k += clen;
                }
            }
        }
        i = s.next;
    }
}
