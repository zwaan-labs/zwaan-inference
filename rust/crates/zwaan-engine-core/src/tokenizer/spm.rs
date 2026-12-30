//! SentencePiece BPE (`tokenizer.ggml.model == "llama"`) matching `zwaan_tokenizer_spm.cpp`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::pretok::utf8_char_len;
use super::FnvHashMap;

#[derive(Clone, Copy)]
struct Sym {
    prev: i32,
    next: i32,
    off: usize,
    len: usize,
}

#[derive(Clone, Copy)]
struct Bigram {
    left: i32,
    right: i32,
    score: f32,
    size: usize,
}

impl PartialEq for Bigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}

impl Eq for Bigram {}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Bigram {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.score < other.score {
            Ordering::Less
        } else if self.score > other.score {
            Ordering::Greater
        } else {
            other.left.cmp(&self.left)
        }
    }
}

#[inline]
fn spm_byte_to_token(token_to_id: &FnvHashMap<Vec<u8>, i32>, b: u8) -> i32 {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let buf = [
        b'<',
        b'0',
        b'x',
        HEX[(b >> 4) as usize],
        HEX[(b & 15) as usize],
        b'>',
    ];
    if let Some(&id) = token_to_id.get(&buf[..]) {
        return id;
    }
    let single = [b];
    token_to_id.get(&single[..]).copied().unwrap_or(-1)
}

pub fn spm_encode_fragment(
    text: &[u8],
    token_to_id: &FnvHashMap<Vec<u8>, i32>,
    scores: &[f32],
    out_ids: &mut Vec<i32>,
) {
    if text.is_empty() {
        return;
    }

    let mut symbols = Vec::with_capacity(text.len());
    let mut offs = 0usize;
    let mut idx = 0i32;
    while offs < text.len() {
        let clen = utf8_char_len(text[offs]).min(text.len() - offs);
        let next_off = offs + clen;
        symbols.push(Sym {
            prev: idx - 1,
            next: if next_off == text.len() { -1 } else { idx + 1 },
            off: offs,
            len: clen,
        });
        offs = next_off;
        idx += 1;
    }

    let mut pq: BinaryHeap<Bigram> = BinaryHeap::with_capacity(symbols.len());
    let mut rev_merge: FnvHashMap<&[u8], (i32, i32)> = FnvHashMap::default();
    rev_merge.reserve(symbols.len());

    let mut try_add = |l: i32, r: i32, symbols: &[Sym], pq: &mut BinaryHeap<Bigram>| {
        if l < 0 || r < 0 {
            return;
        }
        let ls = symbols[l as usize];
        let rs = symbols[r as usize];
        let total = ls.len + rs.len;
        let slice = &text[ls.off..ls.off + total];
        let Some(&tid) = token_to_id.get(slice) else {
            return;
        };
        if tid < 0 || (tid as usize) >= scores.len() {
            return;
        }
        pq.push(Bigram {
            left: l,
            right: r,
            score: scores[tid as usize],
            size: total,
        });
        rev_merge.insert(slice, (l, r));
    };

    for i in 1..symbols.len() as i32 {
        try_add(i - 1, i, &symbols, &mut pq);
    }

    while let Some(b) = pq.pop() {
        let l_idx = b.left as usize;
        let r_idx = b.right as usize;
        if symbols[l_idx].len == 0
            || symbols[r_idx].len == 0
            || symbols[l_idx].len + symbols[r_idx].len != b.size
        {
            continue;
        }
        let r_next = symbols[r_idx].next;
        symbols[l_idx].len += symbols[r_idx].len;
        symbols[r_idx].len = 0;
        symbols[l_idx].next = r_next;
        if r_next >= 0 {
            symbols[r_next as usize].prev = b.left;
        }
        let l_prev = symbols[l_idx].prev;
        try_add(l_prev, b.left, &symbols, &mut pq);
        try_add(b.left, r_next, &symbols, &mut pq);
    }

    let mut stack: Vec<usize> = Vec::new();
    let mut i = 0i32;
    while i != -1 {
        stack.push(i as usize);
        while let Some(cur_idx) = stack.pop() {
            let cur = symbols[cur_idx];
            let slice = &text[cur.off..cur.off + cur.len];
            if let Some(&tid) = token_to_id.get(slice) {
                out_ids.push(tid);
                continue;
            }
            if let Some(&(l, r)) = rev_merge.get(slice) {
                stack.push(r as usize);
                stack.push(l as usize);
            } else {
                for &byte in slice {
                    let bid = spm_byte_to_token(token_to_id, byte);
                    if bid >= 0 {
                        out_ids.push(bid);
                    }
                }
            }
        }
        i = symbols[i as usize].next;
    }
}
