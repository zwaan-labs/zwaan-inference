//! PLaMo-2 / PLaMo-3 native tokenizer matching `engine/src/zwaan_tokenizer_plamo2.{h,cpp}`.

use super::pretok::{decode_utf8_with_offsets, utf8_char_len};
use super::{parse_byte_hex_token, FnvHashMap, TokenAttr};

const INVALID_SCORE: i32 = -20_000_000;
const UNKNOWN_SCORE: i32 = -10_000_000;
const TABLE_PIECE_LEN: usize = 0;
const TABLE_TOKEN_ID: usize = 1;
const TABLE_SCORE: usize = 2;
const TABLE_PIECE_ID: usize = 3;

pub struct Plamo2Model {
    pre_segment: bool,
    table: Vec<[i32; 4]>,
    to_suffix_id: FnvHashMap<i64, i32>,
    bytes: [i32; 256],
}

#[inline]
fn is_plamo_ws(cp: u32) -> bool {
    (0x09..=0x0D).contains(&cp)
        || cp == 0x20
        || (0x1C..=0x1F).contains(&cp)
        || cp == 0x85
        || cp == 0xA0
        || cp == 0x1680
        || (0x2000..=0x200A).contains(&cp)
        || cp == 0x2028
        || cp == 0x2029
        || cp == 0x202F
        || cp == 0x205F
        || cp == 0x3000
}

#[inline]
fn next_cpt_off(s: &[u8], off: usize) -> usize {
    if off >= s.len() {
        return s.len();
    }
    off + (s.len() - off).min(utf8_char_len(s[off]))
}

fn first_cpt_of(s: &[u8]) -> u32 {
    let mut cpts = Vec::new();
    let mut offs = Vec::new();
    decode_utf8_with_offsets(s, &mut cpts, &mut offs);
    cpts.first().copied().unwrap_or(0)
}

impl Plamo2Model {
    pub fn build(
        id_to_token: &[Vec<u8>],
        token_types: &[u8],
        scores: &[f32],
        pre_segment: bool,
    ) -> Result<Self, String> {
        if id_to_token.is_empty() || scores.len() < id_to_token.len() {
            return Err(
                "plamo2 tokenizer requires non-empty tokens and matching scores array".into(),
            );
        }
        let mut bytes = [-1i32; 256];
        let mut suffix_to_score: FnvHashMap<&[u8], f32> = FnvHashMap::default();
        let mut token_to_id: FnvHashMap<&[u8], i32> = FnvHashMap::default();
        suffix_to_score.reserve(id_to_token.len() * 4);
        token_to_id.reserve(id_to_token.len());

        for (id, tok) in id_to_token.iter().enumerate() {
            let sv = tok.as_slice();
            token_to_id.insert(sv, id as i32);
            let is_byte_tok = id < token_types.len() && token_types[id] == TokenAttr::Byte as u8;
            if is_byte_tok {
                if let Some(bval) = parse_byte_hex_token(sv) {
                    bytes[bval as usize] = id as i32;
                    continue;
                }
            }
            suffix_to_score.insert(sv, scores[id]);
            let mut off = if sv.is_empty() {
                0
            } else {
                next_cpt_off(sv, 0)
            };
            while off < sv.len() {
                suffix_to_score.entry(&sv[off..]).or_insert(f32::NAN);
                off = next_cpt_off(sv, off);
            }
        }
        for (i, &bid) in bytes.iter().enumerate() {
            if bid < 0 {
                return Err(format!(
                    "plamo2 tokenizer missing byte fallback token for byte {i}"
                ));
            }
        }

        let mut suffixes: Vec<&[u8]> = Vec::with_capacity(suffix_to_score.len() + 1);
        for &k in suffix_to_score.keys() {
            suffixes.push(k);
        }
        suffixes.push(&[]);
        suffixes.sort_by(|a, b| a.iter().rev().cmp(b.iter().rev()));

        let mut ends = Vec::new();
        let collect_ends = |s: &[u8], ends: &mut Vec<usize>| {
            ends.clear();
            let mut off = 0usize;
            while off < s.len() {
                off = next_cpt_off(s, off);
                ends.push(off);
            }
        };

        let mut suffix_to_id: FnvHashMap<&[u8], i32> = FnvHashMap::default();
        suffix_to_id.reserve(suffixes.len());
        let mut to_suffix_id: FnvHashMap<i64, i32> = FnvHashMap::default();
        let mut n_rows = 0i32;

        for &sfx in &suffixes {
            suffix_to_id.insert(sfx, n_rows);
            if !sfx.is_empty() {
                collect_ends(sfx, &mut ends);
                let first_cp = first_cpt_of(&sfx[..ends[0]]);
                let tail_id = suffix_to_id[&sfx[ends[0]..]];
                let key = ((first_cp as i64) << 32) | (tail_id as u32 as i64);
                to_suffix_id.insert(key, n_rows);
                let mut count = 1i32;
                for &e in &ends {
                    if suffix_to_score.contains_key(&sfx[..e]) {
                        count += 1;
                    }
                }
                n_rows += count;
            } else {
                n_rows += 1;
            }
        }

        let mut table = vec![[0i32; 4]; n_rows as usize];
        let mut idx = 0usize;
        for &sfx in &suffixes {
            collect_ends(sfx, &mut ends);
            for plen in (1..=ends.len() as i32).rev() {
                let piece = &sfx[..ends[(plen - 1) as usize]];
                let Some(&sc) = suffix_to_score.get(piece) else {
                    continue;
                };
                let tid = token_to_id.get(piece).copied().unwrap_or(-1);
                table[idx][TABLE_PIECE_LEN] = plen;
                table[idx][TABLE_TOKEN_ID] = tid;
                table[idx][TABLE_SCORE] = if sc.is_finite() {
                    (f64::from(sc) * 1e4).round() as i32
                } else {
                    INVALID_SCORE
                };
                table[idx][TABLE_PIECE_ID] = suffix_to_id[piece];
                idx += 1;
            }
            table[idx][TABLE_PIECE_LEN] = 1;
            table[idx][TABLE_TOKEN_ID] = -1;
            table[idx][TABLE_SCORE] = UNKNOWN_SCORE;
            table[idx][TABLE_PIECE_ID] = 0;
            idx += 1;
        }

        Ok(Self {
            pre_segment,
            table,
            to_suffix_id,
            bytes,
        })
    }

    fn encode_cpts(&self, cpts: &[u32], out: &mut Vec<i32>) {
        if cpts.is_empty() {
            return;
        }
        let n = cpts.len();
        let mut dp = vec![1i64 << 60; n + 1];
        dp[n] = 0;
        let mut path = vec![[0i32; 2]; n + 1]; // [piece_len, token_id]

        let mut suffix_id = 0i32;
        for i in (0..n).rev() {
            let c = cpts[i];
            let mut p = suffix_id as usize;
            while p < self.table.len() {
                let key = ((c as i64) << 32) | (self.table[p][TABLE_PIECE_ID] as u32 as i64);
                suffix_id = self.to_suffix_id.get(&key).copied().unwrap_or(0);
                if suffix_id > 0 || self.table[p][TABLE_SCORE] == UNKNOWN_SCORE {
                    break;
                }
                p += 1;
            }
            let mut p2 = suffix_id as usize;
            while p2 < self.table.len() {
                let sc = self.table[p2][TABLE_SCORE];
                if sc > INVALID_SCORE {
                    let plen = self.table[p2][TABLE_PIECE_LEN];
                    let cand = dp[i + plen as usize] - i64::from(sc);
                    if cand < dp[i] {
                        dp[i] = cand;
                        path[i][0] = plen;
                        path[i][1] = self.table[p2][TABLE_TOKEN_ID];
                    }
                }
                if sc == UNKNOWN_SCORE {
                    break;
                }
                p2 += 1;
            }
        }

        let mut pos = 0usize;
        while pos < n {
            let tid = path[pos][1];
            if tid >= 0 {
                out.push(tid);
            } else {
                let c = cpts[pos];
                let s = 1usize
                    + usize::from(c >= 0x80)
                    + usize::from(c >= 0x800)
                    + usize::from(c >= 0x10000);
                for k in 0..s {
                    let b = if s == 1 {
                        c as u8
                    } else if k == 0 {
                        ((0xF00u32 >> s) & 0xFF) as u8
                    } else {
                        0x80
                    };
                    let val = b | (((c >> ((s - k - 1) * 6)) & 0x3F) as u8);
                    out.push(self.bytes[val as usize]);
                }
            }
            let step = path[pos][0];
            if step <= 0 {
                break;
            }
            pos += step as usize;
        }
    }

    pub fn encode_fragment(&self, text: &[u8], out_ids: &mut Vec<i32>) {
        if text.is_empty() {
            return;
        }
        let mut cpts = Vec::new();
        let mut offs = Vec::new();
        decode_utf8_with_offsets(text, &mut cpts, &mut offs);
        if !self.pre_segment {
            if cpts.first() == Some(&0xFEFF) {
                cpts.remove(0);
            }
            self.encode_cpts(&cpts, out_ids);
            return;
        }
        let n = cpts.len();
        let mut cut = vec![false; n + 1];
        const PREFIX: [u32; 8] = [
            b'<' as u32,
            b'|' as u32,
            b'p' as u32,
            b'l' as u32,
            b'a' as u32,
            b'm' as u32,
            b'o' as u32,
            b':' as u32,
        ];
        let mut i = 0usize;
        while i + 8 <= n {
            if cpts[i..i + 8] != PREFIX {
                i += 1;
                continue;
            }
            let mut j = i + 8;
            while j < n && (j - (i + 8)) < 64 && cpts[j] != b'|' as u32 && !is_plamo_ws(cpts[j]) {
                j += 1;
            }
            if j + 1 < n && cpts[j] == b'|' as u32 && cpts[j + 1] == b'>' as u32 {
                cut[i] = true;
                cut[j + 2] = true;
                i = j + 2;
            } else {
                i += 1;
            }
        }
        let mut i2 = 0usize;
        while i2 < n {
            let c = cpts[i2];
            let mut run = 1usize;
            while i2 + run < n && cpts[i2 + run] == c && !cut[i2 + run] {
                run += 1;
            }
            if (c != b'\n' as u32 && run >= 4) || (c == b' ' as u32 && run >= 2) {
                cut[i2] = true;
                cut[i2 + run] = true;
            }
            i2 += run;
        }
        let mut seg_start = 0usize;
        for seg_end in 0..=n {
            let is_bound = seg_end < n && cpts[seg_end] == 0xEE00;
            if seg_end == n || cut[seg_end] || is_bound {
                if seg_start < seg_end {
                    self.encode_cpts(&cpts[seg_start..seg_end], out_ids);
                }
                seg_start = seg_end + usize::from(is_bound);
            }
        }
    }
}
