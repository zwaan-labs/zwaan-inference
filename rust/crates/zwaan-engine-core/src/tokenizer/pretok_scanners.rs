//! Codepoint-range scanners for family pre-tokenizers.

use super::unicode_tables as unicode;

#[inline]
fn ascii_lower(cp: u32) -> u32 {
    if (b'A' as u32..=b'Z' as u32).contains(&cp) {
        cp + (b'a' as u32 - b'A' as u32)
    } else {
        cp
    }
}

#[inline]
pub(super) fn is_crlf(cp: u32) -> bool {
    cp == b'\r' as u32 || cp == b'\n' as u32
}

#[inline]
fn is_ascii_letter(cp: u32) -> bool {
    (b'A' as u32..=b'Z' as u32).contains(&cp) || (b'a' as u32..=b'z' as u32).contains(&cp)
}

#[inline]
fn is_ascii_punct_ds3(cp: u32) -> bool {
    (b'!' as u32..=b'/' as u32).contains(&cp)
        || (b':' as u32..=b'@' as u32).contains(&cp)
        || (b'[' as u32..=b'`' as u32).contains(&cp)
        || (b'{' as u32..=b'~' as u32).contains(&cp)
}

#[inline]
pub(super) fn is_ds_v3_cjk(cp: u32) -> bool {
    (0x4E00..=0x9FA5).contains(&cp)
        || (0x3040..=0x309F).contains(&cp)
        || (0x30A0..=0x30FF).contains(&cp)
}

#[inline]
pub(super) fn is_ds_llm_cjk(cp: u32) -> bool {
    (0x4E00..=0x9FA5).contains(&cp)
        || (0x0800..=0x4E00).contains(&cp)
        || (0xAC00..=0xD7FF).contains(&cp)
}

#[inline]
pub(super) fn is_ds_llm_punct(cp: u32) -> bool {
    (b'!' as u32..=b'/' as u32).contains(&cp)
        || (b':' as u32..=b'~' as u32).contains(&cp)
        || (0xFF01..=0xFF0F).contains(&cp)
        || (0xFF1A..=0xFF5E).contains(&cp)
        || (0x2018..=0x201F).contains(&cp)
        || (0x3000..=0x3002).contains(&cp)
}

#[inline]
pub(super) fn is_ds_llm_letter(cp: u32) -> bool {
    unicode::is_letter(cp)
        && !is_ds_llm_cjk(cp)
        && !(0x0590..=0x05FF).contains(&cp)
        && !(0x0600..=0x06FF).contains(&cp)
}

#[inline]
fn match_en_contraction(cpts: &[u32], i: usize, end_lim: usize, case_insens: bool) -> usize {
    if i + 1 >= end_lim || cpts[i] != b'\'' as u32 {
        return 0;
    }
    let c1 = if case_insens {
        ascii_lower(cpts[i + 1])
    } else {
        cpts[i + 1]
    };
    if matches!(
        c1,
        x if x == b's' as u32 || x == b't' as u32 || x == b'm' as u32 || x == b'd' as u32
    ) {
        return 2;
    }
    if i + 2 < end_lim {
        let c2 = if case_insens {
            ascii_lower(cpts[i + 2])
        } else {
            cpts[i + 2]
        };
        if (c1 == b'r' as u32 && c2 == b'e' as u32)
            || (c1 == b'v' as u32 && c2 == b'e' as u32)
            || (c1 == b'l' as u32 && c2 == b'l' as u32)
        {
            return 3;
        }
    }
    0
}

pub(super) fn split_ranges_if(
    cpts: &[u32],
    ranges: &mut Vec<(usize, usize)>,
    pred: fn(u32) -> bool,
    max_run: usize,
) {
    let mut next = Vec::with_capacity(ranges.len());
    for &(lo, hi) in ranges.iter() {
        let mut cur = lo;
        let mut plain = lo;
        while cur < hi {
            if pred(cpts[cur]) {
                if plain < cur {
                    next.push((plain, cur));
                }
                let mut run_end = cur;
                while run_end < hi
                    && pred(cpts[run_end])
                    && (max_run == 0 || run_end - cur < max_run)
                {
                    run_end += 1;
                }
                next.push((cur, run_end));
                cur = run_end;
                plain = cur;
            } else {
                cur += 1;
            }
        }
        if plain < hi {
            next.push((plain, hi));
        }
    }
    *ranges = next;
}

pub(super) fn split_opt_ws_class(
    cpts: &[u32],
    ranges: &mut Vec<(usize, usize)>,
    pred: fn(u32) -> bool,
) {
    let mut next = Vec::with_capacity(ranges.len());
    for &(lo, hi) in ranges.iter() {
        let mut cur = lo;
        let mut plain = lo;
        while cur < hi {
            let opt_ws = unicode::is_whitespace(cpts[cur]) && (cur + 1 < hi) && pred(cpts[cur + 1]);
            if pred(cpts[cur]) || opt_ws {
                if plain < cur {
                    next.push((plain, cur));
                }
                let mut run_end = if opt_ws { cur + 2 } else { cur + 1 };
                while run_end < hi && pred(cpts[run_end]) {
                    run_end += 1;
                }
                next.push((cur, run_end));
                cur = run_end;
                plain = cur;
            } else {
                cur += 1;
            }
        }
        if plain < hi {
            next.push((plain, hi));
        }
    }
    *ranges = next;
}

pub(super) fn split_gpt2_range(cpts: &[u32], lo: usize, hi: usize, out: &mut Vec<(usize, usize)>) {
    let is_punct_or_sym =
        |cp: u32| !unicode::is_whitespace(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
    let mut i = lo;
    while i < hi {
        let clen = match_en_contraction(cpts, i, hi, false);
        let end = if clen > 0 {
            i + clen
        } else if unicode::is_letter(cpts[i])
            || (cpts[i] == b' ' as u32 && i + 1 < hi && unicode::is_letter(cpts[i + 1]))
        {
            let mut e = if cpts[i] == b' ' as u32 { i + 2 } else { i + 1 };
            while e < hi && unicode::is_letter(cpts[e]) {
                e += 1;
            }
            e
        } else if unicode::is_number(cpts[i])
            || (cpts[i] == b' ' as u32 && i + 1 < hi && unicode::is_number(cpts[i + 1]))
        {
            let mut e = if cpts[i] == b' ' as u32 { i + 2 } else { i + 1 };
            while e < hi && unicode::is_number(cpts[e]) {
                e += 1;
            }
            e
        } else if is_punct_or_sym(cpts[i])
            || (cpts[i] == b' ' as u32 && i + 1 < hi && is_punct_or_sym(cpts[i + 1]))
        {
            let mut e = if cpts[i] == b' ' as u32 { i + 2 } else { i + 1 };
            while e < hi && is_punct_or_sym(cpts[e]) {
                e += 1;
            }
            e
        } else if unicode::is_whitespace(cpts[i]) {
            let mut j = i;
            while j < hi && unicode::is_whitespace(cpts[j]) {
                j += 1;
            }
            if j == hi {
                j
            } else if j - i > 1 {
                j - 1
            } else {
                i + 1
            }
        } else {
            i + 1
        };
        out.push((i, end));
        i = end;
    }
}

pub(super) fn split_qwen_llama_range(
    cpts: &[u32],
    lo: usize,
    hi: usize,
    include_marks: bool,
    digit_group: usize,
    out: &mut Vec<(usize, usize)>,
) {
    let is_word_ch = |cp: u32| unicode::is_letter(cp) || (include_marks && unicode::is_mark(cp));
    let is_non_word = |cp: u32| {
        !unicode::is_whitespace(cp)
            && !unicode::is_letter(cp)
            && !unicode::is_number(cp)
            && !(include_marks && unicode::is_mark(cp))
    };

    let mut i = lo;
    while i < hi {
        let clen = match_en_contraction(cpts, i, hi, true);
        let end = if clen > 0 {
            i + clen
        } else if !(is_crlf(cpts[i]) || unicode::is_number(cpts[i]))
            && (is_word_ch(cpts[i]) || (i + 1 < hi && is_word_ch(cpts[i + 1])))
        {
            let mut e = i + 1;
            while e < hi && is_word_ch(cpts[e]) {
                e += 1;
            }
            e
        } else if unicode::is_number(cpts[i]) {
            let mut run = 1usize;
            while run < digit_group && i + run < hi && unicode::is_number(cpts[i + run]) {
                run += 1;
            }
            i + run
        } else if is_non_word(cpts[i])
            || (cpts[i] == b' ' as u32 && i + 1 < hi && is_non_word(cpts[i + 1]))
        {
            let mut e = if cpts[i] == b' ' as u32 { i + 2 } else { i + 1 };
            while e < hi && is_non_word(cpts[e]) {
                e += 1;
            }
            while e < hi && is_crlf(cpts[e]) {
                e += 1;
            }
            e
        } else if unicode::is_whitespace(cpts[i]) {
            let mut j = i;
            let mut last_crlf: Option<usize> = None;
            while j < hi && unicode::is_whitespace(cpts[j]) {
                if is_crlf(cpts[j]) {
                    last_crlf = Some(j);
                }
                j += 1;
            }
            if let Some(lc) = last_crlf {
                lc + 1
            } else if j == hi {
                j
            } else if j - i > 1 {
                j - 1
            } else {
                i + 1
            }
        } else {
            i + 1
        };
        out.push((i, end));
        i = end;
    }
}

pub(super) fn split_tekken_range(
    cpts: &[u32],
    lo: usize,
    hi: usize,
    num3_right: bool,
    out: &mut Vec<(usize, usize)>,
    gpt4o_mode: bool,
) {
    let is_lm = |cp: u32| unicode::is_letter(cp) || unicode::is_mark(cp);
    let is_not_az_lower = |cp: u32| is_lm(cp) && !(b'a' as u32..=b'z' as u32).contains(&cp);
    let is_not_az_upper = |cp: u32| is_lm(cp) && !(b'A' as u32..=b'Z' as u32).contains(&cp);
    let is_non_word =
        |cp: u32| !unicode::is_whitespace(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);

    let match_word = |start: usize| -> usize {
        let mut p = start;
        if !is_lm(cpts[p]) {
            if is_crlf(cpts[p]) || unicode::is_number(cpts[p]) || p + 1 >= hi || !is_lm(cpts[p + 1])
            {
                return 0;
            }
            p += 1;
        }
        let mut best = 0usize;
        let mut q = p;
        while q < hi && is_not_az_lower(cpts[q]) {
            q += 1;
        }
        let mut u = q;
        while u < hi && is_not_az_upper(cpts[u]) {
            u += 1;
        }
        if u > q {
            best = u;
        } else {
            let mut b = q;
            while b > p && is_not_az_upper(cpts[b - 1]) {
                b -= 1;
            }
            if b < q {
                best = q;
            }
        }
        let mut q2 = p;
        while q2 < hi && is_not_az_lower(cpts[q2]) {
            q2 += 1;
        }
        if q2 > p {
            let mut u2 = q2;
            while u2 < hi && is_not_az_upper(cpts[u2]) {
                u2 += 1;
            }
            if u2 > best {
                best = u2;
            }
        }
        best.saturating_sub(start)
    };

    let mut i = lo;
    while i < hi {
        let wlen = match_word(i);
        if wlen > 0 {
            let mut end = i + wlen;
            if gpt4o_mode {
                end += match_en_contraction(cpts, end, hi, true);
            }
            out.push((i, end));
            i = end;
            continue;
        }
        if unicode::is_number(cpts[i]) {
            if gpt4o_mode {
                let mut end = i + 1;
                while end < hi && (end - i) < 3 && unicode::is_number(cpts[end]) {
                    end += 1;
                }
                out.push((i, end));
                i = end;
                continue;
            }
            if !num3_right {
                out.push((i, i + 1));
                i += 1;
                continue;
            }
            let mut d_end = i;
            while d_end < hi && unicode::is_number(cpts[d_end]) {
                d_end += 1;
            }
            let rem = (d_end - i) % 3;
            let mut cur = i;
            if rem > 0 {
                out.push((cur, cur + rem));
                cur += rem;
            }
            while cur < d_end {
                out.push((cur, cur + 3));
                cur += 3;
            }
            i = d_end;
            continue;
        }
        let end = if is_non_word(cpts[i])
            || (cpts[i] == b' ' as u32 && i + 1 < hi && is_non_word(cpts[i + 1]))
        {
            let mut e = if cpts[i] == b' ' as u32 { i + 2 } else { i + 1 };
            while e < hi && is_non_word(cpts[e]) {
                e += 1;
            }
            while e < hi && (is_crlf(cpts[e]) || cpts[e] == b'/' as u32) {
                e += 1;
            }
            e
        } else if unicode::is_whitespace(cpts[i]) {
            let mut j = i;
            let mut last_crlf: Option<usize> = None;
            while j < hi && unicode::is_whitespace(cpts[j]) {
                if is_crlf(cpts[j]) {
                    last_crlf = Some(j);
                }
                j += 1;
            }
            if let Some(lc) = last_crlf {
                lc + 1
            } else if j == hi {
                j
            } else if j - i > 1 {
                j - 1
            } else {
                i + 1
            }
        } else {
            i + 1
        };
        out.push((i, end));
        i = end;
    }
}

pub(super) fn split_ds_v3_range(cpts: &[u32], lo: usize, hi: usize, out: &mut Vec<(usize, usize)>) {
    let is_lm = |cp: u32| unicode::is_letter(cp) || unicode::is_mark(cp);
    let is_ps = |cp: u32| unicode::is_punct(cp) || unicode::is_symbol(cp);
    let mut i = lo;
    while i < hi {
        let end = if is_ascii_punct_ds3(cpts[i]) && i + 1 < hi && is_ascii_letter(cpts[i + 1]) {
            let mut e = i + 2;
            while e < hi && is_ascii_letter(cpts[e]) {
                e += 1;
            }
            e
        } else if !(is_crlf(cpts[i]) || unicode::is_letter(cpts[i]) || is_ps(cpts[i]))
            && i + 1 < hi
            && is_lm(cpts[i + 1])
        {
            let mut e = i + 2;
            while e < hi && is_lm(cpts[e]) {
                e += 1;
            }
            e
        } else if is_lm(cpts[i]) {
            let mut e = i + 1;
            while e < hi && is_lm(cpts[e]) {
                e += 1;
            }
            e
        } else if is_ps(cpts[i]) || (cpts[i] == b' ' as u32 && i + 1 < hi && is_ps(cpts[i + 1])) {
            let mut e = if cpts[i] == b' ' as u32 { i + 2 } else { i + 1 };
            while e < hi && is_ps(cpts[e]) {
                e += 1;
            }
            while e < hi && is_crlf(cpts[e]) {
                e += 1;
            }
            e
        } else if unicode::is_whitespace(cpts[i]) {
            let mut j = i;
            let mut last_crlf: Option<usize> = None;
            while j < hi && unicode::is_whitespace(cpts[j]) {
                if is_crlf(cpts[j]) {
                    last_crlf = Some(j);
                }
                j += 1;
            }
            if let Some(lc) = last_crlf {
                lc + 1
            } else if j == hi {
                j
            } else if j - i > 1 {
                j - 1
            } else {
                i + 1
            }
        } else {
            i + 1
        };
        out.push((i, end));
        i = end;
    }
}

pub(super) fn split_kimi_k2(cpts: &[u32], out: &mut Vec<(usize, usize)>) {
    let is_han = |cp: u32| -> bool {
        (0x4E00..=0x9FFF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0x20000..=0x2A6DF).contains(&cp)
            || (0x2A700..=0x2B73F).contains(&cp)
            || (0x2B740..=0x2B81F).contains(&cp)
            || (0x2B820..=0x2CEAF).contains(&cp)
            || (0x2CEB0..=0x2EBEF).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
            || (0x2F800..=0x2FA1F).contains(&cp)
    };
    let n = cpts.len();
    let mut pos = 0usize;
    while pos < n {
        let cp = cpts[pos];
        if is_han(cp) {
            let ini = pos;
            while pos < n && is_han(cpts[pos]) {
                pos += 1;
            }
            out.push((ini, pos));
            continue;
        }
        let cur_non_han_l = unicode::is_letter(cp) && !is_han(cp);
        let cur_lead_ok = !is_crlf(cp) && !unicode::is_letter(cp) && !unicode::is_number(cp);
        if cur_non_han_l
            || (cur_lead_ok
                && pos + 1 < n
                && unicode::is_letter(cpts[pos + 1])
                && !is_han(cpts[pos + 1]))
        {
            let ini = pos;
            if cur_lead_ok {
                pos += 1;
            }
            while pos < n && unicode::is_letter(cpts[pos]) && !is_han(cpts[pos]) {
                pos += 1;
            }
            pos += match_en_contraction(cpts, pos, n, true);
            out.push((ini, pos));
            continue;
        }
        if unicode::is_number(cp) {
            let mut ini = pos;
            while pos < n && unicode::is_number(cpts[pos]) {
                pos += 1;
                if pos - ini >= 3 {
                    out.push((ini, pos));
                    ini = pos;
                }
            }
            if pos > ini {
                out.push((ini, pos));
            }
            continue;
        }
        let p2_idx = if cp == b' ' as u32 { pos + 1 } else { pos };
        if p2_idx < n
            && !unicode::is_whitespace(cpts[p2_idx])
            && !unicode::is_letter(cpts[p2_idx])
            && !unicode::is_number(cpts[p2_idx])
        {
            let ini = pos;
            pos = p2_idx;
            while pos < n
                && !unicode::is_whitespace(cpts[pos])
                && !unicode::is_letter(cpts[pos])
                && !unicode::is_number(cpts[pos])
            {
                pos += 1;
            }
            while pos < n && is_crlf(cpts[pos]) {
                pos += 1;
            }
            out.push((ini, pos));
            continue;
        }
        let mut ws = 0usize;
        let mut last_nl = 0usize;
        while pos + ws < n && unicode::is_whitespace(cpts[pos + ws]) {
            if is_crlf(cpts[pos + ws]) {
                last_nl = pos + ws + 1;
            }
            ws += 1;
        }
        if last_nl > 0 {
            out.push((pos, last_nl));
            pos = last_nl;
            continue;
        }
        if ws > 1 && pos + ws < n {
            out.push((pos, pos + ws - 1));
            pos += ws - 1;
            continue;
        }
        if ws > 0 {
            out.push((pos, pos + ws));
            pos += ws;
            continue;
        }
        out.push((pos, pos + 1));
        pos += 1;
    }
}
