//! Prompt-lookup n-gram parameter validation and reverse-scan draft matching.
//! Exact parity with `engine/src/zwaan_spec_ngram.cpp`.

pub const MAX_NGRAM: i32 = 16;
pub const MAX_DRAFT: i32 = 32;
pub const DEFAULT_LOOKUP_WINDOW: usize = 4096;

pub fn validate_ngram_params(
    n_gram_min: i32,
    n_gram_max: i32,
    max_draft_tokens: i32,
) -> Result<(), &'static str> {
    if n_gram_min < 1 || n_gram_max < n_gram_min || n_gram_max > MAX_NGRAM {
        return Err("invalid n_gram range (require 1 <= n_gram_min <= n_gram_max <= 16)");
    }
    if !(1..=MAX_DRAFT).contains(&max_draft_tokens) {
        return Err("invalid max_draft_tokens (require 1 <= max_draft_tokens <= 32)");
    }
    Ok(())
}

pub fn ngram_draft_tokens(
    history: &[i32],
    enabled: bool,
    n_gram_min: i32,
    n_gram_max: i32,
    max_draft_tokens: i32,
    max_lookup_window: usize,
    out_draft: &mut [i32],
) -> usize {
    if !enabled || out_draft.is_empty() || max_draft_tokens <= 0 {
        return 0;
    }
    let max_k = out_draft.len().min(max_draft_tokens as usize);
    let win = if max_lookup_window > 0 {
        max_lookup_window
    } else {
        DEFAULT_LOOKUP_WINDOW
    };
    let history_len = history.len();
    let search_start = history_len.saturating_sub(win);

    for n in (n_gram_min..=n_gram_max).rev() {
        let nu = n as usize;
        if history_len <= nu {
            continue;
        }
        let needle_pos = history_len - nu;
        if needle_pos == 0 {
            continue;
        }
        let needle = &history[needle_pos..history_len];
        let mut pos = needle_pos - 1;
        loop {
            if pos < search_start {
                break;
            }
            if pos + nu < history_len && &history[pos..pos + nu] == needle {
                let avail = history_len - (pos + nu);
                let take = max_k.min(avail);
                out_draft[..take].copy_from_slice(&history[pos + nu..pos + nu + take]);
                return take;
            }
            if pos == 0 {
                break;
            }
            pos -= 1;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_bounds_and_prefers_longest_most_recent_match() {
        assert!(validate_ngram_params(2, 4, 4).is_ok());
        assert!(validate_ngram_params(0, 4, 4).is_err());
        assert!(validate_ngram_params(5, 4, 4).is_err());
        assert!(validate_ngram_params(2, 17, 4).is_err());
        assert!(validate_ngram_params(2, 4, 0).is_err());
        assert!(validate_ngram_params(2, 4, 33).is_err());

        // Most recent 2-gram match [1, 2] -> [9, 8, 1, 2] beats earlier [1, 2] -> [3, 4, ...].
        let hist = [1, 2, 3, 4, 5, 1, 2, 9, 8, 1, 2];
        let mut out = [0i32; 4];
        let n = ngram_draft_tokens(&hist, true, 2, 4, 4, 0, &mut out);
        assert_eq!(n, 4);
        assert_eq!(&out[..n], &[9, 8, 1, 2]);

        // Disabled returns 0; window excludes earlier match.
        assert_eq!(ngram_draft_tokens(&hist, false, 2, 4, 4, 0, &mut out), 0);
        assert_eq!(ngram_draft_tokens(&hist, true, 2, 4, 4, 3, &mut out), 0);
    }
}
