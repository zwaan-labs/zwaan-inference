//! Synthetic benchmark prompt sizing and live-tokenizer calibration (`#94`).

const SYNTHETIC_WORDS: &[&str] = &[
    "memory",
    "cache",
    "bandwidth",
    "latency",
    "compute",
    "thread",
    "stream",
    "buffer",
    "model",
    "layer",
    "context",
    "token",
];

fn build_synthetic_prompt_with_words(body_words: usize, tag: &str, include_suffix: bool) -> String {
    let prefix = format!("Run {tag}. ");
    let suffix = if include_suffix {
        "\nSummarize in one sentence."
    } else {
        ""
    };
    let mut s = String::with_capacity(prefix.len() + suffix.len() + body_words * 9);
    s.push_str(&prefix);
    for i in 0..body_words {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(SYNTHETIC_WORDS[i % SYNTHETIC_WORDS.len()]);
    }
    s.push_str(suffix);
    s
}

/// Build a synthetic prompt calibrated to `target_tokens` without per-repetition tag bloat
/// (`#94`: avoids the ~3.25x overshoot from repeating `[tag:i]` + long punctuated sentences).
pub(crate) fn build_synthetic_prompt(target_tokens: usize, tag: &str) -> String {
    if target_tokens == 0 {
        return String::new();
    }
    // Single tag prefix (~5 tok) + optional short suffix (~6 tok) leave the remaining budget
    // for plain lowercase words (~1.10 tok/word across common BPE/SentencePiece tokenizers).
    let include_suffix = target_tokens > 20;
    let overhead_est = (if include_suffix { 11usize } else { 5usize }) + tag.len() / 6;
    let body_words = target_tokens
        .saturating_sub(overhead_est)
        .max(usize::from(target_tokens >= 8));
    let est_words = ((body_words as f64) / 1.10).round() as usize;
    build_synthetic_prompt_with_words(
        est_words.max(usize::from(target_tokens >= 12)),
        tag,
        include_suffix,
    )
}

/// Calibrate synthetic prompt word count against a live tokenizer (and optional chat template)
/// via bounded binary search so measured prompt tokens match `target_tokens` tightly.
pub(crate) fn build_synthetic_prompt_calibrated<F>(
    target_tokens: usize,
    tag: &str,
    mut count_tokens: F,
) -> String
where
    F: FnMut(&str) -> Option<usize>,
{
    if target_tokens == 0 {
        return String::new();
    }
    let mut include_suffix = target_tokens > 20;
    if include_suffix {
        let floor = build_synthetic_prompt_with_words(0, tag, true);
        if count_tokens(&floor).is_some_and(|n| n > target_tokens) {
            include_suffix = false;
        }
    }
    let mut lo = 0usize;
    let mut hi = target_tokens.saturating_mul(2).max(4);
    let mut best_prompt = build_synthetic_prompt_with_words(0, tag, include_suffix);
    let Some(init_n) = count_tokens(&best_prompt) else {
        return build_synthetic_prompt(target_tokens, tag);
    };
    let mut best_diff = init_n.abs_diff(target_tokens);
    if best_diff == 0 {
        return best_prompt;
    }
    for _ in 0..16 {
        if lo > hi {
            break;
        }
        let mid = lo + (hi - lo) / 2;
        let cand = build_synthetic_prompt_with_words(mid, tag, include_suffix);
        let Some(n) = count_tokens(&cand) else {
            break;
        };
        let diff = n.abs_diff(target_tokens);
        if diff < best_diff || (diff == best_diff && n <= target_tokens) {
            best_diff = diff;
            best_prompt = cand;
        }
        if n == target_tokens {
            break;
        } else if n < target_tokens {
            lo = mid.saturating_add(1);
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best_prompt
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_bpe_count(text: &str, template_overhead: usize) -> usize {
        let mut n = template_overhead;
        for w in text.split_whitespace() {
            n += 1;
            if w.contains('_') {
                n += 1;
            }
            if w.bytes().any(|b| b.is_ascii_digit()) {
                n += 1;
            }
            if w.ends_with('.') {
                n += 1;
            }
        }
        n
    }

    #[test]
    fn synthetic_prompt_stays_tightly_calibrated_to_target() {
        for target in [64usize, 128, 512, 1024] {
            let p = build_synthetic_prompt(target, "native_r0");
            assert!(
                !p.contains("[native_r0:0]"),
                "must not repeat per-chunk [tag:i] prefixes"
            );
            let approx = mock_bpe_count(&p, 0);
            let rel_err = (approx as f64 - target as f64).abs() / (target as f64);
            assert!(
                rel_err <= 0.15,
                "target={target} approx_tokens={approx} rel_err={rel_err:.3}"
            );
        }

        for target in [16usize, 64, 128, 512, 2048] {
            let p = build_synthetic_prompt_calibrated(target, "native_r0", |s| {
                Some(mock_bpe_count(s, 8))
            });
            let measured = mock_bpe_count(&p, 8);
            assert!(
                measured.abs_diff(target) <= 1,
                "calibrated target={target} measured={measured}"
            );
        }
    }
}
