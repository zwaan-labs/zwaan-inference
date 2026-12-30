//! Canonical split-GGUF shard filename discovery (`<prefix>-00001-of-0000N.gguf`).
//! Shared by both `zwaan-core` (`gguf_reader.rs`) and `libzwaan_native_core`.

/// Returns `(expected_shard_paths, expected_count, is_split_pattern)`.
pub fn discover_gguf_shard_paths(
    path: &str,
    split_count_hint: u32,
    max_shards: u32,
) -> (Vec<String>, u32, bool) {
    let mut expected_count = split_count_hint.max(1);
    let slash = path.rfind(['/', '\\']);
    let (dir, fname) = match slash {
        Some(i) => (&path[..=i], &path[i + 1..]),
        None => ("", path),
    };
    let lower = fname.to_ascii_lowercase();
    let Some(ext_pos) = lower.rfind(".gguf") else {
        return (vec![path.to_string()], expected_count, false);
    };
    let stem = &fname[..ext_pos];
    let ext = &fname[ext_pos..];
    let Some((left, total_s)) = stem.rsplit_once("-of-") else {
        return (vec![path.to_string()], expected_count, false);
    };
    let Some((prefix, idx_s)) = left.rsplit_once('-') else {
        return (vec![path.to_string()], expected_count, false);
    };
    let all_digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !all_digits(idx_s) || !all_digits(total_s) {
        return (vec![path.to_string()], expected_count, false);
    }
    let idx_from_name = idx_s.parse::<u32>().unwrap_or(0);
    let total_from_name = total_s.parse::<u32>().unwrap_or(0);
    let total = if split_count_hint > 1 {
        split_count_hint
    } else {
        total_from_name
    };
    if total <= 1 {
        return (vec![path.to_string()], expected_count, false);
    }
    if split_count_hint == 0 && (idx_from_name == 0 || idx_from_name > total_from_name) {
        return (vec![path.to_string()], total_from_name, true);
    }
    expected_count = total;
    let capped = total.min(max_shards.max(1));
    let mut out = Vec::with_capacity(capped as usize);
    for i in 1..=capped {
        out.push(format!("{dir}{prefix}-{i:05}-of-{total:05}{ext}"));
    }
    (out, expected_count, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovers_expected_split_sequence_and_rejects_bad_index() {
        let (paths, cnt, is_split) =
            discover_gguf_shard_paths("/m/Qwen4-00002-of-00003.gguf", 0, 64);
        assert!(is_split);
        assert_eq!(cnt, 3);
        assert_eq!(
            paths,
            vec![
                "/m/Qwen4-00001-of-00003.gguf",
                "/m/Qwen4-00002-of-00003.gguf",
                "/m/Qwen4-00003-of-00003.gguf",
            ]
        );
        let (bad, bcnt, bsplit) = discover_gguf_shard_paths("/m/Qwen4-00004-of-00003.gguf", 0, 64);
        assert!(bsplit && bcnt == 3 && bad == vec!["/m/Qwen4-00004-of-00003.gguf"]);
        let (single, scnt, ssplit) = discover_gguf_shard_paths("/m/model.gguf", 0, 64);
        assert!(!ssplit && scnt == 1 && single == vec!["/m/model.gguf"]);
    }
}
