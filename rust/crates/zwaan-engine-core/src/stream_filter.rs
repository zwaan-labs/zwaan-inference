//! Canonical incremental UTF-8 & stop-sequence stream filter owned by `zwaan-engine-core`.
//!
//! Single implementation shared across Rust (`zwaan-core` / `zwaand`),
//! C++ (`SequenceSamplerState`), and Python (`NativeContext.generate_tokens_stream`).

#[derive(Debug, Default)]
pub struct StreamTextFilter {
    stops: Vec<String>,
    raw_pending: Vec<u8>,
    text_pending: String,
    stopped: bool,
    matched_stop: Option<String>,
}

impl StreamTextFilter {
    pub fn new(stops: Vec<String>) -> Self {
        let stops = stops.into_iter().filter(|s| !s.is_empty()).collect();
        Self {
            stops,
            raw_pending: Vec::new(),
            text_pending: String::new(),
            stopped: false,
            matched_stop: None,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn matched_stop(&self) -> Option<&str> {
        self.matched_stop.as_deref()
    }

    pub fn has_pending(&self) -> bool {
        !self.raw_pending.is_empty() || !self.text_pending.is_empty()
    }

    pub fn reset(&mut self) {
        self.raw_pending.clear();
        self.text_pending.clear();
        self.stopped = false;
        self.matched_stop = None;
    }

    /// Push raw token piece bytes and return the safe UTF-8 prefix ready to emit.
    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if self.stopped {
            return String::new();
        }
        self.raw_pending.extend_from_slice(bytes);
        while !self.raw_pending.is_empty() {
            let valid_len = longest_valid_utf8_prefix(&self.raw_pending);
            if valid_len == 0 {
                break;
            }
            let chunk = String::from_utf8_lossy(&self.raw_pending[..valid_len]);
            self.text_pending.push_str(&chunk);
            self.raw_pending.drain(..valid_len);
        }

        if self.stops.is_empty() {
            return std::mem::take(&mut self.text_pending);
        }

        if let Some((hit_pos, stop)) = find_earliest_stop(&self.text_pending, &self.stops) {
            self.stopped = true;
            self.matched_stop = Some(stop);
            let emit = self.text_pending[..hit_pos].to_string();
            self.text_pending.clear();
            return emit;
        }

        let hold = self.longest_partial_stop_suffix();
        let safe_end = self.text_pending.len().saturating_sub(hold);
        if safe_end == 0 {
            return String::new();
        }
        let mut split = safe_end;
        while split > 0 && !self.text_pending.is_char_boundary(split) {
            split -= 1;
        }
        if split == 0 {
            return String::new();
        }
        let emit = self.text_pending[..split].to_string();
        self.text_pending.drain(..split);
        emit
    }

    /// Flush remaining buffered text at normal end-of-stream (checks stops on flushed tail).
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.raw_pending.clear();
            self.text_pending.clear();
            return String::new();
        }
        if !self.raw_pending.is_empty() {
            self.text_pending
                .push_str(&String::from_utf8_lossy(&self.raw_pending));
            self.raw_pending.clear();
        }
        if !self.stops.is_empty() && !self.text_pending.is_empty() {
            if let Some((hit_pos, stop)) = find_earliest_stop(&self.text_pending, &self.stops) {
                self.stopped = true;
                self.matched_stop = Some(stop);
                let emit = self.text_pending[..hit_pos].to_string();
                self.text_pending.clear();
                return emit;
            }
        }
        std::mem::take(&mut self.text_pending)
    }

    fn longest_partial_stop_suffix(&self) -> usize {
        let mut max_hold = 0usize;
        let tb = self.text_pending.as_bytes();
        for stop in &self.stops {
            let sb = stop.as_bytes();
            let lim = sb.len().saturating_sub(1).min(tb.len());
            for k in (1..=lim).rev() {
                if tb.ends_with(&sb[..k]) {
                    max_hold = max_hold.max(k);
                    break;
                }
            }
        }
        max_hold
    }
}

fn find_earliest_stop(text: &str, stops: &[String]) -> Option<(usize, String)> {
    let mut best: Option<(usize, &str)> = None;
    for stop in stops {
        if let Some(pos) = text.find(stop.as_str()) {
            let replace = match best {
                None => true,
                Some((bp, bs)) => pos < bp || (pos == bp && stop.len() > bs.len()),
            };
            if replace {
                best = Some((pos, stop.as_str()));
            }
        }
    }
    best.map(|(pos, s)| (pos, s.to_string()))
}

fn longest_valid_utf8_prefix(buf: &[u8]) -> usize {
    match std::str::from_utf8(buf) {
        Ok(_) => buf.len(),
        Err(e) => {
            if let Some(bad_len) = e.error_len() {
                e.valid_up_to() + bad_len
            } else {
                e.valid_up_to()
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_utf8_multibyte_splits_invalid_bytes_and_stops() {
        let mut f = StreamTextFilter::new(vec!["<|im_end|>".into(), "\nUser:".into()]);
        assert_eq!(f.push_bytes(b"Sa\xC4"), "Sa");
        assert_eq!(f.push_bytes(b"\x9Flam<|im_"), "ğlam");
        assert_eq!(f.push_bytes(b"end|>tail"), "");
        assert!(f.is_stopped());
        assert_eq!(f.matched_stop(), Some("<|im_end|>"));
        assert_eq!(f.finish(), "");

        // Incomplete UTF-8 pending state & reuse with empty stops.
        let mut dec = StreamTextFilter::new(Vec::new());
        assert!(!dec.has_pending());
        assert_eq!(dec.push_bytes(b"\xC4"), "");
        assert!(dec.has_pending());
        assert_eq!(dec.finish(), "\u{FFFD}");
        assert!(!dec.has_pending());
        assert_eq!(dec.push_bytes(b"ok"), "ok");

        // 4-byte emoji split byte-by-byte.
        f.reset();
        assert_eq!(f.push_bytes(&[0xF0, 0x9F]), "");
        assert_eq!(f.push_bytes(&[0x9A]), "");
        assert_eq!(f.push_bytes(&[0x80]), "🚀");
        assert_eq!(f.finish(), "");

        // Invalid UTF-8 byte sequence replaced without hanging.
        f.reset();
        assert_eq!(f.push_bytes(b"ok\xFF!"), "ok\u{FFFD}!");
        assert_eq!(f.finish(), "");

        // Overlapping stop sequences prefer earliest start, then longest match.
        let mut ov = StreamTextFilter::new(vec!["ST".into(), "STOP".into(), "X".into()]);
        assert_eq!(ov.push_bytes(b"aSTOPb"), "a");
        assert_eq!(ov.matched_stop(), Some("STOP"));

        // Stop completed at finish() flush is still suppressed.
        let mut eof = StreamTextFilter::new(vec!["\u{FFFD}".into()]);
        assert_eq!(eof.push_bytes(b"hi\xC4"), "hi");
        assert_eq!(eof.finish(), "");
        assert!(eof.is_stopped());
    }
}
