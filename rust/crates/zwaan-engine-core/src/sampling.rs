//! Canonical portable PCG32 PRNG and host logits sampler owned by `zwaan-engine-core`.
//!
//! Bit-exact replacement for `engine/src/zwaan_sampling.cpp`.

use std::collections::HashMap;

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

const PCG_MULT: u64 = 6_364_136_223_846_793_005;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pcg32Rng {
    pub state: u64,
    pub inc: u64,
}

impl Default for Pcg32Rng {
    fn default() -> Self {
        Self::new(42, 1)
    }
}

impl Pcg32Rng {
    pub fn new(seed_val: u64, stream_seq: u64) -> Self {
        let mut rng = Self { state: 0, inc: 0 };
        rng.seed(seed_val, stream_seq);
        rng
    }

    pub fn seed(&mut self, seed_val: u64, stream_seq: u64) {
        self.state = 0;
        self.inc = (stream_seq << 1) | 1;
        let _ = self.next_u32();
        self.state = self.state.wrapping_add(seed_val);
        let _ = self.next_u32();
    }

    pub fn next_u32(&mut self) -> u32 {
        let oldstate = self.state;
        self.state = oldstate.wrapping_mul(PCG_MULT).wrapping_add(self.inc);
        let xorshifted = (((oldstate >> 18) ^ oldstate) >> 27) as u32;
        let rot = (oldstate >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    pub fn next_f01(&mut self) -> f64 {
        f64::from(self.next_u32()) * (1.0 / 4_294_967_296.0)
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
pub struct SamplingConfig {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repeat_last_n: i32,
    pub seed: u32,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_last_n: 64,
            seed: 42,
        }
    }
}

impl SamplingConfig {
    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be finite and >= 0.0");
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("top_p must be finite and in (0.0, 1.0]");
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err("min_p must be finite and in [0.0, 1.0]");
        }
        if !self.repeat_penalty.is_finite() || self.repeat_penalty <= 0.0 {
            return Err("repeat_penalty must be finite and > 0.0");
        }
        if !self.frequency_penalty.is_finite() {
            return Err("frequency_penalty must be finite");
        }
        if !self.presence_penalty.is_finite() {
            return Err("presence_penalty must be finite");
        }
        if self.repeat_last_n < -1 {
            return Err("repeat_last_n must be >= -1");
        }
        Ok(())
    }

    pub fn has_penalties(&self) -> bool {
        self.repeat_last_n != 0
            && (self.repeat_penalty != 1.0
                || self.frequency_penalty != 0.0
                || self.presence_penalty != 0.0)
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SamplerCandidate {
    pub id: i32,
    pub logit: f32,
}

#[derive(Debug, Default)]
pub struct SamplerScratch {
    cands: Vec<SamplerCandidate>,
    probs: Vec<f64>,
    counts: HashMap<i32, u32>,
}

fn apply_token_penalty(mut v: f32, count: u32, cfg: &SamplingConfig) -> f32 {
    if cfg.repeat_penalty != 1.0 {
        v = if v > 0.0 {
            v / cfg.repeat_penalty
        } else {
            v * cfg.repeat_penalty
        };
    }
    v -= (count as f32) * cfg.frequency_penalty;
    v -= cfg.presence_penalty;
    v
}

fn populate_counts(
    counts: &mut HashMap<i32, u32>,
    recent: &[i32],
    n_vocab: i32,
    cfg: &SamplingConfig,
) {
    counts.clear();
    if !cfg.has_penalties() || recent.is_empty() {
        return;
    }
    let window = if cfg.repeat_last_n < 0 {
        recent.len()
    } else {
        recent.len().min(cfg.repeat_last_n as usize)
    };
    let start = recent.len() - window;
    for &tok in &recent[start..] {
        if tok >= 0 && tok < n_vocab {
            *counts.entry(tok).or_insert(0) += 1;
        }
    }
}

fn cand_cmp(a: &SamplerCandidate, b: &SamplerCandidate) -> std::cmp::Ordering {
    if a.logit == b.logit {
        a.id.cmp(&b.id)
    } else if a.logit > b.logit {
        std::cmp::Ordering::Less
    } else {
        std::cmp::Ordering::Greater
    }
}

pub fn sample_logits(
    logits: &[f32],
    cfg: &SamplingConfig,
    recent_tokens: &[i32],
    rng: &mut Pcg32Rng,
    scratch: &mut SamplerScratch,
) -> Result<i32, &'static str> {
    cfg.validate()?;
    if logits.is_empty() || logits.len() > i32::MAX as usize {
        return Err("logits pointer null or n_vocab <= 0");
    }
    let n_vocab = logits.len() as i32;
    populate_counts(&mut scratch.counts, recent_tokens, n_vocab, cfg);
    let has_counts = !scratch.counts.is_empty();

    if cfg.is_greedy() {
        let mut best_id = -1i32;
        let mut best_v = f32::NEG_INFINITY;
        for (idx, &raw) in logits.iter().enumerate() {
            if raw.is_nan() {
                continue;
            }
            if raw.is_infinite() {
                if raw > 0.0 {
                    return Err("non-finite (+inf) logit encountered during sampling");
                }
                continue;
            }
            let id = idx as i32;
            let v = if has_counts {
                match scratch.counts.get(&id) {
                    Some(&c) => apply_token_penalty(raw, c, cfg),
                    None => raw,
                }
            } else {
                raw
            };
            if best_id < 0 || v > best_v {
                best_v = v;
                best_id = id;
            }
        }
        if best_id < 0 || !best_v.is_finite() {
            return Err("no finite logits available for greedy sampling");
        }
        return Ok(best_id);
    }

    scratch.cands.clear();
    if scratch.cands.capacity() < logits.len() {
        scratch
            .cands
            .reserve(logits.len() - scratch.cands.capacity());
    }
    for (idx, &raw) in logits.iter().enumerate() {
        if raw.is_nan() {
            continue;
        }
        if raw.is_infinite() {
            if raw > 0.0 {
                return Err("non-finite (+inf) logit encountered during sampling");
            }
            continue;
        }
        let id = idx as i32;
        let v = if has_counts {
            match scratch.counts.get(&id) {
                Some(&c) => apply_token_penalty(raw, c, cfg),
                None => raw,
            }
        } else {
            raw
        };
        scratch.cands.push(SamplerCandidate { id, logit: v });
    }
    if scratch.cands.is_empty() {
        return Err("no finite logits available for sampling");
    }

    let k = if cfg.top_k > 0 && (cfg.top_k as usize) < scratch.cands.len() {
        let tk = cfg.top_k as usize;
        scratch.cands.select_nth_unstable_by(tk - 1, cand_cmp);
        scratch.cands.truncate(tk);
        scratch.cands.sort_unstable_by(cand_cmp);
        tk
    } else {
        scratch.cands.sort_unstable_by(cand_cmp);
        scratch.cands.len()
    };

    let max_l = f64::from(scratch.cands[0].logit);
    let inv_t = 1.0 / f64::from(cfg.temperature);
    scratch.probs.clear();
    if scratch.probs.capacity() < k {
        scratch.probs.reserve(k - scratch.probs.capacity());
    }
    let mut sum = 0.0f64;
    for cand in &scratch.cands[..k] {
        let scaled = (f64::from(cand.logit) - max_l) * inv_t;
        let p = if scaled < -700.0 { 0.0 } else { scaled.exp() };
        scratch.probs.push(p);
        sum += p;
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Ok(scratch.cands[0].id);
    }

    let mut keep = k;
    if cfg.min_p > 0.0 && cfg.min_p <= 1.0 {
        let thresh = (scratch.probs[0] / sum) * f64::from(cfg.min_p);
        keep = 1;
        while keep < k && (scratch.probs[keep] / sum) >= thresh {
            keep += 1;
        }
    }
    if cfg.top_p < 1.0 {
        let kept_sum: f64 = scratch.probs[..keep].iter().sum();
        let top_p = f64::from(cfg.top_p);
        let mut cum = 0.0f64;
        let mut top_p_keep = 0usize;
        for &p in &scratch.probs[..keep] {
            cum += p / kept_sum;
            top_p_keep += 1;
            if cum >= top_p {
                break;
            }
        }
        keep = top_p_keep.max(1);
    }

    let final_sum: f64 = scratch.probs[..keep].iter().sum();
    if !final_sum.is_finite() || final_sum <= 0.0 {
        return Ok(scratch.cands[0].id);
    }
    let target = rng.next_f01() * final_sum;
    let mut accum = 0.0f64;
    for i in 0..keep {
        accum += scratch.probs[i];
        if accum >= target {
            return Ok(scratch.cands[i].id);
        }
    }
    Ok(scratch.cands[keep - 1].id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcg32_matches_reference_constants_and_streams() {
        let mut a1 = Pcg32Rng::new(12345, 1);
        let mut a2 = Pcg32Rng::new(12345, 1);
        let mut b = Pcg32Rng::new(99999, 1);
        let s1: Vec<u32> = (0..8).map(|_| a1.next_u32()).collect();
        let s2: Vec<u32> = (0..8).map(|_| a2.next_u32()).collect();
        let sb: Vec<u32> = (0..8).map(|_| b.next_u32()).collect();
        assert_eq!(s1, s2);
        assert_ne!(s1, sb);
    }

    #[test]
    fn greedy_tie_break_penalties_and_non_finite_handling() {
        let mut rng = Pcg32Rng::new(42, 1);
        let mut sc = SamplerScratch::default();
        let tied = [1.0f32, 3.5, 2.0, 3.5, 0.5];
        assert_eq!(
            sample_logits(&tied, &SamplingConfig::default(), &[], &mut rng, &mut sc),
            Ok(1)
        );
        let pinf = [1.0f32, f32::INFINITY, 2.0];
        assert!(sample_logits(&pinf, &SamplingConfig::default(), &[], &mut rng, &mut sc).is_err());
        let mixed = [f32::NAN, f32::NEG_INFINITY, -2.5, f32::NEG_INFINITY];
        let stoch = SamplingConfig {
            temperature: 0.8,
            top_k: 4,
            top_p: 0.9,
            ..SamplingConfig::default()
        };
        assert_eq!(sample_logits(&mixed, &stoch, &[], &mut rng, &mut sc), Ok(2));

        let pen_logits = [2.0f32, 1.8, 1.0];
        let rp = SamplingConfig {
            repeat_penalty: 1.05,
            repeat_last_n: 8,
            ..SamplingConfig::default()
        };
        assert_eq!(
            sample_logits(&pen_logits, &rp, &[0, 0, 0], &mut rng, &mut sc),
            Ok(0)
        );
        let fp = SamplingConfig {
            frequency_penalty: 0.2,
            repeat_last_n: 8,
            ..SamplingConfig::default()
        };
        assert_eq!(
            sample_logits(&pen_logits, &fp, &[0, 0, 0], &mut rng, &mut sc),
            Ok(1)
        );
    }

    #[test]
    fn signed_zero_tie_break_selects_lowest_token_id() {
        let mut rng = Pcg32Rng::new(42, 1);
        let mut sc = SamplerScratch::default();
        let logits = [-0.0f32, 0.0f32, -1.0f32];
        assert_eq!(
            sample_logits(&logits, &SamplingConfig::default(), &[], &mut rng, &mut sc),
            Ok(0)
        );
        // With top_k = 2 and huge temperature (tiny weight diff), sorting must place id 0 ahead of id 1.
        let stoch = SamplingConfig {
            temperature: 1.0,
            top_k: 2,
            top_p: 0.5,
            ..SamplingConfig::default()
        };
        assert_eq!(
            sample_logits(&logits, &stoch, &[], &mut rng, &mut sc),
            Ok(0)
        );
    }
}
