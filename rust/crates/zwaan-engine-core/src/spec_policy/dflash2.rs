//! Pure-Rust DFlash2 header inspection and Viterbi DP path walk.
//! Exact parity with `engine/src/zwaan_spec_dflash2_header.cpp`.

use crate::gguf::GgufKvStore;
use crate::tokenizer::FnvHashMap;

use super::SpecStatus;

pub struct DFlash2TensorRef<'a> {
    pub name: &'a [u8],
    pub ne: [i64; 4],
    pub nbytes: u64,
}

#[derive(Debug, Clone)]
pub struct DFlash2Info {
    pub n_embd: i32,
    pub n_vocab: i32,
    pub n_draft_vocab: i32,
    pub n_layers: i32,
    pub n_head: i32,
    pub n_head_kv: i32,
    pub head_dim: i32,
    pub n_ff: i32,
    pub block_size: i32,
    pub conv_kernel_size: i32,
    pub conv_group_size: i32,
    pub selector_rank: i32,
    pub selector_top_k: i32,
    pub mask_token_id: i32,
    pub causal: bool,
    pub sliding_window: i32,
    pub rope_sections: [i32; 4],
    pub softcap_post: bool,
    pub has_own_tok_embd: bool,
    pub has_own_output: bool,
    pub has_d2t: bool,
    pub rms_eps: f32,
    pub rope_freq_base: f32,
    pub embd_scale: f32,
    pub attn_scale: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
    pub hidden_act: i32,
    pub weight_bytes: u64,
    pub kv_bytes: u64,
    pub scratch_bytes: u64,
    pub target_layers: Vec<i32>,
    pub is_swa_layer: Vec<u8>,
}

impl Default for DFlash2Info {
    fn default() -> Self {
        Self {
            n_embd: 0,
            n_vocab: 0,
            n_draft_vocab: 0,
            n_layers: 0,
            n_head: 0,
            n_head_kv: 0,
            head_dim: 0,
            n_ff: 0,
            block_size: 0,
            conv_kernel_size: 0,
            conv_group_size: 0,
            selector_rank: 0,
            selector_top_k: 0,
            mask_token_id: -1,
            causal: true,
            sliding_window: 0,
            rope_sections: [0; 4],
            softcap_post: false,
            has_own_tok_embd: false,
            has_own_output: false,
            has_d2t: false,
            rms_eps: 1e-5,
            rope_freq_base: 10000.0,
            embd_scale: 0.0,
            attn_scale: 0.0,
            logit_scale: 0.0,
            logit_softcap: 0.0,
            hidden_act: 0,
            weight_bytes: 0,
            kv_bytes: 0,
            scratch_bytes: 0,
            target_layers: Vec::new(),
            is_swa_layer: Vec::new(),
        }
    }
}

pub fn dflash2_dp_path_walk(
    block_size: i32,
    top_k: i32,
    cand_ids_f32: &[f32],
    pair_scores: &[f32],
) -> Vec<i32> {
    if block_size <= 1 || top_k <= 0 {
        return Vec::new();
    }
    let tk = top_k as usize;
    let bsz = block_size as usize;
    let kk = match tk.checked_mul(tk) {
        Some(v) => v,
        None => return Vec::new(),
    };
    let need_cand = match bsz.checked_mul(tk) {
        Some(v) => v,
        None => return Vec::new(),
    };
    let need_pair = match bsz.checked_mul(kk) {
        Some(v) => v,
        None => return Vec::new(),
    };
    if cand_ids_f32.len() < need_cand || pair_scores.len() < need_pair {
        return Vec::new();
    }

    let mut dp_prev = vec![0.0f64; tk];
    let mut dp_cur = vec![0.0f64; tk];
    let mut back = vec![0i32; need_cand];

    for j in 0..tk {
        dp_prev[j] = f64::from(pair_scores[kk + j]);
    }
    for p in 2..bsz {
        let mat = &pair_scores[p * kk..(p + 1) * kk];
        for (j, cur_slot) in dp_cur.iter_mut().enumerate().take(tk) {
            let mut best_s = f64::NEG_INFINITY;
            let mut best_i = 0i32;
            for (i, &prev_s) in dp_prev.iter().enumerate().take(tk) {
                let s = prev_s + f64::from(mat[i * tk + j]);
                if s > best_s {
                    best_s = s;
                    best_i = i as i32;
                }
            }
            *cur_slot = best_s;
            back[p * tk + j] = best_i;
        }
        std::mem::swap(&mut dp_prev, &mut dp_cur);
    }

    let mut best_last = 0usize;
    for j in 1..tk {
        if dp_prev[j] > dp_prev[best_last] {
            best_last = j;
        }
    }
    let mut path = vec![0i32; bsz - 1];
    let mut cur = best_last;
    for p in (1..bsz).rev() {
        let cid = f64::from(cand_ids_f32[p * tk + cur]);
        path[p - 1] = cid.round() as i32;
        if p > 1 {
            cur = back[p * tk + cur] as usize;
        }
    }
    path
}

fn df_u32(kv: &GgufKvStore, key: &[u8]) -> Option<u32> {
    let v = kv.kv_u64(key)?;
    u32::try_from(v).ok()
}

fn df_f32(kv: &GgufKvStore, key: &[u8], dst: &mut f32) {
    if let Some(v) = kv.kv_f64(key) {
        *dst = v as f32;
    }
}

pub fn inspect_dflash2_header(
    kv: &GgufKvStore,
    tensors: &[DFlash2TensorRef<'_>],
) -> Result<DFlash2Info, (SpecStatus, String)> {
    let arch = kv.kv_bytes(b"general.architecture");
    if arch != Some(b"dflash".as_slice()) {
        return Err((
            SpecStatus::Unsupported,
            "not a dflash architecture GGUF".to_string(),
        ));
    }
    let mut tmap: FnvHashMap<&[u8], &DFlash2TensorRef<'_>> = FnvHashMap::default();
    tmap.reserve(tensors.len());
    for t in tensors {
        tmap.insert(t.name, t);
    }
    if !tmap.contains_key(b"selector_hidden.weight".as_slice()) {
        return Err((
            SpecStatus::Unsupported,
            "dflash GGUF lacks selector_hidden.weight (not DFlash2)".to_string(),
        ));
    }
    if tmap.contains_key(b"blk.0.ctx_mix.weight".as_slice())
        && (!tmap.contains_key(b"fc.weight".as_slice())
            || !tmap.contains_key(b"enc.output_norm.weight".as_slice()))
    {
        return Err((
            SpecStatus::Unsupported,
            "dflash2_ctx_mix_unsupported: per-layer ctx_mix draft lacks shared fc/enc.output_norm"
                .to_string(),
        ));
    }

    let (
        Some(n_embd),
        Some(n_layer),
        Some(n_head),
        Some(bsz),
        Some(cks),
        Some(cgs),
        Some(rank),
        Some(top_k),
    ) = (
        df_u32(kv, b"dflash.embedding_length").filter(|&v| v > 0),
        df_u32(kv, b"dflash.block_count").filter(|&v| v > 0),
        df_u32(kv, b"dflash.attention.head_count").filter(|&v| v > 0),
        df_u32(kv, b"dflash.block_size").filter(|&v| v >= 2),
        df_u32(kv, b"dflash.conv_kernel_size").filter(|&v| v > 0),
        df_u32(kv, b"dflash.conv_group_size").filter(|&v| v > 0),
        df_u32(kv, b"dflash.selector_rank").filter(|&v| v > 0),
        df_u32(kv, b"dflash.selector_top_k").filter(|&v| v > 0),
    )
    else {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 GGUF missing required geometry/conv/selector metadata".to_string(),
        ));
    };

    if !n_embd.is_multiple_of(cgs) {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 embedding_length must be divisible by conv_group_size".to_string(),
        ));
    }
    if u64::from(n_embd) < u64::from(top_k) * (u64::from(top_k) + 1) {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 embedding_length too small for selector lattice top_k*(top_k+1)".to_string(),
        ));
    }
    let n_head_kv = df_u32(kv, b"dflash.attention.head_count_kv")
        .filter(|&v| v > 0)
        .unwrap_or(n_head);
    let head_dim = df_u32(kv, b"dflash.attention.key_length")
        .filter(|&v| v > 0)
        .unwrap_or(n_embd / n_head);
    if head_dim == 0 || !head_dim.is_multiple_of(2) || !n_head.is_multiple_of(n_head_kv) {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 invalid attention head geometry".to_string(),
        ));
    }
    let n_ff = df_u32(kv, b"dflash.feed_forward_length")
        .filter(|&v| v > 0)
        .unwrap_or(n_embd.saturating_mul(4));

    const GLOBAL_REQ: &[&[u8]] = &[
        b"fc.weight",
        b"enc.output_norm.weight",
        b"output_norm.weight",
        b"selector_predecessor.weight",
        b"selector_successor.weight",
        b"selector_hidden.weight",
    ];
    for &nm in GLOBAL_REQ {
        if !tmap.contains_key(nm) {
            return Err((
                SpecStatus::InvalidArgument,
                format!("missing DFlash2 tensor: {}", String::from_utf8_lossy(nm)),
            ));
        }
    }
    const LAYER_REQ: &[&str] = &[
        "attn_norm.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_output.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
        "attn_conv_base",
        "attn_conv_proj.weight",
        "ffn_conv_base",
        "ffn_conv_proj.weight",
    ];
    for il in 0..n_layer {
        for suf in LAYER_REQ {
            let full = format!("blk.{il}.{suf}");
            if !tmap.contains_key(full.as_bytes()) {
                return Err((
                    SpecStatus::InvalidArgument,
                    format!("missing DFlash2 tensor: {full}"),
                ));
            }
        }
    }

    let Some(tl) = kv
        .kv_i64_array(b"dflash.target_layers")
        .filter(|v| !v.is_empty())
    else {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 requires non-empty dflash.target_layers".to_string(),
        ));
    };
    let mut target_layers = Vec::with_capacity(tl.len());
    for id in tl {
        if id < 0 {
            return Err((
                SpecStatus::InvalidArgument,
                "DFlash2 target_layers entry must be non-negative".to_string(),
            ));
        }
        target_layers.push(id as i32);
    }

    let Some(mask_tok) =
        df_u32(kv, b"tokenizer.ggml.mask_token_id").filter(|&v| v <= i32::MAX as u32)
    else {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 requires non-negative INT32 tokenizer.ggml.mask_token_id".to_string(),
        ));
    };

    let mut info = DFlash2Info {
        n_embd: n_embd as i32,
        n_layers: n_layer as i32,
        n_head: n_head as i32,
        n_head_kv: n_head_kv as i32,
        head_dim: head_dim as i32,
        n_ff: n_ff as i32,
        block_size: bsz as i32,
        conv_kernel_size: cks as i32,
        conv_group_size: cgs as i32,
        selector_rank: rank as i32,
        selector_top_k: top_k as i32,
        mask_token_id: mask_tok as i32,
        causal: kv.kv_bool(b"dflash.attention.causal").unwrap_or(true),
        target_layers,
        ..DFlash2Info::default()
    };

    let swa = df_u32(kv, b"dflash.attention.sliding_window").unwrap_or(0);
    info.sliding_window = swa as i32;
    if let Some(pat) = kv
        .kv_i64_array(b"dflash.attention.sliding_window_pattern")
        .filter(|p| p.len() == n_layer as usize)
    {
        info.is_swa_layer = pat.into_iter().map(|v| u8::from(v != 0)).collect();
    } else {
        info.is_swa_layer = vec![u8::from(swa > 0); n_layer as usize];
    }

    let rsecs = kv
        .kv_i64_array(b"dflash.rope.dimension_sections")
        .or_else(|| kv.kv_i64_array(b"dflash.rope.sections"));
    if let Some(rs) = rsecs.filter(|v| v.len() >= 4) {
        for i in 0..4 {
            info.rope_sections[i] = rs[i] as i32;
        }
    }

    df_f32(
        kv,
        b"dflash.attention.layer_norm_rms_epsilon",
        &mut info.rms_eps,
    );
    df_f32(kv, b"dflash.rope.freq_base", &mut info.rope_freq_base);
    df_f32(kv, b"dflash.embedding_scale", &mut info.embd_scale);
    df_f32(kv, b"dflash.attention.scale", &mut info.attn_scale);
    df_f32(kv, b"dflash.logit_scale", &mut info.logit_scale);
    df_f32(
        kv,
        b"dflash.final_logit_softcapping",
        &mut info.logit_softcap,
    );
    if let Some(sp) = kv.kv_bool(b"dflash.selector_softcap_after_correction") {
        info.softcap_post = sp;
    }
    if let Some(act_b) = kv.kv_bytes(b"dflash.hidden_act") {
        match act_b {
            b"gelu" | b"gelu_pytorch_tanh" => info.hidden_act = 1,
            b"silu" => {}
            _ => {
                return Err((
                    SpecStatus::Unsupported,
                    format!(
                        "unsupported DFlash2 hidden_act: {}",
                        String::from_utf8_lossy(act_b)
                    ),
                ));
            }
        }
    }

    info.n_vocab = df_u32(kv, b"dflash.vocab_size").unwrap_or(0) as i32;
    if let Some(d2t_t) = tmap.get(b"d2t".as_slice()) {
        info.has_d2t = true;
        info.n_draft_vocab = d2t_t.ne[0] as i32;
    } else if let Some(out_t) = tmap.get(b"output.weight".as_slice()) {
        info.n_draft_vocab = out_t.ne[1] as i32;
        if info.n_vocab == 0 {
            info.n_vocab = info.n_draft_vocab;
        }
    } else if let Some(emb_t) = tmap.get(b"token_embd.weight".as_slice()) {
        info.n_draft_vocab = emb_t.ne[1] as i32;
        if info.n_vocab == 0 {
            info.n_vocab = info.n_draft_vocab;
        }
    }
    if info.n_vocab > 0 && info.mask_token_id >= info.n_vocab {
        return Err((
            SpecStatus::InvalidArgument,
            "DFlash2 tokenizer.ggml.mask_token_id out of vocab bounds".to_string(),
        ));
    }
    info.has_own_tok_embd = tmap.contains_key(b"token_embd.weight".as_slice());
    info.has_own_output = tmap.contains_key(b"output.weight".as_slice());

    let mut wbytes = 0u64;
    for t in tensors {
        wbytes = wbytes.checked_add(t.nbytes).ok_or_else(|| {
            (
                SpecStatus::AdmissionRejected,
                "DFlash2 weight byte calculation overflow".to_string(),
            )
        })?;
    }
    info.weight_bytes = wbytes;
    info.scratch_bytes = u64::from(bsz) * u64::from(n_embd) * 32 * 4;
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{KvArray, KvValue};

    #[test]
    fn viterbi_dp_picks_optimal_path() {
        // block_size=3, top_k=2
        let cand_ids = [
            0.0f32, 0.0, // p=0 unused
            10.0, 20.0, // p=1
            30.0, 40.0, // p=2
        ];
        // p=1 scores: 1.0 for j=0, 2.0 for j=1
        // p=2 scores: from i=0->j=0: 100.0 (total 101.0), others small
        let pairs = [
            0.0f32, 0.0, 0.0, 0.0, // p=0
            1.0, 2.0, 1.0, 2.0, // p=1
            100.0, 0.0, 0.0, 1.0, // p=2
        ];
        assert_eq!(dflash2_dp_path_walk(3, 2, &cand_ids, &pairs), vec![10, 30]);
        assert!(dflash2_dp_path_walk(1, 2, &cand_ids, &pairs).is_empty());
    }

    #[test]
    fn inspect_dflash2_header_checks_required_fields_and_tensors() {
        let mut kv = GgufKvStore::default();
        kv.insert(
            b"general.architecture".to_vec(),
            KvValue::Str(b"dflash".to_vec()),
        )
        .unwrap();
        kv.insert(b"dflash.embedding_length".to_vec(), KvValue::U32(32))
            .unwrap();
        kv.insert(b"dflash.block_count".to_vec(), KvValue::U32(1))
            .unwrap();
        kv.insert(b"dflash.attention.head_count".to_vec(), KvValue::U32(2))
            .unwrap();
        kv.insert(b"dflash.block_size".to_vec(), KvValue::U32(4))
            .unwrap();
        kv.insert(b"dflash.conv_kernel_size".to_vec(), KvValue::U32(3))
            .unwrap();
        kv.insert(b"dflash.conv_group_size".to_vec(), KvValue::U32(8))
            .unwrap();
        kv.insert(b"dflash.selector_rank".to_vec(), KvValue::U32(4))
            .unwrap();
        kv.insert(b"dflash.selector_top_k".to_vec(), KvValue::U32(4))
            .unwrap();
        kv.insert(
            b"dflash.target_layers".to_vec(),
            KvValue::Array(KvArray::I64(vec![0, 1])),
        )
        .unwrap();
        kv.insert(b"tokenizer.ggml.mask_token_id".to_vec(), KvValue::U32(5))
            .unwrap();
        let names = [
            "fc.weight",
            "enc.output_norm.weight",
            "output_norm.weight",
            "selector_predecessor.weight",
            "selector_successor.weight",
            "selector_hidden.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.0.attn_output.weight",
            "blk.0.ffn_norm.weight",
            "blk.0.ffn_gate.weight",
            "blk.0.ffn_up.weight",
            "blk.0.ffn_down.weight",
            "blk.0.attn_conv_base",
            "blk.0.attn_conv_proj.weight",
            "blk.0.ffn_conv_base",
            "blk.0.ffn_conv_proj.weight",
        ];
        let refs: Vec<DFlash2TensorRef<'_>> = names
            .iter()
            .map(|n| DFlash2TensorRef {
                name: n.as_bytes(),
                ne: [32, 32, 1, 1],
                nbytes: 128,
            })
            .collect();
        let info = inspect_dflash2_header(&kv, &refs).expect("valid synthetic DFlash2");
        assert_eq!(info.weight_bytes, 20 * 128);
        assert_eq!(info.n_ff, 128);
        assert_eq!(info.mask_token_id, 5);
        assert_eq!(info.target_layers, vec![0, 1]);
        assert!(inspect_dflash2_header(&kv, &refs[..3]).is_err());
    }
}
