use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub(super) enum KvVal<'a> {
    Str(&'a str),
    U32(u32),
    U32Arr(&'a [u32]),
}

pub(super) fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

pub(super) fn write_gguf(
    path: &Path,
    kvs: &[(&str, KvVal<'_>)],
    tensors: &[(&str, &[u64], u32, u64)],
    total_bytes: u64,
) {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        push_gguf_str(&mut buf, k);
        match v {
            KvVal::Str(s) => {
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_gguf_str(&mut buf, s);
            }
            KvVal::U32(n) => {
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&n.to_le_bytes());
            }
            KvVal::U32Arr(items) => {
                buf.extend_from_slice(&9u32.to_le_bytes());
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for it in *items {
                    buf.extend_from_slice(&it.to_le_bytes());
                }
            }
        }
    }
    for (name, dims, ttype, off) in tensors {
        push_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&ttype.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
    }
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).unwrap();
    }
    let mut f = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .unwrap();
    f.write_all(&buf).unwrap();
    if total_bytes > buf.len() as u64 {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            const FSCTL_SET_SPARSE: u32 = 0x0009_00C4;
            #[link(name = "kernel32")]
            extern "system" {
                fn DeviceIoControl(
                    device: *mut std::ffi::c_void,
                    control_code: u32,
                    in_buf: *mut std::ffi::c_void,
                    in_len: u32,
                    out_buf: *mut std::ffi::c_void,
                    out_len: u32,
                    bytes_returned: *mut u32,
                    overlapped: *mut std::ffi::c_void,
                ) -> i32;
            }
            let mut returned: u32 = 0;
            // Mark synthetic multi-GiB GGUF fixture sparse on NTFS so set_len() consumes ~0 disk bytes.
            // SAFETY: `f` is an open owned file handle and `returned` is a valid writable `u32`.
            unsafe {
                let ok = DeviceIoControl(
                    f.as_raw_handle(),
                    FSCTL_SET_SPARSE,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    &mut returned,
                    std::ptr::null_mut(),
                );
                if ok == 0 {
                    eprintln!(
                        "warn: DeviceIoControl(FSCTL_SET_SPARSE) failed for {}: {}",
                        path.display(),
                        std::io::Error::last_os_error()
                    );
                }
            }
        }
        f.set_len(total_bytes).unwrap();
    }
}

/// Build a realistic 2-shard synthetic Qwen4-35B-A3B (`qwen4exp`) GGUF:
/// - 40 trunk layers (30 DeltaNet + 10 QSA sparse attention with `compress_ratios=4`)
/// - 256 routed experts (top-8, Q4_K = type 12), ~450 MiB/layer (~18,000 MiB total MoE)
/// - 16 GiB lazy PLE N-gram table (`per_layer_token_embd.weight`) on shard 2
/// - Layer 40 MTP block (`blk.40.*`): 120 MiB non-MoE + 450 MiB MoE experts
pub(super) fn build_qwen4_sharded_fixture(dir: &Path) -> std::path::PathBuf {
    let mib = 1024 * 1024u64;
    let shard1 = dir.join("Qwen4-35B-A3B-Q4_K_M-00001-of-00002.gguf");
    let shard2 = dir.join("Qwen4-35B-A3B-Q4_K_M-00002-of-00002.gguf");

    let compress: Vec<u32> = (0..41)
        .map(|il| if il == 40 || (il + 1) % 4 == 0 { 4 } else { 0 })
        .collect();
    let kvs1 = vec![
        ("general.architecture", KvVal::Str("qwen4exp")),
        ("split.no", KvVal::U32(0)),
        ("split.count", KvVal::U32(2)),
        ("qwen4exp.block_count", KvVal::U32(40)),
        ("qwen4exp.context_length", KvVal::U32(1_048_576)),
        ("qwen4exp.embedding_length", KvVal::U32(2048)),
        ("qwen4exp.embedding_length_per_layer", KvVal::U32(256)),
        ("qwen4exp.full_attention_interval", KvVal::U32(4)),
        ("qwen4exp.attention.head_count", KvVal::U32(16)),
        ("qwen4exp.attention.head_count_kv", KvVal::U32(2)),
        ("qwen4exp.attention.key_length", KvVal::U32(256)),
        ("qwen4exp.attention.value_length", KvVal::U32(256)),
        ("qwen4exp.attention.indexer.head_count", KvVal::U32(4)),
        ("qwen4exp.attention.indexer.key_length", KvVal::U32(128)),
        ("qwen4exp.attention.indexer.top_k", KvVal::U32(2048)),
        (
            "qwen4exp.attention.compress_ratios",
            KvVal::U32Arr(&compress),
        ),
        ("qwen4exp.hyper_connection.count", KvVal::U32(4)),
        ("qwen4exp.ssm.conv_kernel", KvVal::U32(4)),
        ("qwen4exp.ssm.inner_size", KvVal::U32(4096)),
        ("qwen4exp.ssm.state_size", KvVal::U32(128)),
        ("qwen4exp.ssm.time_step_rank", KvVal::U32(32)),
        ("qwen4exp.ssm.group_count", KvVal::U32(16)),
        ("qwen4exp.expert_count", KvVal::U32(256)),
        ("qwen4exp.expert_used_count", KvVal::U32(8)),
        ("qwen4exp.nextn_predict_layers", KvVal::U32(1)),
    ];

    // Shard 1: token_embd + output + layers 0..20
    let mut s1_owned: Vec<(String, Vec<u64>, u32, u64)> = vec![
        ("token_embd.weight".into(), vec![2048, 248320], 12, 0),
        ("output.weight".into(), vec![2048, 248320], 12, 300 * mib),
    ];
    let mut off1 = 600 * mib;
    for il in 0..20 {
        if (il + 1) % 4 == 0 {
            s1_owned.push((
                format!("blk.{il}.attn_qkv.weight"),
                vec![2048, 4096],
                12,
                off1,
            ));
            off1 += 35 * mib;
            s1_owned.push((
                format!("blk.{il}.index_k_proj.weight"),
                vec![2048, 128],
                12,
                off1,
            ));
            off1 += 5 * mib;
        } else {
            s1_owned.push((
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![4, 8192],
                0,
                off1,
            ));
            off1 += 20 * mib;
            s1_owned.push((
                format!("blk.{il}.ssm_beta_alpha_cat.weight"),
                vec![2048, 64],
                12,
                off1,
            ));
            off1 += 20 * mib;
        }
        s1_owned.push((
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![2048, 1024, 256],
            12,
            off1,
        ));
        off1 += 300 * mib;
        s1_owned.push((
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![512, 2048, 256],
            12,
            off1,
        ));
        off1 += 150 * mib;
    }
    let s1_refs: Vec<(&str, &[u64], u32, u64)> = s1_owned
        .iter()
        .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
        .collect();
    write_gguf(&shard1, &kvs1, &s1_refs, off1 + 16 * mib);

    // Shard 2: layers 20..40 + 16 GiB PLE table + layer 40 MTP block
    let kvs2 = vec![("split.no", KvVal::U32(1)), ("split.count", KvVal::U32(2))];
    let mut s2_owned: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
    let mut off2 = 0u64;
    for il in 20..40 {
        if (il + 1) % 4 == 0 {
            s2_owned.push((
                format!("blk.{il}.attn_qkv.weight"),
                vec![2048, 4096],
                12,
                off2,
            ));
            off2 += 35 * mib;
            s2_owned.push((
                format!("blk.{il}.index_k_proj.weight"),
                vec![2048, 128],
                12,
                off2,
            ));
            off2 += 5 * mib;
        } else {
            s2_owned.push((
                format!("blk.{il}.ssm_conv1d.weight"),
                vec![4, 8192],
                0,
                off2,
            ));
            off2 += 20 * mib;
            s2_owned.push((
                format!("blk.{il}.ssm_beta_alpha_cat.weight"),
                vec![2048, 64],
                12,
                off2,
            ));
            off2 += 20 * mib;
        }
        s2_owned.push((
            format!("blk.{il}.ffn_gate_up_exps.weight"),
            vec![2048, 1024, 256],
            12,
            off2,
        ));
        off2 += 300 * mib;
        s2_owned.push((
            format!("blk.{il}.ffn_down_exps.weight"),
            vec![512, 2048, 256],
            12,
            off2,
        ));
        off2 += 150 * mib;
    }
    // 16 GiB lazy PLE table (16384 MiB)
    s2_owned.push((
        "per_layer_token_embd.weight".into(),
        vec![256, 33_554_432],
        8,
        off2,
    ));
    off2 += 16_384 * mib;
    // MTP block (layer 40): 120 MiB non-MoE + 450 MiB MoE experts
    s2_owned.push((
        "blk.40.nextn.eh_proj.weight".into(),
        vec![4096, 2048],
        12,
        off2,
    ));
    off2 += 120 * mib;
    s2_owned.push((
        "blk.40.ffn_gate_up_exps.weight".into(),
        vec![2048, 1024, 256],
        12,
        off2,
    ));
    off2 += 300 * mib;
    s2_owned.push((
        "blk.40.ffn_down_exps.weight".into(),
        vec![512, 2048, 256],
        12,
        off2,
    ));
    off2 += 150 * mib;

    let s2_refs: Vec<(&str, &[u64], u32, u64)> = s2_owned
        .iter()
        .map(|(n, d, t, o)| (n.as_str(), d.as_slice(), *t, *o))
        .collect();
    write_gguf(&shard2, &kvs2, &s2_refs, off2 + 16 * mib);

    shard1
}
