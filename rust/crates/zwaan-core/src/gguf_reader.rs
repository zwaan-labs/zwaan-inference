//! Bounded, DoS-safe binary GGUF v2/v3 header, KV metadata, multi-shard discovery,
//! and tensor table reader.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

use crate::error::{Result, ZwaanError};

const MAX_KV_ENTRIES: u64 = 1_000_000;
const MAX_TENSORS: u64 = 1_000_000;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_LEN: u64 = 10_000_000;
const MAX_INTERESTING_ARRAY_LEN: usize = 512;
const MAX_TENSOR_DIMS: u32 = 16;
const MAX_NESTED_ARRAY_DEPTH: u8 = 4;
const MAX_SPLIT_SHARDS: usize = 64;

const SCALAR_SUFFIXES: &[&str] = &[
    ".block_count",
    ".embedding_length",
    ".embedding_length_per_layer",
    ".context_length",
    ".vocab_size",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
    ".attention.key_length_swa",
    ".attention.value_length_swa",
    ".attention.sliding_window",
    ".attention.causal",
    ".attention.indexer.head_count",
    ".attention.indexer.key_length",
    ".attention.indexer.top_k",
    ".full_attention_interval",
    ".hyper_connection.count",
    ".ple.ngram_size",
    ".ple.heads_per_ngram",
    ".pooling_type",
    ".nextn_predict_layers",
    ".expert_count",
    ".expert_used_count",
    ".loop.start",
    ".loop.end",
    ".loop.count",
    ".ssm.conv_kernel",
    ".ssm.inner_size",
    ".ssm.state_size",
    ".ssm.time_step_rank",
    ".ssm.group_count",
    ".wkv.head_size",
    ".token_shift_count",
    ".shortconv.l_cache",
    "split.count",
    "split.no",
    "clip.has_vision_encoder",
    "clip.vision.projection_dim",
];

const ARRAY_SUFFIXES: &[&str] = &[
    ".attention.head_count_kv",
    ".attention.sliding_window_pattern",
    ".attention.compress_ratios",
    ".attention.recurrent_layers",
    ".ple.layers",
];

const STRING_KEYS: &[&str] = &[
    "general.architecture",
    "general.type",
    "adapter.type",
    "general.name",
    "general.basename",
    "general.base_model.0.name",
    "general.base_model.0.repo_url",
    "clip.projector_type",
];

#[derive(Debug)]
pub(crate) enum MetaVal {
    Str(String),
    Int(i64),
    IntArray(Vec<i64>),
}

pub(crate) struct ParsedGgufHeader {
    pub file_len: u64,
    pub data_start: u64,
    pub meta: BTreeMap<String, MetaVal>,
    pub tensors: Vec<(u64, String, u32)>,
    pub tensor_shapes: Option<BTreeMap<String, Vec<u64>>>,
}

/// Aggregated tensor table across single-file or multi-shard (`*-00001-of-0000N.gguf`) GGUF models.
pub(crate) struct ParsedGgufModel {
    pub meta: BTreeMap<String, MetaVal>,
    /// `(byte_size, tensor_name, ggml_type)` computed accurately per shard.
    pub sized_tensors: Vec<(u64, String, u32)>,
    pub tensor_shapes: Option<BTreeMap<String, Vec<u64>>>,
    pub shard_count: usize,
}

fn scalar_size(vtype: u32) -> Option<u64> {
    zwaan_engine_core::gguf::parser::scalar_elem_size(vtype)
}

fn is_int_type(vtype: u32) -> bool {
    matches!(vtype, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11)
}

struct BoundedReader {
    inner: BufReader<File>,
    file_len: u64,
    pos: u64,
}

impl BoundedReader {
    fn new(file: File, file_len: u64) -> Self {
        Self {
            inner: BufReader::with_capacity(64 * 1024, file),
            file_len,
            pos: 0,
        }
    }

    fn pos(&self) -> u64 {
        self.pos
    }

    fn ensure_remaining(&self, need: u64) -> Result<()> {
        let cur = self.pos;
        let end = cur
            .checked_add(need)
            .ok_or_else(|| ZwaanError::InvalidGguf("offset overflow".into()))?;
        if end > self.file_len {
            return Err(ZwaanError::InvalidGguf(format!(
                "unexpected EOF: need {need} bytes at {cur}, file size {}",
                self.file_len
            )));
        }
        Ok(())
    }

    fn read_exact_bytes<const N: usize>(&mut self) -> Result<[u8; N]> {
        self.ensure_remaining(N as u64)?;
        let mut buf = [0u8; N];
        self.inner.read_exact(&mut buf)?;
        self.pos += N as u64;
        Ok(buf)
    }

    fn skip_bytes(&mut self, n: u64) -> Result<()> {
        self.ensure_remaining(n)?;
        if n == 0 {
            return Ok(());
        }
        let off = i64::try_from(n)
            .map_err(|_| ZwaanError::InvalidGguf("skip offset exceeds i64".into()))?;
        self.inner.seek_relative(off)?;
        self.pos += n;
        Ok(())
    }

    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_exact_bytes::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_exact_bytes::<8>()?))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err(ZwaanError::InvalidGguf(format!(
                "string length {len} exceeds cap {MAX_STRING_BYTES}"
            )));
        }
        self.ensure_remaining(len)?;
        let mut buf = vec![0u8; len as usize];
        self.inner.read_exact(&mut buf)?;
        self.pos += len;
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn skip_string(&mut self) -> Result<()> {
        let len = self.read_u64()?;
        if len > MAX_STRING_BYTES {
            return Err(ZwaanError::InvalidGguf(format!(
                "string length {len} exceeds cap {MAX_STRING_BYTES}"
            )));
        }
        self.skip_bytes(len)
    }

    fn read_int_scalar(&mut self, vtype: u32) -> Result<i64> {
        let v = match vtype {
            0 => i64::from(self.read_exact_bytes::<1>()?[0]),
            1 => i64::from(self.read_exact_bytes::<1>()?[0] as i8),
            2 => i64::from(u16::from_le_bytes(self.read_exact_bytes::<2>()?)),
            3 => i64::from(i16::from_le_bytes(self.read_exact_bytes::<2>()?)),
            4 => i64::from(u32::from_le_bytes(self.read_exact_bytes::<4>()?)),
            5 => i64::from(i32::from_le_bytes(self.read_exact_bytes::<4>()?)),
            7 => i64::from(self.read_exact_bytes::<1>()?[0] != 0),
            10 => {
                let raw = u64::from_le_bytes(self.read_exact_bytes::<8>()?);
                i64::try_from(raw).unwrap_or(i64::MAX)
            }
            11 => i64::from_le_bytes(self.read_exact_bytes::<8>()?),
            other => {
                return Err(ZwaanError::InvalidGguf(format!(
                    "expected integer GGUF type, got {other}"
                )))
            }
        };
        Ok(v)
    }

    fn skip_value(&mut self, vtype: u32, depth: u8) -> Result<()> {
        if let Some(sz) = scalar_size(vtype) {
            self.skip_bytes(sz)
        } else if vtype == 8 {
            self.skip_string()
        } else if vtype == 9 {
            if depth >= MAX_NESTED_ARRAY_DEPTH {
                return Err(ZwaanError::InvalidGguf(
                    "nested GGUF array depth exceeded".into(),
                ));
            }
            let et = self.read_u32()?;
            let cnt = self.read_u64()?;
            if cnt > MAX_ARRAY_LEN {
                return Err(ZwaanError::InvalidGguf(format!(
                    "array length {cnt} exceeds cap {MAX_ARRAY_LEN}"
                )));
            }
            if let Some(esz) = scalar_size(et) {
                let total = esz
                    .checked_mul(cnt)
                    .ok_or_else(|| ZwaanError::InvalidGguf("array byte size overflow".into()))?;
                self.skip_bytes(total)
            } else {
                for _ in 0..cnt {
                    self.skip_value(et, depth + 1)?;
                }
                Ok(())
            }
        } else {
            Err(ZwaanError::InvalidGguf(format!(
                "unknown GGUF metadata value type {vtype}"
            )))
        }
    }
}

pub(crate) fn parse_gguf_header(
    path: &Path,
    include_tensor_shapes: bool,
) -> Result<ParsedGgufHeader> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    if file_len < 24 {
        return Err(ZwaanError::InvalidGguf(format!(
            "file too small ({file_len} bytes)"
        )));
    }
    let mut r = BoundedReader::new(file, file_len);
    let magic = r.read_exact_bytes::<4>()?;
    if &magic != b"GGUF" {
        return Err(ZwaanError::InvalidGguf(
            "invalid magic (expected GGUF)".into(),
        ));
    }
    let version = r.read_u32()?;
    if version != 2 && version != 3 {
        return Err(ZwaanError::InvalidGguf(format!(
            "unsupported GGUF version {version}"
        )));
    }
    let n_tensors = r.read_u64()?;
    let n_kv = r.read_u64()?;
    if n_kv > MAX_KV_ENTRIES {
        return Err(ZwaanError::InvalidGguf(format!(
            "n_kv {n_kv} exceeds cap {MAX_KV_ENTRIES}"
        )));
    }
    if n_tensors > MAX_TENSORS {
        return Err(ZwaanError::InvalidGguf(format!(
            "n_tensors {n_tensors} exceeds cap {MAX_TENSORS}"
        )));
    }

    let mut meta: BTreeMap<String, MetaVal> = BTreeMap::new();
    for _ in 0..n_kv {
        let key = r.read_string()?;
        let vt = r.read_u32()?;
        if vt == 8 && STRING_KEYS.contains(&key.as_str()) {
            let val = r.read_string()?;
            meta.insert(key, MetaVal::Str(val));
        } else if is_int_type(vt) && SCALAR_SUFFIXES.iter().any(|s| key.ends_with(s)) {
            let val = r.read_int_scalar(vt)?;
            meta.insert(key, MetaVal::Int(val));
        } else if vt == 9 && ARRAY_SUFFIXES.iter().any(|s| key.ends_with(s)) {
            let et = r.read_u32()?;
            let cnt = r.read_u64()?;
            if cnt > MAX_ARRAY_LEN {
                return Err(ZwaanError::InvalidGguf(format!(
                    "array length {cnt} exceeds cap {MAX_ARRAY_LEN}"
                )));
            }
            if is_int_type(et) && cnt <= MAX_INTERESTING_ARRAY_LEN as u64 {
                let mut arr = Vec::with_capacity(cnt as usize);
                for _ in 0..cnt {
                    arr.push(r.read_int_scalar(et)?);
                }
                meta.insert(key, MetaVal::IntArray(arr));
            } else if let Some(esz) = scalar_size(et) {
                let total = esz
                    .checked_mul(cnt)
                    .ok_or_else(|| ZwaanError::InvalidGguf("array byte size overflow".into()))?;
                r.skip_bytes(total)?;
            } else {
                for _ in 0..cnt {
                    r.skip_value(et, 1)?;
                }
            }
        } else {
            r.skip_value(vt, 0)?;
        }
    }

    let mut tensors: Vec<(u64, String, u32)> = Vec::with_capacity(n_tensors.min(65536) as usize);
    let mut tensor_shapes: Option<BTreeMap<String, Vec<u64>>> =
        include_tensor_shapes.then(BTreeMap::new);

    for _ in 0..n_tensors {
        let tname = r.read_string()?;
        let nd = r.read_u32()?;
        if nd > MAX_TENSOR_DIMS {
            return Err(ZwaanError::InvalidGguf(format!(
                "tensor {tname:?} has {nd} dims (max {MAX_TENSOR_DIMS})"
            )));
        }
        if let Some(shapes) = tensor_shapes.as_mut() {
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(r.read_u64()?);
            }
            shapes.insert(tname.clone(), dims);
        } else {
            let skip = u64::from(nd)
                .checked_mul(8)
                .ok_or_else(|| ZwaanError::InvalidGguf("dim byte skip overflow".into()))?;
            r.skip_bytes(skip)?;
        }
        let ttype = r.read_u32()?;
        let off = r.read_u64()?;
        tensors.push((off, tname, ttype));
    }

    let header_end = r.pos();
    let data_start = header_end
        .checked_add(31)
        .ok_or_else(|| ZwaanError::InvalidGguf("data_start overflow".into()))?
        & !31u64;

    Ok(ParsedGgufHeader {
        file_len,
        data_start,
        meta,
        tensors,
        tensor_shapes,
    })
}

/// Sum total on-disk bytes across a single-file or multi-shard split GGUF model.
pub(crate) fn total_model_disk_bytes(path: &Path) -> u64 {
    discover_gguf_shards(path, None)
        .into_iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum()
}

fn compute_shard_tensor_sizes(hdr: &mut ParsedGgufHeader) -> Vec<(u64, String, u32)> {
    hdr.tensors.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let tail_limit = hdr.file_len.saturating_sub(hdr.data_start);
    let mut out = Vec::with_capacity(hdr.tensors.len());
    for (idx, (off, name, ttype)) in hdr.tensors.iter().enumerate() {
        let nxt = if idx + 1 < hdr.tensors.len() {
            hdr.tensors[idx + 1].0
        } else {
            (*off).max(tail_limit)
        };
        let sz = nxt.saturating_sub(*off);
        out.push((sz, name.clone(), *ttype));
    }
    out
}

/// Discover sibling split-GGUF shards (`<prefix>-00001-of-0000N.gguf` .. `<prefix>-0000N-of-0000N.gguf`).
pub(crate) fn discover_gguf_shards(path: &Path, split_count_hint: Option<usize>) -> Vec<PathBuf> {
    let hint = split_count_hint.map_or(0, |c| c.min(u32::MAX as usize) as u32);
    let (cands, _, _) = zwaan_engine_core::gguf::shards::discover_gguf_shard_paths(
        &path.to_string_lossy(),
        hint,
        MAX_SPLIT_SHARDS as u32,
    );
    let shards: Vec<PathBuf> = cands
        .into_iter()
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .collect();
    if shards.is_empty() {
        vec![path.to_path_buf()]
    } else {
        shards
    }
}

/// Parse a single-file or multi-shard GGUF model, merging tensor byte sizes and metadata cleanly.
pub(crate) fn parse_gguf_model(
    path: &Path,
    include_tensor_shapes: bool,
) -> Result<ParsedGgufModel> {
    let mut first = parse_gguf_header(path, include_tensor_shapes)?;
    let split_count_meta = match first.meta.get("split.count") {
        Some(MetaVal::Int(v)) if *v > 1 => Some(*v as usize),
        _ => None,
    };
    let shard_paths = discover_gguf_shards(path, split_count_meta);
    if shard_paths.len() <= 1 {
        let sized = compute_shard_tensor_sizes(&mut first);
        return Ok(ParsedGgufModel {
            meta: first.meta,
            sized_tensors: sized,
            tensor_shapes: first.tensor_shapes,
            shard_count: 1,
        });
    }

    let canon_first = std::fs::canonicalize(path).ok();
    let mut merged_tensors = compute_shard_tensor_sizes(&mut first);
    let mut merged_meta = first.meta;
    let mut merged_shapes = first.tensor_shapes;
    let mut loaded_shards = 1usize;

    for sp in shard_paths {
        if canon_first.is_some() && std::fs::canonicalize(&sp).ok() == canon_first {
            continue;
        }
        if let Ok(mut shard_hdr) = parse_gguf_header(&sp, include_tensor_shapes) {
            merged_tensors.extend(compute_shard_tensor_sizes(&mut shard_hdr));
            // Merge any metadata present only on shard 0 (if user pointed at shard 2+).
            for (k, v) in shard_hdr.meta {
                merged_meta.entry(k).or_insert(v);
            }
            if let (Some(dst), Some(src)) = (merged_shapes.as_mut(), shard_hdr.tensor_shapes) {
                dst.extend(src);
            }
            loaded_shards += 1;
        }
    }

    Ok(ParsedGgufModel {
        meta: merged_meta,
        sized_tensors: merged_tensors,
        tensor_shapes: merged_shapes,
        shard_count: loaded_shards,
    })
}
