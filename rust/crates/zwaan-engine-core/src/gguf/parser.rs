//! Bounded, DoS-safe pure-Rust GGUF v2/v3 parser reading via positional callbacks
//! with a 64 KiB read-ahead cache. Handles BitNet I2_S (type 36) directly with zero
//! synthetic header rewriting.

use std::ffi::CStr;

use crate::capabilities::{GGML_TYPE_COUNT, WEIGHT_CAPS_C};
use crate::gguf::{
    GgufKvStore, GgufParseOptions, KvArray, KvValue, LoaderError, LoaderErrorCode, ParsedShard,
    ParsedTensor, GGML_TYPE_TQ2_0, GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_FLOAT32,
    GGUF_TYPE_FLOAT64, GGUF_TYPE_INT16, GGUF_TYPE_INT32, GGUF_TYPE_INT64, GGUF_TYPE_INT8,
    GGUF_TYPE_RAW_I2_S, GGUF_TYPE_STRING, GGUF_TYPE_UINT16, GGUF_TYPE_UINT32, GGUF_TYPE_UINT64,
    GGUF_TYPE_UINT8,
};
use crate::tokenizer::{FnvHashMap, FnvHashSet};

const CACHE_BYTES: usize = 65_536;
const MAX_STRING_BYTES: u64 = 64 << 20;
const MAX_ARRAY_LEN: u64 = 10_000_000;

pub type PreadMut<'a> = &'a mut dyn FnMut(u64, &mut [u8]) -> Result<usize, ()>;

struct PreadCursor<'a> {
    pread: PreadMut<'a>,
    file_size: u64,
    max_bytes: u64,
    pos: u64,
    c_off: u64,
    c_len: usize,
    cbuf: Box<[u8; CACHE_BYTES]>,
}

impl<'a> PreadCursor<'a> {
    fn new(pread: PreadMut<'a>, file_size: u64, max_header_bytes: u64) -> Self {
        let max_bytes = file_size.min(max_header_bytes.max(4096));
        Self {
            pread,
            file_size,
            max_bytes,
            pos: 0,
            c_off: 0,
            c_len: 0,
            cbuf: Box::new([0u8; CACHE_BYTES]),
        }
    }

    fn read_bytes(&mut self, out: &mut [u8], label: &str) -> Result<(), LoaderError> {
        let n = out.len();
        if n == 0 {
            return Ok(());
        }
        let nu = n as u64;
        if self.pos > self.max_bytes || nu > self.max_bytes - self.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::HeaderLimitExceeded,
                format!("GGUF metadata/header exceeded cap reading {label}"),
            ));
        }
        if self.pos > self.file_size || nu > self.file_size - self.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::TruncatedFile,
                format!("truncated GGUF reading {label}"),
            ));
        }
        let mut done = 0usize;
        while done < n {
            let cur = self.pos + done as u64;
            let rem = n - done;
            if cur >= self.c_off && cur < self.c_off + self.c_len as u64 {
                let in_buf = (cur - self.c_off) as usize;
                let take = rem.min(self.c_len - in_buf);
                out[done..done + take].copy_from_slice(&self.cbuf[in_buf..in_buf + take]);
                done += take;
                continue;
            }
            if rem >= CACHE_BYTES {
                let got = (self.pread)(cur, &mut out[done..]).map_err(|_| {
                    LoaderError::new(
                        LoaderErrorCode::IoError,
                        format!("I/O error reading {label}"),
                    )
                })?;
                if got == 0 {
                    return Err(LoaderError::new(
                        LoaderErrorCode::TruncatedFile,
                        format!("unexpected EOF reading {label}"),
                    ));
                }
                done += got;
            } else {
                let want = (CACHE_BYTES as u64).min(self.max_bytes - cur) as usize;
                let got = (self.pread)(cur, &mut self.cbuf[..want]).map_err(|_| {
                    LoaderError::new(
                        LoaderErrorCode::IoError,
                        format!("I/O error reading {label}"),
                    )
                })?;
                if got == 0 {
                    return Err(LoaderError::new(
                        LoaderErrorCode::TruncatedFile,
                        format!("unexpected EOF reading {label}"),
                    ));
                }
                self.c_off = cur;
                self.c_len = got;
            }
        }
        self.pos += nu;
        Ok(())
    }

    fn read_exact<const N: usize>(&mut self, label: &str) -> Result<[u8; N], LoaderError> {
        let mut b = [0u8; N];
        self.read_bytes(&mut b, label)?;
        Ok(b)
    }

    fn read_u8(&mut self, label: &str) -> Result<u8, LoaderError> {
        Ok(self.read_exact::<1>(label)?[0])
    }

    fn read_u32(&mut self, label: &str) -> Result<u32, LoaderError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>(label)?))
    }

    fn read_u64(&mut self, label: &str) -> Result<u64, LoaderError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>(label)?))
    }

    fn read_string(&mut self, label: &str) -> Result<Vec<u8>, LoaderError> {
        let len = self.read_u64(label)?;
        if len > MAX_STRING_BYTES || self.pos > self.max_bytes || len > self.max_bytes - self.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidMetadata,
                format!("GGUF string length {len} exceeds safety cap reading {label}"),
            ));
        }
        if len > self.file_size - self.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::TruncatedFile,
                format!("GGUF string length {len} exceeds remaining file size reading {label}"),
            ));
        }
        let mut s = vec![0u8; len as usize];
        if len > 0 {
            self.read_bytes(&mut s, label)?;
        }
        Ok(s)
    }

    fn skip_bytes(&mut self, n: u64, label: &str) -> Result<(), LoaderError> {
        if self.pos > self.max_bytes || n > self.max_bytes - self.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::HeaderLimitExceeded,
                format!("GGUF metadata/header exceeded cap skipping {label}"),
            ));
        }
        if self.pos > self.file_size || n > self.file_size - self.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::TruncatedFile,
                format!("truncated GGUF skipping {label}"),
            ));
        }
        self.pos += n;
        Ok(())
    }
}

pub fn scalar_elem_size(t: u32) -> Option<u64> {
    match t {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn pad_up(v: u64, align: u64) -> Result<u64, LoaderError> {
    if align <= 1 {
        return Ok(v);
    }
    let rem = v % align;
    if rem == 0 {
        return Ok(v);
    }
    v.checked_add(align - rem)
        .ok_or_else(|| LoaderError::new(LoaderErrorCode::IntegerOverflow, "padding overflow"))
}

fn read_array(cur: &mut PreadCursor<'_>, et: u32, cnt: u64) -> Result<KvArray, LoaderError> {
    if cnt > MAX_ARRAY_LEN {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            format!("GGUF array length {cnt} exceeds safety cap"),
        ));
    }
    let c = cnt as usize;
    macro_rules! read_nums {
        ($variant:ident, $ty:ty, $sz:expr, $conv:expr) => {{
            let mut raw = vec![0u8; c * $sz];
            if !raw.is_empty() {
                cur.read_bytes(&mut raw, "array payload")?;
            }
            let mut out = Vec::with_capacity(c);
            for chunk in raw.chunks_exact($sz) {
                out.push($conv(chunk));
            }
            Ok(KvArray::$variant(out))
        }};
    }
    if let Some(es) = scalar_elem_size(et) {
        let total_bytes = cnt.checked_mul(es).ok_or_else(|| {
            LoaderError::new(LoaderErrorCode::IntegerOverflow, "array byte size overflow")
        })?;
        if cur.pos > cur.max_bytes || total_bytes > cur.max_bytes - cur.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::HeaderLimitExceeded,
                "GGUF array exceeds header cap",
            ));
        }
        if total_bytes > cur.file_size - cur.pos {
            return Err(LoaderError::new(
                LoaderErrorCode::TruncatedFile,
                "GGUF array truncated",
            ));
        }
    }
    match et {
        GGUF_TYPE_UINT8 => {
            let mut out = vec![0u8; c];
            if !out.is_empty() {
                cur.read_bytes(&mut out, "u8 array")?;
            }
            Ok(KvArray::U8(out))
        }
        GGUF_TYPE_BOOL => {
            let mut out = vec![0u8; c];
            if !out.is_empty() {
                cur.read_bytes(&mut out, "bool array")?;
            }
            Ok(KvArray::Bool(out))
        }
        GGUF_TYPE_INT8 => {
            let mut raw = vec![0u8; c];
            if !raw.is_empty() {
                cur.read_bytes(&mut raw, "i8 array")?;
            }
            Ok(KvArray::I8(raw.into_iter().map(|b| b as i8).collect()))
        }
        GGUF_TYPE_UINT16 => read_nums!(U16, u16, 2, |b: &[u8]| u16::from_le_bytes([b[0], b[1]])),
        GGUF_TYPE_INT16 => read_nums!(I16, i16, 2, |b: &[u8]| i16::from_le_bytes([b[0], b[1]])),
        GGUF_TYPE_UINT32 => read_nums!(U32, u32, 4, |b: &[u8]| u32::from_le_bytes(
            b.try_into().unwrap()
        )),
        GGUF_TYPE_INT32 => read_nums!(I32, i32, 4, |b: &[u8]| i32::from_le_bytes(
            b.try_into().unwrap()
        )),
        GGUF_TYPE_FLOAT32 => read_nums!(F32, f32, 4, |b: &[u8]| f32::from_le_bytes(
            b.try_into().unwrap()
        )),
        GGUF_TYPE_UINT64 => read_nums!(U64, u64, 8, |b: &[u8]| u64::from_le_bytes(
            b.try_into().unwrap()
        )),
        GGUF_TYPE_INT64 => read_nums!(I64, i64, 8, |b: &[u8]| i64::from_le_bytes(
            b.try_into().unwrap()
        )),
        GGUF_TYPE_FLOAT64 => read_nums!(F64, f64, 8, |b: &[u8]| f64::from_le_bytes(
            b.try_into().unwrap()
        )),
        GGUF_TYPE_STRING => {
            let mut out = Vec::with_capacity(c.min(65536));
            for _ in 0..cnt {
                out.push(cur.read_string("string array element")?);
            }
            Ok(KvArray::Str(out))
        }
        _ => Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            format!("unsupported GGUF array element type {et}"),
        )),
    }
}

fn skip_kv_value(cur: &mut PreadCursor<'_>, vt: u32) -> Result<(), LoaderError> {
    if let Some(sz) = scalar_elem_size(vt) {
        return cur.skip_bytes(sz, "scalar KV");
    }
    match vt {
        GGUF_TYPE_STRING => {
            let len = cur.read_u64("string KV len")?;
            if len > MAX_STRING_BYTES {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    format!("GGUF string length {len} exceeds safety cap"),
                ));
            }
            cur.skip_bytes(len, "string KV")
        }
        GGUF_TYPE_ARRAY => {
            let et = cur.read_u32("array elem type")?;
            let cnt = cur.read_u64("array len")?;
            if cnt > MAX_ARRAY_LEN {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    format!("GGUF array length {cnt} exceeds safety cap"),
                ));
            }
            if let Some(es) = scalar_elem_size(et) {
                let total = cnt.checked_mul(es).ok_or_else(|| {
                    LoaderError::new(LoaderErrorCode::IntegerOverflow, "array byte size overflow")
                })?;
                cur.skip_bytes(total, "array payload")
            } else if et == GGUF_TYPE_STRING {
                for _ in 0..cnt {
                    let sl = cur.read_u64("array string len")?;
                    if sl > MAX_STRING_BYTES {
                        return Err(LoaderError::new(
                            LoaderErrorCode::InvalidMetadata,
                            format!("GGUF array string len {sl} exceeds cap"),
                        ));
                    }
                    cur.skip_bytes(sl, "array string")?;
                }
                Ok(())
            } else {
                Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    format!("unsupported GGUF array element type {et}"),
                ))
            }
        }
        _ => Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            format!("invalid GGUF metadata type {vt}"),
        )),
    }
}

fn read_kv_value(cur: &mut PreadCursor<'_>, vt: u32) -> Result<KvValue, LoaderError> {
    Ok(match vt {
        GGUF_TYPE_UINT8 => KvValue::U8(cur.read_u8("u8 KV")?),
        GGUF_TYPE_INT8 => KvValue::I8(cur.read_u8("i8 KV")? as i8),
        GGUF_TYPE_UINT16 => KvValue::U16(u16::from_le_bytes(cur.read_exact::<2>("u16 KV")?)),
        GGUF_TYPE_INT16 => KvValue::I16(i16::from_le_bytes(cur.read_exact::<2>("i16 KV")?)),
        GGUF_TYPE_UINT32 => KvValue::U32(cur.read_u32("u32 KV")?),
        GGUF_TYPE_INT32 => KvValue::I32(cur.read_u32("i32 KV")? as i32),
        GGUF_TYPE_FLOAT32 => KvValue::F32(f32::from_le_bytes(cur.read_exact::<4>("f32 KV")?)),
        GGUF_TYPE_BOOL => {
            let b = cur.read_u8("bool KV")?;
            KvValue::Bool(b != 0)
        }
        GGUF_TYPE_STRING => KvValue::Str(cur.read_string("string KV")?),
        GGUF_TYPE_UINT64 => KvValue::U64(cur.read_u64("u64 KV")?),
        GGUF_TYPE_INT64 => KvValue::I64(cur.read_u64("i64 KV")? as i64),
        GGUF_TYPE_FLOAT64 => KvValue::F64(f64::from_le_bytes(cur.read_exact::<8>("f64 KV")?)),
        GGUF_TYPE_ARRAY => {
            let et = cur.read_u32("array elem type")?;
            let cnt = cur.read_u64("array len")?;
            KvValue::Array(read_array(cur, et, cnt)?)
        }
        _ => {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidMetadata,
                format!("invalid GGUF metadata type {vt}"),
            ));
        }
    })
}

fn kv_as_u64(v: &KvValue) -> Option<u64> {
    match *v {
        KvValue::U8(x) => Some(u64::from(x)),
        KvValue::U16(x) => Some(u64::from(x)),
        KvValue::U32(x) => Some(u64::from(x)),
        KvValue::U64(x) => Some(x),
        KvValue::I8(x) => (x >= 0).then_some(x as u64),
        KvValue::I16(x) => (x >= 0).then_some(x as u64),
        KvValue::I32(x) => (x >= 0).then_some(x as u64),
        KvValue::I64(x) => (x >= 0).then_some(x as u64),
        _ => None,
    }
}

fn ggml_type_name_c(type_id: usize) -> &'static str {
    let p = WEIGHT_CAPS_C[type_id].name;
    // SAFETY: Static NUL-terminated literal in WEIGHT_CAPS_C.
    unsafe { CStr::from_ptr(p).to_str().unwrap_or("") }
}

pub fn parse_shard(
    path: &str,
    file_size: u64,
    shard_index: u32,
    opts: &GgufParseOptions,
    pread: PreadMut<'_>,
) -> Result<ParsedShard, LoaderError> {
    if file_size < 24 {
        return Err(LoaderError::new(
            LoaderErrorCode::TruncatedFile,
            format!("GGUF file '{path}' truncated ({file_size} < 24 bytes)"),
        ));
    }
    let mut cur = PreadCursor::new(pread, file_size, opts.max_header_bytes);
    let magic = cur.read_exact::<4>("GGUF magic")?;
    if &magic != b"GGUF" {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMagicOrVersion,
            format!("invalid GGUF magic in '{path}'"),
        ));
    }
    let version = cur.read_u32("GGUF version")?;
    if version == 1 {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMagicOrVersion,
            format!("GGUF v1 is deprecated and unsupported in '{path}'; convert to GGUF v2 or v3"),
        ));
    }
    if version != 2 && version != 3 {
        let hint = if version != 0 && (version & 0x0000_FFFF) == 0 {
            " (possible endianness mismatch)"
        } else {
            ""
        };
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMagicOrVersion,
            format!("unsupported GGUF version {version}{hint} in '{path}'"),
        ));
    }
    let raw_n_tensors = cur.read_u64("n_tensors")?;
    let raw_n_kv = cur.read_u64("n_kv")?;
    if raw_n_tensors > i64::MAX as u64 || raw_n_tensors > opts.max_tensors {
        return Err(LoaderError::new(
            LoaderErrorCode::HeaderLimitExceeded,
            format!(
                "GGUF n_tensors {raw_n_tensors} exceeds safety cap {}",
                opts.max_tensors
            ),
        ));
    }
    if raw_n_kv > i64::MAX as u64 || raw_n_kv > opts.max_kv_entries {
        return Err(LoaderError::new(
            LoaderErrorCode::HeaderLimitExceeded,
            format!(
                "GGUF n_kv {raw_n_kv} exceeds safety cap {}",
                opts.max_kv_entries
            ),
        ));
    }

    let mut kv_store = if opts.keep_kv {
        let mut s = GgufKvStore {
            version,
            alignment: 32,
            total_kv_pairs: raw_n_kv,
            entries: Vec::with_capacity((raw_n_kv as usize).min(4096)),
            index: FnvHashMap::default(),
        };
        s.index.reserve((raw_n_kv as usize).min(4096));
        Some(s)
    } else {
        None
    };
    let mut seen_keys = FnvHashSet::default();
    if !opts.keep_kv {
        seen_keys.reserve((raw_n_kv as usize).min(4096));
    }

    let mut alignment = 32u64;
    let mut has_split_no = false;
    let mut split_no = shard_index;
    let mut split_no_valid = true;
    let mut has_split_count = false;
    let mut split_count = 1u32;
    let mut split_count_valid = true;
    let mut has_split_tensors_count = false;
    let mut split_tensors_count = 0u64;
    let mut split_tensors_count_valid = true;
    let mut arch = Vec::new();

    for _ in 0..raw_n_kv {
        let key = cur.read_string("KV key")?;
        if key.is_empty() {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidMetadata,
                format!("empty GGUF metadata key in '{path}'"),
            ));
        }
        let vt = cur.read_u32("KV type")?;
        let is_header_key = matches!(
            key.as_slice(),
            b"general.alignment"
                | b"general.architecture"
                | b"split.no"
                | b"split.count"
                | b"split.tensors.count"
        );
        if let Some(store) = kv_store.as_mut() {
            let val = read_kv_value(&mut cur, vt)?;
            if is_header_key {
                record_header_kv(
                    &key,
                    &val,
                    &mut alignment,
                    &mut has_split_no,
                    &mut split_no,
                    &mut split_no_valid,
                    &mut has_split_count,
                    &mut split_count,
                    &mut split_count_valid,
                    &mut has_split_tensors_count,
                    &mut split_tensors_count,
                    &mut split_tensors_count_valid,
                    &mut arch,
                );
            }
            store.insert(key, val)?;
        } else {
            if !seen_keys.insert(key.clone()) {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    format!(
                        "duplicate GGUF metadata key '{}'",
                        String::from_utf8_lossy(&key)
                    ),
                ));
            }
            if is_header_key {
                let val = read_kv_value(&mut cur, vt)?;
                record_header_kv(
                    &key,
                    &val,
                    &mut alignment,
                    &mut has_split_no,
                    &mut split_no,
                    &mut split_no_valid,
                    &mut has_split_count,
                    &mut split_count,
                    &mut split_count_valid,
                    &mut has_split_tensors_count,
                    &mut split_tensors_count,
                    &mut split_tensors_count_valid,
                    &mut arch,
                );
            } else {
                skip_kv_value(&mut cur, vt)?;
            }
        }
    }

    if alignment == 0 || !alignment.is_power_of_two() || alignment > opts.max_alignment as u64 {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidAlignment,
            format!("invalid GGUF alignment {alignment} in '{path}'"),
        ));
    }
    if let Some(store) = kv_store.as_mut() {
        store.alignment = alignment;
    }

    struct RawInfo {
        name: Vec<u8>,
        ne: [i64; 4],
        raw_type: u32,
        rel_off: u64,
        n_elems: u64,
        eff_dims: u32,
    }
    let mut raws = Vec::with_capacity((raw_n_tensors as usize).min(65536));
    let mut seen_tensors = FnvHashSet::default();
    seen_tensors.reserve((raw_n_tensors as usize).min(65536));
    let mut any_i2s = false;

    for idx in 0..raw_n_tensors {
        let tname = cur.read_string("tensor name")?;
        if tname.is_empty() {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidMetadata,
                format!("empty tensor name at index {idx}"),
            ));
        }
        if !seen_tensors.insert(tname.clone()) {
            return Err(LoaderError::new(
                LoaderErrorCode::DuplicateTensor,
                format!(
                    "duplicate tensor '{}' in '{path}'",
                    String::from_utf8_lossy(&tname)
                ),
            ));
        }
        let nd = cur.read_u32("tensor n_dims")?;
        if nd == 0 || nd > 4 {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidDimensions,
                format!(
                    "tensor '{}' has invalid n_dims={nd}",
                    String::from_utf8_lossy(&tname)
                ),
            ));
        }
        let mut ne = [1i64; 4];
        let mut eff_dims = 1u32;
        let mut n_elems = 1u64;
        for (d, slot) in ne.iter_mut().enumerate().take(nd as usize) {
            let dv = cur.read_u64("tensor dim")?;
            if dv == 0 || dv > i64::MAX as u64 {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidDimensions,
                    format!(
                        "tensor '{}' has invalid dim[{d}]={dv}",
                        String::from_utf8_lossy(&tname)
                    ),
                ));
            }
            *slot = dv as i64;
            if dv > 1 {
                eff_dims = d as u32 + 1;
            }
            n_elems = n_elems.checked_mul(dv).ok_or_else(|| {
                LoaderError::new(
                    LoaderErrorCode::IntegerOverflow,
                    format!(
                        "element count overflow on tensor '{}'",
                        String::from_utf8_lossy(&tname)
                    ),
                )
            })?;
        }
        if n_elems > i64::MAX as u64 {
            return Err(LoaderError::new(
                LoaderErrorCode::IntegerOverflow,
                format!(
                    "element count exceeds i64::MAX on tensor '{}'",
                    String::from_utf8_lossy(&tname)
                ),
            ));
        }
        let raw_type = cur.read_u32("tensor ggml_type")?;
        let rel_off = cur.read_u64("tensor offset")?;
        if raw_type == GGUF_TYPE_RAW_I2_S {
            any_i2s = true;
        }
        raws.push(RawInfo {
            name: tname,
            ne,
            raw_type,
            rel_off,
            n_elems,
            eff_dims,
        });
    }

    let data_offset = if raw_n_tensors > 0 {
        pad_up(cur.pos, alignment)?
    } else {
        cur.pos
    };
    if data_offset > file_size {
        return Err(LoaderError::new(
            LoaderErrorCode::TruncatedFile,
            format!("GGUF data_offset ({data_offset}) exceeds file size ({file_size})"),
        ));
    }
    if raw_n_tensors > 0 && !data_offset.is_multiple_of(alignment) {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidAlignment,
            format!("GGUF data_offset {data_offset} is not aligned to {alignment}"),
        ));
    }
    let data_avail = file_size - data_offset;
    let mut tensors = Vec::with_capacity(raws.len());
    let mut expected_min_off = 0u64;
    let mut total_tensor_bytes = 0u64;

    for (i, rt) in raws.iter().enumerate() {
        let tname_lossy = String::from_utf8_lossy(&rt.name);
        if !rt.rel_off.is_multiple_of(alignment) {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidTensorOffset,
                format!(
                    "tensor '{tname_lossy}' offset {} not aligned to {alignment}",
                    rt.rel_off
                ),
            ));
        }
        if rt.rel_off < expected_min_off {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidTensorOffset,
                format!(
                    "tensor '{tname_lossy}' overlaps previous tensor (offset {} < {expected_min_off})",
                    rt.rel_off
                ),
            ));
        }
        let abs_off = data_offset.checked_add(rt.rel_off).ok_or_else(|| {
            LoaderError::new(
                LoaderErrorCode::IntegerOverflow,
                format!("absolute offset overflow on '{tname_lossy}'"),
            )
        })?;

        let (type_id, bs, ts, quantized, nbytes, is_i2s, raw_i2s_nbytes, advance_bytes) = if rt
            .raw_type
            == GGUF_TYPE_RAW_I2_S
        {
            // BitNet I2_S (type 36) -> canonical TQ2_0 (35) when ne[0] % 256 == 0 && n_elems % 256 == 0.
            if rt.ne[0] % 256 != 0 || rt.n_elems % 256 != 0 {
                return Err(LoaderError::new(
                    LoaderErrorCode::UnsupportedQuantization,
                    format!(
                        "I2_S tensor '{tname_lossy}' ne[0]={} / n_elems={} not divisible by 256",
                        rt.ne[0], rt.n_elems
                    ),
                ));
            }
            let raw_need = (rt.n_elems / 4) + 4;
            let slot_end = raws.get(i + 1).map_or(data_avail, |nxt| nxt.rel_off);
            if rt.rel_off > slot_end
                || raw_need > slot_end - rt.rel_off
                || rt.rel_off > data_avail
                || raw_need > data_avail - rt.rel_off
            {
                return Err(LoaderError::new(
                    LoaderErrorCode::TruncatedFile,
                    format!("I2_S tensor '{tname_lossy}' payload truncated in '{path}'"),
                ));
            }
            let cap = &WEIGHT_CAPS_C[GGML_TYPE_TQ2_0 as usize];
            let tq2_bytes = (rt.n_elems / cap.block_size as u64)
                .checked_mul(cap.type_size as u64)
                .ok_or_else(|| {
                    LoaderError::new(LoaderErrorCode::IntegerOverflow, "TQ2_0 byte overflow")
                })?;
            (
                GGML_TYPE_TQ2_0 as i32,
                cap.block_size,
                cap.type_size,
                true,
                tq2_bytes,
                true,
                raw_need,
                raw_need,
            )
        } else {
            if rt.raw_type >= GGML_TYPE_COUNT {
                return Err(LoaderError::new(
                    LoaderErrorCode::UnsupportedQuantization,
                    format!(
                        "unsupported ggml_type {} on tensor '{tname_lossy}'",
                        rt.raw_type
                    ),
                ));
            }
            let cap = &WEIGHT_CAPS_C[rt.raw_type as usize];
            if cap.present_in_pinned_ggml == 0 || cap.block_size <= 0 || cap.type_size == 0 {
                return Err(LoaderError::new(
                    LoaderErrorCode::UnsupportedQuantization,
                    format!(
                        "invalid/unsupported quantization type {} on tensor '{tname_lossy}'",
                        rt.raw_type
                    ),
                ));
            }
            let bs = cap.block_size;
            let ts = cap.type_size;
            if rt.ne[0] % bs != 0 {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidAlignment,
                    format!(
                        "tensor '{tname_lossy}' ne[0]={} not divisible by block size {bs}",
                        rt.ne[0]
                    ),
                ));
            }
            let row_blocks = (rt.ne[0] / bs) as u64;
            let row_bytes = row_blocks.checked_mul(ts as u64).ok_or_else(|| {
                LoaderError::new(
                    LoaderErrorCode::IntegerOverflow,
                    format!("row byte overflow on '{tname_lossy}'"),
                )
            })?;
            let n_rows = (rt.ne[1] as u64)
                .checked_mul(rt.ne[2] as u64)
                .and_then(|v| v.checked_mul(rt.ne[3] as u64))
                .ok_or_else(|| {
                    LoaderError::new(
                        LoaderErrorCode::IntegerOverflow,
                        format!("row count overflow on '{tname_lossy}'"),
                    )
                })?;
            let nbytes = row_bytes.checked_mul(n_rows).ok_or_else(|| {
                LoaderError::new(
                    LoaderErrorCode::IntegerOverflow,
                    format!("byte size overflow on '{tname_lossy}'"),
                )
            })?;
            if nbytes == 0 {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidDimensions,
                    format!("zero-byte tensor '{tname_lossy}'"),
                ));
            }
            if rt.rel_off > data_avail || nbytes > data_avail - rt.rel_off {
                return Err(LoaderError::new(
                        LoaderErrorCode::OutOfBoundsLayout,
                        format!(
                            "tensor '{tname_lossy}' [{abs_off}..{abs_off}+{nbytes}] exceeds file size {file_size}"
                        ),
                    ));
            }
            (
                rt.raw_type as i32,
                bs,
                ts,
                cap.is_quantized != 0,
                nbytes,
                false,
                0,
                nbytes,
            )
        };

        let padded_adv = pad_up(advance_bytes, alignment)?;
        expected_min_off = rt.rel_off.checked_add(padded_adv).ok_or_else(|| {
            LoaderError::new(
                LoaderErrorCode::IntegerOverflow,
                format!("next tensor offset overflow on '{tname_lossy}'"),
            )
        })?;
        total_tensor_bytes = total_tensor_bytes.checked_add(nbytes).ok_or_else(|| {
            LoaderError::new(
                LoaderErrorCode::IntegerOverflow,
                "shard total tensor bytes overflow",
            )
        })?;

        tensors.push(ParsedTensor {
            name: rt.name.clone(),
            n_dims: rt.eff_dims,
            ne: rt.ne,
            type_id,
            block_size: bs,
            type_size: ts,
            quantized,
            relative_offset: rt.rel_off,
            file_offset: abs_off,
            nbytes,
            n_elements: rt.n_elems,
            is_i2s,
            raw_i2s_nbytes,
        });
    }

    let _ = any_i2s;
    let _ = ggml_type_name_c;

    Ok(ParsedShard {
        version,
        alignment,
        data_offset,
        tensor_count: raw_n_tensors,
        tensor_bytes: total_tensor_bytes,
        has_split_no,
        split_no,
        split_no_valid,
        has_split_count,
        split_count,
        split_count_valid,
        has_split_tensors_count,
        split_tensors_count,
        split_tensors_count_valid,
        arch,
        tensors,
        kv: kv_store,
    })
}

#[allow(clippy::too_many_arguments)]
fn record_header_kv(
    key: &[u8],
    val: &KvValue,
    alignment: &mut u64,
    has_split_no: &mut bool,
    split_no: &mut u32,
    split_no_valid: &mut bool,
    has_split_count: &mut bool,
    split_count: &mut u32,
    split_count_valid: &mut bool,
    has_split_tensors_count: &mut bool,
    split_tensors_count: &mut u64,
    split_tensors_count_valid: &mut bool,
    arch: &mut Vec<u8>,
) {
    match key {
        b"general.alignment" => {
            if let Some(a) = kv_as_u64(val) {
                *alignment = a;
            } else {
                *alignment = 0;
            }
        }
        b"general.architecture" => {
            if let KvValue::Str(s) = val {
                *arch = s.clone();
            }
        }
        b"split.no" => {
            *has_split_no = true;
            if let Some(v) = kv_as_u64(val).and_then(|x| u32::try_from(x).ok()) {
                *split_no = v;
            } else {
                *split_no_valid = false;
            }
        }
        b"split.count" => {
            *has_split_count = true;
            if let Some(v) = kv_as_u64(val).and_then(|x| u32::try_from(x).ok()) {
                *split_count = v;
            } else {
                *split_count_valid = false;
            }
        }
        b"split.tensors.count" => {
            *has_split_tensors_count = true;
            if let Some(v) = kv_as_u64(val) {
                *split_tensors_count = v;
            } else {
                *split_tensors_count_valid = false;
            }
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_tensor_shard_keeps_unaligned_data_offset() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes()); // n_tensors = 0
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_kv = 1
        let key = b"a";
        buf.extend_from_slice(&(key.len() as u64).to_le_bytes());
        buf.extend_from_slice(key);
        buf.extend_from_slice(&GGUF_TYPE_UINT8.to_le_bytes());
        buf.push(7u8);
        let unaligned_end = buf.len() as u64;
        assert_ne!(unaligned_end % 32, 0);
        // Append trailing bytes like Qwen4-35B-A3B shard 0 (padded file size, nt=0).
        buf.extend(std::iter::repeat_n(0u8, 32 - (unaligned_end as usize % 32)));

        let opts = GgufParseOptions::default();
        let mut pread = |off: u64, dst: &mut [u8]| -> Result<usize, ()> {
            let start = off as usize;
            let end = start.saturating_add(dst.len()).min(buf.len());
            if start >= buf.len() {
                return Ok(0);
            }
            let n = end - start;
            dst[..n].copy_from_slice(&buf[start..end]);
            Ok(n)
        };
        let shard = parse_shard("zero.gguf", buf.len() as u64, 0, &opts, &mut pread)
            .expect("zero-tensor shard should parse");
        assert_eq!(shard.tensor_count, 0);
        assert_eq!(shard.data_offset, unaligned_end);
    }
}
