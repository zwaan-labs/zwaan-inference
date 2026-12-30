//! Canonical zero-dependency GGUF v2/v3 parser, KV store, and multi-shard discovery.
//!
//! Replaces `libggml-base`'s `gguf_init_from_callback` and `zwaan_gguf_i2s` header
//! rewriting inside `libzwaan_native_core`. Reads strictly through caller-supplied
//! positional callbacks with a 64 KiB read-ahead buffer (zero mmap RSS fault).

pub mod ffi;
pub mod parser;
pub mod shards;

use crate::tokenizer::FnvHashMap;

pub const GGUF_TYPE_UINT8: u32 = 0;
pub const GGUF_TYPE_INT8: u32 = 1;
pub const GGUF_TYPE_UINT16: u32 = 2;
pub const GGUF_TYPE_INT16: u32 = 3;
pub const GGUF_TYPE_UINT32: u32 = 4;
pub const GGUF_TYPE_INT32: u32 = 5;
pub const GGUF_TYPE_FLOAT32: u32 = 6;
pub const GGUF_TYPE_BOOL: u32 = 7;
pub const GGUF_TYPE_STRING: u32 = 8;
pub const GGUF_TYPE_ARRAY: u32 = 9;
pub const GGUF_TYPE_UINT64: u32 = 10;
pub const GGUF_TYPE_INT64: u32 = 11;
pub const GGUF_TYPE_FLOAT64: u32 = 12;

/// Microsoft bitnet.cpp GGUF tensor type ID for I2_S (collides with removed IQ4_NL_4_4 in GGML 1579b02).
pub const GGUF_TYPE_RAW_I2_S: u32 = 36;
pub const GGML_TYPE_TQ2_0: u32 = 35;

/// Matches `zwaan::native::LoaderErrorCode` verbatim (`0..=15`).
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoaderErrorCode {
    Ok = 0,
    IoError = 1,
    TruncatedFile = 2,
    InvalidMagicOrVersion = 3,
    HeaderLimitExceeded = 4,
    InvalidMetadata = 5,
    InvalidAlignment = 6,
    InvalidDimensions = 7,
    UnsupportedQuantization = 8,
    InvalidTensorOffset = 9,
    IntegerOverflow = 10,
    DuplicateTensor = 11,
    OutOfBoundsLayout = 12,
    MissingShard = 13,
    InconsistentShardMetadata = 14,
    MappingFailed = 15,
}

#[derive(Debug, Clone)]
pub struct LoaderError {
    pub code: LoaderErrorCode,
    pub message: String,
}

impl LoaderError {
    pub fn new(code: LoaderErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GgufParseOptions {
    pub max_kv_entries: u64,
    pub max_tensors: u64,
    pub max_header_bytes: u64,
    pub max_alignment: u32,
    pub keep_kv: bool,
}

impl Default for GgufParseOptions {
    fn default() -> Self {
        Self {
            max_kv_entries: 1_000_000,
            max_tensors: 1_000_000,
            max_header_bytes: 256 << 20,
            max_alignment: 1 << 20,
            keep_kv: true,
        }
    }
}

#[derive(Debug, Clone)]
pub enum KvArray {
    U8(Vec<u8>),
    I8(Vec<i8>),
    U16(Vec<u16>),
    I16(Vec<i16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bool(Vec<u8>),
    U64(Vec<u64>),
    I64(Vec<i64>),
    F64(Vec<f64>),
    Str(Vec<Vec<u8>>),
    /// Preserves raw payload count/type for nested arrays (rejected by GGML; kept bounded).
    Empty(u32),
}

impl KvArray {
    pub fn elem_type(&self) -> u32 {
        match self {
            Self::U8(_) => GGUF_TYPE_UINT8,
            Self::I8(_) => GGUF_TYPE_INT8,
            Self::U16(_) => GGUF_TYPE_UINT16,
            Self::I16(_) => GGUF_TYPE_INT16,
            Self::U32(_) => GGUF_TYPE_UINT32,
            Self::I32(_) => GGUF_TYPE_INT32,
            Self::F32(_) => GGUF_TYPE_FLOAT32,
            Self::Bool(_) => GGUF_TYPE_BOOL,
            Self::U64(_) => GGUF_TYPE_UINT64,
            Self::I64(_) => GGUF_TYPE_INT64,
            Self::F64(_) => GGUF_TYPE_FLOAT64,
            Self::Str(_) => GGUF_TYPE_STRING,
            Self::Empty(et) => *et,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::Str(v) => v.len(),
            Self::Empty(_) => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub enum KvValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(Vec<u8>),
    Array(KvArray),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl KvValue {
    pub fn kv_type(&self) -> u32 {
        match self {
            Self::U8(_) => GGUF_TYPE_UINT8,
            Self::I8(_) => GGUF_TYPE_INT8,
            Self::U16(_) => GGUF_TYPE_UINT16,
            Self::I16(_) => GGUF_TYPE_INT16,
            Self::U32(_) => GGUF_TYPE_UINT32,
            Self::I32(_) => GGUF_TYPE_INT32,
            Self::F32(_) => GGUF_TYPE_FLOAT32,
            Self::Bool(_) => GGUF_TYPE_BOOL,
            Self::Str(_) => GGUF_TYPE_STRING,
            Self::Array(_) => GGUF_TYPE_ARRAY,
            Self::U64(_) => GGUF_TYPE_UINT64,
            Self::I64(_) => GGUF_TYPE_INT64,
            Self::F64(_) => GGUF_TYPE_FLOAT64,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct GgufKvStore {
    pub version: u32,
    pub alignment: u64,
    pub total_kv_pairs: u64,
    pub entries: Vec<(Vec<u8>, KvValue)>,
    pub index: FnvHashMap<Vec<u8>, usize>,
}

impl GgufKvStore {
    pub fn insert(&mut self, key: Vec<u8>, val: KvValue) -> Result<(), LoaderError> {
        let idx = self.entries.len();
        if self.index.contains_key(&key) {
            return Err(LoaderError::new(
                LoaderErrorCode::InvalidMetadata,
                format!(
                    "duplicate GGUF metadata key '{}'",
                    String::from_utf8_lossy(&key)
                ),
            ));
        }
        self.index.insert(key.clone(), idx);
        self.entries.push((key, val));
        Ok(())
    }

    pub fn get(&self, key: &[u8]) -> Option<&KvValue> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn has_kv(&self, key: &[u8]) -> bool {
        self.index.contains_key(key)
    }

    pub fn kv_bytes(&self, key: &[u8]) -> Option<&[u8]> {
        match self.get(key)? {
            KvValue::Str(s) => Some(s.as_slice()),
            _ => None,
        }
    }

    pub fn kv_i64(&self, key: &[u8]) -> Option<i64> {
        match *self.get(key)? {
            KvValue::U8(v) => Some(i64::from(v)),
            KvValue::I8(v) => Some(i64::from(v)),
            KvValue::U16(v) => Some(i64::from(v)),
            KvValue::I16(v) => Some(i64::from(v)),
            KvValue::U32(v) => Some(i64::from(v)),
            KvValue::I32(v) => Some(i64::from(v)),
            KvValue::I64(v) => Some(v),
            KvValue::U64(v) => i64::try_from(v).ok(),
            KvValue::Bool(v) => Some(i64::from(v)),
            _ => None,
        }
    }

    pub fn kv_u64(&self, key: &[u8]) -> Option<u64> {
        match *self.get(key)? {
            KvValue::U8(v) => Some(u64::from(v)),
            KvValue::U16(v) => Some(u64::from(v)),
            KvValue::U32(v) => Some(u64::from(v)),
            KvValue::U64(v) => Some(v),
            KvValue::I8(v) => (v >= 0).then_some(v as u64),
            KvValue::I16(v) => (v >= 0).then_some(v as u64),
            KvValue::I32(v) => (v >= 0).then_some(v as u64),
            KvValue::I64(v) => (v >= 0).then_some(v as u64),
            _ => None,
        }
    }

    pub fn kv_f64(&self, key: &[u8]) -> Option<f64> {
        match *self.get(key)? {
            KvValue::F32(v) => Some(f64::from(v)),
            KvValue::F64(v) => Some(v),
            _ => self.kv_i64(key).map(|v| v as f64),
        }
    }

    pub fn kv_bool(&self, key: &[u8]) -> Option<bool> {
        match *self.get(key)? {
            KvValue::Bool(v) => Some(v),
            _ => self.kv_i64(key).map(|v| v != 0),
        }
    }

    pub fn kv_arr_len(&self, key: &[u8]) -> Option<usize> {
        match self.get(key)? {
            KvValue::Array(a) => Some(a.len()),
            _ => None,
        }
    }

    pub fn kv_i64_array(&self, key: &[u8]) -> Option<Vec<i64>> {
        let KvValue::Array(arr) = self.get(key)? else {
            return None;
        };
        if arr.len() > 1_000_000 {
            return None;
        }
        match arr {
            KvArray::U8(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            KvArray::I8(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            KvArray::U16(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            KvArray::I16(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            KvArray::U32(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            KvArray::I32(v) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            KvArray::I64(v) => Some(v.clone()),
            KvArray::U64(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    out.push(i64::try_from(x).ok()?);
                }
                Some(out)
            }
            KvArray::Bool(v) => Some(v.iter().map(|&x| i64::from(x != 0)).collect()),
            _ => None,
        }
    }

    pub fn kv_u64_array(&self, key: &[u8]) -> Option<Vec<u64>> {
        let KvValue::Array(arr) = self.get(key)? else {
            return None;
        };
        if arr.len() > 1_000_000 {
            return None;
        }
        match arr {
            KvArray::U8(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            KvArray::U16(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            KvArray::U32(v) => Some(v.iter().map(|&x| u64::from(x)).collect()),
            KvArray::U64(v) => Some(v.clone()),
            KvArray::I32(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    if x < 0 {
                        return None;
                    }
                    out.push(x as u64);
                }
                Some(out)
            }
            KvArray::I64(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &x in v {
                    if x < 0 {
                        return None;
                    }
                    out.push(x as u64);
                }
                Some(out)
            }
            _ => None,
        }
    }

    pub fn kv_f32_array(&self, key: &[u8]) -> Option<Vec<f32>> {
        let KvValue::Array(arr) = self.get(key)? else {
            return None;
        };
        if arr.len() > 1_000_000 {
            return None;
        }
        match arr {
            KvArray::F32(v) => Some(v.clone()),
            KvArray::F64(v) => Some(v.iter().map(|&x| x as f32).collect()),
            _ => None,
        }
    }

    pub fn kv_str_array(&self, key: &[u8]) -> Option<&[Vec<u8>]> {
        match self.get(key)? {
            KvValue::Array(KvArray::Str(v)) if v.len() <= 2_000_000 => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Streams canonical sorted `"tokenizer.*"` KV pairs matching `zwaan_gguf_kv.cpp` byte-for-byte.
    pub fn stream_tokenizer_kv(&self, mut sink: impl FnMut(&[u8])) {
        let emit_lp = |sink: &mut dyn FnMut(&[u8]), s: &[u8]| {
            sink(&(s.len() as u64).to_le_bytes());
            if !s.is_empty() {
                sink(s);
            }
        };
        let mut keys: Vec<(&[u8], &KvValue)> = self
            .entries
            .iter()
            .filter(|(k, _)| k.starts_with(b"tokenizer."))
            .map(|(k, v)| (k.as_slice(), v))
            .collect();
        keys.sort_unstable_by(|a, b| a.0.cmp(b.0));

        sink(&(keys.len() as u64).to_le_bytes());
        for (key, val) in keys {
            emit_lp(&mut sink, key);
            sink(&val.kv_type().to_le_bytes());
            match val {
                KvValue::U8(v) => sink(&[*v]),
                KvValue::I8(v) => sink(&[*v as u8]),
                KvValue::U16(v) => sink(&v.to_le_bytes()),
                KvValue::I16(v) => sink(&v.to_le_bytes()),
                KvValue::U32(v) => sink(&v.to_le_bytes()),
                KvValue::I32(v) => sink(&v.to_le_bytes()),
                KvValue::F32(v) => sink(&v.to_le_bytes()),
                KvValue::Bool(v) => sink(&[u8::from(*v)]),
                KvValue::U64(v) => sink(&v.to_le_bytes()),
                KvValue::I64(v) => sink(&v.to_le_bytes()),
                KvValue::F64(v) => sink(&v.to_le_bytes()),
                KvValue::Str(s) => emit_lp(&mut sink, s),
                KvValue::Array(arr) => {
                    sink(&arr.elem_type().to_le_bytes());
                    sink(&(arr.len() as u64).to_le_bytes());
                    match arr {
                        KvArray::Str(v) => {
                            for s in v {
                                emit_lp(&mut sink, s);
                            }
                        }
                        KvArray::U8(v) => sink(v),
                        KvArray::I8(v) => {
                            // SAFETY: `i8` and `u8` have identical size and alignment.
                            let bytes = unsafe {
                                std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len())
                            };
                            sink(bytes);
                        }
                        KvArray::Bool(v) => sink(v),
                        KvArray::U16(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::I16(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::U32(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::I32(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::F32(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::U64(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::I64(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::F64(v) => {
                            for x in v {
                                sink(&x.to_le_bytes());
                            }
                        }
                        KvArray::Empty(_) => {}
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ParsedTensor {
    pub name: Vec<u8>,
    pub n_dims: u32,
    pub ne: [i64; 4],
    pub type_id: i32,
    pub block_size: i64,
    pub type_size: usize,
    pub quantized: bool,
    pub relative_offset: u64,
    pub file_offset: u64,
    pub nbytes: u64,
    pub n_elements: u64,
    pub is_i2s: bool,
    pub raw_i2s_nbytes: u64,
}

#[derive(Debug, Clone)]
pub struct ParsedShard {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: u64,
    pub tensor_count: u64,
    pub tensor_bytes: u64,
    pub has_split_no: bool,
    pub split_no: u32,
    pub split_no_valid: bool,
    pub has_split_count: bool,
    pub split_count: u32,
    pub split_count_valid: bool,
    pub has_split_tensors_count: bool,
    pub split_tensors_count: u64,
    pub split_tensors_count_valid: bool,
    pub arch: Vec<u8>,
    pub tensors: Vec<ParsedTensor>,
    pub kv: Option<GgufKvStore>,
}
