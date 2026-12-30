//! Pure-Rust strict SafeTensors header & `model.safetensors.index.json` parser.
//!
//! Enforces duplicate-key rejection, nesting depth <= 32, NaN/Inf rejection,
//! canonical GGML dtype mapping, overflow/overlap/OOB offset checks, and
//! path-traversal rejection in multi-shard index files.

pub mod ffi;

use crate::gguf::{LoaderError, LoaderErrorCode};
use crate::tokenizer::FnvHashSet;

#[derive(Debug, Clone, Copy)]
pub struct StDtypeSpec {
    pub st_name: &'static str,
    pub canonical_id: i32,
    pub canonical_name: &'static [u8],
    pub elem_bytes: usize,
    pub supported_by_caps: bool,
}

const ST_DTYPES: &[StDtypeSpec] = &[
    StDtypeSpec {
        st_name: "F32",
        canonical_id: 0,
        canonical_name: b"f32",
        elem_bytes: 4,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "F16",
        canonical_id: 1,
        canonical_name: b"f16",
        elem_bytes: 2,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "I8",
        canonical_id: 24,
        canonical_name: b"i8",
        elem_bytes: 1,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "I16",
        canonical_id: 25,
        canonical_name: b"i16",
        elem_bytes: 2,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "I32",
        canonical_id: 26,
        canonical_name: b"i32",
        elem_bytes: 4,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "I64",
        canonical_id: 27,
        canonical_name: b"i64",
        elem_bytes: 8,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "F64",
        canonical_id: 28,
        canonical_name: b"f64",
        elem_bytes: 8,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "BF16",
        canonical_id: 30,
        canonical_name: b"bf16",
        elem_bytes: 2,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "F8_E4M3",
        canonical_id: 43,
        canonical_name: b"f8_e4m3",
        elem_bytes: 1,
        supported_by_caps: true,
    },
    StDtypeSpec {
        st_name: "F8_E5M2",
        canonical_id: -1,
        canonical_name: b"f8_e5m2",
        elem_bytes: 1,
        supported_by_caps: false,
    },
    StDtypeSpec {
        st_name: "F8_E8M0",
        canonical_id: -1,
        canonical_name: b"f8_e8m0",
        elem_bytes: 1,
        supported_by_caps: false,
    },
    StDtypeSpec {
        st_name: "U8",
        canonical_id: -1,
        canonical_name: b"u8",
        elem_bytes: 1,
        supported_by_caps: false,
    },
    StDtypeSpec {
        st_name: "U16",
        canonical_id: -1,
        canonical_name: b"u16",
        elem_bytes: 2,
        supported_by_caps: false,
    },
    StDtypeSpec {
        st_name: "U32",
        canonical_id: -1,
        canonical_name: b"u32",
        elem_bytes: 4,
        supported_by_caps: false,
    },
    StDtypeSpec {
        st_name: "U64",
        canonical_id: -1,
        canonical_name: b"u64",
        elem_bytes: 8,
        supported_by_caps: false,
    },
    StDtypeSpec {
        st_name: "BOOL",
        canonical_id: -1,
        canonical_name: b"bool",
        elem_bytes: 1,
        supported_by_caps: false,
    },
];

pub fn map_safetensors_dtype(dt: &str) -> Option<&'static StDtypeSpec> {
    ST_DTYPES.iter().find(|s| s.st_name == dt)
}

#[derive(Debug, Clone)]
pub struct StTensor {
    pub name: Vec<u8>,
    pub n_dims: u32,
    pub ne: [i64; 4],
    pub canonical_id: i32,
    pub canonical_name: &'static [u8],
    pub elem_bytes: usize,
    pub rel_offset: u64,
    pub file_offset: u64,
    pub nbytes: u64,
    pub n_elements: u64,
}

#[derive(Debug, Clone)]
pub struct ParsedStShard {
    pub data_offset: u64,
    pub tensor_bytes: u64,
    pub tensors: Vec<StTensor>,
    pub metadata: Vec<(Vec<u8>, Vec<u8>)>,
}

struct StrictJson<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> StrictJson<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.b.len() && matches!(self.b[self.pos], b' ' | b'\t' | b'\r' | b'\n') {
            self.pos += 1;
        }
    }

    fn consume(&mut self, ch: u8) -> bool {
        self.skip_ws();
        if self.pos < self.b.len() && self.b[self.pos] == ch {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.b.get(self.pos).copied()
    }

    fn parse_string(&mut self) -> Option<Vec<u8>> {
        if !self.consume(b'"') {
            return None;
        }
        let mut out = Vec::new();
        while self.pos < self.b.len() {
            let c = self.b[self.pos];
            self.pos += 1;
            if c == b'"' {
                return Some(out);
            }
            if c < 0x20 {
                return None;
            }
            if c == b'\\' {
                let e = *self.b.get(self.pos)?;
                self.pos += 1;
                match e {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0c),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let cp = self.parse_hex4()?;
                        let mut enc = [0u8; 4];
                        let ch = char::from_u32(cp)?;
                        out.extend_from_slice(ch.encode_utf8(&mut enc).as_bytes());
                    }
                    _ => return None,
                }
            } else {
                out.push(c);
            }
        }
        None
    }

    fn parse_hex4(&mut self) -> Option<u32> {
        if self.b.len() - self.pos < 4 {
            return None;
        }
        let mut cp = 0u32;
        for _ in 0..4 {
            let h = self.b[self.pos];
            self.pos += 1;
            let d = match h {
                b'0'..=b'9' => (h - b'0') as u32,
                b'a'..=b'f' => (10 + h - b'a') as u32,
                b'A'..=b'F' => (10 + h - b'A') as u32,
                _ => return None,
            };
            cp = (cp << 4) | d;
        }
        Some(cp)
    }

    fn parse_u64(&mut self) -> Option<u64> {
        self.skip_ws();
        let first = *self.b.get(self.pos)?;
        if !first.is_ascii_digit() {
            return None;
        }
        if first == b'0' && self.b.get(self.pos + 1).is_some_and(|c| c.is_ascii_digit()) {
            return None;
        }
        let mut v = 0u64;
        while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
            let d = (self.b[self.pos] - b'0') as u64;
            self.pos += 1;
            v = v.checked_mul(10)?.checked_add(d)?;
        }
        if self
            .b
            .get(self.pos)
            .is_some_and(|c| matches!(c, b'.' | b'e' | b'E'))
        {
            return None;
        }
        Some(v)
    }

    fn skip_value(&mut self, depth: u32) -> bool {
        if depth > 32 {
            return false;
        }
        match self.peek() {
            Some(b'"') => self.parse_string().is_some(),
            Some(b'{') => {
                self.pos += 1;
                if self.consume(b'}') {
                    return true;
                }
                loop {
                    if self.parse_string().is_none()
                        || !self.consume(b':')
                        || !self.skip_value(depth + 1)
                    {
                        return false;
                    }
                    if self.consume(b'}') {
                        return true;
                    }
                    if !self.consume(b',') {
                        return false;
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.consume(b']') {
                    return true;
                }
                loop {
                    if !self.skip_value(depth + 1) {
                        return false;
                    }
                    if self.consume(b']') {
                        return true;
                    }
                    if !self.consume(b',') {
                        return false;
                    }
                }
            }
            Some(b't') if self.b[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                true
            }
            Some(b'f') if self.b[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                true
            }
            Some(b'n') if self.b[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                true
            }
            Some(b'-') | Some(b'0'..=b'9') => {
                if self.b[self.pos] == b'-' {
                    self.pos += 1;
                }
                let start = self.pos;
                while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
                if self.pos == start {
                    return false;
                }
                if self.b.get(self.pos) == Some(&b'.') {
                    self.pos += 1;
                    let fs = self.pos;
                    while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == fs {
                        return false;
                    }
                }
                if self
                    .b
                    .get(self.pos)
                    .is_some_and(|c| matches!(c, b'e' | b'E'))
                {
                    self.pos += 1;
                    if self
                        .b
                        .get(self.pos)
                        .is_some_and(|c| matches!(c, b'+' | b'-'))
                    {
                        self.pos += 1;
                    }
                    let es = self.pos;
                    while self.pos < self.b.len() && self.b[self.pos].is_ascii_digit() {
                        self.pos += 1;
                    }
                    if self.pos == es {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn at_end(&mut self) -> bool {
        self.skip_ws();
        self.pos == self.b.len()
    }
}

pub fn parse_index_json(json: &[u8], max_shards: usize) -> Result<Vec<String>, LoaderError> {
    let mut jp = StrictJson::new(json);
    if !jp.consume(b'{') {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            "safetensors index.json must be a JSON object",
        ));
    }
    let mut unique = FnvHashSet::default();
    let mut ordered = Vec::new();
    let mut found_wm = false;
    let mut top_keys = FnvHashSet::default();
    if !jp.consume(b'}') {
        loop {
            let k = jp.parse_string().ok_or_else(|| {
                LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "malformed key in safetensors index.json",
                )
            })?;
            if !jp.consume(b':') {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "malformed key in safetensors index.json",
                ));
            }
            if !top_keys.insert(k.clone()) {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    format!(
                        "duplicate key in safetensors index.json: {}",
                        String::from_utf8_lossy(&k)
                    ),
                ));
            }
            if k == b"weight_map" {
                found_wm = true;
                if !jp.consume(b'{') {
                    return Err(LoaderError::new(
                        LoaderErrorCode::InvalidMetadata,
                        "weight_map must be an object",
                    ));
                }
                let mut seen_tensors = FnvHashSet::default();
                if !jp.consume(b'}') {
                    loop {
                        let tname = jp.parse_string().ok_or_else(|| {
                            LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed weight_map entry",
                            )
                        })?;
                        if !jp.consume(b':') {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed weight_map entry",
                            ));
                        }
                        let fname_b = jp.parse_string().ok_or_else(|| {
                            LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed weight_map entry",
                            )
                        })?;
                        if !seen_tensors.insert(tname.clone()) {
                            return Err(LoaderError::new(
                                LoaderErrorCode::DuplicateTensor,
                                format!(
                                    "duplicate tensor in index weight_map: {}",
                                    String::from_utf8_lossy(&tname)
                                ),
                            ));
                        }
                        let fname = std::str::from_utf8(&fname_b).map_err(|_| {
                            LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "non-UTF8 shard filename in weight_map",
                            )
                        })?;
                        if fname.is_empty()
                            || fname.contains("..")
                            || fname.contains('/')
                            || fname.contains('\\')
                        {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                format!("invalid shard filename in weight_map: {fname}"),
                            ));
                        }
                        if unique.insert(fname_b.clone()) {
                            ordered.push(fname.to_string());
                        }
                        if jp.consume(b'}') {
                            break;
                        }
                        if !jp.consume(b',') {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "expected ',' or '}' in weight_map",
                            ));
                        }
                    }
                }
            } else if !jp.skip_value(0) {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "invalid value in safetensors index.json",
                ));
            }
            if jp.consume(b'}') {
                break;
            }
            if !jp.consume(b',') {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "expected ',' or '}' in safetensors index.json",
                ));
            }
        }
    }
    if !jp.at_end() {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            "trailing garbage in safetensors index.json",
        ));
    }
    if !found_wm || ordered.is_empty() {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            "safetensors index.json missing non-empty weight_map",
        ));
    }
    if ordered.len() > max_shards {
        return Err(LoaderError::new(
            LoaderErrorCode::HeaderLimitExceeded,
            "safetensors shard count exceeds max_shards",
        ));
    }
    ordered.sort();
    Ok(ordered)
}

pub fn parse_safetensors_header(
    json: &[u8],
    data_offset: u64,
    data_avail: u64,
    max_tensors: usize,
) -> Result<ParsedStShard, LoaderError> {
    let mut jp = StrictJson::new(json);
    if !jp.consume(b'{') {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMagicOrVersion,
            "safetensors header is not a JSON object",
        ));
    }
    let mut tensors = Vec::new();
    let mut metadata = Vec::new();
    let mut spans: Vec<(u64, u64, Vec<u8>)> = Vec::new();
    let mut seen = FnvHashSet::default();

    if !jp.consume(b'}') {
        loop {
            let key = jp.parse_string().ok_or_else(|| {
                LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "malformed key in safetensors header",
                )
            })?;
            if !jp.consume(b':') {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "malformed key in safetensors header",
                ));
            }
            if !seen.insert(key.clone()) {
                return Err(LoaderError::new(
                    LoaderErrorCode::DuplicateTensor,
                    format!(
                        "duplicate key in safetensors header: {}",
                        String::from_utf8_lossy(&key)
                    ),
                ));
            }
            if key == b"__metadata__" {
                if !jp.consume(b'{') {
                    return Err(LoaderError::new(
                        LoaderErrorCode::InvalidMetadata,
                        "__metadata__ must be an object",
                    ));
                }
                if !jp.consume(b'}') {
                    loop {
                        let mk = jp.parse_string().ok_or_else(|| {
                            LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed __metadata__ entry",
                            )
                        })?;
                        if !jp.consume(b':') {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed __metadata__ entry",
                            ));
                        }
                        let mv = jp.parse_string().ok_or_else(|| {
                            LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed __metadata__ entry",
                            )
                        })?;
                        metadata.push((mk, mv));
                        if jp.consume(b'}') {
                            break;
                        }
                        if !jp.consume(b',') {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "expected ',' or '}' in __metadata__",
                            ));
                        }
                    }
                }
            } else {
                if tensors.len() >= max_tensors {
                    return Err(LoaderError::new(
                        LoaderErrorCode::HeaderLimitExceeded,
                        "safetensors tensor count exceeds max_tensors",
                    ));
                }
                if !jp.consume(b'{') {
                    return Err(LoaderError::new(
                        LoaderErrorCode::InvalidMetadata,
                        "tensor entry must be an object",
                    ));
                }
                let mut dtype_b = Vec::new();
                let mut shape = Vec::new();
                let (mut off_beg, mut off_end) = (0u64, 0u64);
                let (mut has_dtype, mut has_shape, mut has_off) = (false, false, false);
                let mut entry_keys = FnvHashSet::default();
                if !jp.consume(b'}') {
                    loop {
                        let fk = jp.parse_string().ok_or_else(|| {
                            LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed tensor field",
                            )
                        })?;
                        if !jp.consume(b':') {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "malformed tensor field",
                            ));
                        }
                        if !entry_keys.insert(fk.clone()) {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "duplicate tensor field",
                            ));
                        }
                        match fk.as_slice() {
                            b"dtype" => {
                                dtype_b = jp.parse_string().ok_or_else(|| {
                                    LoaderError::new(
                                        LoaderErrorCode::InvalidMetadata,
                                        "dtype must be a string",
                                    )
                                })?;
                                has_dtype = true;
                            }
                            b"shape" => {
                                if !jp.consume(b'[') {
                                    return Err(LoaderError::new(
                                        LoaderErrorCode::InvalidDimensions,
                                        "shape must be an array",
                                    ));
                                }
                                if !jp.consume(b']') {
                                    loop {
                                        let d = jp.parse_u64().ok_or_else(|| {
                                            LoaderError::new(
                                                LoaderErrorCode::InvalidDimensions,
                                                "invalid dimension in tensor",
                                            )
                                        })?;
                                        if d == 0 || d > i64::MAX as u64 {
                                            return Err(LoaderError::new(
                                                LoaderErrorCode::InvalidDimensions,
                                                "invalid dimension in tensor",
                                            ));
                                        }
                                        shape.push(d as i64);
                                        if shape.len() > 4 {
                                            return Err(LoaderError::new(
                                                LoaderErrorCode::InvalidDimensions,
                                                "tensor exceeds 4D limit",
                                            ));
                                        }
                                        if jp.consume(b']') {
                                            break;
                                        }
                                        if !jp.consume(b',') {
                                            return Err(LoaderError::new(
                                                LoaderErrorCode::InvalidDimensions,
                                                "malformed shape array",
                                            ));
                                        }
                                    }
                                }
                                has_shape = true;
                            }
                            b"data_offsets" => {
                                if !jp.consume(b'[') {
                                    return Err(LoaderError::new(
                                        LoaderErrorCode::InvalidTensorOffset,
                                        "invalid data_offsets",
                                    ));
                                }
                                off_beg = jp.parse_u64().ok_or_else(|| {
                                    LoaderError::new(
                                        LoaderErrorCode::InvalidTensorOffset,
                                        "invalid data_offsets",
                                    )
                                })?;
                                if !jp.consume(b',') {
                                    return Err(LoaderError::new(
                                        LoaderErrorCode::InvalidTensorOffset,
                                        "invalid data_offsets",
                                    ));
                                }
                                off_end = jp.parse_u64().ok_or_else(|| {
                                    LoaderError::new(
                                        LoaderErrorCode::InvalidTensorOffset,
                                        "invalid data_offsets",
                                    )
                                })?;
                                if !jp.consume(b']') {
                                    return Err(LoaderError::new(
                                        LoaderErrorCode::InvalidTensorOffset,
                                        "invalid data_offsets",
                                    ));
                                }
                                has_off = true;
                            }
                            _ => {
                                if !jp.skip_value(0) {
                                    return Err(LoaderError::new(
                                        LoaderErrorCode::InvalidMetadata,
                                        "unknown field value in tensor",
                                    ));
                                }
                            }
                        }
                        if jp.consume(b'}') {
                            break;
                        }
                        if !jp.consume(b',') {
                            return Err(LoaderError::new(
                                LoaderErrorCode::InvalidMetadata,
                                "expected ',' or '}' in tensor entry",
                            ));
                        }
                    }
                }
                if !has_dtype || !has_shape || !has_off {
                    return Err(LoaderError::new(
                        LoaderErrorCode::InvalidMetadata,
                        "missing dtype/shape/data_offsets for tensor",
                    ));
                }
                let dt_str = std::str::from_utf8(&dtype_b).unwrap_or("");
                let spec = map_safetensors_dtype(dt_str).ok_or_else(|| {
                    LoaderError::new(
                        LoaderErrorCode::UnsupportedQuantization,
                        format!("unsupported safetensors dtype '{dt_str}'"),
                    )
                })?;
                if off_end < off_beg || off_end > data_avail {
                    return Err(LoaderError::new(
                        LoaderErrorCode::OutOfBoundsLayout,
                        "data_offsets out of bounds for tensor",
                    ));
                }
                let mut n_elems = 1u64;
                for &d in &shape {
                    n_elems = n_elems.checked_mul(d as u64).ok_or_else(|| {
                        LoaderError::new(LoaderErrorCode::IntegerOverflow, "element count overflow")
                    })?;
                }
                let expected_bytes =
                    n_elems.checked_mul(spec.elem_bytes as u64).ok_or_else(|| {
                        LoaderError::new(LoaderErrorCode::IntegerOverflow, "byte size overflow")
                    })?;
                if off_end - off_beg != expected_bytes {
                    return Err(LoaderError::new(
                        LoaderErrorCode::OutOfBoundsLayout,
                        "data_offsets span mismatch for tensor",
                    ));
                }
                let abs_off = data_offset.checked_add(off_beg).ok_or_else(|| {
                    LoaderError::new(LoaderErrorCode::IntegerOverflow, "file offset overflow")
                })?;
                let mut ne = [1i64; 4];
                for (i, &d) in shape.iter().rev().enumerate() {
                    ne[i] = d;
                }
                spans.push((off_beg, off_end, key.clone()));
                tensors.push(StTensor {
                    name: key,
                    n_dims: shape.len() as u32,
                    ne,
                    canonical_id: spec.canonical_id,
                    canonical_name: spec.canonical_name,
                    elem_bytes: spec.elem_bytes,
                    rel_offset: off_beg,
                    file_offset: abs_off,
                    nbytes: expected_bytes,
                    n_elements: n_elems,
                });
            }
            if jp.consume(b'}') {
                break;
            }
            if !jp.consume(b',') {
                return Err(LoaderError::new(
                    LoaderErrorCode::InvalidMetadata,
                    "expected ',' or '}' in safetensors header",
                ));
            }
        }
    }
    if !jp.at_end() {
        return Err(LoaderError::new(
            LoaderErrorCode::InvalidMetadata,
            "trailing garbage after safetensors JSON header",
        ));
    }
    spans.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for w in spans.windows(2) {
        if w[1].0 < w[0].1 {
            return Err(LoaderError::new(
                LoaderErrorCode::OutOfBoundsLayout,
                format!(
                    "overlapping safetensors ranges: '{}' and '{}'",
                    String::from_utf8_lossy(&w[0].2),
                    String::from_utf8_lossy(&w[1].2)
                ),
            ));
        }
    }
    let mut tensor_bytes = 0u64;
    for t in &tensors {
        tensor_bytes = tensor_bytes.checked_add(t.nbytes).ok_or_else(|| {
            LoaderError::new(
                LoaderErrorCode::IntegerOverflow,
                "shard tensor byte sum overflow",
            )
        })?;
    }
    Ok(ParsedStShard {
        data_offset,
        tensor_bytes,
        tensors,
        metadata,
    })
}

/// Returns `0` = Unknown, `1` = GGUF, `2` = SafeTensors.
pub fn detect_format_by_magic(head: &[u8], file_size: u64) -> u8 {
    if head.len() < 9 || file_size < 9 {
        return 0;
    }
    if &head[..4] == b"GGUF" {
        return 1;
    }
    let hdr_len = u64::from_le_bytes(head[..8].try_into().unwrap());
    if hdr_len > 0 && hdr_len <= (256 << 20) && hdr_len <= file_size - 8 && head[8] == b'{' {
        return 2;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_safetensors_and_rejects_malformed_inputs() {
        let j = br#"{"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,16]}}"#;
        let p = parse_safetensors_header(j, 8 + j.len() as u64, 16, 100).unwrap();
        assert_eq!(p.tensors.len(), 1);
        assert_eq!(p.tensors[0].ne, [4, 2, 1, 1]);
        assert_eq!(p.tensors[0].canonical_id, 30);

        let ov = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"y":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}"#;
        assert_eq!(
            parse_safetensors_header(ov, 8, 24, 100).unwrap_err().code,
            LoaderErrorCode::OutOfBoundsLayout
        );
        let dup = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"x":{"dtype":"F32","shape":[4],"data_offsets":[16,32]}}"#;
        assert_eq!(
            parse_safetensors_header(dup, 8, 32, 100).unwrap_err().code,
            LoaderErrorCode::DuplicateTensor
        );
        assert!(parse_index_json(br#"{"weight_map":{"a":"../evil.safetensors"}}"#, 64).is_err());
    }
}
