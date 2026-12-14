//! GGUF loader: header parsing, tensor byte ranges, on-demand
//! dequantization, and (native) memory-mapped file access.
//!
//! Verified against the real `kyutai/moshika-candle-q8` checkpoint
//! header (range-fetched 2026-12-13; see `docs/GGUF.md` and the
//! committed fixture `docs/gguf-header-moshika-q8.json`):
//!
//! * **GGUF version 2** (not 3), **523 tensors**, **zero metadata KVs**
//!   — no `general.alignment`, so the spec default of 32 applies.
//! * 362 tensors are Q8_0 (every matrix/embedding/head); 161 are F32
//!   (every RMSNorm `alpha`, stored with dims `[d, 1, 1]`).
//! * Tensor dims are in GGUF order, i.e. reversed vs the logical
//!   `[out, in]` shape: `transformer.layers.0.gating.linear_in.weight`
//!   has dims `[4096, 22528]` for a logical `[22528, 4096]` matrix.
//!   [`TensorInfo::logical_shape`] converts.
//! * Tensor data is contiguous from `data_offset` (46,240) with no
//!   gaps; offsets are relative to `data_offset` and 32-aligned.
//!   Tensor-info order equals offset order, which is neither logical
//!   nor alphabetical (it looks like hash-map order from the writer).
//!
//! Two access paths share the parser:
//!
//! * [`GgufFile`] borrows a `&[u8]` — the wasm/shard interface. Parse
//!   the header from the first shard, then resolve tensor byte ranges
//!   against whichever shard bytes are resident.
//! * [`MmapGguf`] (native only, `memmap2`) memory-maps a file so the
//!   8.17 GB checkpoint is never read into RAM; dequantization copies
//!   only the tensor asked for.
//!
//! Dequantization supports F32, F16, BF16, Q8_0 and Q4_K (the last
//! two via [`crate::quant`]). Other ggml types parse and report their
//! byte length but return [`GgufError::UnsupportedType`] on dequantize.

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::cpu::BlockWeights;
use crate::quant::{dequantize_q4_k, dequantize_q8_0, f16_to_f32};

#[derive(Debug, Error)]
pub enum GgufError {
    #[error("bad GGUF magic (not a GGUF file)")]
    BadMagic,
    #[error("unsupported GGUF version {0} (want 2 or 3)")]
    UnsupportedVersion(u32),
    #[error("truncated GGUF: need {needed} bytes at offset {at}, have {have}")]
    Truncated {
        at: usize,
        needed: usize,
        have: usize,
    },
    #[error("invalid UTF-8 in GGUF string at offset {0}")]
    InvalidUtf8(usize),
    #[error("unknown GGUF metadata value type {0}")]
    UnknownMetadataType(u32),
    #[error("duplicate tensor name in GGUF header: {0}")]
    DuplicateTensor(String),
    #[error("invalid GGUF header: {0}")]
    Invalid(String),
    #[error("tensor not found: {0}")]
    TensorNotFound(String),
    #[error("tensor {name} data range [{start}, {end}) exceeds buffer of {have} bytes")]
    TensorOutOfBounds {
        name: String,
        start: u64,
        end: u64,
        have: usize,
    },
    #[error("unsupported tensor type {0} for dequantization")]
    UnsupportedType(GgufType),
    #[error("shape mismatch for {name}: want {want:?}, got logical {got:?}")]
    ShapeMismatch {
        name: String,
        want: Vec<usize>,
        got: Vec<usize>,
    },
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, GgufError>;

/// ggml tensor element type. Codes are the on-disk GGUF type ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[allow(non_camel_case_types)] // variant names match ggml type names
pub enum GgufType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    BF16,
    Unknown(u32),
}

impl GgufType {
    pub fn from_code(code: u32) -> Self {
        match code {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            30 => Self::BF16,
            other => Self::Unknown(other),
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::BF16 => 30,
            Self::Unknown(c) => c,
        }
    }

    /// `(elements per block, bytes per block)` for known types.
    pub fn block(self) -> Option<(u64, u64)> {
        Some(match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::BF16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q4_1 => (32, 20),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q4_K => (256, 144),
            Self::Q5_K => (256, 176),
            Self::Q6_K => (256, 210),
            Self::Unknown(_) => return None,
        })
    }

    /// On-disk byte length of a tensor with `numel` elements.
    pub fn byte_len(self, numel: u64) -> Option<u64> {
        let (elems, bytes) = self.block()?;
        Some(numel.div_ceil(elems) * bytes)
    }
}

impl std::fmt::Display for GgufType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unknown(c) => write!(f, "UNKNOWN({c})"),
            other => write!(f, "{other:?}"),
        }
    }
}

/// One metadata value. Type ids follow the GGUF spec (0..=12).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    fn type_id(&self) -> u32 {
        match self {
            Self::U8(_) => 0,
            Self::I8(_) => 1,
            Self::U16(_) => 2,
            Self::I16(_) => 3,
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::String(_) => 8,
            Self::Array(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    /// Short human-readable rendering for `inspect` output.
    pub fn describe(&self) -> String {
        match self {
            Self::String(s) => {
                let mut s: String = s.chars().take(80).collect();
                if s.len() < self_len(self) {
                    s.push('…');
                }
                format!("{s:?}")
            }
            Self::Array(v) => format!("[{} values]", v.len()),
            other => format!("{other:?}"),
        }
    }
}

fn self_len(v: &MetadataValue) -> usize {
    match v {
        MetadataValue::String(s) => s.len(),
        _ => 0,
    }
}

/// One tensor-info entry. `dims` is GGUF order (innermost first);
/// `offset` is relative to the header's `data_offset`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: GgufType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn numel(&self) -> u64 {
        self.dims.iter().product()
    }

    pub fn byte_len(&self) -> Option<u64> {
        self.ty.byte_len(self.numel())
    }

    /// Logical `[out, in, ...]` shape: GGUF dims reversed, with
    /// leading 1s (the `[d, 1, 1]` norm padding) stripped.
    pub fn logical_shape(&self) -> Vec<usize> {
        let mut shape: Vec<usize> = self.dims.iter().rev().map(|&d| d as usize).collect();
        while shape.len() > 1 && shape[0] == 1 {
            shape.remove(0);
        }
        shape
    }

    /// Absolute byte range in the file/buffer, if the type is known.
    pub fn data_range(&self, data_offset: u64) -> Option<std::ops::Range<u64>> {
        let start = data_offset + self.offset;
        Some(start..start + self.byte_len()?)
    }
}

/// Parsed GGUF header (metadata + tensor-info table).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GgufHeader {
    pub version: u32,
    pub metadata: Vec<(String, MetadataValue)>,
    pub tensors: Vec<TensorInfo>,
    /// Tensor-data alignment (`general.alignment` or spec default 32).
    pub alignment: u64,
    /// Absolute offset where tensor data begins (header end aligned up).
    pub data_offset: u64,
    /// Offset just past the tensor-info table, before alignment padding.
    pub header_len: u64,
}

impl GgufHeader {
    pub fn metadata_get(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    pub fn type_histogram(&self) -> BTreeMap<String, usize> {
        let mut hist = BTreeMap::new();
        for t in &self.tensors {
            *hist.entry(t.ty.to_string()).or_insert(0) += 1;
        }
        hist
    }

    pub fn total_params(&self) -> u64 {
        self.tensors.iter().map(|t| t.numel()).sum()
    }

    /// End of the last tensor's data (absolute), if all types known.
    pub fn data_end(&self) -> Option<u64> {
        self.tensors
            .iter()
            .filter_map(|t| t.data_range(self.data_offset))
            .map(|r| r.end)
            .max()
    }

    pub fn summary(&self) -> HeaderSummary {
        HeaderSummary {
            source_url: None,
            hf_repo: None,
            hf_repo_commit: None,
            file_name: None,
            file_size: None,
            fetched: None,
            version: self.version,
            tensor_count: self.tensors.len(),
            metadata_count: self.metadata.len(),
            metadata: self.metadata.clone(),
            alignment: self.alignment,
            data_offset: self.data_offset,
            type_histogram: self.type_histogram(),
            tensors: self.tensors.clone(),
        }
    }
}

/// Serializable header summary — the fixture format committed at
/// `docs/gguf-header-moshika-q8.json` so manifest verification runs
/// offline. Extra provenance fields are optional.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HeaderSummary {
    #[serde(default)]
    pub source_url: Option<String>,
    #[serde(default)]
    pub hf_repo: Option<String>,
    #[serde(default)]
    pub hf_repo_commit: Option<String>,
    #[serde(default)]
    pub file_name: Option<String>,
    #[serde(default)]
    pub file_size: Option<u64>,
    #[serde(default)]
    pub fetched: Option<String>,
    pub version: u32,
    pub tensor_count: usize,
    pub metadata_count: usize,
    #[serde(default)]
    pub metadata: Vec<(String, MetadataValue)>,
    pub alignment: u64,
    pub data_offset: u64,
    #[serde(default)]
    pub type_histogram: BTreeMap<String, usize>,
    pub tensors: Vec<TensorInfo>,
}

// ------------------------------------------------------------- parsing

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or(GgufError::Truncated {
            at: self.pos,
            needed: n,
            have: self.bytes.len(),
        })?;
        if end > self.bytes.len() {
            return Err(GgufError::Truncated {
                at: self.pos,
                needed: n,
                have: self.bytes.len(),
            });
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let len = self.u64()?;
        let at = self.pos;
        let len = usize::try_from(len).map_err(|_| GgufError::Truncated {
            at,
            needed: usize::MAX,
            have: self.bytes.len(),
        })?;
        let raw = self.take(len)?;
        String::from_utf8(raw.to_vec()).map_err(|_| GgufError::InvalidUtf8(at))
    }
    fn value(&mut self, type_id: u32) -> Result<MetadataValue> {
        Ok(match type_id {
            0 => MetadataValue::U8(self.u8()?),
            1 => MetadataValue::I8(self.u8()? as i8),
            2 => MetadataValue::U16(self.u16()?),
            3 => MetadataValue::I16(self.u16()? as i16),
            4 => MetadataValue::U32(self.u32()?),
            5 => MetadataValue::I32(self.u32()? as i32),
            6 => MetadataValue::F32(f32::from_bits(self.u32()?)),
            7 => MetadataValue::Bool(self.u8()? != 0),
            8 => MetadataValue::String(self.string()?),
            9 => {
                let elem = self.u32()?;
                if elem == 9 {
                    return Err(GgufError::Invalid("nested metadata array".into()));
                }
                let n = self.u64()?;
                if n > 10_000_000 {
                    return Err(GgufError::Invalid(format!("metadata array too long: {n}")));
                }
                let mut out = Vec::with_capacity(n.min(1024) as usize);
                for _ in 0..n {
                    out.push(self.value(elem)?);
                }
                MetadataValue::Array(out)
            }
            10 => MetadataValue::U64(self.u64()?),
            11 => MetadataValue::I64(self.u64()? as i64),
            12 => MetadataValue::F64(f64::from_bits(self.u64()?)),
            other => return Err(GgufError::UnknownMetadataType(other)),
        })
    }
}

/// Parse a GGUF header from the start of `bytes`. `bytes` may be only
/// the header shard (tensor data need not be present); tensor ranges
/// are bounds-checked later, when bytes are actually requested.
/// Versions 2 and 3 share this layout; version 1 (u32 string lengths)
/// is rejected.
pub fn parse_header(bytes: &[u8]) -> Result<GgufHeader> {
    let mut r = Reader { bytes, pos: 0 };
    if r.take(4)? != b"GGUF" {
        return Err(GgufError::BadMagic);
    }
    let version = r.u32()?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let tensor_count = r.u64()?;
    let metadata_count = r.u64()?;
    if tensor_count > 1_000_000 || metadata_count > 1_000_000 {
        return Err(GgufError::Invalid(format!(
            "implausible counts: {tensor_count} tensors, {metadata_count} metadata"
        )));
    }
    let mut metadata = Vec::with_capacity(metadata_count.min(1024) as usize);
    for _ in 0..metadata_count {
        let key = r.string()?;
        let type_id = r.u32()?;
        let value = r.value(type_id)?;
        metadata.push((key, value));
    }
    let mut tensors = Vec::with_capacity(tensor_count.min(4096) as usize);
    let mut seen = std::collections::HashSet::new();
    for _ in 0..tensor_count {
        let name = r.string()?;
        if !seen.insert(name.clone()) {
            return Err(GgufError::DuplicateTensor(name));
        }
        let n_dims = r.u32()?;
        if n_dims > 8 {
            return Err(GgufError::Invalid(format!(
                "tensor {name} has {n_dims} dims"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(r.u64()?);
        }
        let ty = GgufType::from_code(r.u32()?);
        let offset = r.u64()?;
        tensors.push(TensorInfo {
            name,
            dims,
            ty,
            offset,
        });
    }
    let header_len = r.pos as u64;
    let alignment = match metadata
        .iter()
        .find(|(k, _)| k == "general.alignment")
        .map(|(_, v)| v)
    {
        Some(MetadataValue::U32(a)) => *a as u64,
        Some(MetadataValue::U64(a)) => *a,
        _ => 32,
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::Invalid(format!(
            "alignment {alignment} is not a power of two"
        )));
    }
    let data_offset = header_len.div_ceil(alignment) * alignment;
    Ok(GgufHeader {
        version,
        metadata,
        tensors,
        alignment,
        data_offset,
        header_len,
    })
}

// --------------------------------------------------------- dequantize

/// Dequantize `numel` elements of `ty` from raw tensor bytes.
pub fn dequantize_tensor(ty: GgufType, bytes: &[u8], numel: usize) -> Result<Vec<f32>> {
    let need = ty
        .byte_len(numel as u64)
        .ok_or(GgufError::UnsupportedType(ty))? as usize;
    if bytes.len() < need {
        return Err(GgufError::Truncated {
            at: 0,
            needed: need,
            have: bytes.len(),
        });
    }
    let bytes = &bytes[..need];
    Ok(match ty {
        GgufType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        GgufType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        GgufType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect(),
        GgufType::Q8_0 => dequantize_q8_0(bytes, numel),
        GgufType::Q4_K => dequantize_q4_k(bytes, numel),
        other => return Err(GgufError::UnsupportedType(other)),
    })
}

// ------------------------------------------------------------ sources

/// Anything tensors can be resolved from: a byte slice (wasm/shards)
/// or a memory-mapped file (native).
pub trait TensorSource {
    fn header(&self) -> &GgufHeader;
    fn tensor(&self, name: &str) -> Option<&TensorInfo>;
    fn tensor_bytes(&self, name: &str) -> Result<&[u8]>;

    fn dequantize(&self, name: &str) -> Result<Vec<f32>> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let (ty, numel) = (info.ty, info.numel() as usize);
        dequantize_tensor(ty, self.tensor_bytes(name)?, numel)
    }
}

fn slice_tensor<'a>(header: &GgufHeader, bytes: &'a [u8], info: &TensorInfo) -> Result<&'a [u8]> {
    let range = info
        .data_range(header.data_offset)
        .ok_or(GgufError::UnsupportedType(info.ty))?;
    if range.end > bytes.len() as u64 {
        return Err(GgufError::TensorOutOfBounds {
            name: info.name.clone(),
            start: range.start,
            end: range.end,
            have: bytes.len(),
        });
    }
    Ok(&bytes[range.start as usize..range.end as usize])
}

fn build_index(header: &GgufHeader) -> HashMap<String, usize> {
    header
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect()
}

/// GGUF over a borrowed byte slice — the wasm/shard interface. The
/// slice may be a whole file, or a header shard plus whichever tensor
/// shards are resident concatenated at their file offsets; ranges
/// that fall outside the slice error instead of reading garbage.
pub struct GgufFile<'a> {
    header: GgufHeader,
    bytes: &'a [u8],
    index: HashMap<String, usize>,
}

impl<'a> GgufFile<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        let header = parse_header(bytes)?;
        let index = build_index(&header);
        Ok(Self {
            header,
            bytes,
            index,
        })
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }
}

impl TensorSource for GgufFile<'_> {
    fn header(&self) -> &GgufHeader {
        &self.header
    }
    fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }
    fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        slice_tensor(&self.header, self.bytes, info)
    }
}

/// Native memory-mapped GGUF file. The checkpoint is never read into
/// RAM wholesale; the OS pages tensor data in on access.
#[cfg(not(target_arch = "wasm32"))]
pub struct MmapGguf {
    mmap: memmap2::Mmap,
    header: GgufHeader,
    index: HashMap<String, usize>,
}

#[cfg(not(target_arch = "wasm32"))]
impl MmapGguf {
    /// Map `path` and parse its header. Tensor ranges are *not*
    /// required to be inside the file (a header-only file still
    /// inspects); access to a missing range errors. Call
    /// [`Self::validate_ranges`] to check completeness up front.
    ///
    /// The file must not be truncated or mutated while mapped
    /// (standard `memmap2` caveat).
    pub fn open(path: &std::path::Path) -> Result<Self> {
        let file = std::fs::File::open(path)?;
        // SAFETY: read-only mapping; see the mutation caveat above.
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let header = parse_header(&mmap)?;
        let index = build_index(&header);
        Ok(Self {
            mmap,
            header,
            index,
        })
    }

    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Error if any tensor's data range lies outside the file.
    pub fn validate_ranges(&self) -> Result<()> {
        for info in &self.header.tensors {
            slice_tensor(&self.header, &self.mmap, info)?;
        }
        Ok(())
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl TensorSource for MmapGguf {
    fn header(&self) -> &GgufHeader {
        &self.header
    }
    fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.header.tensors[i])
    }
    fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let info = self
            .tensor(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        slice_tensor(&self.header, &self.mmap, info)
    }
}

// ------------------------------------------------------- weight mapping

fn expect_dequant<S: TensorSource>(src: &S, name: &str, want: &[usize]) -> Result<Vec<f32>> {
    let info = src
        .tensor(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
    let got = info.logical_shape();
    if got != want {
        return Err(GgufError::ShapeMismatch {
            name: name.to_string(),
            want: want.to_vec(),
            got,
        });
    }
    src.dequantize(name)
}

/// Load one transformer block's weights into the CPU reference
/// [`BlockWeights`] layout, dequantizing on demand.
///
/// `prefix` is e.g. `transformer.layers.0` or
/// `depformer.3.transformer.layers.2`; `d` is the model width and
/// `hidden` the gated-FFN hidden width (11264 temporal / 2816 depth
/// for Moshika — `TransformerConfig::gated_hidden()`).
///
/// Row order (resolved vs upstream source in v0.3 track 2, see
/// docs/PARITY.md): `self_attn.in_proj_weight` rows are `[Q; K; V]`
/// (transformer.rs:458 reshape `(b,t,3,heads,head_dim)`), and
/// `gating.linear_in.weight` rows are `[gate; up]` with
/// `silu(gate) * up` (transformer.rs:568-571).
pub fn load_block_weights<S: TensorSource>(
    src: &S,
    prefix: &str,
    d: usize,
    hidden: usize,
) -> Result<BlockWeights> {
    let attn_norm = expect_dequant(src, &format!("{prefix}.norm1.alpha"), &[d])?;
    let in_proj = expect_dequant(
        src,
        &format!("{prefix}.self_attn.in_proj_weight"),
        &[3 * d, d],
    )?;
    let wo = expect_dequant(src, &format!("{prefix}.self_attn.out_proj.weight"), &[d, d])?;
    let ffn_norm = expect_dequant(src, &format!("{prefix}.norm2.alpha"), &[d])?;
    let linear_in = expect_dequant(
        src,
        &format!("{prefix}.gating.linear_in.weight"),
        &[2 * hidden, d],
    )?;
    let w_down = expect_dequant(
        src,
        &format!("{prefix}.gating.linear_out.weight"),
        &[d, hidden],
    )?;
    Ok(BlockWeights {
        attn_norm,
        wq: in_proj[..d * d].to_vec(),
        wk: in_proj[d * d..2 * d * d].to_vec(),
        wv: in_proj[2 * d * d..].to_vec(),
        wo,
        ffn_norm,
        w_gate: linear_in[..hidden * d].to_vec(),
        w_up: linear_in[hidden * d..].to_vec(),
        w_down,
    })
}

// -------------------------------------------------------------- writer

/// One tensor to write with [`write_gguf`]. `dims` is GGUF order.
pub struct TensorData<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub ty: GgufType,
    pub bytes: &'a [u8],
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, v: &MetadataValue) {
    match v {
        MetadataValue::U8(x) => out.push(*x),
        MetadataValue::I8(x) => out.push(*x as u8),
        MetadataValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::F32(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
        MetadataValue::Bool(x) => out.push(*x as u8),
        MetadataValue::String(s) => write_string(out, s),
        MetadataValue::Array(items) => {
            // Element type from the first item; empty arrays write U8.
            let elem = items.first().map(|i| i.type_id()).unwrap_or(0);
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for item in items {
                write_value(out, item);
            }
        }
        MetadataValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        MetadataValue::F64(x) => out.extend_from_slice(&x.to_bits().to_le_bytes()),
    }
}

/// Serialize a GGUF file (alignment 32, tensor offsets aligned).
/// Exists for synthetic test fixtures and for repacking a few
/// range-fetched real tensors into a small parity file; it is not a
/// checkpoint converter.
pub fn write_gguf(
    version: u32,
    metadata: &[(String, MetadataValue)],
    tensors: &[TensorData<'_>],
) -> Result<Vec<u8>> {
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;
    for t in tensors {
        cursor = cursor.div_ceil(32) * 32;
        let numel: u64 = t.dims.iter().product();
        if let Some(want) = t.ty.byte_len(numel) {
            if want != t.bytes.len() as u64 {
                return Err(GgufError::Invalid(format!(
                    "tensor {} has {} bytes, want {want} for {:?} {numel} elems",
                    t.name,
                    t.bytes.len(),
                    t.ty
                )));
            }
        }
        offsets.push(cursor);
        cursor += t.bytes.len() as u64;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
    for (k, v) in metadata {
        write_string(&mut out, k);
        out.extend_from_slice(&v.type_id().to_le_bytes());
        write_value(&mut out, v);
    }
    for (t, &offset) in tensors.iter().zip(&offsets) {
        write_string(&mut out, t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.code().to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    let data_start = out.len();
    for (t, &offset) in tensors.iter().zip(&offsets) {
        out.resize(data_start + offset as usize, 0);
        out.extend_from_slice(t.bytes);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{f32_to_f16, quantize_q4_k, quantize_q8_0};

    fn pseudo(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn synthetic_roundtrip_all_supported_types() {
        let norm: Vec<f32> = pseudo(64, 1);
        let norm_bytes: Vec<u8> = norm.iter().flat_map(|v| v.to_le_bytes()).collect();
        let q8_src = pseudo(64 * 32, 2);
        let q8_bytes = quantize_q8_0(&q8_src);
        let f16_src = pseudo(128, 3);
        let f16_bytes: Vec<u8> = f16_src
            .iter()
            .flat_map(|v| f32_to_f16(*v).to_le_bytes())
            .collect();
        let bf16_src = [1.0f32, -2.5, 0.125, 100.0];
        let bf16_bytes: Vec<u8> = bf16_src
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let q4_src = pseudo(256, 4);
        let q4_bytes = quantize_q4_k(&q4_src);
        let metadata = vec![
            (
                "general.name".into(),
                MetadataValue::String("synthetic".into()),
            ),
            ("general.alignment".into(), MetadataValue::U32(32)),
            (
                "some.array".into(),
                MetadataValue::Array(vec![MetadataValue::U32(1), MetadataValue::U32(2)]),
            ),
            ("some.f64".into(), MetadataValue::F64(2.5)),
            ("some.bool".into(), MetadataValue::Bool(true)),
        ];
        let bytes = write_gguf(
            3,
            &metadata,
            &[
                TensorData {
                    name: "norm.alpha",
                    dims: &[64, 1, 1],
                    ty: GgufType::F32,
                    bytes: &norm_bytes,
                },
                TensorData {
                    name: "w.weight",
                    dims: &[32, 64],
                    ty: GgufType::Q8_0,
                    bytes: &q8_bytes,
                },
                TensorData {
                    name: "h.weight",
                    dims: &[128],
                    ty: GgufType::F16,
                    bytes: &f16_bytes,
                },
                TensorData {
                    name: "b.weight",
                    dims: &[4],
                    ty: GgufType::BF16,
                    bytes: &bf16_bytes,
                },
                TensorData {
                    name: "q.weight",
                    dims: &[256],
                    ty: GgufType::Q4_K,
                    bytes: &q4_bytes,
                },
            ],
        )
        .unwrap();
        let file = GgufFile::parse(&bytes).unwrap();
        assert_eq!(file.header().version, 3);
        assert_eq!(file.header().tensors.len(), 5);
        assert_eq!(
            file.header().metadata_get("general.name"),
            Some(&MetadataValue::String("synthetic".into()))
        );
        // Logical shapes: dims reversed, norm padding stripped.
        assert_eq!(file.tensor("norm.alpha").unwrap().logical_shape(), vec![64]);
        assert_eq!(
            file.tensor("w.weight").unwrap().logical_shape(),
            vec![64, 32]
        );
        // Dequant parity vs the quant module directly.
        assert_eq!(file.dequantize("norm.alpha").unwrap(), norm);
        assert_eq!(
            file.dequantize("w.weight").unwrap(),
            dequantize_q8_0(&q8_bytes, 64 * 32)
        );
        assert_eq!(file.dequantize("b.weight").unwrap(), bf16_src.to_vec());
        assert_eq!(
            file.dequantize("q.weight").unwrap(),
            dequantize_q4_k(&q4_bytes, 256)
        );
        let h = file.dequantize("h.weight").unwrap();
        for (a, b) in h.iter().zip(&f16_src) {
            assert!((a - b).abs() < 0.001, "{a} vs {b}");
        }
        assert!(matches!(
            file.tensor_bytes("nope"),
            Err(GgufError::TensorNotFound(_))
        ));
        // Header-only slice parses; tensor access errors cleanly.
        let header_only = &bytes[..file.header().data_offset as usize];
        let hf = GgufFile::parse(header_only).unwrap();
        assert!(matches!(
            hf.tensor_bytes("w.weight"),
            Err(GgufError::TensorOutOfBounds { .. })
        ));
    }

    #[test]
    fn rejects_bad_magic_version_and_truncation() {
        assert!(matches!(
            parse_header(b"NOPE...."),
            Err(GgufError::BadMagic)
        ));
        let mut v1 = b"GGUF".to_vec();
        v1.extend_from_slice(&1u32.to_le_bytes());
        v1.extend_from_slice(&[0; 16]);
        assert!(matches!(
            parse_header(&v1),
            Err(GgufError::UnsupportedVersion(1))
        ));
        let bytes = write_gguf(2, &[], &[]).unwrap();
        assert!(matches!(
            parse_header(&bytes[..10]),
            Err(GgufError::Truncated { .. })
        ));
        // Empty GGUF is legal.
        let h = parse_header(&bytes).unwrap();
        assert_eq!(h.tensors.len(), 0);
        assert_eq!(h.alignment, 32);
    }

    #[test]
    fn synthetic_block_split_and_forward_parity() {
        // d=64, hidden=32 block named like a real temporal layer.
        let (d, hidden) = (64usize, 32usize);
        let norm1 = pseudo(d, 11);
        let norm2 = pseudo(d, 12);
        let in_proj = pseudo(3 * d * d, 13);
        let out_proj = pseudo(d * d, 14);
        let linear_in = pseudo(2 * hidden * d, 15);
        let linear_out = pseudo(d * hidden, 16);
        let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let (n1, n2) = (f32b(&norm1), f32b(&norm2));
        let (ip, op) = (quantize_q8_0(&in_proj), quantize_q8_0(&out_proj));
        let (li, lo) = (quantize_q8_0(&linear_in), quantize_q8_0(&linear_out));
        let p = "transformer.layers.0";
        let bytes = write_gguf(
            2,
            &[],
            &[
                TensorData {
                    name: &format!("{p}.norm1.alpha"),
                    dims: &[64, 1, 1],
                    ty: GgufType::F32,
                    bytes: &n1,
                },
                TensorData {
                    name: &format!("{p}.self_attn.in_proj_weight"),
                    dims: &[64, 192],
                    ty: GgufType::Q8_0,
                    bytes: &ip,
                },
                TensorData {
                    name: &format!("{p}.self_attn.out_proj.weight"),
                    dims: &[64, 64],
                    ty: GgufType::Q8_0,
                    bytes: &op,
                },
                TensorData {
                    name: &format!("{p}.norm2.alpha"),
                    dims: &[64, 1, 1],
                    ty: GgufType::F32,
                    bytes: &n2,
                },
                TensorData {
                    name: &format!("{p}.gating.linear_in.weight"),
                    dims: &[64, 64],
                    ty: GgufType::Q8_0,
                    bytes: &li,
                },
                TensorData {
                    name: &format!("{p}.gating.linear_out.weight"),
                    dims: &[32, 64],
                    ty: GgufType::Q8_0,
                    bytes: &lo,
                },
            ],
        )
        .unwrap();
        let file = GgufFile::parse(&bytes).unwrap();
        let w = load_block_weights(&file, p, d, hidden).unwrap();
        // Split parity against independently dequantized matrices.
        let ip_d = dequantize_q8_0(&ip, 3 * d * d);
        assert_eq!(w.wq, ip_d[..d * d]);
        assert_eq!(w.wk, ip_d[d * d..2 * d * d]);
        assert_eq!(w.wv, ip_d[2 * d * d..]);
        let li_d = dequantize_q8_0(&li, 2 * hidden * d);
        assert_eq!(w.w_gate, li_d[..hidden * d]);
        assert_eq!(w.w_up, li_d[hidden * d..]);
        assert_eq!(w.attn_norm, norm1);
        // Full block forward at these dims runs and is finite.
        let cfg = crate::config::TransformerConfig {
            d_model: d,
            num_heads: 4,
            num_layers: 1,
            dim_feedforward: 4 * d,
            context: 8,
            rope_max_period: 10_000.0,
        };
        let mut kv = crate::kv::KvRingCache::new(1, 8, d);
        let x = pseudo(d, 17);
        let out = crate::cpu::transformer_block_forward(&x, &w, &cfg, &mut kv, 0, 0, true);
        assert_eq!(out.len(), d);
        assert!(out.iter().all(|v| v.is_finite()));
        // Wrong hidden width is a shape error, not a panic.
        assert!(matches!(
            load_block_weights(&file, p, d, 16),
            Err(GgufError::ShapeMismatch { .. })
        ));
    }

    /// Real-tensor parity at full temporal dims (d=4096), gated:
    /// needs a small GGUF "parity pack" containing layer 0's
    /// `norm1.alpha`, `norm2.alpha` (F32) and
    /// `self_attn.out_proj.weight` (Q8_0) with tensor bytes verbatim
    /// from `kyutai/moshika-candle-q8` `model.q8.gguf` (range-fetched,
    /// ~17.9 MB total; see docs/GGUF.md for exact byte ranges and how
    /// the pack was assembled). Reference values below were computed
    /// independently in NumPy (float64) from the same bytes:
    /// `x[i] = 0.5*sin(0.001i) + 0.25*cos(0.00037i)`,
    /// `h = rms_norm(x, norm1)`, `y = out_proj @ h`,
    /// `z = rms_norm(x + y, norm2)`, eps=1e-8.
    ///
    /// Run: `MOSHI_GGUF_PARITY_PACK=/path/pack.gguf cargo test -p
    /// moshi-core -- --ignored real_layer0_parity`
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "needs MOSHI_GGUF_PARITY_PACK (range-fetched real tensors)"]
    fn real_layer0_parity() {
        let path = std::env::var("MOSHI_GGUF_PARITY_PACK")
            .expect("set MOSHI_GGUF_PARITY_PACK to the parity-pack GGUF path");
        let file = MmapGguf::open(std::path::Path::new(&path)).unwrap();
        let p = "transformer.layers.0";
        let norm1 = file.dequantize(&format!("{p}.norm1.alpha")).unwrap();
        let norm2 = file.dequantize(&format!("{p}.norm2.alpha")).unwrap();
        let wo = file
            .dequantize(&format!("{p}.self_attn.out_proj.weight"))
            .unwrap();
        assert_eq!(
            (norm1.len(), norm2.len(), wo.len()),
            (4096, 4096, 4096 * 4096)
        );
        let x: Vec<f32> = (0..4096)
            .map(|i| 0.5 * (0.001 * i as f32).sin() + 0.25 * (0.00037 * i as f32).cos())
            .collect();
        let h = crate::cpu::rms_norm(&x, &norm1, 1e-8);
        let y = crate::cpu::matvec(&wo, 4096, 4096, &h);
        let residual: Vec<f32> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
        let z = crate::cpu::rms_norm(&residual, &norm2, 1e-8);
        // NumPy float64 reference (2026-12-13).
        let y_ref = [
            -0.013308615151153618,
            0.036675851412651284,
            -0.03180039507722494,
            -0.010364819878875,
            -0.015609534939953984,
            0.030297664710070584,
            -0.0369696724972088,
            -0.038294939003418745,
        ];
        let z_ref = [
            0.057568781804951,
            0.06496129078748693,
            0.05375316365049183,
            0.058890933169920875,
            0.05560266657386707,
            0.0662352711527642,
            0.05275961175727683,
            0.051050193426623584,
        ];
        for (i, (&a, &b)) in y.iter().zip(&y_ref).enumerate() {
            assert!((a as f64 - b).abs() < 1e-4, "y[{i}] {a} vs ref {b}");
        }
        for (i, (&a, &b)) in z.iter().zip(&z_ref).enumerate() {
            assert!((a as f64 - b).abs() < 1e-4, "z[{i}] {a} vs ref {b}");
        }
        let y_norm = y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        let z_norm = z.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
        assert!((y_norm - 1.369904063453156).abs() < 1e-3, "y_norm {y_norm}");
        assert!((z_norm - 7.602347915184356).abs() < 1e-3, "z_norm {z_norm}");
        println!("real layer0 parity: y_norm={y_norm:.9} z_norm={z_norm:.9}");
    }

    /// Full-file manifest verification, gated on a local copy of the
    /// 8.17 GB checkpoint. Run: `MOSHI_GGUF_FILE=/path/model.q8.gguf
    /// cargo test -p moshi-core -- --ignored real_file_manifest`
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    #[ignore = "needs MOSHI_GGUF_FILE (full 8.17 GB checkpoint)"]
    fn real_file_manifest() {
        let path =
            std::env::var("MOSHI_GGUF_FILE").expect("set MOSHI_GGUF_FILE to a local model.q8.gguf");
        let file = MmapGguf::open(std::path::Path::new(&path)).unwrap();
        file.validate_ranges().unwrap();
        let manifest = crate::manifest::WeightManifest::moshika();
        let report = crate::manifest::verify_specs(&manifest.tensors, &file.header().tensors);
        assert!(report.is_exact(), "{report:?}");
        assert_eq!(report.matched, 523);
    }
}
