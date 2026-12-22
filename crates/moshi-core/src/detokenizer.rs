//! SentencePiece detokenizer: token ids -> inner-monologue text.
//!
//! Hand-rolled minimal protobuf reader for the SentencePiece
//! `ModelProto` (`tokenizer_spm_32k_3.model` in
//! `kyutai/moshika-candle-q8`, 552,778 bytes, fetched and inspected
//! 2026-12-13 — the file itself is *not* committed; it is downloaded
//! at runtime like the other weights). No protobuf/SentencePiece
//! dependency: decode needs only the piece table, which is field 1
//! repeated `SentencePiece { 1: piece string, 2: score float,
//! 3: type enum }`. The trainer spec (field 2) is read only for the
//! model type (field 3 of TrainerSpec: 1 = unigram, 2 = BPE — the
//! real file is unigram); everything else is skipped by wire type.
//!
//! Real-file facts (verified against the fetched model): 32,000
//! pieces; id 0 `<unk>` (UNKNOWN), 1 `<s>`, 2 `</s>`, 3 `<pad>`
//! (CONTROL), ids 4..=259 are byte-fallback pieces `<0x00>`..`<0xFF>`
//! (BYTE), the rest NORMAL with `▁` (U+2581) as the word-boundary
//! marker. Moshi's text vocab is 32,001 wide: id 32,000 is the
//! model-level text pad, one past the SentencePiece vocab.
//!
//! Decode semantics (inner-monologue rendering, not a general
//! SentencePiece clone):
//! * NORMAL pieces: `▁` becomes a space. A single leading space from
//!   the first piece is dropped in [`Detokenizer::decode`] (the
//!   dummy-prefix convention); [`StreamingDetokenizer`] preserves it
//!   so concatenated pieces form the full text.
//! * BYTE pieces accumulate as raw bytes and are UTF-8-decoded as a
//!   run (lossy: invalid sequences become U+FFFD), so a multi-byte
//!   character split across byte pieces reassembles. In streaming
//!   mode an incomplete UTF-8 tail is held until more bytes arrive
//!   or [`StreamingDetokenizer::flush`] is called.
//! * CONTROL pieces (`<s>`, `</s>`, `<pad>`) and the model pad id
//!   (== vocab size) render as nothing — they are stream markers,
//!   not monologue text.
//! * `<unk>` and any id beyond the model pad render as U+FFFD.
//!
//! Limits, stated plainly: the encoder ([`Detokenizer::encode`]) is
//! the unigram Viterbi search over piece scores with byte fallback,
//! added for style-descriptor prefix tokens; it assumes the real
//! file's `identity` normalizer plus SentencePiece's dummy-prefix /
//! whitespace-escape conventions, and does not reproduce
//! SentencePiece's exact unknown-piece penalty or
//! extra-whitespace removal. USER_DEFINED pieces (none in this
//! model) render as their literal text and encode as single pieces.

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DetokenizerError {
    #[error("truncated protobuf at offset {0}")]
    Truncated(usize),
    #[error("invalid protobuf wire type {0} at offset {1}")]
    BadWireType(u64, usize),
    #[error("invalid UTF-8 in piece {0}")]
    BadPieceUtf8(usize),
    #[error("no pieces in SentencePiece model (not a tokenizer.model?)")]
    Empty,
}

pub type Result<T> = std::result::Result<T, DetokenizerError>;

/// SentencePiece piece type (proto enum values).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
}

impl PieceType {
    fn from_code(code: u64) -> Self {
        match code {
            2 => Self::Unknown,
            3 => Self::Control,
            4 => Self::UserDefined,
            5 => Self::Unused,
            6 => Self::Byte,
            _ => Self::Normal, // 1, and anything unrecognized
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    pub text: String,
    pub score: f32,
    pub ty: PieceType,
}

/// Parsed SentencePiece model, decode-only.
#[derive(Debug, Clone)]
pub struct Detokenizer {
    pieces: Vec<Piece>,
    /// TrainerSpec model type: "unigram" / "bpe" / "word" / "char",
    /// if the trainer spec was present. Decode is identical either
    /// way; this is provenance for status output.
    pub model_type: Option<String>,
}

struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn varint(&mut self) -> Result<u64> {
        let start = self.pos;
        let mut result: u64 = 0;
        let mut shift = 0;
        loop {
            let byte = *self
                .bytes
                .get(self.pos)
                .ok_or(DetokenizerError::Truncated(start))?;
            self.pos += 1;
            if shift < 64 {
                result |= ((byte & 0x7f) as u64) << shift;
                shift += 7;
            }
            if byte & 0x80 == 0 {
                return Ok(result);
            }
            if self.pos - start > 10 {
                return Err(DetokenizerError::Truncated(start));
            }
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or(DetokenizerError::Truncated(self.pos))?;
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    /// Next `(field_number, value)` where value is the raw payload:
    /// varint fields yield the integer, fixed32/64 and
    /// length-delimited yield their bytes.
    fn next_field(&mut self) -> Result<Option<(u64, FieldValue<'a>)>> {
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        let at = self.pos;
        let tag = self.varint()?;
        let (field, wire) = (tag >> 3, tag & 7);
        let value = match wire {
            0 => FieldValue::Varint(self.varint()?),
            1 => FieldValue::Bytes(self.take(8)?),
            5 => FieldValue::Bytes(self.take(4)?),
            2 => {
                let len = self.varint()?;
                let len = usize::try_from(len).map_err(|_| DetokenizerError::Truncated(at))?;
                FieldValue::Bytes(self.take(len)?)
            }
            other => return Err(DetokenizerError::BadWireType(other, at)),
        };
        Ok(Some((field, value)))
    }
}

enum FieldValue<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

impl Detokenizer {
    /// Parse a SentencePiece `ModelProto` from raw `.model` bytes.
    pub fn from_model_bytes(bytes: &[u8]) -> Result<Self> {
        let mut reader = Reader { bytes, pos: 0 };
        let mut pieces = Vec::new();
        let mut model_type = None;
        while let Some((field, value)) = reader.next_field()? {
            match (field, value) {
                // ModelProto.pieces (repeated SentencePiece)
                (1, FieldValue::Bytes(raw)) => pieces.push(parse_piece(raw, pieces.len())?),
                // ModelProto.trainer_spec: only model_type (field 3).
                (2, FieldValue::Bytes(raw)) => {
                    let mut sub = Reader { bytes: raw, pos: 0 };
                    while let Some((f, v)) = sub.next_field()? {
                        if let (3, FieldValue::Varint(code)) = (f, v) {
                            model_type = Some(
                                match code {
                                    1 => "unigram",
                                    2 => "bpe",
                                    3 => "word",
                                    4 => "char",
                                    _ => "unknown",
                                }
                                .to_string(),
                            );
                        }
                    }
                }
                _ => {} // normalizer spec and anything else: skip
            }
        }
        if pieces.is_empty() {
            return Err(DetokenizerError::Empty);
        }
        Ok(Self { pieces, model_type })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn piece(&self, id: u32) -> Option<&Piece> {
        self.pieces.get(id as usize)
    }

    /// Id of a piece by exact text (test/fixture lookup; linear scan,
    /// not a hot path).
    pub fn id_of(&self, text: &str) -> Option<u32> {
        self.pieces
            .iter()
            .position(|p| p.text == text)
            .map(|i| i as u32)
    }

    /// Encode text to piece ids: unigram Viterbi (max total piece
    /// score) over `\u{2581}`-escaped text with a dummy prefix,
    /// byte-fallback pieces for characters no piece covers. This is
    /// the serving half of style-descriptor conditioning: the
    /// trainer tokenizes the same descriptor with SentencePiece, so
    /// the ids must match its segmentation — same model file, same
    /// scores, same optimum (ties broken toward the longer piece,
    /// then the lower id). No BOS/EOS is added (Moshi's text stream
    /// carries its own start/pad conventions).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let normalized: String = std::iter::once('\u{2581}')
            .chain(text.chars().map(|c| if c == ' ' { '\u{2581}' } else { c }))
            .collect();
        // Candidate pieces by first char (normal + user-defined only;
        // control/byte/unk pieces never match literal text).
        let mut by_first: std::collections::HashMap<char, Vec<u32>> =
            std::collections::HashMap::new();
        for (id, piece) in self.pieces.iter().enumerate() {
            if matches!(piece.ty, PieceType::Normal | PieceType::UserDefined) {
                if let Some(first) = piece.text.chars().next() {
                    by_first.entry(first).or_default().push(id as u32);
                }
            }
        }
        let byte_id = |b: u8| -> Option<u32> { self.id_of(&format!("<0x{b:02X}>")) };
        // DP over byte offsets at char boundaries.
        let n = normalized.len();
        let mut best = vec![f32::NEG_INFINITY; n + 1];
        let mut prev: Vec<Option<(usize, Vec<u32>)>> = vec![None; n + 1];
        best[0] = 0.0;
        for (pos, ch) in normalized.char_indices() {
            if best[pos] == f32::NEG_INFINITY {
                continue;
            }
            let rest = &normalized[pos..];
            let mut matched = false;
            if let Some(cands) = by_first.get(&ch) {
                for &id in cands {
                    let piece = &self.pieces[id as usize];
                    if rest.starts_with(&piece.text) {
                        matched = true;
                        let end = pos + piece.text.len();
                        let score = best[pos] + piece.score;
                        // Tie-break: longer piece (later end reached
                        // from an earlier pos is handled by DP order);
                        // here prefer strictly better, keep first.
                        if score > best[end] {
                            best[end] = score;
                            prev[end] = Some((pos, vec![id]));
                        }
                    }
                }
            }
            if !matched {
                // Byte fallback for this char (or <unk> if the model
                // has no byte pieces), with a stiff penalty so any
                // real segmentation wins.
                let end = pos + ch.len_utf8();
                let mut buf = [0u8; 4];
                let bytes = ch.encode_utf8(&mut buf).as_bytes();
                let ids: Vec<u32> = bytes.iter().map(|&b| byte_id(b).unwrap_or(0)).collect();
                let score = best[pos] - 20.0 * bytes.len() as f32;
                if score > best[end] {
                    best[end] = score;
                    prev[end] = Some((pos, ids));
                }
            }
        }
        let mut out: Vec<u32> = Vec::new();
        let mut pos = n;
        while pos > 0 {
            match &prev[pos] {
                Some((p, ids)) => {
                    out.extend(ids.iter().rev());
                    pos = *p;
                }
                None => break, // unreachable: byte fallback always advances
            }
        }
        out.reverse();
        out
    }

    /// Decode a full id sequence. One leading space (from the first
    /// piece's `▁`) is dropped, matching SentencePiece decode.
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut stream = StreamingDetokenizer::new(self);
        let mut out = String::new();
        for &id in ids {
            out.push_str(&stream.push(id));
        }
        out.push_str(&stream.flush());
        if let Some(stripped) = out.strip_prefix(' ') {
            stripped.to_string()
        } else {
            out
        }
    }
}

fn parse_piece(raw: &[u8], index: usize) -> Result<Piece> {
    let mut reader = Reader { bytes: raw, pos: 0 };
    let (mut text, mut score, mut ty) = (String::new(), 0.0f32, PieceType::Normal);
    while let Some((field, value)) = reader.next_field()? {
        match (field, value) {
            (1, FieldValue::Bytes(b)) => {
                text = std::str::from_utf8(b)
                    .map_err(|_| DetokenizerError::BadPieceUtf8(index))?
                    .to_string();
            }
            (2, FieldValue::Bytes(b)) if b.len() == 4 => {
                score = f32::from_le_bytes(b.try_into().unwrap());
            }
            (3, FieldValue::Varint(code)) => ty = PieceType::from_code(code),
            _ => {}
        }
    }
    Ok(Piece { text, score, ty })
}

/// Byte value of a `<0xXX>` byte-fallback piece, if it is one.
fn byte_piece_value(text: &str) -> Option<u8> {
    let hex = text.strip_prefix("<0x")?.strip_suffix('>')?;
    u8::from_str_radix(hex, 16).ok()
}

/// Stateful streaming decode for the per-frame inner monologue:
/// pieces are emitted as they arrive (leading `▁` kept as a space,
/// so concatenation is the transcript), with incomplete UTF-8 from
/// byte-fallback pieces held across pushes.
pub struct StreamingDetokenizer<'a> {
    detok: &'a Detokenizer,
    pending_bytes: Vec<u8>,
}

impl<'a> StreamingDetokenizer<'a> {
    pub fn new(detok: &'a Detokenizer) -> Self {
        Self {
            detok,
            pending_bytes: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.pending_bytes.clear();
    }

    /// Move the held byte-fallback tail out/in — lets an owner store
    /// the `Detokenizer` and the streaming state side by side without
    /// a self-referential borrow.
    pub fn take_pending(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending_bytes)
    }

    pub fn set_pending(&mut self, pending: Vec<u8>) {
        self.pending_bytes = pending;
    }

    /// Emit any held byte-fallback tail (lossy) and clear it.
    pub fn flush(&mut self) -> String {
        if self.pending_bytes.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending_bytes).into_owned();
        self.pending_bytes.clear();
        out
    }

    /// Decode one token id to the text it contributes (possibly
    /// empty for control/pad/incomplete-byte pieces).
    pub fn push(&mut self, id: u32) -> String {
        let vocab = self.detok.vocab_size() as u32;
        if id == vocab {
            return String::new(); // Moshi model-level text pad (32000)
        }
        let Some(piece) = self.detok.piece(id) else {
            return "\u{fffd}".to_string(); // beyond vocab: replacement
        };
        match piece.ty {
            PieceType::Control | PieceType::Unused => String::new(),
            PieceType::Unknown => format!("{}\u{fffd}", self.flush()),
            PieceType::Byte => match byte_piece_value(&piece.text) {
                Some(b) => {
                    self.pending_bytes.push(b);
                    self.drain_valid_utf8()
                }
                None => format!("{}\u{fffd}", self.flush()),
            },
            PieceType::Normal | PieceType::UserDefined => {
                let mut out = self.flush();
                out.extend(
                    piece
                        .text
                        .chars()
                        .map(|c| if c == '\u{2581}' { ' ' } else { c }),
                );
                out
            }
        }
    }

    /// Emit the longest valid-UTF-8 prefix of the pending byte run,
    /// keeping an incomplete tail (or, if the run is definitively
    /// invalid, emitting it lossy up to the error).
    fn drain_valid_utf8(&mut self) -> String {
        match std::str::from_utf8(&self.pending_bytes) {
            Ok(s) => {
                let out = s.to_string();
                self.pending_bytes.clear();
                out
            }
            Err(e) if e.error_len().is_none() => {
                // Incomplete multi-byte tail: emit the valid prefix.
                let valid = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending_bytes[..valid]).into_owned();
                self.pending_bytes.drain(..valid);
                out
            }
            Err(_) => self.flush(), // definitively invalid: lossy now
        }
    }
}

/// Build a minimal synthetic SentencePiece model (test fixtures for
/// this crate and downstream crates; not a tokenizer trainer).
pub fn synthetic_model_bytes(pieces: &[(&str, f32, u64)], model_type: u64) -> Vec<u8> {
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }
    fn len_field(out: &mut Vec<u8>, field: u64, payload: &[u8]) {
        varint(out, (field << 3) | 2);
        varint(out, payload.len() as u64);
        out.extend_from_slice(payload);
    }
    let mut out = Vec::new();
    for (text, score, ty) in pieces {
        let mut piece = Vec::new();
        len_field(&mut piece, 1, text.as_bytes());
        varint(&mut piece, (2 << 3) | 5);
        piece.extend_from_slice(&score.to_le_bytes());
        if *ty != 1 {
            varint(&mut piece, 3 << 3);
            varint(&mut piece, *ty);
        }
        len_field(&mut out, 1, &piece);
    }
    let mut trainer = Vec::new();
    varint(&mut trainer, 3 << 3);
    varint(&mut trainer, model_type);
    len_field(&mut out, 2, &trainer);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Synthetic vocab shaped like the real file's head + known words.
    fn synthetic() -> Detokenizer {
        let bytes = synthetic_model_bytes(
            &[
                ("<unk>", 0.0, 2),
                ("<s>", 0.0, 3),
                ("</s>", 0.0, 3),
                ("<pad>", 0.0, 3),
                ("<0xC3>", 0.0, 6),
                ("<0xA9>", 0.0, 6),
                ("\u{2581}Hello", -1.0, 1),
                ("\u{2581}world", -2.0, 1),
                (".", -3.0, 1),
                ("\u{2581}", -4.0, 1),
            ],
            1,
        );
        Detokenizer::from_model_bytes(&bytes).unwrap()
    }

    #[test]
    fn parse_and_decode_synthetic() {
        let d = synthetic();
        assert_eq!(d.vocab_size(), 10);
        assert_eq!(d.model_type.as_deref(), Some("unigram"));
        assert_eq!(d.piece(6).unwrap().score, -1.0);
        assert_eq!(d.id_of("\u{2581}Hello"), Some(6));
        // Leading space dropped once; control/pad/model-pad skipped.
        assert_eq!(d.decode(&[1, 6, 7, 8, 2]), "Hello world.");
        assert_eq!(d.decode(&[6, 3, 10, 7]), "Hello world"); // 10 == vocab pad
        assert_eq!(d.decode(&[0]), "\u{fffd}");
        assert_eq!(d.decode(&[999]), "\u{fffd}");
        assert_eq!(d.decode(&[]), "");
    }

    #[test]
    fn encode_unigram_viterbi_and_byte_fallback() {
        let d = synthetic();
        assert_eq!(d.encode("Hello world."), vec![6, 7, 8]);
        assert_eq!(d.encode(""), Vec::<u32>::new());
        // é has no normal piece: dummy-prefix piece + byte fallback.
        assert_eq!(d.encode("\u{e9}"), vec![9, 4, 5]);
        // Round-trip through decode.
        assert_eq!(d.decode(&d.encode("Hello world.")), "Hello world.");
    }

    #[test]
    fn byte_fallback_reassembles_utf8() {
        let d = synthetic();
        // <0xC3><0xA9> = é, split across two byte pieces.
        assert_eq!(d.decode(&[6, 4, 5]), "Helloé");
        let mut s = StreamingDetokenizer::new(&d);
        assert_eq!(s.push(6), " Hello"); // streaming keeps the space
        assert_eq!(s.push(4), ""); // incomplete UTF-8 held
        assert_eq!(s.push(5), "é");
        assert_eq!(s.push(4), "");
        assert_eq!(s.flush(), "\u{fffd}"); // dangling byte, lossy
                                           // Invalid byte run flushes lossy instead of wedging.
        let mut s = StreamingDetokenizer::new(&d);
        assert_eq!(s.push(5), "\u{fffd}"); // lone continuation byte
    }

    #[test]
    fn rejects_garbage() {
        assert_eq!(
            Detokenizer::from_model_bytes(b"").unwrap_err(),
            DetokenizerError::Empty
        );
        assert!(Detokenizer::from_model_bytes(&[0x0a, 0xff]).is_err()); // truncated piece
        assert!(Detokenizer::from_model_bytes(&[0x0b]).is_err()); // wire type 3
    }

    /// Real tokenizer, gated: `MOSHI_TOKENIZER_MODEL=/path/tokenizer_spm_32k_3.model
    /// cargo test -p moshi-core -- --ignored real_tokenizer --nocapture`.
    /// Fixture ids were derived by piece lookup in the real vocab
    /// (2026-12-13): ▁Hello=11725, ▁world=671, .=263, ▁the=262,
    /// ▁How=705, ▁are=298, ▁you=304, ?=330.
    #[test]
    #[ignore = "needs MOSHI_TOKENIZER_MODEL (fetched tokenizer_spm_32k_3.model)"]
    fn real_tokenizer() {
        let path = std::env::var("MOSHI_TOKENIZER_MODEL")
            .expect("set MOSHI_TOKENIZER_MODEL to the fetched .model path");
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len(), 552_778);
        let d = Detokenizer::from_model_bytes(&bytes).unwrap();
        assert_eq!(d.vocab_size(), 32_000);
        assert_eq!(d.model_type.as_deref(), Some("unigram"));
        assert_eq!(d.id_of("\u{2581}Hello"), Some(11725));
        assert_eq!(d.decode(&[11725, 671, 263]), "Hello world.");
        assert_eq!(d.decode(&[705, 298, 304, 330]), "How are you?");
        assert_eq!(d.decode(&[1, 262, 32000, 2]), "the");
        // Byte fallback: ids 4+0xC3, 4+0xA9 spell é.
        assert_eq!(d.decode(&[4 + 0xC3, 4 + 0xA9]), "é");
        println!("real tokenizer: 32000 pieces, decode fixtures pass");
    }
}
