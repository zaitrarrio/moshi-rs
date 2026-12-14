//! moshi-core — core of moshi-rs, a Rust implementation of Kyutai's
//! Moshi full-duplex speech-to-speech model. No Burn, no Candle.
//!
//! v0.1 scope (honest stubs, real tested logic):
//! * [`config`] — Moshika/Moshiko/tiny shapes.
//! * [`quant`] — ggml Q8_0 / Q4_K quantize + dequantize reference.
//! * [`sampling`] — temperature/top-k/top-p, seeded xorshift RNG.
//! * [`kv`] — per-layer KV ring cache.
//! * [`stream`] — text/semantic/acoustic delay alignment.
//! * [`cpu`] — CPU reference transformer ops (kernel ground truth).
//! * [`manifest`] — checkpoint file/tensor map, verified against the
//!   real Moshika GGUF header (523/523).
//! * [`gguf`] — GGUF v2/v3 loader: header parse, mmap (native) /
//!   byte-slice (wasm) tensor access, Q8_0/F32/F16/BF16/Q4_K dequant.
//! * [`model`] — complete temporal+depth LM step from any weight
//!   source (mmap GGUF fused Q8 matvec, parity pack, dense,
//!   structured synthetic at full shape); upstream semantics
//!   resolved in docs/PARITY.md.
//! * [`shard`] — Q4_K shard pipeline: precision policy, exact shard
//!   plan from the manifest, streaming Q8 GGUF -> shards + manifest
//!   converter (native), per-shard SHA-256 ([`sha256`]).
//! * [`detokenizer`] — SentencePiece decode (hand-rolled protobuf
//!   piece-table parse, byte-fallback reassembly, streaming mode).
//!   Decode only; no encoder.
//! * [`engine`] — [`DuplexEngine`] trait + [`TinyDuplexEngine`],
//!   a deterministic synthetic-weight engine running the real
//!   streaming computation shape. It is not speech and uses no real
//!   weights; Mimi tokenization/synthesis are documented stubs.
//!
//! Architecture/config values and tensor-path names were read from
//! upstream Kyutai Moshi (Apache-2.0); no upstream code is copied.
//! Quant/sampling patterns are adapted from the user's chatterbox-rs.

pub mod config;
pub mod cpu;
pub mod detokenizer;
pub mod engine;
pub mod gguf;
pub mod kv;
pub mod manifest;
pub mod model;
pub mod quant;
pub mod sampling;
pub mod sha256;
pub mod shard;
pub mod stream;

pub use config::{MoshiConfig, TransformerConfig};
#[cfg(feature = "revoice")]
pub use engine::RevoiceEngine;
pub use engine::{DuplexEngine, FrameOut, TinyDuplexEngine};
