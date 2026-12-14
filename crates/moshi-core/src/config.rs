//! Model configuration.
//!
//! Shapes for the full model follow the published Moshi v0.1 configuration
//! (Kyutai, Apache-2.0; config values read from upstream `lm.rs`, no code
//! copied): a 32-layer temporal transformer (d=4096) over 12.5 Hz frames
//! plus a 6-layer depth transformer ("depformer", d=1024) that walks the
//! 8 Mimi codebooks within each frame.

use serde::{Deserialize, Serialize};

/// One transformer stack (temporal or depth).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TransformerConfig {
    pub d_model: usize,
    pub num_heads: usize,
    pub num_layers: usize,
    pub dim_feedforward: usize,
    /// KV-cache context length, in positions (frames for temporal,
    /// codebook slices for depth).
    pub context: usize,
    /// RoPE base period (`max_period` upstream). The depth transformer
    /// upstream uses no positional embedding; the value is kept here for
    /// uniformity and ignored by the depth path in [`crate::engine`].
    pub rope_max_period: f32,
}

impl TransformerConfig {
    pub fn head_dim(&self) -> usize {
        debug_assert!(self.num_heads > 0 && self.d_model.is_multiple_of(self.num_heads));
        self.d_model / self.num_heads.max(1)
    }

    /// Hidden width of the SiLU-gated FFN. Upstream uses `11*d/4` when
    /// `dim_feedforward == 4*d`, else `2*dim_feedforward/3`. The CPU
    /// reference block in [`crate::cpu`] uses `dim_feedforward` directly
    /// for its synthetic weights; this helper exists for the weight
    /// manifest / parameter accounting of real checkpoints.
    pub fn gated_hidden(&self) -> usize {
        if self.dim_feedforward == 4 * self.d_model {
            11 * self.d_model / 4
        } else {
            2 * self.dim_feedforward / 3
        }
    }
}

/// Full Moshi model configuration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoshiConfig {
    pub temporal: TransformerConfig,
    pub depth: TransformerConfig,
    /// Generated (own-voice) audio codebooks per frame. The user stream
    /// has the same number; upstream streaming therefore embeds
    /// `2 * audio_codebooks` audio streams.
    pub audio_codebooks: usize,
    /// Audio vocabulary including the pad token (last index).
    pub audio_vocab: usize,
    /// Text input vocabulary including pad (last index).
    pub text_in_vocab: usize,
    /// Text output vocabulary (pad is not emitted).
    pub text_out_vocab: usize,
    /// Frames by which acoustic codebooks (1..) lag the semantic
    /// codebook (0) and text. See [`crate::stream`] for the exact
    /// semantics and how this compares to upstream's default.
    pub acoustic_delay_frames: usize,
}

impl MoshiConfig {
    fn v0_1() -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 4096,
                num_heads: 32,
                num_layers: 32,
                dim_feedforward: 16384,
                context: 3000,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 1024,
                num_heads: 16,
                num_layers: 6,
                dim_feedforward: 4096,
                context: 8,
                rope_max_period: 10_000.0,
            },
            audio_codebooks: 8,
            audio_vocab: 2049,
            text_in_vocab: 32001,
            text_out_vocab: 32000,
            acoustic_delay_frames: 2, // upstream lm_generate_multistream default
        }
    }

    /// Moshika (female voice) — same architecture as Moshiko, different
    /// weights (see [`crate::manifest`]).
    pub fn moshika() -> Self {
        Self::v0_1()
    }

    /// Moshiko (male voice).
    pub fn moshiko() -> Self {
        Self::v0_1()
    }

    /// Tiny synthetic config for CPU tests / demos. Not a real model:
    /// weights are seeded noise (see [`crate::engine::TinyDuplexEngine`]).
    pub fn tiny() -> Self {
        Self {
            temporal: TransformerConfig {
                d_model: 64,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 128,
                context: 64,
                rope_max_period: 10_000.0,
            },
            depth: TransformerConfig {
                d_model: 32,
                num_heads: 4,
                num_layers: 2,
                dim_feedforward: 64,
                context: 8,
                rope_max_period: 10_000.0,
            },
            audio_codebooks: 8,
            audio_vocab: 256,
            text_in_vocab: 512,
            text_out_vocab: 511, // start token (511) is input-only, as upstream
            acoustic_delay_frames: 2, // upstream lm_generate_multistream default
        }
    }

    /// Pad token id for audio streams (last vocab index).
    pub fn audio_pad(&self) -> u32 {
        (self.audio_vocab - 1) as u32
    }

    /// Text padding token id. This is **3**, not the last vocab index:
    /// upstream `lm_generate_multistream::Config::v0_1` sets
    /// `text_pad_token: 3` (rust/moshi-core/src/lm_generate_multistream.rs:31)
    /// and the PyTorch model defaults `existing_text_padding_id=3`
    /// (moshi/moshi/models/lm.py:99). v0.2 conflated pad with start.
    pub fn text_pad(&self) -> u32 {
        3
    }

    /// Text start-of-sequence token: the extra input-only id
    /// `text_in_vocab - 1` (32000 for Moshika; upstream
    /// `text_start_token: 32000`, lm_generate_multistream.rs:32, and
    /// `LmModel::text_start_token`, lm.rs:811). Fed as the text input
    /// on the first step; never emitted (`text_out_vocab` excludes it).
    pub fn text_start(&self) -> u32 {
        (self.text_in_vocab - 1) as u32
    }

    /// End-of-text-padding token (upstream `text_eop_token: 0`;
    /// PyTorch `existing_text_end_padding_id=0`, lm.py:100).
    pub fn text_eop(&self) -> u32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moshika_moshiko_shapes() {
        for cfg in [MoshiConfig::moshika(), MoshiConfig::moshiko()] {
            assert_eq!(cfg.temporal.num_layers, 32);
            assert_eq!(cfg.temporal.d_model, 4096);
            assert_eq!(cfg.temporal.num_heads, 32);
            assert_eq!(cfg.temporal.head_dim(), 128);
            assert_eq!(cfg.temporal.dim_feedforward, 16384);
            assert_eq!(cfg.temporal.context, 3000);
            assert_eq!(cfg.depth.num_layers, 6);
            assert_eq!(cfg.depth.d_model, 1024);
            assert_eq!(cfg.depth.head_dim(), 64);
            assert_eq!(cfg.depth.context, 8);
            assert_eq!(cfg.audio_codebooks, 8);
            assert_eq!(cfg.audio_vocab, 2049);
            assert_eq!(cfg.audio_pad(), 2048);
            assert_eq!(cfg.text_in_vocab, 32001);
            assert_eq!(cfg.text_out_vocab, 32000);
            assert_eq!(cfg.acoustic_delay_frames, 2);
            assert_eq!(cfg.audio_pad(), 2048);
            assert_eq!(cfg.text_pad(), 3);
            assert_eq!(cfg.text_eop(), 0);
            assert_eq!(cfg.text_start(), 32000);
            assert_eq!(cfg.temporal.gated_hidden(), 11264);
        }
    }

    #[test]
    fn tiny_shapes_and_serde_roundtrip() {
        let cfg = MoshiConfig::tiny();
        assert_eq!(cfg.temporal.d_model, 64);
        assert_eq!(cfg.depth.d_model, 32);
        let json = serde_json::to_string(&cfg).unwrap();
        let back: MoshiConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, back);
    }
}
