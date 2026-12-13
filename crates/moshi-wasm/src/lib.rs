//! moshi-wasm — browser wasm-bindgen API over moshi-core.
//!
//! Honest status (v0.1): this wraps [`TinyDuplexEngine`], a tiny synthetic
//! config used to exercise the full-duplex frame loop end to end. The real
//! 7B Moshika/Moshiko weights are **not** loaded and do not run here yet.
//! `status()` says so in machine-readable form; the web demo surfaces it.
//!
//! Frame contract is Moshi's: 24 kHz mono, one 80 ms frame (1920 samples)
//! in, one 80 ms frame out, plus inner-monologue text token and agent
//! audio tokens for that frame.

use moshi_audio::{FRAME_SAMPLES, SAMPLE_RATE};
use moshi_core::{DuplexEngine, MoshiConfig, TinyDuplexEngine};

/// Platform-independent engine state shared by the wasm wrapper and
/// native tests, so desktop `cargo test` exercises the browser code path.
pub struct EngineCore {
    inner: TinyDuplexEngine,
    frames: u64,
    last_text_token: Option<u32>,
    last_audio_tokens: Vec<u32>,
}

impl Default for EngineCore {
    fn default() -> Self {
        Self::new()
    }
}

impl EngineCore {
    pub fn new() -> Self {
        Self {
            inner: TinyDuplexEngine::tiny(),
            frames: 0,
            last_text_token: None,
            last_audio_tokens: Vec::new(),
        }
    }

    /// Push one 80 ms frame of 24 kHz mono PCM, get one frame back.
    /// Short input is zero-padded, long input truncated; output is always
    /// exactly [`FRAME_SAMPLES`] so the worklet ring buffer never guesses.
    pub fn push_frame(&mut self, input: &[f32]) -> Vec<f32> {
        let mut frame = vec![0.0f32; FRAME_SAMPLES];
        let n = input.len().min(FRAME_SAMPLES);
        frame[..n].copy_from_slice(&input[..n]);
        let out = self.inner.push_frame(&frame);
        self.frames += 1;
        self.last_text_token = out.text_token;
        self.last_audio_tokens = out.audio_tokens;
        let mut pcm = out.pcm;
        pcm.resize(FRAME_SAMPLES, 0.0);
        pcm.truncate(FRAME_SAMPLES);
        pcm
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }
    pub fn last_text_token(&self) -> Option<u32> {
        self.last_text_token
    }
    pub fn last_audio_tokens(&self) -> &[u32] {
        &self.last_audio_tokens
    }

    /// Machine-readable honest status. `real_weights_loaded` stays false
    /// until the 7B checkpoint actually runs in this crate.
    pub fn status_json(&self) -> String {
        serde_json::json!({
            "engine": "moshi-wasm",
            "version": env!("CARGO_PKG_VERSION"),
            "model": "tiny-synthetic",
            "real_weights_loaded": false,
            "status": "tiny synthetic config only; 7B Moshika/Moshiko weights are not loaded and do not run in the browser yet",
            "sample_rate": SAMPLE_RATE,
            "frame_samples": FRAME_SAMPLES,
            "frame_ms": 80,
            "frames_processed": self.frames,
            "last_text_token": self.last_text_token,
            "backend": if cfg!(target_arch = "wasm32") { "wasm-cpu" } else { "native-cpu" },
        })
        .to_string()
    }
}

/// Shapes of the real (not yet running) Moshika config and the tiny config
/// that actually runs, as JSON. Configs render via `Debug` so this stays
/// correct whatever fields moshi-core grows.
fn config_json(c: &MoshiConfig) -> serde_json::Value {
    serde_json::json!({
        "temporal": {"d_model": c.temporal.d_model, "num_heads": c.temporal.num_heads,
            "num_layers": c.temporal.num_layers, "dim_feedforward": c.temporal.dim_feedforward,
            "context": c.temporal.context},
        "depth": {"d_model": c.depth.d_model, "num_heads": c.depth.num_heads,
            "num_layers": c.depth.num_layers, "dim_feedforward": c.depth.dim_feedforward,
            "context": c.depth.context},
        "audio_codebooks": c.audio_codebooks, "audio_vocab": c.audio_vocab,
        "text_in_vocab": c.text_in_vocab, "text_out_vocab": c.text_out_vocab,
    })
}

pub fn config_info_json() -> String {
    serde_json::json!({
        "moshika": config_json(&MoshiConfig::moshika()),
        "tiny": config_json(&MoshiConfig::tiny()),
        "sample_rate": SAMPLE_RATE,
        "frame_samples": FRAME_SAMPLES,
        "frame_ms": 80,
        "frames_per_second": 12.5,
        "note": "moshika shapes describe the target 7B checkpoint; only the tiny synthetic config executes in v0.1",
    })
    .to_string()
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::{config_info_json, EngineCore};
    use js_sys::Float32Array;
    use wasm_bindgen::prelude::*;

    /// JS-facing engine: one instance per conversation, `push_frame`
    /// called once per 80 ms of captured audio from the worker.
    #[wasm_bindgen]
    pub struct MoshiEngine {
        core: EngineCore,
    }

    #[wasm_bindgen]
    impl MoshiEngine {
        #[wasm_bindgen(constructor)]
        pub fn new() -> MoshiEngine {
            MoshiEngine {
                core: EngineCore::new(),
            }
        }

        /// Float32Array(1920) in -> Float32Array(1920) out.
        pub fn push_frame(&mut self, input: &Float32Array) -> Float32Array {
            let mut buf = vec![0.0f32; input.length() as usize];
            input.copy_to(&mut buf);
            Float32Array::from(self.core.push_frame(&buf).as_slice())
        }

        pub fn last_text_token(&self) -> Option<u32> {
            self.core.last_text_token()
        }
        pub fn last_audio_tokens(&self) -> Vec<u32> {
            self.core.last_audio_tokens().to_vec()
        }
        pub fn frames_processed(&self) -> u64 {
            self.core.frames()
        }
        /// Honest status JSON.
        pub fn status(&self) -> String {
            self.core.status_json()
        }
        /// Moshika + tiny config shapes as JSON.
        pub fn config_info(&self) -> String {
            config_info_json()
        }
    }

    #[wasm_bindgen]
    pub fn moshi_config_info() -> String {
        config_info_json()
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_api::{moshi_config_info, MoshiEngine};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn push_frame_always_returns_one_frame() {
        let mut e = EngineCore::new();
        assert_eq!(e.push_frame(&vec![0.0; FRAME_SAMPLES]).len(), FRAME_SAMPLES);
        assert_eq!(e.push_frame(&[0.5; 10]).len(), FRAME_SAMPLES);
        assert_eq!(
            e.push_frame(&vec![0.0; FRAME_SAMPLES * 2]).len(),
            FRAME_SAMPLES
        );
        assert_eq!(e.frames(), 3);
    }

    #[test]
    fn status_is_honest_about_tiny_model() {
        let v: serde_json::Value = serde_json::from_str(&EngineCore::new().status_json()).unwrap();
        assert_eq!(v["real_weights_loaded"], false);
        assert_eq!(v["model"], "tiny-synthetic");
        assert_eq!(v["sample_rate"], 24000);
        assert_eq!(v["frame_samples"], 1920);
    }

    #[test]
    fn config_info_mentions_both_configs() {
        let v: serde_json::Value = serde_json::from_str(&config_info_json()).unwrap();
        assert!(v["moshika"]["temporal"]["d_model"]
            .as_u64()
            .is_some_and(|d| d > 0));
        assert!(v["tiny"]["temporal"]["d_model"]
            .as_u64()
            .is_some_and(|d| d > 0));
    }
}
