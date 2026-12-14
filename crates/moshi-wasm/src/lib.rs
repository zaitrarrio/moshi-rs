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

use moshi_audio::{MimiCodec, StubMimi, FRAME_SAMPLES, SAMPLE_RATE};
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

/// Conversation-app core (web-app page): real Mimi codec when the
/// checkpoint is loaded (feature `mimi`), stub codec otherwise,
/// plus the tiny synthetic duplex engine at token level. The 7B
/// Moshi LM does not run here; `status_json` says so.
pub struct AppCore {
    tiny: TinyDuplexEngine,
    stub: StubMimi,
    detok: Option<moshi_core::detokenizer::Detokenizer>,
    detok_pending: Vec<u8>,
    last_text_piece: String,
    #[cfg(feature = "mimi")]
    mimi: Option<moshi_mimi::Mimi>,
    frames: u64,
    last_text_token: Option<u32>,
    last_user_tokens: Vec<u32>,
    last_own_tokens: Vec<u32>,
}

impl Default for AppCore {
    fn default() -> Self {
        Self::new()
    }
}

impl AppCore {
    pub fn new() -> Self {
        Self {
            tiny: TinyDuplexEngine::tiny(),
            stub: StubMimi::new(8),
            detok: None,
            detok_pending: Vec::new(),
            last_text_piece: String::new(),
            #[cfg(feature = "mimi")]
            mimi: None,
            frames: 0,
            last_text_token: None,
            last_user_tokens: Vec::new(),
            last_own_tokens: Vec::new(),
        }
    }

    pub fn mimi_loaded(&self) -> bool {
        #[cfg(feature = "mimi")]
        {
            self.mimi.is_some()
        }
        #[cfg(not(feature = "mimi"))]
        {
            false
        }
    }

    /// Load the SentencePiece tokenizer model bytes for inner-
    /// monologue detokenization. Returns vocab size. Note the tiny
    /// engine's text tokens are synthetic (vocab 512): detokenized
    /// through the real 32k vocab they render as gibberish pieces,
    /// which is exactly what the UI labels them. With the real 7B
    /// this is the actual monologue text.
    pub fn load_tokenizer(&mut self, bytes: &[u8]) -> Result<usize, String> {
        let detok = moshi_core::detokenizer::Detokenizer::from_model_bytes(bytes)
            .map_err(|e| e.to_string())?;
        let vocab = detok.vocab_size();
        self.detok = Some(detok);
        self.detok_pending.clear();
        self.last_text_piece.clear();
        Ok(vocab)
    }

    pub fn tokenizer_loaded(&self) -> bool {
        self.detok.is_some()
    }

    /// Text contributed by the most recent tiny_step's text token,
    /// or empty if no tokenizer is loaded (UI falls back to ids).
    pub fn last_text_piece(&self) -> &str {
        &self.last_text_piece
    }

    pub fn codec_name(&self) -> &'static str {
        if self.mimi_loaded() {
            "mimi-real"
        } else {
            "stub-not-a-codec"
        }
    }

    /// Load the real Mimi checkpoint from safetensors bytes.
    #[cfg(feature = "mimi")]
    pub fn load_mimi(&mut self, bytes: &[u8]) -> Result<(), String> {
        let m = moshi_mimi::Mimi::from_safetensors_bytes(moshi_mimi::MimiConfig::v0_1(8), bytes)
            .map_err(|e| e.to_string())?;
        self.mimi = Some(m);
        Ok(())
    }
    #[cfg(not(feature = "mimi"))]
    pub fn load_mimi(&mut self, _bytes: &[u8]) -> Result<(), String> {
        Err("moshi-wasm built without the `mimi` feature".into())
    }

    pub fn encode_frame(&mut self, pcm: &[f32]) -> Vec<u32> {
        #[cfg(feature = "mimi")]
        if let Some(m) = &mut self.mimi {
            let t = MimiCodec::encode_frame(m, pcm);
            self.last_user_tokens = t.clone();
            return t;
        }
        let t = self.stub.encode_frame(pcm);
        self.last_user_tokens = t.clone();
        t
    }

    pub fn decode_frame(&mut self, tokens: &[u32]) -> Vec<f32> {
        #[cfg(feature = "mimi")]
        if let Some(m) = &mut self.mimi {
            return MimiCodec::decode_frame(m, tokens);
        }
        self.stub.decode_frame(tokens)
    }

    /// Tiny synthetic brain step: user tokens -> own tokens.
    pub fn tiny_step(&mut self, user_tokens: &[u32]) -> Vec<u32> {
        let out = self.tiny.push_tokens(user_tokens);
        self.frames += 1;
        self.last_text_token = out.text_token;
        self.last_text_piece = match (&self.detok, out.text_token) {
            (Some(detok), Some(id)) => {
                let mut stream = moshi_core::detokenizer::StreamingDetokenizer::new(detok);
                stream.set_pending(std::mem::take(&mut self.detok_pending));
                let piece = stream.push(id);
                self.detok_pending = stream.take_pending();
                piece
            }
            _ => String::new(),
        };
        self.last_own_tokens = out.audio_tokens.clone();
        out.audio_tokens
    }

    pub fn set_sampling(&mut self, temperature: f32, top_k: usize) {
        self.tiny.set_sampling(temperature, top_k);
    }

    pub fn reset(&mut self) {
        self.tiny.reset();
        self.stub.reset();
        #[cfg(feature = "mimi")]
        if let Some(m) = &mut self.mimi {
            m.reset();
        }
        self.frames = 0;
        self.last_text_token = None;
        self.detok_pending.clear();
        self.last_text_piece.clear();
    }

    pub fn last_text_token(&self) -> Option<u32> {
        self.last_text_token
    }
    pub fn frames(&self) -> u64 {
        self.frames
    }

    pub fn status_json(&self) -> String {
        serde_json::json!({
            "app": "moshi-rs-app",
            "version": env!("CARGO_PKG_VERSION"),
            "codec": self.codec_name(),
            "mimi_loaded": self.mimi_loaded(),
            "tokenizer_loaded": self.tokenizer_loaded(),
            "tokenizer_vocab": self.detok.as_ref().map(|d| d.vocab_size()),
            "brain": "tiny-synthetic",
            "moshi_7b_loaded": false,
            "status": "real Mimi codec when checkpoint loaded; brain is the tiny synthetic engine; 7B Moshika/Moshiko does not run in the browser yet",
            "sample_rate": SAMPLE_RATE,
            "frame_samples": FRAME_SAMPLES,
            "frame_ms": 80,
            "frames_processed": self.frames,
        }).to_string()
    }
}

#[cfg(target_arch = "wasm32")]
mod wasm_api {
    use super::{config_info_json, AppCore, EngineCore};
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

    /// Conversation app API (web-app): codec + tiny brain at token
    /// level so the worker can time encode/engine/decode separately.
    #[wasm_bindgen]
    pub struct MoshiApp {
        core: AppCore,
    }

    #[wasm_bindgen]
    impl MoshiApp {
        #[wasm_bindgen(constructor)]
        pub fn new() -> MoshiApp {
            MoshiApp {
                core: AppCore::new(),
            }
        }

        /// Load real Mimi safetensors bytes. Throws on parse error.
        pub fn load_mimi(&mut self, bytes: &[u8]) -> Result<(), JsValue> {
            self.core
                .load_mimi(bytes)
                .map_err(|e| JsValue::from_str(&e))
        }
        pub fn mimi_loaded(&self) -> bool {
            self.core.mimi_loaded()
        }
        /// Load SentencePiece tokenizer bytes; returns vocab size.
        pub fn load_tokenizer(&mut self, bytes: &[u8]) -> Result<usize, JsValue> {
            self.core
                .load_tokenizer(bytes)
                .map_err(|e| JsValue::from_str(&e))
        }
        pub fn tokenizer_loaded(&self) -> bool {
            self.core.tokenizer_loaded()
        }
        pub fn last_text_piece(&self) -> String {
            self.core.last_text_piece().to_string()
        }
        pub fn codec_name(&self) -> String {
            self.core.codec_name().to_string()
        }

        pub fn encode_frame(&mut self, pcm: &Float32Array) -> Vec<u32> {
            let mut buf = vec![0.0f32; pcm.length() as usize];
            pcm.copy_to(&mut buf);
            self.core.encode_frame(&buf)
        }
        pub fn decode_frame(&mut self, tokens: &[u32]) -> Float32Array {
            Float32Array::from(self.core.decode_frame(tokens).as_slice())
        }
        pub fn tiny_step(&mut self, user_tokens: &[u32]) -> Vec<u32> {
            self.core.tiny_step(user_tokens)
        }
        pub fn set_sampling(&mut self, temperature: f32, top_k: usize) {
            self.core.set_sampling(temperature, top_k);
        }
        pub fn reset(&mut self) {
            self.core.reset();
        }
        pub fn last_text_token(&self) -> Option<u32> {
            self.core.last_text_token()
        }
        pub fn status(&self) -> String {
            self.core.status_json()
        }
    }

    #[wasm_bindgen]
    pub fn moshi_config_info() -> String {
        config_info_json()
    }
}

#[cfg(target_arch = "wasm32")]
pub use wasm_api::{moshi_config_info, MoshiApp, MoshiEngine};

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
    fn app_core_stub_loopback_and_tiny_step() {
        let mut app = AppCore::new();
        assert!(!app.mimi_loaded());
        assert_eq!(app.codec_name(), "stub-not-a-codec");
        let toks = app.encode_frame(&vec![0.1; FRAME_SAMPLES]);
        assert_eq!(toks.len(), 8);
        let own = app.tiny_step(&toks);
        assert_eq!(own.len(), 8);
        assert_eq!(app.decode_frame(&own).len(), FRAME_SAMPLES);
        app.set_sampling(0.0, 1);
        let own2 = app.tiny_step(&toks);
        assert_eq!(own2.len(), 8);
        app.reset();
        assert_eq!(app.frames(), 0);
        let v: serde_json::Value = serde_json::from_str(&app.status_json()).unwrap();
        assert_eq!(v["moshi_7b_loaded"], false);
    }

    #[test]
    fn app_core_tokenizer_detokenizes_text_token() {
        let mut app = AppCore::new();
        assert!(!app.tokenizer_loaded());
        let own = app.tiny_step(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(own.len(), 8);
        assert_eq!(app.last_text_piece(), ""); // no tokenizer: ids only
                                               // Synthetic vocab covering the tiny engine's 512 text ids:
                                               // every id renders as " x<id>" so the piece is checkable.
        let pieces: Vec<(String, f32, u64)> = (0..512)
            .map(|i| (format!("\u{2581}x{i}"), 0.0, 1))
            .collect();
        let refs: Vec<(&str, f32, u64)> = pieces
            .iter()
            .map(|(t, s, ty)| (t.as_str(), *s, *ty))
            .collect();
        let bytes = moshi_core::detokenizer::synthetic_model_bytes(&refs, 1);
        assert_eq!(app.load_tokenizer(&bytes).unwrap(), 512);
        assert!(app.tokenizer_loaded());
        app.tiny_step(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let id = app.last_text_token().unwrap();
        assert_eq!(app.last_text_piece(), format!(" x{id}"));
        let v: serde_json::Value = serde_json::from_str(&app.status_json()).unwrap();
        assert_eq!(v["tokenizer_loaded"], true);
        assert_eq!(v["tokenizer_vocab"], 512);
        app.reset();
        assert_eq!(app.last_text_piece(), "");
        assert!(app.load_tokenizer(b"garbage").is_err());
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
