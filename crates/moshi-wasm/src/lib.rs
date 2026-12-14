//! moshi-wasm — browser wasm-bindgen API over moshi-core.
//!
//! Honest status: [`MoshiEngine`]/[`MoshiApp`] wrap
//! [`TinyDuplexEngine`], a tiny synthetic config; their `status()`
//! says so in machine-readable form. [`Moshi7B`] (wasm32) is the
//! real-weights path: mixed-quant shards streamed into WebGPU
//! buffers and stepped on device — implemented and headlessly
//! tested, but never yet run on GPU hardware (no adapter in the
//! dev VM), so no frame-time or realtime claim attaches to it.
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

// ------------------------------------------------------------ Moshi 7B
//
// Browser WebGPU forward over the mixed-quant shards (Q4_K
// matrices + Q8_0 embeddings/heads + f32 norms, 9 shards,
// 4,555,981,568 bytes; docs/Q4K-SHARDS.md + docs/WGPU-FORWARD.md).
// The JS contract (Track 3 builds the UI against exactly this):
//
//   moshi7b_capability() -> Promise<string>
//     JSON {supported, reason, maxBufferSize,
//           maxStorageBufferBindingSize, adapter}
//   class Moshi7B {
//     constructor()
//     async init(manifestJson: string)
//     async add_shard(index: number, bytes: Uint8Array)
//     ready(): boolean
//     async step(userTokens: Uint32Array /*8*/)
//       -> Uint32Array /*[text, audio0..7], sampled this step*/
//     last_step_ms(): number
//     resident_bytes(): number
//     reset()
//   }
//
// Honest status: this code path has never run on GPU hardware
// (dev VM has no adapter). Capability probing fails closed with a
// named reason when WebGPU or the required limits are absent
// (most phone browsers today); desktop WebGPU is the target.
// No realtime claim: last_step_ms is measured, never promised.

/// Stock Moshi shape, mixed quant (Q4_K matrices, Q8 heads/emb).
pub fn moshi7b_config() -> moshi_backend_wgpu::forward::ForwardConfig {
    moshi_backend_wgpu::forward::ForwardConfig::moshi_shape(
        moshi_backend_wgpu::depth::QuantKind::Q4_K,
    )
}

/// Forward options for the 7B browser path: 128 MiB binding cap,
/// f16 KV, upstream sampling (text 0.8/top-k 25, audio 0.8/250).
pub fn moshi7b_options() -> moshi_backend_wgpu::plan::GpuForwardOptions {
    moshi_backend_wgpu::plan::GpuForwardOptions {
        sampling: moshi_backend_wgpu::upstream_sampling(),
        ..Default::default()
    }
}

/// Capability report as the contract JSON (exact keys).
pub fn capability_json(report: &moshi_backend_wgpu::CapabilityReport) -> String {
    serde_json::json!({
        "supported": report.supported,
        "reason": report.reason,
        "maxBufferSize": report.max_buffer_size,
        "maxStorageBufferBindingSize": report.max_storage_buffer_binding_size,
        "adapter": report.adapter,
    })
    .to_string()
}

#[cfg(target_arch = "wasm32")]
mod moshi7b {
    use std::cell::RefCell;
    use std::rc::Rc;

    use js_sys::{Promise, Uint32Array, Uint8Array};
    use moshi_backend_wgpu::device::probe_capability;
    use moshi_backend_wgpu::forward::StepOptions;
    use moshi_backend_wgpu::gpu_forward::GpuForward;
    use moshi_backend_wgpu::FullStepState;
    use wasm_bindgen::prelude::*;
    use wasm_bindgen_futures::future_to_promise;

    use super::{capability_json, moshi7b_config, moshi7b_options};

    fn now_ms() -> f64 {
        web_sys::window()
            .and_then(|w| w.performance())
            .map(|p| p.now())
            .unwrap_or_else(js_sys::Date::now)
    }

    fn err(msg: impl std::fmt::Display) -> JsValue {
        JsValue::from_str(&msg.to_string())
    }

    struct Inner {
        gpu: Option<GpuForward>,
        full: FullStepState,
        last_step_ms: f64,
        busy: bool,
    }

    /// Probe WebGPU capability for the 7B forward without
    /// allocating anything. Resolves to the contract JSON string;
    /// `supported: false` always carries the named reason.
    #[wasm_bindgen]
    pub fn moshi7b_capability() -> Promise {
        future_to_promise(async {
            let report = probe_capability(&moshi7b_config(), moshi7b_options()).await;
            Ok(JsValue::from_str(&capability_json(&report)))
        })
    }

    /// Real Moshi 7B LM step on WebGPU, fed shard by shard.
    /// One instance per conversation; methods reject while another
    /// async operation is in flight (await each call).
    #[wasm_bindgen]
    pub struct Moshi7B {
        inner: Rc<RefCell<Inner>>,
    }

    #[wasm_bindgen]
    impl Moshi7B {
        #[wasm_bindgen(constructor)]
        #[allow(clippy::new_without_default)] // JS constructor, like MoshiEngine/MoshiApp
        pub fn new() -> Moshi7B {
            Moshi7B {
                inner: Rc::new(RefCell::new(Inner {
                    gpu: None,
                    full: FullStepState::moshi7b(),
                    last_step_ms: 0.0,
                    busy: false,
                })),
            }
        }

        /// Parse the shard manifest, probe capability (fails closed
        /// with the reason before allocating), allocate all GPU
        /// buffers empty, and prepare for `add_shard` calls in any
        /// order. Re-init drops the previous engine first.
        pub fn init(&self, manifest_json: String) -> Promise {
            let inner = self.inner.clone();
            future_to_promise(async move {
                {
                    let mut state = inner.borrow_mut();
                    if state.busy {
                        return Err(err("Moshi7B: another operation is in flight"));
                    }
                    state.busy = true;
                    state.gpu = None; // free previous allocation first
                    state.full.reset();
                    state.last_step_ms = 0.0;
                }
                let result = async {
                    let manifest: moshi_core::shard::ShardManifest =
                        serde_json::from_str(&manifest_json)
                            .map_err(|e| err(format!("manifest parse failed: {e}")))?;
                    let report = probe_capability(&moshi7b_config(), moshi7b_options()).await;
                    if !report.supported {
                        return Err(err(format!(
                            "WebGPU capability check failed: {}",
                            report.reason
                        )));
                    }
                    GpuForward::new_shard_async(&manifest, moshi7b_config(), moshi7b_options())
                        .await
                        .map_err(err)
                }
                .await;
                let mut state = inner.borrow_mut();
                state.busy = false;
                match result {
                    Ok(gpu) => {
                        state.gpu = Some(gpu);
                        Ok(JsValue::UNDEFINED)
                    }
                    Err(e) => Err(e),
                }
            })
        }

        /// Upload one shard (any order, each exactly once). Tensor
        /// segments are copied out of the JS buffer in ≤16 MiB
        /// chunks straight into their GPU buffers, so wasm linear
        /// memory never holds a whole 512 MiB shard; the caller may
        /// drop `bytes` as soon as the promise resolves.
        pub fn add_shard(&self, index: u32, bytes: Uint8Array) -> Promise {
            let inner = self.inner.clone();
            future_to_promise(async move {
                let mut state = inner.borrow_mut();
                if state.busy {
                    return Err(err("Moshi7B: another operation is in flight"));
                }
                let gpu = state
                    .gpu
                    .as_mut()
                    .ok_or_else(|| err("Moshi7B: init() has not completed"))?;
                let writes = gpu
                    .begin_shard(index as usize, bytes.length() as u64)
                    .map_err(err)?;
                const CHUNK: u64 = 16 * 1024 * 1024;
                let mut since_flush = 0u64;
                for w in &writes {
                    let mut done = 0u64;
                    while done < w.len {
                        let n = CHUNK.min(w.len - done);
                        let start = u32::try_from(w.src_offset + done)
                            .map_err(|_| err("shard offset exceeds 4 GiB"))?;
                        let end = u32::try_from(w.src_offset + done + n)
                            .map_err(|_| err("shard offset exceeds 4 GiB"))?;
                        let chunk = bytes.subarray(start, end).to_vec();
                        gpu.write_shard_segment(&w.buffer, w.dst_offset + done, &chunk)
                            .map_err(err)?;
                        done += n;
                        since_flush += n;
                        if since_flush >= 64 * 1024 * 1024 {
                            gpu.flush_uploads();
                            since_flush = 0;
                        }
                    }
                }
                gpu.finish_shard(index as usize);
                Ok(JsValue::UNDEFINED)
            })
        }

        /// True once init completed and every shard has arrived.
        pub fn ready(&self) -> bool {
            self.inner
                .try_borrow()
                .map(|s| s.gpu.as_ref().is_some_and(|g| g.ready()))
                .unwrap_or(false)
        }

        /// One 80 ms frame: user Mimi codes (8) in, sampled
        /// `[text, audio0..7]` out. Full-step semantics match the
        /// CPU model (delay timeline, text start/pad, forced-pad
        /// warmup, depformer on the out-normed hidden); returned
        /// audio is sampled at this step, not delay-aligned for
        /// Mimi decode (see docs/WGPU-FORWARD.md).
        pub fn step(&self, user_tokens: Uint32Array) -> Promise {
            let inner = self.inner.clone();
            let user: Vec<u32> = user_tokens.to_vec();
            future_to_promise(async move {
                // Take the engine out so no RefCell borrow is held
                // across the GPU await; busy flag rejects reentry.
                let (mut gpu, input) = {
                    let mut state = inner.borrow_mut();
                    if state.busy {
                        return Err(err("Moshi7B: another operation is in flight"));
                    }
                    let gpu = state
                        .gpu
                        .take()
                        .ok_or_else(|| err("Moshi7B: init() has not completed"))?;
                    if !gpu.ready() {
                        let (got, total) = gpu.shard_progress().unwrap_or((0, 0));
                        state.gpu = Some(gpu);
                        return Err(err(format!(
                            "Moshi7B: shard upload incomplete ({got}/{total}); \
                             step() needs ready() == true"
                        )));
                    }
                    let input = match state.full.begin(&user) {
                        Ok(input) => input,
                        Err(e) => {
                            state.gpu = Some(gpu);
                            return Err(err(e));
                        }
                    };
                    state.busy = true;
                    (gpu, input)
                };
                gpu.set_depth_forced_pad(input.forced_depth_pad);
                let t0 = now_ms();
                let result = gpu.step_async(&input.frame, StepOptions::default()).await;
                let elapsed = now_ms() - t0;
                let mut state = inner.borrow_mut();
                state.busy = false;
                state.gpu = Some(gpu);
                match result {
                    Ok(out) => {
                        state.last_step_ms = elapsed;
                        state.full.finish(&out);
                        let mut tokens = Vec::with_capacity(1 + out.audio_tokens.len());
                        tokens.push(out.text_token);
                        tokens.extend_from_slice(&out.audio_tokens);
                        Ok(Uint32Array::from(tokens.as_slice()).into())
                    }
                    // Timeline state has advanced past this frame;
                    // caller should reset() before stepping again.
                    Err(e) => Err(err(format!(
                        "Moshi7B step failed ({e}); call reset() before stepping again"
                    ))),
                }
            })
        }

        /// Wall time of the last step (submit + readback), ms.
        /// 0 before the first step / after reset.
        pub fn last_step_ms(&self) -> f64 {
            self.inner
                .try_borrow()
                .map(|s| s.last_step_ms)
                .unwrap_or(0.0)
        }

        /// GPU-resident bytes allocated (weights + KV + scratch +
        /// staging); 0 before init.
        pub fn resident_bytes(&self) -> f64 {
            self.inner
                .try_borrow()
                .map(|s| s.gpu.as_ref().map(|g| g.resident_bytes()).unwrap_or(0))
                .unwrap_or(0) as f64
        }

        /// Reset conversation state (KV position, delay timeline,
        /// text feedback, sampler seed). Weights stay resident.
        pub fn reset(&self) {
            if let Ok(mut state) = self.inner.try_borrow_mut() {
                if let Some(gpu) = &mut state.gpu {
                    gpu.reset();
                }
                state.full.reset();
                state.last_step_ms = 0.0;
            }
        }
    }
}

#[cfg(target_arch = "wasm32")]
pub use moshi7b::{moshi7b_capability, Moshi7B};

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
    fn moshi7b_contract_helpers() {
        let cfg = moshi7b_config();
        assert_eq!(cfg.text_pad_token, 3);
        assert_eq!(cfg.weight_bytes(), 4_555_981_568);
        let opts = moshi7b_options();
        assert_eq!(opts.binding_cap, 128 * 1024 * 1024);
        assert!(opts.kv_f16);
        assert_eq!(opts.sampling.text.top_k, 25);
        assert_eq!(opts.sampling.depth.top_k, 250);
        // Capability JSON has exactly the contract keys.
        let report = moshi_backend_wgpu::assess_capability(&cfg, opts, None);
        let v: serde_json::Value = serde_json::from_str(&capability_json(&report)).unwrap();
        let keys: std::collections::BTreeSet<&str> =
            v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "adapter",
                "maxBufferSize",
                "maxStorageBufferBindingSize",
                "reason",
                "supported"
            ]
            .into_iter()
            .collect()
        );
        assert_eq!(v["supported"], false);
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
