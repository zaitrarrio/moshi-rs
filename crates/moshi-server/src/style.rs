//! Expressive style conditioning API (server side).
//!
//! Session parameters select a voice (option-1: emma / george, plus
//! default as the v0 replay/control voice) and one of 8 styles at
//! intensity I0..I3,
//! English only (`language` is reserved in the API and descriptor;
//! only `en` is enabled). The server prefills a PersonaPlex-style
//! hybrid prefix — delimiter, descriptor text segment (agent text
//! stream, agent silence, user 440 Hz marker), delimiter, exemplar
//! audio segment (text PAD, agent exemplar codes, user marker),
//! delimiters — exactly the frame layout the trainer splices with
//! loss masked (`prefix_conditioning/codes.py` in the expressive
//! trainer; descriptor text/cues copied from its `descriptor.py` so
//! train and serve see identical strings). Prefix frames are forced
//! through the temporal transformer and their KV is pinned in the
//! ring (see `moshi_core::kv`), so style persists past the ~240 s
//! ring wrap. A mid-session switch injects 2 seam frames + a fresh
//! prefix and repins.
//!
//! HONEST LABEL: with stock (untrained) weights this is conditioning
//! plumbing only — the prefix is in context and pinned, but no
//! expressive behaviour is claimed until LoRA-trained weights that
//! learned this prefix are served (`MOSHI_EXPRESSIVE_WEIGHTS=1` is
//! the operator's assertion that they are).
//!
//! Assets (`MOSHI_STYLE_DIR`, all optional):
//! ```text
//! <dir>/marker_codes.json            trainer code cache:
//!   {"freq_hz":440,"amplitude":0.1,"sample_rate":24000,
//!    "silence_codes":[[8 rows]...],"marker_codes":[[8 rows]...]}
//! <dir>/exemplars/<voice>__<style>__en__i<n>.wav   mono/stereo 24 kHz PCM16
//! <dir>/exemplars/<voice>__<style>__en__i<n>.json  {"codes":[[8 rows]...]}
//! ```
//! Without `marker_codes.json` the server Mimi-encodes generated
//! silence / 440 Hz sine (amplitude 0.1, the trainer contract) live
//! and caches the codes for the process. Exemplar WAVs are likewise
//! Mimi-encoded live (head 64 frames) and cached. A missing exemplar
//! degrades the prefix to text-only and is labelled as such in the
//! hello/ack — never silently.

use std::path::{Path, PathBuf};

/// Option-1 voices (dataset sidecar names, exact). `default` is the
/// v0 replay/control voice; emma is the lead/default session voice.
pub const VOICES: [&str; 3] = ["emma", "george", "default"];
pub const DEFAULT_VOICE: &str = "emma";

/// Descriptor display name per voice (train/serve string parity).
fn voice_display(voice: &str) -> Option<&'static str> {
    Some(match voice {
        "emma" => "Emma",
        "george" => "George",
        "default" => "Default",
        _ => return None,
    })
}

/// The 8 trained styles (dataset sidecar names, exact).
pub const STYLES: [&str; 8] = [
    "warm_neutral",
    "cheerful",
    "playful",
    "empathetic",
    "sad",
    "anxious_urgent",
    "frustrated_firm",
    "surprised_curious",
];

/// Descriptor phrase + delivery cues per style, copied verbatim from
/// the trainer's `descriptor.py` (train/serve string parity).
fn style_phrase(style: &str) -> Option<(&'static str, &'static str)> {
    Some(match style {
        "warm_neutral" => ("warm and neutral", "relaxed pace, natural pitch"),
        "cheerful" => (
            "cheerful and upbeat",
            "bright pitch, smiling voice, lively pace",
        ),
        "playful" => (
            "playful and teasing",
            "varied pitch, light laughter, quick rhythm",
        ),
        "empathetic" => (
            "empathetic and soothing",
            "soft volume, slow pace, gentle pitch",
        ),
        "sad" => (
            "sad and low-energy",
            "quiet, slow, falling pitch, long pauses",
        ),
        "anxious_urgent" => ("anxious and urgent", "fast pace, tense voice, rising pitch"),
        "frustrated_firm" => (
            "frustrated but firm",
            "clipped phrasing, controlled, never abusive",
        ),
        "surprised_curious" => (
            "surprised and curious",
            "sharp pitch rises, gasps, eager questions",
        ),
        _ => return None,
    })
}

const INTENSITY_ADVERBS: [&str; 4] = ["slightly", "mildly", "clearly", "very"];

/// Trainer caps: descriptor <= 48 frames, exemplar head <= 64 frames,
/// delims 1 + 1 + 2, seam 2. Max prefix = 116 frames.
pub const MAX_DESCRIPTOR_FRAMES: usize = 48;
pub const MAX_EXEMPLAR_FRAMES: usize = 64;
pub const MAX_PREFIX_FRAMES: usize = 1 + MAX_DESCRIPTOR_FRAMES + 1 + MAX_EXEMPLAR_FRAMES + 2;
pub const SEAM_FRAMES: usize = 2;
/// Delimiter text token: upstream `zero_token_id` (== text_eop 0).
pub const ZERO_TOKEN: u32 = 0;
/// Text pad token (inner-monologue padding).
pub const TEXT_PAD: u32 = 3;
/// 440 Hz user-channel marker, trainer contract amplitude.
pub const MARKER_FREQ_HZ: f32 = 440.0;
pub const MARKER_AMPLITUDE: f32 = 0.1;

/// A validated style selection.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionStyle {
    /// Option-1 voice: emma | george | default (fixed per session).
    pub voice: String,
    pub style: String,
    /// 0..=3 (I0..I3).
    pub intensity: u8,
    /// Reserved; only "en" enabled.
    pub language: String,
}

impl SessionStyle {
    pub fn new(style: &str, intensity: u8, language: &str) -> Result<Self, String> {
        Self::with_voice(DEFAULT_VOICE, style, intensity, language)
    }

    pub fn with_voice(
        voice: &str,
        style: &str,
        intensity: u8,
        language: &str,
    ) -> Result<Self, String> {
        if voice_display(voice).is_none() {
            return Err(format!(
                "unknown voice {voice:?}; known: {}",
                VOICES.join(" ")
            ));
        }
        if style_phrase(style).is_none() {
            return Err(format!(
                "unknown style {style:?}; known: {}",
                STYLES.join(" ")
            ));
        }
        if intensity > 3 {
            return Err(format!("intensity must be 0..3, got {intensity}"));
        }
        if language != "en" {
            return Err(format!(
                "language {language:?} not enabled (English only; language is reserved)"
            ));
        }
        Ok(Self {
            voice: voice.to_string(),
            style: style.to_string(),
            intensity,
            language: language.to_string(),
        })
    }

    /// Exemplar asset id, dataset naming: `<voice>__<style>__en__i<n>`.
    /// Never resolved across voices (identity leak).
    pub fn exemplar_id(&self) -> String {
        format!(
            "{}__{}__{}__i{}",
            self.voice, self.style, self.language, self.intensity
        )
    }

    /// Same-voice I1 fallback exemplar id.
    pub fn exemplar_fallback_id(&self) -> String {
        format!("{}__{}__{}__i1", self.voice, self.style, self.language)
    }

    /// Descriptor text, byte-identical to the trainer template.
    pub fn descriptor(&self) -> String {
        let (phrase, cues) = style_phrase(&self.style).expect("validated style");
        format!(
            "<system> Voice: {}. Speak English in a {} {} style. Delivery: {}. Language: English ({}). </system>",
            voice_display(&self.voice).expect("validated voice"),
            INTENSITY_ADVERBS[self.intensity as usize],
            phrase,
            cues,
            self.language
        )
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "voice": self.voice,
            "style": self.style,
            "intensity": self.intensity,
            "language": self.language,
        })
    }
}

fn parse_intensity(v: &str) -> Result<u8, String> {
    let t = v.trim().trim_start_matches(['i', 'I']);
    t.parse::<u8>()
        .ok()
        .filter(|n| *n <= 3)
        .ok_or_else(|| format!("intensity {v:?}: want 0..3 (or i0..i3)"))
}

/// Parse `voice`/`style`/`intensity`/`language` from a WS query string.
/// No `style` and no `voice` = legacy session (`Ok(None)`, no prefix,
/// plain ring — historical behaviour byte-for-byte). `voice` alone =
/// that voice at warm_neutral I1 (prefix_prob 1.0 training has no
/// unconditional mode). `style` alone = default voice (emma).
/// Unknown voice/style is an error, never a silent fallback.
/// `intensity`/`language` without style or voice is an error.
pub fn parse_query(query: &str) -> Result<Option<SessionStyle>, String> {
    let mut voice = None;
    let mut style = None;
    let mut intensity = None;
    let mut language = None;
    for kv in query.split('&') {
        if let Some(v) = kv.strip_prefix("voice=") {
            voice = Some(url_decode(v));
        } else if let Some(v) = kv.strip_prefix("style=") {
            style = Some(url_decode(v));
        } else if let Some(v) = kv.strip_prefix("intensity=") {
            intensity = Some(parse_intensity(&url_decode(v))?);
        } else if let Some(v) = kv.strip_prefix("language=") {
            language = Some(url_decode(v));
        }
    }
    match (voice, style) {
        (None, None) => {
            if intensity.is_some() || language.is_some() {
                Err("intensity/language require style or voice".into())
            } else {
                Ok(None)
            }
        }
        (voice, style) => Ok(Some(SessionStyle::with_voice(
            voice.as_deref().unwrap_or(DEFAULT_VOICE),
            style.as_deref().unwrap_or("warm_neutral"),
            intensity.unwrap_or(1),
            language.as_deref().unwrap_or("en"),
        )?)),
    }
}

/// Parse a client text control message. Canonical form:
/// `{"type":"style_switch","style":"cheerful","intensity":2,"language":"en"}`
/// (`intensity`/`language` optional, defaults I1/en; `set_style` is
/// accepted as an alias). Returns `Ok(None)` for other JSON types so
/// future control messages don't break the session; malformed JSON
/// or a malformed switch is an error the caller reports as a
/// `style_error` event without ending the session.
/// `session_voice`: voice fixed at session start (None = legacy
/// session). A switch naming a different voice is an error (voice
/// change = new session); a switch without `voice` keeps the
/// session voice (legacy sessions get the default voice, unpinned).
pub fn parse_control(
    text: &str,
    session_voice: Option<&str>,
) -> Result<Option<SessionStyle>, String> {
    let v: serde_json::Value =
        serde_json::from_str(text).map_err(|e| format!("control message not JSON: {e}"))?;
    match v.get("type").and_then(|t| t.as_str()) {
        Some("style_switch") | Some("set_style") => {
            let style = v
                .get("style")
                .and_then(|s| s.as_str())
                .ok_or("style_switch missing string field \"style\"")?;
            let intensity = match v.get("intensity") {
                None => 1,
                Some(serde_json::Value::Number(n)) => n
                    .as_u64()
                    .and_then(|n| u8::try_from(n).ok())
                    .ok_or("intensity must be 0..3")?,
                Some(serde_json::Value::String(s)) => parse_intensity(s)?,
                Some(_) => return Err("intensity must be 0..3".into()),
            };
            let language = v.get("language").and_then(|l| l.as_str()).unwrap_or("en");
            let voice = match v.get("voice").and_then(|x| x.as_str()) {
                Some(want) => {
                    if let Some(cur) = session_voice {
                        if want != cur {
                            return Err(format!(
                                "voice is fixed for the session ({cur}); \
                                 reconnect to change voice (got {want:?})"
                            ));
                        }
                    }
                    want
                }
                None => session_voice.unwrap_or(DEFAULT_VOICE),
            };
            Ok(Some(SessionStyle::with_voice(
                voice, style, intensity, language,
            )?))
        }
        _ => Ok(None),
    }
}

fn url_decode(v: &str) -> String {
    // Style/intensity/language values are [a-z0-9_]; handle %XX and +
    // anyway so a browser-encoded value cannot smuggle a mismatch.
    let bytes = v.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                match u8::from_str_radix(hex, 16) {
                    Ok(b) => {
                        out.push(b);
                        i += 3;
                    }
                    Err(_) => {
                        out.push(bytes[i]);
                        i += 1;
                    }
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// One forced prefix frame: exact 17-stream input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixFrame {
    pub text: u32,
    pub own: [u32; 8],
    pub user: [u32; 8],
}

/// Mimi codes frame-major: one `[cb; 8]` per 80 ms frame.
pub type CodeFrames = Vec<[u32; 8]>;

/// Mimi codes for the fabricated streams, frame-major `[frame][cb]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixCodes {
    /// Agent-silence codes (cycled per segment, trainer parity).
    pub silence: Vec<[u32; 8]>,
    /// 440 Hz marker codes (cycled per segment, trainer parity).
    pub marker: Vec<[u32; 8]>,
    /// Exemplar codes head (<= 64 frames), if an asset was found.
    pub exemplar: Option<Vec<[u32; 8]>>,
    /// Where the exemplar came from: "wav" | "json" | "missing-text-only".
    pub exemplar_source: &'static str,
}

fn tile(codes: &[[u32; 8]], i: usize) -> [u32; 8] {
    codes[i % codes.len()]
}

/// Build the hybrid prefix frames, mirroring trainer `build_prefix`:
/// `[delim][descriptor|silence|marker][delim][PAD|exemplar|marker]
/// [delim x2]`. Silence/marker tile from their first frame at each
/// segment (the trainer's `_tile_to` per segment), so live-encoded
/// codes must start at codec frame 0 to match training.
pub fn build_prefix(
    descriptor_tokens: &[u32],
    codes: &PrefixCodes,
) -> Result<Vec<PrefixFrame>, String> {
    if descriptor_tokens.is_empty() {
        return Err("descriptor tokenized to zero tokens".into());
    }
    if descriptor_tokens.len() > MAX_DESCRIPTOR_FRAMES {
        return Err(format!(
            "descriptor is {} tokens > cap {MAX_DESCRIPTOR_FRAMES} frames; shorten the descriptor",
            descriptor_tokens.len()
        ));
    }
    if codes.silence.is_empty() || codes.marker.is_empty() {
        return Err("silence/marker codes empty".into());
    }
    let delim = |frames: &mut Vec<PrefixFrame>, n: usize| {
        for i in 0..n {
            frames.push(PrefixFrame {
                text: ZERO_TOKEN,
                own: tile(&codes.silence, i),
                user: tile(&codes.marker, i),
            });
        }
    };
    let mut frames = Vec::with_capacity(MAX_PREFIX_FRAMES);
    delim(&mut frames, 1);
    for (i, &tok) in descriptor_tokens.iter().enumerate() {
        frames.push(PrefixFrame {
            text: tok,
            own: tile(&codes.silence, i),
            user: tile(&codes.marker, i),
        });
    }
    delim(&mut frames, 1);
    if let Some(exemplar) = &codes.exemplar {
        for (i, own) in exemplar.iter().take(MAX_EXEMPLAR_FRAMES).enumerate() {
            frames.push(PrefixFrame {
                text: TEXT_PAD,
                own: *own,
                user: tile(&codes.marker, i),
            });
        }
    }
    delim(&mut frames, 2);
    Ok(frames)
}

/// Switch seam frames (trainer `seam_frames`): text PAD, agent
/// silence, user marker. Inserted before a switch prefix so train
/// and serve see the same seam shape.
pub fn seam_frames(codes: &PrefixCodes) -> Vec<PrefixFrame> {
    (0..SEAM_FRAMES)
        .map(|i| PrefixFrame {
            text: TEXT_PAD,
            own: tile(&codes.silence, i),
            user: tile(&codes.marker, i),
        })
        .collect()
}

/// Adjust a switch prefix to the session's pinned length: pad with
/// seam frames, or truncate the exemplar segment (keeping the final
/// delimiters). The pinned slot count is fixed at session start —
/// changing it would remap live KV — so every switch prefix must be
/// exactly that long before repin. Returns (frames, adjusted_how).
pub fn fit_prefix_len(
    mut frames: Vec<PrefixFrame>,
    codes: &PrefixCodes,
    target: usize,
) -> (Vec<PrefixFrame>, &'static str) {
    if frames.len() == target {
        (frames, "exact")
    } else if frames.len() < target {
        let pad = target - frames.len();
        // Pad before the final 2 delimiters with seam frames.
        let tail: Vec<PrefixFrame> = frames.split_off(frames.len().saturating_sub(2));
        for i in 0..pad {
            frames.push(PrefixFrame {
                text: TEXT_PAD,
                own: tile(&codes.silence, i),
                user: tile(&codes.marker, i),
            });
        }
        frames.extend(tail);
        (frames, "seam-padded")
    } else {
        // Truncate from the exemplar segment: drop frames just
        // before the final 2 delimiters.
        let excess = frames.len() - target;
        let end = frames.len() - 2;
        frames.drain(end - excess..end);
        (frames, "exemplar-truncated")
    }
}

// ------------------------------------------------------------ assets

/// Style asset directory (`MOSHI_STYLE_DIR`).
#[derive(Debug, Clone)]
pub struct StyleAssets {
    pub dir: Option<PathBuf>,
}

impl StyleAssets {
    pub fn from_env() -> Self {
        Self {
            dir: std::env::var("MOSHI_STYLE_DIR")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .map(PathBuf::from),
        }
    }

    /// Trainer marker/silence code cache, if present. Validates the
    /// freq/amplitude/sample-rate contract when the fields exist.
    pub fn marker_codes(&self) -> Result<Option<(CodeFrames, CodeFrames)>, String> {
        let Some(dir) = &self.dir else {
            return Ok(None);
        };
        let path = dir.join("marker_codes.json");
        if !path.exists() {
            return Ok(None);
        }
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        if let Some(f) = v.get("freq_hz").and_then(|f| f.as_f64()) {
            if (f - MARKER_FREQ_HZ as f64).abs() > 0.01 {
                return Err(format!("marker_codes freq_hz {f} != {MARKER_FREQ_HZ}"));
            }
        }
        if let Some(a) = v.get("amplitude").and_then(|a| a.as_f64()) {
            if (a - MARKER_AMPLITUDE as f64).abs() > 0.001 {
                return Err(format!(
                    "marker_codes amplitude {a} != {MARKER_AMPLITUDE} (train/serve contract)"
                ));
            }
        }
        let silence = parse_code_rows(v.get("silence_codes"), "silence_codes")?;
        let marker = parse_code_rows(v.get("marker_codes"), "marker_codes")?;
        Ok(Some((silence, marker)))
    }

    /// Exemplar codes from a `.json` asset, if present.
    pub fn exemplar_json(&self, exemplar_id: &str) -> Result<Option<Vec<[u32; 8]>>, String> {
        let Some(dir) = &self.dir else {
            return Ok(None);
        };
        let path = dir.join("exemplars").join(format!("{exemplar_id}.json"));
        if !path.exists() {
            return Ok(None);
        }
        let text =
            std::fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Some(parse_code_rows(v.get("codes"), "codes")?))
    }

    /// Exemplar WAV path, if present (caller Mimi-encodes it).
    pub fn exemplar_wav(&self, exemplar_id: &str) -> Option<PathBuf> {
        let dir = self.dir.as_ref()?;
        let path = dir.join("exemplars").join(format!("{exemplar_id}.wav"));
        path.exists().then_some(path)
    }
}

/// Parse trainer code rows `[[cb0 frames...], ..., [cb7 frames...]]`
/// into frame-major `[[u32; 8]]`, validating shape and code range.
fn parse_code_rows(v: Option<&serde_json::Value>, name: &str) -> Result<Vec<[u32; 8]>, String> {
    let rows = v
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("{name}: want [8][frames] array"))?;
    if rows.len() != 8 {
        return Err(format!("{name}: {} rows, want 8 codebooks", rows.len()));
    }
    let mut cols: Vec<Vec<u32>> = Vec::with_capacity(8);
    for row in rows {
        let row = row
            .as_array()
            .ok_or_else(|| format!("{name}: row is not an array"))?;
        let mut codes = Vec::with_capacity(row.len());
        for c in row {
            let c = c
                .as_u64()
                .ok_or_else(|| format!("{name}: code is not a non-negative integer"))?;
            if c >= 2049 {
                return Err(format!("{name}: code {c} >= audio vocab 2049"));
            }
            codes.push(c as u32);
        }
        cols.push(codes);
    }
    let frames = cols[0].len();
    if frames == 0 || cols.iter().any(|c| c.len() != frames) {
        return Err(format!("{name}: ragged or empty code rows"));
    }
    Ok((0..frames)
        .map(|f| std::array::from_fn(|cb| cols[cb][f]))
        .collect())
}

/// Generated marker/silence PCM for live Mimi encoding: `frames`
/// 80 ms frames at 24 kHz. Sine phase starts at 0, matching the
/// trainer's `sine_wave`.
pub fn marker_pcm(frames: usize) -> Vec<f32> {
    let n = frames * 1920;
    (0..n)
        .map(|i| {
            MARKER_AMPLITUDE
                * (2.0 * std::f32::consts::PI * MARKER_FREQ_HZ * i as f32 / 24_000.0).sin()
        })
        .collect()
}

pub fn silence_pcm(frames: usize) -> Vec<f32> {
    vec![0.0; frames * 1920]
}

/// Minimal RIFF/WAV reader for exemplar assets: PCM16, 24 kHz,
/// mono or stereo (channel 0). Returns f32 samples. Anything else is
/// a loud error — resampling an exemplar silently would change the
/// codes the trainer computed from the same file.
pub fn read_wav_pcm16_24k(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    parse_wav_pcm16_24k(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub fn parse_wav_pcm16_24k(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a RIFF/WAVE file".into());
    }
    let u16le = |b: &[u8]| u16::from_le_bytes([b[0], b[1]]);
    let u32le = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let (mut channels, mut rate, mut bits, mut format) = (0u16, 0u32, 0u16, 0u16);
    let mut data: Option<&[u8]> = None;
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32le(&bytes[pos + 4..pos + 8]) as usize;
        let body = bytes
            .get(pos + 8..pos + 8 + size)
            .ok_or("truncated WAV chunk")?;
        match id {
            b"fmt " => {
                if body.len() < 16 {
                    return Err("short fmt chunk".into());
                }
                format = u16le(&body[0..2]);
                channels = u16le(&body[2..4]);
                rate = u32le(&body[4..8]);
                bits = u16le(&body[14..16]);
            }
            b"data" => data = Some(body),
            _ => {}
        }
        pos += 8 + size + (size % 2);
    }
    if format != 1 || bits != 16 {
        return Err(format!("want PCM16 WAV, got format {format} bits {bits}"));
    }
    if rate != 24_000 {
        return Err(format!("want 24000 Hz exemplar, got {rate}"));
    }
    if channels == 0 || channels > 2 {
        return Err(format!(
            "want mono/stereo exemplar, got {channels} channels"
        ));
    }
    let data = data.ok_or("no data chunk")?;
    let frame_bytes = 2 * channels as usize;
    Ok(data
        .chunks_exact(frame_bytes)
        .map(|f| i16::from_le_bytes([f[0], f[1]]) as f32 / 32768.0)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(exemplar: bool) -> PrefixCodes {
        PrefixCodes {
            silence: vec![[10; 8], [11; 8]],
            marker: vec![[20; 8], [21; 8], [22; 8]],
            exemplar: exemplar.then(|| vec![[30; 8], [31; 8]]),
            exemplar_source: if exemplar { "wav" } else { "missing-text-only" },
        }
    }

    #[test]
    fn query_parse_styles_intensity_language() {
        assert_eq!(parse_query("token=x").unwrap(), None);
        assert_eq!(
            parse_query("style=cheerful").unwrap(),
            Some(SessionStyle::new("cheerful", 1, "en").unwrap())
        );
        assert_eq!(
            parse_query("token=x&style=sad&intensity=i3&language=en").unwrap(),
            Some(SessionStyle::new("sad", 3, "en").unwrap())
        );
        assert_eq!(
            parse_query("style=warm_neutral&intensity=0")
                .unwrap()
                .unwrap()
                .exemplar_id(),
            "emma__warm_neutral__en__i0"
        );
        for bad in [
            "style=whisper_intimate", // optional 9th, not enabled
            "style=cheerful&intensity=4",
            "style=cheerful&language=es",
            "intensity=2",
            "language=en",
            "style=",
        ] {
            assert!(parse_query(bad).is_err(), "{bad}");
        }
        // All 8 dataset styles parse.
        for style in STYLES {
            assert!(parse_query(&format!("style={style}&intensity=2"))
                .unwrap()
                .is_some());
        }
    }

    #[test]
    fn descriptor_matches_trainer_template() {
        let s = SessionStyle::new("cheerful", 2, "en").unwrap();
        assert_eq!(
            s.descriptor(),
            "<system> Voice: Emma. Speak English in a clearly cheerful and upbeat style. \
             Delivery: bright pitch, smiling voice, lively pace. Language: English (en). </system>"
        );
        let s = SessionStyle::new("warm_neutral", 0, "en").unwrap();
        assert!(s.descriptor().contains("slightly warm and neutral"));
    }

    #[test]
    fn control_parse_switch_and_alias() {
        assert_eq!(
            parse_control(
                r#"{"type":"style_switch","style":"playful","intensity":3}"#,
                Some("emma")
            )
            .unwrap(),
            Some(SessionStyle::new("playful", 3, "en").unwrap())
        );
        assert_eq!(
            parse_control(
                r#"{"type":"set_style","style":"sad","intensity":"i0","language":"en"}"#,
                Some("emma")
            )
            .unwrap(),
            Some(SessionStyle::new("sad", 0, "en").unwrap())
        );
        assert_eq!(parse_control(r#"{"type":"ping"}"#, None).unwrap(), None);
        for bad in [
            "not json",
            r#"{"type":"style_switch"}"#,
            r#"{"type":"style_switch","style":"nope"}"#,
            r#"{"type":"style_switch","style":"sad","intensity":9}"#,
            r#"{"type":"style_switch","style":"sad","language":"fr"}"#,
        ] {
            assert!(parse_control(bad, Some("emma")).is_err(), "{bad}");
        }
    }

    #[test]
    fn voice_query_and_switch_rules() {
        // Voice alone = warm_neutral I1 in that voice.
        let s = parse_query("voice=george").unwrap().unwrap();
        assert_eq!(s.voice, "george");
        assert_eq!(s.style, "warm_neutral");
        assert_eq!(s.exemplar_id(), "george__warm_neutral__en__i1");
        assert!(s
            .descriptor()
            .starts_with("<system> Voice: George. Speak English"));
        // Style alone = default voice emma; explicit pair parses.
        assert_eq!(parse_query("style=sad").unwrap().unwrap().voice, "emma");
        let s = parse_query("voice=default&style=playful&intensity=3")
            .unwrap()
            .unwrap();
        assert_eq!(s.exemplar_id(), "default__playful__en__i3");
        assert_eq!(s.exemplar_fallback_id(), "default__playful__en__i1");
        for bad in ["voice=nope", "voice=", "voice=emma&style=nope"] {
            assert!(parse_query(bad).is_err(), "{bad}");
        }
        // Switch keeps session voice; naming another voice errors.
        let s = parse_control(
            r#"{"type":"style_switch","style":"sad","intensity":2}"#,
            Some("george"),
        )
        .unwrap()
        .unwrap();
        assert_eq!(s.voice, "george");
        assert!(parse_control(
            r#"{"type":"style_switch","style":"sad","voice":"emma"}"#,
            Some("george")
        )
        .is_err());
        assert!(parse_control(
            r#"{"type":"style_switch","style":"sad","voice":"nope"}"#,
            None
        )
        .is_err());
    }

    #[test]
    fn prefix_layout_matches_trainer() {
        let frames = build_prefix(&[100, 101, 102], &codes(true)).unwrap();
        // delim + 3 descriptor + delim + 2 exemplar + 2 delim.
        assert_eq!(frames.len(), 9);
        assert_eq!(frames[0].text, ZERO_TOKEN);
        assert_eq!(frames[0].own, [10; 8]);
        assert_eq!(frames[0].user, [20; 8]);
        assert_eq!(frames[1].text, 100);
        assert_eq!(frames[2].own, [11; 8]); // silence tiles per segment
        assert_eq!(frames[3].user, [22; 8]); // marker tiles per segment
        assert_eq!(frames[4].text, ZERO_TOKEN);
        assert_eq!(frames[5].text, TEXT_PAD);
        assert_eq!(frames[5].own, [30; 8]);
        assert_eq!(frames[5].user, [20; 8]); // marker restarts
        assert_eq!(frames[6].own, [31; 8]);
        assert_eq!(frames[7].text, ZERO_TOKEN);
        assert_eq!(frames[8].text, ZERO_TOKEN);
        // Text-only degradation: no exemplar segment.
        let frames = build_prefix(&[100], &codes(false)).unwrap();
        assert_eq!(frames.len(), 1 + 1 + 1 + 2);
        // Descriptor cap is a loud error, not truncation.
        assert!(build_prefix(&[1; MAX_DESCRIPTOR_FRAMES + 1], &codes(true)).is_err());
        assert!(build_prefix(&[], &codes(true)).is_err());
        // Seam: text PAD + silence + marker, 2 frames.
        let seam = seam_frames(&codes(true));
        assert_eq!(seam.len(), SEAM_FRAMES);
        assert!(seam.iter().all(|f| f.text == TEXT_PAD && f.user[0] >= 20));
    }

    #[test]
    fn fit_prefix_len_pads_and_truncates() {
        let c = codes(true);
        let frames = build_prefix(&[100, 101], &c).unwrap(); // 8 frames
        let (fitted, how) = fit_prefix_len(frames.clone(), &c, 8);
        assert_eq!((fitted.len(), how), (8, "exact"));
        let (fitted, how) = fit_prefix_len(frames.clone(), &c, 12);
        assert_eq!((fitted.len(), how), (12, "seam-padded"));
        assert_eq!(fitted[10].text, ZERO_TOKEN); // final delims kept
        assert_eq!(fitted[11].text, ZERO_TOKEN);
        assert_eq!(fitted[8].text, TEXT_PAD); // seam pad
        let (fitted, how) = fit_prefix_len(frames, &c, 6);
        assert_eq!((fitted.len(), how), (6, "exemplar-truncated"));
        assert_eq!(fitted[4].text, ZERO_TOKEN);
        assert_eq!(fitted[5].text, ZERO_TOKEN);
    }

    #[test]
    fn code_rows_and_wav_parsing() {
        let rows = serde_json::json!([
            [1, 2],
            [3, 4],
            [5, 6],
            [7, 8],
            [9, 10],
            [11, 12],
            [13, 14],
            [15, 16]
        ]);
        let parsed = parse_code_rows(Some(&rows), "x").unwrap();
        assert_eq!(
            parsed,
            vec![[1, 3, 5, 7, 9, 11, 13, 15], [2, 4, 6, 8, 10, 12, 14, 16]]
        );
        assert!(parse_code_rows(Some(&serde_json::json!([[1]])), "x").is_err());
        assert!(parse_code_rows(
            Some(&serde_json::json!([
                [9999],
                [0],
                [0],
                [0],
                [0],
                [0],
                [0],
                [0]
            ])),
            "x"
        )
        .is_err());
        // Minimal PCM16 mono 24 kHz WAV.
        let mut wav = Vec::new();
        let data: Vec<u8> = [0i16, 16384, -16384]
            .iter()
            .flat_map(|s| s.to_le_bytes())
            .collect();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&1u16.to_le_bytes()); // mono
        wav.extend_from_slice(&24_000u32.to_le_bytes());
        wav.extend_from_slice(&48_000u32.to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(data.len() as u32).to_le_bytes());
        wav.extend_from_slice(&data);
        assert_eq!(parse_wav_pcm16_24k(&wav).unwrap(), vec![0.0, 0.5, -0.5]);
        assert!(parse_wav_pcm16_24k(b"nope").is_err());
        // Marker PCM: 440 Hz at amplitude 0.1.
        let pcm = marker_pcm(1);
        assert_eq!(pcm.len(), 1920);
        assert!(pcm.iter().all(|s| s.abs() <= MARKER_AMPLITUDE + 1e-6));
        assert_eq!(pcm[0], 0.0);
    }
}
