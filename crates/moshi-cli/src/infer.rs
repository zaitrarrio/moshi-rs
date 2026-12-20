use crate::open_model;
use moshi_audio::{resample_linear, FRAME_SAMPLES, SAMPLE_RATE};
use moshi_cli::{read_wav, step_stats, write_wav, InferArgs, DEFAULT_SEED};
use moshi_core::detokenizer::Detokenizer;
use moshi_core::model::{MoshiModel, WeightSource};
use moshi_mimi::{Mimi, MimiConfig};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::time::Instant;

pub fn run(args: InferArgs) -> Result<(), String> {
    let trace_path = args.output.with_extension("tokens.jsonl");
    for path in [&args.output, &trace_path] {
        match path.symlink_metadata() {
            Ok(_) => return Err(format!("output already exists: {}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("inspect {}: {e}", path.display())),
        }
    }
    if args.output == trace_path {
        return Err("output WAV and token trace must have distinct names".into());
    }

    let input = fs::read(&args.input).map_err(|e| format!("read {}: {e}", args.input.display()))?;
    let wav = read_wav(&input)?;
    drop(input);
    if wav.pcm.is_empty() || wav.pcm.iter().any(|sample| !sample.is_finite()) {
        return Err("input WAV must contain finite audio samples".into());
    }
    let samples =
        (wav.pcm.len() as f64 * f64::from(SAMPLE_RATE) / f64::from(wav.sample_rate)).round();
    if samples < 1.0 {
        return Err("input WAV is shorter than one sample at 24 kHz".into());
    }
    if samples > f64::from((u32::MAX - 36) / 2) {
        return Err("output exceeds the RIFF/WAV size limit".into());
    }
    let pcm = if wav.sample_rate == SAMPLE_RATE {
        wav.pcm
    } else {
        resample_linear(&wav.pcm, wav.sample_rate, SAMPLE_RATE)
    };

    let tokenizer = args
        .tokenizer
        .as_ref()
        .map(|path| {
            let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
            Detokenizer::from_model_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
        })
        .transpose()?;
    let mut model = open_model(&args.weights, DEFAULT_SEED, args.greedy)?;
    if tokenizer
        .as_ref()
        .is_some_and(|t| t.vocab_size() != model.config().text_out_vocab)
    {
        return Err("tokenizer vocabulary size does not match Moshika".into());
    }
    let cfg = MimiConfig::v0_1(model.config().audio_codebooks);
    let mut mimi = Mimi::load_safetensors(cfg, &args.mimi)
        .map_err(|e| format!("{}: {e}", args.mimi.display()))?;
    println!("Running Moshika and Mimi on the CPU (offline reference)");
    let result = process(&mut model, &mut mimi, &pcm)?;

    let mut trace = Vec::new();
    for step in &result.steps {
        serde_json::to_writer(&mut trace, step).map_err(|e| e.to_string())?;
        trace.push(b'\n');
    }
    let wav = write_wav(&result.pcm, SAMPLE_RATE);

    // Reserve both names without replacing any existing file. On a write
    // failure remove only the new files created by this invocation.
    let create = |path: &std::path::Path| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| format!("create {}: {e}", path.display()))
    };
    let mut output = create(&args.output)?;
    let mut trace_file = match create(&trace_path) {
        Ok(file) => file,
        Err(e) => {
            drop(output);
            let _ = fs::remove_file(&args.output);
            return Err(e);
        }
    };
    let written = output
        .write_all(&wav)
        .and_then(|()| trace_file.write_all(&trace));
    drop((output, trace_file));
    if let Err(e) = written {
        let _ = fs::remove_file(&args.output);
        let _ = fs::remove_file(&trace_path);
        return Err(format!("write inference output: {e}"));
    }

    let (p50, p95, _, _) = step_stats(result.ms);
    println!("PCM → Mimi → Moshika → Mimi per step: p50={p50:.1} ms, p95={p95:.1} ms");
    println!(
        "Wrote {} and {}",
        args.output.display(),
        trace_path.display()
    );
    if let Some(tokenizer) = tokenizer {
        println!("{}", tokenizer.decode(&result.text));
    }
    Ok(())
}

struct Inference {
    pcm: Vec<f32>,
    steps: Vec<serde_json::Value>,
    ms: Vec<f64>,
    text: Vec<u32>,
}

fn process<W: WeightSource>(
    model: &mut MoshiModel<W>,
    mimi: &mut Mimi,
    pcm: &[f32],
) -> Result<Inference, String> {
    let frames = pcm.len().div_ceil(FRAME_SAMPLES);
    let delay = model.config().acoustic_delay_frames;
    let mut result = Inference {
        pcm: Vec::with_capacity(pcm.len()),
        steps: Vec::with_capacity(frames + delay),
        ms: Vec::with_capacity(frames + delay),
        text: Vec::with_capacity(frames + delay),
    };
    let silence = [0.0; FRAME_SAMPLES];
    for (index, chunk) in pcm
        .chunks(FRAME_SAMPLES)
        .chain(std::iter::repeat_n(&[][..], delay))
        .enumerate()
    {
        let start = Instant::now();
        let mut frame = silence;
        frame[..chunk.len()].copy_from_slice(chunk);
        let user = mimi.encode_frame(&frame);
        let out = model
            .step(&user)
            .map_err(|e| format!("frame {index}: {e}"))?;
        if index >= delay {
            match &out.aligned_audio_tokens {
                Some(tokens) => {
                    let decoded = mimi.decode_frame(tokens);
                    if decoded.iter().any(|sample| !sample.is_finite()) {
                        return Err(format!("frame {index}: Mimi produced non-finite audio"));
                    }
                    result.pcm.extend(decoded);
                }
                None => result.pcm.extend_from_slice(&silence),
            }
        }
        result.ms.push(start.elapsed().as_secs_f64() * 1000.0);
        result.text.push(out.text_token);
        result.steps.push(serde_json::json!({
            "step": index,
            "drain": chunk.is_empty(),
            "text_token": out.text_token,
            "user_tokens": user,
            "audio_tokens": out.aligned_audio_tokens,
        }));
    }
    result.pcm.truncate(pcm.len());
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use moshi_core::{model::SyntheticWeights, MoshiConfig};

    #[test]
    fn drains_delay_and_trims_partial_frame() {
        let cfg = MoshiConfig::tiny();
        let mut model = MoshiModel::new(cfg, SyntheticWeights { seed: 7 }, 7);
        let mut mimi = Mimi::synthetic(MimiConfig::tiny(), 7);
        let pcm = vec![0.1; FRAME_SAMPLES + 23];
        let result = process(&mut model, &mut mimi, &pcm).unwrap();

        assert_eq!(result.pcm.len(), pcm.len());
        assert_eq!(result.steps.len(), 2 + cfg.acoustic_delay_frames);
        assert_eq!(result.steps[1]["drain"], false);
        assert_eq!(result.steps[2]["drain"], true);
        assert!(result.steps[0]["audio_tokens"].is_null());
        assert!(result.steps[2]["audio_tokens"].is_array());
    }
}
