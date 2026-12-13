//! Safetensors loading, expected-tensor manifest, and synthetic
//! weights.
//!
//! The released checkpoint
//! (`tokenizer-e351c8d8-checkpoint125.safetensors`, 384,644,900
//! bytes, 318 F32 tensors) already has weight norm folded into plain
//! `weight` tensors; the loader also accepts the unfolded
//! `weight_g`/`weight_v` form and folds it, so either export loads.
//! It contains 32 codebooks (1 semantic + 31 acoustic); only the
//! configured number are materialized, the rest are ignored.
//!
//! Tensor naming follows the upstream module tree (e.g.
//! `encoder.model.3.conv.conv.weight`,
//! `decoder_transformer.transformer.layers.0.self_attn.in_proj_weight`,
//! `quantizer.rvq_rest.vq.layers.0._codebook.embedding_sum`).

use std::collections::HashMap;

use crate::config::MimiConfig;
use crate::conv::{Conv1d, ConvTranspose1d, PadMode};
use crate::quantizer::{Rvq, SplitRvq};
use crate::seanet::{Decoder, Encoder, ResBlock};
use crate::transformer::{LayerWeights, Transformer};
use crate::Mimi;

#[derive(Debug, thiserror::Error)]
pub enum LoadError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("safetensors: {0}")]
    Format(String),
    #[error("missing tensor {0}")]
    Missing(String),
    #[error("tensor {name}: expected shape {expected:?}, got {got:?}")]
    Shape {
        name: String,
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    #[error("config: {0}")]
    Config(String),
}

pub type TensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;

// ---------------------------------------------------------- safetensors

/// Parse a safetensors file held in memory. Supports F32, F16 and
/// BF16 payloads (the checkpoint is F32); anything else is an error
/// naming the tensor.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub fn parse_safetensors(bytes: &[u8]) -> Result<TensorMap, LoadError> {
    if bytes.len() < 8 {
        return Err(LoadError::Format("file shorter than header length".into()));
    }
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header_end = 8usize
        .checked_add(header_len)
        .filter(|&e| e <= bytes.len())
        .ok_or_else(|| LoadError::Format("header length out of bounds".into()))?;
    let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end])
        .map_err(|e| LoadError::Format(format!("header JSON: {e}")))?;
    let obj = header
        .as_object()
        .ok_or_else(|| LoadError::Format("header is not an object".into()))?;
    let data = &bytes[header_end..];
    let mut out = HashMap::with_capacity(obj.len());
    for (name, spec) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = spec["dtype"].as_str().unwrap_or("");
        let shape: Vec<usize> = spec["shape"]
            .as_array()
            .ok_or_else(|| LoadError::Format(format!("{name}: no shape")))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = spec["data_offsets"]
            .as_array()
            .ok_or_else(|| LoadError::Format(format!("{name}: no data_offsets")))?;
        if offsets.len() != 2 {
            return Err(LoadError::Format(format!("{name}: bad data_offsets")));
        }
        let start = offsets[0].as_u64().unwrap_or(0) as usize;
        let end = offsets[1].as_u64().unwrap_or(0) as usize;
        let raw = data
            .get(start..end)
            .ok_or_else(|| LoadError::Format(format!("{name}: offsets out of bounds")))?;
        let count: usize = shape.iter().product();
        let values: Vec<f32> = match dtype {
            "F32" => {
                if raw.len() != count * 4 {
                    return Err(LoadError::Format(format!("{name}: byte length mismatch")));
                }
                raw.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            }
            "F16" => {
                if raw.len() != count * 2 {
                    return Err(LoadError::Format(format!("{name}: byte length mismatch")));
                }
                raw.chunks_exact(2)
                    .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                    .collect()
            }
            "BF16" => {
                if raw.len() != count * 2 {
                    return Err(LoadError::Format(format!("{name}: byte length mismatch")));
                }
                raw.chunks_exact(2)
                    .map(|c| {
                        f32::from_bits((u16::from_le_bytes(c.try_into().unwrap()) as u32) << 16)
                    })
                    .collect()
            }
            other => {
                return Err(LoadError::Format(format!(
                    "{name}: unsupported dtype {other}"
                )))
            }
        };
        out.insert(name.clone(), (shape, values));
    }
    Ok(out)
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as u32;
    let bits32 = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            // Subnormal: normalize.
            let mut e = -14i32;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x3ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits32)
}

// ---------------------------------------------------------- manifest

/// Every tensor the loader requires for `cfg`, with exact shapes.
/// For `v0_1(8)` this is 246 of the checkpoint's 318 tensors; the
/// remaining 72 are acoustic codebooks 8..32, intentionally not
/// loaded. Verified against the real header by the manifest test.
pub fn expected_tensors(cfg: &MimiConfig) -> Vec<(String, Vec<usize>)> {
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>| out.push((name, shape));

    // Encoder: ratios reversed, channels double each stage.
    let mut mult = 1usize;
    push(
        "encoder.model.0.conv.conv.weight".into(),
        vec![cfg.n_filters, 1, cfg.kernel_size],
    );
    push("encoder.model.0.conv.conv.bias".into(), vec![cfg.n_filters]);
    let mut idx = 1usize;
    for &ratio in cfg.ratios.iter().rev() {
        let dim = mult * cfg.n_filters;
        let hidden = dim / cfg.compress;
        push(
            format!("encoder.model.{idx}.block.1.conv.conv.weight"),
            vec![hidden, dim, cfg.residual_kernel_size],
        );
        push(
            format!("encoder.model.{idx}.block.1.conv.conv.bias"),
            vec![hidden],
        );
        push(
            format!("encoder.model.{idx}.block.3.conv.conv.weight"),
            vec![dim, hidden, 1],
        );
        push(
            format!("encoder.model.{idx}.block.3.conv.conv.bias"),
            vec![dim],
        );
        push(
            format!("encoder.model.{}.conv.conv.weight", idx + 2),
            vec![dim * 2, dim, ratio * 2],
        );
        push(
            format!("encoder.model.{}.conv.conv.bias", idx + 2),
            vec![dim * 2],
        );
        idx += 3;
        mult *= 2;
    }
    push(
        format!("encoder.model.{}.conv.conv.weight", idx + 1),
        vec![cfg.dimension, mult * cfg.n_filters, cfg.last_kernel_size],
    );
    push(
        format!("encoder.model.{}.conv.conv.bias", idx + 1),
        vec![cfg.dimension],
    );

    // Decoder: ratios in listed order, channels halve each stage.
    let mut mult = 1usize << cfg.ratios.len();
    push(
        "decoder.model.0.conv.conv.weight".into(),
        vec![mult * cfg.n_filters, cfg.dimension, cfg.kernel_size],
    );
    push(
        "decoder.model.0.conv.conv.bias".into(),
        vec![mult * cfg.n_filters],
    );
    let mut idx = 1usize;
    for &ratio in &cfg.ratios {
        let dim = mult * cfg.n_filters;
        let half = dim / 2;
        let hidden = half / cfg.compress;
        push(
            format!("decoder.model.{}.convtr.convtr.weight", idx + 1),
            vec![dim, half, ratio * 2],
        );
        push(
            format!("decoder.model.{}.convtr.convtr.bias", idx + 1),
            vec![half],
        );
        let res = idx + 2;
        push(
            format!("decoder.model.{res}.block.1.conv.conv.weight"),
            vec![hidden, half, cfg.residual_kernel_size],
        );
        push(
            format!("decoder.model.{res}.block.1.conv.conv.bias"),
            vec![hidden],
        );
        push(
            format!("decoder.model.{res}.block.3.conv.conv.weight"),
            vec![half, hidden, 1],
        );
        push(
            format!("decoder.model.{res}.block.3.conv.conv.bias"),
            vec![half],
        );
        idx += 3;
        mult /= 2;
    }
    push(
        format!("decoder.model.{}.conv.conv.weight", idx + 1),
        vec![1, cfg.n_filters, cfg.last_kernel_size],
    );
    push(format!("decoder.model.{}.conv.conv.bias", idx + 1), vec![1]);

    // Transformers.
    for prefix in ["encoder_transformer", "decoder_transformer"] {
        for layer in 0..cfg.transformer_layers {
            let base = format!("{prefix}.transformer.layers.{layer}");
            let d = cfg.dimension;
            push(format!("{base}.norm1.weight"), vec![d]);
            push(format!("{base}.norm1.bias"), vec![d]);
            push(format!("{base}.norm2.weight"), vec![d]);
            push(format!("{base}.norm2.bias"), vec![d]);
            push(format!("{base}.self_attn.in_proj_weight"), vec![3 * d, d]);
            push(format!("{base}.self_attn.out_proj.weight"), vec![d, d]);
            push(
                format!("{base}.linear1.weight"),
                vec![cfg.transformer_ff, d],
            );
            push(
                format!("{base}.linear2.weight"),
                vec![d, cfg.transformer_ff],
            );
            push(format!("{base}.layer_scale_1.scale"), vec![d]);
            push(format!("{base}.layer_scale_2.scale"), vec![d]);
        }
    }

    // Latent resampling.
    push(
        "downsample.conv.conv.conv.weight".into(),
        vec![cfg.dimension, cfg.dimension, 2 * cfg.downsample_stride],
    );
    push(
        "upsample.convtr.convtr.convtr.weight".into(),
        vec![cfg.dimension, 1, 2 * cfg.downsample_stride],
    );

    // Split RVQ: 1 semantic + (num_codebooks - 1) acoustic.
    for (branch, layers) in [("rvq_first", 1usize), ("rvq_rest", cfg.num_codebooks - 1)] {
        push(
            format!("quantizer.{branch}.input_proj.weight"),
            vec![cfg.quantizer_dim, cfg.dimension, 1],
        );
        push(
            format!("quantizer.{branch}.output_proj.weight"),
            vec![cfg.dimension, cfg.quantizer_dim, 1],
        );
        for layer in 0..layers {
            let base = format!("quantizer.{branch}.vq.layers.{layer}._codebook");
            push(format!("{base}._initialized"), vec![1]);
            push(format!("{base}.cluster_usage"), vec![cfg.quantizer_bins]);
            push(
                format!("{base}.embedding_sum"),
                vec![cfg.quantizer_bins, cfg.quantizer_dim],
            );
        }
    }
    out
}

// ---------------------------------------------------------- building

struct Getter<'a> {
    map: &'a TensorMap,
}

impl Getter<'_> {
    fn get(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
        let (got_shape, values) = self
            .map
            .get(name)
            .ok_or_else(|| LoadError::Missing(name.to_string()))?;
        if got_shape != shape {
            return Err(LoadError::Shape {
                name: name.to_string(),
                expected: shape.to_vec(),
                got: got_shape.clone(),
            });
        }
        Ok(values.clone())
    }

    /// Conv weight at `{base}.weight`, or fold `{base}.weight_g` /
    /// `{base}.weight_v` (weight norm over all but the first dim).
    fn conv_weight(&self, base: &str, shape: &[usize]) -> Result<Vec<f32>, LoadError> {
        let plain = format!("{base}.weight");
        if self.map.contains_key(&plain) {
            return self.get(&plain, shape);
        }
        let v = self.get(&format!("{base}.weight_v"), shape)?;
        let g = self.get(&format!("{base}.weight_g"), &[shape[0], 1, 1])?;
        let row = v.len() / shape[0];
        let mut out = v;
        for (i, chunk) in out.chunks_exact_mut(row).enumerate() {
            let norm = chunk.iter().map(|x| x * x).sum::<f32>().sqrt();
            let scale = if norm > 0.0 { g[i] / norm } else { 0.0 };
            for x in chunk {
                *x *= scale;
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        base: &str,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        pad: PadMode,
        bias: bool,
    ) -> Result<Conv1d, LoadError> {
        let weight = self.conv_weight(base, &[out_c, in_c, kernel])?;
        let bias = if bias {
            Some(self.get(&format!("{base}.bias"), &[out_c])?)
        } else {
            None
        };
        Ok(Conv1d::new(
            in_c, out_c, kernel, stride, 1, pad, weight, bias,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_tr(
        &self,
        base: &str,
        in_c: usize,
        out_c: usize,
        kernel: usize,
        stride: usize,
        groups: usize,
        bias: bool,
    ) -> Result<ConvTranspose1d, LoadError> {
        let weight = self.conv_weight(base, &[in_c, out_c / groups, kernel])?;
        let bias = if bias {
            Some(self.get(&format!("{base}.bias"), &[out_c])?)
        } else {
            None
        };
        Ok(ConvTranspose1d::new(
            in_c, out_c, kernel, stride, groups, weight, bias,
        ))
    }

    fn res_block(&self, base: &str, dim: usize, cfg: &MimiConfig) -> Result<ResBlock, LoadError> {
        let hidden = dim / cfg.compress;
        Ok(ResBlock {
            conv1: self.conv(
                &format!("{base}.block.1.conv.conv"),
                dim,
                hidden,
                cfg.residual_kernel_size,
                1,
                PadMode::Constant,
                true,
            )?,
            conv2: self.conv(
                &format!("{base}.block.3.conv.conv"),
                hidden,
                dim,
                1,
                1,
                PadMode::Constant,
                true,
            )?,
        })
    }

    fn transformer(&self, prefix: &str, cfg: &MimiConfig) -> Result<Transformer, LoadError> {
        let d = cfg.dimension;
        let mut layers = Vec::with_capacity(cfg.transformer_layers);
        for layer in 0..cfg.transformer_layers {
            let base = format!("{prefix}.transformer.layers.{layer}");
            layers.push(LayerWeights {
                norm1_weight: self.get(&format!("{base}.norm1.weight"), &[d])?,
                norm1_bias: self.get(&format!("{base}.norm1.bias"), &[d])?,
                norm2_weight: self.get(&format!("{base}.norm2.weight"), &[d])?,
                norm2_bias: self.get(&format!("{base}.norm2.bias"), &[d])?,
                in_proj_weight: self
                    .get(&format!("{base}.self_attn.in_proj_weight"), &[3 * d, d])?,
                out_proj_weight: self.get(&format!("{base}.self_attn.out_proj.weight"), &[d, d])?,
                linear1_weight: self
                    .get(&format!("{base}.linear1.weight"), &[cfg.transformer_ff, d])?,
                linear2_weight: self
                    .get(&format!("{base}.linear2.weight"), &[d, cfg.transformer_ff])?,
                layer_scale_1: self.get(&format!("{base}.layer_scale_1.scale"), &[d])?,
                layer_scale_2: self.get(&format!("{base}.layer_scale_2.scale"), &[d])?,
            });
        }
        Ok(Transformer::new(
            d,
            cfg.transformer_heads,
            cfg.transformer_ff,
            cfg.transformer_context,
            layers,
        ))
    }

    fn rvq(&self, branch: &str, layers: usize, cfg: &MimiConfig) -> Result<Rvq, LoadError> {
        let input_proj = self.get(
            &format!("quantizer.{branch}.input_proj.weight"),
            &[cfg.quantizer_dim, cfg.dimension, 1],
        )?;
        let output_proj = self.get(
            &format!("quantizer.{branch}.output_proj.weight"),
            &[cfg.dimension, cfg.quantizer_dim, 1],
        )?;
        let mut codebooks = Vec::with_capacity(layers);
        for layer in 0..layers {
            let base = format!("quantizer.{branch}.vq.layers.{layer}._codebook");
            let _initialized = self.get(&format!("{base}._initialized"), &[1])?;
            let usage = self.get(&format!("{base}.cluster_usage"), &[cfg.quantizer_bins])?;
            let mut embedding = self.get(
                &format!("{base}.embedding_sum"),
                &[cfg.quantizer_bins, cfg.quantizer_dim],
            )?;
            for (row, &u) in embedding
                .chunks_exact_mut(cfg.quantizer_dim)
                .zip(usage.iter())
            {
                let denom = u.max(1e-5);
                for x in row {
                    *x /= denom;
                }
            }
            codebooks.push(embedding);
        }
        Ok(Rvq::new(
            cfg.dimension,
            cfg.quantizer_dim,
            cfg.quantizer_bins,
            input_proj,
            output_proj,
            codebooks,
        ))
    }
}

/// Build a `Mimi` from a tensor map, validating every required
/// tensor's presence and shape.
pub fn build(cfg: MimiConfig, map: &TensorMap) -> Result<Mimi, LoadError> {
    cfg.validate().map_err(LoadError::Config)?;
    let g = Getter { map };

    // Encoder.
    let init = g.conv(
        "encoder.model.0.conv.conv",
        1,
        cfg.n_filters,
        cfg.kernel_size,
        1,
        PadMode::Constant,
        true,
    )?;
    let mut layers = Vec::new();
    let mut mult = 1usize;
    let mut idx = 1usize;
    for &ratio in cfg.ratios.iter().rev() {
        let dim = mult * cfg.n_filters;
        let residual = g.res_block(&format!("encoder.model.{idx}"), dim, &cfg)?;
        let down = g.conv(
            &format!("encoder.model.{}.conv.conv", idx + 2),
            dim,
            dim * 2,
            ratio * 2,
            ratio,
            PadMode::Constant,
            true,
        )?;
        layers.push((residual, down));
        idx += 3;
        mult *= 2;
    }
    let encoder = Encoder {
        init,
        layers,
        final_conv: g.conv(
            &format!("encoder.model.{}.conv.conv", idx + 1),
            mult * cfg.n_filters,
            cfg.dimension,
            cfg.last_kernel_size,
            1,
            PadMode::Constant,
            true,
        )?,
    };

    // Decoder.
    let mut mult = 1usize << cfg.ratios.len();
    let init = g.conv(
        "decoder.model.0.conv.conv",
        cfg.dimension,
        mult * cfg.n_filters,
        cfg.kernel_size,
        1,
        PadMode::Constant,
        true,
    )?;
    let mut layers = Vec::new();
    let mut idx = 1usize;
    for &ratio in &cfg.ratios {
        let dim = mult * cfg.n_filters;
        let up = g.conv_tr(
            &format!("decoder.model.{}.convtr.convtr", idx + 1),
            dim,
            dim / 2,
            ratio * 2,
            ratio,
            1,
            true,
        )?;
        let residual = g.res_block(&format!("decoder.model.{}", idx + 2), dim / 2, &cfg)?;
        layers.push((up, residual));
        idx += 3;
        mult /= 2;
    }
    let decoder = Decoder {
        init,
        layers,
        final_conv: g.conv(
            &format!("decoder.model.{}.conv.conv", idx + 1),
            cfg.n_filters,
            1,
            cfg.last_kernel_size,
            1,
            PadMode::Constant,
            true,
        )?,
    };

    let encoder_transformer = g.transformer("encoder_transformer", &cfg)?;
    let decoder_transformer = g.transformer("decoder_transformer", &cfg)?;
    let downsample = g.conv(
        "downsample.conv.conv.conv",
        cfg.dimension,
        cfg.dimension,
        2 * cfg.downsample_stride,
        cfg.downsample_stride,
        PadMode::Replicate,
        false,
    )?;
    let upsample = g.conv_tr(
        "upsample.convtr.convtr.convtr",
        cfg.dimension,
        cfg.dimension,
        2 * cfg.downsample_stride,
        cfg.downsample_stride,
        cfg.dimension,
        false,
    )?;
    let quantizer = SplitRvq {
        first: g.rvq("rvq_first", 1, &cfg)?,
        rest: g.rvq("rvq_rest", cfg.num_codebooks - 1, &cfg)?,
    };

    Ok(Mimi::from_parts(
        cfg,
        encoder,
        encoder_transformer,
        downsample,
        quantizer,
        upsample,
        decoder_transformer,
        decoder,
    ))
}

// ---------------------------------------------------------- synthetic

struct Rng(u64);

impl Rng {
    fn next_f32(&mut self) -> f32 {
        // xorshift64*
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let v = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// Deterministic synthetic tensor map for `cfg` (seeded noise,
/// fan-in scaled). Exercises the exact builder/loader path the real
/// checkpoint takes; the resulting codec reconstructs nothing
/// meaningful and is labelled as such wherever it surfaces.
pub fn synthetic_tensors(cfg: &MimiConfig, seed: u64) -> TensorMap {
    let mut rng = Rng(seed.max(1));
    let mut map = HashMap::new();
    for (name, shape) in expected_tensors(cfg) {
        let count: usize = shape.iter().product();
        let values: Vec<f32> = if name.ends_with("cluster_usage") {
            vec![10.0; count]
        } else if name.ends_with("_initialized")
            || (name.contains(".norm") && name.ends_with(".weight"))
        {
            vec![1.0; count]
        } else if name.contains("layer_scale") {
            vec![0.05; count]
        } else if name.ends_with("embedding_sum") {
            // embedding = sum / usage(10), so this is ~U(-0.1, 0.1).
            (0..count).map(|_| rng.next_f32()).collect()
        } else if name.ends_with(".bias") {
            (0..count).map(|_| rng.next_f32() * 0.01).collect()
        } else {
            let fan_in = (count / shape[0].max(1)).max(1) as f32;
            let scale = 1.5 / fan_in.sqrt();
            (0..count).map(|_| rng.next_f32() * scale).collect()
        };
        map.insert(name, (shape, values));
    }
    map
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_conversion() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3555) - 0.33325).abs() < 1e-4);
    }

    #[test]
    fn safetensors_roundtrip_and_errors() {
        // Hand-build a tiny safetensors blob: one F32 tensor [2].
        let header = br#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut blob = (header.len() as u64).to_le_bytes().to_vec();
        blob.extend_from_slice(header);
        blob.extend_from_slice(&1.5f32.to_le_bytes());
        blob.extend_from_slice(&(-2.5f32).to_le_bytes());
        let map = parse_safetensors(&blob).unwrap();
        assert_eq!(map["a"], (vec![2], vec![1.5, -2.5]));
        assert!(parse_safetensors(&blob[..10]).is_err());
        assert!(parse_safetensors(&[]).is_err());
    }

    #[test]
    fn expected_count_v0_1_8_codebooks() {
        // 318 checkpoint tensors - 24 unused acoustic codebooks * 3.
        assert_eq!(expected_tensors(&MimiConfig::v0_1(8)).len(), 318 - 72);
        assert_eq!(expected_tensors(&MimiConfig::v0_1(32)).len(), 318);
    }
}
