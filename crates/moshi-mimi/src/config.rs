//! Mimi configuration. `v0_1` matches the released Kyutai checkpoint
//! (`tokenizer-e351c8d8-checkpoint125.safetensors`); `tiny` keeps the
//! exact frame geometry with small channels for synthetic tests.

use moshi_audio::FRAME_SAMPLES;

#[derive(Debug, Clone, PartialEq)]
pub struct MimiConfig {
    /// Latent dimension (SEANet output / transformer d_model).
    pub dimension: usize,
    /// SEANet base channels; stage channels are n_filters * 2^i.
    pub n_filters: usize,
    /// Strides as listed upstream, `[8, 6, 5, 4]`. The encoder
    /// applies them in reverse, the decoder in listed order.
    pub ratios: Vec<usize>,
    pub kernel_size: usize,
    pub residual_kernel_size: usize,
    pub last_kernel_size: usize,
    /// Residual-block channel compression (hidden = dim / compress).
    pub compress: usize,
    pub transformer_layers: usize,
    pub transformer_heads: usize,
    pub transformer_ff: usize,
    /// Attention context: previous positions attended to.
    pub transformer_context: usize,
    pub quantizer_dim: usize,
    pub quantizer_bins: usize,
    /// Active codebooks (1 semantic + rest acoustic). The checkpoint
    /// holds 32; Moshi uses 8.
    pub num_codebooks: usize,
    /// Latent rate reduction between SEANet (25 Hz) and tokens
    /// (12.5 Hz): a learned conv downsample / channel-wise
    /// transposed-conv upsample with kernel `2 * stride`.
    pub downsample_stride: usize,
}

impl MimiConfig {
    pub fn v0_1(num_codebooks: usize) -> Self {
        Self {
            dimension: 512,
            n_filters: 64,
            ratios: vec![8, 6, 5, 4],
            kernel_size: 7,
            residual_kernel_size: 3,
            last_kernel_size: 3,
            compress: 2,
            transformer_layers: 8,
            transformer_heads: 8,
            transformer_ff: 2048,
            transformer_context: 250,
            quantizer_dim: 256,
            quantizer_bins: 2048,
            num_codebooks,
            downsample_stride: 2,
        }
    }

    /// Same strides/frame geometry, tiny widths, seeded synthetic
    /// weights. For streaming-vs-oneshot and shape tests.
    pub fn tiny() -> Self {
        Self {
            dimension: 32,
            n_filters: 4,
            ratios: vec![8, 6, 5, 4],
            kernel_size: 7,
            residual_kernel_size: 3,
            last_kernel_size: 3,
            compress: 2,
            transformer_layers: 2,
            transformer_heads: 4,
            transformer_ff: 64,
            transformer_context: 250,
            quantizer_dim: 16,
            quantizer_bins: 64,
            num_codebooks: 8,
            downsample_stride: 2,
        }
    }

    /// SEANet latent steps per 80 ms frame (2 at v0.1: 25 Hz).
    pub fn latent_steps_per_frame(&self) -> usize {
        FRAME_SAMPLES / self.ratios.iter().product::<usize>()
    }

    #[allow(clippy::manual_is_multiple_of)]
    pub fn validate(&self) -> Result<(), String> {
        let product: usize = self.ratios.iter().product();
        if FRAME_SAMPLES % product != 0 {
            return Err(format!(
                "ratios product {product} does not divide frame {FRAME_SAMPLES}"
            ));
        }
        if self.latent_steps_per_frame() % self.downsample_stride != 0
            || self.latent_steps_per_frame() / self.downsample_stride != 1
        {
            return Err("config must yield exactly one token step per 80ms frame".to_string());
        }
        if self.num_codebooks == 0 {
            return Err("num_codebooks must be >= 1".to_string());
        }
        if self.dimension % self.transformer_heads != 0 {
            return Err("dimension must divide by transformer_heads".to_string());
        }
        Ok(())
    }
}
