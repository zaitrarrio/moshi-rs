//! Depth-transformer scheduling: all 8 codebook steps as ONE command
//! buffer submission plan.
//!
//! The sts-web lesson (see `moshi-spike/STS-WEB-EVAL.md`): their Burn /
//! CubeCL path created ~150+ command buffers per 80 ms frame, and frame
//! time went to submission/dispatch overhead, not math. Their fix was a
//! custom raw-wgpu depth engine encoding all 8 depth steps (embed, 6
//! layers each, output head, sampling) as one command buffer / one
//! submit. moshi-rs has no Burn to bypass, but the scheduling discipline
//! is the same and is baked in here from the start:
//!
//! - [`DepthScheduler::plan`] returns a [`DepthPlan`]: a flat, ordered
//!   list of [`Dispatch`]es for every codebook step, with
//!   `submits == 1`. The device layer encodes the whole list into one
//!   compute pass in one command encoder and submits once per frame.
//! - No host readback between steps: step k's token is produced by the
//!   GPU `sample` dispatch (temperature/top-k/top-p, greedy at
//!   temperature 0) and consumed by step k+1's `embed_add` dispatch
//!   (token buffer slot k), so the chain never leaves the GPU.
//! - Per-step weight sets: Moshi's depformer has a distinct weight set
//!   per codebook step (multi-linear). The plan carries `step` on every
//!   dispatch so the encoder can bind that step's weights; buffers and
//!   bind groups are created once at load, not per frame.
//!
//! This module is pure data + tests — no GPU needed to verify the plan's
//! shape, ordering invariants, and dispatch geometry.

use crate::geometry;

/// Which quantized matvec the depth weights use. Variant names match
/// the ggml quant names exactly.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantKind {
    Q8_0,
    Q4_K,
}

/// Kernel identity for one dispatch in a plan. Names match
/// [`crate::shaders::ALL_KERNELS`] entry points.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KernelKind {
    EmbedAdd,
    RmsNorm,
    MatvecQ8_0,
    MatvecQ4_K,
    KvWrite,
    DecodeAttention,
    SiluMul,
    ResidualAdd,
    Argmax,
    Sample,
}

impl KernelKind {
    /// WGSL entry-point name for this kernel.
    pub const fn entry_point(self) -> &'static str {
        match self {
            KernelKind::EmbedAdd => "embed_add",
            KernelKind::RmsNorm => "rms_norm",
            KernelKind::MatvecQ8_0 => "dequant_matvec_q8_0",
            KernelKind::MatvecQ4_K => "dequant_matvec_q4_k",
            KernelKind::KvWrite => "kv_write",
            KernelKind::DecodeAttention => "decode_attention",
            KernelKind::SiluMul => "silu_mul",
            KernelKind::ResidualAdd => "residual_add",
            KernelKind::Argmax => "argmax",
            KernelKind::Sample => "sample",
        }
    }

    fn matvec(quant: QuantKind) -> Self {
        match quant {
            QuantKind::Q8_0 => KernelKind::MatvecQ8_0,
            QuantKind::Q4_K => KernelKind::MatvecQ4_K,
        }
    }
}

/// One planned compute dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Dispatch {
    pub kernel: KernelKind,
    /// Codebook step (0..codebooks) this dispatch belongs to.
    pub step: u32,
    /// Depth layer index, or `None` for embed/head/sample dispatches.
    pub layer: Option<u32>,
    /// Workgroup counts `(x, y, z)` from [`crate::geometry`].
    pub workgroups: (u32, u32, u32),
    /// Human-readable role within the step (for tracing/profiling).
    pub label: &'static str,
}

/// Depth transformer shape + quant choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthConfig {
    pub layers: u32,
    pub dim: u32,
    pub ff_dim: u32,
    pub heads: u32,
    /// Codebook steps per frame (8 own-audio codebooks for stock Moshi;
    /// PersonaPlex-style 16-step depformers set this to 16).
    pub codebooks: u32,
    /// Output-head rows (Mimi codebook vocab).
    pub vocab: u32,
    pub quant: QuantKind,
}

impl DepthConfig {
    /// Stock Moshi depformer: 6 layers, d=1024, ff=4096, 16 heads,
    /// 8 codebooks, vocab 2048, Q8_0 weights.
    pub const fn moshi() -> Self {
        Self {
            layers: crate::DEPTH_LAYERS,
            dim: crate::DEPTH_DIM,
            ff_dim: crate::DEPTH_FF_DIM,
            heads: crate::DEPTH_HEADS,
            codebooks: crate::NUM_CODEBOOKS,
            vocab: crate::CODEBOOK_VOCAB,
            quant: QuantKind::Q8_0,
        }
    }

    pub const fn head_dim(&self) -> u32 {
        self.dim / self.heads
    }
}

impl Default for DepthConfig {
    fn default() -> Self {
        Self::moshi()
    }
}

/// A complete per-frame depth plan: every dispatch, in order, encoded
/// into one command buffer and submitted once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepthPlan {
    pub dispatches: Vec<Dispatch>,
    /// Command-buffer submissions for the whole plan. Always 1 — that is
    /// the point of the design (vs ~150/frame in the Burn path sts-web
    /// measured). Kept as a field so a future split is an explicit,
    /// reviewable change.
    pub submits: u32,
    pub codebooks: u32,
}

impl DepthPlan {
    pub fn total_dispatches(&self) -> usize {
        self.dispatches.len()
    }

    /// Dispatches belonging to one codebook step, in order.
    pub fn step_dispatches(&self, step: u32) -> impl Iterator<Item = &Dispatch> {
        self.dispatches.iter().filter(move |d| d.step == step)
    }

    /// Structural invariants the encoder relies on. Returns the first
    /// violation found. (Cheap; safe to call per frame in debug builds.)
    pub fn validate(&self) -> Result<(), String> {
        if self.submits != 1 {
            return Err(format!("depth plan must be 1 submit, got {}", self.submits));
        }
        if self.codebooks == 0 {
            return Err("depth plan has no codebook steps".into());
        }
        // Steps are contiguous and non-decreasing; each step starts with
        // the linear_in matvec + embed_add and ends with sample (whose
        // token feeds the next step's embed_add — the no-readback chain).
        let mut prev_step = 0;
        for (i, d) in self.dispatches.iter().enumerate() {
            if d.step >= self.codebooks {
                return Err(format!("dispatch {i}: step {} out of range", d.step));
            }
            if d.step < prev_step {
                return Err(format!("dispatch {i}: steps out of order"));
            }
            if d.workgroups.0 == 0 {
                return Err(format!("dispatch {i} ({}): zero workgroups", d.label));
            }
            prev_step = d.step;
        }
        for step in 0..self.codebooks {
            let ds: Vec<&Dispatch> = self.step_dispatches(step).collect();
            if ds.is_empty() {
                return Err(format!("step {step} has no dispatches"));
            }
            if ds[0].label != "linear_in"
                || ds.get(1).map(|d| d.kernel) != Some(KernelKind::EmbedAdd)
            {
                return Err(format!("step {step} must start with linear_in + embed_add"));
            }
            if ds.last().unwrap().kernel != KernelKind::Sample {
                return Err(format!("step {step} must end with sample"));
            }
        }
        Ok(())
    }
}

/// Builds [`DepthPlan`]s for a [`DepthConfig`]. Stateless; `plan()` is a
/// pure function of the config (cache the plan, reuse every frame — only
/// uniforms/bindings change).
#[derive(Debug, Clone, Copy)]
pub struct DepthScheduler {
    pub config: DepthConfig,
}

impl DepthScheduler {
    pub fn new(config: DepthConfig) -> Self {
        Self { config }
    }

    /// Dispatches per codebook step:
    /// linear_in(1) + embed_add(1) + layers * 11 + head(1) + sample(1).
    /// Per layer: rms_norm, qkv matvec, kv_write, decode_attention,
    /// attn-out matvec, residual_add, rms_norm, gate+up matvec,
    /// silu_mul, down matvec, residual_add. No RoPE and no final norm:
    /// the depformer has neither (moshi-core CPU reference semantics).
    /// At stock dims: 2 + 6*11 + 2 = 70/step, 560/frame.
    pub fn dispatches_per_step(&self) -> usize {
        2 + (self.config.layers as usize) * 11 + 2
    }

    pub fn plan(&self) -> DepthPlan {
        let c = &self.config;
        let matvec = KernelKind::matvec(c.quant);
        let mut dispatches = Vec::with_capacity(self.dispatches_per_step() * c.codebooks as usize);
        let mut push = |kernel, step, layer, workgroups, label| {
            dispatches.push(Dispatch {
                kernel,
                step,
                layer,
                workgroups,
                label,
            });
        };
        for step in 0..c.codebooks {
            // Input: this slice's linear_in projection of the temporal
            // state, plus the previous token's embedding added on GPU
            // (step 0 reads the text-token slot the temporal sample
            // wrote; step k reads codebook k-1 sample slot).
            push(
                matvec,
                step,
                None,
                geometry::matvec_workgroups(c.dim),
                "linear_in",
            );
            push(
                KernelKind::EmbedAdd,
                step,
                None,
                geometry::elementwise_workgroups(c.dim),
                "embed_add",
            );
            for layer in 0..c.layers {
                let l = Some(layer);
                push(
                    KernelKind::RmsNorm,
                    step,
                    l,
                    geometry::rms_norm_workgroups(1),
                    "attn_norm",
                );
                push(
                    matvec,
                    step,
                    l,
                    geometry::matvec_workgroups(3 * c.dim),
                    "qkv",
                );
                // Populate this slice's KV ring slot (slot = step).
                // No RoPE in the depformer.
                push(
                    KernelKind::KvWrite,
                    step,
                    l,
                    geometry::elementwise_workgroups(c.dim),
                    "kv_write",
                );
                push(
                    KernelKind::DecodeAttention,
                    step,
                    l,
                    geometry::decode_attention_workgroups(c.heads),
                    "attention",
                );
                push(
                    matvec,
                    step,
                    l,
                    geometry::matvec_workgroups(c.dim),
                    "attn_out",
                );
                push(
                    KernelKind::ResidualAdd,
                    step,
                    l,
                    geometry::elementwise_workgroups(c.dim),
                    "residual_attn",
                );
                push(
                    KernelKind::RmsNorm,
                    step,
                    l,
                    geometry::rms_norm_workgroups(1),
                    "ffn_norm",
                );
                push(
                    matvec,
                    step,
                    l,
                    geometry::matvec_workgroups(2 * c.ff_dim),
                    "gate_up",
                );
                push(
                    KernelKind::SiluMul,
                    step,
                    l,
                    geometry::elementwise_workgroups(c.ff_dim),
                    "silu_mul",
                );
                push(matvec, step, l, geometry::matvec_workgroups(c.dim), "down");
                push(
                    KernelKind::ResidualAdd,
                    step,
                    l,
                    geometry::elementwise_workgroups(c.dim),
                    "residual_ffn",
                );
            }
            // No final norm before the depth output head (depformer
            // shape, matching the CPU reference).
            push(
                matvec,
                step,
                None,
                geometry::matvec_workgroups(c.vocab),
                "output_head",
            );
            push(
                KernelKind::Sample,
                step,
                None,
                geometry::argmax_workgroups(),
                "sample",
            );
        }
        DepthPlan {
            dispatches,
            submits: 1,
            codebooks: c.codebooks,
        }
    }
}

impl Default for DepthScheduler {
    fn default() -> Self {
        Self::new(DepthConfig::moshi())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moshi_plan_is_eight_steps_one_submit() {
        let plan = DepthScheduler::default().plan();
        assert_eq!(plan.codebooks, 8);
        assert_eq!(plan.submits, 1);
        // Per step: linear_in + embed_add + 6 layers * 11 + head/sample = 70.
        assert_eq!(plan.total_dispatches(), 8 * 70);
        plan.validate().unwrap();
    }

    #[test]
    fn plan_ordering_and_no_readback_chain() {
        let plan = DepthScheduler::default().plan();
        // Steps strictly sequential; sample of step k immediately precedes
        // linear_in of step k+1 (GPU token chain, no host sync).
        for step in 0..8u32 {
            let ds: Vec<&Dispatch> = plan.step_dispatches(step).collect();
            assert_eq!(ds.len(), 70);
            assert_eq!(ds[0].label, "linear_in");
            assert_eq!(ds[1].kernel, KernelKind::EmbedAdd);
            assert_eq!(ds[69].kernel, KernelKind::Sample);
            // Layers in order within the step.
            let layers: Vec<u32> = ds.iter().filter_map(|d| d.layer).collect();
            assert!(layers.windows(2).all(|w| w[0] <= w[1]));
            assert_eq!(*layers.iter().max().unwrap(), 5);
        }
        let flat = &plan.dispatches;
        for k in 0..7 {
            let sample_idx = flat
                .iter()
                .position(|d| d.step == k && d.kernel == KernelKind::Sample)
                .unwrap();
            assert_eq!(flat[sample_idx + 1].step, k + 1);
            assert_eq!(flat[sample_idx + 1].label, "linear_in");
        }
    }

    #[test]
    fn plan_geometry_matches_depth_shapes() {
        let plan = DepthScheduler::default().plan();
        let find = |label: &str| {
            plan.dispatches
                .iter()
                .find(|d| d.label == label)
                .unwrap()
                .workgroups
        };
        assert_eq!(find("linear_in"), (1024, 1, 1)); // dim rows
        assert_eq!(find("embed_add"), (4, 1, 1)); // dim 1024 / 256
        assert_eq!(find("kv_write"), (4, 1, 1)); // dim 1024 / 256
        assert_eq!(find("qkv"), (3072, 1, 1)); // 3*1024 rows
        assert_eq!(find("attention"), (16, 1, 1)); // heads
        assert_eq!(find("gate_up"), (8192, 1, 1)); // 2*4096 rows
        assert_eq!(find("silu_mul"), (16, 1, 1)); // ff 4096 / 256
        assert_eq!(find("output_head"), (2048, 1, 1)); // vocab rows
        assert_eq!(find("sample"), (1, 1, 1));
    }

    #[test]
    fn quant_choice_switches_matvec_kernel() {
        let mut cfg = DepthConfig::moshi();
        cfg.quant = QuantKind::Q4_K;
        let plan = DepthScheduler::new(cfg).plan();
        assert!(plan
            .dispatches
            .iter()
            .any(|d| d.kernel == KernelKind::MatvecQ4_K));
        assert!(!plan
            .dispatches
            .iter()
            .any(|d| d.kernel == KernelKind::MatvecQ8_0));
        plan.validate().unwrap();
    }

    #[test]
    fn sixteen_step_depformer_plan() {
        // PersonaPlex-style 16 weight sets: same scheduler, more steps,
        // still one submit.
        let mut cfg = DepthConfig::moshi();
        cfg.codebooks = 16;
        let plan = DepthScheduler::new(cfg).plan();
        assert_eq!(plan.total_dispatches(), 16 * 70);
        assert_eq!(plan.submits, 1);
        plan.validate().unwrap();
    }

    #[test]
    fn validate_rejects_broken_plans() {
        let mut plan = DepthScheduler::default().plan();
        plan.submits = 150; // the Burn-path anti-pattern
        assert!(plan.validate().is_err());

        let mut plan = DepthScheduler::default().plan();
        plan.dispatches.retain(|d| d.kernel != KernelKind::Sample);
        assert!(plan.validate().is_err());
    }

    #[test]
    fn kernel_entry_points_exist_in_shaders() {
        for kind in [
            KernelKind::EmbedAdd,
            KernelKind::RmsNorm,
            KernelKind::MatvecQ8_0,
            KernelKind::MatvecQ4_K,
            KernelKind::KvWrite,
            KernelKind::DecodeAttention,
            KernelKind::SiluMul,
            KernelKind::ResidualAdd,
            KernelKind::Argmax,
            KernelKind::Sample,
        ] {
            assert!(
                crate::shaders::ALL_KERNELS
                    .iter()
                    .any(|k| k.entry_point == kind.entry_point()),
                "no shader for {:?}",
                kind
            );
        }
    }
}
