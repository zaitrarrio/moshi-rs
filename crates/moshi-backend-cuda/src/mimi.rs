//! GPU Mimi SEANet (hybrid): SEANet conv stacks on CUDA, transformer
//! + split RVQ stay on CPU (moshi-mimi `hybrid` boundary).
//!
//! Why hybrid first: SEANet is 73-83% of Mimi frame cost (encode
//! ~15 ms, decode ~16.2 ms CPU on the L4 host; transformer+RVQ
//! remainder ~3-4 ms), and the boundary latent is only
//! `[512, 2]` f32. Moving SEANet alone removes ~11-13 ms/direction
//! without touching token selection math. Full-GPU transformer/RVQ
//! is feasible later (see docs/MIMI-GPU.md) but is not needed for
//! the e2e p95 < 80 ms goal and carries the exact-token parity risk;
//! this module is designed so that risk is confined to ELU `expf`
//! vs CPU `exp` (see below).
//!
//! Design:
//! - Weights uploaded once into one concatenated device buffer per
//!   direction (~13M f32 / ~52 MB at v0.1); per-frame work is a
//!   fixed launch plan ([`SeanetPlan`], 31 launches/direction at
//!   v0.1) over 3 ping-pong work buffers + input/output staging.
//! - Streaming state is resident: per-conv history (`kernel-stride`
//!   input samples for Conv1d, `kernel-stride` output overlap for
//!   ConvTranspose1d) in two ping-pong state buffers; the conv
//!   kernels write next-frame state fused into the same launch, so
//!   no state copy launches and no host round-trip.
//! - One thread per output element, f32, accumulation order matched
//!   to the CPU kernel that shape actually takes
//!   ([`AccumMode`]): sequential bias-first FMA (microkernel/direct
//!   paths) or the CPU `dot()` 8-partial-sum tree + bias-last
//!   (small-`out_t` dot-GEMM path). ConvTranspose matches the CPU
//!   phase-GEMM order (bias, ic, phase tap) including the
//!   bias-de-duplicated overlap add. No fast-math intrinsics except
//!   ELU `expf`.
//!
//! Parity risks (exact tokens eventually required):
//! 1. ELU: CUDA `expf` vs Rust f32 `exp` (libm) may differ by
//!    ~1 ulp on negative inputs. Everything downstream is then
//!    off by ~1e-7 relative; RVQ token flips are possible only
//!    when a latent sits within that distance of a codebook
//!    Voronoi boundary. This is THE risk to measure on L4
//!    (example `mimi_gpu_parity`); if flips appear, options are a
//!    correctly-rounded exp polynomial matching libm, or accepting
//!    near-exact tokens with a measured flip rate.
//! 2. FMA contraction: kernels use explicit `fmaf` / `__fadd_rn` /
//!    `__fsub_rn`, so the compiler cannot reassociate or contract
//!    beyond the CPU order. NVRTC default options (no `--use_fast_math`)
//!    keep this true; do not add fast-math flags.
//! 3. CPU path dependence: if CPU conv dispatch thresholds change,
//!    [`AccumMode`] selection must change with them (unit-tested
//!    against the current dispatch rule).
//!
//! COMPILE-CHECKED ONLY / UNTESTED ON HARDWARE in the dev VM (no
//! GPU). The plan builder + launch geometry are unit-tested; the
//! executor behind `cuda` needs the L4 run in docs/MIMI-GPU.md.

use moshi_mimi::{
    ConvTrWeights, ConvWeights, DecoderSeanetWeights, EncoderSeanetWeights, MimiConfig,
    ResBlockWeights,
};

/// Samples per 80 ms frame (24 kHz). Must match moshi-audio.
pub const FRAME_SAMPLES: usize = 1920;

/// `MOSHI_MIMI_GPU=1` (also true/yes/on) enables the GPU SEANet
/// hybrid in the server. Default off: CPU Mimi exactly as before.
pub fn mimi_gpu_enabled() -> bool {
    parse_mimi_gpu_env(std::env::var("MOSHI_MIMI_GPU").ok().as_deref())
}

pub fn parse_mimi_gpu_env(v: Option<&str>) -> bool {
    matches!(
        v.map(|s| s.trim().to_ascii_lowercase()).as_deref(),
        Some("1" | "true" | "yes" | "on")
    )
}

/// Which CPU accumulation order a conv shape takes, mirrored on GPU.
/// Mirrors `moshi-mimi` conv `raw()` dispatch:
/// `out_c >= 4 && out_t >= 8` -> microkernel (sequential, bias
/// first); else `out_c >= 8` -> dot-GEMM (`dot()` 8 partials, bias
/// added last); else direct (sequential, bias first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccumMode {
    SeqBiasFirst,
    Dot8BiasLast,
}

impl AccumMode {
    pub fn for_shape(out_c: usize, out_t: usize) -> Self {
        if out_c >= 4 && out_t >= 8 {
            AccumMode::SeqBiasFirst
        } else if out_c >= 8 {
            AccumMode::Dot8BiasLast
        } else {
            AccumMode::SeqBiasFirst
        }
    }

    #[cfg(feature = "cuda")]
    fn as_i32(self) -> i32 {
        match self {
            AccumMode::SeqBiasFirst => 0,
            AccumMode::Dot8BiasLast => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeanetDirection {
    Encode,
    Decode,
}

/// One Conv1d in the plan, with its slice of the concatenated
/// weight buffer and of the resident state buffers.
#[derive(Debug, Clone)]
pub struct ConvPlan {
    pub name: String,
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub in_t: usize,
    pub out_t: usize,
    pub mode: AccumMode,
    pub weight_offset: usize,
    pub bias_offset: usize,
    /// History state: `in_c * (kernel - stride)` samples.
    pub state_offset: usize,
    pub state_elems: usize,
}

/// One ConvTranspose1d (decoder up stages) in the plan.
#[derive(Debug, Clone)]
pub struct ConvTrPlan {
    pub name: String,
    pub in_c: usize,
    pub out_c: usize,
    pub kernel: usize,
    pub stride: usize,
    pub in_t: usize,
    /// Emitted samples this frame (`in_t * stride`).
    pub emit_t: usize,
    /// Carried overlap (`kernel - stride`).
    pub overlap_t: usize,
    pub weight_offset: usize,
    pub bias_offset: usize,
    /// Overlap state: `out_c * overlap_t` samples.
    pub state_offset: usize,
    pub state_elems: usize,
}

/// One launch in the fixed per-frame plan. Buffer indices:
/// 0 = input staging, 1 = output staging, 2..=4 = work ping-pong.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeanetOp {
    Conv {
        conv: usize,
        src: usize,
        dst: usize,
    },
    ConvTr {
        conv: usize,
        src: usize,
        dst: usize,
    },
    /// ELU, `src == dst` for in-place.
    Elu {
        src: usize,
        dst: usize,
        n: usize,
    },
    /// Residual add: `dst = skip + branch` (`dst == skip`).
    Add {
        skip: usize,
        branch: usize,
        dst: usize,
        n: usize,
    },
}

impl SeanetOp {
    /// Threads the launch needs (one per output/state element).
    pub fn threads(&self, plan: &SeanetPlan) -> usize {
        match *self {
            SeanetOp::Conv { conv, .. } => {
                let c = &plan.convs[conv];
                (c.out_c * c.out_t).max(c.state_elems)
            }
            SeanetOp::ConvTr { conv, .. } => {
                let c = &plan.convtrs[conv];
                c.out_c * (c.emit_t + c.overlap_t)
            }
            SeanetOp::Elu { n, .. } | SeanetOp::Add { n, .. } => n,
        }
    }

    pub fn grid(&self, plan: &SeanetPlan) -> u32 {
        (self.threads(plan) as u32).div_ceil(256).max(1)
    }
}

/// Fixed per-frame launch plan for one SEANet direction. Pure data:
/// built and unit-tested without a GPU; the `cuda` executor uploads
/// `weights` once and replays `ops` per frame.
#[derive(Debug, Clone)]
pub struct SeanetPlan {
    pub direction: SeanetDirection,
    pub ops: Vec<SeanetOp>,
    pub convs: Vec<ConvPlan>,
    pub convtrs: Vec<ConvTrPlan>,
    /// All conv weights+biases concatenated (upload once).
    pub weights: Vec<f32>,
    /// Total resident state elements per ping-pong buffer.
    pub state_elems: usize,
    /// Element size of each of the 5 buffers (in, out, work x3).
    pub buffer_elems: [usize; 5],
    pub input_elems: usize,
    pub output_elems: usize,
    /// Multiply-accumulates per frame (conv/convtr only).
    pub macs: u64,
}

struct PlanBuilder {
    direction: SeanetDirection,
    ops: Vec<SeanetOp>,
    convs: Vec<ConvPlan>,
    convtrs: Vec<ConvTrPlan>,
    weights: Vec<f32>,
    state_elems: usize,
    max_work_elems: usize,
    macs: u64,
}

impl PlanBuilder {
    fn new(direction: SeanetDirection) -> Self {
        Self {
            direction,
            ops: Vec::new(),
            convs: Vec::new(),
            convtrs: Vec::new(),
            weights: Vec::new(),
            state_elems: 0,
            max_work_elems: 0,
            macs: 0,
        }
    }

    fn push_weights(&mut self, weight: &[f32], bias: &[f32]) -> (usize, usize) {
        let w_off = self.weights.len();
        self.weights.extend_from_slice(weight);
        let b_off = self.weights.len();
        self.weights.extend_from_slice(bias);
        (w_off, b_off)
    }

    /// Append a Conv1d op; returns (out_c, out_t). `src`/`dst` are
    /// buffer indices and must differ.
    fn conv(
        &mut self,
        name: &str,
        w: &ConvWeights,
        cur_c: usize,
        cur_t: usize,
        src: usize,
        dst: usize,
    ) -> Result<(usize, usize), String> {
        if w.in_c != cur_c {
            return Err(format!(
                "{name}: in_c {} != current channels {cur_c}",
                w.in_c
            ));
        }
        if w.weight.len() != w.out_c * w.in_c * w.kernel || w.bias.len() != w.out_c {
            return Err(format!("{name}: weight/bias length mismatch"));
        }
        if !cur_t.is_multiple_of(w.stride) {
            return Err(format!(
                "{name}: in_t {cur_t} not divisible by stride {}",
                w.stride
            ));
        }
        let out_t = cur_t / w.stride;
        let (weight_offset, bias_offset) = self.push_weights(&w.weight, &w.bias);
        let state_elems = w.in_c * (w.kernel - w.stride);
        let state_offset = self.state_elems;
        self.state_elems += state_elems;
        self.macs += (w.out_c * out_t * w.in_c * w.kernel) as u64;
        self.max_work_elems = self.max_work_elems.max(w.out_c * out_t);
        self.convs.push(ConvPlan {
            name: name.to_string(),
            in_c: w.in_c,
            out_c: w.out_c,
            kernel: w.kernel,
            stride: w.stride,
            in_t: cur_t,
            out_t,
            mode: AccumMode::for_shape(w.out_c, out_t),
            weight_offset,
            bias_offset,
            state_offset,
            state_elems,
        });
        self.ops.push(SeanetOp::Conv {
            conv: self.convs.len() - 1,
            src,
            dst,
        });
        Ok((w.out_c, out_t))
    }

    fn conv_tr(
        &mut self,
        name: &str,
        w: &ConvTrWeights,
        cur_c: usize,
        cur_t: usize,
        src: usize,
        dst: usize,
    ) -> Result<(usize, usize), String> {
        if w.in_c != cur_c {
            return Err(format!(
                "{name}: in_c {} != current channels {cur_c}",
                w.in_c
            ));
        }
        if w.weight_t.len() != w.kernel * w.out_c * w.in_c || w.bias.len() != w.out_c {
            return Err(format!("{name}: weight_t/bias length mismatch"));
        }
        let emit_t = cur_t * w.stride;
        let overlap_t = w.kernel - w.stride;
        let (weight_offset, bias_offset) = self.push_weights(&w.weight_t, &w.bias);
        let state_elems = w.out_c * overlap_t;
        let state_offset = self.state_elems;
        self.state_elems += state_elems;
        self.macs += (w.in_c * w.out_c * w.kernel * cur_t) as u64;
        self.max_work_elems = self.max_work_elems.max(w.out_c * emit_t);
        self.convtrs.push(ConvTrPlan {
            name: name.to_string(),
            in_c: w.in_c,
            out_c: w.out_c,
            kernel: w.kernel,
            stride: w.stride,
            in_t: cur_t,
            emit_t,
            overlap_t,
            weight_offset,
            bias_offset,
            state_offset,
            state_elems,
        });
        self.ops.push(SeanetOp::ConvTr {
            conv: self.convtrs.len() - 1,
            src,
            dst,
        });
        Ok((w.out_c, emit_t))
    }

    fn elu(&mut self, src: usize, dst: usize, n: usize) {
        self.ops.push(SeanetOp::Elu { src, dst, n });
    }

    /// Residual block on `cur` buffer (channels `c`, time `t`),
    /// using the two other work buffers as branch scratch. Mirrors
    /// CPU: ELU copy -> conv1 -> ELU -> conv2 -> add skip.
    fn res_block(
        &mut self,
        name: &str,
        res: &ResBlockWeights,
        c: usize,
        t: usize,
        cur: usize,
    ) -> Result<(), String> {
        let others: Vec<usize> = (2..=4).filter(|&b| b != cur).collect();
        let (b1, b2) = (others[0], others[1]);
        self.elu(cur, b1, c * t);
        let (hc, ht) = self.conv(&format!("{name}.conv1"), &res.conv1, c, t, b1, b2)?;
        self.elu(b2, b2, hc * ht);
        let (oc, ot) = self.conv(&format!("{name}.conv2"), &res.conv2, hc, ht, b2, b1)?;
        if (oc, ot) != (c, t) {
            return Err(format!("{name}: residual shape {oc}x{ot} != skip {c}x{t}"));
        }
        self.ops.push(SeanetOp::Add {
            skip: cur,
            branch: b1,
            dst: cur,
            n: c * t,
        });
        Ok(())
    }

    fn finish(self, input_elems: usize, output_elems: usize) -> SeanetPlan {
        SeanetPlan {
            direction: self.direction,
            ops: self.ops,
            convs: self.convs,
            convtrs: self.convtrs,
            weights: self.weights,
            state_elems: self.state_elems,
            buffer_elems: [
                input_elems,
                output_elems,
                self.max_work_elems,
                self.max_work_elems,
                self.max_work_elems,
            ],
            input_elems,
            output_elems,
            macs: self.macs,
        }
    }
}

/// Next work buffer after `cur` (work buffers are 2,3,4; the plan
/// only ever needs cur + one destination outside res blocks).
fn next_work(cur: usize) -> usize {
    if cur == 2 {
        3
    } else {
        2
    }
}

impl SeanetPlan {
    /// Encoder plan: PCM `[1, 1920]` -> latent
    /// `[dimension, latent_steps]`.
    pub fn encoder(w: &EncoderSeanetWeights, cfg: &MimiConfig) -> Result<Self, String> {
        cfg.validate()?;
        if w.stages.len() != cfg.ratios.len() {
            return Err(format!(
                "encoder stages {} != ratios {}",
                w.stages.len(),
                cfg.ratios.len()
            ));
        }
        let mut b = PlanBuilder::new(SeanetDirection::Encode);
        let (mut c, mut t) = b.conv("enc.init", &w.init, 1, FRAME_SAMPLES, 0, 2)?;
        let mut cur = 2usize;
        for (i, (res, down)) in w.stages.iter().enumerate() {
            b.res_block(&format!("enc.stage{i}.res"), res, c, t, cur)?;
            b.elu(cur, cur, c * t);
            let dst = next_work(cur);
            (c, t) = b.conv(&format!("enc.stage{i}.down"), down, c, t, cur, dst)?;
            cur = dst;
        }
        b.elu(cur, cur, c * t);
        let (oc, ot) = b.conv("enc.final", &w.final_conv, c, t, cur, 1)?;
        if oc != cfg.dimension || ot != cfg.latent_steps_per_frame() {
            return Err(format!(
                "encoder output {oc}x{ot} != dimension {} x steps {}",
                cfg.dimension,
                cfg.latent_steps_per_frame()
            ));
        }
        Ok(b.finish(FRAME_SAMPLES, oc * ot))
    }

    /// Decoder plan: latent `[dimension, latent_steps]` -> PCM
    /// `[1, 1920]`.
    pub fn decoder(w: &DecoderSeanetWeights, cfg: &MimiConfig) -> Result<Self, String> {
        cfg.validate()?;
        if w.stages.len() != cfg.ratios.len() {
            return Err(format!(
                "decoder stages {} != ratios {}",
                w.stages.len(),
                cfg.ratios.len()
            ));
        }
        let steps = cfg.latent_steps_per_frame();
        let mut b = PlanBuilder::new(SeanetDirection::Decode);
        let (mut c, mut t) = b.conv("dec.init", &w.init, cfg.dimension, steps, 0, 2)?;
        let mut cur = 2usize;
        for (i, (up, res)) in w.stages.iter().enumerate() {
            b.elu(cur, cur, c * t);
            let dst = next_work(cur);
            (c, t) = b.conv_tr(&format!("dec.stage{i}.up"), up, c, t, cur, dst)?;
            cur = dst;
            b.res_block(&format!("dec.stage{i}.res"), res, c, t, cur)?;
        }
        b.elu(cur, cur, c * t);
        let (oc, ot) = b.conv("dec.final", &w.final_conv, c, t, cur, 1)?;
        if oc != 1 || ot != FRAME_SAMPLES {
            return Err(format!("decoder output {oc}x{ot} != 1x{FRAME_SAMPLES}"));
        }
        Ok(b.finish(cfg.dimension * steps, FRAME_SAMPLES))
    }

    pub fn launch_count(&self) -> usize {
        self.ops.len()
    }

    /// Resident device bytes: weights + 2x state + buffers.
    pub fn resident_bytes(&self) -> usize {
        (self.weights.len() + 2 * self.state_elems + self.buffer_elems.iter().sum::<usize>()) * 4
    }
}

/// CUDA kernels for the SEANet plan (compiled by NVRTC at executor
/// creation; deliberately NOT in `kernels::ALL_KERNELS` so the
/// transformer module compile does not grow, and vice versa).
/// See module docs for the accumulation-order contract.
pub const MIMI_CU: &str = r#"
// Causal Conv1d, one thread per output element (+ fused history
// state update into state_out; state_in/state_out ping-pong per
// frame so the update cannot race the reads).
// in: [in_c, in_t], weight: [out_c, in_c, kernel], bias: [out_c],
// state: [in_c, kernel-stride] history, out: [out_c, out_t].
// mode 0: acc = bias; acc = fmaf(w, x, acc) over (ic, kk) in order
//         (CPU microkernel/direct paths).
// mode 1: CPU dot() order: 8 partials acc[k%8] over patch index k,
//         tree combine, remainder sequential, + bias last
//         (CPU dot-GEMM path for small out_t).
extern "C" __global__ void mimi_conv1d(const float* in, const float* weight,
                                       const float* bias,
                                       const float* state_in, float* state_out,
                                       float* out,
                                       int in_c, int out_c, int kernel,
                                       int stride, int in_t, int out_t,
                                       int mode) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int hist = kernel - stride;
    if (hist > 0 && idx < in_c * hist) {
        int ic = idx / hist;
        int h = idx % hist;
        int c = in_t + h; // index into [history | current]
        state_out[idx] = (c < hist) ? state_in[ic * hist + c]
                                    : in[ic * in_t + (c - hist)];
    }
    if (idx >= out_c * out_t) return;
    int oc = idx / out_t;
    int t = idx % out_t;
    const float* w = weight + (size_t)oc * in_c * kernel;
    if (mode == 1) {
        int patch = in_c * kernel;
        int main_end = patch - (patch % 8);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        float rw[7], rx[7];
        int rn = 0;
        int k = 0;
        for (int ic = 0; ic < in_c; ic++) {
            for (int kk = 0; kk < kernel; kk++, k++) {
                int pos = t * stride + kk - hist;
                float x = (pos < 0) ? state_in[ic * hist + (pos + hist)]
                                    : in[ic * in_t + pos];
                float ww = w[k];
                if (k < main_end) {
                    switch (k & 7) {
                        case 0: a0 = fmaf(ww, x, a0); break;
                        case 1: a1 = fmaf(ww, x, a1); break;
                        case 2: a2 = fmaf(ww, x, a2); break;
                        case 3: a3 = fmaf(ww, x, a3); break;
                        case 4: a4 = fmaf(ww, x, a4); break;
                        case 5: a5 = fmaf(ww, x, a5); break;
                        case 6: a6 = fmaf(ww, x, a6); break;
                        default: a7 = fmaf(ww, x, a7); break;
                    }
                } else {
                    rw[rn] = ww; rx[rn] = x; rn++;
                }
            }
        }
        float sum = __fadd_rn(__fadd_rn(__fadd_rn(a0, a1), __fadd_rn(a2, a3)),
                              __fadd_rn(__fadd_rn(a4, a5), __fadd_rn(a6, a7)));
        for (int i = 0; i < rn; i++) sum = fmaf(rw[i], rx[i], sum);
        out[idx] = __fadd_rn(sum, bias[oc]);
    } else {
        float acc = bias[oc];
        for (int ic = 0; ic < in_c; ic++) {
            const float* wrow = w + ic * kernel;
            for (int kk = 0; kk < kernel; kk++) {
                int pos = t * stride + kk - hist;
                float x = (pos < 0) ? state_in[ic * hist + (pos + hist)]
                                    : in[ic * in_t + pos];
                acc = fmaf(wrow[kk], x, acc);
            }
        }
        out[idx] = acc;
    }
}

// Causal ConvTranspose1d (groups=1), one thread per raw output
// sample including the carried overlap tail (written to state_out
// fused). CPU phase-GEMM order: acc = bias; over ic, then phase
// taps kk = r + stride*j, acc = fmaf(w_t[kk][oc][ic], x, acc),
// x = 0 outside the input. Emitted samples in the overlap region
// add (prev_overlap - bias) as separate rounded ops, matching the
// CPU streaming step (has_prev=0 on the first frame after reset).
// in: [in_c, in_t], weight_t: [kernel, out_c, in_c],
// state: [out_c, overlap], out: [out_c, emit_t].
extern "C" __global__ void mimi_convtr1d(const float* in, const float* weight_t,
                                         const float* bias,
                                         const float* state_in, float* state_out,
                                         float* out,
                                         int in_c, int out_c, int kernel,
                                         int stride, int in_t, int emit_t,
                                         int overlap_t, int has_prev) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_t = emit_t + overlap_t;
    if (idx >= out_c * total_t) return;
    int oc = idx / total_t;
    int s = idx % total_t;
    int r = s % stride;
    int tp = s / stride;
    float acc = bias[oc];
    for (int ic = 0; ic < in_c; ic++) {
        for (int kk = r; kk < kernel; kk += stride) {
            int ti = tp - (kk - r) / stride;
            float x = (ti >= 0 && ti < in_t) ? in[ic * in_t + ti] : 0.0f;
            float w = weight_t[((size_t)kk * out_c + oc) * in_c + ic];
            acc = fmaf(w, x, acc);
        }
    }
    if (s < emit_t) {
        float v = acc;
        if (has_prev && s < overlap_t)
            v = __fadd_rn(acc, __fsub_rn(state_in[oc * overlap_t + s], bias[oc]));
        out[oc * emit_t + s] = v;
    } else {
        state_out[oc * overlap_t + (s - emit_t)] = acc;
    }
}

// ELU (alpha=1), src may equal dst. expf vs CPU libm exp is the
// one non-bitwise step in the hybrid (module docs, risk 1).
extern "C" __global__ void mimi_elu(const float* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = src[idx];
    dst[idx] = (x < 0.0f) ? __fsub_rn(expf(x), 1.0f) : x;
}

// Residual add, dst may equal a.
extern "C" __global__ void mimi_add(const float* a, const float* b, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = __fadd_rn(a[idx], b[idx]);
}
"#;

#[cfg(feature = "cuda")]
mod executor {
    use std::sync::Arc;

    use cudarc::driver::{
        CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, LaunchConfig,
        PushKernelArg,
    };
    use cudarc::nvrtc::compile_ptx;
    use moshi_mimi::{MimiDecoder, MimiDecoderHead, MimiEncoder, MimiEncoderTail};

    use super::*;
    use crate::{CudaError, Result};

    fn drv(what: &str, e: cudarc::driver::DriverError) -> CudaError {
        CudaError::Driver(format!("{what}: {e:?}"))
    }

    enum Arg {
        Ptr(u64),
        I32(i32),
    }

    /// GPU SEANet executor for one direction: weights + state
    /// resident, fixed launch plan replayed per frame on a
    /// dedicated stream. `Send` (context/stream/slices are Arc/raw
    /// handles used only under `&mut self`), so the decoder half
    /// can live on the server's decode worker thread; the context
    /// is the device primary context, bound per call by cudarc.
    pub struct GpuSeanet {
        plan: SeanetPlan,
        f_conv: CudaFunction,
        f_convtr: CudaFunction,
        f_elu: CudaFunction,
        f_add: CudaFunction,
        // Owned device allocations (raw addresses cached below;
        // these fields exist to keep the memory alive).
        _weights: CudaSlice<f32>,
        weights_ptr: u64,
        buffers: Vec<CudaSlice<f32>>,
        buffer_ptrs: Vec<u64>,
        state: [CudaSlice<f32>; 2],
        state_ptrs: [u64; 2],
        parity: usize,
        has_prev: bool,
        frames: u64,
        // Field order is drop order: allocations/functions die
        // before the stream/module/context that own them.
        stream: Arc<CudaStream>,
        _module: Arc<CudaModule>,
        _context: Arc<CudaContext>,
    }

    impl GpuSeanet {
        pub fn encoder(
            ordinal: usize,
            weights: &EncoderSeanetWeights,
            cfg: &MimiConfig,
        ) -> Result<Self> {
            let plan = SeanetPlan::encoder(weights, cfg).map_err(CudaError::Invalid)?;
            Self::new(ordinal, plan)
        }

        pub fn decoder(
            ordinal: usize,
            weights: &DecoderSeanetWeights,
            cfg: &MimiConfig,
        ) -> Result<Self> {
            let plan = SeanetPlan::decoder(weights, cfg).map_err(CudaError::Invalid)?;
            Self::new(ordinal, plan)
        }

        fn new(ordinal: usize, plan: SeanetPlan) -> Result<Self> {
            // cudarc's dynamic loader panics when libcuda is absent
            // (same lesson as device::CudaBackend::new).
            match std::panic::catch_unwind(|| Self::try_new(ordinal, plan)) {
                Ok(r) => r,
                Err(_) => Err(CudaError::Unavailable(format!(
                    "cudarc device {ordinal}: libcuda could not be loaded \
                     (no NVIDIA driver installed?)"
                ))),
            }
        }

        fn try_new(ordinal: usize, plan: SeanetPlan) -> Result<Self> {
            let context = CudaContext::new(ordinal)
                .map_err(|e| CudaError::Unavailable(format!("cudarc device {ordinal}: {e:?}")))?;
            // SAFETY: every slice below is used only on the one
            // dedicated stream, in stream order, and `run` ends
            // with a synchronizing dtoh — cross-stream event
            // tracking would only add event records (same argument
            // as forward::CudaForward).
            unsafe { context.disable_event_tracking() };
            let stream = context
                .new_stream()
                .map_err(|e| drv("create mimi stream", e))?;
            let ptx = compile_ptx(MIMI_CU).map_err(|e| CudaError::Compile(format!("{e:?}")))?;
            let module = context
                .load_module(ptx)
                .map_err(|e| drv("load mimi module", e))?;
            let load = |name: &str| {
                module
                    .load_function(name)
                    .map_err(|e| drv(&format!("load_function {name}"), e))
            };
            let (f_conv, f_convtr, f_elu, f_add) = (
                load("mimi_conv1d")?,
                load("mimi_convtr1d")?,
                load("mimi_elu")?,
                load("mimi_add")?,
            );

            let mut weights = stream
                .alloc_zeros::<f32>(plan.weights.len())
                .map_err(|e| drv("alloc mimi weights", e))?;
            stream
                .memcpy_htod(&plan.weights, &mut weights)
                .map_err(|e| drv("upload mimi weights", e))?;
            let mut buffers = Vec::with_capacity(plan.buffer_elems.len());
            for (i, &elems) in plan.buffer_elems.iter().enumerate() {
                buffers.push(
                    stream
                        .alloc_zeros::<f32>(elems)
                        .map_err(|e| drv(&format!("alloc mimi buffer {i}"), e))?,
                );
            }
            let state = [
                stream
                    .alloc_zeros::<f32>(plan.state_elems.max(1))
                    .map_err(|e| drv("alloc mimi state 0", e))?,
                stream
                    .alloc_zeros::<f32>(plan.state_elems.max(1))
                    .map_err(|e| drv("alloc mimi state 1", e))?,
            ];
            // Cache raw addresses: buffers never reallocate, all
            // launches share the one stream (stream order is the
            // synchronization), plan indices are validated at build.
            let weights_ptr = weights.device_ptr(&stream).0;
            let buffer_ptrs: Vec<u64> = buffers.iter().map(|b| b.device_ptr(&stream).0).collect();
            let state_ptrs = [
                state[0].device_ptr(&stream).0,
                state[1].device_ptr(&stream).0,
            ];
            stream
                .synchronize()
                .map_err(|e| drv("synchronize after mimi upload", e))?;
            Ok(Self {
                plan,
                f_conv,
                f_convtr,
                f_elu,
                f_add,
                _weights: weights,
                weights_ptr,
                buffers,
                buffer_ptrs,
                state,
                state_ptrs,
                parity: 0,
                has_prev: false,
                frames: 0,
                stream,
                _module: module,
                _context: context,
            })
        }

        pub fn plan(&self) -> &SeanetPlan {
            &self.plan
        }

        pub fn frames(&self) -> u64 {
            self.frames
        }

        /// Zero resident state; next frame is a first frame
        /// (zero history, no convtr overlap), matching CPU reset.
        pub fn reset(&mut self) -> Result<()> {
            let zeros = vec![0.0f32; self.plan.state_elems.max(1)];
            for s in &mut self.state {
                self.stream
                    .memcpy_htod(&zeros, s)
                    .map_err(|e| drv("zero mimi state", e))?;
            }
            self.stream
                .synchronize()
                .map_err(|e| drv("synchronize after mimi reset", e))?;
            self.parity = 0;
            self.has_prev = false;
            Ok(())
        }

        fn launch(&self, func: &CudaFunction, grid: u32, args: &[Arg], what: &str) -> Result<()> {
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(func);
            for arg in args {
                match arg {
                    Arg::Ptr(v) => {
                        builder.arg(v);
                    }
                    Arg::I32(v) => {
                        builder.arg(v);
                    }
                }
            }
            // SAFETY: arg order/types match MIMI_CU signatures;
            // pointers are into buffers owned by self, sized by
            // the validated plan; single stream, plan order.
            unsafe {
                builder
                    .launch(cfg)
                    .map_err(|e| drv(&format!("launch {what}"), e))?;
            }
            Ok(())
        }

        /// One frame: upload input, replay the plan, download
        /// output (dtoh synchronizes). Advances streaming state.
        pub fn run(&mut self, input: &[f32]) -> Result<Vec<f32>> {
            if input.len() != self.plan.input_elems {
                return Err(CudaError::Invalid(format!(
                    "mimi seanet input {} elems, plan wants {}",
                    input.len(),
                    self.plan.input_elems
                )));
            }
            self.stream
                .memcpy_htod(input, &mut self.buffers[0])
                .map_err(|e| drv("upload mimi input", e))?;
            let state_in = self.state_ptrs[self.parity];
            let state_out = self.state_ptrs[self.parity ^ 1];
            for op in &self.plan.ops {
                let grid = op.grid(&self.plan);
                match *op {
                    SeanetOp::Conv { conv, src, dst } => {
                        let c = &self.plan.convs[conv];
                        let args = [
                            Arg::Ptr(self.buffer_ptrs[src]),
                            Arg::Ptr(self.weights_ptr + (c.weight_offset * 4) as u64),
                            Arg::Ptr(self.weights_ptr + (c.bias_offset * 4) as u64),
                            Arg::Ptr(state_in + (c.state_offset * 4) as u64),
                            Arg::Ptr(state_out + (c.state_offset * 4) as u64),
                            Arg::Ptr(self.buffer_ptrs[dst]),
                            Arg::I32(c.in_c as i32),
                            Arg::I32(c.out_c as i32),
                            Arg::I32(c.kernel as i32),
                            Arg::I32(c.stride as i32),
                            Arg::I32(c.in_t as i32),
                            Arg::I32(c.out_t as i32),
                            Arg::I32(c.mode.as_i32()),
                        ];
                        self.launch(&self.f_conv, grid, &args, &c.name)?;
                    }
                    SeanetOp::ConvTr { conv, src, dst } => {
                        let c = &self.plan.convtrs[conv];
                        let args = [
                            Arg::Ptr(self.buffer_ptrs[src]),
                            Arg::Ptr(self.weights_ptr + (c.weight_offset * 4) as u64),
                            Arg::Ptr(self.weights_ptr + (c.bias_offset * 4) as u64),
                            Arg::Ptr(state_in + (c.state_offset * 4) as u64),
                            Arg::Ptr(state_out + (c.state_offset * 4) as u64),
                            Arg::Ptr(self.buffer_ptrs[dst]),
                            Arg::I32(c.in_c as i32),
                            Arg::I32(c.out_c as i32),
                            Arg::I32(c.kernel as i32),
                            Arg::I32(c.stride as i32),
                            Arg::I32(c.in_t as i32),
                            Arg::I32(c.emit_t as i32),
                            Arg::I32(c.overlap_t as i32),
                            Arg::I32(i32::from(self.has_prev)),
                        ];
                        self.launch(&self.f_convtr, grid, &args, &c.name)?;
                    }
                    SeanetOp::Elu { src, dst, n } => {
                        let args = [
                            Arg::Ptr(self.buffer_ptrs[src]),
                            Arg::Ptr(self.buffer_ptrs[dst]),
                            Arg::I32(n as i32),
                        ];
                        self.launch(&self.f_elu, grid, &args, "mimi_elu")?;
                    }
                    SeanetOp::Add {
                        skip,
                        branch,
                        dst,
                        n,
                    } => {
                        let args = [
                            Arg::Ptr(self.buffer_ptrs[skip]),
                            Arg::Ptr(self.buffer_ptrs[branch]),
                            Arg::Ptr(self.buffer_ptrs[dst]),
                            Arg::I32(n as i32),
                        ];
                        self.launch(&self.f_add, grid, &args, "mimi_add")?;
                    }
                }
            }
            let mut out = vec![0.0f32; self.plan.output_elems];
            self.stream
                .memcpy_dtoh(&self.buffers[1], &mut out)
                .map_err(|e| drv("download mimi output", e))?;
            self.parity ^= 1;
            self.has_prev = true;
            self.frames += 1;
            Ok(out)
        }
    }

    /// Hybrid Mimi encoder: GPU SEANet + CPU transformer/downsample/RVQ.
    pub struct GpuMimiEncoder {
        seanet: GpuSeanet,
        tail: MimiEncoderTail,
    }

    impl GpuMimiEncoder {
        pub fn new(ordinal: usize, encoder: MimiEncoder) -> Result<Self> {
            let cfg = encoder.config().clone();
            let (weights, tail) = encoder.into_hybrid();
            Ok(Self {
                seanet: GpuSeanet::encoder(ordinal, &weights, &cfg)?,
                tail,
            })
        }

        pub fn plan(&self) -> &SeanetPlan {
            self.seanet.plan()
        }

        pub fn reset(&mut self) -> Result<()> {
            self.seanet.reset()?;
            self.tail.reset();
            Ok(())
        }

        /// PCM frame -> tokens (GPU SEANet latent -> CPU tail).
        pub fn encode_frame(&mut self, pcm: &[f32]) -> Result<Vec<u32>> {
            let latent = self.seanet.run(pcm)?;
            Ok(self.tail.encode_seanet_latent(&latent))
        }

        /// GPU SEANet latent only (parity harness).
        pub fn encode_seanet_frame(&mut self, pcm: &[f32]) -> Result<Vec<f32>> {
            self.seanet.run(pcm)
        }

        pub fn tail_mut(&mut self) -> &mut MimiEncoderTail {
            &mut self.tail
        }
    }

    /// Hybrid Mimi decoder: CPU RVQ/upsample/transformer + GPU SEANet.
    pub struct GpuMimiDecoder {
        head: MimiDecoderHead,
        seanet: GpuSeanet,
    }

    impl GpuMimiDecoder {
        pub fn new(ordinal: usize, decoder: MimiDecoder) -> Result<Self> {
            let cfg = decoder.config().clone();
            let (weights, head) = decoder.into_hybrid();
            Ok(Self {
                head,
                seanet: GpuSeanet::decoder(ordinal, &weights, &cfg)?,
            })
        }

        pub fn plan(&self) -> &SeanetPlan {
            self.seanet.plan()
        }

        pub fn reset(&mut self) -> Result<()> {
            self.head.reset();
            self.seanet.reset()
        }

        /// Tokens -> PCM frame (CPU head latent -> GPU SEANet).
        pub fn decode_frame(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
            let latent = self.head.decode_to_seanet_latent(tokens);
            self.seanet.run(&latent)
        }

        /// GPU SEANet only (parity harness).
        pub fn decode_seanet_frame(&mut self, latent: &[f32]) -> Result<Vec<f32>> {
            self.seanet.run(latent)
        }

        pub fn head_mut(&mut self) -> &mut MimiDecoderHead {
            &mut self.head
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod gpu_tests {
    use super::executor::{GpuMimiDecoder, GpuMimiEncoder};
    use super::*;
    use moshi_mimi::Mimi;

    /// Hardware gate (L4): synthetic tiny config, GPU SEANet
    /// latent close to CPU and tokens exact through the tail.
    /// Ignored by default; run with
    /// `cargo test -p moshi-backend-cuda --features cuda -- --ignored mimi`.
    #[test]
    #[ignore = "needs a real NVIDIA GPU"]
    fn gpu_seanet_tiny_parity() {
        let cfg = MimiConfig::tiny();
        let (mut cpu_enc, mut cpu_dec) = Mimi::synthetic(cfg.clone(), 7).split();
        let (enc_half, dec_half) = Mimi::synthetic(cfg.clone(), 7).split();
        let mut gpu_enc = GpuMimiEncoder::new(0, enc_half).expect("gpu enc");
        let mut gpu_dec = GpuMimiDecoder::new(0, dec_half).expect("gpu dec");
        let pcm: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| 0.3 * (i as f32 * 0.05).sin())
            .collect();
        for _ in 0..4 {
            let cpu_latent = cpu_enc.encode_seanet_frame(&pcm);
            let gpu_latent = gpu_enc.encode_seanet_frame(&pcm).expect("gpu latent");
            let max_diff = cpu_latent
                .iter()
                .zip(&gpu_latent)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "latent max diff {max_diff}");
            let tokens = gpu_enc.tail_mut().encode_seanet_latent(&gpu_latent);
            let cpu_pcm = cpu_dec.decode_frame(&tokens);
            let gpu_pcm = gpu_dec.decode_frame(&tokens).expect("gpu decode");
            let max_diff = cpu_pcm
                .iter()
                .zip(&gpu_pcm)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "pcm max diff {max_diff}");
        }
        gpu_enc.reset().expect("reset enc");
        gpu_dec.reset().expect("reset dec");
    }
}

#[cfg(feature = "cuda")]
pub use executor::{GpuMimiDecoder, GpuMimiEncoder, GpuSeanet};

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(in_c: usize, out_c: usize, kernel: usize, stride: usize) -> ConvWeights {
        ConvWeights {
            in_c,
            out_c,
            kernel,
            stride,
            weight: vec![0.0; out_c * in_c * kernel],
            bias: vec![0.0; out_c],
        }
    }

    fn res(dim: usize) -> ResBlockWeights {
        ResBlockWeights {
            conv1: conv(dim, dim / 2, 3, 1),
            conv2: conv(dim / 2, dim, 1, 1),
        }
    }

    /// v0.1-shaped zero SEANet weights (plan tests only).
    fn v0_1_weights() -> (EncoderSeanetWeights, DecoderSeanetWeights) {
        let cfg = MimiConfig::v0_1(8);
        let nf = cfg.n_filters;
        let mut enc_stages = Vec::new();
        let mut dim = nf;
        for &ratio in cfg.ratios.iter().rev() {
            enc_stages.push((res(dim), conv(dim, dim * 2, ratio * 2, ratio)));
            dim *= 2;
        }
        let enc = EncoderSeanetWeights {
            init: conv(1, nf, cfg.kernel_size, 1),
            stages: enc_stages,
            final_conv: conv(dim, cfg.dimension, cfg.last_kernel_size, 1),
        };
        let mut dec_stages = Vec::new();
        let mut dim = nf << cfg.ratios.len();
        for &ratio in &cfg.ratios {
            let up = ConvTrWeights {
                in_c: dim,
                out_c: dim / 2,
                kernel: ratio * 2,
                stride: ratio,
                weight_t: vec![0.0; ratio * 2 * (dim / 2) * dim],
                bias: vec![0.0; dim / 2],
            };
            dec_stages.push((up, res(dim / 2)));
            dim /= 2;
        }
        let dec = DecoderSeanetWeights {
            init: conv(cfg.dimension, nf << cfg.ratios.len(), cfg.kernel_size, 1),
            stages: dec_stages,
            final_conv: conv(nf, 1, cfg.last_kernel_size, 1),
        };
        (enc, dec)
    }

    #[test]
    fn env_parse_default_off() {
        assert!(!parse_mimi_gpu_env(None));
        assert!(!parse_mimi_gpu_env(Some("0")));
        assert!(!parse_mimi_gpu_env(Some("")));
        assert!(parse_mimi_gpu_env(Some("1")));
        assert!(parse_mimi_gpu_env(Some(" true ")));
    }

    #[test]
    fn accum_mode_mirrors_cpu_dispatch() {
        // Microkernel: out_c>=4, out_t>=8.
        assert_eq!(AccumMode::for_shape(64, 1920), AccumMode::SeqBiasFirst);
        assert_eq!(AccumMode::for_shape(128, 480), AccumMode::SeqBiasFirst);
        // Dot-GEMM: out_c>=8, out_t<8 (encoder final, decoder init).
        assert_eq!(AccumMode::for_shape(512, 2), AccumMode::Dot8BiasLast);
        assert_eq!(AccumMode::for_shape(1024, 2), AccumMode::Dot8BiasLast);
        // Direct: out_c<8 (decoder final 64->1).
        assert_eq!(AccumMode::for_shape(1, 1920), AccumMode::SeqBiasFirst);
    }

    #[test]
    fn encoder_plan_v0_1_shapes() {
        let cfg = MimiConfig::v0_1(8);
        let (enc, _dec) = v0_1_weights();
        let plan = SeanetPlan::encoder(&enc, &cfg).unwrap();
        assert_eq!(plan.direction, SeanetDirection::Encode);
        assert_eq!(plan.input_elems, 1920);
        assert_eq!(plan.output_elems, 512 * 2);
        // init + 4*(elu,conv1,elu,conv2,add,elu,down) + elu+final
        assert_eq!(plan.launch_count(), 31);
        assert_eq!(plan.convs.len(), 1 + 4 * 3 + 1);
        assert!(plan.convtrs.is_empty());
        // Time progression through down convs: 1920->480->96->16->2.
        let downs: Vec<(usize, usize)> = plan
            .convs
            .iter()
            .filter(|c| c.name.ends_with(".down"))
            .map(|c| (c.in_t, c.out_t))
            .collect();
        assert_eq!(downs, vec![(1920, 480), (480, 96), (96, 16), (16, 2)]);
        // Dot8-mode convs: last down (1024x2) + final (512x2).
        let dot8: Vec<&str> = plan
            .convs
            .iter()
            .filter(|c| c.mode == AccumMode::Dot8BiasLast)
            .map(|c| c.name.as_str())
            .collect();
        assert_eq!(dot8, vec!["enc.stage3.down", "enc.final"]);
        assert_eq!(plan.state_elems, 10_502);
        assert_eq!(plan.buffer_elems[2], 64 * 1920);
        assert!(
            plan.macs > 150_000_000 && plan.macs < 190_000_000,
            "{}",
            plan.macs
        );
        // Weight offsets are contiguous and cover the buffer.
        let mut expect = 0;
        for c in &plan.convs {
            assert_eq!(c.weight_offset, expect);
            expect += c.out_c * c.in_c * c.kernel;
            assert_eq!(c.bias_offset, expect);
            expect += c.out_c;
        }
        assert_eq!(expect, plan.weights.len());
        // No op reads and writes the same work buffer (ELU/add
        // in-place excepted by design).
        for op in &plan.ops {
            if let SeanetOp::Conv { src, dst, .. } | SeanetOp::ConvTr { src, dst, .. } = op {
                assert_ne!(src, dst);
            }
        }
    }

    #[test]
    fn decoder_plan_v0_1_shapes() {
        let cfg = MimiConfig::v0_1(8);
        let (_enc, dec) = v0_1_weights();
        let plan = SeanetPlan::decoder(&dec, &cfg).unwrap();
        assert_eq!(plan.input_elems, 512 * 2);
        assert_eq!(plan.output_elems, 1920);
        assert_eq!(plan.launch_count(), 31);
        assert_eq!(plan.convtrs.len(), 4);
        // Up stages: 2->16->96->480->1920, overlap = stride.
        let ups: Vec<(usize, usize, usize)> = plan
            .convtrs
            .iter()
            .map(|c| (c.in_t, c.emit_t, c.overlap_t))
            .collect();
        assert_eq!(
            ups,
            vec![(2, 16, 8), (16, 96, 6), (96, 480, 5), (480, 1920, 4)]
        );
        // Decoder init is dot8; final (out_c=1) is sequential.
        assert_eq!(plan.convs[0].name, "dec.init");
        assert_eq!(plan.convs[0].mode, AccumMode::Dot8BiasLast);
        let last = plan.convs.last().unwrap();
        assert_eq!(last.name, "dec.final");
        assert_eq!(last.mode, AccumMode::SeqBiasFirst);
        assert_eq!(plan.state_elems, 11_648);
        assert!(
            plan.macs > 140_000_000 && plan.macs < 190_000_000,
            "{}",
            plan.macs
        );
    }

    #[test]
    fn plan_rejects_shape_mismatch() {
        let cfg = MimiConfig::v0_1(8);
        let (mut enc, _dec) = v0_1_weights();
        enc.init.out_c = 32;
        enc.init.weight = vec![0.0; 32 * 7];
        enc.init.bias = vec![0.0; 32];
        assert!(SeanetPlan::encoder(&enc, &cfg).is_err());
    }

    #[test]
    fn kernel_source_contract() {
        for entry in ["mimi_conv1d", "mimi_convtr1d", "mimi_elu", "mimi_add"] {
            assert!(
                MIMI_CU.contains(&format!("__global__ void {entry}(")),
                "{entry}"
            );
        }
        // Accumulation-order contract is in the source, not implied.
        assert!(MIMI_CU.contains("fmaf(wrow[kk], x, acc)"));
        assert!(MIMI_CU.contains("state_out[idx]"));
        assert!(MIMI_CU.contains("__fsub_rn(state_in[oc * overlap_t + s], bias[oc])"));
        assert_eq!(MIMI_CU.matches('{').count(), MIMI_CU.matches('}').count());
    }

    #[test]
    fn tiny_config_plan_from_real_export() {
        // End-to-end export -> plan on synthetic tiny weights.
        let cfg = MimiConfig::tiny();
        let (enc, dec) = moshi_mimi::Mimi::synthetic(cfg.clone(), 3).split();
        let (enc_w, _tail) = enc.into_hybrid();
        let (dec_w, _head) = dec.into_hybrid();
        let ep = SeanetPlan::encoder(&enc_w, &cfg).unwrap();
        let dp = SeanetPlan::decoder(&dec_w, &cfg).unwrap();
        assert_eq!(ep.output_elems, cfg.dimension * 2);
        assert_eq!(dp.output_elems, FRAME_SAMPLES);
        assert_eq!(ep.launch_count(), 31);
        assert_eq!(dp.launch_count(), 31);
    }
    /// CPU transcription of the MIMI_CU kernel semantics executing
    /// a SeanetPlan: validates plan op order, buffer rotation,
    /// state offsets/history/overlap formulas, and accumulation
    /// modes against the real CPU SEANet before any GPU run.
    /// ELU uses Rust exp here (GPU expf is the known ~1ulp risk),
    /// so results must be bitwise identical.
    struct PlanCpu {
        plan: SeanetPlan,
        state: [Vec<f32>; 2],
        parity: usize,
        has_prev: bool,
    }

    impl PlanCpu {
        fn new(plan: SeanetPlan) -> Self {
            let n = plan.state_elems.max(1);
            Self {
                plan,
                state: [vec![0.0; n], vec![0.0; n]],
                parity: 0,
                has_prev: false,
            }
        }

        fn run(&mut self, input: &[f32]) -> Vec<f32> {
            let plan = &self.plan;
            let mut bufs: Vec<Vec<f32>> = plan.buffer_elems.iter().map(|&n| vec![0.0; n]).collect();
            bufs[0].copy_from_slice(input);
            let (sin, sout) = if self.parity == 0 {
                let (a, b) = self.state.split_at_mut(1);
                (&a[0], &mut b[0])
            } else {
                let (a, b) = self.state.split_at_mut(1);
                (&b[0], &mut a[0])
            };
            for op in &plan.ops {
                match *op {
                    SeanetOp::Elu { src, dst, n } => {
                        for i in 0..n {
                            let x = bufs[src][i];
                            bufs[dst][i] = if x < 0.0 { x.exp() - 1.0 } else { x };
                        }
                    }
                    SeanetOp::Add {
                        skip,
                        branch,
                        dst,
                        n,
                    } => {
                        for i in 0..n {
                            bufs[dst][i] = bufs[skip][i] + bufs[branch][i];
                        }
                    }
                    SeanetOp::Conv { conv, src, dst } => {
                        let c = &plan.convs[conv];
                        let hist = c.kernel - c.stride;
                        let inp = bufs[src].clone();
                        // Fused history update (kernel formula).
                        for ic in 0..c.in_c {
                            for h in 0..hist {
                                let cc = c.in_t + h;
                                sout[c.state_offset + ic * hist + h] = if cc < hist {
                                    sin[c.state_offset + ic * hist + cc]
                                } else {
                                    inp[ic * c.in_t + (cc - hist)]
                                };
                            }
                        }
                        let w = &plan.weights[c.weight_offset..];
                        let bias = &plan.weights[c.bias_offset..];
                        for oc in 0..c.out_c {
                            for t in 0..c.out_t {
                                let patch = c.in_c * c.kernel;
                                let mut xs = Vec::with_capacity(patch);
                                for ic in 0..c.in_c {
                                    for kk in 0..c.kernel {
                                        let pos = t as isize * c.stride as isize + kk as isize
                                            - hist as isize;
                                        xs.push(if pos < 0 {
                                            sin[c.state_offset
                                                + ic * hist
                                                + (pos + hist as isize) as usize]
                                        } else {
                                            inp[ic * c.in_t + pos as usize]
                                        });
                                    }
                                }
                                let wrow = &w[oc * patch..(oc + 1) * patch];
                                bufs[dst][oc * c.out_t + t] = match c.mode {
                                    AccumMode::SeqBiasFirst => {
                                        let mut acc = bias[oc];
                                        for k in 0..patch {
                                            acc = wrow[k].mul_add(xs[k], acc);
                                        }
                                        acc
                                    }
                                    AccumMode::Dot8BiasLast => {
                                        let main_end = patch - patch % 8;
                                        let mut a = [0.0f32; 8];
                                        for k in 0..main_end {
                                            a[k % 8] = wrow[k].mul_add(xs[k], a[k % 8]);
                                        }
                                        let mut sum = ((a[0] + a[1]) + (a[2] + a[3]))
                                            + ((a[4] + a[5]) + (a[6] + a[7]));
                                        for k in main_end..patch {
                                            sum = wrow[k].mul_add(xs[k], sum);
                                        }
                                        sum + bias[oc]
                                    }
                                };
                            }
                        }
                    }
                    SeanetOp::ConvTr { conv, src, dst } => {
                        let c = &plan.convtrs[conv];
                        let inp = bufs[src].clone();
                        let w = &plan.weights[c.weight_offset..];
                        let bias = &plan.weights[c.bias_offset..];
                        let total_t = c.emit_t + c.overlap_t;
                        for oc in 0..c.out_c {
                            for s in 0..total_t {
                                let (r, tp) = (s % c.stride, s / c.stride);
                                let mut acc = bias[oc];
                                for ic in 0..c.in_c {
                                    let mut kk = r;
                                    while kk < c.kernel {
                                        let ti = tp as isize - ((kk - r) / c.stride) as isize;
                                        let x = if ti >= 0 && (ti as usize) < c.in_t {
                                            inp[ic * c.in_t + ti as usize]
                                        } else {
                                            0.0
                                        };
                                        let ww = w[(kk * c.out_c + oc) * c.in_c + ic];
                                        acc = ww.mul_add(x, acc);
                                        kk += c.stride;
                                    }
                                }
                                if s < c.emit_t {
                                    let mut v = acc;
                                    if self.has_prev && s < c.overlap_t {
                                        v = acc
                                            + (sin[c.state_offset + oc * c.overlap_t + s]
                                                - bias[oc]);
                                    }
                                    bufs[dst][oc * c.emit_t + s] = v;
                                } else {
                                    sout[c.state_offset + oc * c.overlap_t + (s - c.emit_t)] = acc;
                                }
                            }
                        }
                    }
                }
            }
            self.parity ^= 1;
            self.has_prev = true;
            bufs[1][..plan.output_elems].to_vec()
        }
    }

    #[test]
    fn plan_cpu_transcription_matches_cpu_seanet_bitwise() {
        let cfg = MimiConfig::tiny();
        let (mut cpu_enc, mut cpu_dec) = moshi_mimi::Mimi::synthetic(cfg.clone(), 11).split();
        let (enc_half, dec_half) = moshi_mimi::Mimi::synthetic(cfg.clone(), 11).split();
        let (enc_w, _tail) = enc_half.into_hybrid();
        let (dec_w, _head) = dec_half.into_hybrid();
        let mut gpu_enc = PlanCpu::new(SeanetPlan::encoder(&enc_w, &cfg).unwrap());
        let mut gpu_dec = PlanCpu::new(SeanetPlan::decoder(&dec_w, &cfg).unwrap());
        for frame in 0..5 {
            let pcm: Vec<f32> = (0..FRAME_SAMPLES)
                .map(|i| {
                    let t = (frame * FRAME_SAMPLES + i) as f32 / 24_000.0;
                    0.3 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
                        + 0.1 * (2.0 * std::f32::consts::PI * 1234.0 * t).cos()
                })
                .collect();
            let want = cpu_enc.encode_seanet_frame(&pcm);
            let got = gpu_enc.run(&pcm);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "encoder latent frame {frame} must be bitwise"
            );
            let want_pcm = cpu_dec.decode_seanet_frame(&want);
            let got_pcm = gpu_dec.run(&want);
            assert_eq!(
                got_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want_pcm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "decoder pcm frame {frame} must be bitwise"
            );
        }
    }
}
