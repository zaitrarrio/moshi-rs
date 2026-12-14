//! Hand-written WGSL compute kernels for Moshi decode (batch = 1).
//!
//! Design notes / attribution:
//! - The fused-dequant matvec shape (quantized weights stay packed in a
//!   storage buffer, dequantized in-register inside the matvec, one
//!   workgroup per output row, activations f32, no shader-f16 requirement)
//!   follows the pattern proven by sts-web (idle-intelligence/sts-web, MIT),
//!   whose Q4_K WGSL matvec + subgroup variant + single-command-buffer
//!   depth engine are evaluated in `moshi-spike/STS-WEB-EVAL.md`. The WGSL
//!   here is written fresh for moshi-rs against the moshi-core quant
//!   contract; no sts-web source is copied.
//! - The one-shader-per-fused-op, flat-buffer, params-in-uniform layout and
//!   the RMSNorm workgroup reduction are adapted from the user's
//!   chatterbox-rs `shaders.rs` (same author). Unlike chatterbox's generic
//!   matmul/elementwise set, every kernel here is dispatch-shaped for
//!   single-token Moshi decode: matvec (not matmul), single-query
//!   attention over a KV ring, multi-stream embedding sum.
//! - No Burn/Candle/CubeCL anywhere: raw wgpu + these strings.
//!
//! Quant contract (shared with moshi-core, ggml layouts):
//! - Q8_0: block = 32 weights, `f16 scale + 32 x i8` = 34 bytes/block.
//! - Q4_K: superblock = 256 weights,
//!   `d f16, dmin f16, scales[12] u8, qs[128] u8` = 144 bytes/superblock.
//!   Sub-block `j` (0..8, 32 weights each) has 6-bit scale/min packed in
//!   `scales` exactly as ggml's `get_scale_min_k4`; weight `e` of the
//!   superblock lives in `qs[(e/64)*32 + (e%32)]`, low nibble for
//!   `e%64 < 32`, high nibble otherwise, and dequantizes to
//!   `d*scale_j*nibble - dmin*min_j`.
//!
//! Packed weight buffers are bound as `array<u32>` (WebGPU storage buffers
//! have no u8 type); kernels extract bytes by shifting. Activations and
//! outputs are f32. Every shader is validated headlessly with naga in the
//! unit tests at the bottom of this module — that proves parse + type /
//! uniformity validity, NOT correctness on hardware (this VM has no GPU).

/// One kernel's source + entry point, for pipeline creation and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelShader {
    /// Stable kernel name (also the pipeline label).
    pub name: &'static str,
    /// WGSL entry-point function name.
    pub entry_point: &'static str,
    /// Full WGSL source.
    pub source: &'static str,
    /// True if the shader needs the wgpu `SUBGROUP` feature
    /// (`enable subgroups;`). Only select it when the adapter exposes it.
    pub requires_subgroups: bool,
}

/// Q8_0 block: weights per block.
pub const Q8_0_BLOCK_WEIGHTS: u32 = 32;
/// Q8_0 block: packed bytes (2-byte f16 scale + 32 i8).
pub const Q8_0_BLOCK_BYTES: u32 = 34;
/// Q4_K superblock: weights per superblock.
pub const Q4_K_SUPERBLOCK_WEIGHTS: u32 = 256;
/// Q4_K superblock: packed bytes (2 + 2 + 12 + 128).
pub const Q4_K_SUPERBLOCK_BYTES: u32 = 144;
/// Q4_K sub-blocks per superblock (32 weights each).
pub const Q4_K_SUBBLOCKS: u32 = 8;

/// Packed bytes for one Q8_0 weight row of `in_dim` weights.
/// `in_dim` must be a multiple of 32.
pub const fn q8_0_row_bytes(in_dim: u32) -> u32 {
    (in_dim / Q8_0_BLOCK_WEIGHTS) * Q8_0_BLOCK_BYTES
}

/// Packed bytes for one Q4_K weight row of `in_dim` weights.
/// `in_dim` must be a multiple of 256.
pub const fn q4_k_row_bytes(in_dim: u32) -> u32 {
    (in_dim / Q4_K_SUPERBLOCK_WEIGHTS) * Q4_K_SUPERBLOCK_BYTES
}

// ---------------------------------------------------------------------------
// 1. Fused Q4_K dequant + matvec (decode, batch = 1)
// ---------------------------------------------------------------------------

/// `y[row] = sum_k dequant(W[row, k]) * x[k]`, W packed Q4_K.
///
/// Bind group 0:
/// - binding 0: `weights: array<u32>` — packed Q4_K bytes, row-major,
///   `out_dim` rows of `row_bytes` bytes each (see [`q4_k_row_bytes`]).
/// - binding 1: `x: array<f32>` — input vector, `in_dim` elements.
/// - binding 2: `y: array<f32>` (read_write) — output, `out_dim` elements.
/// - binding 3: `params: { out_dim, in_dim, row_bytes, x_off, y_off, .. }` uniform
///   (element offsets into `x`/`y`; offsets live in params, not bind-group
///   buffer offsets, because storage binding offsets must be 256B-aligned
///   under default WebGPU limits — too coarse for token/logit slots).
///
/// Dispatch: one workgroup (128 threads) per output row —
/// `geometry::matvec_workgroups(out_dim)`. Each thread owns whole 32-weight
/// sub-blocks (`in_dim/32` of them; 128 for temporal d=4096, 512 for
/// ff=16384, 32 for depth d=1024) striding by 128, then a shared-memory
/// tree reduction. `in_dim` must be a multiple of 256.
pub const DEQUANT_MATVEC_Q4_K_WGSL: &str = r#"
struct Params { out_dim: u32, in_dim: u32, row_bytes: u32, x_off: u32, y_off: u32, _pad0: u32, _pad1: u32, _pad2: u32 };

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 128>;

fn load_byte(byte_offset: u32) -> u32 {
    let word = weights[byte_offset / 4u];
    return (word >> ((byte_offset % 4u) * 8u)) & 0xffu;
}

// Manual f16 decode: unpack2x16float would require the shader-f16
// capability in naga/wgpu, which we deliberately do not require.
fn load_f16(byte_offset: u32) -> f32 {
    let bits = load_byte(byte_offset) | (load_byte(byte_offset + 1u) << 8u);
    let sign = select(1.0, -1.0, (bits >> 15u) != 0u);
    let exp = (bits >> 10u) & 0x1fu;
    let mant = bits & 0x3ffu;
    if (exp == 0u) {
        return sign * f32(mant) * 5.9604645e-8; // subnormal: mant * 2^-24
    }
    if (exp == 31u) {
        return sign * 1.0e30; // inf/nan clamp; quant scales are never inf
    }
    return sign * ldexp(1.0 + f32(mant) / 1024.0, i32(exp) - 15);
}

// ggml get_scale_min_k4: 6-bit scale/min for sub-block j (0..8).
fn scale_min(sb: u32, j: u32) -> vec2<u32> {
    let s = sb + 4u; // scales[12] starts after d + dmin
    if (j < 4u) {
        return vec2<u32>(load_byte(s + j) & 63u, load_byte(s + j + 4u) & 63u);
    }
    let sc = (load_byte(s + j + 4u) & 0xfu) | ((load_byte(s + j - 4u) >> 6u) << 4u);
    let mn = (load_byte(s + j + 4u) >> 4u) | ((load_byte(s + j) >> 6u) << 4u);
    return vec2<u32>(sc, mn);
}

@compute @workgroup_size(128)
fn dequant_matvec_q4_k(@builtin(workgroup_id) wg: vec3<u32>,
                       @builtin(local_invocation_id) li: vec3<u32>) {
    let row = wg.x;
    if (row >= p.out_dim) { return; }
    let row_base = row * p.row_bytes;
    let subblocks = p.in_dim / 32u;
    var acc: f32 = 0.0;
    for (var s = li.x; s < subblocks; s = s + 128u) {
        let sb = row_base + (s / 8u) * 144u;   // superblock byte offset
        let j = s % 8u;                        // sub-block within superblock
        let d = load_f16(sb);
        let dmin = load_f16(sb + 2u);
        let sm = scale_min(sb, j);
        let d1 = d * f32(sm.x);
        let m1 = dmin * f32(sm.y);
        // qs layout: byte (j/2)*32 + l, low nibble if j even, high if odd.
        let qs_base = sb + 16u + (j / 2u) * 32u;
        let x_base = p.x_off + s * 32u;
        for (var l = 0u; l < 32u; l = l + 1u) {
            let byte = load_byte(qs_base + l);
            var nib = byte & 0xfu;
            if ((j & 1u) == 1u) { nib = byte >> 4u; }
            acc = acc + (d1 * f32(nib) - m1) * x[x_base + l];
        }
    }
    partial[li.x] = acc;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
        if (li.x < stride) { partial[li.x] = partial[li.x] + partial[li.x + stride]; }
        workgroupBarrier();
    }
    if (li.x == 0u) { y[p.y_off + row] = partial[0]; }
}
"#;

/// Subgroup variant of [`DEQUANT_MATVEC_Q4_K_WGSL`]: same bindings, params
/// and dispatch, but the per-row reduction uses `subgroupAdd` first (the
/// sts-web lesson: subgroup matvec where the adapter exposes it), leaving
/// only `128 / subgroup_size` partials for the shared-memory finish.
///
/// GUARDED: subgroup ops — only create this pipeline when
/// the adapter reports wgpu `Features::SUBGROUP` (request it in
/// `required_features`); otherwise use the base kernel. Naga-validated in
/// tests with `Capabilities::SUBGROUP`; not hardware-tested in this VM.
pub const DEQUANT_MATVEC_Q4_K_SUBGROUP_WGSL: &str = r#"
// NOTE: no `enable subgroups;` line — naga 30's WGSL frontend does not
// implement that directive yet (wgpu#5555), and wgpu-native accepts
// subgroup ops without it. Browser WebGPU requires the directive; the
// device layer prepends it on wasm32 (see device::make_pipeline).

struct Params { out_dim: u32, in_dim: u32, row_bytes: u32, x_off: u32, y_off: u32, _pad0: u32, _pad1: u32, _pad2: u32 };

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 128>;

fn load_byte(byte_offset: u32) -> u32 {
    let word = weights[byte_offset / 4u];
    return (word >> ((byte_offset % 4u) * 8u)) & 0xffu;
}

// Manual f16 decode: unpack2x16float would require the shader-f16
// capability in naga/wgpu, which we deliberately do not require.
fn load_f16(byte_offset: u32) -> f32 {
    let bits = load_byte(byte_offset) | (load_byte(byte_offset + 1u) << 8u);
    let sign = select(1.0, -1.0, (bits >> 15u) != 0u);
    let exp = (bits >> 10u) & 0x1fu;
    let mant = bits & 0x3ffu;
    if (exp == 0u) {
        return sign * f32(mant) * 5.9604645e-8; // subnormal: mant * 2^-24
    }
    if (exp == 31u) {
        return sign * 1.0e30; // inf/nan clamp; quant scales are never inf
    }
    return sign * ldexp(1.0 + f32(mant) / 1024.0, i32(exp) - 15);
}

fn scale_min(sb: u32, j: u32) -> vec2<u32> {
    let s = sb + 4u;
    if (j < 4u) {
        return vec2<u32>(load_byte(s + j) & 63u, load_byte(s + j + 4u) & 63u);
    }
    let sc = (load_byte(s + j + 4u) & 0xfu) | ((load_byte(s + j - 4u) >> 6u) << 4u);
    let mn = (load_byte(s + j + 4u) >> 4u) | ((load_byte(s + j) >> 6u) << 4u);
    return vec2<u32>(sc, mn);
}

@compute @workgroup_size(128)
fn dequant_matvec_q4_k_subgroup(@builtin(workgroup_id) wg: vec3<u32>,
                                @builtin(local_invocation_id) li: vec3<u32>,
                                @builtin(subgroup_invocation_id) sgi: u32,
                                @builtin(subgroup_size) sgs: u32) {
    let row = wg.x;
    if (row >= p.out_dim) { return; }
    let row_base = row * p.row_bytes;
    let subblocks = p.in_dim / 32u;
    var acc: f32 = 0.0;
    for (var s = li.x; s < subblocks; s = s + 128u) {
        let sb = row_base + (s / 8u) * 144u;
        let j = s % 8u;
        let d = load_f16(sb);
        let dmin = load_f16(sb + 2u);
        let sm = scale_min(sb, j);
        let d1 = d * f32(sm.x);
        let m1 = dmin * f32(sm.y);
        let qs_base = sb + 16u + (j / 2u) * 32u;
        let x_base = p.x_off + s * 32u;
        for (var l = 0u; l < 32u; l = l + 1u) {
            let byte = load_byte(qs_base + l);
            var nib = byte & 0xfu;
            if ((j & 1u) == 1u) { nib = byte >> 4u; }
            acc = acc + (d1 * f32(nib) - m1) * x[x_base + l];
        }
    }
    let sg_sum = subgroupAdd(acc);
    if (sgi == 0u) { partial[li.x / sgs] = sg_sum; }
    workgroupBarrier();
    if (li.x == 0u) {
        var total: f32 = 0.0;
        for (var i = 0u; i < 128u / sgs; i = i + 1u) {
            total = total + partial[i];
        }
        y[p.y_off + row] = total;
    }
}
"#;

// ---------------------------------------------------------------------------
// 2. Fused Q8_0 dequant + matvec (decode, batch = 1)
// ---------------------------------------------------------------------------

/// `y[row] = sum_k dequant(W[row, k]) * x[k]`, W packed Q8_0.
///
/// Bind group 0: same layout as [`DEQUANT_MATVEC_Q4_K_WGSL`]
/// (0 = packed weights `array<u32>`, 1 = `x`, 2 = `y`,
/// 3 = `{ out_dim, in_dim, row_bytes, x_off, y_off, .. }` uniform; `row_bytes` from
/// [`q8_0_row_bytes`]).
///
/// Dispatch: one workgroup (128 threads) per output row. Each thread owns
/// whole 32-weight blocks striding by 128 (128 blocks for d=4096 — one per
/// thread; 512 for ff=16384; 32 for depth d=1024), then a shared-memory
/// tree reduction. `in_dim` must be a multiple of 32.
pub const DEQUANT_MATVEC_Q8_0_WGSL: &str = r#"
struct Params { out_dim: u32, in_dim: u32, row_bytes: u32, x_off: u32, y_off: u32, _pad0: u32, _pad1: u32, _pad2: u32 };

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 128>;

fn load_byte(byte_offset: u32) -> u32 {
    let word = weights[byte_offset / 4u];
    return (word >> ((byte_offset % 4u) * 8u)) & 0xffu;
}

// Manual f16 decode: unpack2x16float would require the shader-f16
// capability in naga/wgpu, which we deliberately do not require.
fn load_f16(byte_offset: u32) -> f32 {
    let bits = load_byte(byte_offset) | (load_byte(byte_offset + 1u) << 8u);
    let sign = select(1.0, -1.0, (bits >> 15u) != 0u);
    let exp = (bits >> 10u) & 0x1fu;
    let mant = bits & 0x3ffu;
    if (exp == 0u) {
        return sign * f32(mant) * 5.9604645e-8; // subnormal: mant * 2^-24
    }
    if (exp == 31u) {
        return sign * 1.0e30; // inf/nan clamp; quant scales are never inf
    }
    return sign * ldexp(1.0 + f32(mant) / 1024.0, i32(exp) - 15);
}

@compute @workgroup_size(128)
fn dequant_matvec_q8_0(@builtin(workgroup_id) wg: vec3<u32>,
                       @builtin(local_invocation_id) li: vec3<u32>) {
    let row = wg.x;
    if (row >= p.out_dim) { return; }
    let row_base = row * p.row_bytes;
    let blocks = p.in_dim / 32u;
    var acc: f32 = 0.0;
    for (var b = li.x; b < blocks; b = b + 128u) {
        let blk = row_base + b * 34u;
        let scale = load_f16(blk);
        let qs_base = blk + 2u;
        let x_base = p.x_off + b * 32u;
        for (var l = 0u; l < 32u; l = l + 1u) {
            var q = i32(load_byte(qs_base + l));
            if (q >= 128) { q = q - 256; }
            acc = acc + scale * f32(q) * x[x_base + l];
        }
    }
    partial[li.x] = acc;
    workgroupBarrier();
    for (var stride = 64u; stride > 0u; stride = stride >> 1u) {
        if (li.x < stride) { partial[li.x] = partial[li.x] + partial[li.x + stride]; }
        workgroupBarrier();
    }
    if (li.x == 0u) { y[p.y_off + row] = partial[0]; }
}
"#;

// ---------------------------------------------------------------------------
// 3. RMSNorm
// ---------------------------------------------------------------------------

/// `y[r, i] = x[r, i] / sqrt(mean(x[r]^2) + eps) * gamma[i]`.
///
/// Bind group 0:
/// - binding 0: `x: array<f32>` — `rows * dim`.
/// - binding 1: `gamma: array<f32>` — `dim`.
/// - binding 2: `y: array<f32>` (read_write) — `rows * dim` (may alias
///   `x`'s buffer only via a separate binding of the same buffer; WebGPU
///   forbids read+read_write aliasing in one dispatch, so use distinct
///   buffers or an in-place variant later).
/// - binding 3: `params: { rows, dim, eps, _pad, x_off, y_off, .. }` uniform.
///
/// Dispatch: one workgroup (256 threads) per row —
/// `geometry::rms_norm_workgroups(rows)`. Decode uses rows = 1, dim = 4096
/// (temporal) or 1024 (depth). Adapted from chatterbox-rs `RMSNORM_WGSL`.
pub const RMS_NORM_WGSL: &str = r#"
struct Params { rows: u32, dim: u32, eps: f32, _pad: u32, x_off: u32, y_off: u32, _pad1: u32, _pad2: u32 };

@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> gamma: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

var<workgroup> partial: array<f32, 256>;

@compute @workgroup_size(256)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>,
            @builtin(local_invocation_id) li: vec3<u32>) {
    let row = wg.x;
    if (row >= p.rows) { return; }
    var sum: f32 = 0.0;
    for (var i = li.x; i < p.dim; i = i + 256u) {
        let v = x[p.x_off + row * p.dim + i];
        sum = sum + v * v;
    }
    partial[li.x] = sum;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li.x < s) { partial[li.x] = partial[li.x] + partial[li.x + s]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(partial[0] / f32(p.dim) + p.eps);
    for (var i = li.x; i < p.dim; i = i + 256u) {
        y[p.y_off + row * p.dim + i] = x[p.x_off + row * p.dim + i] * inv * gamma[i];
    }
}
"#;

// ---------------------------------------------------------------------------
// 4. RoPE (in-place Q/K rotation)
// ---------------------------------------------------------------------------

/// In-place rotary embedding over `[num_heads, head_dim]`, interleaved
/// pairs `(2i, 2i+1)` rotated by `position * theta^(-2i/head_dim)`
/// (the original LLaMA / Kyutai convention; if a checkpoint was trained
/// with half-split / NeoX pairing, this kernel must not be used as-is).
///
/// Bind group 0:
/// - binding 0: `x: array<f32>` (read_write) — `num_heads * head_dim`,
///   rotated in place. Dispatch once for Q and once for K (or once over a
///   concatenated Q+K buffer with `num_heads` = q_heads + kv_heads).
/// - binding 1: `params: { num_heads, head_dim, position, theta, x_off, .. }`
///   uniform (`position` = absolute sequence position of this token;
///   for the depth transformer it is the codebook step index).
///
/// Dispatch: `geometry::rope_workgroups(num_heads, head_dim)` —
/// one thread per pair, 256 threads/workgroup. `head_dim` must be even.
pub const ROPE_APPLY_WGSL: &str = r#"
struct Params { num_heads: u32, head_dim: u32, position: u32, theta: f32, x_off: u32, _pad0: u32, _pad1: u32, _pad2: u32 };

@group(0) @binding(0) var<storage, read_write> x: array<f32>;
@group(0) @binding(1) var<uniform> p: Params;

@compute @workgroup_size(256)
fn rope_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pairs_per_head = p.head_dim / 2u;
    let total = p.num_heads * pairs_per_head;
    if (gid.x >= total) { return; }
    let head = gid.x / pairs_per_head;
    let i = gid.x % pairs_per_head;
    let freq = pow(p.theta, -2.0 * f32(i) / f32(p.head_dim));
    let angle = f32(p.position) * freq;
    let c = cos(angle);
    let s = sin(angle);
    let base = p.x_off + head * p.head_dim + 2u * i;
    let x0 = x[base];
    let x1 = x[base + 1u];
    x[base] = x0 * c - x1 * s;
    x[base + 1u] = x0 * s + x1 * c;
}
"#;

// ---------------------------------------------------------------------------
// 5. Single-query decode attention over a KV ring buffer
// ---------------------------------------------------------------------------

/// One query token attending over the KV ring (online softmax).
///
/// Bind group 0:
/// - binding 0: `q: array<f32>` — `[num_heads, head_dim]`.
/// - binding 1: `k_cache: array<f32>` — `[num_heads, capacity, head_dim]`
///   ring; logical position `t` (0 = oldest valid) is stored at ring slot
///   `(start_pos + t) % capacity`.
/// - binding 2: `v_cache: array<f32>` — same layout as `k_cache`.
/// - binding 3: `out: array<f32>` (read_write) — `[num_heads, head_dim]`.
/// - binding 4: `params: { num_heads, head_dim, capacity, seq_len,
///   start_pos, scale, q_off, out_off }` uniform. `seq_len` = number of
///   valid positions (<= capacity; Moshi temporal context up to 3000),
///   `scale` typically `1/sqrt(head_dim)`.
///
/// Dispatch: one workgroup (128 threads) per head —
/// `geometry::decode_attention_workgroups(num_heads)`. Each thread owns
/// `ceil(head_dim/128)` output elements (accumulator array caps
/// `head_dim` at 1024). Scores are reduced through shared memory per
/// position: correct and simple, but barrier-heavy at seq_len = 3000;
/// split-K / subgroup score reduction is the v0.2 optimization.
/// `seq_len = 0` writes zeros.
pub const DECODE_ATTENTION_WGSL: &str = r#"
struct Params {
    num_heads: u32, head_dim: u32, capacity: u32, seq_len: u32,
    start_pos: u32, scale: f32, q_off: u32, out_off: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read> v_cache: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> partial: array<f32, 128>;

@compute @workgroup_size(128)
fn decode_attention(@builtin(workgroup_id) wg: vec3<u32>,
                    @builtin(local_invocation_id) li: vec3<u32>) {
    let head = wg.x;
    if (head >= p.num_heads) { return; }
    let q_base = p.q_off + head * p.head_dim;
    let out_base = p.out_off + head * p.head_dim;
    if (p.seq_len == 0u) {
        for (var d = li.x; d < p.head_dim; d = d + 128u) {
            out[out_base + d] = 0.0;
        }
        return;
    }
    // Per-thread output accumulator: element li.x + 128*chunk.
    var acc: array<f32, 8>;
    for (var c = 0u; c < 8u; c = c + 1u) { acc[c] = 0.0; }
    var m: f32 = -1.0e30;  // running max score
    var l: f32 = 0.0;      // running softmax denominator
    let kv_head_base = head * p.capacity * p.head_dim;
    for (var t = 0u; t < p.seq_len; t = t + 1u) {
        let slot = (p.start_pos + t) % p.capacity;
        let kv_base = kv_head_base + slot * p.head_dim;
        var dot: f32 = 0.0;
        for (var d = li.x; d < p.head_dim; d = d + 128u) {
            dot = dot + q[q_base + d] * k_cache[kv_base + d];
        }
        partial[li.x] = dot * p.scale;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) {
            if (li.x < s) { partial[li.x] = partial[li.x] + partial[li.x + s]; }
            workgroupBarrier();
        }
        let score = partial[0];
        let m_new = max(m, score);
        let alpha = exp(m - m_new);
        let prob = exp(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        var chunk = 0u;
        for (var d = li.x; d < p.head_dim; d = d + 128u) {
            acc[chunk] = acc[chunk] * alpha + prob * v_cache[kv_base + d];
            chunk = chunk + 1u;
        }
        workgroupBarrier(); // partial[] reuse next iteration
    }
    let inv_l = 1.0 / l;
    var chunk = 0u;
    for (var d = li.x; d < p.head_dim; d = d + 128u) {
        out[out_base + d] = acc[chunk] * inv_l;
        chunk = chunk + 1u;
    }
}
"#;

// ---------------------------------------------------------------------------
// 6. SiLU-gated FFN multiply (SwiGLU)
// ---------------------------------------------------------------------------

/// `out[i] = silu(gate[i]) * up[i]` where `silu(v) = v / (1 + exp(-v))`.
///
/// Bind group 0:
/// - binding 0: `gate: array<f32>` — `n` (ff_dim; 16384 temporal).
/// - binding 1: `up: array<f32>` — `n`.
/// - binding 2: `out: array<f32>` (read_write) — `n`.
/// - binding 3: `params: { n, gate_off, up_off, out_off }` uniform
///   (element offsets; gate/up are usually one fused buffer).
///
/// Dispatch: `geometry::elementwise_workgroups(n)` (256 threads/workgroup).
/// Gate/up from one fused matvec output of `2*ff_dim`: bind the same
/// buffer twice and set `up_off = ff_dim` — no copy needed.
pub const SILU_MUL_WGSL: &str = r#"
struct Params { n: u32, gate_off: u32, up_off: u32, out_off: u32 };

@group(0) @binding(0) var<storage, read> gate: array<f32>;
@group(0) @binding(1) var<storage, read> up: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn silu_mul(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n) { return; }
    let g = gate[p.gate_off + gid.x];
    out[p.out_off + gid.x] = (g / (1.0 + exp(-g))) * up[p.up_off + gid.x];
}
"#;

// ---------------------------------------------------------------------------
// 7. Multi-stream embedding sum (the Moshi-specific kernel)
// ---------------------------------------------------------------------------

/// Sum of per-stream embedding rows -> temporal-transformer input.
/// Moshi's temporal input at each 80 ms frame is the sum of 17 stream
/// embeddings: 1 text + 8 user-audio codebooks + 8 own-audio codebooks
/// (delay pattern applied by the caller when choosing tokens). The depth
/// transformer reuses the same kernel with 2 streams (projected temporal
/// state + previous codebook token).
///
/// Two entry points, because the two call sites differ:
///
/// `embed_sum` (gathered rows — temporal path, host knows the tokens):
/// - binding 0: `rows: array<f32>` — `[num_streams, dim]` pre-gathered
///   embedding rows (zero row for a padded/delayed stream).
/// - binding 1: `out: array<f32>` (read_write) — `dim`.
/// - binding 2: `params: { dim, num_streams, out_off, _pad }` uniform.
///
/// Gather stays outside this kernel so embedding tables can be quantized
/// or split across buffers (the f32 text table alone is ~0.5 GB, far over
/// default WebGPU binding limits).
///
/// `embed_sum_gather` (table gather — depth path, token produced on GPU
/// by the previous step's argmax, so the host cannot gather):
/// - binding 3: `tables: array<f32>` — concatenated embedding tables.
/// - binding 4: `tokens: array<u32>` — `num_streams` token ids.
/// - binding 5: `stream_offsets: array<u32>` — `num_streams` element
///   offsets of each stream's table inside `tables`.
/// - bindings 1/2 as above. Token ids must be in-vocab for their table
///   (pad token = a real row, typically zeros).
///
/// Dispatch (both): `geometry::elementwise_workgroups(dim)`.
pub const EMBED_SUM_WGSL: &str = r#"
struct Params { dim: u32, num_streams: u32, out_off: u32, _pad0: u32 };

@group(0) @binding(0) var<storage, read> rows: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage, read> tables: array<f32>;
@group(0) @binding(4) var<storage, read> tokens: array<u32>;
@group(0) @binding(5) var<storage, read> stream_offsets: array<u32>;

@compute @workgroup_size(256)
fn embed_sum(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dim) { return; }
    var acc: f32 = 0.0;
    for (var s = 0u; s < p.num_streams; s = s + 1u) {
        acc = acc + rows[s * p.dim + gid.x];
    }
    out[p.out_off + gid.x] = acc;
}

@compute @workgroup_size(256)
fn embed_sum_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dim) { return; }
    var acc: f32 = 0.0;
    for (var s = 0u; s < p.num_streams; s = s + 1u) {
        let row = stream_offsets[s] + tokens[s] * p.dim;
        acc = acc + tables[row + gid.x];
    }
    out[p.out_off + gid.x] = acc;
}
"#;

// ---------------------------------------------------------------------------
// Extras beyond the required seven, needed for an honest depth plan:
// residual add and greedy argmax (GPU-side sampling keeps all 8 depth
// steps inside one command buffer — no readback between steps).
// ---------------------------------------------------------------------------

/// `out[i] = a[i] + b[i]` (residual stream add).
/// Bindings: 0 = a, 1 = b, 2 = out (read_write),
/// 3 = `{ n, a_off, b_off, out_off }` uniform (element offsets).
/// Dispatch: `geometry::elementwise_workgroups(n)`.
pub const RESIDUAL_ADD_WGSL: &str = r#"
struct Params { n: u32, a_off: u32, b_off: u32, out_off: u32 };

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn residual_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n) { return; }
    out[p.out_off + gid.x] = a[p.a_off + gid.x] + b[p.b_off + gid.x];
}
"#;

/// Greedy argmax over `logits[0..n]` -> `out_token[0]` (u32).
/// Ties resolve to the lowest index. Temperature/top-k sampling is a
/// later kernel; greedy is what the one-submit depth plan needs in v0.1.
///
/// Bind group 0:
/// - binding 0: `logits: array<f32>` — `n` (codebook vocab, 2048).
/// - binding 1: `out_token: array<u32>` (read_write) — token buffer;
///   `out_off` param selects the slot (step k writes slot k+1).
/// - binding 2: `params: { n, logits_off, out_off, _pad }` uniform
///   (`out_off` = token-buffer slot to write).
///
/// Dispatch: exactly 1 workgroup (256 threads).
pub const ARGMAX_WGSL: &str = r#"
struct Params { n: u32, logits_off: u32, out_off: u32, _pad0: u32 };

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_token: array<u32>;
@group(0) @binding(2) var<uniform> p: Params;

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;

@compute @workgroup_size(256)
fn argmax(@builtin(local_invocation_id) li: vec3<u32>) {
    var val: f32 = -1.0e30;
    var idx: u32 = 0u;
    for (var i = li.x; i < p.n; i = i + 256u) {
        if (logits[p.logits_off + i] > val) {
            val = logits[p.logits_off + i];
            idx = i;
        }
    }
    best_val[li.x] = val;
    best_idx[li.x] = idx;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (li.x < s && best_val[li.x + s] > best_val[li.x]) {
            best_val[li.x] = best_val[li.x + s];
            best_idx[li.x] = best_idx[li.x + s];
        }
        workgroupBarrier();
    }
    if (li.x == 0u) { out_token[p.out_off] = best_idx[0]; }
}
"#;

// ---------------------------------------------------------------------------
// Extras added for the v0.2 forward wiring: KV ring write and depth
// embed-add. Without these the one-submit frame cannot be encoded at
// all (the v0.1 depth plan had no way to populate the KV ring, and no
// way to add a GPU-produced token's embedding to the projected state).
// ---------------------------------------------------------------------------

/// Copy one position's K and V into the KV ring buffers:
/// `k_cache[head, slot, :] = qkv[k_off + head*head_dim ..]`, likewise V.
/// Cache layout matches [`DECODE_ATTENTION_WGSL`]:
/// `[num_heads, capacity, head_dim]`.
///
/// Bind group 0:
/// - binding 0: `qkv: array<f32>` — fused QKV output; K at element
///   offset `k_off` (= dim), V at `v_off` (= 2*dim).
/// - binding 1: `k_cache: array<f32>` (read_write).
/// - binding 2: `v_cache: array<f32>` (read_write).
/// - binding 3: `params: { dim, head_dim, capacity, slot, k_off, v_off,
///   .. }` uniform. `slot = position % capacity` (host-computed).
///
/// Dispatch: `geometry::elementwise_workgroups(dim)`.
pub const KV_WRITE_WGSL: &str = r#"
struct Params {
    dim: u32, head_dim: u32, capacity: u32, slot: u32,
    k_off: u32, v_off: u32, _pad0: u32, _pad1: u32,
};

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(2) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(256)
fn kv_write(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dim) { return; }
    let head = gid.x / p.head_dim;
    let d = gid.x % p.head_dim;
    let dst = head * p.capacity * p.head_dim + p.slot * p.head_dim + d;
    k_cache[dst] = qkv[p.k_off + gid.x];
    v_cache[dst] = qkv[p.v_off + gid.x];
}
"#;

/// Depth-slice input: `out[i] = proj[i] + table[token * dim + i]`, where
/// `token = tokens[token_index]` is read on GPU (the text token for
/// slice 0, the previous codebook token after that — both produced by
/// an earlier `argmax` dispatch in the same submission, so the host
/// never sees them between depth steps).
///
/// Bind group 0:
/// - binding 0: `proj: array<f32>` — `linear_in` output, `dim`.
/// - binding 1: `table: array<f32>` — `[in_vocab, dim]` embedding table.
/// - binding 2: `tokens: array<u32>` — frame token buffer
///   `[text, codebook0, ..]`; `token_index` selects the slot.
/// - binding 3: `out: array<f32>` (read_write) — `dim`.
/// - binding 4: `params: { dim, token_index, proj_off, out_off }` uniform.
///
/// Dispatch: `geometry::elementwise_workgroups(dim)`.
pub const EMBED_ADD_WGSL: &str = r#"
struct Params { dim: u32, token_index: u32, proj_off: u32, out_off: u32 };

@group(0) @binding(0) var<storage, read> proj: array<f32>;
@group(0) @binding(1) var<storage, read> table: array<f32>;
@group(0) @binding(2) var<storage, read> tokens: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

@compute @workgroup_size(256)
fn embed_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dim) { return; }
    let row = tokens[p.token_index] * p.dim;
    out[p.out_off + gid.x] = proj[p.proj_off + gid.x] + table[row + gid.x];
}
"#;

// ---------------------------------------------------------------------------
// v0.3 real-weights kernels: sharded Q8_0 embedding gather, f16 KV
// write/attention, GPU temperature/top-k/top-p sampling. All manual
// f16 encode/decode (no shader-f16 capability), same as the matvecs.
// ---------------------------------------------------------------------------

/// Q8_0 embedding gather-sum over a row-sharded table set (v0.3).
///
/// One logical table space = concatenation of per-stream tables
/// (`stream_offsets[s]` = first row of stream `s`), partitioned by
/// rows into up to 4 shard buffers so no storage binding exceeds the
/// binding cap (128 MiB default): stock temporal embeddings are
/// 64,785 rows x 4352 B = 281.9 MB Q8_0 -> 3 shards; the f32 layout
/// this replaces was a single ~1.06 GB buffer. Unused shard bindings
/// alias shard 0. `shard_end{0,1,2}` are cumulative global-row ends
/// of shards 0..2 (shard 3 runs to the total row count).
///
/// Also serves the depth embed-add (`num_streams = 1`,
/// `add_proj = 1`, `token_off` = slice index into the token buffer),
/// so depth slice-0's text table shards the same way if the cap is
/// ever below its 34.8 MB.
///
/// Bind group 0: 0..3 = shard tables `array<u32>` (packed Q8_0),
/// 4 = tokens `array<u32>`, 5 = stream_offsets `array<u32>` (rows),
/// 6 = proj `array<f32>`, 7 = out `array<f32>` (read_write),
/// 8 = params uniform `{ dim, num_streams, row_bytes, token_off,
/// shard_end0, shard_end1, shard_end2, add_proj, proj_off, out_off,
/// forced_token_plus1, _pad1 }`. 8 storage bindings = the WebGPU
/// default `max_storage_buffers_per_shader_stage`.
/// `forced_token_plus1 != 0` overrides the token read for every
/// stream with `forced_token_plus1 - 1`: the depformer forced-pad
/// warmup (slices 1.. embed audio pad during the first
/// acoustic-delay steps) without a host sync mid-frame.
///
/// Dispatch: `geometry::elementwise_workgroups(dim)`. Each thread
/// dequantizes element `gid.x` of every stream's row (block
/// `gid.x/32`); the shard branch is uniform across threads because
/// tokens are per-stream scalars.
pub const EMBED_GATHER_Q8_SHARDED_WGSL: &str = r#"
struct Params {
    dim: u32, num_streams: u32, row_bytes: u32, token_off: u32,
    shard_end0: u32, shard_end1: u32, shard_end2: u32, add_proj: u32,
    proj_off: u32, out_off: u32, forced_token_plus1: u32, _pad1: u32,
};

@group(0) @binding(0) var<storage, read> shard0: array<u32>;
@group(0) @binding(1) var<storage, read> shard1: array<u32>;
@group(0) @binding(2) var<storage, read> shard2: array<u32>;
@group(0) @binding(3) var<storage, read> shard3: array<u32>;
@group(0) @binding(4) var<storage, read> tokens: array<u32>;
@group(0) @binding(5) var<storage, read> stream_offsets: array<u32>;
@group(0) @binding(6) var<storage, read> proj: array<f32>;
@group(0) @binding(7) var<storage, read_write> out: array<f32>;
@group(0) @binding(8) var<uniform> p: Params;

fn byte0(o: u32) -> u32 { return (shard0[o / 4u] >> ((o % 4u) * 8u)) & 0xffu; }
fn byte1(o: u32) -> u32 { return (shard1[o / 4u] >> ((o % 4u) * 8u)) & 0xffu; }
fn byte2(o: u32) -> u32 { return (shard2[o / 4u] >> ((o % 4u) * 8u)) & 0xffu; }
fn byte3(o: u32) -> u32 { return (shard3[o / 4u] >> ((o % 4u) * 8u)) & 0xffu; }

fn f16_bits_to_f32(bits: u32) -> f32 {
    let sign = select(1.0, -1.0, (bits >> 15u) != 0u);
    let exp = (bits >> 10u) & 0x1fu;
    let mant = bits & 0x3ffu;
    if (exp == 0u) { return sign * f32(mant) * 5.9604645e-8; }
    if (exp == 31u) { return sign * 1.0e30; }
    return sign * ldexp(1.0 + f32(mant) / 1024.0, i32(exp) - 15);
}

@compute @workgroup_size(256)
fn embed_gather_q8_sharded(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dim) { return; }
    var acc: f32 = 0.0;
    if (p.add_proj != 0u) { acc = proj[p.proj_off + gid.x]; }
    let block = gid.x / 32u;
    let within = gid.x % 32u;
    for (var s = 0u; s < p.num_streams; s = s + 1u) {
        var token = tokens[p.token_off + s];
        if (p.forced_token_plus1 != 0u) { token = p.forced_token_plus1 - 1u; }
        let global_row = stream_offsets[s] + token;
        var shard = 3u;
        var local_row = global_row - p.shard_end2;
        if (global_row < p.shard_end0) {
            shard = 0u; local_row = global_row;
        } else if (global_row < p.shard_end1) {
            shard = 1u; local_row = global_row - p.shard_end0;
        } else if (global_row < p.shard_end2) {
            shard = 2u; local_row = global_row - p.shard_end1;
        }
        let blk = local_row * p.row_bytes + block * 34u;
        var scale_bits: u32 = 0u;
        var code_byte: u32 = 0u;
        if (shard == 0u) {
            scale_bits = byte0(blk) | (byte0(blk + 1u) << 8u);
            code_byte = byte0(blk + 2u + within);
        } else if (shard == 1u) {
            scale_bits = byte1(blk) | (byte1(blk + 1u) << 8u);
            code_byte = byte1(blk + 2u + within);
        } else if (shard == 2u) {
            scale_bits = byte2(blk) | (byte2(blk + 1u) << 8u);
            code_byte = byte2(blk + 2u + within);
        } else {
            scale_bits = byte3(blk) | (byte3(blk + 1u) << 8u);
            code_byte = byte3(blk + 2u + within);
        }
        var q = i32(code_byte);
        if (q >= 128) { q = q - 256; }
        acc = acc + f16_bits_to_f32(scale_bits) * f32(q);
    }
    out[p.out_off + gid.x] = acc;
}
"#;

/// f16 KV ring write (v0.3): like `kv_write`, but K/V are stored as
/// packed f16 pairs in `array<u32>` caches laid out
/// `[num_heads, capacity, head_dim/2]` words (2 B/elem, halving the
/// ~3.1 GB stock f32 KV to ~1.57 GB). Manual f32->f16 encode
/// (round-to-nearest-even, matching moshi-core) — no shader-f16.
///
/// Bindings/params identical to `kv_write`. Dispatch:
/// `geometry::elementwise_workgroups(dim / 2)` (one thread per pair;
/// `head_dim` even is a config invariant).
pub const KV_WRITE_F16_WGSL: &str = r#"
struct Params {
    dim: u32, head_dim: u32, capacity: u32, slot: u32,
    k_off: u32, v_off: u32, _pad0: u32, _pad1: u32,
};

@group(0) @binding(0) var<storage, read> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> k_cache: array<u32>;
@group(0) @binding(2) var<storage, read_write> v_cache: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;

fn f32_to_f16_bits(x: f32) -> u32 {
    let bits = bitcast<u32>(x);
    let sign = (bits >> 16u) & 0x8000u;
    let exp = i32((bits >> 23u) & 0xffu);
    let frac = bits & 0x7fffffu;
    if (exp == 255) {
        if (frac != 0u) { return sign | 0x7c00u | 0x200u; }
        return sign | 0x7c00u;
    }
    let e = exp - 127 + 15;
    if (e >= 31) { return sign | 0x7c00u; }
    if (e <= 0) {
        if (e < -10) { return sign; }
        let m = frac | 0x800000u;
        let shift = u32(14 - e);
        var half = m >> shift;
        let rem = m & ((1u << shift) - 1u);
        let halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (half & 1u) == 1u)) {
            half = half + 1u;
        }
        return sign | half;
    }
    var half = sign | (u32(e) << 10u) | (frac >> 13u);
    let rem = frac & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) == 1u)) {
        half = half + 1u;
    }
    return half;
}

@compute @workgroup_size(256)
fn kv_write_f16(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.dim / 2u) { return; }
    let base = gid.x * 2u;
    let head = base / p.head_dim;
    let d = base % p.head_dim;
    let dst = head * p.capacity * (p.head_dim / 2u)
        + p.slot * (p.head_dim / 2u) + d / 2u;
    k_cache[dst] = f32_to_f16_bits(qkv[p.k_off + base])
        | (f32_to_f16_bits(qkv[p.k_off + base + 1u]) << 16u);
    v_cache[dst] = f32_to_f16_bits(qkv[p.v_off + base])
        | (f32_to_f16_bits(qkv[p.v_off + base + 1u]) << 16u);
}
"#;

/// Decode attention over f16 KV caches (v0.3): identical math and
/// bindings/params to `decode_attention`, but `k_cache`/`v_cache`
/// are `array<u32>` of packed f16 pairs
/// (`[num_heads, capacity, head_dim/2]` words), decoded manually on
/// read. Q, scores, softmax and output stay f32.
pub const DECODE_ATTENTION_F16_WGSL: &str = r#"
struct Params {
    num_heads: u32, head_dim: u32, capacity: u32, seq_len: u32,
    start_pos: u32, scale: f32, q_off: u32, out_off: u32,
};

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k_cache: array<u32>;
@group(0) @binding(2) var<storage, read> v_cache: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> partial: array<f32, 128>;

fn f16_bits_to_f32(bits: u32) -> f32 {
    let sign = select(1.0, -1.0, (bits >> 15u) != 0u);
    let exp = (bits >> 10u) & 0x1fu;
    let mant = bits & 0x3ffu;
    if (exp == 0u) { return sign * f32(mant) * 5.9604645e-8; }
    if (exp == 31u) { return sign * 1.0e30; }
    return sign * ldexp(1.0 + f32(mant) / 1024.0, i32(exp) - 15);
}

fn unpack(word: u32, d: u32) -> f32 {
    let bits = select(word & 0xffffu, word >> 16u, (d & 1u) == 1u);
    return f16_bits_to_f32(bits);
}

@compute @workgroup_size(128)
fn decode_attention_f16(@builtin(workgroup_id) wg: vec3<u32>,
                        @builtin(local_invocation_id) li: vec3<u32>) {
    let head = wg.x;
    if (head >= p.num_heads) { return; }
    let q_base = p.q_off + head * p.head_dim;
    let out_base = p.out_off + head * p.head_dim;
    if (p.seq_len == 0u) {
        for (var d = li.x; d < p.head_dim; d = d + 128u) {
            out[out_base + d] = 0.0;
        }
        return;
    }
    var acc: array<f32, 8>;
    for (var c = 0u; c < 8u; c = c + 1u) { acc[c] = 0.0; }
    var m: f32 = -1.0e30;
    var l: f32 = 0.0;
    let half_dim = p.head_dim / 2u;
    let kv_head_base = head * p.capacity * half_dim;
    for (var t = 0u; t < p.seq_len; t = t + 1u) {
        let slot = (p.start_pos + t) % p.capacity;
        let kv_base = kv_head_base + slot * half_dim;
        var dot: f32 = 0.0;
        for (var d = li.x; d < p.head_dim; d = d + 128u) {
            dot = dot + q[q_base + d] * unpack(k_cache[kv_base + d / 2u], d);
        }
        partial[li.x] = dot * p.scale;
        workgroupBarrier();
        for (var s = 64u; s > 0u; s = s >> 1u) {
            if (li.x < s) { partial[li.x] = partial[li.x] + partial[li.x + s]; }
            workgroupBarrier();
        }
        let score = partial[0];
        let m_new = max(m, score);
        let alpha = exp(m - m_new);
        let prob = exp(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        var chunk = 0u;
        for (var d = li.x; d < p.head_dim; d = d + 128u) {
            acc[chunk] = acc[chunk] * alpha
                + prob * unpack(v_cache[kv_base + d / 2u], d);
            chunk = chunk + 1u;
        }
        workgroupBarrier();
    }
    let inv_l = 1.0 / l;
    var chunk = 0u;
    for (var d = li.x; d < p.head_dim; d = d + 128u) {
        out[out_base + d] = acc[chunk] * inv_l;
        chunk = chunk + 1u;
    }
}
"#;

/// GPU sampling (v0.3): temperature / top-k / top-p in ONE workgroup,
/// writing the same token slot `argmax` wrote, so the one-submit
/// frame chain is preserved (no host sync between depth slices).
///
/// Semantics (mirrored exactly by `crate::gpu_sampling` on CPU):
/// scaled logits `logit / temperature`; select the top
/// `top_k_eff` (host-computed: 1 if greedy, else `top_k` if set,
/// else 256, capped at `n` and 256) by repeated workgroup argmax
/// over a scratch copy; softmax renormalized over the selected set;
/// keep the smallest prefix whose cumulative probability reaches
/// `top_p` (>= 1 disables); draw `u` from a splitmix32 RNG whose
/// state lives in a storage buffer (advanced once per non-greedy
/// dispatch, seeded/reset from host) and walk the prefix.
/// Temperature <= 0 (or `top_k_eff == 1`) is exact greedy argmax,
/// lowest index on ties, RNG untouched. Note the 256-candidate cap:
/// pure-temperature sampling over a 32k vocab is truncated to the
/// top 256 (documented deviation; top-k <= 256 is exact).
///
/// Bind group 0: 0 = logits `array<f32>`, 1 = scratch `array<f32>`
/// (read_write, >= n), 2 = out_token `array<u32>` (read_write),
/// 3 = rng_state `array<u32>` (read_write, 1 word),
/// 4 = params `{ n, logits_off, out_off, top_k_eff, temperature,
/// top_p, _pad0, _pad1 }` uniform. Dispatch: 1 workgroup (256).
pub const SAMPLE_WGSL: &str = r#"
struct Params {
    n: u32, logits_off: u32, out_off: u32, top_k_eff: u32,
    temperature: f32, top_p: f32, _pad0: u32, _pad1: u32,
};

@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> scratch: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_token: array<u32>;
@group(0) @binding(3) var<storage, read_write> rng_state: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;

var<workgroup> best_val: array<f32, 256>;
var<workgroup> best_idx: array<u32, 256>;
var<workgroup> sel_idx: array<u32, 256>;
var<workgroup> sel_logit: array<f32, 256>;

// splitmix32: state advances by the golden-ratio increment; the
// output hash is a bijection, so seeded sequences are deterministic
// and identical to the CPU mirror in crate::gpu_sampling.
fn rng_next_u(state: u32) -> f32 {
    var z = state;
    z = (z ^ (z >> 16u)) * 0x21f0aaadu;
    z = (z ^ (z >> 15u)) * 0x735a2d97u;
    z = z ^ (z >> 15u);
    return f32(z >> 8u) / 16777216.0;
}

@compute @workgroup_size(256)
fn sample(@builtin(local_invocation_id) li: vec3<u32>) {
    let greedy = p.temperature <= 0.0 || p.top_k_eff <= 1u;
    if (greedy) {
        var val: f32 = -1.0e30;
        var idx: u32 = 0u;
        for (var i = li.x; i < p.n; i = i + 256u) {
            if (logits[p.logits_off + i] > val) {
                val = logits[p.logits_off + i];
                idx = i;
            }
        }
        best_val[li.x] = val;
        best_idx[li.x] = idx;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (li.x < s && best_val[li.x + s] > best_val[li.x]) {
                best_val[li.x] = best_val[li.x + s];
                best_idx[li.x] = best_idx[li.x + s];
            }
            workgroupBarrier();
        }
        if (li.x == 0u) { out_token[p.out_off] = best_idx[0]; }
        return;
    }
    // Scaled-logit scratch copy (selection masks entries to -inf).
    for (var i = li.x; i < p.n; i = i + 256u) {
        scratch[i] = logits[p.logits_off + i] / p.temperature;
    }
    workgroupBarrier();
    let k = min(p.top_k_eff, 256u);
    for (var iter = 0u; iter < k; iter = iter + 1u) {
        var val: f32 = -1.0e30;
        var idx: u32 = 0u;
        for (var i = li.x; i < p.n; i = i + 256u) {
            if (scratch[i] > val) {
                val = scratch[i];
                idx = i;
            }
        }
        best_val[li.x] = val;
        best_idx[li.x] = idx;
        workgroupBarrier();
        for (var s = 128u; s > 0u; s = s >> 1u) {
            if (li.x < s && best_val[li.x + s] > best_val[li.x]) {
                best_val[li.x] = best_val[li.x + s];
                best_idx[li.x] = best_idx[li.x + s];
            }
            workgroupBarrier();
        }
        if (li.x == 0u) {
            sel_idx[iter] = best_idx[0];
            sel_logit[iter] = best_val[0];
            scratch[best_idx[0]] = -1.0e30;
        }
        workgroupBarrier();
    }
    if (li.x == 0u) {
        let max_logit = sel_logit[0];
        var sum_exp: f32 = 0.0;
        for (var i = 0u; i < k; i = i + 1u) {
            sum_exp = sum_exp + exp(sel_logit[i] - max_logit);
        }
        var token = sel_idx[0];
        if (sum_exp > 0.0 && max_logit > -1.0e29) {
            // Top-p prefix over the renormalized selected set.
            var cum: f32 = 0.0;
            var count = k;
            for (var i = 0u; i < k; i = i + 1u) {
                cum = cum + exp(sel_logit[i] - max_logit) / sum_exp;
                if (cum >= p.top_p) {
                    count = i + 1u;
                    break;
                }
            }
            let state = rng_state[0] + 0x9e3779b9u;
            rng_state[0] = state;
            var u = rng_next_u(state) * cum;
            token = sel_idx[count - 1u];
            for (var i = 0u; i < count; i = i + 1u) {
                u = u - exp(sel_logit[i] - max_logit) / sum_exp;
                if (u <= 0.0) {
                    token = sel_idx[i];
                    break;
                }
            }
        }
        out_token[p.out_off] = token;
    }
}
"#;

/// Every kernel in this module, for pipeline creation and naga tests.
pub const ALL_KERNELS: &[KernelShader] = &[
    KernelShader {
        name: "dequant_matvec_q4_k",
        entry_point: "dequant_matvec_q4_k",
        source: DEQUANT_MATVEC_Q4_K_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "dequant_matvec_q4_k_subgroup",
        entry_point: "dequant_matvec_q4_k_subgroup",
        source: DEQUANT_MATVEC_Q4_K_SUBGROUP_WGSL,
        requires_subgroups: true,
    },
    KernelShader {
        name: "dequant_matvec_q8_0",
        entry_point: "dequant_matvec_q8_0",
        source: DEQUANT_MATVEC_Q8_0_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "rms_norm",
        entry_point: "rms_norm",
        source: RMS_NORM_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "rope_apply",
        entry_point: "rope_apply",
        source: ROPE_APPLY_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "decode_attention",
        entry_point: "decode_attention",
        source: DECODE_ATTENTION_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "silu_mul",
        entry_point: "silu_mul",
        source: SILU_MUL_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "embed_sum",
        entry_point: "embed_sum",
        source: EMBED_SUM_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "embed_sum_gather",
        entry_point: "embed_sum_gather",
        source: EMBED_SUM_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "residual_add",
        entry_point: "residual_add",
        source: RESIDUAL_ADD_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "argmax",
        entry_point: "argmax",
        source: ARGMAX_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "kv_write",
        entry_point: "kv_write",
        source: KV_WRITE_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "embed_add",
        entry_point: "embed_add",
        source: EMBED_ADD_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "embed_gather_q8_sharded",
        entry_point: "embed_gather_q8_sharded",
        source: EMBED_GATHER_Q8_SHARDED_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "kv_write_f16",
        entry_point: "kv_write_f16",
        source: KV_WRITE_F16_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "decode_attention_f16",
        entry_point: "decode_attention_f16",
        source: DECODE_ATTENTION_F16_WGSL,
        requires_subgroups: false,
    },
    KernelShader {
        name: "sample",
        entry_point: "sample",
        source: SAMPLE_WGSL,
        requires_subgroups: false,
    },
];

/// Parse + validate one WGSL source with naga (headless; no GPU needed).
/// Subgroup shaders are validated with `Capabilities::SUBGROUP`, all
/// others with no capabilities — proving they need no extensions.
pub fn validate_wgsl(kernel: &KernelShader) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(kernel.source)
        .map_err(|e| format!("{}: naga parse error: {e}", kernel.name))?;
    let caps = if kernel.requires_subgroups {
        naga::valid::Capabilities::SUBGROUP
    } else {
        naga::valid::Capabilities::empty()
    };
    let mut validator = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), caps);
    let info = validator
        .validate(&module)
        .map_err(|e| format!("{}: naga validation error: {e:?}", kernel.name))?;
    // The declared entry point must exist in the module.
    if !module
        .entry_points
        .iter()
        .any(|ep| ep.name == kernel.entry_point)
    {
        return Err(format!(
            "{}: entry point `{}` not found in module",
            kernel.name, kernel.entry_point
        ));
    }
    let _ = info;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_shaders_parse_and_validate_with_naga() {
        // Dedupe by source (embed_sum / embed_sum_gather share a module);
        // validate_wgsl still checks each entry point exists.
        for kernel in ALL_KERNELS {
            validate_wgsl(kernel).unwrap_or_else(|e| panic!("{e}"));
        }
    }

    #[test]
    fn base_shaders_need_no_capabilities() {
        // Every non-subgroup kernel must validate with empty capabilities
        // (plain WebGPU). The subgroup variant must NOT.
        for kernel in ALL_KERNELS.iter().filter(|k| !k.requires_subgroups) {
            let module = naga::front::wgsl::parse_str(kernel.source).unwrap();
            let mut v = naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            );
            assert!(v.validate(&module).is_ok(), "{}", kernel.name);
        }
        let sg = ALL_KERNELS
            .iter()
            .find(|k| k.requires_subgroups)
            .expect("subgroup variant present");
        let module = naga::front::wgsl::parse_str(sg.source).unwrap();
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        assert!(
            v.validate(&module).is_err(),
            "subgroup shader must require the SUBGROUP capability"
        );
    }

    #[test]
    fn quant_block_byte_sizes_match_contract() {
        assert_eq!(Q8_0_BLOCK_WEIGHTS, 32);
        assert_eq!(Q8_0_BLOCK_BYTES, 34); // f16 scale + 32 i8
        assert_eq!(Q4_K_SUPERBLOCK_WEIGHTS, 256);
        assert_eq!(Q4_K_SUPERBLOCK_BYTES, 144); // d + dmin + scales[12] + qs[128]
        assert_eq!(2 + 2 + 12 + 128, Q4_K_SUPERBLOCK_BYTES);
        // Row sizes for Moshi shapes.
        assert_eq!(q8_0_row_bytes(4096), 128 * 34);
        assert_eq!(q8_0_row_bytes(1024), 32 * 34);
        assert_eq!(q4_k_row_bytes(4096), 16 * 144);
        assert_eq!(q4_k_row_bytes(16384), 64 * 144);
        assert_eq!(q4_k_row_bytes(1024), 4 * 144);
    }

    #[test]
    fn kernel_registry_is_complete_and_unique() {
        let names: Vec<&str> = ALL_KERNELS.iter().map(|k| k.name).collect();
        for required in [
            "dequant_matvec_q4_k",
            "dequant_matvec_q4_k_subgroup",
            "dequant_matvec_q8_0",
            "rms_norm",
            "rope_apply",
            "decode_attention",
            "silu_mul",
            "embed_sum",
        ] {
            assert!(names.contains(&required), "missing kernel {required}");
        }
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len(), "duplicate kernel names");
    }
}
