//! CUDA C kernel sources mirroring the WGSL set in moshi-backend-wgpu.
//!
//! Same semantics, same quant contract (ggml layouts, shared with
//! moshi-core): Q8_0 block = 32 weights / 34 bytes (f16 scale + 32 i8);
//! Q4_K superblock = 256 weights / 144 bytes (d f16, dmin f16,
//! scales[12], qs[128], ggml `get_scale_min_k4` packing). Activations
//! f32, decode batch = 1, one block per output row for matvec, one block
//! per head for attention, online softmax over the KV ring.
//!
//! The sources are plain strings, compiled at runtime by NVRTC behind
//! the `cuda` feature (see `device.rs`) — the default build needs no
//! CUDA toolkit, driver, or GPU. COMPILE-CHECKED ONLY: this code has
//! never run on NVIDIA hardware (dev VM has no GPU); kernel correctness
//! vs the moshi-core CPU reference is an open gate on real hardware.

/// Q8_0 block: weights per block.
pub const Q8_0_BLOCK_WEIGHTS: u32 = 32;
/// Q8_0 block: packed bytes (2-byte f16 scale + 32 i8).
pub const Q8_0_BLOCK_BYTES: u32 = 34;
/// Q4_K superblock: weights per superblock.
pub const Q4_K_SUPERBLOCK_WEIGHTS: u32 = 256;
/// Q4_K superblock: packed bytes (2 + 2 + 12 + 128).
pub const Q4_K_SUPERBLOCK_BYTES: u32 = 144;

/// Packed bytes for one Q8_0 weight row of `in_dim` weights.
pub const fn q8_0_row_bytes(in_dim: u32) -> u32 {
    (in_dim / Q8_0_BLOCK_WEIGHTS) * Q8_0_BLOCK_BYTES
}

/// Packed bytes for one Q4_K weight row of `in_dim` weights.
pub const fn q4_k_row_bytes(in_dim: u32) -> u32 {
    (in_dim / Q4_K_SUPERBLOCK_WEIGHTS) * Q4_K_SUPERBLOCK_BYTES
}

/// One CUDA kernel's source + entry point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelSource {
    pub name: &'static str,
    /// `extern "C"` entry-point symbol loaded from the NVRTC module.
    pub entry_point: &'static str,
    pub source: &'static str,
}

/// Shared device helpers prepended to every kernel source (f16 decode
/// without depending on `<cuda_fp16.h>` being on NVRTC's include path,
/// Q4_K scale/min unpacking identical to the WGSL version).
pub const CUDA_COMMON: &str = r#"
// Per-frame dynamic scalars (`frame_scalars` u32 buffer, uploaded by
// the host before each frame's launch chain / CUDA-graph replay so
// one captured graph serves every position). Kernels that consume a
// position-dependent scalar take trailing
// `(const unsigned int* frame_scalars, int dynamic)` args: when
// `dynamic != 0` the baked scalar arg is ignored and the value is
// read from `frame_scalars` instead. Temporal launches are dynamic;
// depth launches keep slice-static baked scalars (`dynamic == 0`,
// pointer still valid). Layout must match
// `forward::FrameScalars::to_array`.
#define MOSHI_FS_POSITION 0
#define MOSHI_FS_SLOT 1
#define MOSHI_FS_SEQ_LEN 2
#define MOSHI_FS_START_POS 3
#define MOSHI_FS_FORCED_PAD 4
#define MOSHI_FS_PINNED 5

// Ring slot for logical attention index `t` (0 = oldest attended).
// Pinned prefix (style conditioning): indices `t < pinned` are the
// pinned slots `0..pinned`, never overwritten; the rest ring through
// the live region `pinned..capacity`, with `start_pos` the live
// region's oldest offset (0-based within the region). `pinned == 0`
// is the historical mapping. The subtract-once form is exact because
// `start_pos < live_cap` and `t - pinned < live_cap` (seq_len <=
// capacity), so the sum is `< 2 * live_cap`. Mirrors
// `moshi_core::kv::KvRingCache::slot_for` / `iter` ordering.
__device__ __forceinline__ int moshi_ring_slot(int t, int start_pos,
                                               int capacity, int pinned) {
    if (pinned == 0) {
        int slot = start_pos + t;
        if (slot >= capacity) slot -= capacity;
        return slot;
    }
    if (t < pinned) return t;
    int live_cap = capacity - pinned;
    int u = start_pos + (t - pinned);
    if (u >= live_cap) u -= live_cap;
    return pinned + u;
}

__device__ __forceinline__ float moshi_f16_to_f32(unsigned short h) {
    unsigned sign = (h >> 15) & 1u;
    unsigned exp = (h >> 10) & 0x1fu;
    unsigned mant = h & 0x3ffu;
    float v;
    if (exp == 0u) {
        v = (float)mant * 5.960464477539063e-08f; // subnormal: mant * 2^-24
    } else if (exp == 31u) {
        v = 1.0e30f; // inf/nan clamp; quantized scales are never inf
    } else {
        v = ldexpf(1.0f + (float)mant / 1024.0f, (int)exp - 15);
    }
    return sign ? -v : v;
}

__device__ __forceinline__ float moshi_load_f16(const unsigned char* p) {
    unsigned short bits = (unsigned short)(p[0] | (p[1] << 8));
    return moshi_f16_to_f32(bits);
}

// f32 -> IEEE binary16 bits, round-to-nearest-even. Bit-identical to
// moshi-core `quant::f32_to_f16` (the CPU mirror in `kv_mirror`):
// subnormals, overflow to inf, inf/nan preserved (nan payload 0x200).
__device__ __forceinline__ unsigned short moshi_f32_to_f16(float x) {
    unsigned bits = __float_as_uint(x);
    unsigned sign = (bits >> 16) & 0x8000u;
    int exp = (int)((bits >> 23) & 0xffu);
    unsigned frac = bits & 0x7fffffu;
    if (exp == 0xff) {
        return (unsigned short)(sign | 0x7c00u | (frac != 0u ? 0x200u : 0u));
    }
    int e = exp - 127 + 15;
    if (e >= 31) return (unsigned short)(sign | 0x7c00u); // overflow -> inf
    if (e <= 0) {
        if (e < -10) return (unsigned short)sign; // underflows to zero
        unsigned m = frac | 0x800000u;
        int shift = 14 - e;
        unsigned half = m >> shift;
        unsigned rem = m & ((1u << shift) - 1u);
        unsigned halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half & 1u) == 1u)) half += 1u;
        return (unsigned short)(sign | half);
    }
    unsigned half = sign | ((unsigned)e << 10) | (frac >> 13);
    unsigned rem = frac & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u) == 1u)) half += 1u;
    return (unsigned short)half;
}

// ggml get_scale_min_k4: 6-bit scale/min for Q4_K sub-block j (0..8).
// `scales` points at the superblock's scales[12].
__device__ __forceinline__ void moshi_scale_min_k4(const unsigned char* scales, int j,
                                                   unsigned* sc, unsigned* mn) {
    if (j < 4) {
        *sc = scales[j] & 63u;
        *mn = scales[j + 4] & 63u;
    } else {
        *sc = (scales[j + 4] & 0xfu) | ((scales[j - 4] >> 6) << 4);
        *mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}
"#;

/// Fused Q4_K dequant + matvec. Grid: `out_dim` blocks x 128 threads.
/// `weights`: packed Q4_K rows of `row_bytes`; `x`: `in_dim` f32;
/// `y`: `out_dim` f32. `in_dim` multiple of 256.
pub const DEQUANT_MATVEC_Q4_K_CU: &str = r#"
extern "C" __global__ void dequant_matvec_q4_k(const unsigned char* weights,
                                               const float* x, float* y,
                                               int out_dim, int in_dim,
                                               int row_bytes) {
    // One warp per row, 4 rows per 128-thread block (2026-12-15
    // occupancy rewrite; was one block per row with a shared-memory
    // tree reduction per row).
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp;
    if (row >= out_dim) return;
    const unsigned char* row_ptr = weights + (size_t)row * row_bytes;
    int subblocks = in_dim / 32;
    float acc = 0.0f;
    for (int s = lane; s < subblocks; s += 32) {
        const unsigned char* sb = row_ptr + (s / 8) * 144;
        int j = s % 8;
        float d = moshi_load_f16(sb);
        float dmin = moshi_load_f16(sb + 2);
        unsigned sc, mn;
        moshi_scale_min_k4(sb + 4, j, &sc, &mn);
        float d1 = d * (float)sc;
        float m1 = dmin * (float)mn;
        const unsigned char* qs = sb + 16 + (j / 2) * 32;
        const float4* xv = (const float4*)(x + s * 32);
        // 32 weights = 8 float4 x loads; qs bytes packed in 8 uints.
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            unsigned packed;
            memcpy(&packed, qs + q * 4, 4);
            float4 x4 = xv[q];
            float w0, w1, w2, w3;
            if ((j & 1) == 0) {
                w0 = d1 * (float)(packed & 0xfu) - m1;
                w1 = d1 * (float)((packed >> 8) & 0xfu) - m1;
                w2 = d1 * (float)((packed >> 16) & 0xfu) - m1;
                w3 = d1 * (float)((packed >> 24) & 0xfu) - m1;
            } else {
                w0 = d1 * (float)((packed >> 4) & 0xfu) - m1;
                w1 = d1 * (float)((packed >> 12) & 0xfu) - m1;
                w2 = d1 * (float)((packed >> 20) & 0xfu) - m1;
                w3 = d1 * (float)((packed >> 28) & 0xfu) - m1;
            }
            acc += w0 * x4.x + w1 * x4.y + w2 * x4.z + w3 * x4.w;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}
"#;

/// Fused Q8_0 dequant + matvec. Grid: `out_dim` blocks x 128 threads.
/// Same argument layout as [`DEQUANT_MATVEC_Q4_K_CU`]; `in_dim` multiple
/// of 32.
pub const DEQUANT_MATVEC_Q8_0_CU: &str = r#"
extern "C" __global__ void dequant_matvec_q8_0(const unsigned char* weights,
                                               const float* x, float* y,
                                               int out_dim, int in_dim,
                                               int row_bytes) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + warp;
    if (row >= out_dim) return;
    const unsigned char* row_ptr = weights + (size_t)row * row_bytes;
    int blocks = in_dim / 32;
    float acc = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        const unsigned char* blk = row_ptr + b * 34;
        float scale = moshi_load_f16(blk);
        const unsigned char* qs = blk + 2;
        const float4* xv = (const float4*)(x + b * 32);
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            unsigned packed;
            memcpy(&packed, qs + q * 4, 4);
            float4 x4 = xv[q];
            acc += scale * ((float)(signed char)(packed & 0xffu) * x4.x +
                            (float)(signed char)((packed >> 8) & 0xffu) * x4.y +
                            (float)(signed char)((packed >> 16) & 0xffu) * x4.z +
                            (float)(signed char)((packed >> 24) & 0xffu) * x4.w);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}
"#;

/// Matvec v2 (Track C, 2026-12-15; `MOSHI_MATVEC=v2`, default off —
/// see docs/CUDA-FORWARD.md "Matvec v2"). Same argument layout and
/// the *same numerics* as the v1 warp-per-row kernels above: lane
/// `s` still owns sub-blocks `s, s+32, ...` of its row, each
/// sub-block still accumulates `q = 0..8` in order with the identical
/// `w0*x + w1*x + w2*x + w3*x` expression, and the warp shuffle tree
/// is unchanged — so v2 output should be bit-identical to v1 (any
/// token diff in the L4 A/B is a bug or an FMA-contraction change,
/// not an accepted reassociation). What changes is only how bytes
/// are fetched and shared:
///
/// - **Rows per warp (RPW = 1/2/4)**: one warp computes RPW
///   adjacent rows, loading each `float4` of `x` once and reusing it
///   from registers for every row. v1 re-reads `x` per row: at stock
///   shape that is `sum(rows*in_dim)*4 B ~= 26 GB` of L1/L2 traffic
///   per frame against ~3.7 GB of temporal Q4_K weights (x is
///   16 KiB temporal / 4 KiB depth, L2-resident but streamed past
///   every warp, and weight streaming evicts it from L1). RPW=4 on
///   the large temporal matvecs cuts that term ~4x and gives RPW
///   independent accumulator chains for latency hiding. RPW is
///   chosen per launch by `geometry::matvec_rpw_auto`
///   (out_dim at least 8192 -> 4, at least 2048 -> 2, else 1)
///   so small depth matvecs keep
///   v1 parallelism; `MOSHI_MATVEC=v2r1|v2r2|v2r4` forces a value
///   for tuning. Grid is `ceil(out_dim / (4*RPW))` 128-thread
///   blocks (4 warps).
/// - **Vectorized streaming weight loads (Q4_K)**: the 16-byte
///   superblock header (d, dmin, scales[12]) and each 16-byte half
///   of the 32-byte `qs` chunk load as one `uint4` via `__ldcs`
///   (evict-first: weights are streamed once per frame and should
///   not evict `x`), replacing 6 byte loads + 8 `uint` loads per
///   sub-block. Alignment: row_bytes and the 144-byte superblock
///   stride are multiples of 16, header at +0, `qs` chunk at
///   +16/48/80/112; the weight buffer base must be 16-byte aligned
///   (cudarc device allocations are). `x` loads use `__ldg`.
/// - **Exact fast f16 decode**: normal halves decode by bit
///   re-biasing instead of `ldexpf(1 + mant/1024, ...)` (2 calls per
///   sub-block per lane in v1); zero/subnormal/inf/nan fall back to
///   `moshi_f16_to_f32`, so every input yields the identical f32.
///   Scale/min bytes are extracted from the header `uint4` by shifts
///   (same `get_scale_min_k4` packing).
/// - `__launch_bounds__(128)` + `__restrict__` pointers. No
///   min-blocks bound: RPW=4 register pressure is unmeasured
///   (no nvcc/GPU in the dev VM) and forcing occupancy could spill
///   the `qs` words; check regs/spills on the L4 before tightening.
///
/// Q8_0 v2 keeps `memcpy` packed loads (34-byte blocks make `qs`
/// only 2-byte aligned, so no `uint4`) and gains RPW x-sharing,
/// `__ldg` x, and the fast scale decode. It covers the Q8 heads
/// (text head 32000x4096 alone streams 139 MB/frame).
///
/// Deliberately not done here: split-K (every stock matvec grid is
/// already >= 256 blocks vs 58 L4 SMs; split-K would change the
/// reduction order and need partials + a second launch), shared-
/// memory x tiling (register sharing via RPW is strictly better for
/// batch-1; x already fits L1/L2), factored dequant
/// (`d1*sum(q*x) - m1*sum(x)`, halves FMAs but reassociates), and
/// dp4a with int8-quantized x (llama.cpp mmvq style; changes
/// numerics by ~1e-3 relative). The last two are the next lever if
/// v2's exact-preserving gains fall short, gated on greedy-parity
/// measurement. Gate/up is already one fused 22528-row matvec;
/// fusing the following `silu_mul` would need gate/up row pairing
/// (offset by ff) plus plan changes, for 80 launches/frame that
/// CUDA graphs already make cheap.
pub const DEQUANT_MATVEC_Q4_K_V2_CU: &str = r#"
// Exact f16 decode: bit re-bias for normals (identical f32 to
// moshi_f16_to_f32), fallback for zero/subnormal/inf/nan.
__device__ __forceinline__ float moshi_f16_fast(unsigned h) {
    unsigned exp = (h >> 10) & 0x1fu;
    if (exp == 0u || exp == 31u)
        return moshi_f16_to_f32((unsigned short)h);
    unsigned bits = ((h & 0x8000u) << 16) | ((exp + 112u) << 23) |
                    ((h & 0x3ffu) << 13);
    return __uint_as_float(bits);
}

// scales[i] byte from the header uint4 (hdr.x = d|dmin<<16,
// hdr.y/z/w = scales[0..4]/[4..8]/[8..12], little-endian).
__device__ __forceinline__ unsigned moshi_q4k_scale_byte(uint4 hdr, int i) {
    unsigned w = (i < 4) ? hdr.y : ((i < 8) ? hdr.z : hdr.w);
    return (w >> ((i & 3) * 8)) & 0xffu;
}

// get_scale_min_k4 over header words; identical packing to
// moshi_scale_min_k4 over scales[12] bytes.
__device__ __forceinline__ void moshi_scale_min_k4_hdr(uint4 hdr, int j,
                                                       unsigned* sc,
                                                       unsigned* mn) {
    if (j < 4) {
        *sc = moshi_q4k_scale_byte(hdr, j) & 63u;
        *mn = moshi_q4k_scale_byte(hdr, j + 4) & 63u;
    } else {
        *sc = (moshi_q4k_scale_byte(hdr, j + 4) & 0xfu) |
              ((moshi_q4k_scale_byte(hdr, j - 4) >> 6) << 4);
        *mn = (moshi_q4k_scale_byte(hdr, j + 4) >> 4) |
              ((moshi_q4k_scale_byte(hdr, j) >> 6) << 4);
    }
}

template <int RPW>
__device__ __forceinline__ void moshi_matvec_q4_k_v2(
        const unsigned char* __restrict__ weights,
        const float* __restrict__ x, float* __restrict__ y,
        int out_dim, int in_dim, int row_bytes) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = ((blockIdx.x << 2) + warp) * RPW;
    if (row0 >= out_dim) return;
    int subblocks = in_dim / 32;
    float acc[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; r++) acc[r] = 0.0f;
    for (int s = lane; s < subblocks; s += 32) {
        int j = s % 8;
        float d1[RPW];
        float m1[RPW];
        const unsigned char* qs_ptr[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            int row = row0 + r;
            if (row < out_dim) {
                const unsigned char* sb = weights +
                    (size_t)row * row_bytes + (s / 8) * 144;
                uint4 hdr = __ldcs((const uint4*)sb);
                float d = moshi_f16_fast(hdr.x & 0xffffu);
                float dmin = moshi_f16_fast(hdr.x >> 16);
                unsigned sc, mn;
                moshi_scale_min_k4_hdr(hdr, j, &sc, &mn);
                d1[r] = d * (float)sc;
                m1[r] = dmin * (float)mn;
                qs_ptr[r] = sb + 16 + (j / 2) * 32;
            } else {
                d1[r] = 0.0f;
                m1[r] = 0.0f;
                qs_ptr[r] = weights;  // valid pointer; values unused
            }
        }
        const float4* xv = (const float4*)(x + s * 32);
        // Two 16-byte qs halves; q order and per-row accumulation
        // order identical to v1.
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            unsigned qw[RPW][4];
            #pragma unroll
            for (int r = 0; r < RPW; r++) {
                uint4 v = __ldcs((const uint4*)(qs_ptr[r] + half * 16));
                qw[r][0] = v.x;
                qw[r][1] = v.y;
                qw[r][2] = v.z;
                qw[r][3] = v.w;
            }
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 x4 = __ldg(xv + half * 4 + q);
                #pragma unroll
                for (int r = 0; r < RPW; r++) {
                    unsigned packed = qw[r][q];
                    float w0, w1, w2, w3;
                    if ((j & 1) == 0) {
                        w0 = d1[r] * (float)(packed & 0xfu) - m1[r];
                        w1 = d1[r] * (float)((packed >> 8) & 0xfu) - m1[r];
                        w2 = d1[r] * (float)((packed >> 16) & 0xfu) - m1[r];
                        w3 = d1[r] * (float)((packed >> 24) & 0xfu) - m1[r];
                    } else {
                        w0 = d1[r] * (float)((packed >> 4) & 0xfu) - m1[r];
                        w1 = d1[r] * (float)((packed >> 12) & 0xfu) - m1[r];
                        w2 = d1[r] * (float)((packed >> 20) & 0xfu) - m1[r];
                        w3 = d1[r] * (float)((packed >> 28) & 0xfu) - m1[r];
                    }
                    acc[r] += w0 * x4.x + w1 * x4.y + w2 * x4.z + w3 * x4.w;
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        float a = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < out_dim) y[row0 + r] = a;
    }
}

extern "C" __global__ void __launch_bounds__(128) dequant_matvec_q4_k_v2_r1(const unsigned char* weights, const float* x,
                          float* y, int out_dim, int in_dim,
                          int row_bytes) {
    moshi_matvec_q4_k_v2<1>(weights, x, y, out_dim, in_dim, row_bytes);
}

extern "C" __global__ void __launch_bounds__(128) dequant_matvec_q4_k_v2_r2(const unsigned char* weights, const float* x,
                          float* y, int out_dim, int in_dim,
                          int row_bytes) {
    moshi_matvec_q4_k_v2<2>(weights, x, y, out_dim, in_dim, row_bytes);
}

extern "C" __global__ void __launch_bounds__(128) dequant_matvec_q4_k_v2_r4(const unsigned char* weights, const float* x,
                          float* y, int out_dim, int in_dim,
                          int row_bytes) {
    moshi_matvec_q4_k_v2<4>(weights, x, y, out_dim, in_dim, row_bytes);
}
"#;

/// Q8_0 matvec v2: see [`DEQUANT_MATVEC_Q4_K_V2_CU`] for the design
/// and the exact-numerics contract. Packed loads stay `memcpy`
/// (34-byte blocks: `qs` is only 2-byte aligned).
pub const DEQUANT_MATVEC_Q8_0_V2_CU: &str = r#"
template <int RPW>
__device__ __forceinline__ void moshi_matvec_q8_0_v2(
        const unsigned char* __restrict__ weights,
        const float* __restrict__ x, float* __restrict__ y,
        int out_dim, int in_dim, int row_bytes) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row0 = ((blockIdx.x << 2) + warp) * RPW;
    if (row0 >= out_dim) return;
    int blocks = in_dim / 32;
    float acc[RPW];
    #pragma unroll
    for (int r = 0; r < RPW; r++) acc[r] = 0.0f;
    for (int b = lane; b < blocks; b += 32) {
        float scale[RPW];
        const unsigned char* qs_ptr[RPW];
        #pragma unroll
        for (int r = 0; r < RPW; r++) {
            int row = row0 + r;
            if (row < out_dim) {
                const unsigned char* blk = weights +
                    (size_t)row * row_bytes + b * 34;
                scale[r] = moshi_f16_fast(
                    (unsigned)(blk[0] | (blk[1] << 8)));
                qs_ptr[r] = blk + 2;
            } else {
                scale[r] = 0.0f;
                qs_ptr[r] = weights;  // valid pointer; values unused
            }
        }
        const float4* xv = (const float4*)(x + b * 32);
        #pragma unroll
        for (int q = 0; q < 8; q++) {
            float4 x4 = __ldg(xv + q);
            #pragma unroll
            for (int r = 0; r < RPW; r++) {
                unsigned packed;
                memcpy(&packed, qs_ptr[r] + q * 4, 4);
                acc[r] += scale[r] *
                    ((float)(signed char)(packed & 0xffu) * x4.x +
                     (float)(signed char)((packed >> 8) & 0xffu) * x4.y +
                     (float)(signed char)((packed >> 16) & 0xffu) * x4.z +
                     (float)(signed char)((packed >> 24) & 0xffu) * x4.w);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RPW; r++) {
        float a = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < out_dim) y[row0 + r] = a;
    }
}

extern "C" __global__ void __launch_bounds__(128) dequant_matvec_q8_0_v2_r1(const unsigned char* weights, const float* x,
                          float* y, int out_dim, int in_dim,
                          int row_bytes) {
    moshi_matvec_q8_0_v2<1>(weights, x, y, out_dim, in_dim, row_bytes);
}

extern "C" __global__ void __launch_bounds__(128) dequant_matvec_q8_0_v2_r2(const unsigned char* weights, const float* x,
                          float* y, int out_dim, int in_dim,
                          int row_bytes) {
    moshi_matvec_q8_0_v2<2>(weights, x, y, out_dim, in_dim, row_bytes);
}

extern "C" __global__ void __launch_bounds__(128) dequant_matvec_q8_0_v2_r4(const unsigned char* weights, const float* x,
                          float* y, int out_dim, int in_dim,
                          int row_bytes) {
    moshi_matvec_q8_0_v2<4>(weights, x, y, out_dim, in_dim, row_bytes);
}
"#;

/// RMSNorm, one block (256 threads) per row.
/// `x`/`y`: `rows * dim`; `gamma`: `dim`.
pub const RMS_NORM_CU: &str = r#"
extern "C" __global__ void rms_norm(const float* x, const float* gamma,
                                    float* y, int rows, int dim, float eps) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const float* xr = x + (size_t)row * dim;
    float* yr = y + (size_t)row * dim;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) sum += xr[i] * xr[i];
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(partial[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += 256) yr[i] = xr[i] * inv * gamma[i];
}
"#;

/// In-place RoPE over `[num_heads, head_dim]`, interleaved pairs,
/// angle `position * theta^(-2i/head_dim)`. One thread per pair.
pub const ROPE_APPLY_CU: &str = r#"
extern "C" __global__ void rope_apply(float* x, int num_heads, int head_dim,
                                      int position, float theta,
                                      const unsigned int* frame_scalars,
                                      int dynamic) {
    if (dynamic) position = (int)frame_scalars[MOSHI_FS_POSITION];
    int pairs_per_head = head_dim / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_heads * pairs_per_head) return;
    int head = idx / pairs_per_head;
    int i = idx % pairs_per_head;
    float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
    float angle = (float)position * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float* p = x + head * head_dim + 2 * i;
    float x0 = p[0];
    float x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}
"#;

/// Single-query decode attention over a KV ring, online softmax.
/// Grid: `num_heads` blocks x 128 threads. `q`/`out`:
/// `[num_heads, head_dim]`; `k_cache`/`v_cache`:
/// `[num_heads, capacity, head_dim]`, logical position `t` at ring slot
/// `(start_pos + t) % capacity`; `seq_len <= capacity` (<= 3000 temporal);
/// `head_dim <= 1024`.
pub const DECODE_ATTENTION_CU: &str = r#"
extern "C" __global__ void decode_attention(const float* q,
                                            const float* k_cache,
                                            const float* v_cache, float* out,
                                            int num_heads, int head_dim,
                                            int capacity, int seq_len,
                                            int start_pos, float scale,
                                            const unsigned int* frame_scalars,
                                            int dynamic) {
    int pinned = 0;
    if (dynamic) {
        seq_len = (int)frame_scalars[MOSHI_FS_SEQ_LEN];
        start_pos = (int)frame_scalars[MOSHI_FS_START_POS];
        pinned = (int)frame_scalars[MOSHI_FS_PINNED];
    }
    int head = blockIdx.x;
    if (head >= num_heads) return;
    int tid = threadIdx.x;
    const float* qh = q + head * head_dim;
    float* outh = out + head * head_dim;
    if (seq_len == 0) {
        for (int d = tid; d < head_dim; d += 128) outh[d] = 0.0f;
        return;
    }
    float acc[8];
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    const float* kh = k_cache + (size_t)head * capacity * head_dim;
    const float* vh = v_cache + (size_t)head * capacity * head_dim;
    __shared__ float partial[128];
    for (int t = 0; t < seq_len; t++) {
        int slot = moshi_ring_slot(t, start_pos, capacity, pinned);
        const float* kt = kh + (size_t)slot * head_dim;
        const float* vt = vh + (size_t)slot * head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += 128) dot += qh[d] * kt[d];
        partial[tid] = dot * scale;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) partial[tid] += partial[tid + s];
            __syncthreads();
        }
        float score = partial[0];
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float prob = expf(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        int chunk = 0;
        for (int d = tid; d < head_dim; d += 128) {
            acc[chunk] = acc[chunk] * alpha + prob * vt[d];
            chunk++;
        }
        __syncthreads();
    }
    float inv_l = 1.0f / l;
    int chunk = 0;
    for (int d = tid; d < head_dim; d += 128) {
        outh[d] = acc[chunk] * inv_l;
        chunk++;
    }
}
"#;

/// Split-K flash-decoding attention (f32 KV), 2026-12-15 rewrite.
/// The legacy kernel ran one 128-thread block per head, sequential
/// over positions with a block sync per token: 32 blocks on a 58-SM
/// L4 and +~110 ms at the full 3001 ring. Here: grid =
/// num_heads * splits blocks x 256 threads (8 warps); each warp owns
/// positions strided by 8 within its split chunk, lanes split
/// head_dim (<= 256, multiple of 32 for stock/tiny shapes; smaller
/// head_dim handled by lane guard), online softmax per warp, block
/// merge of the 8 warp partials, then either direct write
/// (splits == 1) or partials + atomic-counter last-block reduction.
/// `partials`: [num_heads, splits, head_dim + 2] f32 (acc, m, l)
/// followed by num_heads f32-as-int counters (zeroed by the last
/// block for the next layer; buffer is alloc_zeros at startup).
pub const DECODE_ATTENTION_SPLIT_CU: &str = r#"
extern "C" __global__ void decode_attention_split(
        const float* q, const float* k_cache, const float* v_cache,
        float* out, float* partials, int num_heads, int head_dim,
        int capacity, int seq_len, int start_pos, float scale,
        int splits, const unsigned int* frame_scalars, int dynamic) {
    int pinned = 0;
    if (dynamic) {
        seq_len = (int)frame_scalars[MOSHI_FS_SEQ_LEN];
        start_pos = (int)frame_scalars[MOSHI_FS_START_POS];
        pinned = (int)frame_scalars[MOSHI_FS_PINNED];
    }
    int head = blockIdx.x / splits;
    int split = blockIdx.x % splits;
    if (head >= num_heads) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const float* qh = q + head * head_dim;
    float* outh = out + head * head_dim;
    if (seq_len == 0) {
        if (split == 0)
            for (int d = tid; d < head_dim; d += 256) outh[d] = 0.0f;
        return;
    }
    // Lane's slice of head_dim: vec = ceil(head_dim/32) elems.
    int vec = (head_dim + 31) / 32;
    float qv[8];
    for (int c = 0; c < vec; c++) {
        int d = lane * vec + c;
        qv[c] = (d < head_dim) ? qh[d] : 0.0f;
    }
    float acc[8];
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    const float* kh = k_cache + (size_t)head * capacity * head_dim;
    const float* vh = v_cache + (size_t)head * capacity * head_dim;
    int chunk = (seq_len + splits - 1) / splits;
    int t0 = split * chunk;
    int t1 = min(seq_len, t0 + chunk);
    for (int t = t0 + warp; t < t1; t += 8) {
        int slot = moshi_ring_slot(t, start_pos, capacity, pinned);
        const float* kt = kh + (size_t)slot * head_dim;
        const float* vt = vh + (size_t)slot * head_dim;
        float dot = 0.0f;
        for (int c = 0; c < vec; c++) {
            int d = lane * vec + c;
            if (d < head_dim) dot += qv[c] * kt[d];
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        float score = __shfl_sync(0xffffffffu, dot, 0) * scale;
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float prob = expf(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        for (int c = 0; c < vec; c++) {
            int d = lane * vec + c;
            if (d < head_dim) acc[c] = acc[c] * alpha + prob * vt[d];
        }
    }
    // Block merge of 8 warp partials via shared memory.
    __shared__ float s_acc[8 * 256];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    for (int c = 0; c < vec; c++) {
        int d = lane * vec + c;
        if (d < head_dim) s_acc[warp * head_dim + d] = acc[c];
    }
    if (lane == 0) { s_m[warp] = m; s_l[warp] = l; }
    __syncthreads();
    float bm = -1.0e30f;
    for (int w = 0; w < 8; w++) bm = fmaxf(bm, s_m[w]);
    if (splits == 1) {
        if (tid < head_dim) {
            float a = 0.0f, bl = 0.0f;
            for (int w = 0; w < 8; w++) {
                float p = expf(s_m[w] - bm);
                a += p * s_acc[w * head_dim + tid];
                bl += p * s_l[w];
            }
            outh[tid] = a / bl;
        }
        return;
    }
    float* part = partials + ((size_t)head * splits + split) * (head_dim + 2);
    if (tid < head_dim) {
        float a = 0.0f;
        for (int w = 0; w < 8; w++)
            a += expf(s_m[w] - bm) * s_acc[w * head_dim + tid];
        part[tid] = a;
    }
    if (tid == 0) {
        float bl = 0.0f;
        for (int w = 0; w < 8; w++) bl += expf(s_m[w] - bm) * s_l[w];
        part[head_dim] = bm;
        part[head_dim + 1] = bl;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int* counters = (int*)(partials +
            (size_t)num_heads * splits * (head_dim + 2));
        unsigned int done = atomicAdd((unsigned int*)&counters[head], 1u);
        // Stash "am I last" in shared via s_m[0] sign trick is
        // fragile; use a dedicated shared flag instead.
        s_l[0] = (done == (unsigned int)(splits - 1)) ? 1.0f : 0.0f;
    }
    __syncthreads();
    if (s_l[0] < 0.5f) return;
    // Last split for this head: reduce all partials.
    float gm = -1.0e30f;
    for (int sp = 0; sp < splits; sp++)
        gm = fmaxf(gm, partials[((size_t)head * splits + sp) * (head_dim + 2) + head_dim]);
    if (tid < head_dim) {
        float a = 0.0f, gl = 0.0f;
        for (int sp = 0; sp < splits; sp++) {
            const float* pp = partials + ((size_t)head * splits + sp) * (head_dim + 2);
            float p = expf(pp[head_dim] - gm);
            a += p * pp[tid];
            gl += p * pp[head_dim + 1];
        }
        outh[tid] = a / gl;
    }
    if (tid == 0) {
        int* counters = (int*)(partials +
            (size_t)num_heads * splits * (head_dim + 2));
        counters[head] = 0;  // reset for next layer (stream-ordered)
    }
}
"#;

/// Fused residual_add + RMSNorm (2026-12-15 launch fusion):
/// `res[i] = a[i] + b[i]`, `normed = rms_norm(res) * gamma`.
/// One 256-thread block; dim <= 8192. Saves one launch per block
/// (residual_attn -> ffn_norm) in both stacks.
pub const RESIDUAL_RMS_NORM_CU: &str = r#"
extern "C" __global__ void residual_rms_norm(const float* a,
                                             const float* b,
                                             const float* gamma,
                                             float* res, float* normed,
                                             int dim, float eps) {
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        float v = a[i] + b[i];
        res[i] = v;
        sum += v * v;
    }
    __shared__ float partial[256];
    partial[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) partial[tid] += partial[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(partial[0] / (float)dim + eps);
    for (int i = tid; i < dim; i += 256)
        normed[i] = res[i] * inv * gamma[i];
}
"#;

/// Fused RoPE(Q,K) + f32 KV ring write (2026-12-15 launch fusion,
/// temporal only): applies RoPE in place to Q and K heads of the
/// fused qkv buffer and copies roped K / raw V into the caches.
/// One thread per element of dim; each thread handles its Q, K, V
/// element (RoPE pair partner read from qkv, written once by the
/// even-index thread of each pair to avoid double-write races:
/// odd threads compute but only even writes qkv; cache writes are
/// per-element unique).
pub const ROPE_KV_WRITE_CU: &str = r#"
extern "C" __global__ void rope_kv_write(float* qkv, float* k_cache,
                                         float* v_cache, int dim,
                                         int head_dim, int capacity,
                                         int slot, int position,
                                         float theta,
                                         const unsigned int* frame_scalars,
                                         int dynamic) {
    if (dynamic) {
        slot = (int)frame_scalars[MOSHI_FS_SLOT];
        position = (int)frame_scalars[MOSHI_FS_POSITION];
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // Stage this block's Q/K elements in shared first: RoPE pairs
    // are adjacent elements, and in-place writes would race the
    // partner thread's reads. Block size 256 (even) keeps pairs
    // inside one block.
    __shared__ float sq[256];
    __shared__ float sk[256];
    if (i < dim) {
        sq[threadIdx.x] = qkv[i];
        sk[threadIdx.x] = qkv[dim + i];
    }
    __syncthreads();
    if (i >= dim) return;
    int head = i / head_dim;
    int d = i % head_dim;
    int pair_local = (threadIdx.x & ~1);
    float freq = powf(theta, -2.0f * (float)((d & ~1) / 2) / (float)head_dim);
    float angle = (float)position * freq;
    float c = cosf(angle);
    float s = sinf(angle);
    float q0 = sq[pair_local], q1 = sq[pair_local + 1];
    qkv[i] = ((d & 1) == 0) ? (q0 * c - q1 * s) : (q0 * s + q1 * c);
    float k0 = sk[pair_local], k1 = sk[pair_local + 1];
    float kr = ((d & 1) == 0) ? (k0 * c - k1 * s) : (k0 * s + k1 * c);
    size_t dst = ((size_t)head * capacity + slot) * head_dim + d;
    k_cache[dst] = kr;
    v_cache[dst] = qkv[2 * dim + i];
}
"#;

/// `out[i] = silu(gate[i]) * up[i]`, one thread per element.
pub const SILU_MUL_CU: &str = r#"
extern "C" __global__ void silu_mul(const float* gate, const float* up,
                                    float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}
"#;

/// Multi-stream embedding sum (Moshi temporal input: 1 text + 8 user +
/// 8 own codebook rows; depth input: 2 streams). Two entry points like
/// the WGSL version: `embed_sum` over pre-gathered `[num_streams, dim]`
/// rows, `embed_sum_gather` gathering from concatenated tables by token
/// (depth path, where the token is produced on GPU).
pub const EMBED_SUM_CU: &str = r#"
extern "C" __global__ void embed_sum(const float* rows, float* out,
                                     int dim, int num_streams) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (int s = 0; s < num_streams; s++) acc += rows[s * dim + i];
    out[i] = acc;
}

extern "C" __global__ void embed_sum_gather(const float* tables,
                                            const unsigned int* tokens,
                                            const unsigned int* stream_offsets,
                                            float* out, int dim,
                                            int num_streams) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = 0.0f;
    for (int s = 0; s < num_streams; s++) {
        size_t row = (size_t)stream_offsets[s] + (size_t)tokens[s] * dim;
        acc += tables[row + i];
    }
    out[i] = acc;
}
"#;

/// Residual add + greedy argmax (extras mirroring the WGSL set; argmax
/// keeps the 8 depth steps on-GPU with no host readback between steps).
pub const EXTRAS_CU: &str = r#"
extern "C" __global__ void residual_add(const float* a, const float* b,
                                        float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}

extern "C" __global__ void argmax(const float* logits,
                                  unsigned int* out_token, int n) {
    int tid = threadIdx.x;
    float val = -1.0e30f;
    unsigned int idx = 0;
    for (int i = tid; i < n; i += 256) {
        if (logits[i] > val) {
            val = logits[i];
            idx = (unsigned int)i;
        }
    }
    __shared__ float best_val[256];
    __shared__ unsigned int best_idx[256];
    best_val[tid] = val;
    best_idx[tid] = idx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        // Lowest index wins ties (moshi-core `argmax` semantics):
        // a plain `>` tree reduction can keep a higher index with
        // the same value from the left subtree.
        if (tid < s && (best_val[tid + s] > best_val[tid] ||
                        (best_val[tid + s] == best_val[tid] &&
                         best_idx[tid + s] < best_idx[tid]))) {
            best_val[tid] = best_val[tid + s];
            best_idx[tid] = best_idx[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) out_token[0] = best_idx[0];
}
"#;

/// KV ring push (the WGSL `kv_write`): copy one position's K/V from
/// the fused QKV output into the per-layer caches, layout
/// `[num_heads, capacity, head_dim]` matching [`DECODE_ATTENTION_CU`].
/// `k_off = dim`, `v_off = 2 * dim`, `slot = position % capacity`
/// (baked for depth slices; read from `frame_scalars` when
/// `dynamic`, i.e. temporal). One thread per element of `dim`.
pub const KV_WRITE_CU: &str = r#"
extern "C" __global__ void kv_write(const float* qkv, float* k_cache,
                                    float* v_cache, int dim, int head_dim,
                                    int capacity, int slot, int k_off,
                                    int v_off,
                                    const unsigned int* frame_scalars,
                                    int dynamic) {
    if (dynamic) slot = (int)frame_scalars[MOSHI_FS_SLOT];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int head = i / head_dim;
    int d = i % head_dim;
    size_t dst = ((size_t)head * capacity + slot) * head_dim + d;
    k_cache[dst] = qkv[k_off + i];
    v_cache[dst] = qkv[v_off + i];
}
"#;

/// f16 KV ring push: [`KV_WRITE_CU`] with binary16 caches
/// (`unsigned short` elements, same `[num_heads, capacity, head_dim]`
/// layout). Values round through `moshi_f32_to_f16`
/// (round-to-nearest-even, bit-identical to moshi-core
/// `quant::f32_to_f16`), so stored K/V match the CPU
/// `KvStorage::F16` oracle exactly. One thread per element of `dim`;
/// same launch geometry and scalar args as `kv_write`.
pub const KV_WRITE_F16_CU: &str = r#"
extern "C" __global__ void kv_write_f16(const float* qkv,
                                        unsigned short* k_cache,
                                        unsigned short* v_cache, int dim,
                                        int head_dim, int capacity,
                                        int slot, int k_off, int v_off,
                                        const unsigned int* frame_scalars,
                                        int dynamic) {
    if (dynamic) slot = (int)frame_scalars[MOSHI_FS_SLOT];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int head = i / head_dim;
    int d = i % head_dim;
    size_t dst = ((size_t)head * capacity + slot) * head_dim + d;
    k_cache[dst] = moshi_f32_to_f16(qkv[k_off + i]);
    v_cache[dst] = moshi_f32_to_f16(qkv[v_off + i]);
}
"#;

/// Q8 KV ring push with **per-(slot, head) scales**: grid
/// `num_heads` blocks x 128 threads (one block per head, matching
/// `decode_attention_q8`'s block-per-head read side). Each block
/// reduces the absmax of its head's K slice and V slice
/// independently, stores `scale = absmax / 127` as f32 in
/// `k_scale[head * capacity + slot]` / `v_scale[...]` (separate K
/// and V scales, so a V outlier never coarsens K), and writes i8
/// codes `clamp(round(x / scale), -127, 127)` (`roundf` is half
/// away from zero, matching Rust `f32::round` in the CPU mirror)
/// into the `[num_heads, capacity, head_dim]` i8 caches. An
/// all-zero head slice stores scale 0 and zero codes (exact
/// round-trip); a non-finite absmax also stores scale 0 / zero
/// codes — packed storage cannot preserve the CPU oracle's
/// verbatim non-finite vectors, and zeroing keeps one bad frame
/// from poisoning the whole ring with inf/nan scales.
///
/// Per-head (not per-vector) scaling is the deliberate deviation
/// from the moshi-core CPU oracle, which quantizes each whole
/// `kv_dim` vector under one scale: per-head scales cost
/// `num_heads` f32 per slot per K/V (stock temporal: 32 layers x
/// 3001 slots x 2 x 32 heads x 4 B = 24,584,192 B, ~3.1% on top of
/// the 786,694,144 B payload, vs 768,256 B per-vector) but bound
/// each element's error by its own head's `absmax / 254` instead
/// of the whole vector's, and need no cross-block reduction on
/// write or extra scale loads on read (the attention block already
/// owns exactly one head).
pub const KV_WRITE_Q8_CU: &str = r#"
__device__ __forceinline__ signed char moshi_kv_q8_code(float x, float scale) {
    if (scale == 0.0f || isnan(x)) return 0;
    float q = roundf(x / scale);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (signed char)q;
}

extern "C" __global__ void kv_write_q8(const float* qkv, signed char* k_cache,
                                       signed char* v_cache, float* k_scale,
                                       float* v_scale, int head_dim,
                                       int capacity, int slot, int k_off,
                                       int v_off,
                                       const unsigned int* frame_scalars,
                                       int dynamic) {
    if (dynamic) slot = (int)frame_scalars[MOSHI_FS_SLOT];
    int head = blockIdx.x;
    int tid = threadIdx.x;
    const float* k_src = qkv + k_off + head * head_dim;
    const float* v_src = qkv + v_off + head * head_dim;
    float k_max = 0.0f;
    float v_max = 0.0f;
    for (int d = tid; d < head_dim; d += 128) {
        k_max = fmaxf(k_max, fabsf(k_src[d]));
        v_max = fmaxf(v_max, fabsf(v_src[d]));
    }
    __shared__ float partial_k[128];
    __shared__ float partial_v[128];
    partial_k[tid] = k_max;
    partial_v[tid] = v_max;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) {
            partial_k[tid] = fmaxf(partial_k[tid], partial_k[tid + s]);
            partial_v[tid] = fmaxf(partial_v[tid], partial_v[tid + s]);
        }
        __syncthreads();
    }
    float ks = isfinite(partial_k[0]) ? partial_k[0] / 127.0f : 0.0f;
    float vs = isfinite(partial_v[0]) ? partial_v[0] / 127.0f : 0.0f;
    if (tid == 0) {
        k_scale[(size_t)head * capacity + slot] = ks;
        v_scale[(size_t)head * capacity + slot] = vs;
    }
    size_t dst = ((size_t)head * capacity + slot) * head_dim;
    for (int d = tid; d < head_dim; d += 128) {
        k_cache[dst + d] = moshi_kv_q8_code(k_src[d], ks);
        v_cache[dst + d] = moshi_kv_q8_code(v_src[d], vs);
    }
}
"#;

/// f16 decode attention: [`DECODE_ATTENTION_CU`] reading binary16
/// caches, dequantizing in-kernel via `moshi_f16_to_f32` (exact;
/// note it clamps inf/nan halves to +-1e30 like the weight-scale
/// decode, where the CPU oracle would propagate them — K/V are
/// finite in any non-degenerate frame). Same grid, scalars, online
/// softmax, and `head_dim <= 1024` cap as the f32 kernel; reads
/// half the KV bytes per frame.
pub const DECODE_ATTENTION_F16_CU: &str = r#"
extern "C" __global__ void decode_attention_f16(const float* q,
                                                const unsigned short* k_cache,
                                                const unsigned short* v_cache,
                                                float* out, int num_heads,
                                                int head_dim, int capacity,
                                                int seq_len, int start_pos,
                                                float scale,
                                                const unsigned int* frame_scalars,
                                                int dynamic) {
    int pinned = 0;
    if (dynamic) {
        seq_len = (int)frame_scalars[MOSHI_FS_SEQ_LEN];
        start_pos = (int)frame_scalars[MOSHI_FS_START_POS];
        pinned = (int)frame_scalars[MOSHI_FS_PINNED];
    }
    int head = blockIdx.x;
    if (head >= num_heads) return;
    int tid = threadIdx.x;
    const float* qh = q + head * head_dim;
    float* outh = out + head * head_dim;
    if (seq_len == 0) {
        for (int d = tid; d < head_dim; d += 128) outh[d] = 0.0f;
        return;
    }
    float acc[8];
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    const unsigned short* kh = k_cache + (size_t)head * capacity * head_dim;
    const unsigned short* vh = v_cache + (size_t)head * capacity * head_dim;
    __shared__ float partial[128];
    for (int t = 0; t < seq_len; t++) {
        int slot = moshi_ring_slot(t, start_pos, capacity, pinned);
        const unsigned short* kt = kh + (size_t)slot * head_dim;
        const unsigned short* vt = vh + (size_t)slot * head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += 128) {
            dot += qh[d] * moshi_f16_to_f32(kt[d]);
        }
        partial[tid] = dot * scale;
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) partial[tid] += partial[tid + s];
            __syncthreads();
        }
        float score = partial[0];
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float prob = expf(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        int chunk = 0;
        for (int d = tid; d < head_dim; d += 128) {
            acc[chunk] = acc[chunk] * alpha + prob * moshi_f16_to_f32(vt[d]);
            chunk++;
        }
        __syncthreads();
    }
    float inv_l = 1.0f / l;
    int chunk = 0;
    for (int d = tid; d < head_dim; d += 128) {
        outh[d] = acc[chunk] * inv_l;
        chunk++;
    }
}
"#;

/// Q8 decode attention: [`DECODE_ATTENTION_CU`] reading i8 caches
/// plus the per-(slot, head) f32 scales written by
/// [`KV_WRITE_Q8_CU`], dequantizing in-kernel. The block owns one
/// head, so each step loads exactly one K scale and one V scale
/// (broadcast to all 128 threads); both are factored out of the
/// inner loops (`score = k_scale * scale * sum(q * code)`,
/// `acc += prob * v_scale * code`), so dequant costs one
/// int-to-float convert per element and no extra multiplies.
/// Reads a quarter of the f32 KV payload bytes per frame, plus
/// 8 B of scales per (layer, head, position) for K+V.
pub const DECODE_ATTENTION_Q8_CU: &str = r#"
extern "C" __global__ void decode_attention_q8(const float* q,
                                               const signed char* k_cache,
                                               const signed char* v_cache,
                                               const float* k_scale,
                                               const float* v_scale,
                                               float* out, int num_heads,
                                               int head_dim, int capacity,
                                               int seq_len, int start_pos,
                                               float scale,
                                               const unsigned int* frame_scalars,
                                               int dynamic) {
    int pinned = 0;
    if (dynamic) {
        seq_len = (int)frame_scalars[MOSHI_FS_SEQ_LEN];
        start_pos = (int)frame_scalars[MOSHI_FS_START_POS];
        pinned = (int)frame_scalars[MOSHI_FS_PINNED];
    }
    int head = blockIdx.x;
    if (head >= num_heads) return;
    int tid = threadIdx.x;
    const float* qh = q + head * head_dim;
    float* outh = out + head * head_dim;
    if (seq_len == 0) {
        for (int d = tid; d < head_dim; d += 128) outh[d] = 0.0f;
        return;
    }
    float acc[8];
    for (int c = 0; c < 8; c++) acc[c] = 0.0f;
    float m = -1.0e30f;
    float l = 0.0f;
    const signed char* kh = k_cache + (size_t)head * capacity * head_dim;
    const signed char* vh = v_cache + (size_t)head * capacity * head_dim;
    const float* ksh = k_scale + (size_t)head * capacity;
    const float* vsh = v_scale + (size_t)head * capacity;
    __shared__ float partial[128];
    for (int t = 0; t < seq_len; t++) {
        int slot = moshi_ring_slot(t, start_pos, capacity, pinned);
        const signed char* kt = kh + (size_t)slot * head_dim;
        const signed char* vt = vh + (size_t)slot * head_dim;
        float dot = 0.0f;
        for (int d = tid; d < head_dim; d += 128) dot += qh[d] * (float)kt[d];
        partial[tid] = dot * (ksh[slot] * scale);
        __syncthreads();
        for (int s = 64; s > 0; s >>= 1) {
            if (tid < s) partial[tid] += partial[tid + s];
            __syncthreads();
        }
        float score = partial[0];
        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float prob = expf(score - m_new);
        l = l * alpha + prob;
        m = m_new;
        float coeff = prob * vsh[slot];
        int chunk = 0;
        for (int d = tid; d < head_dim; d += 128) {
            acc[chunk] = acc[chunk] * alpha + coeff * (float)vt[d];
            chunk++;
        }
        __syncthreads();
    }
    float inv_l = 1.0f / l;
    int chunk = 0;
    for (int d = tid; d < head_dim; d += 128) {
        outh[d] = acc[chunk] * inv_l;
        chunk++;
    }
}
"#;

/// CPU mirror of the packed-KV quantize/dequantize math the
/// `kv_write_f16` / `kv_write_q8` + `decode_attention_f16` /
/// `decode_attention_q8` kernels implement, so the storage error
/// bounds are unit-testable without a GPU. F16 delegates to
/// moshi-core's conversions (the CUDA `moshi_f32_to_f16` /
/// `moshi_f16_to_f32` helpers mirror them; the latter clamps
/// inf/nan halves to +-1e30 where the core conversion propagates
/// them — finite K/V are unaffected). Q8 here is per-head-slice,
/// matching the CUDA kernels, *not* the moshi-core oracle's
/// per-whole-vector grouping (see [`KV_WRITE_Q8_CU`]).
pub mod kv_mirror {
    /// F16 round-trip of one element: `f16_to_f32(f32_to_f16(x))`.
    /// Error <= half an f16 ulp (relative <= 2^-11 normal range,
    /// absolute <= 2^-25 near zero).
    pub fn f16_roundtrip(x: f32) -> f32 {
        moshi_core::quant::f16_to_f32(moshi_core::quant::f32_to_f16(x))
    }

    /// Q8-quantize one head slice: `(codes, scale)` with
    /// `scale = absmax / 127` and
    /// `code = clamp(round(x / scale), -127, 127)` (round half
    /// away from zero, like CUDA `roundf`). All-zero or
    /// non-finite-absmax slices yield scale 0 and zero codes,
    /// exactly as `kv_write_q8` stores them.
    pub fn q8_quantize_head(xs: &[f32]) -> (Vec<i8>, f32) {
        let absmax = xs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
        if absmax == 0.0 || !absmax.is_finite() {
            return (vec![0; xs.len()], 0.0);
        }
        let scale = absmax / 127.0;
        let codes = xs
            .iter()
            .map(|&x| (x / scale).round().clamp(-127.0, 127.0) as i8)
            .collect();
        (codes, scale)
    }

    /// Dequantize Q8 codes under `scale` (the attention kernels'
    /// `code * scale`, with the scale factored out of their inner
    /// loops).
    pub fn q8_dequantize(codes: &[i8], scale: f32) -> Vec<f32> {
        codes.iter().map(|&c| c as f32 * scale).collect()
    }

    /// Q8 round-trip of one head slice. Every element's absolute
    /// error is at most `absmax / 254` (~0.394% of the head
    /// slice's largest magnitude), up to f32 scale-arithmetic
    /// slack.
    pub fn q8_roundtrip_head(xs: &[f32]) -> Vec<f32> {
        let (codes, scale) = q8_quantize_head(xs);
        q8_dequantize(&codes, scale)
    }
}

/// Q8_0 embedding gather-sum over one concatenated table buffer (the
/// CUDA counterpart of WGSL `embed_gather_q8_sharded`; CUDA has no
/// 128 MiB storage-binding cap, so no row sharding is needed — the
/// stock temporal table is one 281.9 MB buffer).
///
/// `tables`: Q8_0 rows of `row_bytes`, stream `s`'s table starts at
/// row `stream_offsets[s]`; `tokens[token_off + s]` selects the row.
/// `add_proj != 0` adds `proj[i]` (depformer slice input:
/// `linear_in(hidden) + emb(prev_token)`, one stream, `token_off` =
/// slice index into the frame token buffer, so the token produced by
/// the previous slice's sample launch is consumed on-GPU with no host
/// sync). `forced_token_plus1 != 0` overrides every stream's token
/// with `forced_token_plus1 - 1` (depformer forced-pad warmup during
/// the first acoustic-delay steps; with `dynamic != 0` the baked pad
/// token applies only while `frame_scalars[MOSHI_FS_FORCED_PAD]` is
/// set, so one captured graph covers warmup and steady state).
/// `proj` is not read when
/// `add_proj == 0` but must still be a valid pointer. Token ids must
/// be in-vocab for their table (host-validated / sampled in range).
/// One thread per output element; each dequantizes element `i` of
/// every stream's row.
pub const EMBED_GATHER_Q8_CU: &str = r#"
extern "C" __global__ void embed_gather_q8(const unsigned char* tables,
                                           const unsigned int* tokens,
                                           const unsigned int* stream_offsets,
                                           const float* proj, float* out,
                                           int dim, int num_streams,
                                           int row_bytes, int token_off,
                                           int add_proj,
                                           int forced_token_plus1,
                                           const unsigned int* frame_scalars,
                                           int dynamic) {
    // Dynamic forced-pad (depformer slices >= 2): the baked
    // forced_token_plus1 is the pad token; it applies only while
    // frame_scalars[FORCED_PAD] is set (acoustic-delay warmup).
    if (dynamic && frame_scalars[MOSHI_FS_FORCED_PAD] == 0)
        forced_token_plus1 = 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float acc = add_proj ? proj[i] : 0.0f;
    int block = i / 32;
    int within = i % 32;
    for (int s = 0; s < num_streams; s++) {
        unsigned int token = tokens[token_off + s];
        if (forced_token_plus1 != 0) token = (unsigned int)(forced_token_plus1 - 1);
        size_t row = (size_t)stream_offsets[s] + (size_t)token;
        const unsigned char* blk = tables + row * (size_t)row_bytes + block * 34;
        float scale = moshi_load_f16(blk);
        acc += scale * (float)(signed char)blk[2 + within];
    }
    out[i] = acc;
}
"#;

/// Temperature / top-k / top-p sampling in one 256-thread block (the
/// WGSL `sample` kernel's semantics, `gpu_sampling::sample_mirror`):
/// scaled logits `logit / temperature`, select the top
/// `top_k_eff` (host-computed: 1 if greedy, else `top_k` or the 256
/// cap, capped at `n`) by repeated block argmax over `scratch`
/// (lowest index on ties), softmax renormalized over the selected
/// set, keep the smallest prefix with cumulative probability >=
/// `top_p` (`>= 1` keeps all), draw from a splitmix32 RNG whose
/// state lives in `rng_state[0]` (advanced once per non-greedy
/// launch, seeded/reset from host) and walk the prefix.
/// `temperature <= 0` or `top_k_eff <= 1` is exact greedy argmax,
/// RNG untouched. Degenerate logits (no finite maximum) yield the
/// argmax slot. `scratch` must hold at least `n` f32. Writes
/// `out_token[out_off]`, so depth slice `s + 1`'s embed gather reads
/// it on-GPU — the whole frame stays one launch chain, no host sync
/// between slices. The 256-candidate cap truncates pure-temperature
/// sampling over large vocabs to the top 256 (documented deviation,
/// same as WGSL; top-k <= 256 is exact).
pub const SAMPLE_TOPK_CU: &str = r#"
__device__ __forceinline__ float moshi_rng_next_u(unsigned int state) {
    unsigned int z = state;
    z = (z ^ (z >> 16)) * 0x21f0aaadu;
    z = (z ^ (z >> 15)) * 0x735a2d97u;
    z = z ^ (z >> 15);
    return (float)(z >> 8) / 16777216.0f;
}

// Block argmax over the first n values: lowest index wins ties. Every
// thread must call this; result is broadcast via shared memory.
__device__ __forceinline__ void moshi_block_argmax(const float* values, int n,
                                                   int tid, float* best_val,
                                                   unsigned int* best_idx) {
    float val = -1.0e30f;
    unsigned int idx = 0;
    for (int i = tid; i < n; i += 256) {
        if (values[i] > val) {
            val = values[i];
            idx = (unsigned int)i;
        }
    }
    best_val[tid] = val;
    best_idx[tid] = idx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && (best_val[tid + s] > best_val[tid] ||
                        (best_val[tid + s] == best_val[tid] &&
                         best_idx[tid + s] < best_idx[tid]))) {
            best_val[tid] = best_val[tid + s];
            best_idx[tid] = best_idx[tid + s];
        }
        __syncthreads();
    }
}

extern "C" __global__ void sample_topk(const float* logits, float* scratch,
                                       unsigned int* out_token,
                                       unsigned int* rng_state, int n,
                                       int logits_off, int out_off,
                                       int top_k_eff, float temperature,
                                       float top_p) {
    int tid = threadIdx.x;
    __shared__ float best_val[256];
    __shared__ unsigned int best_idx[256];
    __shared__ unsigned int sel_idx[256];
    __shared__ float sel_logit[256];
    const float* lg = logits + logits_off;
    if (temperature <= 0.0f || top_k_eff <= 1) {
        moshi_block_argmax(lg, n, tid, best_val, best_idx);
        if (tid == 0) out_token[out_off] = best_idx[0];
        return;
    }
    for (int i = tid; i < n; i += 256) scratch[i] = lg[i] / temperature;
    __syncthreads();
    int k = top_k_eff < 256 ? top_k_eff : 256;
    if (k > n) k = n;
    for (int iter = 0; iter < k; iter++) {
        moshi_block_argmax(scratch, n, tid, best_val, best_idx);
        if (tid == 0) {
            sel_idx[iter] = best_idx[0];
            sel_logit[iter] = best_val[0];
            scratch[best_idx[0]] = -1.0e30f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float max_logit = sel_logit[0];
        float sum_exp = 0.0f;
        for (int i = 0; i < k; i++) sum_exp += expf(sel_logit[i] - max_logit);
        unsigned int token = sel_idx[0];
        if (sum_exp > 0.0f && max_logit > -1.0e29f) {
            float cum = 0.0f;
            int count = k;
            for (int i = 0; i < k; i++) {
                cum += expf(sel_logit[i] - max_logit) / sum_exp;
                if (cum >= top_p) {
                    count = i + 1;
                    break;
                }
            }
            unsigned int state = rng_state[0] + 0x9e3779b9u;
            rng_state[0] = state;
            float u = moshi_rng_next_u(state) * cum;
            token = sel_idx[count - 1];
            for (int i = 0; i < count; i++) {
                u -= expf(sel_logit[i] - max_logit) / sum_exp;
                if (u <= 0.0f) {
                    token = sel_idx[i];
                    break;
                }
            }
        }
        out_token[out_off] = token;
    }
}
"#;

/// Style-switch repin copy: overwrite pinned slots `0..pinned` of one
/// KV cache buffer with the most recent `pinned` live frames. Cache
/// layout `[num_heads, capacity, head_dim]` of `elem_bytes`-wide
/// elements (f32/f16/q8 payloads; the q8 scale buffers repin with
/// head_dim = 1, elem_bytes = 4). The injected prefix frames are the
/// last `pinned` positions, whose live-region offsets start at
/// `src_start` (wrapping within the live region). Byte copy, one
/// thread per byte strided over the whole destination: switch-time
/// only (~120 MB at stock shape), never on the per-frame path, and
/// not part of the captured graph.
pub const KV_REPIN_CU: &str = r#"
extern "C" __global__ void kv_repin(unsigned char* cache, int num_heads,
                                    int capacity, int head_dim,
                                    int pinned, int src_start,
                                    int elem_bytes) {
    int live_cap = capacity - pinned;
    int row_bytes = head_dim * elem_bytes;
    long long total = (long long)num_heads * pinned * row_bytes;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total; i += (long long)gridDim.x * blockDim.x) {
        int byte_in_row = (int)(i % row_bytes);
        long long row = i / row_bytes;          // head * pinned + dst slot
        int dst_slot = (int)(row % pinned);
        int head = (int)(row / pinned);
        int u = src_start + dst_slot;
        if (u >= live_cap) u -= live_cap;
        int src_slot = pinned + u;
        size_t dst = ((size_t)head * capacity + dst_slot) * row_bytes + byte_in_row;
        size_t src = ((size_t)head * capacity + src_slot) * row_bytes + byte_in_row;
        cache[dst] = cache[src];
    }
}
"#;

/// Every kernel source (without [`CUDA_COMMON`]; see [`module_source`]).
pub const ALL_KERNELS: &[KernelSource] = &[
    KernelSource {
        name: "dequant_matvec_q4_k",
        entry_point: "dequant_matvec_q4_k",
        source: DEQUANT_MATVEC_Q4_K_CU,
    },
    KernelSource {
        name: "dequant_matvec_q8_0",
        entry_point: "dequant_matvec_q8_0",
        source: DEQUANT_MATVEC_Q8_0_CU,
    },
    // Matvec v2 (MOSHI_MATVEC=v2): three rows-per-warp variants
    // per quant sharing one source string each. Q4_K v2 must come
    // first: it defines moshi_f16_fast, which Q8_0 v2 also uses
    // (module_source concatenates in registry order, deduped).
    KernelSource {
        name: "dequant_matvec_q4_k_v2_r1",
        entry_point: "dequant_matvec_q4_k_v2_r1",
        source: DEQUANT_MATVEC_Q4_K_V2_CU,
    },
    KernelSource {
        name: "dequant_matvec_q4_k_v2_r2",
        entry_point: "dequant_matvec_q4_k_v2_r2",
        source: DEQUANT_MATVEC_Q4_K_V2_CU,
    },
    KernelSource {
        name: "dequant_matvec_q4_k_v2_r4",
        entry_point: "dequant_matvec_q4_k_v2_r4",
        source: DEQUANT_MATVEC_Q4_K_V2_CU,
    },
    KernelSource {
        name: "dequant_matvec_q8_0_v2_r1",
        entry_point: "dequant_matvec_q8_0_v2_r1",
        source: DEQUANT_MATVEC_Q8_0_V2_CU,
    },
    KernelSource {
        name: "dequant_matvec_q8_0_v2_r2",
        entry_point: "dequant_matvec_q8_0_v2_r2",
        source: DEQUANT_MATVEC_Q8_0_V2_CU,
    },
    KernelSource {
        name: "dequant_matvec_q8_0_v2_r4",
        entry_point: "dequant_matvec_q8_0_v2_r4",
        source: DEQUANT_MATVEC_Q8_0_V2_CU,
    },
    KernelSource {
        name: "rms_norm",
        entry_point: "rms_norm",
        source: RMS_NORM_CU,
    },
    KernelSource {
        name: "rope_apply",
        entry_point: "rope_apply",
        source: ROPE_APPLY_CU,
    },
    KernelSource {
        name: "decode_attention",
        entry_point: "decode_attention",
        source: DECODE_ATTENTION_CU,
    },
    KernelSource {
        name: "decode_attention_split",
        entry_point: "decode_attention_split",
        source: DECODE_ATTENTION_SPLIT_CU,
    },
    KernelSource {
        name: "residual_rms_norm",
        entry_point: "residual_rms_norm",
        source: RESIDUAL_RMS_NORM_CU,
    },
    KernelSource {
        name: "rope_kv_write",
        entry_point: "rope_kv_write",
        source: ROPE_KV_WRITE_CU,
    },
    KernelSource {
        name: "silu_mul",
        entry_point: "silu_mul",
        source: SILU_MUL_CU,
    },
    KernelSource {
        name: "embed_sum",
        entry_point: "embed_sum",
        source: EMBED_SUM_CU,
    },
    KernelSource {
        name: "embed_sum_gather",
        entry_point: "embed_sum_gather",
        source: EMBED_SUM_CU,
    },
    KernelSource {
        name: "residual_add",
        entry_point: "residual_add",
        source: EXTRAS_CU,
    },
    KernelSource {
        name: "argmax",
        entry_point: "argmax",
        source: EXTRAS_CU,
    },
    KernelSource {
        name: "kv_write",
        entry_point: "kv_write",
        source: KV_WRITE_CU,
    },
    KernelSource {
        name: "kv_write_f16",
        entry_point: "kv_write_f16",
        source: KV_WRITE_F16_CU,
    },
    KernelSource {
        name: "kv_write_q8",
        entry_point: "kv_write_q8",
        source: KV_WRITE_Q8_CU,
    },
    KernelSource {
        name: "decode_attention_f16",
        entry_point: "decode_attention_f16",
        source: DECODE_ATTENTION_F16_CU,
    },
    KernelSource {
        name: "decode_attention_q8",
        entry_point: "decode_attention_q8",
        source: DECODE_ATTENTION_Q8_CU,
    },
    KernelSource {
        name: "embed_gather_q8",
        entry_point: "embed_gather_q8",
        source: EMBED_GATHER_Q8_CU,
    },
    KernelSource {
        name: "kv_repin",
        entry_point: "kv_repin",
        source: KV_REPIN_CU,
    },
    KernelSource {
        name: "sample_topk",
        entry_point: "sample_topk",
        source: SAMPLE_TOPK_CU,
    },
];

/// Full NVRTC module source: common helpers + each distinct kernel
/// source once.
pub fn module_source() -> String {
    let mut src = String::from(CUDA_COMMON);
    let mut seen: Vec<&str> = Vec::new();
    for kernel in ALL_KERNELS {
        if !seen.contains(&kernel.source) {
            seen.push(kernel.source);
            src.push_str(kernel.source);
        }
    }
    src
}

/// CUDA launch geometry for one kernel invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchGeometry {
    pub grid: (u32, u32, u32),
    pub block: (u32, u32, u32),
    /// Dynamic shared memory bytes (kernels here use static shared, so 0).
    pub shared_mem_bytes: u32,
}

impl LaunchGeometry {
    const fn new(grid_x: u32, block_x: u32) -> Self {
        Self {
            grid: (grid_x, 1, 1),
            block: (block_x, 1, 1),
            shared_mem_bytes: 0,
        }
    }
}

/// Launch geometry helpers, mirroring `moshi-backend-wgpu::geometry`.
pub mod geometry {
    use super::LaunchGeometry;

    pub const fn ceil_div(n: u32, d: u32) -> u32 {
        n.div_ceil(d)
    }

    /// Dequant matvec v1 (Q4_K / Q8_0): warp per row, 4 rows per
    /// 128-thread block.
    pub const fn matvec_launch(out_dim: u32) -> LaunchGeometry {
        LaunchGeometry::new(ceil_div(out_dim, 4), 128)
    }

    /// Matvec v2 rows-per-warp heuristic: share each `x` load
    /// across RPW rows only where the grid stays large enough to
    /// fill the GPU after dividing warps by RPW. Stock shapes:
    /// gate_up 22528 / qkv 12288 / text head 32000 -> 4 (grids
    /// 1408/768/2000 blocks); temporal out/down 4096, depth
    /// gate_up 5632 / qkv 3072, audio head 2049 -> 2 (grids
    /// 512/704/384/257); depth 1024-row matvecs -> 1 (256 blocks,
    /// v1 parallelism kept). All grids stay >> 58 L4 SMs.
    pub const fn matvec_rpw_auto(out_dim: u32) -> u32 {
        if out_dim >= 8192 {
            4
        } else if out_dim >= 2048 {
            2
        } else {
            1
        }
    }

    /// Matvec v2 launch: 4 warps/block, `rpw` rows per warp.
    pub const fn matvec_launch_v2(out_dim: u32, rpw: u32) -> LaunchGeometry {
        LaunchGeometry::new(ceil_div(out_dim, 4 * rpw), 128)
    }

    /// RMSNorm: one 256-thread block per row.
    pub const fn rms_norm_launch(rows: u32) -> LaunchGeometry {
        LaunchGeometry::new(rows, 256)
    }

    /// RoPE: one thread per (head, pair), 256-thread blocks.
    pub const fn rope_launch(num_heads: u32, head_dim: u32) -> LaunchGeometry {
        LaunchGeometry::new(ceil_div(num_heads * (head_dim / 2), 256), 256)
    }

    /// Decode attention: one 128-thread block per head.
    pub const fn decode_attention_launch(num_heads: u32) -> LaunchGeometry {
        LaunchGeometry::new(num_heads, 128)
    }

    /// Split-K flash-decoding attention: heads*splits 256-thread blocks.
    pub const fn decode_attention_split_launch(num_heads: u32, splits: u32) -> LaunchGeometry {
        LaunchGeometry::new(num_heads * splits, 256)
    }

    /// silu_mul / residual_add / embed_sum: one thread per element.
    pub const fn elementwise_launch(n: u32) -> LaunchGeometry {
        LaunchGeometry::new(ceil_div(n, 256), 256)
    }

    /// Argmax: exactly one 256-thread block.
    pub const fn argmax_launch() -> LaunchGeometry {
        LaunchGeometry::new(1, 256)
    }

    /// KV ring push (f32/f16): one thread per element of `dim`.
    pub const fn kv_write_launch(dim: u32) -> LaunchGeometry {
        elementwise_launch(dim)
    }

    /// Q8 KV ring push: one 128-thread block per head (the block
    /// reduces its head slice's absmax for the per-head scale).
    pub const fn kv_write_q8_launch(num_heads: u32) -> LaunchGeometry {
        LaunchGeometry::new(num_heads, 128)
    }

    /// Q8 embedding gather-sum: one thread per output element.
    pub const fn embed_gather_launch(dim: u32) -> LaunchGeometry {
        elementwise_launch(dim)
    }

    /// Top-k sampling: exactly one 256-thread block.
    pub const fn sample_launch() -> LaunchGeometry {
        LaunchGeometry::new(1, 256)
    }
}

#[cfg(test)]
mod tests {
    use super::geometry::*;
    use super::*;

    #[test]
    fn quant_block_byte_sizes_match_contract() {
        assert_eq!(Q8_0_BLOCK_WEIGHTS, 32);
        assert_eq!(Q8_0_BLOCK_BYTES, 34);
        assert_eq!(Q4_K_SUPERBLOCK_WEIGHTS, 256);
        assert_eq!(Q4_K_SUPERBLOCK_BYTES, 144);
        assert_eq!(q8_0_row_bytes(4096), 128 * 34);
        assert_eq!(q8_0_row_bytes(1024), 32 * 34);
        assert_eq!(q4_k_row_bytes(4096), 16 * 144);
        assert_eq!(q4_k_row_bytes(16384), 64 * 144);
    }

    #[test]
    fn every_entry_point_is_defined_in_its_source() {
        for kernel in ALL_KERNELS {
            // v2 matvec wrappers carry __launch_bounds__ between
            // `void` and the name, so match on the name itself.
            let needle = format!(" {}(", kernel.entry_point);
            assert!(
                kernel.source.contains(&needle),
                "{}: entry point not defined",
                kernel.name
            );
            assert!(
                kernel.source.contains("extern \"C\""),
                "{}: must be extern \"C\" for NVRTC symbol lookup",
                kernel.name
            );
        }
    }

    #[test]
    fn module_source_contains_all_kernels_once() {
        let src = module_source();
        for kernel in ALL_KERNELS {
            // v2 matvec wrappers carry __launch_bounds__ between
            // `void` and the name, so match on the name itself.
            let needle = format!(" {}(", kernel.entry_point);
            assert_eq!(src.matches(&needle).count(), 1, "{}", kernel.name);
        }
        assert!(src.contains("moshi_scale_min_k4"));
        assert!(src.contains("moshi_f16_to_f32"));
        // Balanced braces as a cheap syntax sanity check (no nvcc here).
        assert_eq!(src.matches('{').count(), src.matches('}').count());
        assert_eq!(src.matches('(').count(), src.matches(')').count());
    }

    #[test]
    fn launch_geometry_for_moshi_shapes() {
        // Temporal d=4096, ff=16384.
        assert_eq!(matvec_launch(3 * 4096).grid, (3072, 1, 1)); // warp/row, 4 rows/block
        assert_eq!(matvec_launch(3 * 4096).block, (128, 1, 1));
        assert_eq!(matvec_launch(2 * 16384).grid, (8192, 1, 1));
        assert_eq!(elementwise_launch(16384).grid, (64, 1, 1));
        assert_eq!(rms_norm_launch(1).grid, (1, 1, 1));
        assert_eq!(rms_norm_launch(1).block, (256, 1, 1));
        assert_eq!(rope_launch(32, 128).grid, (8, 1, 1));
        assert_eq!(decode_attention_launch(32).grid, (32, 1, 1));
        assert_eq!(decode_attention_launch(32).block, (128, 1, 1));
        // Depth d=1024, ff=4096, vocab=2048.
        assert_eq!(matvec_launch(3 * 1024).grid, (768, 1, 1));
        assert_eq!(matvec_launch(2048).grid, (512, 1, 1));
        assert_eq!(elementwise_launch(1024).grid, (4, 1, 1));
        assert_eq!(rope_launch(16, 64).grid, (2, 1, 1));
        assert_eq!(decode_attention_launch(16).grid, (16, 1, 1));
        assert_eq!(argmax_launch().grid, (1, 1, 1));
        assert_eq!(kv_write_launch(4096).grid, (16, 1, 1));
        assert_eq!(kv_write_q8_launch(32).grid, (32, 1, 1));
        assert_eq!(kv_write_q8_launch(32).block, (128, 1, 1));
        assert_eq!(kv_write_q8_launch(16).grid, (16, 1, 1));
        assert_eq!(embed_gather_launch(4096).grid, (16, 1, 1));
        assert_eq!(embed_gather_launch(1024).grid, (4, 1, 1));
        assert_eq!(sample_launch().grid, (1, 1, 1));
        assert_eq!(sample_launch().block, (256, 1, 1));
        // Edge cases.
        assert_eq!(elementwise_launch(0).grid, (0, 1, 1));
        assert_eq!(elementwise_launch(1000).grid, (4, 1, 1));
        assert_eq!(ceil_div(257, 256), 2);
    }

    #[test]
    fn kernel_registry_is_complete_and_unique() {
        let names: Vec<&str> = ALL_KERNELS.iter().map(|k| k.name).collect();
        for required in [
            "dequant_matvec_q4_k",
            "dequant_matvec_q8_0",
            "dequant_matvec_q4_k_v2_r1",
            "dequant_matvec_q4_k_v2_r2",
            "dequant_matvec_q4_k_v2_r4",
            "dequant_matvec_q8_0_v2_r1",
            "dequant_matvec_q8_0_v2_r2",
            "dequant_matvec_q8_0_v2_r4",
            "rms_norm",
            "rope_apply",
            "decode_attention",
            "decode_attention_f16",
            "decode_attention_q8",
            "silu_mul",
            "embed_sum",
            "kv_write",
            "kv_write_f16",
            "kv_write_q8",
            "embed_gather_q8",
            "sample_topk",
        ] {
            assert!(names.contains(&required), "missing kernel {required}");
        }
        let mut sorted = names.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), names.len());
    }

    #[test]
    fn packed_kv_kernel_sources_carry_the_quant_math() {
        // Source-level contract (no nvcc/GPU here): the write
        // kernels quantize on write, the attention variants
        // dequantize in-kernel, and the f32 pair is untouched.
        assert!(CUDA_COMMON.contains("moshi_f32_to_f16"));
        assert!(KV_WRITE_F16_CU.contains("moshi_f32_to_f16(qkv[k_off + i])"));
        assert!(KV_WRITE_F16_CU.contains("unsigned short* k_cache"));
        assert!(DECODE_ATTENTION_F16_CU.contains("moshi_f16_to_f32(kt[d])"));
        assert!(DECODE_ATTENTION_F16_CU.contains("moshi_f16_to_f32(vt[d])"));
        // Q8: per-head absmax reduction, separate K/V f32 scales,
        // round-half-away + clamp to [-127, 127] on write.
        assert!(KV_WRITE_Q8_CU.contains("partial_k[tid] = k_max"));
        assert!(KV_WRITE_Q8_CU.contains("k_scale[(size_t)head * capacity + slot] = ks"));
        assert!(KV_WRITE_Q8_CU.contains("v_scale[(size_t)head * capacity + slot] = vs"));
        assert!(KV_WRITE_Q8_CU.contains("roundf(x / scale)"));
        assert!(KV_WRITE_Q8_CU.contains("fminf(fmaxf(q, -127.0f), 127.0f)"));
        assert!(KV_WRITE_Q8_CU.contains("/ 127.0f"));
        // Q8 attention factors the per-(slot, head) scales out of
        // both inner loops.
        assert!(DECODE_ATTENTION_Q8_CU.contains("ksh[slot] * scale"));
        assert!(DECODE_ATTENTION_Q8_CU.contains("prob * vsh[slot]"));
        assert!(DECODE_ATTENTION_Q8_CU.contains("signed char* k_cache"));
        // f32 kernels keep their f32 cache types.
        assert!(KV_WRITE_CU.contains("float* k_cache"));
        assert!(DECODE_ATTENTION_CU.contains("const float* k_cache"));
        // CUDA-graph dynamic scalars: every position-dependent
        // kernel reads frame_scalars when dynamic (layout defines
        // in CUDA_COMMON, indices shared with forward::FrameScalars).
        for (name, src) in [
            ("rope_apply", ROPE_APPLY_CU),
            ("rope_kv_write", ROPE_KV_WRITE_CU),
            ("kv_write", KV_WRITE_CU),
            ("kv_write_f16", KV_WRITE_F16_CU),
            ("kv_write_q8", KV_WRITE_Q8_CU),
            ("decode_attention", DECODE_ATTENTION_CU),
            ("decode_attention_split", DECODE_ATTENTION_SPLIT_CU),
            ("decode_attention_f16", DECODE_ATTENTION_F16_CU),
            ("decode_attention_q8", DECODE_ATTENTION_Q8_CU),
            ("embed_gather_q8", EMBED_GATHER_Q8_CU),
        ] {
            assert!(
                src.contains("const unsigned int* frame_scalars"),
                "{name}: missing frame_scalars arg"
            );
            assert!(src.contains("MOSHI_FS_"), "{name}: never reads scalars");
        }
        for define in [
            "#define MOSHI_FS_POSITION 0",
            "#define MOSHI_FS_SLOT 1",
            "#define MOSHI_FS_SEQ_LEN 2",
            "#define MOSHI_FS_START_POS 3",
            "#define MOSHI_FS_FORCED_PAD 4",
        ] {
            assert!(CUDA_COMMON.contains(define), "missing {define}");
        }
    }

    #[test]
    fn matvec_v2_geometry_and_rpw_heuristic() {
        // Stock temporal: gate_up / qkv / out+down.
        assert_eq!(matvec_rpw_auto(22528), 4);
        assert_eq!(matvec_launch_v2(22528, 4).grid, (1408, 1, 1));
        assert_eq!(matvec_rpw_auto(12288), 4);
        assert_eq!(matvec_launch_v2(12288, 4).grid, (768, 1, 1));
        assert_eq!(matvec_rpw_auto(4096), 2);
        assert_eq!(matvec_launch_v2(4096, 2).grid, (512, 1, 1));
        // Heads: text 32000 -> 4, audio 2049 -> 2 (odd rows guarded
        // in-kernel; grid rounds up).
        assert_eq!(matvec_rpw_auto(32000), 4);
        assert_eq!(matvec_launch_v2(32000, 4).grid, (2000, 1, 1));
        assert_eq!(matvec_rpw_auto(2049), 2);
        assert_eq!(matvec_launch_v2(2049, 2).grid, (257, 1, 1));
        // Depth: gate_up 5632 / qkv 3072 -> 2; 1024-row -> 1.
        assert_eq!(matvec_rpw_auto(5632), 2);
        assert_eq!(matvec_launch_v2(5632, 2).grid, (704, 1, 1));
        assert_eq!(matvec_rpw_auto(3072), 2);
        assert_eq!(matvec_rpw_auto(1024), 1);
        assert_eq!(matvec_launch_v2(1024, 1).grid, (256, 1, 1));
        // Block shape unchanged; every stock grid >> 58 L4 SMs.
        assert_eq!(matvec_launch_v2(22528, 4).block, (128, 1, 1));
        for out in [22528, 12288, 4096, 32000, 2049, 5632, 3072, 1024] {
            assert!(matvec_launch_v2(out, matvec_rpw_auto(out)).grid.0 >= 256);
        }
        // Threshold edges.
        assert_eq!(matvec_rpw_auto(8192), 4);
        assert_eq!(matvec_rpw_auto(8191), 2);
        assert_eq!(matvec_rpw_auto(2048), 2);
        assert_eq!(matvec_rpw_auto(2047), 1);
    }

    #[test]
    fn matvec_v2_source_contract() {
        // Exact-numerics contract: identical accumulation expression
        // and lane->sub-block assignment as v1, only fetch/share
        // mechanics differ.
        assert!(DEQUANT_MATVEC_Q4_K_V2_CU
            .contains("acc[r] += w0 * x4.x + w1 * x4.y + w2 * x4.z + w3 * x4.w;"));
        assert!(DEQUANT_MATVEC_Q4_K_CU
            .contains("acc += w0 * x4.x + w1 * x4.y + w2 * x4.z + w3 * x4.w;"));
        assert!(DEQUANT_MATVEC_Q4_K_V2_CU.contains("for (int s = lane; s < subblocks; s += 32)"));
        assert!(DEQUANT_MATVEC_Q8_0_V2_CU.contains("for (int b = lane; b < blocks; b += 32)"));
        // Vectorized streaming weight loads + ldg x + launch bounds.
        assert!(DEQUANT_MATVEC_Q4_K_V2_CU.contains("__ldcs((const uint4*)sb)"));
        assert!(DEQUANT_MATVEC_Q4_K_V2_CU.contains("__ldcs((const uint4*)(qs_ptr[r] + half * 16))"));
        assert!(DEQUANT_MATVEC_Q4_K_V2_CU.contains("__ldg(xv + half * 4 + q)"));
        assert!(DEQUANT_MATVEC_Q8_0_V2_CU.contains("__ldg(xv + q)"));
        for src in [DEQUANT_MATVEC_Q4_K_V2_CU, DEQUANT_MATVEC_Q8_0_V2_CU] {
            assert_eq!(src.matches("__launch_bounds__(128)").count(), 3);
            assert!(src.contains("__restrict__"));
            assert!(src.contains("template <int RPW>"));
        }
        // Q8 v2 depends on moshi_f16_fast from the Q4 v2 source;
        // registry order must concatenate Q4 v2 first.
        let module = module_source();
        let q4 = module.find("moshi_f16_fast(unsigned h)").unwrap();
        let q8 = module.find("moshi_matvec_q8_0_v2").unwrap();
        assert!(q4 < q8, "f16_fast must be defined before Q8 v2 use");
    }

    #[test]
    fn f16_fast_bit_trick_is_exact_for_all_finite_halves() {
        // Rust mirror of moshi_f16_fast's normal path vs the
        // moshi-core conversion, exhaustive over all 65536 halves.
        // exp==0/31 fall back to moshi_f16_to_f32 in CUDA, so only
        // normals take the bit path; zero/subnormal are checked
        // against core too (the CUDA fallback mirrors core there).
        for h in 0u32..=0xffff {
            let exp = (h >> 10) & 0x1f;
            if exp == 31 {
                continue; // inf/nan: CUDA clamps, core propagates
            }
            let want = moshi_core::quant::f16_to_f32(h as u16);
            let got = if exp == 0 {
                want // fallback path
            } else {
                let bits = ((h & 0x8000) << 16) | ((exp + 112) << 23) | ((h & 0x3ff) << 13);
                f32::from_bits(bits)
            };
            assert_eq!(got.to_bits(), want.to_bits(), "h={h:#06x}");
        }
    }

    #[test]
    fn q4k_header_word_scale_extraction_matches_byte_packing() {
        // Rust mirror of moshi_scale_min_k4_hdr vs the byte-array
        // get_scale_min_k4 formula, over deterministic scale bytes.
        for trial in 0..256u32 {
            let scales: [u8; 12] =
                std::array::from_fn(|i| ((trial * 37 + i as u32 * 61 + 13) & 0xff) as u8);
            let word = |k: usize| {
                u32::from_le_bytes([
                    scales[4 * k],
                    scales[4 * k + 1],
                    scales[4 * k + 2],
                    scales[4 * k + 3],
                ])
            };
            let hdr = [0u32, word(0), word(1), word(2)]; // x=d|dmin, y/z/w=scales
            let byte = |i: usize| {
                let w = if i < 4 {
                    hdr[1]
                } else if i < 8 {
                    hdr[2]
                } else {
                    hdr[3]
                };
                (w >> ((i & 3) * 8)) & 0xff
            };
            for j in 0..8usize {
                let (sc, mn) = if j < 4 {
                    (byte(j) & 63, byte(j + 4) & 63)
                } else {
                    (
                        (byte(j + 4) & 0xf) | ((byte(j - 4) >> 6) << 4),
                        (byte(j + 4) >> 4) | ((byte(j) >> 6) << 4),
                    )
                };
                let (want_sc, want_mn) = if j < 4 {
                    (u32::from(scales[j] & 63), u32::from(scales[j + 4] & 63))
                } else {
                    (
                        u32::from(scales[j + 4] & 0xf) | (u32::from(scales[j - 4] >> 6) << 4),
                        u32::from(scales[j + 4] >> 4) | (u32::from(scales[j] >> 6) << 4),
                    )
                };
                assert_eq!((sc, mn), (want_sc, want_mn), "trial {trial} j {j}");
            }
        }
    }

    #[test]
    fn kv_mirror_f16_roundtrip_error_bound() {
        for x in [1.0f32, 0.1, -3.25, 1e-6, 100.0, -0.333, 65504.0, 6e-8] {
            let stored = kv_mirror::f16_roundtrip(x);
            let err = (stored - x).abs();
            assert!(
                err <= x.abs() * 2f32.powi(-11) + 2f32.powi(-25),
                "{x} -> {stored} err {err}"
            );
        }
        // Exactly-representable values survive untouched.
        assert_eq!(kv_mirror::f16_roundtrip(1.0), 1.0);
        assert_eq!(kv_mirror::f16_roundtrip(-2.5), -2.5);
        assert_eq!(kv_mirror::f16_roundtrip(0.0), 0.0);
    }

    #[test]
    fn kv_mirror_q8_roundtrip_error_bound_per_head() {
        // Deterministic pseudo-random head slices at temporal
        // (128) and depth (64) head dims, mixed magnitudes.
        for head_dim in [128usize, 64, 16] {
            let xs: Vec<f32> = (0..head_dim)
                .map(|i| (((i * 37 + head_dim) % 199) as f32 - 99.0) / 17.0)
                .collect();
            let absmax = xs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let (codes, scale) = kv_mirror::q8_quantize_head(&xs);
            assert_eq!(scale, absmax / 127.0);
            assert!(codes.iter().all(|c| (-127..=127).contains(c)));
            let stored = kv_mirror::q8_dequantize(&codes, scale);
            for (&s, &x) in stored.iter().zip(&xs) {
                assert!(
                    (s - x).abs() <= absmax / 254.0 + scale * 1e-6,
                    "head_dim {head_dim}: {x} -> {s} (absmax {absmax})"
                );
                // Stored values are exact multiples of the scale.
                let q = s / scale;
                assert!((q - q.round()).abs() < 1e-4);
            }
            assert_eq!(kv_mirror::q8_roundtrip_head(&xs), stored);
        }
        // Separate K/V scales: a V outlier must not coarsen K
        // (quantized as separate head slices, as the kernel does).
        let k = [2.54f32, -1.27, 0.011, 0.0];
        let (k_codes, k_scale) = kv_mirror::q8_quantize_head(&k);
        assert_eq!(k_scale, 2.54 / 127.0);
        assert_eq!(k_codes, vec![127, -64, 1, 0]); // -63.5 rounds away from zero
                                                   // All-zero and non-finite slices store scale 0 / zero codes.
        assert_eq!(kv_mirror::q8_quantize_head(&[0.0; 4]), (vec![0; 4], 0.0));
        assert_eq!(
            kv_mirror::q8_quantize_head(&[f32::INFINITY, 1.0]),
            (vec![0, 0], 0.0)
        );
        assert_eq!(kv_mirror::q8_roundtrip_head(&[0.0; 4]), vec![0.0; 4]);
    }
}
