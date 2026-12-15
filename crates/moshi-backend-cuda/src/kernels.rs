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
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int tid = threadIdx.x;
    const unsigned char* row_ptr = weights + (size_t)row * row_bytes;
    int subblocks = in_dim / 32;
    float acc = 0.0f;
    for (int s = tid; s < subblocks; s += 128) {
        const unsigned char* sb = row_ptr + (s / 8) * 144;
        int j = s % 8;
        float d = moshi_load_f16(sb);
        float dmin = moshi_load_f16(sb + 2);
        unsigned sc, mn;
        moshi_scale_min_k4(sb + 4, j, &sc, &mn);
        float d1 = d * (float)sc;
        float m1 = dmin * (float)mn;
        const unsigned char* qs = sb + 16 + (j / 2) * 32;
        const float* xv = x + s * 32;
        if ((j & 1) == 0) {
            for (int l = 0; l < 32; l++) {
                acc += (d1 * (float)(qs[l] & 0xf) - m1) * xv[l];
            }
        } else {
            for (int l = 0; l < 32; l++) {
                acc += (d1 * (float)(qs[l] >> 4) - m1) * xv[l];
            }
        }
    }
    __shared__ float partial[128];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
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
    int row = blockIdx.x;
    if (row >= out_dim) return;
    int tid = threadIdx.x;
    const unsigned char* row_ptr = weights + (size_t)row * row_bytes;
    int blocks = in_dim / 32;
    float acc = 0.0f;
    for (int b = tid; b < blocks; b += 128) {
        const unsigned char* blk = row_ptr + b * 34;
        float scale = moshi_load_f16(blk);
        const signed char* qs = (const signed char*)(blk + 2);
        const float* xv = x + b * 32;
        for (int l = 0; l < 32; l++) {
            acc += scale * (float)qs[l] * xv[l];
        }
    }
    __shared__ float partial[128];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) partial[tid] += partial[tid + stride];
        __syncthreads();
    }
    if (tid == 0) y[row] = partial[0];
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
                                      int position, float theta) {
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
                                            int start_pos, float scale) {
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
        int slot = (start_pos + t) % capacity;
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
/// (host-computed). One thread per element of `dim`.
pub const KV_WRITE_CU: &str = r#"
extern "C" __global__ void kv_write(const float* qkv, float* k_cache,
                                    float* v_cache, int dim, int head_dim,
                                    int capacity, int slot, int k_off,
                                    int v_off) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int head = i / head_dim;
    int d = i % head_dim;
    size_t dst = ((size_t)head * capacity + slot) * head_dim + d;
    k_cache[dst] = qkv[k_off + i];
    v_cache[dst] = qkv[v_off + i];
}
"#;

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
/// the first acoustic-delay steps). `proj` is not read when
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
                                           int forced_token_plus1) {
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
        name: "embed_gather_q8",
        entry_point: "embed_gather_q8",
        source: EMBED_GATHER_Q8_CU,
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

    /// Dequant matvec (Q4_K / Q8_0): one 128-thread block per row.
    pub const fn matvec_launch(out_dim: u32) -> LaunchGeometry {
        LaunchGeometry::new(out_dim, 128)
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

    /// silu_mul / residual_add / embed_sum: one thread per element.
    pub const fn elementwise_launch(n: u32) -> LaunchGeometry {
        LaunchGeometry::new(ceil_div(n, 256), 256)
    }

    /// Argmax: exactly one 256-thread block.
    pub const fn argmax_launch() -> LaunchGeometry {
        LaunchGeometry::new(1, 256)
    }

    /// KV ring push: one thread per element of `dim`.
    pub const fn kv_write_launch(dim: u32) -> LaunchGeometry {
        elementwise_launch(dim)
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
            let needle = format!("__global__ void {}(", kernel.entry_point);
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
            let needle = format!("__global__ void {}(", kernel.entry_point);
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
        assert_eq!(matvec_launch(3 * 4096).grid, (12288, 1, 1));
        assert_eq!(matvec_launch(3 * 4096).block, (128, 1, 1));
        assert_eq!(matvec_launch(2 * 16384).grid, (32768, 1, 1));
        assert_eq!(elementwise_launch(16384).grid, (64, 1, 1));
        assert_eq!(rms_norm_launch(1).grid, (1, 1, 1));
        assert_eq!(rms_norm_launch(1).block, (256, 1, 1));
        assert_eq!(rope_launch(32, 128).grid, (8, 1, 1));
        assert_eq!(decode_attention_launch(32).grid, (32, 1, 1));
        assert_eq!(decode_attention_launch(32).block, (128, 1, 1));
        // Depth d=1024, ff=4096, vocab=2048.
        assert_eq!(matvec_launch(3 * 1024).grid, (3072, 1, 1));
        assert_eq!(matvec_launch(2048).grid, (2048, 1, 1));
        assert_eq!(elementwise_launch(1024).grid, (4, 1, 1));
        assert_eq!(rope_launch(16, 64).grid, (2, 1, 1));
        assert_eq!(decode_attention_launch(16).grid, (16, 1, 1));
        assert_eq!(argmax_launch().grid, (1, 1, 1));
        assert_eq!(kv_write_launch(4096).grid, (16, 1, 1));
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
            "rms_norm",
            "rope_apply",
            "decode_attention",
            "silu_mul",
            "embed_sum",
            "kv_write",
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
}
