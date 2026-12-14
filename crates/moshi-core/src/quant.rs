//! ggml block quantization: Q8_0 and Q4_K, quantize + dequantize reference.
//!
//! Layouts are the public ggml/GGUF block formats (the format Kyutai's
//! `model.q8.gguf` uses), implemented here from the format description:
//!
//! * **Q8_0**: 32 weights = f16 scale + 32 i8 codes (34 bytes).
//!   `w[i] ≈ scale * code[i]`.
//! * **Q4_K**: 256 weights = f16 `d`, f16 `dmin`, 12 bytes of packed
//!   6-bit sub-block scales/mins, 128 bytes of 4-bit codes (144 bytes).
//!   8 sub-blocks of 32; `w ≈ d*sc[j]*code - dmin*m[j]` for sub-block `j`.
//!   Code packing: byte `b` of each 32-byte group holds element `b` of
//!   the even sub-block in its low nibble and element `b` of the odd
//!   sub-block in its high nibble.
//!
//! The dequantize-as-reference, bounded-error-test pattern is adapted
//! from the user's chatterbox-rs (`chatterbox-core/src/quant.rs`), whose
//! groupwise Q8/Q4 this module generalizes to the ggml block layouts.
//! No `half` crate: f16 conversion is implemented directly.
//!
//! Quantizers here are simple round-to-nearest reference versions (not
//! ggml's error-minimizing search); they exist so kernels/backends can
//! be checked against a known-good dequantizer and so tiny/test weights
//! can round-trip. They are not tuned for checkpoint conversion quality.

/// Weights per Q8_0 block.
pub const Q8_0_BLOCK: usize = 32;
/// Bytes per Q8_0 block.
pub const Q8_0_BLOCK_BYTES: usize = 34;
/// Weights per Q4_K super-block.
pub const Q4_K_BLOCK: usize = 256;
/// Bytes per Q4_K super-block.
pub const Q4_K_BLOCK_BYTES: usize = 144;

// ---------------------------------------------------------------- f16

/// Convert f32 to IEEE-754 binary16 bits, round-to-nearest-even.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        // Inf / NaN (keep NaN payload non-zero).
        return sign | 0x7c00 | if frac != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00; // overflow -> inf
    }
    if e <= 0 {
        if e < -10 {
            return sign; // underflows to zero
        }
        // Subnormal: restore implicit bit, shift, round-to-nearest-even.
        let m = frac | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut half = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let halfway = 1u32 << (shift - 1);
        if rem > halfway || (rem == halfway && half & 1 == 1) {
            half += 1;
        }
        return sign | half as u16;
    }
    // Normal: round mantissa 23 -> 10 bits, nearest-even.
    let mut half = sign | ((e as u16) << 10) | (frac >> 13) as u16;
    let rem = frac & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && half & 1 == 1) {
        half += 1; // may carry into exponent, which is correct
    }
    half
}

/// Convert IEEE-754 binary16 bits to f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32 & 0x8000) << 16) as i32;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x3ff) as u32;
    let bits: u32 = if exp == 0 {
        if frac == 0 {
            sign as u32
        } else {
            // Subnormal: normalize.
            let mut e = -14i32;
            let mut m = frac;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign as u32) | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign as u32) | 0x7f80_0000 | (frac << 13)
    } else {
        (sign as u32) | (((exp as i32 - 15 + 127) as u32) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

// ---------------------------------------------------------------- Q8_0

/// Quantize to Q8_0 blocks. Input is zero-padded to a multiple of 32.
pub fn quantize_q8_0(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len().div_ceil(Q8_0_BLOCK) * Q8_0_BLOCK_BYTES);
    for chunk in xs.chunks(Q8_0_BLOCK) {
        let max = chunk.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        let scale = max / 127.0;
        // Store the f16-rounded scale and quantize against it, so the
        // dequantizer reproduces exactly what the quantizer intended.
        let scale = f16_to_f32(f32_to_f16(scale));
        out.extend_from_slice(&f32_to_f16(scale).to_le_bytes());
        for i in 0..Q8_0_BLOCK {
            let x = chunk.get(i).copied().unwrap_or(0.0);
            let code = if scale > 0.0 {
                (x / scale).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            out.push(code as u8);
        }
    }
    out
}

/// Dequantize `n` weights from Q8_0 blocks.
///
/// # Panics
/// If `bytes` holds fewer than `ceil(n/32)` blocks.
pub fn dequantize_q8_0(bytes: &[u8], n: usize) -> Vec<f32> {
    assert!(
        bytes.len() >= n.div_ceil(Q8_0_BLOCK) * Q8_0_BLOCK_BYTES,
        "Q8_0 buffer too short for {n} weights"
    );
    let mut out = Vec::with_capacity(n);
    for block in bytes.as_chunks::<Q8_0_BLOCK_BYTES>().0 {
        if out.len() >= n {
            break;
        }
        let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        for &b in &block[2..] {
            if out.len() >= n {
                break;
            }
            out.push(b as i8 as f32 * scale);
        }
    }
    out
}

/// Fused Q8_0 dequant-matvec `y = W x` for row-major `W [rows, cols]`
/// (`cols` a multiple of 32) without materializing f32 weights — the
/// path that lets the full 7.7B step run from an mmap'd GGUF: peak
/// extra memory is the output vector, not 4 B/param. Accumulation is
/// per-32-block partial sums scaled by the block scale, sequential
/// and deterministic.
pub fn matvec_q8_0(bytes: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(cols % Q8_0_BLOCK, 0);
    let blocks_per_row = cols / Q8_0_BLOCK;
    debug_assert!(bytes.len() >= rows * blocks_per_row * Q8_0_BLOCK_BYTES);
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &bytes
            [r * blocks_per_row * Q8_0_BLOCK_BYTES..(r + 1) * blocks_per_row * Q8_0_BLOCK_BYTES];
        let mut acc = 0.0f32;
        for (b, block) in row.as_chunks::<Q8_0_BLOCK_BYTES>().0.iter().enumerate() {
            let scale = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            let xs = &x[b * Q8_0_BLOCK..(b + 1) * Q8_0_BLOCK];
            let mut partial = 0.0f32;
            for (code, xv) in block[2..].iter().zip(xs) {
                partial += *code as i8 as f32 * xv;
            }
            acc += scale * partial;
        }
        out.push(acc);
    }
    out
}

// ---------------------------------------------------------------- Q4_K

/// Unpack the 6-bit `(scale, min)` pair for sub-block `j` (0..8) from
/// the 12 packed scale bytes, per the ggml `get_scale_min_k4` packing.
pub fn q4_k_scale_min(scales: &[u8; 12], j: usize) -> (u8, u8) {
    debug_assert!(j < 8);
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        (
            (scales[j + 4] & 0x0f) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )
    }
}

/// Pack 8 sub-block `(scale, min)` 6-bit pairs into 12 bytes; inverse
/// of [`q4_k_scale_min`].
pub fn q4_k_pack_scales(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut q = [0u8; 12];
    for j in 0..4 {
        q[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6);
        q[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6);
        q[j + 8] = (sc[j + 4] & 0x0f) | ((m[j + 4] & 0x0f) << 4);
    }
    q
}

/// Quantize to Q4_K super-blocks. Input is zero-padded to a multiple
/// of 256. Reference quantizer: per-sub-block min/max (range extended
/// to include 0, since the format's offset term is non-positive),
/// 6-bit scales/mins against super-block `d`/`dmin`.
pub fn quantize_q4_k(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len().div_ceil(Q4_K_BLOCK) * Q4_K_BLOCK_BYTES);
    let mut padded;
    let xs = if xs.len().is_multiple_of(Q4_K_BLOCK) {
        xs
    } else {
        padded = xs.to_vec();
        padded.resize(xs.len().div_ceil(Q4_K_BLOCK) * Q4_K_BLOCK, 0.0);
        &padded
    };
    for block in xs.as_chunks::<Q4_K_BLOCK>().0 {
        // Per-sub-block scale / offset.
        let mut sub_scale = [0.0f32; 8];
        let mut sub_min = [0.0f32; 8]; // <= 0
        for j in 0..8 {
            let sub = &block[j * 32..(j + 1) * 32];
            let lo = sub.iter().fold(0.0f32, |a, &b| a.min(b));
            let hi = sub.iter().fold(0.0f32, |a, &b| a.max(b));
            sub_min[j] = lo;
            sub_scale[j] = (hi - lo) / 15.0;
        }
        let d = f16_to_f32(f32_to_f16(
            sub_scale.iter().fold(0.0f32, |a, &b| a.max(b)) / 63.0,
        ));
        let dmin = f16_to_f32(f32_to_f16(
            sub_min.iter().fold(0.0f32, |a, &b| a.max(-b)) / 63.0,
        ));
        let mut sc = [0u8; 8];
        let mut m = [0u8; 8];
        for j in 0..8 {
            if d > 0.0 {
                sc[j] = (sub_scale[j] / d).round().clamp(0.0, 63.0) as u8;
            }
            if dmin > 0.0 {
                m[j] = (-sub_min[j] / dmin).round().clamp(0.0, 63.0) as u8;
            }
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());
        out.extend_from_slice(&q4_k_pack_scales(&sc, &m));
        // Codes: 4 groups; group g covers sub-blocks 2g (low nibbles)
        // and 2g+1 (high nibbles).
        let mut qs = [0u8; 128];
        for j in 0..8 {
            let eff_scale = d * sc[j] as f32;
            let offset = -dmin * m[j] as f32;
            for i in 0..32 {
                let x = block[j * 32 + i];
                let code = if eff_scale > 0.0 {
                    ((x - offset) / eff_scale).round().clamp(0.0, 15.0) as u8
                } else {
                    0
                };
                let byte = &mut qs[(j / 2) * 32 + i];
                if j % 2 == 0 {
                    *byte |= code;
                } else {
                    *byte |= code << 4;
                }
            }
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Dequantize `n` weights from Q4_K super-blocks.
///
/// # Panics
/// If `bytes` holds fewer than `ceil(n/256)` super-blocks.
pub fn dequantize_q4_k(bytes: &[u8], n: usize) -> Vec<f32> {
    assert!(
        bytes.len() >= n.div_ceil(Q4_K_BLOCK) * Q4_K_BLOCK_BYTES,
        "Q4_K buffer too short for {n} weights"
    );
    let mut out = vec![0.0f32; n];
    for (bi, block) in bytes.as_chunks::<Q4_K_BLOCK_BYTES>().0.iter().enumerate() {
        let base = bi * Q4_K_BLOCK;
        if base >= n {
            break;
        }
        let d = f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
        let mut scales = [0u8; 12];
        scales.copy_from_slice(&block[4..16]);
        let qs = &block[16..];
        for j in 0..8 {
            let (sc, m) = q4_k_scale_min(&scales, j);
            let eff_scale = d * sc as f32;
            let offset = dmin * m as f32;
            for i in 0..32 {
                let idx = base + j * 32 + i;
                if idx >= n {
                    break;
                }
                let byte = qs[(j / 2) * 32 + i];
                let code = if j % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                out[idx] = eff_scale * code as f32 - offset;
            }
        }
    }
    out
}

/// Error of an approximation vs its reference (e.g. Q8-dequantized
/// weights vs their Q4_K requantization). Accumulated in f64.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuantError {
    pub n: usize,
    pub cosine: f64,
    /// Signal-to-noise ratio, `10*log10(||ref||^2 / ||err||^2)` dB.
    pub snr_db: f64,
    pub max_abs_err: f64,
    pub rmse: f64,
}

pub fn quant_error(reference: &[f32], approx: &[f32]) -> QuantError {
    assert_eq!(reference.len(), approx.len(), "quant_error length mismatch");
    let (mut dot, mut ref_sq, mut approx_sq, mut err_sq, mut max_abs) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&r, &a) in reference.iter().zip(approx) {
        let (r, a) = (r as f64, a as f64);
        dot += r * a;
        ref_sq += r * r;
        approx_sq += a * a;
        err_sq += (r - a) * (r - a);
        max_abs = max_abs.max((r - a).abs());
    }
    QuantError {
        n: reference.len(),
        cosine: if ref_sq > 0.0 && approx_sq > 0.0 {
            dot / (ref_sq.sqrt() * approx_sq.sqrt())
        } else {
            1.0
        },
        snr_db: if err_sq > 0.0 {
            10.0 * (ref_sq / err_sq).log10()
        } else {
            f64::INFINITY
        },
        max_abs_err: max_abs,
        rmse: if reference.is_empty() {
            0.0
        } else {
            (err_sq / reference.len() as f64).sqrt()
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u64) -> Vec<f32> {
        // Deterministic values in roughly [-1, 1].
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn f16_known_values() {
        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(-0.0), 0x8000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.5), 0x3800);
        assert_eq!(f32_to_f16(f32::INFINITY), 0x7c00);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8); // smallest subnormal
        assert_eq!(f32_to_f16(5.960_464_5e-8), 0x0001);
        assert!(f16_to_f32(0x7e00).is_nan());
        // Round-to-nearest-even at a tie: 1 + 2^-11 is halfway between
        // 1.0 (even mantissa) and the next f16; stays 1.0.
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
    }

    #[test]
    fn f16_roundtrip_all_patterns() {
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
            } else {
                assert_eq!(f32_to_f16(x), h, "pattern {h:#06x}");
            }
        }
    }

    #[test]
    fn q8_0_exact_known_block() {
        // scale = 1.0 (f16 0x3c00), codes -2..=1 etc.
        let mut block = vec![0x00, 0x3c];
        block.extend((0..32).map(|i| (i as i8 - 16) as u8));
        let out = dequantize_q8_0(&block, 32);
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i as f32 - 16.0);
        }
    }

    #[test]
    fn q8_0_roundtrip_bounded() {
        let xs = pseudo(1000, 42);
        let bytes = quantize_q8_0(&xs);
        assert_eq!(bytes.len(), 32 * Q8_0_BLOCK_BYTES); // ceil(1000/32)=32
        let back = dequantize_q8_0(&bytes, xs.len());
        let err = xs
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        // Half a step: block max <= 1, step <= 1/127.
        assert!(err <= 0.5 / 127.0 + 1e-6, "err {err}");
        // Zero block quantizes to scale 0, codes 0.
        assert!(quantize_q8_0(&[0.0; 32]).iter().all(|&b| b == 0));
    }

    #[test]
    fn q4_k_scale_packing_roundtrip() {
        let sc = [0u8, 1, 63, 17, 32, 48, 63, 5];
        let m = [63u8, 0, 9, 21, 1, 62, 33, 44];
        let packed = q4_k_pack_scales(&sc, &m);
        for j in 0..8 {
            assert_eq!(q4_k_scale_min(&packed, j), (sc[j], m[j]), "j={j}");
        }
    }

    #[test]
    fn q4_k_exact_known_block() {
        // d=1, dmin=0.5; sub-block 0: sc=2,m=4 -> w = 2*code - 2.
        // sub-block 1: sc=1,m=0 -> w = code. Others zero.
        let mut block = Vec::new();
        block.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
        block.extend_from_slice(&f32_to_f16(0.5).to_le_bytes());
        let sc = [2u8, 1, 0, 0, 0, 0, 0, 0];
        let m = [4u8, 0, 0, 0, 0, 0, 0, 0];
        block.extend_from_slice(&q4_k_pack_scales(&sc, &m));
        let mut qs = [0u8; 128];
        qs[0] = 0x31; // elem0 low=1, elem32 high=3
        qs[1] = 0x0f; // elem1 low=15, elem33 high=0
        block.extend_from_slice(&qs);
        assert_eq!(block.len(), Q4_K_BLOCK_BYTES);
        let out = dequantize_q4_k(&block, 256);
        assert_eq!(out[0], 0.0); // 2*1-2
        assert_eq!(out[1], 28.0); // 2*15-2
        assert_eq!(out[32], 3.0);
        assert_eq!(out[33], 0.0);
        assert!(out[64..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn q4_k_roundtrip_bounded() {
        let xs = pseudo(256 * 4, 7);
        let bytes = quantize_q4_k(&xs);
        assert_eq!(bytes.len(), 4 * Q4_K_BLOCK_BYTES);
        let back = dequantize_q4_k(&bytes, xs.len());
        let err = xs
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        // Sub-block range <= 2 over 15 steps plus 6-bit scale rounding:
        // well under 0.15 for unit-scale data (Q4 is coarse by design).
        assert!(err < 0.15, "err {err}");
        // Constant and zero blocks reconstruct (near-)exactly.
        let back = dequantize_q4_k(&quantize_q4_k(&[0.25; 256]), 256);
        assert!(back.iter().all(|&x| (x - 0.25).abs() < 0.01));
        let back = dequantize_q4_k(&quantize_q4_k(&[0.0; 256]), 256);
        assert!(back.iter().all(|&x| x == 0.0));
        // All-positive block (offset forced through 0) still bounded.
        let xs: Vec<f32> = pseudo(256, 9).iter().map(|x| x.abs()).collect();
        let back = dequantize_q4_k(&quantize_q4_k(&xs), 256);
        let err = xs
            .iter()
            .zip(&back)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(err < 0.15, "err {err}");
    }

    #[test]
    fn matvec_q8_0_matches_dequant() {
        let (rows, cols) = (37, 128);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 2654435761usize) % 1000) as f32 / 5000.0 - 0.1)
            .collect();
        let bytes = quantize_q8_0(&w);
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.01).sin()).collect();
        let fused = matvec_q8_0(&bytes, rows, cols, &x);
        let deq = dequantize_q8_0(&bytes, rows * cols);
        for r in 0..rows {
            let want: f32 = deq[r * cols..(r + 1) * cols]
                .iter()
                .zip(&x)
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                (fused[r] - want).abs() < 1e-5,
                "row {r}: {} vs {want}",
                fused[r]
            );
        }
    }
}
