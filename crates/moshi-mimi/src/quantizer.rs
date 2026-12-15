//! Split residual vector quantizer.
//!
//! Upstream Mimi does not run one 8-deep RVQ. It splits:
//!
//! - `rvq_first`: 1 codebook, the *semantic* token, with its own
//!   input/output projections (512 <-> 256).
//! - `rvq_rest`: the remaining codebooks (7 of the 31 in the
//!   checkpoint when 8 are used), the *acoustic* tokens, with
//!   separate projections, residual-quantized among themselves.
//!
//! Encode runs both branches on the same latent (the acoustic
//! branch does **not** see the semantic residual). Decode sums the
//! two branches' output projections. Codebook embeddings are stored
//! in the checkpoint as EMA state: `embedding = embedding_sum /
//! max(cluster_usage, 1e-5)` per row.

use crate::parallel::{parallel_for, SyncMutPtr};
use crate::seq::{dot, matvec, PAR_MIN_WORK};

#[derive(Debug, Clone)]
pub struct Rvq {
    /// `[quant_dim, dim]` (stored as a 1x1 conv in the checkpoint).
    pub input_proj: Vec<f32>,
    /// `[dim, quant_dim]`
    pub output_proj: Vec<f32>,
    /// One `[bins, quant_dim]` embedding table per codebook.
    pub codebooks: Vec<Vec<f32>>,
    /// Precomputed `||embedding||^2` per codebook entry.
    norms: Vec<Vec<f32>>,
    pub dim: usize,
    pub quant_dim: usize,
    pub bins: usize,
}

impl Rvq {
    pub fn new(
        dim: usize,
        quant_dim: usize,
        bins: usize,
        input_proj: Vec<f32>,
        output_proj: Vec<f32>,
        codebooks: Vec<Vec<f32>>,
    ) -> Self {
        assert_eq!(input_proj.len(), quant_dim * dim);
        assert_eq!(output_proj.len(), dim * quant_dim);
        for cb in &codebooks {
            assert_eq!(cb.len(), bins * quant_dim);
        }
        let norms = codebooks
            .iter()
            .map(|cb| {
                cb.chunks_exact(quant_dim)
                    .map(|row| dot(row, row))
                    .collect()
            })
            .collect();
        Self {
            input_proj,
            output_proj,
            codebooks,
            norms,
            dim,
            quant_dim,
            bins,
        }
    }

    fn nearest(&self, layer: usize, x: &[f32]) -> u32 {
        let cb = &self.codebooks[layer];
        let norms = &self.norms[layer];
        let qd = self.quant_dim;
        // Parallel over codebook entries; each chunk reports its
        // (dist, index) minimum and the merge is lexicographic, so
        // ties resolve to the lowest index exactly as serially.
        // One partial slot per chunk; unused slots keep +inf.
        let slots = crate::parallel::threads().min(self.bins.max(1));
        let mut partials = vec![(f32::INFINITY, usize::MAX); slots];
        let ptr = SyncMutPtr::new(&mut partials);
        parallel_for(self.bins, self.bins * qd, PAR_MIN_WORK, &|chunk, lo, hi| {
            let mut best = usize::MAX;
            let mut best_dist = f32::INFINITY;
            for i in lo..hi {
                // ||x-e||^2 = ||x||^2 + ||e||^2 - 2 x.e ; ||x||^2
                // is constant across entries.
                let dist = norms[i] - 2.0 * dot(x, &cb[i * qd..(i + 1) * qd]);
                if dist < best_dist {
                    best_dist = dist;
                    best = i;
                }
            }
            // SAFETY: distinct chunks map to distinct slots.
            unsafe { ptr.write(chunk, (best_dist, best)) };
        });
        partials
            .into_iter()
            .filter(|&(_, i)| i != usize::MAX)
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_, i)| i as u32)
            .unwrap_or(0)
    }

    fn embedding(&self, layer: usize, token: u32) -> &[f32] {
        let start = token as usize * self.quant_dim;
        &self.codebooks[layer][start..start + self.quant_dim]
    }

    /// Encode one latent column; returns one token per codebook.
    pub fn encode(&self, latent: &[f32]) -> Vec<u32> {
        debug_assert_eq!(latent.len(), self.dim);
        let mut residual = vec![0.0; self.quant_dim];
        matvec(
            &self.input_proj,
            self.quant_dim,
            self.dim,
            latent,
            &mut residual,
        );
        let mut tokens = Vec::with_capacity(self.codebooks.len());
        for layer in 0..self.codebooks.len() {
            let token = self.nearest(layer, &residual);
            tokens.push(token);
            let emb = self.embedding(layer, token);
            for (r, e) in residual.iter_mut().zip(emb) {
                *r -= e;
            }
        }
        tokens
    }

    /// Decode tokens to a latent column, accumulating into `out`.
    /// Tokens `>= bins` (the 2048 pad id) contribute zero.
    pub fn decode_add(&self, tokens: &[u32], out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.dim);
        let mut summed = vec![0.0; self.quant_dim];
        for (layer, &token) in tokens.iter().enumerate() {
            if (token as usize) < self.bins && layer < self.codebooks.len() {
                let emb = self.embedding(layer, token);
                for (s, e) in summed.iter_mut().zip(emb) {
                    *s += e;
                }
            }
        }
        let mut projected = vec![0.0; self.dim];
        matvec(
            &self.output_proj,
            self.dim,
            self.quant_dim,
            &summed,
            &mut projected,
        );
        for (o, p) in out.iter_mut().zip(projected) {
            *o += p;
        }
    }
}

#[derive(Debug, Clone)]
pub struct SplitRvq {
    pub first: Rvq,
    pub rest: Rvq,
}

impl SplitRvq {
    pub fn num_codebooks(&self) -> usize {
        self.first.codebooks.len() + self.rest.codebooks.len()
    }

    /// Latent column -> `num_codebooks` tokens (semantic first).
    pub fn encode(&self, latent: &[f32]) -> Vec<u32> {
        let mut tokens = self.first.encode(latent);
        tokens.extend(self.rest.encode(latent));
        tokens
    }

    /// Tokens -> latent column (sum of both branches).
    pub fn decode(&self, tokens: &[u32], dim: usize) -> Vec<f32> {
        let mut out = vec![0.0; dim];
        let split = self.first.codebooks.len().min(tokens.len());
        self.first.decode_add(&tokens[..split], &mut out);
        if tokens.len() > split {
            self.rest.decode_add(&tokens[split..], &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rvq_residual_encode_decode() {
        // dim=quant_dim=2, identity projections, 2 codebooks.
        let id = vec![1.0, 0.0, 0.0, 1.0];
        let cb0 = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let cb1 = vec![0.0, 0.0, 0.25, 0.0, 0.0, 0.25, -0.25, 0.0];
        let rvq = Rvq::new(2, 2, 4, id.clone(), id, vec![cb0, cb1]);
        let tokens = rvq.encode(&[1.2, 0.1]);
        assert_eq!(tokens, vec![1, 1]); // (1,0), then residual (0.2,0.1) -> (0.25,0)
        let mut out = vec![0.0; 2];
        rvq.decode_add(&tokens, &mut out);
        assert_eq!(out, vec![1.25, 0.0]);
        // Pad token contributes nothing.
        let mut out = vec![0.0; 2];
        rvq.decode_add(&[4, 4], &mut out);
        assert_eq!(out, vec![0.0, 0.0]);
    }
}
