//! Public configuration for an EigenVec index.

use serde::{Deserialize, Serialize};

use crate::regime::RegimeSplit;

/// Top-level configuration. The defaults are tuned for `all-MiniLM-L6-v2`
/// 384-dim embeddings (Phase 1 found d_eff = 46 / 384, top-32 dims hold 72%
/// of variance). For other embedding shapes use `default_for_dim`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EigenVecConfig {
    pub dim: usize,
    pub regimes: RegimeSplit,
    /// Number of vectors used for the eigenspectral calibration. The PCA fit
    /// stabilises around ~10K samples even for d=1536; 5K is plenty for d=384.
    pub calibration_size: usize,
    /// L2-normalize on encode / query. Embeddings from sentence-transformers
    /// are typically already normalized, but enable this to be safe.
    pub normalize: bool,
    /// Random seed used for any sampling during build.
    pub seed: u64,
}

impl EigenVecConfig {
    /// Sensible defaults given a dimension. The regime split is chosen by
    /// rule-of-thumb until Phase 2 produces an optimal allocation.
    pub fn default_for_dim(dim: usize) -> Self {
        Self {
            dim,
            regimes: RegimeSplit::default_for_dim(dim),
            calibration_size: 5_000.min(dim * 32).max(1_024),
            normalize: true,
            seed: 42,
        }
    }
}
