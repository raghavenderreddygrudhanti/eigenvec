//! Regime split — partitioning the eigen-axes by signal strength.
//!
//! After spectral rotation the variance per axis falls off rapidly. Rather
//! than spending the same bit budget on every axis (TurboVec) or hardcoding
//! a 3% / 97% split (SpectralQuant on LLM keys), EigenVec partitions the
//! axes into K **regimes** and gives each regime its own bit budget and
//! its own Lloyd-Max codebook fit to the regime-local distribution.
//!
//! Phase 2 will replace the rule-of-thumb split below with a closed-form
//! optimal allocation that minimises reconstruction MSE for a given total
//! bit budget. For now we use a sensible default tuned to the Phase 1
//! finding (top-32 dims hold 72% of variance on MiniLM).

use serde::{Deserialize, Serialize};

/// A single regime: a contiguous range of eigen-axes (sorted by descending
/// eigenvalue) sharing one bit width.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Regime {
    /// First eigen-axis index in this regime (inclusive).
    pub start: usize,
    /// One past last eigen-axis index in this regime (exclusive).
    pub end: usize,
    /// Bits per coordinate in this regime. 0 = drop the regime entirely.
    pub bits: u8,
}

impl Regime {
    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Ordered, non-overlapping list of regimes covering `[0, dim)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegimeSplit {
    pub regimes: Vec<Regime>,
}

impl RegimeSplit {
    /// Default split tuned to MiniLM-shape embeddings:
    ///   - head: top  3% of dims at 8 bits — captures concentrated signal
    ///   - core: next ~17% of dims at 4 bits — captures the long shoulder
    ///   - tail: remaining 80% at 2 bits — small but non-zero contribution
    /// Total bit cost = 0.03·8 + 0.17·4 + 0.80·2 = 2.52 bits / dim
    /// vs TurboVec uniform 4 bits / dim → ~1.6x better compression at
    /// (we hope) better recall.
    pub fn default_for_dim(dim: usize) -> Self {
        let head = (dim as f32 * 0.03).round().max(1.0) as usize;
        let core = (dim as f32 * 0.17).round().max(1.0) as usize;
        let head_end = head;
        let core_end = (head + core).min(dim);
        let regimes = vec![
            Regime { start: 0, end: head_end, bits: 8 },
            Regime { start: head_end, end: core_end, bits: 4 },
            Regime { start: core_end, end: dim, bits: 2 },
        ];
        Self { regimes }
    }

    pub fn validate(&self, dim: usize) -> Result<(), String> {
        if self.regimes.is_empty() {
            return Err("regimes is empty".into());
        }
        let mut cursor = 0usize;
        for r in &self.regimes {
            if r.start != cursor {
                return Err(format!(
                    "regime gap or overlap at {}: expected start={}, got {}",
                    cursor, cursor, r.start
                ));
            }
            if r.end < r.start {
                return Err(format!("regime end {} < start {}", r.end, r.start));
            }
            if !matches!(r.bits, 0 | 2 | 4 | 8) {
                return Err(format!("unsupported bits {} (allowed 0/2/4/8)", r.bits));
            }
            cursor = r.end;
        }
        if cursor != dim {
            return Err(format!("regimes cover {}, expected {}", cursor, dim));
        }
        Ok(())
    }

    /// Total bit cost of this split, expressed as bits per vector dimension
    /// averaged across all dims.
    pub fn avg_bits(&self) -> f64 {
        let total: usize = self.regimes.iter().map(|r| r.len() * r.bits as usize).sum();
        let dim: usize = self.regimes.iter().map(|r| r.len()).sum();
        if dim == 0 { 0.0 } else { total as f64 / dim as f64 }
    }
}
