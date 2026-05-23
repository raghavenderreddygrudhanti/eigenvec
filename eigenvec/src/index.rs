//! High-level index API.
//!
//! v0.0.1 — public surface only. Build / add / search return placeholders
//! until the encoder and scorer are implemented.

use ndarray::{Array1, Array2};

use crate::config::EigenVecConfig;
use crate::error::EigenVecError;

#[derive(Debug)]
pub struct EigenVecIndex {
    pub config: EigenVecConfig,
    pub n: usize,
}

impl EigenVecIndex {
    pub fn build(_calibration: &Array2<f32>, config: EigenVecConfig) -> Result<Self, EigenVecError> {
        config.regimes.validate(config.dim).map_err(EigenVecError::InvalidRegimeConfig)?;
        Ok(Self { config, n: 0 })
    }

    pub fn add(&mut self, vectors: &Array2<f32>) -> Result<(), EigenVecError> {
        if vectors.ncols() != self.config.dim {
            return Err(EigenVecError::DimMismatch {
                index: self.config.dim,
                input: vectors.ncols(),
            });
        }
        self.n += vectors.nrows();
        Ok(())
    }

    pub fn search(&self, _query: &Array1<f32>, _k: usize) -> (Vec<f32>, Vec<u64>) {
        (Vec::new(), Vec::new())
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }
}
