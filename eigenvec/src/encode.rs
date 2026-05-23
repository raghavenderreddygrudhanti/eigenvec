//! Encoding pipeline: spectral rotation → per-regime Lloyd-Max → bit-pack.
//!
//! v0.0.1 — placeholder structures. Implementation will land in the
//! algorithm-design pass once the calibration code stabilises.

use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::calibrate::Calibration;
use crate::regime::RegimeSplit;

/// Per-regime Lloyd-Max codebook. Centers are stored in eigen-axis-local
/// units (i.e. after dividing by the regime's per-axis std-dev).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Codebook {
    /// Codebook centers, sorted ascending. Length = 2^bits.
    pub centers: Vec<f32>,
    /// Bit-decision boundaries (length = centers.len() - 1).
    pub boundaries: Vec<f32>,
    pub bits: u8,
}

/// All artifacts needed to encode a vector and to score against compressed vectors.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Encoder {
    pub mean: Vec<f32>,
    pub basis: Vec<f32>, // row-major (dim, dim)
    pub variances: Vec<f32>,
    pub regimes: RegimeSplit,
    pub codebooks: Vec<Codebook>,
    pub dim: usize,
}

impl Encoder {
    /// Construct an encoder from a fresh calibration. Codebooks are not
    /// fitted yet (they'll be derived from the per-regime distributions in
    /// the next pass).
    pub fn from_calibration(calib: Calibration, regimes: RegimeSplit) -> Self {
        let dim = calib.dim();
        let mean = calib.mean.to_vec();
        let basis = calib.basis.iter().copied().collect();
        let variances = calib.variances.to_vec();
        let codebooks = regimes
            .regimes
            .iter()
            .map(|r| Codebook {
                centers: vec![],
                boundaries: vec![],
                bits: r.bits,
            })
            .collect();
        Self {
            mean,
            basis,
            variances,
            regimes,
            codebooks,
            dim,
        }
    }
}

/// Encode a single vector. Stub — to be replaced when the regime fit lands.
pub fn encode_vector(_encoder: &Encoder, _input: &Array1<f32>) -> Vec<u8> {
    Vec::new()
}

/// Encode a batch.
pub fn encode_batch(_encoder: &Encoder, _input: &Array2<f32>) -> Vec<Vec<u8>> {
    Vec::new()
}
