use thiserror::Error;

/// All public errors surfaced by this crate.
#[derive(Debug, Error)]
pub enum EigenVecError {
    #[error("dimension mismatch: index dim={index}, input dim={input}")]
    DimMismatch { index: usize, input: usize },

    #[error("calibration set too small: need >= {min}, got {got}")]
    CalibrationTooSmall { min: usize, got: usize },

    #[error("unsupported bit width: {0} (allowed: 2, 4, 8)")]
    UnsupportedBitWidth(u8),

    #[error("regime config invalid: {0}")]
    InvalidRegimeConfig(String),

    #[error("io: {0}")]
    Io(#[from] std::io::Error),

    #[error("serde: {0}")]
    Serde(String),
}
