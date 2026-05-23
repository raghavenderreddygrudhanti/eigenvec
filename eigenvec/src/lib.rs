//! # EigenVec
//!
//! Spectral-aware vector quantization for embedding-based retrieval.
//!
//! EigenVec exploits the empirical low-rank structure of real embeddings
//! (`d_eff ≈ 12% of dim` on `all-MiniLM-L6-v2`) to spend bits where signal
//! actually lives, instead of treating every dimension uniformly. Unlike
//! TurboQuant's data-oblivious random rotation, EigenVec rotates into the
//! eigenbasis of the corpus and quantizes each eigen-regime separately.
//!
//! ## Status
//!
//! v0.0.1 — early scaffold. The public API is unstable.
//!
//! ## High-level API
//!
//! ```ignore
//! use eigenvec::{EigenVecConfig, EigenVecIndex};
//!
//! let cfg = EigenVecConfig::default_for_dim(384);
//! let mut idx = EigenVecIndex::build(&calibration_set, cfg);
//! idx.add(&vectors);
//! let (scores, ids) = idx.search(&query, 10);
//! ```

pub mod calibrate;
pub mod config;
pub mod encode;
pub mod error;
pub mod index;
pub mod regime;
pub mod score;

pub use config::EigenVecConfig;
pub use error::EigenVecError;
pub use index::EigenVecIndex;
pub use regime::{Regime, RegimeSplit};

/// Crate version, surfaced for index headers.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
