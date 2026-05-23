//! Smoke test: build an empty index from random calibration data.
//!
//! Sanity-check that the workspace compiles and the public API is reachable.

use eigenvec::{EigenVecConfig, EigenVecIndex};
use ndarray::Array2;
use ndarray_rand::rand_distr::Uniform;
use ndarray_rand::RandomExt;

fn main() {
    let dim = 384;
    let calibration: Array2<f32> = Array2::random((1024, dim), Uniform::new(-1.0, 1.0));
    let cfg = EigenVecConfig::default_for_dim(dim);
    let idx = EigenVecIndex::build(&calibration, cfg).expect("build");
    println!(
        "EigenVec smoke: dim={} regimes={:?} avg_bits={:.2}",
        idx.config.dim,
        idx.config.regimes.regimes.len(),
        idx.config.regimes.avg_bits()
    );
}
