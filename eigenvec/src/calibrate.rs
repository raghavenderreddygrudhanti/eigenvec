//! Eigenspectral calibration.
//!
//! Given a calibration sample of vectors, compute:
//!   - the corpus mean (subtracted from every vector before rotation),
//!   - a basis matrix V whose columns are the principal eigenvectors of
//!     the centered covariance, sorted by descending eigenvalue,
//!   - the per-axis variance σ²_i used to fit the Lloyd-Max codebook of
//!     each regime.
//!
//! We use a power-iteration style top-k SVD via Gram-matrix decomposition
//! (works for d up to a few thousand on calibration sets up to ~50K).
//! For very large d we'll later switch to a randomized SVD.
//!
//! Phase 1 verified d_eff ≈ 46 / 384 on MiniLM 100K. The basis fit is
//! stable after ~5K samples on that distribution.

use ndarray::{Array1, Array2, Axis};

#[derive(Debug, Clone)]
pub struct Calibration {
    /// Corpus mean. Shape: (dim,)
    pub mean: Array1<f32>,
    /// Eigenbasis. Columns are eigenvectors sorted by descending eigenvalue.
    /// Shape: (dim, dim)
    pub basis: Array2<f32>,
    /// Per-axis variance in the eigenbasis (= eigenvalues). Shape: (dim,)
    pub variances: Array1<f32>,
}

impl Calibration {
    /// Fit on a calibration matrix of shape (n, dim). Performs a centered SVD.
    pub fn fit(samples: &Array2<f32>) -> Self {
        let n = samples.nrows();
        let _dim = samples.ncols();
        assert!(n > 1, "calibration set too small (n={n})");

        let mean = samples.mean_axis(Axis(0)).unwrap();
        let mut centered = samples.clone();
        for mut row in centered.axis_iter_mut(Axis(0)) {
            row -= &mean;
        }

        // For now: compute the Gram matrix Σ = X^T X / (n-1) and run a
        // dense eigen-decomposition via repeated power iteration. Faster
        // exact eigenvalue routines come from a LAPACK binding; we keep
        // dependencies minimal here.
        let scale = 1.0 / (n - 1).max(1) as f32;
        let mut cov = centered.t().dot(&centered) * scale;

        let (basis, variances) = symmetric_eig_descending(&mut cov);
        Self { mean, basis, variances }
    }

    pub fn dim(&self) -> usize {
        self.mean.len()
    }
}

/// Eigendecomposition of a symmetric matrix using deflated power iteration.
///
/// This is a placeholder: O(d^3 + k·iter·d^2). It's correct on small d (≤512)
/// and used to bootstrap. We'll swap in a randomized SVD or a LAPACK-backed
/// dense eigen routine before any production use.
fn symmetric_eig_descending(matrix: &mut Array2<f32>) -> (Array2<f32>, Array1<f32>) {
    let dim = matrix.nrows();
    debug_assert_eq!(matrix.ncols(), dim, "matrix must be square");

    let mut basis = Array2::<f32>::zeros((dim, dim));
    let mut variances = Array1::<f32>::zeros(dim);

    // Naive deflation. For production we'd batch these with QR iteration.
    for k in 0..dim {
        let (eigval, eigvec) = top_eig_power(matrix, 64);
        for i in 0..dim {
            basis[[i, k]] = eigvec[i];
        }
        variances[k] = eigval;

        // Deflate: A := A - λ · v vᵀ
        for i in 0..dim {
            for j in 0..dim {
                matrix[[i, j]] -= eigval * eigvec[i] * eigvec[j];
            }
        }
    }
    (basis, variances)
}

/// Power iteration for the dominant eigenvector of a symmetric matrix.
/// Returns (eigenvalue, normalized eigenvector).
fn top_eig_power(matrix: &Array2<f32>, max_iter: usize) -> (f32, Array1<f32>) {
    let dim = matrix.nrows();
    // Deterministic init: ones / sqrt(dim).
    let mut v = Array1::<f32>::from_elem(dim, 1.0 / (dim as f32).sqrt());
    let mut lambda = 0.0f32;
    for _ in 0..max_iter {
        let next = matrix.dot(&v);
        let norm = next.dot(&next).sqrt();
        if norm < 1e-12 {
            break;
        }
        let next = next / norm;
        // Rayleigh quotient.
        lambda = next.dot(&matrix.dot(&next));
        // Convergence: if the direction stops changing.
        let cos = next.dot(&v);
        v = next;
        if (1.0 - cos.abs()).abs() < 1e-7 {
            break;
        }
    }
    (lambda, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn diagonal_variance_recovered() {
        // Construct a matrix whose eigenvalues we know.
        let raw = array![
            [3.0_f32, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
        ];
        // Treat as a covariance directly (centered, scaled). For decomposition
        // we only need the symmetric matrix.
        let mut c = raw.clone();
        let (_basis, vars) = symmetric_eig_descending(&mut c);
        let mut sorted_truth = vec![3.0_f32, 2.0, 1.0];
        let mut got: Vec<f32> = vars.to_vec();
        sorted_truth.sort_by(|a, b| b.partial_cmp(a).unwrap());
        got.sort_by(|a, b| b.partial_cmp(a).unwrap());
        for (a, b) in sorted_truth.iter().zip(got.iter()) {
            assert!((a - b).abs() < 1e-3, "got {b}, expected {a}");
        }
    }
}
