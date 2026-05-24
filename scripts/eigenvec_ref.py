"""
EigenVec — pure-NumPy reference implementation.

This is the algorithmic ground truth. It is not fast and not the production
code path. We use it to:
  - Verify the algorithm produces correct, sensible compressed vectors.
  - Measure recall@k on real embedding corpora.
  - Compare cleanly against FAISS-PQ at matching bit budgets.

Once Phase 2 numbers say "yes," the Rust crate ports the same logic.

Pipeline per database vector x:
  1. centered  = x - mean
  2. rotated   = V^T centered                          (project to eigenbasis)
  3. scaled    = rotated / sqrt(variances)            (whiten — each axis ~ N(0,1))
  4. quantized = per-regime Lloyd-Max bucket index    (variable-bit per axis)
  5. stored    = bit-packed integer codes per regime

For a query q at search time:
  1. centered_q = q - mean
  2. rotated_q  = V^T centered_q
  3. scaled_q   = rotated_q / sqrt(variances)
  4. score(q, x) = sum over regimes of  scaled_q[i] * codebook_centroid[code_i] * variances[i]
                 = exactly: <whitened-q, lloyd-decoded-x> * sqrt(σ²) * sqrt(σ²)
                          = <q_eigen, x_decoded_eigen>      (in original-axis-scale inner product)

Cosine sim is preserved up to the quantization noise on x. The eigenrotation
is orthonormal so it does not change inner products in expectation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy.stats import norm


# ----------------------------- Lloyd-Max codebooks -----------------------------

def lloyd_max_gaussian_codebook(bits: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (boundaries, centers) for the optimal Lloyd-Max scalar quantizer
    of the standard normal N(0,1) at `bits` bits. Centers are sorted ascending.

    These are the well-known Max-quantizer breakpoints. We solve them once via
    iterative Lloyd: alternate between assigning regions to centers and
    moving each center to the conditional mean of its region under N(0,1).
    """
    n_centers = 1 << bits  # 2^bits
    if n_centers <= 1:
        return np.array([], dtype=np.float64), np.zeros(1, dtype=np.float64)

    # Initialize with equal-mass quantiles, which is already a good seed.
    qs = np.linspace(0.5 / n_centers, 1.0 - 0.5 / n_centers, n_centers)
    centers = norm.ppf(qs).astype(np.float64)

    for _ in range(64):  # converges in ~10–20 iters for small bits
        # Decision boundaries are midpoints between adjacent centers.
        boundaries = (centers[:-1] + centers[1:]) / 2.0
        # New centers = E[X | X in region].
        # Use the closed form for truncated normals.
        edges = np.concatenate(([-np.inf], boundaries, [np.inf]))
        new_centers = np.empty_like(centers)
        for i in range(n_centers):
            lo, hi = edges[i], edges[i + 1]
            phi_lo = norm.pdf(lo) if np.isfinite(lo) else 0.0
            phi_hi = norm.pdf(hi) if np.isfinite(hi) else 0.0
            cdf_lo = norm.cdf(lo) if np.isfinite(lo) else 0.0
            cdf_hi = norm.cdf(hi) if np.isfinite(hi) else 1.0
            mass = cdf_hi - cdf_lo
            if mass <= 1e-15:
                new_centers[i] = centers[i]
            else:
                # E[Z | a < Z < b] = (phi(a) - phi(b)) / (CDF(b) - CDF(a))
                new_centers[i] = (phi_lo - phi_hi) / mass
        if np.max(np.abs(new_centers - centers)) < 1e-9:
            centers = new_centers
            break
        centers = new_centers

    boundaries = (centers[:-1] + centers[1:]) / 2.0
    return boundaries, centers


# ----------------------------- Regime split -----------------------------

@dataclass
class Regime:
    start: int
    end: int
    bits: int  # 0/2/4/8

    @property
    def width(self) -> int:
        return self.end - self.start


@dataclass
class RegimeSplit:
    regimes: List[Regime]

    def avg_bits(self, dim: int) -> float:
        total = sum(r.width * r.bits for r in self.regimes)
        return total / dim

    def total_bytes(self, dim: int) -> int:
        bits = sum(r.width * r.bits for r in self.regimes)
        return (bits + 7) // 8


def regime_split_default(dim: int) -> RegimeSplit:
    """Initial rule-of-thumb split tuned to the Phase 1 finding on MiniLM
    (top-32 dims hold 72%, top-64 hold 92%):
        head:  3% of dims @ 8 bits
        core: 17% of dims @ 4 bits
        tail: 80% of dims @ 2 bits  → 2.52 bits/dim avg
    """
    head_end = max(1, round(dim * 0.03))
    core_end = min(dim, head_end + max(1, round(dim * 0.17)))
    return RegimeSplit([
        Regime(0, head_end, 8),
        Regime(head_end, core_end, 4),
        Regime(core_end, dim, 2),
    ])


def regime_split_uniform(dim: int, bits: int) -> RegimeSplit:
    """All-axes-the-same baseline (e.g. uniform 4-bit ~ TurboQuant config)."""
    return RegimeSplit([Regime(0, dim, bits)])


def regime_split_aggressive(dim: int) -> RegimeSplit:
    """Steeper bit allocation — push the tail to 1-bit-equivalent (we use 2)
    and concentrate more bits on the head. Expect lower compression cost,
    possibly more recall loss.
        top  1%  @ 8 bits
        next 9%  @ 4 bits
        rest 90% @ 2 bits  → ~2.18 bits/dim avg
    """
    head = max(1, round(dim * 0.01))
    core = max(1, round(dim * 0.09))
    return RegimeSplit([
        Regime(0, head, 8),
        Regime(head, head + core, 4),
        Regime(head + core, dim, 2),
    ])


def regime_split_concentrated(dim: int) -> RegimeSplit:
    """Most variance lives in d_eff~46/384. Put every bit on the leading axes.
        top  10% @ 8 bits
        next 20% @ 4 bits
        rest 70% @ 2 bits  → ~3.0 bits/dim avg
    """
    head = max(1, round(dim * 0.10))
    core = max(1, round(dim * 0.20))
    return RegimeSplit([
        Regime(0, head, 8),
        Regime(head, head + core, 4),
        Regime(head + core, dim, 2),
    ])


# ----------------------------- EigenVec encoder -----------------------------

@dataclass
class EigenVecEncoder:
    mean: np.ndarray
    basis: np.ndarray   # (dim, dim) — columns are eigenvectors
    sqrt_var: np.ndarray  # (dim,) — sqrt of eigenvalues (whitening)
    split: RegimeSplit
    boundaries_per_bits: dict = field(default_factory=dict)
    centers_per_bits: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, calibration: np.ndarray, split: RegimeSplit) -> "EigenVecEncoder":
        n, dim = calibration.shape
        mean = calibration.mean(axis=0)
        Xc = calibration - mean
        # Use SVD on Xc directly: Xc = U S Vt, so cov = (1/(n-1)) Vt^T diag(S^2) Vt
        # Eigenvectors of covariance = rows of Vt (= columns of V).
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        # Pad to full dim with zero variance directions if rank-deficient.
        eigvals = (s ** 2) / max(n - 1, 1)
        if eigvals.size < dim:
            eigvals = np.concatenate([eigvals, np.zeros(dim - eigvals.size)])
            vt = np.vstack([vt, np.zeros((dim - vt.shape[0], dim))])
        # Floor near-zero eigenvalues to avoid divide-by-zero in whitening.
        eps = max(1e-10, eigvals.max() * 1e-12)
        sqrt_var = np.sqrt(np.clip(eigvals, eps, None))

        basis = vt.T  # (dim, dim) columns = eigenvectors

        # Pre-compute Lloyd-Max codebooks for each unique bit width in the split.
        bbits = sorted({r.bits for r in split.regimes if r.bits > 0})
        boundaries_per_bits = {}
        centers_per_bits = {}
        for b in bbits:
            bnd, ctr = lloyd_max_gaussian_codebook(b)
            boundaries_per_bits[b] = bnd
            centers_per_bits[b] = ctr

        return cls(
            mean=mean.astype(np.float32),
            basis=basis.astype(np.float32),
            sqrt_var=sqrt_var.astype(np.float32),
            split=split,
            boundaries_per_bits=boundaries_per_bits,
            centers_per_bits=centers_per_bits,
        )

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    # Map vectors into whitened eigenbasis: shape (n, dim) f32.
    def to_whitened(self, X: np.ndarray) -> np.ndarray:
        Xc = X - self.mean
        rotated = Xc @ self.basis  # (n, dim)
        return rotated / self.sqrt_var

    # Quantize to per-axis bucket indices (uint16 per axis to be safe).
    def quantize(self, whitened: np.ndarray) -> np.ndarray:
        n, dim = whitened.shape
        codes = np.zeros((n, dim), dtype=np.uint16)
        for r in self.split.regimes:
            if r.bits == 0 or r.width == 0:
                continue
            bnd = self.boundaries_per_bits[r.bits]
            slab = whitened[:, r.start:r.end]
            # searchsorted gives bucket index for each value
            codes[:, r.start:r.end] = np.searchsorted(bnd, slab).astype(np.uint16)
        return codes

    def encode(self, X: np.ndarray) -> np.ndarray:
        return self.quantize(self.to_whitened(X.astype(np.float32)))

    # Decode back to whitened-eigen space (for scoring against a query).
    def decode_whitened(self, codes: np.ndarray) -> np.ndarray:
        n, dim = codes.shape
        out = np.zeros((n, dim), dtype=np.float32)
        for r in self.split.regimes:
            if r.bits == 0 or r.width == 0:
                continue
            ctr = self.centers_per_bits[r.bits].astype(np.float32)
            slab = codes[:, r.start:r.end]
            out[:, r.start:r.end] = ctr[slab]
        return out

    # Score query (one) against codes. Returns (n,) inner-product scores
    # in the original (pre-whitening, post-centering) space.
    def score(self, q: np.ndarray, codes: np.ndarray) -> np.ndarray:
        # Correct fast path:
        #   decoded_x = decoded_eigen @ V^T + mean   (un-rotate, un-center)
        #   score      = decoded_x @ q
        #              = decoded_eigen @ (V^T q) + mean @ q
        # The constant `mean @ q` does not affect ranking, so we omit it.
        # NOTE: q_eigen here is V^T q (NO mean subtraction). Subtracting the
        # mean would introduce a per-row residual via decoded_eigen @ V^T mean.
        if q.ndim != 1:
            q = q.ravel()
        q_eigen = q.astype(np.float32) @ self.basis              # (dim,) = V^T q
        decoded_eigen = self.decode_whitened(codes) * self.sqrt_var  # (n, dim)
        return decoded_eigen @ q_eigen                            # (n,)

    def bytes_per_vector(self) -> int:
        return self.split.total_bytes(self.dim)


# ----------------------------- Brute-force ground truth -----------------------------

def topk_brute(database: np.ndarray, queries: np.ndarray, k: int) -> np.ndarray:
    """Exact inner-product top-k. Returns (n_q, k) array of indices."""
    scores = queries @ database.T  # (n_q, n)
    return np.argpartition(-scores, k - 1, axis=1)[:, :k]


def recall_at_k(predicted: np.ndarray, truth: np.ndarray) -> float:
    """Mean fraction of true top-k that appears in predicted top-k."""
    k = truth.shape[1]
    n_q = truth.shape[0]
    hits = 0
    for i in range(n_q):
        hits += len(set(predicted[i]) & set(truth[i]))
    return hits / (n_q * k)
