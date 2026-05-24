"""
EigenVec-PQ — combines EigenVec's spectral bit-allocation with FAISS-PQ's
subspace-codebook expressiveness.

Algorithm:
  1. Calibrate eigenbasis V and per-axis variances σ²_i (same as EigenVec).
  2. Define a regime split: each regime is a contiguous block of eigen-axes
     with its own bit budget per subvector.
  3. Within each regime, partition the axes into m subvectors (PQ-style)
     and learn a 2^bits-entry codebook per subvector via k-means on the
     calibration data, in eigen-space (after rotation, before whitening).
  4. Encode: rotate query → project to eigen-axes → for each regime split
     into m subvectors → quantize each subvector to its nearest codeword.
  5. Score: precompute query-to-codebook lookup table per regime per
     subvector (FAISS-PQ trick) → sum lookups.

This combines:
  - EigenVec idea: spend more bits on high-variance regimes
  - FAISS-PQ trick: subspace codebooks far more expressive than scalar bits

If this beats FAISS-PQ at the same total bit budget, we have the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from sklearn.cluster import KMeans


@dataclass
class PQRegime:
    start: int      # first eigen-axis (inclusive)
    end: int        # last eigen-axis (exclusive)
    m_sub: int      # number of subvectors in this regime
    bits: int       # bits per subvector code → 2^bits codebook entries

    @property
    def width(self):
        return self.end - self.start

    @property
    def sub_dim(self):
        return self.width // self.m_sub

    @property
    def total_bits(self):
        return self.m_sub * self.bits


@dataclass
class PQRegimeSplit:
    regimes: List[PQRegime]

    def total_bits(self) -> int:
        return sum(r.total_bits for r in self.regimes)

    def avg_bits(self, dim: int) -> float:
        return self.total_bits() / dim


def split_pq_default(dim: int) -> PQRegimeSplit:
    """Default split tuned for d=384 MiniLM:
        regime 0: dims 0..32   (head, top-32 = 72% of variance)
                  m_sub = 8, sub_dim = 4, bits = 8 → 8 * 8 = 64 bits
        regime 1: dims 32..96  (core, ~92% by 64)
                  m_sub = 16, sub_dim = 4, bits = 6 → 16 * 6 = 96 bits
        regime 2: dims 96..384 (tail)
                  m_sub = 36, sub_dim = 8, bits = 4 → 36 * 4 = 144 bits
    Total: 64 + 96 + 144 = 304 bits = 38 bytes/vec → 0.79 bits/dim
    Comparable to FAISS-PQ at m=192 nbits=4 (96 bytes / 2 bits/dim) but
    much less compressed; will need tuning.
    """
    head = 32
    core = 96
    return PQRegimeSplit([
        PQRegime(0, head, m_sub=8, bits=8),
        PQRegime(head, core, m_sub=16, bits=6),
        PQRegime(core, dim, m_sub=36, bits=4),
    ])


def split_pq_2bits(dim: int) -> PQRegimeSplit:
    """Targets ~2.0 bits/dim total (768 bits) — match FAISS-PQ baseline.
       head 32 dims × 8 bits/sub × 4 subs = 32*8/4 → m=8 subs, total 64 bits
       core 64 dims × 6 bits/sub × 4 subs = ... 64/4=16 subs at 6bits = 96 bits
       tail 288 dims × 4 bits/sub at 4dims/sub = 72 subs * 4 bits = 288 bits...
       Way over budget. Try lighter:
    """
    # Target 768 total bits (2.0 bits/dim).
    # head 32 dims, m=8 subs of dim 4, bits=8 → 64 bits
    # core 96 dims, m=24 subs of dim 4, bits=6 → 144 bits
    # tail 256 dims, m=32 subs of dim 8, bits=4 → 128 bits
    # total 336 bits → 0.875 bits/dim — undershooting
    # Bump up tail:
    # tail 256 dims, m=64 subs of dim 4, bits=4 → 256 bits
    # head 64 + core 144 + tail 256 = 464 bits → 1.21 bits/dim
    # Try larger budgets:
    # head 32 dims at m=16 bits=8 → 128 bits
    # core 96 dims at m=24 bits=6 → 144 bits
    # tail 256 dims at m=64 bits=4 → 256 bits
    # total 528 → 1.375 bits/dim
    # tail m=128 bits=4 → 512, total = 128+144+512 = 784 → 2.04 bits/dim ✓
    return PQRegimeSplit([
        PQRegime(0, 32, m_sub=16, bits=8),    # 128 bits
        PQRegime(32, 128, m_sub=24, bits=6),  # 144 bits
        PQRegime(128, dim, m_sub=128, bits=4),# 512 bits
    ])


def split_pq_4bits(dim: int) -> PQRegimeSplit:
    """~4.0 bits/dim total (1536 bits) — match FAISS-PQ-4bit-equivalent."""
    return PQRegimeSplit([
        PQRegime(0, 32, m_sub=32, bits=8),     # 256 bits
        PQRegime(32, 128, m_sub=48, bits=8),   # 384 bits
        PQRegime(128, dim, m_sub=128, bits=7), # 896 bits
    ])


@dataclass
class EigenVecPQEncoder:
    mean: np.ndarray            # (dim,)
    basis: np.ndarray           # (dim, dim)
    sqrt_var: np.ndarray        # (dim,)
    split: PQRegimeSplit
    # codebooks[regime_idx][sub_idx] is (2^bits, sub_dim) array of centroids
    codebooks: List[List[np.ndarray]] = field(default_factory=list)

    @classmethod
    def fit(cls, calibration: np.ndarray, split: PQRegimeSplit, seed: int = 42) -> "EigenVecPQEncoder":
        n, dim = calibration.shape
        # validate split
        cursor = 0
        for r in split.regimes:
            if r.start != cursor:
                raise ValueError(f"regime gap at {cursor}, got {r.start}")
            if r.width % r.m_sub != 0:
                raise ValueError(f"regime [{r.start},{r.end}) width {r.width} "
                                 f"not divisible by m_sub={r.m_sub}")
            cursor = r.end
        if cursor != dim:
            raise ValueError(f"regimes cover {cursor}, expected {dim}")

        # eigenspectral fit (same as EigenVec)
        mean = calibration.mean(axis=0)
        Xc = calibration - mean
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        eigvals = (s ** 2) / max(n - 1, 1)
        if eigvals.size < dim:
            eigvals = np.concatenate([eigvals, np.zeros(dim - eigvals.size)])
            vt = np.vstack([vt, np.zeros((dim - vt.shape[0], dim))])
        eps = max(1e-10, eigvals.max() * 1e-12)
        sqrt_var = np.sqrt(np.clip(eigvals, eps, None))
        basis = vt.T.astype(np.float32)

        # Project calibration into eigen-space.
        Xeigen = (calibration - mean) @ basis  # (n, dim)

        codebooks: List[List[np.ndarray]] = []
        for r in split.regimes:
            ks = []
            slab = Xeigen[:, r.start:r.end]
            for sub_i in range(r.m_sub):
                lo = sub_i * r.sub_dim
                hi = lo + r.sub_dim
                sub = slab[:, lo:hi]
                k = 1 << r.bits
                # k-means in eigen-space
                km = KMeans(n_clusters=k, n_init=4, random_state=seed,
                            max_iter=20)
                km.fit(sub)
                ks.append(km.cluster_centers_.astype(np.float32))
            codebooks.append(ks)

        return cls(
            mean=mean.astype(np.float32),
            basis=basis,
            sqrt_var=sqrt_var.astype(np.float32),
            split=split,
            codebooks=codebooks,
        )

    @property
    def dim(self) -> int:
        return self.mean.shape[0]

    def encode(self, X: np.ndarray) -> np.ndarray:
        """Encode (n, dim) → list of per-regime (n, m_sub) uint16 code arrays
        flattened into a single (n, total_subs) uint16 array (we keep them in
        order: regime 0 subs, then regime 1, then regime 2)."""
        n = X.shape[0]
        Xeigen = (X.astype(np.float32) - self.mean) @ self.basis  # (n, dim)
        codes_per_regime = []
        for ridx, r in enumerate(self.split.regimes):
            slab = Xeigen[:, r.start:r.end]
            n_subs = r.m_sub
            sub_codes = np.empty((n, n_subs), dtype=np.uint16)
            for si in range(n_subs):
                lo = si * r.sub_dim
                hi = lo + r.sub_dim
                sub = slab[:, lo:hi]
                cb = self.codebooks[ridx][si]
                # nearest centroid
                d = np.linalg.norm(sub[:, None, :] - cb[None, :, :], axis=2)
                sub_codes[:, si] = np.argmin(d, axis=1).astype(np.uint16)
            codes_per_regime.append(sub_codes)
        return np.concatenate(codes_per_regime, axis=1)

    def score(self, q: np.ndarray, codes: np.ndarray) -> np.ndarray:
        """Inner-product scoring via PQ lookup tables. Returns (n,) scores."""
        # rotate query to eigen-space (no mean subtraction — see EigenVec scorer fix)
        q_eigen = q.astype(np.float32) @ self.basis  # (dim,)

        n = codes.shape[0]
        scores = np.zeros(n, dtype=np.float32)
        offset = 0
        for ridx, r in enumerate(self.split.regimes):
            n_subs = r.m_sub
            for si in range(n_subs):
                lo = si * r.sub_dim
                hi = lo + r.sub_dim
                cb = self.codebooks[ridx][si]                # (k, sub_dim)
                # LUT: dot product between q_eigen[lo:hi] and each centroid
                lut = cb @ q_eigen[r.start + lo:r.start + hi]  # (k,)
                scores += lut[codes[:, offset + si]]
            offset += n_subs
        return scores

    def bytes_per_vector(self) -> int:
        return (self.split.total_bits() + 7) // 8


def split_pq_match_pq_2bits(dim: int) -> PQRegimeSplit:
    """Closer match to FAISS-PQ at 2 bits/dim, with stronger head allocation."""
    return PQRegimeSplit([
        PQRegime(0, 32, m_sub=16, bits=8),    # 128 bits
        PQRegime(32, 96, m_sub=16, bits=6),   # 96 bits
        PQRegime(96, dim, m_sub=72, bits=8),  # 576 bits
        # total 800 bits = 2.08 bits/dim
    ])


def split_pq_match_pq_2bits_v2(dim: int) -> PQRegimeSplit:
    """All m_sub=4-dim subs but with bit budgets following spectral allocation."""
    # dim=384, sub_dim=4 → 96 subvectors total
    # If bits=8 across all: 96*8 = 768 bits = 2.0 bits/dim ← exactly matches FAISS-PQ-8bit
    # We'll vary bits per regime to test if spectral allocation helps at the same total.
    return PQRegimeSplit([
        PQRegime(0, 32, m_sub=8, bits=8),     # 64 bits  (sub_dim=4)
        PQRegime(32, 96, m_sub=16, bits=8),   # 128 bits (sub_dim=4)
        PQRegime(96, dim, m_sub=72, bits=8),  # 576 bits (sub_dim=4)
        # total 768 bits = 2.0 bits/dim ← same as FAISS-PQ
    ])
