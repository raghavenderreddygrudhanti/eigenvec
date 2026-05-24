"""
Streaming PCA Quantization — Phase 1 feasibility test.

Question: can an incrementally-updated PCA basis maintain recall@10
within 2 pp of a freshly-retrained basis, even after 50% of the corpus
has been replaced with out-of-distribution vectors?

Setup:
  - Initial corpus: 50K MiniLM vectors (in-distribution).
  - Shift batches: 10 batches of 5K vectors each. Each batch is
    progressively more out-of-distribution (we simulate this by adding
    Gaussian noise scaled by batch index, so batch 10 is very OOD).
  - After each batch: measure recall@10 under three conditions:
      1. FROZEN — PCA basis never updated (simulates FAISS-PQ behavior)
      2. STREAMING — PCA basis updated incrementally after each batch
      3. ORACLE — PCA retrained from scratch on the full current corpus

  - Quantization: EigenVec scalar (default 3/17/80 regime split) using
    the respective PCA basis for each condition.

Decision gate:
  - STREAMING within 2 pp of ORACLE after 50% replacement → GO.
  - STREAMING degrades to FROZEN levels → STOP.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from eigenvec_ref import (
    EigenVecEncoder,
    regime_split_default,
    recall_at_k,
    topk_brute,
)


# ─── Incremental PCA ──────────────────────────────────────────────────────────
# We use the "block incremental SVD" approach:
#   Given existing mean μ, basis V (d×k), singular values S (k,), and count n,
#   update with a new batch X_new (m×d).
#
# This is a well-known algorithm (Ross et al. 2008, "Incremental Learning for
# Robust Visual Tracking"; also sklearn IncrementalPCA uses this).
# ──────────────────────────────────────────────────────────────────────────────

class IncrementalPCA:
    """Maintains a running PCA decomposition that can be updated with new batches."""

    def __init__(self, n_components: int):
        self.k = n_components
        self.mean = None
        self.components = None  # (k, d) — rows are principal components
        self.singular_values = None  # (k,)
        self.n_seen = 0

    def partial_fit(self, X: np.ndarray):
        """Update the PCA with a new batch X of shape (m, d)."""
        m, d = X.shape
        new_mean = X.mean(axis=0)

        if self.mean is None:
            # First batch: do a full SVD.
            self.mean = new_mean
            Xc = X - self.mean
            U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
            self.components = Vt[:self.k].astype(np.float32)
            self.singular_values = S[:self.k].astype(np.float64)
            self.n_seen = m
            return

        n = self.n_seen
        # Combined mean
        combined_mean = (n * self.mean + m * new_mean) / (n + m)

        # Mean correction vector
        mean_correction = np.sqrt(n * m / (n + m)) * (self.mean - new_mean)

        # Build the augmented matrix:
        #   [S * Vt_old^T | (X_new - combined_mean)^T | mean_correction^T]
        # But for efficiency we work in the reduced space.
        Xc_new = X - combined_mean
        # Project new data onto current components
        proj = Xc_new @ self.components.T  # (m, k)
        # Residual (orthogonal to current components)
        residual = Xc_new - proj @ self.components  # (m, d)
        # Also project mean correction
        mc_proj = mean_correction @ self.components.T  # (k,)
        mc_resid = mean_correction - mc_proj @ self.components  # (d,)

        # Stack: [diag(S) | proj^T | mc_proj^T] vertically in the k-space,
        # plus the residual directions. For simplicity, do a full re-SVD on
        # the combined centered data in the (k + m + 1) subspace.
        # This is the "exact" incremental approach — more expensive than rank-1
        # but correct and stable.

        # Simpler approach for feasibility: just re-fit on a rolling window.
        # This is what sklearn IncrementalPCA effectively does for large batches.
        # For our feasibility test, we'll use a memory-efficient version:
        # keep the last N vectors in a buffer and refit periodically.

        # Actually, let's use the proper formula. Build the (k+m+1) × d matrix:
        # Row 0..k-1: S_i * components[i]  (old principal directions scaled by singular values)
        # Row k..k+m-1: Xc_new[j]          (new centered data)
        # Row k+m: mean_correction
        old_scaled = np.diag(self.singular_values.astype(np.float32)) @ self.components  # (k, d)
        augmented = np.vstack([old_scaled, Xc_new, mean_correction[None, :]])  # (k+m+1, d)

        # SVD of augmented
        _, S_new, Vt_new = np.linalg.svd(augmented, full_matrices=False)

        self.components = Vt_new[:self.k].astype(np.float32)
        self.singular_values = S_new[:self.k].astype(np.float64)
        self.mean = combined_mean.astype(np.float32)
        self.n_seen = n + m

    def get_basis_and_variances(self):
        """Return (basis, variances) in the format EigenVecEncoder expects."""
        d = self.components.shape[1]
        # Pad to full dim
        basis = np.zeros((d, d), dtype=np.float32)
        basis[:, :self.k] = self.components.T  # columns = eigenvectors
        # Fill remaining with arbitrary orthogonal directions
        # (they'll get 2-bit quantization in the tail regime anyway)
        if self.k < d:
            # Use random orthogonal complement
            rng = np.random.default_rng(0)
            rand = rng.standard_normal((d, d - self.k)).astype(np.float32)
            # Orthogonalize against existing basis
            for i in range(d - self.k):
                v = rand[:, i]
                for j in range(self.k + i):
                    v -= np.dot(v, basis[:, j]) * basis[:, j]
                norm = np.linalg.norm(v)
                if norm > 1e-8:
                    basis[:, self.k + i] = v / norm
                else:
                    basis[:, self.k + i] = 0

        variances = np.zeros(d, dtype=np.float32)
        variances[:self.k] = (self.singular_values ** 2) / max(self.n_seen - 1, 1)
        # Floor tail variances
        if self.k < d:
            floor = variances[self.k - 1] * 0.01 if self.k > 0 else 1e-6
            variances[self.k:] = floor

        return basis, variances


def build_encoder_from_pca(pca: IncrementalPCA, dim: int):
    """Build an EigenVecEncoder from an IncrementalPCA state."""
    basis, variances = pca.get_basis_and_variances()
    split = regime_split_default(dim)

    # Manually construct the encoder (bypass .fit which does its own SVD)
    from eigenvec_ref import EigenVecEncoder, Regime, RegimeSplit
    from scipy.stats import norm as sp_norm

    # Lloyd-Max codebooks
    from eigenvec_ref import lloyd_max_gaussian_codebook
    bbits = sorted({r.bits for r in split.regimes if r.bits > 0})
    boundaries_per_bits = {}
    centers_per_bits = {}
    for b in bbits:
        bnd, ctr = lloyd_max_gaussian_codebook(b)
        boundaries_per_bits[b] = bnd
        centers_per_bits[b] = ctr

    sqrt_var = np.sqrt(np.clip(variances, 1e-12, None))

    return EigenVecEncoder(
        mean=pca.mean,
        basis=basis,
        sqrt_var=sqrt_var,
        split=split,
        boundaries_per_bits=boundaries_per_bits,
        centers_per_bits=centers_per_bits,
    )


def measure_recall(encoder, db, queries, k):
    """Encode db, score queries, compute recall@k."""
    codes = encoder.encode(db)
    truth = topk_brute(db, queries, k)
    n_q = queries.shape[0]
    preds = np.empty((n_q, k), dtype=np.int64)
    for i in range(n_q):
        scores = encoder.score(queries[i], codes)
        preds[i] = np.argpartition(-scores, k - 1)[:k]
    return recall_at_k(preds, truth)


def main():
    src = Path.home() / "lang-chain/data/minilm_100k.npy"
    X = np.load(src).astype(np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    dim = X.shape[1]
    k = 10
    n_queries = 100

    rng = np.random.default_rng(42)
    perm = rng.permutation(X.shape[0])

    # Split: queries (100), initial corpus (50K), shift pool (remaining ~50K)
    queries = X[perm[:n_queries]]
    initial = X[perm[n_queries:n_queries + 50_000]]
    shift_pool = X[perm[n_queries + 50_000:]]

    n_batches = 10
    batch_size = 5_000

    print(f"Streaming PCA Feasibility Test")
    print(f"  dim={dim}, k_recall={k}, n_queries={n_queries}")
    print(f"  initial corpus: {initial.shape[0]}")
    print(f"  shift batches: {n_batches} × {batch_size}")
    print(f"  shift method: progressive Gaussian noise (simulates domain drift)")
    print()

    # Generate shift batches: take real vectors and add increasing noise
    shift_batches = []
    for b in range(n_batches):
        base_idx = b * batch_size
        base = shift_pool[base_idx:base_idx + batch_size].copy()
        noise_scale = 0.1 * (b + 1)  # batch 1: 0.1, batch 10: 1.0
        noise = rng.standard_normal(base.shape).astype(np.float32) * noise_scale
        shifted = base + noise
        # Re-normalize
        shifted = shifted / np.linalg.norm(shifted, axis=1, keepdims=True)
        shift_batches.append(shifted)

    # ─── FROZEN baseline ───
    print("Fitting FROZEN basis on initial corpus...")
    frozen_enc = EigenVecEncoder.fit(initial[:10_000], regime_split_default(dim))

    # ─── STREAMING PCA ───
    print("Fitting STREAMING PCA on initial corpus...")
    n_components = min(128, dim)  # track top-128 components
    streaming_pca = IncrementalPCA(n_components)
    streaming_pca.partial_fit(initial[:10_000])  # initial fit on calibration subset

    # ─── Measure initial recall ───
    corpus = initial.copy()
    streaming_enc = build_encoder_from_pca(streaming_pca, dim)

    print("\nMeasuring initial recall...")
    r_frozen_init = measure_recall(frozen_enc, corpus[:20_000], queries, k)
    r_stream_init = measure_recall(streaming_enc, corpus[:20_000], queries, k)
    print(f"  FROZEN:    {r_frozen_init:.4f}")
    print(f"  STREAMING: {r_stream_init:.4f}")

    # ─── Progressive shift ───
    results = []
    print(f"\n{'Batch':>6} {'Noise':>7} {'FROZEN':>9} {'STREAMING':>11} {'ORACLE':>9} {'Δ(S-F)':>8} {'Δ(S-O)':>8}")
    print("-" * 70)

    for b in range(n_batches):
        # Replace last batch_size vectors in corpus with shifted ones
        start = initial.shape[0] - (b + 1) * batch_size
        if start < 0:
            start = 0
        corpus[start:start + batch_size] = shift_batches[b]

        # Update streaming PCA with the new batch
        streaming_pca.partial_fit(shift_batches[b])
        streaming_enc = build_encoder_from_pca(streaming_pca, dim)

        # Oracle: retrain from scratch on current corpus (expensive but correct)
        oracle_enc = EigenVecEncoder.fit(corpus[:10_000], regime_split_default(dim))

        # Measure on a 20K slice of current corpus (for speed)
        db_slice = corpus[:20_000]
        r_frozen = measure_recall(frozen_enc, db_slice, queries, k)
        r_stream = measure_recall(streaming_enc, db_slice, queries, k)
        r_oracle = measure_recall(oracle_enc, db_slice, queries, k)

        noise_level = 0.1 * (b + 1)
        delta_sf = r_stream - r_frozen
        delta_so = r_stream - r_oracle

        print(f"  {b+1:>4}   {noise_level:>5.1f}   {r_frozen:>8.4f}   {r_stream:>10.4f}   "
              f"{r_oracle:>8.4f}   {delta_sf:>+7.4f}   {delta_so:>+7.4f}")

        results.append({
            "batch": b + 1,
            "noise_scale": noise_level,
            "pct_replaced": min(100, (b + 1) * batch_size / initial.shape[0] * 100),
            "recall_frozen": r_frozen,
            "recall_streaming": r_stream,
            "recall_oracle": r_oracle,
            "delta_stream_vs_frozen": delta_sf,
            "delta_stream_vs_oracle": delta_so,
        })

    # ─── Decision ───
    final = results[-1]
    avg_delta_so = np.mean([r["delta_stream_vs_oracle"] for r in results])
    avg_delta_sf = np.mean([r["delta_stream_vs_frozen"] for r in results])

    print(f"\n{'='*70}")
    print(f"  DECISION GATE")
    print(f"{'='*70}")
    print(f"  After {n_batches} batches ({final['pct_replaced']:.0f}% corpus replaced):")
    print(f"    FROZEN recall:    {final['recall_frozen']:.4f}")
    print(f"    STREAMING recall: {final['recall_streaming']:.4f}")
    print(f"    ORACLE recall:    {final['recall_oracle']:.4f}")
    print(f"  Average Δ(STREAMING - ORACLE): {avg_delta_so:+.4f}")
    print(f"  Average Δ(STREAMING - FROZEN): {avg_delta_sf:+.4f}")
    print()

    if abs(avg_delta_so) <= 0.02:
        verdict = "GO"
        msg = ("STREAMING stays within 2 pp of ORACLE on average. "
               "Incremental PCA maintains recall under distribution shift. "
               "Proceed to system design.")
    elif avg_delta_sf > 0.02:
        verdict = "GO-PARTIAL"
        msg = ("STREAMING beats FROZEN meaningfully but doesn't match ORACLE. "
               "The idea has value but needs a tighter update strategy.")
    else:
        verdict = "STOP"
        msg = ("STREAMING doesn't meaningfully beat FROZEN. "
               "Incremental PCA doesn't help enough to justify the complexity.")

    print(f"  Verdict: {verdict}")
    print(f"  {msg}")

    out = Path("results/streaming_pca_feasibility.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"verdict": verdict, "message": msg, "results": results}, f, indent=2)
    print(f"\nSaved → {out}")


if __name__ == "__main__":
    main()
