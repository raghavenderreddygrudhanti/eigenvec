"""
EigenVec — Phase 1 validation.

Question: do real sentence embeddings have low effective dimensionality
(spectral concentration) that we can exploit with per-regime quantization,
the way SpectralQuant exploits LLM-attention-key concentration?

Methodology:
  1. Load a real embedding corpus (default: 100K sentence-transformer
     embeddings from all-MiniLM-L6-v2, dim=384).
  2. Optionally L2-normalize (vector-DB convention; embeddings are typically
     already normalized).
  3. Compute the eigenspectrum of the covariance matrix Σ = X^T X / n.
  4. Report several "effective dimension" measures:
       - d_eff (participation ratio): (Σ λ_i)^2 / Σ λ_i^2
       - cumulative-variance thresholds: dims to reach 50/80/90/95/99% of variance
       - top-k variance share: variance fraction in top-1, top-5, top-20 dims
  5. Compare against a Gaussian baseline of the same dim — what TurboVec
     implicitly assumes after random rotation. The baseline d_eff equals
     dim exactly for isotropic Gaussian.

Decision gate:
  - If d_eff <= ~30% of dim, spectral concentration is real → proceed to
    EigenVec algorithm.
  - If d_eff >= ~70% of dim, embeddings are nearly isotropic → the algorithm
    needs a different design.
  - Anything in between is interesting; do a deeper look before committing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np


def participation_ratio(eigvals: np.ndarray) -> float:
    """d_eff = (sum λ)^2 / sum λ^2 — how many dimensions effectively
    contribute to the covariance. For isotropic data d_eff = dim.
    For perfectly low-rank-r data d_eff = r.
    """
    eigvals = np.asarray(eigvals, dtype=np.float64)
    eigvals = eigvals[eigvals > 0]
    if eigvals.size == 0:
        return 0.0
    return float((eigvals.sum() ** 2) / (eigvals ** 2).sum())


def cumvar_dims(eigvals_desc: np.ndarray, fractions=(0.5, 0.8, 0.9, 0.95, 0.99)) -> dict:
    """Number of leading dimensions needed to reach each cumulative-variance
    fraction. Smaller numbers = more concentration."""
    total = float(eigvals_desc.sum())
    if total <= 0:
        return {f"{int(f*100)}%": -1 for f in fractions}
    cum = np.cumsum(eigvals_desc) / total
    out = {}
    for f in fractions:
        # First index where cum >= f, then convert to a count (1-based).
        idx = int(np.searchsorted(cum, f) + 1)
        out[f"{int(f * 100)}%"] = idx
    return out


def topk_share(eigvals_desc: np.ndarray, ks=(1, 4, 8, 16, 32, 64)) -> dict:
    total = float(eigvals_desc.sum())
    if total <= 0:
        return {f"top{k}": 0.0 for k in ks}
    return {f"top{k}": float(eigvals_desc[:k].sum() / total) for k in ks}


def measure_one(name: str, X: np.ndarray, normalize: bool) -> dict:
    n, dim = X.shape
    if normalize:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        X = (X / norms).astype(np.float32)

    # Center for covariance. (Embeddings often have a non-zero mean; SpectralQuant
    # uses centered covariance.)
    mean = X.mean(axis=0, keepdims=True)
    Xc = X - mean

    # Use SVD on Xc for stable eigvals (X^T X / n eigvals = singular values^2 / n).
    # Computed in float32 for speed; converted to float64 for accumulation.
    t0 = time.time()
    # randomized SVD would be faster on huge n, but np.linalg.svd is fine at 100K x 384.
    s = np.linalg.svd(Xc.astype(np.float32), compute_uv=False)
    eig_time = time.time() - t0
    eigvals_desc = (s.astype(np.float64) ** 2) / max(n - 1, 1)  # variance contribution per axis

    deff = participation_ratio(eigvals_desc)
    cum = cumvar_dims(eigvals_desc)
    top = topk_share(eigvals_desc)

    print(f"\n=== {name}  (n={n}, dim={dim}, normalized={normalize}) ===")
    print(f"  SVD time: {eig_time:.2f}s")
    print(f"  Mean norm before normalization: {np.linalg.norm(X, axis=1).mean():.4f}")
    print(f"  d_eff (participation ratio):  {deff:.2f}  / {dim}     "
          f"({100 * deff / dim:.1f}% of dim)")
    print(f"  Dims to reach cumulative variance:")
    for k, v in cum.items():
        print(f"    {k:>4}: {v:>4} dims  ({100 * v / dim:.1f}% of dim)")
    print(f"  Variance share of top-k principal components:")
    for k, v in top.items():
        print(f"    {k:>5}: {v * 100:.2f}%")

    return {
        "name": name,
        "n": int(n),
        "dim": int(dim),
        "normalize": bool(normalize),
        "eig_time_s": float(eig_time),
        "d_eff": float(deff),
        "d_eff_frac_of_dim": float(deff / dim),
        "cumvar_dims": cum,
        "topk_share": top,
        "top_eigvals": [float(x) for x in eigvals_desc[:32]],
    }


def gaussian_baseline(n: int, dim: int) -> np.ndarray:
    """Isotropic N(0, 1/dim) — the distribution TurboVec's random-rotation step
    converges to. d_eff for this should be very close to dim (no concentration).
    """
    rng = np.random.default_rng(seed=42)
    X = rng.standard_normal((n, dim)).astype(np.float32) / np.sqrt(dim)
    return X


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default=str(Path.home() / "lang-chain/data/minilm_100k.npy"),
                    help="Path to a .npy file with a (n, dim) float32 embedding matrix.")
    ap.add_argument("--name", default="MiniLM-L6-v2 100K",
                    help="Display name for the embedding source.")
    ap.add_argument("--no-normalize", action="store_true",
                    help="Skip L2 normalization (default: normalize).")
    ap.add_argument("--baseline-dim", type=int, default=None,
                    help="Also measure an isotropic Gaussian of this dim (default: same as embeddings).")
    ap.add_argument("--out", default="results/phase1_deff.json")
    args = ap.parse_args()

    if not os.path.exists(args.embeddings):
        print(f"ERROR: embeddings file not found: {args.embeddings}", file=sys.stderr)
        return 1

    print(f"Loading {args.embeddings} ...")
    X = np.load(args.embeddings)
    if X.ndim != 2:
        print(f"ERROR: expected 2D embedding matrix, got shape {X.shape}", file=sys.stderr)
        return 1
    n, dim = X.shape
    print(f"  shape = {X.shape}, dtype = {X.dtype}")

    results = []
    real = measure_one(args.name, X, normalize=not args.no_normalize)
    results.append(real)

    base_dim = args.baseline_dim if args.baseline_dim is not None else dim
    baseline = measure_one(
        f"Isotropic Gaussian (TurboVec-assumed shape, dim={base_dim})",
        gaussian_baseline(min(n, 50_000), base_dim),
        normalize=False,  # baseline is the raw distribution we compare against
    )
    results.append(baseline)

    # ---- Decision gate ----
    print("\n" + "=" * 70)
    print("  DECISION GATE")
    print("=" * 70)
    real_frac = real["d_eff_frac_of_dim"] * 100
    base_frac = baseline["d_eff_frac_of_dim"] * 100
    print(f"  Real embeddings:       d_eff = {real['d_eff']:.1f} / {real['dim']}  "
          f"({real_frac:.1f}% of dim)")
    print(f"  Isotropic baseline:    d_eff = {baseline['d_eff']:.1f} / {baseline['dim']}  "
          f"({base_frac:.1f}% of dim)")
    print()
    print(f"  Concentration gap (lower = stronger signal for EigenVec): "
          f"{real_frac - base_frac:+.1f} pp")
    print()
    if real_frac <= 30:
        verdict = "GO"
        msg = ("Strong concentration. EigenVec's per-regime quantization should "
               "comfortably beat data-oblivious approaches. Proceed to algorithm design.")
    elif real_frac <= 60:
        verdict = "GO-WITH-CAUTION"
        msg = ("Moderate concentration. EigenVec can still win on recall at fixed "
               "compression, but the margin will be smaller and the regime split "
               "matters more. Proceed but plan a careful Phase 2.")
    elif real_frac <= 80:
        verdict = "REDESIGN"
        msg = ("Weak concentration. Per-regime quantization will give a small win "
               "at best. Consider a different angle (rotation + uniform 2-bit + "
               "renormalization, or a learned codebook).")
    else:
        verdict = "STOP"
        msg = ("Embeddings are nearly isotropic. Spectral approach buys little. "
               "TurboVec's random-rotation assumption is essentially correct for "
               "this data. Don't build EigenVec on top of this.")

    print(f"  Verdict: {verdict}")
    print(f"  {msg}")
    print()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"verdict": verdict, "message": msg, "measurements": results},
                  f, indent=2)
    print(f"Saved → {out_path}")
    return 0 if verdict in ("GO", "GO-WITH-CAUTION") else 2


if __name__ == "__main__":
    sys.exit(main())
