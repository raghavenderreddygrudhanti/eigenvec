"""
Phase 2A — verify the EigenVec scorer is mathematically correct.

For a given encoder, the score should equal the inner product between the
query and the *decoded* database vector, computed in original-space (or
equivalently in eigen-space, since rotation is orthonormal).

We measure two things on a small sample:
  1. score-vs-truth correlation: how well does the encoder's score rank
     candidates compared to exact float inner product?
  2. score-vs-decoded-dot agreement: does the fast scorer match a slow
     decode-and-dot reference?

If (2) shows large disagreement → the fast scorer is buggy.
If (2) matches but (1) is poor → the algorithm is correct, just structurally
   weaker than baselines (move on to Option B).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from eigenvec_ref import (  # noqa: E402
    EigenVecEncoder,
    regime_split_default,
    regime_split_uniform,
)


def slow_score_decode_dot(enc: EigenVecEncoder, q: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Reference scorer: decode each compressed vector back to original space,
    then take a plain inner product against the query.

    decoded_eigen[i] = lloyd_centers[code_i] * sqrt_var_i        (per axis)
    decoded_x       = mean + V @ decoded_eigen                    (un-rotate, un-center)
    score           = q . decoded_x                                (raw inner product)
    """
    n, dim = codes.shape
    decoded_eigen = enc.decode_whitened(codes) * enc.sqrt_var       # (n, dim)
    # un-rotate: x_eigen . V^T = x  → un-rotated = decoded_eigen @ V^T
    decoded = decoded_eigen @ enc.basis.T + enc.mean                # (n, dim)
    return decoded @ q


def main() -> int:
    src = Path.home() / "lang-chain/data/minilm_100k.npy"
    X = np.load(src).astype(np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True); norms[norms == 0] = 1.0
    X = X / norms

    rng = np.random.default_rng(7)
    perm = rng.permutation(X.shape[0])
    calib = X[perm[:5_000]]
    db    = X[perm[5_000:5_500]]    # 500 db vectors
    queries = X[perm[5_500:5_510]]  # 10 queries

    dim = X.shape[1]

    for label, split in [
        ("uniform 4-bit", regime_split_uniform(dim, 4)),
        ("uniform 2-bit", regime_split_uniform(dim, 2)),
        ("default 3/17/80", regime_split_default(dim)),
    ]:
        enc = EigenVecEncoder.fit(calib, split)
        codes = enc.encode(db)

        # Truth = exact float inner product (what we ultimately want to rank by).
        truth_scores = db @ queries.T          # (n, n_q)

        for qi in range(min(3, queries.shape[0])):
            q = queries[qi]
            fast = enc.score(q, codes)         # (n,)
            slow = slow_score_decode_dot(enc, q, codes)  # (n,)
            true = truth_scores[:, qi]

            # Compute deltas
            fs_corr = np.corrcoef(fast, slow)[0, 1]
            ft_corr = np.corrcoef(fast, true)[0, 1]
            st_corr = np.corrcoef(slow, true)[0, 1]
            fs_max  = float(np.max(np.abs(fast - slow)))

            # Rank check: how close is fast's top-10 to truth's top-10
            top10_truth = set(np.argpartition(-true, 9)[:10].tolist())
            top10_fast  = set(np.argpartition(-fast, 9)[:10].tolist())
            top10_slow  = set(np.argpartition(-slow, 9)[:10].tolist())
            r_fast = len(top10_truth & top10_fast) / 10
            r_slow = len(top10_truth & top10_slow) / 10

            if qi == 0:
                print(f"\n=== {label}  query #0  (split avg_bits={split.avg_bits(dim):.2f}) ===")
                print(f"  fast↔slow Pearson r:    {fs_corr:.6f}   max abs diff: {fs_max:.6f}")
                print(f"  fast↔truth Pearson r:   {ft_corr:.4f}")
                print(f"  slow↔truth Pearson r:   {st_corr:.4f}")
                print(f"  recall@10 (fast):       {r_fast:.2f}")
                print(f"  recall@10 (slow):       {r_slow:.2f}")
                print(f"  --- score samples (q0, first 5 db items) ---")
                print(f"  truth: {true[:5]}")
                print(f"  fast:  {fast[:5]}")
                print(f"  slow:  {slow[:5]}")
            else:
                print(f"  query #{qi}:  fast↔slow r={fs_corr:.6f}  fast→truth r={ft_corr:.4f}  "
                      f"recall@10 fast={r_fast:.2f} slow={r_slow:.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
