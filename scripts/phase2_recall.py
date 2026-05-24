"""
Phase 2 — Recall benchmark for the EigenVec NumPy reference.

What this measures, all on the same 100K MiniLM corpus:

  - FAISS Flat (oracle, exact float)            → recall = 1.000
  - EigenVec at several regime configs           → recall vs bits/dim
  - FAISS PQ at matching avg-bits-per-dim         → baseline at same compression
  - Uniform 4-bit through EigenVec frame         → TurboQuant-style baseline

Decision after Phase 2:
  - If EigenVec beats FAISS-PQ on recall@10 at the same compression → port to Rust.
  - If not, redesign the regime split or the codebook before any Rust work.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from eigenvec_ref import (  # noqa: E402
    EigenVecEncoder,
    Regime,
    RegimeSplit,
    regime_split_aggressive,
    regime_split_concentrated,
    regime_split_default,
    regime_split_uniform,
    recall_at_k,
    topk_brute,
)

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


def split_data(X: np.ndarray, n_calib: int, n_query: int, seed: int = 42):
    """Carve the corpus into (calibration, database, queries) without overlap."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    perm = rng.permutation(n)
    calib_idx = perm[:n_calib]
    query_idx = perm[n_calib:n_calib + n_query]
    db_idx = perm[n_calib + n_query:]
    return X[calib_idx], X[db_idx], X[query_idx]


def time_block(label: str):
    class _Timer:
        def __enter__(self):
            self.t0 = time.time()
            return self
        def __exit__(self, *_):
            self.elapsed = time.time() - self.t0
            print(f"    {label}: {self.elapsed:.2f}s")
    return _Timer()


def run_eigenvec(label: str, calibration: np.ndarray, database: np.ndarray,
                 queries: np.ndarray, split: RegimeSplit, k: int, truth: np.ndarray):
    print(f"\n--- {label}  (avg_bits = {split.avg_bits(database.shape[1]):.2f}) ---")
    with time_block("calibrate"):
        enc = EigenVecEncoder.fit(calibration, split)
    with time_block("encode db"):
        codes = enc.encode(database)
    print(f"    bytes/vec = {enc.bytes_per_vector()}  "
          f"(vs {database.shape[1]*4} for fp32 → {database.shape[1]*4/enc.bytes_per_vector():.1f}x)")
    with time_block("search"):
        n_q = queries.shape[0]
        preds = np.empty((n_q, k), dtype=np.int64)
        for i in range(n_q):
            scores = enc.score(queries[i], codes)
            preds[i] = np.argpartition(-scores, k - 1)[:k]
    r = recall_at_k(preds, truth)
    print(f"    recall@{k} = {r:.4f}")
    return {
        "label": label,
        "avg_bits": split.avg_bits(database.shape[1]),
        "bytes_per_vec": enc.bytes_per_vector(),
        "recall_at_k": r,
        "n_database": int(database.shape[0]),
        "n_queries": int(queries.shape[0]),
    }


def run_faiss_pq(database: np.ndarray, queries: np.ndarray, m: int, nbits: int,
                 k: int, truth: np.ndarray):
    if not HAS_FAISS:
        return None
    label = f"FAISS-PQ m={m} nbits={nbits}"
    print(f"\n--- {label}  (avg_bits = {m*nbits/database.shape[1]:.2f}) ---")
    dim = database.shape[1]
    if dim % m != 0:
        print(f"    skipped: dim {dim} not divisible by m={m}")
        return None
    db = np.ascontiguousarray(database, dtype=np.float32)
    q = np.ascontiguousarray(queries, dtype=np.float32)
    index = faiss.IndexPQ(dim, m, nbits)
    index.metric_type = faiss.METRIC_INNER_PRODUCT
    with time_block("train"):
        index.train(db)
    with time_block("add"):
        index.add(db)
    with time_block("search"):
        _, preds = index.search(q, k)
    r = recall_at_k(preds, truth)
    bytes_per_vec = (m * nbits + 7) // 8
    print(f"    bytes/vec = {bytes_per_vec}")
    print(f"    recall@{k} = {r:.4f}")
    return {
        "label": label,
        "avg_bits": (m * nbits) / dim,
        "bytes_per_vec": bytes_per_vec,
        "recall_at_k": r,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default=str(Path.home() / "lang-chain/data/minilm_100k.npy"))
    ap.add_argument("--n-calib", type=int, default=10_000)
    ap.add_argument("--n-query", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/phase2_recall.json")
    args = ap.parse_args()

    X = np.load(args.embeddings).astype(np.float32)
    # Embeddings are already L2-normalized, but normalize again to be safe.
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    X = X / norms

    print(f"Loaded {X.shape}  (dtype {X.dtype})")
    calib, database, queries = split_data(X, args.n_calib, args.n_query)
    print(f"  calibration: {calib.shape[0]}")
    print(f"  database:    {database.shape[0]}")
    print(f"  queries:     {queries.shape[0]}")

    print("\n=== ground truth (exact inner product) ===")
    with time_block("brute-force top-k"):
        truth = topk_brute(database, queries, args.k)

    dim = database.shape[1]
    results = []

    # ---- EigenVec configs ----
    for label, split in [
        ("EigenVec uniform-4bit",       regime_split_uniform(dim, 4)),
        ("EigenVec uniform-2bit",       regime_split_uniform(dim, 2)),
        ("EigenVec default (3/17/80)",  regime_split_default(dim)),
        ("EigenVec aggressive (1/9/90)", regime_split_aggressive(dim)),
        ("EigenVec concentrated (10/20/70)", regime_split_concentrated(dim)),
    ]:
        results.append(run_eigenvec(label, calib, database, queries, split, args.k, truth))

    # ---- FAISS-PQ baselines ----
    # PQ encodes each m-dim subvector with nbits.  Bits/dim = m*nbits/dim.
    # Pick configs at matching bits/dim for fair comparison.
    if HAS_FAISS:
        # dim=384, choose m that divides cleanly:
        # m=48, nbits=4 → 192 bits → 0.5 bits/dim   (nope, too low)
        # m=64, nbits=4 → 256 bits → ~0.67/dim
        # m=96, nbits=4 → 384 bits → 1.0/dim
        # m=192, nbits=4 → 768 bits → 2.0/dim
        # m=192, nbits=8 → 1536 bits → 4.0/dim
        # m=96, nbits=8  → 768 bits → 2.0/dim
        for m, nbits in [(192, 4), (96, 8), (192, 8), (96, 4)]:
            r = run_faiss_pq(database, queries, m, nbits, args.k, truth)
            if r is not None:
                results.append(r)

    # ---- Final summary ----
    print("\n" + "=" * 78)
    print(f"  SUMMARY  (recall@{args.k}, n_db={database.shape[0]}, n_q={queries.shape[0]})")
    print("=" * 78)
    print(f"  {'Config':<42} {'avg-bits':>10} {'bytes/vec':>11} {'recall':>8}")
    print("  " + "-" * 76)
    for r in sorted(results, key=lambda r: r["avg_bits"]):
        print(f"  {r['label']:<42} {r['avg_bits']:>9.2f}  {r['bytes_per_vec']:>10}  "
              f"{r['recall_at_k']:>7.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"k": args.k, "n_calib": args.n_calib, "n_db": int(database.shape[0]),
                   "n_q": int(queries.shape[0]), "results": results}, f, indent=2)
    print(f"\nSaved → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
