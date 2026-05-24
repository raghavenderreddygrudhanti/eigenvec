"""
Phase 2B — EigenVec-PQ benchmark.

Compares EigenVec with PQ-style subspace codebooks against:
  - The original scalar-Lloyd EigenVec (Phase 2A)
  - FAISS-PQ at the same total bit budget
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from eigenvec_ref import (  # noqa: E402
    EigenVecEncoder, regime_split_default, regime_split_uniform,
    recall_at_k, topk_brute,
)
from eigenvec_pq import (  # noqa: E402
    EigenVecPQEncoder, split_pq_match_pq_2bits_v2, split_pq_match_pq_2bits,
    split_pq_2bits, split_pq_4bits,
)
import faiss


def split_data(X, n_calib, n_query, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(X.shape[0])
    return X[perm[:n_calib]], X[perm[n_calib:n_calib + n_query]], X[perm[n_calib + n_query:]]


def time_block(label):
    class _T:
        def __enter__(self):
            self.t0 = time.time(); return self
        def __exit__(self, *_):
            self.elapsed = time.time() - self.t0
            print(f"    {label}: {self.elapsed:.2f}s")
    return _T()


def run_eigenvec_pq(label, calib, db, queries, split, k, truth):
    print(f"\n--- {label}  (avg_bits = {split.avg_bits(db.shape[1]):.2f}) ---")
    with time_block("calibrate (PCA + per-regime k-means)"):
        enc = EigenVecPQEncoder.fit(calib, split)
    with time_block("encode db"):
        codes = enc.encode(db)
    print(f"    bytes/vec = {enc.bytes_per_vector()}  "
          f"(vs {db.shape[1]*4} for fp32 → {db.shape[1]*4/enc.bytes_per_vector():.1f}x)")
    with time_block("search"):
        n_q = queries.shape[0]
        preds = np.empty((n_q, k), dtype=np.int64)
        for i in range(n_q):
            scores = enc.score(queries[i], codes)
            preds[i] = np.argpartition(-scores, k - 1)[:k]
    r = recall_at_k(preds, truth)
    print(f"    recall@{k} = {r:.4f}")
    return {"label": label, "avg_bits": split.avg_bits(db.shape[1]),
            "bytes_per_vec": enc.bytes_per_vector(), "recall_at_k": r}


def run_eigenvec_scalar(label, calib, db, queries, split, k, truth):
    print(f"\n--- {label}  (avg_bits = {split.avg_bits(db.shape[1]):.2f}) ---")
    with time_block("calibrate"):
        enc = EigenVecEncoder.fit(calib, split)
    with time_block("encode db"):
        codes = enc.encode(db)
    print(f"    bytes/vec = {enc.bytes_per_vector()}")
    with time_block("search"):
        n_q = queries.shape[0]
        preds = np.empty((n_q, k), dtype=np.int64)
        for i in range(n_q):
            scores = enc.score(queries[i], codes)
            preds[i] = np.argpartition(-scores, k - 1)[:k]
    r = recall_at_k(preds, truth)
    print(f"    recall@{k} = {r:.4f}")
    return {"label": label, "avg_bits": split.avg_bits(db.shape[1]),
            "bytes_per_vec": enc.bytes_per_vector(), "recall_at_k": r}


def run_faiss_pq(db, queries, m, nbits, k, truth):
    label = f"FAISS-PQ m={m} nbits={nbits}"
    print(f"\n--- {label}  (avg_bits = {m*nbits/db.shape[1]:.2f}) ---")
    dim = db.shape[1]
    if dim % m != 0:
        print(f"    skipped: dim {dim} not divisible by m={m}"); return None
    db_c = np.ascontiguousarray(db, dtype=np.float32)
    q_c = np.ascontiguousarray(queries, dtype=np.float32)
    index = faiss.IndexPQ(dim, m, nbits)
    index.metric_type = faiss.METRIC_INNER_PRODUCT
    with time_block("train"): index.train(db_c)
    with time_block("add"):   index.add(db_c)
    with time_block("search"):_, preds = index.search(q_c, k)
    r = recall_at_k(preds, truth)
    print(f"    bytes/vec = {(m*nbits+7)//8}, recall@{k} = {r:.4f}")
    return {"label": label, "avg_bits": (m*nbits)/dim,
            "bytes_per_vec": (m*nbits+7)//8, "recall_at_k": r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default=str(Path.home() / "lang-chain/data/minilm_100k.npy"))
    ap.add_argument("--n-calib", type=int, default=10_000)
    ap.add_argument("--n-query", type=int, default=200)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", default="results/phase2b_pq.json")
    args = ap.parse_args()

    X = np.load(args.embeddings).astype(np.float32)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    print(f"Loaded {X.shape}")
    calib, queries, db = split_data(X, args.n_calib, args.n_query)
    print(f"  calibration: {calib.shape[0]}, queries: {queries.shape[0]}, db: {db.shape[0]}")

    print("\n=== ground truth (exact inner product) ===")
    with time_block("brute"):
        truth = topk_brute(db, queries, args.k)

    dim = db.shape[1]
    results = []

    # FAISS-PQ baselines for comparison
    for m, nbits in [(96, 8), (192, 8), (192, 4)]:
        r = run_faiss_pq(db, queries, m, nbits, args.k, truth)
        if r: results.append(r)

    # EigenVec-PQ candidates at ~2 bits/dim and ~4 bits/dim
    for label, split in [
        ("EigenVec-PQ match-2bit-v2 (8/16/72 m, 8/8/8 b)", split_pq_match_pq_2bits_v2(dim)),
        ("EigenVec-PQ heavy-head (16/16/72 m, 8/6/8 b)",  split_pq_match_pq_2bits(dim)),
        ("EigenVec-PQ default (8/16/36 m, 8/6/4 b)",     None),  # placeholder
    ]:
        if split is None:
            from eigenvec_pq import split_pq_default
            split = split_pq_default(dim)
        r = run_eigenvec_pq(label, calib, db, queries, split, args.k, truth)
        if r: results.append(r)

    # EigenVec scalar (Phase 2A best) — for context
    from eigenvec_ref import regime_split_default
    r = run_eigenvec_scalar("EigenVec scalar default (3/17/80)", calib, db, queries,
                            regime_split_default(dim), args.k, truth)
    results.append(r)

    print("\n" + "=" * 78)
    print(f"  SUMMARY  (recall@{args.k}, n_db={db.shape[0]}, n_q={queries.shape[0]})")
    print("=" * 78)
    print(f"  {'Config':<55} {'avg-bits':>10} {'bytes/vec':>11} {'recall':>8}")
    print("  " + "-" * 88)
    for rr in sorted(results, key=lambda x: x["avg_bits"]):
        print(f"  {rr['label']:<55} {rr['avg_bits']:>9.2f}  {rr['bytes_per_vec']:>10}  "
              f"{rr['recall_at_k']:>7.4f}")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f: json.dump({"results": results}, f, indent=2)
    print(f"\nSaved → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
