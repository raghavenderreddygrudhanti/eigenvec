"""Pinpoint the rotation/transpose error in the fast scorer."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eigenvec_ref import EigenVecEncoder, regime_split_uniform

src = Path.home() / "lang-chain/data/minilm_100k.npy"
X = np.load(src).astype(np.float32)
X = X / np.linalg.norm(X, axis=1, keepdims=True)
rng = np.random.default_rng(7)
perm = rng.permutation(X.shape[0])
calib = X[perm[:5_000]]
db    = X[perm[5_000:5_010]]   # only 10 db items
q     = X[perm[5_010]]

dim = X.shape[1]
enc = EigenVecEncoder.fit(calib, regime_split_uniform(dim, 4))
codes = enc.encode(db)

# Reference path 1: explicit decode then plain dot
decoded_eigen = enc.decode_whitened(codes) * enc.sqrt_var
decoded_x = decoded_eigen @ enc.basis.T + enc.mean   # NOTE: basis cols are eigvecs, so x = V @ eigen-coords; but I built decoded_eigen as a row of "eigen-coords", so decoded_x = decoded_eigen @ V^T
ref_dot = decoded_x @ q

# Reference path 2: dot in eigen space (skip un-rotation)
q_eigen = (q - enc.mean) @ enc.basis     # equivalent to V^T (q-mean)
ref_eigen_dot = decoded_eigen @ q_eigen + enc.mean @ q  # constant offset

# Reference path 3: my current fast scorer
fast = enc.score(q, codes)

print("decoded_x . q (slow ref):", ref_dot)
print("decoded_eigen . q_eigen + const (eigen-space ref):", ref_eigen_dot)
print("encoder.score (fast):", fast)

# Compare
print()
print("slow vs eigen-space:", np.max(np.abs(ref_dot - ref_eigen_dot)))
print("slow vs fast:", np.max(np.abs(ref_dot - fast)))
print("Pearson slow~fast:", np.corrcoef(ref_dot, fast)[0,1])
print("Pearson eigen~fast:", np.corrcoef(ref_eigen_dot, fast)[0,1])

# Probe: what shape is enc.basis?  Are columns or rows the eigenvectors?
print()
print("basis shape:", enc.basis.shape)
# Columns of basis should be unit norm
col_norms = np.linalg.norm(enc.basis, axis=0)[:5]
row_norms = np.linalg.norm(enc.basis, axis=1)[:5]
print("col norms (first 5):", col_norms)
print("row norms (first 5):", row_norms)

# basis @ basis.T  vs  basis.T @ basis  → which is identity?
ortho_cols = np.allclose(enc.basis.T @ enc.basis, np.eye(dim), atol=1e-3)
ortho_rows = np.allclose(enc.basis @ enc.basis.T, np.eye(dim), atol=1e-3)
print("basis.T @ basis = I (cols orthonormal)?", ortho_cols)
print("basis @ basis.T = I (rows orthonormal)?", ortho_rows)
