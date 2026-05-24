"""Resolve which scorer is actually correct by computing every variant."""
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
db    = X[perm[5_000:5_010]]
q     = X[perm[5_010]]

dim = X.shape[1]
enc = EigenVecEncoder.fit(calib, regime_split_uniform(dim, 4))
codes = enc.encode(db)

# Truth = exact float dot
truth = db @ q
print("truth:", truth)

# decoded_eigen = whitened-decode * sqrt_var = lloyd-centers in eigen-coordinates
decoded_eigen = enc.decode_whitened(codes) * enc.sqrt_var

# Variant A: un-rotate as decoded_eigen @ basis.T  (treat basis cols = eigenvectors)
# x_orig = V @ x_eigen, so when x_eigen is a row vector this is x_eigen @ V^T = decoded_eigen @ basis.T
xA = decoded_eigen @ enc.basis.T + enc.mean
sA = xA @ q

# Variant B: un-rotate as decoded_eigen @ basis  (i.e. assume basis rows = eigenvectors)
xB = decoded_eigen @ enc.basis + enc.mean
sB = xB @ q

# Eigen-space dot reference (should match whichever is correct, modulo constant)
q_eigenA = (q - enc.mean) @ enc.basis     # V^T(q-mean) if basis cols = V
q_eigenB = (q - enc.mean) @ enc.basis.T   # alternative
sEA = decoded_eigen @ q_eigenA + enc.mean @ q
sEB = decoded_eigen @ q_eigenB + enc.mean @ q

# Fast (current encoder.score)
sFast = enc.score(q, codes)

def rho(a, b):
    return np.corrcoef(a, b)[0, 1]

print("\nCorrelations vs truth:")
print(f"  A (decoded @ basis.T + mean):    rho={rho(sA, truth):.4f}  vals[0:3]={sA[:3]}")
print(f"  B (decoded @ basis + mean):      rho={rho(sB, truth):.4f}  vals[0:3]={sB[:3]}")
print(f"  EA (eigen using basis):          rho={rho(sEA, truth):.4f}  vals[0:3]={sEA[:3]}")
print(f"  EB (eigen using basis.T):        rho={rho(sEB, truth):.4f}  vals[0:3]={sEB[:3]}")
print(f"  Fast (encoder.score):            rho={rho(sFast, truth):.4f}  vals[0:3]={sFast[:3]}")
print(f"  truth:                                              vals[0:3]={truth[:3]}")
