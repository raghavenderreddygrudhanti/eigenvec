# Contributing

EigenVec is a research-stage prototype. The public API will break before v0.1.

## Development

```bash
# Rust
cargo test
cargo run --example smoke

# Python (after maturin is installed)
pip install maturin
cd eigenvec-python
maturin develop --release
```

## Where to start

- `eigenvec/src/calibrate.rs` — symmetric eigendecomposition is currently
  done by deflated power iteration. A LAPACK-backed routine or randomized
  SVD would be a clean upgrade.
- `eigenvec/src/encode.rs` — per-regime Lloyd-Max codebook fit and
  bit-packing are unimplemented.
- `eigenvec/src/score.rs` — scalar scoring is unimplemented; SIMD comes
  after the scalar reference is correct.
- `scripts/` — Phase 1 (d_eff) is in. Phase 2 (Python prototype recall
  vs FAISS-PQ) is the next milestone.

## Style

- `cargo fmt` before committing.
- `cargo clippy --all-targets --all-features -- -D warnings`.
- New algorithm code lands behind tests on small known matrices first.
