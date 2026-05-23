# EigenVec

**Spectral-aware vector quantization for embedding-based retrieval.**

EigenVec compresses dense embedding vectors by rotating them into the
corpus's own eigenbasis, then quantizing each eigen-axis with a bit budget
proportional to its variance. Real sentence embeddings (e.g. MiniLM, BGE,
OpenAI `text-embedding-3`) are highly **anisotropic** — the variance is
concentrated in a small fraction of dimensions. Existing data-oblivious
quantizers like TurboQuant ignore this and spend bits uniformly. EigenVec
spends bits where signal lives.

> **Status:** v0.0.1 — early scaffold. The Phase 1 d_eff measurement is in,
> the Rust crate is wired, the algorithm is being implemented. **Not** a
> usable vector index yet.

---

## Phase 1 finding (the reason this project exists)

Run on 100K `all-MiniLM-L6-v2` embeddings, `dim = 384`:

| Measurement | Real MiniLM | Isotropic baseline (what TurboQuant assumes) |
|---|---:|---:|
| Effective dimension (d_eff) | **46.3** | 381.0 |
| Dims for 50% of variance | **17** | 178 |
| Dims for 80% of variance | **41** | 298 |
| Variance share of top-32 dims | **72.5%** | 9.6% |
| Variance share of top-64 dims | **92.0%** | 18.9% |

Real embeddings live in roughly **12% of their nominal dimensions**.
TurboQuant spends bits as if they were spread over 99% of them.

Reproduce: `python3 scripts/phase1_deff.py`

---

## Algorithm sketch

1. **Calibrate** on a few thousand corpus vectors. Compute the centered
   eigenbasis V and per-axis variances σ²_i.
2. **Split** the eigenbasis into K *regimes* (default: top 3% at 8 bits,
   next 17% at 4 bits, remaining 80% at 2 bits → ~2.5 bits/dim avg).
3. **Encode** every vector by: subtract mean → rotate into V → quantize
   each regime with its own Lloyd-Max codebook fit to that regime's
   per-axis variance.
4. **Score** queries against compressed vectors using a pre-rotated query
   (one rotation per query, none per database vector).

The novelty over TurboQuant is the data-aware rotation; the novelty over
SpectralQuant (which inspired the regime idea) is applying it to vector-DB
embeddings rather than LLM-attention KV cache.

## Roadmap

- [x] Phase 1 — d_eff validation on real embeddings
- [ ] Phase 2 — Python prototype, recall vs FAISS-PQ on 100K MiniLM
- [ ] Phase 3 — Rust scalar implementation, persistence, CI
- [ ] Phase 4 — NEON + AVX2/AVX-512 SIMD scoring
- [ ] Phase 5 — Python bindings via PyO3, paper writeup

## Project layout

```
eigenvec/
├── Cargo.toml                  workspace root
├── eigenvec/                   Rust crate (algorithm)
│   ├── src/lib.rs
│   ├── src/calibrate.rs        eigenspectral calibration
│   ├── src/regime.rs           regime split + bit allocation
│   ├── src/encode.rs           rotation + per-regime Lloyd-Max + bit-pack
│   ├── src/score.rs            scoring kernel (scalar; SIMD later)
│   ├── src/index.rs            EigenVecIndex public API
│   └── examples/smoke.rs
├── eigenvec-python/            PyO3 bindings → pip install eigenvec
├── scripts/                    Phase 1 / 2 validation scripts
│   └── phase1_deff.py
├── results/                    Reproducible measurement outputs
├── benchmarks/                 Recall + latency benchmarks (Python)
├── README.md
├── LICENSE                     MIT
└── CONTRIBUTING.md
```

## Influences and references

- **TurboQuant** (Zandieh et al., ICLR 2026) — data-oblivious random rotation
  + Lloyd-Max scalar quantization. EigenVec replaces the rotation step.
- **TurboVec** (`github.com/RyanCodrai/turbovec`) — production-grade Rust
  implementation of TurboQuant. EigenVec follows the same workspace shape
  and uses similar SIMD strategy in later phases.
- **SpectralQuant** (Gopinath, NeurIPS 2026 submission) — LLM-attention KV
  cache compression via eigenspectral concentration. EigenVec borrows the
  per-regime quantization idea for vector-DB embeddings.
- **Product Quantization** (Jégou, Douze, Schmid, 2010) — the foundation
  for modern ANN quantization.
- **RaBitQ** (SIGMOD 2024) — length-renormalization correction for unbiased
  inner-product estimation.

## License

MIT — see [LICENSE](LICENSE).
