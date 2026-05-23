//! Scoring kernel.
//!
//! v0.0.1 — placeholder. The scalar reference scorer lands with the
//! encoder. SIMD kernels (NEON, AVX2/AVX-512) come in Phase 4.

use crate::encode::Encoder;

/// Inner-product score between an encoded query and an encoded vector.
/// Stub.
pub fn score_ip(_encoder: &Encoder, _q: &[u8], _v: &[u8]) -> f32 {
    0.0
}
