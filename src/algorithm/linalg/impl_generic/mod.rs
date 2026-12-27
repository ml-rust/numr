//! Generic implementations of composite linear algebra algorithms.
//!
//! These compose primitive ops and run on any backend that implements them.

#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) mod dense;
mod lstsq;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) mod matrix_functions;
mod svd_cutoff;

pub use lstsq::lstsq_impl;
pub use svd_cutoff::{resolve_rcond, svd_cutoff};
