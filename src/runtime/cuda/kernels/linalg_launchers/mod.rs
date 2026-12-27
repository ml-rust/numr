//! Linear algebra CUDA kernel launchers
//!
//! Split into categorical submodules for maintainability:
//! - `basic` - trace, diag, diagflat, identity, copy, transpose
//! - `solvers` - forward/backward substitution, determinant, permutation
//! - `triangular_batched` - batched forward/backward substitution in one launch
//! - `decompositions` - LU, Cholesky, QR

mod banded;
mod basic;
mod decompositions;
mod solvers;
mod triangular_batched;

// Re-export all launcher functions
pub use banded::*;
pub use basic::*;
pub use decompositions::*;
pub use solvers::*;
pub use triangular_batched::*;
