//! Linear algebra WGSL shader modules
//!
//! Submodules, one per family of related operations.
//! Each submodule contains shader source code for related operations.
//!
//! # Module Organization
//!
//! - `banded` - Banded system solvers (Thomas, banded LU)
//! - `basic_ops` - Trace, diagonal, identity operations
//! - `solvers` - Forward/backward substitution
//! - `triangular_batched` - Batched forward/backward substitution
//! - `decompositions` - LU, Cholesky, QR decompositions
//! - `utilities` - Determinant, permutation, column ops, rank helpers
//!
//! # Lazy Shader Compilation
//!
//! Each shader module is compiled on first use via the `PipelineCache`. This allows
//! applications that only use a subset of linalg operations to avoid the compilation
//! overhead of unused shaders.

pub mod banded;
pub mod basic_ops;
pub mod decompositions;
pub mod solvers;
pub mod triangular_batched;
pub mod utilities;
