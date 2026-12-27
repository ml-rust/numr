//! Linear algebra WGSL kernel launchers
//!
//! Submodules:
//! - `banded` - banded system solvers (Thomas, banded LU)
//! - `basic_ops` - trace, diag, diagflat, create_identity
//! - `solvers` - forward/backward substitution
//! - `triangular_batched` - batched forward/backward substitution in one dispatch
//! - `decompositions` - LU, Cholesky, QR
//! - `utilities` - determinant, permutation, column ops, rank helpers

mod banded;
mod basic_ops;
mod decompositions;
mod solvers;
mod triangular_batched;
mod utilities;

// Re-export all launcher functions
pub use banded::{launch_banded_lu_solve, launch_thomas_solve};
pub use basic_ops::{
    launch_create_identity, launch_diag, launch_diagflat, launch_khatri_rao, launch_kron,
    launch_trace,
};
pub use decompositions::{launch_cholesky_decompose, launch_lu_decompose, launch_qr_decompose};
pub use solvers::{launch_backward_sub, launch_forward_sub};
pub use triangular_batched::launch_triangular_solve_batched;
pub use utilities::{
    launch_apply_lu_permutation, launch_count_above_threshold, launch_det_from_lu,
    launch_extract_column, launch_matrix_copy, launch_max_abs, launch_scatter_column,
};

/// Helper macro to check dtype is F32 (only supported type for linalg)
macro_rules! check_dtype_f32 {
    ($dtype:expr, $op:expr) => {
        if $dtype != crate::dtype::DType::F32 {
            return Err(crate::error::Error::UnsupportedDType {
                dtype: $dtype,
                op: $op,
            });
        }
    };
}

pub(crate) use check_dtype_f32;
