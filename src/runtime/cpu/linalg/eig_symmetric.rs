//! Eigendecomposition for symmetric matrices

use super::super::{CpuClient, CpuRuntime};
use super::dense;
use crate::algorithm::linalg::{
    EigenDecomposition, linalg_demote, linalg_promote, validate_linalg_dtype,
    validate_square_matrix,
};
use crate::error::Result;
use crate::tensor::Tensor;

/// Eigenvalues, largest magnitude first, and eigenvectors by the Jacobi iteration
///
/// Only the lower triangle is read.
pub fn eig_decompose_symmetric_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
) -> Result<EigenDecomposition<CpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (a, dtype) = linalg_promote(client, a)?;
    let n = validate_square_matrix(a.shape())?;
    let (values, vectors) = dense::symmetric_eigen(&dense::read(&a)?, n)?;
    Ok(EigenDecomposition {
        eigenvalues: linalg_demote(client, dense::write(&values, &[n], &a)?, dtype)?,
        eigenvectors: linalg_demote(client, dense::write(&vectors, &[n, n], &a)?, dtype)?,
    })
}
