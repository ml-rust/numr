//! Singular value decomposition

use super::super::{CpuClient, CpuRuntime};
use super::dense;
use crate::algorithm::linalg::{
    SvdDecomposition, linalg_demote, linalg_promote, validate_linalg_dtype, validate_matrix_2d,
};
use crate::error::Result;
use crate::tensor::Tensor;

/// `A = U diag(S) Vᵀ` by the one-sided Jacobi iteration
pub fn svd_decompose_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
) -> Result<SvdDecomposition<CpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (a, dtype) = linalg_promote(client, a)?;
    let (m, n) = validate_matrix_2d(a.shape())?;
    let k = m.min(n);
    let found = dense::svd(&dense::read(&a)?, m, n)?;
    let out =
        |v: &[f64], shape: &[usize]| linalg_demote(client, dense::write(v, shape, &a)?, dtype);
    Ok(SvdDecomposition {
        u: out(&found.u, &[m, k])?,
        s: out(&found.s, &[k])?,
        vt: out(&found.vt, &[k, n])?,
    })
}
