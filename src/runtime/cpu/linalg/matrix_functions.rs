//! Matrix functions: expm, logm, sqrtm, signm, powers and funm

use super::super::{CpuClient, CpuRuntime};
use super::dense;
use crate::algorithm::linalg::{
    linalg_demote, linalg_promote, validate_linalg_dtype, validate_square_matrix,
};
use crate::error::Result;
use crate::tensor::Tensor;

/// `f` of the elements of `a` and its size, as a tensor like `a`
fn apply(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    f: impl FnOnce(&[f64], usize) -> Result<Vec<f64>>,
) -> Result<Tensor<CpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let n = validate_square_matrix(a.shape())?;
    if n == 0 {
        return Ok(a.clone());
    }
    let (a, dtype) = linalg_promote(client, a)?;
    let values = f(&dense::read(&a)?, n)?;
    linalg_demote(client, dense::write(&values, &[n, n], &a)?, dtype)
}

/// Matrix exponential, by scaling and squaring a Padé approximant
pub fn expm_impl(client: &CpuClient, a: &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>> {
    apply(client, a, dense::exp)
}

/// Principal logarithm, by inverse scaling and squaring over the Schur form
pub fn logm_impl(client: &CpuClient, a: &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>> {
    apply(client, a, dense::log)
}

/// Principal square root, over the Schur form
pub fn sqrtm_impl(client: &CpuClient, a: &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>> {
    apply(client, a, dense::sqrt)
}

/// Matrix sign function, by the scaled Newton iteration
pub fn signm_impl(client: &CpuClient, a: &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>> {
    apply(client, a, dense::sign)
}

/// The power `A^p`: products for a whole `p`, `exp(p log(A))` otherwise
pub fn fractional_matrix_power_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    p: f64,
) -> Result<Tensor<CpuRuntime>> {
    apply(client, a, |a, n| dense::power(a, n, p))
}

/// `f(A)` over the Schur form, for a matrix with real eigenvalues
pub fn funm_impl<F>(client: &CpuClient, a: &Tensor<CpuRuntime>, f: F) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64) -> f64,
{
    apply(client, a, |a, n| dense::function(a, n, &f))
}
