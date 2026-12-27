//! Higher-order moment statistics (skewness, kurtosis) on CUDA.

use crate::error::Result;
use crate::runtime::common::statistics_composite::{
    kurtosis_composite, skew_composite, statistics_dtype,
};
use crate::runtime::cuda::{CudaClient, CudaRuntime};
use crate::tensor::Tensor;

/// Skewness (third standardized moment) over `dims`, all when empty.
pub fn skew_impl(
    client: &CudaClient,
    a: &Tensor<CudaRuntime>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
) -> Result<Tensor<CudaRuntime>> {
    let work = statistics_dtype(a.dtype(), true);
    skew_composite(client, a, dims, keepdim, correction, work)
}

/// Excess kurtosis (fourth standardized moment less 3) over `dims`, all when empty.
pub fn kurtosis_impl(
    client: &CudaClient,
    a: &Tensor<CudaRuntime>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
) -> Result<Tensor<CudaRuntime>> {
    let work = statistics_dtype(a.dtype(), true);
    kurtosis_composite(client, a, dims, keepdim, correction, work)
}
