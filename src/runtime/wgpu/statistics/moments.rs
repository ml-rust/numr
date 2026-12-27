//! Higher-order moment statistics (skewness, kurtosis) on WebGPU.

use crate::error::Result;
use crate::runtime::common::statistics_composite::{
    kurtosis_composite, skew_composite, statistics_dtype,
};
use crate::runtime::wgpu::{WgpuClient, WgpuRuntime};
use crate::tensor::Tensor;

/// Skewness (third standardized moment) over `dims`, all when empty.
pub fn skew_impl(
    client: &WgpuClient,
    a: &Tensor<WgpuRuntime>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
) -> Result<Tensor<WgpuRuntime>> {
    let work = statistics_dtype(a.dtype(), false);
    skew_composite(client, a, dims, keepdim, correction, work)
}

/// Excess kurtosis (fourth standardized moment less 3) over `dims`, all when empty.
pub fn kurtosis_impl(
    client: &WgpuClient,
    a: &Tensor<WgpuRuntime>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
) -> Result<Tensor<WgpuRuntime>> {
    let work = statistics_dtype(a.dtype(), false);
    kurtosis_composite(client, a, dims, keepdim, correction, work)
}
