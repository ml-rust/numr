//! Histogram operations for WebGPU runtime

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::ReduceOps;
use crate::runtime::RuntimeClient;
use crate::runtime::common::statistics_common::{histogram_data_range, validate_histogram_range};
use crate::runtime::common::statistics_composite::histogram_counts;
use crate::runtime::wgpu::{WgpuClient, WgpuRuntime};
use crate::tensor::Tensor;

use super::shared_helpers::{create_bin_edges, tensor_to_f64};

/// Compute a histogram on the GPU: only the smallest and largest value are read
/// back, to size the bins. Values outside `range` count in the first or last bin.
pub fn histogram_impl(
    client: &WgpuClient,
    a: &Tensor<WgpuRuntime>,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(Tensor<WgpuRuntime>, Tensor<WgpuRuntime>)> {
    if bins == 0 {
        return Err(Error::InvalidArgument {
            arg: "bins",
            reason: "Number of bins must be positive".to_string(),
        });
    }

    let dtype = a.dtype();
    let numel = a.numel();

    if numel == 0 {
        let (min_val, max_val) = validate_histogram_range(range.unwrap_or((0.0, 1.0)))?;
        let hist = Tensor::<WgpuRuntime>::zeros(&[bins], DType::I64, client.device())?;
        let edges = create_bin_edges(client, min_val, max_val, bins, dtype)?;
        return Ok((hist, edges));
    }

    // Determine range
    let (min_val, max_val) = if let Some(range) = range {
        validate_histogram_range(range)?
    } else {
        let min_val = tensor_to_f64(client, &client.min(a, &[], false)?)?;
        let max_val = tensor_to_f64(client, &client.max(a, &[], false)?)?;
        histogram_data_range(min_val, max_val)?
    };
    let hist = histogram_counts(client, a, bins, (min_val, max_val), DType::F32)?;

    // Create bin edges
    let edges = create_bin_edges(client, min_val, max_val, bins, dtype)?;

    Ok((hist, edges))
}
