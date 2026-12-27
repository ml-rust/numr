//! Histogram operations for CUDA runtime

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::{ReduceOps, TypeConversionOps};
use crate::runtime::common::statistics_common::{histogram_data_range, validate_histogram_range};
use crate::runtime::common::statistics_composite::{histogram_counts, statistics_dtype};
use crate::runtime::cuda::{CudaClient, CudaRuntime};
use crate::tensor::Tensor;

use super::bin_edges::create_bin_edges;
use super::scalar_read::read_scalar_f64;

/// Compute a histogram on the GPU: only the smallest and largest value are read
/// back, to size the bins. Values outside `range` count in the first or last bin.
pub fn histogram_impl(
    client: &CudaClient,
    a: &Tensor<CudaRuntime>,
    bins: usize,
    range: Option<(f64, f64)>,
) -> Result<(Tensor<CudaRuntime>, Tensor<CudaRuntime>)> {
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
        let hist = Tensor::<CudaRuntime>::zeros(&[bins], DType::I64, &client.device)?;
        let edges = create_bin_edges(client, min_val, max_val, bins, dtype)?;
        return Ok((hist, edges));
    }

    // Determine range
    let work = statistics_dtype(dtype, true);
    let (min_val, max_val) = if let Some(range) = range {
        validate_histogram_range(range)?
    } else {
        let a = client.cast(a, work)?;
        let min_val = read_scalar_f64(&client.min(&a, &[], false)?)?;
        let max_val = read_scalar_f64(&client.max(&a, &[], false)?)?;
        histogram_data_range(min_val, max_val)?
    };
    let hist = histogram_counts(client, a, bins, (min_val, max_val), work)?;

    // Create bin edges
    let edges = create_bin_edges(client, min_val, max_val, bins, dtype)?;

    Ok((hist, edges))
}
