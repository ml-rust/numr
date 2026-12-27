//! Higher-order moment statistics (skewness, kurtosis) on the CPU.

use crate::dtype::DType;
use crate::error::Result;
use crate::runtime::common::statistics_composite::{kurtosis_composite, skew_composite};
use crate::runtime::cpu::{CpuClient, CpuRuntime};
use crate::tensor::Tensor;

/// Skewness (third standardized moment) over `dims`, all when empty.
pub fn skew_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
) -> Result<Tensor<CpuRuntime>> {
    let work = DType::F64;
    skew_composite(client, a, dims, keepdim, correction, work)
}

/// Excess kurtosis (fourth standardized moment less 3) over `dims`, all when empty.
pub fn kurtosis_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
) -> Result<Tensor<CpuRuntime>> {
    let work = DType::F64;
    kurtosis_composite(client, a, dims, keepdim, correction, work)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::StatisticalOps;
    use crate::runtime::Runtime;
    use crate::runtime::cpu::CpuDevice;

    /// The moments against their definition, for data of every size, whether
    /// one dimension is reduced or all.
    #[test]
    fn moments_do_not_depend_on_the_size_of_the_data() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let data = [1.0f64, 2.0, 3.0, 10.0, 2.5];
        for correction in [0, 1] {
            let n = data.len() as f64;
            let mean = data.iter().sum::<f64>() / n;
            let central = |p: i32| data.iter().map(|v| (v - mean).powi(p)).sum::<f64>();
            let std = (central(2) / (n - correction as f64)).sqrt();
            let skew = central(3) / n / std.powi(3);
            let kurtosis = central(4) / n / std.powi(4) - 3.0;
            for scale in [1e-9, 1.0, 1e9] {
                let scaled: Vec<f64> = data.iter().map(|v| v * scale).collect();
                let a = Tensor::<CpuRuntime>::from_slice(&scaled, &[5], &device).unwrap();
                for dims in [&[][..], &[0]] {
                    let got = client.skew(&a, dims, false, correction).unwrap();
                    assert!((got.to_vec::<f64>()[0] - skew).abs() < 1e-9, "{scale}");
                    let got = client.kurtosis(&a, dims, false, correction).unwrap();
                    assert!((got.to_vec::<f64>()[0] - kurtosis).abs() < 1e-9, "{scale}");
                }
            }
        }
        let flat = Tensor::<CpuRuntime>::from_slice(&[0.1f32; 7], &[7], &device).unwrap();
        let moments = [
            client.skew(&flat, &[], false, 0),
            client.kurtosis(&flat, &[0], false, 0),
        ];
        for moment in moments {
            assert_eq!(moment.unwrap().to_vec::<f32>(), [0.0]);
        }
    }

    #[test]
    fn a_quantile_that_is_infinite_is_not_nan() {
        let device = CpuDevice::new();
        let client = CpuRuntime::default_client(&device);
        let a = Tensor::<CpuRuntime>::from_slice(&[1.0f32, f32::INFINITY], &[2], &device).unwrap();
        let top = client.quantile(&a, 1.0, Some(0), false, "linear").unwrap();
        assert_eq!(top.to_vec::<f32>(), [f32::INFINITY]);
    }
}
