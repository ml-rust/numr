//! Generic scalar tensor operation adapters
//!
//! Provides `apply_unary`, `apply_binary`, and `apply_ternary` helpers that
//! apply scalar functions element-wise over tensors with proper error handling.

use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::runtime::cpu::{CpuDevice, CpuRuntime};
use crate::runtime::host_vec;
use crate::tensor::Tensor;

// ============================================================================
// Core dispatch helpers (all dtype variants delegate to these)
// ============================================================================

/// Internal: apply a unary f64→f64 function over any float tensor.
fn apply_unary_via_f64<F>(
    x: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64) -> f64,
{
    match x.dtype() {
        DType::F32 => {
            let data: Vec<f32> = host_vec(&x)?;
            let result: Vec<f32> = data.iter().map(|&v| f(v as f64) as f32).collect();
            Tensor::from_slice(&result, x.shape(), device)
        }
        DType::F64 => {
            let data: Vec<f64> = host_vec(&x)?;
            let result: Vec<f64> = data.iter().map(|&v| f(v)).collect();
            Tensor::from_slice(&result, x.shape(), device)
        }
        #[cfg(feature = "f16")]
        DType::F16 => {
            let data: Vec<half::f16> = host_vec(&x)?;
            let result: Vec<half::f16> = data
                .iter()
                .map(|&v| half::f16::from_f64(f(v.to_f64())))
                .collect();
            Tensor::from_slice(&result, x.shape(), device)
        }
        #[cfg(feature = "f16")]
        DType::BF16 => {
            let data: Vec<half::bf16> = host_vec(&x)?;
            let result: Vec<half::bf16> = data
                .iter()
                .map(|&v| half::bf16::from_f64(f(v.to_f64())))
                .collect();
            Tensor::from_slice(&result, x.shape(), device)
        }
        #[cfg(feature = "fp8")]
        DType::FP8E4M3 => {
            let data: Vec<crate::dtype::FP8E4M3> = host_vec(&x)?;
            let result: Vec<crate::dtype::FP8E4M3> = data
                .iter()
                .map(|&v| crate::dtype::FP8E4M3::from_f32(f(v.to_f32() as f64) as f32))
                .collect();
            Tensor::from_slice(&result, x.shape(), device)
        }
        #[cfg(feature = "fp8")]
        DType::FP8E5M2 => {
            let data: Vec<crate::dtype::FP8E5M2> = host_vec(&x)?;
            let result: Vec<crate::dtype::FP8E5M2> = data
                .iter()
                .map(|&v| crate::dtype::FP8E5M2::from_f32(f(v.to_f32() as f64) as f32))
                .collect();
            Tensor::from_slice(&result, x.shape(), device)
        }
        _ => unreachable!("dtype validated by caller"),
    }
}

/// Internal: apply a binary (f64,f64)→f64 function over any two float tensors.
fn apply_binary_via_f64<F>(
    a: &Tensor<CpuRuntime>,
    b: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64, f64) -> f64,
{
    if a.shape() != b.shape() {
        return Err(Error::ShapeMismatch {
            expected: a.shape().to_vec(),
            got: b.shape().to_vec(),
        });
    }

    match a.dtype() {
        DType::F32 => {
            let a_data: Vec<f32> = host_vec(&a)?;
            let b_data: Vec<f32> = host_vec(&b)?;
            let result: Vec<f32> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(&av, &bv)| f(av as f64, bv as f64) as f32)
                .collect();
            Tensor::from_slice(&result, a.shape(), device)
        }
        DType::F64 => {
            let a_data: Vec<f64> = host_vec(&a)?;
            let b_data: Vec<f64> = host_vec(&b)?;
            let result: Vec<f64> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(&av, &bv)| f(av, bv))
                .collect();
            Tensor::from_slice(&result, a.shape(), device)
        }
        #[cfg(feature = "f16")]
        DType::F16 => {
            let a_data: Vec<half::f16> = host_vec(&a)?;
            let b_data: Vec<half::f16> = host_vec(&b)?;
            let result: Vec<half::f16> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(&av, &bv)| half::f16::from_f64(f(av.to_f64(), bv.to_f64())))
                .collect();
            Tensor::from_slice(&result, a.shape(), device)
        }
        #[cfg(feature = "f16")]
        DType::BF16 => {
            let a_data: Vec<half::bf16> = host_vec(&a)?;
            let b_data: Vec<half::bf16> = host_vec(&b)?;
            let result: Vec<half::bf16> = a_data
                .iter()
                .zip(b_data.iter())
                .map(|(&av, &bv)| half::bf16::from_f64(f(av.to_f64(), bv.to_f64())))
                .collect();
            Tensor::from_slice(&result, a.shape(), device)
        }
        #[cfg(feature = "fp8")]
        DType::FP8E4M3 => {
            let a_data: Vec<crate::dtype::FP8E4M3> = host_vec(&a)?;
            let b_data: Vec<crate::dtype::FP8E4M3> = host_vec(&b)?;
            let result: Vec<crate::dtype::FP8E4M3> =
                a_data
                    .iter()
                    .zip(b_data.iter())
                    .map(|(&av, &bv)| {
                        crate::dtype::FP8E4M3::from_f32(
                            f(av.to_f32() as f64, bv.to_f32() as f64) as f32
                        )
                    })
                    .collect();
            Tensor::from_slice(&result, a.shape(), device)
        }
        #[cfg(feature = "fp8")]
        DType::FP8E5M2 => {
            let a_data: Vec<crate::dtype::FP8E5M2> = host_vec(&a)?;
            let b_data: Vec<crate::dtype::FP8E5M2> = host_vec(&b)?;
            let result: Vec<crate::dtype::FP8E5M2> =
                a_data
                    .iter()
                    .zip(b_data.iter())
                    .map(|(&av, &bv)| {
                        crate::dtype::FP8E5M2::from_f32(
                            f(av.to_f32() as f64, bv.to_f32() as f64) as f32
                        )
                    })
                    .collect();
            Tensor::from_slice(&result, a.shape(), device)
        }
        _ => unreachable!("dtype validated by caller"),
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Apply a unary scalar function element-wise over a tensor.
pub fn apply_unary<F>(
    x: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64) -> f64,
{
    apply_unary_via_f64(x, device, f)
}

/// Apply a binary scalar function element-wise over two tensors.
///
/// Both tensors must have matching shapes (broadcasting not supported).
pub fn apply_binary<F>(
    a: &Tensor<CpuRuntime>,
    b: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64, f64) -> f64,
{
    apply_binary_via_f64(a, b, device, f)
}

/// Apply a ternary scalar function element-wise over three tensors.
///
/// All tensors must have matching shapes (broadcasting not supported).
pub fn apply_ternary<F>(
    a: &Tensor<CpuRuntime>,
    b: &Tensor<CpuRuntime>,
    c: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64, f64, f64) -> f64,
{
    if a.shape() != b.shape() {
        return Err(Error::ShapeMismatch {
            expected: a.shape().to_vec(),
            got: b.shape().to_vec(),
        });
    }
    if a.shape() != c.shape() {
        return Err(Error::ShapeMismatch {
            expected: a.shape().to_vec(),
            got: c.shape().to_vec(),
        });
    }

    fn typed<T: Element, F: Fn(f64, f64, f64) -> f64>(
        [a, b, c]: [&Tensor<CpuRuntime>; 3],
        device: &CpuDevice,
        f: F,
    ) -> Result<Tensor<CpuRuntime>> {
        let (a_data, b_data, c_data) = (host_vec::<T, _>(a)?, host_vec::<T, _>(b)?, host_vec(c)?);
        let result: Vec<T> = a_data
            .iter()
            .zip(&b_data)
            .zip(&c_data)
            .map(|((av, bv), cv): (_, &T)| T::from_f64(f(av.to_f64(), bv.to_f64(), cv.to_f64())))
            .collect();
        Tensor::from_slice(&result, a.shape(), device)
    }

    let operands = [a, b, c];
    match a.dtype() {
        DType::F32 => typed::<f32, F>(operands, device, f),
        DType::F64 => typed::<f64, F>(operands, device, f),
        #[cfg(feature = "f16")]
        DType::F16 => typed::<half::f16, F>(operands, device, f),
        #[cfg(feature = "f16")]
        DType::BF16 => typed::<half::bf16, F>(operands, device, f),
        #[cfg(feature = "fp8")]
        DType::FP8E4M3 => typed::<crate::dtype::FP8E4M3, F>(operands, device, f),
        #[cfg(feature = "fp8")]
        DType::FP8E5M2 => typed::<crate::dtype::FP8E5M2, F>(operands, device, f),
        _ => unreachable!("dtype validated by caller"),
    }
}

/// Apply a unary scalar function with one extra i32 parameter.
pub fn apply_unary_with_int<F>(
    x: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    n: i32,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(i32, f64) -> f64,
{
    apply_unary_via_f64(x, device, |v| f(n, v))
}

/// Apply a unary scalar function with two extra i32 parameters.
pub fn apply_unary_with_two_ints<F>(
    x: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    n: i32,
    m: i32,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(i32, i32, f64) -> f64,
{
    apply_unary_via_f64(x, device, |v| f(n, m, v))
}

/// Apply a binary scalar function with two extra i32 parameters (for sph_harm).
pub fn apply_binary_with_two_ints<F>(
    a: &Tensor<CpuRuntime>,
    b: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    n: i32,
    m: i32,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(i32, i32, f64, f64) -> f64,
{
    apply_binary_via_f64(a, b, device, |av, bv| f(n, m, av, bv))
}

/// Apply a unary scalar function with three extra f64 parameters (for hyp2f1).
pub fn apply_unary_with_three_f64s<F>(
    z: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    a: f64,
    b: f64,
    c: f64,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64, f64, f64, f64) -> f64,
{
    apply_unary_via_f64(z, device, |v| f(a, b, c, v))
}

/// Apply a unary scalar function with two extra f64 parameters (for hyp1f1).
pub fn apply_unary_with_two_f64s<F>(
    z: &Tensor<CpuRuntime>,
    device: &CpuDevice,
    a: f64,
    b: f64,
    f: F,
) -> Result<Tensor<CpuRuntime>>
where
    F: Fn(f64, f64, f64) -> f64,
{
    apply_unary_via_f64(z, device, |v| f(a, b, v))
}
