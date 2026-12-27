//! Statistics composed from tensor ops, one definition for every backend.

use crate::dtype::DType;
use crate::error::Result;
use crate::ops::{
    BinaryOps, CompareOps, ReduceOps, ScalarOps, StatisticalOps, TypeConversionOps, UnaryOps,
};
use crate::runtime::{Runtime, RuntimeClient};
use crate::tensor::Tensor;

/// The mean `power`-th power (3 or 4) of `a` measured in standard deviations
/// from its mean, less `normal`: the value a normal distribution has.
///
/// Values are divided by the deviation before they are raised, so data of any
/// size gives the same answer. Data that do not vary give 0. Dtypes other than
/// F32 and F64 are computed in `work`.
#[allow(clippy::too_many_arguments)]
fn standardized_moment<R, C>(
    client: &C,
    a: &Tensor<R>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
    work: DType,
    power: u32,
    normal: f64,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R>
        + CompareOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + StatisticalOps<R>
        + TypeConversionOps<R>
        + UnaryOps<R>
        + RuntimeClient<R>,
{
    let dtype = a.dtype();
    if dtype != work {
        let a = client.cast(a, work)?;
        let moment =
            standardized_moment(client, &a, dims, keepdim, correction, work, power, normal)?;
        return client.cast(&moment, dtype);
    }
    let epsilon = match work {
        DType::F64 => f64::EPSILON,
        _ => f64::from(f32::EPSILON),
    };

    let mean = client.mean(a, dims, true)?;
    let std = client.std(a, dims, true, correction)?;
    // Below this the deviation is only the rounding of the mean.
    let floor = client.mul_scalar(&client.abs(&mean)?, 4.0 * epsilon)?;
    let floor = client.add_scalar(&floor, f64::from(f32::MIN_POSITIVE))?;
    let z = client.div(&client.sub(a, &mean)?, &client.maximum(&std, &floor)?)?;
    let square = client.mul(&z, &z)?;
    let raised = match power {
        3 => client.mul(&square, &z)?,
        _ => client.mul(&square, &square)?,
    };
    let moment = client.mean(&raised, dims, true)?;
    let moment = client.sub_scalar(&moment, normal)?;
    let moment = client.mul(&moment, &client.gt(&std, &floor)?)?;
    if keepdim {
        return Ok(moment);
    }
    let kept: Vec<usize> = (0..a.ndim())
        .filter(|d| !dims.is_empty() && !dims.contains(d))
        .map(|d| a.shape()[d])
        .collect();
    moment.contiguous()?.reshape(&kept)
}

/// Skewness: the mean cube of `a` in standard deviations from its mean.
pub(crate) fn skew_composite<R, C>(
    client: &C,
    a: &Tensor<R>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
    work: DType,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R>
        + CompareOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + StatisticalOps<R>
        + TypeConversionOps<R>
        + UnaryOps<R>
        + RuntimeClient<R>,
{
    standardized_moment(client, a, dims, keepdim, correction, work, 3, 0.0)
}

/// Excess kurtosis: the mean fourth power of `a` in standard deviations from
/// its mean, less the 3 of a normal distribution.
pub(crate) fn kurtosis_composite<R, C>(
    client: &C,
    a: &Tensor<R>,
    dims: &[usize],
    keepdim: bool,
    correction: usize,
    work: DType,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R>
        + CompareOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + StatisticalOps<R>
        + TypeConversionOps<R>
        + UnaryOps<R>
        + RuntimeClient<R>,
{
    standardized_moment(client, a, dims, keepdim, correction, work, 4, 3.0)
}

/// The dtype a GPU works in for moments and quantiles of `dtype`: F64 where the
/// backend has it and the values need it.
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) fn statistics_dtype(dtype: DType, has_f64: bool) -> DType {
    match dtype {
        DType::F64 | DType::I64 | DType::U64 | DType::I32 | DType::U32 if has_f64 => DType::F64,
        _ => DType::F32,
    }
}

/// The value at quantile `q` of `a` along `dim`, from a sort of `a`.
///
/// A dtype in which values between two elements cannot be written is
/// interpolated in `work`.
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) fn quantile_composite<R, C>(
    client: &C,
    a: &Tensor<R>,
    q: f64,
    dim: Option<isize>,
    keepdim: bool,
    interpolation: &str,
    work: DType,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R>
        + crate::ops::IndexingOps<R>
        + crate::ops::SortingOps<R>
        + ScalarOps<R>
        + TypeConversionOps<R>
        + RuntimeClient<R>,
{
    use super::statistics_common::{Interpolation, compute_quantile_indices};

    if !(0.0..=1.0).contains(&q) {
        return Err(crate::error::Error::InvalidArgument {
            arg: "q",
            reason: format!("Quantile q must be in [0, 1], got {q}"),
        });
    }
    let interpolation = Interpolation::parse(interpolation)?;

    let Some(dim) = dim else {
        let ones = if keepdim { vec![1; a.ndim()] } else { vec![] };
        if a.numel() == 0 {
            return Tensor::empty(&ones, a.dtype(), client.device());
        }
        let flat = a.contiguous()?.reshape(&[a.numel()])?;
        let name = interpolation.name();
        let value = quantile_composite(client, &flat, q, Some(0), true, name, work)?;
        return value.reshape(&ones);
    };
    if a.ndim() == 0 {
        return Ok(a.clone());
    }
    let at = super::normalize_dim(dim, a.ndim())?;
    let out_shape = crate::ops::reduce_dim_output_shape(a.shape(), at, keepdim);
    let count = a.shape()[at];
    if a.numel() == 0 {
        return Tensor::empty(&out_shape, a.dtype(), client.device());
    }

    let sorted = client.sort(a, dim, false)?;
    let (low, high, frac) = compute_quantile_indices(q, count);
    let pick = |i: usize| {
        let i = Tensor::<R>::from_slice(&[i as i64], &[1], client.device())?;
        client.index_select(&sorted, at, &i)
    };
    // The share of the upper element, or the one element that is the answer.
    let share = match interpolation {
        _ if low == high => 0.0,
        Interpolation::Linear => frac,
        Interpolation::Midpoint => 0.5,
        Interpolation::Lower => 0.0,
        Interpolation::Higher => 1.0,
        Interpolation::Nearest => f64::from(u8::from(frac >= 0.5)),
    };
    let value = if share == 0.0 {
        pick(low)?
    } else if share == 1.0 {
        pick(high)?
    } else {
        let part = |i: usize, share: f64| {
            let v = pick(i)?;
            let v = if v.dtype() == work {
                v
            } else {
                client.cast(&v, work)?
            };
            client.mul_scalar(&v, share)
        };
        let value = client.add(&part(low, 1.0 - share)?, &part(high, share)?)?;
        if a.dtype() == work {
            value
        } else {
            client.cast(&value, a.dtype())?
        }
    };
    value.contiguous()?.reshape(&out_shape)
}

/// How many elements of `a` fall in each of `bins` equal bins of `[min, max]`;
/// those outside count in the first or last bin.
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) fn histogram_counts<R, C>(
    client: &C,
    a: &Tensor<R>,
    bins: usize,
    (min, max): (f64, f64),
    work: DType,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: crate::ops::IndexingOps<R>
        + ScalarOps<R>
        + TypeConversionOps<R>
        + UnaryOps<R>
        + RuntimeClient<R>,
{
    let flat = a.contiguous()?.reshape(&[a.numel()])?;
    let flat = if flat.dtype() == work {
        flat
    } else {
        client.cast(&flat, work)?
    };
    let at = client.div_scalar(&client.sub_scalar(&flat, min)?, (max - min) / bins as f64)?;
    let at = client.clamp(&client.floor(&at)?, 0.0, (bins - 1) as f64)?;
    let counts = client.bincount_with_len(&client.cast(&at, DType::I64)?, None, bins)?;
    if counts.dtype() == DType::I64 {
        return Ok(counts);
    }
    client.cast(&counts, DType::I64)
}
