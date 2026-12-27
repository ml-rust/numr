//! Matrix functions composed of tensor ops and the dense kernels.
//!
//! Only single numbers cross to the host, to steer the iterations. `funm` is the
//! exception, as its function runs there.

use super::super::helpers::{linalg_demote, validate_square_matrix};
use super::super::matrix_functions_core::triangular_function;
use super::super::traits::LinearAlgebraAlgorithms;
use super::dense::{DenseKernel, DenseOps, numbers, schur_impl, through_schur, working};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::tensor::Tensor;

fn epsilon(dtype: DType) -> f64 {
    match dtype {
        DType::F64 => f64::EPSILON,
        _ => f64::from(f32::EPSILON),
    }
}

/// The largest sum of magnitudes in a column.
fn column_norm<R, C>(client: &C, a: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let sums = client.sum(&client.abs(a)?, &[0], false)?;
    Ok(numbers(&client.max(&sums, &[], false)?)?[0])
}

/// The square root of the sum of squares.
fn norm<R, C>(client: &C, a: &Tensor<R>) -> Result<f64>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    Ok(numbers(&client.sum(&client.mul(a, a)?, &[], false)?)?[0].sqrt())
}

/// The matrix exponential, by the 13th Padé approximant of `A / 2^k`, squared
/// `k` times (Higham 2005).
pub(crate) fn expm_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    // Over the first one, which keeps the solve near 1.
    const B: [f64; 14] = [
        1.0,
        0.5,
        0.12,
        0.018333333333333333,
        0.0019927536231884057,
        0.00016304347826086958,
        1.0351966873706003e-05,
        5.175983436853002e-07,
        2.0431513566525008e-08,
        6.306022705717595e-10,
        1.48377004840414e-11,
        2.529153491597966e-13,
        2.8101705462199623e-15,
        1.5440497506703088e-17,
    ];
    const REACH: f64 = 5.371920351148152;
    let n = validate_square_matrix(a.shape())?;
    let (a, dtype) = working(client, a, "expm")?;
    if n == 0 {
        return linalg_demote(client, a, dtype);
    }
    let size = column_norm(client, &a)?;
    if !size.is_finite() {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: "expm requires finite elements".to_string(),
        });
    }
    let squarings = (size / REACH).log2().ceil().max(0.0) as i32;
    let limit = if a.dtype() == DType::F64 { 1023 } else { 127 };
    if squarings > limit {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: format!("expm of a matrix of norm {size:e} overflows"),
        });
    }

    let a = client.mul_scalar(&a, 2f64.powi(-squarings))?;
    let eye = client.eye(n, None, a.dtype())?;
    let a2 = client.matmul(&a, &a)?;
    let a4 = client.matmul(&a2, &a2)?;
    let a6 = client.matmul(&a4, &a2)?;
    // k6 A^6 + k4 A^4 + k2 A^2
    let mix = |k6: f64, k4: f64, k2: f64| -> Result<Tensor<R>> {
        let high = client.add(&client.mul_scalar(&a6, k6)?, &client.mul_scalar(&a4, k4)?)?;
        client.add(&high, &client.mul_scalar(&a2, k2)?)
    };
    // A^6 high + low + k0 I
    let join = |high: Tensor<R>, low: Tensor<R>, k0: f64| -> Result<Tensor<R>> {
        let sum = client.add(&client.matmul(&a6, &high)?, &low)?;
        client.add(&sum, &client.mul_scalar(&eye, k0)?)
    };
    let odd = join(mix(B[13], B[11], B[9])?, mix(B[7], B[5], B[3])?, B[1])?;
    let odd = client.matmul(&a, &odd)?;
    let even = join(mix(B[12], B[10], B[8])?, mix(B[6], B[4], B[2])?, B[0])?;
    let below = client.sub(&even, &odd)?;
    let above = client.add(&even, &odd)?;
    let mut result = LinearAlgebraAlgorithms::solve(client, &below, &above)?;
    for _ in 0..squarings {
        result = client.matmul(&result, &result)?;
    }
    linalg_demote(client, result, dtype)
}

/// The principal square root, through the complex Schur form.
pub(crate) fn sqrtm_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    root_or_log(client, a, DenseKernel::Root, "sqrtm")
}

/// The principal logarithm, by inverse scaling and squaring of the complex
/// Schur form.
pub(crate) fn logm_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    root_or_log(client, a, DenseKernel::Log, "logm")
}

fn root_or_log<R, C>(
    client: &C,
    a: &Tensor<R>,
    kernel: DenseKernel,
    op: &'static str,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(a.shape())?;
    let (mut a, dtype) = working(client, a, op)?;
    if n > 0 {
        a = through_schur(client, &a, kernel, op)?;
    }
    linalg_demote(client, a, dtype)
}

/// The matrix sign by Newton's iteration `X ← (X + X⁻¹) / 2`, each step scaled
/// by the norms so that it starts converging at once.
pub(crate) fn signm_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(a.shape())?;
    let (mut x, dtype) = working(client, a, "signm")?;
    if n == 0 {
        return linalg_demote(client, x, dtype);
    }
    let eps = epsilon(x.dtype());
    let mut before = f64::INFINITY;
    for _ in 0..100 {
        let inverse = LinearAlgebraAlgorithms::inverse(client, &x)?;
        let scale = if before < 1e-2 {
            1.0
        } else {
            (norm(client, &inverse)? / norm(client, &x)?).sqrt()
        };
        if !scale.is_finite() || scale == 0.0 {
            break;
        }
        let next = client.add(
            &client.mul_scalar(&x, scale / 2.0)?,
            &client.mul_scalar(&inverse, 0.5 / scale)?,
        )?;
        let change = norm(client, &client.sub(&x, &next)?)? / norm(client, &next)?;
        x = next;
        // Quadratic while it converges; what no longer shrinks is rounding.
        if change <= eps || (before < 64.0 * eps.sqrt() && change >= before / 2.0) {
            return linalg_demote(client, x, dtype);
        }
        before = change;
    }
    Err(Error::InvalidArgument {
        arg: "a",
        reason: "signm did not converge".to_string(),
    })
}

/// The power `a^p`: by products for a whole `p`, else the principal one.
pub(crate) fn power_impl<R, C>(client: &C, a: &Tensor<R>, p: f64) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    const OP: &str = "fractional_matrix_power";
    let n = validate_square_matrix(a.shape())?;
    let (a, dtype) = working(client, a, OP)?;
    if n == 0 {
        return linalg_demote(client, a, dtype);
    }
    if !p.is_finite() {
        return Err(Error::InvalidArgument {
            arg: "p",
            reason: format!("{OP} requires a finite power, got {p}"),
        });
    }
    if p == 0.5 {
        return linalg_demote(client, sqrtm_impl(client, &a)?, dtype);
    }
    if p.fract() != 0.0 || p.abs() > 1e15 {
        let log = logm_impl(client, &a)?;
        let power = expm_impl(client, &client.mul_scalar(&log, p)?)?;
        return linalg_demote(client, power, dtype);
    }
    let mut base = if p < 0.0 {
        LinearAlgebraAlgorithms::inverse(client, &a)?
    } else {
        a
    };
    let mut left = p.abs() as u64;
    let mut out = client.eye(n, None, base.dtype())?;
    while left > 0 {
        if left & 1 == 1 {
            out = client.matmul(&out, &base)?;
        }
        left >>= 1;
        if left > 0 {
            base = client.matmul(&base, &base)?;
        }
    }
    linalg_demote(client, out, dtype)
}

/// `f(a)` for a matrix with real eigenvalues. The Schur form of `a` crosses to
/// the host and back, where `f` runs.
pub(crate) fn funm_impl<R, C, F>(client: &C, a: &Tensor<R>, f: F) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
    F: Fn(f64) -> f64,
{
    let n = validate_square_matrix(a.shape())?;
    let (a, dtype) = working(client, a, "funm")?;
    if n == 0 {
        return linalg_demote(client, a, dtype);
    }
    let form = schur_impl(client, &a)?;
    let values = triangular_function(numbers(&form.t)?, n, epsilon(a.dtype()), &f)?;
    let middle = match a.dtype() {
        DType::F64 => Tensor::from_slice(&values, &[n, n], a.device())?,
        _ => {
            let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            Tensor::from_slice(&values, &[n, n], a.device())?
        }
    };
    let zt = form.z.transpose(0, 1)?.contiguous()?;
    let result = client.matmul(&client.matmul(&form.z, &middle)?, &zt)?;
    linalg_demote(client, result, dtype)
}
