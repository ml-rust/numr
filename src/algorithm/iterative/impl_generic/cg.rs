//! Generic Conjugate Gradient implementation
//!
//! Preconditioned CG (Hestenes-Stiefel) for symmetric positive definite systems.

use crate::algorithm::sparse_linalg::{IluDecomposition, IluOptions, SparseLinAlgAlgorithms};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::{BinaryOps, ReduceOps, ScalarOps, UnaryOps};
use crate::runtime::Runtime;
use crate::sparse::{CsrData, SparseOps};
use crate::tensor::Tensor;

use super::super::helpers::{
    BREAKDOWN_TOL, apply_ilu0_preconditioner, extract_diagonal_inv, ic0_with_manteuffel_shift,
    vector_dot, vector_norm,
};
use super::super::types::{AmgHierarchy, AmgOptions, CgOptions, CgResult, PreconditionerType};
use super::amg::{amg_setup, amg_vcycle};

/// Default polynomial degree for the Chebyshev preconditioner.
const CHEBYSHEV_DEGREE: usize = 4;

/// Precomputed preconditioner state for Conjugate Gradient.
enum CgPreconditioner<R: Runtime> {
    None,
    Ilu0(IluDecomposition<R>),
    Ic0 {
        l: CsrData<R>,
        lt: CsrData<R>,
    },
    Jacobi(Tensor<R>),
    Chebyshev {
        lambda_min: f64,
        lambda_max: f64,
        degree: usize,
    },
    Amg(AmgHierarchy<R>),
}

/// Estimate SPD spectral bounds `[lambda_min, lambda_max]` from Gershgorin disks.
///
/// For symmetric `A`, every eigenvalue lies in `[a_ii - R_i, a_ii + R_i]` where
/// `R_i = sum_{j != i} |a_ij|`. When the lower Gershgorin bound is non-positive
/// (e.g. weakly diagonally dominant PDE/FEA matrices), `lambda_min` is clamped
/// to `0.05 * lambda_max`, which preserves positive definiteness of the
/// Chebyshev polynomial preconditioner on `(0, lambda_max]`.
fn gershgorin_spectral_bounds<R: Runtime<DType = DType>>(a: &CsrData<R>) -> Result<(f64, f64)> {
    let n = a.shape[0];
    let dtype = a.values().dtype();
    let row_ptrs: Vec<i64> = a.row_ptrs().to_vec();
    let col_indices: Vec<i64> = a.col_indices().to_vec();
    let values: Vec<f64> = match dtype {
        DType::F64 => a.values().to_vec::<f64>(),
        DType::F32 => a
            .values()
            .to_vec::<f32>()
            .into_iter()
            .map(|v| v as f64)
            .collect(),
        other => {
            return Err(Error::UnsupportedDType {
                dtype: other,
                op: "cg_chebyshev",
            });
        }
    };

    let mut gershgorin_min = f64::INFINITY;
    let mut gershgorin_max = f64::NEG_INFINITY;

    for i in 0..n {
        let start = row_ptrs[i] as usize;
        let end = row_ptrs[i + 1] as usize;
        let mut diag = 0.0_f64;
        let mut off_diag_sum = 0.0_f64;
        for idx in start..end {
            let j = col_indices[idx] as usize;
            let v = values[idx];
            if j == i {
                diag = v;
            } else {
                off_diag_sum += v.abs();
            }
        }
        gershgorin_min = gershgorin_min.min(diag - off_diag_sum);
        gershgorin_max = gershgorin_max.max(diag + off_diag_sum);
    }

    if !gershgorin_max.is_finite() || gershgorin_max <= 0.0 {
        return Err(Error::Internal(
            "Chebyshev preconditioner requires positive spectral upper bound".to_string(),
        ));
    }

    let lambda_max = gershgorin_max;
    let lambda_min = if gershgorin_min > 0.0 {
        gershgorin_min
    } else {
        0.05 * lambda_max
    };

    Ok((lambda_min, lambda_max))
}

/// Apply SPD Chebyshev polynomial preconditioner `z = p_{m-1}(A) r` of degree `degree`.
fn apply_chebyshev_preconditioner<R, C>(
    client: &C,
    a: &CsrData<R>,
    r: &Tensor<R>,
    lambda_min: f64,
    lambda_max: f64,
    degree: usize,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: BinaryOps<R> + ScalarOps<R>,
{
    let d = 0.5 * (lambda_max + lambda_min);
    let c = 0.5 * (lambda_max - lambda_min);

    if degree <= 1 || c <= 1e-14 * d {
        return client.mul_scalar(r, 1.0 / d);
    }

    let mut alpha = 1.0 / d;
    let mut p = r.clone();
    let mut z = client.mul_scalar(&p, alpha)?;

    for k in 2..=degree {
        let az = a.spmv(&z)?;
        let r_curr = client.sub(r, &az)?;
        let beta = if k == 2 {
            0.5 * (c * alpha) * (c * alpha)
        } else {
            let half = 0.5 * c * alpha;
            half * half
        };
        alpha = 1.0 / (d - beta / alpha);
        let p_scaled = client.mul_scalar(&p, beta)?;
        p = client.add(&r_curr, &p_scaled)?;
        let step = client.mul_scalar(&p, alpha)?;
        z = client.add(&z, &step)?;
    }

    Ok(z)
}

/// Apply the configured CG preconditioner: `z = M^-1 r`.
fn apply_cg_preconditioner<R, C>(
    client: &C,
    a: &CsrData<R>,
    precond: &CgPreconditioner<R>,
    r: &Tensor<R>,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: SparseLinAlgAlgorithms<R>
        + SparseOps<R>
        + BinaryOps<R>
        + UnaryOps<R>
        + ReduceOps<R>
        + ScalarOps<R>,
{
    match precond {
        CgPreconditioner::None => Ok(r.clone()),
        CgPreconditioner::Ilu0(ilu) => apply_ilu0_preconditioner(client, &Some(ilu.clone()), r),
        CgPreconditioner::Ic0 { l, lt } => {
            let y = client.sparse_solve_triangular(l, r, true, false)?;
            client.sparse_solve_triangular(lt, &y, false, false)
        }
        CgPreconditioner::Jacobi(d_inv) => client.mul(d_inv, r),
        CgPreconditioner::Chebyshev {
            lambda_min,
            lambda_max,
            degree,
        } => apply_chebyshev_preconditioner(client, a, r, *lambda_min, *lambda_max, *degree),
        CgPreconditioner::Amg(hierarchy) => amg_vcycle(client, hierarchy, r, 0),
    }
}

/// Generic preconditioned CG implementation
///
/// Algorithm (Hestenes-Stiefel):
/// ```text
/// x = x0, r = b - A*x, z = M^-1*r, p = z, rz = <r,z>
/// for iter = 1, 2, ...:
///     Ap = A*p
///     alpha = rz / <p, Ap>
///     x = x + alpha*p
///     r = r - alpha*Ap
///     if ||r|| < tol: return
///     z = M^-1*r
///     rz_new = <r, z>
///     beta = rz_new / rz
///     p = z + beta*p
///     rz = rz_new
/// ```
pub fn cg_impl<R, C>(
    client: &C,
    a: &CsrData<R>,
    b: &Tensor<R>,
    x0: Option<&Tensor<R>>,
    options: CgOptions,
) -> Result<CgResult<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: SparseLinAlgAlgorithms<R>
        + SparseOps<R>
        + BinaryOps<R>
        + UnaryOps<R>
        + ReduceOps<R>
        + ScalarOps<R>,
{
    let n = super::super::traits::validate_iterative_inputs(a.shape, b, x0)?;
    super::super::traits::validate_iterative_dtypes(a, b, x0)?;
    let device = b.device();
    let dtype = b.dtype();

    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(Error::UnsupportedDType { dtype, op: "cg" });
    }

    let mut x = match x0 {
        Some(x0) => x0.clone(),
        None => Tensor::<R>::zeros(&[n], dtype, device)?,
    };

    // Compute preconditioner
    let precond = match options.preconditioner {
        PreconditionerType::None => CgPreconditioner::None,
        PreconditionerType::Ilu0 => CgPreconditioner::Ilu0(client.ilu0(a, IluOptions::default())?),
        PreconditionerType::Ic0 => {
            let ic = ic0_with_manteuffel_shift(client, a)?;
            let lt = ic.l.transpose().to_csr()?;
            CgPreconditioner::Ic0 { l: ic.l, lt }
        }
        PreconditionerType::Jacobi => CgPreconditioner::Jacobi(extract_diagonal_inv(client, a)?),
        PreconditionerType::Chebyshev => {
            let (lambda_min, lambda_max) = gershgorin_spectral_bounds(a)?;
            CgPreconditioner::Chebyshev {
                lambda_min,
                lambda_max,
                degree: CHEBYSHEV_DEGREE,
            }
        }
        PreconditionerType::Amg => {
            CgPreconditioner::Amg(amg_setup(client, a, AmgOptions::default())?)
        }
    };

    let b_norm = vector_norm(client, b)?;
    if b_norm < options.atol {
        return Ok(CgResult {
            solution: x,
            iterations: 0,
            residual_norm: b_norm,
            converged: true,
        });
    }

    // r = b - A*x
    let ax = a.spmv(&x)?;
    let mut r = client.sub(b, &ax)?;

    // z = M^-1 * r
    let mut z = apply_cg_preconditioner(client, a, &precond, &r)?;

    // p = z
    let mut p = z.clone();

    // rz = <r, z>
    let mut rz = vector_dot(client, &r, &z)?;

    for iter in 0..options.max_iter {
        // Ap = A * p
        let ap = a.spmv(&p)?;

        // alpha = rz / <p, Ap>
        let p_ap = vector_dot(client, &p, &ap)?;
        if p_ap.abs() < BREAKDOWN_TOL {
            let res_norm = vector_norm(client, &r)?;
            return Ok(CgResult {
                solution: x,
                iterations: iter,
                residual_norm: res_norm,
                converged: res_norm < options.atol || res_norm / b_norm < options.rtol,
            });
        }
        let alpha = rz / p_ap;

        // x = x + alpha * p
        let p_scaled = client.mul_scalar(&p, alpha)?;
        x = client.add(&x, &p_scaled)?;

        // r = r - alpha * Ap
        let ap_scaled = client.mul_scalar(&ap, alpha)?;
        r = client.sub(&r, &ap_scaled)?;

        let res_norm = vector_norm(client, &r)?;
        if res_norm < options.atol || res_norm / b_norm < options.rtol {
            return Ok(CgResult {
                solution: x,
                iterations: iter + 1,
                residual_norm: res_norm,
                converged: true,
            });
        }

        // z = M^-1 * r
        z = apply_cg_preconditioner(client, a, &precond, &r)?;

        let rz_new = vector_dot(client, &r, &z)?;

        if rz.abs() < BREAKDOWN_TOL {
            return Ok(CgResult {
                solution: x,
                iterations: iter + 1,
                residual_norm: res_norm,
                converged: false,
            });
        }
        let beta = rz_new / rz;

        // p = z + beta * p
        let p_scaled = client.mul_scalar(&p, beta)?;
        p = client.add(&z, &p_scaled)?;

        rz = rz_new;
    }

    let ax = a.spmv(&x)?;
    let r_final = client.sub(b, &ax)?;
    let final_residual = vector_norm(client, &r_final)?;

    Ok(CgResult {
        solution: x,
        iterations: options.max_iter,
        residual_norm: final_residual,
        converged: false,
    })
}
