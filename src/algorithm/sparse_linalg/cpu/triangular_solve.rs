//! CPU implementation of sparse triangular solve
//!
//! Forward and backward substitution for sparse triangular matrices.

use std::any::TypeId;

use super::super::traits::validate_triangular_solve_dims;
use super::{HostSlice, validate_cpu_dtype};
use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::runtime::cpu::CpuRuntime;
use crate::sparse::CsrData;
use crate::tensor::Tensor;

/// Sparse triangular solve on CPU: L·x = b or U·x = b
///
/// # Algorithm
///
/// Forward substitution (lower triangular):
///   For i = 0 to n-1:
///     `x[i]` = `b[i]` - sum(`L[i,j]` * `x[j]` for j < i)
///     `x[i]` /= `L[i,i]` (unless unit diagonal)
///
/// Backward substitution (upper triangular):
///   For i = n-1 down to 0:
///     `x[i]` = `b[i]` - sum(`U[i,j]` * `x[j]` for j > i)
///     `x[i]` /= `U[i,i]` (unless unit diagonal)
///
/// # Arguments
///
/// * `l_or_u` - Sparse triangular matrix in CSR format
/// * `b` - Right-hand side dense vector `[n]` or matrix `[n, k]`
/// * `lower` - True for lower triangular, false for upper triangular
/// * `unit_diagonal` - True if diagonal is implicitly 1 (for unit triangular)
///
/// # Returns
///
/// Solution vector x `[n]` or matrix `[n, k]`
pub fn sparse_solve_triangular_cpu<R: Runtime<DType = DType>>(
    l_or_u: &CsrData<R>,
    b: &Tensor<R>,
    lower: bool,
    unit_diagonal: bool,
) -> Result<Tensor<R>> {
    let (n, nrhs) = validate_triangular_solve_dims(l_or_u.shape, b.shape())?;
    let dtype = l_or_u.values().dtype();
    validate_cpu_dtype(dtype)?;

    // Ensure dtypes match
    if b.dtype() != dtype {
        return Err(Error::DTypeMismatch {
            lhs: dtype,
            rhs: b.dtype(),
        });
    }

    let device = b.device();
    let shape: &[usize] = if nrhs == 1 { &[n] } else { &[n, nrhs] };

    if n == 0 || nrhs == 0 {
        return Tensor::<R>::empty(shape, dtype, device);
    }

    let row_ptrs = HostSlice::<R, i64>::from_tensor(l_or_u.row_ptrs())?;
    let col_indices = HostSlice::<R, i64>::from_tensor(l_or_u.col_indices())?;

    match dtype {
        DType::F64 => {
            let mat_values = HostSlice::<R, f64>::from_tensor(l_or_u.values())?;
            let b_values = HostSlice::<R, f64>::from_tensor(b)?;

            if TypeId::of::<R>() == TypeId::of::<CpuRuntime>() {
                let out = Tensor::<R>::empty(shape, dtype, device)?;
                // SAFETY: `R` is `CpuRuntime`, `out` is newly allocated and contiguous with `n * nrhs` f64 elements.
                let x = unsafe { std::slice::from_raw_parts_mut(out.ptr() as *mut f64, n * nrhs) };
                solve_flat(
                    n,
                    nrhs,
                    &row_ptrs,
                    &col_indices,
                    &mat_values,
                    &b_values,
                    x,
                    lower,
                    unit_diagonal,
                )?;
                Ok(out)
            } else {
                let mut x = vec![0.0f64; n * nrhs];
                solve_flat(
                    n,
                    nrhs,
                    &row_ptrs,
                    &col_indices,
                    &mat_values,
                    &b_values,
                    &mut x,
                    lower,
                    unit_diagonal,
                )?;
                Tensor::<R>::from_slice(&x, shape, device)
            }
        }
        DType::F32 => {
            let mat_values = HostSlice::<R, f32>::from_tensor(l_or_u.values())?;
            let b_values = HostSlice::<R, f32>::from_tensor(b)?;

            // Accumulate in f64 for numerical stability, then cast to f32.
            let mut x = vec![0.0f64; n * nrhs];
            solve_flat(
                n,
                nrhs,
                &row_ptrs,
                &col_indices,
                &mat_values,
                &b_values,
                &mut x,
                lower,
                unit_diagonal,
            )?;

            if TypeId::of::<R>() == TypeId::of::<CpuRuntime>() {
                let out = Tensor::<R>::empty(shape, dtype, device)?;
                // SAFETY: `R` is `CpuRuntime`, `out` is newly allocated and contiguous with `n * nrhs` f32 elements.
                let out_slice =
                    unsafe { std::slice::from_raw_parts_mut(out.ptr() as *mut f32, n * nrhs) };
                for (dst, &src) in out_slice.iter_mut().zip(x.iter()) {
                    *dst = src as f32;
                }
                Ok(out)
            } else {
                let f32_vals: Vec<f32> = x.iter().map(|&v| v as f32).collect();
                Tensor::<R>::from_slice(&f32_vals, shape, device)
            }
        }
        _ => Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_solve_triangular",
        }),
    }
}

#[inline]
fn check_diagonal(diag: Option<f64>, row: usize) -> Result<f64> {
    match diag {
        Some(d) => {
            if d.abs() < 1e-15 {
                Err(Error::Internal(format!(
                    "Zero diagonal at row {} in triangular solve",
                    row
                )))
            } else {
                Ok(d)
            }
        }
        None => Err(Error::Internal(format!(
            "Missing diagonal at row {} in triangular solve",
            row
        ))),
    }
}

/// Direct flat-CSR forward/backward substitution into `x` (length `n * nrhs`).
#[allow(clippy::too_many_arguments)]
fn solve_flat<T: Element>(
    n: usize,
    nrhs: usize,
    row_ptrs: &[i64],
    col_indices: &[i64],
    mat_values: &[T],
    b_values: &[T],
    x: &mut [f64],
    lower: bool,
    unit_diagonal: bool,
) -> Result<()> {
    if nrhs == 1 {
        if lower {
            for i in 0..n {
                let mut sum = b_values[i].to_f64();
                let mut diag: Option<f64> = None;
                let start = row_ptrs[i] as usize;
                let end = row_ptrs[i + 1] as usize;
                for idx in start..end {
                    let j = col_indices[idx] as usize;
                    if j < i {
                        sum -= mat_values[idx].to_f64() * x[j];
                    } else if j == i {
                        diag = Some(mat_values[idx].to_f64());
                    }
                }
                if !unit_diagonal {
                    sum /= check_diagonal(diag, i)?;
                }
                x[i] = sum;
            }
        } else {
            for i in (0..n).rev() {
                let mut sum = b_values[i].to_f64();
                let mut diag: Option<f64> = None;
                let start = row_ptrs[i] as usize;
                let end = row_ptrs[i + 1] as usize;
                for idx in start..end {
                    let j = col_indices[idx] as usize;
                    if j > i {
                        sum -= mat_values[idx].to_f64() * x[j];
                    } else if j == i {
                        diag = Some(mat_values[idx].to_f64());
                    }
                }
                if !unit_diagonal {
                    sum /= check_diagonal(diag, i)?;
                }
                x[i] = sum;
            }
        }
    } else if lower {
        for i in 0..n {
            let row_off = i * nrhs;
            for k in 0..nrhs {
                x[row_off + k] = b_values[row_off + k].to_f64();
            }
            let mut diag: Option<f64> = None;
            let start = row_ptrs[i] as usize;
            let end = row_ptrs[i + 1] as usize;
            for idx in start..end {
                let j = col_indices[idx] as usize;
                if j < i {
                    let val = mat_values[idx].to_f64();
                    let j_off = j * nrhs;
                    for k in 0..nrhs {
                        x[row_off + k] -= val * x[j_off + k];
                    }
                } else if j == i {
                    diag = Some(mat_values[idx].to_f64());
                }
            }
            if !unit_diagonal {
                let d = check_diagonal(diag, i)?;
                for k in 0..nrhs {
                    x[row_off + k] /= d;
                }
            }
        }
    } else {
        for i in (0..n).rev() {
            let row_off = i * nrhs;
            for k in 0..nrhs {
                x[row_off + k] = b_values[row_off + k].to_f64();
            }
            let mut diag: Option<f64> = None;
            let start = row_ptrs[i] as usize;
            let end = row_ptrs[i + 1] as usize;
            for idx in start..end {
                let j = col_indices[idx] as usize;
                if j > i {
                    let val = mat_values[idx].to_f64();
                    let j_off = j * nrhs;
                    for k in 0..nrhs {
                        x[row_off + k] -= val * x[j_off + k];
                    }
                } else if j == i {
                    diag = Some(mat_values[idx].to_f64());
                }
            }
            if !unit_diagonal {
                let d = check_diagonal(diag, i)?;
                for k in 0..nrhs {
                    x[row_off + k] /= d;
                }
            }
        }
    }

    Ok(())
}
