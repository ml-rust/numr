//! Dense decompositions on `f64` slices, which every element type computes in.
//!
//! Matrices are square and row-major unless a function says otherwise.

mod complex;
mod eigen;
mod functions;
mod jacobi;
mod qz;
mod reflect;
mod schur;

pub(super) use complex::Complex;
pub(super) use eigen::eigen;
pub(super) use functions::{exp, function, log, power, sign, sqrt};
pub(super) use jacobi::{svd, symmetric_eigen};
pub(super) use qz::qz;
pub(super) use reflect::qr;
pub(super) use schur::{Schur, complex_schur, schur};

use super::super::CpuRuntime;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::host_vec;
use crate::tensor::Tensor;

/// The elements of an `F32` or `F64` tensor.
pub(super) fn read(t: &Tensor<CpuRuntime>) -> Result<Vec<f64>> {
    match t.dtype() {
        DType::F64 => host_vec(t),
        _ => Ok(host_vec::<f32, _>(t)?.into_iter().map(f64::from).collect()),
    }
}

/// `values` as a tensor of the device and dtype, `F32` or `F64`, of `like`.
pub(super) fn write(
    values: &[f64],
    shape: &[usize],
    like: &Tensor<CpuRuntime>,
) -> Result<Tensor<CpuRuntime>> {
    match like.dtype() {
        DType::F64 => Tensor::from_slice(values, shape, like.device()),
        _ => {
            let values: Vec<f32> = values.iter().map(|&v| v as f32).collect();
            Tensor::from_slice(&values, shape, like.device())
        }
    }
}

/// The parts of complex `values`, each as [`write`] makes it.
pub(super) fn write_parts(
    values: &[Complex],
    shape: &[usize],
    like: &Tensor<CpuRuntime>,
) -> Result<(Tensor<CpuRuntime>, Tensor<CpuRuntime>)> {
    let (re, im): (Vec<f64>, Vec<f64>) = values.iter().map(|v| (v.re, v.im)).unzip();
    Ok((write(&re, shape, like)?, write(&im, shape, like)?))
}

/// The identity of size `n`.
fn identity(n: usize) -> Vec<f64> {
    let mut eye = vec![0.0; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    eye
}

/// The largest magnitude in `a`, an error when it is not finite.
fn magnitude(a: &[f64], op: &'static str) -> Result<f64> {
    let mut largest = 0.0f64;
    for &v in a {
        if !v.is_finite() {
            return Err(Error::InvalidArgument {
                arg: "a",
                reason: format!("{op} requires finite elements, got {v}"),
            });
        }
        largest = largest.max(v.abs());
    }
    Ok(largest)
}

/// `a` divided by its largest magnitude, and that magnitude (1 for a zero
/// matrix). Squares of the scaled elements neither overflow nor vanish.
fn scaled(a: &[f64], op: &'static str) -> Result<(Vec<f64>, f64)> {
    let size = magnitude(a, op)?;
    if size == 0.0 {
        return Ok((a.to_vec(), 1.0));
    }
    // A power of 2, so that scaling back is exact.
    let size = 2f64.powi(size.log2().round().clamp(-1000.0, 1000.0) as i32);
    Ok((a.iter().map(|v| v / size).collect(), size))
}

/// Replace columns `i` and `j` by `c * i + s * j` and `c * j - s * i`.
fn rotate_columns(a: &mut [f64], n: usize, (i, j): (usize, usize), (c, s): (f64, f64)) {
    for row in a.chunks_exact_mut(n) {
        let (x, y) = (row[i], row[j]);
        row[i] = c * x + s * y;
        row[j] = c * y - s * x;
    }
}

/// Replace rows `i` and `j` by `c * i + s * j` and `c * j - s * i`.
fn rotate_rows(a: &mut [f64], n: usize, (i, j): (usize, usize), (c, s): (f64, f64)) {
    for k in 0..n {
        let (x, y) = (a[i * n + k], a[j * n + k]);
        a[i * n + k] = c * x + s * y;
        a[j * n + k] = c * y - s * x;
    }
}

/// The rotation `(c, s)` that takes `(x, y)` to `(r, 0)`.
fn rotation(x: f64, y: f64) -> (f64, f64) {
    let r = x.hypot(y);
    if r == 0.0 { (1.0, 0.0) } else { (x / r, y / r) }
}

fn no_convergence(op: &'static str) -> Error {
    Error::InvalidArgument {
        arg: "a",
        reason: format!("{op} did not converge"),
    }
}
