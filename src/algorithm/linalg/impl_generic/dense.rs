//! Dense decompositions through the kernels each GPU backend has a version of.
//!
//! A kernel gets one buffer, laid out here: blocks of `[n, n]`, rows of `n`, and
//! two numbers at the end, a status and the eigenvalue it is about. Every output
//! is a block or a row of that buffer.

use super::super::decompositions::{
    ComplexSchurDecomposition, EigenDecomposition, GeneralEigenDecomposition,
    GeneralizedSchurDecomposition, PolarDecomposition, SchurDecomposition, SvdDecomposition,
};
use super::super::helpers::{
    linalg_demote, linalg_promote, validate_linalg_dtype, validate_matrix_2d,
    validate_square_matrix,
};
use super::super::traits::LinearAlgebraAlgorithms;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::{
    BinaryOps, MatmulOps, ReduceOps, ScalarOps, ShapeOps, TypeConversionOps, UnaryOps, UtilityOps,
};
use crate::runtime::{Runtime, RuntimeClient, host_vec};
use crate::tensor::Tensor;

/// A kernel of `linalg_dense`, with the layout it documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DenseKernel {
    Schur,
    Eigen,
    ComplexSchur,
    Qz,
    Root,
    Log,
    Svd,
    Symmetric,
}

impl DenseKernel {
    /// The entry point, which CUDA suffixes with the dtype.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Schur => "dense_schur",
            Self::Eigen => "dense_eigen",
            Self::ComplexSchur => "dense_complex_schur",
            Self::Qz => "dense_qz",
            Self::Root => "dense_root",
            Self::Log => "dense_log",
            Self::Svd => "dense_svd",
            Self::Symmetric => "dense_symmetric",
        }
    }
}

/// A backend with the kernels of `linalg_dense`.
pub(crate) trait DenseKernels<R: Runtime>: RuntimeClient<R> {
    /// Whether the kernels compute in `dtype`, `F32` or `F64`.
    fn computes(dtype: DType) -> bool;

    /// Run `kernel` on `work` for matrices of size `n`. `m` is the longer side
    /// for [`DenseKernel::Svd`] and unused by the others.
    fn run_dense(&self, kernel: DenseKernel, work: &Tensor<R>, n: u32, m: u32) -> Result<()>;
}

/// Ops the decompositions and matrix functions compose.
pub(crate) trait DenseOps<R: Runtime>:
    DenseKernels<R>
    + LinearAlgebraAlgorithms<R>
    + BinaryOps<R>
    + MatmulOps<R>
    + ReduceOps<R>
    + ScalarOps<R>
    + ShapeOps<R>
    + TypeConversionOps<R>
    + UnaryOps<R>
    + UtilityOps<R>
{
}

impl<R: Runtime, C> DenseOps<R> for C where
    C: DenseKernels<R>
        + LinearAlgebraAlgorithms<R>
        + BinaryOps<R>
        + MatmulOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + ShapeOps<R>
        + TypeConversionOps<R>
        + UnaryOps<R>
        + UtilityOps<R>
{
}

/// `a` contiguous in a dtype the kernels compute in, and its own dtype.
pub(super) fn working<R, C>(
    client: &C,
    a: &Tensor<R>,
    op: &'static str,
) -> Result<(Tensor<R>, DType)>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    validate_linalg_dtype(a.dtype())?;
    let (a, dtype) = linalg_promote(client, a)?;
    if !C::computes(a.dtype()) {
        return Err(Error::UnsupportedDType { dtype, op });
    }
    Ok((a.contiguous()?, dtype))
}

/// The elements of a small `F32` or `F64` tensor.
pub(super) fn numbers<R: Runtime<DType = DType>>(t: &Tensor<R>) -> Result<Vec<f64>> {
    match t.dtype() {
        DType::F64 => host_vec(t),
        _ => Ok(host_vec::<f32, _>(t)?.into_iter().map(f64::from).collect()),
    }
}

/// The buffer a kernel left behind.
struct Work<R: Runtime> {
    all: Tensor<R>,
    n: usize,
    dtype: DType,
}

/// What the status of a kernel means.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Status {
    Done,
    NotFinite,
    NoConvergence,
    Negative(f64),
    Singular,
    NoRoot,
}

impl Status {
    fn check(self, op: &'static str) -> Result<()> {
        let reason = match self {
            Self::Done => return Ok(()),
            Self::NotFinite => format!("{op} requires finite elements"),
            Self::NoConvergence => format!("{op} did not converge"),
            Self::Negative(value) => format!("{op}: the eigenvalue {value} is negative"),
            Self::Singular => format!("{op}: the matrix is singular"),
            Self::NoRoot => format!("{op}: a singular matrix without a square root"),
        };
        Err(Error::InvalidArgument { arg: "a", reason })
    }
}

impl<R: Runtime<DType = DType>> Work<R> {
    /// Run `kernel` on the contiguous `inputs`, one after the other, with room
    /// for `len` elements and the status behind them.
    fn run<C: DenseOps<R>>(
        client: &C,
        kernel: DenseKernel,
        inputs: &[&Tensor<R>],
        len: usize,
        (n, m): (usize, usize),
        dtype: DType,
    ) -> Result<Self> {
        let given: usize = inputs.iter().map(|t| t.numel()).sum();
        // The kernels index with 32-bit integers, signed ones on CUDA.
        if len > i32::MAX as usize - 2 {
            return Err(Error::InvalidArgument {
                arg: "a",
                reason: format!("{}: a matrix of size {n} is too large", kernel.name()),
            });
        }
        let first = inputs[0];
        let rest = Tensor::zeros(&[len + 2 - given], first.dtype(), first.device())?;
        let mut parts = inputs
            .iter()
            .map(|t| t.reshape(&[t.numel()]))
            .collect::<Result<Vec<_>>>()?;
        parts.push(rest);
        let all = client.cat(&parts.iter().collect::<Vec<_>>(), 0)?;
        client.run_dense(kernel, &all, n as u32, m as u32)?;
        Ok(Self { all, n, dtype })
    }

    fn status(&self) -> Result<Status> {
        let end = self.all.numel() - 2;
        let found = numbers(&self.all.narrow(0, end, 2)?)?;
        Ok(match found[0] as i32 {
            0 => Status::Done,
            1 => Status::NotFinite,
            2 => Status::NoConvergence,
            3 => Status::Negative(found[1]),
            4 => Status::Singular,
            _ => Status::NoRoot,
        })
    }

    /// The elements from `at` on as a tensor of its own, in the caller's dtype.
    fn part<C: DenseOps<R>>(&self, client: &C, at: usize, shape: &[usize]) -> Result<Tensor<R>> {
        let len = shape.iter().product();
        let part = self.all.narrow(0, at, len)?.compact()?.reshape(shape)?;
        linalg_demote(client, part, self.dtype)
    }

    fn block<C: DenseOps<R>>(&self, client: &C, k: usize) -> Result<Tensor<R>> {
        self.part(client, k * self.n * self.n, &[self.n, self.n])
    }

    /// Row `k` behind `blocks` blocks.
    fn row<C: DenseOps<R>>(&self, client: &C, blocks: usize, k: usize) -> Result<Tensor<R>> {
        self.part(client, (blocks * self.n + k) * self.n, &[self.n])
    }
}

fn empty<R: Runtime<DType = DType>>(like: &Tensor<R>, shape: &[usize]) -> Result<Tensor<R>> {
    Tensor::zeros(shape, like.dtype(), like.device())
}

/// The real Schur form by the implicit double-shift QR iteration.
pub(crate) fn schur_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<SchurDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(a.shape())?;
    let (work, dtype) = working(client, a, "schur")?;
    if n == 0 {
        let (z, t) = (empty(a, &[0, 0])?, empty(a, &[0, 0])?);
        return Ok(SchurDecomposition { z, t });
    }
    let len = 2 * n * n + n;
    let work = Work::run(client, DenseKernel::Schur, &[&work], len, (n, n), dtype)?;
    work.status()?.check("schur")?;
    Ok(SchurDecomposition {
        t: work.block(client, 0)?,
        z: work.block(client, 1)?,
    })
}

/// Eigenvalues and unit eigenvectors, from the Schur form by back-substitution.
pub(crate) fn eig_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<GeneralEigenDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(a.shape())?;
    let (work, dtype) = working(client, a, "eig")?;
    if n == 0 {
        return Ok(GeneralEigenDecomposition {
            eigenvalues_real: empty(a, &[0])?,
            eigenvalues_imag: empty(a, &[0])?,
            eigenvectors_real: empty(a, &[0, 0])?,
            eigenvectors_imag: empty(a, &[0, 0])?,
        });
    }
    let len = 4 * n * n + 5 * n;
    let work = Work::run(client, DenseKernel::Eigen, &[&work], len, (n, n), dtype)?;
    work.status()?.check("eig")?;
    Ok(GeneralEigenDecomposition {
        eigenvalues_real: work.row(client, 4, 1)?,
        eigenvalues_imag: work.row(client, 4, 2)?,
        eigenvectors_real: work.block(client, 2)?,
        eigenvectors_imag: work.block(client, 3)?,
    })
}

/// The complex Schur form a real one stands for.
pub(crate) fn rsf2csf_impl<R, C>(
    client: &C,
    schur: &SchurDecomposition<R>,
) -> Result<ComplexSchurDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(schur.t.shape())?;
    if schur.z.shape() != schur.t.shape() {
        return Err(Error::ShapeMismatch {
            expected: schur.t.shape().to_vec(),
            got: schur.z.shape().to_vec(),
        });
    }
    if schur.z.dtype() != schur.t.dtype() {
        return Err(Error::DTypeMismatch {
            lhs: schur.t.dtype(),
            rhs: schur.z.dtype(),
        });
    }
    let (t, dtype) = working(client, &schur.t, "rsf2csf")?;
    let (z, _) = working(client, &schur.z, "rsf2csf")?;
    if n == 0 {
        return Ok(ComplexSchurDecomposition {
            z_real: empty(&schur.z, &[0, 0])?,
            z_imag: empty(&schur.z, &[0, 0])?,
            t_real: empty(&schur.t, &[0, 0])?,
            t_imag: empty(&schur.t, &[0, 0])?,
        });
    }
    let none = Tensor::zeros(&[n * n], t.dtype(), t.device())?;
    let kernel = DenseKernel::ComplexSchur;
    let work = Work::run(client, kernel, &[&t, &none, &z], 4 * n * n, (n, n), dtype)?;
    Ok(ComplexSchurDecomposition {
        t_real: work.block(client, 0)?,
        t_imag: work.block(client, 1)?,
        z_real: work.block(client, 2)?,
        z_imag: work.block(client, 3)?,
    })
}

/// `A = Q S Zᵀ` and `B = Q T Zᵀ`, by the implicit double-shift QZ iteration.
pub(crate) fn qz_impl<R, C>(
    client: &C,
    a: &Tensor<R>,
    b: &Tensor<R>,
) -> Result<GeneralizedSchurDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    if a.dtype() != b.dtype() {
        return Err(Error::DTypeMismatch {
            lhs: a.dtype(),
            rhs: b.dtype(),
        });
    }
    let n = validate_square_matrix(a.shape())?;
    if b.shape() != a.shape() {
        return Err(Error::ShapeMismatch {
            expected: a.shape().to_vec(),
            got: b.shape().to_vec(),
        });
    }
    let (x, dtype) = working(client, a, "qz")?;
    let (y, _) = working(client, b, "qz")?;
    if n == 0 {
        return Ok(GeneralizedSchurDecomposition {
            q: empty(a, &[0, 0])?,
            z: empty(a, &[0, 0])?,
            s: empty(a, &[0, 0])?,
            t: empty(a, &[0, 0])?,
            eigenvalues_real: empty(a, &[0])?,
            eigenvalues_imag: empty(a, &[0])?,
        });
    }
    let len = 4 * n * n + 3 * n;
    let work = Work::run(client, DenseKernel::Qz, &[&x, &y], len, (n, n), dtype)?;
    work.status()?.check("qz")?;
    Ok(GeneralizedSchurDecomposition {
        s: work.block(client, 0)?,
        t: work.block(client, 1)?,
        q: work.block(client, 2)?,
        z: work.block(client, 3)?,
        eigenvalues_real: work.row(client, 4, 1)?,
        eigenvalues_imag: work.row(client, 4, 2)?,
    })
}

/// `A = U diag(S) Vᵀ` by the one-sided Jacobi iteration, largest value first.
///
/// `U` and `V` have orthonormal columns whatever the rank. A matrix with NaN or
/// infinite elements gives NaN throughout.
pub(crate) fn svd_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<SvdDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let (rows, columns) = validate_matrix_2d(a.shape())?;
    let (work, dtype) = working(client, a, "svd")?;
    let (n, m) = (rows.min(columns), rows.max(columns));
    let shapes = ([rows, n], [n], [n, columns]);
    let filled = |value: f64| -> Result<SvdDecomposition<R>> {
        let fill = |shape: &[usize]| Tensor::full_scalar(shape, a.dtype(), value, a.device());
        Ok(SvdDecomposition {
            u: fill(&shapes.0)?,
            s: fill(&shapes.1)?,
            vt: fill(&shapes.2)?,
        })
    };
    if n == 0 {
        return filled(0.0);
    }
    // The kernel reads the columns of the taller of A and Aᵀ one by one.
    let tall = rows >= columns;
    let work = if tall {
        work.transpose(0, 1)?.contiguous()?
    } else {
        work
    };
    let len = n * m + n * n + n;
    let work = Work::run(client, DenseKernel::Svd, &[&work], len, (n, m), dtype)?;
    match work.status()? {
        Status::NotFinite => return filled(f64::NAN),
        status => status.check("svd")?,
    }
    let long = work.part(client, 0, &[n, m])?;
    let short = work.part(client, n * m, &[n, n])?;
    let s = work.part(client, n * m + n * n, &[n])?;
    let (ut, vt) = if tall { (long, short) } else { (short, long) };
    let u = ut.transpose(0, 1)?.contiguous()?;
    Ok(SvdDecomposition { u, s, vt })
}

/// Eigenvalues, largest magnitude first, and orthonormal eigenvectors by the
/// Jacobi iteration. Only the lower triangle is read.
pub(crate) fn eig_symmetric_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<EigenDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(a.shape())?;
    let (work, dtype) = working(client, a, "symmetric eig")?;
    if n == 0 {
        return Ok(EigenDecomposition {
            eigenvalues: empty(a, &[0])?,
            eigenvectors: empty(a, &[0, 0])?,
        });
    }
    let len = 2 * n * n + n;
    let work = Work::run(client, DenseKernel::Symmetric, &[&work], len, (n, n), dtype)?;
    work.status()?.check("symmetric eig")?;
    Ok(EigenDecomposition {
        eigenvalues: work.row(client, 2, 0)?,
        eigenvectors: work.block(client, 1)?,
    })
}

/// `A = U P` with an orthogonal `U` and a symmetric positive semi-definite `P`:
/// `U = W Vᵀ` and `P = V diag(S) Vᵀ` for `A = W diag(S) Vᵀ`.
pub(crate) fn polar_impl<R, C>(client: &C, a: &Tensor<R>) -> Result<PolarDecomposition<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = validate_square_matrix(a.shape())?;
    let (work, dtype) = working(client, a, "polar")?;
    if n == 0 {
        let (u, p) = (empty(a, &[0, 0])?, empty(a, &[0, 0])?);
        return Ok(PolarDecomposition { u, p });
    }
    let svd = svd_impl(client, &work)?;
    let u = client.matmul(&svd.u, &svd.vt)?;
    let scaled = client.mul(&svd.vt, &svd.s.reshape(&[n, 1])?)?;
    let v = svd.vt.transpose(0, 1)?.contiguous()?;
    let p = client.matmul(&v, &scaled)?;
    Ok(PolarDecomposition {
        u: linalg_demote(client, u, dtype)?,
        p: linalg_demote(client, p, dtype)?,
    })
}

/// `Z f(T) Zᴴ` over the complex Schur form of the working matrix `a`, for the
/// `f` that `kernel` computes. Real, as the kernels refuse the eigenvalues for
/// which it is not.
pub(super) fn through_schur<R, C>(
    client: &C,
    a: &Tensor<R>,
    kernel: DenseKernel,
    op: &'static str,
) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: DenseOps<R>,
{
    let n = a.shape()[0];
    let form = rsf2csf_impl(client, &schur_impl(client, a)?)?;
    let len = match kernel {
        DenseKernel::Log => 6 * n * n + 2 * n,
        _ => 4 * n * n,
    };
    let inputs = [&form.t_real, &form.t_imag];
    let work = Work::run(client, kernel, &inputs, len, (n, n), a.dtype())?;
    work.status()?.check(op)?;
    let (re, im) = (work.block(client, 2)?, work.block(client, 3)?);
    let (zr, zi) = (&form.z_real, &form.z_imag);
    let left_re = client.sub(&client.matmul(zr, &re)?, &client.matmul(zi, &im)?)?;
    let left_im = client.add(&client.matmul(zr, &im)?, &client.matmul(zi, &re)?)?;
    let zrt = zr.transpose(0, 1)?.contiguous()?;
    let zit = zi.transpose(0, 1)?.contiguous()?;
    client.add(
        &client.matmul(&left_re, &zrt)?,
        &client.matmul(&left_im, &zit)?,
    )
}
