//! Pseudo-inverse and condition number, from the SVD.
//!
//! All operations run entirely on GPU with zero CPU transfers.

use super::super::{WgpuClient, WgpuRuntime};
use crate::algorithm::linalg::impl_generic::dense::svd_impl;
use crate::algorithm::linalg::impl_generic::{resolve_rcond, svd_cutoff};
use crate::algorithm::linalg::{validate_linalg_dtype, validate_matrix_2d};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::{BinaryOps, CompareOps, ConditionalOps, LinalgOps, MatmulOps, ReduceOps};
use crate::runtime::{AllocGuard, RuntimeClient};
use crate::tensor::Tensor;

/// Compute Moore-Penrose pseudo-inverse.
///
/// All computation runs on GPU.
pub fn pinverse(
    client: &WgpuClient,
    a: &Tensor<WgpuRuntime>,
    rcond: Option<f64>,
) -> Result<Tensor<WgpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (m, n) = validate_matrix_2d(a.shape())?;
    let dtype = a.dtype();
    let device = client.device();

    if dtype != DType::F32 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "pinverse",
        });
    }

    // Handle empty matrix
    if m == 0 || n == 0 {
        let out_guard = AllocGuard::new(client.allocator(), 0)?;
        return Ok(unsafe {
            WgpuClient::tensor_from_raw(out_guard.release(), &[n, m], dtype, device)
        });
    }

    // Compute SVD
    let svd = svd_impl(client, a)?;

    // Invert singular values above rcond * max(S) on the GPU
    let rcond = resolve_rcond(rcond, m, n, dtype)?;
    let (s_inv, _rank) = svd_cutoff(client, &svd.s, rcond)?;

    // Create S_inv diagonal matrix on GPU
    let s_inv_mat = LinalgOps::diagflat(client, &s_inv)?;

    // Compute A^+ = V @ S_inv @ U^T
    let v = svd.vt.transpose(0, 1)?.contiguous()?;
    let ut = svd.u.transpose(0, 1)?.contiguous()?;

    let v_sinv = client.matmul(&v, &s_inv_mat)?;
    let pinv = client.matmul(&v_sinv, &ut)?;

    Ok(pinv)
}

/// Compute condition number of a matrix.
///
/// Runs entirely on GPU - no CPU data transfers.
pub fn cond(client: &WgpuClient, a: &Tensor<WgpuRuntime>) -> Result<Tensor<WgpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (m, n) = validate_matrix_2d(a.shape())?;
    let dtype = a.dtype();
    let device = client.device();

    if dtype != DType::F32 {
        return Err(Error::UnsupportedDType { dtype, op: "cond" });
    }

    // Handle empty matrix
    if m == 0 || n == 0 {
        return Tensor::<WgpuRuntime>::from_slice(&[f32::INFINITY], &[], device);
    }

    // Compute SVD
    let svd = svd_impl(client, a)?;

    // Condition number = max(S) / min(S) - computed entirely on GPU
    let max_sv_tensor = client.max(&svd.s, &[0], false)?;
    let min_sv_tensor = client.min(&svd.s, &[0], false)?;

    // Compute ratio on GPU
    let ratio = client.div(&max_sv_tensor, &min_sv_tensor)?;

    // A singular matrix has an infinite one, at whatever scale.
    let zero = Tensor::<WgpuRuntime>::from_slice(&[0.0f32], &[], device)?;
    let infinity = Tensor::<WgpuRuntime>::from_slice(&[f32::INFINITY], &[], device)?;
    let valid_mask = client.gt(&min_sv_tensor, &zero)?;
    let cond_result = client.where_cond(&valid_mask, &ratio, &infinity)?;

    Ok(cond_result)
}
