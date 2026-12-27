//! Solving with sparse QR factors on WebGPU (F32 only).
//!
//! Q^T is applied one Householder reflector at a time, R is solved level by
//! level, and the column permutation is undone, all on the GPU. Only the
//! structure of R is read on the host, to find the levels.

use crate::algorithm::sparse_linalg::levels::compute_levels_csc_upper;
use crate::algorithm::sparse_linalg::qr::cpu::helpers::h_offset;
use crate::algorithm::sparse_linalg::qr::types::QrFactors;
use crate::algorithm::sparse_linalg::wgpu_kernels::{Dispatcher, index_tensor, solve_triangle};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::wgpu::{WgpuClient, WgpuRuntime};
use crate::tensor::Tensor;

/// Solve `A x = b`, or its least squares when A has more rows than columns.
///
/// Needs the Householder vectors that `sparse_qr_wgpu` leaves on the GPU. `b` is
/// a vector `[m]` or `[m, 1]`.
pub fn sparse_qr_solve_wgpu(
    client: &WgpuClient,
    factors: &QrFactors<WgpuRuntime>,
    b: &Tensor<WgpuRuntime>,
) -> Result<Tensor<WgpuRuntime>> {
    let [m, n] = factors.r.shape;
    let out_shape = super::super::one_solution_shape(
        b.shape(),
        m,
        n,
        "sparse QR solve with several right-hand sides on WebGPU",
    )?;
    if factors.rank < n {
        return Err(Error::Internal(format!(
            "sparse_qr_solve: matrix is rank-deficient (rank {} < n {n})",
            factors.rank
        )));
    }
    if b.dtype() != DType::F32 {
        return Err(Error::UnsupportedDType {
            dtype: b.dtype(),
            op: "sparse_qr_solve_wgpu",
        });
    }
    let (Some(vectors), Some(tau)) = (&factors.gpu_householder_values, &factors.gpu_tau) else {
        return Err(Error::Internal(
            "sparse_qr_solve_wgpu: the factors hold no Householder vectors on the GPU".to_string(),
        ));
    };

    let device = b.device();
    let gpu = Dispatcher::new(client);
    let reflect = gpu.kernel("sparse_qr_apply_reflector_f32", 3, 2);
    let permute = gpu.kernel("apply_row_perm_f32", 3, 2);

    // A copy: the caller keeps `b`.
    let work = b.copied_contiguous()?;
    for k in 0..m.min(n) {
        let params = [k as u32, (m - k) as u32, h_offset(k, m) as u32, k as u32];
        gpu.run(&reflect, &[vectors, tau, &work], params, 1)?;
    }
    solve_triangle(&gpu, &factors.r, n, compute_levels_csc_upper, false, &work)?;

    let mut place = vec![0i64; n];
    for (k, &column) in factors.col_perm.iter().enumerate() {
        place[column] = k as i64;
    }
    let place = index_tensor(place.into_iter(), device)?;
    let x = Tensor::<WgpuRuntime>::zeros(&out_shape, DType::F32, device)?;
    gpu.run(&permute, &[&work, &place, &x], [n as u32, 0, 0, 0], n)?;
    Ok(x)
}
