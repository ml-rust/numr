//! CPU implementation of iterative solvers.
//!
//! This module provides CPU implementations of iterative solvers
//! using the generic algorithms in `algorithm::iterative::impl_generic`.

use super::{CpuClient, CpuRuntime};
use crate::algorithm::iterative::{
    BiCgStabOptions, BiCgStabResult, CgOptions, CgResult, CgsOptions, CgsResult, GmresOptions,
    GmresResult, IterativeSolvers, JacobiOptions, JacobiResult, LgmresOptions, LgmresResult,
    MinresOptions, MinresResult, QmrOptions, QmrResult, SorOptions, SorResult,
    SparseEigComplexResult, SparseEigOptions, SparseEigResult, SparseSvdResult, SvdsOptions,
};
use crate::algorithm::iterative::{
    arnoldi_eig_impl, bicgstab_impl, cg_impl, cgs_impl, generalized_lanczos_eig_impl, gmres_impl,
    jacobi_impl, lanczos_eig_impl, lgmres_impl, minres_impl, qmr_impl, sor_impl, svds_impl,
};
use crate::error::Result;
use crate::sparse::CsrData;
use crate::tensor::Tensor;

impl IterativeSolvers<CpuRuntime> for CpuClient {
    fn gmres(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: GmresOptions,
    ) -> Result<GmresResult<CpuRuntime>> {
        gmres_impl(self, a, b, x0, options)
    }

    fn bicgstab(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: BiCgStabOptions,
    ) -> Result<BiCgStabResult<CpuRuntime>> {
        bicgstab_impl(self, a, b, x0, options)
    }

    fn cg(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: CgOptions,
    ) -> Result<CgResult<CpuRuntime>> {
        cg_impl(self, a, b, x0, options)
    }

    fn minres(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: MinresOptions,
    ) -> Result<MinresResult<CpuRuntime>> {
        minres_impl(self, a, b, x0, options)
    }

    fn cgs(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: CgsOptions,
    ) -> Result<CgsResult<CpuRuntime>> {
        cgs_impl(self, a, b, x0, options)
    }

    fn lgmres(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: LgmresOptions,
    ) -> Result<LgmresResult<CpuRuntime>> {
        lgmres_impl(self, a, b, x0, options)
    }

    fn qmr(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: QmrOptions,
    ) -> Result<QmrResult<CpuRuntime>> {
        qmr_impl(self, a, b, x0, options)
    }

    fn jacobi(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: JacobiOptions,
    ) -> Result<JacobiResult<CpuRuntime>> {
        jacobi_impl(self, a, b, x0, options)
    }

    fn sor(
        &self,
        a: &CsrData<CpuRuntime>,
        b: &Tensor<CpuRuntime>,
        x0: Option<&Tensor<CpuRuntime>>,
        options: SorOptions,
    ) -> Result<SorResult<CpuRuntime>> {
        sor_impl(self, a, b, x0, options)
    }

    fn sparse_eig_symmetric(
        &self,
        a: &CsrData<CpuRuntime>,
        k: usize,
        options: SparseEigOptions,
    ) -> Result<SparseEigResult<CpuRuntime>> {
        lanczos_eig_impl(self, a, k, options)
    }

    fn sparse_eig_generalized_symmetric(
        &self,
        k_mat: &CsrData<CpuRuntime>,
        m_mat: &CsrData<CpuRuntime>,
        k: usize,
        sigma: f64,
        options: SparseEigOptions,
    ) -> Result<SparseEigResult<CpuRuntime>> {
        generalized_lanczos_eig_impl(self, k_mat, m_mat, k, sigma, options)
    }

    fn sparse_eig(
        &self,
        a: &CsrData<CpuRuntime>,
        k: usize,
        options: SparseEigOptions,
    ) -> Result<SparseEigComplexResult<CpuRuntime>> {
        arnoldi_eig_impl(self, a, k, options)
    }

    fn svds(
        &self,
        a: &CsrData<CpuRuntime>,
        k: usize,
        options: SvdsOptions,
    ) -> Result<SparseSvdResult<CpuRuntime>> {
        svds_impl(self, a, k, options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algorithm::iterative::PreconditionerType;
    use crate::runtime::Runtime;

    fn get_client() -> CpuClient {
        let device = CpuRuntime::default_device();
        CpuRuntime::default_client(&device)
    }

    /// Create 1D Laplacian (tridiagonal) matrix:
    /// [ 2, -1,  0,  0, ...]
    /// [-1,  2, -1,  0, ...]
    /// [ 0, -1,  2, -1, ...]
    /// ...
    fn create_1d_laplacian(
        n: usize,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> CsrData<CpuRuntime> {
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        row_ptrs.push(0i64);
        for i in 0..n {
            if i > 0 {
                col_indices.push((i - 1) as i64);
                values.push(-1.0f64);
            }
            col_indices.push(i as i64);
            values.push(2.0f64);
            if i < n - 1 {
                col_indices.push((i + 1) as i64);
                values.push(-1.0f64);
            }
            row_ptrs.push(col_indices.len() as i64);
        }

        let row_ptrs_tensor =
            Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[row_ptrs.len()], device).unwrap();
        let col_indices_tensor =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let values_tensor =
            Tensor::<CpuRuntime>::from_slice(&values, &[values.len()], device).unwrap();

        CsrData::new(row_ptrs_tensor, col_indices_tensor, values_tensor, [n, n])
            .expect("CSR creation should succeed")
    }

    #[test]
    fn test_gmres_tridiagonal() {
        let client = get_client();
        let device = &client.device;

        let n = 5;
        let a = create_1d_laplacian(n, device);
        let b =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0, 0.0, 1.0], &[n], device).unwrap();

        let options = GmresOptions {
            max_iter: 100,
            restart: 10,
            rtol: 1e-10,
            atol: 1e-14,
            preconditioner: PreconditionerType::None,
            ..Default::default()
        };

        let result = client
            .gmres(&a, &b, None, options)
            .expect("GMRES should succeed");

        assert!(result.converged, "GMRES should converge");
        assert!(
            result.iterations <= 10,
            "GMRES should converge quickly on tridiagonal"
        );
        assert!(
            result.residual_norm < 1e-8,
            "Residual should be small: {}",
            result.residual_norm
        );

        let ax = a.spmv(&result.solution).expect("spmv should work");
        use crate::ops::BinaryOps;
        let residual = client.sub(&b, &ax).expect("sub should work");
        let res_data: Vec<f64> = residual.to_vec();
        let res_norm: f64 = res_data.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(res_norm < 1e-8, "Verification residual: {}", res_norm);
    }

    #[test]
    fn test_gmres_with_ilu0() {
        let client = get_client();
        let device = &client.device;

        let n = 20;
        let a = create_1d_laplacian(n, device);

        let b_data: Vec<f64> = (0..n).map(|i| (i as f64).sin()).collect();
        let b = Tensor::<CpuRuntime>::from_slice(&b_data, &[n], device).unwrap();

        let options_no_precond = GmresOptions {
            max_iter: 100,
            restart: 30,
            rtol: 1e-10,
            atol: 1e-14,
            preconditioner: PreconditionerType::None,
            ..Default::default()
        };

        let options_ilu = GmresOptions {
            max_iter: 100,
            restart: 10,
            rtol: 1e-10,
            atol: 1e-14,
            preconditioner: PreconditionerType::Ilu0,
            ..Default::default()
        };

        let result_no_precond = client
            .gmres(&a, &b, None, options_no_precond)
            .expect("GMRES should succeed");
        let result_ilu = client
            .gmres(&a, &b, None, options_ilu)
            .expect("GMRES with ILU should succeed");

        assert!(result_no_precond.converged, "GMRES should converge");
        assert!(result_ilu.converged, "GMRES+ILU should converge");

        assert!(
            result_ilu.iterations <= result_no_precond.iterations,
            "ILU should help convergence: {} vs {}",
            result_ilu.iterations,
            result_no_precond.iterations
        );
    }

    #[test]
    fn test_gmres_identity_matrix() {
        let client = get_client();
        let device = &client.device;

        let n = 5;
        let row_ptrs =
            Tensor::<CpuRuntime>::from_slice(&[0i64, 1, 2, 3, 4, 5], &[n + 1], device).unwrap();
        let col_indices =
            Tensor::<CpuRuntime>::from_slice(&[0i64, 1, 2, 3, 4], &[n], device).unwrap();
        let values = Tensor::<CpuRuntime>::from_slice(&[1.0f64; 5], &[n], device).unwrap();
        let a = CsrData::new(row_ptrs, col_indices, values, [n, n])
            .expect("CSR creation should succeed");

        let b =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0], &[n], device).unwrap();

        let options = GmresOptions::default();
        let result = client
            .gmres(&a, &b, None, options)
            .expect("GMRES should succeed");

        assert!(result.converged);
        assert_eq!(
            result.iterations, 1,
            "Identity should converge in 1 iteration"
        );

        let x_data: Vec<f64> = result.solution.to_vec();
        let b_data: Vec<f64> = b.to_vec();
        for i in 0..n {
            assert!(
                (x_data[i] - b_data[i]).abs() < 1e-10,
                "x[{}] = {} != b[{}] = {}",
                i,
                x_data[i],
                i,
                b_data[i]
            );
        }
    }

    #[test]
    fn test_bicgstab_tridiagonal() {
        let client = get_client();
        let device = &client.device;

        let n = 5;
        let a = create_1d_laplacian(n, device);
        let b =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0, 0.0, 1.0], &[n], device).unwrap();

        let options = crate::algorithm::iterative::BiCgStabOptions {
            max_iter: 100,
            rtol: 1e-10,
            atol: 1e-14,
            preconditioner: PreconditionerType::None,
        };

        let result = client
            .bicgstab(&a, &b, None, options)
            .expect("BiCGSTAB should succeed");

        assert!(result.converged, "BiCGSTAB should converge");
        assert!(
            result.residual_norm < 1e-8,
            "Residual: {}",
            result.residual_norm
        );

        let ax = a.spmv(&result.solution).expect("spmv should work");
        use crate::ops::BinaryOps;
        let residual = client.sub(&b, &ax).expect("sub should work");
        let res_data: Vec<f64> = residual.to_vec();
        let res_norm: f64 = res_data.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(res_norm < 1e-8, "Verification residual: {}", res_norm);
    }

    #[test]
    fn test_gmres_zero_rhs() {
        let client = get_client();
        let device = &client.device;

        let n = 5;
        let a = create_1d_laplacian(n, device);
        let b = Tensor::<CpuRuntime>::zeros(&[n], crate::dtype::DType::F64, device).unwrap();

        let options = GmresOptions::default();
        let result = client
            .gmres(&a, &b, None, options)
            .expect("GMRES should succeed");

        assert!(result.converged);
        assert_eq!(result.iterations, 0);

        let x_data: Vec<f64> = result.solution.to_vec();
        for (i, &xi) in x_data.iter().enumerate() {
            assert!(xi.abs() < 1e-14, "x[{}] = {} should be zero", i, xi);
        }
    }

    #[test]
    fn test_gmres_with_initial_guess() {
        let client = get_client();
        let device = &client.device;

        let n = 5;
        let a = create_1d_laplacian(n, device);
        let b =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0, 0.0, 1.0], &[n], device).unwrap();

        let result1 = client
            .gmres(&a, &b, None, GmresOptions::default())
            .expect("GMRES should succeed");
        assert!(result1.converged);

        let result2 = client
            .gmres(&a, &b, Some(&result1.solution), GmresOptions::default())
            .expect("GMRES should succeed");
        assert!(result2.converged);
        assert!(
            result2.iterations <= 1,
            "With good initial guess, should converge in 0-1 iterations"
        );
    }

    #[test]
    fn test_iterative_solvers_mixed_dtype_return_error() {
        use crate::dtype::DType;
        use crate::error::Error;

        let client = get_client();
        let device = &client.device;

        let n = 5;
        // The Laplacian holds f64 values.
        let a = create_1d_laplacian(n, device);
        let b_f32 =
            Tensor::<CpuRuntime>::from_slice(&[1.0f32, 0.0, 0.0, 0.0, 1.0], &[n], device).unwrap();
        let b_f64 =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0, 0.0, 1.0], &[n], device).unwrap();

        let expect_mismatch = |err: Option<Error>| match err {
            Some(Error::DTypeMismatch { lhs, rhs }) => {
                assert_eq!((lhs, rhs), (DType::F64, DType::F32));
            }
            other => panic!("expected DTypeMismatch, got {other:?}"),
        };

        expect_mismatch(client.cg(&a, &b_f32, None, CgOptions::default()).err());
        expect_mismatch(
            client
                .gmres(&a, &b_f64, Some(&b_f32), GmresOptions::default())
                .err(),
        );
        expect_mismatch(client.sor(&a, &b_f32, None, SorOptions::default()).err());
    }

    fn create_1d_laplacian_f32(
        n: usize,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> CsrData<CpuRuntime> {
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        row_ptrs.push(0i64);
        for i in 0..n {
            if i > 0 {
                col_indices.push((i - 1) as i64);
                values.push(-1.0f32);
            }
            col_indices.push(i as i64);
            values.push(2.0f32);
            if i < n - 1 {
                col_indices.push((i + 1) as i64);
                values.push(-1.0f32);
            }
            row_ptrs.push(col_indices.len() as i64);
        }

        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[row_ptrs.len()], device).unwrap();
        let ci =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let vv = Tensor::<CpuRuntime>::from_slice(&values, &[values.len()], device).unwrap();
        CsrData::new(rp, ci, vv, [n, n]).unwrap()
    }

    fn create_1d_consistent_mass(
        n: usize,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> CsrData<CpuRuntime> {
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        row_ptrs.push(0i64);
        for i in 0..n {
            if i > 0 {
                col_indices.push((i - 1) as i64);
                values.push(1.0f64 / 6.0);
            }
            col_indices.push(i as i64);
            values.push(4.0f64 / 6.0);
            if i < n - 1 {
                col_indices.push((i + 1) as i64);
                values.push(1.0f64 / 6.0);
            }
            row_ptrs.push(col_indices.len() as i64);
        }

        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[row_ptrs.len()], device).unwrap();
        let ci =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let vv = Tensor::<CpuRuntime>::from_slice(&values, &[values.len()], device).unwrap();
        CsrData::new(rp, ci, vv, [n, n]).unwrap()
    }

    fn create_1d_consistent_mass_f32(
        n: usize,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> CsrData<CpuRuntime> {
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        row_ptrs.push(0i64);
        for i in 0..n {
            if i > 0 {
                col_indices.push((i - 1) as i64);
                values.push(1.0f32 / 6.0);
            }
            col_indices.push(i as i64);
            values.push(4.0f32 / 6.0);
            if i < n - 1 {
                col_indices.push((i + 1) as i64);
                values.push(1.0f32 / 6.0);
            }
            row_ptrs.push(col_indices.len() as i64);
        }

        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[row_ptrs.len()], device).unwrap();
        let ci =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let vv = Tensor::<CpuRuntime>::from_slice(&values, &[values.len()], device).unwrap();
        CsrData::new(rp, ci, vv, [n, n]).unwrap()
    }

    fn create_3d_laplacian(
        nx: usize,
        ny: usize,
        nz: usize,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> CsrData<CpuRuntime> {
        let n = nx * ny * nz;
        let idx = |x: usize, y: usize, z: usize| (z * ny + y) * nx + x;
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();

        row_ptrs.push(0i64);
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let row = idx(x, y, z);
                    let mut cols = Vec::with_capacity(7);
                    if z > 0 {
                        cols.push((idx(x, y, z - 1), -1.0f64));
                    }
                    if y > 0 {
                        cols.push((idx(x, y - 1, z), -1.0f64));
                    }
                    if x > 0 {
                        cols.push((idx(x - 1, y, z), -1.0f64));
                    }
                    cols.push((row, 6.0f64));
                    if x + 1 < nx {
                        cols.push((idx(x + 1, y, z), -1.0f64));
                    }
                    if y + 1 < ny {
                        cols.push((idx(x, y + 1, z), -1.0f64));
                    }
                    if z + 1 < nz {
                        cols.push((idx(x, y, z + 1), -1.0f64));
                    }
                    cols.sort_by_key(|&(c, _)| c);
                    for (c, v) in cols {
                        col_indices.push(c as i64);
                        values.push(v);
                    }
                    row_ptrs.push(col_indices.len() as i64);
                }
            }
        }

        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[row_ptrs.len()], device).unwrap();
        let ci =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let vv = Tensor::<CpuRuntime>::from_slice(&values, &[values.len()], device).unwrap();
        CsrData::new(rp, ci, vv, [n, n]).unwrap()
    }

    fn create_scaled_identity(
        n: usize,
        scale: f64,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> CsrData<CpuRuntime> {
        let row_ptrs: Vec<i64> = (0..=n as i64).collect();
        let col_indices: Vec<i64> = (0..n as i64).collect();
        let values = vec![scale; n];
        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[n + 1], device).unwrap();
        let ci = Tensor::<CpuRuntime>::from_slice(&col_indices, &[n], device).unwrap();
        let vv = Tensor::<CpuRuntime>::from_slice(&values, &[n], device).unwrap();
        CsrData::new(rp, ci, vv, [n, n]).unwrap()
    }

    #[test]
    fn test_cg_all_preconditioners_f64() {
        let client = get_client();
        let device = &client.device;

        let n = 32;
        let a = create_1d_laplacian(n, device);
        let b_vals: Vec<f64> = (0..n).map(|i| ((i + 1) as f64).sin()).collect();
        let b = Tensor::<CpuRuntime>::from_slice(&b_vals, &[n], device).unwrap();

        let preconditioners = [
            PreconditionerType::Jacobi,
            PreconditionerType::Chebyshev,
            PreconditionerType::Ic0,
            PreconditionerType::Amg,
        ];

        for precond in preconditioners {
            let result = client
                .cg(
                    &a,
                    &b,
                    None,
                    CgOptions {
                        max_iter: 500,
                        rtol: 1e-10,
                        atol: 1e-12,
                        preconditioner: precond,
                    },
                )
                .unwrap_or_else(|e| panic!("CG with {precond:?} failed: {e}"));

            assert!(
                result.converged,
                "CG with {precond:?} did not converge (res={})",
                result.residual_norm
            );
            assert!(
                result.residual_norm < 1e-8,
                "CG with {precond:?} residual {} >= 1e-8",
                result.residual_norm
            );
        }
    }

    #[test]
    fn test_cg_all_preconditioners_f32() {
        let client = get_client();
        let device = &client.device;

        let n = 16;
        let a = create_1d_laplacian_f32(n, device);
        let b_vals: Vec<f32> = (0..n).map(|i| 0.01f32 * ((i + 1) as f32).sin()).collect();
        let b = Tensor::<CpuRuntime>::from_slice(&b_vals, &[n], device).unwrap();

        let preconditioners = [
            PreconditionerType::Jacobi,
            PreconditionerType::Chebyshev,
            PreconditionerType::Ic0,
            PreconditionerType::Amg,
        ];

        for precond in preconditioners {
            let result = client
                .cg(
                    &a,
                    &b,
                    None,
                    CgOptions {
                        max_iter: 500,
                        rtol: 1e-7,
                        atol: 1e-9,
                        preconditioner: precond,
                    },
                )
                .unwrap_or_else(|e| panic!("F32 CG with {precond:?} failed: {e}"));

            assert!(
                result.converged,
                "F32 CG with {precond:?} did not converge (res={})",
                result.residual_norm
            );
            assert!(
                result.residual_norm < 1e-8,
                "F32 CG with {precond:?} residual {} >= 1e-8",
                result.residual_norm
            );
        }
    }

    #[test]
    fn test_sparse_eig_symmetric_f64_and_f32() {
        use crate::algorithm::iterative::WhichEigenvalues;
        use crate::dtype::DType;

        let client = get_client();
        let device = &client.device;

        let n = 12;
        let expected_max = 2.0 - 2.0 * (std::f64::consts::PI * (n as f64) / (n + 1) as f64).cos();

        let a_f64 = create_1d_laplacian(n, device);
        let res_f64 = client
            .sparse_eig_symmetric(
                &a_f64,
                2,
                SparseEigOptions {
                    which: WhichEigenvalues::LargestMagnitude,
                    tol: 1e-10,
                    ..Default::default()
                },
            )
            .expect("F64 sparse_eig_symmetric failed");
        assert!(res_f64.converged);
        assert_eq!(res_f64.eigenvalues.dtype(), DType::F64);
        assert_eq!(res_f64.eigenvectors.dtype(), DType::F64);
        let eigs_f64: Vec<f64> = res_f64.eigenvalues.to_vec();
        assert!(
            (eigs_f64[0] - expected_max).abs() < 1e-6,
            "F64 max eig {} vs exact {}",
            eigs_f64[0],
            expected_max
        );

        let a_f32 = create_1d_laplacian_f32(n, device);
        let res_f32 = client
            .sparse_eig_symmetric(
                &a_f32,
                2,
                SparseEigOptions {
                    which: WhichEigenvalues::LargestMagnitude,
                    tol: 1e-5,
                    ..Default::default()
                },
            )
            .expect("F32 sparse_eig_symmetric failed");
        assert!(res_f32.converged);
        assert_eq!(res_f32.eigenvalues.dtype(), DType::F32);
        assert_eq!(res_f32.eigenvectors.dtype(), DType::F32);
        let eigs_f32: Vec<f32> = res_f32.eigenvalues.to_vec();
        assert!(
            ((eigs_f32[0] as f64) - expected_max).abs() < 1e-4,
            "F32 max eig {} vs exact {}",
            eigs_f32[0],
            expected_max
        );
    }

    #[test]
    fn test_sparse_eig_generalized_symmetric_1d_f64() {
        use crate::algorithm::iterative::WhichEigenvalues;

        let client = get_client();
        let device = &client.device;

        let n = 20;
        let k_mat = create_1d_laplacian(n, device);
        let m_mat = create_1d_consistent_mass(n, device);

        let k = 4;
        let res = client
            .sparse_eig_generalized_symmetric(
                &k_mat,
                &m_mat,
                k,
                0.0,
                SparseEigOptions {
                    which: WhichEigenvalues::SmallestReal,
                    tol: 1e-10,
                    ..Default::default()
                },
            )
            .expect("Generalized 1D F64 Lanczos failed");

        assert!(res.converged, "Generalized 1D F64 Lanczos did not converge");
        let eigs: Vec<f64> = res.eigenvalues.to_vec();
        let evecs: Vec<f64> = res.eigenvectors.to_vec();

        for j in 0..k {
            let theta = std::f64::consts::PI * ((j + 1) as f64) / ((n + 1) as f64);
            let exact = 6.0 * (1.0 - theta.cos()) / (2.0 + theta.cos());
            assert!(
                (eigs[j] - exact).abs() < 1e-6,
                "Mode {j}: got {}, exact {exact}, err={:.3e}",
                eigs[j],
                (eigs[j] - exact).abs()
            );

            // Check generalized eigenpair residual: ||K v - lambda M v||
            let col: Vec<f64> = (0..n).map(|r| evecs[r * k + j]).collect();
            let v = Tensor::<CpuRuntime>::from_slice(&col, &[n], device).unwrap();
            let kv: Vec<f64> = k_mat.spmv(&v).unwrap().to_vec();
            let mv: Vec<f64> = m_mat.spmv(&v).unwrap().to_vec();
            let res_norm: f64 = kv
                .iter()
                .zip(mv.iter())
                .map(|(a, b)| (a - eigs[j] * b).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                res_norm < 1e-6,
                "Mode {j} eigenpair residual {res_norm:.3e} >= 1e-6"
            );
        }
    }

    #[test]
    fn test_sparse_eig_generalized_symmetric_1d_f32() {
        use crate::algorithm::iterative::WhichEigenvalues;
        use crate::dtype::DType;

        let client = get_client();
        let device = &client.device;

        let n = 15;
        let k_mat = create_1d_laplacian_f32(n, device);
        let m_mat = create_1d_consistent_mass_f32(n, device);

        let k = 3;
        let res = client
            .sparse_eig_generalized_symmetric(
                &k_mat,
                &m_mat,
                k,
                0.0,
                SparseEigOptions {
                    which: WhichEigenvalues::SmallestReal,
                    tol: 1e-5,
                    ..Default::default()
                },
            )
            .expect("Generalized 1D F32 Lanczos failed");

        assert!(res.converged, "Generalized 1D F32 Lanczos did not converge");
        assert_eq!(res.eigenvalues.dtype(), DType::F32);
        assert_eq!(res.eigenvectors.dtype(), DType::F32);
        let eigs: Vec<f32> = res.eigenvalues.to_vec();

        for (j, &eig) in eigs.iter().enumerate().take(k) {
            let theta = std::f64::consts::PI * ((j + 1) as f64) / ((n + 1) as f64);
            let exact = 6.0 * (1.0 - theta.cos()) / (2.0 + theta.cos());
            assert!(
                ((eig as f64) - exact).abs() < 1e-4,
                "F32 mode {j}: got {eig}, exact {exact}, err={:.3e}",
                ((eig as f64) - exact).abs()
            );
        }
    }

    #[test]
    fn test_sparse_eig_generalized_symmetric_3d_and_shift_f64() {
        use crate::algorithm::iterative::WhichEigenvalues;

        let client = get_client();
        let device = &client.device;

        let (nx, ny, nz) = (3, 4, 5);
        let n = nx * ny * nz;
        let rho = 2.5;
        let k_mat = create_3d_laplacian(nx, ny, nz, device);
        let m_mat = create_scaled_identity(n, rho, device);

        let mut exact_all = Vec::with_capacity(n);
        for p in 1..=nx {
            let lp = 2.0 - 2.0 * (std::f64::consts::PI * p as f64 / (nx + 1) as f64).cos();
            for q in 1..=ny {
                let lq = 2.0 - 2.0 * (std::f64::consts::PI * q as f64 / (ny + 1) as f64).cos();
                for r in 1..=nz {
                    let lr = 2.0 - 2.0 * (std::f64::consts::PI * r as f64 / (nz + 1) as f64).cos();
                    exact_all.push((lp + lq + lr) / rho);
                }
            }
        }
        exact_all.sort_by(|a, b| a.total_cmp(b));

        // 1) Smallest 4 modes via sigma = 0.0 (distinct eigenvalues on 3x4x5 grid)
        let k = 4;
        let res = client
            .sparse_eig_generalized_symmetric(
                &k_mat,
                &m_mat,
                k,
                0.0,
                SparseEigOptions {
                    which: WhichEigenvalues::SmallestReal,
                    tol: 1e-10,
                    ..Default::default()
                },
            )
            .expect("Generalized 3D F64 Lanczos failed");
        assert!(res.converged);
        let eigs: Vec<f64> = res.eigenvalues.to_vec();
        for j in 0..k {
            assert!(
                (eigs[j] - exact_all[j]).abs() < 1e-6,
                "3D mode {j}: got {}, exact {}",
                eigs[j],
                exact_all[j]
            );
        }

        // 2) Interior shift sigma > lambda_1 (indefinite K - sigma M)
        let sigma = 0.9 * exact_all[4] + 0.1 * exact_all[3];
        let res_shift = client
            .sparse_eig_generalized_symmetric(
                &k_mat,
                &m_mat,
                2,
                sigma,
                SparseEigOptions {
                    which: WhichEigenvalues::ClosestTo(sigma),
                    tol: 1e-9,
                    ..Default::default()
                },
            )
            .expect("Generalized 3D shifted Lanczos failed");
        assert!(res_shift.converged);
        let shifted_eigs: Vec<f64> = res_shift.eigenvalues.to_vec();
        let mut by_dist = exact_all.clone();
        by_dist.sort_by(|a, b| (a - sigma).abs().total_cmp(&(b - sigma).abs()));
        assert!(
            (shifted_eigs[0] - by_dist[0]).abs() < 1e-6,
            "Shifted mode 0: got {}, exact {}",
            shifted_eigs[0],
            by_dist[0]
        );
    }
}
