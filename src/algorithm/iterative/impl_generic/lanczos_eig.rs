//! Generic Lanczos eigensolver for large sparse symmetric matrices
//!
//! Implicitly Restarted Lanczos Method (IRLM) with thick restart.
//! Computes a few eigenvalues/eigenvectors of:
//! - Standard symmetric problem: `A x = lambda x`
//! - Generalized symmetric shift-invert problem: `K x = lambda M x`
//!   via `(K - sigma M)^{-1} M x = mu x` with `lambda = sigma + 1 / mu`.

use crate::algorithm::sparse_linalg::{IluOptions, SparseLinAlgAlgorithms};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::{BinaryOps, LinalgOps, MatmulOps, ReduceOps, ScalarOps, ShapeOps, UnaryOps};
use crate::runtime::Runtime;
use crate::sparse::{CsrData, SparseOps};
use crate::tensor::Tensor;

use super::super::helpers::{
    BREAKDOWN_TOL, INVARIANT_SUBSPACE_TOL, REORTH_TOL, accumulate_basis_combination,
    ic0_with_manteuffel_shift, vector_dot, vector_norm,
};
use super::super::types::{
    GmresOptions, PreconditionerType, SparseEigOptions, SparseEigResult, WhichEigenvalues,
};
use super::dense_eig::{select_eigenvalues, symmetric_dense_eig};
use super::gmres::gmres_impl;

/// Generic Lanczos eigensolver implementation
///
/// Uses thick-restart Lanczos to find k eigenvalues of a symmetric matrix.
///
/// Algorithm:
/// 1. Build Lanczos basis V and tridiagonal T via 3-term recurrence
/// 2. Compute eigenvalues of T (small dense problem)
/// 3. Check convergence of Ritz values
/// 4. If not converged, do implicit restart (thick restart) and repeat
pub fn lanczos_eig_impl<R, C>(
    client: &C,
    a: &CsrData<R>,
    k: usize,
    options: SparseEigOptions,
) -> Result<SparseEigResult<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: SparseLinAlgAlgorithms<R>
        + SparseOps<R>
        + BinaryOps<R>
        + UnaryOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + LinalgOps<R>,
{
    let [nrows, ncols] = a.shape;
    if nrows != ncols {
        return Err(Error::ShapeMismatch {
            expected: vec![nrows, nrows],
            got: vec![nrows, ncols],
        });
    }
    let n = nrows;

    if k == 0 || k > n {
        return Err(Error::Internal(format!(
            "k must be in [1, n], got k={k}, n={n}"
        )));
    }

    let device = a.values().device();
    let dtype = a.values().dtype();

    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "lanczos_eig",
        });
    }

    // Clamp convergence tolerance to achievable F32 precision when F32 is used.
    let eff_tol = if dtype == DType::F32 {
        options.tol.max(1e-5)
    } else {
        options.tol
    };

    // Krylov dimension
    let ncv = options.ncv.unwrap_or_else(|| (2 * k + 8).min(n));
    let ncv = ncv.max(k + 1).min(n);

    // Deterministic non-symmetric unit starting vector so symmetric and
    // antisymmetric modes both have nonzero initial overlap.
    let v0_raw = deterministic_start_vector::<R>(n, 0, dtype, device)?;
    let v0_norm = vector_norm(client, &v0_raw)?;
    let mut v_curr = client.mul_scalar(&v0_raw, 1.0 / v0_norm)?;

    let mut v_basis: Vec<Tensor<R>> = Vec::with_capacity(ncv);
    let mut h_mat: Vec<Vec<f64>> = Vec::new();
    let mut restart_couplings: Vec<f64> = Vec::new();

    for restart_iter in 0..options.max_iter {
        let start_j = v_basis.len();
        let mut last_beta = 0.0_f64;

        for j in start_j..ncv {
            v_basis.push(v_curr.clone());

            for row in &mut h_mat {
                row.push(0.0);
            }
            h_mat.push(vec![0.0; j + 1]);

            if j == start_j && !restart_couplings.is_empty() {
                for (i, &r_i) in restart_couplings.iter().enumerate() {
                    h_mat[i][j] = r_i;
                    h_mat[j][i] = r_i;
                }
            } else if j > start_j {
                h_mat[j - 1][j] = last_beta;
                h_mat[j][j - 1] = last_beta;
            }

            let av = a.spmv(&v_curr)?;
            let alpha_j = vector_dot(client, &v_curr, &av)?;
            h_mat[j][j] = alpha_j;

            // Double classical Gram-Schmidt reorthogonalization against all basis vectors.
            let mut w = av;
            for _ in 0..2 {
                for vi in v_basis.iter() {
                    let h = vector_dot(client, vi, &w)?;
                    if h.abs() > REORTH_TOL {
                        let vi_s = client.mul_scalar(vi, h)?;
                        w = client.sub(&w, &vi_s)?;
                    }
                }
            }

            let beta_j = vector_norm(client, &w)?;

            if beta_j < INVARIANT_SUBSPACE_TOL {
                last_beta = 0.0;
                break;
            }

            last_beta = beta_j;
            v_curr = client.mul_scalar(&w, 1.0 / beta_j)?;
        }

        let m = v_basis.len();
        if m == 0 {
            return Err(Error::Internal("Lanczos produced no vectors".to_string()));
        }

        // Solve projected symmetric eigenvalue problem (small dense, CPU-side)
        let (eig_vals, eig_vecs) = symmetric_dense_eig(h_mat.clone());
        let indices = select_eigenvalues(&eig_vals, k.min(m), &options.which);

        let mut nconv = 0;
        for &idx in &indices {
            let scale = eig_vals[idx].abs().max(1.0);
            let error = (last_beta * eig_vecs[idx][m - 1]).abs();
            if error < eff_tol * scale {
                nconv += 1;
            }
        }

        if nconv >= k || m >= n {
            // Converged — compute Ritz vectors entirely on device
            let k_actual = k.min(indices.len());
            let mut eigenvalue_data = Vec::with_capacity(k_actual);
            let mut ritz_vectors: Vec<Tensor<R>> = Vec::with_capacity(k_actual);

            for &idx in indices.iter().take(k_actual) {
                eigenvalue_data.push(eig_vals[idx]);
                let ritz = accumulate_basis_combination(
                    client,
                    &v_basis[..m],
                    &eig_vecs[idx],
                    n,
                    dtype,
                    device,
                )?;
                ritz_vectors.push(ritz);
            }

            let eigenvalues =
                tensor_from_f64_slice::<R>(&eigenvalue_data, &[k_actual], dtype, device)?;
            let eigenvectors =
                assemble_column_matrix::<R>(&ritz_vectors, n, k_actual, dtype, device)?;

            return Ok(SparseEigResult {
                eigenvalues,
                eigenvectors,
                iterations: restart_iter + 1,
                converged: nconv >= k,
                nconv,
            });
        }

        // Exact Wu-Simon thick restart: keep k wanted Ritz vectors and arrowhead couplings
        let k_keep = k.min(indices.len());
        let mut new_basis: Vec<Tensor<R>> = Vec::with_capacity(ncv);
        let mut new_h = vec![vec![0.0_f64; k_keep]; k_keep];
        let mut new_couplings = Vec::with_capacity(k_keep);

        for (new_i, &idx) in indices.iter().take(k_keep).enumerate() {
            let ritz = accumulate_basis_combination(
                client,
                &v_basis[..m],
                &eig_vecs[idx],
                n,
                dtype,
                device,
            )?;
            new_h[new_i][new_i] = eig_vals[idx];
            new_couplings.push(last_beta * eig_vecs[idx][m - 1]);
            new_basis.push(ritz);
        }

        v_basis = new_basis;
        h_mat = new_h;
        restart_couplings = new_couplings;
    }

    Err(Error::Internal(format!(
        "Lanczos eigensolver did not converge after {} restart cycles",
        options.max_iter
    )))
}

/// Precomputed inner solver state for shift-invert `(K - sigma M) w = rhs`.
enum ShiftInvertInnerSolver<R: Runtime> {
    /// SPD path: IC(0)-preconditioned CG reusing a single factorization.
    Ic0Cg {
        l: Box<CsrData<R>>,
        lt: Box<CsrData<R>>,
    },
    /// General symmetric (possibly indefinite) path: GMRES with ILU(0) or unpreconditioned.
    Gmres { precond: PreconditionerType },
}

/// Solve `(K - sigma M) w = rhs` using the precomputed inner solver.
fn solve_shifted_system<R, C>(
    client: &C,
    a_sigma: &CsrData<R>,
    rhs: &Tensor<R>,
    solver: &ShiftInvertInnerSolver<R>,
    inner_rtol: f64,
    inner_atol: f64,
    max_iter: usize,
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
    let n = a_sigma.shape[0];

    if let ShiftInvertInnerSolver::Ic0Cg { l, lt } = solver
        && let Some(sol) = ic0_cg_solve(
            client, a_sigma, l, lt, rhs, inner_rtol, inner_atol, max_iter,
        )?
    {
        return Ok(sol);
    }

    let precond = match solver {
        ShiftInvertInnerSolver::Gmres { precond } => *precond,
        ShiftInvertInnerSolver::Ic0Cg { .. } => {
            if client.ilu0(a_sigma, IluOptions::default()).is_ok() {
                PreconditionerType::Ilu0
            } else {
                PreconditionerType::None
            }
        }
    };

    let res = gmres_impl(
        client,
        a_sigma,
        rhs,
        None,
        GmresOptions {
            max_iter,
            restart: n.clamp(1, 50),
            rtol: inner_rtol,
            atol: inner_atol,
            preconditioner: precond,
            ..Default::default()
        },
    )?;

    if res.converged {
        return Ok(res.solution);
    }

    // Retry unpreconditioned GMRES if ILU(0) stagnated on an indefinite shift.
    if precond != PreconditionerType::None {
        let fallback = gmres_impl(
            client,
            a_sigma,
            rhs,
            Some(&res.solution),
            GmresOptions {
                max_iter,
                restart: n.clamp(1, 50),
                rtol: inner_rtol,
                atol: inner_atol,
                preconditioner: PreconditionerType::None,
                ..Default::default()
            },
        )?;
        if fallback.converged {
            return Ok(fallback.solution);
        }
    }

    Err(Error::Internal(format!(
        "Shift-invert inner sparse solve failed to converge (residual={:.3e})",
        res.residual_norm
    )))
}

/// Preconditioned CG inner solve reusing a precomputed IC(0) factor `L` and `L^T`.
///
/// Returns `Ok(Some(x))` on convergence, or `Ok(None)` if breakdown or non-SPD
/// curvature (`p^T A p <= 0`) is encountered so the caller can fall back to GMRES.
#[allow(clippy::too_many_arguments)]
fn ic0_cg_solve<R, C>(
    client: &C,
    a: &CsrData<R>,
    l: &CsrData<R>,
    lt: &CsrData<R>,
    b: &Tensor<R>,
    rtol: f64,
    atol: f64,
    max_iter: usize,
) -> Result<Option<Tensor<R>>>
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
    let n = a.shape[0];
    let dtype = b.dtype();
    let device = b.device();

    let mut x = Tensor::<R>::zeros(&[n], dtype, device)?;
    let b_norm = vector_norm(client, b)?;
    if b_norm < atol {
        return Ok(Some(x));
    }

    let mut r = b.clone();
    let y = client.sparse_solve_triangular(l, &r, true, false)?;
    let mut z = client.sparse_solve_triangular(lt, &y, false, false)?;
    let mut p = z.clone();
    let mut rz = vector_dot(client, &r, &z)?;

    for _ in 0..max_iter {
        let ap = a.spmv(&p)?;
        let p_ap = vector_dot(client, &p, &ap)?;
        if p_ap <= BREAKDOWN_TOL {
            return Ok(None);
        }
        let alpha = rz / p_ap;

        let p_scaled = client.mul_scalar(&p, alpha)?;
        x = client.add(&x, &p_scaled)?;

        let ap_scaled = client.mul_scalar(&ap, alpha)?;
        r = client.sub(&r, &ap_scaled)?;

        let res_norm = vector_norm(client, &r)?;
        if res_norm < atol || res_norm / b_norm < rtol {
            return Ok(Some(x));
        }

        let y = client.sparse_solve_triangular(l, &r, true, false)?;
        z = client.sparse_solve_triangular(lt, &y, false, false)?;
        let rz_new = vector_dot(client, &r, &z)?;
        if rz.abs() < BREAKDOWN_TOL {
            return Ok(None);
        }
        let beta = rz_new / rz;
        let p_scaled = client.mul_scalar(&p, beta)?;
        p = client.add(&z, &p_scaled)?;
        rz = rz_new;
    }

    Ok(None)
}

/// Build the shifted sparse matrix `A_sigma = K - sigma * M`.
fn form_shifted_matrix<R, C>(
    client: &C,
    k_mat: &CsrData<R>,
    m_mat: &CsrData<R>,
    sigma: f64,
) -> Result<CsrData<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: ScalarOps<R>,
{
    if sigma == 0.0 {
        return Ok(k_mat.clone());
    }
    let scaled_vals = client.mul_scalar(m_mat.values(), sigma)?;
    let sigma_m = CsrData::new(
        m_mat.row_ptrs().clone(),
        m_mat.col_indices().clone(),
        scaled_vals,
        m_mat.shape,
    )?;
    k_mat.sub(&sigma_m)
}

/// Deterministic non-symmetric starting vector with nonzero overlap on all modes.
fn deterministic_start_vector<R: Runtime<DType = DType>>(
    n: usize,
    seed: usize,
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let vals: Vec<f64> = (0..n)
        .map(|i| {
            let t = ((i + 1 + seed * 17) as f64) * 0.618_033_988_749_895;
            t.fract() + 0.5
        })
        .collect();
    tensor_from_f64_slice::<R>(&vals, &[n], dtype, device)
}

/// Generic generalized shift-invert sparse symmetric eigensolver (M-orthogonal Lanczos).
///
/// Solves `K x = lambda M x` where `K` is symmetric and `M` is symmetric positive
/// definite (SPD), using the shift-invert spectral transformation:
/// `(K - sigma M)^{-1} M x = mu x`, `lambda = sigma + 1 / mu`.
///
/// The operator `S = (K - sigma M)^{-1} M` is self-adjoint in the M-inner product
/// `<u, v>_M = u^T M v`. Inner linear systems `(K - sigma M) w = M v` are solved
/// entirely in sparse format without dense conversion.
pub fn generalized_lanczos_eig_impl<R, C>(
    client: &C,
    k_mat: &CsrData<R>,
    m_mat: &CsrData<R>,
    k: usize,
    sigma: f64,
    options: SparseEigOptions,
) -> Result<SparseEigResult<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: SparseLinAlgAlgorithms<R>
        + SparseOps<R>
        + BinaryOps<R>
        + UnaryOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
        + LinalgOps<R>
        + MatmulOps<R>
        + ShapeOps<R>,
{
    let [k_rows, k_cols] = k_mat.shape;
    if k_rows != k_cols {
        return Err(Error::ShapeMismatch {
            expected: vec![k_rows, k_rows],
            got: vec![k_rows, k_cols],
        });
    }
    let n = k_rows;
    if m_mat.shape != [n, n] {
        return Err(Error::ShapeMismatch {
            expected: vec![n, n],
            got: vec![m_mat.shape[0], m_mat.shape[1]],
        });
    }
    if k == 0 || k > n {
        return Err(Error::Internal(format!(
            "k must be in [1, n], got k={k}, n={n}"
        )));
    }

    if sigma == 0.0
        && matches!(options.which, WhichEigenvalues::SmallestReal)
        && n >= 1024
        && k <= 32
    {
        return super::lobpcg::lobpcg_generalized_symmetric_impl(client, k_mat, m_mat, k, options);
    }

    let dtype = k_mat.values().dtype();
    if m_mat.values().dtype() != dtype {
        return Err(Error::DTypeMismatch {
            lhs: dtype,
            rhs: m_mat.values().dtype(),
        });
    }
    if !matches!(dtype, DType::F32 | DType::F64) {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_eig_generalized_symmetric",
        });
    }
    let device = k_mat.values().device();

    let eff_tol = if dtype == DType::F32 {
        options.tol.max(1e-5)
    } else {
        options.tol
    };
    let (inner_rtol, inner_atol) = if dtype == DType::F32 {
        ((eff_tol * 0.1).clamp(1e-6, 1e-5), 1e-7)
    } else {
        ((eff_tol * 1e-2).clamp(1e-12, 1e-9), 1e-15)
    };
    let inner_max_iter = (n * 4).max(200);

    // Form A_sigma = K - sigma * M and set up inner sparse solver once.
    let a_sigma = form_shifted_matrix(client, k_mat, m_mat, sigma)?;
    let inner_solver = if let Ok(ic) = ic0_with_manteuffel_shift(client, &a_sigma) {
        let lt = ic.l.transpose().to_csr()?;
        ShiftInvertInnerSolver::Ic0Cg {
            l: Box::new(ic.l),
            lt: Box::new(lt),
        }
    } else if client.ilu0(&a_sigma, IluOptions::default()).is_ok() {
        ShiftInvertInnerSolver::Gmres {
            precond: PreconditionerType::Ilu0,
        }
    } else {
        ShiftInvertInnerSolver::Gmres {
            precond: PreconditionerType::None,
        }
    };

    let ncv = options.ncv.unwrap_or_else(|| (2 * k + 8).min(n));
    let ncv = ncv.max(k + 1).min(n);

    // Initial M-unit starting vector.
    let v0_raw = deterministic_start_vector::<R>(n, 0, dtype, device)?;
    let mv0_raw = m_mat.spmv(&v0_raw)?;
    let m_norm_sq = vector_dot(client, &v0_raw, &mv0_raw)?;
    if !m_norm_sq.is_finite() || m_norm_sq <= 0.0 {
        return Err(Error::Internal(
            "Mass matrix M must be symmetric positive definite".to_string(),
        ));
    }
    let inv_m_norm = 1.0 / m_norm_sq.sqrt();
    let mut v_curr = client.mul_scalar(&v0_raw, inv_m_norm)?;
    let mut mv_curr = client.mul_scalar(&mv0_raw, inv_m_norm)?;

    let mut v_basis: Vec<Tensor<R>> = Vec::with_capacity(ncv);
    let mut mv_basis: Vec<Tensor<R>> = Vec::with_capacity(ncv);
    // Projected symmetric matrix H of size m x m (handles both tridiagonal and thick-restart arrowhead).
    let mut h_mat: Vec<Vec<f64>> = Vec::new();
    let mut restart_couplings: Vec<f64> = Vec::new();
    let mut seed_counter: usize = 1;

    for restart_iter in 0..options.max_iter {
        let start_j = v_basis.len();
        let mut last_beta = 0.0_f64;

        for j in start_j..ncv {
            v_basis.push(v_curr.clone());
            mv_basis.push(mv_curr.clone());

            // Expand H to (j + 1) x (j + 1).
            for row in &mut h_mat {
                row.push(0.0);
            }
            h_mat.push(vec![0.0; j + 1]);

            if j == start_j && !restart_couplings.is_empty() {
                for (i, &r_i) in restart_couplings.iter().enumerate() {
                    h_mat[i][j] = r_i;
                    h_mat[j][i] = r_i;
                }
            } else if j > start_j {
                h_mat[j - 1][j] = last_beta;
                h_mat[j][j - 1] = last_beta;
            }

            // w = (K - sigma M)^{-1} (M v_j)
            let mut w = solve_shifted_system(
                client,
                &a_sigma,
                &mv_curr,
                &inner_solver,
                inner_rtol,
                inner_atol,
                inner_max_iter,
            )?;

            // alpha_j = <v_j, w>_M = (M v_j)^T w
            let alpha_j = vector_dot(client, &mv_curr, &w)?;
            h_mat[j][j] = alpha_j;

            // Double M-reorthogonalization (DGKS) against all basis vectors.
            for _ in 0..2 {
                for i in 0..v_basis.len() {
                    let proj = vector_dot(client, &mv_basis[i], &w)?;
                    if proj.abs() > REORTH_TOL {
                        let vi_s = client.mul_scalar(&v_basis[i], proj)?;
                        w = client.sub(&w, &vi_s)?;
                    }
                }
            }

            let mw = m_mat.spmv(&w)?;
            let beta_sq = vector_dot(client, &w, &mw)?;
            let beta_j = if beta_sq > 0.0 { beta_sq.sqrt() } else { 0.0 };

            if beta_j < INVARIANT_SUBSPACE_TOL {
                last_beta = 0.0;
                // If invariant subspace is smaller than k, inject a fresh M-orthogonal vector.
                if j + 1 < k && j + 1 < n {
                    let mut injected = false;
                    for _ in 0..n {
                        let mut cand =
                            deterministic_start_vector::<R>(n, seed_counter, dtype, device)?;
                        seed_counter += 1;
                        for _ in 0..2 {
                            for i in 0..v_basis.len() {
                                let proj = vector_dot(client, &mv_basis[i], &cand)?;
                                if proj.abs() > REORTH_TOL {
                                    let vi_s = client.mul_scalar(&v_basis[i], proj)?;
                                    cand = client.sub(&cand, &vi_s)?;
                                }
                            }
                        }
                        let m_cand = m_mat.spmv(&cand)?;
                        let cand_norm_sq = vector_dot(client, &cand, &m_cand)?;
                        if cand_norm_sq > INVARIANT_SUBSPACE_TOL * INVARIANT_SUBSPACE_TOL {
                            let inv_n = 1.0 / cand_norm_sq.sqrt();
                            v_curr = client.mul_scalar(&cand, inv_n)?;
                            mv_curr = client.mul_scalar(&m_cand, inv_n)?;
                            injected = true;
                            break;
                        }
                    }
                    if !injected {
                        break;
                    }
                } else {
                    break;
                }
            } else {
                last_beta = beta_j;
                let inv_beta = 1.0 / beta_j;
                v_curr = client.mul_scalar(&w, inv_beta)?;
                mv_curr = client.mul_scalar(&mw, inv_beta)?;
            }
        }

        let m = v_basis.len();
        if m == 0 {
            return Err(Error::Internal(
                "Generalized Lanczos produced no vectors".to_string(),
            ));
        }

        let (mu_vals, eig_vecs) = symmetric_dense_eig(h_mat.clone());
        // Largest |mu| corresponds to eigenvalues lambda = sigma + 1/mu closest to sigma.
        let indices = select_eigenvalues(&mu_vals, k.min(m), &WhichEigenvalues::LargestMagnitude);

        let mut nconv = 0;
        for &idx in &indices {
            let scale = mu_vals[idx].abs().max(1.0);
            let error = (last_beta * eig_vecs[idx][m - 1]).abs();
            if error < eff_tol * scale {
                nconv += 1;
            }
        }

        if nconv >= k || m >= n {
            let k_actual = k.min(indices.len());
            let mut pairs: Vec<(f64, Tensor<R>)> = Vec::with_capacity(k_actual);

            for &idx in indices.iter().take(k_actual) {
                let mu = mu_vals[idx];
                if mu.abs() < BREAKDOWN_TOL {
                    return Err(Error::Internal(
                        "Zero shift-invert eigenvalue encountered (M may be singular)".to_string(),
                    ));
                }
                let lambda = sigma + 1.0 / mu;
                let ritz = accumulate_basis_combination(
                    client,
                    &v_basis[..m],
                    &eig_vecs[idx],
                    n,
                    dtype,
                    device,
                )?;
                pairs.push((lambda, ritz));
            }

            sort_generalized_eigenpairs(&mut pairs, sigma, &options.which);

            let eigenvalue_data: Vec<f64> = pairs.iter().map(|(ev, _)| *ev).collect();
            let ritz_vectors: Vec<Tensor<R>> = pairs.into_iter().map(|(_, v)| v).collect();

            let eigenvalues =
                tensor_from_f64_slice::<R>(&eigenvalue_data, &[k_actual], dtype, device)?;
            let eigenvectors =
                assemble_column_matrix::<R>(&ritz_vectors, n, k_actual, dtype, device)?;

            return Ok(SparseEigResult {
                eigenvalues,
                eigenvectors,
                iterations: restart_iter + 1,
                converged: nconv >= k,
                nconv,
            });
        }

        // Exact Wu-Simon thick restart: keep top k_keep Ritz vectors and their arrowhead couplings.
        let k_keep = k.min(indices.len());
        let mut new_basis: Vec<Tensor<R>> = Vec::with_capacity(ncv);
        let mut new_mv_basis: Vec<Tensor<R>> = Vec::with_capacity(ncv);
        let mut new_h = vec![vec![0.0_f64; k_keep]; k_keep];
        let mut new_couplings = Vec::with_capacity(k_keep);

        for (new_i, &idx) in indices.iter().take(k_keep).enumerate() {
            let ritz = accumulate_basis_combination(
                client,
                &v_basis[..m],
                &eig_vecs[idx],
                n,
                dtype,
                device,
            )?;
            let m_ritz = accumulate_basis_combination(
                client,
                &mv_basis[..m],
                &eig_vecs[idx],
                n,
                dtype,
                device,
            )?;
            new_h[new_i][new_i] = mu_vals[idx];
            new_couplings.push(last_beta * eig_vecs[idx][m - 1]);
            new_basis.push(ritz);
            new_mv_basis.push(m_ritz);
        }

        v_basis = new_basis;
        mv_basis = new_mv_basis;
        h_mat = new_h;
        restart_couplings = new_couplings;
    }

    Err(Error::Internal(format!(
        "Generalized Lanczos eigensolver did not converge after {} restart cycles",
        options.max_iter
    )))
}

/// Sort converged generalized eigenpairs according to `which`.
fn sort_generalized_eigenpairs<R: Runtime>(
    pairs: &mut [(f64, Tensor<R>)],
    sigma: f64,
    which: &WhichEigenvalues,
) {
    match which {
        WhichEigenvalues::SmallestReal => {
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        }
        WhichEigenvalues::LargestReal => {
            pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        }
        WhichEigenvalues::SmallestMagnitude => {
            pairs.sort_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
        }
        WhichEigenvalues::ClosestTo(target) => {
            pairs.sort_by(|a, b| (a.0 - target).abs().total_cmp(&(b.0 - target).abs()));
        }
        WhichEigenvalues::LargestMagnitude => {
            // Shift-invert convention: largest |mu| = closest to sigma.
            pairs.sort_by(|a, b| (a.0 - sigma).abs().total_cmp(&(b.0 - sigma).abs()));
        }
    }
}

/// Create a tensor from `f64` host data in the target floating-point dtype (`F32` or `F64`).
fn tensor_from_f64_slice<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    match dtype {
        DType::F64 => Tensor::<R>::from_slice(data, shape, device),
        DType::F32 => {
            let data_f32: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Tensor::<R>::from_slice(&data_f32, shape, device)
        }
        other => Err(Error::UnsupportedDType {
            dtype: other,
            op: "lanczos_eig",
        }),
    }
}

/// Assemble k column vectors of length n into a row-major `[n, k]` tensor.
///
/// Each column vector is transferred once from device to host, then the
/// complete matrix is transferred back in the requested `dtype`.
/// Element `(row, col)` is placed at `flat[row * k + col]`.
fn assemble_column_matrix<R: Runtime<DType = DType>>(
    columns: &[Tensor<R>],
    n: usize,
    k: usize,
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    match dtype {
        DType::F64 => {
            let mut flat = vec![0.0_f64; n * k];
            for (col, tensor) in columns.iter().enumerate() {
                let col_data: Vec<f64> = tensor.to_vec();
                for (row, &val) in col_data.iter().enumerate() {
                    flat[row * k + col] = val;
                }
            }
            Tensor::<R>::from_slice(&flat, &[n, k], device)
        }
        DType::F32 => {
            let mut flat = vec![0.0_f32; n * k];
            for (col, tensor) in columns.iter().enumerate() {
                let col_data: Vec<f32> = tensor.to_vec();
                for (row, &val) in col_data.iter().enumerate() {
                    flat[row * k + col] = val;
                }
            }
            Tensor::<R>::from_slice(&flat, &[n, k], device)
        }
        other => Err(Error::UnsupportedDType {
            dtype: other,
            op: "lanczos_eig",
        }),
    }
}
