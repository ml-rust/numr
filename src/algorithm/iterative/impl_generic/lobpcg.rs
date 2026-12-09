//! Generic LOBPCG (Locally Optimal Block Preconditioned Conjugate Gradient) eigensolver
//! for large sparse generalized symmetric positive-definite eigenproblems.
//!
//! Solves `K x = lambda M x` for the `k` smallest eigenvalues and `M`-orthonormal
//! eigenvectors (`X^T M X = I`, `X^T K X = diag(lambda)`) where both `K` and `M`
//! are symmetric positive definite (SPD).
//!
//! Algorithm: Knyazev (2001) LOBPCG with Hetmaniuk-Lehoucq (2006) / Duersch et al. (2018)
//! SVQB-stabilized orthogonalization, soft locking of converged modes, and Jacobi diagonal
//! preconditioning (`T = diag(K)^{-1}`).

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::ops::{BinaryOps, MatmulOps, ReduceOps, ScalarOps, ShapeOps, UnaryOps};
use crate::runtime::Runtime;
use crate::sparse::{CsrData, SparseOps};
use crate::tensor::Tensor;

use super::super::types::{SparseEigOptions, SparseEigResult, WhichEigenvalues};
use super::dense_eig::{select_eigenvalues, symmetric_dense_eig};

/// Refresh `KX = K * X` and `MX = M * X` every N iterations to prevent floating-point drift.
const REFRESH_INTERVAL: usize = 25;

/// Generic LOBPCG eigensolver for large sparse generalized SPD eigenproblems `K x = lambda M x`.
///
/// Computes the `k` smallest eigenvalues and `M`-orthonormal eigenvectors (`X^T M X = I`).
/// Uses 2 guard vectors (`m_blk = min(k + 2, n)`), Jacobi diagonal preconditioning,
/// soft locking of converged columns, and SVQB-stabilized `M`-orthonormalization so that
/// every iteration performs at most two `SpMM` calls (`M * W_active` and `K * W_active`).
pub fn lobpcg_generalized_symmetric_impl<R, C>(
    client: &C,
    k_mat: &CsrData<R>,
    m_mat: &CsrData<R>,
    k: usize,
    options: SparseEigOptions,
) -> Result<SparseEigResult<R>>
where
    R: Runtime<DType = DType>,
    R::Client: SparseOps<R>,
    C: SparseOps<R>
        + BinaryOps<R>
        + UnaryOps<R>
        + ReduceOps<R>
        + ScalarOps<R>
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
            op: "lobpcg_generalized_symmetric",
        });
    }
    let device = k_mat.values().device();

    let eff_tol = if dtype == DType::F32 {
        options.tol.max(1e-5)
    } else {
        options.tol
    };
    let drop_tol = if dtype == DType::F32 { 1e-6 } else { 1e-12 };
    let max_iter = if options.max_iter <= 200 {
        options.max_iter.max(2000)
    } else {
        options.max_iter
    };

    // Working block size with 2 guard vectors to accelerate k-th mode and resolve doublets.
    let mut m_blk = (k + 2).min(n);

    // Precompute Jacobi diagonal preconditioner: inv_diag_k[i] = 1 / max(K[i, i], 1e-30).
    let k_diag = k_mat.diagonal_with_client(client)?;
    let k_diag_host = tensor_to_f64_vec(&k_diag)?;
    let inv_diag_host: Vec<f64> = k_diag_host.iter().map(|&d| 1.0 / d.max(1e-30)).collect();
    let inv_diag_k_col = tensor_from_f64_slice::<R>(&inv_diag_host, &[n, 1], dtype, device)?;

    // Deterministic, symmetry-breaking initial block X ([n, m_blk]).
    let x_init = build_initial_block::<R>(n, m_blk, dtype, device)?;
    let mx_init = m_mat.spmm(&x_init)?;
    let (mut x, mut mx, _) = match svqb_m_orthonormalize(client, &x_init, &mx_init, None, drop_tol)?
    {
        Some((xo, mxo, _, needs_reorth)) => {
            if needs_reorth {
                match svqb_m_orthonormalize(client, &xo, &mxo, None, drop_tol)? {
                    Some((xo2, mxo2, _, _)) => (xo2, mxo2, ()),
                    None => (xo, mxo, ()),
                }
            } else {
                (xo, mxo, ())
            }
        }
        None => {
            return Err(Error::Internal(
                "Mass matrix M must be symmetric positive definite (initial block has zero M-norm)"
                    .to_string(),
            ));
        }
    };
    m_blk = x.shape()[1];
    if m_blk < k {
        return Err(Error::Internal(format!(
            "Initial M-orthonormal block has rank {m_blk} < requested k={k}"
        )));
    }
    let mut kx = k_mat.spmm(&x)?;

    // Initial Rayleigh-Ritz projection on X so columns are ordered by ascending eigenvalue.
    let mut lambdas = rayleigh_ritz_in_place(client, &mut x, &mut kx, &mut mx)?;

    // Previous search direction block (P, KP, MP), each [n, m_blk].
    let mut p_state: Option<(Tensor<R>, Tensor<R>, Tensor<R>)> = None;

    let mut iterations = 0usize;
    let mut nconv = 0usize;

    for iter in 0..max_iter {
        iterations = iter + 1;

        // 1. Compute residuals R = KX - MX * diag(lambda) and relative residual norms.
        let lambda_row = tensor_from_f64_slice::<R>(&lambdas, &[1, m_blk], dtype, device)?;
        let mx_scaled = client.mul(&mx, &lambda_row)?;
        let r_all = client.sub(&kx, &mx_scaled)?;

        let r_norms = column_l2_norms(client, &r_all)?;
        let kx_norms = column_l2_norms(client, &kx)?;
        let mx_norms = column_l2_norms(client, &mx)?;

        let mut active: Vec<usize> = Vec::with_capacity(m_blk);
        nconv = 0;
        for j in 0..m_blk {
            let denom = (kx_norms[j] + lambdas[j].abs() * mx_norms[j]).max(1e-30);
            let rel_res = r_norms[j] / denom;
            if rel_res <= eff_tol {
                if j < k {
                    nconv += 1;
                }
            } else {
                active.push(j);
            }
        }

        if nconv >= k || active.is_empty() {
            break;
        }

        // 2. Precondition active residuals: W = inv_diag_k * R_active.
        let r_active = select_columns(client, &r_all, &active)?;
        let mut w = client.mul(&inv_diag_k_col, &r_active)?;

        // 3. Orthogonalize W against X in M-inner product (2 passes, DGKS), then M-orthonormalize.
        m_orthogonalize_against_x_only(client, &mut w, &x, &mx, 2)?;
        let mw_raw = m_mat.spmm(&w)?;

        let w_block: Option<(Tensor<R>, Tensor<R>, Tensor<R>)> =
            if let Some((mut w_o, mut mw_o, _, needs_reorth)) =
                svqb_m_orthonormalize(client, &w, &mw_raw, None, drop_tol)?
            {
                if needs_reorth {
                    // Re-orthogonalize (W, MW) against (X, MX) without extra SpMM, then re-orthonormalize.
                    m_orthogonalize_pair(client, &mut w_o, &mut mw_o, None, &x, &mx, None, 1)?;
                    if let Some((w_o2, mw_o2, _, _)) =
                        svqb_m_orthonormalize(client, &w_o, &mw_o, None, drop_tol)?
                    {
                        w_o = w_o2;
                        mw_o = mw_o2;
                    }
                }
                let kw_o = k_mat.spmm(&w_o)?;
                Some((w_o, kw_o, mw_o))
            } else {
                None
            };

        // 4. Orthogonalize P_active against [X, W] in M-inner product (NO extra SpMM!).
        let p_block: Option<(Tensor<R>, Tensor<R>, Tensor<R>)> =
            if let Some((ref p_all, ref kp_all, ref mp_all)) = p_state {
                let mut p_act = select_columns(client, p_all, &active)?;
                let mut kp_act = select_columns(client, kp_all, &active)?;
                let mut mp_act = select_columns(client, mp_all, &active)?;

                for _ in 0..2 {
                    m_orthogonalize_pair(
                        client,
                        &mut p_act,
                        &mut mp_act,
                        Some(&mut kp_act),
                        &x,
                        &mx,
                        Some(&kx),
                        1,
                    )?;
                    if let Some((ref w_o, ref kw_o, ref mw_o)) = w_block {
                        m_orthogonalize_pair(
                            client,
                            &mut p_act,
                            &mut mp_act,
                            Some(&mut kp_act),
                            w_o,
                            mw_o,
                            Some(kw_o),
                            1,
                        )?;
                    }
                }

                if let Some((mut p_o, mut mp_o, Some(mut kp_o), needs_reorth)) =
                    svqb_m_orthonormalize(client, &p_act, &mp_act, Some(&kp_act), drop_tol)?
                {
                    if needs_reorth {
                        m_orthogonalize_pair(
                            client,
                            &mut p_o,
                            &mut mp_o,
                            Some(&mut kp_o),
                            &x,
                            &mx,
                            Some(&kx),
                            1,
                        )?;
                        if let Some((ref w_o, ref kw_o, ref mw_o)) = w_block {
                            m_orthogonalize_pair(
                                client,
                                &mut p_o,
                                &mut mp_o,
                                Some(&mut kp_o),
                                w_o,
                                mw_o,
                                Some(kw_o),
                                1,
                            )?;
                        }
                        if let Some((p_o2, mp_o2, Some(kp_o2), _)) =
                            svqb_m_orthonormalize(client, &p_o, &mp_o, Some(&kp_o), drop_tol)?
                        {
                            p_o = p_o2;
                            mp_o = mp_o2;
                            kp_o = kp_o2;
                        }
                    }
                    Some((p_o, kp_o, mp_o))
                } else {
                    None
                }
            } else {
                None
            };

        let r_w = w_block.as_ref().map_or(0, |(w_o, _, _)| w_o.shape()[1]);
        let r_p = p_block.as_ref().map_or(0, |(p_o, _, _)| p_o.shape()[1]);
        if r_w == 0 && r_p == 0 {
            // Invariant subspace reached.
            break;
        }

        // 5. Form M-orthonormal subspace S = [X, W, P] and solve standard symmetric H_S c = lambda c.
        let (s, ks, ms) = concat_subspace(client, &x, &kx, &mx, &w_block, &p_block)?;
        let s_cols = s.shape()[1];
        let mut h_s = gram_matrix(client, &s, &ks)?;
        symmetrize_in_place(&mut h_s);

        let (evals, evecs) = symmetric_dense_eig(h_s);
        let indices = select_eigenvalues(&evals, m_blk, &WhichEigenvalues::SmallestReal);

        // Build C ([s_cols, m_blk]) and C_wp ([r_w + r_p, m_blk]).
        let mut c_full_data = vec![0.0_f64; s_cols * m_blk];
        let wp_rows = r_w + r_p;
        let mut c_wp_data = vec![0.0_f64; wp_rows * m_blk];
        lambdas.clear();
        for (col, &idx) in indices.iter().enumerate() {
            lambdas.push(evals[idx]);
            let v = &evecs[idx];
            for row in 0..s_cols {
                c_full_data[row * m_blk + col] = v[row];
            }
            for row in 0..wp_rows {
                c_wp_data[row * m_blk + col] = v[m_blk + row];
            }
        }

        let c_full = tensor_from_f64_slice::<R>(&c_full_data, &[s_cols, m_blk], dtype, device)?;
        x = client.matmul(&s, &c_full)?;
        kx = client.matmul(&ks, &c_full)?;
        mx = client.matmul(&ms, &c_full)?;

        // 6. Update P = [W, P_prev] * C_wp (zero extra SpMMs).
        let (wp, kwp, mwp) = concat_wp(client, &w_block, &p_block)?;
        let c_wp = tensor_from_f64_slice::<R>(&c_wp_data, &[wp_rows, m_blk], dtype, device)?;
        let p_new = client.matmul(&wp, &c_wp)?;
        let kp_new = client.matmul(&kwp, &c_wp)?;
        let mp_new = client.matmul(&mwp, &c_wp)?;
        p_state = Some((p_new, kp_new, mp_new));

        // 7. Periodic refresh every 25 iterations to eliminate floating-point drift.
        if (iter + 1) % REFRESH_INTERVAL == 0 {
            kx = k_mat.spmm(&x)?;
            mx = m_mat.spmm(&x)?;
            if let Some((xo, mxo, Some(kxo), _)) =
                svqb_m_orthonormalize(client, &x, &mx, Some(&kx), drop_tol)?
                && xo.shape()[1] == m_blk
            {
                x = xo;
                mx = mxo;
                kx = kxo;
            }
            lambdas = rayleigh_ritz_in_place(client, &mut x, &mut kx, &mut mx)?;

            if let Some((p_cur, _, _)) = p_state.take() {
                let kp_ref = k_mat.spmm(&p_cur)?;
                let mp_ref = m_mat.spmm(&p_cur)?;
                p_state = Some((p_cur, kp_ref, mp_ref));
            }
        }
    }

    let eigenvalues = tensor_from_f64_slice::<R>(&lambdas[..k], &[k], dtype, device)?;
    let eigenvectors = x.narrow(1, 0, k)?.contiguous()?;

    Ok(SparseEigResult {
        eigenvalues,
        eigenvectors,
        iterations,
        converged: nconv >= k,
        nconv,
    })
}

/// Deterministic, symmetry-breaking initial block `[n, m_blk]` with well-spread sinusoidal
/// and quasi-random Weyl components so both symmetric and antisymmetric (doublet) modes
/// have strong initial overlap.
fn build_initial_block<R: Runtime<DType = DType>>(
    n: usize,
    m_blk: usize,
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    let mut data = vec![0.0_f64; n * m_blk];
    let inv_n1 = std::f64::consts::PI / (n as f64 + 1.0);
    for i in 0..n {
        let pos = i as f64 + 0.5;
        for j in 0..m_blk {
            let phase = pos * ((j + 1) as f64) * inv_n1;
            let hash = (((i + 1) * (j + 1) + j * 131 + i * 7) as f64 * 0.618_033_988_749_895)
                .fract()
                - 0.5;
            data[i * m_blk + j] = phase.sin() + 0.35 * hash;
        }
    }
    tensor_from_f64_slice::<R>(&data, &[n, m_blk], dtype, device)
}

/// Compute Rayleigh-Ritz projection within the M-orthonormal block `(X, KX, MX)` and
/// reorder columns by ascending eigenvalue. Returns the sorted Ritz values.
fn rayleigh_ritz_in_place<R, C>(
    client: &C,
    x: &mut Tensor<R>,
    kx: &mut Tensor<R>,
    mx: &mut Tensor<R>,
) -> Result<Vec<f64>>
where
    R: Runtime<DType = DType>,
    C: MatmulOps<R>,
{
    let m_blk = x.shape()[1];
    let dtype = x.dtype();
    let device = x.device();

    let mut h = gram_matrix(client, x, kx)?;
    symmetrize_in_place(&mut h);
    let (evals, evecs) = symmetric_dense_eig(h);
    let indices = select_eigenvalues(&evals, m_blk, &WhichEigenvalues::SmallestReal);

    let mut c_data = vec![0.0_f64; m_blk * m_blk];
    let mut sorted_evals = Vec::with_capacity(m_blk);
    for (col, &idx) in indices.iter().enumerate() {
        sorted_evals.push(evals[idx]);
        for row in 0..m_blk {
            c_data[row * m_blk + col] = evecs[idx][row];
        }
    }
    let c = tensor_from_f64_slice::<R>(&c_data, &[m_blk, m_blk], dtype, device)?;
    *x = client.matmul(x, &c)?;
    *kx = client.matmul(kx, &c)?;
    *mx = client.matmul(mx, &c)?;
    Ok(sorted_evals)
}

/// SVQB M-orthonormalization of `(V, MV, optional KV)`.
///
/// Forms `G = V^T MV`, diagonally equilibrates `G` to unit diagonal (handling wide column
/// norm ranges), eigendecomposes `G_scaled`, drops directions with
/// `sigma <= drop_tol * max_sigma`, and applies the transform `T` to `V`, `MV`, and `KV`.
///
/// Returns `Ok(None)` if no direction survives, or `Ok(Some((V_orth, MV_orth, KV_orth, needs_reorth)))`.
#[allow(clippy::type_complexity)]
fn svqb_m_orthonormalize<R, C>(
    client: &C,
    v: &Tensor<R>,
    mv: &Tensor<R>,
    kv_opt: Option<&Tensor<R>>,
    drop_tol: f64,
) -> Result<Option<(Tensor<R>, Tensor<R>, Option<Tensor<R>>, bool)>>
where
    R: Runtime<DType = DType>,
    C: MatmulOps<R>,
{
    let c = v.shape()[1];
    if c == 0 {
        return Ok(None);
    }
    let dtype = v.dtype();
    let device = v.device();

    let g = gram_matrix(client, v, mv)?;
    let mut surviving = Vec::with_capacity(c);
    let mut inv_sqrt = Vec::with_capacity(c);
    for (j, row) in g.iter().enumerate() {
        let diag = row[j];
        if diag.is_finite() && diag > 1e-30 {
            surviving.push(j);
            inv_sqrt.push(1.0 / diag.sqrt());
        }
    }

    let m = surviving.len();
    if m == 0 {
        return Ok(None);
    }

    let mut g_scaled = vec![vec![0.0_f64; m]; m];
    for a in 0..m {
        let ja = surviving[a];
        g_scaled[a][a] = 1.0;
        for b in (a + 1)..m {
            let jb = surviving[b];
            let sym = 0.5 * (g[ja][jb] + g[jb][ja]) * inv_sqrt[a] * inv_sqrt[b];
            g_scaled[a][b] = sym;
            g_scaled[b][a] = sym;
        }
    }

    let (evals, evecs) = symmetric_dense_eig(g_scaled);
    let max_eval = evals.iter().copied().fold(0.0_f64, f64::max);
    if !max_eval.is_finite() || max_eval <= 0.0 {
        return Ok(None);
    }

    let thresh = drop_tol * max_eval;
    let mut kept: Vec<usize> = Vec::with_capacity(m);
    let mut min_kept = f64::INFINITY;
    for (l, &ev) in evals.iter().enumerate() {
        if ev > thresh {
            kept.push(l);
            if ev < min_kept {
                min_kept = ev;
            }
        }
    }

    let r = kept.len();
    if r == 0 {
        return Ok(None);
    }

    let mut t_data = vec![0.0_f64; c * r];
    for (col_idx, &l) in kept.iter().enumerate() {
        let inv_s = 1.0 / evals[l].sqrt();
        let vec_l = &evecs[l];
        for (a, &ja) in surviving.iter().enumerate() {
            t_data[ja * r + col_idx] = inv_sqrt[a] * vec_l[a] * inv_s;
        }
    }

    let t_mat = tensor_from_f64_slice::<R>(&t_data, &[c, r], dtype, device)?;
    let v_new = client.matmul(v, &t_mat)?;
    let mv_new = client.matmul(mv, &t_mat)?;
    let kv_new = match kv_opt {
        Some(kv) => Some(client.matmul(kv, &t_mat)?),
        None => None,
    };
    let needs_reorth = min_kept < 1e-4 * max_eval;

    Ok(Some((v_new, mv_new, kv_new, needs_reorth)))
}

/// Orthogonalize `V` against `X` in the `M`-inner product (`V <- V - X (MX^T V)`)
/// without updating `MV` or `KV`.
fn m_orthogonalize_against_x_only<R, C>(
    client: &C,
    v: &mut Tensor<R>,
    x: &Tensor<R>,
    mx: &Tensor<R>,
    passes: usize,
) -> Result<()>
where
    R: Runtime<DType = DType>,
    C: MatmulOps<R> + BinaryOps<R>,
{
    let mx_t = mx.transpose(0, 1)?;
    for _ in 0..passes {
        let c = client.matmul(&mx_t, v)?;
        let proj = client.matmul(x, &c)?;
        *v = client.sub(v, &proj)?;
    }
    Ok(())
}

/// Orthogonalize `(V, MV, optional KV)` against M-orthonormal `(B, MB, optional KB)`
/// in the `M`-inner product (`V <- V - B C`, `MV <- MV - MB C`, `KV <- KV - KB C`
/// with `C = MB^T V`).
#[allow(clippy::too_many_arguments)]
fn m_orthogonalize_pair<R, C>(
    client: &C,
    v: &mut Tensor<R>,
    mv: &mut Tensor<R>,
    mut kv: Option<&mut Tensor<R>>,
    basis: &Tensor<R>,
    m_basis: &Tensor<R>,
    k_basis: Option<&Tensor<R>>,
    passes: usize,
) -> Result<()>
where
    R: Runtime<DType = DType>,
    C: MatmulOps<R> + BinaryOps<R>,
{
    let mb_t = m_basis.transpose(0, 1)?;
    for _ in 0..passes {
        let c = client.matmul(&mb_t, v)?;
        let proj_v = client.matmul(basis, &c)?;
        *v = client.sub(v, &proj_v)?;
        let proj_mv = client.matmul(m_basis, &c)?;
        *mv = client.sub(mv, &proj_mv)?;
        if let (Some(kv_ref), Some(kb)) = (kv.as_deref_mut(), k_basis) {
            let proj_kv = client.matmul(kb, &c)?;
            *kv_ref = client.sub(kv_ref, &proj_kv)?;
        }
    }
    Ok(())
}

/// Compute small dense Gram matrix `G = A^T B` (`[c1, c2]`) on device and return on host.
fn gram_matrix<R, C>(client: &C, a: &Tensor<R>, b: &Tensor<R>) -> Result<Vec<Vec<f64>>>
where
    R: Runtime<DType = DType>,
    C: MatmulOps<R>,
{
    let c1 = a.shape()[1];
    let c2 = b.shape()[1];
    let a_t = a.transpose(0, 1)?;
    let g_tensor = client.matmul(&a_t, b)?;
    let flat = tensor_to_f64_vec(&g_tensor)?;
    let mut out = vec![vec![0.0_f64; c2]; c1];
    for i in 0..c1 {
        let row_start = i * c2;
        out[i].copy_from_slice(&flat[row_start..row_start + c2]);
    }
    Ok(out)
}

/// Symmetrize a small square host matrix in place: `A <- 0.5 * (A + A^T)`.
fn symmetrize_in_place(a: &mut [Vec<f64>]) {
    let n = a.len();
    for i in 0..n {
        for j in (i + 1)..n {
            let avg = 0.5 * (a[i][j] + a[j][i]);
            a[i][j] = avg;
            a[j][i] = avg;
        }
    }
}

/// Compute L2 norm of each column of `[n, cols]` on device, returning `Vec<f64>` of length `cols`.
fn column_l2_norms<R, C>(client: &C, a: &Tensor<R>) -> Result<Vec<f64>>
where
    R: Runtime<DType = DType>,
    C: BinaryOps<R> + ReduceOps<R> + UnaryOps<R>,
{
    let sq = client.mul(a, a)?;
    let sum_sq = client.sum(&sq, &[0], false)?;
    let norms = client.sqrt(&sum_sq)?;
    tensor_to_f64_vec(&norms)
}

/// Select columns `cols` from `[n, m]` into a contiguous `[n, cols.len()]` tensor.
fn select_columns<R, C>(client: &C, a: &Tensor<R>, cols: &[usize]) -> Result<Tensor<R>>
where
    R: Runtime<DType = DType>,
    C: ShapeOps<R>,
{
    let total_cols = a.shape()[1];
    if cols.len() == total_cols && cols.iter().enumerate().all(|(i, &c)| i == c) {
        return Ok(a.clone());
    }
    let mut slices = Vec::with_capacity(cols.len());
    for &c in cols {
        slices.push(a.narrow(1, c, 1)?);
    }
    let refs: Vec<&Tensor<R>> = slices.iter().collect();
    client.cat(&refs, 1)
}

/// Concatenate `[X, W?, P?]` along dimension 1 along with their `K` and `M` images.
#[allow(clippy::type_complexity)]
fn concat_subspace<R, C>(
    client: &C,
    x: &Tensor<R>,
    kx: &Tensor<R>,
    mx: &Tensor<R>,
    w_block: &Option<(Tensor<R>, Tensor<R>, Tensor<R>)>,
    p_block: &Option<(Tensor<R>, Tensor<R>, Tensor<R>)>,
) -> Result<(Tensor<R>, Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: ShapeOps<R>,
{
    let mut s_parts = Vec::with_capacity(3);
    let mut ks_parts = Vec::with_capacity(3);
    let mut ms_parts = Vec::with_capacity(3);
    s_parts.push(x);
    ks_parts.push(kx);
    ms_parts.push(mx);
    if let Some((w, kw, mw)) = w_block {
        s_parts.push(w);
        ks_parts.push(kw);
        ms_parts.push(mw);
    }
    if let Some((p, kp, mp)) = p_block {
        s_parts.push(p);
        ks_parts.push(kp);
        ms_parts.push(mp);
    }
    Ok((
        client.cat(&s_parts, 1)?,
        client.cat(&ks_parts, 1)?,
        client.cat(&ms_parts, 1)?,
    ))
}

/// Concatenate `[W?, P?]` along dimension 1 along with their `K` and `M` images.
#[allow(clippy::type_complexity)]
fn concat_wp<R, C>(
    client: &C,
    w_block: &Option<(Tensor<R>, Tensor<R>, Tensor<R>)>,
    p_block: &Option<(Tensor<R>, Tensor<R>, Tensor<R>)>,
) -> Result<(Tensor<R>, Tensor<R>, Tensor<R>)>
where
    R: Runtime<DType = DType>,
    C: ShapeOps<R>,
{
    match (w_block, p_block) {
        (Some((w, kw, mw)), Some((p, kp, mp))) => Ok((
            client.cat(&[w, p], 1)?,
            client.cat(&[kw, kp], 1)?,
            client.cat(&[mw, mp], 1)?,
        )),
        (Some((w, kw, mw)), None) => Ok((w.clone(), kw.clone(), mw.clone())),
        (None, Some((p, kp, mp))) => Ok((p.clone(), kp.clone(), mp.clone())),
        (None, None) => Err(Error::Internal(
            "LOBPCG concat_wp called with empty W and P blocks".to_string(),
        )),
    }
}

/// Convert a small tensor (`F32` or `F64`) to a host `Vec<f64>`.
fn tensor_to_f64_vec<R: Runtime<DType = DType>>(t: &Tensor<R>) -> Result<Vec<f64>> {
    match t.dtype() {
        DType::F64 => Ok(t.to_vec::<f64>()),
        DType::F32 => Ok(t.to_vec::<f32>().into_iter().map(|v| v as f64).collect()),
        other => Err(Error::UnsupportedDType {
            dtype: other,
            op: "lobpcg_generalized_symmetric",
        }),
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
            op: "lobpcg_generalized_symmetric",
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::cpu::CpuRuntime;

    fn build_1d_laplacian_and_mass(
        n: usize,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> (CsrData<CpuRuntime>, CsrData<CpuRuntime>) {
        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut k_vals = Vec::new();
        let mut m_vals = Vec::new();

        row_ptrs.push(0i64);
        for i in 0..n {
            if i > 0 {
                col_indices.push((i - 1) as i64);
                k_vals.push(-1.0_f64);
                m_vals.push(1.0_f64 / 6.0);
            }
            col_indices.push(i as i64);
            k_vals.push(2.0_f64);
            m_vals.push(4.0_f64 / 6.0);
            if i + 1 < n {
                col_indices.push((i + 1) as i64);
                k_vals.push(-1.0_f64);
                m_vals.push(1.0_f64 / 6.0);
            }
            row_ptrs.push(col_indices.len() as i64);
        }

        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[n + 1], device).unwrap();
        let ci =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let kv = Tensor::<CpuRuntime>::from_slice(&k_vals, &[k_vals.len()], device).unwrap();
        let mv = Tensor::<CpuRuntime>::from_slice(&m_vals, &[m_vals.len()], device).unwrap();

        let k_csr = CsrData::new(rp.clone(), ci.clone(), kv, [n, n]).unwrap();
        let m_csr = CsrData::new(rp, ci, mv, [n, n]).unwrap();
        (k_csr, m_csr)
    }

    fn build_2d_square_membrane(
        m_side: usize,
        mass_scale: f64,
        device: &<CpuRuntime as Runtime>::Device,
    ) -> (CsrData<CpuRuntime>, CsrData<CpuRuntime>) {
        let n = m_side * m_side;
        let idx = |x: usize, y: usize| y * m_side + x;

        let mut row_ptrs = Vec::with_capacity(n + 1);
        let mut col_indices = Vec::new();
        let mut k_vals = Vec::new();
        row_ptrs.push(0i64);

        for y in 0..m_side {
            for x in 0..m_side {
                let row = idx(x, y);
                let mut entries = Vec::with_capacity(5);
                if y > 0 {
                    entries.push((idx(x, y - 1), -1.0_f64));
                }
                if x > 0 {
                    entries.push((idx(x - 1, y), -1.0_f64));
                }
                entries.push((row, 4.0_f64));
                if x + 1 < m_side {
                    entries.push((idx(x + 1, y), -1.0_f64));
                }
                if y + 1 < m_side {
                    entries.push((idx(x, y + 1), -1.0_f64));
                }
                entries.sort_by_key(|&(c, _)| c);
                for (c, v) in entries {
                    col_indices.push(c as i64);
                    k_vals.push(v);
                }
                row_ptrs.push(col_indices.len() as i64);
            }
        }

        let rp = Tensor::<CpuRuntime>::from_slice(&row_ptrs, &[n + 1], device).unwrap();
        let ci =
            Tensor::<CpuRuntime>::from_slice(&col_indices, &[col_indices.len()], device).unwrap();
        let kv = Tensor::<CpuRuntime>::from_slice(&k_vals, &[k_vals.len()], device).unwrap();
        let k_csr = CsrData::new(rp, ci, kv, [n, n]).unwrap();

        let m_rp_vec: Vec<i64> = (0..=n as i64).collect();
        let m_ci_vec: Vec<i64> = (0..n as i64).collect();
        let m_vals_vec = vec![mass_scale; n];
        let m_rp = Tensor::<CpuRuntime>::from_slice(&m_rp_vec, &[n + 1], device).unwrap();
        let m_ci = Tensor::<CpuRuntime>::from_slice(&m_ci_vec, &[n], device).unwrap();
        let m_vals = Tensor::<CpuRuntime>::from_slice(&m_vals_vec, &[n], device).unwrap();
        let m_csr = CsrData::new(m_rp, m_ci, m_vals, [n, n]).unwrap();

        (k_csr, m_csr)
    }

    #[test]
    fn test_lobpcg_1d_generalized_laplacian_n200_k6() {
        let device = CpuRuntime::default_device();
        let client = CpuRuntime::default_client(&device);

        let n = 200;
        let k = 6;
        let (k_mat, m_mat) = build_1d_laplacian_and_mass(n, &device);

        let res = lobpcg_generalized_symmetric_impl(
            &client,
            &k_mat,
            &m_mat,
            k,
            SparseEigOptions {
                which: WhichEigenvalues::SmallestReal,
                tol: 1e-9,
                max_iter: 2000,
                ncv: None,
            },
        )
        .expect("LOBPCG 1D generalized Laplacian failed");

        assert!(
            res.converged,
            "LOBPCG did not converge (nconv={}, iters={})",
            res.nconv, res.iterations
        );
        assert_eq!(res.eigenvalues.shape(), &[k]);
        assert_eq!(res.eigenvectors.shape(), &[n, k]);

        let eigs: Vec<f64> = res.eigenvalues.to_vec();
        for j in 0..k {
            let theta = std::f64::consts::PI * ((j + 1) as f64) / ((n + 1) as f64);
            let exact = 6.0 * (1.0 - theta.cos()) / (2.0 + theta.cos());
            let err = (eigs[j] - exact).abs();
            assert!(
                err < 1e-6,
                "Mode {j}: got {:.12}, exact {:.12}, err={:.3e}",
                eigs[j],
                exact,
                err
            );
        }

        // Check M-orthonormality: X^T M X = I_k
        let mx = m_mat.spmm(&res.eigenvectors).unwrap();
        let gram = gram_matrix(&client, &res.eigenvectors, &mx).unwrap();
        for i in 0..k {
            for j in 0..k {
                let expected = if i == j { 1.0 } else { 0.0 };
                let diff = (gram[i][j] - expected).abs();
                assert!(
                    diff < 1e-6,
                    "X^T M X[{i},{j}] = {:.3e}, expected {expected}",
                    gram[i][j]
                );
            }
        }
    }

    #[test]
    fn test_lobpcg_2d_square_membrane_degenerate_doublets() {
        let device = CpuRuntime::default_device();
        let client = CpuRuntime::default_client(&device);

        let m_side = 15;
        let n = m_side * m_side;
        let k = 6;
        let mass_scale = 2.5;
        let (k_mat, m_mat) = build_2d_square_membrane(m_side, mass_scale, &device);

        let res = lobpcg_generalized_symmetric_impl(
            &client,
            &k_mat,
            &m_mat,
            k,
            SparseEigOptions {
                which: WhichEigenvalues::SmallestReal,
                tol: 1e-9,
                max_iter: 2000,
                ncv: None,
            },
        )
        .expect("LOBPCG 2D square membrane failed");

        assert!(
            res.converged,
            "LOBPCG 2D membrane did not converge (nconv={}, iters={})",
            res.nconv, res.iterations
        );

        // Exact eigenvalues of 2D m x m Laplacian scaled by 1 / mass_scale.
        let mut exact_all = Vec::with_capacity(n);
        for p in 1..=m_side {
            let mu_p = 2.0 - 2.0 * (std::f64::consts::PI * p as f64 / (m_side + 1) as f64).cos();
            for q in 1..=m_side {
                let mu_q =
                    2.0 - 2.0 * (std::f64::consts::PI * q as f64 / (m_side + 1) as f64).cos();
                exact_all.push((mu_p + mu_q) / mass_scale);
            }
        }
        exact_all.sort_by(|a, b| a.total_cmp(b));

        // Sanity check that modes (1,2)/(2,1) and (1,3)/(3,1) are exact degenerate doublets.
        assert!((exact_all[1] - exact_all[2]).abs() < 1e-14);
        assert!((exact_all[4] - exact_all[5]).abs() < 1e-14);

        let eigs: Vec<f64> = res.eigenvalues.to_vec();
        for j in 0..k {
            let err = (eigs[j] - exact_all[j]).abs();
            assert!(
                err < 1e-6,
                "2D Mode {j}: got {:.12}, exact {:.12}, err={:.3e}",
                eigs[j],
                exact_all[j],
                err
            );
        }

        // Verify both degenerate doublets are recovered and M-orthonormal.
        assert!(
            (eigs[1] - eigs[2]).abs() < 1e-6,
            "First doublet split too large: {:.3e}",
            (eigs[1] - eigs[2]).abs()
        );
        assert!(
            (eigs[4] - eigs[5]).abs() < 1e-6,
            "Second doublet split too large: {:.3e}",
            (eigs[4] - eigs[5]).abs()
        );

        let mx = m_mat.spmm(&res.eigenvectors).unwrap();
        let gram = gram_matrix(&client, &res.eigenvectors, &mx).unwrap();
        for i in 0..k {
            for j in 0..k {
                let expected = if i == j { 1.0 } else { 0.0 };
                let diff = (gram[i][j] - expected).abs();
                assert!(
                    diff < 1e-6,
                    "2D X^T M X[{i},{j}] = {:.3e}, expected {expected}",
                    gram[i][j]
                );
            }
        }
    }
}
