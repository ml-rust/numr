//! Core Householder QR algorithm for sparse matrices
//!
//! Column-wise left-looking Householder QR with rank detection.

use crate::algorithm::sparse_linalg::qr::types::QrOptions;
use crate::algorithm::sparse_linalg::traits::validate_compressed;
use crate::error::{Error, Result};

/// Internal result from numeric QR factorization
pub(crate) struct QrNumericResult {
    pub householder_vectors: Vec<(Vec<i64>, Vec<f64>)>,
    pub tau: Vec<f64>,
    pub r_col_ptrs: Vec<i64>,
    pub r_row_indices: Vec<i64>,
    pub r_values: Vec<f64>,
    pub col_perm: Vec<usize>,
    pub rank: usize,
}

/// Column-wise left-looking Householder QR factorization
///
/// Takes the columns in the order `col_perm` gives. Each one is scattered into
/// a dense vector, has the earlier reflectors applied, and gives a column of R
/// and a new reflector. A column that depends on the ones before it moves to the
/// end, so the first `rank` columns of R always form an invertible triangle.
pub(crate) fn householder_qr(
    m: usize,
    n: usize,
    col_ptrs: &[i64],
    row_indices: &[i64],
    values: &[f64],
    col_perm: &[usize],
    options: &QrOptions,
) -> Result<QrNumericResult> {
    validate_compressed(n, m, col_ptrs, row_indices, values.len())?;
    let mut seen = vec![false; n];
    let is_permutation = col_perm.len() == n
        && col_perm
            .iter()
            .all(|&column| column < n && !std::mem::replace(&mut seen[column], true));
    if !is_permutation {
        return Err(Error::InvalidArgument {
            arg: "col_perm",
            reason: format!("does not list each of the {n} columns once"),
        });
    }

    let span = |column: usize| col_ptrs[column] as usize..col_ptrs[column + 1] as usize;
    let largest = (0..n)
        .map(|column| values[span(column)].iter().map(|v| v * v).sum::<f64>())
        .fold(0.0, f64::max)
        .sqrt();
    let tolerance = options.rank_tolerance * largest;

    let mut householder_vectors: Vec<(Vec<i64>, Vec<f64>)> = Vec::with_capacity(m.min(n));
    let mut tau: Vec<f64> = Vec::with_capacity(m.min(n));
    let mut r_col_ptrs = vec![0i64];
    let mut r_row_indices: Vec<i64> = Vec::new();
    let mut r_values: Vec<f64> = Vec::new();
    let mut order = Vec::with_capacity(n);
    let mut dependent: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut work = vec![0.0f64; m];

    // Places of R that cancel to zero are left with rounding errors, which are
    // tiny beside the length of their column and would only fill R
    let mut store = |entries: &[f64], diagonal: Option<f64>| {
        let norm = entries
            .iter()
            .chain(&diagonal)
            .fold(0.0, |a: f64, v| a.hypot(*v));
        for (row, &value) in entries.iter().enumerate() {
            if value.abs() > 4.0 * f64::EPSILON * norm {
                r_row_indices.push(row as i64);
                r_values.push(value);
            }
        }
        if let Some(value) = diagonal {
            r_row_indices.push(entries.len() as i64);
            r_values.push(value);
        }
        r_col_ptrs.push(r_row_indices.len() as i64);
    };

    for &column in col_perm {
        work.fill(0.0);
        for (&row, &value) in row_indices[span(column)].iter().zip(&values[span(column)]) {
            work[row as usize] += value;
        }
        apply_qt(&householder_vectors, &tau, &mut work);

        let rank = order.len();
        let (indices, vector, scale, diagonal) = compute_householder(&work, rank, m);
        if diagonal == 0.0 || diagonal.abs() <= tolerance {
            dependent.push((column, work[..rank].to_vec()));
            continue;
        }
        store(&work[..rank], Some(diagonal));
        householder_vectors.push((indices, vector));
        tau.push(scale);
        order.push(column);
    }

    let rank = order.len();
    for (column, entries) in dependent {
        store(&entries, None);
        order.push(column);
    }

    Ok(QrNumericResult {
        householder_vectors,
        tau,
        r_col_ptrs,
        r_row_indices,
        r_values,
        col_perm: order,
        rank,
    })
}

/// Compute Householder reflector for x = work[start..m]
///
/// Returns: (v_row_indices, v_values, tau, diagonal_value)
///
/// The reflector satisfies: (I - tau * v * v^T) * x = ||x|| * e_1
pub(crate) fn compute_householder(
    work: &[f64],
    start: usize,
    m: usize,
) -> (Vec<i64>, Vec<f64>, f64, f64) {
    // Scaled by the largest entry, so squares neither vanish nor overflow
    let largest = work[start..m].iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let scaled = |v: &f64| (v / largest) * (v / largest);
    let norm = largest * work[start..m].iter().map(scaled).sum::<f64>().sqrt();

    if largest == 0.0 {
        // Zero column: no reflector needed
        return (vec![start as i64], vec![1.0], 0.0, 0.0);
    }

    // Choose sign to avoid cancellation: sigma = -sign(x[start]) * ||x||
    let sigma = if work[start] >= 0.0 { -norm } else { norm };
    let diag_val = sigma; // R[start, start] = sigma

    let v_start = work[start] - sigma;

    let mut v_indices = Vec::new();
    let mut v_values = Vec::new();

    v_indices.push(start as i64);
    v_values.push(1.0); // v[start] = 1 (normalized)

    for i in (start + 1)..m {
        if work[i] != 0.0 {
            v_indices.push(i as i64);
            v_values.push(work[i] / v_start);
        }
    }

    // tau = (sigma - x[start]) / sigma = -v_start / sigma
    let tau = -v_start / sigma;

    (v_indices, v_values, tau, diag_val)
}

/// Apply Q^T to a vector by applying Householder reflectors in forward order.
///
/// Q^T * b is computed as: for j = 0, 1, ..., k-1: b = (I - tau_j * v_j * v_j^T) * b
pub(crate) fn apply_qt(householder_vectors: &[(Vec<i64>, Vec<f64>)], tau: &[f64], b: &mut [f64]) {
    for j in 0..householder_vectors.len() {
        let (ref v_indices, ref v_values) = householder_vectors[j];
        let tau_j = tau[j];

        if tau_j == 0.0 {
            continue;
        }

        let mut dot = 0.0;
        for (idx, &vi) in v_indices.iter().zip(v_values.iter()) {
            dot += vi * b[*idx as usize];
        }

        let scale = tau_j * dot;
        for (idx, &vi) in v_indices.iter().zip(v_values.iter()) {
            b[*idx as usize] -= scale * vi;
        }
    }
}

/// Back-substitute: solve R[0:n, 0:n] * x = rhs
/// R is in CSC format.
pub(crate) fn back_substitute(
    n: usize,
    r_col_ptrs: &[i64],
    r_row_indices: &[i64],
    r_values: &[f64],
    rhs: &[f64],
    x: &mut [f64],
) -> Result<()> {
    x[..n].copy_from_slice(rhs);

    for col in (0..n).rev() {
        let start = r_col_ptrs[col] as usize;
        let end = r_col_ptrs[col + 1] as usize;

        // Find diagonal entry
        let mut diag_val = 0.0;
        for idx in start..end {
            if r_row_indices[idx] as usize == col {
                diag_val = r_values[idx];
                break;
            }
        }

        if diag_val == 0.0 {
            return Err(Error::Internal(format!(
                "sparse_qr back_substitute: zero diagonal at column {}",
                col
            )));
        }

        x[col] /= diag_val;

        // Update rows above
        for idx in start..end {
            let row = r_row_indices[idx] as usize;
            if row < col {
                x[row] -= r_values[idx] * x[col];
            }
        }
    }

    Ok(())
}
