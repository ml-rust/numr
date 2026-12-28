//! COLAMD: Column Approximate Minimum Degree Ordering.
//!
//! Computes a column permutation that reduces fill-in during sparse LU or QR
//! factorization. Based on the algorithm by Davis, Gilbert, Larimore, and Ng.
//!
//! # Algorithm Overview
//!
//! Repeatedly orders the column that shares rows with the fewest others, then
//! joins its rows into one, which is what eliminating the column does to the
//! places the factors fill. How many columns share a row is bounded by the sum
//! of the row lengths, so no row structure of A^T*A is ever formed. Dense rows
//! are ignored and dense columns go last.
//!
//! # References
//!
//! Davis, T. A., Gilbert, J. R., Larimore, S. I., & Ng, E. G. (2004).
//! "A column approximate minimum degree ordering algorithm."
//! ACM Transactions on Mathematical Software, 30(3), 353-376.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::algorithm::sparse_linalg::traits::validate_compressed;
use crate::error::{Error, Result};

/// Options for COLAMD algorithm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ColamdOptions {
    /// Dense row threshold: rows with more than dense_row_threshold * n_cols
    /// nonzeros are considered dense and ignored in degree computation.
    /// Default: 0.5 (50% density)
    pub dense_row_threshold: f64,

    /// Dense column threshold: columns with more than dense_col_threshold * n_rows
    /// nonzeros are placed last in the ordering.
    /// Default: 0.5 (50% density)
    pub dense_col_threshold: f64,

    /// Whether to compute statistics about the ordering.
    /// Default: false
    pub compute_stats: bool,
}

impl Default for ColamdOptions {
    fn default() -> Self {
        Self {
            dense_row_threshold: 0.5,
            dense_col_threshold: 0.5,
            compute_stats: false,
        }
    }
}

/// Statistics from COLAMD execution.
#[derive(Debug, Clone, Default)]
pub struct ColamdStats {
    /// Number of dense rows detected and ignored.
    pub n_dense_rows: usize,
    /// Number of dense columns placed at the end.
    pub n_dense_cols: usize,
    /// Number of empty columns (placed first).
    pub n_empty_cols: usize,
    /// Number of columns in the ordering.
    pub n_cols_ordered: usize,
}

/// Compute COLAMD column ordering.
///
/// # Arguments
///
/// * `n_rows` - Number of rows in the matrix
/// * `n_cols` - Number of columns in the matrix
/// * `col_ptrs` - CSC column pointers (length n_cols + 1)
/// * `row_indices` - CSC row indices (length nnz)
/// * `options` - Algorithm options (use Default::default() for defaults)
///
/// # Returns
///
/// Tuple of (permutation, stats) where `permutation[j]` is the original column
/// index that should be placed in position j.
pub fn colamd(
    n_rows: usize,
    n_cols: usize,
    col_ptrs: &[i64],
    row_indices: &[i64],
    options: &ColamdOptions,
) -> Result<(Vec<usize>, ColamdStats)> {
    let nnz = col_ptrs.last().map_or(0, |&end| end.max(0) as usize);
    if row_indices.len() < nnz {
        return Err(Error::InvalidArgument {
            arg: "row_indices",
            reason: format!("length {} is less than nnz = {}", row_indices.len(), nnz),
        });
    }
    let row_indices = &row_indices[..nnz];
    validate_compressed(n_cols, n_rows, col_ptrs, row_indices, nnz)?;

    let mut stats = ColamdStats::default();
    let dense_row = (options.dense_row_threshold * n_cols as f64).ceil() as usize;
    let dense_col = (options.dense_col_threshold * n_rows as f64).ceil() as usize;

    // Which columns each row still joins, and which rows each column is in
    let mut row_cols: Vec<Vec<usize>> = vec![Vec::new(); n_rows];
    let mut col_rows: Vec<Vec<usize>> = Vec::with_capacity(n_cols);
    let mut dense = Vec::new();
    for j in 0..n_cols {
        let span = col_ptrs[j] as usize..col_ptrs[j + 1] as usize;
        let mut rows: Vec<usize> = row_indices[span].iter().map(|&i| i as usize).collect();
        rows.sort_unstable();
        rows.dedup();
        stats.n_empty_cols += usize::from(rows.is_empty());
        if rows.len() > dense_col {
            dense.push(j);
            rows.clear();
        }
        rows.iter().for_each(|&i| row_cols[i].push(j));
        col_rows.push(rows);
    }
    stats.n_dense_cols = dense.len();
    for cols in row_cols.iter_mut().filter(|cols| cols.len() > dense_row) {
        cols.clear();
        stats.n_dense_rows += 1;
    }
    for rows in col_rows.iter_mut() {
        rows.retain(|&i| !row_cols[i].is_empty());
    }

    // Columns without rows take no part in the elimination and go first
    let mut ordered = vec![false; n_cols];
    dense.iter().for_each(|&j| ordered[j] = true);
    let mut perm: Vec<usize> = (0..n_cols)
        .filter(|&j| !ordered[j] && col_rows[j].is_empty())
        .collect();
    perm.iter().for_each(|&j| ordered[j] = true);

    // An upper bound of how many columns share a row with each one
    let mut degrees: Vec<usize> = col_rows
        .iter()
        .map(|rows| {
            let shared: usize = rows.iter().map(|&i| row_cols[i].len() - 1).sum();
            shared.min(n_cols)
        })
        .collect();
    // Entries whose degree has changed since they were queued are skipped
    let mut queue: BinaryHeap<Reverse<(usize, usize)>> = (0..n_cols)
        .filter(|&j| !ordered[j])
        .map(|j| Reverse((degrees[j], j)))
        .collect();

    let mut seen = vec![usize::MAX; n_cols];
    let mut common = vec![0usize; n_rows];
    while let Some(Reverse((queued, pivot))) = queue.pop() {
        if ordered[pivot] || queued != degrees[pivot] {
            continue;
        }
        ordered[pivot] = true;
        perm.push(pivot);

        // Eliminating a column joins its rows into one with all their columns
        let joined = std::mem::take(&mut col_rows[pivot]);
        let mut union = Vec::new();
        for &row in &joined {
            for j in std::mem::take(&mut row_cols[row]) {
                if !ordered[j] && std::mem::replace(&mut seen[j], pivot) != pivot {
                    union.push(j);
                }
            }
        }
        let Some(&kept) = joined.first() else {
            continue;
        };
        // How many columns of each other row the joined row has as well. A row
        // that lies wholly within it adds nothing and disappears.
        let mut met = Vec::new();
        for &j in &union {
            col_rows[j].retain(|&i| !row_cols[i].is_empty());
            for &row in &col_rows[j] {
                if common[row] == 0 {
                    met.push(row);
                }
                common[row] += 1;
            }
        }
        for &row in &met {
            if common[row] == row_cols[row].len() {
                row_cols[row].clear();
            }
        }
        for &j in &union {
            let rows = &mut col_rows[j];
            rows.retain(|&i| !row_cols[i].is_empty());
            let beyond: usize = rows.iter().map(|&i| row_cols[i].len() - common[i]).sum();
            rows.push(kept);
            degrees[j] = (union.len() - 1 + beyond).min(n_cols);
            queue.push(Reverse((degrees[j], j)));
        }
        met.iter().for_each(|&row| common[row] = 0);
        row_cols[kept] = union;
    }

    perm.extend(dense);
    stats.n_cols_ordered = perm.len();
    Ok((perm, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_colamd_empty_matrix() {
        let col_ptrs = vec![0i64];
        let row_indices: Vec<i64> = vec![];

        let (perm, stats) =
            colamd(0, 0, &col_ptrs, &row_indices, &ColamdOptions::default()).unwrap();

        assert!(perm.is_empty());
        assert_eq!(stats.n_cols_ordered, 0);
    }

    #[test]
    fn test_colamd_single_column() {
        let col_ptrs = vec![0i64, 2];
        let row_indices = vec![0i64, 1];

        let (perm, stats) =
            colamd(2, 1, &col_ptrs, &row_indices, &ColamdOptions::default()).unwrap();

        assert_eq!(perm, vec![0]);
        assert_eq!(stats.n_cols_ordered, 1);
    }

    #[test]
    fn test_colamd_diagonal_matrix() {
        // 3x3 diagonal matrix: nonzeros at (0,0), (1,1), (2,2)
        let col_ptrs = vec![0i64, 1, 2, 3];
        let row_indices = vec![0i64, 1, 2];

        let (perm, stats) =
            colamd(3, 3, &col_ptrs, &row_indices, &ColamdOptions::default()).unwrap();

        assert_eq!(perm.len(), 3);
        assert_eq!(stats.n_cols_ordered, 3);

        // All columns have degree 1, order depends on ties but should contain all
        let mut sorted_perm = perm.clone();
        sorted_perm.sort();
        assert_eq!(sorted_perm, vec![0, 1, 2]);
    }

    #[test]
    fn test_colamd_tridiagonal_matrix() {
        // 4x4 tridiagonal matrix:
        // [x . . .]
        // [x x . .]
        // [. x x .]
        // [. . x x]
        // CSC format: column 0 has rows 0,1; column 1 has rows 1,2; etc.
        let col_ptrs = vec![0i64, 2, 4, 6, 7];
        let row_indices = vec![0i64, 1, 1, 2, 2, 3, 3];

        let (perm, stats) =
            colamd(4, 4, &col_ptrs, &row_indices, &ColamdOptions::default()).unwrap();

        assert_eq!(perm.len(), 4);
        assert_eq!(stats.n_cols_ordered, 4);

        // Verify it's a valid permutation
        let mut sorted_perm = perm.clone();
        sorted_perm.sort();
        assert_eq!(sorted_perm, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_colamd_with_empty_column() {
        // Matrix with an empty column (column 1)
        let col_ptrs = vec![0i64, 2, 2, 4]; // column 1 is empty
        let row_indices = vec![0i64, 1, 0, 1];

        let (perm, stats) =
            colamd(2, 3, &col_ptrs, &row_indices, &ColamdOptions::default()).unwrap();

        assert_eq!(perm.len(), 3);
        assert_eq!(stats.n_empty_cols, 1);

        // Empty column should be placed first
        assert_eq!(perm[0], 1);
    }

    #[test]
    fn test_colamd_arrow_matrix() {
        // Arrow matrix pattern (dense first row and column):
        // [x x x x]
        // [x x . .]
        // [x . x .]
        // [x . . x]
        // Column 0: rows 0,1,2,3 (degree 4)
        // Column 1: rows 0,1 (degree 2)
        // Column 2: rows 0,2 (degree 2)
        // Column 3: rows 0,3 (degree 2)
        let col_ptrs = vec![0i64, 4, 6, 8, 10];
        let row_indices = vec![0i64, 1, 2, 3, 0, 1, 0, 2, 0, 3];

        let options = ColamdOptions {
            // 0.7 * 4 rows = 2.8, ceil = 3
            // Column 0 has degree 4 > 3, so it's detected as dense
            dense_col_threshold: 0.7,
            ..Default::default()
        };

        let (perm, stats) = colamd(4, 4, &col_ptrs, &row_indices, &options).unwrap();

        assert_eq!(perm.len(), 4);
        assert_eq!(stats.n_dense_cols, 1);

        // Dense column should be placed last
        assert_eq!(perm[3], 0);
    }

    #[test]
    fn test_colamd_permutation_validity() {
        // Random sparse matrix
        let col_ptrs = vec![0i64, 3, 5, 8, 10, 12];
        let row_indices = vec![0i64, 2, 4, 1, 3, 0, 2, 4, 1, 3, 0, 4];

        let (perm, _) = colamd(5, 5, &col_ptrs, &row_indices, &ColamdOptions::default()).unwrap();

        // Verify it's a valid permutation (contains each index exactly once)
        assert_eq!(perm.len(), 5);
        let mut sorted = perm.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2, 3, 4]);
    }
}
