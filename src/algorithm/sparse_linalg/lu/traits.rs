//! Trait definitions for sparse LU factorization kernels
//!
//! Defines the contract that all backends must implement for sparse LU
//! numeric factorization using the Gilbert-Peierls algorithm.

use crate::algorithm::sparse_linalg::traits::validate_compressed;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::sparse::CscData;

use super::types::{LuFactors, LuMetrics, LuOptions, LuSymbolic};

/// Sparse LU factorization algorithms
///
/// This trait defines the numeric factorization algorithms that backends must
/// implement. The symbolic analysis (elimination tree, reach computation)
/// is performed by solvr and passed in as `LuSymbolic`.
///
/// # Algorithm: Gilbert-Peierls Left-Looking LU
///
/// ```text
/// For each column k = 0 to n-1:
///   1. Initialize work vector: x = A[:, k]
///   2. For each j in reach(k) in topological order:
///      a. x[j] = x[j] / L[j,j]           (divide by pivot)
///      b. For i in L[j+1:, j]:
///         x[i] = x[i] - L[i,j] * x[j]    (sparse AXPY)
///   3. Find pivot: p = argmax_{i >= k} |x[i]|
///   4. Swap rows k and p in x and permutation
///   5. Store: L[k+1:, k] = x[k+1:] / x[k]
///            U[0:k+1, k] = x[0:k+1]
/// ```
///
/// # Kernel Operations
///
/// The algorithm consists of these kernel-worthy operations:
/// - **Scatter**: Copy sparse column into dense work vector
/// - **Sparse triangular solve**: Steps 2a-2b above (main computational work)
/// - **Pivot search**: Find maximum absolute value (SIMD reduction)
/// - **Gather**: Extract nonzeros from work vector to sparse storage
///
/// # Implementation Requirements
///
/// All backends must produce numerically identical results (within tolerance):
/// - Same pivot selection (using same tolerance)
/// - Same order of operations in sparse triangular solve
/// - Same handling of small/zero pivots
pub trait SparseLuOps<R: Runtime> {
    /// Sparse LU factorization with full symbolic information
    ///
    /// # Arguments
    ///
    /// * `a` - Square sparse matrix in CSC format
    /// * `symbolic` - Precomputed symbolic factorization from solvr
    /// * `options` - Factorization options (pivoting, tolerances)
    ///
    /// # Returns
    ///
    /// LU factors with row permutation from partial pivoting
    ///
    /// # Errors
    ///
    /// - Matrix is not square
    /// - Symbolic structure doesn't match matrix pattern
    /// - Zero pivot encountered (and no diagonal shift specified)
    fn sparse_lu(
        &self,
        a: &CscData<R>,
        symbolic: &LuSymbolic,
        options: &LuOptions,
    ) -> Result<LuFactors<R>>;

    /// Sparse LU factorization with simple symbolic structure
    ///
    /// Uses the matrix pattern directly without full symbolic analysis.
    /// Fill-in is discovered dynamically, which is less efficient but
    /// works without solvr's symbolic analysis.
    ///
    /// # Arguments
    ///
    /// * `a` - Square sparse matrix in CSC format
    /// * `options` - Factorization options
    ///
    /// # Returns
    ///
    /// LU factors with row permutation
    fn sparse_lu_simple(&self, a: &CscData<R>, options: &LuOptions) -> Result<LuFactors<R>>;

    /// Solve Ax = b using precomputed LU factors
    ///
    /// Solves by: x = U⁻¹ L⁻¹ P b
    ///
    /// # Arguments
    ///
    /// * `factors` - Precomputed LU factorization
    /// * `b` - Right-hand side vector `[n]` or matrix `[n, nrhs]`
    ///
    /// # Returns
    ///
    /// Solution vector x
    fn sparse_lu_solve(
        &self,
        factors: &LuFactors<R>,
        b: &crate::tensor::Tensor<R>,
    ) -> Result<crate::tensor::Tensor<R>>;

    /// Get factorization metrics (for diagnostics)
    fn sparse_lu_with_metrics(
        &self,
        a: &CscData<R>,
        symbolic: &LuSymbolic,
        options: &LuOptions,
    ) -> Result<(LuFactors<R>, LuMetrics)>;
}

/// Low-level kernel operations for sparse LU
///
/// These are the primitive operations that benefit from SIMD/GPU acceleration.
/// Higher-level factorization algorithms compose these kernels.
pub trait SparseLuKernels<R: Runtime> {
    /// Scatter sparse column into dense work vector
    ///
    /// `work[row_indices[i]]` = `values[i]` for i in 0..nnz
    ///
    /// # Arguments
    ///
    /// * `values` - Sparse column values
    /// * `row_indices` - Row indices for each value
    /// * `work` - Dense work vector (length n), modified in place
    fn scatter_column(&self, values: &[f64], row_indices: &[i64], work: &mut [f64]);

    /// Sparse AXPY: `work[indices]` -= scale * values
    ///
    /// For each i: `work[row_indices[i]]` -= scale * `values[i]`
    ///
    /// # Arguments
    ///
    /// * `scale` - Scalar multiplier
    /// * `values` - Sparse vector values
    /// * `row_indices` - Row indices for each value
    /// * `work` - Dense work vector, modified in place
    fn sparse_axpy(&self, scale: f64, values: &[f64], row_indices: &[i64], work: &mut [f64]);

    /// Find index of maximum absolute value in `work[start..end]`
    ///
    /// Returns (index, max_abs_value) where index is in `[start, end)`
    ///
    /// # Arguments
    ///
    /// * `work` - Dense work vector
    /// * `start` - Start index (inclusive)
    /// * `end` - End index (exclusive)
    fn find_pivot(&self, work: &[f64], start: usize, end: usize) -> (usize, f64);

    /// Gather nonzeros from work vector into sparse output
    ///
    /// `output[i]` = `work[row_indices[i]]` for i in 0..nnz
    /// Then: `work[row_indices[i]]` = 0.0 (clear for next column)
    ///
    /// # Arguments
    ///
    /// * `work` - Dense work vector, cleared after gather
    /// * `row_indices` - Row indices to gather
    /// * `output` - Output sparse values
    fn gather_and_clear(&self, work: &mut [f64], row_indices: &[i64], output: &mut [f64]);

    /// Divide work vector elements by pivot
    ///
    /// `work[row_indices[i]] /= pivot` for `i` in `0..nnz`
    ///
    /// # Arguments
    ///
    /// * `work` - Dense work vector, modified in place
    /// * `row_indices` - Row indices to divide
    /// * `pivot` - Pivot value to divide by
    fn divide_by_pivot(&self, work: &mut [f64], row_indices: &[i64], pivot: f64);

    /// Swap two rows in permutation and work vector
    ///
    /// # Arguments
    ///
    /// * `work` - Dense work vector
    /// * `perm` - Row permutation array
    /// * `row_a` - First row index
    /// * `row_b` - Second row index
    fn swap_rows(&self, work: &mut [f64], perm: &mut [usize], row_a: usize, row_b: usize);
}

// ============================================================================
// Validation helpers
// ============================================================================

/// Check that a symbolic analysis holds every place that factorizing the matrix
/// without swapping rows can fill
///
/// Follows each column of the matrix through the columns of L its `reach` lists:
/// the reach must be complete and in increasing order, and whatever a column
/// touches must have a place in L or U.
pub fn validate_symbolic_pattern(
    col_ptrs: &[i64],
    row_indices: &[i64],
    symbolic: &LuSymbolic,
) -> Result<()> {
    let n = symbolic.n;
    let (l_ptrs, l_rows) = (&symbolic.l_col_ptrs, &symbolic.l_row_indices);
    let (u_ptrs, u_rows) = (&symbolic.u_col_ptrs, &symbolic.u_row_indices);
    if col_ptrs.len() != n + 1 {
        return Err(Error::ShapeMismatch {
            expected: vec![n + 1],
            got: vec![col_ptrs.len()],
        });
    }
    validate_compressed(n, n, col_ptrs, row_indices, row_indices.len())?;
    validate_compressed(n, n, l_ptrs, l_rows, l_rows.len())?;
    validate_compressed(n, n, u_ptrs, u_rows, u_rows.len())?;

    let rows_of = |ptrs: &[i64], k: usize| ptrs[k] as usize..ptrs[k + 1] as usize;
    let incomplete = |k: usize, problem: &str| Error::InvalidArgument {
        arg: "symbolic",
        reason: format!("column {k} {problem}"),
    };
    if symbolic.reach.len() != n {
        return Err(incomplete(symbolic.reach.len(), "has no reach"));
    }

    // The last column whose factors, whose value and whose reach include each row
    let mut placed = vec![usize::MAX; n];
    let mut touched = vec![usize::MAX; n];
    let mut listed = vec![usize::MAX; n];
    let mut column: Vec<usize> = Vec::new();
    for k in 0..n {
        for &row in &u_rows[rows_of(u_ptrs, k)] {
            if row as usize > k || std::mem::replace(&mut placed[row as usize], k) == k {
                return Err(incomplete(
                    k,
                    "of U has a repeated row or one below the diagonal",
                ));
            }
        }
        for &row in &l_rows[rows_of(l_ptrs, k)] {
            if row as usize <= k || std::mem::replace(&mut placed[row as usize], k) == k {
                return Err(incomplete(
                    k,
                    "of L has a repeated row or one above its diagonal",
                ));
            }
        }
        column.clear();
        for &row in &row_indices[rows_of(col_ptrs, k)] {
            if std::mem::replace(&mut touched[row as usize], k) == k {
                return Err(incomplete(k, "of the matrix has a repeated row"));
            }
            column.push(row as usize);
        }
        let mut next = 0;
        for &j in &symbolic.reach[k] {
            if j < next || j >= k {
                return Err(incomplete(k, "has a reach out of order"));
            }
            next = j + 1;
            listed[j] = k;
            if touched[j] != k {
                continue;
            }
            for &row in &l_rows[rows_of(l_ptrs, j)] {
                if std::mem::replace(&mut touched[row as usize], k) != k {
                    column.push(row as usize);
                }
            }
        }
        let missing = |&row: &usize| placed[row] != k || (row < k && listed[row] != k);
        if column.iter().any(missing) {
            return Err(incomplete(k, "fills a row the analysis has no place for"));
        }
    }
    Ok(())
}

/// Where the diagonal of each column of U is stored
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) fn diagonal_slots(symbolic: &LuSymbolic) -> Result<Vec<usize>> {
    (0..symbolic.n)
        .map(|k| {
            (symbolic.u_col_ptrs[k] as usize..symbolic.u_col_ptrs[k + 1] as usize)
                .find(|&slot| symbolic.u_row_indices[slot] as usize == k)
                .ok_or_else(|| Error::InvalidArgument {
                    arg: "symbolic",
                    reason: format!("U has no diagonal in column {k}"),
                })
        })
        .collect()
}

/// Validate dimensions for LU solve
pub fn validate_lu_solve_dims(
    factors: &LuFactors<impl Runtime>,
    b_shape: &[usize],
) -> Result<(usize, usize)> {
    let n = factors.row_perm.len();

    if b_shape.is_empty() {
        return Err(Error::Internal(
            "Right-hand side must be at least 1D".to_string(),
        ));
    }

    if b_shape[0] != n {
        return Err(Error::ShapeMismatch {
            expected: vec![n],
            got: vec![b_shape[0]],
        });
    }

    let nrhs = if b_shape.len() == 1 { 1 } else { b_shape[1] };

    Ok((n, nrhs))
}
