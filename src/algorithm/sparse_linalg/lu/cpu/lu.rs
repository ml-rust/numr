//! CPU implementation of sparse LU factorization
//!
//! Gilbert-Peierls left-looking algorithm with threshold partial pivoting.

use crate::algorithm::sparse_linalg::lu::types::{
    LuFactors, LuMetrics, LuOptions, LuSymbolic, LuWorkspace,
};
use crate::algorithm::sparse_linalg::traits::{validate_compressed, validate_square_sparse};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::runtime::cpu::kernels::sparse as kernels;
use crate::sparse::CscData;
use crate::tensor::Tensor;

/// Sparse LU factorization with full symbolic information (CPU)
///
/// Uses Gilbert-Peierls left-looking algorithm with partial pivoting.
pub fn sparse_lu_cpu<R: Runtime<DType = DType>>(
    a: &CscData<R>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
) -> Result<LuFactors<R>> {
    let (factors, _metrics) = sparse_lu_cpu_with_metrics(a, symbolic, options)?;
    Ok(factors)
}

/// Sparse LU factorization with metrics (CPU)
pub fn sparse_lu_cpu_with_metrics<R: Runtime<DType = DType>>(
    a: &CscData<R>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
) -> Result<(LuFactors<R>, LuMetrics)> {
    let mut workspace = LuWorkspace::new(symbolic.n, symbolic);
    sparse_lu_cpu_with_workspace_and_metrics(a, symbolic, options, &mut workspace)
}

/// Sparse LU factorization with workspace reuse (CPU)
///
/// Reuses its buffers over repeated factorizations with a similar sparsity
/// pattern, as in the Newton iterations of ODE/DAE solvers. Fill-in is found
/// while factorizing because it depends on the pivots, so `symbolic` only sets
/// the dimension and the first size of the buffers.
///
/// # Arguments
///
/// * `a` - Input matrix in CSC format
/// * `symbolic` - Precomputed symbolic factorization
/// * `options` - Factorization options
/// * `workspace` - Pre-allocated workspace buffers (will be cleared and reused)
///
/// # Errors
///
/// Returns error if:
/// - Matrix dimensions don't match symbolic structure
/// - Workspace dimension doesn't match matrix
/// - Zero pivot encountered (unless diagonal shift is enabled)
pub fn sparse_lu_cpu_with_workspace<R: Runtime<DType = DType>>(
    a: &CscData<R>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
    workspace: &mut LuWorkspace,
) -> Result<LuFactors<R>> {
    let (factors, _metrics) =
        sparse_lu_cpu_with_workspace_and_metrics(a, symbolic, options, workspace)?;
    Ok(factors)
}

/// Sparse LU factorization with workspace reuse and metrics (CPU)
pub fn sparse_lu_cpu_with_workspace_and_metrics<R: Runtime<DType = DType>>(
    a: &CscData<R>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
    workspace: &mut LuWorkspace,
) -> Result<(LuFactors<R>, LuMetrics)> {
    let n = validate_square_sparse(a.shape)?;
    if n != symbolic.n {
        return Err(Error::ShapeMismatch {
            expected: vec![symbolic.n, symbolic.n],
            got: vec![n, n],
        });
    }

    if !workspace.is_compatible(n) {
        return Err(Error::Internal(format!(
            "Workspace dimension {} doesn't match matrix dimension {}",
            workspace.dimension(),
            n
        )));
    }

    factorize(a, options, workspace)
}

/// Factorize with checked arguments and put the factors on the matrix's device
fn factorize<R: Runtime<DType = DType>>(
    a: &CscData<R>,
    options: &LuOptions,
    workspace: &mut LuWorkspace,
) -> Result<(LuFactors<R>, LuMetrics)> {
    let n = a.shape[0];
    let col_ptrs: Vec<i64> = a.col_ptrs().to_vec();
    let row_indices: Vec<i64> = a.row_indices().to_vec();
    let values: Vec<f64> = extract_values_f64(a)?;
    let result = gilbert_peierls_lu(n, &col_ptrs, &row_indices, &values, options, workspace)?;

    let (l, u) = create_lu_tensors::<R>(
        n,
        &result.l_col_ptrs,
        &result.l_row_indices,
        &result.l_values,
        &result.u_col_ptrs,
        &result.u_row_indices,
        &result.u_values,
        a.values().dtype(),
        a.values().device(),
    )?;
    let factors = LuFactors {
        l,
        u,
        row_perm: result.row_perm,
        row_perm_inv: result.row_perm_inv,
    };
    let factored = result.l_values.len() + result.u_values.len();
    let metrics = LuMetrics {
        original_nnz: values.len(),
        l_nnz: result.l_values.len(),
        u_nnz: result.u_values.len(),
        fill_ratio: factored as f64 / values.len().max(1) as f64,
        small_pivots: result.small_pivots,
        row_swaps: result.row_swaps,
        pivot_growth: result.pivot_growth,
    };
    Ok((factors, metrics))
}

/// Sparse LU factorization without a symbolic analysis (CPU)
///
/// Gives the same factors as [`sparse_lu_cpu`]; the buffers start from a size
/// guessed from the matrix.
pub fn sparse_lu_simple_cpu<R: Runtime<DType = DType>>(
    a: &CscData<R>,
    options: &LuOptions,
) -> Result<LuFactors<R>> {
    let n = validate_square_sparse(a.shape)?;
    let mut workspace = LuWorkspace::new_simple(n, a.values().numel());
    Ok(factorize(a, options, &mut workspace)?.0)
}

/// Solve Ax = b using precomputed LU factors (CPU)
///
/// Solves by: x = U⁻¹ L⁻¹ P b. `b` is a vector `[n]` or a matrix `[n, nrhs]`
/// with one right-hand side per column, and x has the shape of `b`.
pub fn sparse_lu_solve_cpu<R: Runtime<DType = DType>>(
    factors: &LuFactors<R>,
    b: &Tensor<R>,
) -> Result<Tensor<R>> {
    let n = factors.row_perm.len();
    let (rows, nrhs) = match *b.shape() {
        [rows] => (rows, 1),
        [rows, nrhs] => (rows, nrhs),
        _ => (usize::MAX, 0),
    };
    if rows != n {
        return Err(Error::ShapeMismatch {
            expected: vec![n],
            got: b.shape().to_vec(),
        });
    }

    let l_col_ptrs: Vec<i64> = factors.l.col_ptrs().to_vec();
    let l_row_indices: Vec<i64> = factors.l.row_indices().to_vec();
    let l_values: Vec<f64> = extract_values_f64_tensor(factors.l.values())?;
    let u_col_ptrs: Vec<i64> = factors.u.col_ptrs().to_vec();
    let u_row_indices: Vec<i64> = factors.u.row_indices().to_vec();
    let u_values: Vec<f64> = extract_values_f64_tensor(factors.u.values())?;

    let diagonal = (0..n)
        .map(|j| {
            (u_col_ptrs[j] as usize..u_col_ptrs[j + 1] as usize)
                .find(|&slot| u_row_indices[slot] as usize == j)
                .map(|slot| u_values[slot])
                .filter(|&value| value != 0.0)
                .ok_or_else(|| Error::Internal(format!("Zero diagonal in U at column {}", j)))
        })
        .collect::<Result<Vec<f64>>>()?;

    let b_values: Vec<f64> = extract_values_f64_tensor(b)?;
    let mut x_values = vec![0.0f64; n * nrhs];
    let mut z = vec![0.0f64; n];
    for rhs in 0..nrhs {
        for (entry, &row) in z.iter_mut().zip(&factors.row_perm) {
            *entry = b_values[row * nrhs + rhs];
        }
        // L has ones on its diagonal, which are not stored
        for j in 0..n {
            let z_j = z[j];
            for slot in l_col_ptrs[j] as usize..l_col_ptrs[j + 1] as usize {
                z[l_row_indices[slot] as usize] -= l_values[slot] * z_j;
            }
        }
        for j in (0..n).rev() {
            let x_j = z[j] / diagonal[j];
            x_values[j * nrhs + rhs] = x_j;
            for slot in u_col_ptrs[j] as usize..u_col_ptrs[j + 1] as usize {
                let row = u_row_indices[slot] as usize;
                if row < j {
                    z[row] -= u_values[slot] * x_j;
                }
            }
        }
    }

    match b.dtype() {
        DType::F32 => {
            let x: Vec<f32> = x_values.iter().map(|&x| x as f32).collect();
            Tensor::<R>::from_slice(&x, b.shape(), b.device())
        }
        _ => Tensor::<R>::from_slice(&x_values, b.shape(), b.device()),
    }
}

// ============================================================================
// Internal Implementation
// ============================================================================

/// Result of numeric LU factorization
struct LuNumericResult {
    l_col_ptrs: Vec<i64>,
    l_row_indices: Vec<i64>,
    l_values: Vec<f64>,
    u_col_ptrs: Vec<i64>,
    u_row_indices: Vec<i64>,
    u_values: Vec<f64>,
    row_perm: Vec<usize>,
    row_perm_inv: Vec<usize>,
    small_pivots: usize,
    row_swaps: usize,
    pivot_growth: f64,
}

/// Marks a row that has not been chosen as a pivot yet
const UNPIVOTED: usize = usize::MAX;

/// Gilbert-Peierls LU: every column is a sparse triangular solve with the
/// columns of L found so far, then a pivot is chosen among the rows left.
///
/// Rows keep their original numbers until the end, so choosing a pivot moves
/// nothing. The columns that reach column `k` depend on the pivots chosen, so
/// they are found here by a search through L rather than taken from a symbolic
/// analysis made before any pivot was known.
fn gilbert_peierls_lu(
    n: usize,
    col_ptrs: &[i64],
    row_indices: &[i64],
    values: &[f64],
    options: &LuOptions,
    workspace: &mut LuWorkspace,
) -> Result<LuNumericResult> {
    validate_compressed(n, n, col_ptrs, row_indices, values.len())?;
    workspace.clear();
    let LuWorkspace {
        work,
        row_perm,
        row_perm_inv: position,
        visited,
        reach_stack: reach,
        l_values_buffer: l_values,
        l_row_indices_buffer: l_rows,
        u_values_buffer: u_values,
        u_row_indices_buffer: u_rows,
        ..
    } = workspace;
    position.fill(UNPIVOTED);

    let mut l_col_ptrs = vec![0i64; n + 1];
    let mut u_col_ptrs = vec![0i64; n + 1];
    let mut path: Vec<(usize, usize)> = Vec::with_capacity(n);
    let mut column: Vec<(i64, f64)> = Vec::new();
    let mut first_free = 0;

    let mut small_pivots = 0usize;
    let mut row_swaps = 0usize;
    let max_a = values.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let mut max_u_diag = 0.0f64;

    for k in 0..n {
        let entries = col_ptrs[k] as usize..col_ptrs[k + 1] as usize;

        // The rows column k can touch, each after the rows it updates
        reach.clear();
        for &row in &row_indices[entries.clone()] {
            let row = row as usize;
            if visited[row] {
                continue;
            }
            visited[row] = true;
            path.push((row, 0));
            while let Some((at, next)) = path.last_mut() {
                let children = match position[*at] {
                    UNPIVOTED => &[][..],
                    j => &l_rows[l_col_ptrs[j] as usize..l_col_ptrs[j + 1] as usize],
                };
                if let Some(&child) = children.get(*next) {
                    *next += 1;
                    let child = child as usize;
                    if !visited[child] {
                        visited[child] = true;
                        path.push((child, 0));
                    }
                } else {
                    reach.push(*at);
                    path.pop();
                }
            }
        }

        // Repeated entries of a column add up
        for (&row, &value) in row_indices[entries.clone()].iter().zip(&values[entries]) {
            work[row as usize] += value;
        }
        for &row in reach.iter().rev() {
            let j = position[row];
            if j != UNPIVOTED && work[row] != 0.0 {
                let span = l_col_ptrs[j] as usize..l_col_ptrs[j + 1] as usize;
                kernels::sparse_axpy(work[row], &l_values[span.clone()], &l_rows[span], work);
            }
        }

        // The largest remaining entry, or the diagonal one when it is large enough
        let mut pivot_row = UNPIVOTED;
        let mut largest = 0.0f64;
        for &row in reach.iter() {
            if position[row] == UNPIVOTED && work[row].abs() > largest {
                largest = work[row].abs();
                pivot_row = row;
            }
        }
        if position[k] == UNPIVOTED && work[k].abs() >= options.pivot_tolerance * largest {
            pivot_row = k;
        }
        if pivot_row == UNPIVOTED {
            while position[first_free] != UNPIVOTED {
                first_free += 1;
            }
            pivot_row = first_free;
        }

        let mut pivot = work[pivot_row];
        if pivot.is_nan() || pivot.abs() < options.pivot_threshold {
            if options.diagonal_shift > 0.0 && !pivot.is_nan() {
                pivot = options.diagonal_shift.copysign(pivot);
                small_pivots += 1;
            } else if options.check_zeros {
                return Err(Error::Internal(format!(
                    "Zero pivot at column {} (value: {})",
                    k, pivot
                )));
            }
        }
        max_u_diag = max_u_diag.max(pivot.abs());
        row_swaps += usize::from(pivot_row != k);

        column.clear();
        for &row in reach.iter() {
            let value = std::mem::take(&mut work[row]);
            visited[row] = false;
            if value == 0.0 || row == pivot_row {
                continue;
            }
            if position[row] != UNPIVOTED {
                column.push((position[row] as i64, value));
            } else if pivot != 0.0 {
                l_rows.push(row as i64);
                l_values.push(value / pivot);
            }
        }
        position[pivot_row] = k;
        row_perm[k] = pivot_row;
        l_col_ptrs[k + 1] = l_rows.len() as i64;

        column.sort_unstable_by_key(|&(row, _)| row);
        column.push((k as i64, pivot));
        u_rows.extend(column.iter().map(|&(row, _)| row));
        u_values.extend(column.iter().map(|&(_, value)| value));
        u_col_ptrs[k + 1] = u_rows.len() as i64;
    }

    // Number the rows of L by the order their pivots were chosen in
    for k in 0..n {
        let span = l_col_ptrs[k] as usize..l_col_ptrs[k + 1] as usize;
        column.clear();
        column.extend(
            l_rows[span.clone()]
                .iter()
                .zip(&l_values[span.clone()])
                .map(|(&row, &value)| (position[row as usize] as i64, value)),
        );
        column.sort_unstable_by_key(|&(row, _)| row);
        for (slot, &(row, value)) in span.zip(&column) {
            l_rows[slot] = row;
            l_values[slot] = value;
        }
    }

    Ok(LuNumericResult {
        l_col_ptrs,
        l_row_indices: l_rows.clone(),
        l_values: l_values.clone(),
        u_col_ptrs,
        u_row_indices: u_rows.clone(),
        u_values: u_values.clone(),
        row_perm: row_perm.clone(),
        row_perm_inv: position.clone(),
        small_pivots,
        row_swaps,
        pivot_growth: if max_a > 0.0 { max_u_diag / max_a } else { 1.0 },
    })
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Extract values as f64 from CSC matrix
fn extract_values_f64<R: Runtime<DType = DType>>(a: &CscData<R>) -> Result<Vec<f64>> {
    let dtype = a.values().dtype();
    match dtype {
        DType::F32 => Ok(a
            .values()
            .to_vec::<f32>()
            .iter()
            .map(|&x| x as f64)
            .collect()),
        DType::F64 => Ok(a.values().to_vec()),
        _ => Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu",
        }),
    }
}

/// Extract values as f64 from tensor
fn extract_values_f64_tensor<R: Runtime<DType = DType>>(t: &Tensor<R>) -> Result<Vec<f64>> {
    let dtype = t.dtype();
    match dtype {
        DType::F32 => Ok(t.to_vec::<f32>().iter().map(|&x| x as f64).collect()),
        DType::F64 => Ok(t.to_vec()),
        _ => Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu",
        }),
    }
}

/// Create L and U tensors from computed values
fn create_lu_tensors<R: Runtime<DType = DType>>(
    n: usize,
    l_col_ptrs: &[i64],
    l_row_indices: &[i64],
    l_values: &[f64],
    u_col_ptrs: &[i64],
    u_row_indices: &[i64],
    u_values: &[f64],
    dtype: DType,
    device: &R::Device,
) -> Result<(CscData<R>, CscData<R>)> {
    let l = match dtype {
        DType::F32 => {
            let l_values_f32: Vec<f32> = l_values.iter().map(|&x| x as f32).collect();
            CscData::<R>::from_slices(l_col_ptrs, l_row_indices, &l_values_f32, [n, n], device)?
        }
        DType::F64 => {
            CscData::<R>::from_slices(l_col_ptrs, l_row_indices, l_values, [n, n], device)?
        }
        _ => {
            return Err(Error::UnsupportedDType {
                dtype,
                op: "sparse_lu",
            });
        }
    };

    let u = match dtype {
        DType::F32 => {
            let u_values_f32: Vec<f32> = u_values.iter().map(|&x| x as f32).collect();
            CscData::<R>::from_slices(u_col_ptrs, u_row_indices, &u_values_f32, [n, n], device)?
        }
        DType::F64 => {
            CscData::<R>::from_slices(u_col_ptrs, u_row_indices, u_values, [n, n], device)?
        }
        _ => {
            return Err(Error::UnsupportedDType {
                dtype,
                op: "sparse_lu",
            });
        }
    };

    Ok((l, u))
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::cpu::CpuRuntime;

    fn create_test_matrix() -> CscData<CpuRuntime> {
        // Simple 4x4 matrix:
        // [4, 1, 0, 0]
        // [1, 4, 1, 0]
        // [0, 1, 4, 1]
        // [0, 0, 1, 4]
        let device = <CpuRuntime as crate::runtime::Runtime>::Device::default();

        // CSC format: column by column
        let col_ptrs = vec![0i64, 2, 5, 8, 10];
        let row_indices = vec![0i64, 1, 0, 1, 2, 1, 2, 3, 2, 3];
        let values = vec![4.0f64, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0, 1.0, 1.0, 4.0];

        CscData::from_slices(&col_ptrs, &row_indices, &values, [4, 4], &device).unwrap()
    }

    #[test]
    fn test_sparse_lu_simple() {
        let a = create_test_matrix();
        let options = LuOptions::default();

        let factors = sparse_lu_simple_cpu(&a, &options).unwrap();

        assert_eq!(factors.row_perm.len(), 4);
        assert_eq!(factors.row_perm_inv.len(), 4);

        // Verify L is lower triangular (stored in CSC)
        let l_col_ptrs: Vec<i64> = factors.l.col_ptrs().to_vec();
        for col in 0..4 {
            let start = l_col_ptrs[col] as usize;
            let end = l_col_ptrs[col + 1] as usize;
            let l_row_indices: Vec<i64> = factors.l.row_indices().to_vec();
            for idx in start..end {
                let row = l_row_indices[idx] as usize;
                assert!(row > col, "L should be strictly lower triangular");
            }
        }
    }

    #[test]
    fn test_sparse_lu_solve() {
        let a = create_test_matrix();
        let options = LuOptions::default();

        let factors = sparse_lu_simple_cpu(&a, &options).unwrap();

        // Create test RHS: b = A * [1, 2, 3, 4]^T
        // b = [4*1+1*2, 1*1+4*2+1*3, 1*2+4*3+1*4, 1*3+4*4] = [6, 12, 18, 19]
        let device = <CpuRuntime as crate::runtime::Runtime>::Device::default();
        let b =
            Tensor::<CpuRuntime>::from_slice(&[6.0f64, 12.0, 18.0, 19.0], &[4], &device).unwrap();

        let x = sparse_lu_solve_cpu(&factors, &b).unwrap();

        let x_vec: Vec<f64> = x.to_vec();
        let expected = vec![1.0, 2.0, 3.0, 4.0];

        for i in 0..4 {
            assert!(
                (x_vec[i] - expected[i]).abs() < 1e-10,
                "x[{}] = {}, expected {}",
                i,
                x_vec[i],
                expected[i]
            );
        }
    }

    #[test]
    fn test_sparse_lu_with_symbolic() {
        let a = create_test_matrix();

        // Create a simple symbolic structure
        let symbolic = LuSymbolic {
            n: 4,
            etree: vec![1, 2, 3, 4],
            post_order: vec![0, 1, 2, 3],
            reach: vec![vec![], vec![0], vec![0, 1], vec![0, 1, 2]],
            l_col_ptrs: vec![0, 1, 2, 3, 3],
            l_row_indices: vec![1, 2, 3],
            u_col_ptrs: vec![0, 1, 3, 6, 10],
            u_row_indices: vec![0, 0, 1, 0, 1, 2, 0, 1, 2, 3],
            workspace_size: 4,
        };

        let options = LuOptions::default();
        let (_factors, metrics) = sparse_lu_cpu_with_metrics(&a, &symbolic, &options).unwrap();

        assert_eq!(metrics.original_nnz, 10);
        assert!(metrics.fill_ratio >= 1.0);
    }

    #[test]
    fn test_sparse_lu_with_workspace() {
        let a = create_test_matrix();

        // Create a simple symbolic structure
        let symbolic = LuSymbolic {
            n: 4,
            etree: vec![1, 2, 3, 4],
            post_order: vec![0, 1, 2, 3],
            reach: vec![vec![], vec![0], vec![0, 1], vec![0, 1, 2]],
            l_col_ptrs: vec![0, 1, 2, 3, 3],
            l_row_indices: vec![1, 2, 3],
            u_col_ptrs: vec![0, 1, 3, 6, 10],
            u_row_indices: vec![0, 0, 1, 0, 1, 2, 0, 1, 2, 3],
            workspace_size: 4,
        };

        let options = LuOptions::default();

        // Create workspace
        let mut workspace = LuWorkspace::new(4, &symbolic);

        // First factorization
        let factors1 =
            sparse_lu_cpu_with_workspace(&a, &symbolic, &options, &mut workspace).unwrap();

        // Verify factorization works
        assert_eq!(factors1.row_perm.len(), 4);

        // Create a modified matrix with same pattern but different values
        let device = <CpuRuntime as crate::runtime::Runtime>::Device::default();
        let col_ptrs = vec![0i64, 2, 5, 8, 10];
        let row_indices = vec![0i64, 1, 0, 1, 2, 1, 2, 3, 2, 3];
        // Different values: multiply all by 2
        let values = vec![8.0f64, 2.0, 2.0, 8.0, 2.0, 2.0, 8.0, 2.0, 2.0, 8.0];
        let a2 =
            CscData::<CpuRuntime>::from_slices(&col_ptrs, &row_indices, &values, [4, 4], &device)
                .unwrap();

        // Second factorization - reuses workspace (no allocations!)
        let factors2 =
            sparse_lu_cpu_with_workspace(&a2, &symbolic, &options, &mut workspace).unwrap();

        // Verify second factorization also works
        assert_eq!(factors2.row_perm.len(), 4);

        // Verify workspace dimension check
        let mut wrong_workspace = LuWorkspace::new(3, &LuSymbolic::identity(3));
        let result = sparse_lu_cpu_with_workspace(&a, &symbolic, &options, &mut wrong_workspace);
        assert!(
            result.is_err(),
            "Should fail with wrong workspace dimension"
        );
    }

    #[test]
    fn test_sparse_lu_workspace_solve() {
        let a = create_test_matrix();

        // Create a simple symbolic structure
        let symbolic = LuSymbolic {
            n: 4,
            etree: vec![1, 2, 3, 4],
            post_order: vec![0, 1, 2, 3],
            reach: vec![vec![], vec![0], vec![0, 1], vec![0, 1, 2]],
            l_col_ptrs: vec![0, 1, 2, 3, 3],
            l_row_indices: vec![1, 2, 3],
            u_col_ptrs: vec![0, 1, 3, 6, 10],
            u_row_indices: vec![0, 0, 1, 0, 1, 2, 0, 1, 2, 3],
            workspace_size: 4,
        };

        let options = LuOptions::default();
        let mut workspace = LuWorkspace::new(4, &symbolic);

        let factors =
            sparse_lu_cpu_with_workspace(&a, &symbolic, &options, &mut workspace).unwrap();

        // Solve: b = A * [1, 2, 3, 4]^T = [6, 12, 18, 19]
        let device = <CpuRuntime as crate::runtime::Runtime>::Device::default();
        let b =
            Tensor::<CpuRuntime>::from_slice(&[6.0f64, 12.0, 18.0, 19.0], &[4], &device).unwrap();

        let x = sparse_lu_solve_cpu(&factors, &b).unwrap();

        let x_vec: Vec<f64> = x.to_vec();
        let expected = vec![1.0, 2.0, 3.0, 4.0];

        for i in 0..4 {
            assert!(
                (x_vec[i] - expected[i]).abs() < 1e-10,
                "x[{}] = {}, expected {}",
                i,
                x_vec[i],
                expected[i]
            );
        }
    }
}
