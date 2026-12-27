//! LU, Cholesky, and QR decomposition implementations

use super::super::jacobi::LinalgElement;
use super::super::{CpuClient, CpuRuntime};
use super::dense;
use crate::algorithm::linalg::{
    CholeskyDecomposition, LuDecomposition, QrDecomposition, linalg_demote, linalg_promote,
    validate_linalg_dtype, validate_matrix_2d, validate_square_matrix,
};
use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::runtime::RuntimeClient;
use crate::runtime::host_vec;
use crate::tensor::Tensor;

/// LU decomposition with partial pivoting (Doolittle algorithm)
///
/// An error for a singular matrix.
pub fn lu_decompose_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
) -> Result<LuDecomposition<CpuRuntime>> {
    match factor(client, a)? {
        (_, true) => Err(Error::Internal("Matrix is singular".to_string())),
        (lu, false) => Ok(lu),
    }
}

/// The LU decomposition of any matrix, and whether it is singular: a pivot no
/// larger than the rounding error of its column.
pub fn factor(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
) -> Result<(LuDecomposition<CpuRuntime>, bool)> {
    validate_linalg_dtype(a.dtype())?;
    let (a, original_dtype) = linalg_promote(client, a)?;
    let (m, n) = validate_matrix_2d(a.shape())?;

    let (result, singular) = match a.dtype() {
        DType::F32 => lu_decompose_typed::<f32>(client, &a, m, n),
        DType::F64 => lu_decompose_typed::<f64>(client, &a, m, n),
        _ => unreachable!(),
    }?;

    let lu = LuDecomposition {
        lu: linalg_demote(client, result.lu, original_dtype)?,
        pivots: result.pivots,
        num_swaps: result.num_swaps,
    };
    Ok((lu, singular))
}

fn lu_decompose_typed<T: Element + LinalgElement>(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    m: usize,
    n: usize,
) -> Result<(LuDecomposition<CpuRuntime>, bool)> {
    let device = client.device();
    let k = m.min(n);

    // Copy input to working buffer (will be modified in-place)
    let lu_data: Vec<T> = host_vec(&a)?;
    let mut lu: Vec<T> = lu_data;
    let mut pivots: Vec<i64> = vec![0; k];
    let mut num_swaps = 0usize;
    let mut singular = false;
    let mut largest = vec![0.0f64; n];
    for row in lu.chunks_exact(n.max(1)) {
        for (most, v) in largest.iter_mut().zip(row) {
            *most = most.max(v.to_f64().abs());
        }
    }

    // LU decomposition with partial pivoting
    for col in 0..k {
        // Find pivot: max absolute value in column col, rows col..m
        let mut pivot_row = col;
        let mut max_val = lu[col * n + col].abs_val();

        for row in (col + 1)..m {
            let val = lu[row * n + col].abs_val();
            if val > max_val {
                max_val = val;
                pivot_row = row;
            }
        }

        pivots[col] = pivot_row as i64;

        // Swap rows if needed
        if pivot_row != col {
            for j in 0..n {
                lu.swap(col * n + j, pivot_row * n + j);
            }
            num_swaps += 1;
        }

        let pivot = lu[col * n + col];
        singular |= pivot.to_f64().abs() <= T::epsilon_val() * largest[col];
        if pivot.to_f64() == 0.0 {
            // The column below it is zero too.
            continue;
        }

        // Compute multipliers (L column)
        for row in (col + 1)..m {
            lu[row * n + col] = lu[row * n + col] / pivot;
        }

        // Update trailing submatrix
        for row in (col + 1)..m {
            let multiplier = lu[row * n + col];
            for j in (col + 1)..n {
                let update = multiplier * lu[col * n + j];
                lu[row * n + j] = lu[row * n + j] - update;
            }
        }
    }

    // Create output tensors
    let lu_tensor = Tensor::<CpuRuntime>::from_slice(&lu, &[m, n], device)?;
    let pivots_tensor = Tensor::<CpuRuntime>::from_slice(&pivots, &[k], device)?;

    let lu = LuDecomposition {
        lu: lu_tensor,
        pivots: pivots_tensor,
        num_swaps,
    };
    Ok((lu, singular))
}

/// Cholesky decomposition (Cholesky-Banachiewicz algorithm)
pub fn cholesky_decompose_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
) -> Result<CholeskyDecomposition<CpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (a, original_dtype) = linalg_promote(client, a)?;
    let n = validate_square_matrix(a.shape())?;

    let result = match a.dtype() {
        DType::F32 => cholesky_decompose_typed::<f32>(client, &a, n),
        DType::F64 => cholesky_decompose_typed::<f64>(client, &a, n),
        _ => unreachable!(),
    }?;

    Ok(CholeskyDecomposition {
        l: linalg_demote(client, result.l, original_dtype)?,
    })
}

fn cholesky_decompose_typed<T: Element + LinalgElement>(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    n: usize,
) -> Result<CholeskyDecomposition<CpuRuntime>> {
    let device = client.device();
    let a_data: Vec<T> = host_vec(&a)?;
    let mut l: Vec<T> = vec![T::zero(); n * n];

    for i in 0..n {
        // Compute diagonal element
        let mut sum_sq = T::zero();
        for k in 0..i {
            sum_sq = sum_sq + l[i * n + k] * l[i * n + k];
        }

        let diag = a_data[i * n + i] - sum_sq;
        if diag.to_f64() <= 0.0 {
            return Err(Error::Internal(
                "Matrix is not positive definite".to_string(),
            ));
        }
        l[i * n + i] = diag.sqrt_val();

        // Compute off-diagonal elements in column i
        for j in (i + 1)..n {
            let mut sum_prod = T::zero();
            for k in 0..i {
                sum_prod = sum_prod + l[j * n + k] * l[i * n + k];
            }
            l[j * n + i] = (a_data[j * n + i] - sum_prod) / l[i * n + i];
        }
    }

    let l_tensor = Tensor::<CpuRuntime>::from_slice(&l, &[n, n], device)?;
    Ok(CholeskyDecomposition { l: l_tensor })
}

/// QR decomposition using Householder reflections
pub fn qr_decompose_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    thin: bool,
) -> Result<QrDecomposition<CpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (a, dtype) = linalg_promote(client, a)?;
    let (m, n) = validate_matrix_2d(a.shape())?;
    let rows = if thin { m.min(n) } else { m };
    let (q, r) = dense::qr(dense::read(&a)?, (m, n), rows);
    let out =
        |v: &[f64], shape: &[usize]| linalg_demote(client, dense::write(v, shape, &a)?, dtype);
    Ok(QrDecomposition {
        q: out(&q, &[m, rows])?,
        r: out(&r, &[rows, n])?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::algorithm::LinearAlgebraAlgorithms;
    use crate::algorithm::linalg::decompositions::qr_check;

    #[test]
    fn qr_reconstructs_every_shape() {
        let client = create_client();
        for &(m, n, thin) in qr_check::CASES {
            let values = qr_check::matrix(m, n);
            let a = Tensor::<CpuRuntime>::from_slice(&values, &[m, n], client.device()).unwrap();
            let qr = if thin {
                client.qr_decompose_thin(&a).unwrap()
            } else {
                client.qr_decompose(&a).unwrap()
            };
            qr_check::assert_holds(
                &values,
                (m, n, thin),
                (qr.q.shape(), &qr.q.to_vec::<f32>()),
                (qr.r.shape(), &qr.r.to_vec::<f32>()),
            );
        }
    }

    #[test]
    fn test_lu_decomposition_2x2() {
        let client = create_client();
        let device = client.device();

        // A = [[4, 3], [6, 3]]
        let a =
            Tensor::<CpuRuntime>::from_slice(&[4.0f32, 3.0, 6.0, 3.0], &[2, 2], device).unwrap();

        let lu = client.lu_decompose(&a).unwrap();

        // Verify dimensions
        assert_eq!(lu.lu.shape(), &[2, 2]);
        assert_eq!(lu.pivots.shape(), &[2]);
    }

    #[test]
    fn test_lu_decomposition_3x3() {
        let client = create_client();
        let device = client.device();

        // A = [[2, -1, 0], [-1, 2, -1], [0, -1, 2]] (tridiagonal matrix)
        let a = Tensor::<CpuRuntime>::from_slice(
            &[2.0f32, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 2.0],
            &[3, 3],
            device,
        )
        .unwrap();

        let result = client.lu_decompose(&a);
        assert!(result.is_ok());

        let lu = result.unwrap();
        assert_eq!(lu.lu.shape(), &[3, 3]);
        assert_eq!(lu.pivots.shape(), &[3]);
    }

    #[test]
    fn test_cholesky_2x2() {
        let client = create_client();
        let device = client.device();

        // A = [[4, 2], [2, 2]] - symmetric positive definite
        // L = [[2, 0], [1, 1]]
        let a =
            Tensor::<CpuRuntime>::from_slice(&[4.0f32, 2.0, 2.0, 2.0], &[2, 2], device).unwrap();

        let chol = client.cholesky_decompose(&a).unwrap();
        let l_data: Vec<f32> = chol.l.to_vec();

        // Check L is approximately [[2, 0], [1, 1]]
        assert!((l_data[0] - 2.0).abs() < 1e-5); // L[0,0]
        assert!((l_data[1]).abs() < 1e-5); // L[0,1] = 0
        assert!((l_data[2] - 1.0).abs() < 1e-5); // L[1,0]
        assert!((l_data[3] - 1.0).abs() < 1e-5); // L[1,1]
    }

    #[test]
    fn test_qr_decomposition_2x2() {
        let client = create_client();
        let device = client.device();

        // A = [[1, 2], [3, 4]]
        let a =
            Tensor::<CpuRuntime>::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2], device).unwrap();

        let qr = client.qr_decompose(&a).unwrap();

        // Check dimensions
        assert_eq!(qr.q.shape(), &[2, 2]);
        assert_eq!(qr.r.shape(), &[2, 2]);

        // Q should be orthogonal: Q^T @ Q ≈ I
        let q_data: Vec<f32> = qr.q.to_vec();
        // Check Q^T @ Q diagonal is ~1 and off-diagonal is ~0
        let q00 = q_data[0];
        let q01 = q_data[1];
        let q10 = q_data[2];
        let q11 = q_data[3];

        let qtq_00 = q00 * q00 + q10 * q10; // Should be 1
        let qtq_11 = q01 * q01 + q11 * q11; // Should be 1
        let qtq_01 = q00 * q01 + q10 * q11; // Should be 0

        assert!(
            (qtq_00 - 1.0).abs() < 1e-4,
            "Q^T@Q[0,0] = {} should be 1",
            qtq_00
        );
        assert!(
            (qtq_11 - 1.0).abs() < 1e-4,
            "Q^T@Q[1,1] = {} should be 1",
            qtq_11
        );
        assert!((qtq_01).abs() < 1e-4, "Q^T@Q[0,1] = {} should be 0", qtq_01);

        // R should be upper triangular (R[1,0] = 0)
        let r_data: Vec<f32> = qr.r.to_vec();
        assert!((r_data[2]).abs() < 1e-4, "R[1,0] should be 0");
    }
}
