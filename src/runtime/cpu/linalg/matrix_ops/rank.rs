//! Matrix rank by the singular values

use super::super::super::{CpuClient, CpuRuntime};
use super::super::dense;
use crate::algorithm::linalg::{linalg_promote, validate_linalg_dtype, validate_matrix_2d};
use crate::dtype::DType;
use crate::error::Result;
use crate::tensor::Tensor;

/// The number of singular values above `tol`, by default the rounding error of
/// the largest: `max(m, n) * epsilon * largest`
pub fn matrix_rank_impl(
    client: &CpuClient,
    a: &Tensor<CpuRuntime>,
    tol: Option<f64>,
) -> Result<Tensor<CpuRuntime>> {
    validate_linalg_dtype(a.dtype())?;
    let (a, _) = linalg_promote(client, a)?;
    let (m, n) = validate_matrix_2d(a.shape())?;
    let s = dense::svd(&dense::read(&a)?, m, n)?.s;
    let epsilon = match a.dtype() {
        DType::F32 => f64::from(f32::EPSILON),
        _ => f64::EPSILON,
    };
    let largest = s.first().copied().unwrap_or(0.0);
    let tol = tol.unwrap_or(m.max(n) as f64 * epsilon * largest);
    let rank = s.iter().filter(|&&s| s > tol).count() as i64;
    Tensor::from_slice(&[rank], &[], a.device())
}

#[cfg(test)]
mod tests {
    use super::super::super::test_support::*;
    use super::*;
    use crate::algorithm::LinearAlgebraAlgorithms;
    use crate::runtime::RuntimeClient;

    #[test]
    fn test_matrix_rank_full_rank() {
        let client = create_client();
        let device = client.device();

        // Full rank 2x2 matrix
        let a =
            Tensor::<CpuRuntime>::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2], device).unwrap();

        let rank = client.matrix_rank(&a, None).unwrap();
        let rank_val: Vec<i64> = rank.to_vec();

        assert_eq!(rank_val[0], 2, "Full rank 2x2 matrix should have rank 2");
    }

    #[test]
    fn test_matrix_rank_rank_deficient() {
        let client = create_client();
        let device = client.device();

        // Rank-deficient 2x2 matrix: second row is multiple of first
        // [[1, 2], [2, 4]] has rank 1
        let a =
            Tensor::<CpuRuntime>::from_slice(&[1.0f32, 2.0, 2.0, 4.0], &[2, 2], device).unwrap();

        let rank = client.matrix_rank(&a, None).unwrap();
        let rank_val: Vec<i64> = rank.to_vec();

        assert_eq!(rank_val[0], 1, "Rank-deficient matrix should have rank 1");
    }
}
