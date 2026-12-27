//! Real Schur form to complex Schur form

use super::super::super::{CpuClient, CpuRuntime};
use super::super::dense;
use crate::algorithm::linalg::{
    ComplexSchurDecomposition, SchurDecomposition, linalg_demote, linalg_promote,
    validate_linalg_dtype, validate_square_matrix,
};
use crate::error::{Error, Result};

/// Turn the 2x2 blocks of a real Schur form into complex eigenvalues on the diagonal
pub fn rsf2csf_impl(
    client: &CpuClient,
    schur: &SchurDecomposition<CpuRuntime>,
) -> Result<ComplexSchurDecomposition<CpuRuntime>> {
    validate_linalg_dtype(schur.t.dtype())?;
    let n = validate_square_matrix(schur.t.shape())?;
    if schur.z.shape() != [n, n] {
        return Err(Error::ShapeMismatch {
            expected: vec![n, n],
            got: schur.z.shape().to_vec(),
        });
    }
    let (t, dtype) = linalg_promote(client, &schur.t)?;
    let (z, _) = linalg_promote(client, &schur.z)?;
    let form = dense::complex_schur(&dense::read(&z)?, &dense::read(&t)?, n);
    let (z_real, z_imag) = dense::write_parts(&form.z, &[n, n], &t)?;
    let (t_real, t_imag) = dense::write_parts(&form.t, &[n, n], &t)?;
    Ok(ComplexSchurDecomposition {
        z_real: linalg_demote(client, z_real, dtype)?,
        z_imag: linalg_demote(client, z_imag, dtype)?,
        t_real: linalg_demote(client, t_real, dtype)?,
        t_imag: linalg_demote(client, t_imag, dtype)?,
    })
}

#[cfg(test)]
mod tests {
    use super::super::test_support::*;
    use super::*;
    use crate::algorithm::linalg::LinearAlgebraAlgorithms;
    use crate::runtime::RuntimeClient;
    use crate::tensor::Tensor;

    #[test]
    fn test_rsf2csf_1x1_real_eigenvalue() {
        let client = create_client();
        let device = client.device();

        let t = Tensor::<CpuRuntime>::from_slice(&[3.0f64], &[1, 1], device).unwrap();
        let z = Tensor::<CpuRuntime>::from_slice(&[1.0f64], &[1, 1], device).unwrap();
        let schur = SchurDecomposition { z, t };

        let result = client.rsf2csf(&schur).unwrap();

        let t_real: Vec<f64> = result.t_real.to_vec();
        let t_imag: Vec<f64> = result.t_imag.to_vec();

        assert_close(t_real[0], 3.0, 1e-10);
        assert_close(t_imag[0], 0.0, 1e-10);
    }

    #[test]
    fn test_rsf2csf_2x2_complex_block() {
        let client = create_client();
        let device = client.device();

        // 2x2 block with complex eigenvalues: eigenvalues are 2 ± i
        let t =
            Tensor::<CpuRuntime>::from_slice(&[2.0f64, -1.0, 1.0, 2.0], &[2, 2], device).unwrap();
        let z =
            Tensor::<CpuRuntime>::from_slice(&[1.0f64, 0.0, 0.0, 1.0], &[2, 2], device).unwrap();
        let schur = SchurDecomposition { z, t };

        let result = client.rsf2csf(&schur).unwrap();

        let t_real: Vec<f64> = result.t_real.to_vec();
        let t_imag: Vec<f64> = result.t_imag.to_vec();

        // Diagonal should have eigenvalues 2 + i and 2 - i
        assert_close(t_real[0], 2.0, 1e-6);
        assert_close(t_imag[0], 1.0, 1e-6);
        assert_close(t_real[3], 2.0, 1e-6);
        assert_close(t_imag[3], -1.0, 1e-6);

        // Subdiagonal should be zero
        assert_close(t_real[2], 0.0, 1e-10);
        assert_close(t_imag[2], 0.0, 1e-10);
    }

    #[test]
    fn test_rsf2csf_empty_matrix() {
        let client = create_client();
        let device = client.device();

        let t = Tensor::<CpuRuntime>::from_slice(&[] as &[f64], &[0, 0], device).unwrap();
        let z = Tensor::<CpuRuntime>::from_slice(&[] as &[f64], &[0, 0], device).unwrap();
        let schur = SchurDecomposition { z, t };

        let result = client.rsf2csf(&schur).unwrap();
        assert_eq!(result.t_real.shape(), &[0, 0]);
    }
}
