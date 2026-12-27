//! Activation function helpers
//!
//! This module contains helper types and functions for activation operations.
//! The actual operations are defined in the `TensorOps` trait.

use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::{Runtime, validate_binary_dtypes};
use crate::tensor::Tensor;

/// Activation function kind
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ActivationKind {
    /// ReLU: max(0, x)
    ReLU,
    /// LeakyReLU: max(alpha * x, x) where alpha < 1
    LeakyReLU,
    /// Sigmoid: 1 / (1 + exp(-x))
    Sigmoid,
    /// Tanh: hyperbolic tangent
    Tanh,
    /// GELU: Gaussian Error Linear Unit
    GELU,
    /// SiLU/Swish: x * sigmoid(x)
    SiLU,
    /// Softplus: log(1 + exp(x))
    Softplus,
    /// Mish: x * tanh(softplus(x))
    Mish,
}

/// Normalize softmax dimension (handle negative index)
pub fn normalize_softmax_dim(ndim: usize, dim: isize) -> Option<usize> {
    if dim >= 0 {
        let d = dim as usize;
        if d < ndim { Some(d) } else { None }
    } else {
        let d = ndim as isize + dim;
        if d >= 0 { Some(d as usize) } else { None }
    }
}

/// Checks that `grad` and `output` of a softmax backward pass have one shape and
/// one dtype. The kernels read both by the extents of `grad`.
///
/// # Errors
///
/// [`Error::ShapeMismatch`] or [`Error::DTypeMismatch`] when they differ.
pub fn validate_softmax_bwd<R: Runtime<DType = DType>>(
    grad: &Tensor<R>,
    output: &Tensor<R>,
) -> Result<()> {
    if grad.shape() != output.shape() {
        return Err(Error::ShapeMismatch {
            expected: grad.shape().to_vec(),
            got: output.shape().to_vec(),
        });
    }
    validate_binary_dtypes(grad, output).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_softmax_dim() {
        assert_eq!(normalize_softmax_dim(3, 1), Some(1));
        assert_eq!(normalize_softmax_dim(3, -1), Some(2));
        assert_eq!(normalize_softmax_dim(3, 3), None);
        assert_eq!(normalize_softmax_dim(3, -4), None);
    }
}
