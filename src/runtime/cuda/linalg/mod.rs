//! CUDA implementation of linear algebra algorithms
//!
//! This module implements the [`LinearAlgebraAlgorithms`] trait for CUDA.
//! All algorithms follow the exact specification in the trait documentation
//! to ensure backend parity with CPU/WebGPU implementations.
//!
//! Native CUDA kernels are used - NO cuSOLVER dependency.

mod banded;
mod decompositions;
mod dense;
pub(crate) mod helpers;
mod matrix_ops;
mod solvers;
mod statistics;
mod tensor_decompose;

mod linear_algebra_algorithms;
mod matrix_functions_algorithms;

#[cfg(test)]
mod test_support;
