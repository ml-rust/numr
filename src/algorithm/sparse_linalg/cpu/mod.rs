//! CPU implementations of sparse linear algebra algorithms
//!
//! These implementations use sequential row-by-row algorithms optimized for CPU.
//! GPU backends would use level-scheduled parallel kernels instead.

mod ic0;
mod ilu0;
mod iluk;
mod triangular_solve;

pub use ic0::ic0_cpu;
pub use ilu0::{ilu0_cpu, ilu0_numeric_cpu, ilu0_symbolic_cpu};
pub use iluk::{iluk_cpu, iluk_numeric_cpu, iluk_symbolic_cpu};
pub use triangular_solve::sparse_solve_triangular_cpu;

use std::any::TypeId;
use std::ops::Deref;

use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::runtime::Runtime;
use crate::runtime::cpu::CpuRuntime;
use crate::tensor::Tensor;

/// Validate dtype for sparse linear algebra (CPU supports F32 and F64)
pub fn validate_cpu_dtype(dtype: DType) -> Result<()> {
    if dtype != DType::F32 && dtype != DType::F64 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_linalg_cpu",
        });
    }
    Ok(())
}

/// Host slice view over a tensor: zero-copy on `CpuRuntime`, falls back to `to_vec()` otherwise.
pub(super) enum HostSlice<'a, R: Runtime, T: Element> {
    Borrowed(&'a [T]),
    Contiguous {
        _tensor: Tensor<R>,
        ptr: *const T,
        len: usize,
    },
    Owned(Vec<T>),
}

impl<'a, R: Runtime<DType = DType>, T: Element> HostSlice<'a, R, T> {
    pub(super) fn from_tensor(tensor: &'a Tensor<R>) -> Result<Self> {
        if tensor.dtype() != T::DTYPE {
            return Err(Error::DTypeMismatch {
                lhs: T::DTYPE,
                rhs: tensor.dtype(),
            });
        }
        if TypeId::of::<R>() == TypeId::of::<CpuRuntime>() {
            let len = tensor.numel();
            if len == 0 {
                return Ok(Self::Borrowed(&[]));
            }
            if tensor.is_contiguous() {
                // SAFETY: `R` is `CpuRuntime`, dtype matches `T::DTYPE`, and storage is contiguous.
                let slice = unsafe { std::slice::from_raw_parts(tensor.ptr() as *const T, len) };
                Ok(Self::Borrowed(slice))
            } else {
                let contig = tensor.contiguous()?;
                let ptr = contig.ptr() as *const T;
                Ok(Self::Contiguous {
                    _tensor: contig,
                    ptr,
                    len,
                })
            }
        } else {
            Ok(Self::Owned(tensor.to_vec()))
        }
    }
}

impl<R: Runtime, T: Element> Deref for HostSlice<'_, R, T> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        match self {
            Self::Borrowed(s) => s,
            Self::Contiguous { ptr, len, .. } => {
                if *len == 0 {
                    &[]
                } else {
                    // SAFETY: `_tensor` keeps the contiguous CPU storage alive for `&self`.
                    unsafe { std::slice::from_raw_parts(*ptr, *len) }
                }
            }
            Self::Owned(v) => v.as_slice(),
        }
    }
}

/// Column indices and values of a CSR matrix with every row in column order,
/// which the factorizations rely on and the format does not promise
fn sorted_rows(row_ptrs: &[i64], col_indices: &[i64], values: Vec<f64>) -> (Vec<i64>, Vec<f64>) {
    let mut columns = col_indices.to_vec();
    let mut values = values;
    for row in row_ptrs.windows(2) {
        let span = row[0] as usize..row[1] as usize;
        if columns[span.clone()].is_sorted() {
            continue;
        }
        let mut entries: Vec<(i64, f64)> = columns[span.clone()]
            .iter()
            .copied()
            .zip(values[span.clone()].iter().copied())
            .collect();
        entries.sort_by_key(|&(column, _)| column);
        for (slot, (column, value)) in span.zip(entries) {
            columns[slot] = column;
            values[slot] = value;
        }
    }
    (columns, values)
}
