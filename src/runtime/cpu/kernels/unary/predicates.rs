//! Element-wise NaN/Inf/finite predicate kernels.

use crate::dtype::{Complex64, Complex128, DType, Element};

/// Check for NaN values element-wise
///
/// Returns 1 (u8) if the value is NaN (either component for complex), 0 otherwise.
///
/// # Safety
/// - `a` must be valid pointer to `len` elements
/// - `out` must be valid pointer to `len` u8 elements
#[inline]
pub unsafe fn isnan_kernel<T: Element>(a: *const T, out: *mut u8, len: usize) {
    let out_slice = std::slice::from_raw_parts_mut(out, len);
    match T::DTYPE {
        DType::Complex64 => {
            let a_slice = std::slice::from_raw_parts(a as *const Complex64, len);
            for (o, z) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if z.re.is_nan() || z.im.is_nan() { 1 } else { 0 };
            }
        }
        DType::Complex128 => {
            let a_slice = std::slice::from_raw_parts(a as *const Complex128, len);
            for (o, z) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if z.re.is_nan() || z.im.is_nan() { 1 } else { 0 };
            }
        }
        d if d.is_int() || d == DType::Bool => {
            out_slice.fill(0);
        }
        _ => {
            let a_slice = std::slice::from_raw_parts(a, len);
            for (o, x) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if x.to_f64().is_nan() { 1 } else { 0 };
            }
        }
    }
}

/// Check for Inf values element-wise
///
/// Returns 1 (u8) if the value is infinite (positive or negative, either component
/// for complex), 0 otherwise.
///
/// # Safety
/// - `a` must be valid pointer to `len` elements
/// - `out` must be valid pointer to `len` u8 elements
#[inline]
pub unsafe fn isinf_kernel<T: Element>(a: *const T, out: *mut u8, len: usize) {
    let out_slice = std::slice::from_raw_parts_mut(out, len);
    match T::DTYPE {
        DType::Complex64 => {
            let a_slice = std::slice::from_raw_parts(a as *const Complex64, len);
            for (o, z) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if z.re.is_infinite() || z.im.is_infinite() {
                    1
                } else {
                    0
                };
            }
        }
        DType::Complex128 => {
            let a_slice = std::slice::from_raw_parts(a as *const Complex128, len);
            for (o, z) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if z.re.is_infinite() || z.im.is_infinite() {
                    1
                } else {
                    0
                };
            }
        }
        d if d.is_int() || d == DType::Bool => {
            out_slice.fill(0);
        }
        _ => {
            let a_slice = std::slice::from_raw_parts(a, len);
            for (o, x) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if x.to_f64().is_infinite() { 1 } else { 0 };
            }
        }
    }
}

/// Check for finite values element-wise
///
/// Returns 1 (u8) if the value is finite (neither NaN nor Inf, both components
/// for complex), 0 otherwise.
///
/// # Safety
/// - `a` must be valid pointer to `len` elements
/// - `out` must be valid pointer to `len` u8 elements
#[inline]
pub unsafe fn isfinite_kernel<T: Element>(a: *const T, out: *mut u8, len: usize) {
    let out_slice = std::slice::from_raw_parts_mut(out, len);
    match T::DTYPE {
        DType::Complex64 => {
            let a_slice = std::slice::from_raw_parts(a as *const Complex64, len);
            for (o, z) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if z.re.is_finite() && z.im.is_finite() {
                    1
                } else {
                    0
                };
            }
        }
        DType::Complex128 => {
            let a_slice = std::slice::from_raw_parts(a as *const Complex128, len);
            for (o, z) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if z.re.is_finite() && z.im.is_finite() {
                    1
                } else {
                    0
                };
            }
        }
        d if d.is_int() || d == DType::Bool => {
            out_slice.fill(1);
        }
        _ => {
            let a_slice = std::slice::from_raw_parts(a, len);
            for (o, x) in out_slice.iter_mut().zip(a_slice.iter()) {
                *o = if x.to_f64().is_finite() { 1 } else { 0 };
            }
        }
    }
}
