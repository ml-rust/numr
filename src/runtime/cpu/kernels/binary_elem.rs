//! Element rule shared by the strided and flat binary kernels.

use super::binary_int::binary_int_elem;
use super::ipow::pow_elem;
use super::unary::complex_div;
use crate::dtype::{Complex64, Complex128, DType, Element};
use crate::ops::BinaryOp;

/// Element division with Smith's scaled complex division for `Complex64`/`Complex128`.
#[inline(always)]
pub(super) fn div_elem<T: Element>(a_val: T, b_val: T) -> T {
    match T::DTYPE {
        DType::Complex64 => {
            let a: Complex64 = bytemuck::cast(a_val);
            let b: Complex64 = bytemuck::cast(b_val);
            let (qr, qi) = complex_div(a.re as f64, a.im as f64, b.re as f64, b.im as f64);
            bytemuck::cast(Complex64::new(qr as f32, qi as f32))
        }
        DType::Complex128 => {
            let a: Complex128 = bytemuck::cast(a_val);
            let b: Complex128 = bytemuck::cast(b_val);
            let (qr, qi) = complex_div(a.re, a.im, b.re, b.im);
            bytemuck::cast(Complex128::new(qr, qi))
        }
        _ => a_val / b_val,
    }
}

/// One strided binary element, with the wrapping integer path first.
#[inline(always)]
pub(super) fn binary_elem<T: Element>(op: BinaryOp, a_val: T, b_val: T) -> T {
    // Integer dtypes take the wrapping path; see `binary_int`.
    match binary_int_elem(op, a_val, b_val) {
        Some(v) => v,
        None => match op {
            BinaryOp::Add => a_val + b_val,
            BinaryOp::Sub => a_val - b_val,
            BinaryOp::Mul => a_val * b_val,
            BinaryOp::Div => div_elem(a_val, b_val),
            BinaryOp::Pow => pow_elem(a_val, b_val),
            BinaryOp::Max => {
                if a_val > b_val {
                    a_val
                } else {
                    b_val
                }
            }
            BinaryOp::Min => {
                if a_val < b_val {
                    a_val
                } else {
                    b_val
                }
            }
            BinaryOp::Atan2 => T::from_f64(a_val.to_f64().atan2(b_val.to_f64())),
        },
    }
}
