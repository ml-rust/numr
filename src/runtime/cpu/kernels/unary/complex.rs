//! Complex number unary operation kernels
//!
//! Provides element-wise unary operations for Complex64 and Complex128 types,
//! operating on interleaved (re, im) pairs.

use crate::ops::UnaryOp;

/// Complex64 unary operations operating on (re, im) pairs stored as f32
/// `len` is the number of complex elements; memory has `2*len` f32 values
#[inline]
pub(super) unsafe fn unary_op_complex64(op: UnaryOp, a: *const f32, out: *mut f32, len: usize) {
    let a_pairs = std::slice::from_raw_parts(a, len * 2);
    let out_pairs = std::slice::from_raw_parts_mut(out, len * 2);

    for i in 0..len {
        let re = a_pairs[2 * i] as f64;
        let im = a_pairs[2 * i + 1] as f64;
        let (ore, oim) = complex_unary_op(op, re, im);
        out_pairs[2 * i] = ore as f32;
        out_pairs[2 * i + 1] = oim as f32;
    }
}

/// Complex128 unary operations operating on (re, im) pairs stored as f64
#[inline]
pub(super) unsafe fn unary_op_complex128(op: UnaryOp, a: *const f64, out: *mut f64, len: usize) {
    let a_pairs = std::slice::from_raw_parts(a, len * 2);
    let out_pairs = std::slice::from_raw_parts_mut(out, len * 2);

    for i in 0..len {
        let re = a_pairs[2 * i];
        let im = a_pairs[2 * i + 1];
        let (ore, oim) = complex_unary_op(op, re, im);
        out_pairs[2 * i] = ore;
        out_pairs[2 * i + 1] = oim;
    }
}

/// The principal square root.
///
/// The smaller part comes from the larger one, as `|z| - |re|` cancels.
fn complex_sqrt(re: f64, im: f64) -> (f64, f64) {
    if im.is_infinite() {
        return (f64::INFINITY, im);
    }
    let scale_down = re.abs().max(im.abs()) > f64::MAX / 4.0;
    let (sre, sim, unscale) = if scale_down {
        (re * 0.25, im * 0.25, 2.0)
    } else {
        (re, im, 1.0)
    };
    let larger = ((sre.hypot(sim) + sre.abs()) / 2.0).sqrt();
    if larger == 0.0 {
        return (0.0, im);
    }
    let smaller = sim.abs() / (2.0 * larger);
    let larger = larger * unscale;
    let smaller = smaller * unscale;
    if re >= 0.0 {
        (larger, smaller.copysign(im))
    } else {
        (smaller, larger.copysign(im))
    }
}

/// The hyperbolic tangent, `sinh(z) / cosh(z)`.
fn complex_tanh(re: f64, im: f64) -> (f64, f64) {
    let (sin, cos) = im.sin_cos();
    if re.abs() > 20.0 {
        // Both overflow for a large real part, and their quotient is 1 to the last digit.
        let imag = 4.0 * sin * cos * (-2.0 * re.abs()).exp();
        return (1.0_f64.copysign(re), imag);
    }
    let (sinh, cosh) = (re.sinh(), re.cosh());
    let denom = (cosh * cos).powi(2) + (sinh * sin).powi(2);
    if denom == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    (sinh * cosh / denom, sin * cos / denom)
}

/// The inverse sine.
///
/// This and the other inverse functions follow W. Kahan, "Branch Cuts for Complex
/// Elementary Functions" (1987), which neither cancel nor leave the principal branch.
fn complex_asin(re: f64, im: f64) -> (f64, f64) {
    let (below, above) = (complex_sqrt(1.0 - re, -im), complex_sqrt(1.0 + re, im));
    let real = re.atan2(below.0 * above.0 - below.1 * above.1);
    (real, (below.0 * above.1 - below.1 * above.0).asinh())
}

/// Smith's scaled complex division `(nr + i*ni) / (dr + i*di)` avoiding overflow/underflow.
#[inline]
pub(crate) fn complex_div(nr: f64, ni: f64, dr: f64, di: f64) -> (f64, f64) {
    if dr == 0.0 && di == 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let (nr, ni, dr, di, unscale) = if dr.abs().max(di.abs()) > f64::MAX / 4.0 {
        (nr * 0.5, ni * 0.5, dr * 0.5, di * 0.5, 1.0)
    } else if nr.abs().max(ni.abs()) > f64::MAX / 4.0 {
        (nr * 0.5, ni * 0.5, dr, di, 2.0)
    } else {
        (nr, ni, dr, di, 1.0)
    };
    let (qr, qi) = if dr.abs() >= di.abs() {
        let r = di / dr;
        let denom = dr + di * r;
        ((nr + ni * r) / denom, (ni - nr * r) / denom)
    } else {
        let r = dr / di;
        let denom = di + dr * r;
        ((nr * r + ni) / denom, (ni * r - nr) / denom)
    };
    (qr * unscale, qi * unscale)
}

/// Smith's scaled complex reciprocal `1 / (re + i*im)` avoiding overflow/underflow.
#[inline]
fn complex_recip(re: f64, im: f64) -> (f64, f64) {
    complex_div(1.0, 0.0, re, im)
}

/// Perform a unary operation on a complex number (re, im) → (re', im')
#[inline]
fn complex_unary_op(op: UnaryOp, re: f64, im: f64) -> (f64, f64) {
    match op {
        UnaryOp::Neg => (-re, -im),
        UnaryOp::Abs => {
            // |z| as a real complex number
            (re.hypot(im), 0.0)
        }
        UnaryOp::Square => {
            // (a+bi)^2 = a^2-b^2 + 2abi
            (re * re - im * im, 2.0 * re * im)
        }
        UnaryOp::Recip => complex_recip(re, im),
        UnaryOp::Exp => {
            // e^(a+bi) = e^a * (cos(b) + i*sin(b))
            let ea = re.exp();
            (ea * im.cos(), ea * im.sin())
        }
        UnaryOp::Log => {
            // log(a+bi) = log|z| + i*arg(z)
            let abs = re.hypot(im);
            (abs.ln(), im.atan2(re))
        }
        UnaryOp::Sqrt => complex_sqrt(re, im),
        UnaryOp::Sign => {
            let abs = re.hypot(im);
            if abs == 0.0 {
                (0.0, 0.0)
            } else {
                (re / abs, im / abs)
            }
        }
        // For operations that don't have natural complex extensions,
        // apply to magnitude and return as real
        _ => {
            let result = match op {
                UnaryOp::Floor => re.hypot(im).floor(),
                UnaryOp::Ceil => re.hypot(im).ceil(),
                UnaryOp::Round => re.hypot(im).round(),
                UnaryOp::RoundTiesEven => re.hypot(im).round_ties_even(),
                UnaryOp::Trunc => re.hypot(im).trunc(),
                UnaryOp::Rsqrt => {
                    // 1 / sqrt(z)
                    let (sr, si) = complex_sqrt(re, im);
                    return complex_recip(sr, si);
                }
                UnaryOp::Cbrt => {
                    // The principal root, with a third of the angle.
                    let mag = re.hypot(im);
                    let (sin, cos) = (im.atan2(re) / 3.0).sin_cos();
                    return (mag.cbrt() * cos, mag.cbrt() * sin);
                }
                UnaryOp::Sin => {
                    // sin(a+bi) = sin(a)cosh(b) + i*cos(a)sinh(b)
                    return (re.sin() * im.cosh(), re.cos() * im.sinh());
                }
                UnaryOp::Cos => {
                    // cos(a+bi) = cos(a)cosh(b) - i*sin(a)sinh(b)
                    return (re.cos() * im.cosh(), -re.sin() * im.sinh());
                }
                UnaryOp::Tan => {
                    // tan(z) = -i * tanh(iz)
                    let (tr, ti) = complex_tanh(-im, re);
                    return (ti, -tr);
                }
                UnaryOp::Tanh => return complex_tanh(re, im),
                UnaryOp::Sinh => {
                    return (re.sinh() * im.cos(), re.cosh() * im.sin());
                }
                UnaryOp::Cosh => {
                    return (re.cosh() * im.cos(), re.sinh() * im.sin());
                }
                UnaryOp::Exp2 => {
                    // 2^(a+bi) = 2^a * (cos(b*ln2) + i*sin(b*ln2))
                    let ln2 = std::f64::consts::LN_2;
                    let ea = (re * ln2).exp();
                    return (ea * (im * ln2).cos(), ea * (im * ln2).sin());
                }
                UnaryOp::Expm1 => {
                    // e^(a+bi) - 1
                    let ea = re.exp();
                    return (ea * im.cos() - 1.0, ea * im.sin());
                }
                UnaryOp::Log2 => {
                    // log2(z) = log(z) / ln(2)
                    let ln2 = std::f64::consts::LN_2;
                    return (re.hypot(im).ln() / ln2, im.atan2(re) / ln2);
                }
                UnaryOp::Log10 => {
                    // log10(z) = log(z) / ln(10)
                    let ln10 = std::f64::consts::LN_10;
                    return (re.hypot(im).ln() / ln10, im.atan2(re) / ln10);
                }
                UnaryOp::Log1p => {
                    // log(1 + z) = log((1+re) + im*i)
                    let new_re = 1.0 + re;
                    let abs = new_re.hypot(im);
                    return (abs.ln(), im.atan2(new_re));
                }
                UnaryOp::Asin => return complex_asin(re, im),
                UnaryOp::Acos => {
                    let (below, above) = (complex_sqrt(1.0 - re, -im), complex_sqrt(1.0 + re, im));
                    let real = 2.0 * below.0.atan2(above.0);
                    return (real, (above.0 * below.1 - above.1 * below.0).asinh());
                }
                UnaryOp::Atan => {
                    // atan(z) = i/2 * log((1-iz)/(1+iz))
                    let (qr, qi) = complex_div(1.0 + im, -re, 1.0 - im, re);
                    let abs_q = qr.hypot(qi);
                    return (-0.5 * qi.atan2(qr), 0.5 * abs_q.ln());
                }
                UnaryOp::Asinh => {
                    // asinh(z) = -i * asin(iz)
                    let (ar, ai) = complex_asin(-im, re);
                    return (ai, -ar);
                }
                UnaryOp::Acosh => {
                    let (below, above) = (complex_sqrt(re - 1.0, im), complex_sqrt(re + 1.0, im));
                    let real = (below.0 * above.0 + below.1 * above.1).asinh();
                    return (real, 2.0 * below.1.atan2(above.0));
                }
                UnaryOp::Atanh => {
                    // atanh(z) = 1/2 * log((1+z)/(1-z))
                    let (qr, qi) = complex_div(1.0 + re, im, 1.0 - re, -im);
                    let abs_q = qr.hypot(qi);
                    return (0.5 * abs_q.ln(), 0.5 * qi.atan2(qr));
                }
                // Rounding ops: no meaningful complex extension, return NaN
                _ => return (f64::NAN, f64::NAN),
            };
            (result, 0.0)
        }
    }
}
