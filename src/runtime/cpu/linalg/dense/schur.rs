//! The real and the complex Schur form.

use super::reflect::{reflect_columns, reflect_rows, reflector};
use super::{Complex, identity, no_convergence, rotate_columns, rotate_rows, rotation, scaled};
use crate::error::Result;

/// `A = Z T Zᵀ`: `z` orthogonal, `t` upper triangular but for the 2x2 blocks on
/// its diagonal, one for each complex pair of eigenvalues.
#[derive(Debug, Clone)]
pub struct Schur {
    /// The orthogonal factor.
    pub z: Vec<f64>,
    /// The quasi-triangular factor.
    pub t: Vec<f64>,
}

/// `A = Z T Zᴴ`: `z` unitary, `t` upper triangular.
#[derive(Debug, Clone)]
pub struct ComplexSchur {
    /// The unitary factor.
    pub z: Vec<Complex>,
    /// The triangular factor.
    pub t: Vec<Complex>,
}

/// Iterations allowed for each eigenvalue.
const MAX_ITERATIONS: usize = 300;

/// The real Schur form of `a`, by Hessenberg reduction and the implicit
/// double-shift QR iteration.
pub fn schur(a: &[f64], n: usize) -> Result<Schur> {
    let (mut h, size) = scaled(a, "schur")?;
    let mut z = identity(n);
    if n > 1 {
        reduce_to_hessenberg(&mut h, &mut z, n);
        iterate(&mut h, &mut z, n)?;
        split_real_pairs(&mut h, &mut z, n);
    }
    h.iter_mut().for_each(|v| *v *= size);
    Ok(Schur { z, t: h })
}

fn reduce_to_hessenberg(h: &mut [f64], z: &mut [f64], n: usize) {
    for k in 0..n.saturating_sub(2) {
        let column: Vec<f64> = (k + 1..n).map(|i| h[i * n + k]).collect();
        let Some((v, beta, first)) = reflector(&column) else {
            continue;
        };
        reflect_rows(h, n, k + 1, &v, beta, k + 1);
        h[(k + 1) * n + k] = first;
        (k + 2..n).for_each(|i| h[i * n + k] = 0.0);
        reflect_columns(h, n, k + 1, &v, beta, n);
        reflect_columns(z, n, k + 1, &v, beta, n);
    }
}

fn iterate(h: &mut [f64], z: &mut [f64], n: usize) -> Result<()> {
    let norm: f64 = h.iter().map(|v| v.abs()).sum::<f64>() / n as f64;
    // Rows from `end` on are finished.
    let mut end = n;
    let mut iterations = 0;
    while end > 1 {
        let mut start = end - 1;
        while start > 0 {
            let near = h[(start - 1) * n + start - 1].abs() + h[start * n + start].abs();
            let near = if near == 0.0 { norm } else { near };
            if h[start * n + start - 1].abs() <= f64::EPSILON * near {
                h[start * n + start - 1] = 0.0;
                break;
            }
            start -= 1;
        }
        if end - start <= 2 {
            end = start;
            iterations = 0;
            continue;
        }
        iterations += 1;
        if iterations > MAX_ITERATIONS {
            return Err(no_convergence("schur"));
        }
        double_shift_step(h, z, n, (start, end), iterations);
    }
    Ok(())
}

/// One implicit double-shift step on the unreduced rows `start..end`, at least 3.
fn double_shift_step(
    h: &mut [f64],
    z: &mut [f64],
    n: usize,
    (start, end): (usize, usize),
    iteration: usize,
) {
    let last = end - 1;
    let at = |h: &[f64], i: usize, j: usize| h[i * n + j];
    // The sum and the product of the two shifts, the eigenvalues of the last
    // 2x2 block. Now and then another pair, for the matrices this one cycles on.
    let (sum, product) = if iteration.is_multiple_of(10) {
        let s = at(h, last, last - 1).abs() + at(h, last - 1, last - 2).abs();
        let x = at(h, last, last) + 0.75 * s;
        (2.0 * x, x * x + 0.4375 * s * s)
    } else {
        let (a, b) = (at(h, last - 1, last - 1), at(h, last - 1, last));
        let (c, d) = (at(h, last, last - 1), at(h, last, last));
        (a + d, a * d - b * c)
    };

    // The step may start below two small subdiagonal elements in a row.
    let mut m = end - 3;
    let mut first;
    loop {
        let (p, q) = (at(h, m, m), at(h, m + 1, m + 1));
        let below = at(h, m + 1, m);
        first = [
            (p * p - sum * p + product) / below + at(h, m, m + 1),
            p + q - sum,
            at(h, m + 2, m + 1),
        ];
        let size: f64 = first.iter().map(|v| v.abs()).sum();
        if size > 0.0 {
            first.iter_mut().for_each(|v| *v /= size);
        }
        if m == start {
            break;
        }
        let spill = at(h, m, m - 1).abs() * (first[1].abs() + first[2].abs());
        let near = at(h, m - 1, m - 1).abs() + p.abs() + q.abs();
        if spill <= f64::EPSILON * first[0].abs() * near {
            break;
        }
        m -= 1;
    }

    for k in m..last {
        let len = 3.min(end - k);
        let x: Vec<f64> = if k == m {
            first[..len].to_vec()
        } else {
            (0..len).map(|i| at(h, k + i, k - 1)).collect()
        };
        let Some((v, beta, value)) = reflector(&x) else {
            continue;
        };
        if k > m {
            h[k * n + k - 1] = value;
            (1..len).for_each(|i| h[(k + i) * n + k - 1] = 0.0);
        } else if k > start {
            // Its other elements stay below the rounding error, as tested above.
            let dot = beta * v[0] * v[0];
            h[k * n + k - 1] *= 1.0 - dot;
        }
        reflect_rows(h, n, k, &v, beta, k);
        reflect_columns(h, n, k, &v, beta, end.min(k + 4));
        reflect_columns(z, n, k, &v, beta, n);
    }
}

/// Turn every 2x2 block with real eigenvalues into a triangular one.
fn split_real_pairs(t: &mut [f64], z: &mut [f64], n: usize) {
    for i in 0..n - 1 {
        let (a, b) = (t[i * n + i], t[i * n + i + 1]);
        let (c, d) = (t[(i + 1) * n + i], t[(i + 1) * n + i + 1]);
        if c == 0.0 {
            continue;
        }
        let half = (a - d) / 2.0;
        let square = half * half + b * c;
        if square < 0.0 {
            continue;
        }
        // (A - d, c) for the eigenvalue farther from d is its eigenvector.
        let far = half + square.sqrt().copysign(half);
        let turn = rotation(far, c);
        rotate_rows(t, n, (i, i + 1), turn);
        rotate_columns(t, n, (i, i + 1), turn);
        rotate_columns(z, n, (i, i + 1), turn);
        t[(i + 1) * n + i] = 0.0;
    }
}

/// The complex Schur form that the real form `(z, t)` stands for.
pub fn complex_schur(z: &[f64], t: &[f64], n: usize) -> ComplexSchur {
    let real = |v: &f64| Complex::new(*v, 0.0);
    let mut z: Vec<Complex> = z.iter().map(real).collect();
    let mut t: Vec<Complex> = t.iter().map(real).collect();
    for i in 0..n.saturating_sub(1) {
        let j = i + 1;
        let below = t[j * n + i];
        if below == Complex::default() {
            continue;
        }
        let d = t[j * n + j];
        let half = (t[i * n + i] - d).scale(0.5);
        let root = (half * half + t[i * n + j] * below).sqrt();
        // The unit eigenvector (x, y) becomes the first column of the block.
        let (x, y) = (half + root, below);
        let size = x.abs().hypot(y.abs());
        let (x, y) = (x.scale(1.0 / size), y.scale(1.0 / size));
        for k in 0..n {
            let (p, q) = (t[i * n + k], t[j * n + k]);
            t[i * n + k] = x.conj() * p + y.conj() * q;
            t[j * n + k] = x * q - y * p;
        }
        for m in [&mut t, &mut z] {
            for k in 0..n {
                let (p, q) = (m[k * n + i], m[k * n + j]);
                m[k * n + i] = p * x + q * y;
                m[k * n + j] = q * x.conj() - p * y.conj();
            }
        }
        t[j * n + i] = Complex::default();
    }
    ComplexSchur { z, t }
}
