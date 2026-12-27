//! Eigenvalues and eigenvectors of a general matrix.

use super::{Complex, schur};
use crate::error::Result;

/// The eigenvalues of a matrix and its unit eigenvectors, column by column. A
/// complex pair stands together, the one above the axis first.
#[derive(Debug, Clone)]
pub struct Eigen {
    /// The eigenvalues.
    pub values: Vec<Complex>,
    /// The `[n, n]` eigenvectors.
    pub vectors: Vec<Complex>,
}

/// The eigenvalues on the diagonal of a quasi-triangular matrix.
pub fn eigenvalues_of_schur(t: &[f64], n: usize) -> Vec<Complex> {
    let mut values = Vec::with_capacity(n);
    while values.len() < n {
        let i = values.len();
        let a = t[i * n + i];
        let below = if i + 1 < n { t[(i + 1) * n + i] } else { 0.0 };
        if below == 0.0 {
            values.push(Complex::new(a, 0.0));
            continue;
        }
        let (b, d) = (t[i * n + i + 1], t[(i + 1) * n + i + 1]);
        let half = (a - d) / 2.0;
        // |b| and |c| apart, so that a tiny block does not underflow.
        let imaginary = (b.abs().sqrt() * below.abs().sqrt()).max(half.abs());
        let shrink = |v: f64| if imaginary == 0.0 { 0.0 } else { v / imaginary };
        let square = shrink(half) * shrink(half) + shrink(b) * shrink(below);
        let root = Complex::new(square, 0.0).sqrt().scale(imaginary);
        let middle = Complex::new(d + half, 0.0);
        values.extend([middle + root, middle - root]);
    }
    values
}

/// The eigenvalues and eigenvectors of `a`.
pub fn eigen(a: &[f64], n: usize) -> Result<Eigen> {
    let (a, size) = super::scaled(a, "eig")?;
    let form = schur(&a, n)?;
    let (z, t) = (form.z, form.t);
    let values = eigenvalues_of_schur(&t, n);
    let smallest = f64::EPSILON * t.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));

    let mut vectors = vec![Complex::default(); n * n];
    let mut k = 0;
    while k < n {
        let pair = values[k].im != 0.0;
        let y = triangular_eigenvector(&t, n, k, pair, values[k], smallest);
        let mut v: Vec<Complex> = (0..n)
            .map(|i| {
                let mut sum = Complex::default();
                for (j, &y) in y.iter().enumerate() {
                    sum += y.scale(z[i * n + j]);
                }
                sum
            })
            .collect();
        normalize(&mut v);
        for (i, v) in v.into_iter().enumerate() {
            vectors[i * n + k] = v;
            if pair {
                vectors[i * n + k + 1] = v.conj();
            }
        }
        k += 1 + usize::from(pair);
    }
    let values = values.into_iter().map(|v| v.scale(size)).collect();
    Ok(Eigen { values, vectors })
}

fn normalize(v: &mut [Complex]) {
    let largest = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let norm = v
        .iter()
        .map(|x| (x.abs() / largest).powi(2))
        .sum::<f64>()
        .sqrt();
    v.iter_mut()
        .for_each(|x| *x = x.scale(1.0 / largest / norm));
}

/// Solve `(T - value) y = 0` for the block at `k` upwards. Pivots smaller than
/// `smallest` count as that, which gives a repeated eigenvalue without a second
/// eigenvector the first one again.
fn triangular_eigenvector(
    t: &[f64],
    n: usize,
    k: usize,
    pair: bool,
    value: Complex,
    smallest: f64,
) -> Vec<Complex> {
    let at = |i: usize, j: usize| Complex::new(t[i * n + j], 0.0);
    let mut y = vec![Complex::default(); n];
    let end = if pair {
        // The block's own row: c y0 + (d - value) y1 = 0.
        y[k] = value - at(k + 1, k + 1);
        y[k + 1] = at(k + 1, k);
        k + 2
    } else {
        y[k] = Complex::new(1.0, 0.0);
        k + 1
    };

    let mut i = k;
    while i > 0 {
        let block = i > 1 && t[(i - 1) * n + i - 2] != 0.0;
        let top = i - 1 - usize::from(block);
        let rest = |row: usize, y: &[Complex]| {
            let mut sum = Complex::default();
            for j in i..end {
                sum -= at(row, j) * y[j];
            }
            sum
        };
        if block {
            let (r0, r1) = (rest(top, &y), rest(top + 1, &y));
            let (a, b) = (at(top, top) - value, at(top, top + 1));
            let (c, d) = (at(top + 1, top), at(top + 1, top + 1) - value);
            let mut det = a * d - b * c;
            if det.abs() < smallest * smallest {
                det = Complex::new(smallest * smallest, 0.0);
            }
            y[top] = (r0 * d - r1 * b) / det;
            y[top + 1] = (r1 * a - r0 * c) / det;
        } else {
            let mut pivot = at(top, top) - value;
            if pivot.abs() < smallest {
                pivot = Complex::new(smallest, 0.0);
            }
            y[top] = rest(top, &y) / pivot;
        }
        let largest = y[top].abs().max(y[i - 1].abs());
        if largest > 1e100 {
            y.iter_mut().for_each(|v| *v = v.scale(1.0 / largest));
        }
        i = top;
    }
    y
}
