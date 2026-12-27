//! Jacobi iterations: the singular values of any matrix and the eigenvalues of a
//! symmetric one.

use super::{identity, no_convergence, rotate_columns, rotate_rows, scaled};
use crate::error::Result;

const MAX_SWEEPS: usize = 100;

/// `A = U diag(s) Vᵀ` for an `[m, n]` matrix, with `k = min(m, n)`.
#[derive(Debug, Clone)]
pub struct Svd {
    /// `[m, k]`, with orthonormal columns.
    pub u: Vec<f64>,
    /// The `k` singular values, largest first.
    pub s: Vec<f64>,
    /// `[k, n]`, with orthonormal rows.
    pub vt: Vec<f64>,
}

/// The rotation that makes a symmetric 2x2 matrix diagonal.
fn diagonalizing(app: f64, aqq: f64, apq: f64) -> (f64, f64) {
    let theta = (aqq - app) / (2.0 * apq);
    let t = 1.0f64.copysign(theta) / (theta.abs() + theta.hypot(1.0));
    let c = 1.0 / t.hypot(1.0);
    (c, -t * c)
}

/// The singular value decomposition of the `[m, n]` matrix `a`.
pub fn svd(a: &[f64], m: usize, n: usize) -> Result<Svd> {
    let transposed = |a: &[f64], m: usize, n: usize| -> Vec<f64> {
        (0..n)
            .flat_map(|j| (0..m).map(move |i| i * n + j))
            .map(|at| a[at])
            .collect()
    };
    if m < n {
        let Svd { u, s, vt } = svd(&transposed(a, m, n), n, m)?;
        return Ok(Svd {
            u: transposed(&vt, m, m),
            s,
            vt: transposed(&u, n, m),
        });
    }
    if n == 0 {
        return Ok(Svd {
            u: vec![],
            s: vec![],
            vt: vec![],
        });
    }

    if a.iter().any(|v| !v.is_finite()) {
        // Nothing about such a matrix is known.
        return Ok(Svd {
            u: vec![f64::NAN; m * n],
            s: vec![f64::NAN; n],
            vt: vec![f64::NAN; n * n],
        });
    }
    let (a, size) = scaled(a, "svd")?;
    // Columns of A and V as rows, which is how the rotations read them.
    let mut b = transposed(&a, m, n);
    let mut v = identity(n);
    let total: f64 = b.iter().map(|x| x * x).sum::<f64>();
    let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(x, y)| x * y).sum() };
    // Columns below the rounding error of the whole are noise, whatever they hold.
    let noise = total * (f64::EPSILON * f64::EPSILON);

    let mut sweeps = 0;
    loop {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let (left, right) = b.split_at_mut(q * m);
                let (x, y) = (&mut left[p * m..(p + 1) * m], &mut right[..m]);
                let (xx, yy, xy) = (dot(x, x), dot(y, y), dot(x, y));
                if xx <= noise || yy <= noise {
                    continue;
                }
                if xy.abs() <= f64::EPSILON * (m as f64).sqrt() * (xx * yy).sqrt() {
                    continue;
                }
                rotated = true;
                let (c, s) = diagonalizing(xx, yy, xy);
                for (x, y) in x.iter_mut().zip(y) {
                    (*x, *y) = (c * *x + s * *y, c * *y - s * *x);
                }
                rotate_rows(&mut v, n, (p, q), (c, s));
            }
        }
        if !rotated {
            break;
        }
        sweeps += 1;
        if sweeps > MAX_SWEEPS {
            return Err(no_convergence("svd"));
        }
    }

    let lengths: Vec<f64> = b.chunks_exact(m).map(|x| dot(x, x).sqrt()).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| lengths[j].total_cmp(&lengths[i]));

    let mut columns: Vec<Vec<f64>> = Vec::with_capacity(n);
    for &i in &order {
        let length = lengths[i];
        let column = if length * length > noise {
            b[i * m..(i + 1) * m].iter().map(|x| x / length).collect()
        } else {
            another_direction(&columns, m)
        };
        columns.push(column);
    }
    let mut u = vec![0.0; m * n];
    for (j, column) in columns.iter().enumerate() {
        for (i, x) in column.iter().enumerate() {
            u[i * n + j] = *x;
        }
    }
    Ok(Svd {
        u,
        s: order.iter().map(|&i| lengths[i] * size).collect(),
        vt: order
            .iter()
            .flat_map(|&i| v[i * n..(i + 1) * n].iter().copied())
            .collect(),
    })
}

/// A unit vector orthogonal to all of `columns`, fewer than `m`.
fn another_direction(columns: &[Vec<f64>], m: usize) -> Vec<f64> {
    // The axis they cover least keeps the most of its length.
    let covered = |i: usize| -> f64 { columns.iter().map(|c| c[i] * c[i]).sum() };
    let axis = (0..m)
        .min_by(|&i, &j| covered(i).total_cmp(&covered(j)))
        .unwrap_or(0);
    let mut x = vec![0.0; m];
    x[axis] = 1.0;
    // The second pass removes what rounding left in the first.
    for _ in 0..2 {
        for c in columns {
            let along: f64 = c.iter().zip(&x).map(|(c, x)| c * x).sum();
            x.iter_mut().zip(c).for_each(|(x, c)| *x -= along * c);
        }
        let length = x.iter().map(|x| x * x).sum::<f64>().sqrt();
        x.iter_mut().for_each(|x| *x /= length);
    }
    x
}

/// The eigenvalues of a symmetric matrix, largest magnitude first, and its
/// orthonormal eigenvectors column by column. Only the lower triangle is read.
pub fn symmetric_eigen(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>)> {
    let (mut a, size) = scaled(a, "symmetric eig")?;
    for i in 0..n {
        for j in 0..i {
            a[j * n + i] = a[i * n + j];
        }
    }
    let mut v = identity(n);
    let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut sweeps = 0;
    loop {
        let mut rotated = false;
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() <= f64::EPSILON * norm / n as f64 {
                    continue;
                }
                rotated = true;
                let turn = diagonalizing(a[p * n + p], a[q * n + q], apq);
                rotate_rows(&mut a, n, (p, q), turn);
                rotate_columns(&mut a, n, (p, q), turn);
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                rotate_columns(&mut v, n, (p, q), turn);
            }
        }
        if !rotated {
            break;
        }
        sweeps += 1;
        if sweeps > MAX_SWEEPS {
            return Err(no_convergence("symmetric eig"));
        }
    }

    let values: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| values[j].abs().total_cmp(&values[i].abs()));
    let vectors = (0..n)
        .flat_map(|i| order.iter().map(move |&j| i * n + j))
        .map(|at| v[at])
        .collect();
    Ok((order.iter().map(|&i| values[i] * size).collect(), vectors))
}
