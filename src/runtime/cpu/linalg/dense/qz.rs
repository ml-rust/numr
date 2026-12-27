//! The generalized real Schur form of a pair of matrices.

use super::reflect::{reflect_columns, reflect_rows, reflector};
use super::{Complex, identity, no_convergence, rotate_columns, rotate_rows, rotation, scaled};
use crate::error::Result;

/// `A = Q S Zᵀ` and `B = Q T Zᵀ`: `q` and `z` orthogonal, `t` upper triangular,
/// `s` upper triangular but for the 2x2 blocks of complex pairs.
#[derive(Debug, Clone)]
pub struct Qz {
    /// The left orthogonal factor.
    pub q: Vec<f64>,
    /// The right orthogonal factor.
    pub z: Vec<f64>,
    /// The quasi-triangular form of A.
    pub s: Vec<f64>,
    /// The triangular form of B.
    pub t: Vec<f64>,
    /// The eigenvalues of the pair, infinite where `t` has a zero.
    pub values: Vec<Complex>,
}

/// The pair being reduced, with everything applied to it so far.
struct Pair {
    n: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    q: Vec<f64>,
    z: Vec<f64>,
}

impl Pair {
    fn a(&self, i: usize, j: usize) -> f64 {
        self.a[i * self.n + j]
    }

    fn b(&self, i: usize, j: usize) -> f64 {
        self.b[i * self.n + j]
    }

    fn rows(&mut self, at: (usize, usize), turn: (f64, f64)) {
        rotate_rows(&mut self.a, self.n, at, turn);
        rotate_rows(&mut self.b, self.n, at, turn);
        rotate_columns(&mut self.q, self.n, at, turn);
    }

    fn columns(&mut self, at: (usize, usize), turn: (f64, f64)) {
        rotate_columns(&mut self.a, self.n, at, turn);
        rotate_columns(&mut self.b, self.n, at, turn);
        rotate_columns(&mut self.z, self.n, at, turn);
    }

    /// Turn columns `j` and `j + 1` so that `b[i][j]` becomes 0.
    fn clear_b(&mut self, i: usize, j: usize) {
        let (c, s) = rotation(self.b(i, j + 1), self.b(i, j));
        self.columns((j, j + 1), (c, -s));
        self.b[i * self.n + j] = 0.0;
    }

    /// Turn columns `j` and `j + 1` so that `a[i][j]` becomes 0.
    fn clear_a(&mut self, i: usize, j: usize) {
        let (c, s) = rotation(self.a(i, j + 1), self.a(i, j));
        self.columns((j, j + 1), (c, -s));
        self.a[i * self.n + j] = 0.0;
    }

    /// Reflect rows `k..` so that `x` there would keep only its first element.
    fn reflect_rows(&mut self, k: usize, x: &[f64]) {
        let Some((v, beta, _)) = reflector(x) else {
            return;
        };
        reflect_rows(&mut self.a, self.n, k, &v, beta, 0);
        reflect_rows(&mut self.b, self.n, k, &v, beta, 0);
        reflect_columns(&mut self.q, self.n, k, &v, beta, self.n);
    }

    /// Bring B to triangular and A to Hessenberg form.
    fn reduce(&mut self) {
        let n = self.n;
        for j in 0..n {
            for i in (j + 1..n).rev() {
                if self.b(i, j) != 0.0 {
                    let turn = rotation(self.b(i - 1, j), self.b(i, j));
                    self.rows((i - 1, i), turn);
                    self.b[i * n + j] = 0.0;
                }
            }
        }
        for j in 0..n.saturating_sub(2) {
            for i in (j + 2..n).rev() {
                if self.a(i, j) != 0.0 {
                    let turn = rotation(self.a(i - 1, j), self.a(i, j));
                    self.rows((i - 1, i), turn);
                    self.a[i * n + j] = 0.0;
                    self.clear_b(i, i - 1);
                }
            }
        }
    }

    /// Move the zero at `b[k][k]` down to `last`, where it splits off an
    /// infinite eigenvalue.
    fn chase_zero(&mut self, start: usize, k: usize, last: usize) {
        for j in k..last {
            let turn = rotation(self.b(j, j + 1), self.b(j + 1, j + 1));
            self.rows((j, j + 1), turn);
            self.b[(j + 1) * self.n + j + 1] = 0.0;
            if j > start {
                self.clear_a(j + 1, j - 1);
            }
        }
        self.clear_a(last, last - 1);
    }

    /// One implicit double-shift step on rows `start..=last`, at least 3 of
    /// them, with no zero on the diagonal of B (Golub and Van Loan, 7.7.2).
    fn step(&mut self, start: usize, last: usize, iteration: usize) {
        let (l, m, e) = (start, last - 1, last);
        let mut x = if iteration.is_multiple_of(10) {
            vec![1.0, 0.7, -0.4]
        } else {
            let first = self.a(l, l) / self.b(l, l);
            let mm = self.a(m, m) / self.b(m, m) - first;
            let ee = self.a(e, e) / self.b(e, e) - first;
            let me = self.a(m, e) / self.b(e, e);
            let em = self.a(e, m) / self.b(m, m);
            let bme = self.b(m, e) / self.b(e, e);
            let b12 = self.b(l, l + 1) / self.b(l + 1, l + 1);
            let below = self.a(l + 1, l) / self.b(l, l);
            vec![
                (mm * ee - me * em + em * bme * first) / below
                    + self.a(l, l + 1) / self.b(l + 1, l + 1)
                    - first * b12,
                (self.a(l + 1, l + 1) / self.b(l + 1, l + 1) - first) - below * b12 - mm - ee
                    + em * bme,
                self.a(l + 2, l + 1) / self.b(l + 1, l + 1),
            ]
        };
        for k in l..last {
            let len = x.len();
            self.reflect_rows(k, &x);
            if k > l {
                (1..len).for_each(|i| self.a[(k + i) * self.n + k - 1] = 0.0);
            }
            // The reflection filled B below its diagonal, last row first.
            if len == 3 {
                self.clear_b(k + 2, k);
                self.clear_b(k + 2, k + 1);
            }
            self.clear_b(k + 1, k);
            x = (k + 1..=last.min(k + 3)).map(|i| self.a(i, k)).collect();
        }
    }

    /// The eigenvalues of the 2x2 block at `i`, whose B is not singular.
    fn block_values(&self, i: usize) -> [Complex; 2] {
        let (b0, b1) = (self.b(i, i), self.b(i + 1, i + 1));
        let shear = self.b(i, i + 1) / b0;
        // B⁻¹ from the right: the matrix A B⁻¹.
        let (a, c) = (self.a(i, i) / b0, self.a(i + 1, i) / b0);
        let b = (self.a(i, i + 1) - self.a(i, i) * shear) / b1;
        let d = (self.a(i + 1, i + 1) - self.a(i + 1, i) * shear) / b1;
        let half = (a - d) / 2.0;
        let root = Complex::new(half * half + b * c, 0.0).sqrt();
        let middle = Complex::new(d + half, 0.0);
        [middle + root, middle - root]
    }

    /// Make the 2x2 block at `i` triangular when its eigenvalues are real.
    fn split_block(&mut self, i: usize) {
        let n = self.n;
        let values = self.block_values(i);
        if values[0].im != 0.0 {
            return;
        }
        let value = if values[0].re.abs() >= values[1].re.abs() {
            values[0].re
        } else {
            values[1].re
        };
        // The null vector of A - value B, from its larger row.
        let row = |r: usize| {
            [
                self.a(r, i) - value * self.b(r, i),
                self.a(r, i + 1) - value * self.b(r, i + 1),
            ]
        };
        let (top, bottom) = (row(i), row(i + 1));
        let r = if top[0].hypot(top[1]) >= bottom[0].hypot(bottom[1]) {
            top
        } else {
            bottom
        };
        self.columns((i, i + 1), rotation(r[1], -r[0]));
        let turn = if value.abs() > 1.0 {
            rotation(self.a(i, i), self.a(i + 1, i))
        } else {
            rotation(self.b(i, i), self.b(i + 1, i))
        };
        self.rows((i, i + 1), turn);
        self.a[(i + 1) * n + i] = 0.0;
        self.b[(i + 1) * n + i] = 0.0;
    }

    fn iterate(&mut self) -> Result<()> {
        let n = self.n;
        let norm = |m: &[f64]| m.iter().map(|v| v * v).sum::<f64>().sqrt();
        let small_a = f64::EPSILON * norm(&self.a);
        let small_b = f64::EPSILON * norm(&self.b);
        let mut end = n;
        let mut iterations = 0;
        while end > 1 {
            let last = end - 1;
            let mut start = last;
            while start > 0 {
                if self.a(start, start - 1).abs() <= small_a {
                    self.a[start * n + start - 1] = 0.0;
                    break;
                }
                start -= 1;
            }
            if start == last {
                end = last;
                iterations = 0;
                continue;
            }
            for i in start..=last {
                if self.b(i, i).abs() <= small_b {
                    self.b[i * n + i] = 0.0;
                }
            }
            if let Some(k) = (start..=last).find(|&i| self.b(i, i) == 0.0) {
                self.chase_zero(start, k, last);
                continue;
            }
            if last - start == 1 {
                self.split_block(start);
                end = start;
                iterations = 0;
                continue;
            }
            iterations += 1;
            if iterations > 300 {
                return Err(no_convergence("qz"));
            }
            self.step(start, last, iterations);
        }
        Ok(())
    }
}

/// The generalized real Schur form of the pair `(a, b)`.
pub fn qz(a: &[f64], b: &[f64], n: usize) -> Result<Qz> {
    let (a, size_a) = scaled(a, "qz")?;
    let (b, size_b) = scaled(b, "qz")?;
    let mut pair = Pair {
        n,
        a,
        b,
        q: identity(n),
        z: identity(n),
    };
    pair.reduce();
    pair.iterate()?;

    let ratio = size_a / size_b;
    let mut values = Vec::with_capacity(n);
    while values.len() < n {
        let i = values.len();
        if i + 1 < n && pair.a(i + 1, i) != 0.0 {
            values.extend(pair.block_values(i).map(|v| v.scale(ratio)));
        } else if pair.b(i, i) == 0.0 {
            values.push(Complex::new(f64::INFINITY.copysign(pair.a(i, i)), 0.0));
        } else {
            values.push(Complex::new(pair.a(i, i) / pair.b(i, i) * ratio, 0.0));
        }
    }
    pair.a.iter_mut().for_each(|v| *v *= size_a);
    pair.b.iter_mut().for_each(|v| *v *= size_b);
    Ok(Qz {
        q: pair.q,
        z: pair.z,
        s: pair.a,
        t: pair.b,
        values,
    })
}
