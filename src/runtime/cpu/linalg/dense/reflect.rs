//! Householder reflections and the QR decomposition.

/// Apply the reflection `I - beta v vᵀ` to rows `at..at + v.len()` of a matrix
/// with `n` columns, from column `from` on.
pub fn reflect_rows(a: &mut [f64], n: usize, at: usize, v: &[f64], beta: f64, from: usize) {
    let mut dots = vec![0.0; n - from];
    let rows = &mut a[at * n..(at + v.len()) * n];
    for (row, x) in rows.chunks_exact(n).zip(v) {
        dots.iter_mut()
            .zip(&row[from..])
            .for_each(|(d, y)| *d += x * y);
    }
    for (row, x) in rows.chunks_exact_mut(n).zip(v) {
        let k = beta * x;
        row[from..]
            .iter_mut()
            .zip(&dots)
            .for_each(|(y, d)| *y -= k * d);
    }
}

/// Apply the reflection `I - beta v vᵀ` to columns `at..at + v.len()` of the
/// first `rows` rows of a matrix with `n` columns.
pub fn reflect_columns(a: &mut [f64], n: usize, at: usize, v: &[f64], beta: f64, rows: usize) {
    for row in a.chunks_exact_mut(n).take(rows) {
        let part = &mut row[at..at + v.len()];
        let dot: f64 = v.iter().zip(part.iter()).map(|(x, y)| x * y).sum();
        for (x, y) in v.iter().zip(part) {
            *y -= beta * dot * x;
        }
    }
}

/// The reflection that takes `x` to a multiple of its first unit vector:
/// `(v, beta, first element)`, or `None` when `x` is one already.
pub fn reflector(x: &[f64]) -> Option<(Vec<f64>, f64, f64)> {
    if x.iter().skip(1).all(|&v| v == 0.0) {
        return None;
    }
    let size = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut v: Vec<f64> = x.iter().map(|v| v / size).collect();
    let norm = v.iter().map(|v| v * v).sum::<f64>().sqrt().copysign(v[0]);
    v[0] += norm;
    let beta = 1.0 / (norm * v[0]);
    Some((v, beta, -norm * size))
}

/// `a = Q R` for an `[m, n]` matrix: `Q` of `[m, k]` with orthonormal columns and
/// `R` of `[k, n]`, for `k` of `min(m, n)` or `m`.
pub fn qr(mut a: Vec<f64>, (m, n): (usize, usize), k: usize) -> (Vec<f64>, Vec<f64>) {
    let steps = m.min(n);
    let mut reflections = Vec::with_capacity(steps);
    for j in 0..steps {
        let column: Vec<f64> = (j..m).map(|i| a[i * n + j]).collect();
        let Some((v, beta, first)) = reflector(&column) else {
            continue;
        };
        reflect_rows(&mut a, n, j, &v, beta, j + 1);
        a[j * n + j] = first;
        (j + 1..m).for_each(|i| a[i * n + j] = 0.0);
        reflections.push((j, v, beta));
    }
    // Q = H0 H1 ... I, so the last reflection applies first. Rows and columns
    // before its own are still those of the identity.
    let mut q = vec![0.0; m * k];
    (0..m.min(k)).for_each(|i| q[i * k + i] = 1.0);
    for (j, v, beta) in reflections.iter().rev() {
        reflect_rows(&mut q, k, *j, v, *beta, *j);
    }
    a.truncate(k * n);
    (q, a)
}
