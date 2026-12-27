//! The exponential, logarithm and roots of a square matrix.

use super::{Complex, Schur, complex_schur, identity, magnitude, schur};
use crate::error::{Error, Result};

fn multiply(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; n * n];
    for (row, a) in out.chunks_exact_mut(n).zip(a.chunks_exact(n)) {
        for (&a, b) in a.iter().zip(b.chunks_exact(n)) {
            row.iter_mut().zip(b).for_each(|(o, b)| *o += a * b);
        }
    }
    out
}

/// Solve `A X = B` by elimination with row exchanges.
fn solve(op: &str, mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Result<Vec<f64>> {
    for k in 0..n {
        let pivot = (k..n)
            .max_by(|&i, &j| a[i * n + k].abs().total_cmp(&a[j * n + k].abs()))
            .unwrap_or(k);
        if a[pivot * n + k] == 0.0 {
            return Err(Error::InvalidArgument {
                arg: "a",
                reason: format!("{op}: the matrix is singular"),
            });
        }
        if pivot != k {
            for j in 0..n {
                a.swap(k * n + j, pivot * n + j);
                b.swap(k * n + j, pivot * n + j);
            }
        }
        for i in 0..n {
            let factor = a[i * n + k] / a[k * n + k];
            if i == k || factor == 0.0 {
                continue;
            }
            for j in k..n {
                a[i * n + j] -= factor * a[k * n + j];
            }
            for j in 0..n {
                b[i * n + j] -= factor * b[k * n + j];
            }
        }
    }
    for i in 0..n {
        (0..n).for_each(|j| b[i * n + j] /= a[i * n + i]);
    }
    Ok(b)
}

/// The matrix exponential, by the 13th Padé approximant of `A / 2^k`, squared
/// `k` times (Higham 2005).
pub fn exp(a: &[f64], n: usize) -> Result<Vec<f64>> {
    const B: [f64; 14] = [
        64_764_752_532_480_000.0,
        32_382_376_266_240_000.0,
        7_771_770_303_897_600.0,
        1_187_353_796_428_800.0,
        129_060_195_264_000.0,
        10_559_470_521_600.0,
        670_442_572_800.0,
        33_522_128_640.0,
        1_323_241_920.0,
        40_840_800.0,
        960_960.0,
        16_380.0,
        182.0,
        1.0,
    ];
    const REACH: f64 = 5.371920351148152;
    magnitude(a, "expm")?;
    let norm = (0..n)
        .map(|j| (0..n).map(|i| a[i * n + j].abs()).sum::<f64>())
        .fold(0.0, f64::max);
    let squarings = (norm / REACH).log2().ceil().max(0.0) as i32;
    if squarings > 1023 {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: format!("expm of a matrix of norm {norm:e} overflows"),
        });
    }
    let a: Vec<f64> = a.iter().map(|v| v * 2f64.powi(-squarings)).collect();
    let a2 = multiply(&a, &a, n);
    let a4 = multiply(&a2, &a2, n);
    let a6 = multiply(&a4, &a2, n);
    let eye = identity(n);
    let mix = |k: [f64; 4]| -> Vec<f64> {
        (0..n * n)
            .map(|i| k[0] * a6[i] + k[1] * a4[i] + k[2] * a2[i] + k[3] * eye[i])
            .collect()
    };
    let sum =
        |x: Vec<f64>, y: Vec<f64>| -> Vec<f64> { x.iter().zip(&y).map(|(x, y)| x + y).collect() };
    let odd = multiply(&a6, &mix([B[13], B[11], B[9], 0.0]), n);
    let odd = multiply(&a, &sum(odd, mix([B[7], B[5], B[3], B[1]])), n);
    let even = multiply(&a6, &mix([B[12], B[10], B[8], 0.0]), n);
    let even = sum(even, mix([B[6], B[4], B[2], B[0]]));
    let below = even.iter().zip(&odd).map(|(e, o)| e - o).collect();
    let above = even.iter().zip(&odd).map(|(e, o)| e + o).collect();
    let mut result = solve("expm", below, above, n)?;
    for _ in 0..squarings {
        result = multiply(&result, &result, n);
    }
    Ok(result)
}

/// The triangular matrix whose square is `t`.
fn triangular_sqrt(t: &[Complex], n: usize) -> Result<Vec<Complex>> {
    let mut r = vec![Complex::default(); n * n];
    for j in 0..n {
        r[j * n + j] = t[j * n + j].sqrt();
        for i in (0..j).rev() {
            let mut rest = t[i * n + j];
            for k in i + 1..j {
                rest -= r[i * n + k] * r[k * n + j];
            }
            let both = r[i * n + i] + r[j * n + j];
            if both != Complex::default() {
                r[i * n + j] = rest / both;
            } else if rest != Complex::default() {
                return Err(Error::InvalidArgument {
                    arg: "a",
                    reason: "sqrtm: a singular matrix without a square root".to_string(),
                });
            }
        }
    }
    Ok(r)
}

/// `Z f(T) Zᴴ` over the Schur form of `a`. The functions here are real for a
/// real matrix whose eigenvalues avoid the negative axis, which is checked.
fn through_schur(
    a: &[f64],
    n: usize,
    op: &'static str,
    f: impl Fn(&[Complex]) -> Result<Vec<Complex>>,
) -> Result<Vec<f64>> {
    let form = schur(a, n)?;
    let form = complex_schur(&form.z, &form.t, n);
    let size = form.t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for i in 0..n {
        let value = form.t[i * n + i];
        if value.re < -(n as f64) * f64::EPSILON * size && value.im == 0.0 {
            return Err(Error::InvalidArgument {
                arg: "a",
                reason: format!("{op}: the eigenvalue {} is negative", value.re),
            });
        }
    }
    let t = f(&form.t)?;
    let z = &form.z;
    let mut out = vec![0.0; n * n];
    for i in 0..n {
        let row: Vec<Complex> = (0..n)
            .map(|j| {
                let mut sum = Complex::default();
                for k in 0..=j {
                    sum += z[i * n + k] * t[k * n + j];
                }
                sum
            })
            .collect();
        for j in 0..n {
            out[i * n + j] = (0..n).map(|k| (row[k] * z[j * n + k].conj()).re).sum();
        }
    }
    Ok(out)
}

/// The principal square root.
pub fn sqrt(a: &[f64], n: usize) -> Result<Vec<f64>> {
    through_schur(a, n, "sqrtm", |t| triangular_sqrt(t, n))
}

/// The principal logarithm, by inverse scaling and squaring: roots until the
/// matrix is near the identity, then the 8-point Gauss-Legendre rule on
/// `log(I + X) = ∫ X (I + tX)⁻¹ dt` over `0..1`.
pub fn log(a: &[f64], n: usize) -> Result<Vec<f64>> {
    const NODES: [(f64, f64); 4] = [
        (0.183_434_642_495_649_8, 0.362_683_783_378_362),
        (0.525_532_409_916_329, 0.313_706_645_877_887_3),
        (0.796_666_477_413_626_7, 0.222_381_034_453_374_48),
        (0.960_289_856_497_536_3, 0.101_228_536_290_376_26),
    ];
    let one = Complex::new(1.0, 0.0);
    through_schur(a, n, "logm", |t| {
        let size = t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let singular = (0..n).any(|i| t[i * n + i].abs() <= n as f64 * f64::EPSILON * size);
        if singular {
            return Err(Error::InvalidArgument {
                arg: "a",
                reason: "logm: the matrix is singular".to_string(),
            });
        }
        let mut t = t.to_vec();
        let mut roots = 0;
        let distance = |t: &[Complex]| -> f64 {
            (0..n)
                .map(|i| {
                    (i..n)
                        .map(|j| {
                            (t[i * n + j] - if i == j { one } else { Complex::default() }).abs()
                        })
                        .sum::<f64>()
                })
                .fold(0.0, f64::max)
        };
        while distance(&t) > 0.25 {
            roots += 1;
            if roots > 2000 {
                return Err(super::no_convergence("logm"));
            }
            t = triangular_sqrt(&t, n)?;
        }
        let mut x = t;
        (0..n).for_each(|i| x[i * n + i] -= one);

        let mut out = vec![Complex::default(); n * n];
        for (node, weight) in NODES.iter().flat_map(|&(x, w)| [(-x, w), (x, w)]) {
            let (at, weight) = ((node + 1.0) / 2.0, weight / 2.0);
            // Solve (I + at X) Y = X upwards, column by column.
            for j in 0..n {
                let mut y = vec![Complex::default(); j + 1];
                for i in (0..=j).rev() {
                    let mut rest = x[i * n + j];
                    for (k, &y) in y.iter().enumerate().skip(i + 1) {
                        rest -= x[i * n + k].scale(at) * y;
                    }
                    y[i] = rest / (one + x[i * n + i].scale(at));
                    out[i * n + j] += y[i].scale(weight);
                }
            }
        }
        let scale = 2f64.powi(roots);
        Ok(out.into_iter().map(|v| v.scale(scale)).collect())
    })
}

/// The matrix sign: 1 on the eigenvalues right of the imaginary axis, -1 on
/// those left of it. Newton's iteration `X ← (X + X⁻¹) / 2`, each step scaled
/// by the norms so that it starts converging at once.
pub fn sign(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if n > 0 && magnitude(a, "signm")? == 0.0 {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: "signm: the matrix is zero".to_string(),
        });
    }
    let norm = |m: &[f64]| m.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut x = a.to_vec();
    let mut before = f64::INFINITY;
    for _ in 0..100 {
        let inverse = solve("signm", x.clone(), identity(n), n)?;
        let scale = if before < 1e-2 {
            1.0
        } else {
            (norm(&inverse) / norm(&x)).sqrt()
        };
        let next: Vec<f64> = x
            .iter()
            .zip(&inverse)
            .map(|(x, y)| (x * scale + y / scale) / 2.0)
            .collect();
        let step = x.iter().zip(&next).map(|(x, y)| x - y).collect::<Vec<_>>();
        let change = norm(&step) / norm(&next);
        x = next;
        // Quadratic while it converges; what no longer shrinks is rounding.
        if n == 0 || change <= f64::EPSILON || (before < 1e-6 && change >= before / 2.0) {
            return Ok(x);
        }
        before = change;
    }
    Err(super::no_convergence("signm"))
}

/// The power `a^p`: by products for a whole `p`, else the principal one.
pub fn power(a: &[f64], n: usize, p: f64) -> Result<Vec<f64>> {
    magnitude(a, "fractional_matrix_power")?;
    if p == 0.5 {
        return sqrt(a, n);
    }
    if p.fract() != 0.0 || p.abs() > 1e15 {
        let scaled: Vec<f64> = log(a, n)?.into_iter().map(|v| v * p).collect();
        return exp(&scaled, n);
    }
    let mut base = if p < 0.0 {
        solve("fractional_matrix_power", a.to_vec(), identity(n), n)?
    } else {
        a.to_vec()
    };
    let mut left = p.abs() as u64;
    let mut out = identity(n);
    while left > 0 {
        if left & 1 == 1 {
            out = multiply(&out, &base, n);
        }
        left >>= 1;
        if left > 0 {
            base = multiply(&base, &base, n);
        }
    }
    Ok(out)
}

/// `f(a)` for a matrix with real eigenvalues, by Parlett's recurrence.
///
/// A repeated eigenvalue needs the derivatives of `f`, which only differences
/// can give: such eigenvalues are spread by a hundred thousandth of the norm.
pub fn function(a: &[f64], n: usize, f: &dyn Fn(f64) -> f64) -> Result<Vec<f64>> {
    let Schur { z, mut t } = schur(a, n)?;
    if (1..n).any(|i| t[i * n + i - 1] != 0.0) {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: "funm: a function of real numbers needs real eigenvalues".to_string(),
        });
    }
    let size = t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let rounding = n as f64 * f64::EPSILON * size;
    let diagonal = (0..n).all(|i| (i + 1..n).all(|j| t[i * n + j].abs() <= rounding));
    if !diagonal {
        spread(&mut t, n, size * 1e-5);
    }

    let mut out = vec![0.0; n * n];
    for i in 0..n {
        let value = f(t[i * n + i]);
        if !value.is_finite() {
            return Err(Error::InvalidArgument {
                arg: "f",
                reason: format!("funm: f({}) is {value}", t[i * n + i]),
            });
        }
        out[i * n + i] = value;
    }
    if !diagonal {
        for apart in 1..n {
            for i in 0..n - apart {
                let j = i + apart;
                let mut sum = t[i * n + j] * (out[i * n + i] - out[j * n + j]);
                for k in i + 1..j {
                    sum += out[i * n + k] * t[k * n + j] - t[i * n + k] * out[k * n + j];
                }
                out[i * n + j] = sum / (t[i * n + i] - t[j * n + j]);
            }
        }
    }
    let half = multiply(&z, &out, n);
    let mut result = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            result[i * n + j] = (0..n).map(|k| half[i * n + k] * z[j * n + k]).sum();
        }
    }
    Ok(result)
}

/// Move the diagonal elements of `t` closer than `gap` that far apart, around
/// their mean.
fn spread(t: &mut [f64], n: usize, gap: f64) {
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| t[i * n + i].total_cmp(&t[j * n + j]));
    let mut start = 0;
    while start < n {
        let mut end = start + 1;
        while end < n && t[order[end] * (n + 1)] - t[order[end - 1] * (n + 1)] < gap {
            end += 1;
        }
        let group = &order[start..end];
        if group.len() > 1 {
            let mean = group.iter().map(|&i| t[i * (n + 1)]).sum::<f64>() / group.len() as f64;
            let middle = (group.len() - 1) as f64 / 2.0;
            for (at, &i) in group.iter().enumerate() {
                t[i * (n + 1)] = mean + (at as f64 - middle) * gap;
            }
        }
        start = end;
    }
}
