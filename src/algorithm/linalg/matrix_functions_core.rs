//! The part of `funm` that every backend runs on the host, where its function is.

use crate::error::{Error, Result};

/// `f(t)` for the real Schur form `t` of a matrix with real eigenvalues, by
/// Parlett's recurrence. `eps` is the rounding error of the dtype `t` was
/// computed in.
///
/// A repeated eigenvalue needs the derivatives of `f`, which only differences
/// can give: such eigenvalues are spread by the cube root of `eps`.
pub(crate) fn triangular_function(
    mut t: Vec<f64>,
    n: usize,
    eps: f64,
    f: &dyn Fn(f64) -> f64,
) -> Result<Vec<f64>> {
    if (1..n).any(|i| t[i * n + i - 1] != 0.0) {
        return Err(Error::InvalidArgument {
            arg: "a",
            reason: "funm: a function of real numbers needs real eigenvalues".to_string(),
        });
    }
    let size = t.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let rounding = n as f64 * eps * size;
    let diagonal = (0..n).all(|i| (i + 1..n).all(|j| t[i * n + j].abs() <= rounding));
    if !diagonal {
        spread(&mut t, n, size * eps.cbrt());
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
    Ok(out)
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
