//! Every op reads a view through its strides and offset, and every backend
//! agrees with the CPU: each call runs on plain tensors, on transposed views and
//! on slices of larger tensors.

use numr::algorithm::linalg::MatrixNormOrder;
use numr::dtype::DType;
use numr::ops::*;
use numr::runtime::Runtime;
use numr::tensor::Tensor;

/// How the operands lie in memory.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lay {
    Plain,
    Transposed,
    Sliced,
}

fn numbers(n: usize, seed: u64) -> Vec<f32> {
    let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        (z >> 40) as f32 / (1u64 << 24) as f32
    };
    // Distinct and off the kinks of rounding.
    (0..n).map(|_| next() * 3.9 - 1.95 + 0.003).collect()
}

/// `data` of `shape` laid out as `lay`.
fn put<R: Runtime<DType = DType>, T: numr::dtype::Element + Default>(
    data: &[T],
    shape: &[usize],
    lay: Lay,
    device: &R::Device,
) -> Tensor<R> {
    let last = shape.len() - 1;
    match lay {
        Lay::Transposed if last > 0 => {
            // Swap the last two dimensions in memory, then back in the view.
            let (rows, columns) = (shape[last - 1], shape[last]);
            let swapped: Vec<T> = data
                .chunks_exact(rows * columns)
                .flat_map(|m| {
                    (0..columns).flat_map(move |j| (0..rows).map(move |i| m[i * columns + j]))
                })
                .collect();
            let mut other = shape.to_vec();
            other.swap(last - 1, last);
            let t = Tensor::<R>::from_slice(&swapped, &other, device).unwrap();
            t.transpose(last as isize - 1, last as isize).unwrap()
        }
        Lay::Sliced => {
            // One more element before and two after each row, one row before.
            let columns = shape[last];
            let rows = data.len() / columns;
            let mut wide = vec![T::default(); (rows + 1) * (columns + 3)];
            for i in 0..rows {
                for j in 0..columns {
                    wide[(i + 1) * (columns + 3) + 1 + j] = data[i * columns + j];
                }
            }
            let t = Tensor::<R>::from_slice(&wide, &[rows + 1, columns + 3], device).unwrap();
            let t = t.narrow(0, 1, rows).unwrap();
            if last == 1 {
                return t.narrow(1, 1, columns).unwrap();
            }
            // Other ranks: a contiguous run that starts late.
            let mut late = vec![T::default(); 5];
            late.extend_from_slice(data);
            let t = Tensor::<R>::from_slice(&late, &[late.len()], device).unwrap();
            t.narrow(0, 5, data.len()).unwrap().view(shape).unwrap()
        }
        _ => Tensor::<R>::from_slice(data, shape, device).unwrap(),
    }
}

/// A result as shapes and numbers, or the error it was.
type Outcome = Result<Vec<(Vec<usize>, Vec<f64>)>, String>;

fn take<R: Runtime<DType = DType>>(outputs: numr::error::Result<Vec<Tensor<R>>>) -> Outcome {
    let outputs = outputs.map_err(|e| e.to_string())?;
    let one = |t: Tensor<R>| {
        let shape = t.shape().to_vec();
        let t = t.contiguous().unwrap();
        let d: Vec<f64> = match t.dtype() {
            DType::F32 => t.to_vec::<f32>().into_iter().map(f64::from).collect(),
            DType::F64 => t.to_vec(),
            DType::I64 => t.to_vec::<i64>().into_iter().map(|v| v as f64).collect(),
            DType::I32 => t.to_vec::<i32>().into_iter().map(f64::from).collect(),
            DType::U32 => t.to_vec::<u32>().into_iter().map(f64::from).collect(),
            DType::U8 | DType::Bool => t.to_vec::<u8>().into_iter().map(f64::from).collect(),
            other => panic!("unexpected {other:?}"),
        };
        (shape, d)
    };
    Ok(outputs.into_iter().map(one).collect())
}

macro_rules! push {
    ($R:ty, $out:ident, $call:expr) => {{
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || -> numr::error::Result<Vec<Tensor<$R>>> { $call },
        ));
        let r = r.map_or(Err("PANIC".to_string()), take::<$R>);
        $out.push((stringify!($call), r));
    }};
}

macro_rules! push_all {
    ($R:ty, $out:ident, $($call:expr;)*) => {
        $({
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || -> numr::error::Result<Vec<Tensor<$R>>> { Ok(vec![$call?]) },
            ));
            let r = r.map_or(Err("PANIC".to_string()), take::<$R>);
            $out.push((stringify!($call), r));
        })*
    };
}

macro_rules! calls {
    ($R:ty, $mask:ty, $device:expr, $lay:expr) => {{
        type R = $R;
        let device = $device;
        let c = &R::default_client(&device);
        let lay = $lay;
        let f = |shape: &[usize], seed: u64| {
            put::<R, f32>(&numbers(shape.iter().product(), seed), shape, lay, &device)
        };
        let positive = |shape: &[usize], seed: u64| {
            let d: Vec<f32> = numbers(shape.iter().product(), seed)
                .iter()
                .map(|v| v.abs() + 0.05)
                .collect();
            put::<R, f32>(&d, shape, lay, &device)
        };
        let unit = |shape: &[usize], seed: u64| {
            let d: Vec<f32> = numbers(shape.iter().product(), seed).iter().map(|v| v / 2.0).collect();
            put::<R, f32>(&d, shape, lay, &device)
        };
        let ints = |shape: &[usize], below: i64, seed: u64| {
            let d: Vec<i64> = numbers(shape.iter().product(), seed)
                .iter()
                .map(|v| (v.abs() * 1000.0) as i64 % below)
                .collect();
            put::<R, i64>(&d, shape, lay, &device)
        };
        let (a, b, d) = (&f(&[4, 6], 1), &f(&[4, 6], 2), &f(&[4, 6], 3));
        let (p, q, u) = (&positive(&[4, 6], 4), &positive(&[4, 6], 5), &unit(&[4, 6], 6));
        let x = &f(&[2, 3, 5, 4], 7);
        let t3 = &f(&[3, 4, 6], 8);
        let v = &f(&[6], 9);
        let w = &positive(&[6], 10);
        let square = &{
            // Far from singular.
            let mut m = numbers(25, 11);
            (0..5).for_each(|i| m[i * 6] += 9.0);
            put::<R, f32>(&m, &[5, 5], lay, &device)
        };
        let spd = &{
            let m: Vec<f32> = (0..25)
                .map(|k| if k % 6 == 0 { 4.0 } else { 1.0 / (1 + (k / 5 + k % 5)) as f32 })
                .collect();
            put::<R, f32>(&m, &[5, 5], lay, &device)
        };
        let rhs = &f(&[5, 3], 12);
        let index = &ints(&[4, 6], 4, 13);
        let columns = &ints(&[4, 6], 6, 14);
        let few = &ints(&[3], 4, 15);
        let flat = &ints(&[5], 24, 16);
        let counts = &ints(&[4, 6], 7, 17);
        let mask = &{
            let on: Vec<$mask> = numbers(24, 18).iter().map(|&v| <$mask>::from(v > 0.3)).collect();
            put::<R, $mask>(&on, &[4, 6], lay, &device)
        };
        let scatter_index = &{
            // Unique row indices per column so parallel scatter has a single
            // well-defined output without relying on thread write order.
            let perm: Vec<i64> = (0..24)
                .map(|k| ((k / 6 + k % 6) % 4) as i64)
                .collect();
            put::<R, i64>(&perm, &[4, 6], lay, &device)
        };
        let mut out: Vec<(&'static str, Outcome)> = vec![];
        push_all! { R, out,
            c.abs(a); c.neg(a); c.sign(a); c.square(a); c.exp(a); c.exp2(a); c.expm1(a);
            c.log(p); c.log2(p); c.log10(p); c.log1p(p); c.sqrt(p); c.rsqrt(p); c.cbrt(a);
            c.recip(p); c.sin(a); c.cos(a); c.tan(u); c.asin(u); c.acos(u); c.atan(a);
            c.sinh(a); c.cosh(a); c.tanh(a); c.asinh(a); c.acosh(&c.add_scalar(p, 1.0)?);
            c.atanh(u); c.floor(a); c.ceil(a); c.round(a); c.round_ties_even(a); c.trunc(a);
            c.isnan(a); c.isinf(a); c.isfinite(a);
            c.add(a, b); c.sub(a, b); c.mul(a, b); c.div(a, p); c.pow(p, b);
            c.maximum(a, b); c.minimum(a, b); c.atan2(a, b); c.hypot(a, b);
            c.add(a, v); c.mul(v, a); c.sub(t3, a); c.div(t3, w); c.maximum(t3, a);
            c.fused_mul_add(a, b, d); c.fused_add_mul(a, b, d); c.fused_mul_add_scalar(a, 1.5, 0.5);
            c.add_scalar(a, 1.5); c.sub_scalar(a, 1.5); c.rsub_scalar(a, 1.5); c.mul_scalar(a, 1.5);
            c.div_scalar(a, 1.5); c.pow_scalar(p, 1.5); c.clamp(a, -0.5, 0.5);
            c.eq(a, b); c.ne(a, b); c.gt(a, b); c.ge(a, b); c.lt(a, v); c.le(t3, a);
            c.logical_and(mask, mask); c.logical_not(mask);
            c.where_cond(mask, a, b); c.masked_fill(a, mask, 3.0); c.masked_select(a, mask);
            c.relu(a); c.gelu(a); c.gelu_erf(a); c.silu(a); c.sigmoid(a); c.softplus(a);
            c.elu(a, 1.2); c.leaky_relu(a, 0.1); c.prelu(a, w);
            c.softmax(a, -1); c.softmax(a, 0); c.softmax(t3, 1); c.log_softmax(a, -1); c.log_softmax(t3, 0);
            c.softmax_bwd(a, b, -1); c.softmax_bwd(a, b, 0); c.softmax_with_bias(a, b, -1);
            c.gelu_mul(a, b); c.silu_mul(a, b); c.relu_mul(a, b); c.sigmoid_mul(a, b); c.gelu_erf_mul(a, b);
            c.sum(a, &[0], false); c.sum(a, &[1], true); c.sum(a, &[], false); c.sum(t3, &[0, 2], false);
            c.sum(t3, &[1], false); c.mean(a, &[1], false); c.mean(t3, &[1], false); c.prod(a, &[0], false);
            c.max(a, &[1], false); c.max(t3, &[1], false); c.min(a, &[0], false); c.min(t3, &[0, 1], false);
            c.any(mask, &[0], false); c.all(mask, &[1], false);
            c.argmax(a, 0, false); c.argmax(a, 1, false); c.argmin(t3, 1, true);
            c.logsumexp(a, &[1], false); c.logsumexp(a, &[0], true); c.logsumexp(t3, &[1], false);
            c.cumsum(a, 0); c.cumsum(a, 1); c.cumsum(t3, 1); c.cumprod(a, 1); c.cumprod(t3, 0);
            c.var(a, &[1], false, 1); c.std(a, &[0], false, 1); c.std(t3, &[1], true, 0);
            c.median(t3, Some(1), true); c.quantile(t3, 0.3, Some(2), true, "midpoint"); c.quantile(t3, 0.3, Some(1), false, "lower"); c.quantile(t3, 0.3, Some(0), false, "higher"); c.quantile(counts, 0.4, Some(1), false, "nearest");
            c.skew(&c.mul_scalar(a, 1e-5)?, &[1], false, 0); c.kurtosis(&c.mul_scalar(a, 1e-5)?, &[0], true, 0); c.skew(a, &[], false, 1); c.kurtosis(t3, &[1], false, 1); c.kurtosis(a, &[], false, 0);
            c.histogram(a, 7, None).map(|r| r.0); c.skew(a, &[1], false, 0); c.kurtosis(a, &[1], false, 0);
            c.median(a, Some(1), false); c.median(a, None, false);
            c.quantile(a, 0.3, Some(0), false, "linear"); c.percentile(a, 30.0, Some(1), false);
            c.histogram(a, 5, Some((-2.0, 2.0))).map(|r| r.0);
            c.sort(a, 1, false); c.sort(a, 0, true); c.sort(t3, 1, false); c.argsort(a, 1, false); c.argsort(a, 0, true);
            c.unique(counts, true); c.nonzero(mask); c.searchsorted(&c.sort(v, 0, false)?, a, false);
            c.reshape_like(a);
            c.cat(&[a, b], 0); c.cat(&[a, b], 1); c.cat(&[t3, t3], 1); c.stack(&[a, b], 1);
            c.repeat(a, &[2, 3]); c.repeat_interleave(a, 2, Some(0)); c.repeat_interleave(a, 3, Some(1));
            c.pad(a, &[1, 2, 3, 0], 0.5); c.pad_mode(a, &[1, 2], PadMode::Reflect); c.pad_mode(a, &[2, 2], PadMode::Replicate);
            c.roll(a, 2, 1); c.roll(a, -1, 0); c.unfold(a, 1, 3, 2);
            c.gather(a, 0, index); c.gather(a, 1, columns); c.scatter(a, 0, scatter_index, b);
            c.index_select(a, 0, few); c.index_select(a, 1, few); c.index_select(t3, 1, few);
            c.index_put(a, 0, &Tensor::<R>::from_slice(&[2i64, 0], &[2], &device)?, &f(&[2, 6], 20));
            c.take(a, flat); c.put(a, &Tensor::<R>::from_slice(&[3i64, 17, 8], &[3], &device)?, &f(&[3], 21));
            c.embedding_lookup(a, few); c.gather_2d(a, few, few); c.gather_nd(a, &ints(&[5, 2], 4, 22));
            c.scatter_reduce(a, 0, index, b, ScatterReduceOp::Sum, true); c.scatter_reduce(a, 1, columns, b, ScatterReduceOp::Max, true);
            c.scatter_reduce(a, 0, index, b, ScatterReduceOp::Mean, false); c.scatter_reduce(a, 0, index, b, ScatterReduceOp::Prod, true);
            c.bincount(&ints(&[9], 7, 23), None, 8); c.bincount(&ints(&[6], 7, 24), Some(w), 8);
            c.slice_assign(a, &f(&[4, 2], 25), 1, 3); c.slice_assign(a, &f(&[2, 6], 26), 0, 1); c.one_hot(few, 5);
            MatmulOps::matmul(c, a, &b.transpose(0, 1)?); MatmulOps::matmul(c, &a.transpose(0, 1)?, b); MatmulOps::matmul(c, t3, &b.transpose(0, 1)?);
            MatmulOps::matmul(c, square, square); MatmulOps::matmul(c, t3, &f(&[3, 6, 2], 27)); c.matmul_wide(a, &b.transpose(0, 1)?);
            c.matmul_bias(square, rhs, &f(&[3], 28));
            c.rms_norm(a, w, 1e-5); c.layer_norm(a, w, v, 1e-5); c.layer_norm(t3, w, v, 1e-5);
            c.group_norm(&f(&[2, 4, 5], 29), &positive(&[4], 30), &f(&[4], 31), 2, 1e-5); c.l2_normalize(a, -1, 1e-6); c.l2_normalize(a, 0, 1e-6);
            c.conv1d(&f(&[2, 3, 9], 32), &f(&[4, 3, 3], 33), Some(&f(&[4], 34)), 1, PaddingMode::Valid, 1, 1);
            c.conv1d(&f(&[2, 4, 9], 32), &f(&[4, 2, 3], 33), None, 2, PaddingMode::Same, 1, 2);
            c.conv2d(x, &f(&[4, 3, 2, 3], 35), Some(&f(&[4], 36)), (1, 1), PaddingMode::Valid, (1, 1), 1);
            c.conv2d(x, &f(&[2, 3, 2, 2], 35), None, (2, 1), PaddingMode::Same, (1, 2), 1);
            c.depthwise_conv2d(x, &f(&[3, 1, 2, 3], 37), None, (1, 1), PaddingMode::Valid, (1, 1));
            c.conv_transpose1d(&f(&[2, 3, 6], 38), &f(&[3, 4, 3], 39), None, 2, PaddingMode::Valid, 0, 1, 1);
            c.cdist(a, b, DistanceMetric::Euclidean); c.cdist(a, b, DistanceMetric::Manhattan); c.cdist(a, b, DistanceMetric::Cosine);
            c.pdist(a, DistanceMetric::Euclidean); c.squareform(&positive(&[6], 40), 4);
            c.einsum("ij,kj->ik", &[a, b]); c.einsum("ij->j", &[a]); c.einsum("aij,ij->a", &[t3, a]);
            c.triu(a, 1); c.tril(a, -1); c.trace(square); c.diag(square); c.diagflat(v); c.det(square); c.inverse(square);
            c.solve(square, rhs); c.kron(a, rhs); c.khatri_rao(rhs, &f(&[4, 3], 41));
            c.pinverse(a, None); c.matrix_rank(a, None); c.cond_like(square); c.cov(a, None); c.corrcoef(a);
            c.matrix_norm(a, MatrixNormOrder::Frobenius); c.mode(counts, None, false).map(|r| r.0); c.mode(counts, Some(1), false).map(|r| r.0); c.quantile(a, 0.4, None, false, "nearest"); c.argsort(t3, 2, false); numr::algorithm::polynomial::PolynomialAlgorithms::polymul(c, v, w); c.matrix_norm(a, MatrixNormOrder::Spectral); c.matrix_norm(a, MatrixNormOrder::Nuclear);
            c.lstsq(&a.transpose(0, 1)?, &f(&[6, 2], 42)); c.solve_banded(&c.add(&f(&[3, 6], 43), &put::<R, f32>(&(0..18).map(|k| if k / 6 == 1 { 9.0 } else { 0.0 }).collect::<Vec<_>>(), &[3, 6], lay, &device))?, &f(&[6, 2], 44), 1, 1);
            c.snake_beta(t3, &positive(&[4], 45), &positive(&[4], 46), 1, 1e-6); c.fwht(&f(&[3, 8], 47), 8, None);
            c.cast(a, DType::I64); c.cast(a, DType::I32); c.cast(counts, DType::F32);
            c.semiring_matmul(square, square, numr::ops::SemiringOp::MinPlus);
        }
        push!(R, out, c.topk(a, 3, 1, true, true).map(|r| vec![r.0, r.1]));
        push!(R, out, c.topk(a, 2, 0, false, true).map(|r| vec![r.0, r.1]));
        push!(R, out, c.sort_with_indices(t3, 1, true).map(|r| vec![r.0, r.1]));
        push!(R, out, c.slogdet(square).map(|r| vec![r.sign, r.logabsdet]));
        push!(R, out, c.meshgrid(&[v, w], MeshgridIndexing::Ij));
        push!(R, out, c.fused_add_rms_norm(a, b, w, 1e-5).map(|r| vec![r.0, r.1]));
        push!(R, out, c.fused_add_layer_norm(a, b, w, v, 1e-5).map(|r| vec![r.0, r.1]));
        push!(R, out, c.gelu_mul_bwd(d, a, b).map(|r| vec![r.0, r.1]));
        push!(R, out, c.silu_mul_bwd(d, a, b).map(|r| vec![r.0, r.1]));
        push!(R, out, numr::algorithm::linalg::LinearAlgebraAlgorithms::lu_decompose(c, square).map(|r| vec![r.lu]));
        push!(R, out, numr::algorithm::linalg::LinearAlgebraAlgorithms::cholesky_decompose(c, spd).map(|r| vec![r.l]));
        // No call may write to its operands.
        for (name, t) in [
            ("a", a), ("b", b), ("d", d), ("p", p), ("q", q), ("u", u), ("x", x), ("t3", t3),
            ("v", v), ("w", w), ("square", square), ("spd", spd), ("rhs", rhs),
            ("index", index), ("columns", columns), ("few", few), ("flat", flat), ("counts", counts),
        ] {
            out.push((name, take::<R>(Ok(vec![t.clone()]))));
        }
        out
    }};
}

/// Calls with a name of their own in the list above.
trait Extra<R: Runtime> {
    fn reshape_like(&self, a: &Tensor<R>) -> numr::error::Result<Tensor<R>>;
    fn cond_like(&self, a: &Tensor<R>) -> numr::error::Result<Tensor<R>>;
}
impl<R: Runtime<DType = DType>, C: numr::algorithm::linalg::LinearAlgebraAlgorithms<R>> Extra<R>
    for C
{
    fn reshape_like(&self, a: &Tensor<R>) -> numr::error::Result<Tensor<R>> {
        a.contiguous()?.reshape(&[3, 8])
    }
    fn cond_like(&self, a: &Tensor<R>) -> numr::error::Result<Tensor<R>> {
        self.cond(a)
    }
}

fn compare(
    name: &str,
    want: &[(&'static str, Outcome)],
    got: Vec<(&'static str, Outcome)>,
    broken: &mut Vec<String>,
) {
    for ((call, want), (_, got)) in want.iter().zip(got) {
        let call: String = call
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .chars()
            .take(110)
            .collect();
        match (want, got) {
            (Ok(want), Ok(got)) => {
                let shapes = |o: &Vec<(Vec<usize>, Vec<f64>)>| {
                    o.iter().map(|x| x.0.clone()).collect::<Vec<_>>()
                };
                if shapes(want) != shapes(&got) {
                    broken.push(format!(
                        "{name}: {call}: shapes {:?}, want {:?}",
                        shapes(&got),
                        shapes(want)
                    ));
                    continue;
                }
                let pairs = || {
                    want.iter()
                        .zip(&got)
                        .flat_map(|(w, g)| w.1.iter().zip(&g.1))
                };
                let size = pairs()
                    .map(|(w, _)| w.abs())
                    .filter(|w| w.is_finite())
                    .fold(1.0, f64::max);
                let same = |w: f64, g: f64| {
                    w == g || (w.is_nan() && g.is_nan()) || (w - g).abs() <= 2e-4 * size
                };
                if let Some((w, g)) = pairs().find(|(w, g)| !same(**w, **g)) {
                    broken.push(format!("{name}: {call}: {g}, want {w}"));
                }
            }
            (Err(w), Err(_)) if w != "PANIC" => {
                broken.push(format!("{name}: {call}: refused everywhere: {w}"))
            }
            (Err(w), _) => broken.push(format!("{name}: {call}: the CPU gave {w}")),
            // What a backend does not have yet it must say.
            (Ok(_), Err(e))
                if e.contains("not implemented")
                    || e.contains("not supported")
                    || e.contains("nsupported") =>
            {
                println!("{name}: {call}: {e}");
            }
            (Ok(_), Err(e)) => broken.push(format!("{name}: {call}: {e}")),
        }
    }
}

macro_rules! check {
    ($R:ty, $mask:ty, $device:expr, $name:literal) => {{
        let want = calls!(
            numr::runtime::cpu::CpuRuntime,
            u8,
            numr::runtime::cpu::CpuDevice::new(),
            Lay::Plain
        );
        let mut broken = vec![];
        for lay in [Lay::Plain, Lay::Transposed, Lay::Sliced] {
            let got = calls!($R, $mask, $device, lay);
            compare(&format!("{} {lay:?}", $name), &want, got, &mut broken);
        }
        assert!(
            broken.is_empty(),
            "{} calls broken:\n{}",
            broken.len(),
            broken.join("\n")
        );
    }};
}

#[test]
fn the_cpu_reads_views() {
    check!(
        numr::runtime::cpu::CpuRuntime,
        u8,
        numr::runtime::cpu::CpuDevice::new(),
        "cpu"
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_reads_views_and_agrees_with_the_cpu() {
    check!(
        numr::runtime::wgpu::WgpuRuntime,
        u32,
        numr::runtime::wgpu::WgpuDevice::new(0),
        "wgpu"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_reads_views_and_agrees_with_the_cpu() {
    if !numr::runtime::cuda::is_cuda_available() {
        return;
    }
    check!(
        numr::runtime::cuda::CudaRuntime,
        u8,
        numr::runtime::cuda::CudaDevice::new(0),
        "cuda"
    );
}
