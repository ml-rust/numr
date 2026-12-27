//! Dense decompositions and matrix functions checked on every backend by the
//! identity that defines them, over random matrices and the awkward ones.

use numr::algorithm::linalg::{LinearAlgebraAlgorithms, MatrixFunctionsAlgorithms};
use numr::dtype::DType;
use numr::ops::TypeConversionOps;
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn vec(&mut self, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0)
            .collect()
    }
}

/// A dense row-major matrix.
#[derive(Clone, Debug)]
struct M {
    d: Vec<f64>,
    n: usize,
    m: usize,
}

impl M {
    fn new(d: Vec<f64>, n: usize, m: usize) -> Self {
        assert_eq!(d.len(), n * m);
        Self { d, n, m }
    }
    fn from(n: usize, f: impl Fn(usize, usize) -> f64) -> Self {
        Self::new((0..n * n).map(|k| f(k / n, k % n)).collect(), n, n)
    }
    fn eye(n: usize) -> Self {
        Self::from(n, |i, j| f64::from(i == j))
    }
    fn mul(&self, o: &M) -> M {
        assert_eq!(self.m, o.n);
        let mut d = vec![0.0; self.n * o.m];
        for i in 0..self.n {
            for j in 0..o.m {
                d[i * o.m + j] = (0..self.m)
                    .map(|k| self.d[i * self.m + k] * o.d[k * o.m + j])
                    .sum();
            }
        }
        M::new(d, self.n, o.m)
    }
    fn tr(&self) -> M {
        let d = (0..self.m).flat_map(|j| (0..self.n).map(move |i| (i, j)));
        let d = d.map(|(i, j)| self.d[i * self.m + j]).collect();
        M::new(d, self.m, self.n)
    }
    fn add(&self, o: &M, k: f64) -> M {
        let d = self.d.iter().zip(&o.d).map(|(a, b)| a + k * b).collect();
        M::new(d, self.n, self.m)
    }
    fn scale(&self, k: f64) -> M {
        M::new(self.d.iter().map(|a| a * k).collect(), self.n, self.m)
    }
    fn max(&self) -> f64 {
        self.d.iter().fold(0.0, |a, b| {
            if b.is_nan() || a.is_nan() {
                f64::NAN
            } else {
                a.max(b.abs())
            }
        })
    }
}

/// A backend with the dtype it computes in, and every identity it broke.
struct Backend<R: Runtime<DType = DType>> {
    client: R::Client,
    device: R::Device,
    dtype: DType,
    broken: Vec<String>,
}

impl<R> Backend<R>
where
    R: Runtime<DType = DType>,
    R::Client: RuntimeClient<R>
        + TypeConversionOps<R>
        + LinearAlgebraAlgorithms<R>
        + MatrixFunctionsAlgorithms<R>,
{
    /// `a` as a transposed view, whose elements do not lie in order.
    fn put(&self, a: &M) -> Tensor<R> {
        self.put_plain(&a.tr()).transpose(0, 1).unwrap()
    }
    fn put_plain(&self, a: &M) -> Tensor<R> {
        let shape = [a.n, a.m];
        if self.dtype == DType::F64 {
            return Tensor::from_slice(&a.d, &shape, &self.device).unwrap();
        }
        let narrow: Vec<f32> = a.d.iter().map(|&v| v as f32).collect();
        Tensor::from_slice(&narrow, &shape, &self.device).unwrap()
    }
    fn get(&self, t: &Tensor<R>) -> M {
        let size = |k: usize| t.shape().get(k).copied().unwrap_or(1);
        let (n, m) = (size(0), size(1));
        let t = t.contiguous().unwrap();
        let d = if self.dtype == DType::F64 {
            t.to_vec::<f64>()
        } else {
            t.to_vec::<f32>().into_iter().map(f64::from).collect()
        };
        M::new(d, n, m)
    }
    fn eps(&self) -> f64 {
        match self.dtype {
            DType::F64 => f64::EPSILON,
            _ => f64::from(f32::EPSILON),
        }
    }
    /// Expect `ok`, else note what broke.
    fn expect(&mut self, ok: bool, what: String) {
        if !ok {
            self.broken.push(what);
        }
    }
    /// Expect `got` within `tol` machine epsilons of `want`, relative to the
    /// largest element of either.
    fn same(&mut self, got: &M, want: &M, tol: f64, what: String) {
        let off = got.add(want, -1.0).max();
        let size = want.max().max(got.max()).max(1e-30);
        let ok = off <= tol * self.eps() * size;
        self.expect(ok, format!("{what}: off by {off:.1e} of {size:.1e}"));
    }
    fn orthogonal(&mut self, q: &M, what: String) {
        self.same(&q.tr().mul(q), &M::eye(q.m), 100.0, what);
    }
    fn unwrap<X>(&mut self, x: numr::error::Result<X>, what: &str) -> Option<X> {
        match x {
            Ok(x) => Some(x),
            Err(e) => {
                self.broken.push(format!("{what}: {e}"));
                None
            }
        }
    }

    fn squares(&self, seed: u64) -> Vec<(String, M)> {
        let mut r = Rng(seed);
        let mut out = vec![];
        for n in 1..=9 {
            for i in 0..3 {
                out.push((format!("random {i} of {n}"), M::new(r.vec(n * n), n, n)));
            }
        }
        out.push(("random of 40".to_string(), M::new(r.vec(1600), 40, 40)));
        for n in [2, 3, 5] {
            let q = M::new(r.vec(n * n), n, n);
            let g = M::new(r.vec(n * 2), n, 2);
            out.extend([
                (format!("zero {n}"), M::from(n, |_, _| 0.0)),
                (format!("identity {n}"), M::eye(n)),
                (format!("ones {n}"), M::from(n, |_, _| 1.0)),
                (
                    format!("cycle {n}"),
                    M::from(n, |i, j| f64::from((i + 1) % n == j)),
                ),
                (
                    format!("jordan {n}"),
                    M::from(n, |i, j| if i == j { 2.0 } else { f64::from(i + 1 == j) }),
                ),
                (
                    format!("lower {n}"),
                    M::from(n, |i, j| if i >= j { (i + j + 1) as f64 } else { 0.0 }),
                ),
                (
                    format!("skew {n}"),
                    M::from(n, |i, j| (i as f64 - j as f64) * 0.7),
                ),
                (format!("small {n}"), q.scale(1e-12)),
                (format!("large {n}"), q.scale(1e12)),
                (format!("rank 2 of {n}"), g.mul(&g.tr())),
            ]);
        }
        out
    }

    fn schur(&mut self) {
        for (name, a) in self.squares(1) {
            let s = self.client.schur_decompose(&self.put(&a));
            let Some(s) = self.unwrap(s, &format!("{name}: schur")) else {
                continue;
            };
            let (z, t) = (self.get(&s.z), self.get(&s.t));
            self.orthogonal(&z, format!("{name}: schur Z"));
            self.same(
                &z.mul(&t).mul(&z.tr()),
                &a,
                100.0,
                format!("{name}: Z T Z'"),
            );
            let n = a.n;
            let below = |i: usize| i > 0 && i < n && t.d[i * n + i - 1] != 0.0;
            let real = |i: usize| {
                let c = t.d[i * n + i - 1];
                let half = (t.d[(i - 1) * (n + 1)] - t.d[i * (n + 1)]) / 2.0;
                (half / c).powi(2) + t.d[(i - 1) * n + i] / c >= 0.0
            };
            let quasi = (0..n).all(|i| {
                (0..i.saturating_sub(1)).all(|j| t.d[i * n + j] == 0.0)
                    && !(below(i) && (below(i + 1) || real(i)))
            });
            self.expect(quasi, format!("{name}: schur T is quasi-triangular"));

            let c = self.client.rsf2csf(&s);
            let Some(c) = self.unwrap(c, &format!("{name}: rsf2csf")) else {
                continue;
            };
            let (zr, zi) = (self.get(&c.z_real), self.get(&c.z_imag));
            let (tr, ti) = (self.get(&c.t_real), self.get(&c.t_imag));
            let triangular =
                (0..n).all(|i| (0..i).all(|j| tr.d[i * n + j] == 0.0 && ti.d[i * n + j] == 0.0));
            self.expect(triangular, format!("{name}: complex T is triangular"));
            let xr = zr.mul(&tr).add(&zi.mul(&ti), -1.0);
            let xi = zr.mul(&ti).add(&zi.mul(&tr), 1.0);
            let re = xr.mul(&zr.tr()).add(&xi.mul(&zi.tr()), 1.0);
            let im = xi.mul(&zr.tr()).add(&xr.mul(&zi.tr()), -1.0);
            self.same(&re, &a, 200.0, format!("{name}: complex Z T Z*"));
            let real = im.max() <= 200.0 * self.eps() * a.max();
            self.expect(real, format!("{name}: complex Z T Z* is real"));
        }
    }

    fn eigen(&mut self) {
        for (name, a) in self.squares(2) {
            let e = self.client.eig_decompose(&self.put(&a));
            let Some(e) = self.unwrap(e, &format!("{name}: eig")) else {
                continue;
            };
            let (vr, vi) = (
                self.get(&e.eigenvectors_real),
                self.get(&e.eigenvectors_imag),
            );
            let (wr, wi) = (
                self.get(&e.eigenvalues_real).d,
                self.get(&e.eigenvalues_imag).d,
            );
            let (ar, ai) = (a.mul(&vr), a.mul(&vi));
            let n = a.n;
            let mut worst = 0.0f64;
            let mut unit = true;
            for j in 0..n {
                let mut norm = 0.0;
                for i in 0..n {
                    let (x, y) = (vr.d[i * n + j], vi.d[i * n + j]);
                    norm += x * x + y * y;
                    let re = ar.d[i * n + j] - (wr[j] * x - wi[j] * y);
                    let im = ai.d[i * n + j] - (wr[j] * y + wi[j] * x);
                    let off = re.hypot(im);
                    worst = if off.is_nan() {
                        f64::INFINITY
                    } else {
                        worst.max(off)
                    };
                }
                unit &= (norm - 1.0).abs() < 1e-4;
            }
            self.expect(unit, format!("{name}: eigenvectors of length 1"));
            let ok = worst <= 200.0 * self.eps() * a.max() * n as f64;
            self.expect(
                ok,
                format!("{name}: A v - w v is {worst:.1e} of {:.1e}", a.max()),
            );
        }
    }

    fn qz(&mut self) {
        let mut r = Rng(3);
        for (name, a) in self.squares(3) {
            let n = a.n;
            let full = M::new(r.vec(n * n), n, n);
            let mut singular = full.clone();
            (0..n).for_each(|j| singular.d[j] = 0.0);
            for (kind, b) in [("full", full), ("singular", singular)] {
                let name = format!("{name}, {kind} B");
                let g = self.client.qz_decompose(&self.put(&a), &self.put(&b));
                let Some(g) = self.unwrap(g, &format!("{name}: qz")) else {
                    continue;
                };
                let (q, z) = (self.get(&g.q), self.get(&g.z));
                let (s, t) = (self.get(&g.s), self.get(&g.t));
                self.orthogonal(&q, format!("{name}: qz Q"));
                self.orthogonal(&z, format!("{name}: qz Z"));
                self.same(
                    &q.mul(&s).mul(&z.tr()),
                    &a,
                    200.0,
                    format!("{name}: Q S Z'"),
                );
                self.same(
                    &q.mul(&t).mul(&z.tr()),
                    &b,
                    200.0,
                    format!("{name}: Q T Z'"),
                );
                let shape = (0..n).all(|i| {
                    (0..i).all(|j| t.d[i * n + j] == 0.0 && (j + 1 == i || s.d[i * n + j] == 0.0))
                });
                self.expect(shape, format!("{name}: S and T are triangular"));
                // The eigenvalues of a triangular pair are its ratios.
                let wr = self.get(&g.eigenvalues_real).d;
                let wi = self.get(&g.eigenvalues_imag).d;
                let block = |i: usize| i < n && s.d[i * n + i - 1] != 0.0;
                for i in 0..n {
                    let (x, y) = (s.d[i * (n + 1)], t.d[i * (n + 1)]);
                    if (i > 0 && block(i)) || block(i + 1) {
                        self.expect(wi[i] != 0.0, format!("{name}: a real pair as a block"));
                    } else if y != 0.0 {
                        let ok = wi[i] == 0.0 && (wr[i] - x / y).abs() <= 1e-5 * (x / y).abs();
                        self.expect(ok, format!("{name}: eigenvalue {} of {x} / {y}", wr[i]));
                    } else {
                        self.expect(wr[i].is_infinite(), format!("{name}: {} over 0", wr[i]));
                    }
                }
            }
        }
    }

    fn functions(&mut self) {
        for (name, a) in self.squares(6) {
            if name.starts_with("large") || name.starts_with("small") {
                continue;
            }
            let n = a.n;
            let a = if n > 9 { a.scale(0.1) } else { a };
            let halvings = 4;
            let small = a.scale(0.5f64.powi(halvings));
            let (mut series, mut term) = (M::eye(n), M::eye(n));
            for k in 1..40 {
                term = term.mul(&small).scale(1.0 / f64::from(k));
                series = series.add(&term, 1.0);
            }
            for _ in 0..halvings {
                series = series.mul(&series);
            }
            if let Some(e) = {
                let x = self.client.expm(&self.put(&a));
                self.unwrap(x, &format!("{name}: expm"))
            } {
                let e = self.get(&e);
                self.same(&e, &series, 2e3, format!("{name}: expm"));
            }

            // exp(tame), whose logarithm, root and sign are known.
            let tame = a.scale(1.0 / (a.max() * n as f64).max(1.0));
            let (mut e, mut term) = (M::eye(n), M::eye(n));
            for k in 1..25 {
                term = term.mul(&tame).scale(1.0 / f64::from(k));
                e = e.add(&term, 1.0);
            }
            let on = self.put(&e);
            let l = self.client.logm(&on);
            if let Some(l) = self.unwrap(l, &format!("{name}: logm")) {
                let l = self.get(&l);
                self.same(
                    &l.add(&M::eye(n), 1.0),
                    &tame.add(&M::eye(n), 1.0),
                    1e3,
                    format!("{name}: logm"),
                );
            }
            let root = self.client.sqrtm(&on);
            if let Some(root) = self.unwrap(root, &format!("{name}: sqrtm")) {
                let root = self.get(&root);
                self.same(&root.mul(&root), &e, 200.0, format!("{name}: sqrtm"));
            }
            let third = self.client.fractional_matrix_power(&on, 1.0 / 3.0);
            if let Some(x) = self.unwrap(third, &format!("{name}: cube root")) {
                let x = self.get(&x);
                self.same(&x.mul(&x).mul(&x), &e, 2e3, format!("{name}: cube root"));
            }
            let sign = self.client.signm(&on);
            if let Some(x) = self.unwrap(sign, &format!("{name}: signm")) {
                let x = self.get(&x);
                self.same(&x, &M::eye(n), 1e3, format!("{name}: signm"));
            }
        }
        // V D V' with an orthogonal V: known eigenvalues on both sides of 0.
        for n in 2..7 {
            let u = M::new(Rng(n as u64).vec(n), n, 1);
            let long = u.tr().mul(&u).d[0];
            let v = M::eye(n).add(&u.mul(&u.tr()), -2.0 / long);
            let with = |f: &dyn Fn(f64) -> f64| {
                let d = M::from(n, |i, j| if i == j { f(i as f64 - 0.5) } else { 0.0 });
                v.mul(&d).mul(&v.tr())
            };
            let a = self.put(&with(&|x| x));
            type F = fn(f64) -> f64;
            let results: [(&str, numr::error::Result<Tensor<R>>, F); 4] = [
                ("signm", self.client.signm(&a), f64::signum),
                ("funm sin", self.client.funm(&a, f64::sin), f64::sin),
                (
                    "power 5",
                    self.client.fractional_matrix_power(&a, 5.0),
                    |x| x.powi(5),
                ),
                (
                    "power -3",
                    self.client.fractional_matrix_power(&a, -3.0),
                    |x| x.powi(-3),
                ),
            ];
            for (what, x, f) in results {
                if let Some(x) = self.unwrap(x, &format!("{what} of {n}")) {
                    let x = self.get(&x);
                    self.same(&x, &with(&f), 1e3, format!("{what} of {n}"));
                }
            }
            let refused = self.client.logm(&a).is_err() && self.client.sqrtm(&a).is_err();
            self.expect(
                refused,
                format!("logm and sqrtm refuse a negative eigenvalue, {n}"),
            );
        }
    }

    fn solvers(&mut self) {
        let mut r = Rng(5);
        for (name, a) in self.squares(5) {
            let n = a.n;
            let on = self.put(&a);
            let q = self.client.qr_decompose(&on);
            if let Some(q) = self.unwrap(q, &format!("{name}: qr")) {
                let (q, x) = (self.get(&q.q), self.get(&q.r));
                self.orthogonal(&q, format!("{name}: qr Q"));
                self.same(&q.mul(&x), &a, 100.0, format!("{name}: Q R"));
            }
            let s = self.client.svd_decompose(&on);
            if let Some(s) = self.unwrap(s, &format!("{name}: svd")) {
                let (u, w, vt) = (self.get(&s.u), self.get(&s.s).d, self.get(&s.vt));
                let d = M::from(n, |i, j| if i == j { w[i] } else { 0.0 });
                self.orthogonal(&u, format!("{name}: svd U"));
                self.orthogonal(&vt, format!("{name}: svd V"));
                self.same(&u.mul(&d).mul(&vt), &a, 200.0, format!("{name}: U S V'"));
            }
            let c = self.client.cond(&on);
            if let (Some(c), true) = (self.unwrap(c, &format!("{name}: cond")), a.max() > 0.0) {
                let scaled = self.client.cond(&self.put(&a.scale(1e-8))).unwrap();
                let (c, scaled) = (self.get(&c).d[0], self.get(&scaled).d[0]);
                let close = (c - scaled).abs() <= 1e-3 * c || c > 1e4;
                self.expect(close, format!("{name}: cond {c} is {scaled} when scaled"));
            }
            let even = a.add(&a.tr(), 1.0);
            let e = self.client.eig_decompose_symmetric(&self.put(&even));
            if let Some(e) = self.unwrap(e, &format!("{name}: eigh")) {
                let (w, v) = (self.get(&e.eigenvalues).d, self.get(&e.eigenvectors));
                let d = M::from(n, |i, j| if i == j { w[i] } else { 0.0 });
                self.orthogonal(&v, format!("{name}: eigh V"));
                self.same(
                    &v.mul(&d).mul(&v.tr()),
                    &even,
                    200.0,
                    format!("{name}: V W V'"),
                );
            }
            let p = self.client.polar_decompose(&on);
            if let Some(p) = self.unwrap(p, &format!("{name}: polar")) {
                let (u, h) = (self.get(&p.u), self.get(&p.p));
                self.orthogonal(&u, format!("{name}: polar U"));
                self.same(&u.mul(&h), &a, 200.0, format!("{name}: U P"));
            }
            // Far from singular, at the scale of `a`.
            let size = a.max().max(1e-20);
            let good = a.add(&M::eye(n), 2.0 * n as f64 * size);
            let b = M::new(r.vec(n * 3), n, 3);
            let x = self.client.solve(&self.put(&good), &self.put(&b));
            if let Some(x) = self.unwrap(x, &format!("{name}: solve")) {
                let x = self.get(&x);
                self.same(&good.mul(&x), &b, 200.0, format!("{name}: A X"));
            }
            let x = self.client.inverse(&self.put(&good));
            if let Some(x) = self.unwrap(x, &format!("{name}: inverse")) {
                let x = self.get(&x);
                self.same(
                    &good.mul(&x),
                    &M::eye(n),
                    200.0,
                    format!("{name}: A inv(A)"),
                );
            }
        }
    }

    fn verdict(&self) {
        let shown: Vec<_> = self.broken.iter().take(60).cloned().collect();
        assert!(
            self.broken.is_empty(),
            "{} identities broken:\n{}",
            self.broken.len(),
            shown.join("\n")
        );
    }
}

macro_rules! on_backend {
    ($name:ident, $open:expr) => {
        mod $name {
            use super::*;

            #[test]
            fn schur_forms_rebuild_the_matrix() {
                $open.into_iter().for_each(|mut b| {
                    b.schur();
                    b.verdict();
                });
            }
            #[test]
            fn eigenvectors_satisfy_their_equation() {
                $open.into_iter().for_each(|mut b| {
                    b.eigen();
                    b.verdict();
                });
            }
            #[test]
            fn generalized_schur_forms_rebuild_the_pair() {
                $open.into_iter().for_each(|mut b| {
                    b.qz();
                    b.verdict();
                });
            }
            #[test]
            fn matrix_functions_invert_each_other() {
                $open.into_iter().for_each(|mut b| {
                    b.functions();
                    b.verdict();
                });
            }
            #[test]
            fn factorizations_and_solvers_have_no_residual() {
                $open.into_iter().for_each(|mut b| {
                    b.solvers();
                    b.verdict();
                });
            }
        }
    };
}

fn backends<R: Runtime<DType = DType>>(device: R::Device, dtypes: &[DType]) -> Vec<Backend<R>> {
    let open = |&dtype| Backend {
        client: R::default_client(&device),
        device: device.clone(),
        dtype,
        broken: vec![],
    };
    dtypes.iter().map(open).collect()
}

on_backend!(
    cpu,
    backends::<numr::runtime::cpu::CpuRuntime>(Default::default(), &[DType::F32, DType::F64])
);

#[cfg(feature = "wgpu")]
on_backend!(
    wgpu,
    backends::<numr::runtime::wgpu::WgpuRuntime>(Default::default(), &[DType::F32])
);

#[cfg(feature = "cuda")]
on_backend!(
    cuda,
    backends::<numr::runtime::cuda::CudaRuntime>(
        numr::runtime::cuda::CudaDevice::new(0),
        &[DType::F32, DType::F64]
    )
);
