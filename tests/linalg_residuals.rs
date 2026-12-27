//! Matrix decompositions and functions checked by the identity that defines
//! them, over random matrices and the awkward ones.

use numr::algorithm::linalg::{LinearAlgebraAlgorithms, MatrixFunctionsAlgorithms};
use numr::prelude::{CpuClient, CpuDevice, CpuRuntime, Tensor};

type T = Tensor<CpuRuntime>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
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
    fn eye(n: usize) -> Self {
        Self::new(
            (0..n * n).map(|i| f64::from(i % (n + 1) == 0)).collect(),
            n,
            n,
        )
    }
    fn of(t: &T) -> Self {
        let s = t.shape().to_vec();
        Self::new(
            t.contiguous().unwrap().to_vec(),
            s[0],
            s.get(1).copied().unwrap_or(1),
        )
    }
    fn t(&self) -> T {
        T::from_slice(&self.d, &[self.n, self.m], &CpuDevice::new()).unwrap()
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
        M::new(
            d.map(|(i, j)| self.d[i * self.m + j]).collect(),
            self.m,
            self.n,
        )
    }
    fn add(&self, o: &M, k: f64) -> M {
        M::new(
            self.d.iter().zip(&o.d).map(|(a, b)| a + k * b).collect(),
            self.n,
            self.m,
        )
    }
    fn scale(&self, k: f64) -> M {
        M::new(self.d.iter().map(|a| a * k).collect(), self.n, self.m)
    }
    fn max(&self) -> f64 {
        self.d.iter().fold(
            0.0,
            |a, b| if b.is_nan() { f64::NAN } else { a.max(b.abs()) },
        )
    }
    #[track_caller]
    fn is(&self, want: &M, tol: f64, what: &str) {
        assert_eq!((self.n, self.m), (want.n, want.m), "{what}: shape");
        let off = self.add(want, -1.0).max();
        let size = want.max().max(self.max()).max(f64::MIN_POSITIVE);
        assert!(
            off <= tol * size,
            "{what}: off by {off:e} of {size:e}\ngot  {self:?}\nwant {want:?}"
        );
    }
    #[track_caller]
    fn is_orthogonal(&self, what: &str) {
        self.tr()
            .mul(self)
            .is(&M::eye(self.m), 1e-10, &format!("{what} is orthogonal"));
    }
}

fn number(t: &T) -> f64 {
    t.contiguous().unwrap().to_vec::<f64>()[0]
}

/// The determinant by cofactors.
fn determinant(a: &M) -> f64 {
    if a.n == 0 {
        return 1.0;
    }
    let minor = |j: usize| {
        let rest = (1..a.n).flat_map(|i| (0..a.n).filter(move |&k| k != j).map(move |k| (i, k)));
        M::new(
            rest.map(|(i, k)| a.d[i * a.n + k]).collect(),
            a.n - 1,
            a.n - 1,
        )
    };
    (0..a.n)
        .map(|j| [1.0, -1.0][j % 2] * a.d[j] * determinant(&minor(j)))
        .sum()
}

#[test]
fn rank_and_determinant_of_any_matrix() {
    let c = cpu();
    let rank = |a: &M| c.matrix_rank(&a.t(), None).unwrap().to_vec::<i64>()[0] as usize;
    let mut r = Rng(9);
    for _ in 0..80 {
        let (n, m) = (1 + r.below(7), 1 + r.below(7));
        let k = r.below(n.min(m) + 1);
        let a = M::new(r.vec(n * k), n, k).mul(&M::new(r.vec(k * m), k, m));
        assert_eq!(rank(&a), k, "rank of {a:?}");
        assert_eq!(rank(&a.scale(1e-30)), k, "rank of a small {a:?}");
    }
    assert_eq!(rank(&M::new(vec![0.0, 1.0, 0.0, 0.0], 2, 2)), 1);

    for (name, a) in squares(10) {
        if a.n > 6 || name.starts_with("large") || name.starts_with("small") {
            continue;
        }
        let want = determinant(&a);
        let size = a.max().max(1.0).powi(a.n as i32);
        let got = number(&c.det(&a.t()).unwrap());
        assert!(
            (got - want).abs() < 1e-11 * size,
            "{name}: det {got} {want}"
        );
        let s = c.slogdet(&a.t()).unwrap();
        let back = number(&s.sign) * number(&s.logabsdet).exp();
        assert!(
            (back - want).abs() < 1e-11 * size,
            "{name}: slogdet {back} {want}"
        );
    }
    // Small is not singular.
    let tiny = M::eye(3).scale(1e-20);
    M::of(&c.inverse(&tiny.t()).unwrap()).is(
        &M::eye(3).scale(1e20),
        1e-14,
        "inverse of a tiny matrix",
    );
    assert_eq!(number(&c.cond(&tiny.t()).unwrap()), 1.0);
    let thirds = M::new((1..10).map(f64::from).collect(), 3, 3);
    assert!(
        c.inverse(&thirds.t()).is_err(),
        "a singular matrix has no inverse"
    );
}

fn cpu() -> CpuClient {
    CpuClient::new(CpuDevice::new())
}

/// Random square matrices, then the ones a careless iteration stalls on.
fn squares(seed: u64) -> Vec<(String, M)> {
    let mut r = Rng(seed);
    let mut out = vec![];
    for i in 0..60 {
        let n = 1 + r.below(9);
        out.push((format!("random {i} of {n}"), M::new(r.vec(n * n), n, n)));
    }
    for n in 2..7 {
        let at = |f: &dyn Fn(usize, usize) -> f64| {
            M::new((0..n * n).map(|k| f(k / n, k % n)).collect(), n, n)
        };
        out.push((format!("zero {n}"), at(&|_, _| 0.0)));
        out.push((format!("identity {n}"), M::eye(n)));
        out.push((format!("ones {n}"), at(&|_, _| 1.0)));
        out.push((
            format!("cycle {n}"),
            at(&|i, j| f64::from((i + 1) % n == j)),
        ));
        out.push((
            format!("jordan {n}"),
            at(&|i, j| if i == j { 2.0 } else { f64::from(i + 1 == j) }),
        ));
        out.push((
            format!("lower {n}"),
            at(&|i, j| if i >= j { (i + j + 1) as f64 } else { 0.0 }),
        ));
        out.push((format!("skew {n}"), at(&|i, j| (i as f64 - j as f64) * 0.7)));
        let q = M::new(r.vec(n * n), n, n);
        out.push((format!("small {n}"), q.scale(1e-120)));
        out.push((format!("large {n}"), q.scale(1e120)));
        let g = M::new(r.vec(n * 2), n, 2);
        out.push((format!("rank 2 of {n}"), g.mul(&g.tr())));
    }
    out
}

#[test]
fn schur_form_is_quasi_triangular() {
    let c = cpu();
    for (name, a) in squares(1) {
        let s = c.schur_decompose(&a.t()).unwrap();
        let (z, t) = (M::of(&s.z), M::of(&s.t));
        z.is_orthogonal(&name);
        z.mul(&t)
            .mul(&z.tr())
            .is(&a, 1e-10, &format!("{name}: Z T Z'"));
        let n = a.n;
        for i in 0..n {
            for j in 0..i.saturating_sub(1) {
                assert_eq!(t.d[i * n + j], 0.0, "{name}: below the subdiagonal");
            }
        }
        for i in 0..n.saturating_sub(1) {
            let below = t.d[(i + 1) * n + i];
            if below == 0.0 {
                continue;
            }
            if i + 2 < n {
                assert_eq!(
                    t.d[(i + 2) * n + i + 1],
                    0.0,
                    "{name}: overlapping blocks {t:?}"
                );
            }
            let (p, q, s) = (t.d[i * n + i], t.d[i * n + i + 1], t.d[(i + 1) * n + i + 1]);
            // As a ratio, so that a tiny matrix does not underflow.
            assert!(
                ((p - s) / 2.0 / below).powi(2) + q / below < 0.0,
                "{name}: a real pair left as a block {t:?}"
            );
        }
    }
}

#[test]
fn eigenvectors_satisfy_their_equation() {
    let c = cpu();
    for (name, a) in squares(2) {
        let e = c.eig_decompose(&a.t()).unwrap();
        let (vr, vi) = (M::of(&e.eigenvectors_real), M::of(&e.eigenvectors_imag));
        let (wr, wi) = (M::of(&e.eigenvalues_real).d, M::of(&e.eigenvalues_imag).d);
        let (ar, ai) = (a.mul(&vr), a.mul(&vi));
        let n = a.n;
        let size = a.max().max(f64::MIN_POSITIVE);
        for j in 0..n {
            let norm = (0..n)
                .map(|i| vr.d[i * n + j].powi(2) + vi.d[i * n + j].powi(2))
                .sum::<f64>();
            assert!(
                (norm - 1.0).abs() < 1e-6,
                "{name}: eigenvector {j} has squared length {norm}"
            );
            for i in 0..n {
                let (x, y) = (vr.d[i * n + j], vi.d[i * n + j]);
                let re = ar.d[i * n + j] - (wr[j] * x - wi[j] * y);
                let im = ai.d[i * n + j] - (wr[j] * y + wi[j] * x);
                assert!(
                    re.hypot(im) < 1e-7 * size,
                    "{name}: A v - w v is {re:e} {im:e} for {j}: {wr:?} {wi:?}"
                );
            }
        }
        let trace: f64 = (0..n).map(|i| a.d[i * n + i]).sum();
        assert!(
            (wr.iter().sum::<f64>() - trace).abs() < 1e-9 * size * n as f64,
            "{name}: trace"
        );
    }
}

#[test]
fn symmetric_eigenvectors_diagonalise() {
    let c = cpu();
    for (name, a) in squares(3) {
        let a = a.add(&a.tr(), 1.0);
        let e = c.eig_decompose_symmetric(&a.t()).unwrap();
        let v = M::of(&e.eigenvectors);
        let w = M::of(&e.eigenvalues).d;
        v.is_orthogonal(&name);
        let n = a.n;
        let mut d = M::eye(n);
        for i in 0..n {
            d.d[i * (n + 1)] = w[i];
        }
        v.mul(&d)
            .mul(&v.tr())
            .is(&a, 1e-9, &format!("{name}: V W V'"));
    }
}

fn rectangles(seed: u64) -> Vec<(String, M)> {
    let mut r = Rng(seed);
    let mut out = squares(seed + 100);
    for _ in 0..60 {
        let (n, m) = (1 + r.below(8), 1 + r.below(8));
        out.push((format!("random {n}x{m}"), M::new(r.vec(n * m), n, m)));
        let (g, h) = (M::new(r.vec(n), n, 1), M::new(r.vec(m), 1, m));
        out.push((format!("rank 1 {n}x{m}"), g.mul(&h)));
    }
    out
}

#[test]
fn orthogonal_factorisations_rebuild_the_matrix() {
    let c = cpu();
    for (name, a) in rectangles(4) {
        for (kind, f) in [
            ("full", c.qr_decompose(&a.t())),
            ("thin", c.qr_decompose_thin(&a.t())),
        ] {
            let f = f.unwrap();
            let (q, r) = (M::of(&f.q), M::of(&f.r));
            q.is_orthogonal(&format!("{name} {kind} Q"));
            q.mul(&r).is(&a, 1e-10, &format!("{name}: {kind} QR"));
            for i in 0..r.n {
                for j in 0..i.min(r.m) {
                    assert!(
                        r.d[i * r.m + j].abs() <= 1e-10 * a.max(),
                        "{name}: R is triangular {r:?}"
                    );
                }
            }
        }

        let s = c.svd_decompose(&a.t()).unwrap();
        let (u, vt, w) = (M::of(&s.u), M::of(&s.vt), M::of(&s.s).d);
        let k = a.n.min(a.m);
        assert_eq!(w.len(), k, "{name}: singular values");
        assert!(
            w.windows(2).all(|p| p[0] >= p[1]) && w.iter().all(|&x| x >= 0.0),
            "{name}: order {w:?}"
        );
        let mut sigma = M::new(vec![0.0; u.m * vt.n], u.m, vt.n);
        for i in 0..k {
            sigma.d[i * vt.n + i] = w[i];
        }
        u.mul(&sigma)
            .mul(&vt)
            .is(&a, 1e-9, &format!("{name}: U S V'"));
        u.is_orthogonal(&format!("{name} U"));
        vt.tr().is_orthogonal(&format!("{name} V"));

        let p = M::of(&c.pinverse(&a.t(), None).unwrap());
        a.mul(&p).mul(&a).is(&a, 1e-8, &format!("{name}: A P A"));
        p.mul(&a).mul(&p).is(&p, 1e-7, &format!("{name}: P A P"));
    }
}

#[test]
fn solutions_have_no_residual() {
    let c = cpu();
    let mut r = Rng(5);
    for i in 0..80 {
        let n = 1 + r.below(8);
        let a = M::new(r.vec(n * n), n, n);
        let b = M::new(r.vec(n * 3), n, 3);
        let name = format!("round {i} of {n}");
        // A nearly singular draw loses digits to its condition.
        let cond = c
            .cond(&a.t())
            .unwrap()
            .contiguous()
            .unwrap()
            .to_vec::<f64>()[0];
        let tol = 1e-13 * cond.max(100.0);
        a.mul(&M::of(&c.solve(&a.t(), &b.t()).unwrap()))
            .is(&b, tol, &format!("{name}: solve"));
        let inv = M::of(&c.inverse(&a.t()).unwrap());
        a.mul(&inv).is(&M::eye(n), tol, &format!("{name}: inverse"));

        let spd = a.mul(&a.tr()).add(&M::eye(n), 0.1);
        let l = M::of(&c.cholesky_decompose(&spd.t()).unwrap().l);
        l.mul(&l.tr()).is(&spd, 1e-10, &format!("{name}: cholesky"));

        let tall = M::new(r.vec((n + 4) * n), n + 4, n);
        let y = M::new(r.vec(n + 4), n + 4, 1);
        let x = M::of(&c.lstsq(&tall.t(), &y.t()).unwrap());
        let rest = tall.mul(&M::new(x.d, n, 1)).add(&y, -1.0);
        assert!(
            tall.tr().mul(&rest).max() < 1e-7,
            "{name}: the residual is orthogonal to A"
        );

        let det = c.det(&a.t()).unwrap().contiguous().unwrap().to_vec::<f64>()[0];
        let s = c.slogdet(&a.t()).unwrap();
        let back = s.sign.contiguous().unwrap().to_vec::<f64>()[0]
            * s.logabsdet.contiguous().unwrap().to_vec::<f64>()[0].exp();
        assert!(
            (det - back).abs() < 1e-9 * det.abs().max(1e-12),
            "{name}: det {det} slogdet {back}"
        );
    }
}

#[test]
fn matrix_functions_invert_each_other() {
    let c = cpu();
    for (name, a) in squares(6) {
        if name.starts_with("large") || name.starts_with("small") {
            continue;
        }
        let n = a.n;
        // The exponential by its series, halved often enough to converge fast.
        let halvings = 12;
        let small = a.scale(0.5f64.powi(halvings));
        let (mut series, mut term) = (M::eye(n), M::eye(n));
        for k in 1..12 {
            term = term.mul(&small).scale(1.0 / f64::from(k));
            series = series.add(&term, 1.0);
        }
        for _ in 0..halvings {
            series = series.mul(&series);
        }
        let e = M::of(&c.expm(&a.t()).unwrap());
        e.is(&series, 1e-7, &format!("{name}: expm"));

        // Eigenvalues within pi of the axis, where the logarithm is its inverse.
        let tame = a.scale(1.0 / (a.max() * n as f64).max(1.0));
        let e = M::of(&c.expm(&tame.t()).unwrap());
        M::of(&c.logm(&e.t()).unwrap()).add(&M::eye(n), 1.0).is(
            &tame.add(&M::eye(n), 1.0),
            1e-7,
            &format!("{name}: logm of expm"),
        );
        let root = M::of(&c.sqrtm(&e.t()).unwrap());
        root.mul(&root)
            .is(&e, 1e-7, &format!("{name}: sqrtm squared"));
        let third = M::of(&c.fractional_matrix_power(&e.t(), 1.0 / 3.0).unwrap());
        third
            .mul(&third)
            .mul(&third)
            .is(&e, 1e-6, &format!("{name}: cube root cubed"));
        // exp(A) has no eigenvalue left of the axis, so its sign is the identity.
        M::of(&c.signm(&e.t()).unwrap()).is(&M::eye(n), 1e-7, &format!("{name}: signm"));
    }

    // Known eigenvalues on both sides of the axis.
    let mut r = Rng(8);
    for i in 0..40 {
        let n = 2 + r.below(5);
        let v = M::new(r.vec(n * n), n, n).scale(0.2).add(&M::eye(n), 1.0);
        let with = |f: &dyn Fn(f64) -> f64| {
            let mut d = M::eye(n);
            (0..n).for_each(|k| d.d[k * (n + 1)] = f(k as f64 - 0.5));
            v.mul(&d).mul(&M::of(&c.inverse(&v.t()).unwrap()))
        };
        let a = with(&|x| x);
        M::of(&c.signm(&a.t()).unwrap()).is(&with(&f64::signum), 1e-9, &format!("{i}: signm"));
        M::of(&c.funm(&a.t(), f64::sin).unwrap()).is(
            &with(&f64::sin),
            1e-8,
            &format!("{i}: funm sin"),
        );
        M::of(&c.fractional_matrix_power(&a.t(), 5.0).unwrap()).is(
            &with(&|x| x.powi(5)),
            1e-9,
            &format!("{i}: power 5"),
        );
        M::of(&c.fractional_matrix_power(&a.t(), -3.0).unwrap()).is(
            &with(&|x| x.powi(-3)),
            1e-8,
            &format!("{i}: power -3"),
        );
    }
    // A repeated eigenvalue with one eigenvector: f' and f'' / 2 beside f.
    let jordan = M::new(vec![0.3, 1.0, 0.0, 0.0, 0.3, 1.0, 0.0, 0.0, 0.3], 3, 3);
    let (s, k) = 0.3f64.sin_cos();
    let want = M::new(vec![s, k, -s / 2.0, 0.0, s, k, 0.0, 0.0, s], 3, 3);
    M::of(&c.funm(&jordan.t(), f64::sin).unwrap()).is(&want, 2e-5, "funm of a Jordan block");
    let turn = M::new(vec![0.0, 1.0, -1.0, 0.0], 2, 2);
    assert!(
        c.funm(&turn.t(), f64::sin).is_err(),
        "funm needs real eigenvalues"
    );
}

#[test]
fn further_decompositions_rebuild_the_matrix() {
    let c = cpu();
    let mut r = Rng(7);
    for (name, a) in squares(7) {
        let n = a.n;
        let p = c.polar_decompose(&a.t()).unwrap();
        let (u, h) = (M::of(&p.u), M::of(&p.p));
        u.is_orthogonal(&format!("{name}: polar"));
        h.is(&h.tr(), 1e-9, &format!("{name}: polar P is symmetric"));
        u.mul(&h).is(&a, 1e-9, &format!("{name}: U P"));

        let s = c.schur_decompose(&a.t()).unwrap();
        let cs = c.rsf2csf(&s).unwrap();
        let (zr, zi, tr, ti) = (
            M::of(&cs.z_real),
            M::of(&cs.z_imag),
            M::of(&cs.t_real),
            M::of(&cs.t_imag),
        );
        for i in 0..n {
            for j in 0..i {
                assert_eq!(
                    (tr.d[i * n + j], ti.d[i * n + j]),
                    (0.0, 0.0),
                    "{name}: complex Schur is triangular"
                );
            }
        }
        // Z T Z* in real and imaginary parts.
        let (xr, xi) = (
            zr.mul(&tr).add(&zi.mul(&ti), -1.0),
            zr.mul(&ti).add(&zi.mul(&tr), 1.0),
        );
        let re = xr.mul(&zr.tr()).add(&xi.mul(&zi.tr()), 1.0);
        let im = xi.mul(&zr.tr()).add(&xr.mul(&zi.tr()), -1.0);
        re.is(&a, 1e-9, &format!("{name}: complex Schur"));
        assert!(
            im.max() <= 1e-9 * a.max(),
            "{name}: complex Schur imaginary part"
        );

        let b = M::new(r.vec(n * n), n, n).scale(a.max().max(1e-9));
        let g = c.qz_decompose(&a.t(), &b.t()).unwrap();
        let (q, z, s, t) = (M::of(&g.q), M::of(&g.z), M::of(&g.s), M::of(&g.t));
        q.is_orthogonal(&format!("{name}: QZ Q"));
        z.is_orthogonal(&format!("{name}: QZ Z"));
        q.mul(&s)
            .mul(&z.tr())
            .is(&a, 1e-9, &format!("{name}: Q S Z'"));
        q.mul(&t)
            .mul(&z.tr())
            .is(&b, 1e-9, &format!("{name}: Q T Z'"));
        for i in 0..n {
            for j in 0..i {
                assert!(
                    t.d[i * n + j].abs() <= 1e-10 * b.max(),
                    "{name}: QZ T is triangular"
                );
                if j + 1 < i {
                    assert!(
                        s.d[i * n + j].abs() <= 1e-10 * a.max(),
                        "{name}: QZ S is quasi-triangular"
                    );
                }
            }
        }
    }
}
