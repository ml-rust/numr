//! Complex functions against known values, where the textbook formulas cancel,
//! overflow, or take the wrong branch.

use numr::dtype::{Complex64, Complex128};
use numr::error::Result;
use numr::ops::{
    AccumulationPrecision, BinaryOps, IndexingOps, ReduceOps, ScalarOps, ScatterReduceOp,
    StatisticalOps, UnaryOps,
};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use std::f64::consts::{E, FRAC_PI_2, LN_2, PI};

type Function = fn(&CpuClient, &Tensor<CpuRuntime>) -> Result<Tensor<CpuRuntime>>;

/// The inverse hyperbolic sine of 1e9.
const LARGE: f64 = 21.416_413_017_506_36;

const CASES: &[(&str, Function, [f64; 2], [f64; 2])] = &[
    ("sqrt", |c, x| c.sqrt(x), [1.0, 1e-9], [1.0, 5e-10]),
    ("sqrt", |c, x| c.sqrt(x), [-1.0, 1e-9], [5e-10, 1.0]),
    ("sqrt", |c, x| c.sqrt(x), [-4.0, -0.0], [0.0, -2.0]),
    ("sqrt", |c, x| c.sqrt(x), [3.0, -4.0], [2.0, -1.0]),
    ("sqrt", |c, x| c.sqrt(x), [0.0, 0.0], [0.0, 0.0]),
    ("asinh", |c, x| c.asinh(x), [1e9, 0.0], [LARGE, 0.0]),
    ("asinh", |c, x| c.asinh(x), [-1e9, 0.0], [-LARGE, 0.0]),
    ("asinh", |c, x| c.asinh(x), [0.0, 0.5], [0.0, PI / 6.0]),
    ("asin", |c, x| c.asin(x), [0.0, 1e9], [0.0, LARGE]),
    ("asin", |c, x| c.asin(x), [0.0, -1e9], [0.0, -LARGE]),
    ("asin", |c, x| c.asin(x), [0.5, 0.0], [PI / 6.0, 0.0]),
    ("acos", |c, x| c.acos(x), [0.0, 1e9], [FRAC_PI_2, -LARGE]),
    ("acos", |c, x| c.acos(x), [-0.5, 0.0], [PI / 1.5, 0.0]),
    (
        "acosh",
        |c, x| c.acosh(x),
        [2.0, 0.0],
        [1.316_957_896_924_816_6, 0.0],
    ),
    (
        "acosh",
        |c, x| c.acosh(x),
        [-2.0, 0.0],
        [1.316_957_896_924_816_6, PI],
    ),
    (
        "acosh",
        |c, x| c.acosh(x),
        [0.0, -2.0],
        [1.443_635_475_178_810_3, -FRAC_PI_2],
    ),
    ("tanh", |c, x| c.tanh(x), [400.0, 1.0], [1.0, 0.0]),
    ("tanh", |c, x| c.tanh(x), [-400.0, 1.0], [-1.0, 0.0]),
    ("tanh", |c, x| c.tanh(x), [0.0, PI / 4.0], [0.0, 1.0]),
    ("tan", |c, x| c.tan(x), [1.0, 400.0], [0.0, 1.0]),
    ("tan", |c, x| c.tan(x), [PI / 4.0, 0.0], [1.0, 0.0]),
    ("expm1", |c, x| c.expm1(x), [1e-9, 2e-9], [1e-9, 2e-9]),
    (
        "expm1",
        |c, x| c.expm1(x),
        [0.0, 1e-3],
        [-4.999_999_583_333_35e-7, 9.999_998_333_333_417e-4],
    ),
    (
        "expm1",
        |c, x| c.expm1(x),
        [1.0, PI],
        [-1.0 - E, 3.328_935_140_402_784e-16],
    ),
    ("log1p", |c, x| c.log1p(x), [1e-9, 2e-9], [1e-9, 2e-9]),
    (
        "log1p",
        |c, x| c.log1p(x),
        [0.0, 1e-3],
        [4.999_997_500_001_667e-7, 9.999_996_666_668_667e-4],
    ),
    ("log1p", |c, x| c.log1p(x), [-3.0, 0.0], [LN_2, PI]),
    ("atanh", |c, x| c.atanh(x), [1e-9, 2e-9], [1e-9, 2e-9]),
    (
        "atanh",
        |c, x| c.atanh(x),
        [0.5, 0.0],
        [0.549_306_144_334_054_8, 0.0],
    ),
    ("atanh", |c, x| c.atanh(x), [1e9, 1.0], [1e-9, FRAC_PI_2]),
    ("atan", |c, x| c.atan(x), [1e-9, 2e-9], [1e-9, 2e-9]),
    ("atan", |c, x| c.atan(x), [1.0, 0.0], [PI / 4.0, 0.0]),
    ("atan", |c, x| c.atan(x), [1.0, 1e9], [FRAC_PI_2, 1e-9]),
    (
        "pow 2",
        |c, x| c.pow_scalar(x, 2.0),
        [1.0, 2.0],
        [-3.0, 4.0],
    ),
    (
        "pow 0.5",
        |c, x| c.pow_scalar(x, 0.5),
        [3.0, -4.0],
        [2.0, -1.0],
    ),
    (
        "pow -1",
        |c, x| c.pow_scalar(x, -1.0),
        [0.0, 2.0],
        [0.0, -0.5],
    ),
    ("pow 0", |c, x| c.pow_scalar(x, 0.0), [0.0, 0.0], [1.0, 0.0]),
];

#[test]
fn known_values() {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let mut wrong = Vec::new();
    let mut check = |name: &str, x: [f64; 2], want: [f64; 2], got: [f64; 2], limit: f64| {
        // Each part on its own scale: a lost small part is an error.
        let near = |w: f64, g: f64| (w - g).abs() <= limit * w.abs().max(1e-10);
        if !near(want[0], got[0]) || !near(want[1], got[1]) {
            wrong.push(format!("{name}{x:?}: {got:?}, want {want:?}"));
        }
    };
    for (name, function, x, want) in CASES {
        let z = Tensor::from_slice(&[Complex128::new(x[0], x[1])], &[1], &device).unwrap();
        let got = function(&client, &z).unwrap().to_vec::<Complex128>()[0];
        // A right angle in f64 leaves 6e-17 on the other part.
        check(name, *x, *want, [got.re, got.im], 2e-6);
        let z = Tensor::from_slice(&[Complex64::new(x[0] as f32, x[1] as f32)], &[1], &device);
        let got = function(&client, &z.unwrap())
            .unwrap()
            .to_vec::<Complex64>()[0];
        if *name == "sqrt" {
            check(name, *x, *want, [got.re.into(), got.im.into()], 1e-6);
            let got = Complex64::new(x[0] as f32, x[1] as f32).sqrt();
            check(
                "Complex64::sqrt",
                *x,
                *want,
                [got.re.into(), got.im.into()],
                1e-6,
            );
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// Reductions and compound operations against sums over the elements.
#[test]
fn reductions_and_compound_operations_keep_the_phase() {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let z = Complex128::new;
    let a = [z(1.0, 2.0), z(-3.0, 1.0), z(0.0, -2.0), z(2.0, 0.5)];
    let b = [z(2.0, 0.0), z(1.0, 1.0), z(0.0, 1.0), z(-1.0, 0.0)];
    let tensor = |v: &[Complex128]| Tensor::from_slice(v, &[2, 2], &device).unwrap();
    let (x, y) = (tensor(&a), tensor(&b));
    let check = |name: &str, got: Result<Tensor<CpuRuntime>>, want: &[Complex128]| {
        let got = got.unwrap().to_vec::<Complex128>();
        assert_eq!(got.len(), want.len(), "{name}");
        for (g, w) in got.iter().zip(want) {
            assert!(
                (*g - *w).magnitude() < 1e-12,
                "{name}: {got:?}, want {want:?}"
            );
        }
    };
    let each = |f: fn(Complex128, Complex128) -> Complex128| {
        a.iter().zip(&b).map(|(a, b)| f(*a, *b)).collect::<Vec<_>>()
    };
    let half = z(0.5, 0.0);
    check("mean", client.mean(&x, &[], false), &[z(0.0, 0.375)]);
    let columns = [(a[0] + a[2]) * half, (a[1] + a[3]) * half];
    check("mean 0", client.mean(&x, &[0], false), &columns);
    let precise = AccumulationPrecision::FP64;
    let sum = client.sum_with_precision(&x, &[], false, precise);
    check("sum", sum, &[z(0.0, 1.5)]);
    check("var", client.var(&x, &[], false, 0), &[z(5.671_875, 0.0)]);
    let index = Tensor::from_slice(&[0_i32; 4], &[2, 2], &device).unwrap();
    let mean = client.scatter_reduce(&x, 0, &index, &y, ScatterReduceOp::Mean, false);
    let mean = mean.and_then(|mean| mean.narrow(0, 0, 1)?.contiguous());
    let expected = [(b[0] + b[2]) * half, (b[1] + b[3]) * half];
    check("scattered mean", mean, &expected);
    // The distances of a pair to its mean are half the pair's distance.
    let spread = |a: Complex128, b: Complex128| z((a - b).magnitude_squared() / 4.0, 0.0);
    let rows = [spread(a[0], a[1]), spread(a[2], a[3])];
    check("var 1", client.var(&x, &[1], false, 0), &rows);
    check(
        "a b + a",
        client.fused_mul_add(&x, &y, &x),
        &each(|a, b| a * b + a),
    );
    check(
        "(a + b) a",
        client.fused_add_mul(&x, &y, &x),
        &each(|a, b| (a + b) * a),
    );
    let scaled = client.fused_mul_add_scalar(&x, 2.0, 1.0);
    let expected = each(|a, _| a * Complex128::new(2.0, 0.0) + Complex128::ONE);
    check("2 a + 1", scaled, &expected);
    check(
        "a ^ b",
        client.pow(&x, &y),
        &each(|a, b| (b * a.ln()).exp()),
    );
}

/// A sum with a precision over no named dimension is the sum of everything.
#[test]
fn precise_reductions_over_all_dimensions() {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let x = Tensor::<CpuRuntime>::from_slice(&[1.0_f32, 2.0, 3.0, 4.0], &[2, 2], &device).unwrap();
    for precision in [AccumulationPrecision::FP64, AccumulationPrecision::FP32] {
        let sum = client
            .sum_with_precision(&x, &[], false, precision)
            .unwrap();
        assert_eq!(sum.to_vec::<f32>(), [10.0]);
        let sum = client.sum_with_precision(&x, &[], true, precision).unwrap();
        assert_eq!(sum.shape(), [1, 1]);
    }
}

/// Operations defined only on ordered real numbers refuse complex tensors
/// instead of silently discarding phase through magnitude-only conversions.
#[test]
fn real_only_ops_refuse_complex_dtypes() {
    use numr::error::Error;
    use numr::ops::{ActivationOps, BinaryOps, IndexingOps, ScatterReduceOp, UnaryOps, UtilityOps};

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let idx = Tensor::<CpuRuntime>::from_slice(&[0_i64, 1, 0, 1], &[2, 2], &device).unwrap();

    macro_rules! check_dtype {
        ($t:ty, $dtype:expr, $make:expr) => {{
            let a = Tensor::<CpuRuntime>::from_slice(
                &[
                    $make(1.0, 2.0),
                    $make(3.0, -1.0),
                    $make(-2.0, 0.5),
                    $make(0.25, 1.5),
                ],
                &[2, 2],
                &device,
            )
            .unwrap();
            let b = Tensor::<CpuRuntime>::from_slice(
                &[
                    $make(0.5, -0.5),
                    $make(-1.0, 2.0),
                    $make(1.5, 1.0),
                    $make(2.0, -1.5),
                ],
                &[2, 2],
                &device,
            )
            .unwrap();
            let checks: Vec<(&str, numr::error::Result<Tensor<CpuRuntime>>)> = vec![
                ("relu", client.relu(&a)),
                ("sigmoid", client.sigmoid(&a)),
                ("silu", client.silu(&a)),
                ("gelu", client.gelu(&a)),
                ("leaky_relu", client.leaky_relu(&a, 0.1)),
                ("elu", client.elu(&a, 1.0)),
                ("silu_mul", client.silu_mul(&a, &b)),
                ("gelu_mul", client.gelu_mul(&a, &b)),
                ("relu_mul", client.relu_mul(&a, &b)),
                ("sigmoid_mul", client.sigmoid_mul(&a, &b)),
                ("clamp", client.clamp(&a, -1.0, 1.0)),
                ("atan2", client.atan2(&a, &b)),
                ("softmax", client.softmax(&a, -1)),
                ("softmax_bwd", client.softmax_bwd(&a, &b, -1)),
                ("floor", client.floor(&a)),
                ("ceil", client.ceil(&a)),
                ("round", client.round(&a)),
                ("round_ties_even", client.round_ties_even(&a)),
                ("trunc", client.trunc(&a)),
                (
                    "scatter_reduce_max",
                    client.scatter_reduce(&a, 0, &idx, &b, ScatterReduceOp::Max, false),
                ),
                (
                    "scatter_reduce_min",
                    client.scatter_reduce(&a, 0, &idx, &b, ScatterReduceOp::Min, false),
                ),
            ];
            for (name, res) in checks {
                match res {
                    Err(Error::UnsupportedDType { dtype, .. }) => {
                        assert_eq!(dtype, $dtype, "{name}")
                    }
                    other => panic!(
                        "{name} on {:?} expected UnsupportedDType, got {other:?}",
                        $dtype
                    ),
                }
            }
        }};
    }

    check_dtype!(Complex64, numr::dtype::DType::Complex64, Complex64::new);
    check_dtype!(Complex128, numr::dtype::DType::Complex128, Complex128::new);
}

/// Extreme magnitudes must not overflow `re^2 + im^2`, and `recip(0)` /
/// `rsqrt(0)` must return `(NaN, NaN)` consistently.
#[test]
fn complex_extreme_magnitudes_and_zero_recip_rsqrt() {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // Complex64: 1e20 overflows f32 squaring (1e40 > f32::MAX ~ 3.4e38).
    let z64 = Tensor::<CpuRuntime>::from_slice(
        &[Complex64::new(0.0, 0.0), Complex64::new(3e20, 4e20)],
        &[2],
        &device,
    )
    .unwrap();
    let r64 = client.recip(&z64).unwrap().to_vec::<Complex64>();
    assert!(r64[0].re.is_nan() && r64[0].im.is_nan(), "{r64:?}");
    assert!((r64[1].re - 1.2e-21).abs() < 1e-26, "{r64:?}");
    assert!((r64[1].im + 1.6e-21).abs() < 1e-26, "{r64:?}");
    let rs64 = client.rsqrt(&z64).unwrap().to_vec::<Complex64>();
    assert!(rs64[0].re.is_nan() && rs64[0].im.is_nan(), "{rs64:?}");
    let l64 = client.log(&z64).unwrap().to_vec::<Complex64>();
    assert!((l64[1].re - (5e20f32).ln()).abs() < 1e-4, "{l64:?}");

    // Complex128: 1e200 overflows f64 squaring, 1e-200 underflows it.
    let z128 = Tensor::<CpuRuntime>::from_slice(
        &[
            Complex128::new(0.0, 0.0),
            Complex128::new(3e200, 4e200),
            Complex128::new(3e-200, 4e-200),
        ],
        &[3],
        &device,
    )
    .unwrap();
    let r128 = client.recip(&z128).unwrap().to_vec::<Complex128>();
    assert!(r128[0].re.is_nan() && r128[0].im.is_nan(), "{r128:?}");
    assert!((r128[1].re - 1.2e-201).abs() < 1e-215, "{r128:?}");
    assert!((r128[1].im + 1.6e-201).abs() < 1e-215, "{r128:?}");
    assert!((r128[2].re - 1.2e199).abs() / 1.2e199 < 1e-12, "{r128:?}");
    assert!((r128[2].im + 1.6e199).abs() / 1.6e199 < 1e-12, "{r128:?}");
    let rs128 = client.rsqrt(&z128).unwrap().to_vec::<Complex128>();
    assert!(rs128[0].re.is_nan() && rs128[0].im.is_nan(), "{rs128:?}");
    let l128 = client.log(&z128).unwrap().to_vec::<Complex128>();
    assert!((l128[1].re - (5e200f64).ln()).abs() < 1e-12, "{l128:?}");
    assert!((l128[2].re - (5e-200f64).ln()).abs() < 1e-12, "{l128:?}");

    // Above MAX/2: Smith div/recip and complex_sqrt must prescale instead of overflowing.
    let big64 =
        Tensor::<CpuRuntime>::from_slice(&[Complex64::new(2e38, 2e38)], &[1], &device).unwrap();
    let r_big64 = client.recip(&big64).unwrap().to_vec::<Complex64>();
    assert!(
        r_big64[0].re.is_finite()
            && r_big64[0].im.is_finite()
            && (r_big64[0].re - 2.5e-39).abs() / 2.5e-39 < 1e-4
            && (r_big64[0].im + 2.5e-39).abs() / 2.5e-39 < 1e-4,
        "c64 recip(2e38+2e38i): {r_big64:?}"
    );
    let s_big64 = client.sqrt(&big64).unwrap().to_vec::<Complex64>();
    assert!(
        s_big64[0].re.is_finite() && s_big64[0].im.is_finite() && s_big64[0].re > 1e18,
        "c64 sqrt(2e38+2e38i): {s_big64:?}"
    );

    let big128 =
        Tensor::<CpuRuntime>::from_slice(&[Complex128::new(1e308, 1e308)], &[1], &device).unwrap();
    let r_big128 = client.recip(&big128).unwrap().to_vec::<Complex128>();
    assert!(
        r_big128[0].re.is_finite()
            && r_big128[0].im.is_finite()
            && (r_big128[0].re - 5e-309).abs() / 5e-309 < 1e-12
            && (r_big128[0].im + 5e-309).abs() / 5e-309 < 1e-12,
        "c128 recip(1e308+1e308i): {r_big128:?}"
    );
    let s_big128 = client.sqrt(&big128).unwrap().to_vec::<Complex128>();
    assert!(
        s_big128[0].re.is_finite() && s_big128[0].im.is_finite() && s_big128[0].re > 1e153,
        "c128 sqrt(1e308+1e308i): {s_big128:?}"
    );

    // sqrt(0, -0) preserves the negative-zero sign bit.
    let z64_neg0 =
        Tensor::<CpuRuntime>::from_slice(&[Complex64::new(0.0, -0.0)], &[1], &device).unwrap();
    let s64_neg0 = client.sqrt(&z64_neg0).unwrap().to_vec::<Complex64>();
    assert!(
        s64_neg0[0].re == 0.0 && s64_neg0[0].im == 0.0 && s64_neg0[0].im.is_sign_negative(),
        "c64 sqrt(0,-0): {s64_neg0:?}"
    );
    let z128_neg0 =
        Tensor::<CpuRuntime>::from_slice(&[Complex128::new(0.0, -0.0)], &[1], &device).unwrap();
    let s128_neg0 = client.sqrt(&z128_neg0).unwrap().to_vec::<Complex128>();
    assert!(
        s128_neg0[0].re == 0.0 && s128_neg0[0].im == 0.0 && s128_neg0[0].im.is_sign_negative(),
        "c128 sqrt(0,-0): {s128_neg0:?}"
    );
}

#[test]
fn complex_predicates_utility_empty_reduce_and_nonzero() {
    use numr::dtype::DType;
    use numr::error::Error;
    use numr::ops::{SortingOps, UtilityOps};

    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);

    // isnan / isinf / isfinite on Complex64 & Complex128 without debug_assert! panic.
    let c64 = Tensor::<CpuRuntime>::from_slice(
        &[
            Complex64::new(f32::NAN, f32::INFINITY),
            Complex64::new(1.0, f32::NAN),
            Complex64::new(f32::INFINITY, 0.0),
            Complex64::new(1.0, 2.0),
        ],
        &[4],
        &device,
    )
    .unwrap();
    assert_eq!(client.isnan(&c64).unwrap().to_vec::<u8>(), vec![1, 1, 0, 0]);
    assert_eq!(client.isinf(&c64).unwrap().to_vec::<u8>(), vec![1, 0, 1, 0]);
    assert_eq!(
        client.isfinite(&c64).unwrap().to_vec::<u8>(),
        vec![0, 0, 0, 1]
    );

    let c128 = Tensor::<CpuRuntime>::from_slice(
        &[
            Complex128::new(f64::NAN, f64::INFINITY),
            Complex128::new(1.0, f64::NAN),
            Complex128::new(f64::INFINITY, 0.0),
            Complex128::new(1.0, 2.0),
        ],
        &[4],
        &device,
    )
    .unwrap();
    assert_eq!(
        client.isnan(&c128).unwrap().to_vec::<u8>(),
        vec![1, 1, 0, 0]
    );
    assert_eq!(
        client.isinf(&c128).unwrap().to_vec::<u8>(),
        vec![1, 0, 1, 0]
    );
    assert_eq!(
        client.isfinite(&c128).unwrap().to_vec::<u8>(),
        vec![0, 0, 0, 1]
    );

    // Integer & Bool fast paths.
    let ints = Tensor::<CpuRuntime>::from_slice(&[-5i32, 0, 42], &[3], &device).unwrap();
    assert_eq!(client.isnan(&ints).unwrap().to_vec::<u8>(), vec![0, 0, 0]);
    assert_eq!(client.isinf(&ints).unwrap().to_vec::<u8>(), vec![0, 0, 0]);
    assert_eq!(
        client.isfinite(&ints).unwrap().to_vec::<u8>(),
        vec![1, 1, 1]
    );
    let bools = Tensor::<CpuRuntime>::from_bytes(&[0u8, 1], &[2], DType::Bool, &device).unwrap();
    assert!(matches!(
        client.isnan(&bools),
        Err(Error::UnsupportedDType {
            dtype: DType::Bool,
            ..
        })
    ));
    assert!(matches!(
        client.isinf(&bools),
        Err(Error::UnsupportedDType {
            dtype: DType::Bool,
            ..
        })
    ));
    assert!(matches!(
        client.isfinite(&bools),
        Err(Error::UnsupportedDType {
            dtype: DType::Bool,
            ..
        })
    ));

    // UtilityOps: fill / eye succeed, arange / linspace refuse Complex.
    for dt in [DType::Complex64, DType::Complex128] {
        let filled = client.fill(&[3], 2.5, dt).unwrap();
        assert_eq!(filled.dtype(), dt);
        let id = client.eye(2, None, dt).unwrap();
        assert_eq!(id.dtype(), dt);
        assert!(matches!(
            client.arange(0.0, 3.0, 1.0, dt),
            Err(Error::UnsupportedDType { .. })
        ));
        assert!(matches!(
            client.linspace(0.0, 1.0, 3, dt),
            Err(Error::UnsupportedDType { .. })
        ));
    }

    // Empty complex max/min and any/all refuse with UnsupportedDType instead of calling from_f64/to_f64.
    let empty64 = Tensor::<CpuRuntime>::empty(&[2, 0], DType::Complex64, &device).unwrap();
    assert!(matches!(
        client.max(&empty64, &[1], false),
        Err(Error::UnsupportedDType { .. })
    ));
    assert!(matches!(
        client.min(&empty64, &[1], false),
        Err(Error::UnsupportedDType { .. })
    ));
    for c in [&c64, &c128] {
        assert!(matches!(
            client.any(c, &[0], false),
            Err(Error::UnsupportedDType { .. })
        ));
        assert!(matches!(
            client.all(c, &[0], false),
            Err(Error::UnsupportedDType { .. })
        ));
    }

    // nonzero on Complex checks (re != 0 || im != 0).
    let nz64 = Tensor::<CpuRuntime>::from_slice(
        &[
            Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 1.0),
            Complex64::new(2.0, 0.0),
            Complex64::new(0.0, 0.0),
        ],
        &[4],
        &device,
    )
    .unwrap();
    assert_eq!(client.nonzero(&nz64).unwrap().to_vec::<i64>(), vec![1, 2]);
}
