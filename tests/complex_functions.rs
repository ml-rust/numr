//! Complex functions against known values, where the textbook formulas cancel,
//! overflow, or take the wrong branch.

use numr::dtype::{Complex64, Complex128};
use numr::error::Result;
use numr::ops::UnaryOps;
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime};
use numr::tensor::Tensor;
use std::f64::consts::{FRAC_PI_2, PI};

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
