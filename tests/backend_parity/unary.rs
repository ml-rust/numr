#![allow(clippy::approx_constant, clippy::excessive_precision)]
// Backend parity tests for UnaryOps trait
//
// Dtype-parameterized: each test runs for all supported dtypes across all backends.
// Comparison reads back in native dtype via assert_tensor_allclose.

use numr::dtype::DType;
use numr::ops::{ReduceOps, UnaryOps};
use numr::runtime::Runtime;
use numr::tensor::Tensor;

use crate::backend_parity::dtype_helpers::tensor_from_f64;
use crate::backend_parity::helpers::assert_parity_u32;
#[cfg(feature = "cuda")]
use crate::backend_parity::helpers::with_cuda_backend;
#[cfg(feature = "wgpu")]
use crate::backend_parity::helpers::with_wgpu_backend;
use crate::common::{
    DTypeDomain, assert_tensor_allclose, create_cpu_client, is_dtype_supported, parity_dtypes,
};

// ============================================================================
// Test Utilities
// ============================================================================

#[derive(Clone)]
struct TestInput {
    data: Vec<f64>,
    shape: Vec<usize>,
}

impl TestInput {
    fn new(data: Vec<f64>, shape: Vec<usize>) -> Self {
        TestInput { data, shape }
    }
}

/// Apply unary operation to tensor
fn apply_unary_op<R: Runtime>(
    client: &impl UnaryOps<R>,
    op: &str,
    x: &Tensor<R>,
) -> numr::error::Result<Tensor<R>> {
    match op {
        "neg" => client.neg(x),
        "abs" => client.abs(x),
        "sign" => client.sign(x),
        "sqrt" => client.sqrt(x),
        "rsqrt" => client.rsqrt(x),
        "square" => client.square(x),
        "cbrt" => client.cbrt(x),
        "recip" => client.recip(x),
        "exp" => client.exp(x),
        "exp2" => client.exp2(x),
        "expm1" => client.expm1(x),
        "log" => client.log(x),
        "log2" => client.log2(x),
        "log10" => client.log10(x),
        "log1p" => client.log1p(x),
        "sin" => client.sin(x),
        "cos" => client.cos(x),
        "tan" => client.tan(x),
        "asin" => client.asin(x),
        "acos" => client.acos(x),
        "atan" => client.atan(x),
        "sinh" => client.sinh(x),
        "cosh" => client.cosh(x),
        "tanh" => client.tanh(x),
        "asinh" => client.asinh(x),
        "acosh" => client.acosh(x),
        "atanh" => client.atanh(x),
        "floor" => client.floor(x),
        "ceil" => client.ceil(x),
        "round" => client.round(x),
        "round_ties_even" => client.round_ties_even(x),
        "trunc" => client.trunc(x),
        _ => panic!("Unknown unary op: {}", op),
    }
}

fn test_unary_parity(op: &str, test_inputs: &[TestInput], dtype: DType) {
    let (cpu_client, cpu_device) = create_cpu_client();

    let cpu_results: Vec<Tensor<numr::runtime::cpu::CpuRuntime>> = test_inputs
        .iter()
        .map(|input| {
            let tensor =
                tensor_from_f64(&input.data, &input.shape, dtype, &cpu_device, &cpu_client)
                    .unwrap_or_else(|e| panic!("CPU tensor_from_f64 failed for {dtype:?}: {e}"));
            apply_unary_op(&cpu_client, op, &tensor)
                .unwrap_or_else(|e| panic!("CPU {op} failed for {dtype:?}: {e}"))
        })
        .collect();

    #[cfg(feature = "cuda")]
    if is_dtype_supported("cuda", dtype) {
        with_cuda_backend(|cuda_client, cuda_device| {
            for (idx, input) in test_inputs.iter().enumerate() {
                let tensor =
                    tensor_from_f64(&input.data, &input.shape, dtype, &cuda_device, &cuda_client)
                        .unwrap_or_else(|e| {
                            panic!("CUDA tensor_from_f64 failed for {dtype:?}: {e}")
                        });
                let result = apply_unary_op(&cuda_client, op, &tensor)
                    .unwrap_or_else(|e| panic!("CUDA {op} failed for {dtype:?}: {e}"));
                assert_tensor_allclose(
                    &result,
                    &cpu_results[idx],
                    dtype,
                    &format!("{op} CUDA vs CPU [{dtype:?}] case {idx}"),
                );
            }
        });
    }

    #[cfg(feature = "wgpu")]
    if is_dtype_supported("wgpu", dtype) {
        with_wgpu_backend(|wgpu_client, wgpu_device| {
            for (idx, input) in test_inputs.iter().enumerate() {
                let tensor =
                    tensor_from_f64(&input.data, &input.shape, dtype, &wgpu_device, &wgpu_client)
                        .unwrap_or_else(|e| {
                            panic!("WebGPU tensor_from_f64 failed for {dtype:?}: {e}")
                        });
                let result = apply_unary_op(&wgpu_client, op, &tensor)
                    .unwrap_or_else(|e| panic!("WebGPU {op} failed for {dtype:?}: {e}"));
                assert_tensor_allclose(
                    &result,
                    &cpu_results[idx],
                    dtype,
                    &format!("{op} WebGPU vs CPU [{dtype:?}] case {idx}"),
                );
            }
        });
    }
}

macro_rules! unary_case {
    ($name:ident, $op:expr, $inputs:expr) => {
        #[test]
        fn $name() {
            for dtype in parity_dtypes(DTypeDomain::FloatsOnly, "cpu") {
                test_unary_parity($op, $inputs, dtype);
            }
        }
    };
}

// ============================================================================
// Unary Operation Parity Tests
// ============================================================================

unary_case!(
    test_neg_parity,
    "neg",
    &[
        TestInput::new(vec![1.0, -2.0, 3.0, -4.0], vec![4]),
        TestInput::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]),
    ]
);

unary_case!(
    test_abs_parity,
    "abs",
    &[
        TestInput::new(vec![1.0, -2.0, 3.0, -4.0], vec![4]),
        TestInput::new(vec![-1.0, -2.0, -3.0, -4.0], vec![2, 2]),
    ]
);

unary_case!(
    test_sign_parity,
    "sign",
    &[
        TestInput::new(vec![1.0, -2.0, 0.0, -4.0], vec![4]),
        TestInput::new(vec![-5.0, 0.0, 5.0, 0.0], vec![2, 2]),
    ]
);

unary_case!(
    test_sqrt_parity,
    "sqrt",
    &[
        TestInput::new(vec![1.0, 4.0, 9.0, 16.0], vec![4]),
        TestInput::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]),
    ]
);

unary_case!(
    test_rsqrt_parity,
    "rsqrt",
    &[
        TestInput::new(vec![1.0, 4.0, 9.0, 16.0], vec![4]),
        TestInput::new(vec![2.0, 4.0, 8.0, 16.0], vec![2, 2]),
    ]
);

unary_case!(
    test_square_parity,
    "square",
    &[
        TestInput::new(vec![1.0, -2.0, 3.0, -4.0], vec![4]),
        TestInput::new(vec![2.0, 3.0, 4.0, 5.0], vec![2, 2]),
    ]
);

unary_case!(
    test_cbrt_parity,
    "cbrt",
    &[
        TestInput::new(vec![1.0, 8.0, 27.0, 64.0], vec![4]),
        TestInput::new(vec![-8.0, 0.0, 8.0, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_recip_parity,
    "recip",
    &[
        TestInput::new(vec![1.0, 2.0, 4.0, 5.0], vec![4]),
        TestInput::new(vec![2.0, 4.0, 5.0, 10.0], vec![2, 2]),
    ]
);

unary_case!(
    test_exp_parity,
    "exp",
    &[
        TestInput::new(vec![0.0, 1.0, -1.0, 2.0], vec![4]),
        TestInput::new(vec![0.5, -0.5, 1.0, -1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_exp2_parity,
    "exp2",
    &[
        TestInput::new(vec![0.0, 1.0, 2.0, 3.0], vec![4]),
        TestInput::new(vec![-1.0, 0.0, 1.0, 2.0], vec![2, 2]),
    ]
);

unary_case!(
    test_expm1_parity,
    "expm1",
    &[
        TestInput::new(vec![0.0, 0.1, -0.1, 0.5], vec![4]),
        TestInput::new(vec![0.0, 0.01, -0.01, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_log_parity,
    "log",
    &[
        TestInput::new(vec![1.0, 2.0, 4.0, 10.0], vec![4]),
        TestInput::new(vec![1.0, 2.0, 5.0, 10.0], vec![2, 2]),
    ]
);

unary_case!(
    test_log2_parity,
    "log2",
    &[
        TestInput::new(vec![1.0, 2.0, 4.0, 8.0], vec![4]),
        TestInput::new(vec![2.0, 4.0, 8.0, 16.0], vec![2, 2]),
    ]
);

unary_case!(
    test_log10_parity,
    "log10",
    &[
        TestInput::new(vec![1.0, 10.0, 100.0, 1000.0], vec![4]),
        TestInput::new(vec![10.0, 100.0, 1000.0, 10000.0], vec![2, 2]),
    ]
);

unary_case!(
    test_log1p_parity,
    "log1p",
    &[
        TestInput::new(vec![0.0, 0.1, 1.0, 9.0], vec![4]),
        TestInput::new(vec![0.0, 0.01, 1.0, 99.0], vec![2, 2]),
    ]
);

unary_case!(
    test_sin_parity,
    "sin",
    &[
        TestInput::new(vec![0.0, 1.57079633, 3.14159265, -1.57079633], vec![4]),
        TestInput::new(vec![0.5, 1.0, -0.5, -1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_cos_parity,
    "cos",
    &[
        TestInput::new(vec![0.0, 1.57079633, 3.14159265, -1.57079633], vec![4]),
        TestInput::new(vec![0.5, 1.0, -0.5, -1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_tan_parity,
    "tan",
    &[
        TestInput::new(vec![0.0, 0.4, -0.4, 0.785398163], vec![4]),
        TestInput::new(vec![0.1, -0.1, 0.2, -0.2], vec![2, 2]),
    ]
);

unary_case!(
    test_asin_parity,
    "asin",
    &[
        TestInput::new(vec![0.0, 0.5, -0.5, 1.0], vec![4]),
        TestInput::new(vec![-1.0, -0.5, 0.5, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_acos_parity,
    "acos",
    &[
        TestInput::new(vec![0.0, 0.5, -0.5, 1.0], vec![4]),
        TestInput::new(vec![-1.0, -0.5, 0.5, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_atan_parity,
    "atan",
    &[
        TestInput::new(vec![0.0, 1.0, -1.0, 10.0], vec![4]),
        TestInput::new(vec![-10.0, -1.0, 1.0, 10.0], vec![2, 2]),
    ]
);

unary_case!(
    test_sinh_parity,
    "sinh",
    &[
        TestInput::new(vec![0.0, 1.0, -1.0, 2.0], vec![4]),
        TestInput::new(vec![-1.0, -0.5, 0.5, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_cosh_parity,
    "cosh",
    &[
        TestInput::new(vec![0.0, 1.0, -1.0, 2.0], vec![4]),
        TestInput::new(vec![-1.0, -0.5, 0.5, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_tanh_parity,
    "tanh",
    &[
        TestInput::new(vec![0.0, 1.0, -1.0, 2.0], vec![4]),
        TestInput::new(vec![-1.0, -0.5, 0.5, 1.0], vec![2, 2]),
    ]
);

unary_case!(
    test_asinh_parity,
    "asinh",
    &[
        TestInput::new(vec![0.0, 1.0, -1.0, 10.0], vec![4]),
        TestInput::new(vec![-10.0, -1.0, 1.0, 10.0], vec![2, 2]),
    ]
);

unary_case!(
    test_acosh_parity,
    "acosh",
    &[
        TestInput::new(vec![1.0, 2.0, 5.0, 10.0], vec![4]),
        TestInput::new(vec![1.0, 1.5, 2.5, 10.0], vec![2, 2]),
    ]
);

unary_case!(
    test_atanh_parity,
    "atanh",
    &[
        TestInput::new(vec![0.0, 0.5, -0.5, 0.9], vec![4]),
        TestInput::new(vec![-0.5, -0.1, 0.1, 0.5], vec![2, 2]),
    ]
);

unary_case!(
    test_floor_parity,
    "floor",
    &[
        TestInput::new(vec![1.1, -2.3, 3.9, -4.7], vec![4]),
        TestInput::new(vec![0.5, 1.5, -0.5, -1.5], vec![2, 2]),
    ]
);

unary_case!(
    test_ceil_parity,
    "ceil",
    &[
        TestInput::new(vec![1.1, -2.3, 3.9, -4.7], vec![4]),
        TestInput::new(vec![0.5, 1.5, -0.5, -1.5], vec![2, 2]),
    ]
);

unary_case!(
    test_round_parity,
    "round",
    &[
        TestInput::new(vec![1.1, -2.3, 3.9, -4.7], vec![4]),
        TestInput::new(vec![0.5, 1.5, -0.5, -1.5], vec![2, 2]),
        // Both shapes of double-rounding error the old floor(x + 0.5) shader
        // produced: 0.5 - 2^-25 is the largest f32 below 0.5, which the
        // addition rounded up to 1.0 before the floor; 8388609.0 (2^23 + 1)
        // is where the addition itself loses a whole ULP.
        TestInput::new(
            vec![
                0.5 - 2f64.powi(-25),
                -(0.5 - 2f64.powi(-25)),
                8388609.0,
                -8388609.0,
            ],
            vec![4],
        ),
    ]
);

// Every element of the second case is a tie, where round (ties away from zero)
// and round_ties_even disagree; a backend that reused the wrong rounding mode
// shows up here.
unary_case!(
    test_round_ties_even_parity,
    "round_ties_even",
    &[
        TestInput::new(vec![1.1, -2.3, 3.9, -4.7], vec![4]),
        TestInput::new(vec![0.5, 1.5, -0.5, -1.5, 2.5, 3.5, -2.5, -3.5], vec![2, 4]),
    ]
);

unary_case!(
    test_trunc_parity,
    "trunc",
    &[
        TestInput::new(vec![1.1, -2.3, 3.9, -4.7], vec![4]),
        TestInput::new(vec![0.5, 1.5, -0.5, -1.5], vec![2, 2]),
    ]
);

// ============================================================================
// isnan / isinf - boolean output, F32-only input (NaN/Inf are float concepts)
// ============================================================================

#[test]
fn test_isnan_parity() {
    let data = vec![0.0f32, f32::NAN, 1.0, f32::NAN];
    let shape = vec![4];
    let (cpu_client, cpu_device) = create_cpu_client();
    let cpu_tensor = Tensor::from_slice(&data, &shape, &cpu_device).unwrap();
    let cpu_result = cpu_client.isnan(&cpu_tensor).unwrap().to_vec::<u8>();
    let cpu_result_u32: Vec<u32> = cpu_result.iter().map(|&x| x as u32).collect();

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_tensor = Tensor::from_slice(&data, &shape, &cuda_device).unwrap();
        let cuda_result = cuda_client.isnan(&cuda_tensor).unwrap().to_vec::<u8>();
        assert_parity_u32(
            &cpu_result_u32,
            &cuda_result.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            "isnan_cuda",
        );
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_tensor = Tensor::from_slice(&data, &shape, &wgpu_device).unwrap();
        let wgpu_result = wgpu_client.isnan(&wgpu_tensor).unwrap().to_vec::<u32>();
        assert_parity_u32(&cpu_result_u32, &wgpu_result, "isnan_wgpu");
    });
}

#[test]
fn test_isinf_parity() {
    let data = vec![0.0f32, f32::INFINITY, 1.0, f32::NEG_INFINITY];
    let shape = vec![4];
    let (cpu_client, cpu_device) = create_cpu_client();
    let cpu_tensor = Tensor::from_slice(&data, &shape, &cpu_device).unwrap();
    let cpu_result = cpu_client.isinf(&cpu_tensor).unwrap().to_vec::<u8>();
    let cpu_result_u32: Vec<u32> = cpu_result.iter().map(|&x| x as u32).collect();

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_tensor = Tensor::from_slice(&data, &shape, &cuda_device).unwrap();
        let cuda_result = cuda_client.isinf(&cuda_tensor).unwrap().to_vec::<u8>();
        assert_parity_u32(
            &cpu_result_u32,
            &cuda_result.iter().map(|&x| x as u32).collect::<Vec<_>>(),
            "isinf_cuda",
        );
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_tensor = Tensor::from_slice(&data, &shape, &wgpu_device).unwrap();
        let wgpu_result = wgpu_client.isinf(&wgpu_tensor).unwrap().to_vec::<u32>();
        assert_parity_u32(&cpu_result_u32, &wgpu_result, "isinf_wgpu");
    });
}

// ============================================================================
// Empty tensor - CUDA parity (native_unary_op)
// ============================================================================

/// Before the fix, `elementwise_launch_config(0)` produced `grid.x == 0`,
/// which is an invalid CUDA launch. `neg` on a `[0]` F32 tensor must succeed
/// and return an empty tensor, matching the CPU backend's natural no-op.
#[cfg(feature = "cuda")]
#[test]
fn test_neg_empty_cuda() {
    with_cuda_backend(|cuda_client, cuda_device| {
        let empty = Tensor::from_slice::<f32>(&[], &[0], &cuda_device).unwrap();
        let result = cuda_client.neg(&empty);
        assert!(
            result.is_ok(),
            "neg on empty CUDA tensor should succeed, got {:?}",
            result.err()
        );
        let result = result.unwrap();
        assert_eq!(result.shape(), &[0]);
        assert_eq!(result.dtype(), DType::F32);
        assert_eq!(result.numel(), 0);
    });
}

// ============================================================================
// isfinite - boolean output (U8 on CPU/CUDA, U32 on WebGPU)
// ============================================================================

#[test]
fn test_isfinite_parity() {
    let subnormal = f32::from_bits(1);
    let data = vec![
        0.0f32,
        -0.0,
        1.5,
        -42.0,
        subnormal,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let shape = vec![8];
    let expected = vec![1u32, 1, 1, 1, 1, 0, 0, 0];

    let (cpu_client, cpu_device) = create_cpu_client();
    let cpu_tensor = Tensor::from_slice(&data, &shape, &cpu_device).unwrap();
    let cpu_out = cpu_client.isfinite(&cpu_tensor).unwrap();
    assert_eq!(cpu_out.dtype(), DType::U8);
    let cpu_result_u32: Vec<u32> = cpu_out.to_vec::<u8>().iter().map(|&x| x as u32).collect();
    assert_eq!(cpu_result_u32, expected);

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_tensor = Tensor::from_slice(&data, &shape, &cuda_device).unwrap();
        let cuda_out = cuda_client.isfinite(&cuda_tensor).unwrap();
        assert_eq!(cuda_out.dtype(), DType::U8);
        let cuda_result: Vec<u32> = cuda_out.to_vec::<u8>().iter().map(|&x| x as u32).collect();
        assert_parity_u32(&cpu_result_u32, &cuda_result, "isfinite_cuda");
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_tensor = Tensor::from_slice(&data, &shape, &wgpu_device).unwrap();
        let wgpu_out = wgpu_client.isfinite(&wgpu_tensor).unwrap();
        assert_eq!(wgpu_out.dtype(), DType::U32);
        let wgpu_result = wgpu_out.to_vec::<u32>();
        assert_parity_u32(&cpu_result_u32, &wgpu_result, "isfinite_wgpu");
    });
}

#[test]
fn test_isfinite_non_contiguous_parity() {
    let data = vec![
        1.0f32,
        f32::INFINITY,
        2.0,
        f32::NAN,
        f32::NEG_INFINITY,
        f32::from_bits(1),
    ];
    let shape = vec![2, 3];

    let (cpu_client, cpu_device) = create_cpu_client();
    let cpu_tensor = Tensor::from_slice(&data, &shape, &cpu_device)
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert!(!cpu_tensor.is_contiguous());
    let cpu_result_u32: Vec<u32> = cpu_client
        .isfinite(&cpu_tensor)
        .unwrap()
        .to_vec::<u8>()
        .iter()
        .map(|&x| x as u32)
        .collect();
    assert_eq!(cpu_result_u32, vec![1, 0, 0, 0, 1, 1]);

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_tensor = Tensor::from_slice(&data, &shape, &cuda_device)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let cuda_result: Vec<u32> = cuda_client
            .isfinite(&cuda_tensor)
            .unwrap()
            .to_vec::<u8>()
            .iter()
            .map(|&x| x as u32)
            .collect();
        assert_parity_u32(&cpu_result_u32, &cuda_result, "isfinite_nc_cuda");
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_tensor = Tensor::from_slice(&data, &shape, &wgpu_device)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let wgpu_result = wgpu_client.isfinite(&wgpu_tensor).unwrap().to_vec::<u32>();
        assert_parity_u32(&cpu_result_u32, &wgpu_result, "isfinite_nc_wgpu");
    });
}

#[test]
fn test_isfinite_f64_and_half_parity() {
    let f64_data = vec![
        0.0f64,
        f64::from_bits(1),
        f64::MAX,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ];
    let expected = vec![1u32, 1, 1, 0, 0, 0];

    let (cpu_client, cpu_device) = create_cpu_client();
    let cpu_f64 = Tensor::from_slice(&f64_data, &[6], &cpu_device).unwrap();
    let cpu_f64_u32: Vec<u32> = cpu_client
        .isfinite(&cpu_f64)
        .unwrap()
        .to_vec::<u8>()
        .iter()
        .map(|&x| x as u32)
        .collect();
    assert_eq!(cpu_f64_u32, expected);

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_f64 = Tensor::from_slice(&f64_data, &[6], &cuda_device).unwrap();
        let cuda_f64_u32: Vec<u32> = cuda_client
            .isfinite(&cuda_f64)
            .unwrap()
            .to_vec::<u8>()
            .iter()
            .map(|&x| x as u32)
            .collect();
        assert_parity_u32(&cpu_f64_u32, &cuda_f64_u32, "isfinite_f64_cuda");
    });

    #[cfg(feature = "f16")]
    {
        use half::{bf16, f16};
        let f16_data = vec![
            f16::from_f32(0.0),
            f16::from_bits(1),
            f16::from_f32(1.5),
            f16::INFINITY,
            f16::NEG_INFINITY,
            f16::NAN,
        ];
        let bf16_data = vec![
            bf16::from_f32(0.0),
            bf16::from_bits(1),
            bf16::from_f32(-3.25),
            bf16::INFINITY,
            bf16::NEG_INFINITY,
            bf16::NAN,
        ];
        let cpu_f16 = Tensor::from_slice(&f16_data, &[6], &cpu_device).unwrap();
        let cpu_f16_u32: Vec<u32> = cpu_client
            .isfinite(&cpu_f16)
            .unwrap()
            .to_vec::<u8>()
            .iter()
            .map(|&x| x as u32)
            .collect();
        assert_eq!(cpu_f16_u32, expected);

        let cpu_bf16 = Tensor::from_slice(&bf16_data, &[6], &cpu_device).unwrap();
        let cpu_bf16_u32: Vec<u32> = cpu_client
            .isfinite(&cpu_bf16)
            .unwrap()
            .to_vec::<u8>()
            .iter()
            .map(|&x| x as u32)
            .collect();
        assert_eq!(cpu_bf16_u32, expected);

        #[cfg(feature = "cuda")]
        with_cuda_backend(|cuda_client, cuda_device| {
            let cuda_f16 = Tensor::from_slice(&f16_data, &[6], &cuda_device).unwrap();
            let cuda_f16_u32: Vec<u32> = cuda_client
                .isfinite(&cuda_f16)
                .unwrap()
                .to_vec::<u8>()
                .iter()
                .map(|&x| x as u32)
                .collect();
            assert_parity_u32(&cpu_f16_u32, &cuda_f16_u32, "isfinite_f16_cuda");

            let cuda_bf16 = Tensor::from_slice(&bf16_data, &[6], &cuda_device).unwrap();
            let cuda_bf16_u32: Vec<u32> = cuda_client
                .isfinite(&cuda_bf16)
                .unwrap()
                .to_vec::<u8>()
                .iter()
                .map(|&x| x as u32)
                .collect();
            assert_parity_u32(&cpu_bf16_u32, &cuda_bf16_u32, "isfinite_bf16_cuda");
        });
    }
}

#[test]
fn test_any_all_predicate_mask_parity() {
    let mixed = vec![1.0f32, f32::INFINITY, 2.0, 3.0];
    let all_finite = vec![1.0f32, 2.0, 3.0, 4.0];
    let all_bad = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];

    let (cpu_client, cpu_device) = create_cpu_client();
    for (label, data, exp_any, exp_all) in [
        ("mixed", &mixed, 1u32, 0u32),
        ("all_finite", &all_finite, 1, 1),
        ("all_bad", &all_bad, 0, 0),
    ] {
        let t_cpu = Tensor::from_slice(data, &[4], &cpu_device).unwrap();
        let m_cpu = cpu_client.isfinite(&t_cpu).unwrap();
        assert_eq!(m_cpu.dtype(), DType::U8);
        assert_eq!(
            cpu_client
                .any(&m_cpu, &[0], false)
                .unwrap()
                .item::<u8>()
                .unwrap() as u32,
            exp_any,
            "CPU any {label}"
        );
        assert_eq!(
            cpu_client
                .all(&m_cpu, &[0], false)
                .unwrap()
                .item::<u8>()
                .unwrap() as u32,
            exp_all,
            "CPU all {label}"
        );

        #[cfg(feature = "cuda")]
        with_cuda_backend(|cuda_client, cuda_device| {
            let t = Tensor::from_slice(data, &[4], &cuda_device).unwrap();
            let m = cuda_client.isfinite(&t).unwrap();
            assert_eq!(m.dtype(), DType::U8);
            assert_eq!(
                cuda_client
                    .any(&m, &[0], false)
                    .unwrap()
                    .item::<u8>()
                    .unwrap() as u32,
                exp_any,
                "CUDA any {label}"
            );
            assert_eq!(
                cuda_client
                    .all(&m, &[0], false)
                    .unwrap()
                    .item::<u8>()
                    .unwrap() as u32,
                exp_all,
                "CUDA all {label}"
            );
        });

        #[cfg(feature = "wgpu")]
        with_wgpu_backend(|wgpu_client, wgpu_device| {
            let t = Tensor::from_slice(data, &[4], &wgpu_device).unwrap();
            let m = wgpu_client.isfinite(&t).unwrap();
            assert_eq!(m.dtype(), DType::U32);
            assert_eq!(
                wgpu_client
                    .any(&m, &[0], false)
                    .unwrap()
                    .item::<u32>()
                    .unwrap(),
                exp_any,
                "WebGPU any {label}"
            );
            assert_eq!(
                wgpu_client
                    .all(&m, &[0], false)
                    .unwrap()
                    .item::<u32>()
                    .unwrap(),
                exp_all,
                "WebGPU all {label}"
            );
        });
    }
}
