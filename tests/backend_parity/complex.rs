// Backend parity tests migrated from tests/complex_ops.rs

#[cfg(feature = "cuda")]
use crate::backend_parity::helpers::with_cuda_backend;
#[cfg(feature = "wgpu")]
use crate::backend_parity::helpers::with_wgpu_backend;
use numr::dtype::Complex64;
use numr::ops::{BinaryOps, ComplexOps, ScalarOps, ShapeOps, UnaryOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuClient, CpuDevice, CpuRuntime, ParallelismConfig};
use numr::tensor::Tensor;

fn assert_complex_close(cpu: &[Complex64], other: &[Complex64], tol: f32, label: &str) {
    assert_eq!(
        cpu.len(),
        other.len(),
        "{label}: length mismatch {} vs {}",
        cpu.len(),
        other.len()
    );
    for (i, (a, b)) in cpu.iter().zip(other.iter()).enumerate() {
        assert!(
            (a.re - b.re).abs() <= tol,
            "{label}: real mismatch at {i}: {} vs {}",
            a.re,
            b.re
        );
        assert!(
            (a.im - b.im).abs() <= tol,
            "{label}: imag mismatch at {i}: {} vs {}",
            a.im,
            b.im
        );
    }
}

#[test]
fn test_cpu_complex_parallelism_config_matches_default() {
    let device = CpuDevice::new();
    let default_client = CpuClient::new(device.clone());
    let configured_client =
        default_client.with_parallelism(ParallelismConfig::new(Some(2), Some(257)));

    // Keep this above CPU complex kernel parallel threshold (4096) to exercise
    // the Rayon chunking path with custom chunk_size.
    let shape = [128, 64];
    let numel: usize = shape.iter().product();
    let a_data: Vec<Complex64> = (0..numel)
        .map(|i| Complex64::new((i as f32 * 0.011).sin(), (i as f32 * 0.017).cos()))
        .collect();
    let real_data: Vec<f32> = (0..numel)
        .map(|i| 1.1 + (i as f32 * 0.019).sin().abs())
        .collect();
    let imag_data: Vec<f32> = (0..numel).map(|i| (i as f32 * 0.023).cos()).collect();

    let a = Tensor::<CpuRuntime>::from_slice(&a_data, &shape, &device).unwrap();
    let real = Tensor::<CpuRuntime>::from_slice(&real_data, &shape, &device).unwrap();
    let imag = Tensor::<CpuRuntime>::from_slice(&imag_data, &shape, &device).unwrap();

    let base_conj: Vec<Complex64> = default_client.conj(&a).unwrap().to_vec();
    let cfg_conj: Vec<Complex64> = configured_client.conj(&a).unwrap().to_vec();
    assert_complex_close(
        &base_conj,
        &cfg_conj,
        1e-6,
        "cpu complex conj parallelism config",
    );

    let base_real: Vec<f32> = default_client.real(&a).unwrap().to_vec();
    let cfg_real: Vec<f32> = configured_client.real(&a).unwrap().to_vec();
    for (idx, (b, c)) in base_real.iter().zip(cfg_real.iter()).enumerate() {
        assert!((b - c).abs() <= 1e-6, "cpu complex real mismatch at {idx}");
    }

    let base_imag: Vec<f32> = default_client.imag(&a).unwrap().to_vec();
    let cfg_imag: Vec<f32> = configured_client.imag(&a).unwrap().to_vec();
    for (idx, (b, c)) in base_imag.iter().zip(cfg_imag.iter()).enumerate() {
        assert!((b - c).abs() <= 1e-6, "cpu complex imag mismatch at {idx}");
    }

    let base_angle: Vec<f32> = default_client.angle(&a).unwrap().to_vec();
    let cfg_angle: Vec<f32> = configured_client.angle(&a).unwrap().to_vec();
    for (idx, (b, c)) in base_angle.iter().zip(cfg_angle.iter()).enumerate() {
        assert!((b - c).abs() <= 1e-6, "cpu complex angle mismatch at {idx}");
    }

    let base_make: Vec<Complex64> = default_client.make_complex(&real, &imag).unwrap().to_vec();
    let cfg_make: Vec<Complex64> = configured_client
        .make_complex(&real, &imag)
        .unwrap()
        .to_vec();
    assert_complex_close(
        &base_make,
        &cfg_make,
        1e-6,
        "cpu make_complex parallelism config",
    );

    let made = default_client.make_complex(&real, &imag).unwrap();
    let base_mul: Vec<Complex64> = default_client
        .complex_mul_real(&made, &real)
        .unwrap()
        .to_vec();
    let cfg_mul: Vec<Complex64> = configured_client
        .complex_mul_real(&made, &real)
        .unwrap()
        .to_vec();
    assert_complex_close(
        &base_mul,
        &cfg_mul,
        1e-6,
        "cpu complex_mul_real parallelism config",
    );

    let base_div: Vec<Complex64> = default_client
        .complex_div_real(&made, &real)
        .unwrap()
        .to_vec();
    let cfg_div: Vec<Complex64> = configured_client
        .complex_div_real(&made, &real)
        .unwrap()
        .to_vec();
    assert_complex_close(
        &base_div,
        &cfg_div,
        1e-6,
        "cpu complex_div_real parallelism config",
    );
}

#[test]
fn test_complex_angle_parity() {
    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);

    let complex_data = vec![
        Complex64::new(1.0, 1.0),
        Complex64::new(-1.0, 1.0),
        Complex64::new(0.0, -1.0),
    ];
    let real_data = vec![1.0f32, -2.0, 3.0, -5.0, 0.0];

    let cpu_complex = Tensor::<CpuRuntime>::from_slice(&complex_data, &[3], &cpu_device).unwrap();
    let cpu_real = Tensor::<CpuRuntime>::from_slice(&real_data, &[5], &cpu_device).unwrap();
    let cpu_angle_complex: Vec<f32> = cpu_client.angle(&cpu_complex).unwrap().to_vec();
    let cpu_angle_real: Vec<f32> = cpu_client.angle(&cpu_real).unwrap().to_vec();

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_complex = Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(
            &complex_data,
            &[3],
            &cuda_device,
        )
        .unwrap();
        let cuda_real =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&real_data, &[5], &cuda_device)
                .unwrap();
        let cuda_angle_complex: Vec<f32> = cuda_client.angle(&cuda_complex).unwrap().to_vec();
        let cuda_angle_real: Vec<f32> = cuda_client.angle(&cuda_real).unwrap().to_vec();

        for (c, g) in cpu_angle_complex.iter().zip(cuda_angle_complex.iter()) {
            assert!((c - g).abs() < 1e-6, "CPU {} CUDA {}", c, g);
        }
        for (c, g) in cpu_angle_real.iter().zip(cuda_angle_real.iter()) {
            assert!((c - g).abs() < 1e-6, "CPU {} CUDA {}", c, g);
        }
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_complex = Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(
            &complex_data,
            &[3],
            &wgpu_device,
        )
        .unwrap();
        let wgpu_real =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&real_data, &[5], &wgpu_device)
                .unwrap();
        let wgpu_angle_complex: Vec<f32> = wgpu_client.angle(&wgpu_complex).unwrap().to_vec();
        let wgpu_angle_real: Vec<f32> = wgpu_client.angle(&wgpu_real).unwrap().to_vec();

        for (c, g) in cpu_angle_complex.iter().zip(wgpu_angle_complex.iter()) {
            assert!((c - g).abs() < 1e-4, "CPU {} WGPU {}", c, g);
        }
        for (c, g) in cpu_angle_real.iter().zip(wgpu_angle_real.iter()) {
            assert!((c - g).abs() < 1e-4, "CPU {} WGPU {}", c, g);
        }
    });
}

#[test]
fn test_complex_make_mul_div_real_parity() {
    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);

    let real_data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
    let imag_data = vec![0.1f32, 0.2, 0.3, 0.4, 0.5];

    let complex_data = vec![
        Complex64::new(4.0, 6.0),
        Complex64::new(3.0, 9.0),
        Complex64::new(-10.0, 5.0),
    ];
    let mul_real = vec![2.0f32, 0.5, -1.0];
    let div_real = vec![2.0f32, 3.0, 5.0];

    let cpu_real = Tensor::<CpuRuntime>::from_slice(&real_data, &[5], &cpu_device).unwrap();
    let cpu_imag = Tensor::<CpuRuntime>::from_slice(&imag_data, &[5], &cpu_device).unwrap();
    let cpu_make: Vec<Complex64> = cpu_client
        .make_complex(&cpu_real, &cpu_imag)
        .unwrap()
        .to_vec();

    let cpu_complex = Tensor::<CpuRuntime>::from_slice(&complex_data, &[3], &cpu_device).unwrap();
    let cpu_mul_r = Tensor::<CpuRuntime>::from_slice(&mul_real, &[3], &cpu_device).unwrap();
    let cpu_div_r = Tensor::<CpuRuntime>::from_slice(&div_real, &[3], &cpu_device).unwrap();
    let cpu_mul: Vec<Complex64> = cpu_client
        .complex_mul_real(&cpu_complex, &cpu_mul_r)
        .unwrap()
        .to_vec();
    let cpu_div: Vec<Complex64> = cpu_client
        .complex_div_real(&cpu_complex, &cpu_div_r)
        .unwrap()
        .to_vec();

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_real =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&real_data, &[5], &cuda_device)
                .unwrap();
        let cuda_imag =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&imag_data, &[5], &cuda_device)
                .unwrap();
        let cuda_make: Vec<Complex64> = cuda_client
            .make_complex(&cuda_real, &cuda_imag)
            .unwrap()
            .to_vec();
        for (c, g) in cpu_make.iter().zip(cuda_make.iter()) {
            assert!((c.re - g.re).abs() < 1e-6 && (c.im - g.im).abs() < 1e-6);
        }

        let cuda_complex = Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(
            &complex_data,
            &[3],
            &cuda_device,
        )
        .unwrap();
        let cuda_mul_r =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&mul_real, &[3], &cuda_device)
                .unwrap();
        let cuda_div_r =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&div_real, &[3], &cuda_device)
                .unwrap();
        let cuda_mul: Vec<Complex64> = cuda_client
            .complex_mul_real(&cuda_complex, &cuda_mul_r)
            .unwrap()
            .to_vec();
        let cuda_div: Vec<Complex64> = cuda_client
            .complex_div_real(&cuda_complex, &cuda_div_r)
            .unwrap()
            .to_vec();
        for (c, g) in cpu_mul.iter().zip(cuda_mul.iter()) {
            assert!((c.re - g.re).abs() < 1e-6 && (c.im - g.im).abs() < 1e-6);
        }
        for (c, g) in cpu_div.iter().zip(cuda_div.iter()) {
            assert!((c.re - g.re).abs() < 1e-6 && (c.im - g.im).abs() < 1e-6);
        }
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_real =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&real_data, &[5], &wgpu_device)
                .unwrap();
        let wgpu_imag =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&imag_data, &[5], &wgpu_device)
                .unwrap();
        let wgpu_make: Vec<Complex64> = wgpu_client
            .make_complex(&wgpu_real, &wgpu_imag)
            .unwrap()
            .to_vec();
        for (c, g) in cpu_make.iter().zip(wgpu_make.iter()) {
            assert!((c.re - g.re).abs() < 1e-4 && (c.im - g.im).abs() < 1e-4);
        }

        let wgpu_complex = Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(
            &complex_data,
            &[3],
            &wgpu_device,
        )
        .unwrap();
        let wgpu_mul_r =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&mul_real, &[3], &wgpu_device)
                .unwrap();
        let wgpu_div_r =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&div_real, &[3], &wgpu_device)
                .unwrap();
        let wgpu_mul: Vec<Complex64> = wgpu_client
            .complex_mul_real(&wgpu_complex, &wgpu_mul_r)
            .unwrap()
            .to_vec();
        let wgpu_div: Vec<Complex64> = wgpu_client
            .complex_div_real(&wgpu_complex, &wgpu_div_r)
            .unwrap()
            .to_vec();
        for (c, g) in cpu_mul.iter().zip(wgpu_mul.iter()) {
            assert!((c.re - g.re).abs() < 1e-4 && (c.im - g.im).abs() < 1e-4);
        }
        for (c, g) in cpu_div.iter().zip(wgpu_div.iter()) {
            assert!((c.re - g.re).abs() < 1e-4 && (c.im - g.im).abs() < 1e-4);
        }
    });
}

#[test]
fn test_complex64_binary_ops_parity() {
    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);

    let a_data = vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)];
    let b_data = vec![Complex64::new(5.0, 6.0), Complex64::new(7.0, 8.0)];
    let b_div_data = vec![Complex64::new(1.0, 1.0), Complex64::new(2.0, 0.0)];

    let cpu_a = Tensor::<CpuRuntime>::from_slice(&a_data, &[2], &cpu_device).unwrap();
    let cpu_b = Tensor::<CpuRuntime>::from_slice(&b_data, &[2], &cpu_device).unwrap();
    let cpu_b_div = Tensor::<CpuRuntime>::from_slice(&b_div_data, &[2], &cpu_device).unwrap();

    let cpu_add: Vec<Complex64> = cpu_client.add(&cpu_a, &cpu_b).unwrap().to_vec();
    let cpu_mul: Vec<Complex64> = cpu_client.mul(&cpu_a, &cpu_b).unwrap().to_vec();
    let cpu_div: Vec<Complex64> = cpu_client.div(&cpu_a, &cpu_b_div).unwrap().to_vec();

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_a =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&a_data, &[2], &cuda_device)
                .unwrap();
        let cuda_b =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&b_data, &[2], &cuda_device)
                .unwrap();
        let cuda_b_div =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&b_div_data, &[2], &cuda_device)
                .unwrap();

        let cuda_add: Vec<Complex64> = cuda_client.add(&cuda_a, &cuda_b).unwrap().to_vec();
        let cuda_mul: Vec<Complex64> = cuda_client.mul(&cuda_a, &cuda_b).unwrap().to_vec();
        let cuda_div: Vec<Complex64> = cuda_client.div(&cuda_a, &cuda_b_div).unwrap().to_vec();

        assert_complex_close(&cpu_add, &cuda_add, 1e-6, "complex_add_cuda");
        assert_complex_close(&cpu_mul, &cuda_mul, 1e-6, "complex_mul_cuda");
        assert_complex_close(&cpu_div, &cuda_div, 1e-6, "complex_div_cuda");
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_a =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&a_data, &[2], &wgpu_device)
                .unwrap();
        let wgpu_b =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&b_data, &[2], &wgpu_device)
                .unwrap();
        let wgpu_b_div =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&b_div_data, &[2], &wgpu_device)
                .unwrap();

        let wgpu_add: Vec<Complex64> = wgpu_client.add(&wgpu_a, &wgpu_b).unwrap().to_vec();
        let wgpu_mul: Vec<Complex64> = wgpu_client.mul(&wgpu_a, &wgpu_b).unwrap().to_vec();
        let wgpu_div: Vec<Complex64> = wgpu_client.div(&wgpu_a, &wgpu_b_div).unwrap().to_vec();

        assert_complex_close(&cpu_add, &wgpu_add, 1e-6, "complex_add_wgpu");
        assert_complex_close(&cpu_mul, &wgpu_mul, 1e-6, "complex_mul_wgpu");
        assert_complex_close(&cpu_div, &wgpu_div, 1e-6, "complex_div_wgpu");
    });
}

#[test]
fn test_complex64_unary_ops_parity() {
    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);

    let neg_data = vec![Complex64::new(1.0, 2.0), Complex64::new(-3.0, 4.0)];
    let exp_data = vec![
        Complex64::new(0.0, std::f32::consts::PI),
        Complex64::new(1.0, 0.0),
    ];
    let sqrt_data = vec![Complex64::new(3.0, 4.0), Complex64::new(0.0, 2.0)];

    let cpu_neg_in = Tensor::<CpuRuntime>::from_slice(&neg_data, &[2], &cpu_device).unwrap();
    let cpu_exp_in = Tensor::<CpuRuntime>::from_slice(&exp_data, &[2], &cpu_device).unwrap();
    let cpu_sqrt_in = Tensor::<CpuRuntime>::from_slice(&sqrt_data, &[2], &cpu_device).unwrap();

    let cpu_neg: Vec<Complex64> = cpu_client.neg(&cpu_neg_in).unwrap().to_vec();
    let cpu_exp: Vec<Complex64> = cpu_client.exp(&cpu_exp_in).unwrap().to_vec();
    let cpu_sqrt: Vec<Complex64> = cpu_client.sqrt(&cpu_sqrt_in).unwrap().to_vec();

    #[cfg(feature = "cuda")]
    with_cuda_backend(|cuda_client, cuda_device| {
        let cuda_neg_in =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&neg_data, &[2], &cuda_device)
                .unwrap();
        let cuda_exp_in =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&exp_data, &[2], &cuda_device)
                .unwrap();
        let cuda_sqrt_in =
            Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(&sqrt_data, &[2], &cuda_device)
                .unwrap();

        let cuda_neg: Vec<Complex64> = cuda_client.neg(&cuda_neg_in).unwrap().to_vec();
        let cuda_exp: Vec<Complex64> = cuda_client.exp(&cuda_exp_in).unwrap().to_vec();
        let cuda_sqrt: Vec<Complex64> = cuda_client.sqrt(&cuda_sqrt_in).unwrap().to_vec();

        assert_complex_close(&cpu_neg, &cuda_neg, 1e-6, "complex_neg_cuda");
        assert_complex_close(&cpu_exp, &cuda_exp, 1e-5, "complex_exp_cuda");
        assert_complex_close(&cpu_sqrt, &cuda_sqrt, 1e-5, "complex_sqrt_cuda");
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|wgpu_client, wgpu_device| {
        let wgpu_neg_in =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&neg_data, &[2], &wgpu_device)
                .unwrap();
        let wgpu_exp_in =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&exp_data, &[2], &wgpu_device)
                .unwrap();
        let wgpu_sqrt_in =
            Tensor::<numr::runtime::wgpu::WgpuRuntime>::from_slice(&sqrt_data, &[2], &wgpu_device)
                .unwrap();

        let wgpu_neg: Vec<Complex64> = wgpu_client.neg(&wgpu_neg_in).unwrap().to_vec();
        let wgpu_exp: Vec<Complex64> = wgpu_client.exp(&wgpu_exp_in).unwrap().to_vec();
        let wgpu_sqrt: Vec<Complex64> = wgpu_client.sqrt(&wgpu_sqrt_in).unwrap().to_vec();

        assert_complex_close(&cpu_neg, &wgpu_neg, 1e-6, "complex_neg_wgpu");
        assert_complex_close(&cpu_exp, &wgpu_exp, 1e-5, "complex_exp_wgpu");
        assert_complex_close(&cpu_sqrt, &wgpu_sqrt, 1e-5, "complex_sqrt_wgpu");
    });
}

/// Sums, differences, products and quotients of a matrix with a row and with
/// itself, joins along each dimension, functions, and operations with a scalar.
fn complex_arithmetic_and_joins<R, C>(client: &C, device: &R::Device) -> Vec<Vec<Complex64>>
where
    R: Runtime<DType = numr::dtype::DType>,
    C: BinaryOps<R> + ScalarOps<R> + ShapeOps<R> + UnaryOps<R>,
{
    let value = |i: usize, k: f32| Complex64::new((i as f32 * k).sin(), 1.5 + (i as f32).cos());
    let matrix: Vec<Complex64> = (0..15).map(|i| value(i, 0.7)).collect();
    let row: Vec<Complex64> = (0..5).map(|i| value(i, 1.3)).collect();
    let matrix = Tensor::<R>::from_slice(&matrix, &[3, 5], device).unwrap();
    let row = Tensor::<R>::from_slice(&row, &[1, 5], device).unwrap();
    let column = matrix.narrow(1, 1, 2).unwrap();
    [
        client.add(&matrix, &row),
        client.sub(&matrix, &row),
        client.mul(&matrix, &row),
        client.div(&matrix, &row),
        client.sub(&matrix, &matrix),
        client.cat(&[&matrix, &row], 0),
        client.cat(&[&matrix, &column], 1),
        client.stack(&[&matrix, &matrix], 2),
        client.square(&matrix),
        client.recip(&matrix),
        client.log(&matrix),
        client.sqrt(&client.neg(&matrix).unwrap()),
        client.add_scalar(&matrix, 0.75),
        client.sub_scalar(&matrix, 0.75),
        client.rsub_scalar(&matrix, 0.75),
        client.mul_scalar(&matrix, 0.75),
        client.div_scalar(&matrix, 0.75),
    ]
    .into_iter()
    .map(|result| result.unwrap().to_vec())
    .collect()
}

#[test]
fn test_complex64_broadcast_and_cat_parity() {
    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);
    let expected = complex_arithmetic_and_joins::<CpuRuntime, _>(&cpu_client, &cpu_device);
    assert_eq!(expected[5].len(), 20);

    #[cfg(feature = "cuda")]
    with_cuda_backend(|client, device| {
        let actual =
            complex_arithmetic_and_joins::<numr::runtime::cuda::CudaRuntime, _>(&client, &device);
        for (i, (want, got)) in expected.iter().zip(&actual).enumerate() {
            assert_complex_close(want, got, 1e-5, &format!("complex_case_{i}_cuda"));
        }
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|client, device| {
        let actual =
            complex_arithmetic_and_joins::<numr::runtime::wgpu::WgpuRuntime, _>(&client, &device);
        for (i, (want, got)) in expected.iter().zip(&actual).enumerate() {
            assert_complex_close(want, got, 1e-5, &format!("complex_case_{i}_wgpu"));
        }
    });
}

fn complex_broadcast_variants<T, R, C>(
    client: &C,
    device: &R::Device,
    make: fn(f64, f64) -> T,
) -> Vec<Vec<T>>
where
    T: numr::dtype::Element + Copy,
    R: numr::runtime::Runtime<DType = numr::dtype::DType>,
    C: BinaryOps<R> + numr::runtime::RuntimeClient<R>,
{
    let matrix_data: Vec<T> = (0..24)
        .map(|i| make((i as f64) * 0.25 + 1.0, ((i % 7) as f64) * 0.2 - 0.6))
        .collect();
    // Trailing broadcast ([4, 6] op [6]) takes the fast trailing kernel.
    let trailing_data: Vec<T> = (0..6)
        .map(|i| make((i as f64) * 0.3 + 0.5, ((i % 3) as f64) * 0.25 - 0.25))
        .collect();
    // Non-trailing broadcast ([4, 6] op [4, 1]) takes the inline broadcast kernel.
    let col_data: Vec<T> = (0..4)
        .map(|i| make((i as f64) * 0.4 + 0.75, ((i % 2) as f64) * 0.3 - 0.15))
        .collect();

    let matrix = Tensor::<R>::from_slice(&matrix_data, &[4, 6], device).unwrap();
    let trailing = Tensor::<R>::from_slice(&trailing_data, &[6], device).unwrap();
    let col = Tensor::<R>::from_slice(&col_data, &[4, 1], device).unwrap();

    [
        client.add(&matrix, &trailing),
        client.sub(&matrix, &trailing),
        client.mul(&matrix, &trailing),
        client.div(&matrix, &trailing),
        client.add(&matrix, &col),
        client.sub(&matrix, &col),
        client.mul(&matrix, &col),
        client.div(&matrix, &col),
    ]
    .into_iter()
    .map(|r| r.unwrap().to_vec())
    .collect()
}

#[test]
fn test_complex64_and_complex128_broadcast_parity() {
    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);
    let make64 = |re: f64, im: f64| Complex64::new(re as f32, im as f32);
    let make128 = |re: f64, im: f64| numr::dtype::Complex128::new(re, im);

    let expected64 =
        complex_broadcast_variants::<Complex64, CpuRuntime, _>(&cpu_client, &cpu_device, make64);
    let expected128 = complex_broadcast_variants::<numr::dtype::Complex128, CpuRuntime, _>(
        &cpu_client,
        &cpu_device,
        make128,
    );

    #[cfg(feature = "cuda")]
    with_cuda_backend(|client, device| {
        let actual64 = complex_broadcast_variants::<Complex64, numr::runtime::cuda::CudaRuntime, _>(
            &client, &device, make64,
        );
        for (i, (want, got)) in expected64.iter().zip(&actual64).enumerate() {
            assert_complex_close(want, got, 1e-5, &format!("c64_broadcast_{i}_cuda"));
        }
        let actual128 = complex_broadcast_variants::<
            numr::dtype::Complex128,
            numr::runtime::cuda::CudaRuntime,
            _,
        >(&client, &device, make128);
        for (i, (want, got)) in expected128.iter().zip(&actual128).enumerate() {
            assert_eq!(want.len(), got.len(), "c128_broadcast_{i}_cuda len");
            for (j, (w, g)) in want.iter().zip(got).enumerate() {
                assert!(
                    (w.re - g.re).abs() < 1e-12 && (w.im - g.im).abs() < 1e-12,
                    "c128_broadcast_{i}_cuda[{j}]: got ({}, {}), want ({}, {})",
                    g.re,
                    g.im,
                    w.re,
                    w.im
                );
            }
        }
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|client, device| {
        let actual64 = complex_broadcast_variants::<Complex64, numr::runtime::wgpu::WgpuRuntime, _>(
            &client, &device, make64,
        );
        for (i, (want, got)) in expected64.iter().zip(&actual64).enumerate() {
            assert_complex_close(want, got, 1e-5, &format!("c64_broadcast_{i}_wgpu"));
        }
    });
}

#[test]
fn test_complex_recip_zero_and_extreme_magnitude_parity() {
    fn check_c64<R, C>(client: &C, device: &R::Device, label: &str)
    where
        R: numr::runtime::Runtime<DType = numr::dtype::DType>,
        C: numr::ops::BinaryOps<R> + numr::ops::UnaryOps<R> + numr::runtime::RuntimeClient<R>,
    {
        let input = Tensor::<R>::from_slice(
            &[
                Complex64::new(0.0, 0.0),
                Complex64::new(3e20, 4e20),
                Complex64::new(2e38, 2e38),
            ],
            &[3],
            device,
        )
        .unwrap();
        let recip = client.recip(&input).unwrap().to_vec::<Complex64>();
        assert!(
            recip[0].re.is_nan() && recip[0].im.is_nan(),
            "{label} recip(0): {recip:?}"
        );
        assert!(
            (recip[1].re - 1.2e-21).abs() < 1e-25 && (recip[1].im + 1.6e-21).abs() < 1e-25,
            "{label} recip(3e20+4e20i): {recip:?}"
        );
        assert!(
            recip[2].re.is_finite()
                && recip[2].im.is_finite()
                && (recip[2].re - 2.5e-39).abs() / 2.5e-39 < 1e-3
                && (recip[2].im + 2.5e-39).abs() / 2.5e-39 < 1e-3,
            "{label} recip(2e38+2e38i): {recip:?}"
        );
        let sqrt_big = client.sqrt(&input).unwrap().to_vec::<Complex64>();
        assert!(
            sqrt_big[2].re.is_finite() && sqrt_big[2].im.is_finite() && sqrt_big[2].re > 1e18,
            "{label} sqrt(2e38+2e38i): {sqrt_big:?}"
        );
        let log = client.log(&input).unwrap().to_vec::<Complex64>();
        assert!(
            (log[1].re - (5e20f32).ln()).abs() < 1e-4,
            "{label} log(3e20+4e20i): {log:?}"
        );
        let inf_im =
            Tensor::<R>::from_slice(&[Complex64::new(1.0, f32::INFINITY)], &[1], device).unwrap();
        let sqrt_inf = client.sqrt(&inf_im).unwrap().to_vec::<Complex64>();
        assert!(
            sqrt_inf[0].re.is_infinite() && sqrt_inf[0].im.is_infinite(),
            "{label} sqrt(1+inf*i): {sqrt_inf:?}"
        );
        // Large-dividend Smith complex_div: (2e38+2e38i)/(1+1i) == (2e38, 0).
        let big_num = Tensor::<R>::from_slice(&[Complex64::new(2e38, 2e38)], &[1], device).unwrap();
        let one_plus_i =
            Tensor::<R>::from_slice(&[Complex64::new(1.0, 1.0)], &[1], device).unwrap();
        let q_big = client
            .div(&big_num, &one_plus_i)
            .unwrap()
            .to_vec::<Complex64>();
        assert!(
            q_big[0].re.is_finite()
                && q_big[0].im.is_finite()
                && (q_big[0].re - 2e38).abs() / 2e38 < 1e-4
                && q_big[0].im.abs() < 1e33,
            "{label} div(2e38+2e38i, 1+1i): {q_big:?}"
        );
        // sqrt(0, -0) preserves negative-zero sign bit.
        let neg0 = Tensor::<R>::from_slice(&[Complex64::new(0.0, -0.0)], &[1], device).unwrap();
        let sqrt_neg0 = client.sqrt(&neg0).unwrap().to_vec::<Complex64>();
        assert!(
            sqrt_neg0[0].re == 0.0 && sqrt_neg0[0].im == 0.0 && sqrt_neg0[0].im.is_sign_negative(),
            "{label} sqrt(0,-0): {sqrt_neg0:?}"
        );
    }

    let cpu_device = CpuDevice::new();
    let cpu_client = CpuRuntime::default_client(&cpu_device);
    check_c64::<CpuRuntime, _>(&cpu_client, &cpu_device, "cpu");

    #[cfg(feature = "cuda")]
    with_cuda_backend(|client, device| {
        check_c64::<numr::runtime::cuda::CudaRuntime, _>(&client, &device, "cuda");
        let z128 = Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(
            &[
                numr::dtype::Complex128::new(0.0, 0.0),
                numr::dtype::Complex128::new(3e200, 4e200),
                numr::dtype::Complex128::new(3e-200, 4e-200),
            ],
            &[3],
            &device,
        )
        .unwrap();
        let r128 = client
            .recip(&z128)
            .unwrap()
            .to_vec::<numr::dtype::Complex128>();
        assert!(
            r128[0].re.is_nan() && r128[0].im.is_nan(),
            "cuda c128 recip(0): {r128:?}"
        );
        assert!(
            (r128[1].re - 1.2e-201).abs() < 1e-215,
            "cuda c128 recip(1e200): {r128:?}"
        );
        assert!(
            (r128[2].re - 1.2e199).abs() / 1.2e199 < 1e-12,
            "cuda c128 recip(1e-200): {r128:?}"
        );
        let big_num128 = Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(
            &[numr::dtype::Complex128::new(1e308, 1e308)],
            &[1],
            &device,
        )
        .unwrap();
        let one_plus_i128 = Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(
            &[numr::dtype::Complex128::new(1.0, 1.0)],
            &[1],
            &device,
        )
        .unwrap();
        let q_big128 = client
            .div(&big_num128, &one_plus_i128)
            .unwrap()
            .to_vec::<numr::dtype::Complex128>();
        assert!(
            q_big128[0].re.is_finite()
                && q_big128[0].im.is_finite()
                && (q_big128[0].re - 1e308).abs() / 1e308 < 1e-12
                && q_big128[0].im.abs() < 1e294,
            "cuda c128 div(1e308+1e308i, 1+1i): {q_big128:?}"
        );
        let neg0_128 = Tensor::<numr::runtime::cuda::CudaRuntime>::from_slice(
            &[numr::dtype::Complex128::new(0.0, -0.0)],
            &[1],
            &device,
        )
        .unwrap();
        let s_neg0_128 = client
            .sqrt(&neg0_128)
            .unwrap()
            .to_vec::<numr::dtype::Complex128>();
        assert!(
            s_neg0_128[0].re == 0.0
                && s_neg0_128[0].im == 0.0
                && s_neg0_128[0].im.is_sign_negative(),
            "cuda c128 sqrt(0,-0): {s_neg0_128:?}"
        );
    });

    #[cfg(feature = "wgpu")]
    with_wgpu_backend(|client, device| {
        check_c64::<numr::runtime::wgpu::WgpuRuntime, _>(&client, &device, "wgpu");
    });
}
