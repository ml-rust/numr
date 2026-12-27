//! Shapes that do not fit must be refused, never followed out of the buffer.

use numr::prelude::*;

type Cpu = CpuRuntime;

fn client() -> (CpuClient, CpuDevice) {
    let device = CpuDevice::new();
    (Cpu::default_client(&device), device)
}

#[test]
fn a_scatter_past_the_destination_is_refused() {
    let (client, device) = client();
    let a = Tensor::<Cpu>::zeros(&[2, 2], DType::F32, &device).unwrap();
    for shape in [&[5usize, 1][..], &[4], &[2, 1, 1]] {
        let count: usize = shape.iter().product();
        let index = Tensor::<Cpu>::from_slice(&vec![0i64; count], shape, &device).unwrap();
        let src = Tensor::<Cpu>::from_slice(&vec![1f32; count], shape, &device).unwrap();
        let dim = usize::from(shape.len() > 1);
        assert!(client.scatter(&a, dim, &index, &src).is_err(), "{shape:?}");
    }
}

#[test]
fn a_gather_past_the_input_is_refused() {
    let (client, device) = client();
    let a = Tensor::<Cpu>::zeros(&[2, 2], DType::F32, &device).unwrap();
    let index = Tensor::<Cpu>::from_slice(&[0i64; 5], &[5, 1], &device).unwrap();
    assert!(client.gather(&a, 1, &index).is_err());
}

#[test]
fn a_slice_start_that_overflows_is_refused() {
    let (client, device) = client();
    let dst = Tensor::<Cpu>::zeros(&[4], DType::F32, &device).unwrap();
    let src = Tensor::<Cpu>::zeros(&[1], DType::F32, &device).unwrap();
    assert!(client.slice_assign(&dst, &src, 0, usize::MAX).is_err());
}

#[test]
fn views_that_overflow_are_refused() {
    let (_, device) = client();
    let t = Tensor::<Cpu>::zeros(&[4], DType::F32, &device).unwrap();
    assert!(t.narrow(0, 1, usize::MAX).is_err());
    let one = Tensor::<Cpu>::zeros(&[1], DType::F32, &device).unwrap();
    // The product of these extents wraps to 1.
    assert!(one.reshape(&[usize::MAX, usize::MAX]).is_err());
    assert!(one.broadcast_to(&[usize::MAX, usize::MAX]).is_err());
}

/// `unique` reads a transposed view as `sort` and `nonzero` do.
#[test]
fn unique_takes_a_view() {
    let (client, device) = client();
    let t = Tensor::<Cpu>::from_slice(&[3f32, 1.0, 2.0, 1.0], &[2, 2], &device).unwrap();
    let view = t.transpose(0, 1).unwrap();
    let unique = client.unique(&view, true).unwrap();
    assert_eq!(unique.to_vec::<f32>(), [1.0, 2.0, 3.0]);
    let (unique, inverse, counts) = client.unique_with_counts(&view).unwrap();
    assert_eq!(unique.to_vec::<f32>(), [1.0, 2.0, 3.0]);
    assert_eq!(inverse.to_vec::<i64>(), [2, 1, 0, 0]);
    assert_eq!(counts.to_vec::<i64>(), [2, 1, 1]);
}

#[test]
fn rolling_an_empty_tensor_is_an_empty_tensor() {
    let (client, device) = client();
    let t = Tensor::<Cpu>::zeros(&[2, 0], DType::F32, &device).unwrap();
    assert_eq!(client.roll(&t, 3, 1).unwrap().shape(), [2, 0]);
}

#[test]
fn a_softmax_gradient_of_another_shape_is_refused() {
    let (client, device) = client();
    let grad = Tensor::<Cpu>::zeros(&[4, 3], DType::F32, &device).unwrap();
    let short = Tensor::<Cpu>::zeros(&[3], DType::F32, &device).unwrap();
    let wide = Tensor::<Cpu>::zeros(&[4, 3], DType::F64, &device).unwrap();
    for dim in [0, 1] {
        assert!(client.softmax_bwd(&grad, &short, dim).is_err());
        assert!(client.softmax_bwd(&grad, &wide, dim).is_err());
    }
}

/// Each of these copied its operand out as if it were packed, and panicked.
#[test]
fn matrix_operations_take_views() {
    let (client, device) = client();
    let rows = [4f64, 1.0, 2.0, 0.5, 5.0, 1.0, 1.5, 0.25, 6.0];
    let columns = [4f64, 0.5, 1.5, 1.0, 5.0, 0.25, 2.0, 1.0, 6.0];
    let packed = Tensor::<Cpu>::from_slice(&rows, &[3, 3], &device).unwrap();
    let view = Tensor::<Cpu>::from_slice(&columns, &[3, 3], &device)
        .unwrap()
        .transpose(0, 1)
        .unwrap();
    assert!(!view.is_contiguous());

    let read = |t: Tensor<Cpu>| t.contiguous().unwrap().to_vec::<f64>();
    let both = |op: &dyn Fn(&Tensor<Cpu>) -> Tensor<Cpu>| {
        assert_eq!(read(op(&view)), read(op(&packed)));
    };
    both(&|a| LinalgOps::det(&client, a).unwrap());
    both(&|a| LinalgOps::trace(&client, a).unwrap());
    both(&|a| LinalgOps::inverse(&client, a).unwrap());
    both(&|a| LinalgOps::solve(&client, a, a).unwrap());
    both(&|a| LinalgOps::triu(&client, a, 0).unwrap());
    both(&|a| LinalgOps::tril(&client, a, 0).unwrap());
    both(&|a| LinalgOps::diag(&client, a).unwrap());
    both(&|a| LinalgOps::pinverse(&client, a, None).unwrap());
    both(&|a| LinalgOps::kron(&client, a, a).unwrap());
    both(&|a| SpecialFunctions::beta(&client, a, a).unwrap());
}

#[test]
fn an_empty_batch_has_nothing_to_multiply() {
    let (client, device) = client();
    let a = Tensor::<Cpu>::zeros(&[0, 2, 2], DType::F32, &device).unwrap();
    let bias = Tensor::<Cpu>::zeros(&[2], DType::F32, &device).unwrap();
    let out = client.matmul_bias(&a, &a, &bias).unwrap();
    assert_eq!(out.shape(), [0, 2, 2]);
}

#[test]
fn normalizing_a_scalar_is_refused() {
    let (client, device) = client();
    let scalar = Tensor::<Cpu>::zeros(&[], DType::F32, &device).unwrap();
    let weight = Tensor::<Cpu>::zeros(&[1], DType::F32, &device).unwrap();
    assert!(client.rms_norm(&scalar, &weight, 1e-5).is_err());
    assert!(client.layer_norm(&scalar, &weight, &weight, 1e-5).is_err());
}

/// Sizes whose arithmetic overflows used to panic in a debug build and give a
/// wrong shape in a release build.
#[test]
fn convolution_sizes_that_overflow_are_refused() {
    let (client, device) = client();
    let x = Tensor::<Cpu>::zeros(&[1, 1, 4], DType::F32, &device).unwrap();
    let w = Tensor::<Cpu>::zeros(&[1, 1, 3], DType::F32, &device).unwrap();
    let no_kernel = Tensor::<Cpu>::zeros(&[1, 1, 0], DType::F32, &device).unwrap();
    let huge = usize::MAX;
    let conv = |w: &Tensor<Cpu>, stride, padding, dilation| {
        client.conv1d(&x, w, None, stride, padding, dilation, 1)
    };
    assert!(conv(&w, 1, PaddingMode::Valid, 1).is_ok());
    assert!(conv(&no_kernel, 1, PaddingMode::Valid, 1).is_err());
    assert!(conv(&w, 1, PaddingMode::Valid, huge).is_err());
    assert!(conv(&w, huge, PaddingMode::Same, 1).is_err());
    assert!(conv(&w, 1, PaddingMode::Custom(huge, 1, 0, 0), 1).is_err());
}

#[test]
fn a_histogram_finds_its_range_at_any_scale() {
    let (client, device) = client();
    let count = |data: &[f64]| {
        let a = Tensor::<Cpu>::from_slice(data, &[data.len()], &device).unwrap();
        client
            .histogram(&a, 2, None)
            .map(|(counts, _)| counts.to_vec::<i64>())
    };
    assert_eq!(count(&[0.0, 1e-20, 2e-20, 3e-20]).unwrap(), [2, 2]);
    assert_eq!(count(&[1e20, 1e20]).unwrap(), [0, 2]);
    assert!(count(&[1.0, f64::INFINITY]).is_err());
}

#[test]
fn integers_are_drawn_from_the_whole_range() {
    let (client, _) = client();
    let drawn = client
        .randint(i64::MIN, i64::MAX, &[256], DType::I64)
        .unwrap()
        .to_vec::<i64>();
    assert!(drawn.iter().any(|&v| v < 0) && drawn.iter().any(|&v| v > 0));
}

#[test]
fn a_right_hand_side_of_three_axes_is_refused() {
    let (client, device) = client();
    let a = Tensor::<Cpu>::from_slice(&[2f32, 0.0, 0.0, 2.0], &[2, 2], &device).unwrap();
    let b = Tensor::<Cpu>::zeros(&[2, 1, 3], DType::F32, &device).unwrap();
    assert!(LinalgOps::solve(&client, &a, &b).is_err());
}

#[cfg(feature = "f16")]
#[test]
fn the_incomplete_beta_takes_half_precision() {
    let (client, device) = client();
    let half = |v| Tensor::<Cpu>::from_slice(&[half::f16::from_f32(v)], &[1], &device).unwrap();
    let out = client.betainc(&half(2.0), &half(2.0), &half(0.5)).unwrap();
    assert_eq!(out.to_vec::<half::f16>()[0].to_f32(), 0.5);
}
