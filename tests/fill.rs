//! `zeros`, `ones`, `full_scalar` and `repeat_interleave` across dtypes and sizes.

use numr::dtype::DType;
use numr::ops::{ShapeOps, TypeConversionOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::tensor::Tensor;

type T = Tensor<CpuRuntime>;

#[test]
fn every_element_takes_the_value() {
    let device = CpuDevice::new();
    // Sizes on both sides of the block the fill repeats.
    for len in [1, 3, 1000, 4096, 4097, 50_001] {
        for (dtype, value) in [
            (DType::F64, 0.1),
            (DType::F32, -1.5),
            (DType::I64, -7.0),
            (DType::I32, 1e9),
            (DType::I16, -300.0),
            (DType::U8, 200.0),
            (DType::Bool, 1.0),
        ] {
            let want = dtype.fill_bytes_impl(value, len);
            let got = T::full_scalar(&[len], dtype, value, &device).unwrap();
            assert_eq!(got.to_bytes().unwrap(), want, "{dtype:?} x {len}");
            let zeros = T::zeros(&[len], dtype, &device).unwrap();
            assert!(zeros.to_bytes().unwrap().iter().all(|byte| *byte == 0));
        }
    }
}

#[test]
fn a_size_that_cannot_be_allocated_is_an_error() {
    let device = CpuDevice::new();
    // The byte count of the second does not fit in `usize`.
    for len in [1 << 58, 1 << 62] {
        assert!(T::zeros(&[len], DType::F32, &device).is_err());
        assert!(T::empty(&[len], DType::F32, &device).is_err());
    }
}

#[test]
fn repeat_interleave_reads_a_view_by_its_layout() {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let data: Vec<i32> = (0..24).collect();
    let t = T::from_slice(&data, &[2, 3, 4], &device).unwrap();
    let view = t.permute(&[2, 0, 1]).unwrap();
    for dim in 0..3 {
        let got = client.repeat_interleave(&view, 3, Some(dim)).unwrap();
        let mut shape = view.shape().to_vec();
        shape[dim as usize] *= 3;
        assert_eq!(got.shape(), shape);
        for copy in 0..shape[dim as usize] {
            let part = got.narrow(dim, copy, 1).unwrap().contiguous().unwrap();
            let want = view.narrow(dim, copy / 3, 1).unwrap().contiguous().unwrap();
            assert_eq!(part.to_vec::<i32>(), want.to_vec::<i32>());
        }
    }
    let all = client.repeat_interleave(&view, 2, None).unwrap();
    assert_eq!(all.shape(), [48]);
    assert!(client.repeat_interleave(&t, usize::MAX, Some(0)).is_err());
    let wide = client.cast(&t, DType::F32).unwrap();
    assert!(client.repeat_interleave(&wide, 1 << 58, Some(0)).is_err());
}

/// A freed WebGPU buffer keeps its bytes, and the next tensor of that size may
/// take it over.
#[cfg(feature = "wgpu")]
#[test]
fn a_reused_webgpu_buffer_is_filled_whole() {
    use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime, is_wgpu_available};
    if !is_wgpu_available() {
        println!("skip: no WebGPU adapter");
        return;
    }
    let device = WgpuDevice::new(0);
    for len in [1, 5, 4096, 4099] {
        for value in [0.0, 1.0, 200.0] {
            drop(Tensor::<WgpuRuntime>::from_slice(&vec![7u8; len], &[len], &device).unwrap());
            let t = Tensor::<WgpuRuntime>::full_scalar(&[len], DType::U8, value, &device).unwrap();
            assert_eq!(t.to_bytes().unwrap(), vec![value as u8; len]);
        }
    }
}
