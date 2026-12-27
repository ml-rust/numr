//! CUDA implementation of sparse LU factorization
//!
//! **Static pivoting**: the diagonal is the pivot and rows are never swapped, so
//! the symbolic analysis gives the exact places of the factors beforehand. The
//! structure stays on the host and drives the launches; all arithmetic runs in
//! GPU kernels. For each column of A: scatter it into a dense vector, subtract
//! the columns of L that reach it, then gather its parts of U and L and divide
//! the latter by the pivot.

use crate::algorithm::sparse_linalg::lu::traits::{diagonal_slots, validate_symbolic_pattern};
use crate::algorithm::sparse_linalg::lu::types::{LuFactors, LuOptions, LuSymbolic};
use crate::algorithm::sparse_linalg::traits::validate_square_sparse;
use crate::dtype::{DType, Element};
use crate::error::{Error, Result};
use crate::runtime::cuda::kernels::{
    launch_sparse_axpy_f32, launch_sparse_axpy_f64, launch_sparse_divide_pivot_f32,
    launch_sparse_divide_pivot_f64, launch_sparse_gather_clear_f32, launch_sparse_gather_clear_f64,
    launch_sparse_scatter_f32, launch_sparse_scatter_f64, launch_sparse_shift_pivot_f32,
    launch_sparse_shift_pivot_f64,
};
use crate::runtime::cuda::{CudaClient, CudaRuntime};
use crate::sparse::CscData;
use crate::tensor::Tensor;

/// Indices as an `i32` tensor, the index type of the kernels. Tensors on the GPU
/// cannot be empty, so an empty list becomes a single zero.
fn index_tensor(
    indices: &[i64],
    device: &<CudaRuntime as crate::runtime::Runtime>::Device,
) -> Result<Tensor<CudaRuntime>> {
    let mut narrow = indices
        .iter()
        .map(|&i| {
            i32::try_from(i).map_err(|_| Error::InvalidArgument {
                arg: "matrix",
                reason: format!("index {i} does not fit the 32-bit indices of the kernels"),
            })
        })
        .collect::<Result<Vec<i32>>>()?;
    if narrow.is_empty() {
        narrow.push(0);
    }
    Tensor::from_slice(&narrow, &[narrow.len()], device)
}

/// Sparse LU factorization with full symbolic information (CUDA, static pivoting)
///
/// `symbolic` must hold every place the factors fill in; one that does not is an
/// error. A pivot below `options.pivot_threshold` is replaced by
/// `options.diagonal_shift` when that is positive and is an error otherwise.
pub fn sparse_lu_cuda(
    client: &CudaClient,
    a: &CscData<CudaRuntime>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
) -> Result<LuFactors<CudaRuntime>> {
    match a.values().dtype() {
        DType::F32 => factorize::<f32>(client, a, symbolic, options),
        DType::F64 => factorize::<f64>(client, a, symbolic, options),
        dtype => Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu_cuda",
        }),
    }
}

fn factorize<T: Element>(
    client: &CudaClient,
    a: &CscData<CudaRuntime>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
) -> Result<LuFactors<CudaRuntime>> {
    let n = validate_square_sparse(a.shape)?;
    let dtype = T::DTYPE;
    let double = dtype == DType::F64;

    let col_ptrs: Vec<i64> = a.col_ptrs().to_vec();
    let row_indices: Vec<i64> = a.row_indices().to_vec();
    validate_symbolic_pattern(&col_ptrs, &row_indices, symbolic)?;
    let pivots = diagonal_slots(symbolic)?;

    let device = a.values().device();
    let a_rows = index_tensor(&row_indices, device)?;
    let l_rows = index_tensor(&symbolic.l_row_indices, device)?;
    let u_rows = index_tensor(&symbolic.u_row_indices, device)?;
    let a_values = a.values().contiguous()?;
    let l_values = Tensor::<CudaRuntime>::zeros(&[symbolic.l_nnz().max(1)], dtype, device)?;
    let u_values = Tensor::<CudaRuntime>::zeros(&[symbolic.u_nnz().max(1)], dtype, device)?;
    let work = Tensor::<CudaRuntime>::zeros(&[n.max(1)], dtype, device)?;

    let (context, stream, index) = (&client.context, &client.stream, client.device.index);
    // The kernel for this element type, unless there is nothing for it to do
    macro_rules! launch {
        ($single:ident, $double:ident, $count:expr, $($arg:expr),*) => {
            if $count > 0 {
                // SAFETY: every index was checked against the matrix size and the
                // symbolic analysis, and the tensors outlive the synchronization
                // that `to_vec` performs below.
                unsafe {
                    if double {
                        $double(context, stream, index, $($arg,)* $count)?;
                    } else {
                        $single(context, stream, index, $($arg,)* $count)?;
                    }
                }
            }
        };
    }
    let value = |tensor: &Tensor<CudaRuntime>, slot: usize| {
        tensor.ptr() + (slot * dtype.size_in_bytes()) as u64
    };
    let row = |tensor: &Tensor<CudaRuntime>, slot: usize| {
        tensor.ptr() + (slot * std::mem::size_of::<i32>()) as u64
    };
    // Offset and length of column j
    let column = |ptrs: &[i64], j: usize| (ptrs[j] as usize, (ptrs[j + 1] - ptrs[j]) as i32);
    let shift = options.diagonal_shift;

    for k in 0..n {
        let (at, count) = column(&col_ptrs, k);
        launch!(
            launch_sparse_scatter_f32,
            launch_sparse_scatter_f64,
            count,
            value(&a_values, at),
            row(&a_rows, at),
            work.ptr()
        );

        for &j in &symbolic.reach[k] {
            let (at, count) = column(&symbolic.l_col_ptrs, j);
            launch!(
                launch_sparse_axpy_f32,
                launch_sparse_axpy_f64,
                count,
                value(&work, j),
                value(&l_values, at),
                row(&l_rows, at),
                work.ptr()
            );
        }

        let (at, count) = column(&symbolic.u_col_ptrs, k);
        launch!(
            launch_sparse_gather_clear_f32,
            launch_sparse_gather_clear_f64,
            count,
            work.ptr(),
            row(&u_rows, at),
            value(&u_values, at)
        );
        let pivot = value(&u_values, pivots[k]);
        if shift > 0.0 {
            let threshold = options.pivot_threshold;
            // SAFETY: `pivot` points at the diagonal entry of column k of U
            unsafe {
                if double {
                    launch_sparse_shift_pivot_f64(context, stream, index, pivot, threshold, shift)?;
                } else {
                    let (threshold, shift) = (threshold as f32, shift as f32);
                    launch_sparse_shift_pivot_f32(context, stream, index, pivot, threshold, shift)?;
                }
            }
        }

        let (at, count) = column(&symbolic.l_col_ptrs, k);
        launch!(
            launch_sparse_gather_clear_f32,
            launch_sparse_gather_clear_f64,
            count,
            work.ptr(),
            row(&l_rows, at),
            value(&l_values, at)
        );
        launch!(
            launch_sparse_divide_pivot_f32,
            launch_sparse_divide_pivot_f64,
            count,
            value(&l_values, at),
            pivot
        );
    }
    client
        .stream
        .synchronize()
        .map_err(|e| Error::Internal(format!("CUDA stream synchronization failed: {:?}", e)))?;

    let l_host: Vec<T> = l_values.to_vec();
    let u_host: Vec<T> = u_values.to_vec();
    if options.check_zeros && shift <= 0.0 {
        for (k, &slot) in pivots.iter().enumerate() {
            let pivot = u_host[slot].to_f64();
            if pivot.is_nan() || pivot == 0.0 || pivot.abs() < options.pivot_threshold {
                return Err(Error::Internal(format!(
                    "Zero pivot at column {} (value: {}); rows are not swapped on the GPU",
                    k, pivot
                )));
            }
        }
    }

    Ok(LuFactors {
        l: CscData::from_slices(
            &symbolic.l_col_ptrs,
            &symbolic.l_row_indices,
            &l_host[..symbolic.l_nnz()],
            [n, n],
            device,
        )?,
        u: CscData::from_slices(
            &symbolic.u_col_ptrs,
            &symbolic.u_row_indices,
            &u_host[..symbolic.u_nnz()],
            [n, n],
            device,
        )?,
        row_perm: (0..n).collect(),
        row_perm_inv: (0..n).collect(),
    })
}

/// Sparse LU factorization with simple symbolic structure (CUDA)
///
/// For matrices without pre-computed symbolic structure, falls back to CPU.
pub fn sparse_lu_simple_cuda(
    client: &CudaClient,
    a: &CscData<CudaRuntime>,
    options: &LuOptions,
) -> Result<LuFactors<CudaRuntime>> {
    let n = validate_square_sparse(a.shape)?;
    let dtype = a.values().dtype();

    if dtype != DType::F32 && dtype != DType::F64 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu_simple_cuda",
        });
    }

    // Without symbolic structure, we need to compute it on CPU first
    // Transfer to CPU, compute symbolic + numeric, transfer back
    let col_ptrs: Vec<i64> = a.col_ptrs().to_vec();
    let row_indices: Vec<i64> = a.row_indices().to_vec();
    let values: Vec<f64> = match dtype {
        DType::F32 => a
            .values()
            .to_vec::<f32>()
            .iter()
            .map(|&x| x as f64)
            .collect(),
        DType::F64 => a.values().to_vec(),
        _ => unreachable!(),
    };

    let cpu_device =
        <crate::runtime::cpu::CpuRuntime as crate::runtime::Runtime>::Device::default();
    let cpu_a = CscData::<crate::runtime::cpu::CpuRuntime>::from_slices(
        &col_ptrs,
        &row_indices,
        &values,
        a.shape,
        &cpu_device,
    )?;

    let cpu_factors = crate::algorithm::sparse_linalg::lu::sparse_lu_simple_cpu(&cpu_a, options)?;

    // Transfer results back to GPU
    let device = &client.device;

    let l_col_ptrs: Vec<i64> = cpu_factors.l.col_ptrs().to_vec();
    let l_row_indices: Vec<i64> = cpu_factors.l.row_indices().to_vec();
    let l_values: Vec<f64> = cpu_factors.l.values().to_vec();

    let u_col_ptrs: Vec<i64> = cpu_factors.u.col_ptrs().to_vec();
    let u_row_indices: Vec<i64> = cpu_factors.u.row_indices().to_vec();
    let u_values: Vec<f64> = cpu_factors.u.values().to_vec();

    let (l, u) = match dtype {
        DType::F32 => {
            let l_values_f32: Vec<f32> = l_values.iter().map(|&x| x as f32).collect();
            let u_values_f32: Vec<f32> = u_values.iter().map(|&x| x as f32).collect();

            let l = CscData::<CudaRuntime>::from_slices(
                &l_col_ptrs,
                &l_row_indices,
                &l_values_f32,
                [n, n],
                device,
            )?;
            let u = CscData::<CudaRuntime>::from_slices(
                &u_col_ptrs,
                &u_row_indices,
                &u_values_f32,
                [n, n],
                device,
            )?;
            (l, u)
        }
        DType::F64 => {
            let l = CscData::<CudaRuntime>::from_slices(
                &l_col_ptrs,
                &l_row_indices,
                &l_values,
                [n, n],
                device,
            )?;
            let u = CscData::<CudaRuntime>::from_slices(
                &u_col_ptrs,
                &u_row_indices,
                &u_values,
                [n, n],
                device,
            )?;
            (l, u)
        }
        _ => unreachable!(),
    };

    Ok(LuFactors {
        l,
        u,
        row_perm: cpu_factors.row_perm,
        row_perm_inv: cpu_factors.row_perm_inv,
    })
}

/// Solve Ax = b using precomputed LU factors (CUDA)
///
/// Uses GPU-based level-scheduled triangular solve with CSC format.
/// All computation happens on GPU - only transfer of b at start and x at end.
pub fn sparse_lu_solve_cuda(
    client: &CudaClient,
    factors: &LuFactors<CudaRuntime>,
    b: &Tensor<CudaRuntime>,
) -> Result<Tensor<CudaRuntime>> {
    use crate::algorithm::sparse_linalg::levels::{
        compute_levels_csc_lower, compute_levels_csc_upper, flatten_levels,
    };
    use crate::runtime::cuda::kernels::{
        launch_apply_row_perm_f32, launch_apply_row_perm_f64, launch_find_diag_indices_csc,
        launch_sparse_trsv_csc_lower_level_f32, launch_sparse_trsv_csc_lower_level_f64,
        launch_sparse_trsv_csc_upper_level_f32, launch_sparse_trsv_csc_upper_level_f64,
    };

    let n = factors.row_perm.len();
    let b_shape = b.shape();

    if b_shape.is_empty() || b_shape[0] != n {
        return Err(Error::ShapeMismatch {
            expected: vec![n],
            got: b_shape.to_vec(),
        });
    }

    if b_shape != [n] && b_shape != [n, 1] {
        return Err(Error::NotImplemented {
            feature: "sparse LU solve with several right-hand sides on CUDA",
        });
    }

    let dtype = b.dtype();
    if factors.l.values().dtype() != dtype {
        return Err(Error::DTypeMismatch {
            lhs: factors.l.values().dtype(),
            rhs: dtype,
        });
    }
    if n == 0 {
        return b.contiguous();
    }
    if dtype != DType::F32 && dtype != DType::F64 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu_solve_cuda",
        });
    }

    let device = b.device();
    let l_values = factors.l.values().contiguous()?;
    let u_values = factors.u.values().contiguous()?;
    let context = &client.context;
    let stream = &client.stream;
    let device_index = client.device.index;

    // ==========================================================================
    // STEP 1: Setup - transfer structure to CPU for level scheduling
    // (Structure only, not values - values stay on GPU)
    // ==========================================================================

    let l_col_ptrs: Vec<i64> = factors.l.col_ptrs().to_vec();
    let l_row_indices: Vec<i64> = factors.l.row_indices().to_vec();
    let u_col_ptrs: Vec<i64> = factors.u.col_ptrs().to_vec();
    let u_row_indices: Vec<i64> = factors.u.row_indices().to_vec();

    // Compute level schedules for L and U (CSC format)
    let l_schedule = compute_levels_csc_lower(n, &l_col_ptrs, &l_row_indices)?;
    let u_schedule = compute_levels_csc_upper(n, &u_col_ptrs, &u_row_indices)?;

    let (l_level_ptrs, l_level_cols) = flatten_levels(&l_schedule);
    let (u_level_ptrs, u_level_cols) = flatten_levels(&u_schedule);

    // ==========================================================================
    // STEP 2: Transfer auxiliary data to GPU ONCE
    // ==========================================================================

    // L structure on GPU (col_ptrs, row_indices as i32)
    let l_col_ptrs_i32: Vec<i32> = l_col_ptrs.iter().map(|&x| x as i32).collect();
    let l_col_ptrs_gpu =
        Tensor::<CudaRuntime>::from_slice(&l_col_ptrs_i32, &[l_col_ptrs_i32.len()], device)?;
    let l_row_indices_gpu = index_tensor(&l_row_indices, device)?;

    // U structure on GPU
    let u_col_ptrs_i32: Vec<i32> = u_col_ptrs.iter().map(|&x| x as i32).collect();
    let u_col_ptrs_gpu =
        Tensor::<CudaRuntime>::from_slice(&u_col_ptrs_i32, &[u_col_ptrs_i32.len()], device)?;
    let u_row_indices_gpu = index_tensor(&u_row_indices, device)?;

    // Level schedule data on GPU
    let l_level_cols_gpu =
        Tensor::<CudaRuntime>::from_slice(&l_level_cols, &[l_level_cols.len()], device)?;
    let u_level_cols_gpu =
        Tensor::<CudaRuntime>::from_slice(&u_level_cols, &[u_level_cols.len()], device)?;

    // Row permutation on GPU
    let row_perm_i32: Vec<i32> = factors.row_perm.iter().map(|&x| x as i32).collect();
    let row_perm_gpu =
        Tensor::<CudaRuntime>::from_slice(&row_perm_i32, &[row_perm_i32.len()], device)?;

    // Diagonal pointer arrays for L and U
    let l_diag_ptr_gpu: Tensor<CudaRuntime> =
        Tensor::<CudaRuntime>::zeros(&[n], DType::I32, device)?;
    let u_diag_ptr_gpu: Tensor<CudaRuntime> =
        Tensor::<CudaRuntime>::zeros(&[n], DType::I32, device)?;

    // Find diagonal indices on GPU
    unsafe {
        launch_find_diag_indices_csc(
            context,
            stream,
            device_index,
            l_col_ptrs_gpu.ptr(),
            l_row_indices_gpu.ptr(),
            l_diag_ptr_gpu.ptr(),
            n as i32,
        )?;

        launch_find_diag_indices_csc(
            context,
            stream,
            device_index,
            u_col_ptrs_gpu.ptr(),
            u_row_indices_gpu.ptr(),
            u_diag_ptr_gpu.ptr(),
            n as i32,
        )?;
    }

    // ==========================================================================
    // STEP 3: Working vector (copy of b, will become x)
    // ==========================================================================

    // y = P * b (apply permutation)
    let y_gpu: Tensor<CudaRuntime> = Tensor::<CudaRuntime>::zeros(b_shape, dtype, device)?;
    let b = b.contiguous()?;

    match dtype {
        DType::F32 => unsafe {
            launch_apply_row_perm_f32(
                context,
                stream,
                device_index,
                b.ptr(),
                row_perm_gpu.ptr(),
                y_gpu.ptr(),
                n as i32,
            )?;
        },
        DType::F64 => unsafe {
            launch_apply_row_perm_f64(
                context,
                stream,
                device_index,
                b.ptr(),
                row_perm_gpu.ptr(),
                y_gpu.ptr(),
                n as i32,
            )?;
        },
        _ => unreachable!(),
    }

    // ==========================================================================
    // STEP 4: Forward substitution - L * z = y (in-place on y)
    // Process levels 0 to num_levels-1
    // ==========================================================================

    for level in 0..l_schedule.num_levels {
        let level_start = l_level_ptrs[level] as usize;
        let level_end = l_level_ptrs[level + 1] as usize;
        let level_size = (level_end - level_start) as i32;

        if level_size == 0 {
            continue;
        }

        let level_cols_ptr =
            l_level_cols_gpu.ptr() + (level_start as u64) * std::mem::size_of::<i32>() as u64;

        match dtype {
            DType::F32 => unsafe {
                launch_sparse_trsv_csc_lower_level_f32(
                    context,
                    stream,
                    device_index,
                    level_cols_ptr,
                    level_size,
                    l_col_ptrs_gpu.ptr(),
                    l_row_indices_gpu.ptr(),
                    l_values.ptr(),
                    l_diag_ptr_gpu.ptr(),
                    y_gpu.ptr(),
                    n as i32,
                    true, // L has unit diagonal for LU
                )?;
            },
            DType::F64 => unsafe {
                launch_sparse_trsv_csc_lower_level_f64(
                    context,
                    stream,
                    device_index,
                    level_cols_ptr,
                    level_size,
                    l_col_ptrs_gpu.ptr(),
                    l_row_indices_gpu.ptr(),
                    l_values.ptr(),
                    l_diag_ptr_gpu.ptr(),
                    y_gpu.ptr(),
                    n as i32,
                    true, // L has unit diagonal for LU
                )?;
            },
            _ => unreachable!(),
        }
    }

    // ==========================================================================
    // STEP 5: Backward substitution - U * x = z (in-place on y, now contains z)
    // Process levels 0 to num_levels-1 (upper triangular level schedule)
    // ==========================================================================

    for level in 0..u_schedule.num_levels {
        let level_start = u_level_ptrs[level] as usize;
        let level_end = u_level_ptrs[level + 1] as usize;
        let level_size = (level_end - level_start) as i32;

        if level_size == 0 {
            continue;
        }

        let level_cols_ptr =
            u_level_cols_gpu.ptr() + (level_start as u64) * std::mem::size_of::<i32>() as u64;

        match dtype {
            DType::F32 => unsafe {
                launch_sparse_trsv_csc_upper_level_f32(
                    context,
                    stream,
                    device_index,
                    level_cols_ptr,
                    level_size,
                    u_col_ptrs_gpu.ptr(),
                    u_row_indices_gpu.ptr(),
                    u_values.ptr(),
                    u_diag_ptr_gpu.ptr(),
                    y_gpu.ptr(),
                    n as i32,
                )?;
            },
            DType::F64 => unsafe {
                launch_sparse_trsv_csc_upper_level_f64(
                    context,
                    stream,
                    device_index,
                    level_cols_ptr,
                    level_size,
                    u_col_ptrs_gpu.ptr(),
                    u_row_indices_gpu.ptr(),
                    u_values.ptr(),
                    u_diag_ptr_gpu.ptr(),
                    y_gpu.ptr(),
                    n as i32,
                )?;
            },
            _ => unreachable!(),
        }
    }

    // Synchronize stream
    client
        .stream
        .synchronize()
        .map_err(|e| Error::Internal(format!("CUDA stream synchronization failed: {:?}", e)))?;

    // y_gpu now contains the solution x
    Ok(y_gpu)
}
