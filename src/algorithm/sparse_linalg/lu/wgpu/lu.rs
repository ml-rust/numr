//! WebGPU implementation of sparse LU factorization
//!
//! **Static pivoting**: the diagonal is the pivot and rows are never swapped, so
//! the symbolic analysis gives the exact places of the factors beforehand. The
//! structure stays on the host and drives the dispatches; all arithmetic runs in
//! WGSL kernels. For each column of A: scatter it into a dense vector, subtract
//! the columns of L that reach it, then gather its parts of U and L and divide
//! the latter by the pivot.

use std::sync::Arc;

use wgpu::{BufferDescriptor, BufferUsages};

use crate::algorithm::sparse_linalg::levels::{
    LevelSchedule, compute_levels_csc_lower, compute_levels_csc_upper, flatten_levels,
};
use crate::algorithm::sparse_linalg::lu::traits::{diagonal_slots, validate_symbolic_pattern};
use crate::algorithm::sparse_linalg::lu::types::{LuFactors, LuOptions, LuSymbolic};
use crate::algorithm::sparse_linalg::traits::validate_square_sparse;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::wgpu::client::get_buffer;
use crate::runtime::wgpu::shaders::linear_grid::dispatch_linear;
use crate::runtime::wgpu::shaders::{LayoutKey, create_checked_bind_group};
use crate::runtime::wgpu::{WgpuClient, WgpuRuntime};
use crate::sparse::CscData;
use crate::tensor::Tensor;

/// A compute pipeline with the layout of its buffers
struct Kernel {
    name: &'static str,
    pipeline: Arc<wgpu::ComputePipeline>,
    layout: Arc<wgpu::BindGroupLayout>,
}

/// Runs the kernels of `sparse_linalg.wgsl`, each with up to four parameters
struct Dispatcher<'a> {
    client: &'a WgpuClient,
    params: wgpu::Buffer,
}

impl<'a> Dispatcher<'a> {
    fn new(client: &'a WgpuClient) -> Self {
        let params = client.wgpu_device.create_buffer(&BufferDescriptor {
            label: Some("sparse_lu_params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { client, params }
    }

    /// The kernel `name`, which binds `storage` buffers, the first `readonly` of
    /// them only for reading, and then its parameters
    fn kernel(&self, name: &'static str, storage: u32, readonly: u32) -> Kernel {
        let cache = &self.client.pipeline_cache;
        let source = include_str!("../../../../runtime/wgpu/shaders/sparse_linalg.wgsl");
        let module = cache.get_or_create_module_from_source(name, source);
        let layout = cache.get_or_create_layout(LayoutKey {
            num_storage_buffers: storage,
            num_uniform_buffers: 1,
            num_readonly_storage: readonly,
        });
        let pipeline = cache.get_or_create_dynamic_pipeline(name, name, &module, &layout);
        Kernel {
            name,
            pipeline,
            layout,
        }
    }

    fn run(
        &self,
        kernel: &Kernel,
        tensors: &[&Tensor<WgpuRuntime>],
        params: [u32; 4],
        threads: usize,
    ) -> Result<()> {
        if threads == 0 {
            return Ok(());
        }
        let buffers = tensors
            .iter()
            .map(|tensor| {
                get_buffer(tensor.ptr()).ok_or_else(|| {
                    Error::Internal(format!("{}: tensor has no GPU buffer", kernel.name))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .map(|buffer| buffer.as_entire_binding())
            .chain([self.params.as_entire_binding()])
            .zip(0..)
            .map(|(resource, binding)| wgpu::BindGroupEntry { binding, resource })
            .collect();

        let device = &self.client.wgpu_device;
        let queue = &self.client.queue;
        let bind_group = create_checked_bind_group(
            device,
            &wgpu::BindGroupDescriptor {
                label: Some(kernel.name),
                layout: &kernel.layout,
                entries: &entries,
            },
        )?;
        queue.write_buffer(&self.params, 0, bytemuck::cast_slice(&params));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some(kernel.name),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(kernel.name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&kernel.pipeline);
            pass.set_bind_group(0, Some(&bind_group), &[]);
            dispatch_linear(&mut pass, threads);
        }
        queue.submit(std::iter::once(encoder.finish()));
        Ok(())
    }
}

/// Offsets or indices as an `i32` tensor, the index type of WGSL. Buffers cannot
/// be empty, so an empty list becomes a single zero.
fn index_tensor(
    indices: impl ExactSizeIterator<Item = i64>,
    device: &<WgpuRuntime as crate::runtime::Runtime>::Device,
) -> Result<Tensor<WgpuRuntime>> {
    let mut narrow = indices
        .map(|i| {
            i32::try_from(i).map_err(|_| Error::InvalidArgument {
                arg: "matrix",
                reason: format!("index {i} does not fit the 32-bit indices of WebGPU"),
            })
        })
        .collect::<Result<Vec<i32>>>()?;
    if narrow.is_empty() {
        narrow.push(0);
    }
    Tensor::from_slice(&narrow, &[narrow.len()], device)
}

/// Sparse LU factorization with full symbolic information (WebGPU, static pivoting)
///
/// `symbolic` must hold every place the factors fill in; one that does not is an
/// error. A pivot below `options.pivot_threshold` is replaced by
/// `options.diagonal_shift` when that is positive and is an error otherwise.
pub fn sparse_lu_wgpu(
    client: &WgpuClient,
    a: &CscData<WgpuRuntime>,
    symbolic: &LuSymbolic,
    options: &LuOptions,
) -> Result<LuFactors<WgpuRuntime>> {
    let n = validate_square_sparse(a.shape)?;
    let dtype = a.values().dtype();
    if dtype != DType::F32 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu_wgpu",
        });
    }

    let col_ptrs: Vec<i64> = a.col_ptrs().to_vec();
    let row_indices: Vec<i64> = a.row_indices().to_vec();
    validate_symbolic_pattern(&col_ptrs, &row_indices, symbolic)?;
    let pivots = diagonal_slots(symbolic)?;

    let device = a.values().device();
    let a_rows = index_tensor(row_indices.iter().copied(), device)?;
    let l_rows = index_tensor(symbolic.l_row_indices.iter().copied(), device)?;
    let u_rows = index_tensor(symbolic.u_row_indices.iter().copied(), device)?;
    let a_values = a.values().contiguous()?;
    let l_values = Tensor::<WgpuRuntime>::zeros(&[symbolic.l_nnz().max(1)], dtype, device)?;
    let u_values = Tensor::<WgpuRuntime>::zeros(&[symbolic.u_nnz().max(1)], dtype, device)?;
    let work = Tensor::<WgpuRuntime>::zeros(&[n.max(1)], dtype, device)?;

    let gpu = Dispatcher::new(client);
    let scatter = gpu.kernel("sparse_scatter_offset_f32", 3, 2);
    let axpy = gpu.kernel("sparse_axpy_offset_f32", 3, 2);
    let gather = gpu.kernel("sparse_gather_clear_offset_f32", 3, 1);
    let shift_pivot = gpu.kernel("sparse_shift_pivot_f32", 1, 0);
    let divide = gpu.kernel("sparse_divide_pivot_offset_f32", 2, 1);

    // Offset and length of column j
    let column = |ptrs: &[i64], j: usize| (ptrs[j] as u32, (ptrs[j + 1] - ptrs[j]) as u32);
    let threshold = options.pivot_threshold as f32;
    let shift = options.diagonal_shift as f32;

    for k in 0..n {
        let (offset, count) = column(&col_ptrs, k);
        let params = [offset, count, 0, 0];
        gpu.run(
            &scatter,
            &[&a_values, &a_rows, &work],
            params,
            count as usize,
        )?;

        for &j in &symbolic.reach[k] {
            let (offset, count) = column(&symbolic.l_col_ptrs, j);
            let params = [offset, count, j as u32, 0];
            gpu.run(&axpy, &[&l_values, &l_rows, &work], params, count as usize)?;
        }

        let (offset, count) = column(&symbolic.u_col_ptrs, k);
        let params = [offset, count, 0, 0];
        gpu.run(
            &gather,
            &[&u_rows, &work, &u_values],
            params,
            count as usize,
        )?;
        let pivot = pivots[k] as u32;
        if shift > 0.0 {
            let params = [pivot, threshold.to_bits(), shift.to_bits(), 0];
            gpu.run(&shift_pivot, &[&u_values], params, 1)?;
        }

        let (offset, count) = column(&symbolic.l_col_ptrs, k);
        let params = [offset, count, 0, 0];
        gpu.run(
            &gather,
            &[&l_rows, &work, &l_values],
            params,
            count as usize,
        )?;
        let params = [offset, count, pivot, 0];
        gpu.run(&divide, &[&u_values, &l_values], params, count as usize)?;
    }

    let l_host: Vec<f32> = l_values.to_vec();
    let u_host: Vec<f32> = u_values.to_vec();
    if options.check_zeros {
        let small = |&slot: &usize| {
            let pivot = u_host[slot];
            pivot.is_nan() || pivot == 0.0 || pivot.abs() < threshold
        };
        if let Some(k) = pivots.iter().position(|slot| shift <= 0.0 && small(slot)) {
            return Err(Error::Internal(format!(
                "Zero pivot at column {} (value: {}); rows are not swapped on the GPU",
                k, u_host[pivots[k]]
            )));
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

/// Sparse LU factorization with simple symbolic structure (WebGPU)
///
/// For matrices without pre-computed symbolic structure, falls back to CPU.
pub fn sparse_lu_simple_wgpu(
    client: &WgpuClient,
    a: &CscData<WgpuRuntime>,
    options: &LuOptions,
) -> Result<LuFactors<WgpuRuntime>> {
    let n = validate_square_sparse(a.shape)?;
    let dtype = a.values().dtype();

    if dtype != DType::F32 {
        return Err(Error::UnsupportedDType {
            dtype,
            op: "sparse_lu_simple_wgpu",
        });
    }

    // Without symbolic structure, we need to compute it on CPU first
    let col_ptrs: Vec<i64> = a.col_ptrs().to_vec();
    let row_indices: Vec<i64> = a.row_indices().to_vec();
    let values_f32: Vec<f32> = a.values().to_vec();
    let values: Vec<f64> = values_f32.iter().map(|&x| x as f64).collect();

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

    // Transfer results back
    let device = &client.device_id;

    let l_col_ptrs: Vec<i64> = cpu_factors.l.col_ptrs().to_vec();
    let l_row_indices: Vec<i64> = cpu_factors.l.row_indices().to_vec();
    let l_values_f64: Vec<f64> = cpu_factors.l.values().to_vec();
    let l_values: Vec<f32> = l_values_f64.iter().map(|&x| x as f32).collect();

    let u_col_ptrs: Vec<i64> = cpu_factors.u.col_ptrs().to_vec();
    let u_row_indices: Vec<i64> = cpu_factors.u.row_indices().to_vec();
    let u_values_f64: Vec<f64> = cpu_factors.u.values().to_vec();
    let u_values: Vec<f32> = u_values_f64.iter().map(|&x| x as f32).collect();

    let l = CscData::<WgpuRuntime>::from_slices(
        &l_col_ptrs,
        &l_row_indices,
        &l_values,
        [n, n],
        device,
    )?;
    let u = CscData::<WgpuRuntime>::from_slices(
        &u_col_ptrs,
        &u_row_indices,
        &u_values,
        [n, n],
        device,
    )?;

    Ok(LuFactors {
        l,
        u,
        row_perm: cpu_factors.row_perm,
        row_perm_inv: cpu_factors.row_perm_inv,
    })
}

/// Solve Ax = b using precomputed LU factors (WebGPU)
///
/// Uses level-scheduled triangular solves: the levels are found on the host from
/// the structure of the factors, and the arithmetic runs on the GPU.
pub fn sparse_lu_solve_wgpu(
    client: &WgpuClient,
    factors: &LuFactors<WgpuRuntime>,
    b: &Tensor<WgpuRuntime>,
) -> Result<Tensor<WgpuRuntime>> {
    let n = factors.row_perm.len();
    if b.shape() != [n] && b.shape() != [n, 1] {
        return Err(match b.shape() {
            [rows, _] if *rows == n => Error::NotImplemented {
                feature: "sparse LU solve with several right-hand sides on WebGPU",
            },
            other => Error::ShapeMismatch {
                expected: vec![n],
                got: other.to_vec(),
            },
        });
    }
    for dtype in [b.dtype(), factors.l.values().dtype()] {
        if dtype != DType::F32 {
            return Err(Error::UnsupportedDType {
                dtype,
                op: "sparse_lu_solve_wgpu",
            });
        }
    }
    if n == 0 {
        return b.contiguous();
    }

    let device = b.device();
    let gpu = Dispatcher::new(client);
    let permute = gpu.kernel("apply_row_perm_f32", 3, 2);
    let solve = gpu.kernel("sparse_trsv_csc_level_f32", 5, 4);

    let order = index_tensor(factors.row_perm.iter().map(|&row| row as i64), device)?;
    let x = Tensor::<WgpuRuntime>::zeros(b.shape(), DType::F32, device)?;
    let b = b.contiguous()?;
    gpu.run(&permute, &[&b, &order, &x], [n as u32, 0, 0, 0], n)?;

    let triangle = |factor: &CscData<WgpuRuntime>,
                    levels: fn(usize, &[i64], &[i64]) -> Result<LevelSchedule>,
                    unit_diagonal: bool|
     -> Result<()> {
        let col_ptrs: Vec<i64> = factor.col_ptrs().to_vec();
        let row_indices: Vec<i64> = factor.row_indices().to_vec();
        if row_indices.is_empty() {
            return Ok(()); // L of a diagonal matrix
        }
        let (level_ptrs, level_cols) = flatten_levels(&levels(n, &col_ptrs, &row_indices)?);
        let level_cols = Tensor::<WgpuRuntime>::from_slice(&level_cols, &[n], device)?;
        let col_ptrs = index_tensor(col_ptrs.into_iter(), device)?;
        let row_indices = index_tensor(row_indices.into_iter(), device)?;
        let values = factor.values().contiguous()?;
        for level in level_ptrs.windows(2) {
            let count = (level[1] - level[0]) as u32;
            gpu.run(
                &solve,
                &[&level_cols, &col_ptrs, &row_indices, &values, &x],
                [level[0] as u32, count, u32::from(unit_diagonal), 0],
                count as usize,
            )?;
        }
        Ok(())
    };
    triangle(&factors.l, compute_levels_csc_lower, true)?;
    triangle(&factors.u, compute_levels_csc_upper, false)?;
    Ok(x)
}
