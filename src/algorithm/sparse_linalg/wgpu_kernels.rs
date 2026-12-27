//! The kernels of `sparse_linalg.wgsl`, and the steps built from them that the
//! factorizations share.

use std::sync::Arc;

use wgpu::{BufferDescriptor, BufferUsages};

use super::levels::{LevelSchedule, flatten_levels};
use crate::error::{Error, Result};
use crate::runtime::wgpu::client::get_buffer;
use crate::runtime::wgpu::shaders::linear_grid::dispatch_linear;
use crate::runtime::wgpu::shaders::{LayoutKey, create_checked_bind_group};
use crate::runtime::wgpu::{WgpuClient, WgpuRuntime};
use crate::sparse::CscData;
use crate::tensor::Tensor;

/// A compute pipeline with the layout of its buffers
pub(super) struct Kernel {
    name: &'static str,
    pipeline: Arc<wgpu::ComputePipeline>,
    layout: Arc<wgpu::BindGroupLayout>,
}

/// Runs the kernels of `sparse_linalg.wgsl`, each with up to four parameters
pub(super) struct Dispatcher<'a> {
    client: &'a WgpuClient,
    params: wgpu::Buffer,
}

impl<'a> Dispatcher<'a> {
    pub(super) fn new(client: &'a WgpuClient) -> Self {
        let params = client.wgpu_device.create_buffer(&BufferDescriptor {
            label: Some("sparse_linalg_params"),
            size: 16,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self { client, params }
    }

    /// The kernel `name`, which binds `storage` buffers, the first `readonly` of
    /// them only for reading, and then its parameters
    pub(super) fn kernel(&self, name: &'static str, storage: u32, readonly: u32) -> Kernel {
        let cache = &self.client.pipeline_cache;
        let source = include_str!("../../runtime/wgpu/shaders/sparse_linalg.wgsl");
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

    pub(super) fn run(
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
pub(super) fn index_tensor(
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

/// Solves the triangle in the leading `n` rows and columns of `factor` for the
/// vector `x`, in place. `levels` orders its columns.
pub(super) fn solve_triangle(
    gpu: &Dispatcher<'_>,
    factor: &CscData<WgpuRuntime>,
    n: usize,
    levels: fn(usize, &[i64], &[i64]) -> Result<LevelSchedule>,
    unit_diagonal: bool,
    x: &Tensor<WgpuRuntime>,
) -> Result<()> {
    let device = x.device();
    let solve = gpu.kernel("sparse_trsv_csc_level_f32", 5, 4);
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
            &[&level_cols, &col_ptrs, &row_indices, &values, x],
            [level[0] as u32, count, u32::from(unit_diagonal), 0],
            count as usize,
        )?;
    }
    Ok(())
}
