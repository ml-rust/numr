//! The dense kernels of `linalg_dense.wgsl` on a WebGPU device.

use super::super::client::get_buffer;
use super::super::shaders::LayoutKey;
use super::super::{WgpuClient, WgpuRuntime};
use crate::algorithm::linalg::impl_generic::dense::{DenseKernel, DenseKernels};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::RuntimeClient;
use crate::tensor::Tensor;

impl DenseKernels<WgpuRuntime> for WgpuClient {
    fn computes(dtype: DType) -> bool {
        dtype == DType::F32
    }

    fn run_dense(
        &self,
        kernel: DenseKernel,
        work: &Tensor<WgpuRuntime>,
        n: u32,
        m: u32,
    ) -> Result<()> {
        let name = kernel.name();
        let buffer = get_buffer(work.ptr())
            .ok_or_else(|| Error::Internal(format!("{name}: tensor has no GPU buffer")))?;
        let params = self.create_uniform_buffer(name, 8);
        self.write_buffer(&params, &[n, m]);

        let cache = self.pipeline_cache();
        let source = include_str!("../shaders/linalg_dense.wgsl");
        let module = cache.get_or_create_module("linalg_dense", source);
        let layout = cache.get_or_create_layout(LayoutKey {
            num_storage_buffers: 1,
            num_uniform_buffers: 1,
            num_readonly_storage: 0,
        });
        let pipeline = cache.get_or_create_pipeline("linalg_dense", name, &module, &layout);
        let bind_group = cache.create_bind_group(&layout, &[&buffer, &params])?;
        let mut encoder = cache
            .device()
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(name) });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(name),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, Some(&bind_group), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
        self.synchronize();
        Ok(())
    }
}
