//! The dense kernels of `linalg_dense.cu` on a CUDA device.

use cudarc::driver::PushKernelArg;

use super::super::CudaRuntime;
use super::super::client::CudaClient;
use super::super::kernels::loader::{
    get_kernel_function, get_or_load_module, kernel_names, launch_config,
};
use crate::algorithm::linalg::impl_generic::dense::{DenseKernel, DenseKernels};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::runtime::RuntimeClient;
use crate::tensor::Tensor;

impl DenseKernels<CudaRuntime> for CudaClient {
    fn computes(dtype: DType) -> bool {
        matches!(dtype, DType::F32 | DType::F64)
    }

    fn run_dense(
        &self,
        kernel: DenseKernel,
        work: &Tensor<CudaRuntime>,
        n: u32,
        m: u32,
    ) -> Result<()> {
        let suffix = if work.dtype() == DType::F64 {
            "f64"
        } else {
            "f32"
        };
        let name = format!("{}_{suffix}", kernel.name());
        let module = get_or_load_module(
            self.context(),
            self.device().index,
            kernel_names::LINALG_DENSE_MODULE,
        )?;
        let function = get_kernel_function(&module, &name)?;
        let ptr = work.ptr();
        let mut builder = self.stream().launch_builder(&function);
        builder.arg(&ptr);
        builder.arg(&n);
        builder.arg(&m);
        // SAFETY: `work` holds the layout `kernel` documents, which `Work::run`
        // allocates, and stays alive until the caller has read its status.
        unsafe { builder.launch(launch_config((1, 1, 1), (1, 1, 1), 0)) }
            .map_err(|e| Error::Internal(format!("CUDA {name} kernel launch failed: {e:?}")))?;
        Ok(())
    }
}
