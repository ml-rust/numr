//! CUDA implementation of convolution operations.

use super::conv_fused_native::conv2d_native;
use super::conv_transpose1d_gemm::{conv_transpose1d_gemm, use_conv_transpose1d_gemm};
use super::conv_transpose1d_gemm_first::{
    conv_transpose1d_gemm_first, gemm_first_row_col_elements, use_conv_transpose1d_gemm_first,
};
use super::conv1d_im2col::{
    conv1d_im2col, conv1d_pointwise_gemm, use_conv1d_im2col, use_conv1d_pointwise_gemm,
};
use super::conv2d_im2col::{conv2d_im2col, use_conv2d_im2col};
use crate::dtype::DType;
use crate::error::Result;
use crate::ops::conv_common::{validate_conv1d, validate_conv2d, validate_depthwise_conv2d};
use crate::ops::conv_transpose_common::validate_conv_transpose1d;
use crate::ops::{ConvOps, PaddingMode, TypeConversionOps};
use crate::runtime::cuda::kernels::{
    launch_conv_transpose1d, launch_conv1d, launch_conv2d, launch_depthwise_conv2d,
};
use crate::runtime::cuda::{CudaClient, CudaRuntime};
use crate::runtime::ensure_contiguous;
use crate::tensor::Tensor;

impl ConvOps<CudaRuntime> for CudaClient {
    fn conv1d(
        &self,
        input: &Tensor<CudaRuntime>,
        weight: &Tensor<CudaRuntime>,
        bias: Option<&Tensor<CudaRuntime>>,
        stride: usize,
        padding: PaddingMode,
        dilation: usize,
        groups: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        let dtype = input.dtype();

        // Validate all inputs and get computed parameters
        let params = validate_conv1d(
            input.shape(),
            weight.shape(),
            bias.map(|b| b.shape()),
            stride,
            padding,
            dilation,
            groups,
            dtype,
            weight.dtype(),
            bias.map(|b| b.dtype()),
        )?;

        // Handle empty output
        if params.output_length == 0 || params.batch == 0 {
            return Ok(Tensor::<CudaRuntime>::empty(
                &[params.batch, params.c_out, params.output_length],
                dtype,
                &self.device,
            )?);
        }

        // Ensure contiguous
        let input = ensure_contiguous(input)?;
        let weight = ensure_contiguous(weight)?;
        let bias = bias.map(ensure_contiguous).transpose()?;

        // A pointwise convolution is one GEMM over the input as it lies.
        // Well-shaped convolutions run as im2col + GEMM; the direct kernel
        // below stays the path for every other shape.
        if use_conv1d_pointwise_gemm(&params) {
            return conv1d_pointwise_gemm(self, &input, &weight, bias.as_ref(), &params);
        }
        if use_conv1d_im2col(&params, dtype) {
            return conv1d_im2col(self, &input, &weight, bias.as_ref(), &params);
        }

        // Allocate output
        let output = Tensor::<CudaRuntime>::empty(
            &[params.batch, params.c_out, params.output_length],
            dtype,
            &self.device,
        )?;

        // Get device pointers
        let input_ptr = input.ptr();
        let weight_ptr = weight.ptr();
        let bias_ptr = bias.as_ref().map(|b| b.ptr());
        let output_ptr = output.ptr();

        // Launch CUDA kernel
        unsafe {
            launch_conv1d(
                &self.context,
                &self.stream,
                self.device.index,
                dtype,
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                params.batch,
                params.c_in,
                params.length,
                params.c_out,
                params.kernel_size,
                params.output_length,
                params.stride,
                params.pad_left, // Use pad_left as padding (symmetric)
                params.dilation,
                params.groups,
            )?;
        }

        Ok(output)
    }

    fn conv_transpose1d(
        &self,
        input: &Tensor<CudaRuntime>,
        weight: &Tensor<CudaRuntime>,
        bias: Option<&Tensor<CudaRuntime>>,
        stride: usize,
        padding: PaddingMode,
        output_padding: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        let dtype = input.dtype();

        let params = validate_conv_transpose1d(
            input.shape(),
            weight.shape(),
            bias.map(|b| b.shape()),
            stride,
            padding,
            output_padding,
            dilation,
            groups,
            dtype,
            weight.dtype(),
            bias.map(|b| b.dtype()),
        )?;

        if params.output_length == 0 || params.batch == 0 {
            return Ok(Tensor::<CudaRuntime>::empty(
                &[params.batch, params.c_out, params.output_length],
                dtype,
                &self.device,
            )?);
        }

        let input = ensure_contiguous(input)?;
        let weight = ensure_contiguous(weight)?;
        let bias = bias.map(ensure_contiguous).transpose()?;

        // Well-shaped transposed convolutions run through a GEMM. Two
        // formulations do the same multiply-accumulates and differ only in
        // the column buffer they hold: GEMM-first sizes it by the input
        // length, gather-first by the output length. When both qualify the
        // smaller total buffer wins, gather-first counted unchunked so the
        // comparison stays about traffic, not about its chunk budget.
        // GEMM-first admits every float dtype, so gather-first wins only
        // when its buffer is the smaller one. Gather-first chunks its
        // output, so a long output never sends a deep contraction to the
        // direct kernel; the direct kernel below stays the path for every
        // shape neither GEMM gate admits.
        //
        // Both sides are counted for ONE batch row. The batch scales them
        // equally, so it cannot change which is smaller, and leaving it out
        // keeps the choice — and so a row's bits — independent of how many
        // rows share the launch even where the batched product would
        // overflow.
        let gemm_first = use_conv_transpose1d_gemm_first(&params, dtype);
        let gather_first = use_conv_transpose1d_gemm(&params, dtype);
        if gemm_first {
            let gather_col = params
                .c_in
                .checked_mul(params.kernel_size)
                .and_then(|v| v.checked_mul(params.output_length));
            let smaller = match (gemm_first_row_col_elements(&params), gather_col) {
                (Some(first), Some(gather)) => first <= gather,
                (Some(_), None) => true,
                (None, _) => false,
            };
            if !gather_first || smaller {
                return conv_transpose1d_gemm_first(self, &input, &weight, bias.as_ref(), &params);
            }
        }
        if gather_first {
            return conv_transpose1d_gemm(self, &input, &weight, bias.as_ref(), &params);
        }

        let output = Tensor::<CudaRuntime>::empty(
            &[params.batch, params.c_out, params.output_length],
            dtype,
            &self.device,
        )?;

        let input_ptr = input.ptr();
        let weight_ptr = weight.ptr();
        let bias_ptr = bias.as_ref().map(|b| b.ptr());
        let output_ptr = output.ptr();

        unsafe {
            launch_conv_transpose1d(
                &self.context,
                &self.stream,
                self.device.index,
                dtype,
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                params.batch,
                params.c_in,
                params.length,
                params.c_out,
                params.kernel_size,
                params.output_length,
                params.stride,
                params.pad_left,
                params.dilation,
                params.groups,
            )?;
        }

        Ok(output)
    }

    fn conv2d(
        &self,
        input: &Tensor<CudaRuntime>,
        weight: &Tensor<CudaRuntime>,
        bias: Option<&Tensor<CudaRuntime>>,
        stride: (usize, usize),
        padding: PaddingMode,
        dilation: (usize, usize),
        groups: usize,
    ) -> Result<Tensor<CudaRuntime>> {
        let dtype = input.dtype();

        // Validate all inputs and get computed parameters
        let params = validate_conv2d(
            input.shape(),
            weight.shape(),
            bias.map(|b| b.shape()),
            stride,
            padding,
            dilation,
            groups,
            dtype,
            weight.dtype(),
            bias.map(|b| b.dtype()),
        )?;

        // Handle empty output
        if params.output_h == 0 || params.output_w == 0 || params.batch == 0 {
            return Ok(Tensor::<CudaRuntime>::empty(
                &[params.batch, params.c_out, params.output_h, params.output_w],
                dtype,
                &self.device,
            )?);
        }

        // F16 and BF16 run the implicit-GEMM tensor-core kernel when it
        // takes the shape. It reads strided views as they are.
        if let Some(out) = conv2d_native(self, &params, input, weight, bias)? {
            return Ok(out);
        }

        // Ensure contiguous
        let input = ensure_contiguous(input)?;
        let weight = ensure_contiguous(weight)?;
        let bias = bias.map(ensure_contiguous).transpose()?;

        // Every other well-shaped convolution runs as im2col + GEMM; the
        // direct kernel below stays the path for every other shape.
        if use_conv2d_im2col(&params, dtype) {
            // This path adds the bias to the rounded product. In F32 a half
            // result still rounds once, like the native and direct kernels.
            let half = matches!(dtype, DType::F16 | DType::BF16);
            if let Some(bias) = bias.as_ref().filter(|_| half) {
                let wide = |t| self.cast(t, DType::F32);
                let (input, weight, bias) = (wide(&input)?, wide(&weight)?, wide(bias)?);
                let out = conv2d_im2col(self, &input, &weight, Some(&bias), &params)?;
                return self.cast(&out, dtype);
            }
            return conv2d_im2col(self, &input, &weight, bias.as_ref(), &params);
        }

        // Allocate output
        let output = Tensor::<CudaRuntime>::empty(
            &[params.batch, params.c_out, params.output_h, params.output_w],
            dtype,
            &self.device,
        )?;

        // Get device pointers
        let input_ptr = input.ptr();
        let weight_ptr = weight.ptr();
        let bias_ptr = bias.as_ref().map(|b| b.ptr());
        let output_ptr = output.ptr();

        // Launch CUDA kernel
        unsafe {
            launch_conv2d(
                &self.context,
                &self.stream,
                self.device.index,
                dtype,
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                params.batch,
                params.c_in,
                params.height,
                params.width,
                params.c_out,
                params.kernel_h,
                params.kernel_w,
                params.output_h,
                params.output_w,
                params.stride_h,
                params.stride_w,
                params.pad_top,  // Use pad_top as pad_h (symmetric)
                params.pad_left, // Use pad_left as pad_w (symmetric)
                params.dilation_h,
                params.dilation_w,
                params.groups,
            )?;
        }

        Ok(output)
    }

    fn depthwise_conv2d(
        &self,
        input: &Tensor<CudaRuntime>,
        weight: &Tensor<CudaRuntime>,
        bias: Option<&Tensor<CudaRuntime>>,
        stride: (usize, usize),
        padding: PaddingMode,
        dilation: (usize, usize),
    ) -> Result<Tensor<CudaRuntime>> {
        let dtype = input.dtype();

        // Validate all inputs and get computed parameters
        let params = validate_depthwise_conv2d(
            input.shape(),
            weight.shape(),
            bias.map(|b| b.shape()),
            stride,
            padding,
            dilation,
            dtype,
            weight.dtype(),
            bias.map(|b| b.dtype()),
        )?;

        // Handle empty output
        if params.output_h == 0 || params.output_w == 0 || params.batch == 0 {
            return Ok(Tensor::<CudaRuntime>::empty(
                &[params.batch, params.c_out, params.output_h, params.output_w],
                dtype,
                &self.device,
            )?);
        }

        // Ensure contiguous
        let input = ensure_contiguous(input)?;
        let weight = ensure_contiguous(weight)?;
        let bias = bias.map(ensure_contiguous).transpose()?;

        // Allocate output
        let output = Tensor::<CudaRuntime>::empty(
            &[params.batch, params.c_out, params.output_h, params.output_w],
            dtype,
            &self.device,
        )?;

        // Get device pointers
        let input_ptr = input.ptr();
        let weight_ptr = weight.ptr();
        let bias_ptr = bias.as_ref().map(|b| b.ptr());
        let output_ptr = output.ptr();

        // Launch CUDA kernel
        unsafe {
            launch_depthwise_conv2d(
                &self.context,
                &self.stream,
                self.device.index,
                dtype,
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                params.batch,
                params.c_in, // channels = c_in for depthwise
                params.height,
                params.width,
                params.kernel_h,
                params.kernel_w,
                params.output_h,
                params.output_w,
                params.stride_h,
                params.stride_w,
                params.pad_top,
                params.pad_left,
                params.dilation_h,
                params.dilation_w,
            )?;
        }

        Ok(output)
    }
}
