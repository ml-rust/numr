//! Sparse primitive operation kernel launchers
//!
//! These are the building blocks for sparse factorization algorithms:
//! scatter, axpy, gather_clear, divide_pivot, clear, apply_row_perm

use cudarc::driver::PushKernelArg;
use cudarc::driver::safe::CudaContext;
use std::sync::Arc;

use super::{
    BLOCK_SIZE, SPARSE_LINALG_MODULE, get_kernel_function, get_or_load_module, grid_size,
    launch_config, launch_error,
};
use crate::error::Result;
use crate::runtime::cuda::GuardedStream;

// ============================================================================
// Scatter Operations
// ============================================================================

/// Scatters values into work vector: `work[row_indices[i]] = values[i]` - f32
///
/// # Safety
///
/// - `values`, `row_indices`, and `work` must be valid device memory pointers on the device
///   associated with `context`.
/// - `values` and `row_indices` must each have at least `nnz` elements.
/// - All values in `row_indices` must be valid indices into `work` (no out-of-bounds access).
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_scatter_f32(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    values: u64,
    row_indices: u64,
    work: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_scatter_f32")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&values);
    builder.arg(&row_indices);
    builder.arg(&work);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_scatter_f32", e))?;
    Ok(())
}

/// Scatters values into work vector: `work[row_indices[i]] = values[i]` - f64
///
/// # Safety
///
/// - `values`, `row_indices`, and `work` must be valid device memory pointers on the device
///   associated with `context`.
/// - `values` and `row_indices` must each have at least `nnz` elements.
/// - All values in `row_indices` must be valid indices into `work` (no out-of-bounds access).
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_scatter_f64(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    values: u64,
    row_indices: u64,
    work: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_scatter_f64")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&values);
    builder.arg(&row_indices);
    builder.arg(&work);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_scatter_f64", e))?;
    Ok(())
}

// ============================================================================
// AXPY Operations
// ============================================================================

/// Computes: `work[row_indices[i]] -= *scale * values[i]` - f32
///
/// # Safety
///
/// - `scale`, `values`, `row_indices`, and `work` must be valid device memory pointers on the device
///   associated with `context`.
/// - `values` and `row_indices` must each have at least `nnz` elements.
/// - All values in `row_indices` must be valid indices into `work` (no out-of-bounds access).
/// - `scale` points to one element, which `row_indices` must not name if it is in `work`.
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_axpy_f32(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    scale: u64,
    values: u64,
    row_indices: u64,
    work: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_axpy_f32")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&scale);
    builder.arg(&values);
    builder.arg(&row_indices);
    builder.arg(&work);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_axpy_f32", e))?;
    Ok(())
}

/// Computes: `work[row_indices[i]] -= *scale * values[i]` - f64
///
/// # Safety
///
/// - `scale`, `values`, `row_indices`, and `work` must be valid device memory pointers on the device
///   associated with `context`.
/// - `values` and `row_indices` must each have at least `nnz` elements.
/// - All values in `row_indices` must be valid indices into `work` (no out-of-bounds access).
/// - `scale` points to one element, which `row_indices` must not name if it is in `work`.
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_axpy_f64(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    scale: u64,
    values: u64,
    row_indices: u64,
    work: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_axpy_f64")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&scale);
    builder.arg(&values);
    builder.arg(&row_indices);
    builder.arg(&work);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_axpy_f64", e))?;
    Ok(())
}

// ============================================================================
// Gather and Clear Operations
// ============================================================================

/// Gathers and clears: `output[i] = work[row_indices[i]]`, then sets `work[row_indices[i]] = 0` - f32
///
/// # Safety
///
/// - `work`, `row_indices`, and `output` must be valid device memory pointers on the device
///   associated with `context`.
/// - `row_indices` and `output` must each have at least `nnz` elements.
/// - All values in `row_indices` must be valid indices into `work` (no out-of-bounds access).
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_gather_clear_f32(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    work: u64,
    row_indices: u64,
    output: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_gather_clear_f32")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&work);
    builder.arg(&row_indices);
    builder.arg(&output);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_gather_clear_f32", e))?;
    Ok(())
}

/// Gathers and clears: `output[i] = work[row_indices[i]]`, then sets `work[row_indices[i]] = 0` - f64
///
/// # Safety
///
/// - `work`, `row_indices`, and `output` must be valid device memory pointers on the device
///   associated with `context`.
/// - `row_indices` and `output` must each have at least `nnz` elements.
/// - All values in `row_indices` must be valid indices into `work` (no out-of-bounds access).
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_gather_clear_f64(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    work: u64,
    row_indices: u64,
    output: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_gather_clear_f64")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&work);
    builder.arg(&row_indices);
    builder.arg(&output);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_gather_clear_f64", e))?;
    Ok(())
}

// ============================================================================
// Divide by Pivot Operations
// ============================================================================

/// Replaces `*pivot` by `shift` with the same sign when it is below `threshold` - f32
///
/// # Safety
///
/// - `pivot` must be a valid device pointer to one element on the device associated with
///   `context`.
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_shift_pivot_f32(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    pivot: u64,
    threshold: f32,
    shift: f32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_shift_pivot_f32")?;
    let cfg = launch_config((1, 1, 1), (1, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&pivot);
    builder.arg(&threshold);
    builder.arg(&shift);
    // SAFETY: `pivot` is a valid device pointer to one element (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_shift_pivot_f32", e))?;
    Ok(())
}

/// Computes: `values[i] /= *pivot` - f32
///
/// # Safety
///
/// - `values` and `pivot` must be valid device memory pointers on the device associated
///   with `context`.
/// - `values` must have at least `nnz` elements, none of which is `pivot`.
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_divide_pivot_f32(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    values: u64,
    pivot: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_divide_pivot_f32")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&values);
    builder.arg(&pivot);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_divide_pivot_f32", e))?;
    Ok(())
}

/// Replaces `*pivot` by `shift` with the same sign when it is below `threshold` - f64
///
/// # Safety
///
/// - `pivot` must be a valid device pointer to one element on the device associated with
///   `context`.
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_shift_pivot_f64(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    pivot: u64,
    threshold: f64,
    shift: f64,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_shift_pivot_f64")?;
    let cfg = launch_config((1, 1, 1), (1, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&pivot);
    builder.arg(&threshold);
    builder.arg(&shift);
    // SAFETY: `pivot` is a valid device pointer to one element (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_shift_pivot_f64", e))?;
    Ok(())
}

/// Computes: `values[i] /= *pivot` - f64
///
/// # Safety
///
/// - `values` and `pivot` must be valid device memory pointers on the device associated
///   with `context`.
/// - `values` must have at least `nnz` elements, none of which is `pivot`.
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_sparse_divide_pivot_f64(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    values: u64,
    pivot: u64,
    nnz: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "sparse_divide_pivot_f64")?;
    let cfg = launch_config((grid_size(nnz as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&values);
    builder.arg(&pivot);
    builder.arg(&nnz);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("sparse_divide_pivot_f64", e))?;
    Ok(())
}

// ============================================================================
// Row Permutation Operations
// ============================================================================

/// Applies row permutation: `y[i] = b[perm[i]]` - f32
///
/// # Safety
///
/// - `b`, `perm`, and `y` must be valid device memory pointers on the device associated
///   with `context`.
/// - `b`, `perm`, and `y` must each have at least `n` elements.
/// - All values in `perm` must be valid indices into `b` (no out-of-bounds access).
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_apply_row_perm_f32(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    b: u64,
    perm: u64,
    y: u64,
    n: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "apply_row_perm_f32")?;
    let cfg = launch_config((grid_size(n as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&b);
    builder.arg(&perm);
    builder.arg(&y);
    builder.arg(&n);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("apply_row_perm_f32", e))?;
    Ok(())
}

/// Applies row permutation: `y[i] = b[perm[i]]` - f64
///
/// # Safety
///
/// - `b`, `perm`, and `y` must be valid device memory pointers on the device associated
///   with `context`.
/// - `b`, `perm`, and `y` must each have at least `n` elements.
/// - All values in `perm` must be valid indices into `b` (no out-of-bounds access).
/// - The stream must be from the same context and must not be destroyed while the kernel runs.
pub unsafe fn launch_apply_row_perm_f64(
    context: &Arc<CudaContext>,
    stream: &GuardedStream,
    device_index: usize,
    b: u64,
    perm: u64,
    y: u64,
    n: i32,
) -> Result<()> {
    let module = get_or_load_module(context, device_index, SPARSE_LINALG_MODULE)?;
    let func = get_kernel_function(&module, "apply_row_perm_f64")?;
    let cfg = launch_config((grid_size(n as u32), 1, 1), (BLOCK_SIZE, 1, 1), 0);

    let mut builder = stream.launch_builder(&func);
    builder.arg(&b);
    builder.arg(&perm);
    builder.arg(&y);
    builder.arg(&n);
    // SAFETY: All pointers are valid device pointers with correct sizes (ensured by caller)
    unsafe { builder.launch(cfg) }.map_err(|e| launch_error("apply_row_perm_f64", e))?;
    Ok(())
}
