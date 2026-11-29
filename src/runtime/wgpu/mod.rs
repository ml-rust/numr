//! WebGPU runtime implementation
//!
//! This module provides cross-platform GPU acceleration via WebGPU.
//!
//! # Features
//!
//! - `WgpuDevice` - Represents a WebGPU GPU adapter
//! - `WgpuClient` - Manages device and queue, dispatches operations
//! - `WgpuRuntime` - Implements the generic Runtime trait
//! - `TensorOps` - WebGPU-accelerated tensor operations
//!
//! # Backend Support
//!
//! WebGPU abstracts over multiple GPU APIs:
//! - Vulkan (Linux, Windows, Android)
//! - Metal (macOS, iOS)
//! - DirectX 12 (Windows)
//! - OpenGL (fallback)
//!
//! # Errors and Panics
//!
//! `Runtime::allocate`, `copy_to_device`, and `copy_from_device` return `Result`.
//! `Runtime::default_client` panics when no WebGPU client can be created (or on `wasm32`
//! if `WgpuClient::new_async` was not called first).

mod allocator;
mod cache;
pub(crate) mod client;
mod device;
mod fft;
mod fft_bluestein;
mod linalg;
mod oneshot;
mod ops;
mod polynomial;
mod runtime;
pub(crate) mod shaders;
#[cfg(feature = "sparse")]
mod sparse;
mod special;
mod statistics;

pub use crate::tensor::Tensor;
#[cfg(feature = "wgpu-raw-interop")]
pub use client::get_buffer;
pub use client::{WgpuAllocator, WgpuClient, WgpuRawHandle};
pub use device::{WgpuDevice, WgpuError};
pub use runtime::{
    WgpuRuntime, is_wgpu_available, is_wgpu_available_async, wgpu_device, wgpu_device_id,
};
#[cfg(feature = "wgpu-raw-interop")]
pub use shaders::{LayoutKey, PipelineCache};
