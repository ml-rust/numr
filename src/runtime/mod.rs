//! Runtime backends for tensor computation
//!
//! This module defines the `Runtime` trait and provides implementations
//! for different compute backends (CPU, CUDA, WebGPU).
//!
//! # Architecture
//!
//! ```text
//! Runtime (backend identity)
//! ├── Device (identifies a specific GPU/CPU)
//! ├── Client (dispatches operations, owns stream/queue)
//! ├── Allocator (memory management with freeze support)
//! └── RawHandle (escape hatch for custom kernels)
//! ```

mod captured_graph;
pub(crate) mod common;
mod communicator;
pub mod traits;

pub mod cpu;

#[cfg(feature = "cuda")]
pub mod cuda;

#[cfg(feature = "wgpu")]
pub mod wgpu;

// Common re-exports
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) use common::AllocGuard;
pub(crate) use common::DefaultAllocator;
#[cfg(any(feature = "cuda", feature = "wgpu"))]
pub(crate) use common::compute_contiguous_strides;
pub(crate) use common::host_vec;
pub use common::{AllocationStats, Allocator, Graph, NoOpGraph, TrackingAllocator};
pub(crate) use common::{
    CopyIntoPlan, cap_ipow_exponent, compute_broadcast_shape, ensure_contiguous, last_extent,
    normalize_dim, pow_scalar_output_dtype, row_layout, validate_arange, validate_binary_dtypes,
    validate_copy_into, validate_eye, validate_host_write, validate_rand_into,
};

// Communicator re-exports
#[cfg(feature = "distributed-gpu")]
pub use communicator::HierarchicalCommunicator;
#[cfg(feature = "distributed")]
pub use communicator::NexarNetCommunicator;
pub use communicator::{
    AbortOnPanic, Communicator, CommunicatorGroup, LocalCommunicator, NoOpCommunicator,
    ParallelDim, ReduceOp, StreamSyncOps,
};
#[cfg(feature = "nccl")]
pub use cuda::{NCCL_ID_BYTES, NcclCommunicator, NcclId};

// CapturedGraph re-export
pub use captured_graph::CapturedGraph;

// Trait re-exports
pub use traits::{
    Device, DeviceArch, DeviceCaps, DeviceProfile, FloatArithmeticContract, FusedMulAddContract,
    Runtime, RuntimeClient, SquareRootContract,
};
