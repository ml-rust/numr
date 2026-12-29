# Changelog

All notable changes to numr will be documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
numr uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

The 0.7.0 entry covers everything up to and including 0.7.0. Tags `v0.1.0`
through `v0.6.1` predate this file and are folded into it rather than
reconstructed, so nothing in that entry is stated as a delta against an earlier
version. Every later entry is a delta against the one below it.

---

## [3.0.0] - 2026-12-28

### Breaking

- Distributed communicator constructors that accept raw network handles now require enabling the new interop feature, keeping the default distributed API free of unstable external dependency types.
- Public solver and factorization option structs are now marked non-exhaustive, so callers must construct them from their defaults and assign fields instead of using struct literals.
- The unary operation trait adds a finiteness predicate method that returns unsigned bytes on CPU and CUDA and unsigned 32-bit integers on WebGPU, so custom trait implementations must add it.
- Complex reciprocal and reciprocal square root at zero now return not-a-number for both components on all three backends to align CUDA with CPU and WebGPU.
- Range generation, linear spacing, and minimum, maximum, any, and all reductions on the CPU now refuse complex tensors with an unsupported dtype error instead of discarding imaginary parts.
- Internal helper enums and low-level kernel re-exports are no longer part of the public API.

### Added

- Tensors now provide a zero-copy diagonal view method supporting positive and negative offsets, rectangular matrices, and batched higher-dimensional tensors.
- Unary operations now include a finiteness predicate across CPU, CUDA, and WebGPU, with fast constant fills for integer inputs on the CPU.

### Changed

- Distributed backends now require version 0.3 of the underlying networking and collective crates.
- Scatter documentation now states that duplicate-index write ordering is unspecified on parallel GPU backends.
- Continuous integration now runs semantic versioning checks with the distributed feature enabled and on release tags.

### Fixed

- Complex division, reciprocal, magnitude, and square root now scale large inputs across CPU, CUDA, and WebGPU to avoid intermediate overflow and underflow.
- Complex division on the CPU now uses scaled division instead of naive complex arithmetic.
- Complex division and square root on CUDA now use exact rounded single-precision division so subnormal results are not flushed to zero under fast math.
- Complex square root on CUDA and WebGPU now preserves the sign bit of negative zero in the imaginary component.
- Complex magnitude and division on WebGPU now check for infinity before taking component maxima.
- Finite, infinite, and not-a-number predicates on the CPU now inspect both real and imaginary components of complex values.
- Constant fills, identity matrices, and nonzero index queries on the CPU now handle complex tensors without scalar conversion.
- Empty diagonal views of flipped layouts now return an empty shape instead of failing on negative offsets.
- Half-precision SIMD kernel re-exports now compile cleanly when the 16-bit float feature is enabled on the CPU.
- Debug builds now assert if complex values are mistakenly routed through real scalar conversion helpers.

## [2.1.0] - 2026-12-27

### Added

- WebGPU now supports 64-bit complex tensors for arithmetic with tensors and scalars, negation, squaring, reciprocals, exponentials, logarithms, square roots, concatenation, and stacking.
- Accumulation precision settings are now exported so reductions that accept them can be called from other crates.

### Fixed

- Broadcasted addition, subtraction, multiplication, and division on complex tensors now work on CUDA for both 64-bit and 128-bit complex types.
- Real-only CPU operations including activations, fused activation multiplies, clamping, two-argument arctangent, softmax, rounding, and scatter-reduce extrema now refuse complex tensors instead of discarding their phase.
- Convolution with a bias in 16-bit brain float now rounds once on CUDA devices without native tensor cores.
- Fused convolution with a residual in 16-bit float formats now rounds once on hardware without a native kernel.
- Complex square roots now preserve small real or imaginary components instead of losing them to rounding.
- Complex inverse hyperbolic and trigonometric functions on the CPU no longer return infinity or not-a-number for large arguments.
- Complex means, variances, powers, reciprocal square roots, cube roots, and fused multiply-add on the CPU now use full complex values instead of magnitudes alone.
- Reductions with an accumulation precision now reduce over every dimension when none is specified on the CPU.
- Complex inverse hyperbolic cosine on the CPU now returns the principal value for negative real parts.
- Inverse and orthonormal Fourier transforms for odd powers of two above 256 are now scaled properly on WebGPU.
- Collective operations over NCCL now accept 64-bit unsigned integers.
- Multi-machine reduce-scatter now copies its result on the GPU instead of reading GPU addresses as host memory.

## [2.0.0] - 2026-12-27

### Breaking

- Internal matrix function helpers are no longer part of the public API, so callers must use the client methods instead.
- Raw GPU launchers for Schur, eigenvalue, QZ, singular value, and matrix function kernels are removed in favor of the client methods.
- WebGPU backend support now requires wgpu 31.
- The histogram operation without an explicit range now refuses data that contain an infinity unless a finite range is given.
- The Sobol sequence generator now refuses skip offsets past its 32-bit length instead of repeating earlier points.
- The determinant of a singular matrix now returns zero and the signed log determinant returns minus infinity on the CPU instead of returning an error.
- General matrix functions on the CPU now refuse matrices with complex eigenvalues because a real-valued callback cannot evaluate them.
- Sparse LU factorization on CUDA and WebGPU now refuses symbolic analysis without room for all fill and refuses zero pivots unless a diagonal shift is given.
- Sparse QR rank tolerance is now relative to the largest column norm instead of an absolute threshold.
- Sparse column kernels on CUDA now read their scale and pivot values from device memory.

### Added

- Runtime backends can now fill device memory directly with a repeated element value instead of building a host buffer first.

### Changed

- Gather, scatter, and integer scatter-reduce on the CPU avoid per-element allocations and run significantly faster.
- Tensor zero, one, and constant fills write memory in place on the CPU and skip host-to-device transfers on CUDA.
- Interleaved repeats copy data in a single pass instead of once per slice.
- Sparse column ordering now accounts for the fill each column introduces, reducing sparse QR factor size on grid matrices.
- Skewness and kurtosis on the CPU now apply the degrees-of-freedom correction when reducing all dimensions, and kurtosis of two or three elements no longer returns zero.
- GPU histograms now allocate memory proportional to the input and bin count rather than the product of both.
- General matrix functions separate equal eigenvalues further apart for better numerical accuracy.

### Fixed

- Gather, scatter, softmax backward, and biased matrix multiplication with empty batches no longer access memory outside their tensors on mismatched shapes.
- Slicing, reshaping, broadcasting, and slice assignment now refuse sizes whose product or sum overflows.
- Linear algebra, special functions, sparse operations, and unique element queries on the CPU now accept transposed and sliced views without panicking.
- Incomplete beta functions and their inverses on the CPU now accept half-precision and 8-bit floating-point types.
- Histograms now compute valid ranges for tightly clustered values and repeated large values.
- Median, mode, quantile, histogram, and meshgrid operations now accept transposed and sliced views.
- Quantiles and medians along a single dimension now work on CUDA for tensors with two or more dimensions.
- Quantiles on WebGPU now honor the requested interpolation method instead of always using linear interpolation.
- Quantiles that land on an infinity now return that infinity instead of not-a-number.
- Skewness and kurtosis now produce accurate values for small-magnitude inputs.
- Linear system solves on the CPU now refuse right-hand sides with more than two dimensions.
- Convolutions now refuse zero-sized kernels and strides, dilations, or paddings that exceed 32-bit integers.
- Normalization layers now refuse scalar inputs instead of panicking.
- Random integer generation on the CPU supports ranges wider than 64-bit signed maximum, and WebGPU refuses ranges wider than 32 bits instead of truncating them.
- Rolling an empty tensor now returns it unchanged instead of dividing by zero.
- Upper and lower triangular extraction now accept any diagonal offset.
- Half-precision fill values now round to the nearest representable value when optional half-precision support is disabled.
- Tensors whose byte size exceeds 64-bit limits are now refused instead of allocating an undersized buffer.
- Schur, general eigenvalue, complex Schur conversion, and generalized Schur decompositions on the CPU now reconstruct matrices with complex or repeated eigenvalues.
- Matrix exponential, logarithm, square root, sign, and fractional power on the CPU now match their mathematical definitions for complex and close eigenvalues.
- Singular value decomposition on the CPU now returns orthonormal singular vectors for rank-deficient matrices.
- Dense decompositions, polar decomposition, and matrix functions on CUDA and WebGPU now agree with the CPU reference.
- Singular value decomposition on CUDA and WebGPU now returns orthonormal singular vectors for rank-deficient matrices.
- Dense solvers, inverses, determinants, QR decomposition, and condition numbers on CUDA and WebGPU now judge singularity relative to matrix scale.
- Dense linear algebra on CUDA and WebGPU now reads transposed and sliced views accurately.
- Dense solvers and banded solvers on CUDA now write multi-column solutions using the right-hand side width instead of the matrix height.
- Matrix rank on the CPU now counts singular values accurately across all tested matrices.
- Dense solvers, inverses, QR decomposition, symmetric eigendecomposition, and condition numbers on the CPU now judge singularity relative to matrix scale.
- Sparse LU factorization on the CPU now produces accurate factors and solutions when rows are pivoted.
- Sparse LU factorization on CUDA and WebGPU now produces accurate factors for general matrices, not only diagonal ones.
- Sparse QR solves on CUDA and WebGPU no longer overwrite the caller's right-hand side tensor.
- Sparse LU and QR solves on the CPU now read multi-column right-hand sides column by column.
- Sparse QR factorization on the CPU now finds the minimum-residual solution when columns are linearly dependent.
- Sparse column ordering now includes every column of rectangular matrices with fewer columns than rows.
- Incomplete LU and Cholesky preconditioners now accept unsorted column indices and retain all requested fill entries.
- Drop tolerance in incomplete LU and Cholesky preconditioners no longer removes diagonal entries.
- Oversized CPU allocations for zeros, ones, constant fills, and interleaved repeats now return an error instead of aborting the process.

## [1.2.0] - 2026-12-10

### Added

- `sparse::iterative`: add `lobpcg_generalized_symmetric_impl` for sparse SPD generalized symmetric eigenproblems and route large zero-shift `SmallestReal` solves from `generalized_lanczos_eig_impl`. Call it for large generalized symmetric eigenproblems.
- `sparse::iterative`: add Manteuffel diagonal-shift fallback for IC(0) in CG and generalized shift-invert Lanczos. No action needed.

### Changed

- `sparse::cpu`: reject non-positive pivots in `ic0_cpu` even when `diagonal_shift` is set instead of clamping them, remove `HashMap` lookups and redundant copies in CPU sparse solvers, and parallelize CSR `spmv`/`spmm`. Rely on shifted retry or handle factorization errors on non-SPD matrices.

## [1.1.0] - 2026-12-06

### Added

- `wgpu-raw-interop`: add `WgpuClient::from_raw_device_queue`, `WgpuClient::from_external`, and `WgpuClient::wgpu_queue_arc` so callers share an existing `Arc<wgpu::Device>` and `Arc<wgpu::Queue>` with zero host readback.
- `sparse::iterative`: add Jacobi, Chebyshev, IC0, and deterministic AMG preconditioners for conjugate gradient, plus `F32`/`F64` generalized shift-invert Lanczos eigensolver support.

## [1.0.0] - 2026-11-29

### Breaking

- `non_exhaustive`: Marks `DeviceCaps`, `DeviceProfile`, `CudaMemoryStats`, and `ParallelismConfig` as `#[non_exhaustive]` so `1.x` can add capability fields without breaking callers. Construct them via `DeviceProfile::unknown`, `ParallelismConfig::new`, or `Default`.
- `cuda-raw-interop`: Moves `From<cudarc::driver::DriverError>` for `CudaDriverError` and `Error` behind `cuda-raw-interop` so core `cuda` exposes no `cudarc` types. Enable `cuda-raw-interop` if you convert `cudarc::driver::DriverError` directly.

### Added

- `ParallelismConfig::{with_max_threads, with_chunk_size}`: Adds const builder methods for configuring CPU parallelism without struct literals. Use them with `ParallelismConfig::default()`.

### Changed

- `semver`: Establishes the `1.0` stability boundary and adds `cargo-semver-checks` to PR CI. Core features (`default`, `f16`, `fp8`, `sparse`, `wgpu`, `cuda`, `nccl`) follow SemVer, while `cuda-raw-interop`, `wgpu-raw-interop`, `distributed`, and `distributed-gpu` are SemVer-exempt.
- `wasm32`: Restricts the optional `pollster` dependency to non-`wasm32` targets so browser `wgpu` builds compile with zero warnings and no unused `pollster` dependency.
- `license`: Ships top-level `LICENSE-MIT` for the bundled CORE-MATH ports in `src/algorithm/correctly_rounded/`. No action needed.

## [0.17.0] - 2026-11-25

### Breaking

- `Error::Cuda`: Wraps an opaque `CudaDriverError` instead of `cudarc::driver::DriverError`. Match on `CudaDriverError::code` or `message` instead of `cudarc` types.
- `wgpu-raw-interop`: Moves `WgpuClient::install`, `wgpu_device`, `wgpu_queue`, `pipeline_cache`, buffer helpers, `get_buffer`, `WgpuDevice::{backend, limits}`, and `WgpuRawHandle::{device, queue}` behind the opt-in `wgpu-raw-interop` feature. Enable `wgpu-raw-interop` if you pass or inspect raw `wgpu` handles.
- `cuda-raw-interop`: Moves `CudaClient::{stream_arc, context, copy_stream}`, `CudaRawHandle::{context, stream}`, `GuardedStream::{raw, arc, enqueue_permit, synchronize}`, `NcclCommunicator::{from_streams, from_rank, stream}`, and `runtime::cuda::kernels` behind the opt-in `cuda-raw-interop` feature. Enable `cuda-raw-interop` for raw `cudarc` interop.
- `runtime::wgpu::shaders`, `runtime::cpu::{jacobi, special}`: Now crate-private. Use `runtime::wgpu::{LayoutKey, PipelineCache}` under `wgpu-raw-interop` instead of `runtime::wgpu::shaders`.
- `non_exhaustive`: Marks extensible public enums across `ops`, `runtime`, `algorithm`, and `sparse` as `#[non_exhaustive]`. Add wildcard arms to exhaustive `match` expressions.

### Added

- `WgpuDevice::backend_name`: Returns the backend name as `&'static str` without exposing `wgpu::Backend`. Use it under the core `wgpu` feature.
- `GuardedStream::sync`: Synchronizes the stream returning `numr::error::Result<()>` without exposing `cudarc::driver::DriverError`. Use it under the core `cuda` feature.
- `CudaClient::warm_schedule_tuning`: Pre-warms per-device CUDA schedule-tuning caches without importing `runtime::cuda::kernels`. Call it before graph capture.
- `NcclCommunicator::{from_clients, from_client_rank}`: Creates NCCL communicators from `&CudaClient` without raw `Arc<CudaStream>`. Use them under `nccl`.
- `WgpuClient::{new_async, read_tensor_to_vec_async, read_scalar_async}`, `is_wgpu_available_async`, and `WgpuClient::read_buffer_async` (`wgpu-raw-interop`): Adds native-async WebGPU initialization and buffer/tensor readback without `pollster::block_on`, `mpsc::recv`, or `PollType::Wait` on `wasm32`. Use them in browser WebGPU runtimes.

### Fixed

- `wgpu`: Marks `binary*` and `compare*` shader inputs as `var<storage, read>` so aliased operands such as `mul(&x, &x)` pass browser WebGPU validation. No action needed.
- `wgpu`: Replaces WGSL const-eval `bitcast<f32>` of infinities and NaNs with runtime bitcasts across reduction, logsumexp, sort, scatter_reduce, special, and semiring shaders so Tint/Chrome parses them cleanly. No action needed.

## [0.16.0] - 2026-11-24

### Added

- `HypotOps::hypot`: Adds scaled floating magnitudes on CPU, CUDA, and WebGPU. Use `HypotOps` for stable elementwise magnitudes.
- `TwoSumOps`, `MidpointOps`, `NextRepresentableOps`: Adds error-free addition, range-safe midpoints, and native next-representable values. Use them through runtime clients.
- `FloatArithmeticContract`, `FusedMulAddContract`, `SqrtRoundingContract`: Declares portable basic F64/F32 arithmetic, FMA, and square-root rounding semantics per backend. Query them before selecting precision-sensitive algorithms.
- `IntervalOps`, `ExpansionOps`: Run each outward interval or certified expansion operation in one pass with a shared status flag. Use them through `TensorOps` clients.
- `CorrectlyRoundedOps`: Adds correctly rounded F64 `exp`, `log`, `log1p`, `acos` and `pow_scalar` with the same bits on CPU and CUDA. Use them when F64 results must reproduce.
- `numr::algorithm::correctly_rounded`: Adds host `exp`, `log`, `log1p`, `acos` and `pow` with the tensor ops' bits. Use them for scalar values.
- `require_correctly_rounded_contracts`: Checks the arithmetic a `CorrectlyRoundedOps` runtime needs. Call it in an external impl.

### Changed

- `license`: Now `Apache-2.0 AND MIT`, for bundled CORE-MATH code. Check your licence policy.
- `wgpu`: Reports oversized bindings as a backend limitation and casts tensors larger than the storage binding limit. Handle `BackendLimitation` errors on large WebGPU buffers.

### Fixed

- `UnaryOps::neg`: AVX2 and AVX-512 lanes now flip the sign bit, so `-0.0` and NaN signs match the scalar tail. No action needed.
- `wgpu`: Fixes missing barriers in fused add layer norm backward and multinomial without-replacement, and shares one process-wide instance across adapter queries. No action needed.

## [0.15.2] - 2026-11-06

### Changed

- `README`, crate description: state what the crate does.

## [0.15.1] - 2026-11-06

CUDA and WebGPU linear algebra and FFT results free their device memory, and QR reconstructs its input on every shape.

### Added

- `Tensor::compact`: a tensor whose storage holds exactly its own elements. Call it on a slice that outlives the tensor it was cut from.
- `CudaAllocator::memory_stats`: reports free-list and CUDA pool bytes. Read it to tell live tensors from cached buffers.

### Fixed

- CUDA and WebGPU linear algebra and FFT results: free device memory on drop. Remove any manual free of a result.
- `qr_decompose_thin` on every backend, `qr_decompose` on WebGPU: `Q @ R` reconstructs the input on every shape. Recompute any stored `Q`.

## [0.15.0] - 2026-11-05

Fused 2D convolution, image resize and shuffle, and video colour conversion run on CPU, CUDA, and WebGPU.

### Breaking

- New enum variants `PadMode::Replicate`, `WgpuError::IndexInUse`, `WgpuError::DeviceUnsupported`, and `ColorEntry::PadPackedLuma`: add arms to each exhaustive `match`.
- `copy_into`: `out` and `src` with intersecting element spans return `Error::InvalidArgument`. Interleaved but disjoint views count as overlapping. Pass views that do not overlap.
- `conv2d` on CUDA: the last bits of the result change for F16 and BF16 on the native kernel, and for shapes past the old column limit. Update tests that compare exact bits.
- `conv2d` on WebGPU: the last bits of the result change for F32 calls on the new kernels. Update tests that compare exact bits.
- `launch_im2col2d`: takes `spatial_start` and `spatial_len`. Pass both.
- `launch_leaky_relu`, `launch_elu`: take `f64` scalars. Pass `f64`.

### Added

- `FusedConvOps::conv2d_fused`: runs convolution, bias, activation, and scaled residual in one call, in NCHW or NHWC. Inference only. WebGPU takes F32 only.
- `FusedConvOps::conv2d_fused_into`: the same call, writing into a strided view.
- `ConvAccumulation::AllowHalf`: permits half-precision accumulation. Only the CUDA native kernel honours it, for F16 on compute capability 7.5 or newer.
- `ImageOps`: `pixel_shuffle`, `pixel_unshuffle`, `upsample_nearest2d`, and `resize` (bilinear, bicubic, antialias), each with an `_into` form. They match PyTorch CPU. The trait docs state exceptions and dtypes per backend.
- `ColorOps`: NV12, I420, and P010 to and from float RGB, RGB24 pack and unpack, and packed `U32` word planes through `PackedPlane`. WebGPU takes the packed form only, and matches CPU bit for bit.
- `ColorOps::pad_packed_luma`: pads an odd-sized frame in packed form.
- `Runtime::packed_color_planes`: reports whether a backend needs the packed form.
- `WgpuClient::install`: adopts a `wgpu::Device` the caller opened, such as one with video queues.
- `PadMode::Replicate`: pads with the edge value.
- `ActivationOps::prelu`: adds PReLU. `var_prelu` is its autograd form.
- `Error::is_out_of_memory`: reports an out-of-memory error.
- `copy_into`: takes a strided destination on every backend. WebGPU takes elements of a 4-byte multiple only.

### Changed

- WebGPU F32 `conv2d` and `conv2d_fused` with one group: run on new tile-based kernels with bias, activation, and residual fused in. A 1080p super-resolution model ran about nine times faster on an RTX 3060. More than one group keeps the old kernel.
- CUDA F16 and BF16 `conv2d`: run a native tensor-core kernel where the shape fits. Other shapes keep im2col and GEMM.

### Fixed

- WebGPU `leaky_relu`: a slope outside `[0, 1]` no longer returns `max(slope * x, x)`.
- CUDA `leaky_relu`, `elu` on F64: the slope and `alpha` are no longer rounded to f32.
- CUDA `conv2d` on large outputs: im2col and GEMM run in chunks, so the column buffer bounds memory.
- CUDA conv launchers: an extent past 32 bits returns `Error::InvalidArgument`. It no longer truncates and runs over the wrong shape.

## [0.14.0] - 2026-11-01

Sparse ops run on WebGPU and CUDA, autograd gains grad mode and many `var_*` ops, and `lstsq` returns minimum-norm solutions.

### Breaking

- **Philox seeded values change** — `philox_uniform` and `philox_randn` use one layout on CPU, CUDA and WebGPU. The same `(key, counter)` gives different values than 0.13.0.
- **argmax and argmin ties** — equal values return the lowest index on every backend. NaN never wins. Before, CUDA and WebGPU returned a later duplicate.
- **`Tensor::reshape` error variant** — a shape with a different element count returns `Error::InvalidArgument`. Before, it returned `Error::NotContiguous`.
- **Frozen operands get no gradient entry** — a `Var` with `requires_grad == false` records `TensorId::UNTRACKED` as its input id. `grads.get(frozen.id())` is `None` after a multi-input op.
- **`NcclCommunicator::new(nccl::Comm)` and `NcclCommunicator::inner()` are removed** — use `from_streams` or `from_rank`, and `stream()` for the stream.
- **`Tensor::to_vec` and `Storage::to_vec` panic on a width mismatch** — a read whose `T` is not one dtype element wide panics with `Error::HostReadTypeMismatch`. See Fixed.
- **`lstsq` and `pinverse` results change** — `lstsq` returns the minimum-norm solution for underdetermined and rank-deficient systems. Both apply the `lstsq_rcond` cutoff.
- **`lstsq_rcond` is a new trait method** on `LinalgOps` and `LinearAlgebraAlgorithms`.
- **`sparse_transpose` of CSR and CSC returns the transpose** on every backend. Before, CPU and CUDA returned the input in the other format.
- **Sparse launcher signatures change** — in `runtime::cuda::kernels` and `runtime::wgpu::shaders`. The merge, conversion and SpGEMM launchers are renamed, and unused launchers are removed.

### Added

- **`LocalCommunicator`** — an in-process `Communicator` where each thread holds one rank, for testing data-parallel code on CPU threads. `LocalCommunicator::group(world)` creates the group and `with_timeout` sets the wait limit.
- **Seed control** — `manual_seed`, `seed_state`, `set_seed_state`, `with_seed` and `next_call_seed` in `random`. After `manual_seed`, the same op order and shapes on one backend give bit-identical results.
- **Grad mode** — `no_grad`, `enable_grad`, `NoGradGuard`, `EnableGradGuard` and `is_grad_enabled` in `autograd`. The mode is per thread. `backward` always records.
- **`lstsq_rcond`** — minimum-norm least squares with an explicit `rcond` cutoff. `LstsqResult` holds the `solution`, `rank` and `singular_values`. `validate_lstsq` and `LstsqShape` expose the shape rules.
- **Batched `lstsq`** — `a: [..batch, m, n]` takes `b: [..batch, m, k]` and returns `[..batch, n, k]`.
- **`checkpoint_many_with_client`** — activation checkpointing for a segment with several outputs.
- **`TensorId::UNTRACKED`, `TensorId::is_tracked` and `Var::graph_id`** — the id an op records for a `Var` input.
- **WebGPU I64 casts** — `cast` between I64 and F32, I32 or U32 runs on the GPU. Before, it copied through the host.
- **Autograd ops** — `var_l2_normalize`, `var_scatter_add`, `var_scatter`, `var_stack`, `var_split`, `var_chunk`, `var_flip`, `var_pad`, `var_prod`, `var_einsum`, `var_where`, `var_index_select`, `var_gelu`, `var_gelu_erf`, `var_leaky_relu`, `var_elu`, `var_erf`, `var_rsqrt`, `var_logsumexp`, `var_maximum` and `var_minimum`. The `var_scatter` gradient to `src` is correct only for unique indices.
- **NCCL multi-process and error control** — `NcclCommunicator::from_rank` joins one rank of a multi-process group with a shared `NcclId`. `abort()`, `async_error()` and `stream()` are new.

### Fixed

- **WebGPU sparse ops run** — every sparse op and COO/CSR/CSC conversion now runs and matches CPU, such as `spmv`, `spmm`, `sparse_add` and `dense_to_csr`. Before, each panicked inside wgpu. The COO merges returned `NotImplemented`. Indices are I64 at the API, and outputs keep the CPU entry order.
- **CUDA sparse ops run** — every sparse op and format conversion now runs and matches CPU, such as `spmv`, `spmm` and `sparse_add`. Before, each returned `Unsupported dtype … float`, and SpMV returned wrong values for I64 indices.
- **CUDA conversion order** — COO to CSR/CSC and CSR to CSC sort like the CPU. Before, COO to CSR sorted by row only, and the merge kernels misread unsorted columns.
- **CUDA SpGEMM** — `sparse_matmul` drops entries with `|value| <= zero_tolerance`, and rows over 1024 entries or wide matrices work. Before, a dropped entry left a stale `(0, 0)` slot, and large rows failed.
- **CUDA SpMM with more than 1024 dense columns** — every column is computed. Before, columns past 1024 stayed zero.
- **Sparse operands of different dtypes** — sparse ops, including the iterative solvers, return `Error::DTypeMismatch { lhs, rhs }`. Before, CPU panicked, and CUDA and WebGPU ran the kernel on mismatched buffers.
- **`checkpoint` over frozen values** — the result is untracked when no listed input requires grad. Before, it kept a graph node that held the closure and inputs.
- **CPU rank-0 reduction** — a reduction of a rank-0 tensor with empty `dims` returns the value. Before, it overflowed the stack, such as in `backward` through `var_sum` of a scalar loss.
- **`var_gather` gradient** — the gradient sums every read of a repeated index, and the second-order backward records its graph. Before, one contribution won, and a Hessian was zero.
- **`lstsq` on underdetermined and rank-deficient systems** — every backend returns the minimum-norm solution. Before, CUDA and WebGPU returned an error for `m < n`, and a near-zero pivot gave inf, NaN or a wrong solution.
- **`lstsq` shape checks** — a `b` with the wrong row count or rank returns `ShapeMismatch`. Before, CPU read a `b` of 3 or more dims as 2-D.
- **CUDA `lstsq` precision** — F16 and BF16 compute in F32, as on CPU. Before, CUDA solved in half precision.
- **NCCL handle** — numr owns the `ncclComm_t` through `cudarc::nccl::result`. Before, it read the handle out of cudarc's `Comm` by a pointer cast, which is undefined behavior.
- **NCCL peer errors** — `sync` and `sync_comm_stream` abort the communicator and return the error when a peer fails. Before, the wait never returned.
- **NCCL threads and messages** — a mutex serializes calls from several threads. NCCL errors name the call, rank, world size and result code. Before, every error printed as `NcclError`.
- **Host reads check the element width** — `Tensor::to_vec`, `try_to_vec`, `to_vec_pipelined`, `item` and `Storage::try_to_vec` return `Error::HostReadTypeMismatch` when `T` is not one dtype element wide. Before, they copied past the buffer.
- **Large random tensors** — `philox_*`, `threefry_*`, `pcg64_*` and `xoshiro256_*` return `InvalidArgument` on CUDA and WebGPU above `u32::MAX` elements. Before, the count wrapped and output stayed unwritten.
- **Large WebGPU tensors** — kernels dispatch a 2-D grid past 65535 workgroups. An op that indexes in `u32` returns `InvalidArgument` above `u32::MAX` elements. Before, wgpu rejected the dispatch or the count wrapped.
- **WebGPU reductions** — `nonzero` and `masked_select` count each element once, and full reductions over 65536 elements loop until one value is left. Before, the count was too high and partials were dropped.
- **WebGPU `trace` and max-abs reduction** — each runs in one workgroup. Before, the result depended on scheduling.
- **WebGPU `khatri_rao`** — the kernel exists. Before, pipeline creation returned an error.
- **WebGPU `multinomial` and `binomial`** — `multinomial` without replacement handles over 65535 distributions, and `binomial` rejects a trial count above `u32::MAX`. Before, the dispatch failed and the count truncated.
- **ThreeFry docs** — ThreeFry4x64-20 is documented as a counter-based PRNG, not a cryptographic RNG.

### Changed

- **`lstsq` and `pinverse`** — one SVD-based algorithm runs on every backend with LAPACK `gelsd` semantics. A negative or non-finite `rcond` returns `InvalidArgument`. Full-rank results match the earlier QR solution within rounding.
- **`pinverse` backends** — CUDA computes the cutoff on the device, and CPU uses tensor ops. `cond`, `cov` and `corrcoef` return `UnsupportedDType` instead of panicking.
- **`nexar` requirement** — the `distributed` and `distributed-gpu` features require `nexar` 0.2 and `nexar-nccl` 0.2.

## [0.13.0] - 2026-10-13

Triangular solves take a batch of matrices in one call and behave the same on every backend.

### Added

- **Batched triangular solves** — `solve_triangular_lower` and `solve_triangular_upper` take `a: [..batch, n, n]` with `b: [..batch, n, m]`. The batch dims of `b` must equal those of `a`. Every matrix solves in one call: one kernel launch on CUDA, one dispatch on WebGPU. The result has the shape of `b`. A mismatched `b` returns an error that names both shapes. A 2-D `a` keeps its 1-D and 2-D `b` forms.
- **`algorithm::linalg::validate_triangular_solve`** — the shape rules every backend applies to a triangular solve, with `TriangularSolveShape` as the resolved batch, order and column count.

### Fixed

- **CPU triangular solves** — a `b` whose row count differs from the order of `a` returns `ShapeMismatch`, and a `b` of 3 or more dims beside a 2-D `a` returns an error, as on CUDA and WebGPU. Before, CPU panicked on too few rows, ignored extra rows, and read a higher-rank `b` as 2-D.
- **Triangular solves on strided input** — a transposed or offset `a` or `b` solves correctly on every backend. Before, CPU panicked, CUDA read the underlying memory in storage order, and WebGPU did not honor a strided or offset `a`.

### Changed

- **CUDA triangular solves** — a solve with several right-hand-side columns runs in one launch instead of a separate launch sequence per column, and returns without a host synchronization.

---

## [0.12.0] - 2026-10-11

WebGPU copies and gathers any element size at any offset, and runs past the 65535-workgroup and 256 MiB defaults.

### Added

- **`Runtime::handles_take_byte_offsets`** — whether a storage handle plus a byte offset addresses device memory. The default is `true`. WebGPU returns `false`, and `ensure_contiguous` copies an offset view to fresh storage there.
- **`Runtime::computes_float_dtype`** — whether a backend computes in a float dtype. The default is `true` for every dtype. WebGPU returns `true` for F32 only.

### Fixed

- **WebGPU strided copy and `index_select`** — element sizes that are not a multiple of 4 bytes and unaligned source offsets work. This covers U8, I8, Bool, F16, BF16 and quantized blocks. Before, the copy returned `BackendLimitation`.
- **WebGPU offset views** — a kernel binds the whole buffer from byte 0. A kernel handed a view at a nonzero offset returns an error, and `ensure_contiguous` copies such a view first. A rank-0 view copies as one element.
- **WebGPU GEMV-BT** — a matrix with more than 65535 output columns, such as an LLM vocabulary head, runs. Other grid dimensions above the dispatch limit return an error.
- **WebGPU adapter limits** — the device requests the adapter's own limits. A buffer can exceed the 256 MiB WebGPU default.
- **CPU on other targets** — the SIMD-only kernels compile on x86_64 and aarch64 only. wasm32 builds without dead-code and unused-import warnings.

### Changed

- **WebGPU adapter index** — an index past the adapter list returns `WgpuError::DeviceError`. Before, it opened another adapter. A host that lists no adapters, such as a browser, still opens its default for index 0.
- **wasm32 WebGPU** — wgpu's `fragile-send-sync-non-atomic-wasm` feature is on for wasm32, so the WebGPU handles are `Send` and `Sync` there.

### Removed

- **`runtime::wgpu::shaders::copy::STRIDED_COPY_SHADER`** — the strided copy builds its kernels through `launch_strided_copy` instead.

---

## [0.11.0] - 2026-10-11

GPU `scatter_reduce` is deterministic and bit-equal to the CPU, and the CUDA client works from any thread.

### Fixed

- **CUDA and WebGPU `scatter_reduce`** — float results no longer change from run to run.
  - Contributions are grouped by destination with a stable radix sort. Each destination then folds its run in source order, the order the CPU kernel uses.
  - F32 and F64 results on CUDA, and F32 results on WebGPU, are bit-equal to the CPU reference for every op: sum, prod, max, min and mean.
  - No float accumulates through an atomic. Before, an overlap-add (an inverse STFT) gave different low bits on each run.
  - WebGPU mean rounds exactly as the CPU does: `f32(f64(acc) / count)`.
- **`scatter_reduce` shapes** — a source shorter than the destination on an axis other than `dim` gives the right result on CUDA and WebGPU, which assumed equal shapes. A source longer than the destination on such an axis returns an error on every backend. The CPU path wrote out of bounds.
- **CUDA client on any thread** — a `CudaClient` works from a thread that did not create it, with no bind by the caller.
  - Every direct driver call makes the client's context current on the calling thread first. This covers the allocator, the copies, events, the Sobol cache, `CudaDevice::sync`, `CudaDevice::memory_info` and the NCCL communicator.
  - Before, `record_event`, `record_event_on_compute`, `sync` and `memory_info` failed with `CUDA_ERROR_INVALID_CONTEXT` on a fresh thread. On a thread where another device's context was current, they acted on that device.
- **CUDA scalar readbacks** — histogram, `logm`, `sqrtm`, `signm` and the scan totals read on the compute stream and return copy errors.
  - Histogram, `logm`, `sqrtm` and `signm` read after the kernels that produce the value. Before, the read raced those kernels.
  - F32 inputs to `logm`, `sqrtm` and `signm` read their scalars as F32. Before, each read took eight bytes as one F64.
- **CUDA copy and allocation errors** — a device-to-host copy returns an error when the stream synchronize fails. An allocation error other than out-of-memory keeps its driver code instead of reading as `OutOfMemory`.

### Changed

- **`GuardedStream::enqueue_permit`** returns `Result<EnqueuePermit, DriverError>`. It makes the stream's context current before it takes the capture lock.

- **Integer `scatter_reduce` on CUDA and WebGPU** — integers go through the same sorted pipeline. The old CUDA integer path scanned every source element per destination.
- **WebGPU `scatter_reduce` limits** — a call errors with `BackendLimitation` when the sort scratch exceeds the device's storage-binding limit, or the shape holds more than 8 axes after merging aligned ones.

---

## [0.10.0] - 2026-10-10

A public `numr::distance` API on plain slices. SIMD kernels back it, and CPU `cdist` and `pdist` now use them.

### Added

- **`numr::distance`** — a public API on plain slices. It needs no `Tensor` or `Runtime`.
  - Float functions: `dot`, `l2_squared`, `manhattan`, and `cosine_distance`. Each has an `_f32` and an `_f64` twin, such as `dot_f32` and `cosine_distance_f64`.
  - One query against many rows: the `*_many_*` twins read a contiguous row-major buffer, such as `dot_many_f32(query, rows, d, out)`.
  - Int8: `dot_i8`, `dot_i8_scaled`, and `dot_i8_many`. The sum is exact and a total outside the i32 range saturates once at the end.
  - A length mismatch panics. The message names the function and both lengths.
  - Cosine distance of a zero vector returns 0. For unit-length vectors, cosine distance equals `1 - dot`.
- **`Kernels` handle** — `Kernels::detect()`, `Kernels::scalar()`, and `Kernels::with_level(level) -> Option<Kernels>`. `with_level` returns `None` when the CPU does not support the level. A caller can hoist dispatch or force a level without `unsafe`. `numr::distance::SimdLevel` is re-exported. It is `#[non_exhaustive]` and has no ordering, so a later release can add a level without a breaking change.
- **SIMD distance kernels** — f32 and f64 `dot`, squared Euclidean, Manhattan, and cosine. Each has an AVX-512 path with a masked tail, an AVX2+FMA path, a NEON path, and a scalar fallback. NEON also serves NEON+FP16. Dispatch runs once per call on the cached `SimdLevel`. Each ISA keeps several independent accumulators to hide FMA latency.
- **`benches/distance.rs`** — a `cdist` benchmark for squared Euclidean, cosine, and Manhattan at d = 128, 384, 768, and 1536.

### Changed

- **Minimum Rust version** — 1.95, up from 1.89. A build with `--features f16` on aarch64 does not compile on 1.89. The aarch64 `f16` conversion kernels use NEON half-precision intrinsics that are stable only from 1.94.
- **CPU `cdist` and `pdist`** — Euclidean, squared Euclidean, Manhattan, and cosine route through the new kernels for F32 and F64.
  - They run in parallel across fixed work units. The unit size depends only on `d`, so the output bits are identical for every thread count.
  - A single query against many rows (`n = 1`) also runs in parallel.
  - F16, BF16, and FP8 inputs convert to F32 once, run on the F32 path, and convert back once.
- **Numerics** — the summation order of these metrics differs from the old sequential loop and differs between SIMD levels. Results can differ in the last bits.
  - Cosine keeps the `denom == 0 -> 0` rule.
  - The CPU accumulator width still matches CUDA: f32 for narrow floats and f64 for F64. The CPU no longer sums term for term in the same order as CUDA.
  - The CUDA and WebGPU parity tests for distance pass against the CPU path, on CUDA and on Vulkan through WGPU.
- **Internal** — block and row kernels replace the serial crate-internal `cdist_kernel` and `pdist_kernel`. The public API does not change.

### Removed

- **cuBLAS** — `CudaClient` no longer creates a cuBLAS handle, so the `cuda` feature no longer loads `libcublas` at run time. No numr kernel used it.
  - `CudaClient::cublas()` and `CudaError::CublasError` are removed.
  - cudarc's default features are off. numr enables `driver` and `nvrtc` only, so cuBLASLt, cuRAND and the CUDA runtime library are not built either.

### Fixed

- **Cosine and correlation distance at extreme magnitudes** — the denominator was `sqrt(a * b)` of two squared norms, which overflowed f32 once `|a| * |b|` passed about 1.8e19 and flushed to zero below about 3.7e-23. `cosine_distance_f32(&[1e10], &[1e10])` returned 1 instead of 0, and `[1e-12]` against `[-1e-12]` returned 0 instead of 2. The denominator is now `sqrt(a) * sqrt(b)`. The CPU, CUDA, and WebGPU kernels all changed, for `cdist`, `pdist`, and `numr::distance`. Each squared norm must still fit the float type, so a component above about 1e19 (f32) or 1e154 (f64) still gives NaN. Results in the normal range differ from before only in the last bits.
- **Shape overflow** — a tensor shape whose element count overflows `usize` returned a wrapped, too-small allocation. `pdist` on a `[2^32 + 1, 0]` tensor then wrote past the end of the output. `Tensor::empty`, `Tensor::from_slice`, and the scalar and typed fill constructors now return `Error::InvalidArgument` when the count overflows. `pdist` and `squareform_inverse` do the same for the pair count.
- **x86-64 SIMD detection** — `SimdLevel::Avx512` now also requires AVX2. A virtual machine that hides AVX2 but reports AVX-512 no longer reaches AVX2 code.
- **Build without `rayon`** — `--no-default-features` no longer warns about two matmul items that only the rayon path uses.
- **aarch64 clippy** — `erf_f64` uses `FRAC_2_SQRT_PI` instead of a literal.

### Performance

User-space instructions per `cdist` call, measured with `perf stat -e instructions:u`. Setup: n = 1, m = 64, one thread, AVX2+FMA host. Each count includes about 3,000 instructions of tensor allocation and dispatch. These are instruction counts, not wall-clock times.

| Metric            | d    | Before    | After   |
| ----------------- | ---- | --------- | ------- |
| Squared Euclidean | 128  | 43,453    | 10,625  |
| Squared Euclidean | 384  | 121,265   | 19,317  |
| Squared Euclidean | 768  | 238,011   | 34,506  |
| Squared Euclidean | 1536 | 471,485   | 61,168  |
| Cosine            | 128  | 103,473   | 15,464  |
| Cosine            | 384  | 300,093   | 29,033  |
| Cosine            | 768  | 595,005   | 51,721  |
| Cosine            | 1536 | 1,184,828 | 93,534  |
| Manhattan         | 128  | 53,628    | 11,561  |
| Manhattan         | 384  | 151,932   | 22,313  |
| Manhattan         | 768  | 299,388   | 41,088  |
| Manhattan         | 1536 | 594,301   | 73,121  |

### Known limits

- The AVX-512 kernels compile and pass clippy. They have never run. The development host has no AVX-512, and QEMU TCG does not emulate it.
- A separate read of the code traced the AVX-512 loop bounds, tail masks, and feature requirements by hand.
- The NEON kernels ran only under `qemu-aarch64` (user-mode emulation). They have not run on real ARM hardware.
- Instruction counts for NEON and AVX-512 are not measured.

---

## [0.9.0] - 2026-10-09

The WebGPU backend moves to wgpu 30.

### Breaking

- **wgpu 30** — the public WebGPU API carries wgpu 30 types. This covers `WgpuClient::wgpu_device`, `wgpu_device_arc`, `wgpu_queue`, and `submit_and_wait`, plus `WgpuDevice::backend` and `limits`. A caller that passes or receives these types must depend on wgpu 30.

### Changed

- **Dependencies** — wgpu 30 and pollster 1.0.

### Fixed

- **WebGPU readback** — a failed buffer mapping during a device-to-host read returns an error instead of panicking. `masked_select` no longer panics when the GPU count readback fails.

---

## [0.8.0] - 2026-10-09

Destination-passing ops and a capture-safe CUDA stream for graph replay. CUDA kernels ship as multi-arch fatbins inside the binary. New activation, padding, grouped-matmul, and transform ops.

### Breaking

- **`CapturedGraph::new_with_arena`** takes a fifth parameter, `arena_bytes_used: usize`: the arena's peak footprint at the end of capture.
- **`CudaClient::stream()`** returns `&GuardedStream` instead of `&CudaStream`. Build launches with `GuardedStream::launch_builder`. `GuardedStream::raw()` returns the bare `CudaStream`.
- **New required trait methods** — `BinaryOps::copy_into`, `ShapeOps::pad_mode`, and `MatmulOps::matmul_wide` have no default body. A downstream implementor of these traits must add them.
- **`numr::runtime::cuda::kernels::launch_gemv_kernel_bt`** is removed. F32 and integer small-M matmul go through `MatmulOps::matmul`.
- **`kernel_names::NORM_MODULE` and `FUSED_ADD_NORM_MODULE`** are removed. Norm kernels ship as one module per op: `NORM_RMS_MODULE`, `NORM_LAYER_MODULE`, `NORM_GROUP_MODULE`, `FUSED_ADD_RMS_NORM_MODULE`, `FUSED_ADD_LAYER_NORM_MODULE`.
- **`kernel_names::GEMV_INT_MODULE`** is removed with the integer GEMV kernel.

### Added

- **Destination-passing ops** — `BinaryOps::copy_into`, `HostCopyOps::write_host_slice`, and `RandomOps::{rand_into, rand_seeded_into, randn_into, randn_seeded_into}` write into a caller-owned tensor. The buffer keeps its device address, so a captured CUDA graph replays against it. On CUDA each one records as a graph node.
- **CUDA graph capture lock** — `numr::runtime::cuda::capture` adds `DeviceCaptureLock`, `CapturePermit`, `EnqueuePermit`, `thread_is_capturing`, `GuardedStream`, and `GuardedLaunchBuilder`. A capture holds the device's write lock for its whole region. Each enqueue holds the read side for that one enqueue. Threads that share a device no longer leak launches into another thread's graph.
- **Capture queries** — `CudaClient::is_capturing()` answers for the calling thread. `CudaClient::stream_capture_active()` reports the driver's capture state on the stream.
- **Typed arena exhaustion** — `Error::ArenaExhausted { requested, used, capacity }` replaces a formatted string. `Error::as_arena_exhausted()` returns the three byte counts, unwrapping one `AllocFailed` layer. `CapturedGraph::arena_bytes_used()` reports the arena's peak, so a caller can size the next capture.
- **Activations** — `ActivationOps::gelu_erf`, `gelu_erf_mul`, and `gelu_erf_mul_bwd` compute exact erf GELU, matching PyTorch `F.gelu(approximate="none")`. `snake_beta` and `snake_beta_bwd` compute Snake with per-channel `alpha` and `beta`. All five run on CPU, CUDA, and WebGPU, with autograd wrappers.
- **Padding** — `PadMode::{Constant, Reflect}` and `ShapeOps::pad_mode`. `Reflect` matches PyTorch `F.pad(mode="reflect")`. CPU, CUDA, and WebGPU each have a native reflect kernel.
- **Matmul** — `MatmulOps::matmul_wide` returns the F32 accumulator for F16 and BF16 inputs, so a caller that keeps summing rounds once. `GroupedMatmulOps::{grouped_matmul, grouped_matmul_activation}` run one matmul per row group, with group offsets held on the device. Grouped matmul covers F32, F16, and BF16 on CPU and CUDA.
- **Transforms and norms** — `FwhtOps::fwht` is a block-wise, normalized Walsh-Hadamard transform on CPU, CUDA, and WebGPU. `NormalizationOps::l2_normalize` divides by `max(‖x‖₂, eps)` along one dim.
- **Device profiles** — `DeviceProfile`, `DeviceArch`, and `DeviceCaps` describe SM count, shared memory, and tensor-core support (`bf16`, `int8`, `fp8`, and the int8 MMA shape). `Device::profile()` defaults to a conservative unknown profile. `CudaDevice` queries the driver once per device and caches the result.
- **Context-free CUDA queries** — `CudaDevice::count()`, `CudaDevice::product_name()`, and `CudaDevice::total_memory()` need no CUDA context. `count()` returns 0 when the driver library is absent.
- **CUDA schedule tuning** — `numr::runtime::cuda::tune` (`tuned`, `time_launches`) picks between launch alternatives that produce identical bits. It probes once per device and key, then caches the winner. Probes never run inside a graph capture. Set `NUMR_CUDA_TUNE` to `0`, `false`, or `off` to use the fixed defaults.
- **Embedded multi-arch fatbins** — `build.rs` compiles every kernel to a fatbin with native SASS per arch, plus `compute_75` and `compute_120` PTX for JIT. The fatbins are embedded with `include_bytes!`, so the binary reads no kernel file at run time.
- **`NUMR_CUDA_ARCH`** — selects the SASS archs: unset builds for the host GPU, a list such as `86,89` builds those archs, and `all` builds every supported arch. Use `all` for redistributable binaries.
- **CUDA kernels** — tensor-core WMMA GEMM with fused bias, activation, and residual epilogues, at several tile sizes. im2col + GEMM paths for `conv1d`, `conv2d`, and `conv_transpose1d`. A column-blocked `depthwise_conv2d`. A tiled transpose for strided copies. Serial and split kernels for dim reductions. A small-M F32 kernel for transposed weights.

### Changed

- **CUDA requirement** — the `cuda` feature needs CUDA 12.8 or newer, because the build always emits `compute_120` PTX. CUDA 12.8+ and 13.x both work.
- **CPU transcendental accuracy** — f64 `exp`, `exp2`, `expm1`, `sin`, `cos`, `tan`, and the hyperbolic family reach double precision. The f64 log family stays within 2 ulps. f32 `exp`, `exp2`, `expm1`, `cbrt`, `log`, and the hyperbolic family reach single precision. f32 `sin`, `cos`, `tan`, `atan`, `asin`, and `acos` stay within 2 ulps. f64 `exp`, `sinh`, and `cosh` cover the full representable domain.
- **CPU performance** — Rayon dispatch is gated on work size. Broadcast binary ops take a row-wise SIMD path. Strided copies coalesce dims and walk rows. FFT twiddle tables are cached. Strided `conv1d` is vectorized. The tiled F32 matmul reads a transposed B in place instead of copying it.
- **Dependencies** — the archived `paste` macro crate is replaced by its maintained fork `pastey`. The benchmarks use fluxbench 0.2.
- **CUDA performance** — RMSNorm uses a register-cached single pass with quad-packed loads. Norm kernels compile one fatbin per op. Softmax uses a flattened grid. Batched F32 GEMM and grouped F16/BF16 GEMM run on tiled and tensor-core kernels.

### Fixed

- **Determinism** — CPU element-wise kernels run per row, so a row's result no longer depends on how many rows share a call. The CPU matmul column split depends on shape only, never on thread count. CUDA conv kernel selection no longer depends on batch size.
- **Graph capture** — the allocator routes only the capturing thread to the arena. A failed `begin_capture` unfreezes the allocator. The CUDA index-bounds check and the Sobol warmup check no longer synchronize or misread state during another thread's capture. A missing Sobol cache entry returns an error instead of panicking.
- **Tuning races** — concurrent probes for one key run once, and the first cached value stays.
- **CUDA launch limits** — element-wise launches that overflow the grid and matmul launches over the shared-memory budget return an error instead of computing wrong elements.
- **Batch broadcasting** — `matmul_bias`, `matmul_bias_residual`, `fp8_matmul`, and `semiring_matmul` broadcast each operand's batch dims per index instead of wrapping.
- **Narrow-float accumulation** — CPU fused GEMM epilogues and every direct convolution kernel accumulate F16 and BF16 in F32, and F64 in F64.
- **Norm stability** — `layer_norm`, `group_norm`, and `fused_add_layer_norm` shift by a per-row reference before accumulating, on every backend. The WebGPU shaders keep that shift through compilation.
- **Special functions** — `bessel_i0` and `bessel_i1` no longer overflow early in the asymptotic branch. SIMD `pow` honors IEEE 754 identities for non-finite exponent products. f64 `pow` falls back to scalar for non-positive bases. CPU f64 softmax and logsumexp, and the CUDA softmax merge, handle all-masked rows. NEON f64 `gelu_mul` saturates `tanh` instead of dividing `exp(2x)`.
- **SIMD dispatch** — f64 AVX-512 kernels that use bitwise ops require AVX-512DQ, so AVX-512F-only CPUs no longer trap.
- **Autograd** — `conv1d` and `conv2d` input gradients are correct when input and output channel counts differ.
- **WMMA selection** — BF16 WMMA runs only on devices with native BF16 tensor cores (sm_80+). Padding and launch read the same predicate.
- **`dispatch_dtype!`** — a wildcard arm returns `Error::UnsupportedDType`, so downstream crates compile against the `#[non_exhaustive]` `DType`.
- **Feature gating** — builds without `f16` keep the non-half code in the clamp and `where` kernels.

---

## [0.7.0] - 2026-08-30

Tensors, linear algebra, FFT, and autograd behind one API on CPU, CUDA, and WebGPU.
Every kernel is written in-house — no cuBLAS, cuSOLVER, or MKL.

### Added

- **Tensors** — `Tensor<R>` generic over the backend. Broadcasting, zero-copy views (`reshape`, `transpose`, `slice`, `permute`), fallible constructors that never panic on allocation failure.
- **Backends** — CPU (`#[target_feature]` AVX-512 / AVX2+FMA / NEON, optional Rayon), CUDA (graph capture, arena allocator, kernel cache), WebGPU (WGSL per dtype). CPU and CUDA cover every dtype; WebGPU is F32 / I32 / U32 / Bool.
- **DTypes** — F64, F32, F16, BF16, FP8E4M3, FP8E5M2, I64, I32, I16, I8, U64, U32, U16, U8, Bool. Narrow dtypes accumulate in a wider type. WebGPU is F32 / I32 / U32 / Bool.
- **Element-wise and reductions** — unary, binary, scalar, compare, logical, conditional. Reductions over any axis set, cumulative ops, sorting with a NaN-aware total order, gather/scatter indexing.
- **Matmul** — batched and broadcast, tiled CPU kernel with a transposed-B path, fused GEMM epilogue, FP8, min-plus/max-plus semirings, einsum, 2:4 structured sparsity.
- **Linear algebra** — LU, QR, SVD, Cholesky, Schur, QZ, polar, eigen. Solvers, `lstsq`, inverse, `slogdet`, `cond`, `matrix_rank`. Matrix functions (`expm`, `logm`, `sqrtm`, `signm`, `funm`). Tucker, HOSVD, CP, tensor-train.
- **Iterative solvers** — CG, BiCGSTAB, CGS, GMRES, LGMRES, MINRES, QMR, Jacobi, SOR, sparse eigensolvers, `svds`, AMG.
- **FFT** — 1D / 2D / ND, forward and inverse. Bluestein covers arbitrary sizes on all three backends.
- **Convolution** — `conv1d`, `conv2d`, `depthwise_conv2d`, `conv_transpose1d` with native kernels and autograd on each.
- **Autograd** — reverse mode via `Var<R>` and `GradFn`, forward mode via `DualTensor`, gradient checkpointing. `backward` takes a needed-gradient mask so ops skip gradients the driver discards.
- **Random** — uniform, normal, seeded normal, advanced and multivariate distributions, Sobol sequences, Philox on GPU. Seeds reproduce per backend, not across backends.
- **Statistics and special functions** — quantiles, histograms, correlation, distance metrics, polynomials. Gamma, Bessel, Airy, Fresnel, elliptic, hypergeometric, orthogonal families.
- **Sparse** (`sparse`) — CSR, CSC, COO with conversions, element-wise ops, SpMM, SpMV, and sparse LU / QR with COLAMD ordering.
- **Distributed** (`distributed`, `nccl`) — a `Communicator` trait over NCCL, nexar, hierarchical, and no-op backends, plus process groups.

### Semantics

Behaviour a caller must know. These are contracts, not defaults.

- **Output dtype is a function of input dtypes, never input values.** `pow_scalar` on an integer tensor returns F64 unless the exponent is a whole non-negative number. `matmul_output_dtype` is public so a caller can size a bias against it.
- **Integer accumulators saturate** at the dtype's bound: `sum`, `prod`, `mean`, `cumsum`, `cumprod`, `matmul`, `scatter_reduce`.
- **Integer element-wise ops wrap**: `add`, `sub`, `mul`, and the fused forms.
- **Integer division by zero returns 0**, and `INT_MIN / -1` returns `INT_MIN`. Neither panics.
- **I8 matmul widens to I32.** `matmul_bias` on I8 takes an I32 bias and returns I32. The GEMM epilogue ops (`matmul_bias_activation`, `matmul_bias_residual`, and the backward form) reject I8 rather than read a wider bias buffer as I8.

### Notes

- `tests/backend_parity/` checks CUDA and WebGPU against CPU for every operation, at dtype-appropriate tolerances.
- WebGPU stays 32-bit by design. WGSL has no native F64.
- ROCm is planned.
