// Sparse linear algebra WGSL shaders
//
// Primitive operations for Gilbert-Peierls sparse LU factorization:
// - scatter: Copy sparse column into dense work vector
// - sparse_axpy: work[indices] -= work[source] * values
// - gather_clear: Extract values from work vector and clear
// - shift_pivot, divide_pivot: Finish a column of L with the pivot in U
// - clear: Zero out specific indices in work vector
//
// All kernels support offset+count for processing subsets of pre-allocated buffers.

// ============================================================================
// Scatter Kernel - f32 (with offset support)
// work[row_indices[offset + i]] = values[offset + i] for i in [0, count)
// ============================================================================

struct ScatterParams {
    offset: u32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> scatter_values_f32: array<f32>;
@group(0) @binding(1) var<storage, read> scatter_row_indices: array<i32>;
@group(0) @binding(2) var<storage, read_write> scatter_work_f32: array<f32>;
@group(0) @binding(3) var<uniform> scatter_params: ScatterParams;

@compute @workgroup_size(256)
fn sparse_scatter_offset_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let idx = gid.x;
    if (idx >= scatter_params.count) {
        return;
    }

    let global_idx = scatter_params.offset + idx;
    let row = scatter_row_indices[global_idx];
    scatter_work_f32[row] = scatter_values_f32[global_idx];
}

// Legacy scatter without offset (for backwards compatibility)
@group(0) @binding(0) var<storage, read> scatter_values_legacy: array<f32>;
@group(0) @binding(1) var<storage, read> scatter_indices_legacy: array<i32>;
@group(0) @binding(2) var<storage, read_write> scatter_work_legacy: array<f32>;

@compute @workgroup_size(256)
fn sparse_scatter_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let idx = gid.x;
    let nnz = arrayLength(&scatter_values_legacy);
    if (idx >= nnz) {
        return;
    }

    let row = scatter_indices_legacy[idx];
    scatter_work_legacy[row] = scatter_values_legacy[idx];
}

// ============================================================================
// Sparse column update - f32
// work[row_indices[offset + i]] -= work[source] * values[offset + i]
// `source` is a row above every row it updates, so it is only read here.
// ============================================================================

struct AxpyParams {
    offset: u32,
    count: u32,
    source: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> axpy_values_f32: array<f32>;
@group(0) @binding(1) var<storage, read> axpy_row_indices: array<i32>;
@group(0) @binding(2) var<storage, read_write> axpy_work_f32: array<f32>;
@group(0) @binding(3) var<uniform> axpy_params: AxpyParams;

@compute @workgroup_size(256)
fn sparse_axpy_offset_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let idx = gid_grid.x + gid_grid.y * nwg.x * 256u;
    if (idx >= axpy_params.count) {
        return;
    }

    let slot = axpy_params.offset + idx;
    let row = axpy_row_indices[slot];
    axpy_work_f32[row] -= axpy_work_f32[axpy_params.source] * axpy_values_f32[slot];
}

// ============================================================================
// Gather and Clear Kernel - f32
// output[offset + i] = work[row_indices[offset + i]], then work[...] = 0
// ============================================================================

struct GatherParams {
    offset: u32,
    count: u32,
    _pad1: u32,
    _pad2: u32,
}

@group(0) @binding(0) var<storage, read> gather_row_indices: array<i32>;
@group(0) @binding(1) var<storage, read_write> gather_work_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> gather_output_f32: array<f32>;
@group(0) @binding(3) var<uniform> gather_params: GatherParams;

@compute @workgroup_size(256)
fn sparse_gather_clear_offset_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let idx = gid_grid.x + gid_grid.y * nwg.x * 256u;
    if (idx >= gather_params.count) {
        return;
    }

    let slot = gather_params.offset + idx;
    let row = gather_row_indices[slot];
    gather_output_f32[slot] = gather_work_f32[row];
    gather_work_f32[row] = 0.0;
}

// ============================================================================
// Pivot replacement - f32
// A pivot smaller than the threshold becomes the shift, keeping its sign
// ============================================================================

struct PivotShiftParams {
    slot: u32,
    threshold: f32,
    shift: f32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read_write> pivot_shift_values: array<f32>;
@group(0) @binding(1) var<uniform> pivot_shift_params: PivotShiftParams;

@compute @workgroup_size(1)
fn sparse_shift_pivot_f32() {
    let pivot = pivot_shift_values[pivot_shift_params.slot];
    if (abs(pivot) < pivot_shift_params.threshold) {
        pivot_shift_values[pivot_shift_params.slot] =
            select(pivot_shift_params.shift, -pivot_shift_params.shift, pivot < 0.0);
    }
}

// ============================================================================
// Divide by Pivot Kernel - f32
// output[offset + i] /= pivots[slot]
// ============================================================================

struct DivideParams {
    offset: u32,
    count: u32,
    slot: u32,
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> divide_pivots_f32: array<f32>;
@group(0) @binding(1) var<storage, read_write> divide_output_f32: array<f32>;
@group(0) @binding(2) var<uniform> divide_params: DivideParams;

@compute @workgroup_size(256)
fn sparse_divide_pivot_offset_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let idx = gid_grid.x + gid_grid.y * nwg.x * 256u;
    if (idx >= divide_params.count) {
        return;
    }
    divide_output_f32[divide_params.offset + idx] /= divide_pivots_f32[divide_params.slot];
}

// ============================================================================
// Clear Kernel - f32 (with offset support)
// work[row_indices[offset + i]] = 0
// ============================================================================

struct ClearParams {
    offset: u32,
    count: u32,
}

@group(0) @binding(0) var<uniform> clear_params: ClearParams;
@group(0) @binding(1) var<storage, read_write> clear_work_f32: array<f32>;
@group(0) @binding(2) var<storage, read> clear_row_indices: array<i32>;

@compute @workgroup_size(256)
fn sparse_clear_offset_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let idx = gid.x;
    if (idx >= clear_params.count) {
        return;
    }

    let global_idx = clear_params.offset + idx;
    let row = clear_row_indices[global_idx];
    clear_work_f32[row] = 0.0;
}

// Legacy clear without offset
@group(0) @binding(0) var<storage, read_write> clear_work_legacy: array<f32>;
@group(0) @binding(1) var<storage, read> clear_indices_legacy: array<i32>;

@compute @workgroup_size(256)
fn sparse_clear_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let idx = gid.x;
    let nnz = arrayLength(&clear_indices_legacy);
    if (idx >= nnz) {
        return;
    }

    let row = clear_indices_legacy[idx];
    clear_work_legacy[row] = 0.0;
}

// ============================================================================
// CSC Triangular Solve Kernels (for LU solve with CSC factors)
// ============================================================================

// One level of a triangular solve with columns: x[j] = b[j] / T[j,j], then
// b[i] -= T[i,j] * x[j] for the other rows i of column j. Columns of one level
// never update each other, but they may update the same later row, so the
// subtraction is a compare-and-swap loop.
struct TrsvCscParams {
    level_offset: u32,  // Offset into level_cols
    level_size: u32,    // Number of columns in this level
    unit_diagonal: u32, // 1 = the diagonal is one and not stored
    _pad: u32,
}

@group(0) @binding(0) var<storage, read> trsv_level_cols: array<i32>;
@group(0) @binding(1) var<storage, read> trsv_col_ptrs: array<i32>;
@group(0) @binding(2) var<storage, read> trsv_row_indices: array<i32>;
@group(0) @binding(3) var<storage, read> trsv_values: array<f32>;
@group(0) @binding(4) var<storage, read_write> trsv_b: array<atomic<u32>>;
@group(0) @binding(5) var<uniform> trsv_params: TrsvCscParams;

@compute @workgroup_size(256)
fn sparse_trsv_csc_level_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let idx = gid_grid.x + gid_grid.y * nwg.x * 256u;
    if (idx >= trsv_params.level_size) {
        return;
    }

    let col = trsv_level_cols[trsv_params.level_offset + idx];
    let col_start = trsv_col_ptrs[col];
    let col_end = trsv_col_ptrs[col + 1];

    var x = bitcast<f32>(atomicLoad(&trsv_b[col]));
    if (trsv_params.unit_diagonal == 0u) {
        for (var slot = col_start; slot < col_end; slot = slot + 1) {
            if (trsv_row_indices[slot] == col) {
                x = x / trsv_values[slot];
                break;
            }
        }
        atomicStore(&trsv_b[col], bitcast<u32>(x));
    }

    for (var slot = col_start; slot < col_end; slot = slot + 1) {
        let row = trsv_row_indices[slot];
        if (row == col) {
            continue;
        }
        let change = trsv_values[slot] * x;
        var old = atomicLoad(&trsv_b[row]);
        loop {
            let wanted = bitcast<u32>(bitcast<f32>(old) - change);
            let result = atomicCompareExchangeWeak(&trsv_b[row], old, wanted);
            if (result.exchanged) {
                break;
            }
            old = result.old_value;
        }
    }
}

// Apply row permutation: y[i] = b[perm[i]]
struct ApplyPermParams {
    n: u32,
    _pad1: u32,
    _pad2: u32,
    _pad3: u32,
}

@group(0) @binding(0) var<storage, read> apply_perm_b: array<f32>;
@group(0) @binding(1) var<storage, read> apply_perm_perm: array<i32>;
@group(0) @binding(2) var<storage, read_write> apply_perm_y: array<f32>;
@group(0) @binding(3) var<uniform> apply_perm_params: ApplyPermParams;

@compute @workgroup_size(256)
fn apply_row_perm_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let i = gid.x;
    if (i >= apply_perm_params.n) {
        return;
    }

    let src_idx = apply_perm_perm[i];
    apply_perm_y[i] = apply_perm_b[src_idx];
}

// ============================================================================
// Find Pivot Kernel - f32
// Parallel reduction to find max |work[start..end]|
// Uses two-phase approach: first find local maxes, then reduce
// ============================================================================

struct PivotParams {
    start: u32,
    end: u32,
}

@group(0) @binding(0) var<uniform> pivot_params: PivotParams;
@group(0) @binding(1) var<storage, read> pivot_work_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> pivot_max_vals: array<f32>;
@group(0) @binding(3) var<storage, read_write> pivot_max_indices: array<u32>;

var<workgroup> shared_vals: array<f32, 256>;
var<workgroup> shared_indices: array<u32, 256>;

@compute @workgroup_size(256)
fn sparse_find_pivot_f32(@builtin(global_invocation_id) gid: vec3<u32>,
                         @builtin(local_invocation_id) lid: vec3<u32>,
                         @builtin(workgroup_id) wid: vec3<u32>) {
    let global_idx = pivot_params.start + gid.x;
    let local_idx = lid.x;

    // Load into shared memory
    if (global_idx < pivot_params.end) {
        shared_vals[local_idx] = abs(pivot_work_f32[global_idx]);
        shared_indices[local_idx] = global_idx;
    } else {
        shared_vals[local_idx] = 0.0;
        shared_indices[local_idx] = pivot_params.start;
    }
    workgroupBarrier();

    // Parallel reduction in shared memory
    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (local_idx < s) {
            if (shared_vals[local_idx + s] > shared_vals[local_idx]) {
                shared_vals[local_idx] = shared_vals[local_idx + s];
                shared_indices[local_idx] = shared_indices[local_idx + s];
            }
        }
        workgroupBarrier();
    }

    // Write workgroup result
    if (local_idx == 0u) {
        pivot_max_vals[wid.x] = shared_vals[0];
        pivot_max_indices[wid.x] = shared_indices[0];
    }
}

// ============================================================================
// Swap Rows Kernel - f32
// Swaps work[row_a] <-> work[row_b] and perm[row_a] <-> perm[row_b]
// Single-threaded operation (small data)
// ============================================================================

struct SwapParams {
    row_a: u32,
    row_b: u32,
}

@group(0) @binding(0) var<uniform> swap_params: SwapParams;
@group(0) @binding(1) var<storage, read_write> swap_work_f32: array<f32>;
@group(0) @binding(2) var<storage, read_write> swap_perm: array<u32>;

@compute @workgroup_size(1)
fn sparse_swap_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (swap_params.row_a != swap_params.row_b) {
        let tmp_work = swap_work_f32[swap_params.row_a];
        swap_work_f32[swap_params.row_a] = swap_work_f32[swap_params.row_b];
        swap_work_f32[swap_params.row_b] = tmp_work;

        let tmp_perm = swap_perm[swap_params.row_a];
        swap_perm[swap_params.row_a] = swap_perm[swap_params.row_b];
        swap_perm[swap_params.row_b] = tmp_perm;
    }
}

// ============================================================================
// Sparse QR Factorization Kernels (F32 only)
// ============================================================================

// Apply Householder reflector: fused dot + axpy
// work[v_start..v_start+v_len] -= tau * (v^T * work[v_start..]) * v
// Single workgroup, shared memory reduction for dot product
struct QrReflectorParams {
    v_start: u32,
    v_len: u32,
    v_offset: u32,  // Where v starts in its buffer
    tau_index: u32,
}

@group(0) @binding(0) var<storage, read> qr_reflector_v: array<f32>;
@group(0) @binding(1) var<storage, read> qr_reflector_tau: array<f32>;
@group(0) @binding(2) var<storage, read_write> qr_reflector_work: array<f32>;
@group(0) @binding(3) var<uniform> qr_reflector_params: QrReflectorParams;

var<workgroup> qr_dot_partial: array<f32, 256>;

@compute @workgroup_size(256)
fn sparse_qr_apply_reflector_f32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let v_start = qr_reflector_params.v_start;
    let v_len = qr_reflector_params.v_len;
    let v_offset = qr_reflector_params.v_offset;
    let tau = qr_reflector_tau[qr_reflector_params.tau_index];

    if (tau == 0.0) { return; }

    // Phase 1: dot product
    var my_sum: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= v_len) { break; }
        my_sum += qr_reflector_v[v_offset + i] * qr_reflector_work[v_start + i];
        i += 256u;
    }
    qr_dot_partial[tid] = my_sum;
    workgroupBarrier();

    // Reduction
    var s = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            qr_dot_partial[tid] += qr_dot_partial[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    let scale = tau * qr_dot_partial[0];

    // Phase 2: axpy
    i = tid;
    loop {
        if (i >= v_len) { break; }
        qr_reflector_work[v_start + i] -= scale * qr_reflector_v[v_offset + i];
        i += 256u;
    }
}

// Norm: compute ||work[start..start+count]||^2
struct QrNormParams {
    start: u32,
    count: u32,
}

@group(0) @binding(0) var<storage, read> qr_norm_work: array<f32>;
@group(0) @binding(1) var<storage, read_write> qr_norm_result: array<f32>;
@group(0) @binding(2) var<uniform> qr_norm_params: QrNormParams;

var<workgroup> qr_norm_partial: array<f32, 256>;

@compute @workgroup_size(256)
fn sparse_qr_norm_f32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let start = qr_norm_params.start;
    let count = qr_norm_params.count;

    var my_sum: f32 = 0.0;
    var i = tid;
    loop {
        if (i >= count) { break; }
        let val = qr_norm_work[start + i];
        my_sum += val * val;
        i += 256u;
    }
    qr_norm_partial[tid] = my_sum;
    workgroupBarrier();

    var s = 128u;
    loop {
        if (s == 0u) { break; }
        if (tid < s) {
            qr_norm_partial[tid] += qr_norm_partial[tid + s];
        }
        workgroupBarrier();
        s = s >> 1u;
    }

    if (tid == 0u) {
        qr_norm_result[0] = qr_norm_partial[0];
    }
}

// Householder: compute Householder vector from work[start..m]
//
// Tolerance 1e-30: well below f32 machine epsilon (~1e-7). Matches CPU
// implementation (algorithm.rs:226,238). Detects truly zero columns without
// false positives from normal floating-point roundoff.
struct QrHouseholderParams {
    start: u32,
    m: u32,
}

@group(0) @binding(0) var<storage, read> qr_hh_work: array<f32>;
@group(0) @binding(1) var<storage, read> qr_hh_norm_sq: array<f32>;
@group(0) @binding(2) var<storage, read_write> qr_hh_out_v: array<f32>;
@group(0) @binding(3) var<storage, read_write> qr_hh_out_tau: array<f32>;
@group(0) @binding(4) var<storage, read_write> qr_hh_out_diag: array<f32>;
@group(0) @binding(5) var<uniform> qr_hh_params: QrHouseholderParams;

var<workgroup> qr_hh_ctrl: array<f32, 4>; // [sigma, tau, diag, inv_v_start]

@compute @workgroup_size(256)
fn sparse_qr_householder_f32(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let start = qr_hh_params.start;
    let m = qr_hh_params.m;
    let v_len = m - start;

    if (tid == 0u) {
        let norm_sq = qr_hh_norm_sq[0];
        let norm = sqrt(norm_sq);

        if (norm < 1e-30) {
            qr_hh_ctrl[0] = 0.0; qr_hh_ctrl[1] = 0.0;
            qr_hh_ctrl[2] = 0.0; qr_hh_ctrl[3] = 0.0;
        } else {
            let x0 = qr_hh_work[start];
            var sigma: f32;
            if (x0 >= 0.0) { sigma = -norm; } else { sigma = norm; }
            let v_start_val = x0 - sigma;

            if (abs(v_start_val) < 1e-30) {
                qr_hh_ctrl[0] = sigma; qr_hh_ctrl[1] = 0.0;
                qr_hh_ctrl[2] = sigma; qr_hh_ctrl[3] = 0.0;
            } else {
                qr_hh_ctrl[0] = sigma;
                qr_hh_ctrl[1] = -v_start_val / sigma;
                qr_hh_ctrl[2] = sigma;
                qr_hh_ctrl[3] = 1.0 / v_start_val;
            }
        }
    }
    workgroupBarrier();

    let tau = qr_hh_ctrl[1];
    let inv_v_start = qr_hh_ctrl[3];

    if (tid == 0u) {
        qr_hh_out_tau[0] = tau;
        qr_hh_out_diag[0] = qr_hh_ctrl[2];
    }
    workgroupBarrier(); // Ensure scalar writes complete before output loop

    var i = tid;
    loop {
        if (i >= v_len) { break; }
        if (tau == 0.0) {
            if (i == 0u) { qr_hh_out_v[i] = 1.0; } else { qr_hh_out_v[i] = 0.0; }
        } else {
            if (i == 0u) { qr_hh_out_v[i] = 1.0; } else { qr_hh_out_v[i] = qr_hh_work[start + i] * inv_v_start; }
        }
        i += 256u;
    }
}

// Extract R off-diagonal: copy work[0..count] to output
struct QrExtractRParams {
    count: u32,
    _alignment: u32, // WGSL uniform buffer 8-byte minimum alignment
}

@group(0) @binding(0) var<storage, read> qr_extract_work: array<f32>;
@group(0) @binding(1) var<storage, read_write> qr_extract_output: array<f32>;
@group(0) @binding(2) var<uniform> qr_extract_params: QrExtractRParams;

@compute @workgroup_size(256)
fn sparse_qr_extract_r_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let i = gid.x;
    if (i < qr_extract_params.count) {
        qr_extract_output[i] = qr_extract_work[i];
    }
}

// Clear work vector: work[0..n] = 0
struct QrClearParams {
    n: u32,
    _alignment: u32, // WGSL uniform buffer 8-byte minimum alignment
}

@group(0) @binding(0) var<storage, read_write> qr_clear_work: array<f32>;
@group(0) @binding(1) var<uniform> qr_clear_params: QrClearParams;

@compute @workgroup_size(256)
fn sparse_qr_clear_f32(
    @builtin(global_invocation_id) gid_grid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    // Linear thread index over the 2-D dispatch grid.
    let gid = vec3<u32>(gid_grid.x + gid_grid.y * nwg.x * 256u, 0u, 0u);
    let i = gid.x;
    if (i < qr_clear_params.n) {
        qr_clear_work[i] = 0.0;
    }
}
