// Complex64 broadcast binary operations

struct BroadcastBinaryParams {
    numel: u32,
    ndim: u32,
}

@group(0) @binding(0) var<storage, read> broadcast_a: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> broadcast_b: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> broadcast_out: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> broadcast_a_strides: array<u32>;
@group(0) @binding(4) var<storage, read_write> broadcast_b_strides: array<u32>;
@group(0) @binding(5) var<storage, read_write> broadcast_out_strides: array<u32>;
@group(0) @binding(6) var<uniform> broadcast_params: BroadcastBinaryParams;

// Where element `idx` of the output reads each operand.
fn broadcast_offsets(idx: u32) -> vec2<u32> {
    var remaining = idx;
    var offsets = vec2<u32>(0u, 0u);
    for (var d: u32 = 0u; d < broadcast_params.ndim; d = d + 1u) {
        let stride = broadcast_out_strides[d];
        let coord = remaining / stride;
        remaining = remaining % stride;
        offsets = offsets + coord * vec2<u32>(broadcast_a_strides[d], broadcast_b_strides[d]);
    }
    return offsets;
}

@compute @workgroup_size(256)
fn broadcast_add_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= broadcast_params.numel) { return; }
    let at = broadcast_offsets(idx);
    broadcast_out[idx] = broadcast_a[at.x] + broadcast_b[at.y];
}

@compute @workgroup_size(256)
fn broadcast_sub_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= broadcast_params.numel) { return; }
    let at = broadcast_offsets(idx);
    broadcast_out[idx] = broadcast_a[at.x] - broadcast_b[at.y];
}

@compute @workgroup_size(256)
fn broadcast_mul_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= broadcast_params.numel) { return; }
    let at = broadcast_offsets(idx);
    broadcast_out[idx] = complex_mul(broadcast_a[at.x], broadcast_b[at.y]);
}

@compute @workgroup_size(256)
fn broadcast_div_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx >= broadcast_params.numel) { return; }
    let at = broadcast_offsets(idx);
    broadcast_out[idx] = complex_div(broadcast_a[at.x], broadcast_b[at.y]);
}
