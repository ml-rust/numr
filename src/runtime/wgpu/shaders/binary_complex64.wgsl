// Complex64 binary operations

struct BinaryParams {
    numel: u32,
}

@group(0) @binding(0) var<storage, read> binary_a: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read> binary_b: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> binary_out: array<vec2<f32>>;
@group(0) @binding(3) var<uniform> binary_params: BinaryParams;

@compute @workgroup_size(256)
fn add_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < binary_params.numel) {
        binary_out[idx] = binary_a[idx] + binary_b[idx];
    }
}

@compute @workgroup_size(256)
fn sub_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < binary_params.numel) {
        binary_out[idx] = binary_a[idx] - binary_b[idx];
    }
}

@compute @workgroup_size(256)
fn mul_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < binary_params.numel) {
        binary_out[idx] = complex_mul(binary_a[idx], binary_b[idx]);
    }
}

@compute @workgroup_size(256)
fn div_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < binary_params.numel) {
        binary_out[idx] = complex_div(binary_a[idx], binary_b[idx]);
    }
}
