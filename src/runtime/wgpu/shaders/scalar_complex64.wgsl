// Complex64 operations with a real scalar

struct ScalarParams {
    numel: u32,
    scalar: f32,
}

@group(0) @binding(0) var<storage, read_write> scalar_a: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> scalar_out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> scalar_params: ScalarParams;

@compute @workgroup_size(256)
fn add_scalar_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < scalar_params.numel) {
        let z = scalar_a[idx];
        scalar_out[idx] = vec2<f32>(z.x + scalar_params.scalar, z.y);
    }
}

@compute @workgroup_size(256)
fn sub_scalar_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < scalar_params.numel) {
        let z = scalar_a[idx];
        scalar_out[idx] = vec2<f32>(z.x - scalar_params.scalar, z.y);
    }
}

@compute @workgroup_size(256)
fn rsub_scalar_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < scalar_params.numel) {
        let z = scalar_a[idx];
        scalar_out[idx] = vec2<f32>(scalar_params.scalar - z.x, -z.y);
    }
}

@compute @workgroup_size(256)
fn mul_scalar_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < scalar_params.numel) {
        let z = scalar_a[idx];
        scalar_out[idx] = z * scalar_params.scalar;
    }
}

@compute @workgroup_size(256)
fn div_scalar_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < scalar_params.numel) {
        let z = scalar_a[idx];
        scalar_out[idx] = z / scalar_params.scalar;
    }
}
