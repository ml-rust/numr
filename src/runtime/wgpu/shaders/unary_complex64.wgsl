// Complex64 unary operations

struct UnaryParams {
    numel: u32,
}

@group(0) @binding(0) var<storage, read_write> unary_a: array<vec2<f32>>;
@group(0) @binding(1) var<storage, read_write> unary_out: array<vec2<f32>>;
@group(0) @binding(2) var<uniform> unary_params: UnaryParams;

// The principal square root. The smaller part comes from the larger one, as
// |z| - |re| cancels.
fn complex_sqrt(z: vec2<f32>) -> vec2<f32> {
    if ((bitcast<u32>(z.y) & 0x7fffffffu) == 0x7f800000u) {
        return vec2<f32>(bitcast<f32>(0x7f800000u), z.y);
    }
    var sz = z;
    var unscale = 1.0;
    if (max(abs(z.x), abs(z.y)) > 8.507059173e37) {
        sz = z * 0.25;
        unscale = 2.0;
    }
    let larger = sqrt((complex_hypot(sz) + abs(sz.x)) / 2.0);
    if (larger == 0.0) {
        return vec2<f32>(0.0, z.y);
    }
    let smaller = abs(sz.y) / (2.0 * larger);
    let ul = larger * unscale;
    let us = smaller * unscale;
    // The sign bit, so that a negative zero counts as negative.
    let sign = select(1.0, -1.0, (bitcast<u32>(z.y) >> 31u) == 1u);
    if (z.x >= 0.0) {
        return vec2<f32>(ul, sign * us);
    }
    return vec2<f32>(us, sign * ul);
}

@compute @workgroup_size(256)
fn neg_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < unary_params.numel) {
        let z = unary_a[idx];
        unary_out[idx] = -z;
    }
}

@compute @workgroup_size(256)
fn square_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < unary_params.numel) {
        let z = unary_a[idx];
        unary_out[idx] = complex_mul(z, z);
    }
}

@compute @workgroup_size(256)
fn recip_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < unary_params.numel) {
        let z = unary_a[idx];
        unary_out[idx] = complex_div(vec2<f32>(1.0, 0.0), z);
    }
}

@compute @workgroup_size(256)
fn exp_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < unary_params.numel) {
        let z = unary_a[idx];
        unary_out[idx] = exp(z.x) * vec2<f32>(cos(z.y), sin(z.y));
    }
}

@compute @workgroup_size(256)
fn log_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < unary_params.numel) {
        let z = unary_a[idx];
        unary_out[idx] = vec2<f32>(log(complex_hypot(z)), complex_angle(z));
    }
}

@compute @workgroup_size(256)
fn sqrt_complex64(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
) {
    let idx = gid.x + gid.y * nwg.x * 256u;
    if (idx < unary_params.numel) {
        let z = unary_a[idx];
        unary_out[idx] = complex_sqrt(z);
    }
}
