// Complex products, quotients, magnitudes and angles, prepended to the shaders that call them.

fn complex_hypot(z: vec2<f32>) -> f32 {
    let ax = abs(z.x);
    let ay = abs(z.y);
    // Check infinity before max() because WGSL max(inf, NaN) is implementation-defined.
    if ((bitcast<u32>(ax) & 0x7fffffffu) == 0x7f800000u
        || (bitcast<u32>(ay) & 0x7fffffffu) == 0x7f800000u) {
        return bitcast<f32>(0x7f800000u);
    }
    let hi = max(ax, ay);
    let lo = min(ax, ay);
    if (hi == 0.0) {
        return 0.0;
    }
    let r = lo / hi;
    return hi * sqrt(1.0 + r * r);
}

fn complex_mul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Smith's scaled complex division avoiding overflow/underflow; returns (NaN, NaN) at 0.
fn complex_div(a_in: vec2<f32>, b_in: vec2<f32>) -> vec2<f32> {
    if (b_in.x == 0.0 && b_in.y == 0.0) {
        let nan = bitcast<f32>(0x7fc00000u);
        return vec2<f32>(nan, nan);
    }
    var a = a_in;
    var b = b_in;
    if (max(abs(b.x), abs(b.y)) > 8.507059173e37) {
        a = a * 0.5;
        b = b * 0.5;
    }
    if (abs(b.x) >= abs(b.y)) {
        let r = b.y / b.x;
        let denom = b.x + b.y * r;
        return vec2<f32>((a.x + a.y * r) / denom, (a.y - a.x * r) / denom);
    }
    let r = b.x / b.y;
    let denom = b.y + b.x * r;
    return vec2<f32>((a.x * r + a.y) / denom, (a.y * r - a.x) / denom);
}

fn complex_angle(z: vec2<f32>) -> f32 {
    return atan2(z.y, z.x);
}

