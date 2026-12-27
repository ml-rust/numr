// The Schur form, and what is computed through it: eigenvectors, the complex
// form, the generalized form of a pair (QZ), square root and logarithm. Then
// the Jacobi iterations for singular values and for symmetric matrices.
//
// Every routine works in one buffer `w` of [n, n] blocks followed by rows of n,
// which `linalg/impl_generic/dense.rs` lays out, and two numbers: a STATUS and
// the eigenvalue it is about. n is not 0.
//
// F32 only. The CUDA version is `kernels/linalg_dense.cuh`; keep the two in step.

struct Params {
    n: u32,
    // The longer side, for dense_svd only.
    m: u32,
}

@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<uniform> params: Params;

const NOT_FINITE: i32 = 1;
const NO_CONVERGENCE: i32 = 2;
const NEGATIVE: i32 = 3;
const SINGULAR: i32 = 4;
const NO_ROOT: i32 = 5;

const EPS: f32 = 1.1920929e-7;
const TINY: f32 = 1.17549435e-38;
// Room above this for a division by EPS squared.
const HIGH: f32 = 1e12;

// sign() is 0 for 0, which this must not be.
fn sign_as(size: f32, like: f32) -> f32 {
    return select(abs(size), -abs(size), like < 0.0);
}

fn hypot(a: f32, b: f32) -> f32 {
    let m = max(abs(a), abs(b));
    if (m == 0.0) { return 0.0; }
    let x = a / m;
    let y = b / m;
    return m * sqrt(x * x + y * y);
}

fn cabs(a: vec2<f32>) -> f32 { return hypot(a.x, a.y); }
fn cconj(a: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x, -a.y); }
fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    let m = max(abs(b.x), abs(b.y));
    let x = b.x / m;
    let y = b.y / m;
    let d = x * x + y * y;
    return vec2<f32>((a.x * x + a.y * y) / d / m, (a.y * x - a.x * y) / d / m);
}
// The principal root.
fn croot(a: vec2<f32>) -> vec2<f32> {
    let m = cabs(a);
    if (m == 0.0) { return vec2<f32>(0.0, 0.0); }
    let t = sqrt(m / 2.0 + abs(a.x) / 2.0);
    if (a.x >= 0.0) { return vec2<f32>(t, a.y / t / 2.0); }
    return vec2<f32>(abs(a.y) / t / 2.0, sign_as(t, a.y));
}

// Divide the `count` elements at `at` by a power of 2 near its largest element and return
// that power, or 0 when an element is not finite.
fn scale_down(at: u32, count: u32) -> f32 {
    var m = 0.0;
    for (var i = 0u; i < count; i++) {
        let v = abs(w[at + i]);
        // The bits, as WGSL may assume that no NaN exists.
        if ((bitcast<u32>(v) & 0x7f800000u) == 0x7f800000u) { return 0.0; }
        m = max(m, v);
    }
    var size = 1.0;
    if (m == 0.0) { return size; }
    while (size < m / 2.0) { size *= 2.0; }
    while (size > m && size > TINY * 2.0) { size /= 2.0; }
    for (var i = 0u; i < count; i++) { w[at + i] /= size; }
    return size;
}

fn scale_up(at: u32, n: u32, size: f32) {
    for (var i = 0u; i < n * n; i++) { w[at + i] *= size; }
}

fn identity(at: u32, n: u32) {
    for (var i = 0u; i < n * n; i++) { w[at + i] = select(0.0, 1.0, i % (n + 1u) == 0u); }
}

// The turn (c, s) that takes (x, y) to (r, 0).
fn rotation(x: f32, y: f32) -> vec2<f32> {
    let r = hypot(x, y);
    if (r == 0.0) { return vec2<f32>(1.0, 0.0); }
    return vec2<f32>(x / r, y / r);
}

fn rotate_columns(at: u32, n: u32, i: u32, j: u32, t: vec2<f32>) {
    for (var k = 0u; k < n; k++) {
        let x = w[at + k * n + i];
        let y = w[at + k * n + j];
        w[at + k * n + i] = t.x * x + t.y * y;
        w[at + k * n + j] = t.x * y - t.y * x;
    }
}

fn rotate_rows(at: u32, n: u32, i: u32, j: u32, t: vec2<f32>) {
    for (var k = 0u; k < n; k++) {
        let x = w[at + i * n + k];
        let y = w[at + j * n + k];
        w[at + i * n + k] = t.x * x + t.y * y;
        w[at + j * n + k] = t.x * y - t.y * x;
    }
}

// Turn the `len` elements x at `v` into the vector of the reflection
// I - beta v v' that takes x to (first, 0, ..). Returns (beta, first), beta 0
// when x is that already.
fn reflector(v: u32, len: u32) -> vec2<f32> {
    var below = 0.0;
    for (var i = 1u; i < len; i++) { below = max(below, abs(w[v + i])); }
    if (below == 0.0) { return vec2<f32>(0.0, w[v]); }
    let size = max(below, abs(w[v]));
    var sum = 0.0;
    for (var i = 0u; i < len; i++) {
        let x = w[v + i] / size;
        w[v + i] = x;
        sum += x * x;
    }
    let norm = sign_as(sqrt(sum), w[v]);
    let first = w[v] + norm;
    w[v] = first;
    return vec2<f32>(1.0 / (norm * first), -norm * size);
}

// Apply the reflection at `v` to rows `row..row + len`, from column `from_` on.
fn reflect_rows(at: u32, n: u32, v: u32, row: u32, len: u32, beta: f32, from_: u32) {
    for (var j = from_; j < n; j++) {
        var dot = 0.0;
        for (var i = 0u; i < len; i++) { dot += w[v + i] * w[at + (row + i) * n + j]; }
        dot *= beta;
        for (var i = 0u; i < len; i++) { w[at + (row + i) * n + j] -= dot * w[v + i]; }
    }
}

// Apply the reflection at `v` to columns `col..col + len` of the first `rows` rows.
fn reflect_columns(at: u32, n: u32, v: u32, col: u32, len: u32, beta: f32, rows: u32) {
    for (var i = 0u; i < rows; i++) {
        var dot = 0.0;
        for (var k = 0u; k < len; k++) { dot += w[v + k] * w[at + i * n + col + k]; }
        dot *= beta;
        for (var k = 0u; k < len; k++) { w[at + i * n + col + k] -= dot * w[v + k]; }
    }
}

fn hessenberg(h: u32, z: u32, v: u32, n: u32) {
    for (var k = 0u; k + 2u < n; k++) {
        let len = n - k - 1u;
        for (var i = 0u; i < len; i++) { w[v + i] = w[h + (k + 1u + i) * n + k]; }
        let r = reflector(v, len);
        if (r.x == 0.0) { continue; }
        reflect_rows(h, n, v, k + 1u, len, r.x, k + 1u);
        w[h + (k + 1u) * n + k] = r.y;
        for (var i = k + 2u; i < n; i++) { w[h + i * n + k] = 0.0; }
        reflect_columns(h, n, v, k + 1u, len, r.x, n);
        reflect_columns(z, n, v, k + 1u, len, r.x, n);
    }
}

// One implicit double-shift step on the unreduced rows start..end, at least 3.
fn schur_step(h: u32, z: u32, v: u32, n: u32, start: u32, end: u32, iteration: u32) {
    let last = end - 1u;
    // The sum and the product of the two shifts, the eigenvalues of the last
    // 2x2 block. Now and then another pair, for the matrices this one cycles on.
    var sum: f32;
    var product: f32;
    if (iteration % 10u == 0u) {
        let s = abs(w[h + last * n + last - 1u]) + abs(w[h + (last - 1u) * n + last - 2u]);
        let x = w[h + last * n + last] + 0.75 * s;
        sum = 2.0 * x;
        product = x * x + 0.4375 * s * s;
    } else {
        let p = w[h + (last - 1u) * n + last - 1u];
        let q = w[h + last * n + last];
        sum = p + q;
        product = p * q - w[h + (last - 1u) * n + last] * w[h + last * n + last - 1u];
    }

    // The step may start below two small subdiagonal elements in a row.
    var m = end - 3u;
    var f: vec3<f32>;
    loop {
        let p = w[h + m * n + m];
        let q = w[h + (m + 1u) * n + m + 1u];
        f = vec3<f32>(
            (p * p - sum * p + product) / w[h + (m + 1u) * n + m] + w[h + m * n + m + 1u],
            p + q - sum,
            w[h + (m + 2u) * n + m + 1u],
        );
        let size = abs(f.x) + abs(f.y) + abs(f.z);
        if (size > 0.0) { f = f / size; }
        if (m <= start) { break; }
        let spill = abs(w[h + m * n + m - 1u]) * (abs(f.y) + abs(f.z));
        let near = abs(w[h + (m - 1u) * n + m - 1u]) + abs(p) + abs(q);
        if (spill <= EPS * abs(f.x) * near) { break; }
        m--;
    }

    for (var k = m; k < last; k++) {
        let len = min(end - k, 3u);
        if (k == m) {
            w[v] = f.x;
            w[v + 1u] = f.y;
            w[v + 2u] = f.z;
        } else {
            for (var i = 0u; i < len; i++) { w[v + i] = w[h + (k + i) * n + k - 1u]; }
        }
        let r = reflector(v, len);
        if (r.x == 0.0) { continue; }
        if (k > m) {
            w[h + k * n + k - 1u] = r.y;
            for (var i = 1u; i < len; i++) { w[h + (k + i) * n + k - 1u] = 0.0; }
        } else if (k > start) {
            // Its other elements stay below the rounding error, as tested above.
            w[h + k * n + k - 1u] *= 1.0 - r.x * w[v] * w[v];
        }
        reflect_rows(h, n, v, k, len, r.x, k);
        reflect_columns(h, n, v, k, len, r.x, min(end, k + 4u));
        reflect_columns(z, n, v, k, len, r.x, n);
    }
}

// Reduce the block at `h`, whose elements are at most about 1, to its real
// Schur form and write the orthogonal factor to `z`. Returns a status.
fn schur_form(h: u32, z: u32, v: u32, n: u32) -> i32 {
    identity(z, n);
    hessenberg(h, z, v, n);
    var norm = 0.0;
    for (var i = 0u; i < n * n; i++) { norm += abs(w[h + i]); }
    norm /= f32(n);

    // Rows from `end` on are finished.
    var end = n;
    var iterations = 0u;
    while (end > 1u) {
        var start = end - 1u;
        for (; start > 0u; start--) {
            var near = abs(w[h + (start - 1u) * n + start - 1u]) + abs(w[h + start * n + start]);
            if (near == 0.0) { near = norm; }
            if (abs(w[h + start * n + start - 1u]) <= EPS * near) {
                w[h + start * n + start - 1u] = 0.0;
                break;
            }
        }
        if (end - start <= 2u) {
            end = start;
            iterations = 0u;
            continue;
        }
        iterations++;
        if (iterations > 300u) { return NO_CONVERGENCE; }
        schur_step(h, z, v, n, start, end, iterations);
    }

    // Turn every 2x2 block with real eigenvalues into a triangular one.
    for (var i = 0u; i + 1u < n; i++) {
        let c = w[h + (i + 1u) * n + i];
        if (c == 0.0) { continue; }
        let half = (w[h + i * n + i] - w[h + (i + 1u) * n + i + 1u]) / 2.0;
        let square = half * half + w[h + i * n + i + 1u] * c;
        if (square < 0.0) { continue; }
        // (A - d, c) for the eigenvalue farther from d is its eigenvector.
        let turn = rotation(half + sign_as(sqrt(square), half), c);
        rotate_rows(h, n, i, i + 1u, turn);
        rotate_columns(h, n, i, i + 1u, turn);
        rotate_columns(z, n, i, i + 1u, turn);
        w[h + (i + 1u) * n + i] = 0.0;
    }
    return 0;
}

// Blocks A -> T, Z; rows: scratch, status.
@compute @workgroup_size(1)
fn dense_schur() {
    let n = params.n;
    let z = n * n;
    let v = 2u * n * n;
    let size = scale_down(0u, n * n);
    var status = NOT_FINITE;
    if (size != 0.0) {
        status = schur_form(0u, z, v, n);
        scale_up(0u, n, size);
    }
    w[v + n] = f32(status);
}

// Solve (T - value) y = 0 for the block at `k` upwards, y in the rows `yr` and
// `yi`. Pivots smaller than `smallest` count as that.
fn eigenvector(n: u32, k: u32, pair: bool, value: vec2<f32>, smallest: f32, yr: u32, yi: u32) {
    for (var i = 0u; i < n; i++) {
        w[yr + i] = 0.0;
        w[yi + i] = 0.0;
    }
    var end = k + 1u;
    w[yr + k] = 1.0;
    if (pair) {
        // The block's own row: c y0 + (d - value) y1 = 0.
        w[yr + k] = value.x - w[(k + 1u) * n + k + 1u];
        w[yi + k] = value.y;
        w[yr + k + 1u] = w[(k + 1u) * n + k];
        end = k + 2u;
    }
    var i = k;
    while (i > 0u) {
        var block = false;
        if (i > 1u) { block = w[(i - 1u) * n + i - 2u] != 0.0; }
        let top = select(i - 1u, i - 2u, block);
        var r0 = vec2<f32>(0.0, 0.0);
        var r1 = vec2<f32>(0.0, 0.0);
        for (var j = i; j < end; j++) {
            let y = vec2<f32>(w[yr + j], w[yi + j]);
            r0 -= w[top * n + j] * y;
            if (block) { r1 -= w[(top + 1u) * n + j] * y; }
        }
        var largest: f32;
        if (block) {
            let a = vec2<f32>(w[top * n + top] - value.x, -value.y);
            let d = vec2<f32>(w[(top + 1u) * n + top + 1u] - value.x, -value.y);
            let b = w[top * n + top + 1u];
            let c = w[(top + 1u) * n + top];
            var det = cmul(a, d) - vec2<f32>(b * c, 0.0);
            if (cabs(det) < smallest * smallest) { det = vec2<f32>(smallest * smallest, 0.0); }
            let y0 = cdiv(cmul(r0, d) - r1 * b, det);
            let y1 = cdiv(cmul(r1, a) - r0 * c, det);
            w[yr + top] = y0.x;
            w[yi + top] = y0.y;
            w[yr + top + 1u] = y1.x;
            w[yi + top + 1u] = y1.y;
            largest = max(cabs(y0), cabs(y1));
        } else {
            var pivot = vec2<f32>(w[top * n + top] - value.x, -value.y);
            if (cabs(pivot) < smallest) { pivot = vec2<f32>(smallest, 0.0); }
            let y0 = cdiv(r0, pivot);
            w[yr + top] = y0.x;
            w[yi + top] = y0.y;
            largest = cabs(y0);
        }
        if (largest > HIGH) {
            for (var j = 0u; j < n; j++) {
                w[yr + j] /= largest;
                w[yi + j] /= largest;
            }
        }
        i = top;
    }
}

// Blocks A, Z, VR, VI; rows: scratch, values re, im, y re, y im, status.
@compute @workgroup_size(1)
fn dense_eigen() {
    let n = params.n;
    let z = n * n;
    let vr = 2u * z;
    let vi = 3u * z;
    let v = 4u * z;
    let wr = v + n;
    let wi = v + 2u * n;
    let yr = v + 3u * n;
    let yi = v + 4u * n;
    let out = v + 5u * n;
    let size = scale_down(0u, n * n);
    if (size == 0.0) {
        w[out] = f32(NOT_FINITE);
        return;
    }
    let status = schur_form(0u, z, v, n);
    w[out] = f32(status);
    if (status != 0) { return; }

    var smallest = TINY;
    for (var i = 0u; i < n * n; i++) { smallest = max(smallest, abs(w[i])); }
    smallest = max(smallest * EPS, sqrt(TINY));

    var k = 0u;
    while (k < n) {
        var pair = false;
        if (k + 1u < n) { pair = w[(k + 1u) * n + k] != 0.0; }
        var value = vec2<f32>(w[k * n + k], 0.0);
        if (pair) {
            let d = w[(k + 1u) * n + k + 1u];
            let half = (w[k * n + k] - d) / 2.0;
            // The product of the roots of |b| and |c|, whose own might underflow.
            let whole = sqrt(abs(w[k * n + k + 1u])) * sqrt(abs(w[(k + 1u) * n + k]));
            let part = abs(half) / whole;
            value = vec2<f32>(d + half, whole * sqrt(max(1.0 - part * part, 0.0)));
        }
        eigenvector(n, k, pair, value, smallest, yr, yi);

        // Back from the Schur basis, at unit length.
        var largest = 0.0;
        for (var i = 0u; i < n; i++) {
            var sum = vec2<f32>(0.0, 0.0);
            for (var j = 0u; j < n; j++) {
                sum += w[z + i * n + j] * vec2<f32>(w[yr + j], w[yi + j]);
            }
            w[vr + i * n + k] = sum.x;
            w[vi + i * n + k] = sum.y;
            largest = max(largest, cabs(sum));
        }
        var norm = 0.0;
        for (var i = 0u; i < n; i++) {
            let y = vec2<f32>(w[vr + i * n + k], w[vi + i * n + k]) / largest;
            norm += dot(y, y);
        }
        norm = sqrt(norm);
        for (var i = 0u; i < n; i++) {
            let y = vec2<f32>(w[vr + i * n + k], w[vi + i * n + k]) / largest / norm;
            w[vr + i * n + k] = y.x;
            w[vi + i * n + k] = y.y;
            if (pair) {
                w[vr + i * n + k + 1u] = y.x;
                w[vi + i * n + k + 1u] = -y.y;
            }
        }
        w[wr + k] = value.x * size;
        w[wi + k] = value.y * size;
        if (pair) {
            w[wr + k + 1u] = value.x * size;
            w[wi + k + 1u] = -value.y * size;
        }
        k += select(1u, 2u, pair);
    }
}

fn cget(re: u32, im: u32, k: u32) -> vec2<f32> { return vec2<f32>(w[re + k], w[im + k]); }
fn cset(re: u32, im: u32, k: u32, z: vec2<f32>) {
    w[re + k] = z.x;
    w[im + k] = z.y;
}

// Blocks T re, T im, Z re, Z im of a real Schur form -> of the complex one.
@compute @workgroup_size(1)
fn dense_complex_schur() {
    let n = params.n;
    let ti = n * n;
    for (var i = 0u; i + 1u < n; i++) {
        let j = i + 1u;
        let c = w[j * n + i];
        if (c == 0.0) { continue; }
        let b = w[i * n + j];
        var half = (w[i * n + i] - w[j * n + j]) / 2.0;
        let size = max(abs(half), max(abs(b), abs(c)));
        half /= size;
        // The unit eigenvector (x, y) becomes the first column of the block.
        var x = croot(vec2<f32>(half * half + (b / size) * (c / size), 0.0));
        x.x += half;
        var y = c / size;
        let norm = hypot(cabs(x), y);
        x = x / norm;
        y = y / norm;
        for (var k = 0u; k < n; k++) {
            let p = cget(0u, ti, i * n + k);
            let q = cget(0u, ti, j * n + k);
            cset(0u, ti, i * n + k, cmul(cconj(x), p) + q * y);
            cset(0u, ti, j * n + k, cmul(x, q) - p * y);
        }
        for (var m = 0u; m < 2u; m++) {
            let re = 2u * m * n * n;
            let im = re + n * n;
            for (var k = 0u; k < n; k++) {
                let p = cget(re, im, k * n + i);
                let q = cget(re, im, k * n + j);
                cset(re, im, k * n + i, cmul(p, x) + q * y);
                cset(re, im, k * n + j, cmul(q, cconj(x)) - p * y);
            }
        }
        cset(0u, ti, j * n + i, vec2<f32>(0.0, 0.0));
    }
}

// The triangular root of the triangular block at `at` (its imaginary part one
// block later), written to `to_`.
fn triangular_root(n: u32, at: u32, to_: u32) -> i32 {
    let ai = at + n * n;
    let ri = to_ + n * n;
    for (var k = 0u; k < 2u * n * n; k++) { w[to_ + k] = 0.0; }
    for (var j = 0u; j < n; j++) {
        cset(to_, ri, j * n + j, croot(cget(at, ai, j * n + j)));
        for (var above = 0u; above < j; above++) {
            let i = j - 1u - above;
            var rest = cget(at, ai, i * n + j);
            for (var k = i + 1u; k < j; k++) {
                rest -= cmul(cget(to_, ri, i * n + k), cget(to_, ri, k * n + j));
            }
            let both = cget(to_, ri, i * n + i) + cget(to_, ri, j * n + j);
            if (cabs(both) != 0.0) {
                cset(to_, ri, i * n + j, cdiv(rest, both));
            } else if (cabs(rest) != 0.0) {
                return NO_ROOT;
            }
        }
    }
    return 0;
}

// The status of a triangular matrix whose eigenvalues must be off the negative
// axis, and off 0 too when `inverse`. The eigenvalue goes to w[found].
fn check_eigenvalues(n: u32, inverse: bool, found: u32) -> i32 {
    let ti = n * n;
    var size = 0.0;
    for (var k = 0u; k < n * n; k++) { size = max(size, cabs(cget(0u, ti, k))); }
    let rounding = f32(n) * EPS * size;
    for (var i = 0u; i < n; i++) {
        let value = cget(0u, ti, i * n + i);
        w[found] = value.x;
        if (value.x < -rounding && value.y == 0.0) { return NEGATIVE; }
        if (inverse && cabs(value) <= rounding) { return SINGULAR; }
    }
    return 0;
}

// Blocks T re, T im -> root re, root im; rows: status.
@compute @workgroup_size(1)
fn dense_root() {
    let n = params.n;
    let out = 4u * n * n;
    var status = check_eigenvalues(n, false, out + 1u);
    if (status == 0) { status = triangular_root(n, 0u, 2u * n * n); }
    w[out] = f32(status);
}

// Blocks T re, T im -> log re, log im, X re, X im; rows: y re, y im, status.
// Roots until T is near the identity, then the 8-point Gauss-Legendre rule on
// log(I + X) = integral of X (I + tX)^-1 over t in 0..1.
@compute @workgroup_size(1)
fn dense_log() {
    let n = params.n;
    let block = n * n;
    let ti = block;
    let lr = 2u * block;
    let li = 3u * block;
    let xr = 4u * block;
    let xi = 5u * block;
    let yr = 6u * block;
    let yi = yr + n;
    let out = yi + n;
    var status = check_eigenvalues(n, true, out + 1u);
    var power = 1.0;
    for (var roots = 0u; status == 0; roots++) {
        var distance = 0.0;
        for (var i = 0u; i < n; i++) {
            var row = 0.0;
            for (var j = i; j < n; j++) {
                row += cabs(cget(0u, ti, i * n + j) - vec2<f32>(select(0.0, 1.0, i == j), 0.0));
            }
            distance = max(distance, row);
        }
        if (distance <= 0.25) { break; }
        if (roots == 120u) {
            status = NO_CONVERGENCE;
            break;
        }
        status = triangular_root(n, 0u, xr);
        for (var k = 0u; k < 2u * block; k++) { w[k] = w[xr + k]; }
        power *= 2.0;
    }
    w[out] = f32(status);
    if (status != 0) { return; }

    for (var k = 0u; k < 2u * block; k++) {
        w[xr + k] = w[k];
        w[lr + k] = 0.0;
    }
    for (var i = 0u; i < n; i++) { w[xr + i * n + i] -= 1.0; }
    for (var rule = 0u; rule < 8u; rule++) {
        var node = 0.0;
        var weight = 0.0;
        switch (rule / 2u) {
            case 0u: { node = 0.1834346424956498; weight = 0.362683783378362; }
            case 1u: { node = 0.525532409916329; weight = 0.3137066458778873; }
            case 2u: { node = 0.7966664774136267; weight = 0.22238103445337448; }
            default: { node = 0.9602898564975363; weight = 0.10122853629037626; }
        }
        if (rule % 2u == 1u) { node = -node; }
        let t = (node + 1.0) / 2.0;
        weight = weight / 2.0 * power;
        // Solve (I + tX) Y = X upwards, column by column.
        for (var j = 0u; j < n; j++) {
            for (var done = 0u; done <= j; done++) {
                let i = j - done;
                var rest = cget(xr, xi, i * n + j);
                for (var k = i + 1u; k <= j; k++) {
                    rest -= cmul(cget(xr, xi, i * n + k), cget(yr, yi, k)) * t;
                }
                let pivot = cget(xr, xi, i * n + i) * t + vec2<f32>(1.0, 0.0);
                let y = cdiv(rest, pivot);
                cset(yr, yi, i, y);
                cset(lr, li, i * n + j, cget(lr, li, i * n + j) + y * weight);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// QZ. Blocks A, B, Q, Z; rows: scratch, values re, im, status.
// ---------------------------------------------------------------------------

fn at_a(i: u32, j: u32) -> u32 { return i * params.n + j; }
fn at_b(i: u32, j: u32) -> u32 { return (params.n + i) * params.n + j; }

fn pair_rows(i: u32, j: u32, turn: vec2<f32>) {
    let n = params.n;
    rotate_rows(0u, n, i, j, turn);
    rotate_rows(n * n, n, i, j, turn);
    rotate_columns(2u * n * n, n, i, j, turn);
}

fn pair_columns(i: u32, j: u32, turn: vec2<f32>) {
    let n = params.n;
    rotate_columns(0u, n, i, j, turn);
    rotate_columns(n * n, n, i, j, turn);
    rotate_columns(3u * n * n, n, i, j, turn);
}

// Turn columns j and j + 1 so that B(i, j) or A(i, j) becomes 0.
fn clear_b(i: u32, j: u32) {
    pair_columns(j, j + 1u, cconj(rotation(w[at_b(i, j + 1u)], w[at_b(i, j)])));
    w[at_b(i, j)] = 0.0;
}
fn clear_a(i: u32, j: u32) {
    pair_columns(j, j + 1u, cconj(rotation(w[at_a(i, j + 1u)], w[at_a(i, j)])));
    w[at_a(i, j)] = 0.0;
}

// Bring B to triangular and A to Hessenberg form.
fn pair_reduce() {
    let n = params.n;
    for (var j = 0u; j < n; j++) {
        for (var i = n - 1u; i > j; i--) {
            if (w[at_b(i, j)] == 0.0) { continue; }
            pair_rows(i - 1u, i, rotation(w[at_b(i - 1u, j)], w[at_b(i, j)]));
            w[at_b(i, j)] = 0.0;
        }
    }
    for (var j = 0u; j + 2u < n; j++) {
        for (var i = n - 1u; i > j + 1u; i--) {
            if (w[at_a(i, j)] == 0.0) { continue; }
            pair_rows(i - 1u, i, rotation(w[at_a(i - 1u, j)], w[at_a(i, j)]));
            w[at_a(i, j)] = 0.0;
            clear_b(i, i - 1u);
        }
    }
}

// Move the zero at B(k, k) down to `last`, where it splits off an infinite
// eigenvalue.
fn chase_zero(start: u32, k: u32, last: u32) {
    for (var j = k; j < last; j++) {
        pair_rows(j, j + 1u, rotation(w[at_b(j, j + 1u)], w[at_b(j + 1u, j + 1u)]));
        w[at_b(j + 1u, j + 1u)] = 0.0;
        if (j > start) { clear_a(j + 1u, j - 1u); }
    }
    clear_a(last, last - 1u);
}

// One implicit double-shift step on rows l..=e, at least 3 of them, with no
// zero on the diagonal of B (Golub and Van Loan, 7.7.2).
fn pair_step(l: u32, e: u32, iteration: u32) {
    let n = params.n;
    let v = 4u * n * n;
    let m = e - 1u;
    var x = vec3<f32>(1.0, 0.7, -0.4);
    if (iteration % 10u != 0u) {
        let bl = w[at_b(l, l)];
        let bn = w[at_b(l + 1u, l + 1u)];
        let bm = w[at_b(m, m)];
        let be = w[at_b(e, e)];
        let first = w[at_a(l, l)] / bl;
        let mm = w[at_a(m, m)] / bm - first;
        let ee = w[at_a(e, e)] / be - first;
        let me = w[at_a(m, e)] / be;
        let em = w[at_a(e, m)] / bm;
        let bme = w[at_b(m, e)] / be;
        let b12 = w[at_b(l, l + 1u)] / bn;
        let below = w[at_a(l + 1u, l)] / bl;
        x = vec3<f32>(
            (mm * ee - me * em + em * bme * first) / below + w[at_a(l, l + 1u)] / bn - first * b12,
            (w[at_a(l + 1u, l + 1u)] / bn - first) - below * b12 - mm - ee + em * bme,
            w[at_a(l + 2u, l + 1u)] / bn,
        );
    }
    w[v] = x.x;
    w[v + 1u] = x.y;
    w[v + 2u] = x.z;
    for (var k = l; k < e; k++) {
        let len = min(e - k + 1u, 3u);
        let r = reflector(v, len);
        if (r.x != 0.0) {
            reflect_rows(0u, n, v, k, len, r.x, 0u);
            reflect_rows(n * n, n, v, k, len, r.x, 0u);
            reflect_columns(2u * n * n, n, v, k, len, r.x, n);
        }
        if (k > l) {
            for (var i = 1u; i < len; i++) { w[at_a(k + i, k - 1u)] = 0.0; }
        }
        // The reflection filled B below its diagonal, last row first.
        if (len == 3u) {
            clear_b(k + 2u, k);
            clear_b(k + 2u, k + 1u);
        }
        clear_b(k + 1u, k);
        for (var i = 0u; i < 3u && k + 1u + i <= e; i++) { w[v + i] = w[at_a(k + 1u + i, k)]; }
    }
}

// The eigenvalues of the 2x2 block at i, whose B is not singular: the middle,
// and the square of half their distance.
fn block_values(i: u32) -> vec2<f32> {
    let j = i + 1u;
    let b0 = w[at_b(i, i)];
    let b1 = w[at_b(j, j)];
    let shear = w[at_b(i, j)] / b0;
    // B^-1 from the right: the matrix A B^-1.
    let a = w[at_a(i, i)] / b0;
    let c = w[at_a(j, i)] / b0;
    let x = (w[at_a(i, j)] - w[at_a(i, i)] * shear) / b1;
    let d = (w[at_a(j, j)] - w[at_a(j, i)] * shear) / b1;
    let half = (a - d) / 2.0;
    return vec2<f32>(d + half, half * half + x * c);
}

// Make the 2x2 block at i triangular when its eigenvalues are real.
fn split_block(i: u32) {
    let j = i + 1u;
    let found = block_values(i);
    if (found.y < 0.0) { return; }
    let value = found.x + sign_as(sqrt(found.y), found.x);
    // The null vector of A - value B, from its larger row.
    var p = vec2<f32>(
        w[at_a(i, i)] - value * w[at_b(i, i)],
        w[at_a(i, j)] - value * w[at_b(i, j)],
    );
    let q = vec2<f32>(
        w[at_a(j, i)] - value * w[at_b(j, i)],
        w[at_a(j, j)] - value * w[at_b(j, j)],
    );
    if (cabs(p) < cabs(q)) { p = q; }
    pair_columns(i, j, rotation(p.y, -p.x));
    var turn: vec2<f32>;
    if (abs(value) > 1.0) {
        turn = rotation(w[at_a(i, i)], w[at_a(j, i)]);
    } else {
        turn = rotation(w[at_b(i, i)], w[at_b(j, i)]);
    }
    pair_rows(i, j, turn);
    w[at_a(j, i)] = 0.0;
    w[at_b(j, i)] = 0.0;
}

fn rounding_of(at: u32) -> f32 {
    var sum = 0.0;
    for (var i = 0u; i < params.n * params.n; i++) { sum += w[at + i] * w[at + i]; }
    return EPS * sqrt(sum);
}

fn pair_iterate() -> i32 {
    let n = params.n;
    let small_a = rounding_of(0u);
    let small_b = rounding_of(n * n);
    var end = n;
    var iterations = 0u;
    while (end > 1u) {
        let last = end - 1u;
        var start = last;
        for (; start > 0u; start--) {
            if (abs(w[at_a(start, start - 1u)]) <= small_a) {
                w[at_a(start, start - 1u)] = 0.0;
                break;
            }
        }
        if (start == last) {
            end = last;
            iterations = 0u;
            continue;
        }
        var zero = n;
        for (var i = start; i <= last; i++) {
            if (abs(w[at_b(i, i)]) <= small_b) {
                w[at_b(i, i)] = 0.0;
                zero = min(zero, i);
            }
        }
        iterations++;
        if (iterations > 300u) { return NO_CONVERGENCE; }
        if (zero < n) {
            chase_zero(start, zero, last);
        } else if (last - start == 1u) {
            split_block(start);
            end = start;
            iterations = 0u;
        } else {
            pair_step(start, last, iterations);
        }
    }
    return 0;
}

@compute @workgroup_size(1)
fn dense_qz() {
    let n = params.n;
    let block = n * n;
    let wr = 4u * block + n;
    let wi = wr + n;
    let out = wi + n;
    let size_a = scale_down(0u, n * n);
    let size_b = scale_down(block, block);
    if (size_a == 0.0 || size_b == 0.0) {
        w[out] = f32(NOT_FINITE);
        return;
    }
    identity(2u * block, n);
    identity(3u * block, n);
    pair_reduce();
    w[out] = f32(pair_iterate());

    for (var i = 0u; i < n; i++) {
        w[wi + i] = 0.0;
        let a = w[at_a(i, i)];
        let b = w[at_b(i, i)];
        var pair = false;
        if (i + 1u < n) { pair = w[at_a(i + 1u, i)] != 0.0; }
        if (pair) {
            let found = block_values(i);
            let imaginary = sqrt(max(-found.y, 0.0)) * size_a / size_b;
            w[wr + i] = found.x * size_a / size_b;
            w[wr + i + 1u] = w[wr + i];
            w[wi + i] = imaginary;
            w[wi + i + 1u] = -imaginary;
            i++;
        } else if (b == 0.0) {
            // An infinity, which WGSL has no literal for.
            w[wr + i] = bitcast<f32>(0x7f800000u | select(0u, 0x80000000u, a < 0.0));
        } else {
            w[wr + i] = a / b * size_a / size_b;
        }
    }
    scale_up(0u, n, size_a);
    scale_up(block, n, size_b);
}

// ---------------------------------------------------------------------------
// Jacobi iterations
// ---------------------------------------------------------------------------

// The turn that makes the symmetric matrix [p, r; r, q] diagonal, r not 0.
fn diagonalizing(p: f32, q: f32, r: f32) -> vec2<f32> {
    let theta = (q - p) / (2.0 * r);
    let t = sign_as(1.0 / (abs(theta) + hypot(theta, 1.0)), theta);
    let c = 1.0 / hypot(t, 1.0);
    return vec2<f32>(c, -t * c);
}

fn row_dot(a: u32, b: u32, m: u32) -> f32 {
    var sum = 0.0;
    for (var k = 0u; k < m; k++) { sum += w[a + k] * w[b + k]; }
    return sum;
}

fn turn_rows(a: u32, b: u32, m: u32, t: vec2<f32>) {
    for (var k = 0u; k < m; k++) {
        let x = w[a + k];
        let y = w[b + k];
        w[a + k] = t.x * x + t.y * y;
        w[b + k] = t.x * y - t.y * x;
    }
}

fn swap(a: u32, b: u32) {
    let x = w[a];
    w[a] = w[b];
    w[b] = x;
}

// Write to row j a unit vector of m elements orthogonal to the j rows above it,
// j < m. The axis they cover least keeps the most of its length.
fn another_direction(j: u32, m: u32) {
    var axis = 0u;
    var least = 2.0;
    for (var k = 0u; k < m; k++) {
        var covered = 0.0;
        for (var i = 0u; i < j; i++) { covered += w[i * m + k] * w[i * m + k]; }
        if (covered < least) {
            least = covered;
            axis = k;
        }
    }
    for (var k = 0u; k < m; k++) { w[j * m + k] = select(0.0, 1.0, k == axis); }
    // The second pass removes what rounding left in the first.
    for (var pass_ = 0u; pass_ < 2u; pass_++) {
        for (var i = 0u; i < j; i++) {
            let along = row_dot(i * m, j * m, m);
            for (var k = 0u; k < m; k++) { w[j * m + k] -= along * w[i * m + k]; }
        }
        let length_ = sqrt(row_dot(j * m, j * m, m));
        for (var k = 0u; k < m; k++) { w[j * m + k] /= length_; }
    }
}

// The transpose of an [m, n] matrix, m >= n, as a block of [n, m] -> U'; a
// block of [n, n] -> V'; rows: singular values, status.
@compute @workgroup_size(1)
fn dense_svd() {
    let n = params.n;
    let m = params.m;
    let v = n * m;
    let s = v + n * n;
    let out = s + n;
    let size = scale_down(0u, n * m);
    if (size == 0.0) {
        w[out] = f32(NOT_FINITE);
        return;
    }
    identity(v, n);
    // Columns below the rounding error of the whole are noise, whatever they hold.
    let noise = row_dot(0u, 0u, n * m) * EPS * EPS;
    let level = EPS * sqrt(f32(m));
    var turned = true;
    for (var sweep = 0u; turned && sweep < 100u; sweep++) {
        turned = false;
        for (var p = 0u; p < n; p++) {
            for (var q = p + 1u; q < n; q++) {
                let xx = row_dot(p * m, p * m, m);
                let yy = row_dot(q * m, q * m, m);
                let xy = row_dot(p * m, q * m, m);
                if (xx <= noise || yy <= noise) { continue; }
                if (abs(xy) <= level * sqrt(xx) * sqrt(yy)) { continue; }
                turned = true;
                let t = diagonalizing(xx, yy, xy);
                turn_rows(p * m, q * m, m, t);
                turn_rows(v + p * n, v + q * n, n, t);
            }
        }
    }
    w[out] = f32(select(0, NO_CONVERGENCE, turned));

    for (var i = 0u; i < n; i++) { w[s + i] = sqrt(row_dot(i * m, i * m, m)); }
    for (var i = 0u; i < n; i++) {
        var best = i;
        for (var k = i + 1u; k < n; k++) {
            if (w[s + k] > w[s + best]) { best = k; }
        }
        if (best != i) {
            swap(s + i, s + best);
            for (var k = 0u; k < m; k++) { swap(i * m + k, best * m + k); }
            for (var k = 0u; k < n; k++) { swap(v + i * n + k, v + best * n + k); }
        }
        let length_ = w[s + i];
        if (length_ * length_ > noise) {
            for (var k = 0u; k < m; k++) { w[i * m + k] /= length_; }
        } else {
            another_direction(i, m);
        }
        w[s + i] = length_ * size;
    }
}

// Blocks A, of which only the lower triangle counts, V; rows: values, status.
// The largest magnitude comes first.
@compute @workgroup_size(1)
fn dense_symmetric() {
    let n = params.n;
    let v = n * n;
    let s = 2u * n * n;
    let out = s + n;
    for (var i = 0u; i < n; i++) {
        for (var j = i + 1u; j < n; j++) { w[i * n + j] = w[j * n + i]; }
    }
    let size = scale_down(0u, n * n);
    if (size == 0.0) {
        w[out] = f32(NOT_FINITE);
        return;
    }
    identity(v, n);
    let level = EPS * sqrt(row_dot(0u, 0u, n * n)) / f32(n);
    var turned = true;
    for (var sweep = 0u; turned && sweep < 100u; sweep++) {
        turned = false;
        for (var p = 0u; p < n; p++) {
            for (var q = p + 1u; q < n; q++) {
                let r = w[p * n + q];
                if (abs(r) <= level) { continue; }
                turned = true;
                let t = diagonalizing(w[p * n + p], w[q * n + q], r);
                rotate_rows(0u, n, p, q, t);
                rotate_columns(0u, n, p, q, t);
                w[p * n + q] = 0.0;
                w[q * n + p] = 0.0;
                rotate_columns(v, n, p, q, t);
            }
        }
    }
    w[out] = f32(select(0, NO_CONVERGENCE, turned));

    for (var i = 0u; i < n; i++) { w[s + i] = w[i * n + i] * size; }
    for (var i = 0u; i < n; i++) {
        var best = i;
        for (var k = i + 1u; k < n; k++) {
            if (abs(w[s + k]) > abs(w[s + best])) { best = k; }
        }
        if (best == i) { continue; }
        swap(s + i, s + best);
        for (var k = 0u; k < n; k++) { swap(v + k * n + i, v + k * n + best); }
    }
}
