// The Schur form, and what is computed through it: eigenvectors, the complex
// form, the generalized form of a pair (QZ), square root and logarithm. Then
// the Jacobi iterations for singular values and for symmetric matrices.
//
// Every routine works in one buffer `w` of [n, n] blocks followed by rows of n,
// which `linalg/impl_generic/dense.rs` lays out, and two numbers: a STATUS and
// the eigenvalue it is about. n is not 0.
//
// Plain C++ apart from DENSE_FN, so that it also compiles for a host. The WGSL
// version is `shaders/linalg_dense.wgsl`; keep the two in step.

#ifndef NUMR_LINALG_DENSE_CUH
#define NUMR_LINALG_DENSE_CUH

#ifndef DENSE_FN
#define DENSE_FN static __device__
#define DENSE_FN_MEMBER __device__
#endif

#define STATUS_NOT_FINITE 1
#define STATUS_NO_CONVERGENCE 2
#define STATUS_NEGATIVE 3
#define STATUS_SINGULAR 4
#define STATUS_NO_ROOT 5

// Tests of the bits, which hold under fast-math.
#ifdef __CUDACC__
DENSE_FN bool dense_finite(float x) { return (__float_as_int(x) & 0x7f800000) != 0x7f800000; }
DENSE_FN bool dense_finite(double x) { return (__double2hiint(x) & 0x7ff00000) != 0x7ff00000; }
DENSE_FN float dense_infinity(float) { return NUMR_INF_F; }
DENSE_FN double dense_infinity(double) { return NUMR_INF; }
#endif

template<typename T> struct Limits;
template<> struct Limits<float> {
    DENSE_FN float eps() { return 1.1920929e-7f; }
    DENSE_FN float smallest() { return 1.17549435e-38f; }
    DENSE_FN float largest() { return 3.4028235e38f; }
    // Room above this for a division by eps squared.
    DENSE_FN float high() { return 1e12f; }
};
template<> struct Limits<double> {
    DENSE_FN double eps() { return 2.220446049250313e-16; }
    DENSE_FN double smallest() { return 2.2250738585072014e-308; }
    DENSE_FN double largest() { return 1.7976931348623157e308; }
    DENSE_FN double high() { return 1e100; }
};

template<typename T> DENSE_FN T abs_(T x) { return x < T(0) ? -x : x; }
template<typename T> DENSE_FN T max_(T a, T b) { return a > b ? a : b; }
template<typename T> DENSE_FN T sign_(T size, T of) { return of < T(0) ? -abs_(size) : abs_(size); }
DENSE_FN float root_(float x) { return sqrtf(x); }
DENSE_FN double root_(double x) { return sqrt(x); }

template<typename T> DENSE_FN T hypot_(T a, T b) {
    T x = abs_(a), y = abs_(b);
    T m = max_(x, y);
    if (m == T(0)) return T(0);
    x /= m;
    y /= m;
    return m * root_(x * x + y * y);
}

template<typename T> struct Cx { T re, im; };
template<typename T> DENSE_FN Cx<T> cx(T re, T im) { Cx<T> z; z.re = re; z.im = im; return z; }
template<typename T> DENSE_FN Cx<T> cadd(Cx<T> a, Cx<T> b) { return cx(a.re + b.re, a.im + b.im); }
template<typename T> DENSE_FN Cx<T> csub(Cx<T> a, Cx<T> b) { return cx(a.re - b.re, a.im - b.im); }
template<typename T> DENSE_FN Cx<T> cmul(Cx<T> a, Cx<T> b) {
    return cx(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
template<typename T> DENSE_FN Cx<T> cscale(Cx<T> a, T k) { return cx(a.re * k, a.im * k); }
template<typename T> DENSE_FN Cx<T> cconj(Cx<T> a) { return cx(a.re, -a.im); }
template<typename T> DENSE_FN T cabs_(Cx<T> a) { return hypot_(a.re, a.im); }
template<typename T> DENSE_FN Cx<T> cdiv(Cx<T> a, Cx<T> b) {
    T m = max_(abs_(b.re), abs_(b.im));
    T x = b.re / m, y = b.im / m;
    T d = x * x + y * y;
    return cx((a.re * x + a.im * y) / d / m, (a.im * x - a.re * y) / d / m);
}
// The principal root.
template<typename T> DENSE_FN Cx<T> croot(Cx<T> a) {
    T m = cabs_(a);
    if (m == T(0)) return cx(T(0), T(0));
    T t = root_(m / T(2) + abs_(a.re) / T(2));
    if (a.re >= T(0)) return cx(t, a.im / t / T(2));
    return cx(abs_(a.im) / t / T(2), sign_(t, a.im));
}

// Divide the `count` elements at `at` by a power of 2 near its largest element and return
// that power, or 0 when an element is not finite.
template<typename T> DENSE_FN T scale_down(T* w, int at, int count) {
    T m = T(0);
    for (int i = 0; i < count; i++) {
        T v = abs_(w[at + i]);
        if (!dense_finite(v)) return T(0);
        m = max_(m, v);
    }
    T size = T(1);
    if (m == T(0)) return size;
    while (size < m / T(2)) size *= T(2);
    while (size > m && size > Limits<T>::smallest() * T(2)) size /= T(2);
    for (int i = 0; i < count; i++) w[at + i] /= size;
    return size;
}

template<typename T> DENSE_FN void scale_up(T* w, int at, int n, T size) {
    for (int i = 0; i < n * n; i++) w[at + i] *= size;
}

template<typename T> DENSE_FN void identity(T* w, int at, int n) {
    for (int i = 0; i < n * n; i++) w[at + i] = i % (n + 1) == 0 ? T(1) : T(0);
}

// The turn (c, s) that takes (x, y) to (r, 0).
template<typename T> DENSE_FN Cx<T> rotation(T x, T y) {
    T r = hypot_(x, y);
    if (r == T(0)) return cx(T(1), T(0));
    return cx(x / r, y / r);
}

template<typename T> DENSE_FN void rotate_columns(T* w, int at, int n, int i, int j, Cx<T> t) {
    for (int k = 0; k < n; k++) {
        T x = w[at + k * n + i], y = w[at + k * n + j];
        w[at + k * n + i] = t.re * x + t.im * y;
        w[at + k * n + j] = t.re * y - t.im * x;
    }
}

template<typename T> DENSE_FN void rotate_rows(T* w, int at, int n, int i, int j, Cx<T> t) {
    for (int k = 0; k < n; k++) {
        T x = w[at + i * n + k], y = w[at + j * n + k];
        w[at + i * n + k] = t.re * x + t.im * y;
        w[at + j * n + k] = t.re * y - t.im * x;
    }
}

// Turn the `len` elements x at `v` into the vector of the reflection
// I - beta v v' that takes x to (first, 0, ..). Returns (beta, first), beta 0
// when x is that already.
template<typename T> DENSE_FN Cx<T> reflector(T* w, int v, int len) {
    T below = T(0);
    for (int i = 1; i < len; i++) below = max_(below, abs_(w[v + i]));
    if (below == T(0)) return cx(T(0), w[v]);
    T size = max_(below, abs_(w[v]));
    T sum = T(0);
    for (int i = 0; i < len; i++) {
        w[v + i] /= size;
        sum += w[v + i] * w[v + i];
    }
    T norm = sign_(root_(sum), w[v]);
    w[v] += norm;
    return cx(T(1) / (norm * w[v]), -norm * size);
}

// Apply the reflection at `v` to rows `row..row + len`, from column `from` on.
template<typename T>
DENSE_FN void reflect_rows(T* w, int at, int n, int v, int row, int len, T beta, int from) {
    for (int j = from; j < n; j++) {
        T dot = T(0);
        for (int i = 0; i < len; i++) dot += w[v + i] * w[at + (row + i) * n + j];
        dot *= beta;
        for (int i = 0; i < len; i++) w[at + (row + i) * n + j] -= dot * w[v + i];
    }
}

// Apply the reflection at `v` to columns `col..col + len` of the first `rows` rows.
template<typename T>
DENSE_FN void reflect_columns(T* w, int at, int n, int v, int col, int len, T beta, int rows) {
    for (int i = 0; i < rows; i++) {
        T dot = T(0);
        for (int k = 0; k < len; k++) dot += w[v + k] * w[at + i * n + col + k];
        dot *= beta;
        for (int k = 0; k < len; k++) w[at + i * n + col + k] -= dot * w[v + k];
    }
}

template<typename T> DENSE_FN void hessenberg(T* w, int h, int z, int v, int n) {
    for (int k = 0; k + 2 < n; k++) {
        int len = n - k - 1;
        for (int i = 0; i < len; i++) w[v + i] = w[h + (k + 1 + i) * n + k];
        Cx<T> r = reflector(w, v, len);
        if (r.re == T(0)) continue;
        reflect_rows(w, h, n, v, k + 1, len, r.re, k + 1);
        w[h + (k + 1) * n + k] = r.im;
        for (int i = k + 2; i < n; i++) w[h + i * n + k] = T(0);
        reflect_columns(w, h, n, v, k + 1, len, r.re, n);
        reflect_columns(w, z, n, v, k + 1, len, r.re, n);
    }
}

// One implicit double-shift step on the unreduced rows start..end, at least 3.
template<typename T>
DENSE_FN void schur_step(T* w, int h, int z, int v, int n, int start, int end, int iteration) {
    int last = end - 1;
    T* a = w + h;
    // The sum and the product of the two shifts, the eigenvalues of the last
    // 2x2 block. Now and then another pair, for the matrices this one cycles on.
    T sum, product;
    if (iteration % 10 == 0) {
        T s = abs_(a[last * n + last - 1]) + abs_(a[(last - 1) * n + last - 2]);
        T x = a[last * n + last] + T(0.75) * s;
        sum = T(2) * x;
        product = x * x + T(0.4375) * s * s;
    } else {
        T p = a[(last - 1) * n + last - 1], q = a[last * n + last];
        sum = p + q;
        product = p * q - a[(last - 1) * n + last] * a[last * n + last - 1];
    }

    // The step may start below two small subdiagonal elements in a row.
    int m = end - 3;
    T f0, f1, f2;
    for (;; m--) {
        T p = a[m * n + m], q = a[(m + 1) * n + m + 1];
        f0 = (p * p - sum * p + product) / a[(m + 1) * n + m] + a[m * n + m + 1];
        f1 = p + q - sum;
        f2 = a[(m + 2) * n + m + 1];
        T size = abs_(f0) + abs_(f1) + abs_(f2);
        if (size > T(0)) {
            f0 /= size;
            f1 /= size;
            f2 /= size;
        }
        if (m <= start) break;
        T spill = abs_(a[m * n + m - 1]) * (abs_(f1) + abs_(f2));
        T near = abs_(a[(m - 1) * n + m - 1]) + abs_(p) + abs_(q);
        if (spill <= Limits<T>::eps() * abs_(f0) * near) break;
    }

    for (int k = m; k < last; k++) {
        int len = end - k < 3 ? end - k : 3;
        if (k == m) {
            w[v] = f0;
            w[v + 1] = f1;
            w[v + 2] = f2;
        } else {
            for (int i = 0; i < len; i++) w[v + i] = a[(k + i) * n + k - 1];
        }
        Cx<T> r = reflector(w, v, len);
        if (r.re == T(0)) continue;
        if (k > m) {
            a[k * n + k - 1] = r.im;
            for (int i = 1; i < len; i++) a[(k + i) * n + k - 1] = T(0);
        } else if (k > start) {
            // Its other elements stay below the rounding error, as tested above.
            a[k * n + k - 1] *= T(1) - r.re * w[v] * w[v];
        }
        reflect_rows(w, h, n, v, k, len, r.re, k);
        reflect_columns(w, h, n, v, k, len, r.re, end < k + 4 ? end : k + 4);
        reflect_columns(w, z, n, v, k, len, r.re, n);
    }
}

// Reduce the block at `h`, whose elements are at most about 1, to its real
// Schur form and write the orthogonal factor to `z`. Returns a status.
template<typename T> DENSE_FN int schur_form(T* w, int h, int z, int v, int n) {
    identity(w, z, n);
    hessenberg(w, h, z, v, n);
    T norm = T(0);
    for (int i = 0; i < n * n; i++) norm += abs_(w[h + i]);
    norm /= T(n);

    // Rows from `end` on are finished.
    int end = n, iterations = 0;
    while (end > 1) {
        int start = end - 1;
        for (; start > 0; start--) {
            T near = abs_(w[h + (start - 1) * n + start - 1]) + abs_(w[h + start * n + start]);
            if (near == T(0)) near = norm;
            if (abs_(w[h + start * n + start - 1]) <= Limits<T>::eps() * near) {
                w[h + start * n + start - 1] = T(0);
                break;
            }
        }
        if (end - start <= 2) {
            end = start;
            iterations = 0;
            continue;
        }
        if (++iterations > 300) return STATUS_NO_CONVERGENCE;
        schur_step(w, h, z, v, n, start, end, iterations);
    }

    // Turn every 2x2 block with real eigenvalues into a triangular one.
    for (int i = 0; i + 1 < n; i++) {
        T c = w[h + (i + 1) * n + i];
        if (c == T(0)) continue;
        T half = (w[h + i * n + i] - w[h + (i + 1) * n + i + 1]) / T(2);
        T square = half * half + w[h + i * n + i + 1] * c;
        if (square < T(0)) continue;
        // (A - d, c) for the eigenvalue farther from d is its eigenvector.
        Cx<T> turn = rotation(half + sign_(root_(square), half), c);
        rotate_rows(w, h, n, i, i + 1, turn);
        rotate_columns(w, h, n, i, i + 1, turn);
        rotate_columns(w, z, n, i, i + 1, turn);
        w[h + (i + 1) * n + i] = T(0);
    }
    return 0;
}

// Blocks A -> T, Z; rows: scratch, status.
template<typename T> DENSE_FN void dense_schur(T* w, int n) {
    int z = n * n, v = 2 * n * n;
    T size = scale_down(w, 0, n * n);
    int status = STATUS_NOT_FINITE;
    if (size != T(0)) {
        status = schur_form(w, 0, z, v, n);
        scale_up(w, 0, n, size);
    }
    w[v + n] = T(status);
}

// Solve (T - value) y = 0 for the block at `k` upwards, y in the rows `yr` and
// `yi`. Pivots smaller than `smallest` count as that.
template<typename T>
DENSE_FN void eigenvector(T* w, int n, int k, bool pair, Cx<T> value, T smallest, int yr, int yi) {
    for (int i = 0; i < n; i++) w[yr + i] = w[yi + i] = T(0);
    int end = k + 1;
    w[yr + k] = T(1);
    if (pair) {
        // The block's own row: c y0 + (d - value) y1 = 0.
        w[yr + k] = value.re - w[(k + 1) * n + k + 1];
        w[yi + k] = value.im;
        w[yr + k + 1] = w[(k + 1) * n + k];
        end = k + 2;
    }
    int i = k;
    while (i > 0) {
        bool block = i > 1 && w[(i - 1) * n + i - 2] != T(0);
        int top = block ? i - 2 : i - 1;
        Cx<T> r[2];
        for (int q = 0; q < 2; q++) {
            r[q] = cx(T(0), T(0));
            if (top + q >= i) continue;
            for (int j = i; j < end; j++) {
                r[q].re -= w[(top + q) * n + j] * w[yr + j];
                r[q].im -= w[(top + q) * n + j] * w[yi + j];
            }
        }
        T largest;
        if (block) {
            Cx<T> a = cx(w[top * n + top] - value.re, -value.im);
            Cx<T> d = cx(w[(top + 1) * n + top + 1] - value.re, -value.im);
            T b = w[top * n + top + 1], c = w[(top + 1) * n + top];
            Cx<T> det = cmul(a, d);
            det.re -= b * c;
            if (cabs_(det) < smallest * smallest) det = cx(smallest * smallest, T(0));
            Cx<T> y0 = cdiv(csub(cmul(r[0], d), cscale(r[1], b)), det);
            Cx<T> y1 = cdiv(csub(cmul(r[1], a), cscale(r[0], c)), det);
            w[yr + top] = y0.re;
            w[yi + top] = y0.im;
            w[yr + top + 1] = y1.re;
            w[yi + top + 1] = y1.im;
            largest = max_(cabs_(y0), cabs_(y1));
        } else {
            Cx<T> pivot = cx(w[top * n + top] - value.re, -value.im);
            if (cabs_(pivot) < smallest) pivot = cx(smallest, T(0));
            Cx<T> y0 = cdiv(r[0], pivot);
            w[yr + top] = y0.re;
            w[yi + top] = y0.im;
            largest = cabs_(y0);
        }
        if (largest > Limits<T>::high()) {
            for (int j = 0; j < n; j++) {
                w[yr + j] /= largest;
                w[yi + j] /= largest;
            }
        }
        i = top;
    }
}

// Blocks A, Z, VR, VI; rows: scratch, values re, im, y re, y im, status.
template<typename T> DENSE_FN void dense_eigen(T* w, int n) {
    int z = n * n, vr = 2 * z, vi = 3 * z, v = 4 * z;
    int wr = v + n, wi = v + 2 * n, yr = v + 3 * n, yi = v + 4 * n, out = v + 5 * n;
    T size = scale_down(w, 0, n * n);
    if (size == T(0)) {
        w[out] = T(STATUS_NOT_FINITE);
        return;
    }
    int status = schur_form(w, 0, z, v, n);
    w[out] = T(status);
    if (status != 0) return;

    T smallest = Limits<T>::smallest();
    for (int i = 0; i < n * n; i++) smallest = max_(smallest, abs_(w[i]));
    smallest *= Limits<T>::eps();
    if (smallest < root_(Limits<T>::smallest())) smallest = root_(Limits<T>::smallest());

    int k = 0;
    while (k < n) {
        bool pair = k + 1 < n && w[(k + 1) * n + k] != T(0);
        Cx<T> value = cx(w[k * n + k], T(0));
        if (pair) {
            T d = w[(k + 1) * n + k + 1];
            T half = (w[k * n + k] - d) / T(2);
            // The product of the roots of |b| and |c|, whose own might underflow.
            T b = w[k * n + k + 1], c = w[(k + 1) * n + k];
            T whole = root_(abs_(b)) * root_(abs_(c));
            T part = abs_(half) / whole;
            value.re = d + half;
            value.im = whole * root_(max_(T(1) - part * part, T(0)));
        }
        eigenvector(w, n, k, pair, value, smallest, yr, yi);

        // Back from the Schur basis, at unit length.
        T largest = T(0);
        for (int i = 0; i < n; i++) {
            Cx<T> sum = cx(T(0), T(0));
            for (int j = 0; j < n; j++) {
                sum.re += w[z + i * n + j] * w[yr + j];
                sum.im += w[z + i * n + j] * w[yi + j];
            }
            w[vr + i * n + k] = sum.re;
            w[vi + i * n + k] = sum.im;
            largest = max_(largest, cabs_(sum));
        }
        T norm = T(0);
        for (int i = 0; i < n; i++) {
            T a = w[vr + i * n + k] / largest, b = w[vi + i * n + k] / largest;
            norm += a * a + b * b;
        }
        norm = root_(norm);
        for (int i = 0; i < n; i++) {
            T a = w[vr + i * n + k] / largest / norm, b = w[vi + i * n + k] / largest / norm;
            w[vr + i * n + k] = a;
            w[vi + i * n + k] = b;
            if (pair) {
                w[vr + i * n + k + 1] = a;
                w[vi + i * n + k + 1] = -b;
            }
        }
        w[wr + k] = value.re * size;
        w[wi + k] = value.im * size;
        if (pair) {
            w[wr + k + 1] = value.re * size;
            w[wi + k + 1] = -value.im * size;
        }
        k += pair ? 2 : 1;
    }
}

template<typename T> DENSE_FN Cx<T> cget(const T* w, int re, int im, int k) { return cx(w[re + k], w[im + k]); }
template<typename T> DENSE_FN void cset(T* w, int re, int im, int k, Cx<T> z) {
    w[re + k] = z.re;
    w[im + k] = z.im;
}

// Blocks T re, T im, Z re, Z im of a real Schur form -> of the complex one.
template<typename T> DENSE_FN void dense_complex_schur(T* w, int n) {
    int ti = n * n, zr = 2 * ti, zi = 3 * ti;
    for (int i = 0; i + 1 < n; i++) {
        int j = i + 1;
        T c = w[j * n + i];
        if (c == T(0)) continue;
        T b = w[i * n + j];
        T half = (w[i * n + i] - w[j * n + j]) / T(2);
        T size = max_(abs_(half), max_(abs_(b), abs_(c)));
        half /= size;
        // The unit eigenvector (x, y) becomes the first column of the block.
        Cx<T> x = croot(cx(half * half + (b / size) * (c / size), T(0)));
        x.re += half;
        T y = c / size;
        T norm = hypot_(cabs_(x), y);
        x = cscale(x, T(1) / norm);
        y /= norm;
        for (int k = 0; k < n; k++) {
            Cx<T> p = cget(w, 0, ti, i * n + k), q = cget(w, 0, ti, j * n + k);
            cset(w, 0, ti, i * n + k, cadd(cmul(cconj(x), p), cscale(q, y)));
            cset(w, 0, ti, j * n + k, csub(cmul(x, q), cscale(p, y)));
        }
        for (int m = 0; m < 2; m++) {
            int re = m == 0 ? 0 : zr, im = m == 0 ? ti : zi;
            for (int k = 0; k < n; k++) {
                Cx<T> p = cget(w, re, im, k * n + i), q = cget(w, re, im, k * n + j);
                cset(w, re, im, k * n + i, cadd(cmul(p, x), cscale(q, y)));
                cset(w, re, im, k * n + j, csub(cmul(q, cconj(x)), cscale(p, y)));
            }
        }
        cset(w, 0, ti, j * n + i, cx(T(0), T(0)));
    }
}

// The triangular root of the triangular block at `at` (its imaginary part one
// block later), written to `to`.
template<typename T> DENSE_FN int triangular_root(T* w, int n, int at, int to) {
    int ai = at + n * n, ri = to + n * n;
    for (int k = 0; k < 2 * n * n; k++) w[to + k] = T(0);
    for (int j = 0; j < n; j++) {
        cset(w, to, ri, j * n + j, croot(cget(w, at, ai, j * n + j)));
        for (int i = j - 1; i >= 0; i--) {
            Cx<T> rest = cget(w, at, ai, i * n + j);
            for (int k = i + 1; k < j; k++) {
                rest = csub(rest, cmul(cget(w, to, ri, i * n + k), cget(w, to, ri, k * n + j)));
            }
            Cx<T> both = cadd(cget(w, to, ri, i * n + i), cget(w, to, ri, j * n + j));
            if (cabs_(both) != T(0)) {
                cset(w, to, ri, i * n + j, cdiv(rest, both));
            } else if (cabs_(rest) != T(0)) {
                return STATUS_NO_ROOT;
            }
        }
    }
    return 0;
}

// The status of a triangular matrix whose eigenvalues must be off the negative
// axis, and off 0 too when `inverse`. The eigenvalue goes to w[found].
template<typename T> DENSE_FN int check_eigenvalues(T* w, int n, bool inverse, int found) {
    int ti = n * n;
    T size = T(0);
    for (int k = 0; k < n * n; k++) size = max_(size, cabs_(cget(w, 0, ti, k)));
    T rounding = T(n) * Limits<T>::eps() * size;
    for (int i = 0; i < n; i++) {
        Cx<T> value = cget(w, 0, ti, i * n + i);
        w[found] = value.re;
        if (value.re < -rounding && value.im == T(0)) return STATUS_NEGATIVE;
        if (inverse && cabs_(value) <= rounding) return STATUS_SINGULAR;
    }
    return 0;
}

// Blocks T re, T im -> root re, root im; rows: status.
template<typename T> DENSE_FN void dense_root(T* w, int n) {
    int out = 4 * n * n;
    int status = check_eigenvalues(w, n, false, out + 1);
    if (status == 0) status = triangular_root(w, n, 0, 2 * n * n);
    w[out] = T(status);
}

// Blocks T re, T im -> log re, log im, X re, X im; rows: y re, y im, status.
// Roots until T is near the identity, then the 8-point Gauss-Legendre rule on
// log(I + X) = integral of X (I + tX)^-1 over t in 0..1.
template<typename T> DENSE_FN void dense_log(T* w, int n) {
    int block = n * n, ti = block, lr = 2 * block, li = 3 * block, xr = 4 * block, xi = 5 * block;
    int yr = 6 * block, yi = yr + n, out = yi + n;
    int status = check_eigenvalues(w, n, true, out + 1);
    T power = T(1);
    for (int roots = 0; status == 0; roots++) {
        T distance = T(0);
        for (int i = 0; i < n; i++) {
            T row = T(0);
            for (int j = i; j < n; j++) {
                Cx<T> value = cget(w, 0, ti, i * n + j);
                if (i == j) value.re -= T(1);
                row += cabs_(value);
            }
            distance = max_(distance, row);
        }
        if (distance <= T(0.25)) break;
        if (roots == 120) {
            status = STATUS_NO_CONVERGENCE;
            break;
        }
        status = triangular_root(w, n, 0, xr);
        for (int k = 0; k < 2 * block; k++) w[k] = w[xr + k];
        power *= T(2);
    }
    w[out] = T(status);
    if (status != 0) return;

    for (int k = 0; k < 2 * block; k++) {
        w[xr + k] = w[k];
        w[lr + k] = T(0);
    }
    for (int i = 0; i < n; i++) w[xr + i * n + i] -= T(1);
    for (int rule = 0; rule < 8; rule++) {
        T node, weight;
        if (rule / 2 == 0) {
            node = T(0.1834346424956498);
            weight = T(0.362683783378362);
        } else if (rule / 2 == 1) {
            node = T(0.525532409916329);
            weight = T(0.3137066458778873);
        } else if (rule / 2 == 2) {
            node = T(0.7966664774136267);
            weight = T(0.22238103445337448);
        } else {
            node = T(0.9602898564975363);
            weight = T(0.10122853629037626);
        }
        if (rule % 2 == 1) node = -node;
        T t = (node + T(1)) / T(2);
        weight = weight / T(2) * power;
        // Solve (I + tX) Y = X upwards, column by column.
        for (int j = 0; j < n; j++) {
            for (int i = j; i >= 0; i--) {
                Cx<T> rest = cget(w, xr, xi, i * n + j);
                for (int k = i + 1; k <= j; k++) {
                    rest = csub(rest, cscale(cmul(cget(w, xr, xi, i * n + k), cget(w, yr, yi, k)), t));
                }
                Cx<T> pivot = cscale(cget(w, xr, xi, i * n + i), t);
                pivot.re += T(1);
                Cx<T> y = cdiv(rest, pivot);
                cset(w, yr, yi, i, y);
                cset(w, lr, li, i * n + j, cadd(cget(w, lr, li, i * n + j), cscale(y, weight)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// QZ. Blocks A, B, Q, Z; rows: scratch, values re, im, status.
// ---------------------------------------------------------------------------

template<typename T> struct Pair {
    T* w;
    int n, b, q, z, v;

    DENSE_FN_MEMBER T& A(int i, int j) { return w[i * n + j]; }
    DENSE_FN_MEMBER T& B(int i, int j) { return w[b + i * n + j]; }

    DENSE_FN_MEMBER void rows(int i, int j, Cx<T> turn) {
        rotate_rows(w, 0, n, i, j, turn);
        rotate_rows(w, b, n, i, j, turn);
        rotate_columns(w, q, n, i, j, turn);
    }
    DENSE_FN_MEMBER void columns(int i, int j, Cx<T> turn) {
        rotate_columns(w, 0, n, i, j, turn);
        rotate_columns(w, b, n, i, j, turn);
        rotate_columns(w, z, n, i, j, turn);
    }
    // Turn columns j and j + 1 so that B(i, j) or A(i, j) becomes 0.
    DENSE_FN_MEMBER void clear_b(int i, int j) {
        Cx<T> t = rotation(B(i, j + 1), B(i, j));
        columns(j, j + 1, cx(t.re, -t.im));
        B(i, j) = T(0);
    }
    DENSE_FN_MEMBER void clear_a(int i, int j) {
        Cx<T> t = rotation(A(i, j + 1), A(i, j));
        columns(j, j + 1, cx(t.re, -t.im));
        A(i, j) = T(0);
    }

    // Bring B to triangular and A to Hessenberg form.
    DENSE_FN_MEMBER void reduce() {
        for (int j = 0; j < n; j++) {
            for (int i = n - 1; i > j; i--) {
                if (B(i, j) == T(0)) continue;
                rows(i - 1, i, rotation(B(i - 1, j), B(i, j)));
                B(i, j) = T(0);
            }
        }
        for (int j = 0; j + 2 < n; j++) {
            for (int i = n - 1; i > j + 1; i--) {
                if (A(i, j) == T(0)) continue;
                rows(i - 1, i, rotation(A(i - 1, j), A(i, j)));
                A(i, j) = T(0);
                clear_b(i, i - 1);
            }
        }
    }

    // Move the zero at B(k, k) down to `last`, where it splits off an infinite
    // eigenvalue.
    DENSE_FN_MEMBER void chase_zero(int start, int k, int last) {
        for (int j = k; j < last; j++) {
            rows(j, j + 1, rotation(B(j, j + 1), B(j + 1, j + 1)));
            B(j + 1, j + 1) = T(0);
            if (j > start) clear_a(j + 1, j - 1);
        }
        clear_a(last, last - 1);
    }

    // One implicit double-shift step on rows l..=e, at least 3 of them, with no
    // zero on the diagonal of B (Golub and Van Loan, 7.7.2).
    DENSE_FN_MEMBER void step(int l, int e, int iteration) {
        int m = e - 1;
        T x0 = T(1), x1 = T(0.7), x2 = T(-0.4);
        if (iteration % 10 != 0) {
            T first = A(l, l) / B(l, l);
            T mm = A(m, m) / B(m, m) - first;
            T ee = A(e, e) / B(e, e) - first;
            T me = A(m, e) / B(e, e);
            T em = A(e, m) / B(m, m);
            T bme = B(m, e) / B(e, e);
            T b12 = B(l, l + 1) / B(l + 1, l + 1);
            T below = A(l + 1, l) / B(l, l);
            x0 = (mm * ee - me * em + em * bme * first) / below + A(l, l + 1) / B(l + 1, l + 1)
                - first * b12;
            x1 = (A(l + 1, l + 1) / B(l + 1, l + 1) - first) - below * b12 - mm - ee + em * bme;
            x2 = A(l + 2, l + 1) / B(l + 1, l + 1);
        }
        w[v] = x0;
        w[v + 1] = x1;
        w[v + 2] = x2;
        for (int k = l; k < e; k++) {
            int len = e - k + 1 < 3 ? e - k + 1 : 3;
            Cx<T> r = reflector(w, v, len);
            if (r.re != T(0)) {
                reflect_rows(w, 0, n, v, k, len, r.re, 0);
                reflect_rows(w, b, n, v, k, len, r.re, 0);
                reflect_columns(w, q, n, v, k, len, r.re, n);
            }
            if (k > l) {
                for (int i = 1; i < len; i++) A(k + i, k - 1) = T(0);
            }
            // The reflection filled B below its diagonal, last row first.
            if (len == 3) {
                clear_b(k + 2, k);
                clear_b(k + 2, k + 1);
            }
            clear_b(k + 1, k);
            for (int i = 0; i < 3 && k + 1 + i <= e; i++) w[v + i] = A(k + 1 + i, k);
        }
    }

    // The eigenvalues of the 2x2 block at i, whose B is not singular: the
    // middle, and the square of half their distance.
    DENSE_FN_MEMBER Cx<T> block_values(int i) {
        T b0 = B(i, i), b1 = B(i + 1, i + 1);
        T shear = B(i, i + 1) / b0;
        // B^-1 from the right: the matrix A B^-1.
        T a = A(i, i) / b0, c = A(i + 1, i) / b0;
        T x = (A(i, i + 1) - A(i, i) * shear) / b1;
        T d = (A(i + 1, i + 1) - A(i + 1, i) * shear) / b1;
        T half = (a - d) / T(2);
        return cx(d + half, half * half + x * c);
    }

    // Make the 2x2 block at i triangular when its eigenvalues are real.
    DENSE_FN_MEMBER void split_block(int i) {
        Cx<T> found = block_values(i);
        if (found.im < T(0)) return;
        T value = found.re + sign_(root_(found.im), found.re);
        // The null vector of A - value B, from its larger row.
        T p0 = A(i, i) - value * B(i, i), p1 = A(i, i + 1) - value * B(i, i + 1);
        T q0 = A(i + 1, i) - value * B(i + 1, i), q1 = A(i + 1, i + 1) - value * B(i + 1, i + 1);
        if (hypot_(p0, p1) < hypot_(q0, q1)) {
            p0 = q0;
            p1 = q1;
        }
        columns(i, i + 1, rotation(p1, -p0));
        rows(i, i + 1, abs_(value) > T(1) ? rotation(A(i, i), A(i + 1, i)) : rotation(B(i, i), B(i + 1, i)));
        A(i + 1, i) = T(0);
        B(i + 1, i) = T(0);
    }

    DENSE_FN_MEMBER T small(int at) {
        T sum = T(0);
        for (int i = 0; i < n * n; i++) sum += w[at + i] * w[at + i];
        return Limits<T>::eps() * root_(sum);
    }

    DENSE_FN_MEMBER int iterate() {
        T small_a = small(0), small_b = small(b);
        int end = n, iterations = 0;
        while (end > 1) {
            int last = end - 1, start = last;
            for (; start > 0; start--) {
                if (abs_(A(start, start - 1)) <= small_a) {
                    A(start, start - 1) = T(0);
                    break;
                }
            }
            if (start == last) {
                end = last;
                iterations = 0;
                continue;
            }
            int zero = -1;
            for (int i = last; i >= start; i--) {
                if (abs_(B(i, i)) <= small_b) {
                    B(i, i) = T(0);
                    zero = i;
                }
            }
            if (++iterations > 300) return STATUS_NO_CONVERGENCE;
            if (zero >= 0) {
                chase_zero(start, zero, last);
            } else if (last - start == 1) {
                split_block(start);
                end = start;
                iterations = 0;
            } else {
                step(start, last, iterations);
            }
        }
        return 0;
    }
};

template<typename T> DENSE_FN void dense_qz(T* w, int n) {
    int block = n * n, rows = 4 * block, wr = rows + n, wi = rows + 2 * n, out = rows + 3 * n;
    T size_a = scale_down(w, 0, n * n), size_b = scale_down(w, block, block);
    if (size_a == T(0) || size_b == T(0)) {
        w[out] = T(STATUS_NOT_FINITE);
        return;
    }
    Pair<T> p;
    p.w = w;
    p.n = n;
    p.b = block;
    p.q = 2 * block;
    p.z = 3 * block;
    p.v = rows;
    identity(w, p.q, n);
    identity(w, p.z, n);
    p.reduce();
    w[out] = T(p.iterate());

    for (int i = 0; i < n; i++) {
        w[wi + i] = T(0);
        if (i + 1 < n && p.A(i + 1, i) != T(0)) {
            Cx<T> found = p.block_values(i);
            T imaginary = root_(max_(-found.im, T(0))) * size_a / size_b;
            w[wr + i] = w[wr + i + 1] = found.re * size_a / size_b;
            w[wi + i] = imaginary;
            w[wi + i + 1] = -imaginary;
            i++;
        } else if (p.B(i, i) == T(0)) {
            w[wr + i] = p.A(i, i) < T(0) ? -dense_infinity(T(0)) : dense_infinity(T(0));
        } else {
            w[wr + i] = p.A(i, i) / p.B(i, i) * size_a / size_b;
        }
    }
    scale_up(w, 0, n, size_a);
    scale_up(w, block, n, size_b);
}

// ---------------------------------------------------------------------------
// Jacobi iterations
// ---------------------------------------------------------------------------

// The turn that makes the symmetric matrix [p, r; r, q] diagonal, r not 0.
template<typename T> DENSE_FN Cx<T> diagonalizing(T p, T q, T r) {
    T theta = (q - p) / (T(2) * r);
    T t = sign_(T(1) / (abs_(theta) + hypot_(theta, T(1))), theta);
    T c = T(1) / hypot_(t, T(1));
    return cx(c, -t * c);
}

template<typename T> DENSE_FN T row_dot(const T* w, int a, int b, int m) {
    T sum = T(0);
    for (int k = 0; k < m; k++) sum += w[a + k] * w[b + k];
    return sum;
}

template<typename T> DENSE_FN void turn_rows(T* w, int a, int b, int m, Cx<T> t) {
    for (int k = 0; k < m; k++) {
        T x = w[a + k], y = w[b + k];
        w[a + k] = t.re * x + t.im * y;
        w[b + k] = t.re * y - t.im * x;
    }
}

template<typename T> DENSE_FN void swap_(T* w, int a, int b) {
    T x = w[a];
    w[a] = w[b];
    w[b] = x;
}

// Write to row j a unit vector of m elements orthogonal to the j rows above it,
// j < m. The axis they cover least keeps the most of its length.
template<typename T> DENSE_FN void another_direction(T* w, int j, int m) {
    int axis = 0;
    T least = T(2);
    for (int k = 0; k < m; k++) {
        T covered = T(0);
        for (int i = 0; i < j; i++) covered += w[i * m + k] * w[i * m + k];
        if (covered < least) {
            least = covered;
            axis = k;
        }
    }
    for (int k = 0; k < m; k++) w[j * m + k] = k == axis ? T(1) : T(0);
    // The second pass removes what rounding left in the first.
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < j; i++) {
            T along = row_dot(w, i * m, j * m, m);
            for (int k = 0; k < m; k++) w[j * m + k] -= along * w[i * m + k];
        }
        T length = root_(row_dot(w, j * m, j * m, m));
        for (int k = 0; k < m; k++) w[j * m + k] /= length;
    }
}

// The transpose of an [m, n] matrix, m >= n, as a block of [n, m] -> U'; a
// block of [n, n] -> V'; rows: singular values, status.
template<typename T> DENSE_FN void dense_svd(T* w, int n, int m) {
    int v = n * m, s = v + n * n, out = s + n;
    T size = scale_down(w, 0, n * m);
    if (size == T(0)) {
        w[out] = T(STATUS_NOT_FINITE);
        return;
    }
    identity(w, v, n);
    // Columns below the rounding error of the whole are noise, whatever they hold.
    T noise = row_dot(w, 0, 0, n * m) * Limits<T>::eps() * Limits<T>::eps();
    T level = Limits<T>::eps() * root_(T(m));
    bool turned = true;
    for (int sweep = 0; turned && sweep < 100; sweep++) {
        turned = false;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                T xx = row_dot(w, p * m, p * m, m);
                T yy = row_dot(w, q * m, q * m, m);
                T xy = row_dot(w, p * m, q * m, m);
                if (xx <= noise || yy <= noise) continue;
                if (abs_(xy) <= level * root_(xx) * root_(yy)) continue;
                turned = true;
                Cx<T> t = diagonalizing(xx, yy, xy);
                turn_rows(w, p * m, q * m, m, t);
                turn_rows(w, v + p * n, v + q * n, n, t);
            }
        }
    }
    w[out] = T(turned ? STATUS_NO_CONVERGENCE : 0);

    for (int i = 0; i < n; i++) w[s + i] = root_(row_dot(w, i * m, i * m, m));
    for (int i = 0; i < n; i++) {
        int best = i;
        for (int k = i + 1; k < n; k++) {
            if (w[s + k] > w[s + best]) best = k;
        }
        if (best != i) {
            swap_(w, s + i, s + best);
            for (int k = 0; k < m; k++) swap_(w, i * m + k, best * m + k);
            for (int k = 0; k < n; k++) swap_(w, v + i * n + k, v + best * n + k);
        }
        T length = w[s + i];
        if (length * length > noise) {
            for (int k = 0; k < m; k++) w[i * m + k] /= length;
        } else {
            another_direction(w, i, m);
        }
        w[s + i] = length * size;
    }
}

// Blocks A, of which only the lower triangle counts, V; rows: values, status.
// The largest magnitude comes first.
template<typename T> DENSE_FN void dense_symmetric(T* w, int n) {
    int v = n * n, s = 2 * n * n, out = s + n;
    for (int i = 0; i < n; i++) {
        for (int j = i + 1; j < n; j++) w[i * n + j] = w[j * n + i];
    }
    T size = scale_down(w, 0, n * n);
    if (size == T(0)) {
        w[out] = T(STATUS_NOT_FINITE);
        return;
    }
    identity(w, v, n);
    T level = Limits<T>::eps() * root_(row_dot(w, 0, 0, n * n)) / T(n);
    bool turned = true;
    for (int sweep = 0; turned && sweep < 100; sweep++) {
        turned = false;
        for (int p = 0; p < n; p++) {
            for (int q = p + 1; q < n; q++) {
                T r = w[p * n + q];
                if (abs_(r) <= level) continue;
                turned = true;
                Cx<T> t = diagonalizing(w[p * n + p], w[q * n + q], r);
                rotate_rows(w, 0, n, p, q, t);
                rotate_columns(w, 0, n, p, q, t);
                w[p * n + q] = T(0);
                w[q * n + p] = T(0);
                rotate_columns(w, v, n, p, q, t);
            }
        }
    }
    w[out] = T(turned ? STATUS_NO_CONVERGENCE : 0);

    for (int i = 0; i < n; i++) w[s + i] = w[i * n + i] * size;
    for (int i = 0; i < n; i++) {
        int best = i;
        for (int k = i + 1; k < n; k++) {
            if (abs_(w[s + k]) > abs_(w[s + best])) best = k;
        }
        if (best == i) continue;
        swap_(w, s + i, s + best);
        for (int k = 0; k < n; k++) swap_(w, v + k * n + i, v + k * n + best);
    }
}

#endif
