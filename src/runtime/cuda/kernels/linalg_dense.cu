// Kernels for the dense decompositions of `linalg_dense.cuh`, each a single
// thread over one buffer.

#include "dtype_traits.cuh"
#include "linalg_dense.cuh"

#define DENSE_KERNEL(name, T, suffix, call)                                         \
    extern "C" __global__ void name##_##suffix(T* w, unsigned int n, unsigned int m) { \
        (void)m;                                                                    \
        call;                                                                       \
    }

#define DENSE_KERNELS(T, suffix)                                       \
    DENSE_KERNEL(dense_schur, T, suffix, dense_schur(w, (int)n))       \
    DENSE_KERNEL(dense_eigen, T, suffix, dense_eigen(w, (int)n))       \
    DENSE_KERNEL(dense_complex_schur, T, suffix, dense_complex_schur(w, (int)n)) \
    DENSE_KERNEL(dense_qz, T, suffix, dense_qz(w, (int)n))             \
    DENSE_KERNEL(dense_root, T, suffix, dense_root(w, (int)n))         \
    DENSE_KERNEL(dense_log, T, suffix, dense_log(w, (int)n))           \
    DENSE_KERNEL(dense_svd, T, suffix, dense_svd(w, (int)n, (int)m))   \
    DENSE_KERNEL(dense_symmetric, T, suffix, dense_symmetric(w, (int)n))

DENSE_KERNELS(float, f32)
DENSE_KERNELS(double, f64)
