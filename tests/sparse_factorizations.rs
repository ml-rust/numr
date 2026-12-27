//! Sparse factorizations against the matrices they factorize.
#![cfg(feature = "sparse")]

use numr::algorithm::sparse_linalg::lu::{
    LuOptions, LuSymbolic, sparse_lu_cpu_with_metrics, sparse_lu_simple_cpu, sparse_lu_solve_cpu,
};
use numr::algorithm::sparse_linalg::qr::{
    QrOptions, sparse_qr_least_squares_cpu, sparse_qr_simple_cpu, sparse_qr_solve_cpu,
};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::sparse::{CscData, SparseStorage};
use numr::tensor::Tensor;

/// Small repeatable generator
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

type Dense = Vec<Vec<f64>>;

/// A random matrix with about `density` of its entries set, unordered within
/// each column, and one entry per column guaranteed
fn random(rng: &mut Rng, m: usize, n: usize, density: f64) -> (Dense, CscData<CpuRuntime>) {
    let mut dense = vec![vec![0.0; n]; m];
    let mut shift: Vec<usize> = (0..m).collect();
    for i in (1..m).rev() {
        shift.swap(i, (rng.next() * (i + 1) as f64) as usize);
    }
    for (j, column) in (0..n).map(|j| (j, shift[j % m])) {
        for row in dense.iter_mut() {
            if rng.next() < density {
                row[j] = rng.next() * 4.0 - 2.0;
            }
        }
        dense[column][j] = 1.0 + rng.next();
    }
    let sparse = compress(&dense);
    (dense, sparse)
}

fn compress(dense: &Dense) -> CscData<CpuRuntime> {
    let (m, n) = (dense.len(), dense[0].len());
    let (mut ptrs, mut rows, mut values) = (vec![0i64], vec![], vec![]);
    #[allow(clippy::needless_range_loop)]
    for j in 0..n {
        // Every second column lists its rows backwards
        let order: Vec<usize> = if j % 2 == 0 {
            (0..m).collect()
        } else {
            (0..m).rev().collect()
        };
        for i in order {
            if dense[i][j] != 0.0 {
                rows.push(i as i64);
                values.push(dense[i][j]);
            }
        }
        ptrs.push(rows.len() as i64);
    }
    CscData::from_slices(&ptrs, &rows, &values, [m, n], &CpuDevice::new()).unwrap()
}

fn expand(a: &CscData<CpuRuntime>) -> Dense {
    let [m, n] = a.shape();
    let ptrs: Vec<i64> = a.col_ptrs().to_vec();
    let rows: Vec<i64> = a.row_indices().to_vec();
    let values: Vec<f64> = a.values().to_vec();
    let mut dense = vec![vec![0.0; n]; m];
    for j in 0..n {
        for slot in ptrs[j] as usize..ptrs[j + 1] as usize {
            dense[rows[slot] as usize][j] += values[slot];
        }
    }
    dense
}

fn times(a: &Dense, b: &Dense) -> Dense {
    let columns = b[0].len();
    a.iter()
        .map(|row| {
            (0..columns)
                .map(|j| row.iter().zip(b).map(|(x, other)| x * other[j]).sum())
                .collect()
        })
        .collect()
}

fn turned(a: &Dense) -> Dense {
    (0..a[0].len())
        .map(|j| a.iter().map(|row| row[j]).collect())
        .collect()
}

fn largest_gap(a: &Dense, b: &Dense) -> f64 {
    let pairs = a.iter().flatten().zip(b.iter().flatten());
    pairs.fold(0.0, |gap, (x, y)| gap.max((x - y).abs()))
}

fn tensor(rows: &Dense) -> Tensor<CpuRuntime> {
    let shape = [rows.len(), rows[0].len()];
    Tensor::from_slice(&rows.concat(), &shape, &CpuDevice::new()).unwrap()
}

fn rows_of(t: &Tensor<CpuRuntime>) -> Dense {
    let values: Vec<f64> = t.to_vec();
    values.chunks(t.shape()[1]).map(<[f64]>::to_vec).collect()
}

#[test]
fn lu_factors_multiply_back_to_the_matrix() {
    let mut rng = Rng(7);
    for case in 0..200 {
        let n = 1 + case % 30;
        let density = [0.0, 0.05, 0.2, 0.9][case % 4];
        let (dense, a) = random(&mut rng, n, n, density);
        let options = LuOptions {
            pivot_tolerance: [1.0, 0.1][case % 2],
            ..LuOptions::default()
        };
        let Ok((factors, metrics)) =
            sparse_lu_cpu_with_metrics(&a, &LuSymbolic::identity(n), &options)
        else {
            continue; // a random matrix may be singular
        };
        let mut lower = expand(&factors.l);
        for (i, row) in lower.iter_mut().enumerate() {
            assert!(
                row[i..].iter().all(|v| *v == 0.0),
                "case {case}: L is not lower"
            );
            row[i] = 1.0;
        }
        let upper = expand(&factors.u);
        for (i, row) in upper.iter().enumerate() {
            assert!(
                row[..i].iter().all(|v| *v == 0.0),
                "case {case}: U is not upper"
            );
            assert_eq!(factors.row_perm_inv[factors.row_perm[i]], i);
        }
        let swapped: Dense = factors
            .row_perm
            .iter()
            .map(|&row| dense[row].clone())
            .collect();
        let gap = largest_gap(&times(&lower, &upper), &swapped);
        assert!(
            gap < 1e-10 * metrics.pivot_growth.max(1.0),
            "case {case}: gap {gap}"
        );

        let x: Dense = (0..n)
            .map(|_| vec![rng.next(), rng.next(), rng.next()])
            .collect();
        let b = times(&dense, &x);
        let solved = sparse_lu_solve_cpu(&factors, &tensor(&b)).unwrap();
        assert_eq!(solved.shape(), &[n, 3]);
        let gap = largest_gap(&times(&dense, &rows_of(&solved)), &b);
        assert!(gap < 1e-7, "case {case}: solution misses by {gap}");
    }
}

#[test]
fn lu_swaps_rows_when_the_diagonal_is_empty() {
    let dense = vec![
        vec![0.0, 2.0, 0.0],
        vec![0.0, 0.0, 3.0],
        vec![4.0, 0.0, 1.0],
    ];
    let factors = sparse_lu_simple_cpu(&compress(&dense), &LuOptions::default()).unwrap();
    let b = tensor(&vec![vec![2.0], vec![6.0], vec![6.0]]);
    let x: Vec<f64> = sparse_lu_solve_cpu(&factors, &b).unwrap().to_vec();
    assert_eq!(x, [1.0, 1.0, 2.0]);

    let singular = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
    assert!(sparse_lu_simple_cpu(&compress(&singular), &LuOptions::default()).is_err());
}

#[test]
fn malformed_sparse_matrices_are_errors() {
    let device = CpuDevice::new();
    for (ptrs, rows) in [
        ([0i64, 1, 2], [0i64, 9]),
        ([0, 1, 2], [0, -1]),
        ([0, 2, 1], [0, 1]),
        ([0, 1, 5], [0, 1]),
    ] {
        let values = [1.0f64, 1.0];
        let Ok(a) = CscData::<CpuRuntime>::from_slices(&ptrs, &rows, &values, [2, 2], &device)
        else {
            continue;
        };
        assert!(sparse_lu_simple_cpu(&a, &LuOptions::default()).is_err());
        assert!(sparse_qr_simple_cpu(&a, &QrOptions::no_ordering()).is_err());
    }
}

/// Entries of R for a five-point grid, whose natural order fills a wide band
#[test]
fn column_ordering_reduces_fill() {
    let side = 12;
    let n = side * side;
    let mut dense = vec![vec![0.0; n]; n];
    for i in 0..n {
        dense[i][i] = 4.0;
        if i % side > 0 {
            dense[i][i - 1] = -1.0;
            dense[i - 1][i] = -1.0;
        }
        if i >= side {
            dense[i][i - side] = -1.0;
            dense[i - side][i] = -1.0;
        }
    }
    let a = compress(&dense);
    let count = |options| {
        sparse_qr_simple_cpu(&a, &options)
            .unwrap()
            .r
            .values()
            .numel()
    };
    let ordered = count(QrOptions::default());
    let natural = count(QrOptions::no_ordering());
    assert!(
        ordered * 5 < natural * 4,
        "{ordered} entries, {natural} without ordering"
    );
}

#[test]
fn qr_gives_the_smallest_residual() {
    let mut rng = Rng(11);
    for case in 0..200 {
        let n = 1 + case % 20;
        let m = n + case % 7;
        let (mut dense, _) = random(&mut rng, m, n, [0.05, 0.3, 0.9][case % 3]);
        // Every third case has a column that depends on two others
        let dependent = case % 3 == 0 && n > 3;
        if dependent {
            for row in dense.iter_mut() {
                row[1] = 2.0 * row[0] - row[n - 1];
            }
        }
        let scale = [1.0f64, 1e-9, 1e9][case % 3];
        for row in dense.iter_mut() {
            row.iter_mut().for_each(|v| *v *= scale);
        }

        let a = compress(&dense);
        let options = [QrOptions::default(), QrOptions::no_ordering()][case % 2].clone();
        let factors = sparse_qr_simple_cpu(&a, &options).unwrap();
        assert!(factors.rank <= n - usize::from(dependent), "case {case}");

        // R^T R = P^T A^T A P, whatever the reflectors are
        let transposed = turned(&dense);
        let gram = times(&transposed, &dense);
        let r = expand(&factors.r);
        let r_gram = times(&turned(&r), &r);
        let wanted: Dense = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| gram[factors.col_perm[i]][factors.col_perm[j]])
                    .collect()
            })
            .collect();
        let gap = largest_gap(&r_gram, &wanted);
        assert!(gap < 1e-9 * scale * scale, "case {case}: R misses by {gap}");

        let b: Dense = (0..m).map(|_| vec![rng.next(), rng.next()]).collect();
        let x = sparse_qr_least_squares_cpu(&factors, &tensor(&b)).unwrap();
        let mut residual = times(&dense, &rows_of(&x));
        for (row, wanted) in residual.iter_mut().zip(&b) {
            row.iter_mut().zip(wanted).for_each(|(v, b)| *v -= b);
        }
        let slope = times(&transposed, &residual);
        let steepest = slope.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(
            steepest < 1e-9 * scale,
            "case {case}: residual can shrink by {steepest}"
        );
        assert_eq!(
            factors.rank == n,
            sparse_qr_solve_cpu(&factors, &tensor(&b)).is_ok()
        );
    }
}

/// With enough levels of fill, or no fill to drop, the incomplete factorizations
/// are the complete ones, whatever order the rows list their columns in
#[test]
fn incomplete_factorizations_with_room_for_everything_are_exact() {
    use numr::algorithm::sparse_linalg::{
        IcOptions, IluFillLevel, IluOptions, IlukOptions, SparseLinAlgAlgorithms,
    };
    use numr::runtime::Runtime;
    use numr::sparse::CsrData;
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    let expand = |a: &CsrData<CpuRuntime>| {
        let n = a.shape()[0];
        let ptrs: Vec<i64> = a.row_ptrs().to_vec();
        let columns: Vec<i64> = a.col_indices().to_vec();
        let values: Vec<f64> = a.values().to_vec();
        let mut dense = vec![vec![0.0; n]; n];
        for i in 0..n {
            for slot in ptrs[i] as usize..ptrs[i + 1] as usize {
                dense[i][columns[slot] as usize] += values[slot];
            }
        }
        dense
    };
    let with_ones = |mut lower: Dense| {
        for (i, row) in lower.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        lower
    };
    let mut rng = Rng(3);
    for case in 0..60 {
        let n = if case % 3 == 2 { 12 } else { 2 + case % 4 }; // three levels hold all fill of five columns
        let (mut dense, _) = random(&mut rng, n, n, [0.1, 0.3, 1.0][case % 3]);
        for (i, row) in dense.iter_mut().enumerate() {
            row[i] = 3.0 * n as f64;
        }
        // Compressed rows of a matrix are the compressed columns of its transpose
        let as_rows = |dense: &Dense| {
            let a = compress(&turned(dense));
            let (ptrs, columns) = (a.col_ptrs().clone(), a.row_indices().clone());
            CsrData::<CpuRuntime>::new(ptrs, columns, a.values().clone(), [n, n]).unwrap()
        };
        let a = as_rows(&dense);
        let options = IlukOptions {
            fill_level: IluFillLevel::Three,
            ..IlukOptions::default()
        };
        let full = client.iluk(&a, options).unwrap();
        let product = times(&with_ones(expand(&full.l)), &expand(&full.u));
        let gap = largest_gap(&product, &dense);
        assert!(gap < 1e-10, "case {case}: ILU(k) misses by {gap}");

        if case % 3 == 2 {
            let ilu = client.ilu0(&a, IluOptions::default()).unwrap();
            let product = times(&with_ones(expand(&ilu.l)), &expand(&ilu.u));
            assert!(largest_gap(&product, &dense) < 1e-10, "case {case}: ILU(0)");
            let symbolic = client.ilu0_symbolic(&a).unwrap();
            let ilu = client
                .ilu0_numeric(&a, &symbolic, IluOptions::default())
                .unwrap();
            let product = times(&with_ones(expand(&ilu.l)), &expand(&ilu.u));
            assert!(
                largest_gap(&product, &dense) < 1e-10,
                "case {case}: ILU(0) in two steps"
            );

            let square = times(&dense, &turned(&dense));
            let ic = client.ic0(&as_rows(&square), IcOptions::default()).unwrap();
            let lower = expand(&ic.l);
            let gap = largest_gap(&times(&lower, &turned(&lower)), &square);
            assert!(
                gap < 1e-9 * square[0][0],
                "case {case}: IC(0) misses by {gap}"
            );
        }
    }
}

/// Where factorizing without swapping rows fills in, found with a dense matrix
#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn analyse(dense: &Dense) -> LuSymbolic {
    let n = dense.len();
    let mut set: Vec<Vec<bool>> = dense
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, v)| i == j || *v != 0.0)
                .collect()
        })
        .collect();
    for k in 0..n {
        for i in k + 1..n {
            for j in k + 1..n {
                set[i][j] |= set[i][k] && set[k][j];
            }
        }
    }
    let mut symbolic = LuSymbolic::identity(n);
    symbolic.reach = (0..n)
        .map(|k| (0..k).filter(|&i| set[i][k]).collect())
        .collect();
    let pattern = |keep: fn(usize, usize) -> bool| {
        let (mut ptrs, mut rows) = (vec![0i64], vec![]);
        #[allow(clippy::needless_range_loop)]
        for k in 0..n {
            rows.extend(
                (0..n)
                    .filter(|&i| keep(i, k) && set[i][k])
                    .map(|i| i as i64),
            );
            ptrs.push(rows.len() as i64);
        }
        (ptrs, rows)
    };
    (symbolic.l_col_ptrs, symbolic.l_row_indices) = pattern(|i, k| i > k);
    (symbolic.u_col_ptrs, symbolic.u_row_indices) = pattern(|i, k| i <= k);
    symbolic
}

/// Solves random systems with large diagonals on a GPU and checks the answers
#[cfg(any(feature = "wgpu", feature = "cuda"))]
macro_rules! gpu_solves {
    ($runtime:ty, $device:expr, $float:ty, $limit:expr, $factorize:expr, $solve:expr) => {{
        let mut rng = Rng(5);
        for case in 0..12 {
            let n = [1, 2, 5, 9, 20, 40][case % 6];
            let (mut dense, _) = random(&mut rng, n, n, 0.15);
            for (i, row) in dense.iter_mut().enumerate() {
                row[i] = 4.0 + n as f64 * 0.3;
            }
            let on_host = compress(&dense);
            let ptrs: Vec<i64> = on_host.col_ptrs().to_vec();
            let rows: Vec<i64> = on_host.row_indices().to_vec();
            let values: Vec<f64> = on_host.values().to_vec();
            let values: Vec<$float> = values.iter().map(|&v| v as $float).collect();
            let a =
                CscData::<$runtime>::from_slices(&ptrs, &rows, &values, [n, n], $device).unwrap();
            let factors = $factorize(&a, &analyse(&dense), &LuOptions::default()).unwrap();
            if n > 5 {
                let shallow = LuSymbolic::identity(n);
                assert!($factorize(&a, &shallow, &LuOptions::default()).is_err());
            }

            let x: Vec<f64> = (0..n).map(|_| rng.next()).collect();
            let b: Vec<$float> = dense
                .iter()
                .map(|row| row.iter().zip(&x).map(|(a, x)| a * x).sum::<f64>() as $float)
                .collect();
            let b = Tensor::<$runtime>::from_slice(&b, &[n], $device).unwrap();
            let solved: Vec<$float> = $solve(&factors, &b).unwrap().to_vec();
            for (got, want) in solved.iter().zip(&x) {
                let gap = (*got as f64 - want).abs();
                assert!(gap < $limit, "case {case}: {got} instead of {want}");
            }
        }

        // Without row swaps a zero diagonal is an error, or the given shift
        let dense = vec![vec![0.0, 1.0], vec![1.0, 1.0]];
        let a = CscData::<$runtime>::from_slices(
            &[0i64, 1, 3],
            &[1i64, 0, 1],
            &[1.0 as $float; 3],
            [2, 2],
            $device,
        )
        .unwrap();
        let symbolic = analyse(&dense);
        assert!($factorize(&a, &symbolic, &LuOptions::default()).is_err());
        let shifted = $factorize(&a, &symbolic, &LuOptions::with_diagonal_shift(0.5)).unwrap();
        let u: Vec<$float> = shifted.u.values().to_vec();
        assert_eq!(u, [0.5, 1.0, -1.0]);
    }};
}

/// Solves random systems on a GPU with QR factors, square and with more rows than
/// columns, and checks that the right-hand side is left alone
#[cfg(any(feature = "wgpu", feature = "cuda"))]
macro_rules! gpu_qr_solves {
    ($runtime:ty, $device:expr, $float:ty, $limit:expr, $factorize:expr, $solve:expr) => {{
        let mut rng = Rng(11);
        for case in 0..14 {
            let n = [1, 2, 5, 9, 20, 40, 300][case % 7];
            let m = n + [0, 3][case / 7];
            let (mut dense, _) = random(&mut rng, m, n, 0.15);
            for (i, row) in dense.iter_mut().enumerate().take(n) {
                row[i] = 4.0 + n as f64 * 0.3;
            }
            let on_host = compress(&dense);
            let ptrs: Vec<i64> = on_host.col_ptrs().to_vec();
            let rows: Vec<i64> = on_host.row_indices().to_vec();
            let values: Vec<f64> = on_host.values().to_vec();
            let values: Vec<$float> = values.iter().map(|&v| v as $float).collect();
            let a =
                CscData::<$runtime>::from_slices(&ptrs, &rows, &values, [m, n], $device).unwrap();
            let factors = $factorize(&a, &ptrs, &rows).unwrap();

            let x: Vec<f64> = (0..n).map(|_| rng.next()).collect();
            let given: Vec<$float> = dense
                .iter()
                .map(|row| row.iter().zip(&x).map(|(a, x)| a * x).sum::<f64>() as $float)
                .collect();
            for shape in [&[m][..], &[m, 1]] {
                let b = Tensor::<$runtime>::from_slice(&given, shape, $device).unwrap();
                let solved = $solve(&factors, &b).unwrap();
                assert_eq!(solved.shape()[0], n);
                assert_eq!(solved.ndim(), shape.len());
                let solved: Vec<$float> = solved.to_vec();
                for (got, want) in solved.iter().zip(&x) {
                    let gap = (*got as f64 - want).abs();
                    assert!(gap < $limit, "case {case}: {got} instead of {want}");
                }
                assert_eq!(b.to_vec::<$float>(), given, "case {case}: b changed");
            }
        }
    }};
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_qr_solves_systems() {
    use numr::algorithm::sparse_linalg::qr::{sparse_qr_simple_wgpu, sparse_qr_solve_wgpu};
    use numr::runtime::Runtime;
    use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime};
    if !numr::runtime::wgpu::is_wgpu_available() {
        return;
    }
    let device = WgpuDevice::new(0);
    let client = WgpuRuntime::default_client(&device);
    gpu_qr_solves!(
        WgpuRuntime,
        &device,
        f32,
        1e-4,
        |a, p, r| sparse_qr_simple_wgpu(&client, a, p, r, &QrOptions::default()),
        |f, b| sparse_qr_solve_wgpu(&client, f, b)
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_qr_solves_systems() {
    use numr::algorithm::sparse_linalg::qr::{sparse_qr_simple_cuda, sparse_qr_solve_cuda};
    use numr::runtime::Runtime;
    use numr::runtime::cuda::{CudaDevice, CudaRuntime};
    if !numr::runtime::cuda::is_cuda_available() {
        return;
    }
    let device = CudaDevice::new(0);
    let client = CudaRuntime::default_client(&device);
    gpu_qr_solves!(
        CudaRuntime,
        &device,
        f64,
        1e-11,
        |a, p, r| sparse_qr_simple_cuda(&client, a, p, r, &QrOptions::default()),
        |f, b| sparse_qr_solve_cuda(&client, f, b)
    );
}

#[cfg(feature = "wgpu")]
#[test]
fn wgpu_lu_solves_systems() {
    use numr::algorithm::sparse_linalg::lu::{sparse_lu_solve_wgpu, sparse_lu_wgpu};
    use numr::runtime::Runtime;
    use numr::runtime::wgpu::{WgpuDevice, WgpuRuntime};
    if !numr::runtime::wgpu::is_wgpu_available() {
        return;
    }
    let device = WgpuDevice::new(0);
    let client = WgpuRuntime::default_client(&device);
    gpu_solves!(
        WgpuRuntime,
        &device,
        f32,
        1e-4,
        |a, s, o| sparse_lu_wgpu(&client, a, s, o),
        |f, b| sparse_lu_solve_wgpu(&client, f, b)
    );
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_lu_solves_systems() {
    use numr::algorithm::sparse_linalg::lu::{sparse_lu_cuda, sparse_lu_solve_cuda};
    use numr::runtime::Runtime;
    use numr::runtime::cuda::{CudaDevice, CudaRuntime};
    if !numr::runtime::cuda::is_cuda_available() {
        return;
    }
    let device = CudaDevice::new(0);
    let client = CudaRuntime::default_client(&device);
    gpu_solves!(
        CudaRuntime,
        &device,
        f32,
        1e-4,
        |a, s, o| sparse_lu_cuda(&client, a, s, o),
        |f, b| sparse_lu_solve_cuda(&client, f, b)
    );
    gpu_solves!(
        CudaRuntime,
        &device,
        f64,
        1e-11,
        |a, s, o| sparse_lu_cuda(&client, a, s, o),
        |f, b| sparse_lu_solve_cuda(&client, f, b)
    );
}
