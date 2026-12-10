//! What the exact tree evaluation costs on matrices: `condition_number_1`
//! (elimination with a carried error bound, then growing precision) beside
//! `derived::inverse` (the compute-tier LU), and `derived::determinant`
//! (exact fraction-free elimination) beside the factorisation's, on well-conditioned and
//! ill-conditioned matrices of growing size. Nanoseconds per call, integers.
//!
//! Usage: `exact_cost`

use g_math::fixed_point::imperative::matrix_functions::{matrix_exp, MatrixFunctions};
use g_math::fixed_point::imperative::{decompose, derived};
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, I256};
use std::time::Instant;

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal, $label:literal) => {
        mod $m {
            use super::*;
            type X = Fixed<$S, $F>;
            fn time(f: impl Fn() -> bool) -> (u128, bool) {
                let ok = f();
                let mut best = u128::MAX;
                for _ in 0..3 {
                    let t = Instant::now();
                    let _ = f();
                    best = best.min(t.elapsed().as_nanos());
                }
                (best, ok)
            }
            fn report(kind: &str, n: usize, a: &FixedMatrix<X>) {
                let b = FixedVector::from_slice(&(0..n).map(|i| X::from_int(1 + (i % 3) as i32) / X::from_int(4)).collect::<Vec<_>>());
                let (lu_inv, _) = time(|| decompose::lu_decompose(a).and_then(|d| d.inverse()).is_ok());
                let (inv, inv_ok) = time(|| derived::inverse(a).is_ok());
                let (lu_solve, _) = time(|| decompose::lu_decompose(a).and_then(|d| d.solve(&b)).is_ok());
                let (solve, solve_ok) = time(|| derived::solve(a, &b).is_ok());
                let (cond, cond_ok) = time(|| derived::condition_number_1(a).is_ok());
                let (lu_det, _) = time(|| decompose::lu_decompose(a).and_then(|d| d.try_determinant()).is_ok());
                let (det, det_ok) = time(|| derived::determinant(a).is_ok());
                let ok = |b: bool| if b { "ok " } else { "err" };
                println!("{:<9} {:<14} n={:<3} lu-solve {:>9} solve {:>10} {} x{:<3} | lu-inv {:>9} inverse {:>10} {} x{:<3} | cond_1 {:>10} {} | lu-det {:>9} det {:>10} {} x{}",
                    $label, kind, n, lu_solve, solve, ok(solve_ok), solve / lu_solve.max(1), lu_inv, inv, ok(inv_ok), inv / lu_inv.max(1),
                    cond, ok(cond_ok), lu_det, det, ok(det_ok), det / lu_det.max(1));
            }
            pub fn run() {
                let mut seed = 0x9E3779B97F4A7C15u64;
                let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545F4914F6CDD1D) };
                for n in [2usize, 4, 8, 16, 32] {
                    // well-conditioned: entries in (-1/2, 1/2) over 2^8, diagonal n
                    let mut e = Vec::new();
                    for i in 0..n { for j in 0..n {
                        let r = (next() % 255) as i32 - 127;
                        let v = X::from_int(r) / X::from_int(256);
                        e.push(if i == j { v + X::from_int(n as i32) } else { v });
                    } }
                    report("diag-dominant", n, &FixedMatrix::from_slice(n, n, &e));
                }
                // the matrix exponential beside the Pade form it replaced: entries in
                // (-1/2, 1/2) (norm about n / 4) and the same times 8
                for n in [2usize, 3, 4, 8, 16] {
                    for (kind, mul) in [("small", 1i32), ("norm x8", 8)] {
                        let e: Vec<X> = (0..n * n).map(|_| X::from_int(((next() % 255) as i32 - 127) * mul) / X::from_int(256)).collect();
                        let a = FixedMatrix::from_slice(n, n, &e);
                        let (pade, _) = time(|| <X as MatrixFunctions>::exp(&a).is_ok());
                        let (exact, ok) = time(|| matrix_exp(&a).is_ok());
                        println!("{:<9} exp {:<8} n={:<3} pade {:>10} certified {:>11} {} x{}", $label, kind, n, pade, exact, if ok { "ok " } else { "err" }, exact / pade.max(1));
                    }
                }
                for n in [2usize, 4, 6, 8, 10, 12] {
                    // Hilbert: 1 / (i + j + 1), rounded to the format
                    let e: Vec<X> = (0..n * n).map(|k| X::from_int(1) / X::from_int((k / n + k % n + 1) as i32)).collect();
                    report("hilbert", n, &FixedMatrix::from_slice(n, n, &e));
                }
            }
        }
    };
}

suite!(q16, i32, 16, "Q16.16");
suite!(q64, i128, 64, "Q64.64");
suite!(q128, I256, 128, "Q128.128");

fn main() {
    q16::run();
    q64::run();
    q128::run();
}
