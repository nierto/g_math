//! Nanoseconds per call (best of several batches), 0.7.8 beside the tree.
use std::time::Instant;
use std::hint::black_box;

macro_rules! side {
    ($m:ident, $k:ident, $S:ty, $F:literal) => {
        pub mod $m {
            use super::*;
            use $k::fixed_point::imperative::matrix_functions::{matrix_exp, matrix_log, matrix_pow, matrix_sqrt};
            use $k::fixed_point::imperative::{derived, fused, decompose};
            use $k::fixed_point::imperative::lie_group::{GLn, SOn, SO3, LieGroup};
            use $k::fixed_point::imperative::manifold::{Grassmannian, Manifold, SPDManifold, Sphere, StiefelManifold, HyperbolicSpace};
            use $k::fixed_point::{Fixed, FixedMatrix, FixedVector};
            use $k::canonical::{evaluate, evaluate_sincos, evaluate_matrix, gmath_parse, LazyMatrixExpr};
            type X = Fixed<$S, $F>;
            fn time(reps: u32, mut f: impl FnMut()) -> u128 {
                f();
                let mut best = u128::MAX;
                for _ in 0..5 {
                    let t = Instant::now();
                    for _ in 0..reps { f(); }
                    best = best.min(t.elapsed().as_nanos() / reps as u128);
                }
                best
            }
            fn q(a: i32, b: i32) -> X { X::from_int(a) / X::from_int(b) }
            pub fn run() -> Vec<(&'static str, u128)> {
                let mut seed = 0x9E3779B97F4A7C15u64;
                let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545F4914F6CDD1D) };
                let mut small = |n: usize| -> Vec<X> { (0..n).map(|_| q((next() % 255) as i32 - 127, 256)).collect() };
                let mut out: Vec<(&'static str, u128)> = Vec::new();
                // scalars
                let x = q(37, 64); let y = q(5, 3);
                out.push(("exp", time(2000, || { black_box(black_box(x).exp()); })));
                out.push(("ln", time(2000, || { black_box(black_box(y).ln()); })));
                out.push(("sin", time(2000, || { black_box(black_box(x).sin()); })));
                out.push(("tanh", time(2000, || { black_box(black_box(x).tanh()); })));
                out.push(("sqrt", time(2000, || { black_box(black_box(y).sqrt()); })));
                out.push(("pow", time(2000, || { black_box(black_box(y).pow(x)); })));
                out.push(("silu", time(2000, || { black_box(fused::silu(black_box(x))); })));
                out.push(("sigmoid_mul", time(2000, || { black_box(fused::sigmoid_mul(black_box(x), black_box(y))); })));
                // vectors
                let v64 = FixedVector::from_slice(&small(64));
                let w64 = FixedVector::from_slice(&small(64));
                out.push(("dot 64", time(2000, || { black_box(black_box(&v64).dot(&w64)); })));
                out.push(("length 64", time(2000, || { black_box(black_box(&v64).length()); })));
                out.push(("normalized 64", time(1000, || { black_box(black_box(&v64).normalized()); })));
                let sc = small(64);
                out.push(("softmax 64", time(300, || { black_box(fused::softmax(black_box(&sc)).is_ok()); })));
                // linear algebra
                for (n, tags) in [(4usize, ["solve 4", "inverse 4", "determinant 4", "cond_1 4", "matmul 4", "lu 4"]), (8, ["solve 8", "inverse 8", "determinant 8", "cond_1 8", "matmul 8", "lu 8"])] {
                    let mut e = small(n * n);
                    for i in 0..n { e[i * n + i] = e[i * n + i] + X::from_int(2); }
                    let a = FixedMatrix::from_slice(n, n, &e);
                    let b = FixedVector::from_slice(&small(n));
                    out.push((tags[0], time(100, || { black_box(derived::solve(black_box(&a), &b).is_ok()); })));
                    out.push((tags[1], time(100, || { black_box(derived::inverse(black_box(&a)).is_ok()); })));
                    out.push((tags[2], time(100, || { black_box(derived::determinant(black_box(&a)).is_ok()); })));
                    out.push((tags[3], time(100, || { black_box(derived::condition_number_1(black_box(&a)).is_ok()); })));
                    out.push((tags[4], time(300, || { black_box(black_box(&a) * &a); })));
                    out.push((tags[5], time(300, || { black_box(decompose::lu_decompose(black_box(&a)).is_ok()); })));
                }
                let mut e = small(24); for i in 0..4 { e[i * 4 + i] = e[i * 4 + i] + X::from_int(2); }
                let tall = FixedMatrix::from_slice(6, 4, &e);
                let b6 = FixedVector::from_slice(&small(6));
                out.push(("least_squares 6x4", time(100, || { black_box(derived::least_squares(black_box(&tall), &b6).is_ok()); })));
                out.push(("pseudoinverse 6x4", time(50, || { black_box(derived::pseudoinverse(black_box(&tall)).is_ok()); })));
                // matrix functions, order 3
                let bm = small(9);
                let bmat = FixedMatrix::from_slice(3, 3, &bm);
                let spdm = &(&bmat * &bmat.transpose()) + &FixedMatrix::identity(3);
                out.push(("matrix_exp 3", time(50, || { black_box(matrix_exp(black_box(&bmat)).is_ok()); })));
                out.push(("matrix_sqrt 3", time(30, || { black_box(matrix_sqrt(black_box(&spdm)).is_ok()); })));
                out.push(("matrix_log 3", time(20, || { black_box(matrix_log(black_box(&spdm)).is_ok()); })));
                out.push(("matrix_pow 3", time(20, || { black_box(matrix_pow(black_box(&spdm), q(1, 3)).is_ok()); })));
                // manifolds
                let n = 3usize;
                let pack = |m: &FixedMatrix<X>| FixedVector::from_slice(&(0..n).flat_map(|i| (i..n).map(move |j| (i, j))).map(|(i, j)| m.get(i, j)).collect::<Vec<_>>());
                let p = pack(&spdm);
                let qq = pack(&(&(&bmat.transpose() * &bmat) + &FixedMatrix::identity(3)));
                let tv = pack(&(&bmat + &bmat.transpose()));
                let spd = SPDManifold { n };
                out.push(("SPD exp_map 3", time(20, || { black_box(spd.exp_map(black_box(&p), &tv).is_ok()); })));
                out.push(("SPD log_map 3", time(20, || { black_box(spd.log_map(black_box(&p), &qq).is_ok()); })));
                out.push(("SPD distance 3", time(20, || { black_box(spd.distance(black_box(&p), &qq).is_ok()); })));
                let (a3, c3) = (FixedVector::from_slice(&bm[..3]), FixedVector::from_slice(&bm[3..6]));
                let so = SOn { n };
                out.push(("SOn exp_map 3", time(20, || { black_box(Manifold::<X>::exp_map(&so, black_box(&a3), &c3).is_ok()); })));
                out.push(("SOn log_map 3", time(20, || { black_box(Manifold::<X>::log_map(&so, black_box(&a3), &c3).is_ok()); })));
                out.push(("SOn lie_exp 3", time(30, || { black_box(LieGroup::<X>::lie_exp(&so, black_box(&a3)).is_ok()); })));
                let (a9, c9) = (FixedVector::from_slice(&bm), FixedVector::from_slice(&bm.iter().rev().cloned().collect::<Vec<_>>()));
                let gl = GLn { n };
                out.push(("GLn exp_map 3", time(20, || { black_box(Manifold::<X>::exp_map(&gl, black_box(&a9), &c9).is_ok()); })));
                out.push(("GLn log_map 3", time(20, || { black_box(Manifold::<X>::log_map(&gl, black_box(&a9), &c9).is_ok()); })));
                out.push(("SO3 lie_exp", time(300, || { black_box(LieGroup::<X>::lie_exp(&SO3, black_box(&a3)).is_ok()); })));
                // Grassmannian / Stiefel (5, 2): frames e1,e2 and a tangent in the complement
                let (zero, one) = (X::from_int(0), X::from_int(1));
                let frame = FixedVector::from_slice(&[one, zero, zero, zero, zero, zero, one, zero, zero, zero]);
                let s = small(6);
                let tang = FixedVector::from_slice(&[zero, zero, s[0], s[1], s[2], zero, zero, s[3], s[4], s[5]]);
                let gr = Grassmannian { k: 2, n: 5 };
                let far = gr.exp_map(&frame, &tang);
                out.push(("Gr(2,5) exp_map", time(30, || { black_box(gr.exp_map(black_box(&frame), &tang).is_ok()); })));
                if let Ok(far) = &far {
                    out.push(("Gr(2,5) log_map", time(20, || { black_box(gr.log_map(black_box(&frame), far).is_ok()); })));
                    out.push(("Gr(2,5) distance", time(20, || { black_box(gr.distance(black_box(&frame), far).is_ok()); })));
                }
                let st = StiefelManifold { k: 2, n: 5 };
                out.push(("St(2,5) exp_map", time(30, || { black_box(st.exp_map(black_box(&frame), &tang).is_ok()); })));
                // closed-form manifolds (certified since 0.7.0)
                let sp = Sphere { dim: 2 };
                let sbase = FixedVector::from_slice(&[one, zero, zero]);
                let stan = FixedVector::from_slice(&[zero, q(1, 3), q(1, 5)]);
                out.push(("Sphere exp_map", time(300, || { black_box(sp.exp_map(black_box(&sbase), &stan).is_ok()); })));
                let hy = HyperbolicSpace { dim: 2 };
                out.push(("Hyperbolic exp_map", time(300, || { black_box(hy.exp_map(black_box(&sbase), &stan).is_ok()); })));
                // canonical
                let lx = gmath_parse::<X>("0.459459459").unwrap();
                out.push(("evaluate sin", time(500, || { black_box(evaluate(&lx.clone().sin()).is_ok()); })));
                out.push(("evaluate_sincos", time(500, || { black_box(evaluate_sincos(black_box(&lx)).is_ok()); })));
                // an operand in the binary domain (an integer literal)
                let li = gmath_parse::<X>("2").unwrap();
                out.push(("evaluate sin(2)", time(500, || { black_box(evaluate(&li.clone().sin()).is_ok()); })));
                out.push(("evaluate exp(2)", time(500, || { black_box(evaluate(&li.clone().exp()).is_ok()); })));
                out.push(("evaluate_sincos(2)", time(500, || { black_box(evaluate_sincos(black_box(&li)).is_ok()); })));
                let chain = || LazyMatrixExpr::from(bmat.clone()).exp() * LazyMatrixExpr::from(spdm.clone());
                out.push(("evaluate_matrix exp(A)B", time(30, || { black_box(evaluate_matrix(&chain()).is_ok()); })));
                out
            }
        }
    };
}

mod q16 { use super::*; side!(new, gnew, i32, 16); side!(old, gold, i32, 16); }
mod q32 { use super::*; side!(new, gnew, i64, 32); side!(old, gold, i64, 32); }
mod q64 { use super::*; side!(new, gnew, i128, 64); side!(old, gold, i128, 64); }
mod q128n { use super::*; side!(new, gnew, gnew::fixed_point::I256, 128); }
mod q128o { use super::*; side!(old, gold, gold::fixed_point::I256, 128); }

fn show(label: &str, old: Vec<(&'static str, u128)>, new: Vec<(&'static str, u128)>) {
    for (name, n) in &new {
        let o = old.iter().find(|(k, _)| k == name).map(|(_, v)| *v);
        match o {
            Some(o) => println!("{label}\t{name}\t{o}\t{n}\t{}.{:02}", n * 100 / o.max(1) / 100, n * 100 / o.max(1) % 100),
            None => println!("{label}\t{name}\t-\t{n}\t-"),
        }
    }
}

fn main() {
    println!("format\toperation\t0.7.8 ns\ttree ns\tratio");
    show("Q16.16", q16::old::run(), q16::new::run());
    show("Q32.32", q32::old::run(), q32::new::run());
    show("Q64.64", q64::old::run(), q64::new::run());
    show("Q128.128", q128o::old::run(), q128n::new::run());
}
