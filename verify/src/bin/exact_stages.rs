//! Where the exact tree evaluation spends its time: for each operation and
//! format, the stage attempts of every `exact::settle` inside one call (0 the
//! compute tier, 1.. the `Mpf` capacities) with their nanoseconds, summed over
//! a seeded sample. Integers only.
//!
//! Usage: `exact_stages`

use g_math::fixed_point::imperative::matrix_functions::{matrix_exp, matrix_log, matrix_pow, matrix_sqrt};
use g_math::fixed_point::imperative::derived;
use g_math::fixed_point::imperative::lie_group::{GLn, SOn};
use g_math::fixed_point::imperative::manifold::{Grassmannian, HyperbolicSpace, Manifold, SPDManifold, Sphere, StiefelManifold};
use g_math::fixed_point::imperative::verify_hook::take_attempts;
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, I256};
use std::time::Instant;

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal, $label:literal) => {
        mod $m {
            use super::*;
            type X = Fixed<$S, $F>;
            fn q(a: i32, b: i32) -> X { X::from_int(a) / X::from_int(b) }
            fn probe(name: &str, calls: &mut dyn FnMut(u64)) {
                let _ = take_attempts();
                let _ = g_math::fixed_point::imperative::verify_hook::take_mpf_counts();
                let t0 = Instant::now();
                let n = 40u64;
                for i in 0..n { calls(i); }
                let total = t0.elapsed().as_nanos() as u64 / n;
                let mut per = [(0u64, 0u64); 9];
                let mut settles = 0u64;
                for (stage, ns) in take_attempts() {
                    let k = stage.clamp(0, 8) as usize;
                    per[k].0 += 1; per[k].1 += ns;
                    if stage == 0 { settles += 1; }
                }
                let inside: u64 = per.iter().map(|p| p.1).sum::<u64>() / n;
                let parts: Vec<String> = per.iter().enumerate().filter(|(_, p)| p.0 > 0)
                    .map(|(k, p)| format!("s{}: {}x {}ns", k, p.0 / n.max(1) + u64::from(p.0 % n != 0), p.1 / n)).collect();
                println!("{:<9} {:<18} total {:>9} ns | in settle {:>9} | settles/call {:>2} | {}", $label, name, total, inside, settles / n, parts.join(", "));
                if std::env::var_os("GMATH_MPF_COUNTS").is_some() {
                    let c = g_math::fixed_point::imperative::verify_hook::take_mpf_counts();
                    let line: Vec<String> = g_math::fixed_point::imperative::verify_hook::MPF_OPS.iter().zip(c.iter()).filter(|(_, v)| **v > 0).map(|(k, v)| format!("{k} {}", v / n)).collect();
                    println!("          {:<18} Mpf operations per call: {}", "", line.join(", "));
                }
            }
            pub fn run() {
                let mut seed = 0x9E3779B97F4A7C15u64;
                let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545F4914F6CDD1D) };
                let mut small = |n: usize| -> Vec<X> { (0..n).map(|_| q((next() % 255) as i32 - 127, 256)).collect() };
                let mats: Vec<FixedMatrix<X>> = (0..40).map(|_| FixedMatrix::from_slice(3, 3, &small(9))).collect();
                let spds: Vec<FixedMatrix<X>> = mats.iter().map(|b| &(b * &b.transpose()) + &FixedMatrix::identity(3)).collect();
                probe("matrix_exp 3", &mut |i| { let _ = matrix_exp(&mats[i as usize]); });
                probe("matrix_sqrt 3", &mut |i| { let _ = matrix_sqrt(&spds[i as usize]); });
                probe("matrix_log 3", &mut |i| { let _ = matrix_log(&spds[i as usize]); });
                let pack = |m: &FixedMatrix<X>| FixedVector::from_slice(&(0..3).flat_map(|i| (i..3).map(move |j| (i, j))).map(|(i, j)| m.get(i, j)).collect::<Vec<_>>());
                let spd = SPDManifold { n: 3 };
                probe("SPD exp_map 3", &mut |i| { let b = &mats[i as usize]; let _ = spd.exp_map(&pack(&spds[i as usize]), &pack(&(b + &b.transpose()))); });
                probe("SPD log_map 3", &mut |i| { let _ = spd.log_map(&pack(&spds[i as usize]), &pack(&spds[(i as usize + 1) % 40])); });
                probe("SPD distance 3", &mut |i| { let _ = spd.distance(&pack(&spds[i as usize]), &pack(&spds[(i as usize + 1) % 40])); });
                probe("SPD transport 3", &mut |i| { let b = &mats[i as usize]; let _ = spd.parallel_transport(&pack(&spds[i as usize]), &pack(&spds[(i as usize + 1) % 40]), &pack(&(b + &b.transpose()))); });
                probe("matrix_pow 3", &mut |i| { let _ = matrix_pow(&spds[i as usize], q(1, 3)); });
                let so = SOn { n: 3 };
                let vs: Vec<FixedVector<X>> = (0..41).map(|_| FixedVector::from_slice(&small(3))).collect();
                probe("SOn log_map 3", &mut |i| { let _ = Manifold::<X>::log_map(&so, &vs[i as usize], &vs[i as usize + 1]); });
                probe("SOn exp_map 3", &mut |i| { let _ = Manifold::<X>::exp_map(&so, &vs[i as usize], &vs[i as usize + 1]); });
                probe("SOn distance 3", &mut |i| { let _ = Manifold::<X>::distance(&so, &vs[i as usize], &vs[i as usize + 1]); });
                probe("SOn transport 3", &mut |i| { let _ = Manifold::<X>::parallel_transport(&so, &vs[i as usize], &vs[i as usize + 1], &vs[i as usize]); });
                let gl = GLn { n: 3 };
                let gs: Vec<FixedVector<X>> = (0..41).map(|_| FixedVector::from_slice(&small(9))).collect();
                probe("GLn log_map 3", &mut |i| { let _ = Manifold::<X>::log_map(&gl, &gs[i as usize], &gs[i as usize + 1]); });
                probe("GLn exp_map 3", &mut |i| { let _ = Manifold::<X>::exp_map(&gl, &gs[i as usize], &gs[i as usize + 1]); });
                let (zero, one) = (X::from_int(0), X::from_int(1));
                let frame = FixedVector::from_slice(&[one, zero, zero, zero, zero, zero, one, zero, zero, zero]);
                let gr = Grassmannian { k: 2, n: 5 };
                let fars: Vec<FixedVector<X>> = (0..40).map(|_| { let s = small(6); gr.exp_map(&frame, &FixedVector::from_slice(&[zero, zero, s[0], s[1], s[2], zero, zero, s[3], s[4], s[5]])).unwrap() }).collect();
                probe("Gr(2,5) log_map", &mut |i| { let _ = gr.log_map(&frame, &fars[i as usize]); });
                probe("Gr(2,5) distance", &mut |i| { let _ = gr.distance(&frame, &fars[i as usize]); });
                let tangs: Vec<FixedVector<X>> = (0..40).map(|_| { let s = small(6); FixedVector::from_slice(&[zero, zero, s[0], s[1], s[2], zero, zero, s[3], s[4], s[5]]) }).collect();
                probe("Gr(2,5) exp_map", &mut |i| { let _ = gr.exp_map(&frame, &tangs[i as usize]); });
                probe("Gr(2,5) transport", &mut |i| { let _ = gr.parallel_transport(&frame, &fars[i as usize], &tangs[i as usize]); });
                let st = StiefelManifold { k: 2, n: 5 };
                probe("St(2,5) exp_map", &mut |i| { let _ = st.exp_map(&frame, &tangs[i as usize]); });
                probe("St(2,5) log_map", &mut |i| { let _ = st.log_map(&frame, &fars[i as usize]); });
                // the closed-form manifolds (their formulas call the engines)
                let hbase = FixedVector::from_slice(&[one, zero, zero, zero]);
                let htan: Vec<FixedVector<X>> = (0..40).map(|_| { let s = small(3); FixedVector::from_slice(&[zero, s[0], s[1], s[2]]) }).collect();
                let hy = HyperbolicSpace { dim: 3 };
                let hfar: Vec<FixedVector<X>> = htan.iter().map(|t| hy.exp_map(&hbase, t).unwrap()).collect();
                probe("Hyperbolic exp_map", &mut |i| { let _ = hy.exp_map(&hbase, &htan[i as usize]); });
                probe("Hyperbolic log_map", &mut |i| { let _ = hy.log_map(&hbase, &hfar[i as usize]); });
                probe("Hyperbolic distance", &mut |i| { let _ = hy.distance(&hbase, &hfar[i as usize]); });
                probe("Hyperbolic transport", &mut |i| { let _ = hy.parallel_transport(&hbase, &hfar[i as usize], &htan[i as usize]); });
                let sp = Sphere { dim: 3 };
                probe("Sphere exp_map", &mut |i| { let _ = sp.exp_map(&hbase, &htan[i as usize]); });
                let big: Vec<FixedMatrix<X>> = (0..40).map(|_| { let mut e = small(64); for i in 0..8 { e[i * 8 + i] = e[i * 8 + i] + X::from_int(2); } FixedMatrix::from_slice(8, 8, &e) }).collect();
                let rhs = FixedVector::from_slice(&small(8));
                probe("solve 8", &mut |i| { let _ = derived::solve(&big[i as usize], &rhs); });
                probe("determinant 8", &mut |i| { let _ = derived::determinant(&big[i as usize]); });
                probe("cond_1 8", &mut |i| { let _ = derived::condition_number_1(&big[i as usize]); });
                probe("inverse 8", &mut |i| { let _ = derived::inverse(&big[i as usize]); });
                let four: Vec<FixedMatrix<X>> = (0..40).map(|_| { let mut e = small(16); for i in 0..4 { e[i * 4 + i] = e[i * 4 + i] + X::from_int(2); } FixedMatrix::from_slice(4, 4, &e) }).collect();
                probe("determinant 4", &mut |i| { let _ = derived::determinant(&four[i as usize]); });
                probe("cond_1 4", &mut |i| { let _ = derived::condition_number_1(&four[i as usize]); });
                let tall: Vec<FixedMatrix<X>> = (0..40).map(|_| { let mut e = small(24); for i in 0..4 { e[i * 4 + i] = e[i * 4 + i] + X::from_int(2); } FixedMatrix::from_slice(6, 4, &e) }).collect();
                probe("pseudoinverse 6x4", &mut |i| { let _ = derived::pseudoinverse(&tall[i as usize]); });
                let v64: Vec<FixedVector<X>> = (0..40).map(|_| FixedVector::from_slice(&small(64))).collect();
                probe("normalized 64", &mut |i| { let _ = v64[i as usize].normalized(); });
            }
        }
    };
}

suite!(q22, i32, 10, "Q22.10");
suite!(q16, i32, 16, "Q16.16");
suite!(q32, i64, 32, "Q32.32");
suite!(q64, i128, 64, "Q64.64");
suite!(q128, I256, 128, "Q128.128");

fn main() {
    q22::run(); q16::run(); q32::run(); q64::run(); q128::run();
}
