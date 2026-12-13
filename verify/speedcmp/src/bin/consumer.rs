//! The kernels the known consumers call on their hot paths, 0.7.8 beside the
//! tree, at the formats they run (Q22.10 and Q16.16). Nanoseconds per call,
//! best of five batches.
use std::hint::black_box;
use std::time::Instant;

macro_rules! side {
    ($m:ident, $k:ident, $F:literal) => {
        pub mod $m {
            use super::*;
            use $k::fixed_point::imperative::fused;
            use $k::fixed_point::imperative::decompose::{cholesky_decompose, lu_decompose, svd_decompose};
            use $k::fixed_point::imperative::manifold::{HyperbolicSpace, Manifold, Sphere};
            use $k::fixed_point::{wide, Fixed, FixedMatrix, FixedVector};
            type X = Fixed<i32, $F>;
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
                let mut small = |n: usize| -> Vec<X> { (0..n).map(|_| q((next() % 255) as i32 - 127, 64)).collect() };
                let mut out: Vec<(&'static str, u128)> = Vec::new();
                // activations and normalisation (dimension 4096, as a hidden state)
                let x = small(4096);
                let w: Vec<X> = small(4096).iter().map(|v| *v + X::from_int(1)).collect();
                out.push(("rms_norm 4096", time(50, || { black_box(fused::rms_norm(black_box(&x), &w, 1i128 << 44).is_ok()); })));
                out.push(("rms_norm_factor 4096", time(100, || { black_box(fused::rms_norm_factor(black_box(&x), q(1, 512)).is_ok()); })));
                out.push(("silu x4096", time(20, || { for v in &x { black_box(fused::silu(black_box(*v))); } })));
                let mut buf = x.clone();
                out.push(("sigmoid_mul_in_place 4096", time(20, || { buf.copy_from_slice(&x); fused::sigmoid_mul_in_place(black_box(&mut buf), &w); })));
                out.push(("softcap_in_place 4096", time(20, || { buf.copy_from_slice(&x); fused::softcap_in_place(black_box(&mut buf), X::from_int(8)); })));
                // attention
                let scores = small(256);
                out.push(("softmax 256", time(100, || { black_box(fused::softmax(black_box(&scores)).is_ok()); })));
                let values = small(256 * 64);
                out.push(("softmax_mix_flat 256x64", time(50, || { black_box(fused::softmax_mix_flat(black_box(&scores), &values, 64).is_ok()); })));
                let keys = small(256 * 64);
                let query = small(64);
                out.push(("dot_many 256x64", time(200, || { black_box(fused::dot_many(black_box(&query), &keys, 64)); })));
                let probs = fused::softmax(&scores).unwrap();
                out.push(("entropy 256", time(100, || { black_box(fused::entropy(black_box(&probs)).is_ok()); })));
                // scalars
                let (a, b) = (q(37, 64), q(5, 3));
                out.push(("sqrt", time(5000, || { black_box(black_box(b).sqrt()); })));
                out.push(("ln", time(5000, || { black_box(black_box(b).ln()); })));
                out.push(("exp", time(5000, || { black_box(black_box(a).exp()); })));
                out.push(("try_sinhcosh", time(5000, || { black_box(black_box(a).try_sinhcosh().is_ok()); })));
                out.push(("try_sincos", time(5000, || { black_box(black_box(a).try_sincos().is_ok()); })));
                // the Q64.64 engines (format-independent)
                let wx: i128 = (37i128 << 64) / 64;
                out.push(("wide::exp_q64", time(5000, || { black_box(wide::exp_q64(black_box(wx))); })));
                out.push(("wide::ln_q64", time(5000, || { black_box(wide::ln_q64(black_box(wx))); })));
                out.push(("wide::sqrt_q64", time(5000, || { black_box(wide::sqrt_q64(black_box(wx))); })));
                out.push(("wide::sigmoid_q64", time(5000, || { black_box(wide::sigmoid_q64(black_box(wx))); })));
                out.push(("wide::silu_q64", time(5000, || { black_box(wide::silu_q64(black_box(wx))); })));
                out.push(("wide::softplus_q64", time(5000, || { black_box(wide::softplus_q64(black_box(wx))); })));
                out.push(("wide::sincos_q64", time(5000, || { black_box(wide::sincos_q64(black_box(wx))); })));
                out.push(("wide::mul_div_nearest", time(5000, || { black_box(wide::mul_div_nearest(black_box(wx), 12345, 67).is_ok()); })));
                out.push(("wide::narrow_q64", time(5000, || { black_box(wide::narrow_q64(black_box(wx), $F)); })));
                // geometry the consumers use: closed-form manifolds, vector normalisation
                let (zero, one) = (X::from_int(0), X::from_int(1));
                let base = FixedVector::from_slice(&[one, zero, zero, zero]);
                let tangent = FixedVector::from_slice(&[zero, q(1, 3), q(1, 5), q(-1, 7)]);
                let hy = HyperbolicSpace { dim: 3 };
                let far = hy.exp_map(&base, &tangent).unwrap();
                out.push(("Hyperbolic exp_map", time(500, || { black_box(hy.exp_map(black_box(&base), &tangent).is_ok()); })));
                out.push(("Hyperbolic log_map", time(500, || { black_box(hy.log_map(black_box(&base), &far).is_ok()); })));
                out.push(("Hyperbolic distance", time(500, || { black_box(hy.distance(black_box(&base), &far).is_ok()); })));
                out.push(("Hyperbolic transport", time(500, || { black_box(hy.parallel_transport(black_box(&base), &far, &tangent).is_ok()); })));
                let sp = Sphere { dim: 3 };
                let sfar = sp.exp_map(&base, &tangent).unwrap();
                out.push(("Sphere exp_map", time(500, || { black_box(sp.exp_map(black_box(&base), &tangent).is_ok()); })));
                out.push(("Sphere transport", time(500, || { black_box(sp.parallel_transport(black_box(&base), &sfar, &tangent).is_ok()); })));
                let pos = FixedVector::from_slice(&small(64));
                out.push(("normalize 64", time(2000, || { let mut p = pos.clone(); p.normalize(); black_box(p); })));
                out.push(("normalize 4", time(5000, || { let mut p = tangent.clone(); p.normalize(); black_box(p); })));
                // decompositions the consumers call
                let mut e = small(16 * 16); for i in 0..16 { e[i * 16 + i] = e[i * 16 + i] + X::from_int(8); }
                let m16 = FixedMatrix::from_slice(16, 16, &e);
                out.push(("svd_decompose 16", time(5, || { black_box(svd_decompose(black_box(&m16)).is_ok()); })));
                let spd = &(&m16 * &m16.transpose()) + &FixedMatrix::identity(16);
                let rhs = FixedVector::from_slice(&small(16));
                out.push(("cholesky + solve 16", time(50, || { black_box(cholesky_decompose(black_box(&spd)).and_then(|c| c.solve(&rhs)).is_ok()); })));
                out.push(("lu + inverse 16", time(20, || { black_box(lu_decompose(black_box(&m16)).and_then(|l| l.inverse()).is_ok()); })));
                out
            }
        }
    };
}

mod q22 { use super::*; side!(new, gnew, 10); side!(old, gold, 10); }
mod q16 { use super::*; side!(new, gnew, 16); side!(old, gold, 16); }

fn show(label: &str, old: Vec<(&'static str, u128)>, new: Vec<(&'static str, u128)>) {
    for ((name, n), (_, o)) in new.iter().zip(&old) {
        println!("{label}\t{name}\t{o}\t{n}\t{}.{:02}", n * 100 / o.max(&1) / 100, n * 100 / o.max(&1) % 100);
    }
}

fn main() {
    println!("format\toperation\t0.7.8 ns\ttree ns\tratio");
    show("Q22.10", q22::old::run(), q22::new::run());
    show("Q16.16", q16::old::run(), q16::new::run());
}
