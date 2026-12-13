//! Smoke test: does the general SO(n) path at n = 3 return what the SO(3)
//! closed form returns, and what does each cost? Integers only.
use g_math::fixed_point::imperative::lie_group::{LieGroup, SOn, SO3};
use g_math::fixed_point::imperative::manifold::Manifold;
use g_math::fixed_point::{Fixed, FixedVector};
use std::time::Instant;

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal, $label:literal) => {
        mod $m {
            use super::*;
            type X = Fixed<$S, $F>;
            pub fn run() {
                let mut seed = 0x9E3779B97F4A7C15u64;
                let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545F4914F6CDD1D) };
                let vs: Vec<FixedVector<X>> = (0..400).map(|_| FixedVector::from_slice(&(0..3).map(|_| X::from_int((next() % 255) as i32 - 127) / X::from_int(96)).collect::<Vec<_>>())).collect();
                let so = SOn { n: 3 };
                let (mut same_exp, mut same_log, mut same_map, mut n_exp, mut n_log, mut n_map) = (0, 0, 0, 0, 0, 0);
                let (mut t_gen, mut t_closed) = (0u128, 0u128);
                for (i, v) in vs.iter().enumerate() {
                    let t0 = Instant::now();
                    let g = LieGroup::<X>::lie_exp(&so, v);
                    t_gen += t0.elapsed().as_nanos();
                    let t0 = Instant::now();
                    let c = LieGroup::<X>::lie_exp(&SO3, v);
                    t_closed += t0.elapsed().as_nanos();
                    if let (Ok(g), Ok(c)) = (&g, &c) {
                        n_exp += 1;
                        if (0..9).all(|k| g.get(k / 3, k % 3) == c.get(k / 3, k % 3)) { same_exp += 1; }
                        if let (Ok(lg), Ok(lc)) = (LieGroup::<X>::lie_log(&so, g), LieGroup::<X>::lie_log(&SO3, c)) {
                            n_log += 1;
                            if lg.as_slice() == lc.as_slice() { same_log += 1; }
                        }
                    }
                    let w = &vs[(i + 1) % vs.len()];
                    if let (Ok(a), Ok(b)) = (Manifold::<X>::log_map(&so, v, w), Manifold::<X>::log_map(&SO3, v, w)) {
                        n_map += 1;
                        if a.as_slice() == b.as_slice() { same_map += 1; }
                    }
                }
                println!("{:<9} lie_exp identical {same_exp}/{n_exp}, lie_log identical {same_log}/{n_log}, log_map identical {same_map}/{n_map}; lie_exp per call: general {} ns, closed form {} ns", $label, t_gen / 400, t_closed / 400);
            }
        }
    };
}
suite!(q22, i32, 10, "Q22.10");
suite!(q16, i32, 16, "Q16.16");
suite!(q32, i64, 32, "Q32.32");
suite!(q64, i128, 64, "Q64.64");
fn main() { q22::run(); q16::run(); q32::run(); q64::run(); }
