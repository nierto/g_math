//! Seeded runs of the ODE integrators on linear systems, for
//! `check_ode_samples.py`, which evaluates the same discrete schemes in exact
//! rationals and the true solutions with mpmath.
//!
//! The right-hand side is `x' = A x` (`FixedMatrix::mul_vector`, each
//! component the nearest value) and the Hamiltonian system is
//! `q' = p`, `p' = -K q`, so the checker can evaluate them exactly.
//!
//! One line per run, tab separated: name, word bits, fraction bits, input
//! groups (words big-endian hex, `#n` counts), result words or `panic`.
//!
//! Usage: `ode_samples <seed> <cases per function and format>`

use g_math::fixed_point::imperative::ode::{monitor_invariant, ode_fn, rk4_integrate, rk4_step, verlet_integrate, verlet_step, HamiltonianSystem};
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, Storage, WideInt, I256};
use std::io::Write;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}
fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }

/// A word of magnitude below `2^bits`, either sign.
fn below_bits<S: Storage>(r: &mut Rng, bits: u32) -> S {
    let mut bytes = vec![0u8; S::BYTES];
    for b in bytes.iter_mut() { *b = r.next() as u8; }
    for i in bits..S::BITS { bytes[(S::BITS - 1 - i) as usize / 8] &= !(1u8 << (i % 8)); }
    let m = S::from_be_slice(&bytes);
    if r.next() & 1 == 1 { -m } else { m }
}

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            use super::*;
            type S = $S;
            const F: u32 = $F;
            type X = Fixed<S, $F>;
            type V = FixedVector<X>;
            fn w(x: X) -> String { hex(&x.raw().to_be_vec()) }
            fn g(v: &[X]) -> String { v.iter().map(|x| w(*x)).collect::<Vec<_>>().join(" ") }
            fn emit(out: &mut impl Write, name: &str, groups: &[String], result: String) {
                writeln!(out, "{name}\t{}\t{F}\t{}\t{result}", <S as WideInt>::BITS, groups.join("\t")).unwrap();
            }
            fn vec_of(r: &mut Rng, n: usize, bits: u32) -> Vec<X> { (0..n).map(|_| X::from_raw(below_bits::<S>(r, bits))).collect() }

            /// `q' = p`, `p' = -K q`.
            struct Spring { k: FixedMatrix<X> }
            impl HamiltonianSystem<X> for Spring {
                fn force(&self, q: &V, _p: &V) -> V { -&self.k.mul_vector(q) }
                fn velocity(&self, _q: &V, p: &V) -> V { p.clone() }
                fn energy(&self, _q: &V, _p: &V) -> X { X::ZERO }
            }

            pub fn run(out: &mut impl Write, seed: u64, cases: usize) {
                let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 8 ^ F as u64 ^ 0x0DE5);
                for _ in 0..cases {
                    let n = 2 + r.below(2) as usize;
                    // entries below 1/2, states below 1, steps 2^-3 .. 2^-6 or an arbitrary small word
                    let a = vec_of(&mut r, n * n, F - 1);
                    let x = vec_of(&mut r, n, F);
                    let h = if r.below(3) == 0 { X::from_raw(below_bits::<S>(&mut r, F - 3)).abs() } else { X::from_raw(X::one().raw().shr_bits(3 + r.below(4) as u32)) };
                    if h.raw() == X::ZERO.raw() { continue; }
                    let am = FixedMatrix::from_slice(n, n, &a);
                    let sys = { let am = am.clone(); ode_fn(move |_t: X, y: &V| am.mul_vector(y)) };
                    let nn = format!("#{n}");
                    let caught = |f: &(dyn Fn() -> Vec<X> + std::panic::RefUnwindSafe)| std::panic::catch_unwind(f).map_or("panic".to_string(), |v| g(&v));
                    let xv = V::from_slice(&x);
                    emit(out, "rk4_step", &[g(&a), g(&x), w(h), nn.clone()], caught(&|| rk4_step(&sys, X::ZERO, &xv, h).as_slice().to_vec()));
                    let steps = 2 + r.below(15) as usize;
                    let t_end = (0..steps).fold(X::ZERO, |t, _| t + h);
                    emit(out, "rk4_integrate", &[g(&a), g(&x), w(h), nn.clone(), format!("#{steps}")], caught(&|| rk4_integrate(&sys, &xv, X::ZERO, t_end, h).last().unwrap().x.as_slice().to_vec()));
                    // the true solution at t = 1 with steps 1/8 and 1/16 (convergence order)
                    let eighth = X::from_raw(X::one().raw().shr_bits(3));
                    let sixteenth = X::from_raw(X::one().raw().shr_bits(4));
                    emit(out, "rk4_solution", &[g(&a), g(&x), nn.clone()], caught(&|| {
                        let mut v = rk4_integrate(&sys, &xv, X::ZERO, X::one(), eighth).last().unwrap().x.as_slice().to_vec();
                        v.extend_from_slice(rk4_integrate(&sys, &xv, X::ZERO, X::one(), sixteenth).last().unwrap().x.as_slice());
                        v
                    }));
                    // Hamiltonian: K = B B^T + I / 4 scaled small, q and p below 1
                    let k = vec_of(&mut r, n * n, F - 1);
                    let (q, p) = (vec_of(&mut r, n, F), vec_of(&mut r, n, F));
                    let spring = Spring { k: FixedMatrix::from_slice(n, n, &k) };
                    let (qv, pv) = (V::from_slice(&q), V::from_slice(&p));
                    emit(out, "verlet_step", &[g(&k), g(&q), g(&p), w(h), nn.clone()], caught(&|| { let (a, b) = verlet_step(&spring, &qv, &pv, h); [a.as_slice(), b.as_slice()].concat() }));
                    emit(out, "verlet_integrate", &[g(&k), g(&q), g(&p), w(h), nn.clone(), format!("#{steps}")], caught(&|| { let t = verlet_integrate(&spring, &qv, &pv, X::ZERO, t_end, h); let l = t.last().unwrap(); [l.q.as_slice(), l.p.as_slice()].concat() }));
                    // the drift monitor: |C(x_i) - C(x_0)| for C = the first component
                    emit(out, "monitor_invariant", &[g(&a), g(&x), w(h), nn.clone(), format!("#{steps}")], caught(&|| {
                        let traj = rk4_integrate(&sys, &xv, X::ZERO, t_end, h);
                        let (max, drifts) = monitor_invariant(|y: &V| y[0], &traj);
                        let mut v = vec![max];
                        v.extend(drifts);
                        v.extend(traj.iter().map(|pt| pt.x[0]));
                        v
                    }));
                }
            }
        }
    };
}
suite!(q22_10, i32, 10);
suite!(q16_16, i32, 16);
suite!(q8_24, i32, 24);
suite!(q32_32, i64, 32);
suite!(q64_64, i128, 64);
suite!(q128_128, I256, 128);

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        eprintln!("usage: ode_samples <seed> <cases per function and format>");
        std::process::exit(2);
    }
    let (seed, cases): (u64, usize) = (a[1].parse().expect("seed"), a[2].parse().expect("cases"));
    std::panic::set_hook(Box::new(|_| {}));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    q22_10::run(&mut out, seed, cases);
    q16_16::run(&mut out, seed, cases);
    q8_24::run(&mut out, seed, cases);
    q32_32::run(&mut out, seed, cases);
    q64_64::run(&mut out, seed, cases);
    q128_128::run(&mut out, seed, cases);
}
