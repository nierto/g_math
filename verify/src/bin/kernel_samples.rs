//! Dump what the vector and fused kernels return for seeded inputs, for
//! `verify/check_kernel_samples.py` to measure against the exact value: the
//! dot products and norms (exact sums, exact integer square roots), the
//! distances, the reciprocal norms, softmax and the softmax mix, SiLU and the
//! RMS normalisation factor (mpmath).
//!
//! Usage: `kernel_samples <seed> <cases per kernel and format>`
//!
//! One line per call, tab separated: kernel, word bits, F, then the input
//! groups and last the output group. A group is storage words in big-endian
//! hex (two's complement) separated by spaces; an integer parameter is
//! written in decimal with a leading `#`. The output is `err:<kind>` for an
//! error.
//!
//! Inputs are sized so that the results fit the format (entries below
//! `2^((I - 8) / 2)` for `I` integer bits); the panic sweep covers the rest.

use g_math::fixed_point::imperative::fused;
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, OverflowDetected, Storage, WideInt, I256, I512};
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
    fn flip(&mut self) -> bool { self.next() & 1 == 1 }
}

fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }

fn magnitude<S: Storage>(r: &mut Rng, bits: u32) -> S {
    let mut bytes = vec![0u8; S::BYTES];
    for b in bytes.iter_mut() {
        *b = r.next() as u8;
    }
    let total = S::BITS;
    for i in bits..total {
        bytes[(total - 1 - i) as usize / 8] &= !(1u8 << (i % 8));
    }
    let top = bits - 1;
    bytes[(total - 1 - top) as usize / 8] |= 1u8 << (top % 8);
    S::from_be_slice(&bytes)
}

/// A word of at most `max_bits` significant bits, either sign; zero one time in sixteen.
fn bounded<S: Storage>(r: &mut Rng, max_bits: u32) -> S {
    if r.below(16) == 0 {
        return S::ZERO;
    }
    let bits = 1 + r.below(max_bits as u64) as u32;
    let m = magnitude::<S>(r, bits);
    if r.flip() { -m } else { m }
}

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            use super::*;
            type S = $S;
            const F: u32 = $F;
            type X = Fixed<$S, $F>;

            fn w(x: X) -> String { hex(&x.raw().to_be_vec()) }
            fn g(v: &[X]) -> String { if v.is_empty() { "-".to_string() } else { v.iter().map(|x| w(*x)).collect::<Vec<_>>().join(" ") } }
            fn res(r: Result<Vec<X>, OverflowDetected>) -> String {
                match r {
                    Ok(v) => g(&v),
                    Err(e) => format!("err:{e:?}"),
                }
            }
            fn emit(out: &mut impl Write, name: &str, groups: &[String], result: String) {
                writeln!(out, "{name}\t{}\t{F}\t{}\t{result}", <S as WideInt>::BITS, groups.join("\t")).unwrap();
            }

            /// Raws whose sums of up to 64 pairwise products fit the format.
            fn bits() -> u32 {
                let int_bits = <S as WideInt>::BITS as i64 - 1 - F as i64;
                (F as i64 + (int_bits - 8).div_euclid(2) - 1) as u32
            }
            fn vec_of(r: &mut Rng, n: usize, max_bits: u32) -> Vec<X> { (0..n).map(|_| X::from_raw(bounded::<S>(r, max_bits))).collect() }

            pub fn run(out: &mut impl Write, seed: u64, cases: usize) {
                let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 8 ^ F as u64);
                let b = bits();
                // small values (below about one) for the kernels whose inputs are
                // scores or activations
                let unit = F.min(<S as WideInt>::BITS - 3);
                for _ in 0..cases {
                    let n = 1 + r.below(40) as usize;
                    let (a, c) = (vec_of(&mut r, n, b), vec_of(&mut r, n, b));
                    let (fa, fc) = (FixedVector::from_slice(&a), FixedVector::from_slice(&c));
                    let two = [g(&a), g(&c)];
                    emit(out, "dot", &two, w(fused::dot(&a, &c)));
                    emit(out, "vector_dot", &two, w(fa.dot(&fc)));
                    emit(out, "dot_precise", &two, w(fa.dot_precise(&fc)));
                    emit(out, "length_squared", &[g(&a)], w(fa.length_squared()));
                    emit(out, "sqrt_sum_sq", &[g(&a)], w(fused::sqrt_sum_sq(&a)));
                    emit(out, "length", &[g(&a)], w(fa.length()));
                    emit(out, "length_fused", &[g(&a)], w(fa.length_fused()));
                    emit(out, "euclidean_distance", &two, w(fused::euclidean_distance(&a, &c)));
                    emit(out, "distance_to", &two, w(fa.distance_to(&fc)));
                    emit(out, "metric_distance_safe", &two, w(fa.metric_distance_safe(&fc)));
                    emit(out, "euclidean_distance_squared", &two, w(fused::euclidean_distance_squared(&a, &c)));

                    // matrix-vector product and many dots against one query
                    let (rows, dim) = (1 + r.below(5) as usize, 1 + r.below(36) as usize);
                    let q = vec_of(&mut r, dim, b);
                    let keys = vec_of(&mut r, rows * dim, b);
                    let scale = X::from_raw(bounded::<S>(&mut r, unit));
                    let km = FixedMatrix::from_slice(rows, dim, &keys);
                    let many = [g(&q), g(&keys), format!("#{dim}")];
                    emit(out, "dot_many", &many, g(&fused::dot_many(&q, &keys, dim)));
                    emit(out, "mul_vector", &many, g(km.mul_vector(&FixedVector::from_slice(&q)).as_slice()));
                    let scaled_in = [many[0].clone(), many[1].clone(), many[2].clone(), w(scale)];
                    emit(out, "dot_many_scaled", &scaled_in, g(&fused::dot_many_scaled(&q, &keys, dim, scale)));
                    let mut buf = vec![X::ZERO; rows];
                    fused::dot_many_into(&q, &keys, dim, &mut buf);
                    emit(out, "dot_many_into", &many, g(&buf));
                    fused::dot_many_scaled_into(&q, &keys, dim, scale, &mut buf);
                    emit(out, "dot_many_scaled_into", &scaled_in, g(&buf));

                    // scores and activations of magnitude up to about one
                    let k = 1 + r.below(12) as usize;
                    let scores = vec_of(&mut r, k, unit);
                    let d = 1 + r.below(6) as usize;
                    let values = vec_of(&mut r, k * d, unit);
                    emit(out, "softmax", &[g(&scores)], res(fused::softmax(&scores)));
                    let mix = fused::softmax_mix_flat(&scores, &values, d);
                    let (mix_out, weights) = match mix {
                        Ok((m, wts)) => (g(&m), g(&wts)),
                        Err(e) => (format!("err:{e:?}"), format!("err:{e:?}")),
                    };
                    let mix_in = [g(&scores), g(&values), format!("#{d}")];
                    emit(out, "softmax_mix", &mix_in, mix_out);
                    emit(out, "softmax_mix_weights", &mix_in, weights);
                    emit(out, "softmax_mix_flat_values", &mix_in, res(fused::softmax_mix_flat_values(&scores, &values, d)));
                    // the same mix through the nested-slice and caller-buffer forms
                    let nested: Vec<&[X]> = values.chunks(d).collect();
                    emit(out, "softmax_mix_nested", &mix_in, res(fused::softmax_mix(&scores, &nested).map(|(m, _)| m)));
                    emit(out, "softmax_mix_nested_weights", &mix_in, res(fused::softmax_mix(&scores, &nested).map(|(_, wts)| wts)));
                    emit(out, "softmax_mix_values", &mix_in, res(fused::softmax_mix_values(&scores, &nested)));
                    let (mut mo, mut wo) = (vec![X::ZERO; d], vec![X::ZERO; k]);
                    let into = fused::softmax_mix_flat_into(&scores, &values, d, &mut mo, &mut wo);
                    emit(out, "softmax_mix_flat_into", &mix_in, res(into.map(|_| mo.clone())));
                    emit(out, "softmax_mix_flat_into_weights", &mix_in, res(into.map(|_| wo.clone())));
                    let into = fused::softmax_mix_flat_values_into(&scores, &values, d, &mut mo);
                    emit(out, "softmax_mix_flat_values_into", &mix_in, res(into.map(|_| mo.clone())));
                    let x = X::from_raw(bounded::<S>(&mut r, <S as WideInt>::BITS - 2));
                    emit(out, "silu", &[w(x)], w(fused::silu(x)));
                    let eps = X::from_raw(bounded::<S>(&mut r, unit).shr_bits(4));
                    let eps = if eps.is_negative() { X::ZERO } else { eps };
                    let act = vec_of(&mut r, n, unit);
                    emit(out, "rms_norm_factor", &[g(&act), w(eps)], res(fused::rms_norm_factor(&act, eps).map(|v| vec![v])));

                    // reciprocal norms: a non-zero vector of entries up to about one,
                    // and a positive scalar
                    let mut nz = vec_of(&mut r, n, unit);
                    if nz.iter().all(|v| v.is_zero()) {
                        nz[0] = X::from_raw(<S as WideInt>::one());
                    }
                    // (a result beyond the format is a panic, judged by the checker)
                    {
                        // infallible: a panic is written as such and judged by the checker
                        let got = std::panic::catch_unwind(|| fused::inv_sqrt_sum_sq(&nz));
                        emit(out, "inv_sqrt_sum_sq", &[g(&nz)], got.map_or("panic".to_string(), w));
                    }
                    // any positive value: the checker decides whether the result fits
                    let pos = {
                        let pos_bits = 1 + r.below((<S as WideInt>::BITS - 2) as u64) as u32;
                        let m = magnitude::<S>(&mut r, pos_bits);
                        X::from_raw(m)
                    };
                    emit(out, "inv_sqrt", &[w(pos)], res(pos.try_inv_sqrt().map(|v| vec![v])));

                    // the squared Moebius denominator on points inside the unit ball
                    let (p, q2) = (vec_of(&mut r, 1 + n % 4, F - 2), vec_of(&mut r, 1 + n % 4, F - 2));
                    emit(out, "mobius_denominator_sq", &[g(&p), g(&q2)], w(fused::mobius_denominator_sq(&p, &q2)));
                }
            }
        }
    };
}

suite!(q22_10, i32, 10);
suite!(q16_16, i32, 16);
suite!(q8_24, i32, 24);
suite!(q2_30, i32, 30);
suite!(q32_32, i64, 32);
suite!(q64_64, i128, 64);
suite!(q128_128, I256, 128);
suite!(q256_256, I512, 256);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: kernel_samples <seed> <cases per kernel and format>");
        std::process::exit(2);
    }
    let seed: u64 = args[1].parse().expect("seed");
    let cases: usize = args[2].parse().expect("cases");
    // an infallible kernel panics where its result leaves the format; the
    // dump records that as `panic` and the checker judges it
    std::panic::set_hook(Box::new(|_| {}));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    q22_10::run(&mut out, seed, cases);
    q16_16::run(&mut out, seed, cases);
    q8_24::run(&mut out, seed, cases);
    q2_30::run(&mut out, seed, cases);
    q32_32::run(&mut out, seed, cases);
    q64_64::run(&mut out, seed, cases);
    q128_128::run(&mut out, seed, cases);
    q256_256::run(&mut out, seed, cases);
}
