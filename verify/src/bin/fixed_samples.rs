//! Dump what `Fixed<S, F>` returns for a seeded sample of arguments, with
//! what the compute-tier stage saw, for `verify/check_fixed_samples.py`
//! (mpmath) to test two things: that every result is the correctly rounded
//! value (and every error the right one), and that the compute tier's error
//! stays inside the margin it rounds by.
//!
//! Usage: `fixed_samples <seed> <cases per function and format>`
//!
//! One line per case, tab separated:
//!
//! ```text
//! fn  bits  F  x  y  result  stage
//! ```
//!
//! `x`, `y` and an `ok:` result are raw storage words, two's complement,
//! big-endian hex (`y` is `-` for a function of one argument). `result` is
//! `ok:<hex>`, `err:<variant>` or `panic`. `stage` is `-` when the call did
//! not reach the compute-tier decision, else `<hex>:<shift>:<d|u>`: the
//! compute-tier value (two's complement, at 2F fraction bits), the shift of
//! its margin `(floor(|value|) + 1) * 2^shift + 4` compute units, and whether
//! the compute tier decided the rounding (`d`) or left it to the sure path.
//!
//! The arguments are drawn half from the whole range (a uniform bit length,
//! then uniform bits) and half from within a few units of the places where
//! the functions are hardest: the ends of the word, zero, one, the powers of
//! two, the multiples of pi/2, and the arguments where exp, sinh, cosh and
//! tanh reach the top of the format.

#[cfg(not(gmath_verify))]
compile_error!("build with --cfg gmath_verify (verify/.cargo/config.toml sets it when cargo runs from verify/)");

use g_math::fixed_point::imperative::verify_hook;
use g_math::fixed_point::{Fixed, FixedNum, Storage, WideInt, I256, I512};
use std::io::Write;
use std::panic::{catch_unwind, AssertUnwindSafe};

/// xorshift64*: a reproducible stream without dependencies.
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

/// A non-negative word of exactly `bits` significant bits (`bits < BITS`).
fn magnitude<S: Storage>(r: &mut Rng, bits: u32) -> S {
    let mut bytes = vec![0u8; S::BYTES];
    for b in bytes.iter_mut() { *b = r.next() as u8; }
    let total = S::BITS;
    // clear everything above bit `bits - 1`, then set that bit
    for i in bits..total { bytes[(total - 1 - i) as usize / 8] &= !(1u8 << (i % 8)); }
    let top = bits - 1;
    bytes[(total - 1 - top) as usize / 8] |= 1u8 << (top % 8);
    S::from_be_slice(&bytes)
}

/// A word from the whole range: a uniform bit length, uniform bits, a sign.
fn anywhere<S: Storage>(r: &mut Rng) -> S {
    let bits = 1 + r.below(S::BITS as u64 - 1) as u32;
    let m = magnitude::<S>(r, bits);
    if r.next() & 1 == 1 { -m } else { m }
}

/// An anchor moved by a few units (mostly 0 to 3, up to 64).
fn near<S: Storage>(r: &mut Rng, anchors: &[S]) -> S {
    let a = anchors[r.below(anchors.len() as u64) as usize];
    let d = if r.below(4) == 0 { r.below(65) as i64 } else { r.below(4) as i64 };
    let d = if r.next() & 1 == 1 { -d } else { d };
    a.checked_add_wide(S::from_i64(d)).unwrap_or(a)
}

fn draw<S: Storage>(r: &mut Rng, anchors: &[S]) -> S {
    if r.next() & 1 == 1 { anywhere::<S>(r) } else { near(r, anchors) }
}

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            use super::*;
            type S = $S;
            const F: u32 = $F;
            type X = Fixed<$S, $F>;

        /// The places the functions are hardest at, for one format.
        fn anchors() -> Vec<S> {
            let mut max = vec![0xffu8; <S as Storage>::BYTES];
            max[0] = 0x7f;
            let max = <S as Storage>::from_be_slice(&max);
            let mut min = vec![0u8; <S as Storage>::BYTES];
            min[0] = 0x80;
            let min = <S as Storage>::from_be_slice(&min);
            let one = X::one().raw();
            let mut v = vec![<S as WideInt>::ZERO, max, min, one, -one];
            // the powers of two, both signs
            for j in 0..<S as WideInt>::BITS - 1 {
                let p = <S as WideInt>::one().shl_bits(j);
                v.push(p);
                v.push(-p);
            }
            // the multiples of pi/2 that fit
            let half_pi = <X as FixedNum>::compute_pi_half();
            let mut k_half_pi = half_pi;
            for _ in 0..64 {
                match <X as FixedNum>::downscale_to_storage(k_half_pi) {
                    Ok(s) => { v.push(s); v.push(-s); }
                    Err(_) => break,
                }
                match k_half_pi.checked_add_wide(half_pi) { Some(n) => k_half_pi = n, None => break }
            }
            // where exp, sinh and cosh reach the top of the format and tanh reaches
            // one (the library's own inverse functions place the sample; the checker
            // does not rely on them)
            let top = X::from_raw(max);
            let below_one = X::from_raw(one - <S as WideInt>::one());
            let places = [
                catch_unwind(|| top.try_ln()),
                catch_unwind(|| top.try_acosh()),
                catch_unwind(|| top.try_asinh()),
                catch_unwind(|| below_one.try_atanh()),
                catch_unwind(|| X::from_raw(<S as WideInt>::one()).try_ln()),
            ];
            for p in places.into_iter().flatten().flatten() {
                v.push(p.raw());
                v.push(-p.raw());
            }
            v
        }

        type Try = Result<X, g_math::fixed_point::OverflowDetected>;

        fn line(out: &mut impl Write, name: &str, x: S, y: Option<S>, f: impl FnOnce() -> Try) {
            let _ = verify_hook::take();
            let got = catch_unwind(AssertUnwindSafe(f));
            let calls = verify_hook::take();
            let result = match got {
                Ok(Ok(v)) => format!("ok:{}", hex(&v.raw().to_be_vec())),
                Ok(Err(e)) => format!("err:{e:?}"),
                Err(_) => "panic".to_string(),
            };
            let stage = match calls.as_slice() {
                [c] => {
                    let words: String = c.words.iter().rev().map(|w| format!("{w:016x}")).collect();
                    format!("{words}:{}:{}", c.shift, if c.decided { 'd' } else { 'u' })
                }
                _ => "-".to_string(),
            };
            let y = y.map(|y| hex(&y.to_be_vec())).unwrap_or_else(|| "-".to_string());
            writeln!(out, "{name}\t{}\t{F}\t{}\t{y}\t{result}\t{stage}", <S as WideInt>::BITS, hex(&x.to_be_vec())).expect("stdout");
        }

        pub fn run(out: &mut impl Write, seed: u64, n: usize) {
            let anchors = anchors();
            let unary: [(&str, fn(X) -> Try); 15] = [
                ("exp", |x| x.try_exp()),
                ("ln", |x| x.try_ln()),
                ("sqrt", |x| x.try_sqrt()),
                ("sin", |x| x.try_sin()),
                ("cos", |x| x.try_cos()),
                ("tan", |x| x.try_tan()),
                ("atan", |x| x.try_atan()),
                ("asin", |x| x.try_asin()),
                ("acos", |x| x.try_acos()),
                ("sinh", |x| x.try_sinh()),
                ("cosh", |x| x.try_cosh()),
                ("tanh", |x| x.try_tanh()),
                ("asinh", |x| x.try_asinh()),
                ("acosh", |x| x.try_acosh()),
                ("atanh", |x| x.try_atanh()),
            ];
            for (i, (name, f)) in unary.iter().enumerate() {
                let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 48 ^ (F as u64) << 32 ^ (i as u64 + 1) << 20 | 1);
                for _ in 0..n {
                    let x = draw(&mut r, &anchors);
                    line(out, name, x, None, || f(X::from_raw(x)));
                }
            }
            let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 48 ^ (F as u64) << 32 ^ 0xa7a2 | 1);
            for _ in 0..n {
                let (y, x) = (draw(&mut r, &anchors), draw(&mut r, &anchors));
                line(out, "atan2", y, Some(x), || X::from_raw(y).try_atan2(X::from_raw(x)));
            }
            // pow on a positive base (the other bases go through the canonical
            // evaluator and have their own contract)
            let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 48 ^ (F as u64) << 32 ^ 0x90e | 1);
            for _ in 0..n {
                let x = draw(&mut r, &anchors);
                let x = if x.is_negative() { x.checked_neg_wide().unwrap_or(<S as WideInt>::one()) } else { x };
                let x = if x == <S as WideInt>::ZERO { <S as WideInt>::one() } else { x };
                // half the exponents small, where the result stays in the format
                let y = if r.next() & 1 == 1 {
                    let bits = 1 + r.below((F + 4).min(<S as WideInt>::BITS - 1) as u64) as u32;
                    let m = magnitude::<S>(&mut r, bits);
                    if r.next() & 1 == 1 { -m } else { m }
                } else { draw(&mut r, &anchors) };
                line(out, "pow", x, Some(y), || X::from_raw(x).try_pow(X::from_raw(y)));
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
        eprintln!("usage: fixed_samples <seed> <cases per function and format>");
        std::process::exit(2);
    }
    let seed: u64 = args[1].parse().expect("seed: an unsigned integer");
    let n: usize = args[2].parse().expect("cases: an unsigned integer");
    // a panic inside a call is a result ("panic"), not a message
    std::panic::set_hook(Box::new(|_| {}));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    q22_10::run(&mut out, seed, n);
    q16_16::run(&mut out, seed, n);
    q8_24::run(&mut out, seed, n);
    q2_30::run(&mut out, seed, n);
    q32_32::run(&mut out, seed, n);
    q64_64::run(&mut out, seed, n);
    q128_128::run(&mut out, seed, n);
    q256_256::run(&mut out, seed, n);
}
