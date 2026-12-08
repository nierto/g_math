//! Dump `Mpf` results with the error bound each one claims, for
//! `verify/check_mpf_bounds.py` (mpmath) to test that the exact value lies
//! inside the bound.
//!
//! Usage: `mpf_bounds <seed> <cases per function and capacity>`
//!
//! One line per case, tab separated:
//!
//! ```text
//! fn  limbs  form  xn  xs  yn  ys  status  neg  mantissa_hex  e  bound_m  bound_x
//! ```
//!
//! The arguments are the exact dyadics `xn * 2^xs` and `yn * 2^ys`. `form`
//! says what the function was applied to: `d` the dyadic itself, `t` the
//! dyadic divided by 3 (an inexact argument that carries its own bound),
//! `r` the square root of its absolute value (likewise). `status` is `ok`
//! or the `MpfErr` variant. The value is
//! `(-1)^neg * mantissa * 2^(e - 64 * limbs + 1)` and the claimed bound
//! `bound_m * 2^bound_x` (`exact` when the result claims no error).

use g_math::fixed_point::domains::binary_fixed::transcendental::mpf::{Cap, Mpf, MpfErr, C17, C2, C3, C33, C5, C65, C9};
use std::io::Write;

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
    /// A nonzero integer of 1..=`bits` significant bits, random sign.
    fn int(&mut self, bits: u32) -> i128 {
        let b = 1 + self.below(bits as u64) as u32;
        let raw = ((self.next() as u128) << 64 | self.next() as u128) >> (128 - b);
        let v = (raw | 1u128 << (b - 1)) as i128;
        if self.next() & 1 == 1 { -v } else { v }
    }
}

/// How the arguments of a function are drawn.
#[derive(Clone, Copy)]
enum Draw {
    /// Any magnitude from 2^-100 to 2^lim.
    Wide(i64),
    /// Within the unit interval, crowding 0 and the edges +-1.
    Unit,
    /// At or above 1, crowding 1.
    AboveOne,
    /// Near the multiples of pi/2 (where sin, cos and tan are hardest).
    NearHalfPi,
}

/// One dyadic `n * 2^s`.
fn draw(r: &mut Rng, how: Draw) -> (i128, i64) {
    match how {
        Draw::Wide(lim) => {
            let n = r.int(120);
            let bits = 128 - n.unsigned_abs().leading_zeros() as i64;
            // top exponent uniform in -100..=lim
            let top = -100 + r.below((lim + 101) as u64) as i64;
            (n, top - bits)
        }
        Draw::Unit => match r.below(4) {
            // 1 - 2^-k and -(1 - 2^-k): the edge of asin, acos, atanh
            0 => { let k = 1 + r.below(110) as u32; let v = (1i128 << k) - 1; (if r.next() & 1 == 1 { -v } else { v }, -(k as i64)) }
            // tiny
            1 => (r.int(60), -(60 + r.below(100) as i64)),
            _ => { let n = r.int(100); let bits = 128 - n.unsigned_abs().leading_zeros() as i64; (n, -bits - r.below(3) as i64) }
        },
        Draw::AboveOne => match r.below(3) {
            // 1 + 2^-k: the edge of acosh
            0 => { let k = 1 + r.below(110) as u32; ((1i128 << k) + 1, -(k as i64)) }
            _ => { let n = r.int(100).abs(); let bits = 128 - n.unsigned_abs().leading_zeros() as i64; (n, r.below(40) as i64 + 1 - bits) }
        },
        Draw::NearHalfPi => {
            // k * pi/2 rounded to 2^-f, nudged by a few units: a dyadic
            // whose distance from the singularity is about 2^-f
            let f = 20 + r.below(90) as u32;
            let k = 1 + r.below(200) as i128;
            let half_pi = Mpf::<C5>::half_pi().round_to_raw::<i128>(f, false).expect("pi/2 fits");
            let nudge = r.below(5) as i128 - 2;
            let v = k * half_pi + nudge;
            (if r.next() & 1 == 1 { -v } else { v }, -(f as i64))
        }
    }
}

fn dyadic<C: Cap>((n, s): (i128, i64)) -> Mpf<C> { Mpf::<C>::from_raw(n, 0).shl(s) }

fn status(e: MpfErr) -> &'static str {
    match e {
        MpfErr::Domain => "Domain",
        MpfErr::Undecided => "Undecided",
        MpfErr::NearTie => "NearTie",
        MpfErr::Overflow => "Overflow",
        MpfErr::Unsupported => "Unsupported",
    }
}

fn emit<C: Cap>(out: &mut impl Write, name: &str, form: char, x: (i128, i64), y: (i128, i64), r: Result<Mpf<C>, MpfErr>) {
    write!(out, "{name}\t{}\t{form}\t{}\t{}\t{}\t{}\t", C::L, x.0, x.1, y.0, y.1).unwrap();
    match r {
        Err(e) => writeln!(out, "{}\t0\t0\t0\t0\t0", status(e)).unwrap(),
        Ok(v) => {
            let (neg, limbs, e, bound) = v.parts();
            let mut hex = String::with_capacity(16 * limbs.len());
            for w in limbs.iter().rev() { hex.push_str(&format!("{w:016x}")); }
            match bound {
                Some((m, x)) => writeln!(out, "ok\t{}\t{hex}\t{e}\t{m}\t{x}", neg as u8).unwrap(),
                None => writeln!(out, "ok\t{}\t{hex}\t{e}\texact\t0", neg as u8).unwrap(),
            }
        }
    }
}

type Unary<C> = fn(Mpf<C>) -> Result<Mpf<C>, MpfErr>;

fn unaries<C: Cap>() -> Vec<(&'static str, Draw, Unary<C>)> {
    vec![
        ("sqrt", Draw::Wide(60), |x| x.abs().sqrt()),
        ("exp", Draw::Wide(20), |x| x.exp()),
        ("ln", Draw::Wide(60), |x| x.abs().ln()),
        ("ln_near_1", Draw::AboveOne, |x| x.ln()),
        ("ln_signed", Draw::Wide(10), |x| x.ln()),
        ("ln1p", Draw::Wide(30), |x| x.ln1p()),
        ("sin", Draw::Wide(40), |x| Ok(x.sin_cos()?.0)),
        ("cos", Draw::Wide(40), |x| Ok(x.sin_cos()?.1)),
        ("tan", Draw::Wide(20), |x| x.tan()),
        ("sin_near_half_pi", Draw::NearHalfPi, |x| Ok(x.sin_cos()?.0)),
        ("cos_near_half_pi", Draw::NearHalfPi, |x| Ok(x.sin_cos()?.1)),
        ("tan_near_half_pi", Draw::NearHalfPi, |x| x.tan()),
        ("atan", Draw::Wide(60), |x| x.atan()),
        ("asin", Draw::Unit, |x| x.asin()),
        ("acos", Draw::Unit, |x| x.acos()),
        ("asin_outside", Draw::Wide(3), |x| x.asin()),
        ("sinh", Draw::Wide(12), |x| x.sinh()),
        ("cosh", Draw::Wide(12), |x| x.cosh()),
        ("tanh", Draw::Wide(12), |x| x.tanh()),
        ("asinh", Draw::Wide(60), |x| x.asinh()),
        ("acosh", Draw::AboveOne, |x| x.acosh()),
        ("acosh_any", Draw::Wide(8), |x| x.acosh()),
        ("atanh", Draw::Unit, |x| x.atanh()),
    ]
}

type Binary<C> = fn(Mpf<C>, Mpf<C>) -> Result<Mpf<C>, MpfErr>;

fn binaries<C: Cap>() -> Vec<(&'static str, Draw, Draw, Binary<C>)> {
    vec![
        ("add", Draw::Wide(60), Draw::Wide(60), |x, y| Ok(x.add(y))),
        ("sub", Draw::Wide(60), Draw::Wide(60), |x, y| Ok(x.sub(y))),
        ("mul", Draw::Wide(60), Draw::Wide(60), |x, y| Ok(x.mul(y))),
        ("div", Draw::Wide(60), Draw::Wide(60), |x, y| x.div(y)),
        ("atan2", Draw::Wide(40), Draw::Wide(40), |y, x| y.atan2(x)),
        ("pow", Draw::Wide(8), Draw::Wide(4), |x, y| x.abs().pow(y)),
        ("pow_signed", Draw::Wide(4), Draw::Wide(3), |x, y| x.pow(y)),
    ]
}

fn run<C: Cap>(out: &mut impl Write, seed: u64, n: usize) {
    let zero = (0i128, 0i64);
    let mut r = Rng(seed ^ (C::L as u64) << 32 | 1);
    for (name, how, f) in unaries::<C>() {
        for i in 0..n {
            let x = draw(&mut r, how);
            match i % 4 {
                // the dyadic itself: an exact argument
                0 | 1 => emit(out, name, 'd', x, zero, f(dyadic::<C>(x))),
                // x / 3: an argument with a rounding bound of its own
                2 => emit(out, name, 't', x, zero, dyadic::<C>(x).div(Mpf::<C>::from_int(3)).and_then(f)),
                // sqrt|x|: likewise, through another function
                _ => emit(out, name, 'r', x, zero, dyadic::<C>(x).abs().sqrt().and_then(f)),
            }
        }
    }
    for (name, hx, hy, f) in binaries::<C>() {
        for i in 0..n {
            let (x, y) = (draw(&mut r, hx), draw(&mut r, hy));
            match i % 3 {
                0 | 1 => emit(out, name, 'd', x, y, f(dyadic::<C>(x), dyadic::<C>(y))),
                _ => emit(out, name, 't', x, y, dyadic::<C>(x).div(Mpf::<C>::from_int(3)).and_then(|t| f(t, dyadic::<C>(y)))),
            }
        }
    }
    emit(out, "pi", 'd', zero, zero, Ok(Mpf::<C>::pi()));
    emit(out, "ln2", 'd', zero, zero, Ok(Mpf::<C>::ln2()));
    emit(out, "euler_gamma", 'd', zero, zero, Mpf::<C>::euler_gamma());
}

fn main() {
    let mut args = std::env::args().skip(1);
    let seed: u64 = args.next().and_then(|s| s.parse().ok()).expect("usage: mpf_bounds <seed> <cases>");
    let n: usize = args.next().and_then(|s| s.parse().ok()).expect("usage: mpf_bounds <seed> <cases>");
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    run::<C2>(&mut out, seed, n);
    run::<C3>(&mut out, seed, n);
    run::<C5>(&mut out, seed, n);
    run::<C9>(&mut out, seed, n);
    run::<C17>(&mut out, seed, n);
    run::<C33>(&mut out, seed, n);
    run::<C65>(&mut out, seed, n);
}
