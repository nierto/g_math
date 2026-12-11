//! Seeded calls of the wide balanced-ternary operations (TQ40.40 on `i128`,
//! TQ80.80 on `I256`, TQ160.160 on `I512`, TQ320.320 on `I1024`) for
//! `check_ternary_samples.py`, which recomputes every result in exact integers.
//!
//! One line per call, tab separated: name, fraction trits, a, b, result. The
//! words are two's complement, big-endian hex; the result is a word,
//! `err:<kind>` or `panic`.
//!
//! Usage: `ternary_samples <seed> <cases per function and tier>`

use g_math::fixed_point::domains::balanced_ternary::*;
use g_math::fixed_point::{I1024, I256, I512};
use std::io::Write;
use std::panic::catch_unwind;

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

/// A two's complement value of `n` little-endian words with a magnitude of at
/// most `bits` bits.
fn words(r: &mut Rng, n: usize, bits: u32) -> Vec<u64> {
    let mut w = vec![0u64; n];
    let bits = bits.min(64 * n as u32 - 1);
    for i in 0..n {
        let lo = 64 * i as u32;
        if bits > lo { w[i] = if bits - lo >= 64 { r.next() } else { r.next() & ((1u64 << (bits - lo)) - 1) }; }
    }
    if r.below(2) == 1 {
        let mut carry = true;
        for x in w.iter_mut() { let (v, c) = (!*x).overflowing_add(carry as u64); *x = v; carry = c; }
    }
    w
}
fn hex(w: &[u64]) -> String { w.iter().rev().map(|x| format!("{x:016x}")).collect() }

/// The magnitude regimes of a tier whose scale has `scale_bits` bits and whose
/// word has `word_bits`: a few last places, around one, up to a thousand, the
/// whole word (overflow in products and sums).
fn regime(r: &mut Rng, scale_bits: u32, word_bits: u32) -> u32 {
    match r.below(5) {
        0 => 1 + r.below(40) as u32,
        1 => scale_bits + 1,
        2 => scale_bits + 10,
        3 => scale_bits / 2 + r.below(scale_bits as u64) as u32,
        _ => word_bits - 1 - r.below(8) as u32,
    }
}

macro_rules! line {
    ($out:expr, $name:expr, $k:expr, $a:expr, $b:expr, $res:expr) => {
        writeln!($out, "{}\t{}\t{}\t{}\t{}", $name, $k, hex($a), hex($b), $res).unwrap()
    };
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        eprintln!("usage: ternary_samples <seed> <cases per function and tier>");
        std::process::exit(2);
    }
    let (seed, cases): (u64, usize) = (a[1].parse().expect("seed"), a[2].parse().expect("cases"));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let mut r = Rng(seed ^ 0x7E57);
    std::panic::set_hook(Box::new(|_| {}));
    let ok = |w: &[u64]| hex(w);
    for _ in 0..cases {
        // TQ40.40: i128, scale 3^40 (64 bits)
        let (bits_a, bits_b) = (regime(&mut r, 64, 128), regime(&mut r, 64, 128));
        let (wa, wb) = (words(&mut r, 2, bits_a), words(&mut r, 2, bits_b));
        let i = |w: &[u64]| ((w[1] as u128) << 64 | w[0] as u128) as i128;
        let o = |v: i128| ok(&[v as u64, (v >> 64) as u64]);
        let res = |x: Result<i128, OverflowDetected>| match x { Ok(v) => o(v), Err(e) => format!("err:{e:?}") };
        line!(out, "multiply", 40, &wa, &wb, res(multiply_ternary_tq40_40(i(&wa), i(&wb))));
        line!(out, "divide", 40, &wa, &wb, res(divide_ternary_tq40_40(i(&wa), i(&wb))));

        // TQ80.80: I256, scale 3^80 (127 bits)
        let (bits_a, bits_b) = (regime(&mut r, 127, 256), regime(&mut r, 127, 256));
        let (wa, wb) = (words(&mut r, 4, bits_a), words(&mut r, 4, bits_b));
        let v = |w: &[u64]| I256::from_words([w[0], w[1], w[2], w[3]]);
        let (x, y) = (v(&wa), v(&wb));
        let plain = |f: fn(I256, I256) -> I256| catch_unwind(move || f(x, y)).map_or("panic".to_string(), |z| ok(&z.words));
        let checked = |z: Result<I256, OverflowDetected>| match z { Ok(z) => ok(&z.words), Err(e) => format!("err:{e:?}") };
        line!(out, "add", 80, &wa, &wb, plain(|a, b| add_ternary_tq80_80(a, b)));
        line!(out, "subtract", 80, &wa, &wb, plain(|a, b| subtract_ternary_tq80_80(a, b)));
        line!(out, "add_checked", 80, &wa, &wb, checked(add_ternary_tq80_80_checked(x, y)));
        line!(out, "subtract_checked", 80, &wa, &wb, checked(subtract_ternary_tq80_80_checked(x, y)));
        line!(out, "multiply", 80, &wa, &wb, plain(|a, b| multiply_ternary_tq80_80(a, b)));
        line!(out, "multiply_checked", 80, &wa, &wb, checked(multiply_ternary_tq80_80_checked(x, y)));
        line!(out, "divide", 80, &wa, &wb, plain(|a, b| divide_ternary_tq80_80(a, b)));
        line!(out, "divide_checked", 80, &wa, &wb, checked(divide_ternary_tq80_80_checked(x, y)));

        // TQ160.160: I512, scale 3^160 (254 bits)
        let (bits_a, bits_b) = (regime(&mut r, 254, 512), regime(&mut r, 254, 512));
        let (wa, wb) = (words(&mut r, 8, bits_a), words(&mut r, 8, bits_b));
        let v = |w: &[u64]| { let mut a = [0u64; 8]; a.copy_from_slice(w); I512::from_words(a) };
        let (x, y) = (v(&wa), v(&wb));
        let checked = |z: Result<I512, OverflowDetected>| match z { Ok(z) => ok(&z.words), Err(e) => format!("err:{e:?}") };
        line!(out, "add", 160, &wa, &wb, checked(add_ternary_tq160_160(x, y)));
        line!(out, "subtract", 160, &wa, &wb, checked(subtract_ternary_tq160_160(x, y)));
        line!(out, "multiply", 160, &wa, &wb, checked(multiply_ternary_tq160_160(x, y)));
        line!(out, "divide", 160, &wa, &wb, checked(divide_ternary_tq160_160(x, y)));

        // TQ320.320: I1024, scale 3^320 (508 bits)
        let (bits_a, bits_b) = (regime(&mut r, 508, 1024), regime(&mut r, 508, 1024));
        let (wa, wb) = (words(&mut r, 16, bits_a), words(&mut r, 16, bits_b));
        let v = |w: &[u64]| { let mut a = [0u64; 16]; a.copy_from_slice(w); I1024::from_words(a) };
        let (x, y) = (v(&wa), v(&wb));
        let plain = |f: fn(I1024, I1024) -> I1024| catch_unwind(move || f(x, y)).map_or("panic".to_string(), |z| ok(&z.words));
        line!(out, "add", 320, &wa, &wb, plain(|a, b| add_ternary_tq320_320(a, b)));
        line!(out, "subtract", 320, &wa, &wb, plain(|a, b| subtract_ternary_tq320_320(a, b)));
        line!(out, "multiply", 320, &wa, &wb, plain(|a, b| multiply_ternary_tq320_320(a, b)));
        line!(out, "divide", 320, &wa, &wb, plain(|a, b| divide_ternary_tq320_320(a, b)));
        let checked = |z: Result<I1024, OverflowDetected>| match z { Ok(z) => ok(&z.words), Err(e) => format!("err:{e:?}") };
        line!(out, "multiply_checked", 320, &wa, &wb, checked(multiply_ternary_tq320_320_checked(x, y)));
        line!(out, "divide_checked", 320, &wa, &wb, checked(divide_ternary_tq320_320_checked(x, y)));
    }
}
