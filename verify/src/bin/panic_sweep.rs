//! The panic contract, swept: a public function that returns `Result` or
//! `Option` must not panic for any VALUE of its arguments (CONTRACT.md
//! section 8). It may panic only for a documented shape precondition
//! (mismatched lengths, a non-square matrix, an index out of range), so
//! every input built here has a valid shape and otherwise arbitrary values:
//! half from the whole word, half from near the hard places, with matrices
//! from near the identity up to every entry at the ends of the word.
//!
//! Usage: `panic_sweep <seed> <cases per scalar function and format>`
//! (matrix-sized functions run a tenth of that).
//!
//! Each call runs under `catch_unwind`. Output, tab separated:
//!
//! ```text
//! swept  <id>  <calls>  <panics>
//! ```
//!
//! one line per function id (`Type::method` or `module::function`, the ids
//! `verify/check_panic_sweep.py` derives from the source), then for every
//! distinct panic site one `PANIC` block with the format, the message, the
//! location and the inputs that reached it. The verdict is
//! `verify/check_panic_sweep.py`'s: it fails on a panic in any function not
//! listed with a reason in `verify/panic_sweep.exempt`, and when a fallible
//! public function is neither swept nor listed there.
//!
//! `PANIC_SWEEP_ORDINARY=1` restricts every value to magnitude about one or
//! less, to tell a panic on an ordinary input from one on an overflow.
//! `PANIC_SWEEP_ONLY=<text>` calls only the functions whose id contains the
//! text, on the inputs of the full run, to reproduce one report quickly.
//! `PANIC_SWEEP_TRACE=1` adds the library frames between the entry point and
//! the panic to each report.

use g_math::canonical::{evaluate, evaluate_in, gmath_parse, gmath_parse_in, ComputeMode, FascFormat, GmathMode, LazyExpr, OutputMode};
use g_math::fixed_point::imperative::{decompose, derived, fused, matrix_functions};
use g_math::fixed_point::{
    DecimalFixed, DecimalInterval, DecimalMatrix, DecimalRounding, DecimalTier, DecimalVector, Dp, Fixed, FixedMatrix, FixedNum, FixedVector,
    Interval, Storage, WideInt, I256, I512,
};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::panic::{catch_unwind, AssertUnwindSafe};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

thread_local! {
    static LAST_PANIC: RefCell<String> = const { RefCell::new(String::new()) };
}

#[derive(Default)]
pub struct Sweep {
    rows: BTreeMap<String, (u64, u64)>,
    sites: BTreeSet<String>,
    reports: Vec<String>,
}

impl Sweep {
    /// Run one call. `input` is only evaluated when the call panics.
    pub fn run(&mut self, id: &str, format: &str, input: &dyn Fn() -> String, f: impl FnOnce()) {
        // PANIC_SWEEP_ONLY=<text>: call only the functions whose id contains
        // the text (the inputs stay the ones of the full run), to reproduce
        // one report quickly
        if let Some(only) = only() {
            if !id.contains(only) {
                return;
            }
        }
        let row = self.rows.entry(id.to_string()).or_default();
        row.0 += 1;
        if catch_unwind(AssertUnwindSafe(f)).is_err() {
            row.1 += 1;
            let what = LAST_PANIC.with(|p| p.borrow().clone());
            // one report per function and panic site
            let site: String = what.lines().next().unwrap_or("").chars().filter(|c| !c.is_ascii_digit()).collect();
            if self.sites.insert(format!("{id}\t{site}")) {
                self.reports.push(format!("PANIC\t{id}\t{format}\n  {what}\n  inputs: {}", input()));
            }
        }
    }
}

pub struct Rng(u64);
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

/// `PANIC_SWEEP_ORDINARY=1`: only values of magnitude up to about one (no
/// whole-word draws, no ends of the word). A panic in such a run is a panic
/// on an ordinary input, not on an overflow.
pub fn ordinary() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PANIC_SWEEP_ORDINARY").is_some())
}

fn only() -> Option<&'static str> {
    static ONLY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    ONLY.get_or_init(|| std::env::var("PANIC_SWEEP_ONLY").ok()).as_deref()
}

fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }

/// A non-negative word of exactly `bits` significant bits (`1 <= bits < BITS`).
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

fn near<S: Storage>(r: &mut Rng, anchors: &[S]) -> S {
    let a = anchors[r.below(anchors.len() as u64) as usize];
    let d = if r.below(4) == 0 { r.below(65) as i64 } else { r.below(4) as i64 };
    let d = if r.flip() { -d } else { d };
    a.checked_add_wide(S::from_i64(d)).unwrap_or(a)
}

/// Strings for the parsers: well-formed numbers of every kind the grammar
/// names, and malformed ones.
fn text(r: &mut Rng) -> String {
    const FIXED: &[&str] = &[
        "", " ", "0", "-0", "+1", "1", "-1", "0.1", "-0.3", "1.5", "1e3", "1e-3", "1E400", "1e-400", "1e", "e5", ".5", "5.", ".", "-", "+", "--1",
        "1.-5", "1..2", "1/3", "-7/2", "1/0", "0/0", "/", "1/", "/3", "0x1f", "0xZZ", "0x", "0b101", "0b2", "0t10-", "0t", "pi", "e", "sqrt2", "phi",
        "ln2", "ln10", "PI", "nan", "inf", "-inf", "infinity", "1_000", "1,5", "٣", "１２", "1\u{0}2", "9999999999999999999999999999999999999999",
        "-9999999999999999999999999999999999999999.9999999999999999999999999999999999999999", "0.000000000000000000000000000000000000000000000001",
        "340282366920938463463374607431768211456", "170141183460469231731687303715884105727", "-170141183460469231731687303715884105728",
        "1e2147483647", "1e-2147483648", "1e99999999999999999999", "0.3333333333...", "0.(3)", "1 2", " 1.5 ", "\t1\n",
    ];
    match r.below(4) {
        0 => FIXED[r.below(FIXED.len() as u64) as usize].to_string(),
        1 => {
            // a decimal with random digit counts and an optional exponent
            let mut s = String::new();
            if r.flip() { s.push('-'); }
            for _ in 0..r.below(45) { s.push((b'0' + r.below(10) as u8) as char); }
            if r.flip() {
                s.push('.');
                for _ in 0..r.below(90) { s.push((b'0' + r.below(10) as u8) as char); }
            }
            if r.below(3) == 0 {
                s.push('e');
                if r.flip() { s.push('-'); }
                for _ in 0..1 + r.below(4) { s.push((b'0' + r.below(10) as u8) as char); }
            }
            s
        }
        2 => {
            // a ratio
            let digits = |r: &mut Rng| (0..1 + r.below(40)).map(|_| (b'0' + r.below(10) as u8) as char).collect::<String>();
            format!("{}{}/{}", if r.flip() { "-" } else { "" }, digits(r), digits(r))
        }
        _ => {
            // arbitrary printable and non-ASCII characters
            const ALPHABET: &[char] = &['0', '1', '9', '.', '-', '+', 'e', 'E', '/', 'x', 'b', 't', ' ', '_', 'p', 'i', 'é', '٣', '\u{0}', '∞'];
            (0..r.below(24)).map(|_| ALPHABET[r.below(ALPHABET.len() as u64) as usize]).collect()
        }
    }
}

/// Bytes for the deserializers: a valid encoding with some bytes changed,
/// truncated or extended, or plain noise.
fn mutate(r: &mut Rng, valid: &[u8]) -> Vec<u8> {
    let mut b = valid.to_vec();
    match r.below(5) {
        0 => {}
        1 => {
            for _ in 0..1 + r.below(4) {
                if !b.is_empty() {
                    let i = r.below(b.len() as u64) as usize;
                    b[i] = r.next() as u8;
                }
            }
        }
        2 => b.truncate(r.below(b.len() as u64 + 1) as usize),
        3 => {
            for _ in 0..r.below(9) { b.push(r.next() as u8); }
        }
        _ => {
            b = (0..r.below(40)).map(|_| r.next() as u8).collect();
            // a length prefix that claims far more than is there
            if b.len() >= 4 && r.flip() { b[..4].copy_from_slice(&[0xff, 0xff, 0xff, 0xf0]); }
        }
    }
    b
}

// ---------------------------------------------------------------------------
// One binary format
// ---------------------------------------------------------------------------

macro_rules! binary_suite {
    ($m:ident, $S:ty, $F:literal, $label:literal) => {
        pub mod $m {
            use super::*;
            pub type S = $S;
            pub const F: u32 = $F;
            pub type X = Fixed<$S, $F>;
            pub const LABEL: &str = $label;

            pub fn h(x: X) -> String { hex(&x.raw().to_be_vec()) }
            pub fn hs(v: &[X]) -> String { v.iter().map(|x| h(*x)).collect::<Vec<_>>().join(",") }
            pub fn hm(m: &FixedMatrix<X>) -> String {
                let mut rows = Vec::new();
                for i in 0..m.rows() {
                    rows.push((0..m.cols()).map(|j| h(m.get(i, j))).collect::<Vec<_>>().join(","));
                }
                format!("{}x{}[{}]", m.rows(), m.cols(), rows.join(";"))
            }

            pub fn anchors() -> Vec<S> {
                let mut max = vec![0xffu8; <S as Storage>::BYTES];
                max[0] = 0x7f;
                let max = <S as Storage>::from_be_slice(&max);
                let mut min = vec![0u8; <S as Storage>::BYTES];
                min[0] = 0x80;
                let min = <S as Storage>::from_be_slice(&min);
                let one = X::one().raw();
                let mut v = vec![<S as WideInt>::ZERO, max, min, one, -one];
                for j in 0..<S as WideInt>::BITS - 1 {
                    let p = <S as WideInt>::one().shl_bits(j);
                    v.push(p);
                    v.push(-p);
                }
                let half_pi = <X as FixedNum>::compute_pi_half();
                let mut k_half_pi = half_pi;
                for _ in 0..64 {
                    match <X as FixedNum>::downscale_to_storage(k_half_pi) {
                        Ok(s) => {
                            v.push(s);
                            v.push(-s);
                        }
                        Err(_) => break,
                    }
                    match k_half_pi.checked_add_wide(half_pi) {
                        Some(n) => k_half_pi = n,
                        None => break,
                    }
                }
                v
            }

            /// A value: the whole word, near an anchor, or small.
            pub fn val(r: &mut Rng, a: &[S]) -> X {
                if ordinary() {
                    return X::from_raw(bounded::<S>(r, F));
                }
                X::from_raw(match r.below(4) {
                    0 | 1 => near(r, a),
                    2 => bounded::<S>(r, <S as WideInt>::BITS - 1),
                    _ => bounded::<S>(r, F),
                })
            }

            /// Entries by regime: 0 small (below 1/16), 1 up to about one,
            /// 2 the whole word, 3 only the ends of the word, zero and one.
            pub fn entry(r: &mut Rng, a: &[S], regime: u64) -> X {
                let regime = if ordinary() { regime.min(1) } else { regime };
                X::from_raw(match regime {
                    0 => bounded::<S>(r, F - 4),
                    1 => bounded::<S>(r, F),
                    2 => bounded::<S>(r, <S as WideInt>::BITS - 1),
                    _ => a[r.below(5) as usize],
                })
            }
            pub fn vec_of(r: &mut Rng, a: &[S], n: usize, regime: u64) -> Vec<X> { (0..n).map(|_| entry(r, a, regime)).collect() }
            pub fn mat(r: &mut Rng, a: &[S], rows: usize, cols: usize, regime: u64) -> FixedMatrix<X> {
                let e = vec_of(r, a, rows * cols, regime);
                FixedMatrix::from_slice(rows, cols, &e)
            }
            /// Near I/2 plus the regime's entries: the well-conditioned end
            /// of the range, so the deep paths of the solvers run.
            pub fn near_identity(r: &mut Rng, a: &[S], n: usize, symmetric: bool) -> FixedMatrix<X> {
                let e: Vec<S> = (0..n * n).map(|_| bounded::<S>(r, F - 4)).collect();
                let half = X::one().raw().shr_bits(1);
                let _ = a;
                FixedMatrix::from_fn(n, n, |i, j| {
                    let (p, q) = if symmetric && i > j { (j, i) } else { (i, j) };
                    X::from_raw(if i == j { half + e[p * n + q].shr_bits(1) } else { e[p * n + q] })
                })
            }
            /// A square matrix from one of five kinds.
            pub fn square(r: &mut Rng, a: &[S], n: usize) -> FixedMatrix<X> {
                match r.below(6) {
                    0 => near_identity(r, a, n, false),
                    1 => near_identity(r, a, n, true),
                    k => mat(r, a, n, n, k - 2),
                }
            }

            pub fn scalars(sw: &mut Sweep, seed: u64, cases: usize) {
                let a = anchors();
                let mut r = Rng(seed ^ 0x5ca1a5);
                let unary: &[(&str, fn(X))] = &[
                    ("Fixed::try_exp", |x| { let _ = x.try_exp(); }),
                    ("Fixed::try_ln", |x| { let _ = x.try_ln(); }),
                    ("Fixed::try_sqrt", |x| { let _ = x.try_sqrt(); }),
                    ("Fixed::try_inv_sqrt", |x| { let _ = x.try_inv_sqrt(); }),
                    ("Fixed::try_sin", |x| { let _ = x.try_sin(); }),
                    ("Fixed::try_cos", |x| { let _ = x.try_cos(); }),
                    ("Fixed::try_sincos", |x| { let _ = x.try_sincos(); }),
                    ("Fixed::try_sinhcosh", |x| { let _ = x.try_sinhcosh(); }),
                    ("Fixed::try_tan", |x| { let _ = x.try_tan(); }),
                    ("Fixed::try_atan", |x| { let _ = x.try_atan(); }),
                    ("Fixed::try_asin", |x| { let _ = x.try_asin(); }),
                    ("Fixed::try_acos", |x| { let _ = x.try_acos(); }),
                    ("Fixed::try_sinh", |x| { let _ = x.try_sinh(); }),
                    ("Fixed::try_cosh", |x| { let _ = x.try_cosh(); }),
                    ("Fixed::try_tanh", |x| { let _ = x.try_tanh(); }),
                    ("Fixed::try_asinh", |x| { let _ = x.try_asinh(); }),
                    ("Fixed::try_acosh", |x| { let _ = x.try_acosh(); }),
                    ("Fixed::try_atanh", |x| { let _ = x.try_atanh(); }),
                    ("Fixed::try_neg", |x| { let _ = x.try_neg(); }),
                    ("Fixed::try_to_int", |x| { let _ = x.try_to_int(); }),
                ];
                for (id, f) in unary {
                    for _ in 0..cases {
                        let x = val(&mut r, &a);
                        sw.run(id, LABEL, &|| h(x), || f(x));
                    }
                }
                let binary: &[(&str, fn(X, X))] = &[
                    ("Fixed::try_pow", |x, y| { let _ = x.try_pow(y); }),
                    ("Fixed::try_atan2", |x, y| { let _ = x.try_atan2(y); }),
                    ("Fixed::try_add", |x, y| { let _ = x.try_add(y); }),
                    ("Fixed::try_sub", |x, y| { let _ = x.try_sub(y); }),
                    ("Fixed::try_mul", |x, y| { let _ = x.try_mul(y); }),
                    ("Fixed::try_div", |x, y| { let _ = x.try_div(y); }),
                ];
                for (id, f) in binary {
                    for _ in 0..cases {
                        let (x, y) = (val(&mut r, &a), val(&mut r, &a));
                        sw.run(id, LABEL, &|| format!("{} {}", h(x), h(y)), || f(x, y));
                    }
                }
                for _ in 0..cases {
                    let (x, y) = (val(&mut r, &a), val(&mut r, &a));
                    let mut up = |v: X| {
                        let c = <X as FixedNum>::upscale_to_compute(v.raw());
                        if r.flip() { c.shl_bits(r.below(F as u64 + 1) as u32) } else { c }
                    };
                    let (cx, cy) = (up(x), up(y));
                    let (num, den) = (r.next() as i64 >> r.below(64), r.next() as i64 >> r.below(64));
                    let count = (r.next() >> r.below(64)) as usize;
                    let (mantissa, shift, negative) = (r.next() >> r.below(64), r.below(700) as i32 - 350, r.flip());
                    let d = || format!("{} {} (compute words derived from them) num {num} den {den} count {count} mantissa {mantissa} shift {shift}", h(x), h(y));
                    sw.run("Fixed::compute_checked_multiply", LABEL, &d, || { let _ = <X as FixedNum>::compute_checked_multiply(cx, cy); });
                    sw.run("Fixed::compute_checked_divide", LABEL, &d, || { let _ = <X as FixedNum>::compute_checked_divide(cx, cy); });
                    sw.run("Fixed::compute_mul_div_int", LABEL, &d, || { let _ = <X as FixedNum>::compute_mul_div_int(cx, num, den); });
                    sw.run("Fixed::compute_div_count", LABEL, &d, || { let _ = <X as FixedNum>::compute_div_count(cx, count); });
                    sw.run("Fixed::downscale_to_storage", LABEL, &d, || { let _ = <X as FixedNum>::downscale_to_storage(cx); });
                    sw.run("Fixed::downscale_to_storage_floor", LABEL, &d, || { let _ = <X as FixedNum>::downscale_to_storage_floor(cx); });
                    sw.run("Fixed::downscale_to_storage_ceil", LABEL, &d, || { let _ = <X as FixedNum>::downscale_to_storage_ceil(cx); });
                    sw.run("Fixed::truncated_raw", LABEL, &d, || { let _ = <X as FixedNum>::truncated_raw(mantissa, shift, negative); });
                    sw.run("Fixed::try_fixed_multiply", LABEL, &d, || { let _ = <X as FixedNum>::try_fixed_multiply(x.raw(), y.raw()); });
                    sw.run("Fixed::try_fixed_divide", LABEL, &d, || { let _ = <X as FixedNum>::try_fixed_divide(x.raw(), y.raw()); });
                }
                for _ in 0..cases {
                    let v = r.next() as i32;
                    sw.run("Fixed::try_from_int", LABEL, &|| v.to_string(), || { let _ = X::try_from_int(v); });
                    let (b32, b64) = (r.next() as u32, r.next());
                    // every bit pattern, and the special values more often
                    let b32 = match r.below(8) { 0 => 0x7f80_0000, 1 => 0xff80_0000, 2 => 0x7fc0_0000, 3 => 1, _ => b32 };
                    let b64 = match r.below(8) { 0 => 0x7ff0_0000_0000_0000, 1 => 0xfff0_0000_0000_0000, 2 => 0x7ff8_0000_0000_0000, 3 => 1, _ => b64 };
                    sw.run("Fixed::try_from_f32", LABEL, &|| format!("bits {b32:08x}"), || { let _ = X::try_from_f32(f32::from_bits(b32)); });
                    sw.run("Fixed::try_from_f64", LABEL, &|| format!("bits {b64:016x}"), || { let _ = X::try_from_f64(f64::from_bits(b64)); });
                    let x = val(&mut r, &a);
                    sw.run("Fixed::try_convert", LABEL, &|| h(x), || {
                        let _ = x.try_convert::<i32, 2>();
                        let _ = x.try_convert::<i32, 16>();
                        let _ = x.try_convert::<i32, 30>();
                        let _ = x.try_convert::<i64, 32>();
                        let _ = x.try_convert::<i128, 64>();
                        let _ = x.try_convert::<I256, 128>();
                        let _ = x.try_convert::<I512, 256>();
                    });
                    let s = text(&mut r);
                    sw.run("Fixed::try_from_str", LABEL, &|| format!("{s:?}"), || { let _ = X::try_from_str(&s); });
                    // the deserializers, on valid, damaged and random bytes
                    let good = x.to_bytes();
                    let b = mutate(&mut r, &good);
                    sw.run("Fixed::from_bytes", LABEL, &|| hex(&b), || { let _ = X::from_bytes(&b); });
                    sw.run("Fixed::from_bytes_converting", LABEL, &|| hex(&b), || { let _ = X::from_bytes_converting(&b); });
                    sw.run("Fixed::from_bytes_legacy", LABEL, &|| hex(&b), || { let _ = X::from_bytes_legacy(&b); });
                    sw.run("Fixed::from_raw_bytes", LABEL, &|| hex(&b), || { let _ = X::from_raw_bytes(&b); });
                    let c = mutate(&mut r, &x.to_compact_bytes());
                    sw.run("Fixed::from_compact_bytes", LABEL, &|| hex(&c), || { let _ = X::from_compact_bytes(&c); });
                }
            }

            pub fn containers(sw: &mut Sweep, seed: u64, cases: usize) {
                let a = anchors();
                let mut r = Rng(seed ^ 0xc0a7);
                for _ in 0..cases {
                    let n = 1 + r.below(6) as usize;
                    let regime = r.below(4);
                    let v = vec_of(&mut r, &a, n, regime);
                    let w = vec_of(&mut r, &a, n, regime);
                    let fv = FixedVector::from_slice(&v);
                    let m = mat(&mut r, &a, n, n, regime);
                    sw.run("FixedVector::try_convert", LABEL, &|| hs(&v), || {
                        let _ = fv.try_convert::<i32, 10>();
                        let _ = fv.try_convert::<I512, 256>();
                    });
                    sw.run("FixedVector::try_length", LABEL, &|| hs(&v), || { let _ = fv.try_length(); });
                    sw.run("FixedMatrix::try_mul_vector", LABEL, &|| format!("{} {}", hm(&m), hs(&v)), || { let _ = m.try_mul_vector(&fv); });
                    sw.run("FixedMatrix::try_convert", LABEL, &|| hm(&m), || {
                        let _ = m.try_convert::<i32, 10>();
                        let _ = m.try_convert::<I512, 256>();
                    });
                    let b = mutate(&mut r, &fv.to_bytes());
                    sw.run("FixedVector::from_bytes", LABEL, &|| hex(&b), || { let _ = FixedVector::<X>::from_bytes(&b); });
                    let b = mutate(&mut r, &fv.to_compact_bytes());
                    sw.run("FixedVector::from_compact_bytes", LABEL, &|| hex(&b), || { let _ = FixedVector::<X>::from_compact_bytes(&b); });
                    let b = mutate(&mut r, &m.to_bytes());
                    sw.run("FixedMatrix::from_bytes", LABEL, &|| hex(&b), || { let _ = FixedMatrix::<X>::from_bytes(&b); });

                    // fused
                    let eps = entry(&mut r, &a, regime);
                    let eps_q64 = (r.next() as i128) << (r.below(64) as u32) >> (r.below(64) as u32);
                    let eps_q64 = if r.flip() { -eps_q64 } else { eps_q64 };
                    sw.run("fused::try_quadratic_form", LABEL, &|| format!("{} {}", hs(&v), hm(&m)), || { let _ = fused::try_quadratic_form(&fv, &m); });
                    sw.run("fused::softmax", LABEL, &|| hs(&v), || { let _ = fused::softmax(&v); });
                    sw.run("fused::entropy", LABEL, &|| hs(&v), || { let _ = fused::entropy(&v); });
                    sw.run("fused::rms_norm_factor", LABEL, &|| format!("{} eps {}", hs(&v), h(eps)), || { let _ = fused::rms_norm_factor(&v, eps); });
                    sw.run("fused::rms_norm_factor_eps_wide", LABEL, &|| format!("{} eps {eps_q64}", hs(&v)), || { let _ = fused::rms_norm_factor_eps_wide(&v, eps_q64); });
                    sw.run("fused::rms_norm", LABEL, &|| format!("{} {} eps {eps_q64}", hs(&v), hs(&w)), || { let _ = fused::rms_norm(&v, &w, eps_q64); });
                    sw.run("fused::rms_norm_in_place", LABEL, &|| format!("{} {} eps {eps_q64}", hs(&v), hs(&w)), || {
                        let mut x = v.clone();
                        let _ = fused::rms_norm_in_place(&mut x, &w, eps_q64);
                    });
                    // softmax mix: `n` scores, rows of `dim` values
                    let dim = 1 + r.below(5) as usize;
                    let flat = vec_of(&mut r, &a, n * dim, regime);
                    let rows: Vec<&[X]> = flat.chunks(dim).collect();
                    let d = || format!("scores {} values {} dim {dim}", hs(&v), hs(&flat));
                    sw.run("fused::softmax_mix", LABEL, &d, || { let _ = fused::softmax_mix(&v, &rows); });
                    sw.run("fused::softmax_mix_values", LABEL, &d, || { let _ = fused::softmax_mix_values(&v, &rows); });
                    sw.run("fused::softmax_mix_flat", LABEL, &d, || { let _ = fused::softmax_mix_flat(&v, &flat, dim); });
                    sw.run("fused::softmax_mix_flat_values", LABEL, &d, || { let _ = fused::softmax_mix_flat_values(&v, &flat, dim); });
                    sw.run("fused::softmax_mix_flat_into", LABEL, &d, || {
                        let (mut out, mut wts) = (vec![X::ZERO; dim], vec![X::ZERO; n]);
                        let _ = fused::softmax_mix_flat_into(&v, &flat, dim, &mut out, &mut wts);
                    });
                    sw.run("fused::softmax_mix_flat_values_into", LABEL, &d, || {
                        let mut out = vec![X::ZERO; dim];
                        let _ = fused::softmax_mix_flat_values_into(&v, &flat, dim, &mut out);
                    });

                    // intervals: ordered endpoints, any values
                    let iv = |r: &mut Rng| {
                        let (p, q) = (entry(r, &a, regime), entry(r, &a, regime));
                        if p.raw() <= q.raw() { (p, q) } else { (q, p) }
                    };
                    let ((l1, h1), (l2, h2)) = (iv(&mut r), iv(&mut r));
                    let di = || format!("[{}, {}] [{}, {}]", h(l1), h(h1), h(l2), h(h2));
                    sw.run("Interval::try_new", LABEL, &di, || {
                        let _ = Interval::try_new(l1, h1);
                        let _ = Interval::try_new(h1, l1);
                    });
                    if let (Ok(i1), Ok(i2)) = (Interval::try_new(l1, h1), Interval::try_new(l2, h2)) {
                        sw.run("Interval::try_add", LABEL, &di, || { let _ = i1.try_add(i2); });
                        sw.run("Interval::try_sub", LABEL, &di, || { let _ = i1.try_sub(i2); });
                        sw.run("Interval::try_neg", LABEL, &di, || { let _ = i1.try_neg(); });
                        sw.run("Interval::try_mul", LABEL, &di, || { let _ = i1.try_mul(i2); });
                        sw.run("Interval::try_div", LABEL, &di, || { let _ = i1.try_div(i2); });
                        sw.run("Interval::try_sqrt", LABEL, &di, || { let _ = i1.try_sqrt(); });
                        let ia: Vec<Interval<X>> = v.iter().map(|x| Interval::point(*x)).chain([i1]).collect();
                        let ib: Vec<Interval<X>> = w.iter().map(|x| Interval::point(*x)).chain([i2]).collect();
                        sw.run("Interval::try_dot_intervals", LABEL, &|| format!("{} {} {}", hs(&v), hs(&w), di()), || { let _ = Interval::try_dot_intervals(&ia, &ib); });
                    }
                    sw.run("Interval::try_dot", LABEL, &|| format!("{} {}", hs(&v), hs(&w)), || { let _ = Interval::<X>::try_dot(&v, &w); });
                    sw.run("Interval::try_quadratic_form", LABEL, &|| format!("{} {}", hs(&v), hm(&m)), || { let _ = Interval::<X>::try_quadratic_form(&fv, &m); });
                }
            }

            pub fn linalg(sw: &mut Sweep, seed: u64, cases: usize) {
                let a = anchors();
                let mut r = Rng(seed ^ 0x11a16);
                for _ in 0..cases {
                    let n = 1 + r.below(4) as usize;
                    let m = square(&mut r, &a, n);
                    let regime = r.below(4);
                    let b = FixedVector::from_slice(&vec_of(&mut r, &a, n, regime));
                    let x0 = FixedVector::from_slice(&vec_of(&mut r, &a, n, regime));
                    let dm = || hm(&m);
                    let dmb = || format!("{} b {}", hm(&m), hs(b.as_slice()));
                    sw.run("decompose::lu_decompose", LABEL, &dm, || {
                        let _ = decompose::lu_decompose(&m);
                    });
                    if let Ok(lu) = decompose::lu_decompose(&m) {
                        sw.run("LUDecomposition::solve", LABEL, &dmb, || { let _ = lu.solve(&b); });
                        sw.run("LUDecomposition::refine", LABEL, &|| format!("{} x {}", dmb(), hs(x0.as_slice())), || { let _ = lu.refine(&m, &b, &x0); });
                        sw.run("LUDecomposition::inverse", LABEL, &dm, || { let _ = lu.inverse(); });
                        sw.run("LUDecomposition::try_determinant", LABEL, &dm, || { let _ = lu.try_determinant(); });
                    }
                    sw.run("decompose::qr_decompose", LABEL, &dm, || { let _ = decompose::qr_decompose(&m); });
                    if let Ok(qr) = decompose::qr_decompose(&m) {
                        sw.run("QRDecomposition::solve", LABEL, &dmb, || { let _ = qr.solve(&b); });
                    }
                    sw.run("decompose::cholesky_decompose", LABEL, &dm, || {
                        let _ = decompose::cholesky_decompose(&m);
                    });
                    if let Ok(ch) = decompose::cholesky_decompose(&m) {
                        sw.run("CholeskyDecomposition::solve", LABEL, &dmb, || { let _ = ch.solve(&b); });
                    }
                    sw.run("decompose::eigen_symmetric", LABEL, &dm, || { let _ = decompose::eigen_symmetric(&m); });
                    sw.run("decompose::svd_decompose", LABEL, &dm, || { let _ = decompose::svd_decompose(&m); });
                    sw.run("decompose::schur_decompose", LABEL, &dm, || { let _ = decompose::schur_decompose(&m); });
                    sw.run("derived::least_squares", LABEL, &dmb, || { let _ = derived::least_squares(&m, &b); });
                    sw.run("derived::inverse_spd", LABEL, &dm, || { let _ = derived::inverse_spd(&m); });
                    sw.run("derived::condition_number_1", LABEL, &dm, || { let _ = derived::condition_number_1(&m); });
                    sw.run("derived::solve", LABEL, &dmb, || { let _ = derived::solve(&m, &b); });
                    sw.run("derived::solve_spd", LABEL, &dmb, || { let _ = derived::solve_spd(&m, &b); });
                    sw.run("derived::determinant", LABEL, &dm, || { let _ = derived::determinant(&m); });
                    sw.run("derived::inverse", LABEL, &dm, || { let _ = derived::inverse(&m); });
                    sw.run("derived::pseudoinverse", LABEL, &dm, || { let _ = derived::pseudoinverse(&m); });
                    let t = entry(&mut r, &a, regime);
                    sw.run("derived::pseudoinverse_with_threshold", LABEL, &|| format!("{} threshold {}", hm(&m), h(t)), || { let _ = derived::pseudoinverse_with_threshold(&m, t); });
                    sw.run("derived::rank", LABEL, &dm, || { let _ = derived::rank(&m); });
                    sw.run("derived::condition_number_2", LABEL, &dm, || { let _ = derived::condition_number_2(&m); });
                    sw.run("derived::nullspace", LABEL, &dm, || { let _ = derived::nullspace(&m); });
                    sw.run("matrix_functions::matrix_exp", LABEL, &dm, || { let _ = matrix_functions::matrix_exp(&m); });
                    sw.run("matrix_functions::matrix_sqrt", LABEL, &dm, || { let _ = matrix_functions::matrix_sqrt(&m); });
                    sw.run("matrix_functions::matrix_log", LABEL, &dm, || { let _ = matrix_functions::matrix_log(&m); });
                    sw.run("matrix_functions::matrix_pow", LABEL, &|| format!("{} p {}", hm(&m), h(t)), || { let _ = matrix_functions::matrix_pow(&m, t); });
                    sw.run("predicates::pd_verdict", LABEL, &dm, || { let _ = g_math::fixed_point::imperative::predicates::pd_verdict(&m); });
                }
            }

            /// The canonical evaluator: parsed literals of every kind under
            /// every compute mode, and trees over the values of this format.
            pub fn canonical(sw: &mut Sweep, seed: u64, cases: usize) {
                super::canonical::<X>(sw, seed, cases, LABEL);
            }


            /// A vector by kind: the regimes of `entry`, or a unit axis plus
            /// small entries (close to a point of the sphere or hyperboloid).
            pub fn point(r: &mut Rng, a: &[S], n: usize) -> FixedVector<X> {
                let kind = r.below(6);
                if kind < 4 {
                    return FixedVector::from_slice(&vec_of(r, a, n, kind));
                }
                let mut v = vec_of(r, a, n, 0);
                let axis = if kind == 4 { 0 } else { r.below(n as u64) as usize };
                v[axis] = X::one();
                FixedVector::from_slice(&v)
            }
            /// A square matrix near the identity, or from the regimes.
            pub fn group_element(r: &mut Rng, a: &[S], n: usize) -> FixedMatrix<X> {
                if r.flip() {
                    let e = vec_of(r, a, n * n, 0);
                    FixedMatrix::from_fn(n, n, |i, j| if i == j { X::from_raw(X::one().raw() - e[i * n + j].raw().shr_bits(2)) } else { e[i * n + j] })
                } else {
                    let regime = r.below(4);
                    mat(r, a, n, n, regime)
                }
            }

            pub fn geometry(sw: &mut Sweep, seed: u64, cases: usize) {
                use g_math::fixed_point::imperative::curvature::{self, EuclideanMetric, HyperbolicMetric, MetricProvider, SphereMetric};
                use g_math::fixed_point::imperative::fiber_bundle::{self, PrincipalBundle, VectorBundle};
                use g_math::fixed_point::imperative::lie_group::{GLn, LieGroup, On, SE3, SLn, SO3, SOn};
                use g_math::fixed_point::imperative::manifold::{EuclideanSpace, Grassmannian, HyperbolicSpace, Manifold, ProductManifold, SPDManifold, Sphere, StiefelManifold};
                use g_math::fixed_point::imperative::projective::{self, Moebius, MoebiusComplex};
                let a = anchors();
                let mut r = Rng(seed ^ 0x9e0);
                let hv = |v: &FixedVector<X>| hs(v.as_slice());

                // (type name, manifold, length of a point and of a tangent)
                let manifolds: Vec<(&str, Box<dyn Manifold<X>>, usize)> = vec![
                    ("EuclideanSpace", Box::new(EuclideanSpace { dim: 3 }), 3),
                    ("Sphere", Box::new(Sphere { dim: 2 }), 3),
                    ("HyperbolicSpace", Box::new(HyperbolicSpace { dim: 2 }), 3),
                    ("SPDManifold", Box::new(SPDManifold { n: 2 }), 4),
                    ("Grassmannian", Box::new(Grassmannian { k: 1, n: 3 }), 3),
                    ("StiefelManifold", Box::new(StiefelManifold { k: 2, n: 3 }), 6),
                    ("ProductManifold", Box::new(ProductManifold::new(Box::new(Sphere { dim: 2 }), 3, Box::new(EuclideanSpace { dim: 2 }), 2)), 5),
                    ("SO3", Box::new(SO3), 3),
                    ("SE3", Box::new(SE3), 6),
                    ("SOn", Box::new(SOn { n: 3 }), 3),
                    ("GLn", Box::new(GLn { n: 2 }), 4),
                    ("On", Box::new(On { n: 2 }), 1),
                    ("SLn", Box::new(SLn { n: 2 }), 3),
                ];
                for (name, m, len) in &manifolds {
                    for _ in 0..cases {
                        let (p, q, t) = (point(&mut r, &a, *len), point(&mut r, &a, *len), point(&mut r, &a, *len));
                        let d = || format!("p {} q {} t {}", hv(&p), hv(&q), hv(&t));
                        sw.run(&format!("{name}::exp_map"), LABEL, &d, || { let _ = m.exp_map(&p, &t); });
                        sw.run(&format!("{name}::log_map"), LABEL, &d, || { let _ = m.log_map(&p, &q); });
                        sw.run(&format!("{name}::distance"), LABEL, &d, || { let _ = m.distance(&p, &q); });
                        sw.run(&format!("{name}::parallel_transport"), LABEL, &d, || { let _ = m.parallel_transport(&p, &q, &t); });
                    }
                }

                macro_rules! lie {
                    ($name:literal, $g:expr) => {{
                        let g = $g;
                        let (n, k) = (LieGroup::<X>::matrix_dim(&g), LieGroup::<X>::algebra_dim(&g));
                        for _ in 0..cases {
                            let el = group_element(&mut r, &a, n);
                            let xi = point(&mut r, &a, k);
                            let d = || format!("g {} xi {}", hm(&el), hv(&xi));
                            sw.run(concat!($name, "::group_inverse"), LABEL, &d, || { let _ = LieGroup::<X>::group_inverse(&g, &el); });
                            sw.run(concat!($name, "::lie_exp"), LABEL, &d, || { let _ = LieGroup::<X>::lie_exp(&g, &xi); });
                            sw.run(concat!($name, "::lie_log"), LABEL, &d, || { let _ = LieGroup::<X>::lie_log(&g, &el); });
                            sw.run(concat!($name, "::adjoint"), LABEL, &d, || { let _ = LieGroup::<X>::adjoint(&g, &el, &xi); });
                        }
                    }};
                }
                lie!("SO3", SO3);
                lie!("SE3", SE3);
                lie!("SOn", SOn { n: 3 });
                lie!("GLn", GLn { n: 2 });
                lie!("On", On { n: 2 });
                lie!("SLn", SLn { n: 2 });

                for _ in 0..cases {
                    let (w, xi) = (point(&mut r, &a, 3), point(&mut r, &a, 6));
                    let (rot, rigid) = (group_element(&mut r, &a, 3), group_element(&mut r, &a, 4));
                    sw.run("SO3::rodrigues_exp", LABEL, &|| hv(&w), || { let _ = SO3::rodrigues_exp(&w); });
                    sw.run("SO3::rodrigues_log", LABEL, &|| hm(&rot), || { let _ = SO3::rodrigues_log(&rot); });
                    sw.run("SE3::se3_exp", LABEL, &|| hv(&xi), || { let _ = SE3::se3_exp(&xi); });
                    sw.run("SE3::se3_log", LABEL, &|| hm(&rigid), || { let _ = SE3::se3_log(&rigid); });

                    // curvature of the built-in metrics at arbitrary points
                    let radius = val(&mut r, &a);
                    let metrics: Vec<(&str, Box<dyn MetricProvider<X>>)> = vec![
                        ("EuclideanMetric", Box::new(EuclideanMetric { dim: 2 })),
                        ("SphereMetric", Box::new(SphereMetric { radius })),
                        ("HyperbolicMetric", Box::new(HyperbolicMetric)),
                    ];
                    let (p, u, v) = (point(&mut r, &a, 2), point(&mut r, &a, 2), point(&mut r, &a, 2));
                    let total = val(&mut r, &a);
                    let steps = 1 + r.below(6) as usize;
                    let curve: Vec<FixedVector<X>> = (0..1 + r.below(4)).map(|_| point(&mut r, &a, 2)).collect();
                    for (mname, metric) in &metrics {
                        let d = || format!("{mname} radius {} p {} u {} v {} T {} steps {steps} curve {}", h(radius), hv(&p), hv(&u), hv(&v), h(total), curve.iter().map(|c| hv(c)).collect::<Vec<_>>().join(" / "));
                        let metric: &dyn MetricProvider<X> = metric.as_ref();
                        sw.run(&format!("{mname}::metric_inverse"), LABEL, &d, || { let _ = metric.metric_inverse(&p); });
                        if *mname != "EuclideanMetric" {
                            sw.run(&format!("{mname}::try_metric"), LABEL, &d, || { let _ = metric.try_metric(&p); });
                            sw.run(&format!("{mname}::christoffel_closed_form"), LABEL, &d, || { let _ = metric.christoffel_closed_form(&p); });
                            sw.run(&format!("{mname}::scalar_curvature_closed_form"), LABEL, &d, || { let _ = metric.scalar_curvature_closed_form(&p); });
                        }
                        sw.run("curvature::christoffel", LABEL, &d, || { let _ = curvature::christoffel(metric, &p); });
                        sw.run("curvature::riemann_curvature", LABEL, &d, || { let _ = curvature::riemann_curvature(metric, &p); });
                        sw.run("curvature::ricci_tensor", LABEL, &d, || { let _ = curvature::ricci_tensor(metric, &p); });
                        sw.run("curvature::scalar_curvature", LABEL, &d, || { let _ = curvature::scalar_curvature(metric, &p); });
                        sw.run("curvature::sectional_curvature", LABEL, &d, || { let _ = curvature::sectional_curvature(metric, &p, &u, &v); });
                        sw.run("curvature::geodesic_integrate", LABEL, &d, || { let _ = curvature::geodesic_integrate(metric, &p, &u, total, steps); });
                        sw.run("curvature::parallel_transport_ode", LABEL, &d, || { let _ = curvature::parallel_transport_ode(metric, &curve, &u, 2); });
                    }

                    // projective and conformal maps
                    let hp = point(&mut r, &a, 3);
                    let hmat = group_element(&mut r, &a, 3);
                    let (x1, x2, x3, x4) = (val(&mut r, &a), val(&mut r, &a), val(&mut r, &a), val(&mut r, &a));
                    let (c1, c2, c3, c4) = (point(&mut r, &a, 2), point(&mut r, &a, 2), point(&mut r, &a, 2), point(&mut r, &a, 2));
                    let dp = || format!("h {} H {} scalars {} {} {} {} points {} {} {} {}", hv(&hp), hm(&hmat), h(x1), h(x2), h(x3), h(x4), hv(&c1), hv(&c2), hv(&c3), hv(&c4));
                    sw.run("projective::from_homogeneous", LABEL, &dp, || { let _ = projective::from_homogeneous(&hp); });
                    sw.run("projective::projective_transform", LABEL, &dp, || { let _ = projective::projective_transform(&hmat, &c1); });
                    sw.run("projective::cross_ratio_1d", LABEL, &dp, || { let _ = projective::cross_ratio_1d(x1, x2, x3, x4); });
                    sw.run("projective::cross_ratio", LABEL, &dp, || { let _ = projective::cross_ratio(&c1, &c2, &c3, &c4); });
                    sw.run("projective::stereo_project", LABEL, &dp, || { let _ = projective::stereo_project(&hp); });
                    sw.run("Moebius::apply", LABEL, &dp, || { let _ = Moebius::new(x1, x2, x3, x4).apply(c1[0]); });
                    sw.run("MoebiusComplex::apply", LABEL, &dp, || {
                        let _ = MoebiusComplex::new((x1, x2), (x3, x4), (c1[0], c1[1]), (c2[0], c2[1])).apply((c3[0], c3[1]));
                    });

                    // bundles
                    let regime = r.below(4);
                    let coeffs = vec_of(&mut r, &a, 2 * 2 * 2, regime);
                    let g = group_element(&mut r, &a, 2);
                    sw.run("fiber_bundle::vector_bundle_curvature", LABEL, &|| format!("coeffs {} p {}", hs(&coeffs), hv(&c1)), || {
                        let bundle = VectorBundle::with_connection(2, 2, coeffs.clone());
                        let _ = fiber_bundle::vector_bundle_curvature(&bundle, &c1);
                    });
                    {
                        use g_math::fixed_point::imperative::fiber_bundle::{BundleConnection, TrivialBundle};
                        let total = point(&mut r, &a, 4);
                        let path: Vec<FixedVector<X>> = (0..1 + r.below(4)).map(|_| point(&mut r, &a, 2)).collect();
                        let db = || format!("coeffs {} total {} tangent {} fiber {} path {}", hs(&coeffs), hv(&total), hv(&c1), hv(&c2), path.iter().map(|c| hv(c)).collect::<Vec<_>>().join(" / "));
                        let trivial = TrivialBundle { base_dimension: 2, fiber_dimension: 2 };
                        sw.run("TrivialBundle::horizontal_lift", LABEL, &db, || { let _ = BundleConnection::<X>::horizontal_lift(&trivial, &total, &c1); });
                        sw.run("TrivialBundle::parallel_transport_along", LABEL, &db, || { let _ = BundleConnection::<X>::parallel_transport_along(&trivial, &path, &c2); });
                        let vb = VectorBundle::with_connection(2, 2, coeffs.clone());
                        sw.run("VectorBundle::horizontal_lift", LABEL, &db, || { let _ = vb.horizontal_lift(&total, &c1); });
                        sw.run("VectorBundle::parallel_transport_along", LABEL, &db, || { let _ = vb.parallel_transport_along(&path, &c2); });
                    }
                    sw.run("PrincipalBundle::set_transition", LABEL, &|| hm(&g), || {
                        let mut bundle = PrincipalBundle::<X>::trivial(2, 1, 2, 2);
                        let _ = bundle.set_transition(0, 1, g.clone());
                    });
                }
            }

            pub fn tensors_and_ode(sw: &mut Sweep, seed: u64, cases: usize) {
                use g_math::fixed_point::imperative::ode::{self, Rk45Config};
                use g_math::fixed_point::imperative::ManifoldPoint;
                use g_math::fixed_point::imperative::tensor::Tensor;
                use g_math::fixed_point::imperative::tensor_decompose;
                use g_math::fixed_point::imperative::hadamard;
                let a = anchors();
                let mut r = Rng(seed ^ 0x7e50);
                for _ in 0..cases {
                    let (rows, cols) = (1 + r.below(4) as usize, 1 + r.below(4) as usize);
                    let regime = r.below(4);
                    let m = mat(&mut r, &a, rows, cols, regime);
                    let k = 1 + r.below(rows.min(cols) as u64) as usize;
                    let t = entry(&mut r, &a, regime);
                    let dm = || format!("{} k {k} threshold {}", hm(&m), h(t));
                    sw.run("tensor_decompose::truncated_svd", LABEL, &dm, || { let _ = tensor_decompose::truncated_svd(&m, k); });
                    sw.run("tensor_decompose::truncated_svd_auto", LABEL, &dm, || {
                        let _ = tensor_decompose::truncated_svd_auto(&m, None);
                        let _ = tensor_decompose::truncated_svd_auto(&m, Some(t));
                    });
                    let shape = [1 + r.below(3) as usize, 1 + r.below(3) as usize, 1 + r.below(3) as usize];
                    let data = vec_of(&mut r, &a, shape.iter().product(), regime);
                    let tensor = Tensor::from_data(&shape, &data);
                    let ranks = [1 + r.below(shape[0] as u64) as usize, 1 + r.below(shape[1] as u64) as usize, 1 + r.below(shape[2] as u64) as usize];
                    let rank = 1 + r.below(3) as usize;
                    let dt = || format!("shape {shape:?} data {} ranks {ranks:?} rank {rank} tol {}", hs(&data), h(t));
                    sw.run("tensor_decompose::tucker_decompose", LABEL, &dt, || { let _ = tensor_decompose::tucker_decompose(&tensor, &ranks); });
                    sw.run("tensor_decompose::cp_decompose", LABEL, &dt, || { let _ = tensor_decompose::cp_decompose(&tensor, rank, 6, t); });
                    let b = mutate(&mut r, &tensor.to_bytes());
                    sw.run("Tensor::from_bytes", LABEL, &|| hex(&b), || { let _ = Tensor::<X>::from_bytes(&b); });
                    let mp = ManifoldPoint::sphere(data.len().max(1) - 1, FixedVector::from_slice(&data));
                    let b = mutate(&mut r, &mp.to_bytes());
                    sw.run("ManifoldPoint::from_bytes", LABEL, &|| hex(&b), || { let _ = ManifoldPoint::<X>::from_bytes(&b); });

                    // the exact Walsh-Hadamard transform on raw words: any length
                    // (a power-of-two length and a power-of-two block dividing
                    // it are documented preconditions)
                    let log_len = r.below(7) as u32;
                    let words: Vec<S> = (0..1usize << log_len).map(|_| entry(&mut r, &a, regime).raw()).collect();
                    let block = 1usize << r.below(log_len as u64 + 1);
                    let dw = || format!("{} words block {block}: {}", words.len(), words.iter().map(|w| hex(&w.to_be_vec())).collect::<Vec<_>>().join(","));
                    sw.run("hadamard::walsh_hadamard_in_place", LABEL, &dw, || {
                        let mut x = words.clone();
                        let _ = hadamard::walsh_hadamard_in_place(&mut x);
                    });
                    sw.run("hadamard::walsh_hadamard_blocks_in_place", LABEL, &dw, || {
                        let mut x = words.clone();
                        let _ = hadamard::walsh_hadamard_blocks_in_place(&mut x, block);
                    });

                    // an adaptive integration of x' = x: the system does no
                    // arithmetic of its own, the integrator does all of it
                    let x0 = FixedVector::from_slice(&vec_of(&mut r, &a, 2, regime));
                    let (t0, t1, tol, h0) = (val(&mut r, &a), val(&mut r, &a), val(&mut r, &a), val(&mut r, &a));
                    sw.run("ode::rk45_integrate", LABEL, &|| format!("x0 {} t0 {} t1 {} tol {} h {}", hs(x0.as_slice()), h(t0), h(t1), h(tol), h(h0)), || {
                        let sys = ode::ode_fn(|_t: X, x: &FixedVector<X>| x.clone());
                        let mut config = Rk45Config::new(tol, h0);
                        config.max_steps = 12;
                        let _ = ode::rk45_integrate(&sys, &x0, t0, t1, &config);
                    });

                    let c = <X as FixedNum>::upscale_to_compute(val(&mut r, &a).raw());
                    let c = if r.flip() { c.shl_bits(r.below(F as u64) as u32) } else { c };
                    sw.run("compute_tier::try_to_fixed", LABEL, &|| "a compute-tier value".to_string(), || { let _ = g_math::compute_tier::try_to_fixed::<X>(c); });
                }
            }

            pub fn run(sw: &mut Sweep, seed: u64, cases: usize) {
                scalars(sw, seed, cases);
                containers(sw, seed, cases.div_ceil(4));
                linalg(sw, seed, cases.div_ceil(10));
                geometry(sw, seed, cases.div_ceil(10));
                tensors_and_ode(sw, seed, cases.div_ceil(10));
                canonical(sw, seed, cases);
            }
        }
    };
}

fn canonical<T: FascFormat>(sw: &mut Sweep, seed: u64, cases: usize, label: &str) {
    let mut r = Rng(seed ^ 0xca909);
    let computes = [ComputeMode::Auto, ComputeMode::Binary, ComputeMode::Decimal, ComputeMode::Symbolic, ComputeMode::Ternary];
    let outputs = [OutputMode::Auto, OutputMode::Binary, OutputMode::Decimal, OutputMode::Symbolic, OutputMode::Ternary];
    for _ in 0..cases {
        let mode = GmathMode { compute: computes[r.below(5) as usize], output: outputs[r.below(5) as usize] };
        let (s1, s2) = (text(&mut r), text(&mut r));
        let op = r.below(24);
        let d = || format!("{s1:?} {s2:?} op {op} mode {mode:?}");
        sw.run("canonical::gmath_parse_in", label, &d, || { let _ = gmath_parse_in::<T>(&s1, mode); });
        sw.run("canonical::gmath_parse", label, &d, || { let _ = gmath_parse::<T>(&s1); });
        let tree = |a: LazyExpr<T>, b: LazyExpr<T>| -> LazyExpr<T> {
            match op {
                0 => a + b,
                1 => a - b,
                2 => a * b,
                3 => a / b,
                4 => a.exp(),
                5 => a.ln(),
                6 => a.sqrt(),
                7 => a.sin(),
                8 => a.cos(),
                9 => a.tan(),
                10 => a.atan(),
                11 => a.asin(),
                12 => a.acos(),
                13 => a.sinh(),
                14 => a.cosh(),
                15 => a.tanh(),
                16 => a.asinh(),
                17 => a.acosh(),
                18 => a.atanh(),
                19 => a.pow(b),
                20 => a.atan2(b),
                21 => (a.exp() - b.sqrt()).tanh(),
                22 => (a * b.clone()).ln() / b,
                _ => -a,
            }
        };
        if let (Ok(a), Ok(b)) = (gmath_parse_in::<T>(&s1, mode), gmath_parse_in::<T>(&s2, mode)) {
            let e = tree(a, b);
            sw.run("canonical::evaluate_in", label, &d, || { let _ = evaluate_in(&e, mode); });
            sw.run("canonical::evaluate", label, &d, || { let _ = evaluate(&e); });
            sw.run("canonical::evaluate_sincos_in", label, &d, || { let _ = g_math::canonical::evaluate_sincos_in(&e, mode); });
            sw.run("canonical::evaluate_sinhcosh_in", label, &d, || { let _ = g_math::canonical::evaluate_sinhcosh_in(&e, mode); });
            sw.run("canonical::evaluate_sincos", label, &d, || { let _ = g_math::canonical::evaluate_sincos(&e); });
            sw.run("canonical::evaluate_sinhcosh", label, &d, || { let _ = g_math::canonical::evaluate_sinhcosh(&e); });
        }
    }
}

binary_suite!(q22_10, i32, 10, "Q22.10");
binary_suite!(q16_16, i32, 16, "Q16.16");
binary_suite!(q8_24, i32, 24, "Q8.24");
binary_suite!(q2_30, i32, 30, "Q2.30");
binary_suite!(q32_32, i64, 32, "Q32.32");
binary_suite!(q64_64, i128, 64, "Q64.64");
binary_suite!(q128_128, I256, 128, "Q128.128");
binary_suite!(q256_256, I512, 256, "Q256.256");

// ---------------------------------------------------------------------------
// The decimal domain
// ---------------------------------------------------------------------------

fn decimal<const D: u8>(sw: &mut Sweep, seed: u64, cases: usize)
where
    Dp<D>: DecimalTier,
{
    type V<const D: u8> = DecimalFixed<D>;
    let label = format!("D{D}");
    let label = label.as_str();
    let scale = V::<D>::SCALE;
    let anchors: Vec<i128> = {
        let mut v = vec![0, i128::MAX, i128::MIN, i128::MIN + 1, scale, -scale, scale / 2, 1, -1];
        let mut p = 1i128;
        while let Some(n) = p.checked_mul(10) {
            v.push(p);
            v.push(-p);
            p = n;
        }
        v
    };
    let mut r = Rng(seed ^ 0xdec1 ^ D as u64);
    let draw = |r: &mut Rng| -> V<D> {
        let raw = match r.below(3) {
            0 => {
                let m = (((r.next() as u128) << 64 | r.next() as u128) >> (1 + r.below(127))) as i128;
                if r.flip() { -m } else { m }
            }
            1 => {
                let m = (r.next() as u128 % (4 * scale as u128)) as i128;
                if r.flip() { -m } else { m }
            }
            _ => {
                let a = anchors[r.below(anchors.len() as u64) as usize];
                let d = r.below(4) as i128;
                a.checked_add(if r.flip() { -d } else { d }).unwrap_or(a)
            }
        };
        V::<D>::from_raw(raw)
    };
    let modes = [DecimalRounding::HalfEven, DecimalRounding::HalfUp];
    macro_rules! unary {
        ($($name:ident),*) => {$(
            for _ in 0..cases {
                let x = draw(&mut r);
                sw.run(concat!("DecimalFixed::", stringify!($name)), label, &|| x.raw_value().to_string(), || { let _ = x.$name(); });
            }
        )*};
    }
    macro_rules! binary {
        ($($name:ident),*) => {$(
            for _ in 0..cases {
                let (x, y) = (draw(&mut r), draw(&mut r));
                sw.run(concat!("DecimalFixed::", stringify!($name)), label, &|| format!("{} {}", x.raw_value(), y.raw_value()), || { let _ = x.$name(y); });
            }
        )*};
    }
    unary!(try_neg, try_exp, try_ln, try_sqrt, try_sin, try_cos, try_sincos, try_tan, try_atan, try_asin, try_acos, try_sinh, try_cosh,
        try_sinhcosh, try_tanh, try_asinh, try_acosh, try_atanh, try_exp2, try_log2, try_log10);
    binary!(try_rem, try_add, try_sub, try_mul, try_div, try_atan2, try_powf, try_log);
    for _ in 0..cases {
        let (x, y, z) = (draw(&mut r), draw(&mut r), draw(&mut r));
        let mode = modes[r.below(2) as usize];
        let d = || format!("{} {} {} {mode:?}", x.raw_value(), y.raw_value(), z.raw_value());
        sw.run("DecimalFixed::try_mul_with", label, &d, || { let _ = x.try_mul_with(y, mode); });
        sw.run("DecimalFixed::try_div_with", label, &d, || { let _ = x.try_div_with(y, mode); });
        sw.run("DecimalFixed::try_mul_div", label, &d, || { let _ = x.try_mul_div(y, z); });
        sw.run("DecimalFixed::try_mul_div_with", label, &d, || { let _ = x.try_mul_div_with(y, z, mode); });
        sw.run("DecimalFixed::try_convert", label, &d, || {
            let _ = x.try_convert::<0>();
            let _ = x.try_convert::<2>();
            let _ = x.try_convert::<19>();
            let _ = x.try_convert::<38>();
        });
        sw.run("DecimalFixed::try_convert_with_rounding", label, &d, || {
            let _ = x.try_convert_with_rounding::<0>(mode);
            let _ = x.try_convert_with_rounding::<2>(mode);
            let _ = x.try_convert_with_rounding::<19>(mode);
            let _ = x.try_convert_with_rounding::<38>(mode);
        });
        let q = {
            let bits = 1 + r.below(510) as u32;
            let m = magnitude::<I512>(&mut r, bits);
            if r.flip() { -m } else { m }
        };
        sw.run("DecimalFixed::try_from_binary_q256", label, &|| hex(&q.to_be_vec()), || { let _ = V::<D>::try_from_binary_q256(q); });
        let whole = r.next() as i64 >> r.below(64);
        sw.run("DecimalFixed::try_from_integer", label, &|| whole.to_string(), || { let _ = V::<D>::try_from_integer(whole); });
        let s = text(&mut r);
        sw.run("DecimalFixed::from_decimal_str_decimal", label, &|| format!("{s:?}"), || { let _ = V::<D>::from_decimal_str_decimal(&s); });

        // containers and intervals
        let n = 1 + r.below(5) as usize;
        let a: Vec<V<D>> = (0..n).map(|_| draw(&mut r)).collect();
        let b: Vec<V<D>> = (0..n).map(|_| draw(&mut r)).collect();
        let da = || format!("{:?} {:?} {mode:?}", a.iter().map(|v| v.raw_value()).collect::<Vec<_>>(), b.iter().map(|v| v.raw_value()).collect::<Vec<_>>());
        let (va, vb) = (DecimalVector::from_slice(&a), DecimalVector::from_slice(&b));
        sw.run("DecimalVector::try_add", label, &da, || { let _ = va.try_add(&vb); });
        sw.run("DecimalVector::try_sub", label, &da, || { let _ = va.try_sub(&vb); });
        sw.run("DecimalVector::try_neg", label, &da, || { let _ = va.try_neg(); });
        sw.run("DecimalVector::try_scale_with", label, &da, || { let _ = va.try_scale_with(x, mode); });
        sw.run("DecimalVector::try_scale", label, &da, || { let _ = va.try_scale(x); });
        sw.run("DecimalVector::try_sum", label, &da, || { let _ = va.try_sum(); });
        sw.run("DecimalVector::try_dot_with", label, &da, || { let _ = va.try_dot_with(&vb, mode); });
        sw.run("DecimalVector::try_dot", label, &da, || { let _ = va.try_dot(&vb); });
        sw.run("DecimalVector::try_length_squared", label, &da, || { let _ = va.try_length_squared(); });
        sw.run("DecimalVector::try_length", label, &da, || { let _ = va.try_length(); });
        let e: Vec<V<D>> = (0..2 * n * n).map(|_| draw(&mut r)).collect();
        let (ma, mb) = (DecimalMatrix::from_slice(n, n, &e[..n * n]), DecimalMatrix::from_slice(n, n, &e[n * n..]));
        let dm = || format!("{n}x{n} {:?} v {}", e.iter().map(|v| v.raw_value()).collect::<Vec<_>>(), da());
        sw.run("DecimalMatrix::try_trace", label, &dm, || { let _ = ma.try_trace(); });
        sw.run("DecimalMatrix::try_add", label, &dm, || { let _ = ma.try_add(&mb); });
        sw.run("DecimalMatrix::try_sub", label, &dm, || { let _ = ma.try_sub(&mb); });
        sw.run("DecimalMatrix::try_mul_vector_with", label, &dm, || { let _ = ma.try_mul_vector_with(&va, mode); });
        sw.run("DecimalMatrix::try_mul_vector", label, &dm, || { let _ = ma.try_mul_vector(&va); });
        sw.run("DecimalMatrix::try_mat_mul_with", label, &dm, || { let _ = ma.try_mat_mul_with(&mb, mode); });
        sw.run("DecimalMatrix::try_mat_mul", label, &dm, || { let _ = ma.try_mat_mul(&mb); });

        let order = |p: V<D>, q: V<D>| if p.raw_value() <= q.raw_value() { (p, q) } else { (q, p) };
        let ((l1, h1), (l2, h2)) = (order(x, y), order(z, a[0]));
        let di = || format!("[{}, {}] [{}, {}]", l1.raw_value(), h1.raw_value(), l2.raw_value(), h2.raw_value());
        sw.run("DecimalInterval::try_new", label, &di, || {
            let _ = DecimalInterval::try_new(l1, h1);
            let _ = DecimalInterval::try_new(h1, l1);
        });
        if let (Ok(i1), Ok(i2)) = (DecimalInterval::try_new(l1, h1), DecimalInterval::try_new(l2, h2)) {
            sw.run("DecimalInterval::try_add", label, &di, || { let _ = i1.try_add(i2); });
            sw.run("DecimalInterval::try_sub", label, &di, || { let _ = i1.try_sub(i2); });
            sw.run("DecimalInterval::try_neg", label, &di, || { let _ = i1.try_neg(); });
            sw.run("DecimalInterval::try_mul", label, &di, || { let _ = i1.try_mul(i2); });
            sw.run("DecimalInterval::try_div", label, &di, || { let _ = i1.try_div(i2); });
            sw.run("DecimalInterval::try_sqrt", label, &di, || { let _ = i1.try_sqrt(); });
        }
        sw.run("DecimalInterval::try_dot", label, &da, || { let _ = DecimalInterval::<D>::try_dot(&a, &b); });
    }
}

// ---------------------------------------------------------------------------
// Format-independent entry points
// ---------------------------------------------------------------------------

fn wide_and_misc(sw: &mut Sweep, seed: u64, cases: usize) {
    use g_math::wide;
    let mut r = Rng(seed ^ 0x71de);
    let any128 = |r: &mut Rng| -> i128 {
        match r.below(8) {
            0 => i128::MAX,
            1 => i128::MIN,
            2 => 0,
            3 => 1i128 << 64,
            _ => {
                let m = (((r.next() as u128) << 64 | r.next() as u128) >> r.below(128)) as i128;
                if r.flip() { m.wrapping_neg() } else { m }
            }
        }
    };
    for _ in 0..cases {
        let (a, b, d) = (any128(&mut r), any128(&mut r), any128(&mut r));
        let bits = r.below(140) as u32;
        let ds = || format!("{a} {b} {d} frac_bits {bits}");
        sw.run("wide::ln_q64", "Q64.64", &ds, || { let _ = wide::ln_q64(a); });
        sw.run("wide::sqrt_q64", "Q64.64", &ds, || { let _ = wide::sqrt_q64(a); });
        // `frac_bits` above 64 is a documented panic (a format parameter, not a value)
        sw.run("wide::sqrt_q64_to", "Q64.64", &ds, || { let _ = wide::sqrt_q64_to(a, bits % 65); });
        sw.run("wide::mul_div_floor", "Q64.64", &ds, || { let _ = wide::mul_div_floor(a, b, d); });
        sw.run("wide::mul_div_nearest", "Q64.64", &ds, || { let _ = wide::mul_div_nearest(a, b, d); });
        sw.run("wide::mul_div_floor_u128", "Q64.64", &ds, || { let _ = wide::mul_div_floor_u128(a as u128, b as u128, d as u128); });
        let s = text(&mut r);
        sw.run("wide::try_from_str", "Q64.64", &|| format!("{s:?} frac_bits {bits}"), || { let _ = wide::try_from_str(&s, bits); });
        sw.run("wide::try_ratio_from_str", "Q64.64", &|| format!("{s:?}"), || { let _ = wide::try_ratio_from_str(&s); });
        let byte = r.next() as i8;
        let packed: Vec<u8> = (0..r.below(12)).map(|_| r.next() as u8).collect();
        let count = r.below(80) as usize;
        sw.run("Trit::from_i8", "-", &|| byte.to_string(), || { let _ = g_math::fixed_point::domains::balanced_ternary::trit_packing::Trit::from_i8(byte); });
        sw.run("trit_packing::unpack_trits", "-", &|| format!("{} count {count}", hex(&packed)), || {
            let _ = g_math::fixed_point::domains::balanced_ternary::trit_packing::unpack_trits(&packed, count);
        });
        sw.run("canonical::set_gmath_mode", "-", &|| format!("{s:?}"), || {
            #[allow(deprecated)]
            {
                let _ = g_math::canonical::set_gmath_mode(&s);
                g_math::canonical::reset_gmath_mode();
            }
        });
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: panic_sweep <seed> <cases per scalar function and format>");
        std::process::exit(2);
    }
    let seed: u64 = args[1].parse().expect("seed");
    let cases: usize = args[2].parse().expect("cases");

    std::panic::set_hook(Box::new(|info| {
        let msg = info.payload().downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| info.payload().downcast_ref::<String>().cloned()).unwrap_or_default();
        let at = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        // PANIC_SWEEP_TRACE=1 adds the library frames between the entry
        // point and the panic (function names; a release build has no lines)
        let trace = if std::env::var_os("PANIC_SWEEP_TRACE").is_some() {
            let bt = std::backtrace::Backtrace::force_capture().to_string();
            let frames: Vec<&str> = bt.lines().map(str::trim).filter(|l| l.contains("g_math::") && !l.contains("panic_sweep")).map(|l| l.split_once(": ").map_or(l, |x| x.1)).collect();
            format!("\n  via: {}", frames.join(" <- "))
        } else {
            String::new()
        };
        LAST_PANIC.with(|p| *p.borrow_mut() = format!("{msg} at {at}{trace}"));
    }));

    let mut sw = Sweep::default();
    q22_10::run(&mut sw, seed, cases);
    q16_16::run(&mut sw, seed, cases);
    q8_24::run(&mut sw, seed, cases);
    q2_30::run(&mut sw, seed, cases);
    q32_32::run(&mut sw, seed, cases);
    q64_64::run(&mut sw, seed, cases);
    q128_128::run(&mut sw, seed, cases);
    q256_256::run(&mut sw, seed, cases);
    decimal::<2>(&mut sw, seed, cases);
    decimal::<9>(&mut sw, seed, cases);
    decimal::<19>(&mut sw, seed, cases);
    decimal::<30>(&mut sw, seed, cases);
    wide_and_misc(&mut sw, seed, cases);

    let _ = std::panic::take_hook();
    let (mut calls, mut panics) = (0u64, 0u64);
    for (id, (c, p)) in &sw.rows {
        println!("swept\t{id}\t{c}\t{p}");
        calls += c;
        panics += p;
    }
    for report in &sw.reports {
        println!("{report}");
    }
    println!("total\t{} functions\t{calls} calls\t{panics} panics\t{} distinct sites", sw.rows.len(), sw.reports.len());
}
