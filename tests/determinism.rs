//! The determinism certificate: the same seeded inputs must give the same
//! bytes on every target, profile and feature set.
//!
//! Each group below runs a fixed, seeded set of calls and hashes what they
//! return (raw storage words big-endian, or the error variant) with SHA-256.
//! The digests are compared with `tests/data/determinism_digests.tsv`, which
//! was written on x86_64 Linux; any other build that passes this test has
//! reproduced every byte. `docs/design/DETERMINISM.md` lists the builds the
//! table has been checked on.
//!
//! The groups reach the code that differs by target: the AVX2 and NEON paths
//! behind the long dot product and the softmax mix on 32-bit words, the
//! Q64.64 multiply (AVX2 or scalar), the 256-bit multiply (BMI2 or portable),
//! `usize`-dependent sizes and loops, and the byte order of serialization.
//! Only fallible (`try_*` / `Result`) entry points and inputs whose results
//! fit are used, so the test does not rely on unwinding (wasm32 aborts).
//!
//! To rewrite the table after an intended change of results:
//! `GMATH_DETERMINISM_BLESS=1 cargo test --release --test determinism -- --nocapture`
//! prints it between `BEGIN` and `END`; the change belongs in the CHANGELOG.

use g_math::canonical::{evaluate_in, gmath_parse_in, ComputeMode, FascFormat, GmathMode, LazyExpr, OutputMode};
use g_math::fixed_point::imperative::{decompose, derived, fused, matrix_functions};
use g_math::fixed_point::{DecimalFixed, DecimalTier, Dp, Fixed, FixedMatrix, FixedNum, FixedVector, OverflowDetected, Storage, WideInt, I256, I512};

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4), integers only, so the test needs no dependency.
// ---------------------------------------------------------------------------

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    h: [u32; 8],
    block: [u8; 64],
    fill: usize,
    len: u64,
}

impl Sha256 {
    fn new() -> Self {
        Sha256 {
            h: [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19],
            block: [0; 64],
            fill: 0,
            len: 0,
        }
    }

    fn compress(&mut self) {
        let mut w = [0u32; 64];
        for (i, c) in self.block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self.h.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }

    fn update(&mut self, data: &[u8]) {
        self.len = self.len.wrapping_add(data.len() as u64);
        for &byte in data {
            self.block[self.fill] = byte;
            self.fill += 1;
            if self.fill == 64 {
                self.compress();
                self.fill = 0;
            }
        }
    }

    fn finish(mut self) -> String {
        let bits = self.len.wrapping_mul(8);
        self.update(&[0x80]);
        while self.fill != 56 {
            self.update(&[0]);
        }
        self.block[56..].copy_from_slice(&bits.to_be_bytes());
        self.compress();
        self.h.iter().map(|w| format!("{w:08x}")).collect()
    }
}

#[test]
fn sha256_matches_the_standard_vectors() {
    let mut h = Sha256::new();
    h.update(b"abc");
    assert_eq!(h.finish(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    let mut h = Sha256::new();
    h.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
    assert_eq!(h.finish(), "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    assert_eq!(Sha256::new().finish(), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
}

// ---------------------------------------------------------------------------
// What a group hashes, and the seeded inputs.
// ---------------------------------------------------------------------------

/// One group's hash. Every item is framed (a tag byte, then a length where
/// the size can vary) so two different sequences of results cannot hash alike.
struct Group(Sha256);

impl Group {
    fn new() -> Self { Group(Sha256::new()) }
    fn bytes(&mut self, b: &[u8]) {
        self.0.update(&[2]);
        self.0.update(&(b.len() as u64).to_be_bytes());
        self.0.update(b);
    }
    fn err(&mut self, e: &OverflowDetected) {
        self.0.update(&[1]);
        let name = format!("{e:?}");
        self.0.update(&(name.len() as u64).to_be_bytes());
        self.0.update(name.as_bytes());
    }
    fn count(&mut self, n: usize) {
        self.0.update(&[3]);
        self.0.update(&(n as u64).to_be_bytes());
    }
    fn text(&mut self, s: &str) { self.bytes(s.as_bytes()) }
    fn finish(self) -> String { self.0.finish() }
}

/// xorshift64*: the stream `verify/src/bin/fixed_samples.rs` uses.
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

/// Seed of one group: FNV-1a of its name, so adding a group moves no other.
fn seed(name: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in name.bytes() {
        h = (h ^ b as u64).wrapping_mul(0x100000001b3);
    }
    h | 1
}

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

/// A word of at most `max_bits` significant bits (a uniform bit length,
/// uniform bits below it, a sign); zero one time in sixteen.
fn bounded<S: Storage>(r: &mut Rng, max_bits: u32) -> S {
    if r.below(16) == 0 {
        return S::ZERO;
    }
    let bits = 1 + r.below(max_bits as u64) as u32;
    let m = magnitude::<S>(r, bits);
    if r.flip() { -m } else { m }
}

/// `|v|`, the word's minimum mapped to its maximum.
fn magnitude_of<S: Storage>(v: S) -> S {
    if v >= S::ZERO {
        v
    } else {
        (S::ZERO).checked_sub_wide(v).unwrap_or_else(|| (S::ZERO).checked_sub_wide(v + S::from_i64(1)).unwrap_or(S::ZERO))
    }
}

/// A word from the whole range.
fn anywhere<S: Storage>(r: &mut Rng) -> S { bounded::<S>(r, S::BITS - 1) }

/// An anchor moved by a few units (mostly 0 to 3, up to 64).
fn near<S: Storage>(r: &mut Rng, anchors: &[S]) -> S {
    let a = anchors[r.below(anchors.len() as u64) as usize];
    let d = if r.below(4) == 0 { r.below(65) as i64 } else { r.below(4) as i64 };
    let d = if r.flip() { -d } else { d };
    a.checked_add_wide(S::from_i64(d)).unwrap_or(a)
}

fn draw<S: Storage>(r: &mut Rng, anchors: &[S]) -> S {
    if r.flip() { anywhere::<S>(r) } else { near(r, anchors) }
}

/// Calls per scalar function and format.
const SCALAR_CASES: usize = 300;

// ---------------------------------------------------------------------------
// The groups of one binary format.
// ---------------------------------------------------------------------------

macro_rules! binary_suite {
    ($m:ident, $S:ty, $F:literal, $label:literal) => {
        mod $m {
            use super::*;
            type S = $S;
            const F: u32 = $F;
            type X = Fixed<$S, $F>;
            type Try = Result<X, OverflowDetected>;

            fn put(g: &mut Group, r: Try) {
                match r {
                    Ok(v) => g.bytes(&v.raw().to_be_vec()),
                    Err(e) => g.err(&e),
                }
            }
            fn put_vec(g: &mut Group, r: Result<FixedVector<X>, OverflowDetected>) {
                match r {
                    Ok(v) => g.bytes(&v.to_bytes()),
                    Err(e) => g.err(&e),
                }
            }
            fn put_mat(g: &mut Group, r: Result<FixedMatrix<X>, OverflowDetected>) {
                match r {
                    Ok(m) => g.bytes(&m.to_bytes()),
                    Err(e) => g.err(&e),
                }
            }
            fn put_slice(g: &mut Group, v: &[X]) {
                g.count(v.len());
                for x in v {
                    g.bytes(&x.raw().to_be_vec());
                }
            }

            /// The places the scalar functions are hardest at.
            fn anchors() -> Vec<S> {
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

            fn unary(out: &mut Vec<(String, String)>, anchors: &[S], name: &str, f: impl Fn(X) -> Try) {
                let id = format!("{}/{}", $label, name);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for _ in 0..SCALAR_CASES {
                    put(&mut g, f(X::from_raw(draw::<S>(&mut r, anchors))));
                }
                out.push((id, g.finish()));
            }

            fn binary(out: &mut Vec<(String, String)>, anchors: &[S], name: &str, f: impl Fn(X, X) -> Try) {
                let id = format!("{}/{}", $label, name);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for _ in 0..SCALAR_CASES {
                    let x = X::from_raw(draw::<S>(&mut r, anchors));
                    let y = X::from_raw(draw::<S>(&mut r, anchors));
                    put(&mut g, f(x, y));
                }
                out.push((id, g.finish()));
            }

            fn pair(out: &mut Vec<(String, String)>, anchors: &[S], name: &str, f: impl Fn(X) -> Result<(X, X), OverflowDetected>) {
                let id = format!("{}/{}", $label, name);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for _ in 0..SCALAR_CASES {
                    match f(X::from_raw(draw::<S>(&mut r, anchors))) {
                        Ok((a, b)) => {
                            g.bytes(&a.raw().to_be_vec());
                            g.bytes(&b.raw().to_be_vec());
                        }
                        Err(e) => g.err(&e),
                    }
                }
                out.push((id, g.finish()));
            }

            fn scalars(out: &mut Vec<(String, String)>) {
                let a = anchors();
                binary(out, &a, "add", |x, y| x.try_add(y));
                binary(out, &a, "sub", |x, y| x.try_sub(y));
                binary(out, &a, "mul", |x, y| x.try_mul(y));
                binary(out, &a, "div", |x, y| x.try_div(y));
                unary(out, &a, "neg", |x| x.try_neg());
                unary(out, &a, "sqrt", |x| x.try_sqrt());
                unary(out, &a, "inv_sqrt", |x| x.try_inv_sqrt());
                unary(out, &a, "exp", |x| x.try_exp());
                unary(out, &a, "ln", |x| x.try_ln());
                unary(out, &a, "sin", |x| x.try_sin());
                unary(out, &a, "cos", |x| x.try_cos());
                unary(out, &a, "tan", |x| x.try_tan());
                unary(out, &a, "atan", |x| x.try_atan());
                unary(out, &a, "asin", |x| x.try_asin());
                unary(out, &a, "acos", |x| x.try_acos());
                unary(out, &a, "sinh", |x| x.try_sinh());
                unary(out, &a, "cosh", |x| x.try_cosh());
                unary(out, &a, "tanh", |x| x.try_tanh());
                unary(out, &a, "asinh", |x| x.try_asinh());
                unary(out, &a, "acosh", |x| x.try_acosh());
                unary(out, &a, "atanh", |x| x.try_atanh());
                pair(out, &a, "sincos", |x| x.try_sincos());
                pair(out, &a, "sinhcosh", |x| x.try_sinhcosh());
                binary(out, &a, "atan2", |y, x| y.try_atan2(x));
                binary(out, &a, "pow", |x, y| X::from_raw(magnitude_of(x.raw())).try_pow(y));
            }

            /// Bit length of raws whose sums of up to 128 pairwise products
            /// fit the format: `|x| < 2^((I - 8) / 2)`, `I` integer bits.
            fn product_bits() -> u32 {
                let int_bits = <S as WideInt>::BITS as i64 - 1 - F as i64;
                (F as i64 + (int_bits - 8).div_euclid(2)) as u32
            }

            fn small_vec(r: &mut Rng, n: usize, bits: u32) -> Vec<X> { (0..n).map(|_| X::from_raw(bounded::<S>(r, bits))).collect() }

            /// The long dot product on both sides of its SIMD threshold (32
            /// elements on 32-bit words), with inputs the bounded fast path
            /// accepts and inputs it must refuse.
            fn vectors(out: &mut Vec<(String, String)>) {
                let bits = product_bits() - 1;
                let lens = [1usize, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 96, 127];

                let id = format!("{}/dot", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for &n in lens.iter() {
                    for _ in 0..6 {
                        let a = small_vec(&mut r, n, bits);
                        let b = small_vec(&mut r, n, bits);
                        g.bytes(&fused::dot(&a, &b).raw().to_be_vec());
                        g.bytes(&FixedVector::from_slice(&a).dot(&FixedVector::from_slice(&b)).raw().to_be_vec());
                        g.bytes(&fused::sqrt_sum_sq(&a).raw().to_be_vec());
                        g.bytes(&fused::euclidean_distance(&a, &b).raw().to_be_vec());
                        g.bytes(&fused::euclidean_distance_squared(&a, &b).raw().to_be_vec());
                    }
                }
                out.push((id, g.finish()));

                // two elements near the top of the word that meet only zeros:
                // the sum fits, the bound of the unchecked path does not hold
                let id = format!("{}/dot_refused_bound", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                let top = <S as WideInt>::BITS - 1;
                for &n in lens.iter().filter(|&&n| n >= 3) {
                    for _ in 0..6 {
                        let mut a = small_vec(&mut r, n, bits);
                        let mut b = small_vec(&mut r, n, bits);
                        let (i, j) = (r.below(n as u64) as usize, r.below(n as u64 - 1) as usize);
                        let j = if j >= i { j + 1 } else { j };
                        a[i] = X::from_raw(magnitude::<S>(&mut r, top));
                        b[i] = X::ZERO;
                        b[j] = X::from_raw(-magnitude::<S>(&mut r, top));
                        a[j] = X::ZERO;
                        g.bytes(&fused::dot(&a, &b).raw().to_be_vec());
                        g.bytes(&FixedVector::from_slice(&a).dot(&FixedVector::from_slice(&b)).raw().to_be_vec());
                    }
                }
                out.push((id, g.finish()));

                let id = format!("{}/dot_many", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for &dim in [1usize, 5, 31, 32, 33, 64, 100].iter() {
                    for keys in 1..=5usize {
                        let q = small_vec(&mut r, dim, bits);
                        let k = small_vec(&mut r, dim * keys, bits);
                        put_slice(&mut g, &fused::dot_many(&q, &k, dim));
                    }
                }
                out.push((id, g.finish()));
            }

            /// Softmax and the softmax mix (AVX2 / NEON numerators on 32-bit
            /// words with `F <= 15`), row counts on both sides of a multiple
            /// of four, and the table-driven activations.
            fn activations(out: &mut Vec<(String, String)>) {
                let score_bits = F.min(<S as WideInt>::BITS - 3);
                let id = format!("{}/softmax_mix", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for rows in 1..=13usize {
                    for &dim in [1usize, 3, 4, 5, 8, 16, 21].iter() {
                        let scores = small_vec(&mut r, rows, score_bits);
                        let values = small_vec(&mut r, rows * dim, <S as WideInt>::BITS - 2);
                        match fused::softmax_mix_flat(&scores, &values, dim) {
                            Ok((mix, weights)) => {
                                put_slice(&mut g, &mix);
                                put_slice(&mut g, &weights);
                            }
                            Err(e) => g.err(&e),
                        }
                        match fused::softmax(&scores) {
                            Ok(w) => {
                                put_slice(&mut g, &w);
                                put(&mut g, fused::entropy(&w));
                            }
                            Err(e) => g.err(&e),
                        }
                    }
                }
                out.push((id, g.finish()));

                let id = format!("{}/activations", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                for &n in [1usize, 7, 8, 9, 64, 200].iter() {
                    let x = small_vec(&mut r, n, <S as WideInt>::BITS - 2);
                    let gate = small_vec(&mut r, n, <S as WideInt>::BITS - 2);
                    put_slice(&mut g, &fused::silu_slice(&x));
                    put_slice(&mut g, &fused::sigmoid_mul_exact_slice(&x, &gate));
                }
                out.push((id, g.finish()));
            }

            /// Products, solves and decompositions of matrices near the
            /// identity (every result fits each format, Q2.30 included).
            fn matrices(out: &mut Vec<(String, String)>) {
                let id = format!("{}/matrix", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                let e_bits = F - 4;
                let half = X::one().raw().shr_bits(1);
                for n in 2..=6usize {
                    for _ in 0..3 {
                        // A = I/2 + E, S = I/2 + sym(E): |E_ij| < 1/16
                        let e: Vec<S> = (0..n * n).map(|_| bounded::<S>(&mut r, e_bits)).collect();
                        let a = FixedMatrix::from_fn(n, n, |i, j| X::from_raw(if i == j { half + e[i * n + j] } else { e[i * n + j] }));
                        let s = FixedMatrix::from_fn(n, n, |i, j| {
                            let (lo, hi) = if i <= j { (i, j) } else { (j, i) };
                            X::from_raw(if i == j { half + magnitude_of(e[i * n + i]) } else { e[lo * n + hi] })
                        });
                        let small = FixedMatrix::from_fn(n, n, |i, j| X::from_raw(e[i * n + j]));
                        let b = FixedVector::from_slice(&small_vec(&mut r, n, e_bits));

                        g.bytes(&(&a * &a).to_bytes());
                        g.bytes(&a.mul_vector(&b).to_bytes());
                        g.bytes(&derived::frobenius_norm(&a).raw().to_be_vec());

                        match decompose::lu_decompose(&a) {
                            Ok(lu) => {
                                g.bytes(&lu.l.to_bytes());
                                g.bytes(&lu.u.to_bytes());
                                for &p in &lu.perm {
                                    g.count(p);
                                }
                                g.count(lu.num_swaps);
                                put_vec(&mut g, lu.solve(&b));
                            }
                            Err(e) => g.err(&e),
                        }
                        put(&mut g, derived::determinant(&a));
                        put_mat(&mut g, derived::inverse(&a));
                        match decompose::qr_decompose(&a) {
                            Ok(qr) => {
                                g.bytes(&qr.q.to_bytes());
                                g.bytes(&qr.r.to_bytes());
                                put_vec(&mut g, qr.solve(&b));
                            }
                            Err(e) => g.err(&e),
                        }
                        match decompose::cholesky_decompose(&s) {
                            Ok(ch) => {
                                g.bytes(&ch.l.to_bytes());
                                put_vec(&mut g, ch.solve(&b));
                            }
                            Err(e) => g.err(&e),
                        }
                        match decompose::eigen_symmetric(&s) {
                            Ok(eig) => {
                                g.bytes(&eig.values.to_bytes());
                                g.bytes(&eig.vectors.to_bytes());
                            }
                            Err(e) => g.err(&e),
                        }
                        match decompose::svd_decompose(&a) {
                            Ok(svd) => {
                                g.bytes(&svd.u.to_bytes());
                                g.bytes(&svd.sigma.to_bytes());
                                g.bytes(&svd.vt.to_bytes());
                            }
                            Err(e) => g.err(&e),
                        }
                        match decompose::schur_decompose(&a) {
                            Ok(sch) => {
                                g.bytes(&sch.q.to_bytes());
                                g.bytes(&sch.t.to_bytes());
                            }
                            Err(e) => g.err(&e),
                        }
                        put_mat(&mut g, matrix_functions::matrix_exp(&small));
                        put_mat(&mut g, matrix_functions::matrix_sqrt(&s));
                    }
                }
                out.push((id, g.finish()));
            }

            /// Serialization (byte order), parsing and conversion.
            fn bytes(out: &mut Vec<(String, String)>) {
                let a = anchors();
                let id = format!("{}/bytes", $label);
                let mut r = Rng(seed(&id));
                let mut g = Group::new();
                let mut all = Vec::new();
                for _ in 0..SCALAR_CASES {
                    let x = X::from_raw(draw::<S>(&mut r, &a));
                    let tagged = x.to_bytes();
                    assert_eq!(X::from_bytes(&tagged).map(|v| v.raw()), Ok(x.raw()), "{} to_bytes round trip", $label);
                    let compact = x.to_compact_bytes();
                    assert_eq!(X::from_compact_bytes(&compact).map(|(v, _)| v.raw()), Ok(x.raw()), "{} compact round trip", $label);
                    g.bytes(&tagged);
                    g.bytes(&compact);
                    put_wide(&mut g, x.try_convert::<i32, 16>());
                    put_wide(&mut g, x.try_convert::<i128, 64>());
                    put_wide(&mut g, x.try_convert::<I512, 256>());
                    all.push(x);
                }
                let v = FixedVector::from_slice(&all);
                g.bytes(&v.to_bytes());
                g.bytes(&v.to_compact_bytes());
                for text in ["0", "1", "-1", "0.1", "-0.3", "1.5", "0.000001", "1e-3", "1.9999999999999999999999999", "0.333333333333333333333333333333333333333"] {
                    put(&mut g, X::try_from_str(text));
                }
                out.push((id, g.finish()));
            }

            fn put_wide<S2: Storage, const F2: u32>(g: &mut Group, r: Result<Fixed<S2, F2>, OverflowDetected>)
            where
                Fixed<S2, F2>: FixedNum<Storage = S2>,
            {
                match r {
                    Ok(v) => g.bytes(&v.raw().to_be_vec()),
                    Err(e) => g.err(&e),
                }
            }

            pub fn run(out: &mut Vec<(String, String)>) {
                scalars(out);
                vectors(out);
                activations(out);
                matrices(out);
                bytes(out);
                canonical::<X>(out, $label);
            }
        }
    };
}

/// The canonical evaluator under each explicit compute mode: literals routed
/// to the binary, decimal, symbolic and ternary domains, and chains of
/// transcendentals on them.
fn canonical<T: FascFormat + std::fmt::Debug>(out: &mut Vec<(String, String)>, label: &str) {
    let modes = [
        ("auto", ComputeMode::Auto, OutputMode::Auto),
        ("binary", ComputeMode::Binary, OutputMode::Auto),
        ("decimal", ComputeMode::Decimal, OutputMode::Auto),
        ("symbolic", ComputeMode::Symbolic, OutputMode::Auto),
        ("ternary", ComputeMode::Ternary, OutputMode::Auto),
        ("auto_to_binary", ComputeMode::Auto, OutputMode::Binary),
        ("auto_to_decimal", ComputeMode::Auto, OutputMode::Decimal),
    ];
    for (name, compute, output) in modes {
        let mode = GmathMode { compute, output };
        let p = |s: &str| gmath_parse_in::<T>(s, mode);
        let two = |a: &str, b: &str, f: &dyn Fn(LazyExpr<T>, LazyExpr<T>) -> LazyExpr<T>| Ok::<_, OverflowDetected>(f(p(a)?, p(b)?));
        let one = |a: &str, f: &dyn Fn(LazyExpr<T>) -> LazyExpr<T>| Ok::<_, OverflowDetected>(f(p(a)?));
        let exprs: Vec<Result<LazyExpr<T>, OverflowDetected>> = vec![
            two("0.1", "0.2", &|a, b| a + b),
            two("1", "3", &|a, b| a / b),
            two("1/3", "1/7", &|a, b| a + b),
            two("0.75", "-0.6", &|a, b| a * b),
            two("1.25", "0.5", &|a, b| a - b),
            one("0.5", &|a| a.exp()),
            one("1.75", &|a| a.ln()),
            one("1.5", &|a| a.sqrt()),
            one("0.5", &|a| a.sin()),
            one("0.25", &|a| a.cos()),
            one("0.3", &|a| a.tan()),
            one("0.7", &|a| a.atan()),
            one("0.4", &|a| a.asin()),
            one("0.4", &|a| a.acos()),
            one("0.2", &|a| a.sinh()),
            one("0.2", &|a| a.cosh()),
            one("0.9", &|a| a.tanh()),
            one("0.6", &|a| a.asinh()),
            one("1.5", &|a| a.acosh()),
            one("0.5", &|a| a.atanh()),
            two("1.25", "0.5", &|a, b| a.pow(b)),
            two("0.3", "0.4", &|a, b| a.atan2(b)),
            one("0.125", &|a| a.exp().ln()),
            two("0.5", "0.25", &|a, b| a.sin() * b.cos()),
            two("0.3", "0.1", &|a, b| (a.exp() - b.sqrt()).tanh()),
            // out of range at the small formats: the error is part of the answer
            one("12.5", &|a| a.exp()),
            one("-1", &|a| a.ln()),
        ];
        let id = format!("{label}/canonical_{name}");
        let mut g = Group::new();
        for e in exprs {
            match e.and_then(|e| evaluate_in(&e, mode)) {
                Ok(v) => g.text(&format!("{v:?}")),
                Err(e) => g.err(&e),
            }
        }
        out.push((id, g.finish()));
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
// The decimal domain.
// ---------------------------------------------------------------------------

fn decimal<const D: u8>(out: &mut Vec<(String, String)>)
where
    Dp<D>: DecimalTier,
{
    type Try<const D: u8> = Result<DecimalFixed<D>, OverflowDetected>;
    let scale = DecimalFixed::<D>::SCALE;
    let anchors: Vec<i128> = {
        let mut v = vec![0, i128::MAX, i128::MIN, scale, -scale, scale / 2, 2 * scale.min(i128::MAX / 2)];
        let mut p = 1i128;
        while let Some(n) = p.checked_mul(10) {
            v.push(p);
            v.push(-p);
            p = n;
        }
        v
    };
    let draw = |r: &mut Rng| -> DecimalFixed<D> {
        let raw = match r.below(3) {
            0 => {
                let m = (((r.next() as u128) << 64 | r.next() as u128) >> (1 + r.below(127))) as i128;
                if r.flip() { -m } else { m }
            }
            // within a few units of one, where most of the inverse functions turn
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
        DecimalFixed::<D>::from_raw(raw)
    };
    let mut run = |name: &str, f: &dyn Fn(DecimalFixed<D>, DecimalFixed<D>) -> Try<D>| {
        let id = format!("D{D}/{name}");
        let mut r = Rng(seed(&id));
        let mut g = Group::new();
        for _ in 0..SCALAR_CASES {
            let (x, y) = (draw(&mut r), draw(&mut r));
            match f(x, y) {
                Ok(v) => g.bytes(&v.raw_value().to_be_bytes()),
                Err(e) => g.err(&e),
            }
        }
        out.push((id, g.finish()));
    };
    run("add", &|x, y| x.try_add(y));
    run("sub", &|x, y| x.try_sub(y));
    run("mul", &|x, y| x.try_mul(y));
    run("div", &|x, y| x.try_div(y));
    run("exp", &|x, _| x.try_exp());
    run("ln", &|x, _| x.try_ln());
    run("sqrt", &|x, _| x.try_sqrt());
    run("sin", &|x, _| x.try_sin());
    run("cos", &|x, _| x.try_cos());
    run("tan", &|x, _| x.try_tan());
    run("atan", &|x, _| x.try_atan());
    run("asin", &|x, _| x.try_asin());
    run("acos", &|x, _| x.try_acos());
    run("sinh", &|x, _| x.try_sinh());
    run("cosh", &|x, _| x.try_cosh());
    run("tanh", &|x, _| x.try_tanh());
    run("asinh", &|x, _| x.try_asinh());
    run("acosh", &|x, _| x.try_acosh());
    run("atanh", &|x, _| x.try_atanh());
    run("atan2", &|x, y| x.try_atan2(y));
    run("powf", &|x, y| DecimalFixed::<D>::from_raw(x.raw_value().checked_abs().unwrap_or(i128::MAX)).try_powf(y));
    run("exp2", &|x, _| x.try_exp2());
    run("log10", &|x, _| x.try_log10());
}

// ---------------------------------------------------------------------------
// The certificate.
// ---------------------------------------------------------------------------

const TABLE: &str = include_str!("data/determinism_digests.tsv");

fn computed() -> Vec<(String, String)> {
    let mut out = Vec::new();
    q22_10::run(&mut out);
    q16_16::run(&mut out);
    q8_24::run(&mut out);
    q2_30::run(&mut out);
    q32_32::run(&mut out);
    q64_64::run(&mut out);
    q128_128::run(&mut out);
    q256_256::run(&mut out);
    decimal::<2>(&mut out);
    decimal::<9>(&mut out);
    decimal::<19>(&mut out);
    decimal::<30>(&mut out);
    out
}

#[test]
fn every_group_reproduces_the_committed_digest() {
    let got = computed();
    if std::env::var_os("GMATH_DETERMINISM_BLESS").is_some() {
        println!("BEGIN");
        for (id, digest) in &got {
            println!("{id}\t{digest}");
        }
        println!("END");
        return;
    }
    let want: Vec<(&str, &str)> = TABLE.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).filter_map(|l| l.split_once('\t')).collect();
    let mut wrong = Vec::new();
    for (id, digest) in &got {
        match want.iter().find(|(w, _)| w == id) {
            Some((_, d)) if d == digest => {}
            Some((_, d)) => wrong.push(format!("{id}: computed {digest}, table {d}")),
            None => wrong.push(format!("{id}: computed {digest}, not in the table")),
        }
    }
    for (id, _) in &want {
        if !got.iter().any(|(g, _)| g == id) {
            wrong.push(format!("{id}: in the table, not computed"));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} of {} groups differ from tests/data/determinism_digests.tsv on this build:\n{}",
        wrong.len(),
        got.len(),
        wrong.join("\n")
    );
}
