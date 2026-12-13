//! Cases the sampled gate (`verify/check_fixed_samples.py`, mpmath) found
//! wrong in 0.7.8, pinned with their mpmath references:
//!
//! - `asin` / `acos` panicked near |x| = 1 on formats with few integer bits
//!   (the quotient x / sqrt(1 - x^2) left the compute word);
//! - `asinh` of the word's minimum was reported as an overflow;
//! - `tanh` near the argument where it reaches 1 was up to 2 units above 1;
//! - `exp`, `sinh`, `cosh` and `tanh` at |x| >= 2^127 on Q128.128 and
//!   Q256.256 read a wrapped integer part (`exp(2^127)` was 0);
//! - `pow` reported an overflow where the result rounds to 0, and on formats
//!   whose compute word cannot hold `ln x` returned a wrong value.
//!
//! Arguments and results are raw storage words, two's complement,
//! big-endian hex. No floating point.

use g_math::fixed_point::{Fixed, Storage, I256, I512};

fn word<S: Storage>(hex: &str) -> S {
    let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex")).collect();
    assert_eq!(bytes.len(), S::BYTES, "{hex}");
    S::from_be_slice(&bytes)
}

fn show<S: Storage, const F: u32>(r: Result<Fixed<S, F>, g_math::fixed_point::OverflowDetected>) -> String {
    match r {
        Ok(v) => format!("ok:{}", v.raw().to_be_vec().iter().map(|b| format!("{b:02x}")).collect::<String>()),
        Err(e) => format!("err:{e:?}"),
    }
}

macro_rules! unary {
    ($S:ty, $F:literal, $f:ident, $x:literal, $want:literal) => {{
        let x = Fixed::<$S, $F>::from_raw(word::<$S>($x));
        assert_eq!(show(x.$f()), $want, "{} at F = {} of {}", stringify!($f), $F, $x);
    }};
}

macro_rules! binary {
    ($S:ty, $F:literal, $f:ident, $x:literal, $y:literal, $want:literal) => {{
        let x = Fixed::<$S, $F>::from_raw(word::<$S>($x));
        let y = Fixed::<$S, $F>::from_raw(word::<$S>($y));
        assert_eq!(show(x.$f(y)), $want, "{} at F = {} of {}, {}", stringify!($f), $F, $x, $y);
    }};
}

#[test]
fn asin_acos_near_one_on_few_integer_bits() {
    unary!(i32, 30, try_asin, "3ffffffd", "ok:6486b3c8");
    unary!(i32, 30, try_asin, "c0496b5d", "ok:a187b812");
    unary!(i32, 30, try_acos, "c0000002", "err:TierOverflow");
    unary!(i32, 30, try_acos, "3fffffff", "ok:0000b505");
    unary!(i32, 28, try_asin, "0fffffff", "ok:1921a0d2");
    unary!(i64, 62, try_acos, "3ffffffffffffffd", "ok:000000013988e141");
    unary!(i64, 62, try_asin, "c000000000000005", "ok:9b7812b084112293");
}

#[test]
fn asinh_of_the_minimum() {
    unary!(i32, 10, try_asinh, "80000000", "ok:ffffc301");
    unary!(i32, 16, try_asinh, "80000000", "ok:fff4e8df");
    unary!(i32, 30, try_asinh, "80000000", "ok:a39b79f4");
    unary!(i64, 32, try_asinh, "8000000000000000", "ok:ffffffe9d1bd0106");
    unary!(i128, 64, try_asinh, "80000000000000000000000000000000", "ok:ffffffffffffffd3a37a020b8c21950e");
    unary!(I256, 128, try_asinh, "8000000000000000000000000000000000000000000000000000000000000000", "ok:ffffffffffffffffffffffffffffffa746f4041718432a1b0e2633fe0684a860");
    unary!(I512, 256, try_asinh, "80000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "ok:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff4e8de8082e308654361c4c67fc0d0950bf0cbcd98d6749d275f2e8a4745505d418");
}

#[test]
fn tanh_where_it_reaches_one() {
    unary!(i128, 64, try_tanh, "000000000000002c5c85fdf473de6af2", "ok:00000000000000010000000000000000");
    unary!(i128, 64, try_tanh, "000000000000002c5c85fdf473de6b15", "ok:00000000000000010000000000000000");
    unary!(i128, 64, try_tanh, "ffffffffffffffd3a37a020b8c21950b", "ok:ffffffffffffffff0000000000000000");
    unary!(I256, 128, try_tanh, "4000000000000000000000000000000000000000000000000000000000000000", "ok:0000000000000000000000000000000100000000000000000000000000000000");
    unary!(I512, 256, try_tanh, "00000000000000000000000000000000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "ok:00000000000000000000000000000000000000000000000000000000000000010000000000000000000000000000000000000000000000000000000000000000");
    unary!(I512, 256, try_tanh, "ffffffffffffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "ok:ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff0000000000000000000000000000000000000000000000000000000000000000");
}

#[test]
fn exp_family_beyond_2_pow_127() {
    unary!(I512, 256, try_exp, "00000000000000000000000000000000800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "err:TierOverflow");
    unary!(I512, 256, try_exp, "ffffffffffffffffffffffffffffffff800000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "ok:00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
    unary!(I512, 256, try_exp, "ffffffffffffffffffffffffffffffff000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "ok:00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000");
    unary!(I512, 256, try_exp, "00000000000001000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "err:TierOverflow");
    unary!(I256, 128, try_sinh, "8000000000000000000000000000000000000000000000000000000000000000", "err:TierOverflow");
    unary!(I256, 128, try_cosh, "8000000000000000000000000000000000000000000000000000000000000000", "err:TierOverflow");
    unary!(I512, 256, try_sinh, "fffffffffffffffffffffffffffffffc000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "err:TierOverflow");
    unary!(I512, 256, try_cosh, "00000000000000000000000000000001000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000", "err:TierOverflow");
}

#[test]
fn pow_underflow_and_logarithms_beyond_the_compute_word() {
    binary!(i32, 16, try_pow, "00000010", "1ac1ecff", "ok:00000000");
    binary!(i32, 10, try_pow, "0064478f", "dffffffe", "ok:00000000");
    binary!(i32, 30, try_pow, "000001ff", "fffffe84", "ok:4000159c");
    binary!(i32, 30, try_pow, "00000082", "ffffc26a", "ok:4003d4fd");
    binary!(i32, 30, try_pow, "000002c6", "fca4adef", "err:TierOverflow");
    binary!(i32, 30, try_pow, "00000006", "004add86", "ok:3aad6005");
    binary!(i64, 32, try_pow, "0000000000000036", "7fffffffffffffd8", "ok:0000000000000000");
}

/// The compute tier of Q32.32 for `exp` just below -40: the Q64.64 engine's
/// cut-off returned 0 where e^x is still up to 78 compute units, which is
/// outside the 68-unit margin the rounding step assumes (found by a fresh CI
/// seed: x raw 0xffffffd7ed882aaa, 72.9 units). The stored result was right
/// either way (it is 0); the margin now holds.
#[test]
fn q32_32_exp_below_minus_forty_stays_within_its_margin() {
    use g_math::fixed_point::{Fixed, FixedNum};
    type X = Fixed<i64, 32>;
    // e^(raw / 2^32) 2^64, by mpmath at 200 bits, rounded to the nearest unit
    let cases: [(i64, i128); 5] = [
        (0xffffffd7ed882aaau64 as i64, 73),
        (-40 * (1i64 << 32) - 1, 78),
        (-41 * (1i64 << 32), 29),
        (-44 * (1i64 << 32), 1),
        (-43 * (1i64 << 32) - (1i64 << 31), 2),
    ];
    for (raw, want) in cases {
        let got = <X as FixedNum>::direct_exp((raw as i128) << 32);
        assert!((got - want).abs() <= 2, "exp at raw {raw:#x}: compute value {got}, expected about {want}");
        assert_eq!(X::from_raw(raw).exp().raw(), 0, "the stored result at raw {raw:#x}");
    }
    // at and above -40 the Q64.64 engine answers as before
    assert!((<X as FixedNum>::direct_exp(-(40i128 << 64)) - 78).abs() <= 2);
}
