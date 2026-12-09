//! `pow` and `try_pow` on a zero or negative base.
//!
//! Through 0.7.8 such a base went to the logarithm engine, whose sentinel
//! flowed on: `try_pow` reported a domain error for all of them, and the
//! infallible `pow` returned 0, 1 or a wrong value without an error
//! (`(-2)^3` was 0). Since 0.7.9:
//!
//! - `x^0 = 1` for every `x`, zero included;
//! - `0^y = 0` for `y > 0`, `DivisionByZero` for `y < 0`;
//! - a negative base with an integer exponent is the exact power, rounded
//!   to nearest with ties toward +infinity;
//! - a negative base with any other exponent is a `DomainError`;
//! - `pow` panics exactly where `try_pow` returns an error.
//!
//! Expected values are exact rationals worked out here by hand; the
//! differential gate checks thousands more against `fractions.Fraction`
//! (`verify/check_differential_dump.py`). Raw words are storage integers.

use g_math::fixed_point::{Fixed, OverflowDetected, I256};

type Q16 = Fixed<i32, 16>;
type Q10 = Fixed<i32, 10>;
type Q30 = Fixed<i32, 30>;
type Q64 = Fixed<i128, 64>;

fn q16(n: i32) -> Q16 { Q16::from_int(n) }

#[test]
fn anything_to_the_power_zero_is_one() {
    for x in [0, -3 << 16, i32::MIN, -1, 1 << 16] {
        assert_eq!(Q16::from_raw(x).try_pow(Q16::ZERO), Ok(Q16::one()), "{x}");
        assert_eq!(Q16::from_raw(x).pow(Q16::ZERO), Q16::one(), "{x}");
    }
}

#[test]
fn zero_to_a_power() {
    let (half_up, minus_one) = (Q16::from_raw(5 << 15), q16(-1));
    assert_eq!(Q16::ZERO.try_pow(half_up), Ok(Q16::ZERO));
    assert_eq!(Q16::ZERO.pow(q16(7)), Q16::ZERO);
    assert_eq!(Q16::ZERO.try_pow(minus_one), Err(OverflowDetected::DivisionByZero));
}

#[test]
fn integer_powers_of_a_negative_base_are_exact() {
    assert_eq!(q16(-2).try_pow(q16(3)), Ok(q16(-8)));
    assert_eq!(q16(-2).pow(q16(2)), q16(4));
    assert_eq!(q16(-2).pow(q16(-1)).raw(), -(1 << 15));           // -0.5
    assert_eq!(Q16::from_raw(-(1 << 15)).pow(q16(2)).raw(), 1 << 14); // (-0.5)^2 = 0.25
    assert_eq!(q16(-3).pow(q16(5)), q16(-243));
    assert_eq!(Q64::from_int(-3).pow(Q64::from_int(5)), Q64::from_int(-243));
    assert_eq!(Fixed::<I256, 128>::from_int(-2).pow(Fixed::<I256, 128>::from_int(10)), Fixed::<I256, 128>::from_int(1024));
    // (-3)^-1 = -0.3333..., -21845.33 units at Q16.16
    assert_eq!(q16(-3).pow(q16(-1)).raw(), -21845);
    assert_eq!(q16(-200).try_pow(q16(3)), Err(OverflowDetected::TierOverflow));
}

#[test]
fn a_negative_result_half_way_rounds_toward_plus_infinity() {
    // (-0.5)^11 = -2^-11, half a unit below zero at Q22.10: nearest, ties up, is 0;
    // (+0.5)^11 = +2^-11 rounds up to one unit
    let (half, eleven) = (Q10::from_raw(1 << 9), Q10::from_int(11));
    assert_eq!(Q10::from_raw(-(1 << 9)).pow(eleven).raw(), 0);
    assert_eq!(half.pow(eleven).raw(), 1);
    // (-2)^-11 and (-2048)^-1 are the same value
    assert_eq!(Q10::from_int(-2).pow(Q10::from_int(-11)).raw(), 0);
    assert_eq!(Q10::from_int(-2048).pow(Q10::from_int(-1)).raw(), 0);
    // one bit further from the tie: (-0.5)^9 = -2^-9, exactly -2 units
    assert_eq!(Q10::from_raw(-(1 << 9)).pow(Q10::from_int(9)).raw(), -2);
}

#[test]
fn the_words_minimum_as_a_base() {
    // -32768 at Q16.16
    let min = Q16::from_raw(i32::MIN);
    assert_eq!(min.try_pow(q16(1)), Ok(min));
    assert_eq!(min.try_pow(q16(2)), Err(OverflowDetected::TierOverflow));
    assert_eq!(min.pow(q16(-1)).raw(), -2);                 // -2^-15
    assert_eq!(min.pow(q16(-2)).raw(), 0);                  // 2^-30
    // -2 at Q2.30
    let min = Q30::from_raw(i32::MIN);
    // (Q2.30 holds only the integers -2..1, so -1 is the one negative integer exponent)
    assert_eq!(min.pow(Q30::from_raw(-(1 << 30))).raw(), -(1 << 29)); // (-2)^-1 = -0.5
}

#[test]
fn a_negative_base_with_a_fractional_exponent_is_a_domain_error() {
    let x = Q16::from_raw(-(3 << 15));                      // -1.5
    assert_eq!(x.try_pow(Q16::from_raw(1 << 15)), Err(OverflowDetected::DomainError));
    assert_eq!(x.try_pow(Q16::from_raw(1)), Err(OverflowDetected::DomainError));
}

#[test]
#[should_panic(expected = "Fixed::pow")]
fn the_infallible_form_panics_where_the_fallible_one_errs() {
    let _ = Q16::from_raw(-(3 << 15)).pow(Q16::from_raw(1 << 15));
}
