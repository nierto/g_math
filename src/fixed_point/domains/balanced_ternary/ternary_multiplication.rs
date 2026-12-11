//! Balanced Ternary Tier-Specific Multiplication Operations
//!
//! **MISSION**: Extracted multiplication free functions + UGOD multiply dispatch
//! **ARCHITECTURE**: Native multiply per tier with automatic overflow delegation
//! **PRECISION**: Pure ternary multiplication preserving fixed-point format
//! **INTEGRATION**: Called by UniversalTernaryFixed::multiply() and StackEvaluator

use super::ternary_types::{
    TernaryTier, TernaryTier1, TernaryTier2, TernaryTier3, TernaryTier4, TernaryTier5, TernaryTier6,
    TernaryValue, UniversalTernaryFixed,
    SCALE_TQ10_10, SCALE_TQ20_20, SCALE_TQ40_40, scale_tq160_160_i1024,
};
use crate::fixed_point::{I256, I512, I1024, I2048};
use crate::fixed_point::core_types::errors::OverflowDetected;

// ============================================================================
// TIER 1: TQ10.10 MULTIPLICATION (i32 storage)
// ============================================================================

/// TQ10.10 multiplication with overflow detection
///
/// **ALGORITHM**: Uses i64 intermediate for overflow prevention
/// **SCALING**: Divides by 3^8 to maintain fixed-point format
#[inline]
pub fn multiply_ternary_tq10_10(a: i32, b: i32) -> Result<i32, OverflowDetected> {
    let product = (a as i64) * (b as i64);
    // 0.5.0: nearest (was truncation). Scale 3^8 is odd, so no tie exists
    // (contract theorem) — a symmetric half-bump is total.
    let scale = SCALE_TQ10_10 as i64;
    let mut scaled = product / scale;
    let rem = product - scaled * scale;
    if (rem.unsigned_abs() << 1) > scale as u64 { scaled += rem.signum(); }

    if scaled >= i32::MIN as i64 && scaled <= i32::MAX as i64 {
        Ok(scaled as i32)
    } else {
        Err(OverflowDetected::TierOverflow)
    }
}

// ============================================================================
// TIER 2: TQ20.20 MULTIPLICATION (i64 storage)
// ============================================================================

/// TQ20.20 multiplication with overflow detection
///
/// **ALGORITHM**: Uses i128 intermediate for overflow prevention
/// **SCALING**: Divides by 3^16 to maintain fixed-point format
#[inline]
pub fn multiply_ternary_tq20_20(a: i64, b: i64) -> Result<i64, OverflowDetected> {
    let product = (a as i128) * (b as i128);
    // Nearest, tie-free (odd scale) — see Tier 1.
    let scale = SCALE_TQ20_20 as i128;
    let mut scaled = product / scale;
    let rem = product - scaled * scale;
    if (rem.unsigned_abs() << 1) > scale as u128 { scaled += rem.signum(); }

    if scaled >= i64::MIN as i128 && scaled <= i64::MAX as i128 {
        Ok(scaled as i64)
    } else {
        Err(OverflowDetected::TierOverflow)
    }
}

// ============================================================================
// TIER 3: TQ40.40 MULTIPLICATION (i128 storage)
// ============================================================================

/// TQ40.40 multiplication with overflow detection
///
/// **ALGORITHM**: Uses I256 intermediate for overflow prevention
/// **SCALING**: Divides by 3^32 to maintain fixed-point format
#[inline]
pub fn multiply_ternary_tq40_40(a: i128, b: i128) -> Result<i128, OverflowDetected> {
    // Extend to I256 for overflow-safe multiplication
    let a_extended = I256::from_i128(a);
    let b_extended = I256::from_i128(b);
    let product = a_extended * b_extended;

    // Scale down by 3^32 — nearest, tie-free (odd scale; 0.5.0 unification)
    let scale = I256::from_i128(SCALE_TQ40_40);
    let (mut scaled, rem) =
        crate::fixed_point::domains::binary_fixed::i256::divmod_i256_by_i256(product, scale);
    let rem_abs = if rem.is_negative() { -rem } else { rem };
    if rem_abs + rem_abs > scale {
        scaled = if rem.is_negative() { scaled - I256::from_i128(1) } else { scaled + I256::from_i128(1) };
    }

    // Check if result fits in i128
    if scaled.fits_in_i128() {
        Ok(scaled.as_i128())
    } else {
        Err(OverflowDetected::TierOverflow)
    }
}

// ============================================================================
// TIER 4: TQ80.80 MULTIPLICATION (I256 storage, NEVER FAILS)
// ============================================================================

/// TQ80.80 multiplication: the product divided by 3^80, rounded to the
/// nearest value (the scale is odd: no ties).
///
/// Panics when the result is outside the tier (through 0.7.8 it returned the
/// word's maximum or minimum, a silent wrong value); the fallible form is
/// [`multiply_ternary_tq80_80_checked`].
#[inline]
pub fn multiply_ternary_tq80_80(a: I256, b: I256) -> I256 {
    multiply_ternary_tq80_80_checked(a, b).expect("multiply_ternary_tq80_80: result exceeds the tier")
}

// ============================================================================
// TIER 4 CHECKED VARIANT (for promotion to Tier 5)
// ============================================================================

/// TQ80.80 multiplication with overflow detection (checked variant)
#[inline]
pub fn multiply_ternary_tq80_80_checked(a: I256, b: I256) -> Result<I256, OverflowDetected> {
    let a_extended = I512::from_i256(a);
    let b_extended = I512::from_i256(b);
    let product = a_extended * b_extended;
    let scale = compute_3_pow_80_i512();
    // Nearest, tie-free (odd scale) — matches the unchecked variant.
    let (mut scaled, rem) =
        crate::fixed_point::domains::binary_fixed::i512::divmod_i512_by_i512(product, scale);
    let rem_abs = if rem.is_negative() { -rem } else { rem };
    if rem_abs + rem_abs > scale {
        scaled = if rem.is_negative() { scaled - I512::from_i128(1) } else { scaled + I512::from_i128(1) };
    }

    if scaled.fits_in_i256() {
        Ok(scaled.as_i256())
    } else {
        Err(OverflowDetected::TierOverflow)
    }
}

// ============================================================================
// TIER 5: TQ160.160 MULTIPLICATION (I512 storage, checked)
// ============================================================================

/// TQ160.160 multiplication with overflow detection
///
/// **ALGORITHM**: Uses I1024 intermediate (I1024 has Div)
/// **SCALING**: Divides by 3^128 to maintain fixed-point format
#[inline]
pub fn multiply_ternary_tq160_160(a: I512, b: I512) -> Result<I512, OverflowDetected> {
    let a_extended = I1024::from_i512(a);
    let b_extended = I1024::from_i512(b);
    let product = a_extended * b_extended;
    let scale = scale_tq160_160_i1024();
    // Nearest, tie-free (odd scale; 0.5.0 unification).
    let mut scaled = product / scale;
    let rem = product % scale;
    let rem_neg = (rem.words[15] as i64) < 0;
    let rem_abs = if rem_neg { -rem } else { rem };
    if rem_abs + rem_abs > scale {
        scaled = if rem_neg { scaled - I1024::from_i128(1) } else { scaled + I1024::from_i128(1) };
    }

    if scaled.fits_in_i512() {
        Ok(scaled.as_i512())
    } else {
        Err(OverflowDetected::TierOverflow)
    }
}

// ============================================================================
// TIER 6: TQ320.320 MULTIPLICATION (I1024 storage, saturating — NEVER FAILS)
// ============================================================================

/// TQ320.320 multiplication: the product divided by 3^320, rounded to the
/// nearest value (the scale is odd: no ties).
///
/// Panics when the result is outside the tier (through 0.7.8 the high words
/// were dropped, a silent wrong value); the fallible form is
/// [`multiply_ternary_tq320_320_checked`].
#[inline]
pub fn multiply_ternary_tq320_320(a: I1024, b: I1024) -> I1024 {
    multiply_ternary_tq320_320_checked(a, b).expect("multiply_ternary_tq320_320: result exceeds the tier")
}

/// TQ320.320 multiplication with overflow detection: `Err(TierOverflow)` when
/// the rounded result is outside the tier.
///
/// The product is formed at 2048 bits and divided by 3^320 = (3^160)^2 in two
/// stages (a 2048-bit value by a 1024-bit divisor each).
#[inline]
pub fn multiply_ternary_tq320_320_checked(a: I1024, b: I1024) -> Result<I1024, OverflowDetected> {
    // mul_unsigned_to_i2048 is UNSIGNED word arithmetic by house convention — call
    // sites must sign-wrap (see stack_evaluator/compute.rs "MUST use signed
    // multiply" and decimal_compute.rs). This site did not: a negative
    // operand corrupted the product's high words (sign extension lost),
    // caught by tier6_integer_lattice_all_sign_combinations. Compute on
    // magnitudes, restore the sign at the end.
    let zero = I1024::zero();
    let negative = (a < zero) ^ (b < zero);
    let abs_a = if a < zero { -a } else { a };
    let abs_b = if b < zero { -b } else { b };
    let product = abs_a.mul_unsigned_to_i2048(abs_b);
    // Divide I2048 by 3^256 = (3^128)^2
    // Stage 1: product / 3^128 -> I2048 quotient (using i2048_div_by_i1024)
    let scale_128 = scale_tq160_160_i1024();
    let stage1 = i2048_div_by_i1024(product, scale_128);
    // Stage 2: stage1 / 3^128 -> I1024 quotient
    // stage1 is I2048 but should fit close to I1024 range now
    let stage2 = i2048_div_by_i1024(stage1, scale_128);
    // the quotient as a 1024-bit magnitude: beyond it the result is outside the tier
    if !stage2.fits_in_i1024() { return Err(OverflowDetected::TierOverflow); }
    let mut magnitude = stage2.as_i1024();
    // Nearest, tie-free (odd scale 3^256; 0.5.0 unification): compare the
    // true remainder product - q*3^256 against half the scale, all on
    // non-negative magnitudes.
    let s256 = scale_128 * scale_128; // 3^256 ≈ 2^406, exact in I1024
    let qs = magnitude.mul_unsigned_to_i2048(s256); // both non-negative — safe
    let rem = product - qs;
    let mut wide = I2048::from_i1024(magnitude);
    if rem + rem > I2048::from_i1024(s256) {
        wide = wide + I2048::from_i1024(I1024::from_i128(1));
    }
    // the signed result at 2048 bits, then the fit (which admits the minimum)
    let signed = if negative { -wide } else { wide };
    if !signed.fits_in_i1024() { return Err(OverflowDetected::TierOverflow); }
    magnitude = signed.as_i1024();
    Ok(magnitude)
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

/// Compute 3^80 as I512 for scaling (TQ80.80 tier-4 scale)
///
/// 3^80 = 147_808_829_414_345_923_316_083_210_206_383_297_601
/// Fits in i128 (max ~1.7x10^38), so construct via from_i128.
fn compute_3_pow_80_i512() -> I512 {
    // Precomputed: 3^80 = (3^40)^2 = 12_157_665_459_056_928_801^2
    I512::from_i128(147_808_829_414_345_923_316_083_210_206_383_297_601_i128)
}

/// Divide an I2048 value by an I1024 divisor.
///
/// **ALGORITHM**: Schoolbook long division. The dividend is 2048 bits and the
/// divisor is 1024 bits, so the quotient is at most 1024 bits (fits in I2048
/// for the intermediate result).
///
/// Since I2048 lacks a Div trait, we implement this using shift-and-subtract.
fn i2048_div_by_i1024(dividend: I2048, divisor: I1024) -> I2048 {
    // Handle signs manually
    let dividend_neg = {
        // Check sign: MSB of highest word
        let words = dividend_words(&dividend);
        (words[31] & 0x8000_0000_0000_0000) != 0
    };
    let divisor_neg = {
        let ds = divisor.as_i512();
        // If it fits in I512, check I512 sign. Otherwise check I1024 MSB.
        if divisor.fits_in_i512() {
            ds.is_negative()
        } else {
            // Check word[15] MSB for I1024
            let dw = i1024_words(&divisor);
            (dw[15] & 0x8000_0000_0000_0000) != 0
        }
    };

    let abs_dividend = if dividend_neg { -dividend } else { dividend };
    let abs_divisor = if divisor_neg { -divisor } else { divisor };

    // Convert divisor to I2048 for comparison
    let div_ext = I2048::from_i1024(abs_divisor);

    // Binary long division
    let mut quotient = I2048::zero();
    let mut remainder = I2048::zero();

    // Process 2048 bits from MSB to LSB
    for i in (0..2048).rev() {
        remainder = remainder << 1;
        // Set bit 0 of remainder from dividend bit i
        let word_idx = i / 64;
        let bit_idx = i % 64;
        let dw = dividend_words(&abs_dividend);
        if (dw[word_idx] >> bit_idx) & 1 == 1 {
            remainder = remainder + I2048::one();
        }

        // If remainder >= divisor, subtract and set quotient bit
        if remainder >= div_ext {
            remainder = remainder - div_ext;
            // Set bit i of quotient
            let qw = dividend_words_mut_via_rebuild(&quotient, word_idx, bit_idx);
            quotient = qw;
        }
    }

    // Apply sign
    let result_neg = dividend_neg != divisor_neg;
    if result_neg { -quotient } else { quotient }
}

/// Extract the raw words from an I2048 for bit-level access
fn dividend_words(val: &I2048) -> [u64; 32] {
    val.words
}

/// Extract the raw words from an I1024
fn i1024_words(val: &I1024) -> [u64; 16] {
    val.words
}

/// Set a single bit in an I2048 quotient (rebuild from words)
fn dividend_words_mut_via_rebuild(val: &I2048, word_idx: usize, bit_idx: usize) -> I2048 {
    let mut words = val.words;
    words[word_idx] |= 1u64 << bit_idx;
    I2048::from_words(words)
}

// ============================================================================
// UGOD MULTIPLY DISPATCH (UniversalTernaryFixed::multiply)
// ============================================================================

impl UniversalTernaryFixed {
    /// Multiplication with automatic tier alignment and UGOD overflow promotion
    pub fn multiply(&self, other: &Self) -> Result<Self, OverflowDetected> {
        let (aligned_self, aligned_other) = self.align_to_common_tier(other);

        match (&aligned_self.value, &aligned_other.value) {
            (TernaryValue::Tier1(a), TernaryValue::Tier1(b)) => {
                match multiply_ternary_tq10_10(a.raw(), b.raw()) {
                    Ok(result) => Ok(Self { value: TernaryValue::Tier1(TernaryTier1::from_raw(result)), current_tier: TernaryTier::Tier1 }),
                    Err(_) => {
                        let p_self = aligned_self.promote_to_tier2()?;
                        let p_other = aligned_other.promote_to_tier2()?;
                        p_self.multiply(&p_other)
                    }
                }
            }
            (TernaryValue::Tier2(a), TernaryValue::Tier2(b)) => {
                match multiply_ternary_tq20_20(a.raw(), b.raw()) {
                    Ok(result) => Ok(Self { value: TernaryValue::Tier2(TernaryTier2::from_raw(result)), current_tier: TernaryTier::Tier2 }),
                    Err(_) => {
                        let p_self = aligned_self.promote_to_tier3()?;
                        let p_other = aligned_other.promote_to_tier3()?;
                        p_self.multiply(&p_other)
                    }
                }
            }
            (TernaryValue::Tier3(a), TernaryValue::Tier3(b)) => {
                match multiply_ternary_tq40_40(a.raw(), b.raw()) {
                    Ok(result) => Ok(Self { value: TernaryValue::Tier3(TernaryTier3::from_raw(result)), current_tier: TernaryTier::Tier3 }),
                    Err(_) => {
                        let p_self = aligned_self.promote_to_tier4();
                        let p_other = aligned_other.promote_to_tier4();
                        p_self.multiply(&p_other)
                    }
                }
            }
            (TernaryValue::Tier4(a), TernaryValue::Tier4(b)) => {
                match multiply_ternary_tq80_80_checked(a.raw().clone(), b.raw().clone()) {
                    Ok(result) => Ok(Self { value: TernaryValue::Tier4(TernaryTier4::from_raw(result)), current_tier: TernaryTier::Tier4 }),
                    Err(_) => {
                        let p_self = aligned_self.promote_to_tier5();
                        let p_other = aligned_other.promote_to_tier5();
                        p_self.multiply(&p_other)
                    }
                }
            }
            (TernaryValue::Tier5(a), TernaryValue::Tier5(b)) => {
                match multiply_ternary_tq160_160(a.raw().clone(), b.raw().clone()) {
                    Ok(result) => Ok(Self { value: TernaryValue::Tier5(TernaryTier5::from_raw(result)), current_tier: TernaryTier::Tier5 }),
                    Err(_) => {
                        let p_self = aligned_self.promote_to_tier6();
                        let p_other = aligned_other.promote_to_tier6();
                        p_self.multiply(&p_other)
                    }
                }
            }
            (TernaryValue::Tier6(a), TernaryValue::Tier6(b)) => {
                // the top of the ladder: a product beyond it is an error (it was a
                // wrapped value), which the canonical evaluator answers exactly
                let result = multiply_ternary_tq320_320_checked(a.raw().clone(), b.raw().clone())?;
                Ok(Self { value: TernaryValue::Tier6(TernaryTier6::from_raw(result)), current_tier: TernaryTier::Tier6 })
            }
            _ => unreachable!("align_to_common_tier should ensure matching tiers")
        }
    }
}
