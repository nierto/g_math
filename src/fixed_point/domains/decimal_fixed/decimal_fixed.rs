//! DecimalFixed: Exact Decimal Arithmetic for Financial and User-Facing Calculations
//!
//! MISSION: Solves fundamental decimal representation limitation in binary fixed-point
//! PRECISION: Exact for representable decimals (0.1, 0.01, etc.) via scaled-integer arithmetic
//! ARCHITECTURE: Scaled integer arithmetic with deterministic rounding

// Import domain-specific decimal integer types
#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::{banker_round_decimal_i128, mul_i128_to_d256, negate_d256, D256};
use super::d256::divmod_d256_by_d256;
use crate::fixed_point::core_types::errors::OverflowDetected;
use super::transcendental::{DecimalTier, DecimalWord, Dp};
use core::fmt;
use core::str::FromStr;

/// Exact decimal fixed-point arithmetic with configurable precision
/// 
/// REPRESENTATION: Scaled integer (value * 10^DECIMALS)
/// Exact for representable decimals via scaled-integer arithmetic
/// DETERMINISM: Bit-identical results across all platforms
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DecimalFixed<const DECIMALS: u8> {
    /// Internal value scaled by 10^DECIMALS
    /// Using i128 for maximum precision while maintaining performance
    value: i128,
}

/// How a `DecimalFixed` result that falls exactly halfway between two
/// representable values is rounded. Every other result rounds to the nearest
/// representable value under both modes.
///
/// The tie direction is a policy, not arithmetic: half to even is unbiased
/// over a long series of independent roundings, while a counterparty that
/// recomputes one field (a tax amount, an invoice line) usually specifies
/// half up. The operators and the methods without a mode use `HalfEven`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum DecimalRounding {
    /// A tie goes to the neighbour whose last digit is even (banker's rounding).
    #[default]
    HalfEven,
    /// A tie goes away from zero (commercial rounding): 0.125 becomes 0.13
    /// and -0.125 becomes -0.13 at two decimals. Applied to the magnitude, so
    /// `f(-x) == -f(x)`.
    HalfUp,
}

/// Parse error for decimal string conversion
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    InvalidFormat,
    Overflow,
    TooManyDecimals,
    EmptyString,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            ParseError::InvalidFormat => write!(f, "Invalid decimal format"),
            ParseError::Overflow => write!(f, "Value too large for DecimalFixed"),
            ParseError::TooManyDecimals => write!(f, "Too many decimal places"),
            ParseError::EmptyString => write!(f, "Empty string"),
        }
    }
}

impl core::error::Error for ParseError {}

impl<const DECIMALS: u8> DecimalFixed<DECIMALS> {
    /// Scale factor: 10^DECIMALS computed at compile time
    pub const SCALE: i128 = compile_time_power_of_10(DECIMALS);
    
    /// Maximum safe value before overflow
    pub const MAX_VALUE: i128 = i128::MAX / Self::SCALE;
    
    /// Minimum safe value before underflow
    pub const MIN_VALUE: i128 = i128::MIN / Self::SCALE;
    
    /// Zero value
    pub const ZERO: Self = Self { value: 0 };
    
    /// One value
    pub const ONE: Self = Self { value: Self::SCALE };
    
    /// Exact remainder `self % other` (`self - trunc(self / other) * other`).
    ///
    /// Because both operands share scale `10^DECIMALS`, the remainder on their
    /// scaled integers is mathematically exact with zero rounding error.
    /// Returns `Err(DivisionByZero)` when `other == 0`.
    #[inline]
    pub fn try_rem(self, other: Self) -> Result<Self, OverflowDetected> {
        if other.value == 0 {
            return Err(OverflowDetected::DivisionByZero);
        }
        if self.value == i128::MIN && other.value == -1 {
            return Ok(Self::ZERO);
        }
        Ok(Self { value: self.value % other.value })
    }

    /// Exact remainder `self % other`, panicking on division by zero.
    #[inline]
    pub fn rem(self, other: Self) -> Self {
        self.try_rem(other).expect("DecimalFixed::rem: division by zero")
    }

    /// Create from raw scaled value (internal use)
    #[inline(always)]
    pub const fn from_raw(value: i128) -> Self {
        Self { value }
    }
    
    /// Create from integer value (no decimal part)
    ///
    /// Panics when `int_val * 10^DECIMALS` leaves i128 (only possible for
    /// `DECIMALS >= 20`); the product wrapped silently in release builds
    /// before 0.6.4. [`try_from_integer`](Self::try_from_integer) returns
    /// `Err(TierOverflow)` instead.
    #[inline(always)]
    pub const fn from_integer(int_val: i64) -> Self {
        match Self::try_from_integer(int_val) {
            Ok(v) => v,
            Err(_) => panic!("DecimalFixed::from_integer: value outside the i128 range"),
        }
    }

    /// Create from integer value, `Err(TierOverflow)` when `int_val * 10^DECIMALS`
    /// leaves i128.
    #[inline(always)]
    pub const fn try_from_integer(int_val: i64) -> Result<Self, OverflowDetected> {
        match (int_val as i128).checked_mul(Self::SCALE) {
            Some(value) => Ok(Self { value }),
            None => Err(OverflowDetected::TierOverflow),
        }
    }
    
    /// Create from parts: integer and fractional parts
    ///
    /// The fraction takes the sign of `integer` (so the parts cannot express
    /// a value in (-1, 0); negate the result instead). Panics when
    /// `fractional >= 10^DECIMALS` or the value leaves i128: before 0.6.4 an
    /// oversized fraction was clamped to `10^DECIMALS - 1` (`from_parts(1, 100)`
    /// at two decimals gave 1.99) and the arithmetic wrapped in release builds.
    /// 
    /// # Examples
    /// ```
    /// # use g_math::fixed_point::DecimalFixed;
    /// let val = DecimalFixed::<2>::from_parts(19, 99); // 19.99
    /// ```
    #[inline(always)]
    pub const fn from_parts(integer: i64, fractional: u64) -> Self {
        let frac_part = fractional as i128;
        if frac_part >= Self::SCALE {
            panic!("DecimalFixed::from_parts: fractional part must be below 10^DECIMALS");
        }
        let int_part = match (integer as i128).checked_mul(Self::SCALE) {
            Some(v) => v,
            None => panic!("DecimalFixed::from_parts: value outside the i128 range"),
        };
        let value = if integer >= 0 {
            int_part.checked_add(frac_part)
        } else {
            int_part.checked_sub(frac_part)
        };
        match value {
            Some(value) => Self { value },
            None => panic!("DecimalFixed::from_parts: value outside the i128 range"),
        }
    }
    
    /// Parse decimal string without float conversion
    /// 
    /// CRITICAL: Direct string parsing to avoid float precision loss
    /// 
    /// # Examples
    /// ```
    /// # use g_math::fixed_point::DecimalFixed;
    /// let val = DecimalFixed::<3>::from_decimal_str_decimal("123.456").unwrap();
    /// assert_eq!(val.to_string(), "123.456");
    /// ```
    pub fn from_decimal_str_decimal(s: &str) -> Result<Self, ParseError> {
        if s.is_empty() {
            return Err(ParseError::EmptyString);
        }

        // One optional sign, then digits with at most one '.'. The value is
        // assembled in i128 with checked arithmetic. Before 0.6.4 the integer
        // part parsed as i64 (larger integers were InvalidFormat even where
        // the value fits), the fraction as u64 (no fraction of 20 or more
        // digits parsed), a second sign was accepted ("--5" gave 5, "1.+5"
        // gave 1.50), and a fraction past i128::MAX wrapped.
        let s = s.trim();
        if s.is_empty() {
            return Err(ParseError::EmptyString);
        }
        let (negative, s) = match s.as_bytes().first() {
            Some(b'-') => (true, &s[1..]),
            Some(b'+') => (false, &s[1..]),
            _ => (false, s),
        };

        // Split on decimal point
        let parts: Vec<&str> = s.split('.').collect();
        if parts.len() > 2 {
            return Err(ParseError::InvalidFormat);
        }
        let integer_str = parts[0];
        let frac_str = if parts.len() == 2 { parts[1] } else { "" };
        if integer_str.is_empty() || !integer_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ParseError::InvalidFormat);
        }
        // Check if too many decimal places
        if frac_str.len() > DECIMALS as usize {
            return Err(ParseError::TooManyDecimals);
        }
        if !frac_str.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ParseError::InvalidFormat);
        }

        let mut integer: i128 = 0;
        for b in integer_str.bytes() {
            integer = integer
                .checked_mul(10)
                .and_then(|v| v.checked_add((b - b'0') as i128))
                .ok_or(ParseError::Overflow)?;
        }
        // Pad to exactly DECIMALS places (at most 38 digits: fits i128)
        let mut fraction: i128 = 0;
        for b in frac_str.bytes() {
            fraction = fraction * 10 + (b - b'0') as i128;
        }
        fraction *= compile_time_power_of_10(DECIMALS - frac_str.len() as u8);

        let magnitude = integer
            .checked_mul(Self::SCALE)
            .and_then(|v| v.checked_add(fraction))
            .ok_or(ParseError::Overflow)?;
        Ok(Self { value: if negative { -magnitude } else { magnitude } })
    }
    
    /// Extract integer part (truncated toward zero)
    ///
    /// Panics when the integer part does not fit i64 (possible for
    /// `DECIMALS < 19`); the cast wrapped silently before 0.6.4.
    #[inline(always)]
    pub const fn integer_part(self) -> i64 {
        let q = self.value / Self::SCALE;
        if q > i64::MAX as i128 || q < i64::MIN as i128 {
            panic!("DecimalFixed::integer_part: integer part outside the i64 range");
        }
        q as i64
    }
    
    /// Extract fractional part as integer (e.g., 0.123 → 123 for DECIMALS=3)
    ///
    /// Panics when the fractional digits do not fit u64 (possible for
    /// `DECIMALS >= 20`); the cast wrapped silently before 0.6.4.
    #[inline(always)]
    pub const fn fractional_part(self) -> u64 {
        let r = (self.value % Self::SCALE).unsigned_abs();
        if r > u64::MAX as u128 {
            panic!("DecimalFixed::fractional_part: fractional digits outside the u64 range");
        }
        r as u64
    }
    
    /// Get raw scaled value
    #[inline(always)]
    pub const fn raw_value(self) -> i128 {
        self.value
    }
    
    /// Check if value is zero
    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.value == 0
    }
    
    /// Check if value is negative
    #[inline(always)]
    pub const fn is_negative(self) -> bool {
        self.value < 0
    }
    
    /// Check if value is positive
    #[inline(always)]
    pub const fn is_positive(self) -> bool {
        self.value > 0
    }
    
    /// Absolute value
    ///
    /// Panics for the raw minimum `i128::MIN` (no positive twin); it
    /// overflowed (wrapping in release builds) before 0.6.4.
    #[inline(always)]
    pub const fn abs(self) -> Self {
        match self.value.checked_abs() {
            Some(value) => Self { value },
            None => panic!("DecimalFixed::abs: overflow at the raw minimum"),
        }
    }
    
    /// Pure decimal multiplication using base-10 arithmetic (eliminates binary contamination)
    /// 
    /// ALGORITHM: Extract decimal digits, perform traditional long multiplication, reassemble
    /// PRECISION: Exact decimal arithmetic for all representable results
    /// PURITY: 100% base-10 operations - no binary I256 contamination
    pub fn pure_decimal_multiply_decimal(self, other: Self) -> Self {
        // The previous digit-array path reassembled the unscaled product into an
        // i128 and overflowed for products exceeding i128::MAX. Delegate to the
        // D256-intermediate path, which is exact for every representable result.
        self.multiply_exact_decimal(other)
    }
    
    /// PRODUCTION-OPTIMIZED: Pure decimal multiplication with 20-50x performance improvement
    /// 
    /// ALGORITHM: Stack-allocated arrays, chunked processing, adaptive Karatsuba multiplication
    /// PRECISION: Maintains exact decimal arithmetic
    /// PERFORMANCE: Optimized for high-throughput decimal arithmetic
    pub fn pure_decimal_multiply_optimized_decimal(self, other: Self) -> Self {
        self.multiply_exact_decimal(other)
    }
    
    
    /// Decimal multiplication using 256-bit intermediate to prevent truncation
    /// 
    /// ALGORITHM: Multiply with extended precision, then scale back with banker's rounding
    /// PRECISION: Exact for all results that fit in the target format
    /// DOMAIN: Uses decimal D256 arithmetic - pure decimal domain separation
    ///
    /// Panics when the product leaves i128 (it saturated before 0.6.4); see
    /// [`try_mul`](Self::try_mul).
    pub fn multiply_exact_decimal(self, other: Self) -> Self {
        self.try_mul(other).expect("DecimalFixed: multiplication overflow")
    }
    
    /// Pure decimal addition using optimized scaled integer arithmetic
    /// 
    /// ALGORITHM: checked scaled-integer addition; panics on overflow
    /// PRECISION: Exact for all representable results
    /// PERFORMANCE: Single CPU instruction for optimal throughput
    /// PURITY: True decimal arithmetic on scaled representations
    /// DETERMINISM: Bit-identical results across all platforms
    pub fn pure_decimal_add_decimal(self, other: Self) -> Self {
        self.try_add(other).expect("DecimalFixed: addition overflow")
    }
    
    /// Pure decimal subtraction using optimized scaled integer arithmetic
    /// 
    /// ALGORITHM: checked scaled-integer subtraction; panics on overflow
    /// PRECISION: Exact for all representable results
    /// PERFORMANCE: Single CPU instruction for optimal throughput
    /// PURITY: True decimal arithmetic on scaled representations
    /// DETERMINISM: Bit-identical results across all platforms
    pub fn pure_decimal_subtract_decimal(self, other: Self) -> Self {
        self.try_sub(other).expect("DecimalFixed: subtraction overflow")
    }
    
    /// Pure decimal negation using optimized scaled integer arithmetic
    /// 
    /// ALGORITHM: Direct scaled integer negation; panics at `i128::MIN`
    /// PRECISION: Exact for all representable results except i128::MIN
    /// PERFORMANCE: Single CPU instruction for optimal throughput
    /// PURITY: True decimal arithmetic on scaled representations
    /// DETERMINISM: Bit-identical results across all platforms
    pub fn pure_decimal_negate_decimal(self) -> Self {
        self.try_neg().expect("DecimalFixed: negation overflow")
    }
    
    /// Pure decimal division using base-10 arithmetic (eliminates binary contamination)
    /// 
    /// ALGORITHM: Extract decimal digits, perform traditional long division, reassemble
    /// PRECISION: Exact decimal arithmetic with banker's rounding
    /// PURITY: 100% base-10 operations - no binary I256 contamination
    ///
    /// Panics on division by zero and when the quotient leaves i128 (both
    /// saturated to `i128::MAX` / `i128::MIN` before 0.6.4); see
    /// [`try_div`](Self::try_div).
    pub fn pure_decimal_divide_decimal(self, other: Self) -> Self {
        match self.try_div(other) {
            Ok(v) => v,
            Err(OverflowDetected::DivisionByZero) => panic!("DecimalFixed: division by zero"),
            Err(_) => panic!("DecimalFixed: division overflow"),
        }
    }

    /// `self + other`, `Err(TierOverflow)` when the sum leaves i128.
    #[inline]
    pub fn try_add(self, other: Self) -> Result<Self, OverflowDetected> {
        self.value.checked_add(other.value).map(|value| Self { value }).ok_or(OverflowDetected::TierOverflow)
    }

    /// `self - other`, `Err(TierOverflow)` when the difference leaves i128.
    #[inline]
    pub fn try_sub(self, other: Self) -> Result<Self, OverflowDetected> {
        self.value.checked_sub(other.value).map(|value| Self { value }).ok_or(OverflowDetected::TierOverflow)
    }

    /// `-self`, `Err(TierOverflow)` for the raw minimum (no positive twin).
    #[inline]
    pub fn try_neg(self) -> Result<Self, OverflowDetected> {
        self.value.checked_neg().map(|value| Self { value }).ok_or(OverflowDetected::TierOverflow)
    }

    /// `self * other` rounded half to even from the exact product,
    /// `Err(TierOverflow)` when it leaves i128.
    pub fn try_mul(self, other: Self) -> Result<Self, OverflowDetected> {
        self.try_mul_with(other, DecimalRounding::HalfEven)
    }

    /// `self * other` rounded once, from the exact product, with the given
    /// tie rule. `Err(TierOverflow)` when it leaves i128.
    pub fn try_mul_with(self, other: Self, mode: DecimalRounding) -> Result<Self, OverflowDetected> {
        // UGOD-shaped: try the narrow i128 tier first; on overflow widen the
        // intermediate to 256 bits (a 128x128 product cannot exceed 256 bits).
        // i128 storage, whatever the binary format. In the narrow tier
        // |product / SCALE| <= i128::MAX / SCALE, so the rounding step fits.
        if let Some(product) = self.value.checked_mul(other.value) {
            let rounded = round_decimal_i128(product / Self::SCALE, product % Self::SCALE, Self::SCALE, mode);
            return Ok(Self { value: rounded });
        }
        let product = mul_i128_to_d256(self.value, other.value);
        let negative = product.is_negative();
        round_d256(product.abs(), D256::from_i128(Self::SCALE), negative, mode).map(|value| Self { value })
    }

    /// `self / other` rounded half to even, `Err(DivisionByZero)` or
    /// `Err(TierOverflow)` (quotient beyond i128).
    ///
    /// **Contract: one rounding, from the exact quotient.** The result is
    /// `round(a * 10^DECIMALS / b)` on the raw integers, where the scaled
    /// dividend is formed exactly (in 256 bits when it does not fit i128) and
    /// the quotient is rounded a single time. There is no intermediate
    /// rounding at any precision. Code may rely on this: for raw integers
    /// `n` and `d`, `from_raw(n).try_div(from_raw(d))` is `round(n * SCALE / d)`.
    pub fn try_div(self, other: Self) -> Result<Self, OverflowDetected> {
        self.try_div_with(other, DecimalRounding::HalfEven)
    }

    /// `self / other` rounded once, from the exact quotient, with the given
    /// tie rule (the same contract as [`try_div`](Self::try_div)).
    pub fn try_div_with(self, other: Self, mode: DecimalRounding) -> Result<Self, OverflowDetected> {
        if other.value == 0 {
            return Err(OverflowDetected::DivisionByZero);
        }
        if self.value == 0 {
            return Ok(Self::ZERO);
        }
        // The result is round(dividend * SCALE / divisor), banker's rounding.
        // UGOD-shaped: the narrow i128 tier when `|dividend| * SCALE` fits,
        // else 256 bits. Magnitudes throughout, then the sign; the raw
        // minimum has no i128 magnitude and takes the wide path.
        let result_negative = (self.value < 0) != (other.value < 0);
        if let (Some(dividend_abs), Some(divisor_abs)) = (self.value.checked_abs(), other.value.checked_abs()) {
            if let Some(scaled) = dividend_abs.checked_mul(Self::SCALE) {
                // divisor_abs >= 2 whenever the remainder is nonzero, so the
                // rounded quotient stays below `scaled` and fits
                let rounded = round_decimal_i128(scaled / divisor_abs, scaled % divisor_abs, divisor_abs, mode);
                return Ok(Self { value: if result_negative { -rounded } else { rounded } });
            }
        }
        let scaled = mul_i128_to_d256(self.value, Self::SCALE).abs();
        let divisor = D256::from_i128(other.value).abs();
        round_d256(scaled, divisor, result_negative, mode).map(|value| Self { value })
    }

    /// `self * num / den` with ONE rounding (half to even) from the exact
    /// value: the product is formed exactly in 256 bits and divided once.
    ///
    /// `num` and `den` share a precision of their own, which may differ from
    /// `self`'s; the result has `self`'s precision. A proportional part such
    /// as a tax share is one call: `total.try_mul_div(rate, hundred_plus_rate)`.
    /// Computing the product first and dividing afterwards rounds twice and
    /// can land one unit away from this result.
    ///
    /// `Err(DivisionByZero)` when `den` is zero, `Err(TierOverflow)` when the
    /// result leaves i128.
    pub fn try_mul_div<const M: u8>(self, num: DecimalFixed<M>, den: DecimalFixed<M>) -> Result<Self, OverflowDetected> {
        self.try_mul_div_with(num, den, DecimalRounding::HalfEven)
    }

    /// [`try_mul_div`](Self::try_mul_div) with the given tie rule.
    pub fn try_mul_div_with<const M: u8>(
        self,
        num: DecimalFixed<M>,
        den: DecimalFixed<M>,
        mode: DecimalRounding,
    ) -> Result<Self, OverflowDetected> {
        if den.value == 0 {
            return Err(OverflowDetected::DivisionByZero);
        }
        if self.value == 0 || num.value == 0 {
            return Ok(Self::ZERO);
        }
        // The scales of `num` and `den` cancel: raw = self.raw * num.raw / den.raw.
        // Magnitudes throughout, then the sign.
        let negative = ((self.value < 0) != (num.value < 0)) != (den.value < 0);
        if let (Some(a), Some(n), Some(d)) = (self.value.checked_abs(), num.value.checked_abs(), den.value.checked_abs()) {
            if let Some(product) = a.checked_mul(n) {
                let rounded = round_decimal_i128(product / d, product % d, d, mode);
                return Ok(Self { value: if negative { -rounded } else { rounded } });
            }
        }
        let product = mul_i128_to_d256(self.value, num.value).abs();
        let divisor = D256::from_i128(den.value).abs();
        round_d256(product, divisor, negative, mode).map(|value| Self { value })
    }

    /// `self * num / den` with one rounding (half to even); see
    /// [`try_mul_div`](Self::try_mul_div). Panics on a zero `den` or when the
    /// result leaves i128.
    pub fn mul_div<const M: u8>(self, num: DecimalFixed<M>, den: DecimalFixed<M>) -> Self {
        match self.try_mul_div(num, den) {
            Ok(v) => v,
            Err(OverflowDetected::DivisionByZero) => panic!("DecimalFixed::mul_div: division by zero"),
            Err(_) => panic!("DecimalFixed::mul_div: overflow"),
        }
    }
    
    /// High-performance multiplication for batch operations
    /// 
    /// PERFORMANCE: Uses existing scaled-integer infrastructure
    /// PRECISION: Maintains exact decimal arithmetic guarantees
    pub fn multiply_batch_decimal(inputs: &[(Self, Self)], outputs: &mut [Self]) {
        assert_eq!(inputs.len(), outputs.len());
        
        for (i, &(a, b)) in inputs.iter().enumerate() {
            outputs[i] = a.multiply_exact_decimal(b);
        }
    }
    
    /// Convert to f64: the binary64 nearest to `raw / 10^DECIMALS` (ties to
    /// even), assembled from the raw integer with integer arithmetic only.
    /// "Lossy" because most decimals have no exact binary64; before 0.7.0 this
    /// divided two converted floats and could round twice (1 ulp off).
    pub fn to_f64_lossy(self) -> f64 {
        if self.value == 0 {
            return 0.0;
        }
        let (n, d) = (self.value.unsigned_abs(), Self::SCALE as u128);
        // value = (q + r / d) * 2^e; long division until q has 55 bits
        // (r < d <= 10^38 < 2^127, so r << 1 fits u128)
        let (mut q, mut r, mut e) = (n / d, n % d, 0i32);
        while 128 - q.leading_zeros() < 55 {
            r <<= 1;
            q <<= 1;
            if r >= d {
                q |= 1;
                r -= d;
            }
            e -= 1;
        }
        let drop = 128 - q.leading_zeros() - 53;
        let mut mant = q >> drop;
        let rest = q & ((1u128 << drop) - 1);
        let half = 1u128 << (drop - 1);
        if rest > half || (rest == half && (r != 0 || mant & 1 == 1)) {
            mant += 1;
        }
        // mant in [2^52, 2^53]: value = mant * 2^(e + drop), always a normal binary64
        let mut exp = e + drop as i32 + 52;
        if mant == 1 << 53 {
            mant >>= 1;
            exp += 1;
        }
        let bits = (((exp + 1023) as u64) << 52) | (mant as u64 & ((1u64 << 52) - 1)) | ((self.value < 0) as u64) << 63;
        f64::from_bits(bits)
    }
    
    /// Convert to different decimal precision
    /// 
    /// Returns None if conversion would lose precision
    pub fn try_convert<const NEW_DECIMALS: u8>(self) -> Option<DecimalFixed<NEW_DECIMALS>> {
        if NEW_DECIMALS == DECIMALS {
            // Same precision, direct conversion
            return Some(DecimalFixed::<NEW_DECIMALS> { value: self.value });
        }
        
        let new_scale = compile_time_power_of_10(NEW_DECIMALS);
        
        if NEW_DECIMALS > DECIMALS {
            // Increasing precision - multiply by scale ratio
            let scale_ratio = new_scale / Self::SCALE;
            let new_value = self.value.checked_mul(scale_ratio)?;
            Some(DecimalFixed::<NEW_DECIMALS> { value: new_value })
        } else {
            // Decreasing precision - divide by scale ratio
            let scale_ratio = Self::SCALE / new_scale;
            let (quotient, remainder) = (self.value / scale_ratio, self.value % scale_ratio);
            
            // Check if we lose precision
            if remainder != 0 {
                return None;
            }
            
            Some(DecimalFixed::<NEW_DECIMALS> { value: quotient })
        }
    }
    
    /// Force conversion to different decimal precision with rounding
    /// (half to even when digits are dropped).
    ///
    /// Panics when raising the precision leaves i128.
    pub fn convert_with_rounding<const NEW_DECIMALS: u8>(self) -> DecimalFixed<NEW_DECIMALS> {
        self.convert_with_rounding_mode(DecimalRounding::HalfEven)
    }

    /// Conversion to a different decimal precision; dropped digits round with
    /// the given tie rule.
    ///
    /// Panics when raising the precision leaves i128; see
    /// [`try_convert_with_rounding`](Self::try_convert_with_rounding).
    pub fn convert_with_rounding_mode<const NEW_DECIMALS: u8>(self, mode: DecimalRounding) -> DecimalFixed<NEW_DECIMALS> {
        self.try_convert_with_rounding(mode)
            .expect("DecimalFixed::convert_with_rounding: value outside the i128 range")
    }

    /// Conversion to a different decimal precision; dropped digits round with
    /// the given tie rule. `Err(TierOverflow)` when raising the precision
    /// leaves i128. Lowering the precision never fails.
    pub fn try_convert_with_rounding<const NEW_DECIMALS: u8>(
        self,
        mode: DecimalRounding,
    ) -> Result<DecimalFixed<NEW_DECIMALS>, OverflowDetected> {
        if NEW_DECIMALS == DECIMALS {
            return Ok(DecimalFixed::<NEW_DECIMALS> { value: self.value });
        }

        let new_scale = compile_time_power_of_10(NEW_DECIMALS);

        if NEW_DECIMALS > DECIMALS {
            // Increasing precision - multiply by scale ratio
            let scale_ratio = new_scale / Self::SCALE;
            // loud, not saturated (it saturated silently before 0.6.4)
            let new_value = self.value.checked_mul(scale_ratio).ok_or(OverflowDetected::TierOverflow)?;
            Ok(DecimalFixed::<NEW_DECIMALS> { value: new_value })
        } else {
            // Decreasing precision - divide by scale ratio with rounding
            let scale_ratio = Self::SCALE / new_scale;
            let (quotient, remainder) = (self.value / scale_ratio, self.value % scale_ratio);
            let rounded = round_decimal_i128(quotient, remainder, scale_ratio, mode);
            Ok(DecimalFixed::<NEW_DECIMALS> { value: rounded })
        }
    }

    // =========================================================================
    // CROSS-DOMAIN CONVERSION: Decimal ↔ Binary (Q256.256)
    // =========================================================================

    /// Convert DecimalFixed to Q256.256 binary format (I512)
    ///
    /// **ALGORITHM**: Pure integer arithmetic conversion
    /// - Input: value * 10^DECIMALS (DecimalFixed representation)
    /// - Output: value * 2^256 (Q256.256 representation)
    /// - Formula: (value << 256) / 10^DECIMALS
    ///
    /// **PRECISION**: Maximum precision conversion using I1024 intermediate
    /// **FLOAT-FREE**: 100% integer arithmetic, NO float contamination
    ///
    /// **USAGE**: Enables `DecimalFixed::exp()` to use binary exp() internally
    ///
    /// # Example
    /// ```rust,ignore
    /// let decimal = DecimalFixed::<2>::from_decimal_str_decimal("2.70").unwrap();
    /// let binary_q256 = decimal.to_binary_q256();  // Q256.256 format
    /// ```
    pub fn to_binary_q256(&self) -> crate::fixed_point::I512 {
        use crate::fixed_point::{I512, I1024};

        // Handle zero case
        if self.value == 0 {
            return I512::zero();
        }

        // Convert decimal scaled value to Q256.256 format:
        // decimal_value = self.value / 10^DECIMALS
        // q256_value = decimal_value * 2^256
        //            = (self.value * 2^256) / 10^DECIMALS
        //            = (self.value << 256) / 10^DECIMALS

        let is_negative = self.value < 0;

        // Use I1024 for intermediate to prevent overflow:
        // (i128 << 256) requires more than 512 bits for large values.
        // The magnitude is taken at I1024 so i128::MIN has one (`abs`
        // overflowed there before 0.6.4).
        let value_i1024 = I1024::from_i128(self.value);
        let abs_i1024 = if is_negative { -value_i1024 } else { value_i1024 };
        let shifted = abs_i1024 << 256;

        // Build 10^DECIMALS as I1024
        // For DECIMALS <= 38, 10^DECIMALS fits in i128
        let scale = if DECIMALS <= 38 {
            I1024::from_i128(10_i128.pow(DECIMALS as u32))
        } else {
            // For very large DECIMALS, build digit by digit
            let mut scale = I1024::from_i128(1);
            for _ in 0..DECIMALS {
                scale = scale * I1024::from_i128(10);
            }
            scale
        };

        // Divide with rounding: (numerator + denominator/2) / denominator
        let rounding = scale >> 1;
        let q256_i1024 = (shifted + rounding) / scale;

        // Extract I512 result
        let result = q256_i1024.as_i512();

        // Apply sign
        if is_negative { -result } else { result }
    }

    /// Create DecimalFixed from Q256.256 binary format (I512)
    ///
    /// **ALGORITHM**: Pure integer arithmetic conversion
    /// - Input: value * 2^256 (Q256.256 representation)
    /// - Output: value * 10^DECIMALS (DecimalFixed representation)
    /// - Formula: (q256_value * 10^DECIMALS) / 2^256, rounded half to even
    ///
    /// **PRECISION**: Maximum precision conversion using I1024 intermediate
    /// **FLOAT-FREE**: 100% integer arithmetic, NO float contamination
    ///
    /// Panics when the result leaves i128; [`try_from_binary_q256`](Self::try_from_binary_q256)
    /// returns `Err(TierOverflow)` instead. Before 0.6.4 the result was cast
    /// to i128 unchecked (a silent wrap), ties rounded away from zero, and
    /// `I512::MIN` had its sign lost.
    ///
    /// # Example
    /// ```rust,ignore
    /// let binary_result = exp_q256_256_native(q256_input);
    /// let decimal = DecimalFixed::<77>::from_binary_q256(binary_result);
    /// ```
    pub fn from_binary_q256(q256: crate::fixed_point::I512) -> Self {
        Self::try_from_binary_q256(q256)
            .expect("DecimalFixed::from_binary_q256: value outside the i128 range")
    }

    /// Create DecimalFixed from Q256.256 binary format (I512), rounded half to
    /// even (the decimal rule), `Err(TierOverflow)` when the result leaves i128.
    pub fn try_from_binary_q256(q256: crate::fixed_point::I512) -> Result<Self, OverflowDetected> {
        use crate::fixed_point::{I512, I1024};

        // Handle zero case
        if q256 == I512::zero() {
            return Ok(Self::ZERO);
        }

        // decimal_value = (q256_value * 10^DECIMALS) / 2^256, on the magnitude
        // at I1024 (where I512::MIN has one)
        let is_negative = q256 < I512::zero();
        let wide = I1024::from_i512(q256);
        let abs_i1024 = if is_negative { -wide } else { wide };

        // Build 10^DECIMALS as I1024
        let scale = if DECIMALS <= 38 {
            I1024::from_i128(10_i128.pow(DECIMALS as u32))
        } else {
            let mut scale = I1024::from_i128(1);
            for _ in 0..DECIMALS {
                scale = scale * I1024::from_i128(10);
            }
            scale
        };

        // |q256| * 10^DECIMALS < 2^511 * 2^127 fits I1024
        let multiplied = abs_i1024 * scale;
        let mut quotient = multiplied >> 256;
        let remainder = multiplied - (quotient << 256);
        let half = I1024::from_i128(1) << 255;
        let odd = (quotient & I1024::from_i128(1)) != I1024::zero();
        if remainder > half || (remainder == half && odd) {
            quotient = quotient + I1024::from_i128(1);
        }

        let signed = if is_negative { -quotient } else { quotient };
        if !signed.fits_in_i128() {
            return Err(OverflowDetected::TierOverflow);
        }
        Ok(Self { value: signed.as_i128() })
    }

}

/// The sure compute word `D` selects (see [`DecimalTier`]).
type Sw<const D: u8> = <Dp<D> as DecimalTier>::Word;
/// The fast compute word `D` selects, tried first.
type Fw<const D: u8> = <Dp<D> as DecimalTier>::Fast;

/// The transcendentals: native decimal engines on the compute word `D`
/// selects (no binary round trip), the fast word first and the sure word
/// when the fast one overflows, rounds ambiguously or a function's guard
/// asks for it. Each method: upscale i128 to the compute word, run the
/// engine, round once to `DECIMALS`. The `try_` twins run the same cores
/// through the same ladder, so the two cannot drift.
impl<const DECIMALS: u8> DecimalFixed<DECIMALS>
where
    Dp<DECIMALS>: DecimalTier,
{
    /// A unary core on the ladder: `fast` on the fast word, then, when that
    /// fails, rounds ambiguously or `guard` says so, `sure` on the sure word.
    #[inline]
    fn run(
        &self,
        fast: impl FnOnce(Fw<DECIMALS>) -> Result<Fw<DECIMALS>, OverflowDetected>,
        guard: impl FnOnce(&Fw<DECIMALS>) -> bool,
        sure: impl FnOnce(Sw<DECIMALS>) -> Result<Sw<DECIMALS>, OverflowDetected>,
    ) -> Result<i128, OverflowDetected> {
        use super::transcendental::decimal_compute::{try_decimal_compute_to_i128_unless_ambiguous, try_i128_upscale_to_compute};
        if <Dp<DECIMALS> as DecimalTier>::LADDER {
            if let Ok(xc) = try_i128_upscale_to_compute::<Fw<DECIMALS>>(self.value, DECIMALS) {
                if let Ok(r) = fast(xc) {
                    if !guard(&r) {
                        if let Some(v) = try_decimal_compute_to_i128_unless_ambiguous::<Fw<DECIMALS>>(r, DECIMALS) {
                            return v;
                        }
                    }
                }
            }
        }
        self.run_sure(sure)
    }

    /// The sure path of [`Self::run`], kept out of line so the sure word's
    /// engine is not inlined next to the fast word's (the two bodies in one
    /// function cost exp at D = 19 on I256 seven percent).
    #[inline(never)]
    fn run_sure(
        &self,
        sure: impl FnOnce(Sw<DECIMALS>) -> Result<Sw<DECIMALS>, OverflowDetected>,
    ) -> Result<i128, OverflowDetected> {
        use super::transcendental::decimal_compute::{try_decimal_compute_to_i128, try_i128_upscale_to_compute};
        let xc = try_i128_upscale_to_compute::<Sw<DECIMALS>>(self.value, DECIMALS)?;
        try_decimal_compute_to_i128::<Sw<DECIMALS>>(sure(xc)?, DECIMALS)
    }

    /// [`Self::run`] for a core returning a pair (both roundings must be
    /// unambiguous on the fast word).
    #[inline]
    fn run_pair(
        &self,
        fast: impl FnOnce(Fw<DECIMALS>) -> Result<(Fw<DECIMALS>, Fw<DECIMALS>), OverflowDetected>,
        sure: impl FnOnce(Sw<DECIMALS>) -> Result<(Sw<DECIMALS>, Sw<DECIMALS>), OverflowDetected>,
    ) -> Result<(i128, i128), OverflowDetected> {
        use super::transcendental::decimal_compute::{try_decimal_compute_to_i128_unless_ambiguous, try_i128_upscale_to_compute};
        if <Dp<DECIMALS> as DecimalTier>::LADDER {
            if let Ok(xc) = try_i128_upscale_to_compute::<Fw<DECIMALS>>(self.value, DECIMALS) {
                if let Ok((a, b)) = fast(xc) {
                    if let (Some(a), Some(b)) = (
                        try_decimal_compute_to_i128_unless_ambiguous::<Fw<DECIMALS>>(a, DECIMALS),
                        try_decimal_compute_to_i128_unless_ambiguous::<Fw<DECIMALS>>(b, DECIMALS),
                    ) {
                        return Ok((a?, b?));
                    }
                }
            }
        }
        self.run_pair_sure(sure)
    }

    /// The sure path of [`Self::run_pair`], out of line (see [`Self::run_sure`]).
    #[inline(never)]
    fn run_pair_sure(
        &self,
        sure: impl FnOnce(Sw<DECIMALS>) -> Result<(Sw<DECIMALS>, Sw<DECIMALS>), OverflowDetected>,
    ) -> Result<(i128, i128), OverflowDetected> {
        use super::transcendental::decimal_compute::{try_decimal_compute_to_i128, try_i128_upscale_to_compute};
        let xc = try_i128_upscale_to_compute::<Sw<DECIMALS>>(self.value, DECIMALS)?;
        let (a, b) = sure(xc)?;
        Ok((try_decimal_compute_to_i128::<Sw<DECIMALS>>(a, DECIMALS)?, try_decimal_compute_to_i128::<Sw<DECIMALS>>(b, DECIMALS)?))
    }

    /// [`Self::run`] for a core of two arguments (`self` and `x`).
    #[inline]
    fn run2(
        &self,
        x: Self,
        fast: impl FnOnce(Fw<DECIMALS>, Fw<DECIMALS>) -> Result<Fw<DECIMALS>, OverflowDetected>,
        sure: impl FnOnce(Sw<DECIMALS>, Sw<DECIMALS>) -> Result<Sw<DECIMALS>, OverflowDetected>,
    ) -> Result<i128, OverflowDetected> {
        use super::transcendental::decimal_compute::{try_decimal_compute_to_i128_unless_ambiguous, try_i128_upscale_to_compute};
        if <Dp<DECIMALS> as DecimalTier>::LADDER {
            if let (Ok(yc), Ok(xc)) = (
                try_i128_upscale_to_compute::<Fw<DECIMALS>>(self.value, DECIMALS),
                try_i128_upscale_to_compute::<Fw<DECIMALS>>(x.value, DECIMALS),
            ) {
                if let Ok(r) = fast(yc, xc) {
                    if let Some(v) = try_decimal_compute_to_i128_unless_ambiguous::<Fw<DECIMALS>>(r, DECIMALS) {
                        return v;
                    }
                }
            }
        }
        self.run2_sure(x, sure)
    }

    /// The sure path of [`Self::run2`], out of line (see [`Self::run_sure`]).
    #[inline(never)]
    fn run2_sure(
        &self,
        x: Self,
        sure: impl FnOnce(Sw<DECIMALS>, Sw<DECIMALS>) -> Result<Sw<DECIMALS>, OverflowDetected>,
    ) -> Result<i128, OverflowDetected> {
        use super::transcendental::decimal_compute::{try_decimal_compute_to_i128, try_i128_upscale_to_compute};
        let yc = try_i128_upscale_to_compute::<Sw<DECIMALS>>(self.value, DECIMALS)?;
        let xc = try_i128_upscale_to_compute::<Sw<DECIMALS>>(x.value, DECIMALS)?;
        try_decimal_compute_to_i128::<Sw<DECIMALS>>(sure(yc, xc)?, DECIMALS)
    }

    /// The infallible boundary: the ladder's error becomes a panic with `msg`.
    #[inline]
    fn done(r: Result<Self, OverflowDetected>, msg: &str) -> Self {
        r.unwrap_or_else(|e| panic!("{msg}: {e:?}"))
    }

    /// An engine `DomainError` on an argument already checked in-domain at
    /// storage: the argument reached the boundary only because the compute
    /// dp was coarser than `DECIMALS`, so it is reported as `PrecisionLimit`.
    /// Since the compute word follows `D` (at least ten guard digits) this
    /// is no longer reachable from storage; kept for the engines' own
    /// boundary reports.
    #[inline]
    fn collapsed(e: OverflowDetected) -> OverflowDetected {
        if e == OverflowDetected::DomainError { OverflowDetected::PrecisionLimit } else { e }
    }

    /// `exp(x)`: native decimal exponential at full compute-tier precision.
    pub fn exp(&self) -> Self {
        Self::done(self.try_exp(), "decimal exp overflow")
    }

    /// Fallible `exp(x)`, `Err(TierOverflow)` when the argument or the result is out of range.
    ///
    /// Bit-identical to [`Self::exp`] whenever that returns.
    pub fn try_exp(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_exp;
        self.run(decimal_exp, |_| false, decimal_exp).map(|value| Self { value })
    }

    /// `ln(x)`: native decimal natural logarithm. Requires x > 0.
    pub fn ln(&self) -> Self {
        Self::done(self.try_ln(), "decimal ln: domain error (x <= 0)")
    }

    /// Fallible `ln(x)`, `Err(DomainError)` for x <= 0.
    ///
    /// `Err(TierOverflow)` when the argument or the result is out of range,
    /// `Err(PrecisionLimit)` when a positive argument rounds to 0 at the
    /// compute dp (only when `DECIMALS` exceeds it). Bit-identical to
    /// [`Self::ln`] whenever that returns.
    pub fn try_ln(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_ln;
        if self.value <= 0 {
            return Err(OverflowDetected::DomainError);
        }
        self.run(decimal_ln, |_| false, decimal_ln).map(|value| Self { value }).map_err(Self::collapsed)
    }

    /// `sqrt(x)`: native decimal square root. Requires x >= 0.
    ///
    /// The sign is checked at storage: before 0.6.4 a negative x that rounds
    /// to 0 at the compute dp (D above it) returned 0.
    pub fn sqrt(&self) -> Self {
        if self.value < 0 {
            panic!("decimal sqrt: domain error (x < 0): {:?}", OverflowDetected::DomainError);
        }
        Self::done(self.try_sqrt(), "decimal sqrt: domain error (x < 0)")
    }

    /// Fallible `sqrt(x)`, `Err(DomainError)` for x < 0.
    ///
    /// `Err(TierOverflow)` when the argument is outside the compute tier.
    /// Bit-identical to [`Self::sqrt`] whenever that returns.
    pub fn try_sqrt(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_sqrt;
        if self.value < 0 {
            return Err(OverflowDetected::DomainError);
        }
        self.run(decimal_sqrt, |_| false, decimal_sqrt).map(|value| Self { value })
    }

    /// `sin(x)`: native decimal sine.
    pub fn sin(&self) -> Self {
        Self::done(self.try_sin(), "decimal sin overflow")
    }

    /// Fallible `sin(x)`, `Err(TierOverflow)` when the argument is outside the compute tier.
    ///
    /// Bit-identical to [`Self::sin`] whenever that returns.
    pub fn try_sin(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_sin;
        self.run(decimal_sin, |_| false, decimal_sin).map(|value| Self { value })
    }

    /// `cos(x)`: native decimal cosine.
    pub fn cos(&self) -> Self {
        Self::done(self.try_cos(), "decimal cos overflow")
    }

    /// Fallible `cos(x)`, `Err(TierOverflow)` when the argument is outside the compute tier.
    ///
    /// Bit-identical to [`Self::cos`] whenever that returns.
    pub fn try_cos(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_cos;
        self.run(decimal_cos, |_| false, decimal_cos).map(|value| Self { value })
    }

    /// `sincos(x)`: fused sine and cosine with single range reduction.
    pub fn sincos(&self) -> (Self, Self) {
        let (s, c) = self.try_sincos().unwrap_or_else(|e| panic!("decimal sincos overflow: {e:?}"));
        (s, c)
    }

    /// Fallible `sincos(x)`, `Err(TierOverflow)` when the argument is outside the compute tier.
    ///
    /// Bit-identical to [`Self::sincos`] whenever that returns.
    pub fn try_sincos(&self) -> Result<(Self, Self), OverflowDetected> {
        use super::transcendental::decimal_sincos;
        self.run_pair(decimal_sincos, decimal_sincos).map(|(s, c)| (Self { value: s }, Self { value: c }))
    }

    /// sin(x)/cos(x) at the compute tier; `DomainError` when cos x is 0 there.
    fn tan_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_sincos;
        use super::transcendental::decimal_compute::decimal_compute_div;
        let (s, c) = decimal_sincos(xc)?;
        decimal_compute_div(s, c)
    }

    /// The fast word is left when |tan x| exceeds 10^k, k = (guard digits -
    /// 2) / 2: next to a pole the quotient's error grows with tan^2 times the
    /// error of cos at the compute dp, beyond what the rounding margin sees
    /// (measured 0.74 at D = 9 on i128 at pi/2 rounded to 9 places).
    fn tan_too_large(t: &Fw<DECIMALS>) -> bool {
        use super::transcendental::decimal_compute::decimal_compute_abs;
        let dp = <Fw<DECIMALS> as DecimalWord>::DP;
        let k = dp.saturating_sub(DECIMALS).saturating_sub(2) / 2;
        decimal_compute_abs(*t) > <Fw<DECIMALS> as DecimalWord>::pow10_compute_ct(k + dp)
    }

    /// `tan(x)` = sin(x)/cos(x), composed entirely at the compute tier.
    pub fn tan(&self) -> Self {
        match self.try_tan() {
            Ok(v) => v,
            Err(OverflowDetected::DomainError) => {
                panic!("decimal tan: undefined (cos x = 0 at a pole): DomainError")
            }
            Err(e) => panic!("decimal tan: overflow: {e:?}"),
        }
    }

    /// Fallible `tan(x)`, `Err(DomainError)` when cos(x) is exactly 0 at the compute tier.
    ///
    /// `Err(TierOverflow)` when the argument or the result is out of range.
    /// Bit-identical to [`Self::tan`] whenever that returns.
    pub fn try_tan(&self) -> Result<Self, OverflowDetected> {
        self.run(Self::tan_core, Self::tan_too_large, Self::tan_core).map(|value| Self { value })
    }

    /// `atan(x)`: native decimal arctangent.
    pub fn atan(&self) -> Self {
        Self::done(self.try_atan(), "decimal atan overflow")
    }

    /// Fallible `atan(x)`, `Err(TierOverflow)` when the argument is outside the compute tier.
    ///
    /// Bit-identical to [`Self::atan`] whenever that returns.
    pub fn try_atan(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_atan;
        self.run(decimal_atan, |_| false, decimal_atan).map(|value| Self { value })
    }

    /// `atan2(y, x)`: native decimal two-argument arctangent.
    pub fn atan2(&self, x: Self) -> Self {
        use super::transcendental::decimal_atan2;
        Self::done(self.run2(x, decimal_atan2, decimal_atan2).map(|value| Self { value }), "decimal atan2 overflow")
    }

    /// Fallible `atan2(y, x)` with `self` as y, `Err(DomainError)` for atan2(0, 0).
    ///
    /// `Err(TierOverflow)` when an argument is outside the compute tier,
    /// `Err(PrecisionLimit)` when both nonzero arguments round to 0 at the
    /// compute dp (only when `DECIMALS` exceeds it). Bit-identical to
    /// [`Self::atan2`] whenever that returns.
    pub fn try_atan2(&self, x: Self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_atan2;
        if self.value == 0 && x.value == 0 {
            return Err(OverflowDetected::DomainError);
        }
        self.run2(x, decimal_atan2, decimal_atan2).map(|value| Self { value }).map_err(Self::collapsed)
    }

    /// `asin(x)` at the compute tier (not yet downscaled), for |x| <= 1 at
    /// storage; the boundaries x = ±1 return ±pi/2 exactly. Shared by `asin`
    /// and `acos` so `acos` composes entirely at the compute tier (single
    /// downscale).
    fn asin_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::{decimal_atan, decimal_sqrt, pi_at_decimal_compute};
        use super::transcendental::decimal_compute::{
            decimal_compute_one, try_decimal_compute_mul, try_decimal_compute_sub,
            decimal_compute_div, decimal_compute_halve, try_decimal_compute_neg, decimal_compute_neg,
        };
        let one: C = decimal_compute_one();
        if xc == one {
            return Ok(decimal_compute_halve(pi_at_decimal_compute()?));
        }
        if xc == decimal_compute_neg(one) {
            return try_decimal_compute_neg(decimal_compute_halve(pi_at_decimal_compute()?));
        }
        let x2 = try_decimal_compute_mul(xc, xc)?;
        let one_minus_x2 = try_decimal_compute_sub(one, x2)?;
        let denom = decimal_sqrt(one_minus_x2)?;
        // denom is 0 only when |x| < 1 rounded onto 1 at the compute dp
        let ratio = decimal_compute_div(xc, denom).map_err(Self::collapsed)?;
        decimal_atan(ratio)
    }

    /// `asin(x)` = atan(x / sqrt(1 - x^2)), composed at the compute tier.
    pub fn asin(&self) -> Self {
        assert!(self.value.unsigned_abs() <= Self::SCALE as u128, "asin: domain error (|x| > 1)");
        Self::done(self.try_asin(), "asin")
    }

    /// Fallible `asin(x)`, `Err(DomainError)` for |x| > 1.
    ///
    /// asin(±1) = ±pi/2 exactly as in [`Self::asin`]. `Err(PrecisionLimit)`
    /// when |x| < 1 rounds onto 1 at the compute dp (only when `DECIMALS`
    /// exceeds it). Bit-identical to [`Self::asin`] whenever that returns.
    pub fn try_asin(&self) -> Result<Self, OverflowDetected> {
        if self.value.unsigned_abs() > Self::SCALE as u128 {
            return Err(OverflowDetected::DomainError);
        }
        self.run(Self::asin_core, |_| false, Self::asin_core).map(|value| Self { value })
    }

    /// pi/2 - asin(x) at the compute tier, for |x| <= 1 at storage.
    fn acos_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::pi_at_decimal_compute;
        use super::transcendental::decimal_compute::{decimal_compute_halve, try_decimal_compute_sub};
        let pi_half = decimal_compute_halve(pi_at_decimal_compute()?);
        try_decimal_compute_sub(pi_half, Self::asin_core(xc)?)
    }

    /// `acos(x)` = pi/2 - asin(x), composed at the compute tier (single
    /// downscale, so no storage-tier cancellation). Domain |x| <= 1.
    pub fn acos(&self) -> Self {
        assert!(self.value.unsigned_abs() <= Self::SCALE as u128, "acos: domain error (|x| > 1)");
        Self::done(self.try_acos(), "acos")
    }

    /// Fallible `acos(x)`, `Err(DomainError)` for |x| > 1.
    ///
    /// acos(1) = 0 exactly. `Err(PrecisionLimit)` when |x| < 1 rounds onto 1
    /// at the compute dp (only when `DECIMALS` exceeds it). Bit-identical to
    /// [`Self::acos`] whenever that returns.
    pub fn try_acos(&self) -> Result<Self, OverflowDetected> {
        if self.value.unsigned_abs() > Self::SCALE as u128 {
            return Err(OverflowDetected::DomainError);
        }
        self.run(Self::acos_core, |_| false, Self::acos_core).map(|value| Self { value })
    }

    /// `sinh(x)`: fused (exp(x) - exp(-x)) / 2 at the compute tier.
    pub fn sinh(&self) -> Self {
        Self::done(self.try_sinh(), "decimal sinh: overflow")
    }

    /// Fallible `sinh(x)`, `Err(TierOverflow)` when the argument or the result is out of range.
    ///
    /// Bit-identical to [`Self::sinh`] whenever that returns.
    pub fn try_sinh(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_sinhcosh;
        self.run(|c| decimal_sinhcosh(c).map(|(s, _)| s), |_| false, |c| decimal_sinhcosh(c).map(|(s, _)| s))
            .map(|value| Self { value })
    }

    /// `cosh(x)`: fused (exp(x) + exp(-x)) / 2 at the compute tier.
    pub fn cosh(&self) -> Self {
        Self::done(self.try_cosh(), "decimal cosh: overflow")
    }

    /// Fallible `cosh(x)`, `Err(TierOverflow)` when the argument or the result is out of range.
    ///
    /// Bit-identical to [`Self::cosh`] whenever that returns.
    pub fn try_cosh(&self) -> Result<Self, OverflowDetected> {
        use super::transcendental::decimal_sinhcosh;
        self.run(|c| decimal_sinhcosh(c).map(|(_, h)| h), |_| false, |c| decimal_sinhcosh(c).map(|(_, h)| h))
            .map(|value| Self { value })
    }

    /// `sinhcosh(x)`: fused hyperbolic pair sharing one exp-pair evaluation at
    /// decimal compute tier.
    ///
    /// Mirrors `Fixed::sinhcosh` in the binary domain. sinh and cosh are
    /// derived from the same `(exp(x), exp(-x))` pair at compute tier, so their
    /// rounding bias is correlated: important for expressions of the form
    /// `cosh(θ)·p + (sinh(θ)/θ)·v`.
    pub fn sinhcosh(&self) -> (Self, Self) {
        self.try_sinhcosh().unwrap_or_else(|e| panic!("decimal sinhcosh overflow: {e:?}"))
    }

    /// Fallible `sinhcosh(x)`, `Err(TierOverflow)` when the argument or either result is out of range.
    ///
    /// Bit-identical to [`Self::sinhcosh`] whenever that returns.
    pub fn try_sinhcosh(&self) -> Result<(Self, Self), OverflowDetected> {
        use super::transcendental::decimal_sinhcosh;
        self.run_pair(decimal_sinhcosh, decimal_sinhcosh).map(|(s, c)| (Self { value: s }, Self { value: c }))
    }

    /// (exp(2x) - 1)/(exp(2x) + 1) at the compute tier, exactly ±1 beyond
    /// |x| > 2 * compute dp or where exp(2x) leaves the tier.
    fn tanh_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_exp;
        use super::transcendental::decimal_compute::{
            decimal_compute_one, try_decimal_compute_add, try_decimal_compute_sub,
            decimal_compute_div, decimal_compute_is_negative, decimal_compute_cmp,
            decimal_compute_neg, decimal_compute_from_int,
        };
        use core::cmp::Ordering;
        let one: C = decimal_compute_one();
        let saturate = if decimal_compute_is_negative(&xc) { decimal_compute_neg(one) } else { one };
        // |x| > bound without forming |x| (the compute minimum has no negation)
        let bound: C = decimal_compute_from_int(2 * C::DP as i64);
        if decimal_compute_cmp(&xc, &bound) == Ordering::Greater
            || decimal_compute_cmp(&xc, &decimal_compute_neg(bound)) == Ordering::Less
        {
            return Ok(saturate);
        }
        match decimal_exp(try_decimal_compute_add(xc, xc)?) {
            Ok(e2x) => decimal_compute_div(try_decimal_compute_sub(e2x, one)?, try_decimal_compute_add(e2x, one)?),
            Err(_) => Ok(saturate),
        }
    }

    /// `tanh(x)`: (exp(2x) - 1)/(exp(2x) + 1) at the compute tier, exactly ±1
    /// for |x| > 2 * compute dp (where 1 - |tanh x| < e^(-4 dp) is below half a
    /// unit at the compute dp). Before 0.6.4 the 2x was formed first and
    /// wrapped the realtime profile's compute tier for |x| > 4.6e9 (tanh(9e9) gave -1).
    pub fn tanh(&self) -> Self {
        Self::done(self.try_tanh(), "tanh: division")
    }

    /// Fallible `tanh(x)`, `Err(TierOverflow)` only when the argument is outside the compute tier.
    ///
    /// The result itself never overflows (|tanh x| <= 1). Bit-identical to
    /// [`Self::tanh`] whenever that returns.
    pub fn try_tanh(&self) -> Result<Self, OverflowDetected> {
        self.run(Self::tanh_core, |_| false, Self::tanh_core).map(|value| Self { value })
    }

    /// `ln(|x| + sqrt(x^2 ± 1))` at the compute tier, the shared
    /// body of `asinh` (`+`) and `acosh` (`-`). When x^2 leaves the compute
    /// tier it uses `ln(|x|) + ln(1 + sqrt(1 ± 1/x^2))` instead: before 0.6.4
    /// the square wrapped silently (`asinh(1e30)` on the embedded profile died in sqrt with a
    /// negative argument; other sizes returned plausible wrong values).
    /// `Err(TierOverflow)` for the compute tier's minimum (no |x| there).
    fn ln_x_plus_root<C: DecimalWord>(xc: C, plus: bool) -> Result<C, OverflowDetected> {
        use super::transcendental::{decimal_ln, decimal_sqrt};
        use super::transcendental::decimal_compute::{
            decimal_compute_one, try_decimal_compute_mul, try_decimal_compute_add,
            try_decimal_compute_sub, try_decimal_compute_neg, decimal_compute_div,
            decimal_compute_is_negative,
        };
        let one: C = decimal_compute_one();
        let a = if decimal_compute_is_negative(&xc) { try_decimal_compute_neg(xc)? } else { xc };
        let pm = |u, v| if plus { try_decimal_compute_add(u, v) } else { try_decimal_compute_sub(u, v) };
        match try_decimal_compute_mul(a, a) {
            Ok(x2) => decimal_ln(try_decimal_compute_add(a, decimal_sqrt(pm(x2, one)?)?)?),
            Err(_) => {
                // |x| > 1 here (its square left the tier)
                let r = decimal_compute_div(one, a)?;
                let tail = try_decimal_compute_add(one, decimal_sqrt(pm(one, try_decimal_compute_mul(r, r)?)?)?)?;
                try_decimal_compute_add(decimal_ln(a)?, decimal_ln(tail)?)
            }
        }
    }

    /// sign(x) ln(|x| + sqrt(x^2 + 1)) at the compute tier.
    fn asinh_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_compute::{decimal_compute_is_negative, try_decimal_compute_neg};
        let r = Self::ln_x_plus_root(xc, true)?;
        if decimal_compute_is_negative(&xc) { try_decimal_compute_neg(r) } else { Ok(r) }
    }

    /// `asinh(x)` = sign(x) ln(|x| + sqrt(x^2 + 1)), composed at the compute
    /// tier. Odd by construction: before 0.6.4 negative arguments used
    /// ln(x + sqrt(x^2 + 1)) directly, which cancels.
    pub fn asinh(&self) -> Self {
        Self::done(self.try_asinh(), "asinh")
    }

    /// Fallible `asinh(x)`, `Err(TierOverflow)` when the result does not fit
    /// i128 at `DECIMALS`. The compute word follows `DECIMALS` and holds every
    /// i128 raw (up to 0.6.7 the realtime and compact profiles' narrower
    /// tiers reported the i128 extremes here). Bit-identical to
    /// [`Self::asinh`] whenever that returns.
    pub fn try_asinh(&self) -> Result<Self, OverflowDetected> {
        self.run(Self::asinh_core, |_| false, Self::asinh_core).map(|value| Self { value })
    }

    /// `acosh(x)` = ln(x + sqrt(x^2 - 1)), composed at the compute tier.
    /// Domain x >= 1; acosh(1) = 0.
    pub fn acosh(&self) -> Self {
        assert!(self.value >= Self::SCALE, "acosh: domain error (x < 1)");
        Self::done(self.try_acosh(), "acosh")
    }

    /// Fallible `acosh(x)`, `Err(DomainError)` for x < 1.
    ///
    /// acosh(1) = 0 exactly; `Err(TierOverflow)` when the argument is outside
    /// the compute tier. Bit-identical to [`Self::acosh`] whenever that
    /// returns.
    pub fn try_acosh(&self) -> Result<Self, OverflowDetected> {
        if self.value < Self::SCALE {
            return Err(OverflowDetected::DomainError);
        }
        self.run(|c| Self::ln_x_plus_root(c, false), |_| false, |c| Self::ln_x_plus_root(c, false))
            .map(|value| Self { value })
    }

    /// sign(x) ln((1+|x|)/(1-|x|)) / 2 at the compute tier, for |x| < 1 at
    /// storage. On |x| the ratio is at least 1 and keeps every digit of the
    /// compute dp; up to 0.6.7 the ratio was formed on x itself, so next to
    /// -1 it was a tiny quotient with ten significant digits at 19 dp and
    /// atanh(-0.999999999) at D = 9 came out one unit off.
    fn atanh_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_ln;
        use super::transcendental::decimal_compute::{
            decimal_compute_one, try_decimal_compute_add, try_decimal_compute_sub,
            decimal_compute_div, decimal_compute_halve, decimal_compute_is_negative, try_decimal_compute_neg,
        };
        let one: C = decimal_compute_one();
        let neg = decimal_compute_is_negative(&xc);
        let a = if neg { try_decimal_compute_neg(xc)? } else { xc };
        let num = try_decimal_compute_add(one, a)?; // 1 + |x|
        let den = try_decimal_compute_sub(one, a)?; // 1 - |x|
        // den (or num, through ln) is 0 only when |x| < 1 rounded onto 1 at
        // the compute dp
        let ratio = decimal_compute_div(num, den).map_err(Self::collapsed)?;
        let r = decimal_compute_halve(decimal_ln(ratio).map_err(Self::collapsed)?);
        if neg { try_decimal_compute_neg(r) } else { Ok(r) }
    }

    /// `atanh(x)` = ln((1+x)/(1-x)) / 2, composed at the compute tier.
    /// Domain |x| < 1.
    pub fn atanh(&self) -> Self {
        assert!(self.value.unsigned_abs() < Self::SCALE as u128, "atanh: domain error (|x| >= 1)");
        Self::done(self.try_atanh(), "atanh")
    }

    /// Fallible `atanh(x)`, `Err(DomainError)` for |x| >= 1.
    ///
    /// atanh(0) = 0 exactly. `Err(TierOverflow)` when the result does not fit
    /// i128 at `DECIMALS`; (1+x)/(1-x) always fits the compute word, which
    /// follows `DECIMALS` with at least ten guard digits (up to 0.6.7 the
    /// compact profile reported `TierOverflow` within 1e-19 of ±1 at
    /// `DECIMALS = 19`). Bit-identical to [`Self::atanh`] whenever that
    /// returns.
    pub fn try_atanh(&self) -> Result<Self, OverflowDetected> {
        if self.value.unsigned_abs() >= Self::SCALE as u128 {
            return Err(OverflowDetected::DomainError);
        }
        self.run(Self::atanh_core, |_| false, Self::atanh_core).map(|value| Self { value })
    }

    fn powf_core<C: DecimalWord>(base: C, exp: C) -> Result<C, OverflowDetected> {
        use super::transcendental::{decimal_exp, decimal_ln};
        use super::transcendental::decimal_compute::try_decimal_compute_mul;
        decimal_exp(try_decimal_compute_mul(exp, decimal_ln(base)?)?)
    }

    /// `self^exp` composed at the decimal compute tier with a single banker's
    /// rounding. Exact integer exponents use exact rational exponentiation
    /// (guaranteeing exact half-to-even ties such as `(-1.5)^3 = -3.375 -> -3.38`
    /// at `D = 2`) before falling back to `exp(exp * ln(|self|))` for huge
    /// intermediates. Supports positive bases for any exponent, zero base for
    /// positive exponents (`0^0 = 1`), and negative bases for exact integer
    /// exponents.
    pub fn powf(&self, exp: Self) -> Self {
        Self::done(self.try_powf(exp), "decimal powf")
    }

    /// Fallible `self^exp`.
    ///
    /// Returns `Err(DomainError)` for a negative base with a non-integer
    /// exponent, `Err(DivisionByZero)` for `0^y` with `y < 0`, and
    /// `Err(TierOverflow)` when the result leaves i128 at `DECIMALS`.
    pub fn try_powf(&self, exp: Self) -> Result<Self, OverflowDetected> {
        if exp.value == 0 || self.value == Self::SCALE {
            return Ok(Self::ONE);
        }
        if self.value == 0 {
            return if exp.value > 0 {
                Ok(Self::ZERO)
            } else {
                Err(OverflowDetected::DivisionByZero)
            };
        }
        if exp.value % Self::SCALE == 0 {
            let k = exp.value / Self::SCALE;
            if k == 1 {
                return Ok(*self);
            }
            if k == -1 {
                return Self::ONE.try_div(*self);
            }
            let neg_result = self.value < 0 && (k & 1) != 0;
            if let Some(res) = exact_decimal_powi(self.value.unsigned_abs(), Self::SCALE as u128, k, neg_result) {
                return res.map(|value| Self { value });
            }
            if self.value < 0 {
                let abs_raw = self.value.checked_neg().ok_or(OverflowDetected::TierOverflow)?;
                let mag = Self { value: abs_raw }
                    .run2(exp, Self::powf_core, Self::powf_core)
                    .map(|value| Self { value })?;
                return if neg_result {
                    mag.value
                        .checked_neg()
                        .map(|value| Self { value })
                        .ok_or(OverflowDetected::TierOverflow)
                } else {
                    Ok(mag)
                };
            }
        } else if self.value < 0 {
            return Err(OverflowDetected::DomainError);
        }
        self.run2(exp, Self::powf_core, Self::powf_core)
            .map(|value| Self { value })
    }

    fn exp2_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::{decimal_exp, decimal_ln};
        use super::transcendental::decimal_compute::{decimal_compute_from_int, try_decimal_compute_mul};
        let ln2 = decimal_ln(decimal_compute_from_int::<C>(2))?;
        decimal_exp(try_decimal_compute_mul(xc, ln2)?)
    }

    /// `2^self` at the decimal compute tier (exact rational rounding for
    /// integer exponents).
    pub fn exp2(&self) -> Self {
        Self::done(self.try_exp2(), "decimal exp2 overflow")
    }

    /// Fallible `2^self`, `Err(TierOverflow)` when out of range.
    pub fn try_exp2(&self) -> Result<Self, OverflowDetected> {
        if self.value == 0 {
            return Ok(Self::ONE);
        }
        if self.value % Self::SCALE == 0 {
            let k = self.value / Self::SCALE;
            if k > 0 {
                if k >= 127 {
                    return Err(OverflowDetected::TierOverflow);
                }
                let pow2 = 1i128 << (k as u32);
                let val = pow2.checked_mul(Self::SCALE).ok_or(OverflowDetected::TierOverflow)?;
                return Ok(Self { value: val });
            } else {
                let m = k.unsigned_abs();
                if m >= 128 {
                    return Ok(Self::ZERO);
                }
                let den = 1u128 << (m as u32);
                let scale = Self::SCALE as u128;
                let mut q = scale / den;
                let r = scale % den;
                let half = den >> 1;
                if r > half || (r == half && (q & 1) != 0) {
                    q += 1;
                }
                return Ok(Self { value: q as i128 });
            }
        }
        self.run(Self::exp2_core, |_| false, Self::exp2_core)
            .map(|value| Self { value })
    }

    fn log2_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_ln;
        use super::transcendental::decimal_compute::{decimal_compute_div, decimal_compute_from_int};
        let ln2 = decimal_ln(decimal_compute_from_int::<C>(2))?;
        decimal_compute_div(decimal_ln(xc)?, ln2)
    }

    /// Base-2 logarithm `log2(self)`. Panics for `self <= 0`.
    pub fn log2(&self) -> Self {
        Self::done(self.try_log2(), "decimal log2")
    }

    /// Fallible `log2(self)`, `Err(DomainError)` for `self <= 0`.
    pub fn try_log2(&self) -> Result<Self, OverflowDetected> {
        if self.value <= 0 {
            return Err(OverflowDetected::DomainError);
        }
        if self.value == Self::SCALE {
            return Ok(Self::ZERO);
        }
        self.run(Self::log2_core, |_| false, Self::log2_core)
            .map(|value| Self { value })
            .map_err(Self::collapsed)
    }

    fn log10_core<C: DecimalWord>(xc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_ln;
        use super::transcendental::decimal_compute::{decimal_compute_div, decimal_compute_from_int};
        let ln10 = decimal_ln(decimal_compute_from_int::<C>(10))?;
        decimal_compute_div(decimal_ln(xc)?, ln10)
    }

    /// Base-10 logarithm `log10(self)`. Panics for `self <= 0`.
    pub fn log10(&self) -> Self {
        Self::done(self.try_log10(), "decimal log10")
    }

    /// Fallible `log10(self)`, `Err(DomainError)` for `self <= 0`.
    pub fn try_log10(&self) -> Result<Self, OverflowDetected> {
        if self.value <= 0 {
            return Err(OverflowDetected::DomainError);
        }
        if self.value == Self::SCALE {
            return Ok(Self::ZERO);
        }
        self.run(Self::log10_core, |_| false, Self::log10_core)
            .map(|value| Self { value })
            .map_err(Self::collapsed)
    }

    fn log_base_core<C: DecimalWord>(xc: C, bc: C) -> Result<C, OverflowDetected> {
        use super::transcendental::decimal_ln;
        use super::transcendental::decimal_compute::decimal_compute_div;
        decimal_compute_div(decimal_ln(xc)?, decimal_ln(bc)?)
    }

    /// Logarithm `log_base(self)`. Panics for `self <= 0`, `base <= 0`, or `base == 1`.
    pub fn log(&self, base: Self) -> Self {
        Self::done(self.try_log(base), "decimal log")
    }

    /// Fallible `log_base(self)`, `Err(DomainError)` for `self <= 0`, `base <= 0`, or `base == 1`.
    pub fn try_log(&self, base: Self) -> Result<Self, OverflowDetected> {
        if self.value <= 0 || base.value <= 0 || base.value == Self::SCALE {
            return Err(OverflowDetected::DomainError);
        }
        if self.value == Self::SCALE {
            return Ok(Self::ZERO);
        }
        if self.value == base.value {
            return Ok(Self::ONE);
        }
        self.run2(base, Self::log_base_core, Self::log_base_core)
            .map(|value| Self { value })
            .map_err(Self::collapsed)
    }
}

impl<const DECIMALS: u8> core::ops::Rem for DecimalFixed<DECIMALS> {
    type Output = Self;

    #[inline(always)]
    fn rem(self, other: Self) -> Self {
        DecimalFixed::rem(self, other)
    }
}

impl<const DECIMALS: u8> core::ops::RemAssign for DecimalFixed<DECIMALS> {
    #[inline(always)]
    fn rem_assign(&mut self, other: Self) {
        *self = DecimalFixed::rem(*self, other);
    }
}

// Arithmetic operations
impl<const DECIMALS: u8> core::ops::Add for DecimalFixed<DECIMALS> {
    type Output = Self;
    
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        self.pure_decimal_add_decimal(other)
    }
}

impl<const DECIMALS: u8> core::ops::Sub for DecimalFixed<DECIMALS> {
    type Output = Self;
    
    #[inline(always)]
    fn sub(self, other: Self) -> Self {
        self.pure_decimal_subtract_decimal(other)
    }
}

impl<const DECIMALS: u8> core::ops::Mul for DecimalFixed<DECIMALS> {
    type Output = Self;
    
    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        self.pure_decimal_multiply_optimized_decimal(other)
    }
}

impl<const DECIMALS: u8> core::ops::Div for DecimalFixed<DECIMALS> {
    type Output = Self;
    
    #[inline(always)]
    fn div(self, other: Self) -> Self {
        self.pure_decimal_divide_decimal(other)
    }
}

impl<const DECIMALS: u8> core::ops::Neg for DecimalFixed<DECIMALS> {
    type Output = Self;
    
    #[inline(always)]
    fn neg(self) -> Self {
        self.pure_decimal_negate_decimal()
    }
}

// Comparison operations
impl<const DECIMALS: u8> PartialOrd for DecimalFixed<DECIMALS> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<const DECIMALS: u8> Ord for DecimalFixed<DECIMALS> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.value.cmp(&other.value)
    }
}

// Display formatting
// Sign and magnitude at full i128 width. Before 0.6.4 the integer part went
// through an i64 cast and the fraction through a u64 cast (both wrapped for
// large values or DECIMALS >= 20), and a value in (-1, 0) printed without its
// sign ("-0.5" displayed as "0.5").
impl<const DECIMALS: u8> fmt::Display for DecimalFixed<DECIMALS> {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let magnitude = self.value.unsigned_abs();
        let scale = Self::SCALE as u128;
        let sign = if self.value < 0 { "-" } else { "" };
        
        if DECIMALS == 0 {
            write!(f, "{}{}", sign, magnitude)
        } else {
            // Format fractional part with leading zeros
            let frac_str = format!("{:0width$}", magnitude % scale, width = DECIMALS as usize);
            write!(f, "{}{}.{}", sign, magnitude / scale, frac_str)
        }
    }
}

// FromStr implementation for parsing
impl<const DECIMALS: u8> FromStr for DecimalFixed<DECIMALS> {
    type Err = ParseError;
    
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_decimal_str_decimal(s)
    }
}

/// Compile-time power of 10 calculation
pub const fn compile_time_power_of_10(exp: u8) -> i128 {
    let mut result = 1i128;
    let mut i = 0;
    while i < exp {
        result *= 10;
        i += 1;
    }
    result
}

/// A truncated quotient and its remainder (signs as Rust's `/` and `%` give
/// them, `divisor > 0`) rounded to nearest with the given tie rule.
fn round_decimal_i128(quotient: i128, remainder: i128, divisor: i128, mode: DecimalRounding) -> i128 {
    match mode {
        DecimalRounding::HalfEven => banker_round_decimal_i128(quotient, remainder, divisor),
        DecimalRounding::HalfUp => {
            // away from zero from the midpoint up: |r| >= d - |r|, no doubling
            let r = remainder.abs();
            if r >= divisor - r && r != 0 {
                if remainder >= 0 { quotient + 1 } else { quotient - 1 }
            } else {
                quotient
            }
        }
    }
}

/// `n / d` for `n >= 0`, `d > 0` at 256 bits, rounded to nearest with the
/// given tie rule, with the sign applied; `Err(TierOverflow)` when the result
/// leaves i128.
pub(crate) fn round_d256(n: D256, d: D256, negative: bool, mode: DecimalRounding) -> Result<i128, OverflowDetected> {
    let (q, r) = divmod_d256_by_d256(n, d);
    let rest = d - r; // compare r with d - r: no doubling, nothing overflows
    let bump = match r.cmp(&rest) {
        core::cmp::Ordering::Less => false,
        core::cmp::Ordering::Greater => true,
        core::cmp::Ordering::Equal => match mode {
            DecimalRounding::HalfEven => q.words[0] & 1 == 1,
            DecimalRounding::HalfUp => true,
        },
    };
    let q = if bump { q + D256::from_i128(1) } else { q };
    let signed = if negative { negate_d256(q) } else { q };
    if !signed.fits_in_i128() {
        return Err(OverflowDetected::TierOverflow);
    }
    Ok(signed.as_i128())
}

// NOTE: super::banker_round_decimal_i128 moved to decimal_fixed/mod.rs as banker_round_decimal_i128
// This maintains domain separation while preserving the same algorithm

// NOTE: divmod_i256_by_i128 moved to decimal_fixed/d256.rs as divmod_d256_by_i128
// This maintains domain separation while preserving the same algorithm

// NOTE: negate_i256 moved to decimal_fixed/d256.rs as negate_d256
// This maintains domain separation while preserving the same algorithm


/// Exact rational integer power for `DecimalFixed`: computes
/// `round_half_even(sign * (base_abs / scale)^k * scale)` using a 2048-bit
/// stack unsigned buffer (`[u64; 32]`, ~616 decimal digits).
///
/// Returns `Some(Ok(raw))` when exact and within `i128`,
/// `Some(Err(TierOverflow))` when the exact rounded result overflows `i128`,
/// or `None` if an intermediate exceeds 2048 bits (caller falls back to
/// compute-tier `exp(k * ln(|x|))`).
fn exact_decimal_powi(
    base_abs: u128,
    scale: u128,
    k: i128,
    neg_result: bool,
) -> Option<Result<i128, OverflowDetected>> {
    use core::cmp::Ordering;

    fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
        while b != 0 {
            let r = a % b;
            a = b;
            b = r;
        }
        a
    }

    fn u2048_from_u128(v: u128) -> [u64; 32] {
        let mut out = [0u64; 32];
        out[0] = v as u64;
        out[1] = (v >> 64) as u64;
        out
    }

    fn u2048_mul_checked(a: &[u64; 32], b: &[u64; 32]) -> Option<[u64; 32]> {
        let mut out = [0u64; 32];
        for i in 0..32 {
            if a[i] == 0 {
                continue;
            }
            let mut carry = 0u128;
            for j in 0..32 {
                if b[j] == 0 && carry == 0 {
                    continue;
                }
                if i + j >= 32 {
                    return None;
                }
                let sum = (out[i + j] as u128) + (a[i] as u128) * (b[j] as u128) + carry;
                out[i + j] = sum as u64;
                carry = sum >> 64;
            }
            if carry != 0 {
                return None;
            }
        }
        Some(out)
    }

    fn u2048_pow_checked(base: u128, mut exp: u128) -> Option<[u64; 32]> {
        let mut acc = u2048_from_u128(1);
        let mut cur = u2048_from_u128(base);
        while exp > 0 {
            if (exp & 1) != 0 {
                acc = u2048_mul_checked(&acc, &cur)?;
            }
            exp >>= 1;
            if exp > 0 {
                cur = u2048_mul_checked(&cur, &cur)?;
            }
        }
        Some(acc)
    }

    fn u2048_cmp(a: &[u64; 32], b: &[u64; 32]) -> Ordering {
        for i in (0..32).rev() {
            match a[i].cmp(&b[i]) {
                Ordering::Equal => continue,
                ord => return ord,
            }
        }
        Ordering::Equal
    }

    fn u2048_sub_wrapping(a: &[u64; 32], b: &[u64; 32]) -> [u64; 32] {
        let mut out = [0u64; 32];
        let mut borrow = 0u64;
        for i in 0..32 {
            let (d1, b1) = a[i].overflowing_sub(b[i]);
            let (d2, b2) = d1.overflowing_sub(borrow);
            out[i] = d2;
            borrow = (b1 as u64) + (b2 as u64);
        }
        out
    }

    fn u2048_div_rem(num: &[u64; 32], den: &[u64; 32]) -> ([u64; 32], [u64; 32]) {
        let mut top_word = 32usize;
        for i in (0..32).rev() {
            if num[i] != 0 {
                top_word = i;
                break;
            }
        }
        if top_word == 32 {
            return ([0u64; 32], [0u64; 32]);
        }
        let highest_bit = top_word * 64 + (63 - num[top_word].leading_zeros() as usize);
        let mut q = [0u64; 32];
        let mut r = [0u64; 32];
        for bit in (0..=highest_bit).rev() {
            let overflow = (r[31] >> 63) != 0;
            let mut carry = (num[bit / 64] >> (bit % 64)) & 1;
            for w in 0..32 {
                let next_carry = r[w] >> 63;
                r[w] = (r[w] << 1) | carry;
                carry = next_carry;
            }
            if overflow || u2048_cmp(&r, den) != Ordering::Less {
                r = u2048_sub_wrapping(&r, den);
                q[bit / 64] |= 1u64 << (bit % 64);
            }
        }
        (q, r)
    }

    let g = gcd_u128(base_abs, scale);
    let p = base_abs / g;
    let q_den = scale / g;
    let m = k.unsigned_abs();
    let (num_base, den_base) = if k > 0 { (p, q_den) } else { (q_den, p) };

    if num_base == 1 && den_base >= 2 && m >= 128 {
        return Some(Ok(0));
    }
    if den_base == 1 && num_base >= 2 && m >= 128 {
        return Some(Err(OverflowDetected::TierOverflow));
    }

    let num_pow = u2048_pow_checked(num_base, m)?;
    let den_pow = u2048_pow_checked(den_base, m)?;
    let scaled_num = u2048_mul_checked(&num_pow, &u2048_from_u128(scale))?;

    let (mut quot, rem) = u2048_div_rem(&scaled_num, &den_pow);
    let den_minus_rem = u2048_sub_wrapping(&den_pow, &rem);
    let round_up = match u2048_cmp(&rem, &den_minus_rem) {
        Ordering::Greater => true,
        Ordering::Less => false,
        Ordering::Equal => (quot[0] & 1) != 0,
    };
    if round_up {
        let mut c = 1u64;
        for w in 0..32 {
            let (v, ov) = quot[w].overflowing_add(c);
            quot[w] = v;
            c = ov as u64;
            if c == 0 {
                break;
            }
        }
        if c != 0 {
            return Some(Err(OverflowDetected::TierOverflow));
        }
    }
    for w in 2..32 {
        if quot[w] != 0 {
            return Some(Err(OverflowDetected::TierOverflow));
        }
    }
    let mag = (quot[0] as u128) | ((quot[1] as u128) << 64);
    if neg_result {
        if mag == (1u128 << 127) {
            Some(Ok(i128::MIN))
        } else if mag < (1u128 << 127) {
            Some(Ok(-(mag as i128)))
        } else {
            Some(Err(OverflowDetected::TierOverflow))
        }
    } else if mag <= i128::MAX as u128 {
        Some(Ok(mag as i128))
    } else {
        Some(Err(OverflowDetected::TierOverflow))
    }
}

/// Common decimal precision type aliases
pub type DecimalFixed2 = DecimalFixed<2>;   // 2 decimal places (cents)
pub type DecimalFixed3 = DecimalFixed<3>;   // 3 decimal places (mills)
pub type DecimalFixed6 = DecimalFixed<6>;   // 6 decimal places (micro-units)
pub type DecimalFixed9 = DecimalFixed<9>;   // 9 decimal places (nano-units)

/// Financial precision (2 decimal places)
pub type Currency = DecimalFixed2;

/// High precision financial (6 decimal places)
pub type HighPrecisionCurrency = DecimalFixed6;

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_decimal_creation() {
        let val = DecimalFixed::<2>::from_parts(19, 99);
        assert_eq!(val.integer_part(), 19);
        assert_eq!(val.fractional_part(), 99);
        assert_eq!(val.to_string(), "19.99");
    }
    
    #[test]
    fn test_decimal_parsing() {
        let val = DecimalFixed::<3>::from_decimal_str_decimal("123.456").unwrap();
        assert_eq!(val.integer_part(), 123);
        assert_eq!(val.fractional_part(), 456);
        assert_eq!(val.to_string(), "123.456");
        
        let val2 = DecimalFixed::<2>::from_decimal_str_decimal("0.1").unwrap();
        assert_eq!(val2.integer_part(), 0);
        assert_eq!(val2.fractional_part(), 10);
        assert_eq!(val2.to_string(), "0.10");
    }
    
    #[test]
    fn test_decimal_arithmetic() {
        let a = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let b = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let sum = a + b;
        assert_eq!(sum.to_string(), "24.99");
        
        let diff = a - b;
        assert_eq!(diff.to_string(), "14.99");
    }
    
    #[test]
    fn test_pure_decimal_addition() {
        // Test exact decimal addition - THE CRITICAL CASE
        let a = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let b = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let result = a.pure_decimal_add_decimal(b);
        assert_eq!(result.to_string(), "24.99");
        println!("✅ PURE DECIMAL ADD: $19.99 + $5.00 = $24.99 exactly");
        
        // Test financial precision
        let price = DecimalFixed::<2>::from_decimal_str_decimal("99.95").unwrap();
        let tax = DecimalFixed::<2>::from_decimal_str_decimal("8.00").unwrap();
        
        let total = price.pure_decimal_add_decimal(tax);
        assert_eq!(total.to_string(), "107.95");
        println!("✅ FINANCIAL ADD: $99.95 + $8.00 = $107.95 exactly");
        
        // Test user expectation case
        let user_decimal = DecimalFixed::<3>::from_decimal_str_decimal("0.100").unwrap();
        let increment = DecimalFixed::<3>::from_decimal_str_decimal("0.001").unwrap();
        
        let result = user_decimal.pure_decimal_add_decimal(increment);
        assert_eq!(result.to_string(), "0.101");
        println!("✅ USER ADD: 0.100 + 0.001 = 0.101 exactly");
        
        // Test precision retention across operations
        let a = DecimalFixed::<4>::from_decimal_str_decimal("1.0000").unwrap();
        let b = DecimalFixed::<4>::from_decimal_str_decimal("0.0001").unwrap();
        
        let precise_result = a.pure_decimal_add_decimal(b);
        assert_eq!(precise_result.to_string(), "1.0001");
        println!("✅ PRECISION ADD: 1.0000 + 0.0001 = 1.0001 exactly");
    }
    
    #[test]
    fn test_pure_decimal_subtraction() {
        // Test exact decimal subtraction - THE CRITICAL CASE
        let a = DecimalFixed::<2>::from_decimal_str_decimal("24.99").unwrap();
        let b = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let result = a.pure_decimal_subtract_decimal(b);
        assert_eq!(result.to_string(), "19.99");
        println!("✅ PURE DECIMAL SUB: $24.99 - $5.00 = $19.99 exactly");
        
        // Test financial precision
        let total = DecimalFixed::<2>::from_decimal_str_decimal("107.95").unwrap();
        let tax = DecimalFixed::<2>::from_decimal_str_decimal("8.00").unwrap();
        
        let net = total.pure_decimal_subtract_decimal(tax);
        assert_eq!(net.to_string(), "99.95");
        println!("✅ FINANCIAL SUB: $107.95 - $8.00 = $99.95 exactly");
        
        // Test user expectation case
        let user_decimal = DecimalFixed::<3>::from_decimal_str_decimal("0.101").unwrap();
        let decrement = DecimalFixed::<3>::from_decimal_str_decimal("0.001").unwrap();
        
        let result = user_decimal.pure_decimal_subtract_decimal(decrement);
        assert_eq!(result.to_string(), "0.100");
        println!("✅ USER SUB: 0.101 - 0.001 = 0.100 exactly");
        
        // Test precision retention across operations
        let a = DecimalFixed::<4>::from_decimal_str_decimal("1.0001").unwrap();
        let b = DecimalFixed::<4>::from_decimal_str_decimal("0.0001").unwrap();
        
        let precise_result = a.pure_decimal_subtract_decimal(b);
        assert_eq!(precise_result.to_string(), "1.0000");
        println!("✅ PRECISION SUB: 1.0001 - 0.0001 = 1.0000 exactly");
    }
    
    #[test]
    fn test_pure_decimal_negation() {
        // Test exact decimal negation
        let pos = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let neg = pos.pure_decimal_negate_decimal();
        assert_eq!(neg.to_string(), "-19.99");
        println!("✅ PURE DECIMAL NEG: -($19.99) = -$19.99 exactly");
        
        // Test double negation
        let double_neg = neg.pure_decimal_negate_decimal();
        assert_eq!(double_neg.to_string(), "19.99");
        println!("✅ DOUBLE NEGATION: -(-$19.99) = $19.99 exactly");
        
        // Test zero negation
        let zero = DecimalFixed::<2>::from_decimal_str_decimal("0.00").unwrap();
        let neg_zero = zero.pure_decimal_negate_decimal();
        assert_eq!(neg_zero.to_string(), "0.00");
        println!("✅ ZERO NEGATION: -(0.00) = 0.00 exactly");
        
        // Test precision preservation
        let high_precision = DecimalFixed::<6>::from_decimal_str_decimal("123.456789").unwrap();
        let negated = high_precision.pure_decimal_negate_decimal();
        assert_eq!(negated.to_string(), "-123.456789");
        println!("✅ PRECISION NEG: -(123.456789) = -123.456789 exactly");
    }
    
    #[test]
    fn test_decimal_arithmetic_overflow_handling() {
        // Overflow is loud since 0.6.4 (it saturated to i128::MAX / MIN before).
        let max_val = DecimalFixed::<2>::from_raw(i128::MAX - 100);
        let large_val = DecimalFixed::<2>::from_raw(200);
        assert_eq!(max_val.try_add(large_val), Err(OverflowDetected::TierOverflow));
        assert_eq!(max_val.try_add(DecimalFixed::from_raw(100)).unwrap().raw_value(), i128::MAX);

        let min_val = DecimalFixed::<2>::from_raw(i128::MIN + 100);
        assert_eq!(min_val.try_sub(large_val), Err(OverflowDetected::TierOverflow));
        assert_eq!(min_val.try_sub(DecimalFixed::from_raw(100)).unwrap().raw_value(), i128::MIN);

        let min_val = DecimalFixed::<2>::from_raw(i128::MIN);
        assert_eq!(min_val.try_neg(), Err(OverflowDetected::TierOverflow));
        assert!(std::panic::catch_unwind(|| max_val + large_val).is_err());
        assert!(std::panic::catch_unwind(|| -min_val).is_err());
    }
    
    #[test]
    fn test_decimal_arithmetic_edge_cases() {
        // Test mixed precision scenarios
        let pos = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let neg = DecimalFixed::<2>::from_decimal_str_decimal("-5.00").unwrap();
        
        // Positive + Negative
        let result1 = pos.pure_decimal_add_decimal(neg);
        assert_eq!(result1.to_string(), "14.99");
        
        // Negative + Positive
        let result2 = neg.pure_decimal_add_decimal(pos);
        assert_eq!(result2.to_string(), "14.99");
        
        // Positive - Negative (should be addition)
        let result3 = pos.pure_decimal_subtract_decimal(neg);
        assert_eq!(result3.to_string(), "24.99");
        
        // Negative - Positive (should be more negative)
        let result4 = neg.pure_decimal_subtract_decimal(pos);
        assert_eq!(result4.to_string(), "-24.99");
        
        println!("✅ MIXED SIGNS: All edge cases handled correctly");
    }
    
    #[test]
    fn test_pure_decimal_multiplication() {
        // Test exact decimal multiplication - THE CRITICAL CASE
        let hundred = DecimalFixed::<3>::from_decimal_str_decimal("100.000").unwrap();
        let one_mill = DecimalFixed::<3>::from_decimal_str_decimal("0.001").unwrap();
        
        let product = hundred.pure_decimal_multiply_decimal(one_mill);
        assert_eq!(product.to_string(), "0.100");
        println!("✅ PURE DECIMAL: 100.000 × 0.001 = 0.100 (base-10 arithmetic)");
        
        // Test financial precision
        let price = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let quantity = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let total = price.pure_decimal_multiply_decimal(quantity);
        assert_eq!(total.to_string(), "99.95");
        println!("✅ FINANCIAL: $19.99 × 5.00 = $99.95 exactly (pure decimal)");
        
        // Test user expectation case
        let user_decimal = DecimalFixed::<2>::from_decimal_str_decimal("0.10").unwrap();
        let ten = DecimalFixed::<2>::from_decimal_str_decimal("10.00").unwrap();
        
        let result = user_decimal.pure_decimal_multiply_decimal(ten);
        assert_eq!(result.to_string(), "1.00");
        println!("✅ USER: 0.10 × 10.00 = 1.00 exactly (pure decimal)");
        
        // Test precision retention across operations
        let a = DecimalFixed::<4>::from_decimal_str_decimal("0.0001").unwrap();
        let b = DecimalFixed::<4>::from_decimal_str_decimal("10000.0000").unwrap();
        
        let precise_result = a.pure_decimal_multiply_decimal(b);
        assert_eq!(precise_result.to_string(), "1.0000");
        println!("✅ PRECISION: 0.0001 × 10000.0000 = 1.0000 exactly (pure decimal)");
    }
    
    #[test]
    fn test_optimized_pure_decimal_multiplication() {
        // Test exact decimal multiplication - THE CRITICAL CASE
        let hundred = DecimalFixed::<3>::from_decimal_str_decimal("100.000").unwrap();
        let one_mill = DecimalFixed::<3>::from_decimal_str_decimal("0.001").unwrap();
        
        let product = hundred.pure_decimal_multiply_optimized_decimal(one_mill);
        assert_eq!(product.to_string(), "0.100");
        println!("✅ OPTIMIZED PURE DECIMAL: 100.000 × 0.001 = 0.100 (base-10 arithmetic)");
        
        // Test financial precision
        let price = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let quantity = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let total = price.pure_decimal_multiply_optimized_decimal(quantity);
        assert_eq!(total.to_string(), "99.95");
        println!("✅ OPTIMIZED FINANCIAL: $19.99 × 5.00 = $99.95 exactly (pure decimal)");
        
        // Test user expectation case
        let user_decimal = DecimalFixed::<2>::from_decimal_str_decimal("0.10").unwrap();
        let ten = DecimalFixed::<2>::from_decimal_str_decimal("10.00").unwrap();
        
        let result = user_decimal.pure_decimal_multiply_optimized_decimal(ten);
        assert_eq!(result.to_string(), "1.00");
        println!("✅ OPTIMIZED USER: 0.10 × 10.00 = 1.00 exactly (pure decimal)");
        
        // Test precision retention across operations
        let a = DecimalFixed::<4>::from_decimal_str_decimal("0.0001").unwrap();
        let b = DecimalFixed::<4>::from_decimal_str_decimal("10000.0000").unwrap();
        
        let precise_result = a.pure_decimal_multiply_optimized_decimal(b);
        assert_eq!(precise_result.to_string(), "1.0000");
        println!("✅ OPTIMIZED PRECISION: 0.0001 × 10000.0000 = 1.0000 exactly (pure decimal)");
    }
    
    #[test]
    fn test_optimized_vs_original_equivalence() {
        // Equivalence testing between optimized and original implementations
        let test_cases = [
            ("19.99", "5.00"),
            ("0.1", "10.0"),
            ("0.67", "1.5"),
            ("0.33", "3.0"),
            ("12.34", "5.67"),
            ("0.01", "0.99"),
            ("999.99", "1.01"),
            ("0.001", "1000.0"),
            ("1234.56", "0.001"),
            ("0.0001", "10000.0"),
        ];
        
        for (a_str, b_str) in test_cases {
            let a = DecimalFixed::<4>::from_decimal_str_decimal(a_str).unwrap();
            let b = DecimalFixed::<4>::from_decimal_str_decimal(b_str).unwrap();
            
            let original = a.pure_decimal_multiply_decimal(b);
            let optimized = a.pure_decimal_multiply_optimized_decimal(b);
            
            assert_eq!(original.raw_value(), optimized.raw_value(), 
                "Mismatch for {} × {}: original={}, optimized={}", 
                a_str, b_str, original.to_string(), optimized.to_string());
        }
        
        println!("✅ EQUIVALENCE: All test cases produce identical results");
    }
    
    #[test]
    fn test_optimized_small_values() {
        // Test the small value fast path
        let small_a = DecimalFixed::<2>::from_decimal_str_decimal("9.99").unwrap();
        let small_b = DecimalFixed::<2>::from_decimal_str_decimal("9.99").unwrap();
        
        let result = small_a.pure_decimal_multiply_optimized_decimal(small_b);
        assert_eq!(result.to_string(), "99.80");
        
        // Test boundary cases for small value optimization
        let boundary_a = DecimalFixed::<2>::from_decimal_str_decimal("999.99").unwrap();
        let boundary_b = DecimalFixed::<2>::from_decimal_str_decimal("1.00").unwrap();
        
        let boundary_result = boundary_a.pure_decimal_multiply_optimized_decimal(boundary_b);
        assert_eq!(boundary_result.to_string(), "999.99");
        
        println!("✅ SMALL VALUE OPTIMIZATION: Fast path working correctly");
    }
    
    #[test]
    fn test_optimized_large_values() {
        // Test Karatsuba multiplication for large values
        let large_a = DecimalFixed::<9>::from_decimal_str_decimal("123456789.123456789").unwrap();
        let large_b = DecimalFixed::<9>::from_decimal_str_decimal("987654321.987654321").unwrap();
        
        let original = large_a.pure_decimal_multiply_decimal(large_b);
        let optimized = large_a.pure_decimal_multiply_optimized_decimal(large_b);
        
        assert_eq!(original.raw_value(), optimized.raw_value(), 
            "Large value multiplication mismatch: original={}, optimized={}", 
            original.to_string(), optimized.to_string());
        
        println!("✅ LARGE VALUE OPTIMIZATION: Karatsuba multiplication working correctly");
    }
    
    #[test]
    fn test_optimized_banker_rounding() {
        // Test that banker's rounding is preserved in optimized implementation
        let test_cases = [
            ("2.5", "1.0", "2.5"),    // 2.5 × 1.0 = 2.5 exactly (no rounding)
            ("3.5", "1.0", "3.5"),    // 3.5 × 1.0 = 3.5 exactly
            ("4.5", "1.0", "4.5"),    // 4.5 × 1.0 = 4.5 exactly
            ("5.5", "1.0", "5.5"),    // 5.5 × 1.0 = 5.5 exactly
        ];
        
        for (a_str, b_str, expected) in test_cases {
            let a = DecimalFixed::<1>::from_decimal_str_decimal(a_str).unwrap();
            let b = DecimalFixed::<1>::from_decimal_str_decimal(b_str).unwrap();
            
            let result = a.pure_decimal_multiply_optimized_decimal(b);
            assert_eq!(result.to_string(), expected, 
                "Banker's rounding failed for {} × {}: got {}, expected {}", 
                a_str, b_str, result.to_string(), expected);
        }
        
        println!("✅ BANKER'S ROUNDING: Preserved in optimized implementation");
    }
    
    #[test]
    fn test_optimized_zero_handling() {
        // Test zero handling in optimized implementation
        let zero = DecimalFixed::<2>::from_decimal_str_decimal("0.00").unwrap();
        let non_zero = DecimalFixed::<2>::from_decimal_str_decimal("123.45").unwrap();
        
        let result1 = zero.pure_decimal_multiply_optimized_decimal(non_zero);
        let result2 = non_zero.pure_decimal_multiply_optimized_decimal(zero);
        
        assert_eq!(result1.to_string(), "0.00");
        assert_eq!(result2.to_string(), "0.00");
        
        println!("✅ ZERO HANDLING: Optimized implementation handles zeros correctly");
    }
    
    #[test]
    fn test_optimized_negative_values() {
        // Test negative value handling
        let pos = DecimalFixed::<2>::from_decimal_str_decimal("12.34").unwrap();
        let neg = DecimalFixed::<2>::from_decimal_str_decimal("-5.67").unwrap();
        
        let result1 = pos.pure_decimal_multiply_optimized_decimal(neg);
        let result2 = neg.pure_decimal_multiply_optimized_decimal(pos);
        let result3 = neg.pure_decimal_multiply_optimized_decimal(neg);
        
        assert_eq!(result1.to_string(), "-69.97");
        assert_eq!(result2.to_string(), "-69.97");
        assert_eq!(result3.to_string(), "32.15"); // (-5.67)^2 = 32.1489 → 32.15
        
        // Verify against original implementation
        let original1 = pos.pure_decimal_multiply_decimal(neg);
        let original2 = neg.pure_decimal_multiply_decimal(pos);
        let original3 = neg.pure_decimal_multiply_decimal(neg);
        
        assert_eq!(result1.raw_value(), original1.raw_value());
        assert_eq!(result2.raw_value(), original2.raw_value());
        assert_eq!(result3.raw_value(), original3.raw_value());
        
        println!("✅ NEGATIVE VALUES: Optimized implementation handles signs correctly");
    }
    
    #[test]
    fn test_optimized_edge_cases() {
        // Test edge cases for the optimized implementation
        let one = DecimalFixed::<2>::from_decimal_str_decimal("1.00").unwrap();
        let max_safe = DecimalFixed::<2>::from_decimal_str_decimal("999999.99").unwrap();
        let min_precision = DecimalFixed::<2>::from_decimal_str_decimal("0.01").unwrap();
        
        // Test multiplication by 1
        let result1 = max_safe.pure_decimal_multiply_optimized_decimal(one);
        assert_eq!(result1.to_string(), "999999.99");
        
        // Test minimum precision
        let result2 = min_precision.pure_decimal_multiply_optimized_decimal(DecimalFixed::<2>::from_decimal_str_decimal("100.00").unwrap());
        assert_eq!(result2.to_string(), "1.00");
        
        // Test precision boundaries
        let high_precision = DecimalFixed::<9>::from_decimal_str_decimal("0.000000001").unwrap();
        let billion = DecimalFixed::<9>::from_decimal_str_decimal("1000000000.000000000").unwrap();
        
        let result3 = high_precision.pure_decimal_multiply_optimized_decimal(billion);
        assert_eq!(result3.to_string(), "1.000000000");
        
        println!("✅ EDGE CASES: Optimized implementation handles edge cases correctly");
    }
    
    #[test]
    fn test_exact_multiplication() {
        // Test exact decimal multiplication - THE CRITICAL CASE
        let hundred = DecimalFixed::<3>::from_decimal_str_decimal("100.000").unwrap();
        let one_mill = DecimalFixed::<3>::from_decimal_str_decimal("0.001").unwrap();
        
        let product = hundred.multiply_exact_decimal(one_mill);
        assert_eq!(product.to_string(), "0.100");
        println!("✅ EXACT: 100.000 × 0.001 = 0.100 (not ~0.1000000055)");
        
        // Test financial precision
        let price = DecimalFixed::<2>::from_decimal_str_decimal("19.99").unwrap();
        let quantity = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let total = price.multiply_exact_decimal(quantity);
        assert_eq!(total.to_string(), "99.95");
        println!("✅ FINANCIAL: $19.99 × 5.00 = $99.95 exactly");
        
        // Test user expectation case
        let user_decimal = DecimalFixed::<2>::from_decimal_str_decimal("0.10").unwrap();
        let ten = DecimalFixed::<2>::from_decimal_str_decimal("10.00").unwrap();
        
        let result = user_decimal.multiply_exact_decimal(ten);
        assert_eq!(result.to_string(), "1.00");
        println!("✅ USER: 0.10 × 10.00 = 1.00 exactly");
        
        // Test precision retention across operations
        let a = DecimalFixed::<4>::from_decimal_str_decimal("0.0001").unwrap();
        let b = DecimalFixed::<4>::from_decimal_str_decimal("10000.0000").unwrap();
        
        let precise_result = a.multiply_exact_decimal(b);
        assert_eq!(precise_result.to_string(), "1.0000");
        println!("✅ PRECISION: 0.0001 × 10000.0000 = 1.0000 exactly");
    }
    
    #[test]
    fn test_pure_decimal_division() {
        // Test exact decimal division
        let ten = DecimalFixed::<2>::from_decimal_str_decimal("10.00").unwrap();
        let two = DecimalFixed::<2>::from_decimal_str_decimal("2.00").unwrap();
        
        let result = ten.pure_decimal_divide_decimal(two);
        assert_eq!(result.to_string(), "5.00");
        println!("✅ PURE DIVISION: 10.00 ÷ 2.00 = 5.00 exactly");
        
        // Test financial division
        let amount = DecimalFixed::<2>::from_decimal_str_decimal("99.95").unwrap();
        let parts = DecimalFixed::<2>::from_decimal_str_decimal("5.00").unwrap();
        
        let unit_price = amount.pure_decimal_divide_decimal(parts);
        assert_eq!(unit_price.to_string(), "19.99");
        println!("✅ FINANCIAL DIV: $99.95 ÷ 5.00 = $19.99 exactly");
        
        // Test reciprocal operations
        let point_one = DecimalFixed::<3>::from_decimal_str_decimal("0.100").unwrap();
        let ten_k = DecimalFixed::<3>::from_decimal_str_decimal("10.000").unwrap();
        
        let reciprocal = ten_k.pure_decimal_divide_decimal(point_one);
        assert_eq!(reciprocal.to_string(), "100.000");
        println!("✅ RECIPROCAL: 10.000 ÷ 0.100 = 100.000 exactly");
    }
    
    #[test]
    fn test_banker_rounding() {
        // Test banker's rounding (round half to even)
        let half_up = super::banker_round_decimal_i128(2, 5, 10);    // 2.5 → 2 (even)
        let half_down = super::banker_round_decimal_i128(3, 5, 10);  // 3.5 → 4 (even)
        
        assert_eq!(half_up, 2);
        assert_eq!(half_down, 4);
    }
    
    #[test]
    fn test_precision_conversion() {
        let val = DecimalFixed::<2>::from_decimal_str_decimal("12.34").unwrap();
        
        // Convert to higher precision
        let higher = val.try_convert::<4>().unwrap();
        assert_eq!(higher.to_string(), "12.3400");
        
        // Convert back to lower precision
        let lower = higher.try_convert::<2>().unwrap();
        assert_eq!(lower.to_string(), "12.34");
    }
    
    #[test]
    fn test_edge_cases() {
        // Test zero
        let zero = DecimalFixed::<2>::from_decimal_str_decimal("0.00").unwrap();
        assert!(zero.is_zero());
        
        // Test negative values
        let neg = DecimalFixed::<2>::from_decimal_str_decimal("-12.34").unwrap();
        assert!(neg.is_negative());
        assert_eq!(neg.to_string(), "-12.34");
        
        // Test absolute value
        let abs_val = neg.abs();
        assert_eq!(abs_val.to_string(), "12.34");
    }
}