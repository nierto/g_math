//! The scalar fixed-point type: [`Fixed<S, F>`](Fixed) and its methods.
//!
//! Arithmetic operators and transcendentals work directly on the raw
//! Q-format integer; the transcendentals compute one tier above storage and
//! round once.

use core::fmt;
use core::ops::{Add, Sub, Mul, Div, Neg, AddAssign, SubAssign, MulAssign, DivAssign};

use crate::fixed_point::canonical::{
    LazyExpr, StackValue, evaluate, evaluate_in, gmath_parse_in, CompactShadow, FascFormat,
};
use crate::fixed_point::fixed_num::{Compute, FixedNum};
pub use crate::fixed_point::fixed_num::Fixed;
use crate::fixed_point::width::{Storage, WideInt};
use crate::fixed_point::domains::binary_fixed::transcendental::sure;
use crate::fixed_point::domains::binary_fixed::transcendental::sin_cos_tier_n_plus_1::sincos_q64_64_native;
pub use crate::fixed_point::core_types::errors::OverflowDetected;

/// Convert a signed `I1024` raw value at `src_f` fractional bits into storage
/// word `S2` at `dst_f` fractional bits: exact shift when `dst_f >= src_f`,
/// single nearest-ties-+∞ rounding when `dst_f < src_f`, `Err(TierOverflow)`
/// if the result does not fit `S2`.
pub(crate) fn convert_i1024_raw<S2: Storage>(
    val: crate::fixed_point::I1024,
    src_f: u32,
    dst_f: u32,
) -> Result<S2, OverflowDetected> {
    use crate::fixed_point::I1024;
    let res = if dst_f > src_f {
        let sh = dst_f - src_f;
        if val != I1024::ZERO && val.magnitude_bit_length() + sh > 1023 {
            return Err(OverflowDetected::TierOverflow);
        }
        val.shl_bits(sh)
    } else if dst_f == src_f {
        val
    } else {
        let sh = src_f - dst_f;
        if sh >= 1024 {
            I1024::ZERO
        } else {
            let bump = if val.bit(sh - 1) { I1024::one() } else { I1024::ZERO };
            val.shr_bits(sh) + bump
        }
    };
    i1024_to_storage_checked::<S2>(res)
}

/// Range-checked conversion from `I1024` to any `Storage` word (`i32`..`I512`).
pub(crate) fn i1024_to_storage_checked<S2: Storage>(
    v: crate::fixed_point::I1024,
) -> Result<S2, OverflowDetected> {
    let bits = S2::BITS;
    let n_words = ((bits + 63) / 64) as usize;
    let sign_word = if bits == 32 {
        let lo = v.words[0] as i64;
        if (lo as i32 as i64) != lo {
            return Err(OverflowDetected::TierOverflow);
        }
        if lo < 0 { u64::MAX } else { 0 }
    } else if (v.words[n_words - 1] as i64) < 0 {
        u64::MAX
    } else {
        0
    };
    for &w in &v.words[n_words..] {
        if w != sign_word {
            return Err(OverflowDetected::TierOverflow);
        }
    }
    match bits {
        32 | 64 => Ok(S2::from_i64(v.words[0] as i64)),
        128 => Ok(S2::from_i128(((v.words[1] as u128) << 64 | (v.words[0] as u128)) as i128)),
        _ => {
            let bytes = S2::BYTES;
            let mut be = [0u8; 64];
            for i in 0..n_words {
                let start = bytes - 8 * (i + 1);
                be[start..start + 8].copy_from_slice(&v.words[i].to_be_bytes());
            }
            Ok(S2::from_be_slice(&be[..bytes]))
        }
    }
}

/// The engines reduce trigonometric arguments with a pi of fixed precision,
/// so their error grows with |x| faster than the margin model assumes: above
/// `int_bits > 25` (`floor|x| >= 2^25 - 1`, and earlier on narrow wide words
/// where `trig_extra` approaches the rounding window), we reduce with `sure`'s
/// 1500-bit pi/2 first and then run the compute-tier engine on `r ∈ [0, pi/2)`.
const TRIG_ENGINE_INT_BITS: u32 = 25;

/// Extra margin bits for the exact-reduced compute-tier trig path:
/// `r_c ∈ [0, pi/2)` has `int_bits <= 2` (`2 + 4 = 6`), plus 1 bit for the
/// `< 1` compute-unit truncation error of `r_c`.
const REDUCED_TRIG_EXTRA: u32 = 7;

impl<S: PartialEq, const F: u32> PartialEq for Fixed<S, F> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.raw == other.raw
    }
}

impl<S: Eq, const F: u32> Eq for Fixed<S, F> {}

impl<S: Ord, const F: u32> PartialOrd for Fixed<S, F> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<S: Ord, const F: u32> Ord for Fixed<S, F> {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.raw.cmp(&other.raw)
    }
}

// ============================================================================
// Core constructors and accessors
// ============================================================================

impl<S: Copy, const F: u32> Fixed<S, F> {
    /// Create from raw Q-format storage.
    #[inline]
    pub fn from_raw(raw: S) -> Self {
        Self { raw }
    }
    /// Access the raw Q-format storage.
    #[inline]
    pub fn raw(self) -> S {
        self.raw
    }
    /// View a slice of values as their raw storage integers, without copying.
    #[inline]
    pub fn raw_slice(values: &[Self]) -> &[S] {
        // SAFETY: `Fixed` is `repr(transparent)` over `S`:
        // same size, alignment and validity, so the slice layouts are equal.
        unsafe { core::slice::from_raw_parts(values.as_ptr() as *const S, values.len()) }
    }
    /// View a slice of raw storage integers as values, without copying.
    #[inline]
    pub fn from_raw_slice(raws: &[S]) -> &[Self] {
        // SAFETY: as in `raw_slice`; every raw bit pattern is a valid value.
        unsafe { core::slice::from_raw_parts(raws.as_ptr() as *const Self, raws.len()) }
    }
    /// Mutable form of [`raw_slice`](Self::raw_slice).
    #[inline]
    pub fn raw_slice_mut(values: &mut [Self]) -> &mut [S] {
        // SAFETY: as in `raw_slice`; the borrow is exclusive.
        unsafe { core::slice::from_raw_parts_mut(values.as_mut_ptr() as *mut S, values.len()) }
    }
    /// Mutable form of [`from_raw_slice`](Self::from_raw_slice).
    #[inline]
    pub fn from_raw_slice_mut(raws: &mut [S]) -> &mut [Self] {
        // SAFETY: as in `raw_slice`; the borrow is exclusive.
        unsafe { core::slice::from_raw_parts_mut(raws.as_mut_ptr() as *mut Self, raws.len()) }
    }
}

impl<S: Storage, const F: u32> Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    /// Zero constant.
    pub const ZERO: Self = Self { raw: S::ZERO };

    /// One (1.0) in Q-format.
    #[inline]
    pub fn one() -> Self {
        Self { raw: Self::one_storage() }
    }







    /// Create from an integer value.
    ///
    /// Panics when `v` is outside the format's integer range, which only the
    /// i32 formats can reach (`|v| >= 2^(31 - F)`: 32768 at
    /// Q16.16, 128 at Q8.24). Before 0.6.4 the shift wrapped silently.
    /// [`try_from_int`](Self::try_from_int) returns `Err(TierOverflow)` instead.
    #[inline]
    pub fn from_int(v: i32) -> Self {
        Self::try_from_int(v).expect("Fixed::from_int: value outside the format's range")
    }

    /// Create from an integer value, `Err(TierOverflow)` outside the range.
    ///
    /// Only the i32 formats can refuse: every i32 fits the wider words.
    #[inline]
    pub fn try_from_int(v: i32) -> Result<Self, OverflowDetected> {
        <Self as FixedNum>::try_from_int(v).map(|raw| Self { raw })
    }

    /// `self * n` for a count or dimension `n`: exact at the compute tier (the
    /// count need not fit the storage range), panics if the product does not.
    pub(crate) fn mul_count(self, n: usize) -> Self {
        let c = Self::compute_mul_div_int(Self::upscale_to_compute(self.raw), n as i64, 1)
            .expect("Fixed::mul_count: product exceeds the compute tier");
        Self { raw: Self::downscale_to_storage(c).expect("Fixed::mul_count: product exceeds storage") }
    }

    /// `self / n` for a count or dimension `n > 0`: the storage division when
    /// `n` fits the storage range (bit-identical to `self / from_int(n)`),
    /// the compute tier when it does not (an i32-format count past 2^(31 - F)).
    pub(crate) fn div_count(self, n: usize) -> Self {
        match i32::try_from(n).ok().and_then(|n| Self::try_from_int(n).ok()) {
            Some(nf) => self / nf,
            None => {
                let c = Self::compute_mul_div_int(Self::upscale_to_compute(self.raw), 1, n as i64)
                    .expect("Fixed::div_count: n > 0");
                Self { raw: Self::downscale_to_storage(c).expect("Fixed::div_count: quotient fits storage") }
            }
        }
    }

    /// Extract the integer part (floor toward negative infinity).
    ///
    /// Panics when the floor is outside the i32 range (`|x| >= 2^31`, reachable
    /// on every storage word but i32); the cast wrapped silently before 0.6.4.
    /// [`try_to_int`](Self::try_to_int) returns `Err(TierOverflow)` instead.
    #[inline]
    pub fn to_int(self) -> i32 {
        self.try_to_int().expect("Fixed::to_int: integer part outside the i32 range")
    }

    /// The integer part (floor toward negative infinity), `Err(TierOverflow)`
    /// when it is outside the i32 range.
    #[inline]
    pub fn try_to_int(self) -> Result<i32, OverflowDetected> {
        <Self as FixedNum>::try_to_int(self.raw)
    }

    /// Absolute value.
    #[inline]
    pub fn abs(self) -> Self {
        if self.is_negative() { -self } else { self }
    }

    /// Check if negative.
    #[inline]
    pub fn is_negative(self) -> bool {
        self.raw.is_negative()
    }

    /// Check if zero.
    #[inline]
    pub fn is_zero(self) -> bool {
        self.raw == S::ZERO
    }

    /// Convert `self` (`Fixed<S, F>`) to another format `Fixed<S2, F2>`.
    ///
    /// - When `F2 >= F`: exact bit shift (no rounding); widening to a format
    ///   with at least as many integer and fractional bits never fails.
    /// - When `F2 < F`: single correct rounding to nearest, ties toward +∞.
    /// - Returns `Err(TierOverflow)` if the converted (or rounded) value does
    ///   not fit in `S2`.
    #[inline]
    pub fn try_convert<S2: Storage, const F2: u32>(self) -> Result<Fixed<S2, F2>, OverflowDetected>
    where
        Fixed<S2, F2>: FixedNum<Storage = S2>,
    {
        // Fast path: both words <= 64 bits and shift <= 60 fit comfortably in i128.
        if S::BITS <= 64 && S2::BITS <= 64 {
            let v = self.raw.word(0) as i64 as i128;
            let res = if F2 > F {
                v << (F2 - F)
            } else if F2 == F {
                v
            } else {
                let sh = F - F2;
                (v >> sh) + ((v >> (sh - 1)) & 1)
            };
            return S2::from_i128_checked(res)
                .map(Fixed::from_raw)
                .ok_or(OverflowDetected::TierOverflow);
        }
        let wide = sure::to_i1024(self.raw);
        convert_i1024_raw::<S2>(wide, F, F2).map(Fixed::from_raw)
    }

    /// Convert `self` to `Fixed<S2, F2>`, panicking if the result exceeds `S2`.
    #[inline]
    pub fn convert<S2: Storage, const F2: u32>(self) -> Fixed<S2, F2>
    where
        Fixed<S2, F2>: FixedNum<Storage = S2>,
    {
        self.try_convert::<S2, F2>()
            .expect("Fixed::convert: value exceeds destination format range")
    }

    // ========================================================================
    // f32/f64 conversions (user-convenience boundary only)
    // ========================================================================

    /// Create from an f32 value, truncated toward zero to the format's raw step.
    ///
    /// Reads the IEEE 754 bits; no float arithmetic is performed. Panics on NaN,
    /// infinity, or a value outside the format's range; see
    /// [`try_from_f32`](Self::try_from_f32) for the fallible form.
    pub fn from_f32(v: f32) -> Self {
        Self::try_from_f32(v).unwrap_or_else(|e| panic!("Fixed::from_f32: {}", Self::float_input_error(e)))
    }

    /// Create from an f32 value like `from_f32`, returning an error instead of panicking.
    ///
    /// Truncates toward zero to the format's raw step. `Err(InvalidInput)` for
    /// NaN, `Err(TierOverflow)` for infinity or a value outside the format's
    /// range.
    pub fn try_from_f32(v: f32) -> Result<Self, OverflowDetected> {
        let bits = v.to_bits();
        let negative = (bits >> 31) != 0;
        let raw_exp = ((bits >> 23) & 0xFF) as i32;
        let fraction = (bits & 0x7F_FFFF) as u64;
        if raw_exp == 0xFF {
            return Err(if fraction == 0 { OverflowDetected::TierOverflow } else { OverflowDetected::InvalidInput });
        }
        let (mantissa, exp_offset) = if raw_exp == 0 {
            // Subnormal (or zero): no implicit 1, exponent -126
            (fraction, -126 - 23)
        } else {
            (fraction | 0x80_0000, raw_exp - 127 - 23)
        };
        Ok(Self { raw: <Self as FixedNum>::truncated_raw(mantissa, exp_offset + F as i32, negative)? })
    }

    /// Create from an f64 value, truncated toward zero to the format's raw step.
    ///
    /// Reads the IEEE 754 bits; no float arithmetic is performed. Panics on NaN,
    /// infinity, or a value outside the format's range; see
    /// [`try_from_f64`](Self::try_from_f64) for the fallible form.
    pub fn from_f64(v: f64) -> Self {
        Self::try_from_f64(v).unwrap_or_else(|e| panic!("Fixed::from_f64: {}", Self::float_input_error(e)))
    }

    /// Create from an f64 value like `from_f64`, returning an error instead of panicking.
    ///
    /// Truncates toward zero to the format's raw step. `Err(InvalidInput)` for
    /// NaN, `Err(TierOverflow)` for infinity or a value outside the format's
    /// range.
    pub fn try_from_f64(v: f64) -> Result<Self, OverflowDetected> {
        let bits = v.to_bits();
        let negative = (bits >> 63) != 0;
        let raw_exp = ((bits >> 52) & 0x7FF) as i32;
        let fraction = bits & 0x000F_FFFF_FFFF_FFFF;
        if raw_exp == 0x7FF {
            return Err(if fraction == 0 { OverflowDetected::TierOverflow } else { OverflowDetected::InvalidInput });
        }
        let (mantissa, exp_offset) = if raw_exp == 0 {
            // Subnormal (or zero): no implicit 1, exponent -1022
            (fraction, -1022 - 52)
        } else {
            (fraction | 0x0010_0000_0000_0000, raw_exp - 1023 - 52)
        };
        Ok(Self { raw: <Self as FixedNum>::truncated_raw(mantissa, exp_offset + F as i32, negative)? })
    }

    fn float_input_error(e: OverflowDetected) -> &'static str {
        match e {
            OverflowDetected::InvalidInput => "NaN",
            _ => "infinity or value outside the format's range",
        }
    }

    /// Convert to f32: exact when the raw value fits 24 bits, else nearest-even.
    ///
    /// Below f32's normal range the result is subnormal or zero, and beyond its
    /// range (Q256.256 only) it is infinite. The f32 is assembled from
    /// the raw integer's bits; no float arithmetic is performed.
    ///
    /// For display and interop only: never decode a value for further
    /// computation through a float.
    pub fn to_f32(self) -> f32 {
        f32::from_bits(<Self as FixedNum>::float_bits(self.raw, 23, 8) as u32)
    }

    /// Convert to f64: exact when the raw value fits 53 bits, else nearest-even.
    ///
    /// Exact for every value of an i32 format and for Q32.32 values below 2^21 in
    /// magnitude, and exact conversions round trip:
    /// `Fixed::from_f64(x.to_f64()) == x`. The f64 is assembled from the
    /// raw integer's bits; no float arithmetic is performed.
    ///
    /// Before 0.6.3 this printed a truncated decimal string and parsed it;
    /// `x.to_string().parse::<f64>()` reproduces that result.
    ///
    /// For display and interop only: never decode a value for further
    /// computation through a float.
    pub fn to_f64(self) -> f64 {
        f64::from_bits(<Self as FixedNum>::float_bits(self.raw, 52, 11))
    }





    // ========================================================================
    // Transcendentals — direct binary engine calls (bypass FASC)
    //
    // Pattern: upscale → binary engine at compute tier → downscale.
    // Saves ~65 ns per call vs the FASC pipeline (no LazyExpr tree, no TLS,
    // no StackValue boxing, no domain routing). Proven by sincos_wide().
    // ========================================================================

    /// 1.0 at compute tier
    #[inline]
    fn compute_one() -> Compute<Self> {
        Self::upscale_to_compute(Self::one_storage())
    }

    #[inline]
    fn compute_divide_direct(a: Compute<Self>, b: Compute<Self>) -> Compute<Self> {
        Self::compute_divide(a, b).expect("division by zero in transcendental composition")
    }

    /// Round a compute-tier result to storage when the engine's error cannot
    /// move it across a rounding boundary; otherwise (or when the engine
    /// saturated) let `sure` decide it at about 1000 bits.
    ///
    /// The engines' error is at most a few units of the compute tier's last
    /// place times the result's magnitude (they compute at `2F` fraction bits
    /// with a relative error). The margin is `2^ABS + (|value| + 1) * 2^REL`
    /// compute units, times `2^extra_bits` for compositions whose error grows
    /// further (pow: the exponent's size); a result whose discarded `F` bits
    /// lie farther than that from one half is decided by the engine alone.
    #[inline]
    fn settle<G: FnOnce() -> Option<S>>(c: Compute<Self>, extra_bits: u32, sure: G) -> Result<S, OverflowDetected> {
        const ABS: u32 = 2;
        let rel = Self::engine_rel_bits();
        type C<S> = <S as Storage>::Compute;
        let one = <C<S> as WideInt>::one();
        let floor = c.shr_bits(F).shl_bits(F);
        let below = c - floor;
        let half = one.shl_bits(F - 1);
        let dist = if below < half { half - below } else { below - half };
        let decided = match c.checked_neg_wide() {
            Some(neg) => {
                let mag = if c.is_negative() { neg } else { c };
                let int_part = mag.shr_bits(2 * F) + one;
                let need = int_part.bit_length() + rel + extra_bits;
                need + 2 < <C<S> as WideInt>::BITS && {
                    let margin = int_part.shl_bits(rel + extra_bits) + one.shl_bits(ABS);
                    dist > margin
                }
            }
            None => false,
        };
        #[cfg(all(gmath_verify, feature = "std"))]
        super::verify_hook::record(c, rel + extra_bits, decided);
        if decided {
            if let Ok(r) = Self::downscale_to_storage(c) { return Ok(r); }
        }
        sure().ok_or(OverflowDetected::TierOverflow)
    }

    /// Words whose compute word takes the integer square root faster than the
    /// sqrt engine runs (release, 2026-10-15: Q22.10 3.6 us -> 17 ns, Q32.32
    /// 3.6 us -> 51 ns, Q64.64 14.9 -> 7.2 us, Q128.128 86 -> 29 us; Q256.256
    /// stays on its engine, 6.5 us against 147 us).
    const EXACT_SQRT: bool = S::BITS <= 256;

    /// The engines' relative error bound in compute units, log2: the i32
    /// engines run the Q64.64 engines and round once to 2F bits (measured
    /// within half a unit at F = 6..28, sin and cos up to 2^20 included); the
    /// wider ones carry a few units relative (measured up to 2^4 for exp).
    /// The same margins serve the canonical evaluator's compute-tier stage.
    #[inline]
    pub(crate) fn engine_rel_bits() -> u32 { if S::BITS == 32 { 1 } else { 6 } }

    /// The extra margin of sin and cos: their error grows with the argument
    /// on the wide engines, not on the i32 ones.
    #[inline]
    fn trig_extra(self) -> u32 { if S::BITS == 32 { 0 } else { self.int_bits() + 4 } }

    /// Whether `self` should be reduced by `sure`'s 1500-bit pi/2 before
    /// running the compute-tier trig engine.
    #[inline]
    fn needs_exact_trig_reduction(self) -> bool {
        if S::BITS == 32 {
            false
        } else {
            let limit = TRIG_ENGINE_INT_BITS.min(F.saturating_sub(20));
            self.int_bits() > limit
        }
    }

    /// Reduce `self` modulo pi/2 at 1500 bits, evaluate `(sin r, cos r)` on
    /// the compute-tier engine for `r ∈ [0, pi/2)`, and map back to the
    /// quadrant of `self`.
    #[inline]
    fn reduced_sincos_compute(self) -> (Compute<Self>, Compute<Self>) {
        let (r_c, quad) = sure::reduce_half_pi_to_compute::<S, Compute<Self>>(self.raw, F, 2 * F);
        let (s, c) = Self::sincos_at_compute_tier(r_c);
        match quad {
            0 => (s, c),
            1 => (c, Self::compute_negate(s)),
            2 => (Self::compute_negate(s), Self::compute_negate(c)),
            _ => (Self::compute_negate(c), s),
        }
    }

    /// Bits of the integer part of |x| plus one (the argument's size, for
    /// errors that grow with it).
    #[inline]
    fn int_bits(self) -> u32 {
        let m = match self.raw.checked_neg_wide() { Some(n) => if self.raw.is_negative() { n } else { self.raw }, None => return S::BITS };
        (m.shr_bits(F) + <S as WideInt>::one()).bit_length()
    }

    /// Bits of the integer part of a compute value's magnitude plus one.
    #[inline]
    fn compute_int_bits(c: Compute<Self>) -> u32 {
        let m = match c.checked_neg_wide() { Some(n) => if c.is_negative() { n } else { c }, None => return <Compute<Self> as WideInt>::BITS };
        (m.shr_bits(2 * F) + <Compute<Self> as WideInt>::one()).bit_length()
    }

    /// e^x
    pub fn exp(self) -> Self { self.try_exp().expect("Fixed::exp") }
    /// ln(x), x > 0
    pub fn ln(self) -> Self { self.try_ln().expect("Fixed::ln") }
    /// sqrt(x), x >= 0
    pub fn sqrt(self) -> Self { self.try_sqrt().expect("Fixed::sqrt") }
    /// sin(x)
    pub fn sin(self) -> Self { self.try_sin().expect("Fixed::sin") }
    /// cos(x)
    pub fn cos(self) -> Self { self.try_cos().expect("Fixed::cos") }
    /// Fused (sin(x), cos(x)): single range reduction, ~2× faster than separate calls.
    pub fn sincos(self) -> (Self, Self) {
        self.try_sincos().expect("sincos: overflow or domain error")
    }
    /// tan(x) = sin(x) / cos(x): direct composition, no FASC
    pub fn tan(self) -> Self { self.try_tan().expect("Fixed::tan") }
    /// atan(x)
    pub fn atan(self) -> Self { self.try_atan().expect("Fixed::atan") }
    /// asin(x) = atan(x / sqrt(1 - x^2)), |x| <= 1: direct composition
    pub fn asin(self) -> Self { self.try_asin().expect("Fixed::asin") }
    /// acos(x) = pi/2 - asin(x), |x| <= 1: direct composition
    pub fn acos(self) -> Self { self.try_acos().expect("Fixed::acos") }
    /// sinh(x) = (exp(x) - exp(-x)) / 2, correctly rounded (panics where the
    /// result leaves storage; `try_sinh` returns the error)
    pub fn sinh(self) -> Self { self.try_sinh().expect("Fixed::sinh") }
    /// cosh(x) = (exp(x) + exp(-x)) / 2, correctly rounded (panics where the
    /// result leaves storage; `try_cosh` returns the error)
    pub fn cosh(self) -> Self { self.try_cosh().expect("Fixed::cosh") }
    /// Fused (sinh(x), cosh(x)): single shared exp-pair evaluation at compute tier.
    ///
    /// ~2× faster than separate `sinh` + `cosh` (2 exp calls instead of 4).
    /// More importantly, sinh and cosh share the same `(exp(x), exp(-x))` pair,
    /// so their rounding bias is **correlated**: downstream expressions like
    /// `cosh(θ)·p + (sinh(θ)/θ)·v` see errors that cancel rather than accumulate.
    pub fn sinhcosh(self) -> (Self, Self) {
        self.try_sinhcosh().expect("sinhcosh: overflow or domain error")
    }
    /// tanh(x) = (exp(2x) - 1) / (exp(2x) + 1): direct composition
    pub fn tanh(self) -> Self { self.try_tanh().expect("Fixed::tanh") }
    /// asinh(x) = ln(x + sqrt(x^2 + 1)): direct composition
    pub fn asinh(self) -> Self { self.try_asinh().expect("Fixed::asinh") }
    /// acosh(x) = ln(x + sqrt(x^2 - 1)), x >= 1: direct composition
    pub fn acosh(self) -> Self { self.try_acosh().expect("Fixed::acosh") }
    /// atanh(x) = ln((1+x)/(1-x)) / 2, |x| < 1: direct composition
    pub fn atanh(self) -> Self { self.try_atanh().expect("Fixed::atanh") }

    /// `x^y` for a positive base: the engine composition `exp(y ln x)`,
    /// decided by the sure path when it lands near a rounding boundary (the
    /// exponent's error grows with |y|, hence the extra margin bits). `None`
    /// for a base that is not positive.
    fn pow_positive_base(self, exponent: Self) -> Option<Result<Self, OverflowDetected>> {
        if !(self.raw > S::ZERO) { return None; }
        let xc = Self::upscale_to_compute(self.raw);
        let yc = Self::upscale_to_compute(exponent.raw);
        let sure = || sure::pow_to_raw::<S>(self.raw, exponent.raw, F);
        // ln x beyond the compute word (Q2.30 holds |ln x| < 8, ln 2^-30 is
        // -20.8): the engine saturates there, and up to 0.7.8 the saturated
        // value went on into the product.
        if !crate::fixed_point::exact::fast::ln_fits(xc, 2 * F) {
            return Some(sure().map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow));
        }
        let y_ln_x = match Self::compute_checked_multiply(yc, Self::direct_ln(xc)) {
            Ok(v) => v,
            Err(_) => return Some(sure().map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow)),
        };
        let e = Self::direct_exp(y_ln_x);
        if Self::exp_sentinel_reached(&e) {
            return Some(sure().map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow));
        }
        let y_mag = if exponent.raw.is_negative() { exponent.raw.checked_neg_wide().unwrap_or(exponent.raw) } else { exponent.raw };
        // The error of ln x reaches the result multiplied by y, and ln's own
        // bound grows with |ln x|: on the wide engines the margin also takes
        // the size of y ln x (measured 2026-12-08 without it: the worst of
        // 6,895 sampled Q128.128 calls used 0.81 of the margin). The i32
        // engines round a Q64.64 result once and stay within an eighth.
        let t_bits = if S::BITS == 32 { 0 } else { Self::compute_int_bits(y_ln_x) };
        let extra = (y_mag.shr_bits(F) + <S as WideInt>::one()).bit_length() + 1 + t_bits;
        Some(Self::settle(e, extra, sure).map(|raw| Self { raw }))
    }

    /// `x^y`, correctly rounded (nearest, ties toward +infinity).
    ///
    /// A positive base is `exp(y ln x)`. Otherwise:
    /// - `x^0 = 1` for every `x`, zero included;
    /// - `0^y = 0` for `y > 0`;
    /// - a negative base with an integer exponent is `|x|^y` with the sign of
    ///   an odd power.
    ///
    /// # Panics
    /// Where [`try_pow`](Self::try_pow) returns an error. (Through 0.7.8 a
    /// zero or negative base went to the logarithm engine, whose sentinel
    /// gave 0, 1 or a wrong value: `(-2)^3` was 0.)
    pub fn pow(self, exponent: Self) -> Self {
        self.try_pow(exponent).expect("Fixed::pow")
    }

    /// Fallible `x^y`, see [`pow`](Self::pow).
    ///
    /// # Errors
    /// - `TierOverflow`: the result is outside the format.
    /// - `DivisionByZero`: `0^y` with `y < 0`.
    /// - `DomainError`: a negative base with an exponent that is not an
    ///   integer. (Through 0.7.8 every zero or negative base was a
    ///   `DomainError`.)
    pub fn try_pow(self, exponent: Self) -> Result<Self, OverflowDetected> {
        if let Some(r) = self.pow_positive_base(exponent) { return r; }
        let y = exponent.raw;
        if y == S::ZERO {
            return Ok(Self { raw: <S as WideInt>::one().shl_bits(F) });
        }
        if self.raw == S::ZERO {
            return if y > S::ZERO { Ok(Self::ZERO) } else { Err(OverflowDetected::DivisionByZero) };
        }
        if y.low_bits_any(F) {
            return Err(OverflowDetected::DomainError);
        }
        let odd = y.bit(F);
        // |y| as a small integer where it is one: only a small exponent can
        // put the result exactly half way between two values
        let n: Option<i64> = y.checked_neg_wide().map(|neg| if y.is_negative() { neg } else { y }.shr_bits(F))
            .filter(|k| k.bit_length() <= 16).map(|k| k.word(0) as i64);
        let (f, int_bits) = (F as i64, (<S as WideInt>::BITS - 1 - F) as i64);
        let Some(mag) = self.raw.checked_neg_wide() else {
            // the word's minimum, -2^int_bits: its powers are powers of two
            if !y.is_negative() {
                return if n == Some(1) { Ok(self) } else { Err(OverflowDetected::TierOverflow) };
            }
            let e = n.map_or(-2, |n| f - int_bits * n);
            let raw = if e >= 0 { <S as WideInt>::one().shl_bits(e as u32) }
                else if e == -1 && !odd { <S as WideInt>::one() }
                else { S::ZERO };
            return Ok(Self { raw: if odd { raw.checked_neg_wide().unwrap_or(raw) } else { raw } });
        };
        let positive = Self { raw: mag }.pow_positive_base(exponent).unwrap_or(Err(OverflowDetected::DomainError))?;
        if !odd {
            return Ok(positive);
        }
        // A negative result is the negated |x|^y unless that lies exactly half
        // way: |x|^y rounded up there, and its negative rounds up too (toward
        // zero). With |x| = 2^a * odd, in units the value is
        // 2^(a n - F (n - 1)) * odd^n for y = n > 0, and 2^(F (n + 1) - a n)
        // for y = -n when |x| is a power of two: a tie at exponent -1.
        let a = (0..<S as WideInt>::BITS).find(|&i| mag.bit(i)).unwrap_or(0) as i64;
        let tie = n.map_or(false, |n| if y.is_negative() {
            mag.bit_length() as i64 == a + 1 && f * (n + 1) - a * n == -1
        } else {
            a * n - f * (n - 1) == -1
        });
        let raw = if tie { positive.raw.checked_sub_wide(<S as WideInt>::one()).unwrap_or(positive.raw) } else { positive.raw };
        Ok(Self { raw: raw.checked_neg_wide().unwrap_or(raw) })
    }

    /// atan2(self=y, x): direct binary engine
    pub fn atan2(self, x: Self) -> Self {
        self.atan2_settled(x).expect("Fixed::atan2")
    }

    /// atan2 by the engine, decided by the sure path near a rounding
    /// boundary. (0, 0) is a `DomainError`.
    fn atan2_settled(self, x: Self) -> Result<Self, OverflowDetected> {
        if self.raw == S::ZERO && x.raw == S::ZERO { return Err(OverflowDetected::DomainError); }
        let v = Self::direct_atan2(Self::upscale_to_compute(self.raw), Self::upscale_to_compute(x.raw));
        Ok(Self { raw: Self::settle(v, 4, || sure::atan2_to_raw::<S>(self.raw, x.raw, F))? })
    }

    // ========================================================================
    // UGOD-aware try_* transcendentals — return Result instead of panicking
    // ========================================================================

    /// Fallible e^x: returns `Err(TierOverflow)` if result exceeds storage tier.
    pub fn try_exp(self) -> Result<Self, OverflowDetected> {
        let c = Self::direct_exp(Self::upscale_to_compute(self.raw));
        Ok(Self { raw: Self::settle(c, 0, || sure::exp_raw_to_raw::<S>(self.raw, F))? })
    }
    /// Fallible ln(x): returns `Err(DomainError)` if x <= 0.
    pub fn try_ln(self) -> Result<Self, OverflowDetected> {
        // Domain check before the engine: the raw engine is infallible and
        // signals out-of-domain input with a MIN sentinel that downscale
        // would misreport as TierOverflow.
        if self <= Self::ZERO { return Err(OverflowDetected::DomainError); }
        let v = Self::direct_ln(Self::upscale_to_compute(self.raw));
        Ok(Self { raw: Self::settle(v, 2, || sure::ln_to_raw::<S>(self.raw, F))? })
    }
    /// 1/√x computed at compute tier without materializing √x at storage.
    ///
    /// Reciprocal norms (`1/‖v‖`) are the dominant consumer: one `inv_sqrt`
    /// plus N multiplies replaces N per-component divisions in normalization.
    /// Both the square root and the reciprocal stay at tier N+1; the single
    /// rounding happens at the final downscale.
    ///
    /// # Panics
    /// Panics if `x <= 0`, or if `1/√x` does not fit the storage tier.
    pub fn inv_sqrt(self) -> Self {
        self.try_inv_sqrt().expect("inv_sqrt: domain error or overflow")
    }

    /// Fallible 1/√x: `Err(DomainError)` if x <= 0, `Err(TierOverflow)` if
    /// the result does not fit the storage tier.
    pub fn try_inv_sqrt(self) -> Result<Self, OverflowDetected> {
        if self <= Self::ZERO { return Err(OverflowDetected::DomainError); }
        Ok(Self { raw: super::kernels::reciprocal_root_to_storage::<Self>(Self::upscale_to_compute(self.raw))? })
    }

    /// Fallible sqrt(x): returns `Err(DomainError)` if x < 0.
    pub fn try_sqrt(self) -> Result<Self, OverflowDetected> {
        if self < Self::ZERO { return Err(OverflowDetected::DomainError); }
        if Self::EXACT_SQRT && F + 2 <= S::BITS {
            // exact: the nearest raw is floor(sqrt(raw 2^F) + 1/2) = (r + 1) / 2
            // with r = isqrt(raw 2^(F+2)) (a tie would need an odd square to
            // equal an even number), all on the compute word
            let r = Self::upscale_to_compute(self.raw).shl_bits(2).isqrt();
            let one = <Compute<Self> as WideInt>::one();
            return Ok(Self { raw: Self::downscale_to_storage((r + one).shr_bits(1).shl_bits(F))? });
        }
        let v = Self::direct_sqrt(Self::upscale_to_compute(self.raw));
        Ok(Self { raw: Self::settle(v, 2, || sure::sqrt_to_raw::<S>(self.raw, F))? })
    }
    /// Fallible sin(x).
    pub fn try_sin(self) -> Result<Self, OverflowDetected> {
        let (v, extra) = if self.needs_exact_trig_reduction() {
            (self.reduced_sincos_compute().0, REDUCED_TRIG_EXTRA)
        } else {
            (Self::direct_sin(Self::upscale_to_compute(self.raw)), self.trig_extra())
        };
        Ok(Self { raw: Self::settle(v, extra, || sure::sin_cos_to_raw::<S>(self.raw, F, false))? })
    }
    /// Fallible cos(x).
    pub fn try_cos(self) -> Result<Self, OverflowDetected> {
        let (v, extra) = if self.needs_exact_trig_reduction() {
            (self.reduced_sincos_compute().1, REDUCED_TRIG_EXTRA)
        } else {
            (Self::direct_cos(Self::upscale_to_compute(self.raw)), self.trig_extra())
        };
        Ok(Self { raw: Self::settle(v, extra, || sure::sin_cos_to_raw::<S>(self.raw, F, true))? })
    }
    /// Fused sin+cos: single shared range reduction at compute tier.
    /// Returns (sin(x), cos(x)). More efficient than separate try_sin + try_cos.
    pub fn try_sincos(self) -> Result<(Self, Self), OverflowDetected> {
        let ((sin_c, cos_c), extra) = if self.needs_exact_trig_reduction() {
            (self.reduced_sincos_compute(), REDUCED_TRIG_EXTRA)
        } else {
            let compute_val = Self::upscale_to_compute(self.raw());
            (Self::sincos_at_compute_tier(compute_val), self.trig_extra())
        };
        Ok((
            Self { raw: Self::settle(sin_c, extra, || sure::sin_cos_to_raw::<S>(self.raw, F, false))? },
            Self { raw: Self::settle(cos_c, extra, || sure::sin_cos_to_raw::<S>(self.raw, F, true))? },
        ))
    }

    /// Fallible fused sinh+cosh: single shared exp-pair at compute tier.
    ///
    /// Returns `Err(TierOverflow)` if either sinh(x) or cosh(x) exceeds the
    /// storage tier (cosh grows fastest: overflows first for large |x|).
    pub fn try_sinhcosh(self) -> Result<(Self, Self), OverflowDetected> {
        let compute_val = Self::upscale_to_compute(self.raw);
        let (sinh_c, cosh_c) = Self::sinhcosh_at_compute_tier(compute_val);
        Ok((
            Self { raw: Self::settle(sinh_c, 0, || sure::sinh_cosh_to_raw::<S>(self.raw, F, false))? },
            Self { raw: Self::settle(cosh_c, 0, || sure::sinh_cosh_to_raw::<S>(self.raw, F, true))? },
        ))
    }


    // Fallible composed transcendentals — direct compute-tier compositions
    // mirroring the infallible methods above (0.5.0 item 2; previously these
    // routed through the FASC pipeline via try_apply_unary(LazyExpr)).
    // Error contract unchanged: DomainError on domain violations (0.4.27),
    // TierOverflow when the result exceeds storage.

    /// Fallible tan(x) = sin(x)/cos(x): `Err(DomainError)` if cos(x) is zero
    /// at the compute tier.
    pub fn try_tan(self) -> Result<Self, OverflowDetected> {
        let sure_fn = || sure::tan_to_raw::<S>(self.raw, F);
        let ((s, c_val), base_extra, reduced) = if self.needs_exact_trig_reduction() {
            (self.reduced_sincos_compute(), REDUCED_TRIG_EXTRA, true)
        } else {
            let c = Self::upscale_to_compute(self.raw);
            (Self::sincos_at_compute_tier(c), self.trig_extra(), false)
        };
        if Self::compute_is_zero(&c_val) {
            return if reduced {
                sure_fn().map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow)
            } else {
                Err(OverflowDetected::DomainError)
            };
        }
        let t = match Self::compute_checked_divide(s, c_val) {
            Ok(t) => t,
            Err(_) => return Ok(Self { raw: sure_fn().ok_or(OverflowDetected::TierOverflow)? }),
        };
        // sin / cos near a pole multiplies the engines' error by about 1 + tan^2
        let t_int = Self::compute_int_bits(t);
        Ok(Self { raw: Self::settle(t, base_extra + 2 * t_int + 2, sure_fn)? })
    }
    /// Fallible atan(x).
    pub fn try_atan(self) -> Result<Self, OverflowDetected> {
        let v = Self::direct_atan(Self::upscale_to_compute(self.raw));
        Ok(Self { raw: Self::settle(v, 4, || sure::atan_to_raw::<S>(self.raw, F))? })
    }
    /// Fallible asin(x) = atan(x / sqrt(1 - x²)): `Err(DomainError)` if |x| > 1.
    pub fn try_asin(self) -> Result<Self, OverflowDetected> { self.asin_acos_settled(false) }
    /// Fallible acos(x) = π/2 - asin(x): `Err(DomainError)` if |x| > 1.
    pub fn try_acos(self) -> Result<Self, OverflowDetected> { self.asin_acos_settled(true) }

    /// asin / acos by the engines (atan of x / sqrt(1 - x^2)), decided by
    /// the sure path near a rounding boundary; the error of sqrt(1 - x^2)
    /// grows as 1 / (1 - |x|), hence the extra margin there.
    fn asin_acos_settled(self, acos: bool) -> Result<Self, OverflowDetected> {
        let one = Self::one();
        let neg_one = Self::ZERO - one;
        if self > one || self < neg_one { return Err(OverflowDetected::DomainError); }
        let sure = || sure::asin_acos_to_raw::<S>(self.raw, F, acos);
        if self == one || self == neg_one {
            return Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? });
        }
        let c = Self::upscale_to_compute(self.raw);
        let x2 = Self::compute_multiply(c, c);
        let denom = Self::direct_sqrt(Self::compute_subtract(Self::compute_one(), x2));
        // x / sqrt(1 - x^2) grows as 2^(F/2) toward |x| = 1 and leaves the
        // compute word on formats with few integer bits (Q2.30: beyond 8,
        // from |x| = 0.992); up to 0.7.8 that was a panic.
        let ratio = match Self::compute_divide(c, denom) {
            Ok(r) => r,
            Err(_) => return Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? }),
        };
        let asin_c = Self::direct_atan(ratio);
        let v = if acos { Self::compute_subtract(Self::compute_pi_half(), asin_c) } else { asin_c };
        let mag = if self.raw.is_negative() { -self.raw } else { self.raw };
        let gap = Self::one_storage() - mag;
        let extra = (F + 2).saturating_sub(gap.bit_length()) + 4;
        Ok(Self { raw: Self::settle(v, extra, sure)? })
    }
    /// Fallible sinh(x) = (exp(x) - exp(-x)) / 2: `Err(TierOverflow)` when
    /// the result exceeds the storage tier (a ceiling exp means it already
    /// has, and the ceiling value would downscale to a plausible-wrong max).
    pub fn try_sinh(self) -> Result<Self, OverflowDetected> {
        let c = Self::upscale_to_compute(self.raw);
        let ep = Self::direct_exp(c);
        let en = Self::direct_exp(Self::compute_negate(c));
        let sure = || sure::sinh_cosh_to_raw::<S>(self.raw, F, false);
        if Self::exp_sentinel_reached(&ep) || Self::exp_sentinel_reached(&en) {
            return Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? });
        }
        Ok(Self { raw: Self::settle(Self::compute_halve(Self::compute_subtract(ep, en)), 0, sure)? })
    }
    /// Fallible cosh(x) = (exp(x) + exp(-x)) / 2: `Err(TierOverflow)` when
    /// the result exceeds the storage tier (a ceiling exp means cosh already
    /// has; the checked add alone cannot see it on wide formats).
    pub fn try_cosh(self) -> Result<Self, OverflowDetected> {
        let c = Self::upscale_to_compute(self.raw);
        let ep = Self::direct_exp(c);
        let en = Self::direct_exp(Self::compute_negate(c));
        let sure = || sure::sinh_cosh_to_raw::<S>(self.raw, F, true);
        if Self::exp_sentinel_reached(&ep) || Self::exp_sentinel_reached(&en) {
            return Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? });
        }
        match Self::compute_checked_add(ep, en) {
            Ok(sum) => Ok(Self { raw: Self::settle(Self::compute_halve(sum), 0, sure)? }),
            Err(_) => Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? }),
        }
    }
    /// Fallible tanh(x) = (exp(2x) - 1) / (exp(2x) + 1). Saturates to exactly
    /// 1 when exp(2x) reaches the compute-tier ceiling (matches `tanh`).
    pub fn try_tanh(self) -> Result<Self, OverflowDetected> {
        // On t = exp(-2|x|) <= 1: (1 - t) / (1 + t), with the sign of x. The
        // form on exp(2x) divided two values near 2^(2x / ln 2), where the
        // engine's relative error is far above the margin once 1 - tanh x
        // nears a storage unit (Q64.64 at x = 22.18 was 2 units above 1).
        let c = Self::upscale_to_compute(self.raw);
        let sure = || sure::tanh_to_raw::<S>(self.raw, F);
        let neg = c.is_negative();
        let mag = if neg { Self::compute_negate(c) } else { c };
        let t = Self::direct_exp(Self::compute_negate(Self::compute_add(mag, mag)));
        let one = Self::compute_one();
        let v = Self::compute_divide_direct(Self::compute_subtract(one, t), Self::compute_add(one, t));
        Ok(Self { raw: Self::settle(if neg { Self::compute_negate(v) } else { v }, 4, sure)? })
    }
    /// Fallible asinh(x) = ln(x + sqrt(x² + 1)).
    pub fn try_asinh(self) -> Result<Self, OverflowDetected> {
        // odd: evaluate on |x| (for x < 0, x + sqrt(x^2 + 1) cancels), then
        // negate; the word's minimum has no magnitude, the sure path takes it
        let sure_all = || sure::asinh_to_raw::<S>(self.raw, F);
        let neg = self.raw.is_negative();
        let mag = if neg {
            match self.raw.checked_neg_wide() { Some(m) => m, None => return Ok(Self { raw: sure_all().ok_or(OverflowDetected::TierOverflow)? }) }
        } else { self.raw };
        let c = Self::upscale_to_compute(mag);
        let x2 = match Self::compute_checked_multiply(c, c) {
            Ok(v) => v,
            Err(_) => return Ok(Self { raw: sure_all().ok_or(OverflowDetected::TierOverflow)? }),
        };
        let inner = match Self::compute_checked_add(x2, Self::compute_one()) {
            Ok(v) => Self::direct_sqrt(v),
            Err(_) => return Ok(Self { raw: sure_all().ok_or(OverflowDetected::TierOverflow)? }),
        };
        let v = Self::direct_ln(Self::compute_add(c, inner));
        let r = Self::settle(v, 4, || sure::asinh_to_raw::<S>(mag, F))?;
        Ok(Self { raw: if neg { -r } else { r } })
    }
    /// Fallible acosh(x) = ln(x + sqrt(x² - 1)): `Err(DomainError)` if x < 1.
    pub fn try_acosh(self) -> Result<Self, OverflowDetected> {
        if self < Self::one() { return Err(OverflowDetected::DomainError); }
        let sure = || sure::acosh_to_raw::<S>(self.raw, F);
        let c = Self::upscale_to_compute(self.raw);
        let x2 = match Self::compute_checked_multiply(c, c) {
            Ok(v) => v,
            Err(_) => return Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? }),
        };
        let inner = Self::direct_sqrt(Self::compute_subtract(x2, Self::compute_one()));
        let v = Self::direct_ln(Self::compute_add(c, inner));
        // sqrt(x^2 - 1) near x = 1 amplifies the error as 1 / sqrt(x - 1)
        let gap = self.raw - Self::one_storage();
        let extra = (F + 2).saturating_sub(gap.bit_length()) + 4;
        Ok(Self { raw: Self::settle(v, extra, sure)? })
    }
    /// Fallible atanh(x) = ln((1+x)/(1-x)) / 2: `Err(DomainError)` if |x| >= 1.
    pub fn try_atanh(self) -> Result<Self, OverflowDetected> {
        let one = Self::one();
        if self >= one || self <= Self::ZERO - one { return Err(OverflowDetected::DomainError); }
        let c = Self::upscale_to_compute(self.raw);
        let one_c = Self::compute_one();
        let sure = || sure::atanh_to_raw::<S>(self.raw, F);
        let ratio = match Self::compute_checked_divide(Self::compute_add(one_c, c), Self::compute_subtract(one_c, c)) {
            Ok(r) => r,
            Err(_) => return Ok(Self { raw: sure().ok_or(OverflowDetected::TierOverflow)? }),
        };
        // the ratio's relative error grows as 1 / (1 - |x|)
        let mag = if self.raw.is_negative() { -self.raw } else { self.raw };
        let gap = Self::one_storage() - mag;
        let extra = (F + 2).saturating_sub(gap.bit_length()) + 4;
        Ok(Self { raw: Self::settle(Self::compute_halve(Self::direct_ln(ratio)), extra, sure)? })
    }



    // ========================================================================
    // Internal helpers
    // ========================================================================





}

// ============================================================================
// Display
// ============================================================================

impl<S: Storage, const F: u32> Fixed<S, F>
where
    Self: FascFormat + FixedNum<Storage = S>,
{
    /// Parse from a decimal string (e.g., "3.14159", "1e-06").
    ///
    /// Panics where [`try_from_str`](Self::try_from_str) returns an error.
    pub fn from_str(s: &str) -> Self {
        Self::try_from_str(s).expect("Fixed::from_str: parse failed")
    }
    /// Parse from a string without panicking.
    ///
    /// A decimal literal, optionally in exponent notation
    /// (`[+-]? digits [. digits] [e [+-]? digits]`, also `.5` and `5.`,
    /// surrounding whitespace ignored), is converted exactly with integer
    /// arithmetic and rounded once to the nearest storage value, ties toward
    /// +infinity. Any number of digits is accepted. Any other string (hex
    /// `0x..`, binary `0b..`, ternary `0t..`, fractions `1/3`, repeating
    /// decimals `0.3...`, named constants `pi`) is parsed by the canonical
    /// evaluator in binary mode, as before.
    ///
    /// `Err(ParseError)` for a malformed string, `Err(TierOverflow)` when the
    /// value does not fit storage.
    pub fn try_from_str(s: &str) -> Result<Self, OverflowDetected> {
        match <Self as FascFormat>::literal_to_storage(s) {
            Some(converted) => converted.map(|raw| Self { raw }),
            None => Self::try_from_str_canonical(s),
        }
    }
    /// The literal through the canonical evaluator in binary:binary mode.
    fn try_from_str_canonical(s: &str) -> Result<Self, OverflowDetected> {
        use crate::fixed_point::universal::fasc::mode;

        // The mode is an argument: up to 0.7.8 this wrote the ambient mode
        // and restored it afterwards, which under no_std changed what other
        // threads computed meanwhile and, on a panic in between, left the
        // thread's mode at binary:binary.
        let binary = mode::GmathMode {
            compute: mode::ComputeMode::Binary,
            output: mode::OutputMode::Binary,
        };
        let result = gmath_parse_in::<Self>(s, binary).and_then(|expr| evaluate_in(&expr, binary));

        Self::try_from_stack_value(result?)
    }
    /// Fallible atan2(self=y, x).
    pub fn try_atan2(self, x: Self) -> Result<Self, OverflowDetected> {
        if !(self.raw == S::ZERO && x.raw == S::ZERO) { return self.atan2_settled(x); }
        let sv_y = self.to_stack_value();
        let sv_x = x.to_stack_value();
        let expr = LazyExpr::from(sv_y).atan2(LazyExpr::from(sv_x));
        let result = evaluate(&expr)?;
        Self::try_from_stack_value(result)
    }
    #[inline]
    pub(crate) fn to_stack_value(self) -> StackValue<Self> {
        StackValue::<Self>::Binary(<Self as FixedNum>::STORAGE_TIER, self.raw, CompactShadow::None)
    }
    pub(crate) fn try_from_stack_value(sv: StackValue<Self>) -> Result<Self, OverflowDetected> {
        match sv.as_binary_storage() {
            Some(raw) => Ok(Self { raw }),
            None => {
                // Non-binary domain — force conversion by adding binary zero
                let zero_sv = StackValue::<Self>::Binary(<Self as FixedNum>::STORAGE_TIER, Self::ZERO.raw, CompactShadow::None);
                let expr = LazyExpr::from(sv) + LazyExpr::from(zero_sv);
                let result = evaluate(&expr)?;
                result.as_binary_storage()
                    .map(|raw| Self { raw })
                    .ok_or(OverflowDetected::InvalidInput)
            }
        }
    }
    #[allow(dead_code)]
    fn apply_unary(self, f: fn(LazyExpr<Self>) -> LazyExpr<Self>) -> Self {
        self.try_apply_unary(f).expect("transcendental: overflow or domain error")
    }
    fn try_apply_unary(self, f: fn(LazyExpr<Self>) -> LazyExpr<Self>) -> Result<Self, OverflowDetected> {
        let sv = self.to_stack_value();
        let expr = f(LazyExpr::from(sv));
        let result = evaluate(&expr)?;
        Self::try_from_stack_value(result)
    }
}

impl<const F: u32> Fixed<i32, F> {
    /// Fused sin+cos for wide-range angles that exceed storage-tier integer range.
    ///
    /// The angle is a raw i64 in **Q32.32 fixed-point format** (32 integer bits,
    /// 32 fractional bits). This gives ±2.1 billion integer range regardless of
    /// the format's F, covering all practical RoPE frequencies.
    ///
    /// Identical to [`sincos_wide_q64`](Self::sincos_wide_q64) of the angle
    /// shifted to Q64.64. Output sin/cos always fits in [-1, 1].
    pub fn sincos_wide(angle_q32_32: i64) -> (Self, Self) {
        // Fixed Q32.32→Q64.64 upscale (always 32, independent of the format's F)
        Self::sincos_wide_q64((angle_q32_32 as i128) << 32)
    }

    /// Fused sin+cos of a Q64.64 angle (`radians * 2^64`), rounded to storage.
    ///
    /// Computes [`wide::sincos_q64`](crate::fixed_point::wide::sincos_q64) and
    /// rounds each result once to storage. The Q64.64 angle needs no caller-side
    /// truncation to Q32.32.
    pub fn sincos_wide_q64(angle_q64: i128) -> (Self, Self) {
        let (sin_q64, cos_q64) = sincos_q64_64_native(angle_q64);
        // Downscale Q64.64 -> storage tier: shift = 64 - F
        let shift = 64 - F;
        let sin_round = (sin_q64 >> (shift - 1)) & 1;
        let cos_round = (cos_q64 >> (shift - 1)) & 1;
        let sin_raw = ((sin_q64 >> shift) + sin_round) as i32;
        let cos_raw = ((cos_q64 >> shift) + cos_round) as i32;
        (Self::from_raw(sin_raw), Self::from_raw(cos_raw))
    }
}

impl<const F: u32> Fixed<i64, F>
where
    Self: FixedNum<Storage = i64>,
{
    /// Fused sin+cos for wide-range angles that exceed storage-tier integer range.
    ///
    /// The angle is a raw i64 in **Q32.32 fixed-point format** (32 integer bits,
    /// 32 fractional bits). This gives ±2.1 billion integer range regardless of
    /// the format's F, covering all practical RoPE frequencies.
    ///
    /// Identical to [`sincos_wide_q64`](Self::sincos_wide_q64) of the angle
    /// shifted to Q64.64. Output sin/cos always fits in [-1, 1].
    pub fn sincos_wide(angle_q32_32: i64) -> (Self, Self) {
        Self::sincos_wide_q64((angle_q32_32 as i128) << 32)
    }

    /// Fused sin+cos of a Q64.64 angle (`radians * 2^64`), rounded to storage.
    ///
    /// Computes [`wide::sincos_q64`](crate::fixed_point::wide::sincos_q64) and
    /// rounds each result once to storage.
    pub fn sincos_wide_q64(angle_q64: i128) -> (Self, Self) {
        let (sin_q64, cos_q64) = sincos_q64_64_native(angle_q64);
        let shift = 64 - F;
        let sin_round = (sin_q64 >> (shift - 1)) & 1;
        let cos_round = (cos_q64 >> (shift - 1)) & 1;
        let sin_raw = ((sin_q64 >> shift) + sin_round) as i64;
        let cos_raw = ((cos_q64 >> shift) + cos_round) as i64;
        (Self::from_raw(sin_raw), Self::from_raw(cos_raw))
    }
}

impl<S: Storage, const F: u32> fmt::Display for Fixed<S, F>
where
    Self: FascFormat + FixedNum<Storage = S>,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sv = self.to_stack_value();
        fmt::Display::fmt(&sv, f)
    }
}

impl<S: Storage, const F: u32> Default for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

// ============================================================================
// Arithmetic operators — direct Q-format integer ops (no FASC overhead)
// ============================================================================

// The operators never wrap: a result outside the storage range panics, like
// every other infallible path in the crate. Before 0.6.4 `+ - neg` used
// wrapping arithmetic and `* /` narrowed their exact wide results with
// truncating casts, so an overflow returned a plausible wrong value. The
// `try_` methods return `Err(TierOverflow)` / `Err(DivisionByZero)` instead;
// for automatic promotion to a wider tier or an exact rational, evaluate the
// expression through the canonical API (`gmath` / `evaluate`), where UGOD
// applies.

impl<S: Storage, const F: u32> Add for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        // Branch on the checked word directly: building the `Result` here
        // cost a materialised enum per element in vector loops.
        match self.raw.checked_add_wide(rhs.raw) {
            Some(raw) => Self { raw },
            None => panic!("Fixed: addition overflow"),
        }
    }
}

impl<S: Storage, const F: u32> Sub for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        // Branch on the checked word directly: building the `Result` here
        // cost a materialised enum per element in vector loops.
        match self.raw.checked_sub_wide(rhs.raw) {
            Some(raw) => Self { raw },
            None => panic!("Fixed: subtraction overflow"),
        }
    }
}

impl<S: Storage, const F: u32> Mul for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.try_mul(rhs).expect("Fixed: multiplication overflow")
    }
}

impl<S: Storage, const F: u32> Div for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        match self.try_div(rhs) {
            Ok(v) => v,
            Err(OverflowDetected::DivisionByZero) => panic!("Fixed: division by zero"),
            Err(_) => panic!("Fixed: division overflow"),
        }
    }
}

impl<S: Storage, const F: u32> Neg for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        self.try_neg().expect("Fixed: negation overflow")
    }
}

impl<S: Storage, const F: u32> Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    /// `self + rhs`, `Err(TierOverflow)` when the sum leaves storage.
    #[inline]
    pub fn try_add(self, rhs: Self) -> Result<Self, OverflowDetected> {
        self.raw.checked_add_wide(rhs.raw).map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow)
    }

    /// `self - rhs`, `Err(TierOverflow)` when the difference leaves storage.
    #[inline]
    pub fn try_sub(self, rhs: Self) -> Result<Self, OverflowDetected> {
        self.raw.checked_sub_wide(rhs.raw).map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow)
    }

    /// `-self`, `Err(TierOverflow)` for the storage minimum (no positive twin).
    #[inline]
    pub fn try_neg(self) -> Result<Self, OverflowDetected> {
        self.raw.checked_neg_wide().map(|raw| Self { raw }).ok_or(OverflowDetected::TierOverflow)
    }

    /// `self * rhs`, rounded to nearest (ties toward +infinity) from the exact
    /// product; `Err(TierOverflow)` when it leaves storage.
    #[inline]
    pub fn try_mul(self, rhs: Self) -> Result<Self, OverflowDetected> {
        <Self as FixedNum>::try_fixed_multiply(self.raw, rhs.raw).map(|raw| Self { raw })
    }

    /// `self / rhs`, rounded to nearest (ties toward +infinity) from the exact
    /// quotient; `Err(DivisionByZero)` or `Err(TierOverflow)`.
    #[inline]
    pub fn try_div(self, rhs: Self) -> Result<Self, OverflowDetected> {
        <Self as FixedNum>::try_fixed_divide(self.raw, rhs.raw).map(|raw| Self { raw })
    }
}

impl<S: Storage, const F: u32> AddAssign for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    #[inline]
    fn add_assign(&mut self, rhs: Self) { *self = *self + rhs; }
}

impl<S: Storage, const F: u32> SubAssign for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    #[inline]
    fn sub_assign(&mut self, rhs: Self) { *self = *self - rhs; }
}

impl<S: Storage, const F: u32> MulAssign for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    #[inline]
    fn mul_assign(&mut self, rhs: Self) { *self = *self * rhs; }
}

impl<S: Storage, const F: u32> DivAssign for Fixed<S, F>
where
    Self: FixedNum<Storage = S>,
{
    #[inline]
    fn div_assign(&mut self, rhs: Self) { *self = *self / rhs; }
}

#[cfg(test)]
mod literal_parser_tests {
    macro_rules! suite {
        ($m:ident, $S:ty, $F:literal, $W:ident) => {
            mod $m {
                type FixedPoint = crate::fixed_point::Fixed<$S, $F>;
                const FRAC_BITS: u32 = $F;
                const BITS: u32 = <$S as crate::fixed_point::WideInt>::BITS;

                /// The exact parser agrees bit for bit with the canonical evaluator on
                /// every plain decimal and integer literal, in range or not: any digit
                /// count (before 0.6.4 the canonical parser truncated past 38 digits and
                /// wrapped `value * 10^dp` into i32 decimal storage on the realtime profile).
                #[test]
                fn exact_parser_matches_the_canonical_path() {
                    let int_digits = (BITS - FRAC_BITS - 1) as u64 * 30103 / 100000 + 2;
                    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
                    let mut next = |bound: u64| {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (state >> 33) % bound
                    };
                    let mut checked = 0;
                    for _ in 0..20_000 {
                        let mut s = String::new();
                        if next(2) == 0 { s.push('-'); }
                        let int_len = 1 + next(int_digits);
                        for _ in 0..int_len { s.push((b'0' + next(10) as u8) as char); }
                        let frac_len = next(46);
                        if frac_len > 0 || next(2) == 0 {
                            s.push('.');
                            for _ in 0..frac_len.max(1) { s.push((b'0' + next(10) as u8) as char); }
                        }
                        let exact = FixedPoint::try_from_str(&s);
                        let canonical = FixedPoint::try_from_str_canonical(&s);
                        match (&exact, &canonical) {
                            (Ok(a), Ok(b)) => assert_eq!(a, b, "{s}"),
                            (Err(_), Err(_)) => {}
                            _ => panic!("{s}: exact {exact:?}, canonical {canonical:?}"),
                        }
                        checked += exact.is_ok() as u32;
                    }
                    // most literals fit (at 30 fraction bits only |v| < 2 does)
                    assert!(checked > 2_000, "{checked}");
                }
            }
        };
    }
    for_each_format!(suite);
}
