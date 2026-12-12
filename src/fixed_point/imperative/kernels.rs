//! Width-generic kernels shared by the vectors, matrices, decompositions,
//! predicates, intervals and fused operations: dot products and exact
//! accumulations, the narrowings from the accumulator and the compute tier,
//! nearest division, rotations and Householder reflections, and the
//! convergence thresholds of the iterative decompositions.
//!
//! Every function here is generic over a format `T: FixedNum` and works on
//! raw words: `T::Storage`, the compute word `Compute<T>` (twice as wide, `2F`
//! fractional bits) and the accumulator `Orient<T>` (twice as wide again).
//! Each body is the code the 0.6.x profile-bound functions in `linalg` and
//! `wide_acc` carried per profile, written once; those functions now
//! delegate here with the caller's format, so each width returns the
//! integers it always did.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::FixedMatrix;
use crate::fixed_point::core_types::errors::OverflowDetected;
use crate::fixed_point::fixed_num::{Compute, Fixed, FixedNum};
use crate::fixed_point::width::{Storage, WideInt};

/// The exact accumulator of a format: the orientation accumulator of its
/// storage word.
pub(crate) type Orient<T> = <<T as FixedNum>::Storage as Storage>::Orient;

// ============================================================================
// Storage-level dot products at the compute tier
// ============================================================================

/// `sum a_i b_i` at the compute tier, unrounded. Checked: a sum beyond the
/// compute tier panics instead of wrapping. Takes the width's fast path when
/// it has one and its bound holds.
#[inline]
pub(crate) fn dot_acc<T: FixedNum>(a: &[T::Storage], b: &[T::Storage]) -> Compute<T> {
    assert_eq!(a.len(), b.len(), "compute_tier_dot_raw: length mismatch");
    if let Some(acc) = T::Storage::dot_acc_fast(a, b) {
        return acc;
    }
    dot_acc_checked::<T>(a.iter().copied().zip(b.iter().copied()))
}

/// The checked compute-tier accumulator over `(a_i, b_i)` pairs.
#[inline]
pub(crate) fn dot_acc_checked<T: FixedNum>(pairs: impl Iterator<Item = (T::Storage, T::Storage)>) -> Compute<T> {
    const OVERFLOW: &str = "compute_tier_dot: sum exceeds the compute tier";
    let mut acc = Compute::<T>::zero();
    for (x, y) in pairs {
        acc = acc.checked_add_wide(x.mul_wide(y)).expect(OVERFLOW);
    }
    acc
}

/// `init - sum a_i b_i` at the compute tier, unrounded (the products are
/// exact there). Checked like [`dot_acc`].
/// `init - sum a_i b_i` exact at the compute tier, `Err(TierOverflow)` where
/// it leaves it.
pub(crate) fn try_sub_dot_compute<T: FixedNum>(init: T::Storage, a: &[T::Storage], b: &[T::Storage]) -> Result<Compute<T>, OverflowDetected> {
    assert_eq!(a.len(), b.len(), "compute_tier_sub_dot_compute: length mismatch");
    let mut acc = T::upscale_to_compute(init);
    for (x, y) in a.iter().zip(b) {
        acc = acc.checked_sub_wide(x.mul_wide(*y)).ok_or(OverflowDetected::TierOverflow)?;
    }
    Ok(acc)
}

pub(crate) fn exact_dot<T: FixedNum>(a: &[T::Storage], b: &[T::Storage]) -> Result<Compute<T>, OverflowDetected> {
    assert_eq!(a.len(), b.len(), "exact_dot: length mismatch");
    let mut acc = Compute::<T>::zero();
    for (x, y) in a.iter().zip(b) {
        acc = acc.checked_add_wide(x.mul_wide(*y)).ok_or(OverflowDetected::TierOverflow)?;
    }
    Ok(acc)
}

// ============================================================================
// Narrowing from the accumulator (3F or 4F fractional bits)
// ============================================================================

/// Split a `3F`-scaled accumulator into its floor at the storage scale, the
/// "any discarded bit set" flag and the round bit (bit `2F-1`). The floor is
/// fits-checked against the storage tier.
#[inline]
fn split_triple<T: FixedNum>(a: Orient<T>) -> Result<(T::Storage, bool, bool), OverflowDetected> {
    let shift = 2 * T::FRAC_BITS;
    let inexact = a.low_bits_any(shift);
    let round_bit = a.bit(shift - 1);
    let floor = T::Storage::narrow_orient(a.shr_bits(shift)).ok_or(OverflowDetected::TierOverflow)?;
    Ok((floor, inexact, round_bit))
}

/// Floor of a `3F`-scaled accumulator at the storage scale.
#[inline]
pub(crate) fn narrow_triple_floor<T: FixedNum>(a: Orient<T>) -> Result<T::Storage, OverflowDetected> {
    Ok(split_triple::<T>(a)?.0)
}

/// Ceiling of a `3F`-scaled accumulator at the storage scale.
#[inline]
pub(crate) fn narrow_triple_ceil<T: FixedNum>(a: Orient<T>) -> Result<T::Storage, OverflowDetected> {
    let (floor, inexact, _) = split_triple::<T>(a)?;
    if inexact { floor.checked_add_wide(T::Storage::one()).ok_or(OverflowDetected::TierOverflow) } else { Ok(floor) }
}

/// Nearest storage value to a `3F`-scaled accumulator, ties toward +infinity.
#[inline]
pub(crate) fn narrow_triple_nearest<T: FixedNum>(a: Orient<T>) -> Result<T::Storage, OverflowDetected> {
    let (floor, _, round_bit) = split_triple::<T>(a)?;
    if round_bit { floor.checked_add_wide(T::Storage::one()).ok_or(OverflowDetected::TierOverflow) } else { Ok(floor) }
}

/// Nearest storage value to an accumulator shifted right by `shift` bits,
/// ties toward +infinity; `shift == 0` is the checked narrowing itself.
#[allow(dead_code)] // its profile-bound caller is compiled on the wider profiles only
pub(crate) fn narrow_shifted_nearest<T: FixedNum>(a: Orient<T>, shift: u32) -> Result<T::Storage, OverflowDetected> {
    if shift == 0 {
        return T::Storage::narrow_orient(a).ok_or(OverflowDetected::TierOverflow);
    }
    let round_bit = a.bit(shift - 1);
    let floor = T::Storage::narrow_orient(a.shr_bits(shift)).ok_or(OverflowDetected::TierOverflow)?;
    if round_bit { floor.checked_add_wide(T::Storage::one()).ok_or(OverflowDetected::TierOverflow) } else { Ok(floor) }
}

/// An exact product of two compute values (`4F` fractional bits) rounded
/// to the compute tier, nearest with ties toward +infinity; checked.
#[inline]
pub(crate) fn narrow_product_to_compute<T: FixedNum>(a: Orient<T>) -> Result<Compute<T>, OverflowDetected> {
    let shift = 2 * T::FRAC_BITS;
    let round_bit = a.bit(shift - 1);
    let floor = T::Storage::narrow_orient_to_compute(a.shr_bits(shift)).ok_or(OverflowDetected::TierOverflow)?;
    if round_bit { floor.checked_add_wide(Compute::<T>::one()).ok_or(OverflowDetected::TierOverflow) } else { Ok(floor) }
}

/// An accumulator value scaled by `2^-shift` and rounded to the compute word,
/// nearest with ties toward +infinity; checked. With `shift = 2F` this is
/// [`narrow_product_to_compute`].
#[inline]
pub(crate) fn narrow_orient_shifted_to_compute<T: FixedNum>(a: Orient<T>, shift: u32) -> Result<Compute<T>, OverflowDetected> {
    if shift == 0 {
        return T::Storage::narrow_orient_to_compute(a).ok_or(OverflowDetected::TierOverflow);
    }
    let round_bit = a.bit(shift - 1);
    let floor = T::Storage::narrow_orient_to_compute(a.shr_bits(shift)).ok_or(OverflowDetected::TierOverflow)?;
    if round_bit { floor.checked_add_wide(Compute::<T>::one()).ok_or(OverflowDetected::TierOverflow) } else { Ok(floor) }
}

// ============================================================================
// Coefficient precision of the rotations and reflections
// ============================================================================

/// Fractional bits of the rotation coefficients and of the normalised
/// Householder directions (magnitudes at most one) of the decompositions.
///
/// The compute tier's `2F` wherever `2F >= W` (the storage word's width):
/// a coefficient then carries at least the word's own relative precision,
/// and these formats return the integers they returned in 0.7.0. On the i32
/// word with `F < 16` a coefficient at `2F` bits is coarser than the entries
/// it rotates: an entry of magnitude `x` moves by about `x 2^-2F`, which is
/// `x 2^-F` units, 129 units at Q22.10 for `x = 2^17` and millions at Q30.2.
/// There the coefficients carry `2W - 16` bits (48), formed exactly from
/// integer square roots on the accumulator, so a rotation moves an entry by
/// well under a unit at every magnitude the format holds.
#[inline]
pub(crate) fn coefficient_bits<T: FixedNum>() -> u32 {
    let (w, two_f) = (<T::Storage as WideInt>::BITS, 2 * T::FRAC_BITS);
    if two_f >= w { two_f } else { 2 * w - 16 }
}

/// Whether this format carries its coefficients beyond the compute tier's `2F`.
#[inline]
pub(crate) fn wide_coefficients<T: FixedNum>() -> bool {
    coefficient_bits::<T>() != 2 * T::FRAC_BITS
}

/// `|x|` of an accumulator value.
#[inline]
fn orient_abs<T: FixedNum>(x: Orient<T>) -> Orient<T> {
    if x.is_negative() { -x } else { x }
}

/// `round(num / den)` for `den > 0`, nearest with ties toward +infinity.
fn orient_divide_nearest<T: FixedNum>(num: Orient<T>, den: Orient<T>) -> Orient<T> {
    let (q, r) = num.divmod(den);
    let r_abs = orient_abs::<T>(r);
    let twice = r_abs + r_abs;
    // divmod truncates toward zero: the remainder carries the sign of num
    if num.is_negative() {
        if twice > den { q - Orient::<T>::one() } else { q }
    } else if twice >= den {
        q + Orient::<T>::one()
    } else {
        q
    }
}

/// `values` widened to the accumulator and scaled by a common power of two
/// until the largest has `target` bits: up exactly, or down (truncating) when
/// larger. For the ratios formed from them only the direction matters.
fn orient_scaled_to<T: FixedNum>(values: &[Compute<T>], target: u32) -> Vec<Orient<T>> {
    let bits = values.iter().map(|v| v.magnitude_bit_length()).max().unwrap_or(0);
    values
        .iter()
        .map(|&v| {
            let o = T::Storage::widen_compute(v);
            if bits <= target { o.shl_bits(target - bits) } else { o.shr_bits(bits - target) }
        })
        .collect()
}

/// `2^C` as a compute raw: one at the coefficient precision.
#[inline]
fn coefficient_one<T: FixedNum>() -> Compute<T> {
    compute_quanta::<T>(coefficient_bits::<T>())
}

/// `round(num 2^C / den)` narrowed to the compute word, for `den > 0`.
fn coefficient_ratio<T: FixedNum>(num: Orient<T>, den: Orient<T>) -> Result<Compute<T>, OverflowDetected> {
    let q = orient_divide_nearest::<T>(num.shl_bits(coefficient_bits::<T>()), den);
    T::Storage::narrow_orient_to_compute(q).ok_or(OverflowDetected::TierOverflow)
}

// ============================================================================
// Division of an accumulator by a compute value, one rounding
// ============================================================================

/// `num / den` rounded to nearest, ties toward +infinity, on the accumulator.
fn divide_nearest<T: FixedNum>(num: Orient<T>, den: Compute<T>) -> Result<Orient<T>, OverflowDetected> {
    let d = T::Storage::widen_compute(den);
    if d == Orient::<T>::zero() {
        return Err(OverflowDetected::DivisionByZero);
    }
    let (q, r) = num.divmod(d);
    let positive = num.is_negative() == d.is_negative();
    let r_abs = if r.is_negative() { -r } else { r };
    let d_abs = if d.is_negative() { -d } else { d };
    let twice = r_abs + r_abs;
    let bump = if positive { twice >= d_abs } else { twice > d_abs };
    let one = Orient::<T>::one();
    Ok(if bump { if positive { q + one } else { q - one } } else { q })
}

/// `num / den` rounded once to the nearest storage value.
pub(crate) fn divide_to_storage_nearest<T: FixedNum>(num: Orient<T>, den: Compute<T>) -> Result<T::Storage, OverflowDetected> {
    T::Storage::narrow_orient(divide_nearest::<T>(num, den)?).ok_or(OverflowDetected::TierOverflow)
}

/// `num / den` rounded once to the nearest compute value.
pub(crate) fn divide_to_compute_nearest<T: FixedNum>(num: Orient<T>, den: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
    T::Storage::narrow_orient_to_compute(divide_nearest::<T>(num, den)?).ok_or(OverflowDetected::TierOverflow)
}

// ============================================================================
// Compute-level dot products on the accumulator
// ============================================================================

/// The exact `sum a_i b_i` of compute values on the accumulator.
pub(crate) fn exact_dot_compute<T: FixedNum>(a: &[Compute<T>], b: &[Compute<T>]) -> Result<Orient<T>, OverflowDetected> {
    assert_eq!(a.len(), b.len(), "exact_dot_compute: length mismatch");
    let mut sum = Orient::<T>::zero();
    for (x, y) in a.iter().zip(b) {
        sum = sum.add_exact(T::Storage::widen_product(*x, *y))?;
    }
    Ok(sum)
}

/// `init - sum a_i b_i` of compute values, the difference formed exactly on
/// the accumulator and rounded once to the compute tier.
pub(crate) fn exact_sub_dot_compute<T: FixedNum>(init: Compute<T>, a: &[Compute<T>], b: &[Compute<T>]) -> Result<Compute<T>, OverflowDetected> {
    let one = T::make_compute_int(1);
    let dot = exact_dot_compute::<T>(a, b)?;
    narrow_product_to_compute::<T>(T::Storage::widen_product(init, one).add_exact(-dot)?)
}

/// `a * b` of compute values rounded once to the compute tier.
#[inline]
pub(crate) fn compute_product<T: FixedNum>(a: Compute<T>, b: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
    narrow_product_to_compute::<T>(T::Storage::widen_product(a, b))
}

// ============================================================================
// Compute-tier helpers of the decompositions
// ============================================================================

#[inline]
/// `|v|` as a magnitude for comparisons and thresholds. The compute word's
/// minimum has no positive twin (negating it panicked); its magnitude reads
/// as the word's maximum, one compute unit below the true value, which
/// orders it above every other magnitude and cannot reach storage either way.
pub(crate) fn compute_abs<T: FixedNum>(v: Compute<T>) -> Compute<T> {
    if !v.is_negative() {
        return v;
    }
    match T::compute_checked_negate(v) {
        Ok(n) => n,
        Err(_) => T::compute_checked_negate(v.checked_add_wide(Compute::<T>::one()).unwrap_or(v)).unwrap_or(v),
    }
}

#[inline]
pub(crate) fn compute_abs_shr<T: FixedNum>(v: Compute<T>, shift: u32) -> Compute<T> {
    compute_abs::<T>(v).shr_bits(shift)
}

/// `2^shift` as a compute raw.
#[inline]
pub(crate) fn compute_quanta<T: FixedNum>(shift: u32) -> Compute<T> {
    Compute::<T>::one().shl_bits(shift)
}

/// Deflation threshold of the iterative decompositions: `2^-(3F/2)` of the
/// magnitude, at least `2^(F/2)` compute quanta. Deflating an entry `e` next
/// to `d` moves a separated eigen- or singular value by about `e² / d`, at most
/// `2^(W-1-3F)` units at the top of the range: on the formats with wide
/// coefficients ([`coefficient_bits`], F < 16 on the i32 word) the relative
/// shift is at least `(W+3)/2` instead, which keeps that below a quarter unit.
#[inline]
pub(crate) fn compute_deflation_threshold<T: FixedNum>(magnitude: Compute<T>) -> Compute<T> {
    let f = T::FRAC_BITS;
    let shift = if wide_coefficients::<T>() { (f * 3 / 2).max((<T::Storage as WideInt>::BITS + 3) / 2) } else { f * 3 / 2 };
    compute_abs_shr::<T>(magnitude, shift).max(compute_quanta::<T>(f / 2))
}

#[inline]
pub(crate) fn compute_noise_floor<T: FixedNum>() -> Compute<T> {
    compute_quanta::<T>(T::FRAC_BITS / 2)
}

#[inline]
pub(crate) fn compute_stagnation_threshold<T: FixedNum>(magnitude: Compute<T>) -> Compute<T> {
    let f = T::FRAC_BITS;
    compute_abs_shr::<T>(magnitude, f).max(compute_quanta::<T>(f / 2))
}

/// Significant bits of a compute value's magnitude.
#[inline]
pub(crate) fn compute_bit_length<T: FixedNum>(v: Compute<T>) -> u32 {
    v.magnitude_bit_length()
}

/// The shift that brings the largest of `values` up to the compute unit's
/// bit length (0 if any already reaches it).
pub(crate) fn scale_up_exponent<T: FixedNum>(values: &[Compute<T>]) -> u32 {
    let bits = values.iter().map(|&v| compute_bit_length::<T>(v)).max().unwrap_or(0);
    let unit_bits = 2 * T::FRAC_BITS;
    if bits == 0 || bits >= unit_bits { 0 } else { unit_bits - bits }
}

/// A compute value scaled by `2^-shift`, rounded once to the nearest storage
/// value (ties toward +infinity).
pub(crate) fn downscale_shifted_to_storage<T: FixedNum>(v: Compute<T>, shift: u32) -> Result<T::Storage, OverflowDetected> {
    if shift == 0 {
        return T::downscale_to_storage(v);
    }
    let f = T::FRAC_BITS;
    let half = compute_quanta::<T>(f + shift - 1);
    let q = T::compute_checked_add(v, half)?.shr_bits(f + shift);
    T::downscale_to_storage(q.shl_bits(f))
}

/// The convergence threshold of the iterative decompositions for a value of
/// this magnitude: `|magnitude| >> CONVERGENCE_SHIFT`, at least one quantum.
pub(crate) fn convergence_threshold<S: Storage, const F: u32>(magnitude: Fixed<S, F>) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let shifted = magnitude.abs().raw().shr_bits(<Fixed<S, F> as FixedNum>::CONVERGENCE_SHIFT);
    if shifted == S::zero() { Fixed::from_raw(S::one()) } else { Fixed::from_raw(shifted) }
}

// ============================================================================
// Rotations and reflections on compute-tier state
// ============================================================================

/// A Givens rotation held at the compute tier, its coefficients at
/// [`coefficient_bits`] fractional bits.
#[derive(Clone, Copy)]
pub(crate) struct Rotation<T: FixedNum> {
    cs: Compute<T>,
    sn: Compute<T>,
}

impl<T: FixedNum> Rotation<T> {
    #[inline]
    pub(crate) fn from_parts(cs: Compute<T>, sn: Compute<T>) -> Self {
        Rotation { cs, sn }
    }

    /// The rotation that zeroes `b` against `a`, from compute-tier values.
    pub(crate) fn zeroing_compute(a: Compute<T>, b: Compute<T>) -> Result<Self, OverflowDetected> {
        if wide_coefficients::<T>() {
            return Self::zeroing_exact(a, b);
        }
        let one = T::make_compute_int(1);
        let zero = T::make_compute_int(0);
        if T::compute_is_zero(&b) {
            return Ok(Rotation { cs: one, sn: zero });
        }
        if T::compute_is_zero(&a) {
            let sn = if b.is_negative() { T::compute_negate(one) } else { one };
            return Ok(Rotation { cs: zero, sn });
        }
        if compute_abs::<T>(b) > compute_abs::<T>(a) {
            let tau = T::compute_divide(a, b)?;
            let inv = T::compute_divide(one, T::sqrt_at_compute_tier(T::compute_add(one, T::compute_multiply(tau, tau))))?;
            let sn = if b.is_negative() { T::compute_negate(inv) } else { inv };
            Ok(Rotation { cs: T::compute_multiply(sn, tau), sn })
        } else {
            let tau = T::compute_divide(b, a)?;
            let inv = T::compute_divide(one, T::sqrt_at_compute_tier(T::compute_add(one, T::compute_multiply(tau, tau))))?;
            let cs = if a.is_negative() { T::compute_negate(inv) } else { inv };
            Ok(Rotation { cs, sn: T::compute_multiply(cs, tau) })
        }
    }

    /// [`zeroing_compute`](Self::zeroing_compute) at [`coefficient_bits`]:
    /// `cs = a / r`, `sn = b / r` with `r = isqrt(a² + b²)` formed exactly on
    /// the accumulator after an exact scale-up, each quotient rounded once.
    fn zeroing_exact(a: Compute<T>, b: Compute<T>) -> Result<Self, OverflowDetected> {
        let (one, zero) = (coefficient_one::<T>(), T::make_compute_int(0));
        if T::compute_is_zero(&b) {
            return Ok(Rotation { cs: one, sn: zero });
        }
        if T::compute_is_zero(&a) {
            let sn = if b.is_negative() { T::compute_negate(one) } else { one };
            return Ok(Rotation { cs: zero, sn });
        }
        let w = <T::Storage as WideInt>::BITS;
        let v = orient_scaled_to::<T>(&[a, b], 2 * w - 2);
        let r = (v[0] * v[0] + v[1] * v[1]).isqrt();
        Ok(Rotation { cs: coefficient_ratio::<T>(v[0], r)?, sn: coefficient_ratio::<T>(v[1], r)? })
    }

    /// The Jacobi rotation of the symmetric 2×2 problem with
    /// `num = a_pp - a_qq`, `den = 2 a_pq` (`den != 0`), at
    /// [`coefficient_bits`], with its `t = tan θ` (`|t| <= 1`): with
    /// `N = |num|`, `D = |den|`, `R = sqrt(N² + D²)` and `M = N + R`,
    /// `|t| = D / M`, `cs = M / sqrt(M² + D²)`, `|sn| = D / sqrt(M² + D²)`, the
    /// roots integer square roots on the accumulator after an exact scale-up and
    /// each quotient rounded once. `t` and `sn` are negative when `num` and
    /// `den` have opposite signs (`num != 0`).
    pub(crate) fn jacobi_exact(num: Compute<T>, den: Compute<T>) -> Result<(Self, Compute<T>), OverflowDetected> {
        let w = <T::Storage as WideInt>::BITS;
        let negative = !T::compute_is_zero(&num) && (num.is_negative() != den.is_negative());
        let v = orient_scaled_to::<T>(&[compute_abs::<T>(num), compute_abs::<T>(den)], 2 * w - 3);
        let (n_abs, d_abs) = (v[0], v[1]);
        let m = n_abs + (n_abs * n_abs + d_abs * d_abs).isqrt();
        let q = (m * m + d_abs * d_abs).isqrt();
        let (t, cs, sn) = (coefficient_ratio::<T>(d_abs, m)?, coefficient_ratio::<T>(m, q)?, coefficient_ratio::<T>(d_abs, q)?);
        let (t, sn) = if negative { (T::compute_negate(t), T::compute_negate(sn)) } else { (t, sn) };
        Ok((Rotation { cs, sn }, t))
    }

    /// `(cs x + sn y, -sn x + cs y)`, each formed exactly and rounded once.
    pub(crate) fn apply_compute(&self, x: Compute<T>, y: Compute<T>) -> Result<(Compute<T>, Compute<T>), OverflowDetected> {
        let first = T::Storage::widen_product(self.cs, x).add_exact(T::Storage::widen_product(self.sn, y))?;
        let second = T::Storage::widen_product(T::compute_negate(self.sn), x).add_exact(T::Storage::widen_product(self.cs, y))?;
        Ok((narrow_coefficient_product::<T>(first)?, narrow_coefficient_product::<T>(second)?))
    }

    /// `cs x + sn y`, formed exactly and rounded once.
    pub(crate) fn combine_compute(&self, x: Compute<T>, y: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
        narrow_coefficient_product::<T>(T::Storage::widen_product(self.cs, x).add_exact(T::Storage::widen_product(self.sn, y))?)
    }

    #[inline]
    pub(crate) fn cos_times_compute(&self, x: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
        coefficient_product::<T>(self.cs, x)
    }

    #[inline]
    pub(crate) fn sin_times_compute(&self, x: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
        coefficient_product::<T>(self.sn, x)
    }

    #[inline]
    pub(crate) fn neg_sin_times_compute(&self, x: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
        coefficient_product::<T>(T::compute_negate(self.sn), x)
    }
}

/// An exact product with one factor at [`coefficient_bits`] rounded once to
/// the compute tier (with `2F` coefficient bits: [`narrow_product_to_compute`]).
#[inline]
fn narrow_coefficient_product<T: FixedNum>(a: Orient<T>) -> Result<Compute<T>, OverflowDetected> {
    narrow_orient_shifted_to_compute::<T>(a, coefficient_bits::<T>())
}

/// `coefficient * x` rounded once to the compute tier.
#[inline]
pub(crate) fn coefficient_product<T: FixedNum>(coefficient: Compute<T>, x: Compute<T>) -> Result<Compute<T>, OverflowDetected> {
    narrow_coefficient_product::<T>(T::Storage::widen_product(coefficient, x))
}

/// The Householder vector of `x` at the compute tier, with `v . v`, after a
/// power-of-two normalisation of `x` to the compute unit's bit length (so
/// the squared norm neither overflows nor underflows). `None` for a zero
/// vector or when the reflection would be the identity.
pub(crate) fn householder_vector_compute<T: FixedNum>(
    x: &[Compute<T>],
) -> Result<Option<(Vec<Compute<T>>, Compute<T>)>, OverflowDetected> {
    let bits = x.iter().map(|&xi| compute_bit_length::<T>(xi)).max().unwrap_or(0);
    if bits == 0 {
        return Ok(None);
    }
    if wide_coefficients::<T>() {
        return householder_vector_exact::<T>(x, bits);
    }
    let unit_bits = 2 * T::FRAC_BITS;
    let scaled: Vec<Compute<T>>;
    let x = if bits < unit_bits {
        scaled = x.iter().map(|&xi| xi.shl_bits(unit_bits - bits)).collect();
        &scaled[..]
    } else if bits > unit_bits {
        scaled = x.iter().map(|&xi| xi.shr_bits(bits - unit_bits)).collect();
        &scaled[..]
    } else {
        x
    };
    let xx = narrow_product_to_compute::<T>(exact_dot_compute::<T>(x, x)?)?;
    if T::compute_is_zero(&xx) {
        return Ok(None);
    }
    let norm = T::sqrt_at_compute_tier(xx);
    let alpha = if x[0].is_negative() { norm } else { T::compute_negate(norm) };
    let mut v = x.to_vec();
    v[0] = T::compute_checked_add(x[0], T::compute_negate(alpha))?;
    let vv = narrow_product_to_compute::<T>(exact_dot_compute::<T>(&v, &v)?)?;
    if T::compute_is_zero(&vv) {
        return Ok(None);
    }
    Ok(Some((v, vv)))
}

/// [`householder_vector_compute`] at [`coefficient_bits`]: `x` normalised to
/// `C` bits (scaled up exactly, or down when larger), `|x|` the nearest
/// integer square root of the exact `x . x` (no rounded intermediate), and
/// `v . v` rounded once by `2^C`, the scale [`reflect_compute`] divides by.
fn householder_vector_exact<T: FixedNum>(x: &[Compute<T>], bits: u32) -> Result<Option<(Vec<Compute<T>>, Compute<T>)>, OverflowDetected> {
    let unit_bits = coefficient_bits::<T>();
    let x: Vec<Compute<T>> = if bits < unit_bits {
        x.iter().map(|&xi| xi.shl_bits(unit_bits - bits)).collect()
    } else if bits > unit_bits {
        x.iter().map(|&xi| xi.shr_bits(bits - unit_bits)).collect()
    } else {
        x.to_vec()
    };
    let xx = exact_dot_compute::<T>(&x, &x)?;
    if xx == Orient::<T>::zero() {
        return Ok(None);
    }
    let root = xx.isqrt();
    // nearest: (root + 1/2)² = root² + root + 1/4 < xx exactly when xx - root² > root
    let root = if xx - root * root > root { root + Orient::<T>::one() } else { root };
    let norm = T::Storage::narrow_orient_to_compute(root).ok_or(OverflowDetected::TierOverflow)?;
    let alpha = if x[0].is_negative() { norm } else { T::compute_negate(norm) };
    let mut v = x;
    v[0] = T::compute_checked_add(v[0], T::compute_negate(alpha))?;
    let vv = narrow_coefficient_product::<T>(exact_dot_compute::<T>(&v, &v)?)?;
    if T::compute_is_zero(&vv) {
        return Ok(None);
    }
    Ok(Some((v, vv)))
}

/// `w -= 2 (v . w) / (v . v) v` at the compute tier: the dot exact, each
/// update one exact quotient rounded once. `v . v` is scaled by `2^C`
/// ([`coefficient_bits`]), as [`householder_vector_compute`] returns it.
pub(crate) fn reflect_compute<T: FixedNum>(
    w: &mut [Compute<T>], v: &[Compute<T>], v_dot_v: Compute<T>,
) -> Result<(), OverflowDetected> {
    let vw = narrow_coefficient_product::<T>(exact_dot_compute::<T>(v, w)?)?;
    if T::compute_is_zero(&vw) {
        return Ok(());
    }
    let two_vw = T::compute_checked_add(vw, vw)?;
    for (wk, vk) in w.iter_mut().zip(v) {
        let update = divide_to_compute_nearest::<T>(T::Storage::widen_product(two_vw, *vk), v_dot_v)?;
        *wk = T::compute_checked_add(*wk, T::compute_negate(update))?;
    }
    Ok(())
}

// ============================================================================
// Value-level forms used by the containers
// ============================================================================

/// A compute-tier accumulator rounded to the nearest storage value. Panics
/// if the result exceeds the storage tier's range, matching the infallible
/// imperative transcendentals.
#[inline]
pub(crate) fn round_to_storage<T: FixedNum>(acc: Compute<T>) -> T::Storage {
    T::downscale_to_storage(acc).expect("round_to_storage: result exceeds storage tier range")
}

/// The dot product of two slices of values: accumulated at the compute tier
/// and rounded to storage once (nearest, ties toward +infinity).
///
/// Panics if the slices have different lengths or the result leaves storage.
#[inline]
pub(crate) fn dot<S: Storage, const F: u32>(a: &[Fixed<S, F>], b: &[Fixed<S, F>]) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    assert_eq!(a.len(), b.len(), "compute_tier_dot: length mismatch");
    let acc = dot_acc::<Fixed<S, F>>(Fixed::raw_slice(a), Fixed::raw_slice(b));
    Fixed::from_raw(round_to_storage::<Fixed<S, F>>(acc))
}

/// `sqrt(sum a_i b_i)` with the sum and the root at the compute tier and one
/// rounding to storage. `Err(DomainError)` for a negative sum.
pub(crate) fn sqrt_dot<T: FixedNum>(a: &[T::Storage], b: &[T::Storage]) -> Result<T::Storage, OverflowDetected> {
    let acc = try_dot_acc::<T>(a, b)?;
    if acc.is_negative() {
        return Err(OverflowDetected::DomainError);
    }
    sqrt_to_storage::<T>(acc)
}

/// The square root of a non-negative compute-tier value, correctly rounded
/// to storage (a root is never exactly half way between two values).
///
/// The compute-tier root rounded again misrounds about once in `2^F` cases:
/// when the root lies just below a half, the compute-tier root lands on the
/// half and the second rounding takes it up. Here the candidate is corrected
/// exactly: with `N` the raw of `acc`, the nearest integer to `sqrt(N)` is the
/// `r` with `r^2 - r < N <= r^2 + r`.
pub(crate) fn sqrt_to_storage<T: FixedNum>(acc: Compute<T>) -> Result<T::Storage, OverflowDetected> {
    let mut r = T::downscale_to_storage(T::sqrt_at_compute_tier(acc))?;
    let one = <T::Storage as WideInt>::one();
    for _ in 0..4 {
        let (sq, rw) = (r.mul_wide(r), r.widen());
        let above = sq.checked_add_wide(rw).map_or(false, |limit| acc > limit);
        let below = r != <T::Storage as WideInt>::zero() && sq.checked_sub_wide(rw).map_or(false, |limit| acc <= limit);
        if above {
            r = r.checked_add_wide(one).ok_or(OverflowDetected::TierOverflow)?;
        } else if below {
            r = r.checked_sub_wide(one).ok_or(OverflowDetected::TierOverflow)?;
        } else {
            break;
        }
    }
    Ok(r)
}

/// `v / sqrt(n)` in storage units, correctly rounded (nearest, ties toward
/// +infinity), given a candidate within a unit or two: `v` a storage raw,
/// `n` a positive sum of squares of storage raws (compute word).
///
/// The quotient by a root that was itself rounded lands on the wrong side of
/// a half about once in `2^F` components. With `s = 2 v 2^F` the candidate
/// `c` is right when `2c - 1 <= s / sqrt(n) < 2c + 1`, decided exactly by
/// comparing `s^2` with `m^2 n` on the accumulator.
pub(crate) fn nearest_ratio_to_root<T: FixedNum>(v: T::Storage, n: Compute<T>, candidate: T::Storage) -> T::Storage {
    let one = <T::Storage as WideInt>::one();
    let s = v.widen().shl_bits(T::FRAC_BITS + 1);
    let s_sq = <T::Storage as Storage>::widen_product(s, s);
    // s / sqrt(n) >= m, for a storage integer m
    let at_least = |m: T::Storage| -> bool {
        match (s.is_negative(), m.is_negative()) {
            (false, true) => true,
            (true, false) => m == <T::Storage as WideInt>::zero() && s == Compute::<T>::zero(),
            (neg, _) => {
                let rhs = <T::Storage as Storage>::widen_product(m.mul_wide(m), n);
                if neg { s_sq <= rhs } else { s_sq >= rhs }
            }
        }
    };
    let mut c = candidate;
    for _ in 0..4 {
        let (Some(twice), ) = (c.checked_add_wide(c), ) else { break };
        let (Some(lo), Some(hi)) = (twice.checked_sub_wide(one), twice.checked_add_wide(one)) else { break };
        if at_least(hi) {
            c = c.checked_add_wide(one).unwrap_or(c);
        } else if !at_least(lo) {
            c = c.checked_sub_wide(one).unwrap_or(c);
        } else {
            break;
        }
    }
    c
}

/// Guard bits of [`ratio_to_root`]'s quotient.
const RATIO_GUARD: u32 = 8;

/// The compute-tier root `r` of a positive compute value `n` (both at `2F`
/// fraction bits, so `r ~ sqrt(n 2^(2F))`), corrected toward the floor, and
/// whether `r^2 <= n 2^(2F) < (r + 1)^2` was reached (checked exactly on the
/// accumulator; a few steps suffice for an engine within units of the root,
/// and `false` only says the guard may not be used).
pub(crate) fn floor_root_compute<T: FixedNum>(n: Compute<T>) -> (Compute<T>, bool) {
    let one = Compute::<T>::one();
    let sq = |r: Compute<T>| <T::Storage as Storage>::widen_product(r, r);
    let target = <T::Storage as Storage>::widen_compute(n).shl_bits(2 * T::FRAC_BITS);
    let mut r = T::sqrt_at_compute_tier(n);
    for _ in 0..16 {
        if r.is_negative() { return (r, false); }
        if sq(r) > target { r = r - one; } else if sq(r + one) <= target { r = r + one; } else { return (r, true); }
    }
    (r, false)
}

/// `v / sqrt(n)` in storage units, correctly rounded (nearest, ties toward
/// +infinity): `v` a storage raw, `n` a positive sum of squares of storage
/// raws (compute word) with `|v|^2 <= n`, `root` and `is_floor` from
/// [`floor_root_compute`].
///
/// The quotient `v 2^(2F + 8) / root` carries eight guard bits. Its distance
/// from the true ratio is below one guard unit once `root >= 2^(F + 9)`:
/// half a unit from its own rounding, and `|q| / root <= 2^(F + 8) / root <=
/// 1/2` from the root being up to one compute unit short. A quotient at
/// least two guard units from a rounding boundary therefore decides the
/// nearest value; one nearer (about 1 component in 64), or a short vector,
/// is decided exactly by [`nearest_ratio_to_root`].
pub(crate) fn ratio_to_root<T: FixedNum>(v: T::Storage, n: Compute<T>, root: Compute<T>, is_floor: bool) -> Result<T::Storage, OverflowDetected> {
    let one = Compute::<T>::one().shl_bits(T::FRAC_BITS);
    // v at 3F over the root at 2F: |v / root| <= 1 (+ rounding), never overflows
    let numer = <T::Storage as Storage>::widen_product(T::upscale_to_compute(v), one);
    if is_floor && root.magnitude_bit_length() > T::FRAC_BITS + RATIO_GUARD + 1 {
        let q = divide_nearest::<T>(numer.shl_bits(RATIO_GUARD), root)?;
        let half = Orient::<T>::one().shl_bits(RATIO_GUARD - 1);
        let shifted = q + half;
        // (q + 1/2 unit) mod one storage unit: 0 is a rounding boundary
        let low = shifted.word(0) & ((1u64 << RATIO_GUARD) - 1);
        if low >= 2 && low <= (1u64 << RATIO_GUARD) - 2 {
            return T::Storage::narrow_orient(shifted.shr_bits(RATIO_GUARD)).ok_or(OverflowDetected::TierOverflow);
        }
    }
    let c = divide_to_storage_nearest::<T>(numer, root)?;
    Ok(nearest_ratio_to_root::<T>(v, n, c))
}

/// `1 / sqrt(x)` to storage for a positive compute-tier value `x`.
///
/// The radicand is first scaled by an even power of two to the top of the
/// compute word, so its root and the quotient keep the full word of
/// significant bits whatever the size of `x`; the power of two is taken out
/// again by one shift with one rounding (nearest, ties toward +infinity).
/// Dividing one by a root taken at the compute tier's fixed resolution lost
/// accuracy as `x` became small: about `2^-F / x` storage units.
pub(crate) fn reciprocal_root_to_storage<T: FixedNum>(x: Compute<T>) -> Result<T::Storage, OverflowDetected> {
    reciprocal_root_of_mean_to_storage::<T>(x, 1)
}

/// `1 / sqrt(x / count)` to storage, `count >= 1`: the division by the count
/// is made on the scaled radicand, where it costs no accuracy (dividing a
/// small sum first rounded it at the compute tier's resolution).
pub(crate) fn reciprocal_root_of_mean_to_storage<T: FixedNum>(x: Compute<T>, count: usize) -> Result<T::Storage, OverflowDetected> {
    if x.is_negative() {
        return Err(OverflowDetected::DomainError);
    }
    if x == Compute::<T>::zero() {
        return Err(OverflowDetected::DivisionByZero);
    }
    let wc = <Compute<T> as WideInt>::BITS;
    let f = T::FRAC_BITS;
    // m = x * 2^up with an even `up`, of bit length wc - 2 or wc - 3
    let up = (wc - 2 - x.magnitude_bit_length()) & !1;
    let m = x.shl_bits(up);
    let m = if count > 1 { T::compute_div_count(m, count)? } else { m };
    // root = sqrt(m_raw) * 2^F as a raw; q = 2^(wc - 2 + F) / sqrt(m_raw)
    let root = T::sqrt_at_compute_tier(m);
    let q = T::compute_divide(Compute::<T>::one().shl_bits(wc - 2), root)?;
    // the storage raw is 2^(2F + up / 2) / sqrt(m_raw) = q * 2^(F + up / 2 + 2 - wc)
    let shift = f as i64 + (up / 2) as i64 + 2 - wc as i64;
    let raw = if shift >= 0 {
        let shift = shift as u32;
        if q.magnitude_bit_length() + shift >= wc - 1 {
            return Err(OverflowDetected::TierOverflow);
        }
        q.shl_bits(shift)
    } else {
        let down = (-shift) as u32;
        let half = Compute::<T>::one().shl_bits(down - 1);
        q.checked_add_wide(half).ok_or(OverflowDetected::TierOverflow)?.shr_bits(down)
    };
    <T::Storage as Storage>::narrow(raw).ok_or(OverflowDetected::TierOverflow)
}

/// [`dot_acc`] returning `Err(TierOverflow)` where the sum leaves the compute
/// tier: the same exact integer, through the same fast path when its bound
/// holds.
#[inline]
pub(crate) fn try_dot_acc<T: FixedNum>(a: &[T::Storage], b: &[T::Storage]) -> Result<Compute<T>, OverflowDetected> {
    assert_eq!(a.len(), b.len(), "compute_tier_dot_raw: length mismatch");
    match T::Storage::dot_acc_fast(a, b) {
        Some(acc) => Ok(acc),
        None => exact_dot::<T>(a, b),
    }
}

/// The largest value of a storage word.
pub(crate) fn largest_storage<S: Storage>() -> S {
    let mut bytes = vec![0xffu8; S::BYTES];
    bytes[0] = 0x7f;
    S::from_be_slice(&bytes)
}

/// [`dot`] on raw slices.
#[inline]
pub(crate) fn dot_raw<T: FixedNum>(a: &[T::Storage], b: &[T::Storage]) -> T::Storage {
    round_to_storage::<T>(dot_acc::<T>(a, b))
}

/// A compute value scaled by `2^shift` (the caller has bounded the bit length).
#[inline]
pub(crate) fn compute_scale_up<T: FixedNum>(v: Compute<T>, shift: u32) -> Compute<T> {
    v.shl_bits(shift)
}

/// v^T M v exactly at 3F (the orient accumulator): each product of three
/// storage values is exact, and the sum is checked.
pub(crate) fn quadratic_form_exact<S: Storage, const F: u32>(v: &[S], m: &FixedMatrix<Fixed<S, F>>) -> Result<Orient<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let n = v.len();
    assert!(m.is_square() && m.rows() == n, "quadratic_form: dimension mismatch");
    let mut sum = Orient::<Fixed<S, F>>::zero();
    for i in 0..n {
        let vi = v[i];
        let vv = vi.mul_wide(vi);
        sum = sum.add_exact(S::widen_product(m.get(i, i).raw().widen(), vv))?;
        for j in (i + 1)..n {
            // W+1 bits at most: exact at the compute width (2W).
            let pair = m.get(i, j).raw().widen() + m.get(j, i).raw().widen();
            let vv = vi.mul_wide(v[j]);
            sum = sum.add_exact(S::widen_product(pair, vv))?;
        }
    }
    Ok(sum)
}

#[cfg(test)]
mod narrowing_tests {
    //! The three narrowings and the storage-nearest division on the exact
    //! quadratic form, on every format in one build (these were the tests of
    //! the former `wide_acc` module, which was bound to the 0.6.x build's profile).
    use super::*;
    use crate::fixed_point::{I256, I512};

    fn qf<S: Storage, const F: u32>(v: &[Fixed<S, F>], m: &FixedMatrix<Fixed<S, F>>) -> Orient<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S>,
    {
        quadratic_form_exact(Fixed::raw_slice(v), m).unwrap()
    }

    fn check<S: Storage, const F: u32>()
    where
        Fixed<S, F>: FixedNum<Storage = S>,
    {
        let one = Fixed::<S, F>::one();
        let s_one = S::one();
        let zero = S::ZERO;
        // a storage value widened to the accumulator, times 2^(2F), narrows
        // back under all three rules with nothing discarded
        let third = (one / Fixed::<S, F>::from_int(3)).raw();
        let mut m = FixedMatrix::<Fixed<S, F>>::new(1, 1);
        m.set(0, 0, Fixed::from_raw(third));
        let a = qf(&[one], &m);
        assert_eq!(narrow_triple_floor::<Fixed<S, F>>(a).unwrap(), third);
        assert_eq!(narrow_triple_ceil::<Fixed<S, F>>(a).unwrap(), third);
        assert_eq!(narrow_triple_nearest::<Fixed<S, F>>(a).unwrap(), third);
        // v = [1/2], m = [[2 ulp]]: exactly half an ulp, a tie; floor 0, ceil
        // 1, nearest toward +infinity 1; the negative twin -1, 0, 0
        let half = one / Fixed::<S, F>::from_int(2);
        let two_ulp = Fixed::<S, F>::from_raw(s_one + s_one);
        m.set(0, 0, two_ulp);
        let a = qf(&[half], &m);
        assert_eq!(narrow_triple_floor::<Fixed<S, F>>(a).unwrap(), zero);
        assert_eq!(narrow_triple_ceil::<Fixed<S, F>>(a).unwrap(), s_one);
        assert_eq!(narrow_triple_nearest::<Fixed<S, F>>(a).unwrap(), s_one);
        m.set(0, 0, -two_ulp);
        let a = qf(&[half], &m);
        assert_eq!(narrow_triple_floor::<Fixed<S, F>>(a).unwrap(), -s_one);
        assert_eq!(narrow_triple_ceil::<Fixed<S, F>>(a).unwrap(), zero);
        assert_eq!(narrow_triple_nearest::<Fixed<S, F>>(a).unwrap(), zero);
        // dividing by the compute-tier one is narrowing by 2^(2F): the
        // quotient rounding equals narrow_triple_nearest, ties included
        let one_c = Fixed::<S, F>::make_compute_int(1);
        let mut state: u64 = 0x5DEE_CE66_D1CE_4E5B;
        let mut cases = 0;
        for k in -30i32..=30 {
            for tweak in [0i32, 1, 2, 3] {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let ulps = (state >> 40) as i32 % 16 + k * 3 + tweak;
                m.set(0, 0, Fixed::<S, F>::from_raw(s_one) * Fixed::<S, F>::from_int(ulps));
                let a = qf(&[half], &m);
                assert_eq!(
                    divide_to_storage_nearest::<Fixed<S, F>>(a, one_c),
                    narrow_triple_nearest::<Fixed<S, F>>(a),
                    "{ulps}"
                );
                cases += 1;
            }
        }
        assert!(cases > 200);
        // the pairing (m_ij + m_ji) v_i v_j assumes no symmetry: an
        // antisymmetric off-diagonal contributes nothing, a one-sided one its
        // full product
        let v = [Fixed::<S, F>::from_int(3), Fixed::<S, F>::from_int(5)];
        let mut m = FixedMatrix::<Fixed<S, F>>::new(2, 2);
        m.set(0, 1, Fixed::from_int(7));
        m.set(1, 0, Fixed::from_int(-7));
        assert_eq!(narrow_triple_nearest::<Fixed<S, F>>(qf(&v, &m)).unwrap(), zero);
        m.set(1, 0, Fixed::from_raw(zero));
        assert_eq!(narrow_triple_nearest::<Fixed<S, F>>(qf(&v, &m)).unwrap(), Fixed::<S, F>::from_int(105).raw());
        // a result beyond the storage tier is a typed overflow, never a wrap
        let big = Fixed::<S, F>::from_raw(s_one.shl_bits(S::BITS - 2));
        let mut m = FixedMatrix::<Fixed<S, F>>::new(1, 1);
        m.set(0, 0, big);
        let a = qf(&[big], &m);
        assert_eq!(narrow_triple_floor::<Fixed<S, F>>(a), Err(OverflowDetected::TierOverflow));
        assert_eq!(narrow_triple_ceil::<Fixed<S, F>>(a), Err(OverflowDetected::TierOverflow));
        assert_eq!(narrow_triple_nearest::<Fixed<S, F>>(a), Err(OverflowDetected::TierOverflow));
    }

    #[test]
    fn narrowings_on_every_format() {
        check::<i32, 10>();
        check::<i32, 16>();
        check::<i64, 32>();
        check::<i128, 64>();
        check::<I256, 128>();
        check::<I512, 256>();
    }
}

#[cfg(test)]
mod ratio_to_root_tests {
    //! The guarded quotient of `ratio_to_root` against the exact decision
    //! alone, bit for bit: random vectors, short vectors (guard not used),
    //! and components placed next to rounding boundaries.
    use super::*;
    use crate::fixed_point::{I256, I512};

    fn exact_only<T: FixedNum>(v: T::Storage, n: Compute<T>, root: Compute<T>) -> T::Storage {
        let numer = <T::Storage as Storage>::widen_product(T::upscale_to_compute(v), Compute::<T>::one().shl_bits(T::FRAC_BITS));
        nearest_ratio_to_root::<T>(v, n, divide_to_storage_nearest::<T>(numer, root).unwrap())
    }

    fn run<S: Storage, const F: u32>() -> (u32, u32)
    where
        Fixed<S, F>: FixedNum<Storage = S>,
    {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (F as u64) << 32 ^ S::BITS as u64;
        let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545_F491_4F6C_DD1D) };
        let (mut checked, mut guarded) = (0u32, 0u32);
        for round in 0..400u32 {
            let len = 1 + (next() % 7) as usize;
            // magnitudes from a few units up to about 2^(W/2 - 2): the sum of squares stays in the compute word
            let top = 2 + (next() % (S::BITS as u64 / 2 - 3)) as u32;
            let raws: Vec<S> = (0..len).map(|i| {
                // a positive magnitude of `top` random bits, built bit by bit
                let mut m = S::one();
                for _ in 1..top { m = m.shl_bits(1); if next() & 1 == 1 { m = m + S::one(); } }
                // every eighth round: tiny components (the guard must not be taken)
                let m = if round % 8 == 0 { m.shr_bits(top.saturating_sub(3)) } else { m };
                if (round + i as u32) % 2 == 0 { m } else { -m }
            }).collect();
            let n = exact_dot::<Fixed<S, F>>(&raws, &raws).unwrap();
            if Fixed::<S, F>::compute_is_zero(&n) { continue; }
            let (root, is_floor) = floor_root_compute::<Fixed<S, F>>(n);
            assert!(is_floor, "the engine's root is within the correction steps");
            let wide = |r: Compute<Fixed<S, F>>| S::widen_product(r, r);
            let scaled = S::widen_compute(n).shl_bits(2 * F);
            assert!(wide(root) <= scaled && wide(root + Compute::<Fixed<S, F>>::one()) > scaled);
            if root.magnitude_bit_length() > F + RATIO_GUARD + 1 { guarded += 1; }
            for &v in &raws {
                assert_eq!(ratio_to_root::<Fixed<S, F>>(v, n, root, is_floor).unwrap(), exact_only::<Fixed<S, F>>(v, n, root), "W = {}, F = {F}, round {round}", S::BITS);
                assert_eq!(ratio_to_root::<Fixed<S, F>>(v, n, root, false).unwrap(), exact_only::<Fixed<S, F>>(v, n, root));
                checked += 1;
            }
        }
        (checked, guarded)
    }

    #[test]
    fn the_guarded_quotient_equals_the_exact_decision() {
        let mut total = (0u32, 0u32);
        macro_rules! at { ($S:ty, $F:literal) => {{ let (c, g) = run::<$S, $F>(); assert!(c > 500); total.0 += c; total.1 += g; }}; }
        at!(i32, 2); at!(i32, 10); at!(i32, 16); at!(i32, 24); at!(i32, 30);
        at!(i64, 32); at!(i128, 64); at!(I256, 128); at!(I512, 256);
        assert!(total.1 > 1000, "the guard was reachable on {} of the vectors", total.1);
    }

    /// Components whose ratio sits within a guard unit of a rounding boundary.
    /// With a dominant component of 4 the length is just above 4, so
    /// `v = 4 k + 2` units gives a ratio a hair below `k + 1/2`: the nearest
    /// value is `k`, and a quotient taken at face value (or a tie rule) says
    /// `k + 1`. Negative components mirror it.
    #[test]
    fn near_boundary_ratios_are_decided_exactly() {
        type X = Fixed<i64, 32>;
        let big: i64 = 4 << 32;
        let mut near = 0u32;
        for k in 1..4000i64 {
            for v in [4 * k + 2, -(4 * k + 2)] {
                let raws = [big, v];
                let n = exact_dot::<X>(&raws, &raws).unwrap();
                let (root, is_floor) = floor_root_compute::<X>(n);
                let got = ratio_to_root::<X>(v, n, root, is_floor).unwrap();
                assert_eq!(got, exact_only::<X>(v, n, root), "v = {v}");
                assert_eq!(got, if v > 0 { k } else { -k }, "v = {v}: the ratio is just inside |k + 1/2|");
                near += 1;
            }
        }
        assert!(near == 7998);
    }
}
