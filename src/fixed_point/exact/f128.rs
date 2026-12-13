//! A stage of the exact tree evaluation for the 32- and 64-bit formats: a
//! floating value with a 128-bit mantissa in one native word, and an error
//! bound carried through every node.
//!
//! It is `Mpf` at its first capacity (two limbs) written for exactly two
//! limbs: the same precision and the same kind of bound, without the loops
//! over limb arrays. A profile of the two-limb `Mpf` stage on a matrix
//! logarithm (verify `exact_stages`, operation counts times primitive costs)
//! put nine tenths of its time in the arithmetic itself: about 80 ns for each
//! term of a dot product, 53 ns for a sum and 40 ns for a product, where two
//! native words need a few nanoseconds.
//!
//! Floating, not fixed: a long formula makes small intermediates (a root
//! minus the identity, the terms of a series), and they must keep their
//! relative precision (a 128-bit fixed-point word was tried and declined most
//! logarithms for that reason).
//!
//! Only the field operations and the square root. Whatever needs an engine or
//! a constant is `Undecided` here and goes on to `Mpf`, as does anything this
//! stage cannot represent or decide: it never reports `Domain` or `Overflow`
//! itself, so a call is settled here only by a rounded value.
//!
//! A value is `(-1)^neg m 2^(e - 127)` with `m` zero or normalised (bit 127
//! set), so `|v|` lies in `[2^e, 2^(e+1))`. Results are truncated toward zero
//! to 128 bits; the truncation is below one unit of the last place
//! (`2^(e - 127)`), which is added to the bound whenever bits were dropped.

use super::Num;
use crate::fixed_point::domains::binary_fixed::transcendental::mpf::{bound, ediv_count, emul, p2, scale, sum, sums, top, MpfErr, E};
use crate::fixed_point::fixed_num::FixedNum;
use crate::fixed_point::width::WideInt;
use crate::fixed_point::I256;
use core::marker::PhantomData;

type R<X> = Result<X, MpfErr>;

/// Counts one operation for verify/exact_stages (nothing in a released build).
macro_rules! counted {
    ($op:expr, $n:expr) => {
        #[cfg(gmath_verify)]
        crate::fixed_point::imperative::verify_hook::count_mpf($op, $n as u64);
    };
}

pub(crate) struct F128<T: FixedNum> { neg: bool, m: u128, e: i64, err: E, format: PhantomData<T> }

impl<T: FixedNum> Clone for F128<T> { fn clone(&self) -> Self { *self } }
impl<T: FixedNum> Copy for F128<T> {}

/// The 256-bit product of two words, `(high, low)`.
#[inline]
fn umul(a: u128, b: u128) -> (u128, u128) {
    const M: u128 = (1u128 << 64) - 1;
    let (a1, a0, b1, b0) = (a >> 64, a & M, b >> 64, b & M);
    let (ll, lh, hl, hh) = (a0 * b0, a0 * b1, a1 * b0, a1 * b1);
    let mid = (ll >> 64) + (lh & M) + (hl & M);
    ((hh + (lh >> 64) + (hl >> 64) + (mid >> 64)), (ll & M) | (mid << 64))
}

/// `(high, low) >> s` and whether a set bit was shifted out.
#[inline]
fn shr256(high: u128, low: u128, s: u32) -> ((u128, u128), bool) {
    if s == 0 { return ((high, low), false); }
    if s >= 256 { return ((0, 0), high != 0 || low != 0); }
    if s >= 128 {
        let k = s - 128;
        let lost = low != 0 || (k > 0 && high << (128 - k) != 0);
        return ((0, if k == 0 { high } else { high >> k }), lost);
    }
    ((high >> s, (low >> s) | (high << (128 - s))), low << (128 - s) != 0)
}

/// One quotient digit of Knuth's algorithm D in base 2^64: `(u2 : u1 : u0)`
/// divided by a normalised two-digit `d = (d1 : d0)` (`d1 >= 2^63`), given
/// `(u2 : u1) < d`. Returns the digit and the remainder (below `d`).
#[inline]
fn div_digit(u2: u64, u1: u64, u0: u64, d: u128) -> (u64, u128) {
    let (d1, d0) = ((d >> 64) as u64 as u128, d as u64 as u128);
    let num = ((u2 as u128) << 64) | u1 as u128;
    let (mut qhat, mut rhat) = (num / d1, num % d1);
    // the estimate is at most two too large: bring it into a digit and below the two-digit test
    while qhat >> 64 != 0 || qhat * d0 > ((rhat << 64) | u0 as u128) {
        qhat -= 1;
        rhat += d1;
        if rhat >> 64 != 0 { break; }
    }
    // (u2 : u1 : u0) - qhat d, as (high 128 bits, low 64 bits)
    let (qd0, qd1) = (qhat * d0, qhat * d1);
    let (p_hi, p_lo) = (qd1 + (qd0 >> 64), qd0 as u64);
    let (t_hi, t_lo) = (num, u0);
    let negative = t_hi < p_hi || (t_hi == p_hi && t_lo < p_lo);
    let (r_lo, borrow) = t_lo.overflowing_sub(p_lo);
    let r_hi = t_hi.wrapping_sub(p_hi).wrapping_sub(borrow as u128);
    let mut rem = (r_hi << 64) | r_lo as u128; // the true remainder modulo 2^128
    if negative { qhat -= 1; rem = rem.wrapping_add(d); }
    (qhat as u64, rem)
}

/// `floor(m 2^127 / d)` for normalised `m` and `d` (bit 127 set), below
/// `2^128`, and whether the division left a remainder.
#[inline]
fn div_norm(m: u128, d: u128) -> (u128, bool) {
    // the numerator in four digits: (m >> 1) high, (m & 1) 2^127 low
    let (n_hi, n_lo) = (m >> 1, (m & 1) << 127);
    let (q1, r) = div_digit((n_hi >> 64) as u64, n_hi as u64, (n_lo >> 64) as u64, d);
    let (q0, r) = div_digit((r >> 64) as u64, r as u64, n_lo as u64, d);
    (((q1 as u128) << 64) | q0 as u128, r != 0)
}

/// A magnitude below `2^128` as a 256-bit word.
#[inline]
fn wide(x: u128) -> I256 {
    I256::from_i128((x >> 64) as i128).shl_bits(64) + I256::from_i128((x as u64 >> 32) as i128).shl_bits(32) + I256::from_i128((x as u32) as i128)
}

/// The low 128 bits of a non-negative 256-bit word known to be below `2^128`.
#[inline]
fn narrow(x: I256) -> u128 { (x.word(0) as u128) | ((x.word(1) as u128) << 64) }

impl<T: FixedNum> F128<T> {
    fn zero() -> Self { F128 { neg: false, m: 0, e: 0, err: None, format: PhantomData } }

    /// `(-1)^neg (high : low) 2^sc` truncated to 128 bits, and the bound of
    /// that truncation (`None` when no bit was dropped).
    #[inline]
    fn from_wide(neg: bool, high: u128, low: u128, sc: i64) -> (Self, E) {
        if high == 0 {
            if low == 0 { return (Self::zero(), None); }
            let lz = low.leading_zeros();
            let e = sc + 127 - lz as i64;
            return (F128 { neg, m: low << lz, e, err: None, format: PhantomData }, None);
        }
        let lz = high.leading_zeros();
        // the top 128 bits of the 256
        let (m, lost) = if lz == 0 { (high, low != 0) } else { ((high << lz) | (low >> (128 - lz)), low << lz != 0) };
        let e = sc + 255 - lz as i64;
        (F128 { neg, m, e, err: None, format: PhantomData }, if lost { p2(e - 127) } else { None })
    }

    fn with(mut self, err: E) -> Self { self.err = err; self }

    /// A bound on `|v|` from its leading 32 bits: `(top32 + 1) 2^(e - 31)`.
    fn vb(&self) -> E { if self.m == 0 { None } else { bound((self.m >> 96) as u64 + 1, self.e - 31) } }

    fn sign_is_certain(&self) -> bool {
        if self.m == 0 { return self.err.is_none(); }
        match top(self.err) { None => true, Some(x) => x <= self.e }
    }

    /// `self + o` with `o`'s sign replaced by `o_neg`.
    #[inline]
    fn add_signed(self, o: Self, o_neg: bool) -> Self {
        if o.m == 0 { return self.with(sum(self.err, o.err)); }
        if self.m == 0 { return F128 { neg: o_neg, ..o }.with(sum(self.err, o.err)); }
        // a: the larger exponent, as (m, 0) at scale 2^(e - 255); b aligned under it
        let (a, a_neg, b, b_neg) = if self.e >= o.e { (self, self.neg, o, o_neg) } else { (o, o_neg, self, self.neg) };
        let d = (a.e - b.e) as u64;
        let sc = a.e - 255;
        let ((bh, bl), lost) = if d >= 256 { ((0, 0), true) } else { shr256(b.m, 0, d as u32) };
        let (value, own) = if a_neg == b_neg {
            // a's low half is zero
            let l = bl;
            let (h, c1) = a.m.overflowing_add(bh);
            if c1 {
                // one bit beyond the 256: halve, keeping the carry on top
                let dropped = l & 1 == 1;
                let (v, t) = Self::from_wide(a_neg, (h >> 1) | (1u128 << 127), (l >> 1) | (h << 127), sc + 1);
                (v, sum(t, if dropped { p2(sc + 1) } else { None }))
            } else {
                Self::from_wide(a_neg, h, l, sc)
            }
        } else {
            // |a| - |b| (b truncated toward zero, so never above |a| when the exponents differ)
            let (ah, al) = (a.m, 0u128);
            let b_larger = bh > ah || (bh == ah && bl > al);
            let ((xh, xl), (yh, yl), neg) = if b_larger { ((bh, bl), (ah, al), b_neg) } else { ((ah, al), (bh, bl), a_neg) };
            let (l, borrow) = xl.overflowing_sub(yl);
            let h = xh - yh - borrow as u128;
            Self::from_wide(neg, h, l, sc)
        };
        // a bit of b shifted out: below one unit of the 256-bit scale
        value.with(sums(&[self.err, o.err, own, if lost { p2(sc) } else { None }]))
    }
}

impl<T: FixedNum> Num<T> for F128<T> {
    fn from_word<W: WideInt>(w: W, f: u32) -> R<Self> {
        let neg = w.is_negative();
        let m = match if neg { w.checked_neg_wide() } else { Some(w) } {
            Some(mag) => {
                let bits = mag.bit_length();
                if bits > 128 { return Err(MpfErr::Undecided); }
                // (a word narrower than 64 bits reads through its own width)
                let low = if W::BITS < 64 { mag.word(0) & ((1u64 << W::BITS) - 1) } else { mag.word(0) };
                if bits <= 64 { low as u128 } else { (low as u128) | ((mag.word(1) as u128) << 64) }
            }
            // the word's minimum: 2^(BITS - 1)
            None => { if W::BITS > 128 { return Err(MpfErr::Undecided); } 1u128 << (W::BITS - 1) }
        };
        Ok(Self::from_wide(neg, 0, m, -(f as i64)).0)
    }

    fn pi() -> R<Self> { Err(MpfErr::Undecided) }
    fn euler_gamma() -> R<Self> { Err(MpfErr::Undecided) }

    fn neg(self) -> Self { F128 { neg: !self.neg, ..self } }

    fn half(self) -> Self { if self.m == 0 { self.with(scale(self.err, -1)) } else { F128 { e: self.e - 1, err: scale(self.err, -1), ..self } } }

    fn add(self, o: Self) -> R<Self> { counted!(0, 1); Ok(self.add_signed(o, o.neg)) }

    fn sub(self, o: Self) -> R<Self> { counted!(0, 1); Ok(self.add_signed(o, !o.neg)) }

    fn mul(self, o: Self) -> R<Self> {
        counted!(1, 1);
        let prop = if self.err.is_some() || o.err.is_some() {
            sums(&[emul(self.vb(), o.err), emul(o.vb(), self.err), emul(self.err, o.err)])
        } else {
            None
        };
        if self.m == 0 || o.m == 0 { return Ok(Self::zero().with(prop)); }
        let (high, low) = umul(self.m, o.m);
        let (v, own) = Self::from_wide(self.neg != o.neg, high, low, self.e + o.e - 254);
        Ok(v.with(sum(prop, own)))
    }

    fn div(self, o: Self) -> R<Self> {
        counted!(2, 1);
        if o.m == 0 { return Err(MpfErr::Undecided); }
        // the divisor's exact value is at least 2^(e - 1) in magnitude
        if let Some(t) = top(o.err) { if t > o.e - 1 { return Err(MpfErr::Undecided); } }
        if self.m == 0 { return Ok(Self::zero().with(scale(self.err, -(o.e - 1)))); }
        // floor(m_a 2^127 / m_b), 127 or 128 bits
        let (q, inexact) = div_norm(self.m, o.m);
        let sc = self.e - o.e - 127;
        let (v, _) = Self::from_wide(self.neg != o.neg, 0, q, sc);
        let own = if inexact { p2(sc) } else { None };
        let prop = if self.err.is_some() || o.err.is_some() {
            scale(sum(self.err, emul(sum(v.vb(), p2(sc)), o.err)), -(o.e - 1))
        } else {
            None
        };
        Ok(v.with(sum(prop, own)))
    }

    fn sqrt(self) -> R<Self> {
        counted!(3, 1);
        if self.m == 0 && self.err.is_none() { return Ok(self); }
        if !self.sign_is_certain() || self.m == 0 || self.neg { return Err(MpfErr::Undecided); }
        // m 2^k with (e - 127 - k) even and k in {126, 127}: a radicand of 254 or 255 bits
        let k: i64 = if (self.e - 127 - 127).rem_euclid(2) == 0 { 127 } else { 126 };
        let root = narrow(wide(self.m).shl_bits(k as u32).isqrt());
        let sc = (self.e - 127 - k) / 2;
        let (v, _) = Self::from_wide(false, 0, root, sc);
        // the floored root is below one unit of its scale; the operand's bound over 2 sqrt
        Ok(v.with(sum(p2(sc), scale(self.err, -self.e.div_euclid(2)))))
    }

    fn exp(self) -> R<Self> { Err(MpfErr::Undecided) }
    fn ln(self) -> R<Self> { Err(MpfErr::Undecided) }
    fn sin(self) -> R<Self> { Err(MpfErr::Undecided) }
    fn cos(self) -> R<Self> { Err(MpfErr::Undecided) }
    fn tan(self) -> R<Self> { Err(MpfErr::Undecided) }
    fn atan2(self, _x: Self) -> R<Self> { Err(MpfErr::Undecided) }
    fn pow(self, _y: Self) -> R<Self> { Err(MpfErr::Undecided) }

    fn sign_certain(&self) -> bool { self.sign_is_certain() }

    fn is_negative(&self) -> bool { self.neg && self.m != 0 }

    fn is_exact_zero(&self) -> bool { self.m == 0 && self.err.is_none() }

    fn exact_arithmetic() -> bool { true }

    fn widen(self, log2: i64) -> Self { self.with(sum(self.err, p2(log2))) }

    fn working_bits() -> i64 {
        // (experiment switch for verify/exact_stages: the precision the formulas size their work by)
        #[cfg(gmath_verify)]
        if let Some(b) = std::env::var("GMATH_F128_BITS").ok().and_then(|v| v.parse::<i64>().ok()) { return b; }
        // What a formula sizes its truncations by (series lengths, the number
        // of roots): the format's whole word, its fraction bits again and 24
        // guard bits, which is what a result of this format can need, and 56
        // bits less than the mantissa on Q16.16. The arithmetic keeps all 128
        // bits; a formula sized for them did a fifth more work for nothing.
        ((<T::Storage as WideInt>::BITS + T::FRAC_BITS) as i64 + 24).min(128)
    }

    fn mag_log2(&self) -> Option<i64> { top(sum(self.vb(), self.err)) }

    fn err_log2(&self) -> Option<i64> { top(self.err) }

    fn is_exact(&self) -> bool { self.err.is_none() }

    /// The products exact in 256 bits, aligned under the largest and summed
    /// (positive and negative parts apart), one truncation to 128 bits.
    fn dot(a: &[Self], b: &[Self]) -> R<Self> {
        const HEADROOM: u32 = 8;
        counted!(5, 1);
        counted!(6, a.len());
        if a.len() >= 1 << HEADROOM { return Err(MpfErr::Undecided); }
        let mut err: E = None;
        let mut reference: Option<i64> = None;
        for (x, y) in a.iter().zip(b) {
            if x.err.is_some() || y.err.is_some() {
                err = sums(&[err, emul(x.vb(), y.err), emul(y.vb(), x.err), emul(x.err, y.err)]);
            }
            if x.m != 0 && y.m != 0 {
                let s = x.e + y.e;
                if reference.map_or(true, |r| s > r) { reference = Some(s); }
            }
        }
        let Some(reference) = reference else { return Ok(Self::zero().with(err)) };
        // one unit of the accumulator: a product at the reference exponent sits HEADROOM bits below the top
        let sc = reference - 254 + HEADROOM as i64;
        let mut acc = [(0u128, 0u128); 2];
        let mut lost = false;
        for (x, y) in a.iter().zip(b) {
            if x.m == 0 || y.m == 0 { continue; }
            let (high, low) = umul(x.m, y.m);
            let shift = (reference - (x.e + y.e)) as u64 + HEADROOM as u64;
            let ((ph, pl), dropped) = if shift >= 256 { ((0, 0), true) } else { shr256(high, low, shift as u32) };
            lost |= dropped;
            let side = &mut acc[(x.neg != y.neg) as usize];
            let (l, carry) = side.1.overflowing_add(pl);
            // below 2^(256 - HEADROOM) each, fewer than 2^HEADROOM terms: no overflow
            *side = (side.0 + ph + carry as u128, l);
        }
        let (pos, neg) = (acc[0], acc[1]);
        let negative = neg.0 > pos.0 || (neg.0 == pos.0 && neg.1 > pos.1);
        let (big, small) = if negative { (neg, pos) } else { (pos, neg) };
        let (low, borrow) = big.1.overflowing_sub(small.1);
        let high = big.0 - small.0 - borrow as u128;
        let (v, own) = Self::from_wide(negative, high, low, sc);
        // every term dropped less than one accumulator unit
        let dropped = if lost { p2(sc + HEADROOM as i64) } else { None };
        Ok(v.with(sums(&[err, own, dropped])))
    }

    fn div_small(self, d: u64) -> R<Self> {
        counted!(4, 1);
        if d == 0 { return Err(MpfErr::Undecided); }
        // the operand's bound over d
        let prop = ediv_count(self.err, d);
        if self.m == 0 { return Ok(self.with(prop)); }
        // floor(m 2^64 / d) in 192 bits
        let d = d as u128;
        let (q_high, r) = (self.m / d, self.m % d);
        let n = r << 64;
        let (q_low, r) = (n / d, n % d);
        let sc = self.e - 127 - 64;
        let (v, own) = Self::from_wide(self.neg, q_high >> 64, (q_high << 64) | q_low, sc);
        Ok(v.with(sums(&[prop, own, if r != 0 { p2(sc) } else { None }])))
    }

    fn round(&self, _tie: bool) -> R<T::Storage> {
        let f = T::FRAC_BITS as i64;
        let errt = top(self.err);
        if self.m == 0 {
            return match errt { None => Ok(<T::Storage as WideInt>::ZERO), Some(x) if x + f <= -2 => Ok(<T::Storage as WideInt>::ZERO), _ => Err(MpfErr::Undecided) };
        }
        // v 2^F = m 2^(e - 127 + F): drop s bits
        let s = 127 - f - self.e;
        if s > 129 {
            // |v 2^F| < 2^(128 - s) <= 1/4
            return match errt { Some(x) if x + f > -2 => Err(MpfErr::Undecided), _ => Ok(<T::Storage as WideInt>::ZERO) };
        }
        // an integer of 128 bits or more: beyond these formats' words (Mpf reports the overflow)
        if s <= 0 { return Err(MpfErr::Undecided); }
        let s = s as u32;
        let (q, rem) = if s >= 128 { (0u128, self.m) } else { (self.m >> s, self.m & ((1u128 << s) - 1)) };
        // |rem - half| in units of 2^(e - 127), half = 2^(s - 1)
        let (above, diff) = if s == 129 {
            (false, (u128::MAX - rem) + 1)
        } else {
            let half = 1u128 << (s - 1);
            if rem >= half { (true, rem - half) } else { (false, half - rem) }
        };
        if let Some(x) = errt {
            // decided when diff 2^(e - 127) > 2^x
            let t = x - (self.e - 127);
            if t >= 127 { return Err(MpfErr::Undecided); }
            if t >= 0 {
                if !(diff > 1u128 << t) { return Err(MpfErr::Undecided); }
            } else if diff == 0 {
                return Err(MpfErr::Undecided);
            }
        }
        // nearest, an exact tie toward +infinity
        let up = if diff == 0 { !self.neg } else { above };
        let mag = q + up as u128;
        if mag > i128::MAX as u128 { return Err(MpfErr::Undecided); }
        let r = if self.neg { -(mag as i128) } else { mag as i128 };
        <T::Storage as WideInt>::from_i128_checked(r).ok_or(MpfErr::Undecided)
    }

    fn round_int_even(&self, _tie: bool) -> R<T::Storage> { Err(MpfErr::Undecided) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::{Mpf, C17};
    use crate::fixed_point::Fixed;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 { self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27; self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) }
    }

    type X = Fixed<i64, 32>;

    /// The value as `Mpf` at 1088 bits (exact: 128 bits fit).
    fn exact(v: &F128<X>) -> Mpf<C17> {
        if v.m == 0 { return Mpf::<C17>::from_int(0); }
        let hi = Mpf::<C17>::from_raw((v.m >> 64) as i128, 0).shl(64);
        let lo = Mpf::<C17>::from_raw((v.m & ((1u128 << 64) - 1)) as i128, 0);
        let mag = hi.add(lo).shl(v.e - 127);
        if v.neg { mag.neg() } else { mag }
    }

    /// `|v - reference| <= v.err` (through the certain magnitudes).
    fn within(v: &F128<X>, reference: Mpf<C17>) -> bool {
        let d = exact(v).sub(reference).abs();
        match (d.mag_log2(), top(v.err)) {
            (None, _) => true,
            (Some(_), None) => false,
            (Some(dm), Some(t)) => dm - 1 <= t,
        }
    }

    /// A value of random size, sign and exponent, exact.
    fn value(r: &mut Rng) -> (F128<X>, Mpf<C17>) {
        let bits = 1 + (r.next() % 120) as u32;
        let m = (((r.next() as u128) << 64) | r.next() as u128) >> (128 - bits);
        let k = (r.next() % 80) as i64 - 40;
        let neg = r.next() & 1 == 1;
        let (v, _) = F128::<X>::from_wide(neg, 0, m, k);
        (v, exact(&v))
    }

    #[test]
    fn primitives_match_integer_arithmetic() {
        let mut r = Rng(0xA5A5_5A5A_1234_5678);
        for _ in 0..20_000 {
            let (wa, wb) = ((r.next() as u128) << 64 | r.next() as u128, (r.next() as u128) << 64 | r.next() as u128);
            let (h, l) = umul(wa, wb);
            assert_eq!(l, wa.wrapping_mul(wb));
            let m = u64::MAX as u128;
            let red = |x: u128| ((x >> 64) + (x & m)) % m;
            assert_eq!((red(h) + red(l)) % m, red(wa) * red(wb) % m);
            // shr256 against the two halves handled separately
            let s = (r.next() % 300) as u32;
            let ((sh, sl), lost) = shr256(h, l, s);
            if s < 128 {
                assert_eq!(sh, if s == 0 { h } else { h >> s });
                assert_eq!(sl, if s == 0 { l } else { (l >> s) | (h << (128 - s)) });
                assert_eq!(lost, s != 0 && l & ((1u128 << s) - 1) != 0);
            } else if s < 256 {
                assert_eq!((sh, sl), (0, if s == 128 { h } else { h >> (s - 128) }));
                assert_eq!(lost, l != 0 || (s > 128 && h & ((1u128 << (s - 128)) - 1) != 0));
            } else {
                assert_eq!(((sh, sl), lost), ((0, 0), h != 0 || l != 0));
            }
            assert_eq!(narrow(wide(wa)), wa);
            // the two-digit division against the 256-bit word division, on normalised operands
            // (and on divisors with extreme digits)
            let (m, mut d) = (wa | (1u128 << 127), wb | (1u128 << 127));
            match r.next() % 8 { 0 => d = 1u128 << 127, 1 => d = u128::MAX, 2 => d |= u64::MAX as u128, 3 => d &= !(u64::MAX as u128), 4 => d = m, _ => {} }
            let (q, inexact) = div_norm(m, d);
            let (wq, wr) = wide(m).shl_bits(127).divmod(wide(d));
            assert_eq!((q, inexact), (narrow(wq), wr != I256::ZERO), "m {m:#x} d {d:#x}");
        }
    }

    /// Every operation against `Mpf` at 1088 bits, on exact and on inexact
    /// operands: the distance is within the carried bound.
    #[test]
    fn carried_bounds_hold_against_mpf() {
        let mut r = Rng(0x0F0F_F0F0_9E37_79B9);
        let one = F128::<X>::int(1).unwrap();
        let e1 = Mpf::<C17>::from_int(1);
        let mut inexact = 0u32;
        for round in 0..6000 {
            let ((a, ea), (b, eb), (c, ec)) = (value(&mut r), value(&mut r), value(&mut r));
            // exact operands
            let s = a.add(b).unwrap();
            assert!(within(&s, ea.add(eb)), "sum, round {round}");
            let d = a.sub(b).unwrap();
            assert!(within(&d, ea.sub(eb)), "difference, round {round}");
            let p = a.mul(b).unwrap();
            assert!(within(&p, ea.mul(eb)), "product, round {round}");
            assert!(within(&a.half().neg(), ea.shl(-1).neg()), "half, round {round}");
            let k = 1 + r.next() % 1000;
            let ds = a.div_small(k).unwrap();
            assert!(within(&ds, ea.div(Mpf::<C17>::from_int(k as i128)).unwrap()), "div_small, round {round}");
            let Ok(q) = a.div(b) else { continue };
            let eq = ea.div(eb).unwrap();
            assert!(within(&q, eq), "quotient, round {round}");
            // inexact operands: q, then q c + a, its quotient by (q^2 + 1), a root, a dot
            let qc = q.mul(c).unwrap();
            let t = qc.add(a).unwrap();
            let et = eq.mul(ec).add(ea);
            assert!(within(&t, et), "inexact sum of products, round {round}");
            let den = q.mul(q).unwrap().add(one).unwrap();
            let eden = eq.mul(eq).add(e1);
            assert!(within(&den, eden), "inexact square plus one, round {round}");
            if let Ok(u) = t.div(den) {
                let eu = et.div(eden).unwrap();
                assert!(within(&u, eu), "quotient by an inexact value, round {round}");
                assert!(within(&u.div_small(k).unwrap(), eu.div(Mpf::<C17>::from_int(k as i128)).unwrap()), "div_small of an inexact value, round {round}");
                // the bound is divided too: by 1024, ten bits less (or the result's own last place)
                let small = u.div_small(1024).unwrap();
                assert!(within(&small, eu.shl(-10)), "div_small by 1024, round {round}");
                if let (Some(before), Some(after)) = (top(u.err), top(small.err)) {
                    assert!(after <= (before - 9).max(small.e - 125), "div_small keeps its bound: 2^{before} -> 2^{after}, round {round}");
                }
                // bounds stay near the last place through a chain of twenty operations on values of one size
                // (positive terms: no cancellation)
                let pu = u.abs();
                let mut acc = pu;
                for i in 1..=20u64 { acc = acc.mul(pu).unwrap().div_small(i).unwrap().add(pu).unwrap(); }
                if let (Some(t), Some(t0)) = (top(acc.err), top(u.err)) {
                    // relative to the larger of the operand's relative bound and one unit of the last place
                    let growth = (t - acc.e) - (t0 - u.e).max(-126);
                    assert!(growth <= 8, "relative bound grew by 2^{growth} over twenty steps, round {round}");
                }
                if let Ok(root) = u.abs().add(one).and_then(|v| v.sqrt()) {
                    assert!(within(&root, eu.abs().add(e1).sqrt().unwrap()), "root of an inexact value, round {round}");
                }
                let dot = F128::<X>::dot(&[q, a, u, c, t], &[b, u, u, q, c]).unwrap();
                let edot = eq.mul(eb).add(ea.mul(eu)).add(eu.mul(eu)).add(ec.mul(eq)).add(et.mul(ec));
                assert!(within(&dot, edot), "dot, round {round}");
                // a cancelling difference of near-equal inexact values
                let near = u.add(u.mul(q).unwrap().half().half()).unwrap();
                assert!(within(&near.sub(u).unwrap(), eu.mul(eq).shl(-2)), "cancellation, round {round}");
                inexact += 1;
            }
            if let Ok(root) = a.abs().sqrt() { assert!(within(&root, ea.abs().sqrt().unwrap()), "root, round {round}"); }
        }
        assert!(inexact > 4000, "{inexact} chains on inexact operands");
    }

    /// Rounding to storage: wherever this stage answers, the exact centre and
    /// both ends of the bound round (by `Mpf` at 1088 bits) to the same word.
    #[test]
    fn rounding_agrees_with_mpf() {
        let mut r = Rng(0x1234_5678_9ABC_DEF1);
        let (mut decided, mut ties) = (0u32, 0u32);
        for round in 0..40_000u32 {
            // around the storage scale: a word of up to 70 bits at an exponent near -32
            let bits = 1 + (r.next() % 70) as u32;
            let mut m = (((r.next() as u128) << 64) | r.next() as u128) >> (128 - bits);
            let k = -((r.next() % 60) as i64) - 5;
            // every fourth: exactly on a tie at F = 32 (low bits 1000...0 below the unit)
            if round % 4 == 0 { let unit_bit = (-32 - k).max(1) as u32; if unit_bit < 100 { m = ((m >> unit_bit) << unit_bit) | (1u128 << (unit_bit - 1)); } }
            let neg = r.next() & 1 == 1;
            let (mut v, _) = F128::<X>::from_wide(neg, 0, m, k);
            if round % 3 == 0 { v = v.widen(-40 - (r.next() % 60) as i64); }
            if let Ok(word) = v.round(false) {
                // the centre and both ends of the bound, each exact, round to this word
                let centre = exact(&v);
                let ends = match top(v.err) {
                    Some(t) => { let w = Mpf::<C17>::from_int(1).shl(t); vec![centre, centre.sub(w), centre.add(w)] }
                    None => vec![centre],
                };
                for (i, x) in ends.iter().enumerate() {
                    let want: Result<i64, MpfErr> = x.round_to_raw::<i64>(32, false);
                    assert_eq!(Ok(word), want, "round {round} end {i}: m {m:#x} k {k} neg {neg} err {:?}", top(v.err));
                }
                decided += 1;
                if round % 4 == 0 && v.err.is_none() { ties += 1; }
            }
        }
        assert!(decided > 20_000 && ties > 3_000, "{decided} rounded, {ties} exact ties");
    }
}
