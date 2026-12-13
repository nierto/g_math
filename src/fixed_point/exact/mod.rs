//! Correct rounding by two stages (`docs/design/CORRECT_ROUNDING.md`): a
//! formula is written once over [`Num`] and evaluated on the format's compute
//! tier with tracked bounds ([`fast::Fast`]); when a result's rounding is not
//! decided there, it is evaluated again on `Mpf` from just above the format's
//! width up to 4160 bits, where a value within a negligible bound of a tie
//! is taken as the tie.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
pub(crate) mod fast;
mod f128;

use crate::fixed_point::domains::binary_fixed::transcendental::mpf::{p2, sum, Cap, Mpf, MpfErr, C17, C2, C3, C33, C5, C65, C9};
use crate::fixed_point::fixed_num::FixedNum;
use crate::fixed_point::width::WideInt;


type R<X> = Result<X, MpfErr>;

/// The arithmetic the tree walker needs: the compute tier with a bound
/// (`fast.rs`) and `Mpf` at a capacity. The composed functions default to
/// formulas on the primitives; `Mpf` overrides them with its
/// cancellation-free forms. A backend that cannot decide something answers
/// `Undecided`; only `Mpf` reports `Domain`.
pub(crate) trait Num<T: FixedNum>: Copy + Sized {
    /// The exact value `w * 2^-f` of a word (an approximation with its
    /// bound where the backend cannot hold it, or `Undecided`).
    fn from_word<W: WideInt>(w: W, f: u32) -> R<Self>;
    fn int(k: i128) -> R<Self> { Self::from_word(k, 0) }
    fn pi() -> R<Self>;
    fn euler_gamma() -> R<Self>;
    fn neg(self) -> Self;
    fn half(self) -> Self;
    fn add(self, o: Self) -> R<Self>;
    fn sub(self, o: Self) -> R<Self>;
    fn mul(self, o: Self) -> R<Self>;
    fn div(self, o: Self) -> R<Self>;
    fn sqrt(self) -> R<Self>;
    fn exp(self) -> R<Self>;
    fn ln(self) -> R<Self>;
    fn sin(self) -> R<Self>;
    fn cos(self) -> R<Self>;
    fn tan(self) -> R<Self>;
    fn atan2(self, x: Self) -> R<Self>;
    fn sign_certain(&self) -> bool;
    fn is_negative(&self) -> bool;
    fn is_exact_zero(&self) -> bool;
    /// Whether sums, products and exact quotients of exact values stay exact
    /// (up to the backend's capacity). A formula can then choose a
    /// fraction-free scheme, which decides a result lying exactly on a
    /// rounding boundary; on the compute tier that scheme only overflows.
    fn exact_arithmetic() -> bool { false }
    /// The value with a further absolute uncertainty of `2^log2`: a
    /// truncation error the formula has bounded itself (a series remainder).
    fn widen(self, log2: i64) -> Self;
    /// The bits the backend resolves below one: the compute tier's fraction
    /// bits, or the mantissa of `Mpf`. A formula sizes its truncations by it.
    fn working_bits() -> i64;
    /// A certain `k` with `|x| < 2^k` for the exact value this stands for
    /// (its bound included); `None` for an exact zero.
    fn mag_log2(&self) -> Option<i64>;
    /// A certain `k` with the carried bound below `2^k`; `None` when exact.
    fn err_log2(&self) -> Option<i64>;
    /// Whether the value carries no error.
    fn is_exact(&self) -> bool;
    /// `sum a_i b_i`. The default is the chain of products and sums; the
    /// backends form the products exactly and round the sum once.
    fn dot(a: &[Self], b: &[Self]) -> R<Self> {
        let mut acc = Self::int(0)?;
        for (x, y) in a.iter().zip(b) { acc = acc.add(x.mul(*y)?)?; }
        Ok(acc)
    }
    /// `self / d` for a small positive count.
    fn div_small(self, d: u64) -> R<Self> { self.div(Self::int(d as i128)?) }
    fn round(&self, tie: bool) -> R<T::Storage>;
    /// The nearest integer, ties to even, as a storage word (the decimal
    /// domain's rounding of a value already scaled by 10^dp).
    fn round_int_even(&self, tie: bool) -> R<T::Storage>;

    fn abs(self) -> Self { if self.is_negative() { self.neg() } else { self } }
    fn atan(self) -> R<Self> { self.atan2(Self::int(1)?) }
    /// `(1 - |x|)(1 + |x|)`, which must be certainly non-negative.
    fn one_minus_sq(self) -> R<Self> {
        let one = Self::int(1)?;
        let ax = self.abs();
        let g = one.sub(ax)?.mul(one.add(ax)?)?;
        if !g.sign_certain() || g.is_negative() { return Err(MpfErr::Undecided); }
        Ok(g)
    }
    fn asin(self) -> R<Self> { let g = self.one_minus_sq()?; self.atan2(g.sqrt()?) }
    fn acos(self) -> R<Self> { let g = self.one_minus_sq()?; g.sqrt()?.atan2(self) }
    fn sinh(self) -> R<Self> {
        let a = self.abs().exp()?;
        let v = a.sub(Self::int(1)?.div(a)?)?.half();
        Ok(if self.is_negative() { v.neg() } else { v })
    }
    fn cosh(self) -> R<Self> { let a = self.abs().exp()?; Ok(a.add(Self::int(1)?.div(a)?)?.half()) }
    fn tanh(self) -> R<Self> {
        let ax = self.abs();
        let t = ax.add(ax)?.neg().exp()?;
        let one = Self::int(1)?;
        let v = one.sub(t)?.div(one.add(t)?)?;
        Ok(if self.is_negative() { v.neg() } else { v })
    }
    fn asinh(self) -> R<Self> {
        let ax = self.abs();
        let v = ax.add(ax.mul(ax)?.add(Self::int(1)?)?.sqrt()?)?.ln()?;
        Ok(if self.is_negative() { v.neg() } else { v })
    }
    fn acosh(self) -> R<Self> {
        let one = Self::int(1)?;
        let g = self.sub(one)?;
        if !g.sign_certain() || g.is_negative() { return Err(MpfErr::Undecided); }
        self.add(g.mul(self.add(one)?)?.sqrt()?)?.ln()
    }
    fn atanh(self) -> R<Self> {
        let one = Self::int(1)?;
        let g = one.sub(self.abs())?;
        if !g.sign_certain() || g.is_negative() || g.is_exact_zero() { return Err(MpfErr::Undecided); }
        Ok(one.add(self)?.ln()?.sub(one.sub(self)?.ln()?)?.half())
    }
    /// `x^y = exp(y ln x)` for x > 0; a base that may be zero or negative is
    /// left to the caller's contract (`Unsupported`).
    fn pow(self, y: Self) -> R<Self> {
        if !self.sign_certain() { return Err(MpfErr::Undecided); }
        if self.is_negative() || self.is_exact_zero() { return Err(MpfErr::Unsupported); }
        if y.is_exact_zero() { return Self::int(1); }
        y.mul(self.ln()?)?.exp()
    }
}

/// Counts one `Mpf` operation for verify/exact_stages (nothing in a released build).
macro_rules! counted {
    ($op:expr, $n:expr) => {
        #[cfg(gmath_verify)]
        crate::fixed_point::imperative::verify_hook::count_mpf($op, $n as u64);
    };
}

impl<T: FixedNum, C: Cap> Num<T> for Mpf<C> {
    fn from_word<W: WideInt>(w: W, f: u32) -> R<Self> { counted!(7, 1); Ok(Mpf::<C>::from_raw(w, f)) }
    fn int(k: i128) -> R<Self> { Ok(Mpf::<C>::from_int(k)) }
    fn pi() -> R<Self> { Ok(Mpf::<C>::pi()) }
    fn euler_gamma() -> R<Self> { Mpf::<C>::euler_gamma() }
    fn neg(self) -> Self { Mpf::neg(self) }
    fn half(self) -> Self { self.shl(-1) }
    fn add(self, o: Self) -> R<Self> { counted!(0, 1); Ok(Mpf::add(self, o)) }
    fn sub(self, o: Self) -> R<Self> { counted!(0, 1); Ok(Mpf::sub(self, o)) }
    fn mul(self, o: Self) -> R<Self> { counted!(1, 1); Ok(Mpf::mul(self, o)) }
    fn div(self, o: Self) -> R<Self> { counted!(2, 1); Mpf::div(self, o) }
    fn sqrt(self) -> R<Self> { counted!(3, 1); Mpf::sqrt(self) }
    fn exp(self) -> R<Self> { Mpf::exp(self) }
    fn ln(self) -> R<Self> { Mpf::ln(self) }
    fn sin(self) -> R<Self> { Ok(self.sin_cos()?.0) }
    fn cos(self) -> R<Self> { Ok(self.sin_cos()?.1) }
    fn tan(self) -> R<Self> { Mpf::tan(self) }
    fn atan2(self, x: Self) -> R<Self> { Mpf::atan2(self, x) }
    fn sign_certain(&self) -> bool { Mpf::sign_certain(self) }
    fn is_negative(&self) -> bool { Mpf::is_negative(self) }
    fn is_exact_zero(&self) -> bool { self.is_zero() && self.is_exact() }
    fn exact_arithmetic() -> bool { true }
    fn widen(self, log2: i64) -> Self { let e = sum(self.err(), p2(log2)); self.with_err(e) }
    fn working_bits() -> i64 { Mpf::<C>::P }
    fn div_small(self, d: u64) -> R<Self> { counted!(4, 1); Ok(self.div_u64(d)) }
    fn dot(a: &[Self], b: &[Self]) -> R<Self> { counted!(5, 1); counted!(6, a.len()); Ok(Mpf::dot(a, b)) }
    fn mag_log2(&self) -> Option<i64> { Mpf::mag_log2(self) }
    fn is_exact(&self) -> bool { Mpf::is_exact(self) }
    fn err_log2(&self) -> Option<i64> { Mpf::err_log2(self) }
    fn round(&self, tie: bool) -> R<T::Storage> { counted!(8, 1); self.round_to_raw::<T::Storage>(T::FRAC_BITS, tie) }
    fn round_int_even(&self, tie: bool) -> R<T::Storage> { self.round_to_raw_mode::<T::Storage>(0, tie, true) }
    fn atan(self) -> R<Self> { Mpf::atan(self) }
    fn asin(self) -> R<Self> { Mpf::asin(self) }
    fn acos(self) -> R<Self> { Mpf::acos(self) }
    fn sinh(self) -> R<Self> { Mpf::sinh(self) }
    fn cosh(self) -> R<Self> { Mpf::cosh(self) }
    fn tanh(self) -> R<Self> { Mpf::tanh(self) }
    fn asinh(self) -> R<Self> { Mpf::asinh(self) }
    fn acosh(self) -> R<Self> { Mpf::acosh(self) }
    fn atanh(self) -> R<Self> { Mpf::atanh(self) }
    fn pow(self, y: Self) -> R<Self> { Mpf::pow(self, y) }
}

/// A formula with one or more outputs, written once for every backend.
pub(crate) trait Formula<T: FixedNum> {
    fn eval<B: Num<T>>(&self) -> R<Vec<B>>;

    /// Whether `settle` starts at `Mpf` and tries the compute tier last.
    ///
    /// The order of the stages cannot change a result: every stage returns
    /// the correctly rounded value or declines. It changes the cost. The
    /// compute tier is worth trying first only while its decision rate is
    /// above its cost relative to the first `Mpf` capacity, and for a long
    /// formula (roots, a series: a matrix logarithm) it is neither cheap nor
    /// likely to decide: a failed attempt measured 892 us against 700 us for
    /// the `Mpf` stage that then decided (order 3, Q64.64; verify
    /// `exact_stages`). Such formulas return `true`.
    ///
    /// On the 32-bit formats the compute tier is a 64-bit word with `2F`
    /// fraction bits and the next stage is the native 128-bit one, so the
    /// balance tips earlier: below 16 fraction bits every elimination and
    /// matrix function measured faster without the first attempt, and from 16
    /// the longer ones did (a matrix square root, the SPD exponential map and
    /// transport, a determinant or condition number of order 8). The helpers
    /// [`narrow_word`] and [`coarse_word`] name those two cases.
    fn precision_first(&self) -> bool { false }

    /// Whether the formula calls an engine (`exp`, `ln`, the circular
    /// functions, a constant). The native 128-bit stage has only the field
    /// operations and the square root, so for such a formula it is an attempt
    /// that cannot succeed (0.1 to 2.5 us on a closed-form manifold map) and
    /// is left out.
    fn needs_engines(&self) -> bool { false }
}

/// A 32-bit format (its compute tier is one 64-bit word).
pub(crate) fn narrow_word<T: FixedNum>() -> bool { <T::Storage as WideInt>::BITS == 32 }

/// A 32-bit format with fewer than 16 fraction bits (a compute tier of under 32).
pub(crate) fn coarse_word<T: FixedNum>() -> bool { narrow_word::<T>() && T::FRAC_BITS < 16 }

/// Every output of `g` rounded once to storage: the compute tier first, then
/// `Mpf` at growing capacities while any output is undecided. `Domain` and
/// `Overflow` come from `Mpf` only.
pub(crate) fn settle<T: FixedNum, G: Formula<T>>(g: &G) -> R<Vec<T::Storage>> {
    let (r, _stage) = settle_staged::<T, G>(g);
    #[cfg(gmath_verify)]
    crate::fixed_point::imperative::verify_hook::record_exact(_stage);
    r
}

/// Every output rounded. An output that is certainly outside the format
/// settles the call, whatever the others are: next to an entry of size 2^4755
/// the bound on a small entry of the same matrix is above a unit at every
/// precision (SPD exp_map of diag(1.16, 2^-16) along (0, 0, 0.05) at Q32.32).
fn round_all<T: FixedNum, B: Num<T>>(v: R<Vec<B>>, tie: bool) -> R<Vec<T::Storage>> {
    let v = v?;
    let rounded: Vec<R<T::Storage>> = v.iter().map(|x| x.round(tie)).collect();
    if rounded.iter().any(|r| matches!(r, Err(MpfErr::Overflow))) { return Err(MpfErr::Overflow); }
    rounded.into_iter().collect()
}

/// `settle` and the stage that answered: 0 the compute tier, 8 the native
/// 128-bit floating word of the 32- and 64-bit formats, 1 to 7 the `Mpf`
/// capacities in order, -1 none (undecided), -2 a domain or overflow answer,
/// -3 given up (`Unsupported`: the caller's own form answers).
fn settle_staged<T: FixedNum, G: Formula<T>>(g: &G) -> (R<Vec<T::Storage>>, i8) {
    // (under `gmath_verify` every attempt is timed for verify/exact_stages)
    macro_rules! timed {
        ($stage:expr, $e:expr) => {{
            #[cfg(gmath_verify)]
            let t0 = std::time::Instant::now();
            let r = $e;
            #[cfg(gmath_verify)]
            crate::fixed_point::imperative::verify_hook::record_attempt($stage, t0.elapsed().as_nanos() as u64);
            r
        }};
    }
    // (experiment switch for verify/exact_stages: GMATH_SKIP_FAST=1 defers the
    // compute tier for every formula, =0 for none)
    let defer_fast = g.precision_first();
    #[cfg(gmath_verify)]
    let defer_fast = match std::env::var("GMATH_SKIP_FAST").as_deref() { Ok("1") => true, Ok("0") => false, _ => defer_fast };
    if !defer_fast {
        if let Ok(r) = timed!(0, round_all::<T, fast::Fast<T>>(g.eval::<fast::Fast<T>>(), false)) { return (Ok(r), 0); }
    }
    let bits = <T::Storage as WideInt>::BITS;
    macro_rules! attempt {
        ($C:ty, $tie:expr, $stage:expr) => {
            match timed!($stage, round_all::<T, Mpf<$C>>(g.eval::<Mpf<$C>>(), $tie)) {
                Ok(r) => return (Ok(r), $stage),
                Err(MpfErr::Undecided) | Err(MpfErr::NearTie) => {}
                Err(MpfErr::Unsupported) => return (Err(MpfErr::Unsupported), -3),
                Err(x) => return (Err(x), -2),
            }
        };
    }
    // The 32- and 64-bit formats: `Mpf`'s first capacity on one native word
    // (`f128.rs`, stage code 8). It answers with a rounded value or not at
    // all; `Domain`, `Overflow` and anything it declines are left to `Mpf`.
    #[cfg(gmath_verify)]
    let native = std::env::var_os("GMATH_NO_F128").is_none();
    #[cfg(not(gmath_verify))]
    let native = true;
    if bits <= 64 && native && !g.needs_engines() {
        if let Ok(r) = timed!(8, round_all::<T, f128::F128<T>>(g.eval::<f128::F128<T>>(), false)) { return (Ok(r), 8); }
    }
    if bits <= 64 { attempt!(C2, false, 1); }
    if bits <= 128 { attempt!(C3, false, 2); }
    if bits <= 256 { attempt!(C5, false, 3); }
    attempt!(C9, false, 4);
    attempt!(C17, false, 5);
    attempt!(C33, false, 6);
    attempt!(C65, true, 7);
    // the deferred compute tier: its arithmetic differs from `Mpf`'s, so it
    // can still decide (an exactly representable result reached without a
    // rounding) where every capacity declined
    if defer_fast {
        if let Ok(r) = timed!(0, round_all::<T, fast::Fast<T>>(g.eval::<fast::Fast<T>>(), false)) { return (Ok(r), 0); }
    }
    (Err(MpfErr::Undecided), -1)
}
