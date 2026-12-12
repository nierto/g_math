//! What the compute-tier stage of the last transcendental call on this
//! thread saw, for `verify/` to test against mpmath. Compiled only with
//! `--cfg gmath_verify`: a released build has none of this.
//!
//! `Fixed::settle` rounds a compute-tier result to storage when it lies
//! farther from a rounding boundary than a margin, and asks the sure path
//! otherwise. Each call records the compute value, the margin's shift and
//! the decision.

use crate::fixed_point::width::WideInt;
use std::cell::RefCell;
use std::vec::Vec;

/// One call of `Fixed::settle`.
#[derive(Clone, Debug)]
pub struct Settled {
    /// The compute-tier value (two's complement, little-endian words, at
    /// twice the format's fraction bits).
    pub words: Vec<u64>,
    /// The margin is `(floor(|value|) + 1) * 2^shift + 4` compute units.
    pub shift: u32,
    /// Whether the compute tier decided the rounding.
    pub decided: bool,
}

thread_local! {
    static CALLS: RefCell<Vec<Settled>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn record<C: WideInt>(c: C, shift: u32, decided: bool) {
    let words = (0..C::BITS.div_ceil(64)).map(|i| c.word(i)).collect();
    CALLS.with(|v| v.borrow_mut().push(Settled { words, shift, decided }));
}

/// The calls recorded on this thread since the last `take`, oldest first.
pub fn take() -> Vec<Settled> {
    CALLS.with(|v| core::mem::take(&mut *v.borrow_mut()))
}

thread_local! {
    static EXACT: RefCell<Vec<i8>> = const { RefCell::new(Vec::new()) };
}

/// One call of `exact::settle`: 0 when the compute tier decided, 1 to 7 for
/// the `Mpf` capacity that did, -1 when no stage decided (the caller's
/// fallback or error follows), -2 for a domain or overflow answer.
pub(crate) fn record_exact(stage: i8) {
    EXACT.with(|v| v.borrow_mut().push(stage));
}

/// The stages recorded on this thread since the last `take_exact`.
pub fn take_exact() -> Vec<i8> {
    EXACT.with(|v| core::mem::take(&mut *v.borrow_mut()))
}

thread_local! {
    static ATTEMPTS: RefCell<Vec<(i8, u64)>> = const { RefCell::new(Vec::new()) };
}

/// One stage attempt of `exact::settle` (0 the compute tier, 1 to 7 the
/// `Mpf` capacities) and the nanoseconds it took, decided or not.
pub(crate) fn record_attempt(stage: i8, nanos: u64) {
    ATTEMPTS.with(|v| v.borrow_mut().push((stage, nanos)));
}

/// The stage attempts recorded on this thread since the last call.
pub fn take_attempts() -> Vec<(i8, u64)> {
    ATTEMPTS.with(|v| core::mem::take(&mut *v.borrow_mut()))
}

/// The operations of the exact evaluation's `Mpf` backend, for the profile
/// in verify/exact_stages: sums, products, quotients, roots, small
/// divisions, dot products, dot terms, conversions from a word, roundings.
pub const MPF_OPS: [&str; 9] = ["add/sub", "mul", "div", "sqrt", "div_small", "dot", "dot terms", "from_word", "round"];

thread_local! {
    static MPF_COUNTS: RefCell<[u64; 9]> = const { RefCell::new([0; 9]) };
}

pub(crate) fn count_mpf(op: usize, n: u64) {
    MPF_COUNTS.with(|c| c.borrow_mut()[op] += n);
}

/// The operation counts recorded on this thread since the last call.
pub fn take_mpf_counts() -> [u64; 9] {
    MPF_COUNTS.with(|c| core::mem::take(&mut *c.borrow_mut()))
}
