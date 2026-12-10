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
