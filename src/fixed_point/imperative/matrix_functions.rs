//! L1D: Matrix functions: exp, log, sqrt, pow.
//!
//! All operations run on a wide matrix internally and round once per output
//! element at the very end. On every storage word but i32 that is the compute
//! tier (`ComputeMatrix`, `2F` fractional bits); on the i32 word, whose
//! compute tier is only `2F` bits in an i64, it is a Q64.64 matrix
//! (`WideMatrix`), 40 to 56 guard bits beyond the compute tier across the
//! gated splits (0.6.3 ran realtime at `2F`: `expm` of a norm-7 matrix was 8
//! units off at 8 fraction bits, `logm` 6).
//!
//! Internal `_compute` variants accept and return ComputeMatrix, enabling
//! chains like `matrix_pow` (log → scalar_mul → exp) to stay wide
//! throughout: the matrix analog of FASC's BinaryCompute chain persistence.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::compute_matrix::ComputeMatrix;
use super::kernels;
use super::wide_matrix::WideMatrix;
use super::FixedMatrix;
use crate::fixed_point::core_types::errors::OverflowDetected;
use crate::fixed_point::fixed_num::{Compute, Fixed, FixedNum};
use crate::fixed_point::width::Storage;
use crate::fixed_point::{I256, I512};

/// The matrix arithmetic the matrix functions run on.
trait FnMatrix<S: Storage, const F: u32>: Sized
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    type S: Copy;
    fn identity(n: usize) -> Self;
    fn dim(&self) -> usize;
    fn copy(&self) -> Self;
    fn add(&self, o: &Self) -> Result<Self, OverflowDetected>;
    fn sub(&self, o: &Self) -> Result<Self, OverflowDetected>;
    fn halve(&self) -> Self;
    fn mat_mul(&self, o: &Self) -> Result<Self, OverflowDetected>;
    fn scalar_mul(&self, s: Self::S) -> Result<Self, OverflowDetected>;
    /// `num / den` as a scalar, rounded once.
    fn fraction(num: i64, den: i64) -> Self::S;
    fn is_zero(&self) -> bool;
    /// `||M||_1` rounded to storage (step counts only).
    fn norm_1(&self) -> Fixed<S, F>;
    fn frobenius_below(&self, t: Fixed<S, F>) -> bool;
    /// `||self||_F < ||reference||_F * 2^-bits`, compared at the working
    /// precision (a threshold below one storage unit).
    fn step_below(&self, reference: &Self, bits: u32) -> bool;
    /// `D X = RHS` for the columns of `RHS`.
    fn solve(d: &Self, rhs: &Self) -> Result<Self, OverflowDetected>;
    fn inverse(&self) -> Result<Self, OverflowDetected>;
}

impl<S: Storage, const F: u32> FnMatrix<S, F> for ComputeMatrix<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    type S = Compute<Fixed<S, F>>;
    fn identity(n: usize) -> Self { ComputeMatrix::identity(n) }
    fn dim(&self) -> usize { self.rows() }
    fn copy(&self) -> Self { ComputeMatrix::copy(self) }
    fn add(&self, o: &Self) -> Result<Self, OverflowDetected> { ComputeMatrix::try_add(self, o) }
    fn sub(&self, o: &Self) -> Result<Self, OverflowDetected> { ComputeMatrix::try_sub(self, o) }
    fn halve(&self) -> Self { ComputeMatrix::halve(self) }
    fn mat_mul(&self, o: &Self) -> Result<Self, OverflowDetected> { ComputeMatrix::try_mat_mul(self, o) }
    fn scalar_mul(&self, s: Self::S) -> Result<Self, OverflowDetected> { ComputeMatrix::try_scalar_mul(self, s) }
    fn fraction(num: i64, den: i64) -> Self::S {
        Fixed::<S, F>::compute_mul_div_int(Fixed::<S, F>::make_compute_int(1), num, den).expect("coefficient fits the compute tier")
    }
    // A norm beyond the format is not zero, is not below any threshold, and
    // reads as the largest value: the functions that scale by it then fail
    // on their own checked arithmetic instead of panicking here.
    fn is_zero(&self) -> bool { self.try_frobenius_norm_compute().map_or(false, |v| v.is_zero()) }
    fn norm_1(&self) -> Fixed<S, F> { self.try_norm_1_compute().unwrap_or(Fixed::from_raw(super::kernels::largest_storage::<S>())) }
    fn frobenius_below(&self, t: Fixed<S, F>) -> bool { self.try_frobenius_norm_compute().map_or(false, |v| v < t) }
    fn step_below(&self, reference: &Self, bits: u32) -> bool {
        let norm = |m: &Self| -> Option<Self::S> {
            let mut sum = Fixed::<S, F>::make_compute_int(0);
            for r in 0..m.rows() {
                for c in 0..m.cols() {
                    let v = m.get(r, c);
                    sum = Fixed::<S, F>::compute_checked_add(sum, Fixed::<S, F>::compute_checked_multiply(v, v).ok()?).ok()?;
                }
            }
            Some(Fixed::<S, F>::sqrt_at_compute_tier(sum))
        };
        match (norm(self), norm(reference)) {
            (Some(step), Some(r)) => step < kernels::compute_abs_shr::<Fixed<S, F>>(r, bits),
            _ => false,
        }
    }
    fn solve(d: &Self, rhs: &Self) -> Result<Self, OverflowDetected> {
        let lu = super::compute_matrix::compute_lu_decompose(d)?;
        let n = rhs.rows();
        let mut out = ComputeMatrix::new(n, rhs.cols());
        for j in 0..rhs.cols() {
            let x = lu.solve(&rhs.col_vec(j))?;
            for i in 0..n {
                out.set(i, j, x[i]);
            }
        }
        Ok(out)
    }
    fn inverse(&self) -> Result<Self, OverflowDetected> { super::compute_matrix::compute_lu_decompose(self)?.inverse() }
}

impl<const F: u32> FnMatrix<i32, F> for WideMatrix
where
    Fixed<i32, F>: FixedNum<Storage = i32>,
{
    type S = i128;
    fn identity(n: usize) -> Self { WideMatrix::identity(n) }
    fn dim(&self) -> usize { self.rows() }
    fn copy(&self) -> Self { self.clone() }
    fn add(&self, o: &Self) -> Result<Self, OverflowDetected> { WideMatrix::add(self, o) }
    fn sub(&self, o: &Self) -> Result<Self, OverflowDetected> { WideMatrix::sub(self, o) }
    fn halve(&self) -> Self { WideMatrix::halve(self) }
    fn mat_mul(&self, o: &Self) -> Result<Self, OverflowDetected> { WideMatrix::mat_mul(self, o) }
    fn scalar_mul(&self, s: i128) -> Result<Self, OverflowDetected> { WideMatrix::scalar_mul(self, s) }
    fn fraction(num: i64, den: i64) -> i128 { WideMatrix::fraction(num, den) }
    fn is_zero(&self) -> bool { WideMatrix::is_zero(self) }
    fn norm_1(&self) -> Fixed<i32, F> { WideMatrix::norm_1::<F>(self) }
    fn frobenius_below(&self, t: Fixed<i32, F>) -> bool { WideMatrix::frobenius_below::<F>(self, t) }
    fn step_below(&self, reference: &Self, bits: u32) -> bool { WideMatrix::step_below(self, reference, bits) }
    fn solve(d: &Self, rhs: &Self) -> Result<Self, OverflowDetected> {
        let lu = d.lu()?;
        let n = rhs.rows();
        let mut out = WideMatrix::new(n, n);
        for j in 0..n {
            let x = lu.solve(&(0..n).map(|r| rhs.get(r, j)).collect::<Vec<_>>())?;
            for i in 0..n {
                WideMatrix::set(&mut out, i, j, x[i]);
            }
        }
        Ok(out)
    }
    fn inverse(&self) -> Result<Self, OverflowDetected> { self.lu()?.inverse() }
}

// ============================================================================
// Padé [6/6] coefficients for matrix exponential
// ============================================================================

/// b_k = (12 - k)! 6! / (12! (6 - k)! k!) as exact fractions. Each is rounded
/// once at the working width (before 0.6.4 each was a 21-digit decimal rounded
/// to STORAGE: b_5 and b_6 were 0 at 10 fraction bits).
const PADE_B: [(i64, i64); 7] = [
    (1, 1),
    (1, 2),
    (5, 44),
    (1, 66),
    (1, 792),
    (1, 15840),
    (1, 665280),
];

// ============================================================================
// Matrix exponential: exp(A) via Padé [6/6] with scaling and squaring
// ============================================================================

fn exp_wide<S: Storage, const F: u32, M: FnMatrix<S, F>>(a: &M) -> Result<M, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let n = a.dim();

    if a.is_zero() {
        return Ok(M::identity(n));
    }

    // Scaling: find s such that ||A||_1 / 2^s < 0.5 (only the count matters)
    let a_norm = a.norm_1();
    let mut s = 0u32;
    let mut scale = a_norm;
    let one = Fixed::<S, F>::one();
    let half = one.div_count(2);
    while scale >= half {
        // by a count: the value 2 itself is beyond a format with two
        // integer bits (Q2.30), where forming it panicked
        scale = scale.div_count(2);
        s += 1;
    }
    // ... then far enough below 0.5 for the Pade [6/6] truncation error,
    // 6!6!/(12!13!) ||B||^13 = 2^-42.4 2^-13k at ||B|| = 2^-k, amplified by
    // the 2^s of the squarings, to stay below 2^-(F + 6): 12k >= F - 36.4 + L
    // with L = log2 ||A||_1 = s - 1. k = 1 (the rule above) up to 32 fraction
    // bits; 3 on Q64.64, 8 on Q128.128, 19 on Q256.256, where ||B|| < 0.5
    // alone left 21 units (Q64.64) and about 2^31 units (Q128.128 and wider)
    // of truncation error (before 0.6.4; mpmath gate one_rounding_validation).
    let f = F as i64;
    let l = s.saturating_sub(1) as i64;
    let k = ((f * 10 - 364 + 10 * l + 119) / 120).max(1) as u32;
    s += k - 1;

    // B = A / 2^s
    let mut b = a.copy();
    for _ in 0..s {
        b = b.halve();
    }

    let b2 = b.mat_mul(&b)?;
    let b4 = b2.mat_mul(&b2)?;
    let b6 = b2.mat_mul(&b4)?;
    let id = M::identity(n);
    let c: Vec<M::S> = (0..7).map(|k| M::fraction(PADE_B[k].0, PADE_B[k].1)).collect();

    // V = c0*I + c2*B² + c4*B⁴ + c6*B⁶  (even terms)
    let v = id.scalar_mul(c[0])?
        .add(&b2.scalar_mul(c[2])?)?
        .add(&b4.scalar_mul(c[4])?)?
        .add(&b6.scalar_mul(c[6])?)?;
    // U = B (c1*I + c3*B² + c5*B⁴)
    let p_odd = M::identity(n).scalar_mul(c[1])?
        .add(&b2.scalar_mul(c[3])?)?
        .add(&b4.scalar_mul(c[5])?)?;
    let u = b.mat_mul(&p_odd)?;

    // Solve (V - U) R = V + U, then square s times
    let mut result = M::solve(&v.sub(&u)?, &v.add(&u)?)?;
    for _ in 0..s {
        result = result.mat_mul(&result)?;
    }
    Ok(result)
}

/// Compute-tier internal: exp(A) where A is already a ComputeMatrix.
/// Returns ComputeMatrix, no downscale. Used by matrix_pow for chaining.
/// Which working matrix a format's matrix functions run on: the 32-bit
/// word runs at Q64.64 (`WideMatrix`), every wider word at its compute
/// tier. The routing of 0.6.4, written once per width.
pub trait MatrixFunctions: FixedNum + MatrixFunctionsCompute {
    #[doc(hidden)]
    fn exp(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected>;
    #[doc(hidden)]
    fn sqrt(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected>;
    #[doc(hidden)]
    fn log(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected>;
    #[doc(hidden)]
    fn pow(a: &FixedMatrix<Self>, p: Self) -> Result<FixedMatrix<Self>, OverflowDetected>;
}

/// The compute-tier forms of the matrix functions, for the geometry layers.
#[doc(hidden)]
pub trait MatrixFunctionsCompute: FixedNum {
    fn exp_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected>;
    fn sqrt_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected>;
    fn log_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected>;
}

impl<const F: u32> MatrixFunctions for Fixed<i32, F> {
    fn exp(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected> {
        exp_wide::<i32, F, WideMatrix>(&WideMatrix::from_fixed_matrix(a))?.to_fixed_matrix()
    }
    fn sqrt(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected> {
        sqrt_wide::<i32, F, WideMatrix>(&WideMatrix::from_fixed_matrix(a))?.to_fixed_matrix()
    }
    fn log(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected> {
        log_wide::<i32, F, WideMatrix>(&WideMatrix::from_fixed_matrix(a))?.to_fixed_matrix()
    }
    fn pow(a: &FixedMatrix<Self>, p: Self) -> Result<FixedMatrix<Self>, OverflowDetected> {
        let log_a = log_wide::<i32, F, WideMatrix>(&WideMatrix::from_fixed_matrix(a))?;
        exp_wide::<i32, F, WideMatrix>(&log_a.scalar_mul(WideMatrix::scalar_from_storage(p))?)?.to_fixed_matrix()
    }
}

impl<const F: u32> MatrixFunctionsCompute for Fixed<i32, F> {
    fn exp_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected> {
        exp_wide::<i32, F, WideMatrix>(&WideMatrix::from_compute(a))?.to_compute()
    }
    fn sqrt_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected> {
        sqrt_wide::<i32, F, WideMatrix>(&WideMatrix::from_compute(a))?.to_compute()
    }
    fn log_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected> {
        log_wide::<i32, F, WideMatrix>(&WideMatrix::from_compute(a))?.to_compute()
    }
}

macro_rules! compute_tier_matrix_functions {
    ($s:ty, $f:expr) => {
        impl MatrixFunctions for Fixed<$s, $f> {
            fn exp(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected> {
                to_storage(&exp_wide::<$s, $f, _>(&ComputeMatrix::from_fixed_matrix(a))?)
            }
            fn sqrt(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected> {
                to_storage(&sqrt_wide::<$s, $f, _>(&ComputeMatrix::from_fixed_matrix(a))?)
            }
            fn log(a: &FixedMatrix<Self>) -> Result<FixedMatrix<Self>, OverflowDetected> {
                to_storage(&log_wide::<$s, $f, _>(&ComputeMatrix::from_fixed_matrix(a))?)
            }
            fn pow(a: &FixedMatrix<Self>, p: Self) -> Result<FixedMatrix<Self>, OverflowDetected> {
                let log_a = log_wide::<$s, $f, _>(&ComputeMatrix::from_fixed_matrix(a))?;
                to_storage(&exp_wide::<$s, $f, _>(&log_a.try_scalar_mul(Self::upscale_to_compute(p.raw()))?)?)
            }
        }
        impl MatrixFunctionsCompute for Fixed<$s, $f> {
            fn exp_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected> { exp_wide::<$s, $f, _>(a) }
            fn sqrt_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected> { sqrt_wide::<$s, $f, _>(a) }
            fn log_compute(a: &ComputeMatrix<Self>) -> Result<ComputeMatrix<Self>, OverflowDetected> { log_wide::<$s, $f, _>(a) }
        }
    };
}
compute_tier_matrix_functions!(i64, 32);
compute_tier_matrix_functions!(i128, 64);
compute_tier_matrix_functions!(I256, 128);
compute_tier_matrix_functions!(I512, 256);

/// Matrix exponential at the compute tier, for the geometry layers.
pub(crate) fn matrix_exp_compute<T: MatrixFunctionsCompute>(a: &ComputeMatrix<T>) -> Result<ComputeMatrix<T>, OverflowDetected> {
    T::exp_compute(a)
}

/// Matrix exponential, every entry correctly rounded (nearest, ties toward
/// +infinity) for the matrix as given.
///
/// A Taylor polynomial of `A / 2^s` with its remainder bounded, squared `s`
/// times, is evaluated with a carried error bound at the compute tier first
/// and, where an entry lands too close to a rounding boundary, again at
/// higher precision (`exact_forms::Exp`). Where no precision decides (not
/// observed), the Pade form at the working matrix is returned, which is
/// within 1 unit.
///
/// # Errors
/// - `TierOverflow`: an entry of the result is outside the format.
///
/// # Panics
/// Panics if the matrix is not square.
pub fn matrix_exp<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "matrix_exp: matrix must be square");
    let n = a.rows();
    let raws: Vec<S> = (0..n * n).map(|i| a.get(i / n, i % n).raw()).collect();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Exp { a: &raws, n }) {
        Ok(v) => Ok(FixedMatrix::from_slice(n, n, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        Err(_) => <Fixed<S, F> as MatrixFunctions>::exp(a),
    }
}

// ============================================================================
// The matrix exponential with a certified error (the exact tree evaluation)
// ============================================================================

pub(crate) mod exact_forms {
    #[cfg(not(feature = "std"))]
    use crate::alloc_prelude::*;
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    use crate::fixed_point::exact::{Formula, Num};
    use crate::fixed_point::fixed_num::FixedNum;
    use crate::fixed_point::imperative::derived::exact_forms::words;
    use crate::fixed_point::width::WideInt;

    type R<X> = Result<X, MpfErr>;
    /// The exponential scales to `||B|| <= 2^-k`, `k = sqrt(bits) / EXP_KDIV`, and
    /// the logarithm takes roots until `||Y|| < 2^-q`, `q = sqrt(bits) / LOG_WANT_DIV`
    /// (at least 2). With the series by Paterson and Stockmeyer's scheme a long
    /// series is cheaper than squarings or roots; measured over 1, 2, 4 and 3, 6
    /// (`verify/src/bin/exact_cost.rs`).
    const EXP_KDIV: i64 = 2;
    const LOG_WANT_DIV: i64 = 6;

    pub(crate) fn mat_mul<T: FixedNum, B: Num<T>>(a: &[B], b: &[B], n: usize) -> R<Vec<B>> {
        // the columns of b as rows, so that every entry is one dot product
        let bt: Vec<B> = (0..n * n).map(|k| b[(k % n) * n + k / n]).collect();
        let mut out = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n { out.push(B::dot(&a[i * n..(i + 1) * n], &bt[j * n..(j + 1) * n])?); }
        }
        Ok(out)
    }

    /// `exp(A)`, row-major: the Taylor polynomial of `B = A / 2^s` with its
    /// remainder carried as an error, squared `s` times.
    ///
    /// With `||B||_1 <= 2^-k` (from the bit lengths of the words, so it is
    /// certain), the terms beyond degree `m` sum to at most
    /// `||B||^(m+1) / (m+1)! * 1 / (1 - ||B|| / (m+2)) <= 2^(1 - k(m+1)) / (m+1)!`
    /// in the 1-norm, which bounds every entry. `m` is the smallest degree
    /// that puts this below the backend's resolution; the backend's own
    /// bounds carry it through the squarings. A series that ends (a term
    /// that is exactly zero in exact arithmetic: a nilpotent matrix) has no
    /// remainder, which is what decides its results on a rounding boundary.
    pub(crate) struct Exp<'a, S> { pub a: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Exp<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let n = self.n;
            let mag = self.a.iter().map(|w| w.magnitude_bit_length() as i64).max().unwrap_or(0);
            if mag == 0 { return identity::<T, B>(n); }
            // ||A||_1 < n * 2^(mag - F) <= 2^l
            let l = mag + (usize::BITS - (n.max(1) - 1).leading_zeros()) as i64 - T::FRAC_BITS as i64;
            exp_num::<T, B>(words::<T, B>(self.a)?, n, l)
        }
    }

    /// `sum_j c_j Y^j` for `j <= m = c.len() - 1` by Paterson and Stockmeyer's
    /// scheme: the powers `Y^1 .. Y^s` with `s^2 > m`, each block
    /// `sum_{i<s} c_{bs+i} Y^i` as scalar combinations of them, and Horner in
    /// `Y^s` over the blocks: about `2 sqrt(m)` matrix products where the term
    /// recurrence takes `m`. The second value is true when a power of `Y` is
    /// exactly zero in exact arithmetic (a nilpotent `Y`): the sum then stops
    /// there and is the whole series, with no remainder.
    pub(crate) fn poly<T: FixedNum, B: Num<T>>(y: &[B], n: usize, c: &[B]) -> R<(Vec<B>, bool)> {
        let m = c.len() - 1;
        let s = ((m as u64).isqrt() as usize + 1).min(m.max(1));
        let mut powers: Vec<Vec<B>> = Vec::with_capacity(s + 1);
        powers.push(identity::<T, B>(n)?);
        powers.push(y.to_vec());
        let mut ended = None;
        for i in 2..=s {
            let next = mat_mul::<T, B>(&powers[i - 1], y, n)?;
            if B::exact_arithmetic() && next.iter().all(|x| x.is_exact_zero()) { ended = Some(i); break; }
            powers.push(next);
        }
        if B::exact_arithmetic() && powers[1].iter().all(|x| x.is_exact_zero()) { ended = Some(1); }
        // one entry of sum_{i < count} c[from + i] powers[i]
        let block = |from: usize, count: usize| -> R<Vec<B>> {
            let mut out = Vec::with_capacity(n * n);
            let mut column = Vec::with_capacity(count);
            for e in 0..n * n {
                column.clear();
                for i in 0..count { column.push(powers[i][e]); }
                out.push(B::dot(&c[from..from + count], &column)?);
            }
            Ok(out)
        };
        if let Some(i) = ended { return Ok((block(0, i.min(m + 1))?, true)); }
        let blocks = m / s;
        let mut acc = block(blocks * s, m - blocks * s + 1)?;
        for b in (0..blocks).rev() {
            acc = mat_mul::<T, B>(&acc, &powers[s], n)?;
            let low = block(b * s, s)?;
            for e in 0..n * n { acc[e] = acc[e].add(low[e])?; }
        }
        Ok((acc, false))
    }

    /// `exp(A)` for a matrix of backend values with `||A||_1 < 2^l` certain.
    pub(crate) fn exp_num<T: FixedNum, B: Num<T>>(mut b: Vec<B>, n: usize, l: i64) -> R<Vec<B>> {
        {
            let identity = identity::<T, B>(n)?;
            let p = B::working_bits();
            // k near sqrt(p) balances the degree against the squarings (measured:
            // verify/src/bin/exact_cost.rs)
            let k = ((p as u64).isqrt() as i64 / EXP_KDIV).max(1);
            let s = (l + k).max(0);
            let kk = s - l; // ||B||_1 < 2^-kk, kk >= k
            // the smallest m with 1 - kk (m + 1) - log2 (m + 1)! <= -(p + 2)
            let (mut m, mut lg_fact) = (1i64, 1i64); // floor-sum of log2 j for j <= m + 1
            while 1 - kk * (m + 1) - lg_fact > -(p + 2) {
                m += 1;
                lg_fact += 63 - ((m + 1) as u64).leading_zeros() as i64;
            }
            let remainder = 1 - kk * (m + 1) - lg_fact;

            for _ in 0..s { for x in b.iter_mut() { *x = x.half(); } }
            let _ = identity;
            let mut coefficients = Vec::with_capacity(m as usize + 1);
            coefficients.push(B::int(1)?);
            for j in 1..=m as usize { let next = coefficients[j - 1].div_small(j as u64)?; coefficients.push(next); }
            let (mut total, ended) = poly::<T, B>(&b, n, &coefficients)?;
            if !ended { for x in total.iter_mut() { *x = x.widen(remainder); } }
            for _ in 0..s { total = mat_mul::<T, B>(&total, &total, n)?; }
            Ok(total)
        }
    }
    pub(crate) fn identity<T: FixedNum, B: Num<T>>(n: usize) -> R<Vec<B>> {
        let (zero, one) = (B::int(0)?, B::int(1)?);
        Ok((0..n * n).map(|i| if i / n == i % n { one } else { zero }).collect())
    }

    /// A certain `q` with `||M||_1 < 2^-q` (`None` for an exact zero matrix).
    pub(crate) fn norm_below<T: FixedNum, B: Num<T>>(m: &[B], n: usize) -> Option<i64> {
        let top = m.iter().filter_map(|x| x.mag_log2()).max()?;
        Some(-(top + (usize::BITS - (n.max(1) - 1).leading_zeros()) as i64))
    }

    /// The principal square root, row-major.
    ///
    /// `Z_K`, the K-th iterate of `Z <- (Z + (C Z)^-1) / 2` from `Z_0 = I`
    /// (the inverse-root half of the Denman-Beavers iteration), is a rational
    /// function of `C`, so it commutes with `C`, and on every eigenvalue
    /// `lambda` off the closed negative axis `w = lambda^(1/2) Z_K(lambda)`
    /// keeps a positive real part (the Newton sign iteration does). Hence,
    /// for every K at which `Y = Z^2 C - I` has `||Y|| < 1`,
    ///
    /// `C^(1/2) = C Z (I + Y)^(-1/2)`,
    ///
    /// with the inverse root by its binomial series, whose coefficients are
    /// at most 1 in magnitude: the terms beyond degree `m` sum to at most
    /// `||Y||^(m+1) / (1 - ||Y||) <= 2^(1 - q(m+1))` for `||Y||_1 < 2^-q`,
    /// `q >= 1`. `q` is read from the evaluated `Y` with its bound, so it is
    /// certain; the iteration only has to reach it, and a matrix for which
    /// it does not (an eigenvalue on the negative axis, or zero) is left
    /// undecided. `C = A / 4^t` with `sqrt(A) = 2^t sqrt(C)` brings the norm
    /// near 1.
    pub(crate) struct Sqrt<'a, S> { pub a: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Sqrt<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::narrow_word::<T>() }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let n = self.n;
            let mag = self.a.iter().map(|w| w.magnitude_bit_length() as i64).max().unwrap_or(0);
            if mag == 0 { return (0..n * n).map(|_| B::int(0)).collect(); }
            let l = mag + (usize::BITS - (n.max(1) - 1).leading_zeros()) as i64 - T::FRAC_BITS as i64;
            let a = words::<T, B>(self.a)?;
            refuse_nonpositive_determinant::<T, B>(&a, n)?;
            sqrt_num::<T, B>(a, n, l)
        }
    }

    /// The principal square root of a matrix of backend values with
    /// `||A||_1 < 2^l` certain (`Sqrt` has the derivation).
    pub(crate) fn sqrt_num<T: FixedNum, B: Num<T>>(mut c: Vec<B>, n: usize, l: i64) -> R<Vec<B>> {
        {
            use crate::fixed_point::imperative::derived::exact_forms::solve;
            let t = l.div_euclid(2);
            for _ in 0..2 * t.max(0) { for x in c.iter_mut() { *x = x.half(); } }
            for _ in 0..2 * (-t).max(0) { for x in c.iter_mut() { *x = x.add(*x)?; } }
            let id = identity::<T, B>(n)?;
            let p = B::working_bits();
            let want = ((p as u64).isqrt() as i64).max(2);
            let mut z = id.clone();
            let mut best: Option<(i64, Vec<B>, Vec<B>)> = None; // q, Z, Y
            let mut stalled = 0;
            for _ in 0..64 {
                let cz = mat_mul::<T, B>(&c, &z, n)?;
                let inv = solve::<T, B>(&cz, &id, n, n)?;
                for i in 0..n * n { z[i] = z[i].add(inv[i])?.half(); }
                let mut y = mat_mul::<T, B>(&mat_mul::<T, B>(&z, &z, n)?, &c, n)?;
                for i in 0..n { y[i * n + i] = y[i * n + i].sub(id[i * n + i])?; }
                let q = match norm_below::<T, B>(&y, n) { Some(q) => q, None => i64::MAX };
                let improved = best.as_ref().map_or(true, |b| q > b.0);
                // ||Y|| not below 1 while Y is known to a small bound, twenty
                // steps running: the iteration is not converging (an eigenvalue on
                // the negative real axis, or within about 2^-20 of it, where it
                // converges late). More precision will not change it soon: given
                // up, and the caller's verified fallback decides
                if q < 1 && y.iter().all(|x| x.err_log2().map_or(true, |e| e < -8)) {
                    stalled += 1;
                    if stalled >= 20 { return Err(MpfErr::Unsupported); }
                } else {
                    stalled = 0;
                }
                if improved { best = Some((q, z.clone(), y)); }
                if q >= want || (!improved && best.as_ref().map_or(false, |b| b.0 >= 1)) { break; }
            }
            let (q, z, y) = best.ok_or(MpfErr::Undecided)?;
            // 64 steps without the certificate: undecided while more precision
            // can still help, given up from 1088 bits on (no matrix a format
            // holds needs that many steps)
            if q < 1 { return Err(if p >= 1088 { MpfErr::Unsupported } else { MpfErr::Undecided }); }
            let mut total = id.clone();
            if q != i64::MAX {
                let m = (p + 3 + q - 1) / q; // 1 - q (m + 1) <= -(p + 2)
                // binom(-1/2, k) = binom(-1/2, k - 1) * -(2k - 1) / (2k)
                let mut coefficients = Vec::with_capacity(m as usize + 1);
                coefficients.push(B::int(1)?);
                for k in 1..=m as usize {
                    let next = coefficients[k - 1].mul(B::int(2 * k as i128 - 1)?)?.div_small(2 * k as u64)?.neg();
                    coefficients.push(next);
                }
                total = poly::<T, B>(&y, n, &coefficients)?.0;
                for x in total.iter_mut() { *x = x.widen(1 - q * (m + 1)); }
            }
            let mut root = mat_mul::<T, B>(&mat_mul::<T, B>(&c, &z, n)?, &total, n)?;
            for _ in 0..t.max(0) { for x in root.iter_mut() { *x = x.add(*x)?; } }
            for _ in 0..(-t).max(0) { for x in root.iter_mut() { *x = x.half(); } }
            Ok(root)
        }
    }

    /// `Err(Domain)` when `det(A) <= 0` is certain: the determinant is the
    /// product of the eigenvalues, complex pairs contribute a positive
    /// factor, so a negative determinant means a negative real eigenvalue
    /// and a zero one a zero eigenvalue. Such a matrix has no principal root
    /// or logarithm. `Ok` when the sign is positive or cannot be certified
    /// here (the test is one-sided: it proves non-existence, nothing else).
    /// Elimination with pivots of certain sign; the sign of the determinant
    /// is the product of their signs and of the row exchanges.
    pub(crate) fn refuse_nonpositive_determinant<T: FixedNum, B: Num<T>>(a: &[B], n: usize) -> R<()> {
        use crate::fixed_point::imperative::derived::exact_forms::pivot_row;
        if !B::exact_arithmetic() { return Ok(()); }
        let mut m = a.to_vec();
        let mut negative = false;
        for c in 0..n {
            let p = match pivot_row::<T, B>(&m, n, n, c, c) {
                Ok(p) => p,
                Err(MpfErr::Domain) => return Err(MpfErr::Domain), // an exactly zero column: singular
                Err(_) => return Ok(()),
            };
            if p != c {
                for j in 0..n { m.swap(c * n + j, p * n + j); }
                negative = !negative;
            }
            let pivot = m[c * n + c];
            if pivot.is_negative() { negative = !negative; }
            for r in c + 1..n {
                let Ok(f) = m[r * n + c].div(pivot) else { return Ok(()) };
                for j in c..n {
                    let Ok(v) = f.mul(m[c * n + j]).and_then(|t| m[r * n + j].sub(t)) else { return Ok(()) };
                    m[r * n + j] = v;
                }
            }
        }
        if negative { Err(MpfErr::Domain) } else { Ok(()) }
    }

    /// The principal logarithm of a matrix of backend values.
    ///
    /// `log A = 2^j log(A^(1/2^j))` with `j` certified square roots, taken
    /// until `Y = A^(1/2^j) - I` has `||Y||_1 < 2^-q` (read from `Y` with its
    /// bound, so certain), then `log(I + Y) = sum (-1)^(k+1) Y^k / k`, whose
    /// terms beyond degree `m` sum to at most
    /// `||Y||^(m+1) / ((m+1)(1 - ||Y||)) <= 2^(1 - q(m+1))`.
    pub(crate) fn log_num<T: FixedNum, B: Num<T>>(a: Vec<B>, n: usize) -> R<Vec<B>> {
        refuse_nonpositive_determinant::<T, B>(&a, n)?;
        let id = identity::<T, B>(n)?;
        let p = B::working_bits();
        let want = ((p as u64).isqrt() as i64 / LOG_WANT_DIV).max(2);
        let mut r = a;
        let mut j = 0i64;
        let (q, y) = loop {
            let mut y = r.clone();
            for i in 0..n { y[i * n + i] = y[i * n + i].sub(id[i * n + i])?; }
            match norm_below::<T, B>(&y, n) {
                None => return (0..n * n).map(|_| B::int(0)).collect(), // A = I exactly
                Some(q) if q >= want => break (q, y),
                _ => {}
            }
            // the roots needed grow as log2 of |log| of the eigenvalues, which
            // the format bounds far below this; beyond it the input is given up
            if j >= want + 24 { return Err(if p >= 1088 { MpfErr::Unsupported } else { MpfErr::Undecided }); }
            // ||R||_1 < 2^l from its entries
            let l = -norm_below::<T, B>(&r, n).ok_or(MpfErr::Undecided)?;
            r = sqrt_num::<T, B>(r, n, l)?;
            j += 1;
        };
        let m = (p + 3 + j + q - 1) / q; // 1 - q (m + 1) <= -(p + 2 + j)
        // (-1)^(k+1) / k
        let one = B::int(1)?;
        let mut coefficients = Vec::with_capacity(m as usize + 1);
        coefficients.push(B::int(0)?);
        for k in 1..=m as u64 { let c = one.div_small(k)?; coefficients.push(if k % 2 == 0 { c.neg() } else { c }); }
        let mut total = poly::<T, B>(&y, n, &coefficients)?.0;
        for x in total.iter_mut() { *x = x.widen(1 - q * (m + 1)); }
        for _ in 0..j { for x in total.iter_mut() { *x = x.add(*x)?; } }
        Ok(total)
    }

    /// The principal logarithm, row-major.
    pub(crate) struct Log<'a, S> { pub a: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Log<'a, T::Storage> {
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> { log_num::<T, B>(words::<T, B>(self.a)?, self.n) }
        // a logarithm: roots and a series, see `Formula::precision_first`
        fn precision_first(&self) -> bool { true }
    }

    /// `A^p = exp(p log A)`, row-major.
    pub(crate) struct Pow<'a, S> { pub a: &'a [S], pub p: S, pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Pow<'a, T::Storage> {
        // a logarithm: roots and a series, see `Formula::precision_first`
        fn precision_first(&self) -> bool { true }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let n = self.n;
            let p = B::from_word(self.p, T::FRAC_BITS)?;
            let mut l = log_num::<T, B>(words::<T, B>(self.a)?, n)?;
            for x in l.iter_mut() { *x = x.mul(p)?; }
            match norm_below::<T, B>(&l, n) {
                None => identity::<T, B>(n),
                Some(q) => exp_num::<T, B>(l, n, -q),
            }
        }
    }
}

/// The compute-tier matrix logarithm for fallbacks (group maps, expression chains), accepted
/// only if its exponential is the element again (to about half the working
/// precision). The iteration returns a matrix for every input, also for an
/// element with negative real eigenvalues, which has no real logarithm; the
/// coordinates of that matrix are not a result: `Err(DomainError)`.
pub(crate) fn verified_log_compute<S: Storage, const F: u32>(g: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    use crate::fixed_point::width::WideInt;
    let l = matrix_log_compute(g)?;
    let n = g.rows();
    let back = matrix_exp_compute(&l).map_err(|_| OverflowDetected::DomainError)?;
    let diff = back.try_sub(g).map_err(|_| OverflowDetected::DomainError)?;
    // entries of g in compute units have 2F fraction bits; allow a relative
    // 2^-(F/2) of the largest entry, n terms
    let size = (0..n * n).map(|k| g.get(k / n, k % n).magnitude_bit_length()).max().unwrap_or(0).max(2 * F);
    let allow = size - F / 2 + (usize::BITS - n.leading_zeros()) + 2;
    if (0..n * n).all(|k| diff.get(k / n, k % n).magnitude_bit_length() <= allow) { Ok(l) } else { Err(OverflowDetected::DomainError) }
}

/// The compute-tier matrix square root for fallbacks, accepted only if its
/// square is the matrix again (see [`verified_log_compute`]).
pub(crate) fn verified_sqrt_compute<S: Storage, const F: u32>(a: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    use crate::fixed_point::width::WideInt;
    let x = matrix_sqrt_compute(a)?;
    let n = a.rows();
    let diff = x.try_mat_mul(&x).and_then(|sq| sq.try_sub(a)).map_err(|_| OverflowDetected::DomainError)?;
    let size = (0..n * n).map(|k| a.get(k / n, k % n).magnitude_bit_length()).max().unwrap_or(0).max(2 * F);
    let allow = size - F / 2 + (usize::BITS - n.leading_zeros()) + 2;
    if (0..n * n).all(|k| diff.get(k / n, k % n).magnitude_bit_length() <= allow) { Ok(x) } else { Err(OverflowDetected::DomainError) }
}

/// Whether every entry of `x` is within `2^slack` storage units of the entry
/// of `y` (both `n x n`).
fn entries_within<S: Storage, const F: u32>(x: &ComputeMatrix<Fixed<S, F>>, y: &ComputeMatrix<Fixed<S, F>>, n: usize, slack: u32) -> bool
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let Ok(d) = x.try_sub(y) else { return false };
    // compute units: 2^F of them to a storage unit
    (0..n * n).all(|k| crate::fixed_point::width::WideInt::magnitude_bit_length(d.get(k / n, k % n)) <= F + slack)
}

/// The slack, in bits of storage units, for a matrix that was formed from a
/// result rounded to storage: `n` terms, each off by half a unit times the
/// size of the other factor.
fn rounding_slack<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>, n: usize) -> u32
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let int_bits = (0..n * n).map(|k| crate::fixed_point::width::WideInt::magnitude_bit_length(m.get(k / n, k % n).raw()).saturating_sub(F)).max().unwrap_or(0);
    int_bits + (usize::BITS - n.leading_zeros()) + 2
}

/// The iteration's square root where the certified evaluation did not
/// decide, accepted only if its square is the matrix again (to the rounding of
/// the root). A matrix with an eigenvalue on the negative real axis has no
/// principal root; the iteration returns a matrix all the same, whose square
/// is another matrix: that is a domain error, not a result.
fn fallback_sqrt<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    let x = <Fixed<S, F> as MatrixFunctions>::sqrt(a)?;
    let n = a.rows();
    let xc = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&x);
    let square = xc.try_mat_mul(&xc).map_err(|_| OverflowDetected::DomainError)?;
    if entries_within(&square, &ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(a), n, rounding_slack(&x, n)) { Ok(x) } else { Err(OverflowDetected::DomainError) }
}

/// The iteration's logarithm where the certified evaluation did not decide,
/// accepted only if its exponential is the matrix again (see
/// [`fallback_sqrt`]).
fn fallback_log<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    let l = <Fixed<S, F> as MatrixFunctions>::log(a)?;
    let n = a.rows();
    let back = <Fixed<S, F> as MatrixFunctions>::exp(&l).map_err(|_| OverflowDetected::DomainError)?;
    let (bc, ac) = (ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&back), ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(a));
    if entries_within(&bc, &ac, n, rounding_slack(a, n)) { Ok(l) } else { Err(OverflowDetected::DomainError) }
}

/// A compute-tier matrix rounded to storage, entry by entry (checked).
fn to_storage<S: Storage, const F: u32>(m: &ComputeMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let mut out = FixedMatrix::new(m.rows(), m.cols());
    for r in 0..m.rows() {
        for c in 0..m.cols() {
            out.set(r, c, Fixed::from_raw(Fixed::<S, F>::downscale_to_storage(m.get(r, c))?));
        }
    }
    Ok(out)
}

fn sqrt_wide<S: Storage, const F: u32, M: FnMatrix<S, F>>(a: &M) -> Result<M, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let n = a.dim();
    let max_iter = 50;
    // Stop once a step is below 2^-(F + 8) relative to ||A||, compared at the
    // working precision: the iteration converges quadratically, so the error
    // left is about 2^-(2F + 16) relative, small enough to survive
    // matrix_log's 2^s unscaling. A stop at one storage unit (2^-F) left
    // 2^-2F relative, 5 units in logm at 8 fraction bits; the older
    // sqrt(quantum) stop (at the i32 splits a fixed 2^-8) left 122 units at 24.
    let bits = F + 8;

    let mut y = a.copy();
    let mut z = M::identity(n);
    for _ in 0..max_iter {
        let y_prev = y.copy();
        let z_inv = z.inverse()?;
        let y_inv = y.inverse()?;
        y = y.add(&z_inv)?.halve();
        z = z.add(&y_inv)?.halve();
        if y.sub(&y_prev)?.step_below(a, bits) {
            return Ok(y);
        }
    }
    Ok(y)
}

/// Compute-tier internal: sqrt(A) where A is already a ComputeMatrix.
/// Returns ComputeMatrix, no downscale. Used by matrix_log_compute for chaining.
/// Matrix square root at the compute tier, for the geometry layers.
pub(crate) fn matrix_sqrt_compute<T: MatrixFunctionsCompute>(a: &ComputeMatrix<T>) -> Result<ComputeMatrix<T>, OverflowDetected> {
    T::sqrt_compute(a)
}

/// Principal matrix square root, every entry correctly rounded (nearest,
/// ties toward +infinity) for the matrix as given.
///
/// A fixed number of inverse-root Denman-Beavers steps gives a rational
/// function `Z` of the matrix; `sqrt(A) = A Z (Z^2 A)^(-1/2)` then holds
/// exactly, with the last factor by a binomial series whose remainder is
/// bounded by a norm the evaluation certifies (`exact_forms::Sqrt`). It runs
/// with a carried error bound at the compute tier first and at higher
/// precision where an entry lands too close to a rounding boundary. A matrix
/// with an eigenvalue on the closed negative real axis (or zero) has no
/// principal value: `Err(DomainError)`, as for the scalar function. (Through
/// 0.7.8 the iteration returned a value for it: `sqrt(diag(-1/4, 1))` came
/// back as `diag(1/2, 1)`.) Where no precision reaches the certificate for
/// another reason (an eigenvalue within about 2^-20 of that axis), the
/// iteration on the working matrix answers, within 1 unit, and only if the
/// matrix is recovered from its result; otherwise `Err(DomainError)`.
///
/// # Errors
/// - `TierOverflow`: an entry of the result is outside the format.
///
/// # Panics
/// Panics if the matrix is not square.
pub fn matrix_sqrt<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "matrix_sqrt: matrix must be square");
    let n = a.rows();
    let raws: Vec<S> = (0..n * n).map(|i| a.get(i / n, i % n).raw()).collect();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Sqrt { a: &raws, n }) {
        Ok(v) => Ok(FixedMatrix::from_slice(n, n, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        // no principal value: an eigenvalue on the closed negative real axis, or zero
        Err(MpfErr::Domain) => Err(OverflowDetected::DomainError),
        Err(_) => fallback_sqrt(a),
    }
}

fn log_wide<S: Storage, const F: u32, M: FnMatrix<S, F>>(a: &M) -> Result<M, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let n = a.dim();
    let id = M::identity(n);
    let quarter = Fixed::<S, F>::one().div_count(4);

    // Phase 1: square roots until ||A_s - I|| < 0.25
    let mut a_s = a.copy();
    let mut s = 0u32;
    for _ in 0..30 {
        if a_s.sub(&id)?.frobenius_below(quarter) {
            break;
        }
        a_s = sqrt_wide::<S, F, M>(&a_s)?;
        s += 1;
    }
    // ... then until ||X|| < 2^-m: the 22-term series leaves ||X||^23 / 23,
    // amplified by the 2^s of the unscaling, which must stay below 2^-(F + 6):
    // 22m >= F + 6 + s. m = 2 (the rule above) at the i32 splits and Q32.32;
    // 4 on Q64.64, 7 on Q128.128, 13 on Q256.256, where ||X|| < 0.25 alone
    // left the truncation far above one unit (before 0.6.4).
    let m = ((F + 6 + s + 21) / 22).max(2);
    let mut threshold = quarter;
    for _ in 2..m { threshold = threshold.div_count(2); }
    for _ in 0..30 {
        if a_s.sub(&id)?.frobenius_below(threshold) {
            break;
        }
        a_s = sqrt_wide::<S, F, M>(&a_s)?;
        s += 1;
    }

    // Phase 2: Horner series of log(I + X):
    // X (I - X/2 (I - 2X/3 (I - 3X/4 ...)))
    let x = a_s.sub(&id)?;
    let num_terms = 22;
    let mut horner = M::identity(n);
    for k in (1..num_terms).rev() {
        let x_scaled = x.scalar_mul(M::fraction(k as i64, (k + 1) as i64))?;
        horner = id.sub(&x_scaled.mat_mul(&horner)?)?;
    }
    let mut log_approx = x.mat_mul(&horner)?;

    // Phase 3: log(A) = 2^s log(A_s)
    for _ in 0..s {
        log_approx = log_approx.add(&log_approx)?;
    }
    Ok(log_approx)
}

/// Compute-tier internal: log(A) where A is already a ComputeMatrix.
/// Returns ComputeMatrix, no downscale. Used by matrix_pow for chaining.
/// Matrix logarithm at the compute tier, for the geometry layers.
pub(crate) fn matrix_log_compute<T: MatrixFunctionsCompute>(a: &ComputeMatrix<T>) -> Result<ComputeMatrix<T>, OverflowDetected> {
    T::log_compute(a)
}

/// Principal matrix logarithm, every entry correctly rounded (nearest, ties
/// toward +infinity) for the matrix as given.
///
/// `log A = 2^j log(A^(1/2^j))` on certified square roots (see
/// [`matrix_sqrt`]), then the series of `log(I + Y)` with its remainder
/// bounded by a certified norm (`exact_forms::log_num`). A matrix
/// with an eigenvalue on the closed negative real axis (or zero) has no
/// principal value: `Err(DomainError)`, as for the scalar function. (Through
/// 0.7.8 the iteration returned a value for it: `sqrt(diag(-1/4, 1))` came
/// back as `diag(1/2, 1)`.) Where no precision reaches the certificate for
/// another reason (an eigenvalue within about 2^-20 of that axis), the
/// iteration on the working matrix answers, within 1 unit, and only if the
/// matrix is recovered from its result; otherwise `Err(DomainError)`.
///
/// # Errors
/// - `TierOverflow`: an entry of the result is outside the format.
///
/// # Panics
/// Panics if the matrix is not square.
pub fn matrix_log<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "matrix_log: matrix must be square");
    let n = a.rows();
    let raws: Vec<S> = (0..n * n).map(|i| a.get(i / n, i % n).raw()).collect();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Log { a: &raws, n }) {
        Ok(v) => Ok(FixedMatrix::from_slice(n, n, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        // no principal value: an eigenvalue on the closed negative real axis, or zero
        Err(MpfErr::Domain) => Err(OverflowDetected::DomainError),
        Err(_) => fallback_log(a),
    }
}

/// `A^p = exp(p log A)`, every entry correctly rounded (nearest, ties toward
/// +infinity) for the matrix and exponent as given: the certified logarithm,
/// the product and the certified exponential are one evaluation with one
/// rounding. `p` of 0, 1 and -1 are the identity, `A` and
/// [`derived::inverse`](super::derived::inverse). A matrix
/// with an eigenvalue on the closed negative real axis (or zero) has no
/// principal value: `Err(DomainError)`, as for the scalar function. (Through
/// 0.7.8 the iteration returned a value for it: `sqrt(diag(-1/4, 1))` came
/// back as `diag(1/2, 1)`.) Where no precision reaches the certificate for
/// another reason (an eigenvalue within about 2^-20 of that axis), the
/// iteration on the working matrix answers, within 1 unit, and only if the
/// matrix is recovered from its result; otherwise `Err(DomainError)`.
///
/// # Panics
/// Panics if the matrix is not square.
pub fn matrix_pow<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>, p: Fixed<S, F>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions<Storage = S>,
{
    assert!(a.is_square(), "matrix_pow: matrix must be square");
    let n = a.rows();
    if p.is_zero() {
        return Ok(FixedMatrix::identity(n));
    }
    if p == Fixed::one() {
        return Ok(a.clone());
    }
    if p == -Fixed::<S, F>::one() {
        return crate::fixed_point::imperative::derived::inverse(a);
    }
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    let raws: Vec<S> = (0..n * n).map(|i| a.get(i / n, i % n).raw()).collect();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Pow { a: &raws, p: p.raw(), n }) {
        Ok(v) => Ok(FixedMatrix::from_slice(n, n, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        // no principal value: an eigenvalue on the closed negative real axis, or zero
        Err(MpfErr::Domain) => Err(OverflowDetected::DomainError),
        // the power is as trustworthy as the logarithm it is built on
        Err(_) => { fallback_log(a)?; <Fixed<S, F> as MatrixFunctions>::pow(a, p) }
    }
}
