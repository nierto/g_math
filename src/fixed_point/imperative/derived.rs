//! L1C: Derived matrix operations built on top of L1B decompositions.
//!
//! Norms, least-squares, SPD inverse, condition number, pseudoinverse, rank, nullspace.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::FixedVector;
use super::FixedMatrix;
use super::decompose::{lu_decompose, qr_decompose, cholesky_decompose, svd_decompose};
use super::kernels;
use crate::fixed_point::fixed_num::{Fixed, FixedNum};
use crate::fixed_point::width::{Storage, WideInt};
use crate::fixed_point::core_types::errors::OverflowDetected;

// ============================================================================
// Matrix norms
// ============================================================================

/// Frobenius norm: ||A||_F = sqrt(sum of squares of all entries).
///
/// Uses compute-tier accumulation for the sum of squares.
pub fn frobenius_norm<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let data = a.data_slice();
    let raw: Vec<S> = data.iter().map(|fp| fp.raw()).collect();
    // sum and root at the compute tier, one rounding
    Fixed::from_raw(kernels::sqrt_dot::<Fixed<S, F>>(&raw, &raw).expect("frobenius_norm exceeds storage"))
}

/// 1-norm: max absolute column sum, accumulated at compute tier.
pub fn norm_1<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let ones: Vec<S> = vec![Fixed::one().raw(); a.rows()];
    let mut max_sum = Fixed::ZERO;
    for j in 0..a.cols() {
        let abs_col: Vec<S> = (0..a.rows()).map(|i| a.get(i, j).abs().raw()).collect();
        let col_sum = Fixed::from_raw(kernels::dot_raw::<Fixed<S, F>>(&abs_col, &ones));
        if col_sum > max_sum {
            max_sum = col_sum;
        }
    }
    max_sum
}

/// Infinity-norm: max absolute row sum, accumulated at compute tier.
pub fn norm_inf<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let ones: Vec<S> = vec![Fixed::one().raw(); a.cols()];
    let mut max_sum = Fixed::ZERO;
    for i in 0..a.rows() {
        let abs_row: Vec<S> = (0..a.cols()).map(|j| a.get(i, j).abs().raw()).collect();
        let row_sum = Fixed::from_raw(kernels::dot_raw::<Fixed<S, F>>(&abs_row, &ones));
        if row_sum > max_sum {
            max_sum = row_sum;
        }
    }
    max_sum
}

// ============================================================================
// Least squares
// ============================================================================

/// Least-squares solve: min ||Ax - b||_2, every component correctly rounded
/// (nearest, ties toward +infinity) for the system as given, through the
/// normal equations in the exact tree evaluation. A rank-deficient system
/// (dependent columns: no unique minimiser) is `Err(DivisionByZero)`, like
/// [`solve`] on a singular matrix.
///
/// Works for m >= n (overdetermined or square systems).
pub fn least_squares<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>, b: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    // The minimiser solves the normal equations (A^T A) x = A^T b, which are
    // rational in the entries: one exact evaluation, every component rounded
    // once. A non-deciding system goes to the QR form below.
    let (m, n) = (a.rows(), a.cols());
    if m >= n && n > 0 && b.len() == m {
        use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
        let aw: Vec<S> = (0..m * n).map(|k| a.get(k / n, k % n).raw()).collect();
        let bw: Vec<S> = b.as_slice().iter().map(|v| v.raw()).collect();
        match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::LeastSquares { a: &aw, b: &bw, m, n }) {
            Ok(v) => return Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
            Err(MpfErr::Overflow) => return Err(OverflowDetected::TierOverflow),
            // A^T A proven singular: the columns are dependent and there is no
            // unique minimiser (the QR form returned whatever its rounding left)
            Err(MpfErr::Domain) => return Err(OverflowDetected::DivisionByZero),
            Err(_) => {}
        }
    }
    let qr = qr_decompose(a)?;
    qr.solve(b)
}

// ============================================================================
// SPD inverse
// ============================================================================

/// Inverse of a symmetric positive-definite matrix, correctly rounded:
/// [`inverse`] after a Cholesky factorisation has shown the matrix positive
/// definite (its error otherwise). (Through 0.7.8: columns solved against the
/// storage Cholesky factors, not correctly rounded.)
pub fn inverse_spd<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    // the factorisation decides that the matrix is positive definite (its
    // error otherwise); the inverse is the correctly rounded one of `inverse`
    cholesky_decompose(a)?;
    inverse(a)
}

// ============================================================================
// Condition number estimate (1-norm based, no SVD required)
// ============================================================================

/// 1-norm condition number `kappa_1(A) = ||A||_1 * ||A^-1||_1`, correctly
/// rounded (nearest, ties toward +infinity) for the matrix as given.
///
/// The value is evaluated with a carried error bound (elimination, column
/// sums, product) at the compute tier first and, where that lands too close
/// to a rounding boundary, at growing precision up to about 4,000 bits; a
/// well-conditioned matrix is decided at the first stage, an ill-conditioned
/// one costs more. (Through 0.7.8 the inverse was rounded to the compute tier
/// first: about 3 results in 100 were not the nearest value, 8 units off at
/// Q30.2.)
///
/// # Errors
/// - `DivisionByZero`: the matrix is singular.
/// - `TierOverflow`: the condition number is outside the format.
/// - `PrecisionLimit`: the last stage could not decide (not observed).
pub fn condition_number_1<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "condition_number_1: matrix must be square");
    // (No compute-tier factorisation first: on a coarse format it reported
    // matrices as singular that are not; the exact stage sees a singular
    // matrix as a column of exact zeros.)
    let n = a.rows();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Cond1 { a: &square_raws(a), n }) {
        Ok(v) => Ok(Fixed::from_raw(v[0])),
        Err(MpfErr::Domain) => Err(OverflowDetected::DivisionByZero),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        Err(_) => Err(OverflowDetected::PrecisionLimit),
    }
}

/// Formulas for the exact tree evaluation (`fixed_point::exact`).
pub(crate) mod exact_forms {
    #[cfg(not(feature = "std"))]
    use crate::alloc_prelude::*;
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    use crate::fixed_point::exact::{Formula, Num};
    use crate::fixed_point::fixed_num::FixedNum;

    type R<X> = Result<X, MpfErr>;

    /// `max(a, b) = (a + b + |a - b|) / 2`: sound where the sign of `a - b` is
    /// not certain (a comparison would not be).
    fn max<T: FixedNum, B: Num<T>>(a: B, b: B) -> R<B> {
        Ok(a.add(b)?.add(a.sub(b)?.abs())?.half())
    }

    /// The largest column sum of magnitudes of an `n x n` matrix, row-major.
    fn norm_1<T: FixedNum, B: Num<T>>(m: &[B], n: usize) -> R<B> {
        let mut best = B::int(0)?;
        for j in 0..n {
            let mut sum = B::int(0)?;
            for i in 0..n { sum = sum.add(m[i * n + j].abs())?; }
            best = max::<T, B>(best, sum)?;
        }
        Ok(best)
    }

    /// The row of a pivot for column `c` among rows `from..n` of the `n`-row
    /// matrix `m` of width `w`: an entry whose sign is certain (so it is not
    /// zero), the largest of those that can be compared. A column with none is
    /// `Domain` when every entry is exactly zero and `Undecided` otherwise.
    pub(crate) fn pivot_row<T: FixedNum, B: Num<T>>(m: &[B], n: usize, w: usize, c: usize, from: usize) -> R<usize> {
        let mut pivot: Option<usize> = None;
        let mut all_zero = true;
        for r in from..n {
            let x = m[r * w + c];
            if !x.is_exact_zero() { all_zero = false; }
            if !x.sign_certain() || x.is_exact_zero() { continue; }
            pivot = Some(match pivot {
                None => r,
                Some(p) => {
                    let d = x.abs().sub(m[p * w + c].abs())?;
                    if d.sign_certain() && !d.is_negative() { r } else { p }
                }
            });
        }
        pivot.ok_or(if all_zero { MpfErr::Domain } else { MpfErr::Undecided })
    }

    /// `X` with `A X = R` for an `n x n` matrix `a` and `k` right-hand
    /// columns `rhs` (both row-major), returned row-major `n x k`.
    ///
    /// A backend with exact arithmetic runs fraction-free (Bareiss-Jordan)
    /// elimination: every intermediate is a minor of `[A | R]`, the diagonal
    /// ends as the determinant, and each unknown is one quotient, exact when
    /// the unknown is a binary fraction, so a solution on a rounding boundary
    /// is decided. The compute tier runs ordinary Gauss-Jordan elimination,
    /// whose intermediates stay of the size of the solution.
    pub(crate) fn solve<T: FixedNum, B: Num<T>>(a: &[B], rhs: &[B], n: usize, k: usize) -> R<Vec<B>> {
        let w = n + k;
        let mut m: Vec<B> = Vec::with_capacity(n * w);
        for i in 0..n {
            m.extend_from_slice(&a[i * n..(i + 1) * n]);
            m.extend_from_slice(&rhs[i * k..(i + 1) * k]);
        }
        let mut out = Vec::with_capacity(n * k);
        // fraction-free only on exact entries: on values that carry a bound
        // (a later step of a matrix function) its minors multiply the bounds
        // up, and nothing is decided until several precisions later
        if B::exact_arithmetic() && m.iter().all(|x| x.is_exact()) {
            let mut prev = B::int(1)?;
            for c in 0..n {
                let p = pivot_row::<T, B>(&m, n, w, c, c)?;
                if p != c {
                    for j in 0..w { m.swap(c * w + j, p * w + j); }
                }
                let pc = m[c * w + c];
                for r in 0..n {
                    if r == c { continue; }
                    let f = m[r * w + c];
                    for j in 0..w {
                        if j == c { continue; }
                        m[r * w + j] = m[r * w + j].mul(pc)?.sub(f.mul(m[c * w + j])?)?.div(prev)?;
                    }
                    m[r * w + c] = B::int(0)?;
                }
                prev = pc;
            }
            for i in 0..n {
                for j in 0..k { out.push(m[i * w + n + j].div(m[i * w + i])?); }
            }
        } else {
            let one = B::int(1)?;
            for c in 0..n {
                let p = pivot_row::<T, B>(&m, n, w, c, c)?;
                if p != c {
                    for j in 0..w { m.swap(c * w + j, p * w + j); }
                }
                let inv = one.div(m[c * w + c])?;
                for j in 0..w { m[c * w + j] = m[c * w + j].mul(inv)?; }
                for r in 0..n {
                    if r == c { continue; }
                    let f = m[r * w + c];
                    if f.is_exact_zero() { continue; }
                    for j in 0..w { m[r * w + j] = m[r * w + j].sub(f.mul(m[c * w + j])?)?; }
                }
            }
            for i in 0..n { out.extend_from_slice(&m[i * w + n..(i + 1) * w]); }
        }
        Ok(out)
    }

    fn identity<T: FixedNum, B: Num<T>>(n: usize) -> R<Vec<B>> {
        let (zero, one) = (B::int(0)?, B::int(1)?);
        Ok((0..n * n).map(|i| if i / n == i % n { one } else { zero }).collect())
    }

    pub(crate) fn words<T: FixedNum, B: Num<T>>(raws: &[T::Storage]) -> R<Vec<B>> {
        raws.iter().map(|&x| B::from_word(x, T::FRAC_BITS)).collect()
    }

    /// The least-squares solution: `x` with `(A^T A) x = A^T b` for an `m x n`
    /// matrix, row-major.
    pub(super) struct LeastSquares<'a, S> { pub a: &'a [S], pub b: &'a [S], pub m: usize, pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for LeastSquares<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let (m, n) = (self.m, self.n);
            let (a, b) = (words::<T, B>(self.a)?, words::<T, B>(self.b)?);
            // the columns of A as rows
            let cols: Vec<Vec<B>> = (0..n).map(|j| (0..m).map(|i| a[i * n + j]).collect()).collect();
            let mut normal = Vec::with_capacity(n * n);
            for i in 0..n { for j in 0..n { normal.push(B::dot(&cols[i], &cols[j])?); } }
            let rhs: Vec<B> = cols.iter().map(|c| B::dot(c, &b)).collect::<R<_>>()?;
            solve::<T, B>(&normal, &rhs, n, 1)
        }
    }

    /// The pseudoinverse of a full-rank `m x n` matrix (row-major), `n x m`
    /// row-major: `(A^T A)^-1 A^T` for `m >= n`, `A^T (A A^T)^-1` otherwise.
    pub(super) struct Pinv<'a, S> { pub a: &'a [S], pub m: usize, pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Pinv<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let (m, n) = (self.m, self.n);
            let a = words::<T, B>(self.a)?;
            let at: Vec<B> = (0..n * m).map(|k| a[(k % m) * n + k / m]).collect(); // n x m
            let rows = |x: &[B], r: usize, c: usize| -> Vec<Vec<B>> { (0..r).map(|i| x[i * c..(i + 1) * c].to_vec()).collect() };
            if m >= n {
                let cols = rows(&at, n, m); // the columns of A
                let mut gram = Vec::with_capacity(n * n);
                for i in 0..n { for j in 0..n { gram.push(B::dot(&cols[i], &cols[j])?); } }
                solve::<T, B>(&gram, &at, n, m)
            } else {
                let ar = rows(&a, m, n); // the rows of A
                let mut gram = Vec::with_capacity(m * m);
                for i in 0..m { for j in 0..m { gram.push(B::dot(&ar[i], &ar[j])?); } }
                let x = solve::<T, B>(&gram, &a, m, n)?; // m x n
                Ok((0..n * m).map(|k| x[(k % m) * n + k / m]).collect())
            }
        }
    }

    /// `x` with `A x = b`.
    pub(super) struct Solve<'a, S> { pub a: &'a [S], pub b: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Solve<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            solve::<T, B>(&words::<T, B>(self.a)?, &words::<T, B>(self.b)?, self.n, 1)
        }
    }

    /// `A^-1`, row-major.
    pub(super) struct Inverse<'a, S> { pub a: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Inverse<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            solve::<T, B>(&words::<T, B>(self.a)?, &identity::<T, B>(self.n)?, self.n, self.n)
        }
    }

    /// The determinant by fraction-free (Bareiss) elimination: every entry of
    /// step k is a minor of the matrix, `(m_ij m_kk - m_ik m_kj) / m_(k-1)(k-1)`
    /// with an exact quotient, so a backend that computes exactly stays exact
    /// and a zero pivot column is seen as such.
    pub(super) struct Det<'a, S> { pub a: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Det<'a, T::Storage> {
        // (order 8 measured; order 4 is decided at the compute tier from 16 fraction bits)
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() || (crate::fixed_point::exact::narrow_word::<T>() && self.n >= 8) }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let n = self.n;
            if n == 0 { return Ok(vec![B::int(1)?]); }
            let mut m: Vec<B> = self.a.iter().map(|&x| B::from_word(x, T::FRAC_BITS)).collect::<R<_>>()?;
            let mut prev = B::int(1)?;
            let mut negate = false;
            for k in 0..n - 1 {
                // a pivot that is certainly not zero; none: zero when the whole
                // column is exactly zero, undecided otherwise
                let mut pivot = None;
                let mut all_zero = true;
                for r in k..n {
                    let x = m[r * n + k];
                    if !x.is_exact_zero() { all_zero = false; }
                    if x.sign_certain() && !x.is_exact_zero() { pivot = Some(r); break; }
                }
                let Some(p) = pivot else { return if all_zero { Ok(vec![B::int(0)?]) } else { Err(MpfErr::Undecided) } };
                if p != k {
                    for j in 0..n { m.swap(k * n + j, p * n + j); }
                    negate = !negate;
                }
                let pk = m[k * n + k];
                for i in k + 1..n {
                    let f = m[i * n + k];
                    for j in k + 1..n {
                        m[i * n + j] = m[i * n + j].mul(pk)?.sub(f.mul(m[k * n + j])?)?.div(prev)?;
                    }
                }
                prev = pk;
            }
            let det = m[n * n - 1];
            Ok(vec![if negate { det.neg() } else { det }])
        }
    }

    /// `||A||_1 * ||A^-1||_1`.
    pub(super) struct Cond1<'a, S> { pub a: &'a [S], pub n: usize }
    impl<'a, T: FixedNum> Formula<T> for Cond1<'a, T::Storage> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<T>() || (crate::fixed_point::exact::narrow_word::<T>() && self.n >= 8) }
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let a = words::<T, B>(self.a)?;
            let inv = solve::<T, B>(&a, &identity::<T, B>(self.n)?, self.n, self.n)?;
            Ok(vec![norm_1::<T, B>(&a, self.n)?.mul(norm_1::<T, B>(&inv, self.n)?)?])
        }
    }
}

// ============================================================================
// Solve variants (convenience wrappers)
// ============================================================================

/// The matrix entries of a square matrix, row-major, as raw words.
fn square_raws<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Vec<S>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let n = a.rows();
    (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| a.get(i, j).raw()).collect()
}

/// Solve `A x = b`, every component correctly rounded (nearest, ties toward
/// +infinity) for the system as given.
///
/// The solution is evaluated with a carried error bound at the compute tier
/// and, where a component lands too close to a rounding boundary, at growing
/// precision (fraction-free elimination there, which is exact for a solution
/// of binary fractions). A well-conditioned system is decided at the first
/// stage; an ill-conditioned one, and the 32-bit formats beyond about 8
/// unknowns, cost more. Measured against `LUDecomposition::solve`: 1 to 3
/// times on well-conditioned systems (11 times at 32 unknowns on Q16.16), 5
/// to 20 times on Hilbert matrices.
/// [`LUDecomposition::solve`](super::decompose::LUDecomposition::solve) keeps
/// the factorisation's result (within a unit on well-conditioned systems, an
/// error growing with the condition number) for callers that need the speed.
/// (Through 0.7.8 this function returned that result.)
///
/// Where the exact stage cannot decide (a solution on a rounding boundary
/// whose minors exceed about 4,000 bits) the factorisation's result is
/// returned.
///
/// # Errors
/// - `DivisionByZero`: the matrix is singular.
/// - `TierOverflow`: a component is outside the format.
pub fn solve<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>, b: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "solve: matrix must be square");
    assert_eq!(a.rows(), b.len(), "solve: dimension mismatch");
    let rhs: Vec<S> = b.as_slice().iter().map(|v| v.raw()).collect();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Solve { a: &square_raws(a), b: &rhs, n: a.rows() }) {
        Ok(v) => Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
        Err(MpfErr::Domain) => Err(OverflowDetected::DivisionByZero),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        Err(_) => lu_decompose(a)?.solve(b),
    }
}

/// Solve `A x = b` for a symmetric positive-definite matrix, correctly
/// rounded: [`solve`] after a Cholesky factorisation has shown the matrix
/// positive definite (its error otherwise).
pub fn solve_spd<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>, b: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    // the factorisation decides that the matrix is positive definite (its
    // error otherwise); the solution is the correctly rounded one of `solve`
    cholesky_decompose(a)?;
    solve(a, b)
}

/// Determinant, correctly rounded (nearest, ties toward +infinity) for the
/// matrix as given.
///
/// Fraction-free elimination evaluated with a carried error bound at the
/// compute tier and, where that does not decide the rounding, exactly at
/// growing precision: the entries are binary fractions, so the determinant
/// is one too and the exact stage finds it without error, a tie and the zero
/// of a singular matrix included. (Through 0.7.8 the determinant was the
/// product of the pivots of a compute-tier factorisation, within a unit on
/// well-conditioned matrices, and `Err(DivisionByZero)` for a singular one.)
///
/// The exact stage holds about 4,000 bits. A matrix whose minors need more
/// (roughly `n * W` bits for an `n x n` matrix on a `W`-bit word) and whose
/// determinant then lies on a rounding boundary falls back to the
/// factorisation's value.
///
/// `Err(TierOverflow)` where the determinant leaves the format.
pub fn determinant<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "determinant: matrix must be square");
    let n = a.rows();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Det { a: &square_raws(a), n }) {
        Ok(v) => Ok(Fixed::from_raw(v[0])),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        Err(_) => match lu_decompose(a) {
            Ok(lu) => lu.try_determinant(),
            Err(OverflowDetected::DivisionByZero) => Ok(Fixed::ZERO),
            Err(e) => Err(e),
        },
    }
}

/// Matrix inverse, every entry correctly rounded (nearest, ties toward
/// +infinity) for the matrix as given.
///
/// Evaluated like [`solve`] with the identity on the right: a carried error
/// bound at the compute tier, growing precision where an entry lands too
/// close to a rounding boundary. The cost and the fallback are those of
/// `solve`; [`LUDecomposition::inverse`](super::decompose::LUDecomposition::inverse)
/// keeps the factorisation's result. (Through 0.7.8 this function returned
/// that result: at Q30.2 it was up to 73 units off on 9 x 9 matrices.)
///
/// # Errors
/// - `DivisionByZero`: the matrix is singular.
/// - `TierOverflow`: an entry is outside the format.
pub fn inverse<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    assert!(a.is_square(), "inverse: matrix must be square");
    let n = a.rows();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Inverse { a: &square_raws(a), n }) {
        Ok(v) => Ok(FixedMatrix::from_slice(n, n, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>())),
        Err(MpfErr::Domain) => Err(OverflowDetected::DivisionByZero),
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        Err(_) => lu_decompose(a)?.inverse(),
    }
}

// ============================================================================
// SVD-based operations
// ============================================================================

/// Default singular value threshold factor.
///
/// Singular values σ_i with σ_i < threshold * σ_max are treated as zero.
/// The threshold is `max(m, n) * quantum_relative`, where quantum_relative
/// is approximately the storage tier quantum relative to σ_max, and never
/// more than `σ_max / 2`.
///
/// For manual control, use `pseudoinverse_with_threshold`.
fn default_sv_threshold<S: Storage, const F: u32>(sigma: &FixedVector<Fixed<S, F>>, m: usize, n: usize) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    if sigma.len() == 0 {
        return Fixed::one();
    }
    let sigma_max = sigma[0]; // already sorted descending
    if sigma_max.is_zero() {
        return Fixed::one();
    }
    // threshold ≈ max(m,n) * σ_max * ε, where ε ≈ 2^(-FRAC_BITS/2)
    // Using convergence_threshold gives us σ_max >> (FRAC_BITS/2), then multiply by max(m,n)
    // The relative factor max(m, n) * ε reaches 1 on coarse formats (4 * 2^-1
    // at two fraction bits), which put the threshold above σ_max itself: every
    // matrix then had rank 0. A relative threshold means something only below
    // 1, so it is held to 1/2: the largest singular value always counts.
    let half_max = Fixed::<S, F>::from_raw(sigma_max.raw().shr_bits(1));
    let base = kernels::convergence_threshold(sigma_max);
    // (base <= σ_max / 2^(F/2) and the count is a dimension: where the product
    // could leave the format it is above σ_max / 2 anyway)
    let count = m.max(n);
    // The absolute floor stays: a singular value of one quantum is noise
    // (`convergence_threshold` is at least one quantum).
    let floor = Fixed::<S, F>::from_raw(S::one());
    let held = |t: Fixed<S, F>| if t > floor { t } else { floor };
    if base.raw() > half_max.raw() || (count as u128) > (1u128 << 20) { return held(half_max); }
    let scaled = Fixed::<S, F>::compute_mul_div_int(Fixed::<S, F>::upscale_to_compute(base.raw()), count as i64, 1)
        .ok()
        .and_then(|c| Fixed::<S, F>::downscale_to_storage(c).ok())
        .map(Fixed::<S, F>::from_raw);
    match scaled {
        Some(t) if t < half_max => t,
        _ => held(half_max),
    }
}

/// The pseudoinverse where the singular values say the matrix has full rank
/// (`kept == min(m, n)`): it is then rational in the entries,
/// `(A^T A)^-1 A^T` or `A^T (A A^T)^-1`, and goes through the exact tree
/// evaluation, every entry rounded once. `None` for a rank-deficient matrix
/// or where the evaluation does not decide (the SVD sum answers).
fn full_rank_pseudoinverse<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>, kept: usize) -> Option<Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    let (m, n) = (a.rows(), a.cols());
    if m == 0 || n == 0 || kept != m.min(n) { return None; }
    let aw: Vec<S> = (0..m * n).map(|k| a.get(k / n, k % n).raw()).collect();
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&exact_forms::Pinv { a: &aw, m, n }) {
        Ok(v) => Some(Ok(FixedMatrix::from_slice(n, m, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>()))),
        Err(MpfErr::Overflow) => Some(Err(OverflowDetected::TierOverflow)),
        Err(_) => None,
    }
}

/// Moore-Penrose pseudoinverse: A⁺ = V Σ⁺ Uᵀ.
///
/// Singular values below the default threshold (based on matrix dimensions
/// and storage precision) are treated as zero.
///
/// Works for any m×n matrix, not just square or full-rank. Where the
/// singular values above the threshold number `min(m, n)` (full rank), the
/// result is correctly rounded: `(AᵀA)⁻¹Aᵀ` or `Aᵀ(AAᵀ)⁻¹` through the exact
/// tree evaluation. Otherwise each entry `sum_i V[r,i] U[c,i] / σ_i` is summed
/// at the compute tier from the SVD factors and rounded once; the SVD's own
/// error is not reduced.
pub fn pseudoinverse<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    // where the SVD does not converge, a matrix of exact full rank still has
    // its rational pseudoinverse (the SVD's error otherwise)
    let svd = match svd_decompose(a) {
        Ok(svd) => svd,
        // (only a value is taken from it: without singular values the rank is
        // not known, so an inverse that leaves the format is not an overflow)
        Err(e) => return match full_rank_pseudoinverse(a, a.rows().min(a.cols())) { Some(Ok(x)) => Ok(x), _ => Err(e) },
    };
    let (m, n) = (a.rows(), a.cols());
    let k = svd.sigma.len();
    let thresh = default_sv_threshold(&svd.sigma, m, n);

    // A⁺ = V Σ⁺ Uᵀ = Vᵀᵀ Σ⁺ Uᵀ
    // Σ⁺ is n×m diagonal with 1/σ_i for non-negligible σ_i
    // (sorted descending: the kept values are a prefix)
    let kept = (0..k).take_while(|&i| svd.sigma[i] > thresh).count();
    if let Some(exact) = full_rank_pseudoinverse(a, kept) { return exact; }
    pseudoinverse_sum(&svd.u, &svd.sigma, &svd.vt, kept, n, m)
}

/// `A⁺[r][c] = sum_{i < kept} V[r,i] U[c,i] / σ_i` with one rounding per
/// entry: `V[r,i] / σ_i` at the compute tier (nearest), each product with
/// `U[c,i]` exact above it, the sum exact, narrowed to storage once. Before
/// 0.6.4 `1/σ_i` was rounded to storage, both products rounded, and the sum
/// kept in storage. `Err(TierOverflow)` if an entry leaves storage.
fn pseudoinverse_sum<S: Storage, const F: u32>(
    u: &FixedMatrix<Fixed<S, F>>,
    sigma: &FixedVector<Fixed<S, F>>,
    vt: &FixedMatrix<Fixed<S, F>>,
    kept: usize,
    n: usize,
    m: usize,
) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let one = Fixed::<S, F>::make_compute_int(1);
    // V[r,i] / σ_i at the compute tier: (v at 4F) / (σ at 2F)
    let mut scaled = Vec::with_capacity(kept * n);
    for i in 0..kept {
        let s = Fixed::<S, F>::upscale_to_compute(sigma[i].raw());
        for r in 0..n {
            scaled.push(kernels::divide_to_compute_nearest::<Fixed<S, F>>(S::widen_product(Fixed::<S, F>::upscale_to_compute(vt.get(i, r).raw()), one), s)?);
        }
    }
    let mut result = FixedMatrix::<Fixed<S, F>>::new(n, m);
    for r in 0..n {
        for c in 0..m {
            let mut sum = kernels::Orient::<Fixed<S, F>>::zero();
            for i in 0..kept {
                // (V[r,i] / σ_i) at 2F times U[c,i] at F: exact at 3F
                sum = sum.add_exact(S::widen_product(scaled[i * n + r], u.get(c, i).raw().widen()))?;
            }
            result.set(r, c, Fixed::from_raw(kernels::narrow_triple_nearest::<Fixed<S, F>>(sum)?));
        }
    }
    Ok(result)
}

/// Pseudoinverse with a user-specified threshold.
///
/// Singular values σ_i with σ_i < threshold are treated as zero. Each entry
/// is summed at the compute tier and rounded once, as in [`pseudoinverse`].
pub fn pseudoinverse_with_threshold<S: Storage, const F: u32>(
    a: &FixedMatrix<Fixed<S, F>>,
    threshold: Fixed<S, F>,
) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    // where the SVD does not converge, a matrix of exact full rank still has
    // its rational pseudoinverse (the SVD's error otherwise)
    let svd = match svd_decompose(a) {
        Ok(svd) => svd,
        // (only a value is taken from it: without singular values the rank is
        // not known, so an inverse that leaves the format is not an overflow)
        Err(e) => return match full_rank_pseudoinverse(a, a.rows().min(a.cols())) { Some(Ok(x)) => Ok(x), _ => Err(e) },
    };
    let (m, n) = (a.rows(), a.cols());
    let k = svd.sigma.len();

    let kept = (0..k).take_while(|&i| svd.sigma[i] > threshold).count();
    if let Some(exact) = full_rank_pseudoinverse(a, kept) { return exact; }
    pseudoinverse_sum(&svd.u, &svd.sigma, &svd.vt, kept, n, m)
}

/// Numerical rank: count of singular values above threshold.
///
/// Uses the default threshold (based on matrix dimensions and precision).
pub fn rank<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<usize, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let svd = svd_decompose(a)?;
    let thresh = default_sv_threshold(&svd.sigma, a.rows(), a.cols());
    let mut r = 0;
    for i in 0..svd.sigma.len() {
        if svd.sigma[i] > thresh {
            r += 1;
        } else {
            break; // sorted descending
        }
    }
    Ok(r)
}

/// 2-norm condition number: κ₂(A) = σ_max / σ_min.
///
/// Returns `Err(DivisionByZero)` if the matrix is rank-deficient
/// (smallest singular value is zero or below threshold).
pub fn condition_number_2<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let svd = svd_decompose(a)?;
    let k = svd.sigma.len();
    if k == 0 {
        return Err(OverflowDetected::DivisionByZero);
    }
    let sigma_max = svd.sigma[0];
    let sigma_min = svd.sigma[k - 1];
    if sigma_min.is_zero() {
        return Err(OverflowDetected::DivisionByZero);
    }
    // a ratio beyond the format is an overflow, not a panic
    sigma_max.try_div(sigma_min)
}

/// Nullspace basis: columns of V corresponding to near-zero singular values.
///
/// Returns an n×k matrix whose columns span the nullspace, where k = n - rank.
/// Uses the default threshold for determining which singular values are "zero".
pub fn nullspace<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let svd = svd_decompose(a)?;
    let n = a.cols();
    let thresh = default_sv_threshold(&svd.sigma, a.rows(), n);

    // Find rank
    let mut r = 0;
    for i in 0..svd.sigma.len() {
        if svd.sigma[i] > thresh {
            r += 1;
        } else {
            break;
        }
    }

    let null_dim = n - r;
    if null_dim == 0 {
        return Ok(FixedMatrix::<Fixed<S, F>>::new(n, 0));
    }

    // Nullspace columns are V[:,r..n] = rows r..n of Vᵀ, transposed
    let mut basis = FixedMatrix::<Fixed<S, F>>::new(n, null_dim);
    for j in 0..null_dim {
        for i in 0..n {
            basis.set(i, j, svd.vt.get(r + j, i)); // V[i, r+j] = Vᵀ[r+j, i]
        }
    }

    Ok(basis)
}
