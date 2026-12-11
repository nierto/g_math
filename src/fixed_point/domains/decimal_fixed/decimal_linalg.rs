//! Direct imperative linear algebra over [`DecimalFixed<D>`](super::DecimalFixed):
//! [`DecimalVector<D>`] and [`DecimalMatrix<D>`].
//!
//! All inner products (`dot`, `mul_vector`, `mat_mul`) accumulate exact signed
//! 256-bit products in `D256` at scale `10^(2D)` and perform **one single
//! rounding** back to `DecimalFixed<D>` under the chosen [`DecimalRounding`]
//! mode (`HalfEven` by default, or `HalfUp`). Euclidean vector `length`
//! computes the exact integer square root of the 256-bit sum of squares,
//! returning the proven correctly rounded norm with zero intermediate rounding.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use core::ops::{Add, Index, IndexMut, Neg, Sub};

use super::d256::{divmod_d256_by_d256, mul_i128_to_d256, negate_d256, D256};
use super::decimal_fixed::{round_d256, DecimalFixed, DecimalRounding};
use crate::fixed_point::core_types::errors::OverflowDetected;

#[inline]
fn checked_add_d256(a: D256, b: D256) -> Option<D256> {
    let sum = a + b;
    if a.is_negative() == b.is_negative() && sum.is_negative() != a.is_negative() {
        None
    } else {
        Some(sum)
    }
}

#[inline]
fn d256_bit_length(v: D256) -> u32 {
    for i in (0..4).rev() {
        if v.words[i] != 0 {
            return (i as u32) * 64 + (64 - v.words[i].leading_zeros());
        }
    }
    0
}

#[inline]
fn d256_shl1_pow(bits: u32) -> D256 {
    let mut words = [0u64; 4];
    words[(bits / 64) as usize] = 1u64 << (bits % 64);
    D256::from_words(words)
}

#[inline]
fn d256_shr1(v: D256) -> D256 {
    let mut w = [0u64; 4];
    w[0] = (v.words[0] >> 1) | (v.words[1] << 63);
    w[1] = (v.words[1] >> 1) | (v.words[2] << 63);
    w[2] = (v.words[2] >> 1) | (v.words[3] << 63);
    w[3] = v.words[3] >> 1;
    D256::from_words(w)
}

/// Exact floor integer square root of a non-negative `D256`.
fn isqrt_d256(n: D256) -> D256 {
    debug_assert!(!n.is_negative());
    if n.is_zero() {
        return D256::zero();
    }
    let bits = d256_bit_length(n);
    let mut k = d256_shl1_pow((bits + 1) / 2);
    loop {
        let q = divmod_d256_by_d256(n, k).0;
        let next = d256_shr1(k + q);
        if next >= k {
            return k;
        }
        k = next;
    }
}

/// Exact 256-bit dot product of two `DecimalFixed<D>` slices, rounded once
/// under `mode`.
fn dot_slices_d256<const D: u8>(
    a: &[DecimalFixed<D>],
    b: &[DecimalFixed<D>],
    mode: DecimalRounding,
) -> Result<DecimalFixed<D>, OverflowDetected> {
    assert_eq!(a.len(), b.len(), "DecimalVector::dot: dimension mismatch");
    let mut acc = D256::zero();
    for (&x, &y) in a.iter().zip(b.iter()) {
        let prod = mul_i128_to_d256(x.raw_value(), y.raw_value());
        acc = checked_add_d256(acc, prod).ok_or(OverflowDetected::TierOverflow)?;
    }
    if acc.is_zero() {
        return Ok(DecimalFixed::ZERO);
    }
    let neg = acc.is_negative();
    let mag = if neg { negate_d256(acc) } else { acc };
    // If acc == D256::MIN, negate_d256 wraps back to negative -> overflow
    if mag.is_negative() {
        return Err(OverflowDetected::TierOverflow);
    }
    let scale = D256::from_i128(DecimalFixed::<D>::SCALE);
    let raw = round_d256(mag, scale, neg, mode)?;
    Ok(DecimalFixed::from_raw(raw))
}

/// The exact sum of scaled values: accumulated at 256 bits, so that a partial
/// sum beyond the word does not fail a total that fits (through 0.7.8 the
/// chain of `try_add` returned `TierOverflow` for `-a - b + c` with `a + b`
/// beyond the word and the total inside it).
fn exact_sum<const D: u8>(values: impl Iterator<Item = DecimalFixed<D>>) -> Result<DecimalFixed<D>, OverflowDetected> {
    let mut acc = D256::zero();
    for v in values {
        acc = checked_add_d256(acc, D256::from_i128(v.raw_value())).ok_or(OverflowDetected::TierOverflow)?;
    }
    if acc.fits_in_i128() { Ok(DecimalFixed::from_raw(acc.as_i128())) } else { Err(OverflowDetected::TierOverflow) }
}

// ============================================================================
// DecimalVector<D>
// ============================================================================

/// Imperative vector of exact base-10 [`DecimalFixed<D>`] values.
///
/// Inner products (`dot`, `length_squared`) accumulate exact products in
/// `D256` and round once; `length` takes the exact integer square root of the
/// 256-bit sum of squares (0 ULP, proven).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DecimalVector<const D: u8> {
    data: Vec<DecimalFixed<D>>,
}

impl<const D: u8> DecimalVector<D> {
    /// Zero vector of length `dim`.
    pub fn new(dim: usize) -> Self {
        Self { data: vec![DecimalFixed::ZERO; dim] }
    }

    /// Construct from a slice.
    pub fn from_slice(values: &[DecimalFixed<D>]) -> Self {
        Self { data: values.to_vec() }
    }

    /// Construct from a `Vec` without copying.
    pub fn from_vec(data: Vec<DecimalFixed<D>>) -> Self {
        Self { data }
    }

    /// Number of components.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the vector has zero components.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Underlying slice.
    #[inline]
    pub fn as_slice(&self) -> &[DecimalFixed<D>] {
        &self.data
    }

    /// Mutable underlying slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [DecimalFixed<D>] {
        &mut self.data
    }

    /// Checked element-wise addition.
    pub fn try_add(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!(self.len(), other.len(), "DecimalVector::try_add: dimension mismatch");
        let mut out = Vec::with_capacity(self.len());
        for (&a, &b) in self.data.iter().zip(&other.data) {
            out.push(a.try_add(b)?);
        }
        Ok(Self { data: out })
    }

    /// Checked element-wise subtraction.
    pub fn try_sub(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!(self.len(), other.len(), "DecimalVector::try_sub: dimension mismatch");
        let mut out = Vec::with_capacity(self.len());
        for (&a, &b) in self.data.iter().zip(&other.data) {
            out.push(a.try_sub(b)?);
        }
        Ok(Self { data: out })
    }

    /// Checked element-wise negation.
    pub fn try_neg(&self) -> Result<Self, OverflowDetected> {
        let mut out = Vec::with_capacity(self.len());
        for &a in &self.data {
            out.push(a.try_neg()?);
        }
        Ok(Self { data: out })
    }

    /// Scale every component by `scalar` using `mode`.
    pub fn try_scale_with(&self, scalar: DecimalFixed<D>, mode: DecimalRounding) -> Result<Self, OverflowDetected> {
        let mut out = Vec::with_capacity(self.len());
        for &a in &self.data {
            out.push(a.try_mul_with(scalar, mode)?);
        }
        Ok(Self { data: out })
    }

    /// Scale every component by `scalar` (banker's rounding).
    pub fn try_scale(&self, scalar: DecimalFixed<D>) -> Result<Self, OverflowDetected> {
        self.try_scale_with(scalar, DecimalRounding::HalfEven)
    }

    /// Scale every component by `scalar`, panicking on overflow.
    pub fn scale(&self, scalar: DecimalFixed<D>) -> Self {
        self.try_scale(scalar).expect("DecimalVector::scale: overflow")
    }

    /// Exact sum of all components (no rounding; fails on overflow).
    pub fn try_sum(&self) -> Result<DecimalFixed<D>, OverflowDetected> {
        exact_sum(self.data.iter().copied())
    }

    /// Exact sum of all components, panicking on overflow.
    pub fn sum(&self) -> DecimalFixed<D> {
        self.try_sum().expect("DecimalVector::sum: overflow")
    }

    /// Exact `D256`-accumulated dot product rounded once under `mode`.
    pub fn try_dot_with(&self, other: &Self, mode: DecimalRounding) -> Result<DecimalFixed<D>, OverflowDetected> {
        dot_slices_d256(&self.data, &other.data, mode)
    }

    /// Exact `D256`-accumulated dot product rounded once (banker's rounding).
    pub fn try_dot(&self, other: &Self) -> Result<DecimalFixed<D>, OverflowDetected> {
        self.try_dot_with(other, DecimalRounding::HalfEven)
    }

    /// Exact `D256`-accumulated dot product rounded once, panicking on overflow.
    pub fn dot(&self, other: &Self) -> DecimalFixed<D> {
        self.try_dot(other).expect("DecimalVector::dot: overflow")
    }

    /// Squared Euclidean norm `self . self` (one rounding from exact 256-bit sum).
    pub fn try_length_squared(&self) -> Result<DecimalFixed<D>, OverflowDetected> {
        self.try_dot(self)
    }

    /// Squared Euclidean norm `self . self`, panicking on overflow.
    pub fn length_squared(&self) -> DecimalFixed<D> {
        self.dot(self)
    }

    /// Proven correctly rounded Euclidean norm `sqrt(sum x_i^2)` (0 ULP).
    ///
    /// Accumulates `S = sum (raw_i)^2` exactly in `D256` (already scaled by
    /// `10^(2D)`), takes `k = isqrt(S)` in exact integers, and bumps `k` when
    /// `S - k^2 > k` (ties are mathematically impossible for integer square
    /// roots).
    pub fn try_length(&self) -> Result<DecimalFixed<D>, OverflowDetected> {
        let mut acc = D256::zero();
        for &x in &self.data {
            let sq = mul_i128_to_d256(x.raw_value(), x.raw_value());
            acc = checked_add_d256(acc, sq).ok_or(OverflowDetected::TierOverflow)?;
        }
        let k = isqrt_d256(acc);
        if !k.fits_in_i128() {
            return Err(OverflowDetected::TierOverflow);
        }
        let k_i128 = k.as_i128();
        let rem = acc - mul_i128_to_d256(k_i128, k_i128);
        let raw = if rem > k {
            k_i128.checked_add(1).ok_or(OverflowDetected::TierOverflow)?
        } else {
            k_i128
        };
        Ok(DecimalFixed::from_raw(raw))
    }

    /// Proven correctly rounded Euclidean norm, panicking on overflow.
    pub fn length(&self) -> DecimalFixed<D> {
        self.try_length().expect("DecimalVector::length: overflow")
    }

    /// Apply `f` to every component.
    pub fn map(&self, f: impl Fn(DecimalFixed<D>) -> DecimalFixed<D>) -> Self {
        Self { data: self.data.iter().map(|&v| f(v)).collect() }
    }

    /// Iterator over components.
    pub fn iter(&self) -> core::slice::Iter<'_, DecimalFixed<D>> {
        self.data.iter()
    }

    /// Mutable iterator over components.
    pub fn iter_mut(&mut self) -> core::slice::IterMut<'_, DecimalFixed<D>> {
        self.data.iter_mut()
    }
}

impl<const D: u8> Index<usize> for DecimalVector<D> {
    type Output = DecimalFixed<D>;
    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        &self.data[idx]
    }
}

impl<const D: u8> IndexMut<usize> for DecimalVector<D> {
    #[inline]
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        &mut self.data[idx]
    }
}

impl<const D: u8> Add for &DecimalVector<D> {
    type Output = DecimalVector<D>;
    fn add(self, rhs: &DecimalVector<D>) -> DecimalVector<D> {
        self.try_add(rhs).expect("DecimalVector + DecimalVector: overflow")
    }
}

impl<const D: u8> Sub for &DecimalVector<D> {
    type Output = DecimalVector<D>;
    fn sub(self, rhs: &DecimalVector<D>) -> DecimalVector<D> {
        self.try_sub(rhs).expect("DecimalVector - DecimalVector: overflow")
    }
}

impl<const D: u8> Neg for &DecimalVector<D> {
    type Output = DecimalVector<D>;
    fn neg(self) -> DecimalVector<D> {
        self.try_neg().expect("-DecimalVector: overflow")
    }
}

// ============================================================================
// DecimalMatrix<D>
// ============================================================================

/// Imperative row-major matrix of exact base-10 [`DecimalFixed<D>`] values.
///
/// Matrix-vector and matrix-matrix products accumulate every dot product
/// exactly in `D256` and round once per output entry.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DecimalMatrix<const D: u8> {
    rows: usize,
    cols: usize,
    data: Vec<DecimalFixed<D>>,
}

impl<const D: u8> DecimalMatrix<D> {
    /// Zero matrix of shape `rows x cols`.
    pub fn new(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![DecimalFixed::ZERO; rows * cols] }
    }

    /// Construct from a row-major flat slice.
    pub fn from_slice(rows: usize, cols: usize, values: &[DecimalFixed<D>]) -> Self {
        assert_eq!(values.len(), rows * cols, "DecimalMatrix::from_slice: length mismatch");
        Self { rows, cols, data: values.to_vec() }
    }

    /// Construct from a generator `f(row, col)`.
    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> DecimalFixed<D>) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self { rows, cols, data }
    }

    /// `n x n` identity matrix.
    pub fn identity(n: usize) -> Self {
        Self::from_fn(n, n, |r, c| if r == c { DecimalFixed::ONE } else { DecimalFixed::ZERO })
    }

    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[inline]
    pub fn as_slice(&self) -> &[DecimalFixed<D>] {
        &self.data
    }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> DecimalFixed<D> {
        assert!(row < self.rows && col < self.cols, "DecimalMatrix::get: out of bounds");
        self.data[row * self.cols + col]
    }

    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: DecimalFixed<D>) {
        assert!(row < self.rows && col < self.cols, "DecimalMatrix::set: out of bounds");
        self.data[row * self.cols + col] = value;
    }

    /// Transpose of `self`.
    pub fn transpose(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |r, c| self.get(c, r))
    }

    /// Trace of a square matrix (exact sum of diagonal).
    pub fn try_trace(&self) -> Result<DecimalFixed<D>, OverflowDetected> {
        assert_eq!(self.rows, self.cols, "DecimalMatrix::trace: matrix is not square");
        exact_sum((0..self.rows).map(|i| self.get(i, i)))
    }

    /// Trace of a square matrix, panicking on overflow.
    pub fn trace(&self) -> DecimalFixed<D> {
        self.try_trace().expect("DecimalMatrix::trace: overflow")
    }

    /// Checked element-wise addition.
    pub fn try_add(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols), "DecimalMatrix::try_add: shape mismatch");
        let mut data = Vec::with_capacity(self.data.len());
        for (&a, &b) in self.data.iter().zip(&other.data) {
            data.push(a.try_add(b)?);
        }
        Ok(Self { rows: self.rows, cols: self.cols, data })
    }

    /// Checked element-wise subtraction.
    pub fn try_sub(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols), "DecimalMatrix::try_sub: shape mismatch");
        let mut data = Vec::with_capacity(self.data.len());
        for (&a, &b) in self.data.iter().zip(&other.data) {
            data.push(a.try_sub(b)?);
        }
        Ok(Self { rows: self.rows, cols: self.cols, data })
    }

    /// Matrix-vector product `self * v` with exact `D256` row accumulation and
    /// one rounding per entry under `mode`.
    pub fn try_mul_vector_with(
        &self,
        v: &DecimalVector<D>,
        mode: DecimalRounding,
    ) -> Result<DecimalVector<D>, OverflowDetected> {
        assert_eq!(self.cols, v.len(), "DecimalMatrix::mul_vector: dimension mismatch");
        let mut out = Vec::with_capacity(self.rows);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            out.push(dot_slices_d256(row, v.as_slice(), mode)?);
        }
        Ok(DecimalVector::from_vec(out))
    }

    /// Matrix-vector product `self * v` (banker's rounding).
    pub fn try_mul_vector(&self, v: &DecimalVector<D>) -> Result<DecimalVector<D>, OverflowDetected> {
        self.try_mul_vector_with(v, DecimalRounding::HalfEven)
    }

    /// Matrix-vector product `self * v`, panicking on overflow.
    pub fn mul_vector(&self, v: &DecimalVector<D>) -> DecimalVector<D> {
        self.try_mul_vector(v).expect("DecimalMatrix::mul_vector: overflow")
    }

    /// Matrix-matrix product `self * other` with exact `D256` inner products
    /// and one rounding per output entry under `mode`.
    pub fn try_mat_mul_with(
        &self,
        other: &Self,
        mode: DecimalRounding,
    ) -> Result<Self, OverflowDetected> {
        assert_eq!(self.cols, other.rows, "DecimalMatrix::mat_mul: dimension mismatch");
        let bt = other.transpose();
        let mut data = Vec::with_capacity(self.rows * other.cols);
        for r in 0..self.rows {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            for c in 0..other.cols {
                let col = &bt.data[c * bt.cols..(c + 1) * bt.cols];
                data.push(dot_slices_d256(row, col, mode)?);
            }
        }
        Ok(Self { rows: self.rows, cols: other.cols, data })
    }

    /// Matrix-matrix product `self * other` (banker's rounding).
    pub fn try_mat_mul(&self, other: &Self) -> Result<Self, OverflowDetected> {
        self.try_mat_mul_with(other, DecimalRounding::HalfEven)
    }

    /// Matrix-matrix product `self * other`, panicking on overflow.
    pub fn mat_mul(&self, other: &Self) -> Self {
        self.try_mat_mul(other).expect("DecimalMatrix::mat_mul: overflow")
    }
}

impl<const D: u8> Add for &DecimalMatrix<D> {
    type Output = DecimalMatrix<D>;
    fn add(self, rhs: &DecimalMatrix<D>) -> DecimalMatrix<D> {
        self.try_add(rhs).expect("DecimalMatrix + DecimalMatrix: overflow")
    }
}

impl<const D: u8> Sub for &DecimalMatrix<D> {
    type Output = DecimalMatrix<D>;
    fn sub(self, rhs: &DecimalMatrix<D>) -> DecimalMatrix<D> {
        self.try_sub(rhs).expect("DecimalMatrix - DecimalMatrix: overflow")
    }
}
