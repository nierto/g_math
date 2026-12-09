//! ComputeMatrix<Fixed<S, F>>: matrix type operating entirely at compute tier (tier N+1).
//!
//! All operations (multiply, add, LU solve) stay at compute-tier precision.
//! Only downscaled to FixedMatrix<Fixed<S, F>> via `to_fixed_matrix()` at the very end.
//! This gives 0-1 ULP for arbitrarily long matrix operation chains: the
//! same principle as FASC's BinaryCompute chain persistence for scalars.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::FixedMatrix;
use super::kernels;
use crate::fixed_point::fixed_num::{Compute, Fixed, FixedNum};
use crate::fixed_point::width::Storage;
use crate::fixed_point::core_types::errors::OverflowDetected;

// ============================================================================
// ComputeMatrix<Fixed<S, F>>
// ============================================================================

/// Row-major matrix of compute-tier values (tier N+1 precision).
///
/// Used internally by matrix functions (exp, sqrt, log) to keep all
/// intermediate operations at double width. Downscale once at the end
/// via `to_fixed_matrix()` for 0-1 ULP final precision.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct ComputeMatrix<T: FixedNum> {
    rows: usize,
    cols: usize,
    data: Vec<Compute<T>>,
}

fn compute_zero<S: Storage, const F: u32>() -> Compute<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    Fixed::<S, F>::upscale_to_compute(Fixed::ZERO.raw())
}

fn compute_one<S: Storage, const F: u32>() -> Compute<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    Fixed::<S, F>::upscale_to_compute(Fixed::one().raw())
}

impl<S: Storage, const F: u32> ComputeMatrix<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    pub fn new(rows: usize, cols: usize) -> Self {
        let z = compute_zero::<S, F>();
        Self { rows, cols, data: vec![z; rows * cols] }
    }

    pub fn from_fn(rows: usize, cols: usize, f: impl Fn(usize, usize) -> Compute<Fixed<S, F>>) -> Self {
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                data.push(f(r, c));
            }
        }
        Self { rows, cols, data }
    }

    pub fn identity(n: usize) -> Self {
        let z = compute_zero::<S, F>();
        let o = compute_one::<S, F>();
        Self::from_fn(n, n, |r, c| if r == c { o } else { z })
    }

    /// Upscale a FixedMatrix<Fixed<S, F>> to compute tier.
    pub fn from_fixed_matrix(m: &FixedMatrix<Fixed<S, F>>) -> Self {
        Self::from_fn(m.rows(), m.cols(), |r, c| Fixed::<S, F>::upscale_to_compute(m.get(r, c).raw()))
    }

    /// Downscale to FixedMatrix<Fixed<S, F>>: single rounding per element (0-1 ULP).
    pub fn to_fixed_matrix(&self) -> FixedMatrix<Fixed<S, F>> {
        FixedMatrix::<Fixed<S, F>>::from_fn(self.rows, self.cols, |r, c| {
            Fixed::from_raw(kernels::round_to_storage::<Fixed<S, F>>(self.get(r, c)))
        })
    }

    /// [`to_fixed_matrix`](Self::to_fixed_matrix) returning
    /// `Err(TierOverflow)` where an entry leaves storage.
    pub fn try_to_fixed_matrix(&self) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> {
        let mut values = Vec::with_capacity(self.data.len());
        for v in &self.data {
            values.push(Fixed::from_raw(Fixed::<S, F>::downscale_to_storage(*v)?));
        }
        Ok(FixedMatrix::<Fixed<S, F>>::from_slice(self.rows, self.cols, &values))
    }

    #[inline]
    pub fn rows(&self) -> usize { self.rows }
    #[inline]
    #[allow(dead_code)]
    pub fn cols(&self) -> usize { self.cols }

    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Compute<Fixed<S, F>> {
        self.data[row * self.cols + col]
    }

    #[inline]
    pub fn set(&mut self, row: usize, col: usize, val: Compute<Fixed<S, F>>) {
        self.data[row * self.cols + col] = val;
    }

    pub fn swap_rows(&mut self, i: usize, j: usize) {
        if i == j { return; }
        for c in 0..self.cols {
            self.data.swap(i * self.cols + c, j * self.cols + c);
        }
    }

    // ── Arithmetic ──

    pub fn add(&self, other: &Self) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c|
            Fixed::<S, F>::compute_add(self.get(r, c), other.get(r, c)))
    }

    pub fn sub(&self, other: &Self) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c|
            Fixed::<S, F>::compute_subtract(self.get(r, c), other.get(r, c)))
    }

    pub fn neg(&self) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c|
            Fixed::<S, F>::compute_negate(self.get(r, c)))
    }

    pub fn scalar_mul(&self, s: Compute<Fixed<S, F>>) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c|
            Fixed::<S, F>::compute_multiply(self.get(r, c), s))
    }

    pub fn halve(&self) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c|
            Fixed::<S, F>::compute_halve(self.get(r, c)))
    }

    /// Entry by entry through a fallible operation; the first error wins.
    fn try_map(&self, mut f: impl FnMut(usize, Compute<Fixed<S, F>>) -> Result<Compute<Fixed<S, F>>, OverflowDetected>) -> Result<Self, OverflowDetected> {
        let mut data = Vec::with_capacity(self.data.len());
        for (i, v) in self.data.iter().enumerate() {
            data.push(f(i, *v)?);
        }
        Ok(Self { rows: self.rows, cols: self.cols, data })
    }

    /// [`add`](Self::add) returning `Err(TierOverflow)` where an entry
    /// leaves the compute tier.
    pub fn try_add(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        self.try_map(|i, v| Fixed::<S, F>::compute_checked_add(v, other.data[i]))
    }

    /// [`sub`](Self::sub) returning `Err(TierOverflow)` where an entry
    /// leaves the compute tier.
    pub fn try_sub(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!((self.rows, self.cols), (other.rows, other.cols));
        self.try_map(|i, v| Fixed::<S, F>::compute_checked_subtract(v, other.data[i]))
    }

    /// [`scalar_mul`](Self::scalar_mul) returning `Err(TierOverflow)` where
    /// an entry leaves the compute tier.
    pub fn try_scalar_mul(&self, s: Compute<Fixed<S, F>>) -> Result<Self, OverflowDetected> {
        self.try_map(|_, v| Fixed::<S, F>::compute_checked_multiply(v, s))
    }

    /// [`mat_mul`](Self::mat_mul) returning `Err(TierOverflow)` where an
    /// entry leaves the compute tier.
    pub fn try_mat_mul(&self, other: &Self) -> Result<Self, OverflowDetected> {
        assert_eq!(self.cols, other.rows);
        let mut data = Vec::with_capacity(self.rows * other.cols);
        let mut neg_cols = Vec::with_capacity(other.cols);
        for c in 0..other.cols {
            let mut col = Vec::with_capacity(other.rows);
            for v in other.col_vec(c) {
                col.push(Fixed::<S, F>::compute_checked_negate(v)?);
            }
            neg_cols.push(col);
        }
        for r in 0..self.rows {
            let row: Vec<Compute<Fixed<S, F>>> = (0..self.cols).map(|m| self.get(r, m)).collect();
            for col in &neg_cols {
                data.push(kernels::exact_sub_dot_compute::<Fixed<S, F>>(compute_zero::<S, F>(), &row, col)?);
            }
        }
        Ok(Self { rows: self.rows, cols: other.cols, data })
    }

    /// Matrix multiply at compute tier: each entry one rounding of its exact
    /// sum of products (0.6.3 rounded every product first). Panics if an
    /// entry leaves the compute tier.
    pub fn mat_mul(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        Self::from_fn(self.rows, other.cols, |r, c| {
            let row: Vec<Compute<Fixed<S, F>>> = (0..self.cols).map(|m| self.get(r, m)).collect();
            let col = other.col_vec(c);
            kernels::exact_sub_dot_compute::<Fixed<S, F>>(compute_zero::<S, F>(), &row, &col.iter().map(|v| Fixed::<S, F>::compute_negate(*v)).collect::<Vec<_>>())
                .expect("ComputeMatrix::mat_mul: entry exceeds the compute tier")
        })
    }

    /// Extract column as Vec<Compute<Fixed<S, F>>>.
    pub fn col_vec(&self, c: usize) -> Vec<Compute<Fixed<S, F>>> {
        (0..self.rows).map(|r| self.get(r, c)).collect()
    }

    /// Matrix-vector multiply at compute tier. Returns compute-tier result vector.
    /// Both matrix and vector stay at tier N+1, no mid-chain downscale.
    pub fn mul_vector_compute(&self, v: &[Compute<Fixed<S, F>>]) -> Vec<Compute<Fixed<S, F>>> {
        assert_eq!(self.cols, v.len());
        // each entry one rounding of its exact sum of products
        let neg: Vec<Compute<Fixed<S, F>>> = v.iter().map(|x| Fixed::<S, F>::compute_negate(*x)).collect();
        (0..self.rows).map(|r| {
            let row: Vec<Compute<Fixed<S, F>>> = (0..self.cols).map(|c| self.get(r, c)).collect();
            kernels::exact_sub_dot_compute::<Fixed<S, F>>(compute_zero::<S, F>(), &row, &neg)
                .expect("ComputeMatrix::mul_vector_compute: entry exceeds the compute tier")
        }).collect()
    }

    /// [`mul_vector_compute`](Self::mul_vector_compute) returning
    /// `Err(TierOverflow)` where an entry leaves the compute tier.
    pub fn try_mul_vector_compute(&self, v: &[Compute<Fixed<S, F>>]) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected> {
        assert_eq!(self.cols, v.len());
        let mut neg = Vec::with_capacity(v.len());
        for x in v {
            neg.push(Fixed::<S, F>::compute_checked_negate(*x)?);
        }
        (0..self.rows).map(|r| {
            let row: Vec<Compute<Fixed<S, F>>> = (0..self.cols).map(|c| self.get(r, c)).collect();
            kernels::exact_sub_dot_compute::<Fixed<S, F>>(compute_zero::<S, F>(), &row, &neg)
        }).collect()
    }

    /// Frobenius norm computed at tier N+1: sqrt(sum(a_ij²)).
    /// Sum-of-squares and sqrt at compute tier, single downscale at end.
    pub fn frobenius_norm_compute(&self) -> Fixed<S, F> {
        let mut sum_sq = compute_zero::<S, F>();
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = self.get(r, c);
                sum_sq = Fixed::<S, F>::compute_add(sum_sq, Fixed::<S, F>::compute_multiply(v, v));
            }
        }
        Fixed::from_raw(kernels::round_to_storage::<Fixed<S, F>>(Fixed::<S, F>::sqrt_at_compute_tier(sum_sq)))
    }

    /// [`frobenius_norm_compute`](Self::frobenius_norm_compute) returning
    /// `Err(TierOverflow)` where the sum of squares leaves the compute tier
    /// or the norm leaves storage.
    pub fn try_frobenius_norm_compute(&self) -> Result<Fixed<S, F>, OverflowDetected> {
        let mut sum_sq = compute_zero::<S, F>();
        for v in &self.data {
            sum_sq = Fixed::<S, F>::compute_checked_add(sum_sq, Fixed::<S, F>::compute_checked_multiply(*v, *v)?)?;
        }
        Ok(Fixed::from_raw(Fixed::<S, F>::downscale_to_storage(Fixed::<S, F>::sqrt_at_compute_tier(sum_sq))?))
    }

    /// [`norm_1_compute`](Self::norm_1_compute) returning
    /// `Err(TierOverflow)` where a column sum leaves the compute tier or the
    /// norm leaves storage.
    pub fn try_norm_1_compute(&self) -> Result<Fixed<S, F>, OverflowDetected> {
        let mut max_col_sum = compute_zero::<S, F>();
        for c in 0..self.cols {
            let mut col_sum = compute_zero::<S, F>();
            for r in 0..self.rows {
                let v = self.get(r, c);
                let abs = if Fixed::<S, F>::compute_is_negative(&v) { Fixed::<S, F>::compute_checked_negate(v)? } else { v };
                col_sum = Fixed::<S, F>::compute_checked_add(col_sum, abs)?;
            }
            if col_sum > max_col_sum {
                max_col_sum = col_sum;
            }
        }
        Ok(Fixed::from_raw(Fixed::<S, F>::downscale_to_storage(max_col_sum)?))
    }

    /// 1-norm computed at tier N+1: max absolute column sum.
    /// Single downscale at end for comparison.
    pub fn norm_1_compute(&self) -> Fixed<S, F> {
        let mut max_col_sum = compute_zero::<S, F>();
        for c in 0..self.cols {
            let mut col_sum = compute_zero::<S, F>();
            for r in 0..self.rows {
                col_sum = Fixed::<S, F>::compute_add(col_sum, kernels::compute_abs::<Fixed<S, F>>(self.get(r, c)));
            }
            if col_sum > max_col_sum {
                max_col_sum = col_sum;
            }
        }
        Fixed::from_raw(kernels::round_to_storage::<Fixed<S, F>>(max_col_sum))
    }

    /// Copy this matrix (all data at compute tier).
    pub fn copy(&self) -> Self {
        Self::from_fn(self.rows, self.cols, |r, c| self.get(r, c))
    }

    /// Transpose at compute tier, no downscale.
    pub fn transpose(&self) -> Self {
        Self::from_fn(self.cols, self.rows, |r, c| self.get(c, r))
    }

    /// Trace at compute tier: sum of diagonal elements, single downscale at end.
    pub fn trace_compute(&self) -> Fixed<S, F> {
        assert_eq!(self.rows, self.cols, "trace: matrix must be square");
        let mut acc = compute_zero::<S, F>();
        for i in 0..self.rows {
            acc = Fixed::<S, F>::compute_add(acc, self.get(i, i));
        }
        Fixed::from_raw(kernels::round_to_storage::<Fixed<S, F>>(acc))
    }
}

// ============================================================================
// Compute-tier LU decomposition
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct ComputeLU<T: FixedNum> {
    l: ComputeMatrix<T>,
    u: ComputeMatrix<T>,
    perm: Vec<usize>,
    num_swaps: usize,
}

/// Compute-tier sub-dot `init - sum(a[i] * b[i])`: exact sum, one rounding.
fn compute_sub_dot<S: Storage, const F: u32>(init: Compute<Fixed<S, F>>, a: &[Compute<Fixed<S, F>>], b: &[Compute<Fixed<S, F>>]) -> Result<Compute<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    kernels::exact_sub_dot_compute::<Fixed<S, F>>(init, a, b)
}

pub(crate) fn compute_lu_decompose<S: Storage, const F: u32>(a: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeLU<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let n = a.rows();
    let mut pa = ComputeMatrix::<Fixed<S, F>>::from_fn(n, n, |r, c| a.get(r, c));
    let mut l = ComputeMatrix::<Fixed<S, F>>::new(n, n);
    let mut u = ComputeMatrix::<Fixed<S, F>>::new(n, n);
    let mut perm: Vec<usize> = (0..n).collect();
    let mut num_swaps = 0;

    for k in 0..n {
        // Pivoting: find max |candidate| for rows k..n
        let mut max_abs = compute_zero::<S, F>();
        let mut max_row = k;
        for i in k..n {
            let candidate = if k == 0 {
                pa.get(i, k)
            } else {
                let l_row: Vec<Compute<Fixed<S, F>>> = (0..k).map(|j| l.get(i, j)).collect();
                let u_col: Vec<Compute<Fixed<S, F>>> = (0..k).map(|j| u.get(j, k)).collect();
                compute_sub_dot(pa.get(i, k), &l_row, &u_col)?
            };
            let abs_c = kernels::compute_abs::<Fixed<S, F>>(candidate);
            if abs_c > max_abs {
                max_abs = abs_c;
                max_row = i;
            }
        }

        if Fixed::<S, F>::compute_is_zero(&max_abs) {
            return Err(OverflowDetected::DivisionByZero);
        }

        if max_row != k {
            pa.swap_rows(k, max_row);
            perm.swap(k, max_row);
            num_swaps += 1;
            for j in 0..k {
                let tmp = l.get(k, j);
                l.set(k, j, l.get(max_row, j));
                l.set(max_row, j, tmp);
            }
        }

        // U row k
        for j in k..n {
            let val = if k == 0 {
                pa.get(k, j)
            } else {
                let l_row: Vec<Compute<Fixed<S, F>>> = (0..k).map(|m| l.get(k, m)).collect();
                let u_col: Vec<Compute<Fixed<S, F>>> = (0..k).map(|m| u.get(m, j)).collect();
                compute_sub_dot(pa.get(k, j), &l_row, &u_col)?
            };
            u.set(k, j, val);
        }

        // L column k
        let pivot = u.get(k, k);
        l.set(k, k, compute_one::<S, F>());
        for i in (k + 1)..n {
            let numerator = if k == 0 {
                pa.get(i, k)
            } else {
                let l_row: Vec<Compute<Fixed<S, F>>> = (0..k).map(|m| l.get(i, m)).collect();
                let u_col: Vec<Compute<Fixed<S, F>>> = (0..k).map(|m| u.get(m, k)).collect();
                compute_sub_dot(pa.get(i, k), &l_row, &u_col)?
            };
            l.set(i, k, Fixed::<S, F>::compute_divide(numerator, pivot)?);
        }
    }

    Ok(ComputeLU::<Fixed<S, F>> { l, u, perm, num_swaps })
}

impl<S: Storage, const F: u32> ComputeLU<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    /// The unit lower factor, at the compute tier.
    pub fn l(&self) -> &ComputeMatrix<Fixed<S, F>> { &self.l }

    /// The upper factor, at the compute tier.
    pub fn u(&self) -> &ComputeMatrix<Fixed<S, F>> { &self.u }

    /// Row `i` of PA is row `perm[i]` of A.
    pub fn perm(&self) -> &[usize] { &self.perm }

    /// Row swaps made while pivoting (the determinant's sign).
    pub fn num_swaps(&self) -> usize { self.num_swaps }

    /// `det A` at the compute tier: the product of U's diagonal, signed by
    /// the swap parity.
    /// `Err(TierOverflow)` where the product leaves the compute tier.
    pub fn try_determinant(&self) -> Result<Compute<Fixed<S, F>>, OverflowDetected> {
        let n = self.u.rows();
        let mut acc = compute_one::<S, F>();
        for i in 0..n {
            acc = Fixed::<S, F>::compute_checked_multiply(acc, self.u.get(i, i))?;
        }
        if self.num_swaps % 2 == 1 { Fixed::<S, F>::compute_checked_negate(acc) } else { Ok(acc) }
    }

    /// Solve Ax = b at compute tier. Returns compute-tier solution vector.
    pub fn solve(&self, b: &[Compute<Fixed<S, F>>]) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected> {
        let n = self.l.rows();
        let pb: Vec<Compute<Fixed<S, F>>> = (0..n).map(|i| b[self.perm[i]]).collect();

        // Forward: Ly = pb
        let mut y = vec![compute_zero::<S, F>(); n];
        for i in 0..n {
            if i == 0 {
                y[0] = pb[0];
            } else {
                let l_row: Vec<Compute<Fixed<S, F>>> = (0..i).map(|j| self.l.get(i, j)).collect();
                let y_prev: Vec<Compute<Fixed<S, F>>> = y[0..i].to_vec();
                y[i] = compute_sub_dot(pb[i], &l_row, &y_prev)?;
            }
        }

        // Back: Ux = y
        let mut x = vec![compute_zero::<S, F>(); n];
        for i in (0..n).rev() {
            let diag = self.u.get(i, i);
            if Fixed::<S, F>::compute_is_zero(&diag) {
                return Err(OverflowDetected::DivisionByZero);
            }
            if i == n - 1 {
                x[n - 1] = Fixed::<S, F>::compute_divide(y[n - 1], diag)?;
            } else {
                let u_row: Vec<Compute<Fixed<S, F>>> = (i + 1..n).map(|j| self.u.get(i, j)).collect();
                let x_tail: Vec<Compute<Fixed<S, F>>> = x[i + 1..n].to_vec();
                let numerator = compute_sub_dot(y[i], &u_row, &x_tail)?;
                x[i] = Fixed::<S, F>::compute_divide(numerator, diag)?;
            }
        }

        Ok(x)
    }

    /// Solve for full inverse at compute tier.
    pub fn inverse(&self) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected> {
        let n = self.l.rows();
        let mut inv = ComputeMatrix::<Fixed<S, F>>::new(n, n);
        for j in 0..n {
            let mut e_j = vec![compute_zero::<S, F>(); n];
            e_j[j] = compute_one::<S, F>();
            let col = self.solve(&e_j)?;
            for i in 0..n {
                inv.set(i, j, col[i]);
            }
        }
        Ok(inv)
    }
}
