//! Lazy Matrix Expression Tree: Matrix Chain Persistence via FASC
//!
//! **MISSION**: Build matrix expression trees lazily, evaluate entirely at compute tier
//! (tier N+1), single downscale to FixedMatrix at the end: the matrix analog of
//! BinaryCompute chain persistence for scalars.
//!
//! **ARCHITECTURE**: `LazyMatrixExpr` mirrors `LazyExpr` but for matrix operations.
//! All intermediates stay as `ComputeMatrix` during evaluation. This eliminates
//! materialization boundaries that previously caused TierOverflow on intermediate
//! results (e.g., `exp(A) * B * exp(C)` where individual exp results overflow storage).
//!
//! **USAGE**:
//! ```rust,no_run
//! use g_math::canonical::{evaluate_matrix, LazyMatrixExpr};
//! use g_math::fixed_point::{FixedMatrix, Q64_64};
//!
//! let a = FixedMatrix::<Q64_64>::identity(2);
//! let b = FixedMatrix::identity(2);
//! let expr = LazyMatrixExpr::from(a).exp() * LazyMatrixExpr::from(b);
//! let result = evaluate_matrix(&expr).unwrap(); // Single downscale at end
//! ```

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use core::ops::{Add, Sub, Mul, Neg};

use crate::fixed_point::imperative::FixedMatrix;
use crate::fixed_point::imperative::compute_matrix::{ComputeMatrix, compute_lu_decompose};
use crate::fixed_point::imperative::matrix_functions::{
    matrix_exp_compute,
};
use crate::fixed_point::fixed_num::{Fixed, FixedNum};
use crate::fixed_point::imperative::matrix_functions::MatrixFunctions;
use crate::fixed_point::width::Storage;
use crate::fixed_point::core_types::errors::OverflowDetected;

// ============================================================================
// LazyMatrixExpr — deferred matrix expression tree
// ============================================================================

/// Lazy matrix expression tree.
///
/// All intermediates stay at compute tier (ComputeMatrix) during evaluation.
/// Single downscale to FixedMatrix via `evaluate_matrix()` at the top level.
#[derive(Debug, Clone)]
pub enum LazyMatrixExpr<T> {
    /// A concrete matrix (leaf node).
    Literal(FixedMatrix<T>),

    /// Identity matrix of given dimension.
    Identity(usize),

    /// Matrix addition: A + B
    Add(Box<LazyMatrixExpr<T>>, Box<LazyMatrixExpr<T>>),

    /// Matrix subtraction: A - B
    Sub(Box<LazyMatrixExpr<T>>, Box<LazyMatrixExpr<T>>),

    /// Matrix multiplication (matmul): A * B
    Mul(Box<LazyMatrixExpr<T>>, Box<LazyMatrixExpr<T>>),

    /// Scalar-matrix multiplication: s * A
    ScalarMul(T, Box<LazyMatrixExpr<T>>),

    /// Matrix transpose: Aᵀ
    Transpose(Box<LazyMatrixExpr<T>>),

    /// Matrix negation: -A
    Negate(Box<LazyMatrixExpr<T>>),

    /// Matrix inverse: A⁻¹
    Inverse(Box<LazyMatrixExpr<T>>),

    /// Matrix exponential: exp(A)
    Exp(Box<LazyMatrixExpr<T>>),

    /// Principal matrix logarithm: log(A)
    Log(Box<LazyMatrixExpr<T>>),

    /// Principal matrix square root: A^{1/2}
    Sqrt(Box<LazyMatrixExpr<T>>),

    /// Matrix power: A^p = exp(p * log(A))
    Pow(Box<LazyMatrixExpr<T>>, T),
}

// ============================================================================
// Constructor helpers
// ============================================================================

impl<T> LazyMatrixExpr<T> {
    /// Create from a concrete FixedMatrix.
    pub fn literal(m: FixedMatrix<T>) -> Self {
        LazyMatrixExpr::Literal(m)
    }

    /// Create an identity matrix expression.
    pub fn identity(n: usize) -> Self {
        LazyMatrixExpr::Identity(n)
    }

    /// Matrix exponential: exp(self)
    pub fn exp(self) -> Self {
        LazyMatrixExpr::Exp(Box::new(self))
    }

    /// Matrix logarithm: log(self)
    pub fn log(self) -> Self {
        LazyMatrixExpr::Log(Box::new(self))
    }

    /// Matrix square root: self^{1/2}
    pub fn sqrt(self) -> Self {
        LazyMatrixExpr::Sqrt(Box::new(self))
    }

    /// Matrix power: self^p
    pub fn pow(self, p: T) -> Self {
        LazyMatrixExpr::Pow(Box::new(self), p)
    }

    /// Matrix transpose: selfᵀ
    pub fn transpose(self) -> Self {
        LazyMatrixExpr::Transpose(Box::new(self))
    }

    /// Matrix inverse: self⁻¹
    pub fn inverse(self) -> Self {
        LazyMatrixExpr::Inverse(Box::new(self))
    }

    /// Scalar-matrix multiply: s * self
    pub fn scale(self, s: T) -> Self {
        LazyMatrixExpr::ScalarMul(s, Box::new(self))
    }

    /// Get expression depth for stack planning.
    pub fn depth(&self) -> usize {
        match self {
            LazyMatrixExpr::Literal(_) | LazyMatrixExpr::Identity(_) => 1,
            LazyMatrixExpr::Transpose(inner) | LazyMatrixExpr::Negate(inner)
            | LazyMatrixExpr::Inverse(inner) | LazyMatrixExpr::Exp(inner)
            | LazyMatrixExpr::Log(inner) | LazyMatrixExpr::Sqrt(inner)
            | LazyMatrixExpr::ScalarMul(_, inner) | LazyMatrixExpr::Pow(inner, _) => {
                1 + inner.depth()
            }
            LazyMatrixExpr::Add(l, r) | LazyMatrixExpr::Sub(l, r)
            | LazyMatrixExpr::Mul(l, r) => {
                1 + l.depth().max(r.depth())
            }
        }
    }

    /// Count operations in expression tree.
    pub fn operation_count(&self) -> usize {
        match self {
            LazyMatrixExpr::Literal(_) | LazyMatrixExpr::Identity(_) => 0,
            LazyMatrixExpr::Transpose(inner) | LazyMatrixExpr::Negate(inner)
            | LazyMatrixExpr::Inverse(inner) | LazyMatrixExpr::Exp(inner)
            | LazyMatrixExpr::Log(inner) | LazyMatrixExpr::Sqrt(inner)
            | LazyMatrixExpr::ScalarMul(_, inner) | LazyMatrixExpr::Pow(inner, _) => {
                1 + inner.operation_count()
            }
            LazyMatrixExpr::Add(l, r) | LazyMatrixExpr::Sub(l, r)
            | LazyMatrixExpr::Mul(l, r) => {
                1 + l.operation_count() + r.operation_count()
            }
        }
    }
}

// ============================================================================
// Operator overloading for natural matrix expression syntax
// ============================================================================

impl<T> From<FixedMatrix<T>> for LazyMatrixExpr<T> {
    fn from(m: FixedMatrix<T>) -> Self {
        LazyMatrixExpr::Literal(m)
    }
}

impl<T> Add for LazyMatrixExpr<T> {
    type Output = LazyMatrixExpr<T>;
    fn add(self, other: Self) -> Self::Output {
        LazyMatrixExpr::Add(Box::new(self), Box::new(other))
    }
}

impl<T> Sub for LazyMatrixExpr<T> {
    type Output = LazyMatrixExpr<T>;
    fn sub(self, other: Self) -> Self::Output {
        LazyMatrixExpr::Sub(Box::new(self), Box::new(other))
    }
}

impl<T> Mul for LazyMatrixExpr<T> {
    type Output = LazyMatrixExpr<T>;
    fn mul(self, other: Self) -> Self::Output {
        LazyMatrixExpr::Mul(Box::new(self), Box::new(other))
    }
}

impl<T> Neg for LazyMatrixExpr<T> {
    type Output = LazyMatrixExpr<T>;
    fn neg(self) -> Self::Output {
        LazyMatrixExpr::Negate(Box::new(self))
    }
}

/// Scalar * LazyMatrixExpr
impl<S: Storage, const F: u32> Mul<LazyMatrixExpr<Fixed<S, F>>> for Fixed<S, F> {
    type Output = LazyMatrixExpr<Fixed<S, F>>;
    fn mul(self, matrix: LazyMatrixExpr<Fixed<S, F>>) -> Self::Output {
        LazyMatrixExpr::ScalarMul(self, Box::new(matrix))
    }
}

/// LazyMatrixExpr * Scalar
impl<T> Mul<T> for LazyMatrixExpr<T> {
    type Output = LazyMatrixExpr<T>;
    fn mul(self, scalar: T) -> Self::Output {
        LazyMatrixExpr::ScalarMul(scalar, Box::new(self))
    }
}

// ============================================================================
// Display
// ============================================================================

impl<T: core::fmt::Display> core::fmt::Display for LazyMatrixExpr<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            LazyMatrixExpr::Literal(_) => write!(f, "Matrix"),
            LazyMatrixExpr::Identity(n) => write!(f, "I({})", n),
            LazyMatrixExpr::Add(l, r) => write!(f, "({} + {})", l, r),
            LazyMatrixExpr::Sub(l, r) => write!(f, "({} - {})", l, r),
            LazyMatrixExpr::Mul(l, r) => write!(f, "({} * {})", l, r),
            LazyMatrixExpr::ScalarMul(s, inner) => write!(f, "({} * {})", s, inner),
            LazyMatrixExpr::Transpose(inner) => write!(f, "({})ᵀ", inner),
            LazyMatrixExpr::Negate(inner) => write!(f, "-({})", inner),
            LazyMatrixExpr::Inverse(inner) => write!(f, "({})⁻¹", inner),
            LazyMatrixExpr::Exp(inner) => write!(f, "exp({})", inner),
            LazyMatrixExpr::Log(inner) => write!(f, "log({})", inner),
            LazyMatrixExpr::Sqrt(inner) => write!(f, "sqrt({})", inner),
            LazyMatrixExpr::Pow(inner, p) => write!(f, "({})^{}", inner, p),
        }
    }
}

// ============================================================================
// EVALUATOR — recursive tree walk at ComputeMatrix tier
// ============================================================================

/// Evaluate a LazyMatrixExpr entirely at compute tier (tier N+1),
/// returning a ComputeMatrix. No intermediate downscales.
fn eval_compute<S: Storage, const F: u32>(expr: &LazyMatrixExpr<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions + FixedNum<Storage = S>,
{
    match expr {
        LazyMatrixExpr::Literal(m) => Ok(ComputeMatrix::from_fixed_matrix(m)),

        LazyMatrixExpr::Identity(n) => Ok(ComputeMatrix::identity(*n)),

        LazyMatrixExpr::Add(l, r) => {
            let lc = eval_compute(l)?;
            let rc = eval_compute(r)?;
            Ok(lc.add(&rc))
        }

        LazyMatrixExpr::Sub(l, r) => {
            let lc = eval_compute(l)?;
            let rc = eval_compute(r)?;
            Ok(lc.sub(&rc))
        }

        LazyMatrixExpr::Mul(l, r) => {
            let lc = eval_compute(l)?;
            let rc = eval_compute(r)?;
            Ok(lc.mat_mul(&rc))
        }

        LazyMatrixExpr::ScalarMul(s, inner) => {
            let mc = eval_compute(inner)?;
            let s_compute = Fixed::<S, F>::upscale_to_compute(s.raw());
            Ok(mc.scalar_mul(s_compute))
        }

        LazyMatrixExpr::Transpose(inner) => {
            let mc = eval_compute(inner)?;
            Ok(mc.transpose())
        }

        LazyMatrixExpr::Negate(inner) => {
            let mc = eval_compute(inner)?;
            Ok(mc.neg())
        }

        LazyMatrixExpr::Inverse(inner) => {
            let mc = eval_compute(inner)?;
            let lu = compute_lu_decompose(&mc)?;
            lu.inverse()
        }

        LazyMatrixExpr::Exp(inner) => {
            let mc = eval_compute(inner)?;
            matrix_exp_compute(&mc)
        }

        LazyMatrixExpr::Log(inner) => {
            let mc = eval_compute(inner)?;
            crate::fixed_point::imperative::matrix_functions::verified_log_compute(&mc)
        }

        LazyMatrixExpr::Sqrt(inner) => {
            let mc = eval_compute(inner)?;
            crate::fixed_point::imperative::matrix_functions::verified_sqrt_compute(&mc)
        }

        LazyMatrixExpr::Pow(inner, p) => {
            // A^p = exp(p * log(A)) — entire chain at compute tier
            let mc = eval_compute(inner)?;
            let log_a = crate::fixed_point::imperative::matrix_functions::verified_log_compute(&mc)?;
            let p_compute = Fixed::<S, F>::upscale_to_compute(p.raw());
            let p_log_a = log_a.scalar_mul(p_compute);
            matrix_exp_compute(&p_log_a)
        }
    }
}

/// Evaluate a lazy matrix expression: the whole expression as one exact
/// evaluation, every entry of the result correctly rounded (nearest, ties
/// toward +infinity) for the matrices as given.
///
/// No intermediate is rounded to storage. Where no precision decides an entry
/// (a result exactly on a rounding boundary whose intermediates exceed about
/// 4,000 bits), the compute-tier chain answers, with its roots and logarithms
/// checked against their arguments. A singular inverse is the chain's error;
/// a root or logarithm without a principal value is `Err(DomainError)`.
///
/// **Chain persistence example**:
/// ```rust,no_run
/// use g_math::canonical::{evaluate_matrix, LazyMatrixExpr};
/// use g_math::fixed_point::{FixedMatrix, Q64_64};
///
/// let a = LazyMatrixExpr::from(FixedMatrix::<Q64_64>::identity(2));
/// let b = LazyMatrixExpr::from(FixedMatrix::identity(2));
/// // one exact evaluation of the whole expression, one rounding per entry
/// let result = evaluate_matrix(&(a.exp() * b.exp())).unwrap();
/// ```
pub fn evaluate_matrix<S: Storage, const F: u32>(expr: &LazyMatrixExpr<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: MatrixFunctions + FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    // The whole expression as one exact evaluation, every entry rounded once.
    // Where that does not decide, the compute-tier chain answers (its roots
    // and logarithms checked against their arguments); an expression with no
    // value (a singular inverse, a logarithm without a principal value) is
    // the chain's error, or a domain error if the chain produced a matrix.
    match crate::fixed_point::exact::settle::<Fixed<S, F>, _>(&Tree(expr)) {
        Ok(v) => {
            let (rows, cols) = shape(expr).ok_or(OverflowDetected::InvalidInput)?;
            Ok(FixedMatrix::from_slice(rows, cols, &v.into_iter().map(Fixed::from_raw).collect::<Vec<_>>()))
        }
        Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
        Err(MpfErr::Domain) => match eval_compute(expr) {
            Err(e) => Err(e),
            Ok(_) => Err(OverflowDetected::DomainError),
        },
        Err(_) => eval_compute(expr)?.try_to_fixed_matrix(),
    }
}

/// The shape of an expression's value, `None` where the operands do not fit
/// (the compute-tier evaluator then reports it its own way).
fn shape<S: Storage, const F: u32>(expr: &LazyMatrixExpr<Fixed<S, F>>) -> Option<(usize, usize)>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use LazyMatrixExpr::*;
    match expr {
        Literal(m) => Some((m.rows(), m.cols())),
        Identity(n) => Some((*n, *n)),
        Add(l, r) | Sub(l, r) => { let (a, b) = (shape(l)?, shape(r)?); (a == b).then_some(a) }
        Mul(l, r) => { let (a, b) = (shape(l)?, shape(r)?); (a.1 == b.0).then_some((a.0, b.1)) }
        ScalarMul(_, m) | Negate(m) => shape(m),
        Transpose(m) => shape(m).map(|(r, c)| (c, r)),
        Inverse(m) | Exp(m) | Log(m) | Sqrt(m) | Pow(m, _) => { let a = shape(m)?; (a.0 == a.1).then_some(a) }
    }
}

/// A matrix expression as a formula for the exact tree evaluation: sums,
/// products and transposes exactly, the inverse by elimination, and the
/// exponential, root, logarithm and power by the certified forms of
/// `matrix_functions::exact_forms`, all under one carried bound.
struct Tree<'a, S: Storage, const F: u32>(&'a LazyMatrixExpr<Fixed<S, F>>) where Fixed<S, F>: FixedNum<Storage = S>;

impl<'a, S: Storage, const F: u32> crate::fixed_point::exact::Formula<Fixed<S, F>> for Tree<'a, S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    fn eval<B: crate::fixed_point::exact::Num<Fixed<S, F>>>(&self) -> Result<Vec<B>, crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr> {
        Ok(tree_eval::<S, F, B>(self.0)?.0)
    }
    // an expression with a logarithm or a power in it, see `Formula::precision_first`
    fn precision_first(&self) -> bool { has_logarithm(self.0) || crate::fixed_point::exact::coarse_word::<Fixed<S, F>>() }
}

/// Whether the expression takes a matrix logarithm (`Log`, or `Pow` = exp(p log)).
fn has_logarithm<T>(expr: &LazyMatrixExpr<T>) -> bool {
    use LazyMatrixExpr::*;
    match expr {
        Log(_) | Pow(..) => true,
        Literal(_) | Identity(_) => false,
        Add(l, r) | Sub(l, r) | Mul(l, r) => has_logarithm(l) || has_logarithm(r),
        ScalarMul(_, m) | Transpose(m) | Negate(m) | Inverse(m) | Exp(m) | Sqrt(m) => has_logarithm(m),
    }
}

#[allow(clippy::type_complexity)]
fn tree_eval<S: Storage, const F: u32, B: crate::fixed_point::exact::Num<Fixed<S, F>>>(expr: &LazyMatrixExpr<Fixed<S, F>>) -> Result<(Vec<B>, usize, usize), crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    use crate::fixed_point::imperative::derived::exact_forms::solve;
    use crate::fixed_point::imperative::matrix_functions::exact_forms::{exp_num, identity, log_num, norm_below, refuse_nonpositive_determinant, sqrt_num};
    use LazyMatrixExpr::*;
    type T<S, const F: u32> = Fixed<S, F>;
    let square = |m: &(Vec<B>, usize, usize)| if m.1 == m.2 { Ok(m.1) } else { Err(MpfErr::Unsupported) };
    let exp = |m: Vec<B>, n: usize| match norm_below::<T<S, F>, B>(&m, n) {
        None => identity::<T<S, F>, B>(n),
        Some(q) => exp_num::<T<S, F>, B>(m, n, -q),
    };
    match expr {
        Literal(m) => {
            let (r, c) = (m.rows(), m.cols());
            let mut v = Vec::with_capacity(r * c);
            for i in 0..r { for j in 0..c { v.push(B::from_word(m.get(i, j).raw(), F)?); } }
            Ok((v, r, c))
        }
        Identity(n) => Ok((identity::<T<S, F>, B>(*n)?, *n, *n)),
        Add(l, r) | Sub(l, r) => {
            let (a, b) = (tree_eval::<S, F, B>(l)?, tree_eval::<S, F, B>(r)?);
            if (a.1, a.2) != (b.1, b.2) { return Err(MpfErr::Unsupported); }
            let minus = matches!(expr, Sub(..));
            let v: Result<Vec<B>, MpfErr> = a.0.iter().zip(&b.0).map(|(x, y)| if minus { x.sub(*y) } else { x.add(*y) }).collect();
            Ok((v?, a.1, a.2))
        }
        Mul(l, r) => {
            let (a, b) = (tree_eval::<S, F, B>(l)?, tree_eval::<S, F, B>(r)?);
            if a.2 != b.1 { return Err(MpfErr::Unsupported); }
            let (rows, inner, cols) = (a.1, a.2, b.2);
            let bt: Vec<B> = (0..cols).flat_map(|j| (0..inner).map(move |t| (t, j))).map(|(t, j)| b.0[t * cols + j]).collect();
            let mut v = Vec::with_capacity(rows * cols);
            for i in 0..rows { for j in 0..cols { v.push(B::dot(&a.0[i * inner..(i + 1) * inner], &bt[j * inner..(j + 1) * inner])?); } }
            Ok((v, rows, cols))
        }
        ScalarMul(s, inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let k = B::from_word(s.raw(), F)?;
            let v: Result<Vec<B>, MpfErr> = m.0.iter().map(|x| x.mul(k)).collect();
            Ok((v?, m.1, m.2))
        }
        Transpose(inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let v = (0..m.2).flat_map(|j| (0..m.1).map(move |i| (i, j))).map(|(i, j)| m.0[i * m.2 + j]).collect();
            Ok((v, m.2, m.1))
        }
        Negate(inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            Ok((m.0.iter().map(|x| x.neg()).collect(), m.1, m.2))
        }
        Inverse(inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let n = square(&m)?;
            Ok((solve::<T<S, F>, B>(&m.0, &identity::<T<S, F>, B>(n)?, n, n)?, n, n))
        }
        Exp(inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let n = square(&m)?;
            Ok((exp(m.0, n)?, n, n))
        }
        Log(inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let n = square(&m)?;
            Ok((log_num::<T<S, F>, B>(m.0, n)?, n, n))
        }
        Sqrt(inner) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let n = square(&m)?;
            refuse_nonpositive_determinant::<T<S, F>, B>(&m.0, n)?;
            match norm_below::<T<S, F>, B>(&m.0, n) {
                None => Ok((m.0, n, n)), // the zero matrix
                Some(q) => Ok((sqrt_num::<T<S, F>, B>(m.0, n, -q)?, n, n)),
            }
        }
        Pow(inner, p) => {
            let m = tree_eval::<S, F, B>(inner)?;
            let n = square(&m)?;
            let k = B::from_word(p.raw(), F)?;
            let lg = log_num::<T<S, F>, B>(m.0, n)?;
            let v: Result<Vec<B>, MpfErr> = lg.iter().map(|x| x.mul(k)).collect();
            Ok((exp(v?, n)?, n, n))
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    macro_rules! suite {
        ($m:ident, $S:ty, $F:literal, $W:ident) => {
            mod $m {
                #![allow(dead_code, unused_imports, unreachable_code)]
                use super::super::*;
                type FixedPoint = crate::fixed_point::Fixed<$S, $F>;
                type BinaryStorage = $S;
                type ComputeStorage = <$S as crate::fixed_point::Storage>::Compute;
                const FRAC_BITS: u32 = $F;
                const BITS: u32 = <$S as crate::fixed_point::WideInt>::BITS;
                use super::super::*;

                #[test]
                fn test_lazy_matrix_expr_building() {
                    let a = LazyMatrixExpr::<FixedPoint>::from(FixedMatrix::<FixedPoint>::identity(2));
                    let b = LazyMatrixExpr::<FixedPoint>::from(FixedMatrix::<FixedPoint>::identity(2));
                    let expr = a * b;
                    assert_eq!(expr.depth(), 2);
                    assert_eq!(expr.operation_count(), 1);
                }

                #[test]
                fn test_lazy_matrix_identity_eval() {
                    let expr = LazyMatrixExpr::<FixedPoint>::Identity(3);
                    let result = evaluate_matrix(&expr).unwrap();
                    assert_eq!(result.rows(), 3);
                    assert_eq!(result.cols(), 3);
                    for i in 0..3 {
                        for j in 0..3 {
                            if i == j {
                                assert_eq!(result.get(i, j), FixedPoint::one());
                            } else {
                                assert!(result.get(i, j).is_zero());
                            }
                        }
                    }
                }

                #[test]
                fn test_lazy_matrix_add() {
                    let a = FixedMatrix::<FixedPoint>::identity(2);
                    let expr = LazyMatrixExpr::<FixedPoint>::from(a.clone()) + LazyMatrixExpr::<FixedPoint>::from(a);
                    let result = evaluate_matrix(&expr).unwrap();
                    // I + I = 2I
                    let two = FixedPoint::from_int(2);
                    assert_eq!(result.get(0, 0), two);
                    assert_eq!(result.get(1, 1), two);
                    assert!(result.get(0, 1).is_zero());
                }

                #[test]
                fn test_lazy_matrix_chain_depth() {
                    let a = LazyMatrixExpr::<FixedPoint>::from(FixedMatrix::<FixedPoint>::identity(2));
                    let expr = a.exp().log(); // exp then log — should roundtrip to ~identity
                    assert_eq!(expr.depth(), 3);
                    assert_eq!(expr.operation_count(), 2);
                }

                #[test]
                fn test_lazy_matrix_display() {
                    let a = LazyMatrixExpr::<FixedPoint>::from(FixedMatrix::<FixedPoint>::identity(2));
                    let expr = a.exp();
                    let s = format!("{}", expr);
                    assert!(s.contains("exp"));
                }
            }
        };
    }
    for_each_format!(suite);
}
