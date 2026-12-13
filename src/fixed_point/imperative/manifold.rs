//! Riemannian manifold trait and concrete implementations.
//!
//! L3A: Manifolds with closed-form geodesics (no ODE solver required):
//! - `EuclideanSpace`: R^n, flat
//! - `Sphere`: S^n embedded in R^{n+1}
//! - `HyperbolicSpace`: H^n in the hyperboloid model
//!
//! L3C: Manifolds requiring matrix function infrastructure:
//! - `SPDManifold`: Sym⁺(n), symmetric positive-definite matrices
//! - `Grassmannian`: Gr(k,n), k-dimensional subspaces of R^n

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::FixedVector;
use super::FixedMatrix;
use super::compute_matrix::{ComputeMatrix, compute_lu_decompose};
use super::matrix_functions::{matrix_exp_compute, matrix_log_compute, matrix_sqrt_compute};
use super::decompose::{svd_decompose, qr_decompose, cholesky_decompose};
use super::kernels;
use super::Scalar;
use super::matrix_functions::MatrixFunctions;
use crate::fixed_point::fixed_num::{Compute, Fixed, FixedNum};
use crate::fixed_point::width::{Storage, WideInt};
use crate::fixed_point::core_types::errors::OverflowDetected;

// ============================================================================
// Compute-tier helpers (2 x FRAC_BITS fractional bits)
// ============================================================================
//
// Every multi-step manifold operation below keeps its state at the compute
// tier and narrows each output to storage once. Products of storage values
// are exact at the compute tier; sums of compute-tier products are formed
// exactly on the wide accumulator and rounded once.

type C<S, const F: u32> = Compute<Fixed<S, F>>;

#[inline]
fn raws<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>) -> Vec<S>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    (0..v.len()).map(|i| v[i].raw()).collect()
}

#[inline]
fn up_vec<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>) -> Vec<C<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    (0..v.len()).map(|i| Fixed::<S, F>::upscale_to_compute(v[i].raw())).collect()
}

/// One rounding to storage, `Err(TierOverflow)` beyond its range.
#[inline]
fn down<S: Storage, const F: u32>(x: C<S, F>) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    Ok(Fixed::from_raw(Fixed::<S, F>::downscale_to_storage(x)?))
}

fn down_vec<S: Storage, const F: u32>(v: &[C<S, F>]) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut out = FixedVector::<Fixed<S, F>>::new(v.len());
    for (i, x) in v.iter().enumerate() { out[i] = down(*x)?; }
    Ok(out)
}

/// A compute matrix narrowed to storage, one rounding per entry, checked.
fn down_matrix<S: Storage, const F: u32>(m: &ComputeMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut out = FixedMatrix::<Fixed<S, F>>::new(m.rows(), m.cols());
    for r in 0..m.rows() {
        for c in 0..m.cols() { out.set(r, c, down(m.get(r, c))?); }
    }
    Ok(out)
}

#[inline]
fn c_add<S: Storage, const F: u32>(a: C<S, F>, b: C<S, F>) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{ Fixed::<S, F>::compute_checked_add(a, b) }

#[inline]
fn c_sub<S: Storage, const F: u32>(a: C<S, F>, b: C<S, F>) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{ Fixed::<S, F>::compute_checked_add(a, Fixed::<S, F>::compute_checked_negate(b)?) }

/// `sum a_i b_i` of compute values: exact, then one rounding at the compute tier.
fn dot_c<S: Storage, const F: u32>(a: &[C<S, F>], b: &[C<S, F>]) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    kernels::narrow_product_to_compute::<Fixed<S, F>>(kernels::exact_dot_compute::<Fixed<S, F>>(a, b)?)
}

/// Minkowski product `-a_0 b_0 + sum a_i b_i` of compute values, exact then one rounding.
fn mdot_c<S: Storage, const F: u32>(a: &[C<S, F>], b: &[C<S, F>]) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    kernels::narrow_product_to_compute::<Fixed<S, F>>(kernels::exact_dot_compute::<Fixed<S, F>>(&a[1..], &b[1..])?.add_exact(-S::widen_product(a[0], b[0]))?)
}

/// `x y / z` with the product exact and one rounding (nearest) at the compute tier.
#[inline]
fn mul_div_c<S: Storage, const F: u32>(x: C<S, F>, y: C<S, F>, z: C<S, F>) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    kernels::divide_to_compute_nearest::<Fixed<S, F>>(S::widen_product(x, y), z)
}

/// sqrt of a compute value, a negative (rounding noise) taken as zero.
#[inline]
fn sqrt_c<S: Storage, const F: u32>(x: C<S, F>) -> C<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    if Fixed::<S, F>::compute_is_negative(&x) { Fixed::<S, F>::make_compute_int(0) } else { Fixed::<S, F>::sqrt_at_compute_tier(x) }
}

/// `sqrt(a b - c d)` of compute values, the difference exact before its one rounding.
fn sqrt_det_c<S: Storage, const F: u32>(a: C<S, F>, b: C<S, F>, c: C<S, F>, d: C<S, F>) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    Ok(sqrt_c(kernels::narrow_product_to_compute::<Fixed<S, F>>(S::widen_product(a, b).add_exact(-S::widen_product(c, d))?)?))
}

/// atan2(y, x) at the compute tier (the format's engine).
fn atan2_c<S: Storage, const F: u32>(y: C<S, F>, x: C<S, F>) -> C<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    Fixed::<S, F>::atan2_at_compute_tier(y, x)
}

/// (sinh x, cosh x) at the compute tier from one exp pair; `Err(TierOverflow)`
/// when an exp reaches its overflow sentinel (the result already exceeds
/// storage, and in some formats the sentinel would narrow to a plausible
/// maximum instead of failing).
fn sinhcosh_c<S: Storage, const F: u32>(x: C<S, F>) -> Result<(C<S, F>, C<S, F>), OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let ep = Fixed::<S, F>::exp_at_compute_tier(x);
    let en = Fixed::<S, F>::exp_at_compute_tier(Fixed::<S, F>::compute_checked_negate(x)?);
    if Fixed::<S, F>::exp_sentinel_reached(&ep) || Fixed::<S, F>::exp_sentinel_reached(&en) {
        return Err(OverflowDetected::TierOverflow);
    }
    Ok((Fixed::<S, F>::compute_halve(Fixed::<S, F>::compute_checked_subtract(ep, en)?), Fixed::<S, F>::compute_halve(Fixed::<S, F>::compute_checked_add(ep, en)?)))
}

/// Squared Frobenius norm of a compute matrix: exact, one rounding.
fn frobenius_sq_c<S: Storage, const F: u32>(m: &ComputeMatrix<Fixed<S, F>>) -> Result<C<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut v = Vec::with_capacity(m.rows() * m.cols());
    for r in 0..m.rows() {
        for c in 0..m.cols() { v.push(m.get(r, c)); }
    }
    dot_c(&v, &v)
}

/// Euclidean norm of a storage vector: exact sum of squares and root at the
/// compute tier, one rounding.
fn euclidean_norm<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let r = raws(v);
    Fixed::from_raw(kernels::sqrt_dot::<Fixed<S, F>>(&r, &r).expect("manifold norm exceeds the storage range"))
}

// ============================================================================
// Manifold trait
// ============================================================================

/// A Riemannian manifold with fixed-point arithmetic.
///
/// Points and tangent vectors are represented as `FixedVector<Fixed<S, F>>`. The embedding
/// dimension may differ from the intrinsic dimension (e.g., S^n uses R^{n+1}).
pub trait Manifold<T: Scalar> {
    /// Intrinsic dimension of the manifold.
    fn dimension(&self) -> usize;

    /// Riemannian metric: inner product <u, v>_p of tangent vectors at point p.
    fn inner_product(
        &self,
        base: &FixedVector<T>,
        u: &FixedVector<T>,
        v: &FixedVector<T>,
    ) -> T;

    /// Norm of a tangent vector: ||v||_p = sqrt(<v, v>_p).
    fn norm(&self, base: &FixedVector<T>, v: &FixedVector<T>) -> T {
        T::sqrt_scalar(self.inner_product(base, v, v))
    }

    /// Exponential map: exp_p(v) maps tangent vector v at p to a manifold point.
    fn exp_map(
        &self,
        base: &FixedVector<T>,
        tangent: &FixedVector<T>,
    ) -> Result<FixedVector<T>, OverflowDetected>;

    /// Logarithmic map: log_p(q) returns the tangent vector v at p such that exp_p(v) = q.
    fn log_map(
        &self,
        base: &FixedVector<T>,
        target: &FixedVector<T>,
    ) -> Result<FixedVector<T>, OverflowDetected>;

    /// Geodesic distance: d(p, q) = ||log_p(q)||_p.
    fn distance(
        &self,
        p: &FixedVector<T>,
        q: &FixedVector<T>,
    ) -> Result<T, OverflowDetected>;

    /// Parallel transport: move tangent vector v from p to q along the geodesic.
    fn parallel_transport(
        &self,
        base: &FixedVector<T>,
        target: &FixedVector<T>,
        tangent: &FixedVector<T>,
    ) -> Result<FixedVector<T>, OverflowDetected>;
}

// ============================================================================
// Euclidean space R^n
// ============================================================================

/// Flat Euclidean space R^n.
pub struct EuclideanSpace {
    pub dim: usize,
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for EuclideanSpace
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.dim }

    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        u.dot_precise(v)
    }

    /// ||v||: exact sum of squares and root at the compute tier, one rounding.
    fn norm(&self, _base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        euclidean_norm(v)
    }

    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        // component by component: a sum beyond the format is an error here
        // (the `+` of two vectors panics on it)
        let sum: Result<Vec<Fixed<S, F>>, OverflowDetected> = base.iter().zip(tangent.iter()).map(|(b, t)| b.try_add(*t)).collect();
        assert_eq!(base.len(), tangent.len(), "EuclideanSpace: dimension mismatch");
        Ok(FixedVector::from_slice(&sum?))
    }

    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let diff: Result<Vec<Fixed<S, F>>, OverflowDetected> = target.iter().zip(base.iter()).map(|(t, b)| t.try_sub(*b)).collect();
        assert_eq!(base.len(), target.len(), "EuclideanSpace: dimension mismatch");
        Ok(FixedVector::from_slice(&diff?))
    }

    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        // `FixedVector::metric_distance_safe` with every step fallible: the
        // same differences, the same exact sum of squares, the same root
        assert_eq!(p.len(), q.len(), "EuclideanSpace: dimension mismatch");
        let diff: Result<Vec<S>, OverflowDetected> = p.iter().zip(q.iter()).map(|(a, b)| a.try_sub(*b).map(|d| d.raw())).collect();
        let diff = diff?;
        let sum = kernels::exact_dot::<Fixed<S, F>>(&diff, &diff)?;
        Ok(Fixed::from_raw(kernels::sqrt_to_storage::<Fixed<S, F>>(sum)?))
    }

    fn parallel_transport(&self, _base: &FixedVector<Fixed<S, F>>, _target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        Ok(tangent.clone()) // trivial in flat space
    }
}

// ============================================================================
// n-Sphere S^n
// ============================================================================

/// The n-sphere S^n embedded as unit vectors in R^{n+1}.
///
/// Points are (n+1)-dimensional unit vectors.
/// Tangent vectors at p are orthogonal to p in R^{n+1}.
pub struct Sphere {
    pub dim: usize, // intrinsic dimension; ambient = dim + 1
}

impl Sphere {
    /// The geodesic from p to q at the compute tier: the angle
    /// `theta = atan2(|p x q|, p.q)` and the direction `w = q - (p.q / |p|^2) p`
    /// with its length. `p.q`, `|p|^2` and `|q|^2` are exact, `|p x q|^2 =
    /// |p|^2 |q|^2 - (p.q)^2` is exact before its one rounding, and the angle
    /// is scale-invariant, so stored points off the unit sphere by a unit
    /// change it by far less than a unit. acos of p.q rounded to storage (before
    /// 0.6.4) lost half the bits for close points: 1 / theta amplification of
    /// both that rounding and the stored points' distance from the sphere.
    fn geodesic<S: Storage, const F: u32>(p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<(C<S, F>, Vec<C<S, F>>, C<S, F>), OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert_eq!(p.len(), q.len(), "Sphere: dimension mismatch");
        let (pr, qr) = (raws(p), raws(q));
        let pp = kernels::exact_dot::<Fixed<S, F>>(&pr, &pr)?;
        let qq = kernels::exact_dot::<Fixed<S, F>>(&qr, &qr)?;
        if Fixed::<S, F>::compute_is_zero(&pp) || Fixed::<S, F>::compute_is_zero(&qq) {
            return Err(OverflowDetected::DomainError);
        }
        let c = kernels::exact_dot::<Fixed<S, F>>(&pr, &qr)?;
        let theta = atan2_c(sqrt_det_c(pp, qq, c, c)?, c);
        let mut w = Vec::with_capacity(p.len());
        for i in 0..p.len() {
            let along = mul_div_c(c, Fixed::<S, F>::upscale_to_compute(pr[i]), pp)?;
            w.push(c_sub(Fixed::<S, F>::upscale_to_compute(qr[i]), along)?);
        }
        let w_len = sqrt_c(dot_c(&w, &w)?);
        Ok((theta, w, w_len))
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for Sphere
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.dim }

    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        u.dot_precise(v)
    }

    /// ||v||: exact sum of squares and root at the compute tier, one rounding.
    fn norm(&self, _base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        euclidean_norm(v)
    }

    /// `cos(theta) p + sin(theta) v / theta` with `theta = |v|`: the root,
    /// sin and cos, the quotient and the sum at the compute tier, one rounding
    /// per component. (Before 0.6.4 theta, sin, cos, 1/theta and each product
    /// were rounded to storage, and 1/theta overflowed Q8.24 for |v| < 1/128.)
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let vr = raws(tangent);
        if Fixed::<S, F>::compute_is_zero(&kernels::exact_dot::<Fixed<S, F>>(&vr, &vr)?) {
            return Ok(base.clone());
        }
        let br = raws(base);
        exact_forms::settled(&exact_forms::SphereExp { p: &br, v: &vr }, || Self::exp_map_compute(base, tangent))
    }

    /// The `log_map` of the exact formula, rounded once per component.
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let (pr, qr) = (raws(base), raws(target));
        let pp = kernels::exact_dot::<Fixed<S, F>>(&pr, &pr)?;
        let qq = kernels::exact_dot::<Fixed<S, F>>(&qr, &qr)?;
        if Fixed::<S, F>::compute_is_zero(&pp) || Fixed::<S, F>::compute_is_zero(&qq) { return Err(OverflowDetected::DomainError); }
        let c = kernels::exact_dot::<Fixed<S, F>>(&pr, &qr)?;
        // parallel or antipodal points: the direction is zero
        if S::widen_product(pp, qq) == S::widen_product(c, c) { return Ok(FixedVector::<Fixed<S, F>>::new(base.len())); }
        exact_forms::settled(&exact_forms::SphereLog { p: &pr, q: &qr }, || Self::log_map_compute(base, target))
    }

    /// `atan2(|p x q|, p.q)` of the exact values, rounded once.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        let (pr, qr) = (raws(p), raws(q));
        assert_eq!(pr.len(), qr.len(), "Sphere: dimension mismatch");
        if Fixed::<S, F>::compute_is_zero(&kernels::exact_dot::<Fixed<S, F>>(&pr, &pr)?) || Fixed::<S, F>::compute_is_zero(&kernels::exact_dot::<Fixed<S, F>>(&qr, &qr)?) {
            return Err(OverflowDetected::DomainError);
        }
        Ok(exact_forms::settled(&exact_forms::SphereDistance { p: &pr, q: &qr }, || Ok(FixedVector::from_slice(&[Self::distance_compute(p, q)?])))?[0])
    }

    /// The transport of the exact formula, rounded once per component.
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let (pr, qr, vr) = (raws(base), raws(target), raws(tangent));
        let denom = c_add(Fixed::<S, F>::make_compute_int(1), kernels::exact_dot::<Fixed<S, F>>(&pr, &qr)?)?;
        if Fixed::<S, F>::compute_is_zero(&denom) { return Err(OverflowDetected::DomainError); }
        exact_forms::settled(&exact_forms::SphereTransport { p: &pr, q: &qr, v: &vr }, || Self::transport_compute(base, target, tangent))
    }
}

impl Sphere {
    fn exp_map_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        let vr = raws(tangent);
        let theta = sqrt_c(kernels::exact_dot::<Fixed<S, F>>(&vr, &vr)?);
        if Fixed::<S, F>::compute_is_zero(&theta) {
            return Ok(base.clone());
        }
        let (sin_t, cos_t) = Fixed::<S, F>::sincos_at_compute_tier(theta);
        let mut out = Vec::with_capacity(base.len());
        for i in 0..base.len() {
            let along = kernels::compute_product::<Fixed<S, F>>(cos_t, Fixed::<S, F>::upscale_to_compute(base[i].raw()))?;
            let across = mul_div_c(sin_t, Fixed::<S, F>::upscale_to_compute(vr[i]), theta)?;
            out.push(c_add(along, across)?);
        }
        down_vec(&out)
    }

    /// `theta w / |w|` from [`Sphere::geodesic`] at the compute tier (the
    /// fallback of the exact form).
    fn log_map_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        let (theta, w, w_len) = Self::geodesic(base, target)?;
        if Fixed::<S, F>::compute_is_zero(&theta) || Fixed::<S, F>::compute_is_zero(&w_len) {
            return Ok(FixedVector::<Fixed<S, F>>::new(base.len()));
        }
        let mut out = Vec::with_capacity(w.len());
        for x in &w { out.push(mul_div_c(*x, theta, w_len)?); }
        down_vec(&out)
    }

    /// `atan2(|p x q|, p.q)` at the compute tier (the fallback).
    fn distance_compute<S: Storage, const F: u32>(p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        down(Self::geodesic(p, q)?.0)
    }

    /// `v - <v, p+q> / (1 + <p,q>) (p + q)` at the compute tier (the
    /// fallback). `Err(DomainError)` for antipodal points.
    fn transport_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        let (pr, qr, vr) = (raws(base), raws(target), raws(tangent));
        let denom = c_add(Fixed::<S, F>::make_compute_int(1), kernels::exact_dot::<Fixed<S, F>>(&pr, &qr)?)?;
        if Fixed::<S, F>::compute_is_zero(&denom) {
            // Antipodal points: transport is ambiguous
            return Err(OverflowDetected::DomainError);
        }
        let num = c_add(kernels::exact_dot::<Fixed<S, F>>(&vr, &pr)?, kernels::exact_dot::<Fixed<S, F>>(&vr, &qr)?)?;
        let mut out = Vec::with_capacity(vr.len());
        for i in 0..vr.len() {
            let sum_i = c_add(Fixed::<S, F>::upscale_to_compute(pr[i]), Fixed::<S, F>::upscale_to_compute(qr[i]))?;
            out.push(c_sub(Fixed::<S, F>::upscale_to_compute(vr[i]), mul_div_c(num, sum_i, denom)?)?);
        }
        down_vec(&out)
    }
}

// ============================================================================
// Hyperbolic space H^n (hyperboloid model)
// ============================================================================

/// Hyperbolic space H^n in the hyperboloid model.
///
/// Points are (n+1)-dimensional vectors satisfying -x₀² + x₁² + ... + xₙ² = -1, x₀ > 0.
/// Uses the Minkowski inner product: <u,v>_M = -u₀v₀ + u₁v₁ + ... + uₙvₙ.
pub struct HyperbolicSpace {
    pub dim: usize, // intrinsic dimension; ambient = dim + 1
}

impl HyperbolicSpace {
    /// Minkowski inner product: <u,v>_M = -u[0]*v[0] + sum_{i>0} u[i]*v[i].
    ///
    /// Uses compute-tier accumulation for the positive part.
    fn minkowski_dot<S: Storage, const F: u32>(u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        Fixed::from_raw(kernels::round_to_storage::<Fixed<S, F>>(Self::minkowski_dot_compute(u, v)))
    }

    /// -u0 v0 + sum_{i>=1} u_i v_i as ONE compute-tier sum. On the hyperboloid
    /// the two parts nearly cancel (-x0^2 + |x|^2 = -1 with x0 large); they
    /// were rounded to storage separately before 0.6.4, which the
    /// cancellation then amplified.
    fn minkowski_dot_compute<S: Storage, const F: u32>(u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Compute<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert_eq!(u.len(), v.len());
        let n = u.len();
        if n == 0 { return Fixed::<S, F>::upscale_to_compute(Fixed::ZERO.raw()); }
        let u_raw: Vec<S> = (1..n).map(|i| u[i].raw()).collect();
        let v_raw: Vec<S> = (1..n).map(|i| v[i].raw()).collect();
        let spatial = kernels::dot_acc::<Fixed<S, F>>(&u_raw, &v_raw);
        let temporal = kernels::dot_acc::<Fixed<S, F>>(&[u[0].raw()], &[v[0].raw()]);
        Fixed::<S, F>::compute_checked_add(spatial, Fixed::<S, F>::compute_negate(temporal)).expect("Minkowski product exceeds the compute tier")
    }

    /// [`minkowski_dot_compute`](Self::minkowski_dot_compute) for the
    /// fallible maps: the same exact value, `Err(TierOverflow)` where it
    /// leaves the compute tier.
    fn try_minkowski_dot_compute<S: Storage, const F: u32>(u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Result<Compute<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        assert_eq!(u.len(), v.len());
        let n = u.len();
        if n == 0 { return Ok(Fixed::<S, F>::upscale_to_compute(Fixed::ZERO.raw())); }
        let u_raw: Vec<S> = (1..n).map(|i| u[i].raw()).collect();
        let v_raw: Vec<S> = (1..n).map(|i| v[i].raw()).collect();
        let spatial = kernels::exact_dot::<Fixed<S, F>>(&u_raw, &v_raw)?;
        let temporal = kernels::exact_dot::<Fixed<S, F>>(&[u[0].raw()], &[v[0].raw()])?;
        Fixed::<S, F>::compute_checked_add(spatial, Fixed::<S, F>::compute_checked_negate(temporal)?)
    }

    /// Minkowski norm: sqrt(<v,v>_M) for spacelike vectors (tangent vectors).
    /// For tangent vectors on H^n, <v,v>_M >= 0. Product and root at the
    /// compute tier, one rounding.
    fn minkowski_norm<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let dot = Self::minkowski_dot_compute(v, v);
        // Timelike (negative) shouldn't happen for tangent vectors: handled
        // gracefully as before, with the magnitude's root
        let dot = if Fixed::<S, F>::compute_is_negative(&dot) { Fixed::<S, F>::compute_checked_negate(dot)? } else { dot };
        // the product is exact, so the root is corrected against it: one rounding
        Ok(Fixed::from_raw(kernels::sqrt_to_storage::<Fixed<S, F>>(dot)?))
    }

    /// The geodesic from p to q at the compute tier: the distance
    /// `d = acosh(a / sqrt(PP QQ))` with `a = -<p,q>`, `PP = -<p,p>`,
    /// `QQ = -<q,q>` (all exact), formed as
    /// `ln((a + sqrt(a^2 - PP QQ)) / sqrt(PP QQ))` with `a^2 - PP QQ` exact
    /// before its one rounding, and the direction `w = q - (a / PP) p`
    /// (Minkowski-orthogonal to p) with its length `|w|_L`. The distance is
    /// scale-invariant: stored points off the hyperboloid by a unit change it
    /// by far less than a unit. acosh of `a` rounded to storage (before 0.6.4)
    /// lost half the bits for close points (1 / d amplification).
    /// `Err(DomainError)` unless p and q are timelike on the same sheet.
    fn geodesic<S: Storage, const F: u32>(p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<(C<S, F>, Vec<C<S, F>>, C<S, F>), OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert_eq!(p.len(), q.len(), "HyperbolicSpace: dimension mismatch");
        let alpha = Fixed::<S, F>::compute_checked_negate(Self::try_minkowski_dot_compute(p, q)?)?;
        let pp = Fixed::<S, F>::compute_checked_negate(Self::try_minkowski_dot_compute(p, p)?)?;
        let qq = Fixed::<S, F>::compute_checked_negate(Self::try_minkowski_dot_compute(q, q)?)?;
        let zero = Fixed::<S, F>::make_compute_int(0);
        let positive = |x: &C<S, F>| !Fixed::<S, F>::compute_is_negative(x) && !Fixed::<S, F>::compute_is_zero(x);
        if !(positive(&pp) && positive(&qq) && positive(&alpha)) {
            return Err(OverflowDetected::DomainError);
        }
        let sinh_part = sqrt_det_c(alpha, alpha, pp, qq)?;
        let scale = sqrt_c(kernels::narrow_product_to_compute::<Fixed<S, F>>(S::widen_product(pp, qq))?);
        let ratio = kernels::divide_to_compute_nearest::<Fixed<S, F>>(S::widen_product(c_add(alpha, sinh_part)?, Fixed::<S, F>::make_compute_int(1)), scale)?;
        // ratio >= 1 exactly; below 1 only by rounding, where d is 0
        let d = Fixed::<S, F>::ln_at_compute_tier(ratio);
        let d = if Fixed::<S, F>::compute_is_negative(&d) { zero } else { d };
        let (pc, qc) = (up_vec(p), up_vec(q));
        let mut w = Vec::with_capacity(p.len());
        for i in 0..p.len() {
            w.push(c_sub(qc[i], mul_div_c(alpha, pc[i], pp)?)?);
        }
        let w_len = sqrt_c(mdot_c(&w, &w)?);
        Ok((d, w, w_len))
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for HyperbolicSpace
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.dim }

    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        Self::minkowski_dot(u, v)
    }

    fn norm(&self, _base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        Self::minkowski_norm(v).unwrap_or(Fixed::ZERO)
    }

    /// `cosh(theta) p + sinh(theta) v / theta` with `theta = |v|_L`: the
    /// root, the shared exp pair, the quotient and the sum at the compute
    /// tier, one rounding per component. (Before 0.6.4 theta, sinh, cosh,
    /// 1/theta and each product were rounded to storage.)
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let theta_sq = Self::try_minkowski_dot_compute(tangent, tangent)?;
        if Fixed::<S, F>::compute_is_zero(&theta_sq) { return Ok(base.clone()); }
        let (br, vr) = (raws(base), raws(tangent));
        let timelike = Fixed::<S, F>::compute_is_negative(&theta_sq);
        exact_forms::settled(&exact_forms::HypExp { p: &br, v: &vr, timelike }, || Self::exp_map_compute(base, tangent))
    }

    /// The `log_map` of the exact formula, rounded once per component.
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        match Self::degenerate(base, target)? {
            true => Ok(FixedVector::<Fixed<S, F>>::new(base.len())),
            false => exact_forms::settled(&exact_forms::HypLog { p: &raws(base), q: &raws(target) }, || Self::log_map_compute(base, target)),
        }
    }

    /// `acosh(-<p,q> / sqrt(<p,p> <q,q>))` of the exact values, rounded once.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        if Self::degenerate(p, q)? { return Ok(Fixed::ZERO); }
        Ok(exact_forms::settled(&exact_forms::HypDistance { p: &raws(p), q: &raws(q) }, || Ok(FixedVector::from_slice(&[Self::distance_compute(p, q)?])))?[0])
    }

    /// The transport of the exact formula, rounded once per component.
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if Self::degenerate(base, target)? { return Ok(tangent.clone()); }
        exact_forms::settled(&exact_forms::HypTransport { p: &raws(base), q: &raws(target), v: &raws(tangent) }, || Self::transport_compute(base, target, tangent))
    }
}

impl HyperbolicSpace {
    /// `Err(DomainError)` unless p and q are timelike on the same sheet;
    /// `true` when they are proportional (distance zero, direction zero),
    /// decided exactly: `<p,q>^2 = <p,p><q,q>`.
    fn degenerate<S: Storage, const F: u32>(p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<bool, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        assert_eq!(p.len(), q.len(), "HyperbolicSpace: dimension mismatch");
        let alpha = Fixed::<S, F>::compute_checked_negate(Self::try_minkowski_dot_compute(p, q)?)?;
        let pp = Fixed::<S, F>::compute_checked_negate(Self::try_minkowski_dot_compute(p, p)?)?;
        let qq = Fixed::<S, F>::compute_checked_negate(Self::try_minkowski_dot_compute(q, q)?)?;
        let positive = |x: &C<S, F>| !Fixed::<S, F>::compute_is_negative(x) && !Fixed::<S, F>::compute_is_zero(x);
        if !(positive(&pp) && positive(&qq) && positive(&alpha)) { return Err(OverflowDetected::DomainError); }
        Ok(S::widen_product(alpha, alpha) == S::widen_product(pp, qq))
    }

    fn exp_map_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        let tc = up_vec(tangent);
        let theta_sq = Self::try_minkowski_dot_compute(tangent, tangent)?;
        // Timelike (negative) shouldn't happen for tangent vectors: handled
        // gracefully as before, with the magnitude's root
        let theta = sqrt_c(if Fixed::<S, F>::compute_is_negative(&theta_sq) { Fixed::<S, F>::compute_checked_negate(theta_sq)? } else { theta_sq });
        if Fixed::<S, F>::compute_is_zero(&theta) {
            return Ok(base.clone());
        }
        let (sinh_t, cosh_t) = sinhcosh_c(theta)?;
        let mut out = Vec::with_capacity(base.len());
        for i in 0..base.len() {
            let along = kernels::compute_product::<Fixed<S, F>>(cosh_t, Fixed::<S, F>::upscale_to_compute(base[i].raw()))?;
            out.push(c_add(along, mul_div_c(sinh_t, tc[i], theta)?)?);
        }
        down_vec(&out)
    }

    /// `d w / |w|_L` from [`HyperbolicSpace::geodesic`] at the compute tier
    /// (the fallback).
    fn log_map_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        let (d, w, w_len) = Self::geodesic(base, target)?;
        if Fixed::<S, F>::compute_is_zero(&d) || Fixed::<S, F>::compute_is_zero(&w_len) {
            return Ok(FixedVector::<Fixed<S, F>>::new(base.len()));
        }
        let mut out = Vec::with_capacity(w.len());
        for x in &w { out.push(mul_div_c(*x, d, w_len)?); }
        down_vec(&out)
    }

    /// `acosh(-<p,q> / sqrt(<p,p> <q,q>))` at the compute tier (the fallback).
    fn distance_compute<S: Storage, const F: u32>(p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        down(Self::geodesic(p, q)?.0)
    }

    /// `v + <v,u>_L (sinh(d) p + (cosh(d) - 1) u)` with `u = w / |w|_L` the
    /// unit direction and `d` the distance of [`HyperbolicSpace::geodesic`]:
    /// everything at the compute tier, one rounding per component. (Before
    /// 0.6.4 it went through the rounded log map and its norm, 1/theta, and
    /// each rounded product: about twelve storage roundings.)
    fn transport_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
    {
        let (d, w, w_len) = Self::geodesic(base, target)?;
        if Fixed::<S, F>::compute_is_zero(&d) || Fixed::<S, F>::compute_is_zero(&w_len) {
            return Ok(tangent.clone());
        }
        let one = Fixed::<S, F>::make_compute_int(1);
        let vc = up_vec(tangent);
        // <v, u>_L = <v, w>_L / |w|_L: the product exact, one rounding
        let vw = kernels::exact_dot_compute::<Fixed<S, F>>(&vc[1..], &w[1..])?.add_exact(-S::widen_product(vc[0], w[0]))?;
        let coeff = kernels::divide_to_compute_nearest::<Fixed<S, F>>(vw, w_len)?;
        let (sinh_d, cosh_d) = sinhcosh_c(d)?;
        let cosh_m1 = c_sub(cosh_d, one)?;
        let mut out = Vec::with_capacity(vc.len());
        for i in 0..vc.len() {
            let u_i = mul_div_c(w[i], one, w_len)?;
            let dir = c_add(kernels::compute_product::<Fixed<S, F>>(sinh_d, Fixed::<S, F>::upscale_to_compute(base[i].raw()))?, kernels::compute_product::<Fixed<S, F>>(cosh_m1, u_i)?)?;
            out.push(c_add(vc[i], kernels::compute_product::<Fixed<S, F>>(coeff, dir)?)?);
        }
        down_vec(&out)
    }
}

// ============================================================================
// L3C: SPD manifold Sym⁺(n), symmetric positive-definite matrices
// ============================================================================

/// The manifold of n×n symmetric positive-definite matrices.
///
/// Points are SPD matrices (stored as FixedMatrix<Fixed<S, F>>).
/// Tangent vectors are symmetric matrices (same storage).
///
/// **Riemannian metric at P:**
///   <U, V>_P = tr(P⁻¹ U P⁻¹ V)
///
/// **Geodesics (closed-form via matrix functions):**
///   exp_P(V) = P^½ expm(P^{-½} V P^{-½}) P^½
///   log_P(Q) = P^½ logm(P^{-½} Q P^{-½}) P^½
///
/// **FASC-UGOD integration:** exp_map, log_map, distance and transport run
/// the compute-tier matrix square root, inverse, products and expm / logm as
/// one ComputeMatrix<Fixed<S, F>> chain with a single downscale per entry at the end
/// (since 0.6.4; before, P^1/2 and its inverse were rounded to storage).
pub struct SPDManifold {
    pub n: usize,
}

/// Pack a symmetric matrix into a vector (upper triangle, row-major).
/// Dimension: n*(n+1)/2.
fn sym_to_vec<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let n = m.rows();
    let dim = n * (n + 1) / 2;
    let mut v = FixedVector::<Fixed<S, F>>::new(dim);
    let mut k = 0;
    for i in 0..n {
        for j in i..n {
            v[k] = m.get(i, j);
            k += 1;
        }
    }
    v
}

/// Unpack a vector into a symmetric matrix.
fn vec_to_sym<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>, n: usize) -> FixedMatrix<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut m = FixedMatrix::<Fixed<S, F>>::new(n, n);
    let mut k = 0;
    for i in 0..n {
        for j in i..n {
            m.set(i, j, v[k]);
            m.set(j, i, v[k]); // symmetric
            k += 1;
        }
    }
    m
}

impl SPDManifold {
    /// P^1/2 and P^-1/2 at the compute tier (Denman-Beavers, then a
    /// compute-tier LU inverse), no storage rounding. `Err(DomainError)` for a
    /// base point that is not positive definite (Cholesky check).
    fn sqrt_and_inv_sqrt<S: Storage, const F: u32>(p: &FixedMatrix<Fixed<S, F>>) -> Result<(ComputeMatrix<Fixed<S, F>>, ComputeMatrix<Fixed<S, F>>), OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        cholesky_decompose(p)?;
        let sqrt_p = matrix_sqrt_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(p))?;
        let inv_sqrt_p = compute_lu_decompose(&sqrt_p)?.inverse()?;
        Ok((sqrt_p, inv_sqrt_p))
    }

    /// P^-1 at the compute tier.
    fn inverse_compute<S: Storage, const F: u32>(p: &FixedMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        compute_lu_decompose(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(p))?.inverse()
    }

    /// tr(A B) of compute matrices: the products exact, one rounding.
    fn trace_of_product<S: Storage, const F: u32>(a: &ComputeMatrix<Fixed<S, F>>, b: &ComputeMatrix<Fixed<S, F>>) -> Result<C<S, F>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = a.rows();
        let mut x = Vec::with_capacity(n * n);
        let mut y = Vec::with_capacity(n * n);
        for i in 0..n {
            for j in 0..n {
                x.push(a.get(i, j));
                y.push(b.get(j, i));
            }
        }
        dot_c(&x, &y)
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for SPDManifold
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize {
        // Intrinsic dimension of Sym⁺(n) = n*(n+1)/2
        self.n * (self.n + 1) / 2
    }

    /// `tr(P⁻¹ U P⁻¹ V)`, correctly rounded (nearest, ties toward +infinity):
    /// the value is rational in the entries, evaluated through the exact tree
    /// evaluation (elimination and products with a carried bound, growing
    /// precision near a rounding boundary). Panics if P is singular (it fell
    /// back to the identity metric silently before 0.6.4). (Through 0.7.8 the
    /// inverse was rounded to the compute tier first: about 4 results in
    /// 1,000 were not the nearest value.)
    fn inner_product(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        u: &FixedVector<Fixed<S, F>>,
        v: &FixedVector<Fixed<S, F>>,
    ) -> Fixed<S, F> {
        match exact_forms::spd_form(self.n, base, u, v, false) {
            Some(Ok(x)) => return x,
            Some(Err(OverflowDetected::DivisionByZero)) => panic!("SPDManifold::inner_product: base point is singular"),
            Some(Err(_)) => panic!("SPDManifold::inner_product exceeds the storage range"),
            None => {}
        }
        let p_inv = Self::inverse_compute(&vec_to_sym(base, self.n))
            .expect("SPDManifold::inner_product: base point is singular");
        let a = p_inv.mat_mul(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(u, self.n)));
        let b = p_inv.mat_mul(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(v, self.n)));
        down(Self::trace_of_product(&a, &b).expect("SPDManifold::inner_product exceeds the compute tier"))
            .expect("SPDManifold::inner_product exceeds the storage range")
    }

    /// `sqrt(tr((P⁻¹ V)^2))`, correctly rounded through the exact tree
    /// evaluation, as [`inner_product`](Manifold::inner_product).
    fn norm(&self, base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        match exact_forms::spd_form(self.n, base, v, v, true) {
            Some(Ok(x)) => return x,
            Some(Err(OverflowDetected::DivisionByZero)) => panic!("SPDManifold::norm: base point is singular"),
            Some(Err(_)) => panic!("SPDManifold::norm exceeds the storage range"),
            None => {}
        }
        let p_inv = Self::inverse_compute(&vec_to_sym(base, self.n))
            .expect("SPDManifold::norm: base point is singular");
        let a = p_inv.mat_mul(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(v, self.n)));
        down(sqrt_c(Self::trace_of_product(&a, &a).expect("SPDManifold::norm exceeds the compute tier")))
            .expect("SPDManifold::norm exceeds the storage range")
    }

    /// `P^1/2 expm(P^-1/2 V P^-1/2) P^1/2`, correctly rounded per entry (nearest, ties
    /// toward +infinity): one evaluation on the certified matrix functions
    /// through the exact tree evaluation (`exact_forms::Spd`). Where no
    /// precision reaches the certificate (not observed) the compute-tier form
    /// answers, within 1 unit. (Through 0.7.8: the compute-tier form.)
    fn exp_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        cholesky_decompose(&vec_to_sym(base, self.n))?;
        exact_forms::spd_map(self.n, exact_forms::SpdMap::Exp, base, tangent, None, || {
            let (sqrt_p, inv_sqrt_p) = Self::sqrt_and_inv_sqrt(&vec_to_sym(base, self.n))?;
            let v = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(tangent, self.n));
            let inner = inv_sqrt_p.try_mat_mul(&v)?.try_mat_mul(&inv_sqrt_p)?;
            let result = sqrt_p.try_mat_mul(&matrix_exp_compute(&inner)?)?.try_mat_mul(&sqrt_p)?;
            Ok(sym_to_vec(&down_matrix(&result)?))
        })
    }

    /// `P^1/2 logm(P^-1/2 Q P^-1/2) P^1/2`, correctly rounded per entry (nearest, ties
    /// toward +infinity): one evaluation on the certified matrix functions
    /// through the exact tree evaluation (`exact_forms::Spd`). Where no
    /// precision reaches the certificate (not observed) the compute-tier form
    /// answers, within 1 unit. (Through 0.7.8: the compute-tier form.)
    fn log_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        cholesky_decompose(&vec_to_sym(base, self.n))?;
        if base.as_slice().iter().zip(target.as_slice()).all(|(a, b)| a.raw() == b.raw()) && base.len() == target.len() {
            return Ok(FixedVector::new(base.len()));
        }
        exact_forms::spd_map(self.n, exact_forms::SpdMap::Log, base, target, None, || {
            let (sqrt_p, inv_sqrt_p) = Self::sqrt_and_inv_sqrt(&vec_to_sym(base, self.n))?;
            let q = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(target, self.n));
            let inner = inv_sqrt_p.try_mat_mul(&q)?.try_mat_mul(&inv_sqrt_p)?;
            let result = sqrt_p.try_mat_mul(&matrix_log_compute(&inner)?)?.try_mat_mul(&sqrt_p)?;
            Ok(sym_to_vec(&down_matrix(&result)?))
        })
    }

    /// `||logm(P^-1/2 Q P^-1/2)||_F` (= `||log_P(Q)||_P`), correctly rounded (nearest, ties
    /// toward +infinity): one evaluation on the certified matrix functions
    /// through the exact tree evaluation (`exact_forms::Spd`). Where no
    /// precision reaches the certificate (not observed) the compute-tier form
    /// answers, within 1 unit. (Through 0.7.8: the compute-tier form.)
    fn distance(
        &self,
        p: &FixedVector<Fixed<S, F>>,
        q: &FixedVector<Fixed<S, F>>,
    ) -> Result<Fixed<S, F>, OverflowDetected> {
        cholesky_decompose(&vec_to_sym(p, self.n))?;
        if p.len() == q.len() && p.as_slice().iter().zip(q.as_slice()).all(|(a, b)| a.raw() == b.raw()) {
            return Ok(Fixed::ZERO);
        }
        let d = exact_forms::spd_map(self.n, exact_forms::SpdMap::Distance, p, q, None, || {
            let (_, inv_sqrt_p) = Self::sqrt_and_inv_sqrt(&vec_to_sym(p, self.n))?;
            let q = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(q, self.n));
            let log_inner = matrix_log_compute(&inv_sqrt_p.try_mat_mul(&q)?.try_mat_mul(&inv_sqrt_p)?)?;
            Ok(FixedVector::from_slice(&[down(sqrt_c(frobenius_sq_c(&log_inner)?))?]))
        })?;
        Ok(d[0])
    }

    /// `E V Eᵀ` with `E = (Q P⁻¹)^1/2`, correctly rounded per entry (nearest, ties
    /// toward +infinity): one evaluation on the certified matrix functions
    /// through the exact tree evaluation (`exact_forms::Spd`). Where no
    /// precision reaches the certificate (not observed) the compute-tier form
    /// answers, within 1 unit. (Through 0.7.8: the compute-tier form.)
    fn parallel_transport(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let p = vec_to_sym(base, self.n);
        cholesky_decompose(&p)?;
        exact_forms::spd_map(self.n, exact_forms::SpdMap::Transport, base, target, Some(tangent), || {
            let q = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(target, self.n));
            let v = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&vec_to_sym(tangent, self.n));
            let e = matrix_sqrt_compute(&q.try_mat_mul(&Self::inverse_compute(&p)?)?)?;
            let result = e.try_mat_mul(&v)?.try_mat_mul(&e.transpose())?;
            Ok(sym_to_vec(&down_matrix(&result)?))
        })
    }
}

// ============================================================================
// L3C: Grassmannian Gr(k, n), k-dimensional subspaces of R^n
// ============================================================================

/// The Grassmann manifold Gr(k, n): k-dimensional subspaces of R^n.
///
/// Points are represented as n×k matrices Q with orthonormal columns (QᵀQ = I_k).
/// Two points Q₁ and Q₂ represent the same subspace if Q₁ = Q₂ R for some
/// orthogonal R ∈ O(k). The manifold operations work modulo this equivalence.
///
/// **Points stored as:** flattened n*k FixedVector<Fixed<S, F>> (column-major).
///
/// **Geodesics via SVD:**
///   exp_Q(Δ) where Δ is tangent (QᵀΔ = 0):
///     thin SVD: Δ = U Σ Vᵀ, then exp_Q(Δ) = Q V cos(Σ) + U sin(Σ)
///   log_Q(Q') = U Θ Vᵀ where Θ = diag(arctan(σ_i))
///     from thin SVD of (I - QQᵀ)Q' (QᵀQ')⁻¹
///
/// **FASC-UGOD integration:** the SVD from L1B supplies only the right
/// singular vectors (of `Q1ᵀQ2` for log, distance and transport, of the
/// tangent for exp), which a compute-tier Jacobi refinement then corrects;
/// angles, directions and products stay at the compute tier with one
/// rounding per output entry. The SVD's input is still rounded to storage.
pub struct Grassmannian {
    pub k: usize, // subspace dimension
    pub n: usize, // ambient dimension
}

impl Grassmannian {
    /// Pack an n×k matrix into an n*k FixedVector<Fixed<S, F>> (column-major).
    fn mat_to_vec<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let len = m.rows() * m.cols();
        let mut v = FixedVector::<Fixed<S, F>>::new(len);
        let mut idx = 0;
        for c in 0..m.cols() {
            for r in 0..m.rows() {
                v[idx] = m.get(r, c);
                idx += 1;
            }
        }
        v
    }

    /// Unpack an n*k FixedVector<Fixed<S, F>> into an n×k matrix (column-major).
    fn vec_to_mat<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>, n: usize, k: usize) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let mut m = FixedMatrix::<Fixed<S, F>>::new(n, k);
        let mut idx = 0;
        for c in 0..k {
            for r in 0..n {
                m.set(r, c, v[idx]);
                idx += 1;
            }
        }
        m
    }

    /// Project matrix onto the tangent space at Q: Δ - Q(QᵀΔ).
    /// Compute-tier chain: single downscale at end.
    #[allow(dead_code)]
    fn project_tangent<S: Storage, const F: u32>(q: &FixedMatrix<Fixed<S, F>>, delta: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let q_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(q);
        let delta_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(delta);
        let qt_delta_c = q_c.transpose().try_mat_mul(&delta_c)?;
        delta_c.try_sub(&q_c.try_mat_mul(&qt_delta_c)?)?.try_to_fixed_matrix()
    }
}

/// The logarithm of Q2 at Q1 in factored form, at the compute tier:
/// `log = U diag(theta) Aᵀ`.
struct GrassmannLog<T: FixedNum> {
    /// n x k, column i = `P_i / |P_i|` (zero where `P_i` is zero).
    u: ComputeMatrix<T>,
    /// Principal angles `theta_i = atan2(|P_i|, |C_i|)`.
    theta: Vec<Compute<T>>,
    /// k x k, column i = `C_i / |C_i|`.
    a: ComputeMatrix<T>,
}

impl Grassmannian {
    /// Column norms of a compute matrix: exact sums of squares, root at the
    /// compute tier.
    fn column_norms<S: Storage, const F: u32>(m: &ComputeMatrix<Fixed<S, F>>) -> Result<Vec<C<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        (0..m.cols()).map(|c| { let col = m.col_vec(c); Ok(sqrt_c(dot_c(&col, &col)?)) }).collect()
    }

    /// `log_Q1(Q2)` at the compute tier from the CS decomposition. With
    /// `Q1ᵀ Q2 = A Σ Bᵀ` (SVD), the columns of `C = Q1ᵀ Q2 B` and of
    /// `P = (I - Q1 Q1ᵀ) Q2 B` have norms `cos theta_i` and `sin theta_i`, so
    /// `theta_i = atan2(|P_i|, |C_i|)` (well conditioned for close and for
    /// orthogonal subspaces) and `log = U diag(theta) Aᵀ` with `U_i = P_i/|P_i|`,
    /// `A_i = C_i/|C_i|`: the standard `U atan(S) Vᵀ` of
    /// `(I - Q1 Q1ᵀ) Q2 (Q1ᵀ Q2)^-1`. Only B comes from the SVD, whose input
    /// `Q1ᵀ Q2` and output are still at storage precision; the angles depend
    /// on B's accuracy to second order. Before 0.6.4 the angles paired the
    /// i-th largest sine with the i-th largest cosine (wrong for k >= 2 with
    /// distinct angles), the log used `B` where `A` belongs (sign wrong for
    /// k = 1 when `Q1ᵀ Q2 < 0`), and the distance took acos of the storage
    /// singular values.
    fn log_parts<S: Storage, const F: u32>(&self, q1: &FixedMatrix<Fixed<S, F>>, q2: &FixedMatrix<Fixed<S, F>>) -> Result<GrassmannLog<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let q1_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(q1);
        let q2_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(q2);
        let cross = q1_c.transpose().try_mat_mul(&q2_c)?; // k×k at compute tier
        let svd = svd_decompose(&down_matrix(&cross)?)?; // storage input to the SVD
        let b = Self::jacobi_refine(&cross.transpose().try_mat_mul(&cross)?,
            ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&svd.vt.transpose()))?;
        let y = q2_c.try_mat_mul(&b)?;
        let c = q1_c.transpose().try_mat_mul(&y)?;
        let perp = y.sub(&q1_c.try_mat_mul(&c)?);
        let (sin_norms, cos_norms) = (Self::column_norms(&perp)?, Self::column_norms(&c)?);
        let k = c.cols();
        let one = Fixed::<S, F>::make_compute_int(1);
        let mut u = ComputeMatrix::<Fixed<S, F>>::new(perp.rows(), k);
        let mut a = ComputeMatrix::<Fixed<S, F>>::new(k, k);
        let mut theta = Vec::with_capacity(k);
        for i in 0..k {
            theta.push(atan2_c(sin_norms[i], cos_norms[i]));
            if !Fixed::<S, F>::compute_is_zero(&sin_norms[i]) {
                for r in 0..perp.rows() { u.set(r, i, mul_div_c(perp.get(r, i), one, sin_norms[i])?); }
            }
            if Fixed::<S, F>::compute_is_zero(&cos_norms[i]) {
                // orthogonal direction: A_i from the SVD's left vectors
                for r in 0..k { a.set(r, i, Fixed::<S, F>::upscale_to_compute(svd.u.get(r, i).raw())); }
            } else {
                for r in 0..k { a.set(r, i, mul_div_c(c.get(r, i), one, cos_norms[i])?); }
            }
        }
        Ok(GrassmannLog::<Fixed<S, F>> { u, theta, a })
    }

    /// Rotate the columns of `b` (an orthogonal k×k start, e.g. an SVD's V)
    /// until `bᵀ N b` is diagonal, for a symmetric k×k compute matrix `N`:
    /// cyclic Jacobi at the compute tier, each rotation from `bᵀ N b` formed
    /// afresh. The SVD's vectors come from a storage-rounded input and are
    /// only as accurate as its convergence bound; for nearly equal singular
    /// values (close subspaces) that mixed the principal directions (7 units
    /// in the distance at Q8.24 before this refinement). Rotations are
    /// `t = g / (d + sign(d) sqrt(d^2 + g^2))`, `c = 1 / sqrt(1 + t^2)`,
    /// `s = t c` with `g = G_ij`, `d = (G_jj - G_ii) / 2`: no overflow.
    fn jacobi_refine<S: Storage, const F: u32>(nm: &ComputeMatrix<Fixed<S, F>>, mut b: ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let k = b.cols();
        let one = Fixed::<S, F>::make_compute_int(1);
        for _sweep in 0..6 {
            let mut rotated = false;
            for i in 0..k {
                for j in (i + 1)..k {
                    let bi = b.col_vec(i);
                    let bj = b.col_vec(j);
                    let (ni, nj) = (nm.try_mul_vector_compute(&bi)?, nm.try_mul_vector_compute(&bj)?);
                    let gij = dot_c(&bi, &nj)?;
                    if Fixed::<S, F>::compute_is_zero(&gij) { continue; }
                    rotated = true;
                    let d = Fixed::<S, F>::compute_halve(Fixed::<S, F>::compute_checked_subtract(dot_c(&bj, &nj)?, dot_c(&bi, &ni)?)?);
                    let root = sqrt_det_c(d, d, Fixed::<S, F>::compute_checked_negate(gij)?, gij)?;
                    let den = if Fixed::<S, F>::compute_is_negative(&d) { Fixed::<S, F>::compute_checked_subtract(d, root)? } else { c_add(d, root)? };
                    let t = mul_div_c(gij, one, den)?;
                    let c = mul_div_c(one, one, sqrt_c(c_add(one, kernels::compute_product::<Fixed<S, F>>(t, t)?)?))?;
                    let s = kernels::compute_product::<Fixed<S, F>>(t, c)?;
                    for r in 0..b.rows() {
                        let (x, y) = (bi[r], bj[r]);
                        b.set(r, i, Fixed::<S, F>::compute_checked_subtract(kernels::compute_product::<Fixed<S, F>>(c, x)?, kernels::compute_product::<Fixed<S, F>>(s, y)?)?);
                        b.set(r, j, c_add(kernels::compute_product::<Fixed<S, F>>(s, x)?, kernels::compute_product::<Fixed<S, F>>(c, y)?)?);
                    }
                }
            }
            if !rotated { break; }
        }
        Ok(b)
    }

    /// A k×k diagonal compute matrix.
    fn diag<S: Storage, const F: u32>(d: &[C<S, F>]) -> ComputeMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let zero = Fixed::<S, F>::make_compute_int(0);
        ComputeMatrix::<Fixed<S, F>>::from_fn(d.len(), d.len(), |r, c| if r == c { d[r] } else { zero })
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for Grassmannian
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize {
        // Intrinsic dimension of Gr(k,n) = k*(n-k)
        self.k * (self.n - self.k)
    }

    fn inner_product(
        &self,
        _base: &FixedVector<Fixed<S, F>>,
        u: &FixedVector<Fixed<S, F>>,
        v: &FixedVector<Fixed<S, F>>,
    ) -> Fixed<S, F> {
        // Canonical metric: <U, V> = tr(UᵀV): compute-tier chain, single downscale at trace
        let u_mat = Self::vec_to_mat(u, self.n, self.k);
        let v_mat = Self::vec_to_mat(v, self.n, self.k);
        let u_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&u_mat);
        let v_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&v_mat);
        u_c.transpose().mat_mul(&v_c).trace_compute()
    }

    /// ||V||_F: exact sum of squares and root at the compute tier, one rounding.
    fn norm(&self, _base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        euclidean_norm(v)
    }

    /// `Q cos(S) + Δ sinc(S)` with `S² = ΔᵀΔ`, correctly rounded per entry
    /// (nearest, ties toward +infinity) through the exact tree evaluation
    /// (`exact_forms::Gr`: power series in `ΔᵀΔ` with bounded remainders, no
    /// SVD). Where that does not decide, the SVD form below answers:
    /// `Q V cos(Σ) Vᵀ + Δ V sinc(Σ) Vᵀ` for the thin SVD `Δ = U Σ Vᵀ`, with
    /// `Δ V` (= `U Σ`) and `σ_i = |(Δ V)_i|` formed at the compute tier from
    /// the exact tangent, sin and cos at the compute tier, and one rounding
    /// per entry. V is the SVD's (storage precision); U and Σ are not used.
    fn exp_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = exact_forms::gr_map(self.n, self.k, exact_forms::GrMap::Exp, base, tangent, None) { return r; }
        let q = Self::vec_to_mat(base, self.n, self.k);
        let delta = Self::vec_to_mat(tangent, self.n, self.k);
        let svd = svd_decompose(&delta)?;
        let delta_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&delta);
        let v = Self::jacobi_refine(&delta_c.transpose().try_mat_mul(&delta_c)?,
            ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&svd.vt.transpose()))?;
        let dv = delta_c.try_mat_mul(&v)?; // U Σ
        let sigma = Self::column_norms(&dv)?;
        let one = Fixed::<S, F>::make_compute_int(1);
        let (mut cos_d, mut sinc_d) = (Vec::with_capacity(self.k), Vec::with_capacity(self.k));
        for s in &sigma {
            let (sin_s, cos_s) = Fixed::<S, F>::sincos_at_compute_tier(*s);
            cos_d.push(cos_s);
            sinc_d.push(if Fixed::<S, F>::compute_is_zero(s) { one } else { mul_div_c(sin_s, one, *s)? });
        }
        let vt = v.transpose();
        let q_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&q);
        let term1 = q_c.try_mat_mul(&v)?.try_mat_mul(&Self::diag(&cos_d))?.try_mat_mul(&vt)?;
        let term2 = dv.try_mat_mul(&Self::diag(&sinc_d))?.try_mat_mul(&vt)?;
        Ok(Self::mat_to_vec(&down_matrix(&term1.try_add(&term2)?)?))
    }

    /// `L h(LᵀL)` with `L = (Q2 - Q1 M) M⁻¹`, `M = Q1ᵀQ2`, `h(x) = atan(√x)/√x`
    /// (the standard `U atan(Σ) Vᵀ` written as a matrix function of the frames
    /// as stored), correctly rounded per entry through the exact tree
    /// evaluation (`exact_forms::Gr`). Zero between a point and itself. Where
    /// that does not decide (orthogonal subspaces), the form below answers:
    /// `U diag(theta) Aᵀ` from the shared principal-angle step, one rounding per entry.
    fn log_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let same = base.len() == target.len() && (0..base.len()).all(|i| base[i].raw() == target[i].raw());
        if same { return Ok(FixedVector::new(base.len())); }
        if let Some(r) = exact_forms::gr_map(self.n, self.k, exact_forms::GrMap::Log, base, target, None) { return r; }
        let q1 = Self::vec_to_mat(base, self.n, self.k);
        let q2 = Self::vec_to_mat(target, self.n, self.k);
        let log = self.log_parts(&q1, &q2)?;
        let result = log.u.try_mat_mul(&Self::diag(&log.theta))?.try_mat_mul(&log.a.transpose())?;
        Ok(Self::mat_to_vec(&down_matrix(&result)?))
    }

    /// `sqrt(sum theta_i^2)` of the principal angles of
    /// the shared principal-angle step: sum exact, root at the compute tier, one rounding.
    fn distance(
        &self,
        p: &FixedVector<Fixed<S, F>>,
        q: &FixedVector<Fixed<S, F>>,
    ) -> Result<Fixed<S, F>, OverflowDetected> {
        if p.len() == q.len() && (0..p.len()).all(|i| p[i].raw() == q[i].raw()) { return Ok(Fixed::ZERO); }
        if let Some(r) = exact_forms::gr_map(self.n, self.k, exact_forms::GrMap::Distance, p, q, None) { return r.map(|v| v[0]); }
        let q1 = Self::vec_to_mat(p, self.n, self.k);
        let q2 = Self::vec_to_mat(q, self.n, self.k);
        let theta = self.log_parts(&q1, &q2)?.theta;
        down(sqrt_c(dot_c(&theta, &theta)?))
    }

    /// Transport along the geodesic with `log_Q1(Q2) = U Θ Aᵀ`:
    /// `PT(Δ) = Δ - Q1 A sin(Θ) Uᵀ Δ + U (cos(Θ) - I) Uᵀ Δ`, the factors from
    /// the shared principal-angle step and the products at the compute tier, one
    /// rounding per entry. (Before 0.6.4 it took a second SVD of the rounded
    /// log map, whose angles were paired wrongly for k >= 2.)
    fn parallel_transport(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let same = base.len() == target.len() && (0..base.len()).all(|i| base[i].raw() == target[i].raw());
        if same { return Ok(tangent.clone()); }
        if let Some(r) = exact_forms::gr_map(self.n, self.k, exact_forms::GrMap::Transport, base, target, Some(tangent)) { return r; }
        let q1 = Self::vec_to_mat(base, self.n, self.k);
        let q2 = Self::vec_to_mat(target, self.n, self.k);
        let log = self.log_parts(&q1, &q2)?;
        let one = Fixed::<S, F>::make_compute_int(1);
        let (mut sin_d, mut cos_m1) = (Vec::with_capacity(self.k), Vec::with_capacity(self.k));
        for t in &log.theta {
            let (s, c) = Fixed::<S, F>::sincos_at_compute_tier(*t);
            sin_d.push(s);
            cos_m1.push(Fixed::<S, F>::compute_checked_subtract(c, one)?);
        }
        let q1_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&q1);
        let delta_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&Self::vec_to_mat(tangent, self.n, self.k));
        let ut_delta = log.u.transpose().try_mat_mul(&delta_c)?;
        let along = q1_c.try_mat_mul(&log.a)?.try_mat_mul(&Self::diag(&sin_d))?.try_mat_mul(&ut_delta)?;
        let within = log.u.try_mat_mul(&Self::diag(&cos_m1))?.try_mat_mul(&ut_delta)?;
        let result = delta_c.try_sub(&along)?.try_add(&within)?;
        Ok(Self::mat_to_vec(&down_matrix(&result)?))
    }
}

// ============================================================================
// L3C: Stiefel manifold St(k, n), orthonormal k-frames in R^n
// ============================================================================

/// The Stiefel manifold St(k, n): orthonormal k-frames in R^n.
///
/// Points are n×k matrices Q with QᵀQ = I_k (orthonormal columns).
/// Unlike Grassmannian, two points Q₁ ≠ Q₂ even if they span the same subspace.
///
/// **Points stored as:** flattened n*k FixedVector<Fixed<S, F>> (column-major).
///
/// **Geodesics via QR retraction:**
///   exp_Q(Δ) ≈ qr(Q + Δ).Q: the Q factor of QR decomposition.
///   This is a first-order retraction, not the exact Riemannian exponential,
///   but preserves the orthonormality constraint exactly (QR produces orthonormal Q).
///
/// **FASC-UGOD integration:** QR decomposition uses Householder reflections with
/// compute_tier_dot_raw for all inner products. The retraction preserves
/// orthonormality to machine precision (structural guarantee, not iterative).
pub struct StiefelManifold {
    pub k: usize, // frame dimension (number of columns)
    pub n: usize, // ambient dimension (number of rows)
}

/// Pack an n×k matrix into an n*k FixedVector<Fixed<S, F>> (column-major).
fn stiefel_mat_to_vec<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let len = m.rows() * m.cols();
    let mut v = FixedVector::<Fixed<S, F>>::new(len);
    let mut idx = 0;
    for c in 0..m.cols() {
        for r in 0..m.rows() {
            v[idx] = m.get(r, c);
            idx += 1;
        }
    }
    v
}

/// Unpack an n*k FixedVector<Fixed<S, F>> into an n×k matrix (column-major).
fn stiefel_vec_to_mat<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>, n: usize, k: usize) -> FixedMatrix<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut m = FixedMatrix::<Fixed<S, F>>::new(n, k);
    let mut idx = 0;
    for c in 0..k {
        for r in 0..n {
            m.set(r, c, v[idx]);
            idx += 1;
        }
    }
    m
}

impl StiefelManifold {
    /// Project a matrix onto the tangent space at Q.
    ///
    /// Tangent vectors Δ satisfy: QᵀΔ + ΔᵀQ = 0 (skew-symmetric QᵀΔ).
    /// Projection: Δ_tangent = Δ - Q · sym(QᵀΔ) where sym(A) = (A+Aᵀ)/2.
    ///
    /// Compute-tier chain: single downscale at end.
    fn project_tangent<S: Storage, const F: u32>(q: &FixedMatrix<Fixed<S, F>>, delta: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        Self::project_tangent_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(q), &ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(delta))?
            .try_to_fixed_matrix()
    }

    /// [`StiefelManifold::project_tangent`] on compute matrices, not narrowed.
    fn project_tangent_compute<S: Storage, const F: u32>(q_c: &ComputeMatrix<Fixed<S, F>>, delta_c: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let qt_delta_c = q_c.transpose().try_mat_mul(delta_c)?; // k×k at compute tier
        // sym(QᵀΔ) = (QᵀΔ + ΔᵀQ) / 2 at compute tier
        let sym_c = qt_delta_c.try_add(&qt_delta_c.transpose())?.halve();
        // Δ - Q · sym at compute tier
        delta_c.try_sub(&q_c.try_mat_mul(&sym_c)?)
    }

    /// First-order log `Δ - Q sym(QᵀΔ)`, `Δ = Q' - Q`, at the compute tier.
    fn log_compute<S: Storage, const F: u32>(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let q_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&stiefel_vec_to_mat(base, self.n, self.k));
        let target_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&stiefel_vec_to_mat(target, self.n, self.k));
        Self::project_tangent_compute(&q_c, &target_c.try_sub(&q_c)?)
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for StiefelManifold
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize {
        // Intrinsic dimension of St(k,n) = nk - k(k+1)/2
        self.n * self.k - self.k * (self.k + 1) / 2
    }

    fn inner_product(
        &self,
        _base: &FixedVector<Fixed<S, F>>,
        u: &FixedVector<Fixed<S, F>>,
        v: &FixedVector<Fixed<S, F>>,
    ) -> Fixed<S, F> {
        // Canonical metric: <U, V> = tr(UᵀV): compute-tier chain, single downscale at trace
        let u_mat = stiefel_vec_to_mat(u, self.n, self.k);
        let v_mat = stiefel_vec_to_mat(v, self.n, self.k);
        let u_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&u_mat);
        let v_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&v_mat);
        u_c.transpose().mat_mul(&v_c).trace_compute()
    }

    /// ||V||_F: exact sum of squares and root at the compute tier, one rounding.
    fn norm(&self, _base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        euclidean_norm(v)
    }

    fn exp_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        // correctly rounded per entry through the exact evaluation (Gram-Schmidt
        // on Q + Δ); the storage QR below answers where it does not decide
        if let Some(r) = exact_forms::st_map(self.n, self.k, exact_forms::StMap::Exp, base, tangent) { return r; }
        let q = stiefel_vec_to_mat(base, self.n, self.k);
        let delta = stiefel_vec_to_mat(tangent, self.n, self.k);

        // QR retraction: Q_new = qr(Q + Δ).Q
        // This is a first-order retraction that preserves QᵀQ = I exactly.
        // entry by entry: a sum beyond the format is an error here (the `+`
        // of two matrices panics on it)
        let mut sum = Vec::with_capacity(self.n * self.k);
        for r in 0..self.n {
            for c in 0..self.k {
                sum.push(q.get(r, c).try_add(delta.get(r, c))?);
            }
        }
        let q_plus_delta = FixedMatrix::<Fixed<S, F>>::from_slice(self.n, self.k, &sum);
        let qr = qr_decompose(&q_plus_delta)?;

        // Extract the first k columns of Q from QR
        // qr.q is n×n; we need the first k columns (thin Q)
        // Ensure positive diagonal in R (sign convention for unique QR): a
        // column whose R diagonal is negative is negated (exactly; the
        // negative of the word's minimum is an error, not a panic)
        let mut thin = Vec::with_capacity(self.n * self.k);
        for r in 0..self.n {
            for c in 0..self.k {
                let q_rc = qr.q.get(r, c);
                thin.push(if qr.r.get(c, c).is_negative() { q_rc.try_neg()? } else { q_rc });
            }
        }
        let q_new = FixedMatrix::<Fixed<S, F>>::from_slice(self.n, self.k, &thin);

        Ok(stiefel_mat_to_vec(&q_new))
    }

    /// First-order log `Δ - Q sym(QᵀΔ)` with `Δ = Q' - Q`, at the compute
    /// tier, one rounding per entry.
    fn log_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = exact_forms::st_map(self.n, self.k, exact_forms::StMap::Log, base, target) { return r; }
        Ok(stiefel_mat_to_vec(&down_matrix(&self.log_compute(base, target)?)?))
    }

    /// `||log_Q(Q')||_F`: the log at the compute tier, its sum of squares
    /// exact, the root at the compute tier, one rounding. (Before 0.6.4 this
    /// took the square root of the Frobenius norm, returning `||Δ||^(1/2)`.)
    fn distance(
        &self,
        p: &FixedVector<Fixed<S, F>>,
        q: &FixedVector<Fixed<S, F>>,
    ) -> Result<Fixed<S, F>, OverflowDetected> {
        if p.len() == q.len() && (0..p.len()).all(|i| p[i].raw() == q[i].raw()) { return Ok(Fixed::ZERO); }
        if let Some(r) = exact_forms::st_map(self.n, self.k, exact_forms::StMap::Distance, p, q) { return r.map(|v| v[0]); }
        down(sqrt_c(frobenius_sq_c(&self.log_compute(p, q)?)?))
    }

    fn parallel_transport(
        &self,
        _base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        // Transport via projection: project tangent onto tangent space at target
        if let Some(r) = exact_forms::st_map(self.n, self.k, exact_forms::StMap::Transport, target, tangent) { return r; }
        let q_target = stiefel_vec_to_mat(target, self.n, self.k);
        let delta = stiefel_vec_to_mat(tangent, self.n, self.k);
        let transported = Self::project_tangent(&q_target, &delta)?;
        Ok(stiefel_mat_to_vec(&transported))
    }
}

// ============================================================================
// Product manifold M₁ × M₂
// ============================================================================

/// Product manifold M₁ × M₂: the Cartesian product of two manifolds.
///
/// Points are concatenated coordinate vectors: `[coords_m1 | coords_m2]`.
/// Metric is block-diagonal: <(u₁,u₂), (v₁,v₂)> = <u₁,v₁>₁ + <u₂,v₂>₂.
/// exp/log/transport operate on each component independently.
///
/// **FASC-UGOD integration:** All operations delegate to the component manifolds.
/// Tier handling is inherited; each component uses its own compute-tier
/// operations internally. The components return storage values, so the
/// combined distance, norm and inner product (combined at the compute tier,
/// one rounding) can add up to one unit to the components' own errors.
pub struct ProductManifold<T> {
    m1: Box<dyn Manifold<T>>,
    m2: Box<dyn Manifold<T>>,
    /// Embedding dimension (`FixedVector<T>` length) for points on M₁.
    dim1_embed: usize,
    /// Embedding dimension (`FixedVector<T>` length) for points on M₂.
    dim2_embed: usize,
}

impl<S: Storage, const F: u32> ProductManifold<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    /// Create a product manifold M₁ × M₂.
    ///
    /// `dim1_embed` and `dim2_embed` are the FixedVector<Fixed<S, F>> lengths for points
    /// on each component manifold (may differ from intrinsic dimension).
    pub fn new(
        m1: Box<dyn Manifold<Fixed<S, F>>>,
        dim1_embed: usize,
        m2: Box<dyn Manifold<Fixed<S, F>>>,
        dim2_embed: usize,
    ) -> Self {
        Self { m1, m2, dim1_embed, dim2_embed }
    }

    /// Split a concatenated vector into (part1, part2).
    fn split(&self, v: &FixedVector<Fixed<S, F>>) -> (FixedVector<Fixed<S, F>>, FixedVector<Fixed<S, F>>) {
        let mut v1 = FixedVector::<Fixed<S, F>>::new(self.dim1_embed);
        let mut v2 = FixedVector::<Fixed<S, F>>::new(self.dim2_embed);
        for i in 0..self.dim1_embed { v1[i] = v[i]; }
        for i in 0..self.dim2_embed { v2[i] = v[self.dim1_embed + i]; }
        (v1, v2)
    }

    /// Join two vectors into a concatenated vector.
    fn join(v1: &FixedVector<Fixed<S, F>>, v2: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        let mut v = FixedVector::<Fixed<S, F>>::new(v1.len() + v2.len());
        for i in 0..v1.len() { v[i] = v1[i]; }
        for i in 0..v2.len() { v[v1.len() + i] = v2[i]; }
        v
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for ProductManifold<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize {
        self.m1.dimension() + self.m2.dimension()
    }

    fn inner_product(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        u: &FixedVector<Fixed<S, F>>,
        v: &FixedVector<Fixed<S, F>>,
    ) -> Fixed<S, F> {
        let (b1, b2) = self.split(base);
        let (u1, u2) = self.split(u);
        let (v1, v2) = self.split(v);
        // the two parts added at the compute tier (exact), one rounding back;
        // a sum beyond storage panics instead of wrapping
        let first = Fixed::<S, F>::upscale_to_compute(self.m1.inner_product(&b1, &u1, &v1).raw());
        let second = Fixed::<S, F>::upscale_to_compute(self.m2.inner_product(&b2, &u2, &v2).raw());
        down(c_add(first, second).expect("ProductManifold::inner_product exceeds the compute tier"))
            .expect("ProductManifold::inner_product exceeds the storage range")
    }

    /// `sqrt(||v1||^2 + ||v2||^2)` of the component norms: squares exact,
    /// sum and root at the compute tier, one rounding.
    fn norm(&self, base: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        let (b1, b2) = self.split(base);
        let (v1, v2) = self.split(v);
        let parts = [self.m1.norm(&b1, &v1).raw(), self.m2.norm(&b2, &v2).raw()];
        Fixed::from_raw(kernels::sqrt_dot::<Fixed<S, F>>(&parts, &parts).expect("ProductManifold::norm exceeds the storage range"))
    }

    fn exp_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let (b1, b2) = self.split(base);
        let (t1, t2) = self.split(tangent);
        let r1 = self.m1.exp_map(&b1, &t1)?;
        let r2 = self.m2.exp_map(&b2, &t2)?;
        Ok(Self::join(&r1, &r2))
    }

    fn log_map(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let (b1, b2) = self.split(base);
        let (t1, t2) = self.split(target);
        let l1 = self.m1.log_map(&b1, &t1)?;
        let l2 = self.m2.log_map(&b2, &t2)?;
        Ok(Self::join(&l1, &l2))
    }

    fn distance(
        &self,
        p: &FixedVector<Fixed<S, F>>,
        q: &FixedVector<Fixed<S, F>>,
    ) -> Result<Fixed<S, F>, OverflowDetected> {
        let (p1, p2) = self.split(p);
        let (q1, q2) = self.split(q);
        let d1 = self.m1.distance(&p1, &q1)?;
        let d2 = self.m2.distance(&p2, &q2)?;
        // Product distance sqrt(d₁² + d₂²): squares exact, sum and root at
        // the compute tier, one rounding (was two rounded squares, a rounded
        // sum and a storage root)
        let parts = [d1.raw(), d2.raw()];
        Ok(Fixed::from_raw(kernels::sqrt_dot::<Fixed<S, F>>(&parts, &parts)?))
    }

    fn parallel_transport(
        &self,
        base: &FixedVector<Fixed<S, F>>,
        target: &FixedVector<Fixed<S, F>>,
        tangent: &FixedVector<Fixed<S, F>>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let (b1, b2) = self.split(base);
        let (t1, t2) = self.split(target);
        let (v1, v2) = self.split(tangent);
        let pt1 = self.m1.parallel_transport(&b1, &t1, &v1)?;
        let pt2 = self.m2.parallel_transport(&b2, &t2, &v2)?;
        Ok(Self::join(&pt1, &pt2))
    }
}

// ============================================================================
// Correctly rounded closed forms (`docs/design/CORRECT_ROUNDING.md`)
// ============================================================================
//
// Each closed-form map is written once over `exact::Num` and settled in two
// stages: the compute tier with tracked bounds, then `Mpf` while any output
// component is undecided. Every component is the exact value of the formula
// on the stored inputs, rounded once. Degenerate inputs keep the decisions
// the compute-tier code makes; if the exact stage cannot decide (it has not
// on any measured input), the compute-tier result stands.

mod exact_forms {
    use super::*;
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    use crate::fixed_point::exact::{settle, Formula, Num};

    type R<X> = Result<X, MpfErr>;

    pub(super) fn words<S: Storage, const F: u32, B: Num<Fixed<S, F>>>(r: &[S]) -> R<Vec<B>>
    where Fixed<S, F>: FixedNum<Storage = S> {
        r.iter().map(|&x| B::from_word(x, F)).collect()
    }

    pub(super) fn dot<S: Storage, const F: u32, B: Num<Fixed<S, F>>>(a: &[B], b: &[B]) -> R<B>
    where Fixed<S, F>: FixedNum<Storage = S> {
        let mut acc = B::int(0)?;
        for (x, y) in a.iter().zip(b) { acc = acc.add(x.mul(*y)?)?; }
        Ok(acc)
    }

    /// `-a0 b0 + sum_{i>0} a_i b_i`.
    pub(super) fn mdot<S: Storage, const F: u32, B: Num<Fixed<S, F>>>(a: &[B], b: &[B]) -> R<B>
    where Fixed<S, F>: FixedNum<Storage = S> {
        let rest = dot::<S, F, B>(&a[1..], &b[1..])?;
        rest.sub(a[0].mul(b[0])?)
    }

    /// The settled outputs as a vector, or `fallback` where the exact stage
    /// did not decide.
    pub(super) fn settled<S: Storage, const F: u32, G: Formula<Fixed<S, F>>>(
        g: &G,
        fallback: impl FnOnce() -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> {
        match settle::<Fixed<S, F>, G>(g) {
            Ok(v) => Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>())),
            Err(MpfErr::Domain) => Err(OverflowDetected::DomainError),
            Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
            Err(_) => fallback(),
        }
    }

    /// `tr(P^-1 U P^-1 V)`, or its square root: `p`, `u`, `v` full `n x n`
    /// matrices, row-major.
    struct SpdTrace<'a, S> { p: &'a [S], u: &'a [S], v: &'a [S], n: usize, root: bool }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for SpdTrace<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            use crate::fixed_point::imperative::derived::exact_forms::{solve, words as matrix_words};
            let n = self.n;
            let p = matrix_words::<Fixed<S, F>, B>(self.p)?;
            let a = solve::<Fixed<S, F>, B>(&p, &matrix_words::<Fixed<S, F>, B>(self.u)?, n, n)?;
            let b = solve::<Fixed<S, F>, B>(&p, &matrix_words::<Fixed<S, F>, B>(self.v)?, n, n)?;
            let mut tr = B::int(0)?;
            for i in 0..n { for j in 0..n { tr = tr.add(a[i * n + j].mul(b[j * n + i])?)?; } }
            Ok(vec![if self.root { tr.sqrt()? } else { tr }])
        }
    }

    /// The SPD inner product (or the norm, with `u = v` and `root`): `None`
    /// where the exact stage did not decide (the caller's compute-tier result
    /// stands), `DivisionByZero` for a singular base point, `TierOverflow`
    /// outside the format.
    pub(super) fn spd_form<S: Storage, const F: u32>(n: usize, base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>, root: bool) -> Option<Result<Fixed<S, F>, OverflowDetected>>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions {
        let full = |x: &FixedVector<Fixed<S, F>>| -> Vec<S> {
            let m = vec_to_sym(x, n);
            (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| m.get(i, j).raw()).collect()
        };
        match settle::<Fixed<S, F>, _>(&SpdTrace { p: &full(base), u: &full(u), v: &full(v), n, root }) {
            Ok(x) => Some(Ok(Fixed::from_raw(x[0]))),
            Err(MpfErr::Domain) => Some(Err(OverflowDetected::DivisionByZero)),
            Err(MpfErr::Overflow) => Some(Err(OverflowDetected::TierOverflow)),
            Err(_) => None,
        }
    }

    /// The SPD maps on the certified matrix functions (`matrix_functions::
    /// exact_forms`), each one evaluation with one rounding. `p`, `x`, `v` are
    /// full `n x n` matrices, row-major; the output is the upper triangle row
    /// by row (the distance: one value).
    ///
    /// - `Exp`: `R expm(R^-1 X R^-1) R` with `R = P^(1/2)`
    /// - `Log`: `R logm(R^-1 X R^-1) R`
    /// - `Distance`: `||logm(R^-1 X R^-1)||_F`
    /// - `Transport`: `E V E^T` with `E = (X P^-1)^(1/2)`
    #[derive(Clone, Copy, PartialEq)]
    pub(super) enum SpdMap { Exp, Log, Distance, Transport }
    pub(super) struct Spd<'a, S> { pub p: &'a [S], pub x: &'a [S], pub v: &'a [S], pub n: usize, pub map: SpdMap }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for Spd<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // the maps through a matrix logarithm, see `Formula::precision_first`
        // (exp_map and the transport gain on some formats and lose on others: compute tier first)
        fn precision_first(&self) -> bool { matches!(self.map, SpdMap::Log | SpdMap::Distance) || crate::fixed_point::exact::narrow_word::<Fixed<S, F>>() }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            use crate::fixed_point::imperative::derived::exact_forms::{solve, words as matrix_words};
            use crate::fixed_point::imperative::matrix_functions::exact_forms::{exp_num, identity, log_num, mat_mul, norm_below, sqrt_num};
            let n = self.n;
            let p = matrix_words::<Fixed<S, F>, B>(self.p)?;
            let x = matrix_words::<Fixed<S, F>, B>(self.x)?;
            let id = identity::<Fixed<S, F>, B>(n)?;
            let mul = |a: &[B], b: &[B]| mat_mul::<Fixed<S, F>, B>(a, b, n);
            let upper = |m: Vec<B>| -> Vec<B> { (0..n).flat_map(|i| (i..n).map(move |j| (i, j))).map(|(i, j)| m[i * n + j]).collect() };
            if self.map == SpdMap::Transport {
                // X P^-1 = (P^-1 X)^T for symmetric P and X
                let pix = solve::<Fixed<S, F>, B>(&p, &x, n, n)?;
                let m: Vec<B> = (0..n * n).map(|k| pix[(k % n) * n + k / n]).collect();
                let l = -norm_below::<Fixed<S, F>, B>(&m, n).ok_or(MpfErr::Undecided)?;
                let e = sqrt_num::<Fixed<S, F>, B>(m, n, l)?;
                let et: Vec<B> = (0..n * n).map(|k| e[(k % n) * n + k / n]).collect();
                let v = matrix_words::<Fixed<S, F>, B>(self.v)?;
                return Ok(upper(mul(&mul(&e, &v)?, &et)?));
            }
            let l = -norm_below::<Fixed<S, F>, B>(&p, n).ok_or(MpfErr::Undecided)?;
            let r = sqrt_num::<Fixed<S, F>, B>(p, n, l)?;
            let ri = solve::<Fixed<S, F>, B>(&r, &id, n, n)?;
            let inner = mul(&mul(&ri, &x)?, &ri)?;
            match self.map {
                SpdMap::Exp => {
                    let e = match norm_below::<Fixed<S, F>, B>(&inner, n) {
                        None => id,
                        Some(q) => exp_num::<Fixed<S, F>, B>(inner, n, -q)?,
                    };
                    Ok(upper(mul(&mul(&r, &e)?, &r)?))
                }
                SpdMap::Log => {
                    let lg = log_num::<Fixed<S, F>, B>(inner, n)?;
                    Ok(upper(mul(&mul(&r, &lg)?, &r)?))
                }
                _ => {
                    let lg = log_num::<Fixed<S, F>, B>(inner, n)?;
                    Ok(vec![dot::<S, F, B>(&lg, &lg)?.sqrt()?])
                }
            }
        }
    }

    /// An SPD map through the exact evaluation, `fallback` where it did not
    /// decide.
    pub(super) fn spd_map<S: Storage, const F: u32>(
        n: usize, map: SpdMap, base: &FixedVector<Fixed<S, F>>, x: &FixedVector<Fixed<S, F>>, v: Option<&FixedVector<Fixed<S, F>>>,
        fallback: impl FnOnce() -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>,
    ) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions {
        let full = |x: &FixedVector<Fixed<S, F>>| -> Vec<S> {
            let m = vec_to_sym(x, n);
            (0..n).flat_map(|i| (0..n).map(move |j| (i, j))).map(|(i, j)| m.get(i, j).raw()).collect()
        };
        let (p, xw) = (full(base), full(x));
        let vw = v.map(full).unwrap_or_default();
        match settle::<Fixed<S, F>, _>(&Spd { p: &p, x: &xw, v: &vw, n, map }) {
            Ok(v) => Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>())),
            Err(MpfErr::Domain) => Err(OverflowDetected::DomainError),
            Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
            Err(_) => fallback(),
        }
    }

    /// The Grassmannian maps as matrix functions of the frames as stored
    /// (`n x k`, column by column), each one evaluation with one rounding; no
    /// singular value decomposition is involved.
    ///
    /// - `Exp`: `Q cos(S) + D sinc(S)` with `S^2 = N = D^T D`; both factors are
    ///   power series in `N` (`sum (-N)^j / (2j)!` and `sum (-N)^j / (2j+1)!`),
    ///   whose terms beyond degree `m` sum to at most
    ///   `2 ||N||^(m+1) / (2m+2)!` once `(2m+3)(2m+4) >= 2 ||N||`.
    /// - `Log`: `L h(X)` with `L = (Q2 - Q1 M) M^-1`, `M = Q1^T Q2`,
    ///   `X = L^T L` and `h(x) = atan(sqrt x) / sqrt x`. The half-angle step
    ///   `h(x) = 2 h(x') / (1 + sqrt(1 + x))`, `x' = x / (1 + sqrt(1 + x))^2`
    ///   (certified roots of `I + X`) brings `||X||` below `2^-q`; then
    ///   `h(x) = sum (-x)^j / (2j+1)` with remainder at most `2^(1 - q(m+1))`.
    /// - `Distance`: the Frobenius norm of `Log` (`tr(h X h)` is the sum of the
    ///   squared principal angles).
    /// - `Transport`: `D - Q1 R^-1 L^T D - L (R (R + I))^-1 L^T D` with
    ///   `R = (I + X)^(1/2)`: the closed forms of `A sin(T) U^T` and
    ///   `U (cos(T) - I) U^T` for `L = U tan(T) A^T`.
    #[derive(Clone, Copy, PartialEq)]
    pub(super) enum GrMap { Exp, Log, Distance, Transport }
    pub(super) struct Gr<'a, S> { pub q1: &'a [S], pub x: &'a [S], pub d: &'a [S], pub n: usize, pub k: usize, pub map: GrMap }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for Gr<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // the angle maps (half-angle roots, then a series), see `Formula::precision_first`
        fn precision_first(&self) -> bool {
            matches!(self.map, GrMap::Log | GrMap::Distance) || (self.map == GrMap::Transport && crate::fixed_point::exact::narrow_word::<Fixed<S, F>>()) || crate::fixed_point::exact::coarse_word::<Fixed<S, F>>()
        }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            use crate::fixed_point::imperative::derived::exact_forms::solve;
            use crate::fixed_point::imperative::matrix_functions::exact_forms::{identity, mat_mul, norm_below, sqrt_num};
            let (n, k) = (self.n, self.k);
            // column-major words to a row-major n x k matrix
            let load = |w: &[S]| -> R<Vec<B>> {
                let mut m = Vec::with_capacity(n * k);
                for i in 0..n { for c in 0..k { m.push(B::from_word(w[c * n + i], F)?); } }
                Ok(m)
            };
            // (ra x ca) (ca x cb), row-major
            let mm = |a: &[B], ra: usize, ca: usize, b: &[B], cb: usize| -> R<Vec<B>> {
                let bt: Vec<B> = (0..cb).flat_map(|j| (0..ca).map(move |t| (t, j))).map(|(t, j)| b[t * cb + j]).collect();
                let mut out = Vec::with_capacity(ra * cb);
                for i in 0..ra { for j in 0..cb { out.push(B::dot(&a[i * ca..(i + 1) * ca], &bt[j * ca..(j + 1) * ca])?); } }
                Ok(out)
            };
            let tr = |a: &[B], r: usize, c: usize| -> Vec<B> { (0..r * c).map(|t| a[(t % r) * c + t / r]).collect() };
            let store = |m: &[B]| -> Vec<B> { (0..k).flat_map(|c| (0..n).map(move |i| (i, c))).map(|(i, c)| m[i * k + c]).collect() };
            let kk = |a: &[B], b: &[B]| mat_mul::<Fixed<S, F>, B>(a, b, k);
            let idk = identity::<Fixed<S, F>, B>(k)?;
            let p = B::working_bits();
            let q1 = load(self.q1)?;
            if self.map == GrMap::Exp {
                let d = load(self.x)?;
                let nn = mm(&tr(&d, n, k), k, n, &d, k)?;
                let Some(below) = norm_below::<Fixed<S, F>, B>(&nn, k) else { return Ok(store(&q1)) };
                let l = -below; // ||N|| < 2^l
                if l > 12 { return Err(MpfErr::Unsupported); }
                // the smallest m with (2m+3)(2m+4) >= 2^(l+1) and
                // 1 + (m+1) l - log2 (2m+2)! <= -(p + 2)
                let (mut m, mut lg) = (0i64, 1i64); // floor-sum of log2 j for j <= 2m + 2
                while (2 * m + 3) * (2 * m + 4) < (1i64 << (l + 1).clamp(0, 40)) || 1 + (m + 1) * l - lg > -(p + 2) {
                    m += 1;
                    lg += (63 - ((2 * m + 1) as u64).leading_zeros() as i64) + (63 - ((2 * m + 2) as u64).leading_zeros() as i64);
                }
                let remainder = 1 + (m + 1) * l - lg;
                let (mut tc, mut ts) = (idk.clone(), idk.clone());
                let (mut cos, mut sinc) = (idk.clone(), idk.clone());
                for j in 1..=m {
                    tc = kk(&tc, &nn)?;
                    ts = kk(&ts, &nn)?;
                    for x in tc.iter_mut() { *x = x.div_small(((2 * j - 1) * (2 * j)) as u64)?.neg(); }
                    for x in ts.iter_mut() { *x = x.div_small(((2 * j) * (2 * j + 1)) as u64)?.neg(); }
                    for t in 0..k * k { cos[t] = cos[t].add(tc[t])?; sinc[t] = sinc[t].add(ts[t])?; }
                }
                for x in cos.iter_mut().chain(sinc.iter_mut()) { *x = x.widen(remainder); }
                let (a, b) = (mm(&q1, n, k, &cos, k)?, mm(&d, n, k, &sinc, k)?);
                let mut out = Vec::with_capacity(n * k);
                for t in 0..n * k { out.push(a[t].add(b[t])?); }
                return Ok(store(&out));
            }
            let q2 = load(self.x)?;
            let m = mm(&tr(&q1, n, k), k, n, &q2, k)?;
            let q1m = mm(&q1, n, k, &m, k)?;
            let mut w = Vec::with_capacity(n * k);
            for t in 0..n * k { w.push(q2[t].sub(q1m[t])?); }
            // L^T = M^-T W^T (k x n)
            let lt = solve::<Fixed<S, F>, B>(&tr(&m, k, k), &tr(&w, n, k), k, n)?;
            let l = tr(&lt, k, n);
            let x = mm(&lt, k, n, &l, k)?;
            let root_of_one_plus = |x: &[B]| -> R<Vec<B>> {
                let mut y = x.to_vec();
                for i in 0..k { y[i * k + i] = y[i * k + i].add(idk[i * k + i])?; }
                let bound = -norm_below::<Fixed<S, F>, B>(&y, k).ok_or(MpfErr::Undecided)?;
                sqrt_num::<Fixed<S, F>, B>(y, k, bound)
            };
            if self.map == GrMap::Transport {
                let d = load(self.d)?;
                let ltd = mm(&lt, k, n, &d, k)?;
                let r = root_of_one_plus(&x)?;
                let along = mm(&q1, n, k, &solve::<Fixed<S, F>, B>(&r, &ltd, k, k)?, k)?;
                let mut r1 = r.clone();
                for i in 0..k { r1[i * k + i] = r1[i * k + i].add(idk[i * k + i])?; }
                let within = mm(&l, n, k, &solve::<Fixed<S, F>, B>(&kk(&r, &r1)?, &ltd, k, k)?, k)?;
                let mut out = Vec::with_capacity(n * k);
                for t in 0..n * k { out.push(d[t].sub(along[t])?.sub(within[t])?); }
                return Ok(store(&out));
            }
            // h(X): half-angle steps, then the series
            let want = 3i64;
            let mut xc = x;
            let mut factor = idk.clone();
            let mut steps = 0;
            let q = loop {
                match norm_below::<Fixed<S, F>, B>(&xc, k) {
                    None => break i64::MAX,
                    Some(q) if q >= want => break q,
                    _ => {}
                }
                if steps >= 96 { return Err(if p >= 1088 { MpfErr::Unsupported } else { MpfErr::Undecided }); }
                let mut r1 = root_of_one_plus(&xc)?;
                for i in 0..k { r1[i * k + i] = r1[i * k + i].add(idk[i * k + i])?; }
                let g = solve::<Fixed<S, F>, B>(&r1, &idk, k, k)?;
                xc = kk(&kk(&g, &xc)?, &g)?;
                factor = kk(&factor, &g)?;
                for v in factor.iter_mut() { *v = v.add(*v)?; }
                steps += 1;
            };
            let mut h = idk.clone();
            if q != i64::MAX {
                let m = (p + 3 + q - 1) / q;
                let mut term = idk.clone();
                for j in 1..=m {
                    term = kk(&term, &xc)?;
                    for t in 0..k * k {
                        let v = term[t].div_small((2 * j + 1) as u64)?;
                        h[t] = if j % 2 == 1 { h[t].sub(v)? } else { h[t].add(v)? };
                    }
                }
                for v in h.iter_mut() { *v = v.widen(1 - q * (m + 1)); }
            }
            let log = mm(&l, n, k, &kk(&factor, &h)?, k)?;
            if self.map == GrMap::Distance { return Ok(vec![dot::<S, F, B>(&log, &log)?.sqrt()?]); }
            Ok(store(&log))
        }
    }

    /// A Grassmannian map through the exact evaluation; `None` where it did
    /// not decide (the caller's SVD form stands).
    pub(super) fn gr_map<S: Storage, const F: u32>(n: usize, k: usize, map: GrMap, q1: &FixedVector<Fixed<S, F>>, x: &FixedVector<Fixed<S, F>>, d: Option<&FixedVector<Fixed<S, F>>>) -> Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>
    where Fixed<S, F>: FixedNum<Storage = S> {
        if q1.len() != n * k || x.len() != n * k || d.map_or(false, |d| d.len() != n * k) { return None; }
        let raws = |v: &FixedVector<Fixed<S, F>>| -> Vec<S> { (0..v.len()).map(|i| v[i].raw()).collect() };
        let (a, b, c) = (raws(q1), raws(x), d.map(raws).unwrap_or_default());
        match settle::<Fixed<S, F>, _>(&Gr { q1: &a, x: &b, d: &c, n, k, map }) {
            Ok(v) => Some(Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>()))),
            Err(MpfErr::Overflow) => Some(Err(OverflowDetected::TierOverflow)),
            Err(_) => None,
        }
    }

    /// The Stiefel maps as the type defines them (frames `n x k`, column by
    /// column), each one evaluation with one rounding:
    ///
    /// - `Exp`: the QR retraction, the thin Q of `Q + D` with a positive
    ///   diagonal of R (Gram-Schmidt on the columns)
    /// - `Log`: `D - Q sym(Q^T D)` with `D = Q' - Q`; `Distance`: its Frobenius norm
    /// - `Transport`: `T - Q' sym(Q'^T T)` at the target `Q'`
    #[derive(Clone, Copy, PartialEq)]
    pub(super) enum StMap { Exp, Log, Distance, Transport }
    pub(super) struct St<'a, S> { pub q: &'a [S], pub x: &'a [S], pub n: usize, pub k: usize, pub map: StMap }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for St<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        fn precision_first(&self) -> bool { crate::fixed_point::exact::coarse_word::<Fixed<S, F>>() }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (n, k) = (self.n, self.k);
            // columns as rows of length n
            let cols = |w: &[S]| -> R<Vec<Vec<B>>> { (0..k).map(|c| words::<S, F, B>(&w[c * n..(c + 1) * n])).collect() };
            // d - q sym(q^T d), by columns
            let project = |q: &[Vec<B>], d: &[Vec<B>]| -> R<Vec<B>> {
                let mut qd = Vec::with_capacity(k * k);
                for i in 0..k { for j in 0..k { qd.push(B::dot(&q[i], &d[j])?); } }
                let mut out = Vec::with_capacity(n * k);
                for j in 0..k {
                    let sym: Vec<B> = (0..k).map(|i| qd[i * k + j].add(qd[j * k + i]).map(|x| x.half())).collect::<R<_>>()?;
                    for r in 0..n {
                        let column: Vec<B> = (0..k).map(|i| q[i][r]).collect();
                        out.push(d[j][r].sub(B::dot(&column, &sym)?)?);
                    }
                }
                Ok(out)
            };
            let q = cols(self.q)?;
            let x = cols(self.x)?;
            match self.map {
                StMap::Exp => {
                    let mut basis: Vec<Vec<B>> = Vec::with_capacity(k);
                    for c in 0..k {
                        let a: Vec<B> = (0..n).map(|r| q[c][r].add(x[c][r])).collect::<R<_>>()?;
                        let mut v = a.clone();
                        for e in &basis {
                            let pr = B::dot(e, &a)?;
                            for r in 0..n { v[r] = v[r].sub(pr.mul(e[r])?)?; }
                        }
                        let norm = B::dot(&v, &v)?.sqrt()?;
                        basis.push(v.iter().map(|y| y.div(norm)).collect::<R<_>>()?);
                    }
                    Ok(basis.into_iter().flatten().collect())
                }
                StMap::Transport => project(&q, &x), // q: the target frame, x: the tangent
                _ => {
                    let d: Vec<Vec<B>> = (0..k).map(|c| (0..n).map(|r| x[c][r].sub(q[c][r])).collect::<R<_>>()).collect::<R<_>>()?;
                    let log = project(&q, &d)?;
                    if self.map == StMap::Distance { return Ok(vec![B::dot(&log, &log)?.sqrt()?]); }
                    Ok(log)
                }
            }
        }
    }

    /// A Stiefel map through the exact evaluation; `None` where it did not decide.
    pub(super) fn st_map<S: Storage, const F: u32>(n: usize, k: usize, map: StMap, q: &FixedVector<Fixed<S, F>>, x: &FixedVector<Fixed<S, F>>) -> Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>
    where Fixed<S, F>: FixedNum<Storage = S> {
        if q.len() != n * k || x.len() != n * k { return None; }
        let raws = |v: &FixedVector<Fixed<S, F>>| -> Vec<S> { (0..v.len()).map(|i| v[i].raw()).collect() };
        let (a, b) = (raws(q), raws(x));
        match settle::<Fixed<S, F>, _>(&St { q: &a, x: &b, n, k, map }) {
            Ok(v) => Some(Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>()))),
            Err(MpfErr::Overflow) => Some(Err(OverflowDetected::TierOverflow)),
            Err(_) => None,
        }
    }

    /// Sphere: the angle `atan2(sqrt(pp qq - c^2), c)`.
    fn sphere_angle<S: Storage, const F: u32, B: Num<Fixed<S, F>>>(p: &[B], q: &[B]) -> R<(B, B, B)>
    where Fixed<S, F>: FixedNum<Storage = S> {
        let pp = dot::<S, F, B>(p, p)?;
        let qq = dot::<S, F, B>(q, q)?;
        let c = dot::<S, F, B>(p, q)?;
        let cross = pp.mul(qq)?.sub(c.mul(c)?)?.sqrt()?;
        Ok((cross.atan2(c)?, c, pp))
    }

    pub(super) struct SphereDistance<'a, S> { pub p: &'a [S], pub q: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for SphereDistance<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, q) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.q)?);
            Ok(vec![sphere_angle::<S, F, B>(&p, &q)?.0])
        }
    }

    /// `theta w / |w|`, `w = q - (c / pp) p`.
    pub(super) struct SphereLog<'a, S> { pub p: &'a [S], pub q: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for SphereLog<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, q) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.q)?);
            let (theta, c, pp) = sphere_angle::<S, F, B>(&p, &q)?;
            let k = c.div(pp)?;
            let w: Vec<B> = p.iter().zip(&q).map(|(pi, qi)| qi.sub(k.mul(*pi)?)).collect::<R<_>>()?;
            let wl = dot::<S, F, B>(&w, &w)?.sqrt()?;
            let s = theta.div(wl)?;
            w.iter().map(|wi| wi.mul(s)).collect()
        }
    }

    /// `cos(theta) p + sin(theta) v / theta`, `theta = |v|`.
    pub(super) struct SphereExp<'a, S> { pub p: &'a [S], pub v: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for SphereExp<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, v) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.v)?);
            let theta = dot::<S, F, B>(&v, &v)?.sqrt()?;
            let (s, c) = (theta.sin()?, theta.cos()?);
            let k = s.div(theta)?;
            p.iter().zip(&v).map(|(pi, vi)| c.mul(*pi)?.add(k.mul(*vi)?)).collect()
        }
    }

    /// `v - (<v,p> + <v,q>) / (1 + <p,q>) (p + q)`.
    pub(super) struct SphereTransport<'a, S> { pub p: &'a [S], pub q: &'a [S], pub v: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for SphereTransport<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, q, v) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.q)?, words::<S, F, B>(self.v)?);
            let den = B::int(1)?.add(dot::<S, F, B>(&p, &q)?)?;
            let k = dot::<S, F, B>(&v, &p)?.add(dot::<S, F, B>(&v, &q)?)?.div(den)?;
            (0..v.len()).map(|i| v[i].sub(k.mul(p[i].add(q[i])?)?)).collect()
        }
    }

    /// Hyperbolic: the distance `ln((a + sqrt(a^2 - PP QQ)) / sqrt(PP QQ))`,
    /// `a = -<p,q>`, `PP = -<p,p>`, `QQ = -<q,q>`; also `a` and `PP`.
    fn hyp_distance<S: Storage, const F: u32, B: Num<Fixed<S, F>>>(p: &[B], q: &[B]) -> R<(B, B, B)>
    where Fixed<S, F>: FixedNum<Storage = S> {
        let a = mdot::<S, F, B>(p, q)?.neg();
        let pp = mdot::<S, F, B>(p, p)?.neg();
        let qq = mdot::<S, F, B>(q, q)?.neg();
        let ppqq = pp.mul(qq)?;
        let sh = a.mul(a)?.sub(ppqq)?.sqrt()?;
        let d = a.add(sh)?.div(ppqq.sqrt()?)?.ln()?;
        Ok((d, a, pp))
    }

    pub(super) struct HypDistance<'a, S> { pub p: &'a [S], pub q: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for HypDistance<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, q) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.q)?);
            Ok(vec![hyp_distance::<S, F, B>(&p, &q)?.0])
        }
    }

    /// The direction `w = q - (a / PP) p` and its length `|w|_L`.
    fn hyp_direction<S: Storage, const F: u32, B: Num<Fixed<S, F>>>(p: &[B], q: &[B], a: B, pp: B) -> R<(Vec<B>, B)>
    where Fixed<S, F>: FixedNum<Storage = S> {
        let k = a.div(pp)?;
        let w: Vec<B> = p.iter().zip(q).map(|(pi, qi)| qi.sub(k.mul(*pi)?)).collect::<R<_>>()?;
        let wl = mdot::<S, F, B>(&w, &w)?.sqrt()?;
        Ok((w, wl))
    }

    /// `d w / |w|_L`.
    pub(super) struct HypLog<'a, S> { pub p: &'a [S], pub q: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for HypLog<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, q) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.q)?);
            let (d, a, pp) = hyp_distance::<S, F, B>(&p, &q)?;
            let (w, wl) = hyp_direction::<S, F, B>(&p, &q, a, pp)?;
            let s = d.div(wl)?;
            w.iter().map(|wi| wi.mul(s)).collect()
        }
    }

    /// `cosh(theta) p + sinh(theta) v / theta`, `theta = sqrt(|<v,v>_L|)`.
    pub(super) struct HypExp<'a, S> { pub p: &'a [S], pub v: &'a [S], pub timelike: bool }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for HypExp<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, v) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.v)?);
            let t2 = mdot::<S, F, B>(&v, &v)?;
            let theta = (if self.timelike { t2.neg() } else { t2 }).sqrt()?;
            let (sh, ch) = (theta.sinh()?, theta.cosh()?);
            let k = sh.div(theta)?;
            p.iter().zip(&v).map(|(pi, vi)| ch.mul(*pi)?.add(k.mul(*vi)?)).collect()
        }
    }

    /// `v + <v,u>_L (sinh(d) p + (cosh(d) - 1) u)`, `u = w / |w|_L`.
    pub(super) struct HypTransport<'a, S> { pub p: &'a [S], pub q: &'a [S], pub v: &'a [S] }
    impl<'a, S: Storage, const F: u32> Formula<Fixed<S, F>> for HypTransport<'a, S> where Fixed<S, F>: FixedNum<Storage = S> {
        // a closed form on the engines: see `Formula::needs_engines`
        fn needs_engines(&self) -> bool { true }
        fn eval<B: Num<Fixed<S, F>>>(&self) -> R<Vec<B>> {
            let (p, q, v) = (words::<S, F, B>(self.p)?, words::<S, F, B>(self.q)?, words::<S, F, B>(self.v)?);
            let (d, a, pp) = hyp_distance::<S, F, B>(&p, &q)?;
            let (w, wl) = hyp_direction::<S, F, B>(&p, &q, a, pp)?;
            let u: Vec<B> = w.iter().map(|wi| wi.div(wl)).collect::<R<_>>()?;
            let coeff = mdot::<S, F, B>(&v, &u)?;
            let (sh, chm1) = (d.sinh()?, d.cosh()?.sub(B::int(1)?)?);
            (0..v.len()).map(|i| v[i].add(coeff.mul(sh.mul(p[i])?.add(chm1.mul(u[i])?)?)?)).collect()
        }
    }
}
