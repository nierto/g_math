//! L4A: Lie groups and Lie algebras with fixed-point arithmetic.
//!
//! - `SO3`: 3D rotations via closed-form Rodrigues (O(1) trig, not matrix_exp)
//! - `SE3`: 3D rigid motions (rotation + translation) via closed-form V-matrix
//! - `SOn`: General n×n rotations via matrix_exp/matrix_log fallback
//!
//! SO(3) Rodrigues is the foundational primitive for geometric key derivation.
//!
//! Multi-step operations (exp and log, the Manifold chains built on them,
//! adjoints, brackets) carry their state at the compute tier (2 x FRAC_BITS)
//! and round each output to storage once.

#[cfg(not(feature = "std"))]
use crate::alloc_prelude::*;
use super::FixedVector;
use super::FixedMatrix;
use super::manifold::Manifold;
use super::matrix_functions::{matrix_exp, matrix_log, matrix_exp_compute, matrix_log_compute};
use super::compute_matrix::{ComputeMatrix, compute_lu_decompose};
use super::kernels;
use super::kernels::Orient;
use super::Scalar;
use super::matrix_functions::MatrixFunctions;
use crate::fixed_point::fixed_num::{Compute, Fixed, FixedNum};
use crate::fixed_point::width::{Storage, WideInt};
use crate::fixed_point::core_types::errors::OverflowDetected;

// ============================================================================
// Compute-tier helpers
// ============================================================================

/// A storage value at the compute tier (exact).
#[inline]
fn up<S: Storage, const F: u32>(x: Fixed<S, F>) -> Compute<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{ Fixed::<S, F>::upscale_to_compute(x.raw()) }

/// One rounding to storage (nearest, ties toward +infinity), checked.
#[inline]
fn down<S: Storage, const F: u32>(c: Compute<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    Ok(Fixed::from_raw(Fixed::<S, F>::downscale_to_storage(c)?))
}

fn down_vector<S: Storage, const F: u32>(v: &[Compute<Fixed<S, F>>]) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut out = FixedVector::<Fixed<S, F>>::new(v.len());
    for (i, c) in v.iter().enumerate() { out[i] = down(*c)?; }
    Ok(out)
}

fn down_matrix<S: Storage, const F: u32>(m: &ComputeMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let (rows, cols) = (m.rows(), m.cols());
    let mut out = FixedMatrix::<Fixed<S, F>>::new(rows, cols);
    for r in 0..rows {
        for c in 0..cols { out.set(r, c, down(m.get(r, c))?); }
    }
    Ok(out)
}

/// The compute-tier matrix logarithm for the group maps' fallback, accepted
/// only if its exponential is the element again (to about half the working
/// precision). The iteration returns a matrix for every input, also for an
/// element with negative real eigenvalues, which has no real logarithm; the
/// coordinates of that matrix are not a result: `Err(DomainError)`.
fn verified_log_compute<S: Storage, const F: u32>(g: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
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

/// A matrix group's map through the exact evaluation (`exact_forms::Group`):
/// `None` where it did not decide.
#[allow(clippy::too_many_arguments)]
fn certified_group_map<S: Storage, const F: u32>(
    n: usize, map: exact_forms::GroupMap, orthogonal: bool, project: exact_forms::Project, pick: &[(usize, usize)],
    a: &FixedMatrix<Fixed<S, F>>, b: Option<&FixedMatrix<Fixed<S, F>>>, c: Option<&FixedMatrix<Fixed<S, F>>>,
) -> Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let raws = |m: &FixedMatrix<Fixed<S, F>>| -> Vec<S> { (0..n * n).map(|k| m.get(k / n, k % n).raw()).collect() };
    let (aw, bw, cw) = (raws(a), b.map(raws).unwrap_or_default(), c.map(raws).unwrap_or_default());
    exact_forms::group_map(&exact_forms::Group { a: &aw, b: &bw, c: &cw, n, map, orthogonal, project, pick })
}

/// |v| of a compute-tier vector: squares, sum and root at the compute tier,
/// one rounding.
fn norm_to_storage<S: Storage, const F: u32>(v: &[Compute<Fixed<S, F>>]) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut sum = Fixed::<S, F>::make_compute_int(0);
    for c in v { sum = Fixed::<S, F>::compute_checked_add(sum, Fixed::<S, F>::compute_checked_multiply(*c, *c)?)?; }
    down(Fixed::<S, F>::sqrt_at_compute_tier(sum))
}

/// The format's atan2 at the compute tier (arguments and angle at 2F).
fn atan2_compute<S: Storage, const F: u32>(y: Compute<Fixed<S, F>>, x: Compute<Fixed<S, F>>) -> Compute<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    Fixed::<S, F>::atan2_at_compute_tier(y, x)
}

/// sum_k c_k t^k with c_k = num_k / den_k, at the compute tier.
fn series<S: Storage, const F: u32>(t: Compute<Fixed<S, F>>, coeffs: &[(i64, i64)]) -> Result<Compute<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut power = Fixed::<S, F>::make_compute_int(1);
    let mut sum = Fixed::<S, F>::make_compute_int(0);
    for (k, (num, den)) in coeffs.iter().enumerate() {
        if k > 0 { power = Fixed::<S, F>::compute_checked_multiply(power, t)?; }
        sum = Fixed::<S, F>::compute_checked_add(sum, Fixed::<S, F>::compute_mul_div_int(power, *num, *den)?)?;
    }
    Ok(sum)
}

/// Exact `sum_k (sum_l a_kl b_kl) * s_k` at 3F (the inner sums exact at 2F,
/// `s_k` storage), rounded to storage once. With `negate` the sum is negated
/// before the rounding (round(-x), not -round(x)).
fn triple_to_storage<S: Storage, const F: u32>(terms: &[(Compute<Fixed<S, F>>, S)], negate: bool) -> Result<Fixed<S, F>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut sum = <Orient<Fixed<S, F>> as WideInt>::zero();
    for (c, s) in terms { sum = sum.add_exact(S::widen_product(*c, S::widen(*s)))?; }
    Ok(Fixed::from_raw(kernels::narrow_triple_nearest::<Fixed<S, F>>(if negate { -sum } else { sum })?))
}

/// a x b of storage 3-vectors at the compute tier: each component the
/// difference of two exact products (exact).
fn cross_exact<S: Storage, const F: u32>(a: &FixedVector<Fixed<S, F>>, b: &FixedVector<Fixed<S, F>>) -> Result<[Compute<Fixed<S, F>>; 3], OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let p = |i: usize, j: usize| S::mul_wide(a[i].raw(), b[j].raw());
    Ok([
        Fixed::<S, F>::compute_checked_subtract(p(1, 2), p(2, 1))?,
        Fixed::<S, F>::compute_checked_subtract(p(2, 0), p(0, 2))?,
        Fixed::<S, F>::compute_checked_subtract(p(0, 1), p(1, 0))?,
    ])
}

/// [A, B] = AB - BA of storage matrices, each entry exact at the compute tier.
fn commutator_exact<S: Storage, const F: u32>(a: &FixedMatrix<Fixed<S, F>>, b: &FixedMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let n = a.rows();
    let zero = Fixed::<S, F>::make_compute_int(0);
    let mut out = ComputeMatrix::<Fixed<S, F>>::from_fn(n, n, |_, _| zero);
    for i in 0..n {
        for j in 0..n {
            let (mut ab, mut ba) = (zero, zero);
            for k in 0..n {
                ab = Fixed::<S, F>::compute_checked_add(ab, S::mul_wide(a.get(i, k).raw(), b.get(k, j).raw()))?;
                ba = Fixed::<S, F>::compute_checked_add(ba, S::mul_wide(b.get(i, k).raw(), a.get(k, j).raw()))?;
            }
            out.set(i, j, Fixed::<S, F>::compute_checked_subtract(ab, ba)?);
        }
    }
    Ok(out)
}

/// g x h^T of storage matrices with every entry one rounding of its exact
/// value: sum_kl g_ik x_kl h_jl, exact triple products at 3F.
fn conjugate_exact<S: Storage, const F: u32>(g: &FixedMatrix<Fixed<S, F>>, x: &FixedMatrix<Fixed<S, F>>, h: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let n = g.rows();
    let mut out = FixedMatrix::<Fixed<S, F>>::new(n, n);
    for i in 0..n {
        for j in 0..n {
            let mut terms = Vec::with_capacity(n * n);
            for k in 0..n {
                for l in 0..n {
                    terms.push((S::mul_wide(g.get(i, k).raw(), x.get(k, l).raw()), h.get(j, l).raw()));
                }
            }
            out.set(i, j, triple_to_storage(&terms, false)?);
        }
    }
    Ok(out)
}

/// g^-1 at the compute tier (compute-tier LU, no storage rounding).
fn inverse_compute<S: Storage, const F: u32>(g: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    compute_lu_decompose(g)?.inverse()
}

/// g xi g^-1 at the compute tier: the conjugation used by the GL(n) and SL(n)
/// adjoints.
fn conjugate_by_inverse<S: Storage, const F: u32>(g: &FixedMatrix<Fixed<S, F>>, xi_hat: &FixedMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let g_c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(g);
    let g_inv = inverse_compute(&g_c)?;
    Ok(g_c.try_mat_mul(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(xi_hat))?.try_mat_mul(&g_inv)?)
}

/// The skew part (A - A^T) / 2 at the compute tier.
fn skew_half<S: Storage, const F: u32>(a: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    Ok(a.try_sub(&a.transpose())?.halve())
}

// ============================================================================
// LieGroup trait
// ============================================================================

/// A Lie group with fixed-point arithmetic.
///
/// Group elements are `FixedMatrix<Fixed<S, F>>`. Algebra elements are `FixedVector<Fixed<S, F>>`
/// (coordinate parameterization) with `hat`/`vee` for matrix form.
pub trait LieGroup<T: Scalar>: Manifold<T> {
    /// Dimension of the Lie algebra.
    fn algebra_dim(&self) -> usize;
    /// Dimension of the matrix representation (n for n×n).
    fn matrix_dim(&self) -> usize;
    /// Group identity element.
    fn identity_element(&self) -> FixedMatrix<T>;
    /// Group composition: g1 * g2.
    fn compose(&self, g1: &FixedMatrix<T>, g2: &FixedMatrix<T>) -> FixedMatrix<T>;
    /// Group inverse: g⁻¹.
    fn group_inverse(&self, g: &FixedMatrix<T>) -> Result<FixedMatrix<T>, OverflowDetected>;
    /// Exponential map: algebra vector → group element.
    fn lie_exp(&self, xi: &FixedVector<T>) -> Result<FixedMatrix<T>, OverflowDetected>;
    /// Logarithmic map: group element → algebra vector.
    fn lie_log(&self, g: &FixedMatrix<T>) -> Result<FixedVector<T>, OverflowDetected>;
    /// Hat map: algebra vector → algebra matrix.
    fn hat(&self, xi: &FixedVector<T>) -> FixedMatrix<T>;
    /// Vee map: algebra matrix → algebra vector.
    fn vee(&self, xi_hat: &FixedMatrix<T>) -> FixedVector<T>;
    /// Adjoint: Ad_g(xi) in algebra coordinates.
    fn adjoint(&self, g: &FixedMatrix<T>, xi: &FixedVector<T>) -> Result<FixedVector<T>, OverflowDetected>;
    /// Lie bracket: [xi, eta].
    fn bracket(&self, xi: &FixedVector<T>, eta: &FixedVector<T>) -> FixedVector<T>;
    /// Group action on a point.
    fn act(&self, g: &FixedMatrix<T>, point: &FixedVector<T>) -> FixedVector<T>;
}

// ============================================================================
// SO(3) — 3D rotations via Rodrigues
// ============================================================================

/// SO(3): Special orthogonal group of 3D rotations.
///
/// Elements: 3×3 orthogonal matrices with det = +1.
/// Algebra so(3): skew-symmetric 3×3 matrices, parameterized by 3-vectors.
/// Uses closed-form Rodrigues formula: O(1) trig, not matrix_exp.
pub struct SO3;

/// The small-angle threshold of the Rodrigues branches: 10^-3 below 128-bit
/// storage, 10^-5 at 128, 10^-10 at 256 and 10^-20 at 512 bits, each the
/// nearest value at the format (what `from_str` makes of the literal), and
/// at least one storage unit: at 8 fraction bits 0.001 rounds to 0, so
/// theta < 0.001 never held and theta = 0 took the general branch and
/// divided by zero (exp(0) erred, log(I) panicked; before 0.6.4).
fn rodrigues_threshold<S: Storage, const F: u32>() -> Fixed<S, F>
where
    Fixed<S, F>: FixedNum<Storage = S>,
{
    let k = match S::BITS { 32 | 64 => 3, 128 => 5, 256 => 10, _ => 20 };
    // 10^20 exceeds i64: 10^10 squared on the storage word (512 bits)
    let d = if k == 20 { let e10 = S::from_i64(10_000_000_000); e10.mul_exact(e10) } else { S::from_i64(10i64.pow(k)) };
    // 2^F / 10^k rounded to nearest; never a tie (10^k has the odd factor 5^k)
    let (q, r) = S::one().shl_bits(F).divmod(d);
    let raw = if r.shl_bits(1) >= d { q + S::one() } else { q };
    Fixed::from_raw(if raw == S::ZERO { S::one() } else { raw })
}

/// Below this angle the SE(3) V and V^-1 coefficients come from their Taylor
/// series: 2^(2 - F/2), where the closed forms ((1 - cos)/theta^2,
/// (theta - sin)/theta^3, (1 - alpha)/theta^2) have cancelled to a relative
/// error of about 2^-2F / theta^2 of their result; above it that error stays
/// below 2^-(F + 4) of the output. The series to theta^6 is exact there to
/// far below a unit. (Before 0.6.4 the Taylor branch below the storage
/// threshold kept only the constants 1/2 and 1/6: a theta^3 / 24 |v|
/// truncation, 746 units at theta = 8.8e-6 on Q64.64 and over 10^6 units on
/// Q128.128; mpmath gate lie_fiber_compute_tier_validation.)
fn se3_series_threshold<S: Storage, const F: u32>() -> Compute<Fixed<S, F>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut t = Fixed::<S, F>::make_compute_int(4);
    for _ in 0..F / 2 { t = Fixed::<S, F>::compute_halve(t); }
    t
}

/// theta^2 = |omega|^2 and theta at the compute tier. For storage omega the
/// squares and the sum are exact, so theta^2 is never 0 for a nonzero omega
/// (before 0.6.4 it was rounded to storage: 0 raw for theta below about
/// 2^-(F/2), a DivisionByZero from exp on the i32 formats).
fn angle_compute<S: Storage, const F: u32>(omega: &[Compute<Fixed<S, F>>]) -> Result<(Compute<Fixed<S, F>>, Compute<Fixed<S, F>>), OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut theta_sq = Fixed::<S, F>::make_compute_int(0);
    for c in omega { theta_sq = Fixed::<S, F>::compute_checked_add(theta_sq, Fixed::<S, F>::compute_checked_multiply(*c, *c)?)?; }
    Ok((theta_sq, Fixed::<S, F>::sqrt_at_compute_tier(theta_sq)))
}

/// [omega]x at the compute tier.
fn hat_compute<S: Storage, const F: u32>(w: &[Compute<Fixed<S, F>>]) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let z = Fixed::<S, F>::make_compute_int(0);
    let m = [z, Fixed::<S, F>::compute_checked_negate(w[2])?, w[1], w[2], z, Fixed::<S, F>::compute_checked_negate(w[0])?, Fixed::<S, F>::compute_checked_negate(w[1])?, w[0], z];
    Ok(ComputeMatrix::<Fixed<S, F>>::from_fn(3, 3, |r, c| m[3 * r + c]))
}

/// Rodrigues exp at the compute tier: R = I + sinc [w]x + half_cosc [w]x^2.
fn rodrigues_exp_compute<S: Storage, const F: u32>(omega: &[Compute<Fixed<S, F>>]) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let (theta_sq, theta) = angle_compute(omega)?;
    let (sinc, half_cosc) = if theta < Fixed::<S, F>::upscale_to_compute(rodrigues_threshold::<S, F>().raw()) {
        (
            series(theta_sq, &[(1, 1), (-1, 6), (1, 120), (-1, 5040)])?,
            series(theta_sq, &[(1, 2), (-1, 24), (1, 720), (-1, 40320)])?,
        )
    } else {
        let (sin_c, cos_c) = Fixed::<S, F>::sincos_at_compute_tier(theta);
        (
            Fixed::<S, F>::compute_divide(sin_c, theta)?,
            Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_subtract(Fixed::<S, F>::make_compute_int(1), cos_c)?, theta_sq)?,
        )
    };
    let k = hat_compute(omega)?;
    let k2 = k.try_mat_mul(&k)?;
    ComputeMatrix::<Fixed<S, F>>::identity(3).try_add(&k.try_scalar_mul(sinc)?)?.try_add(&k2.try_scalar_mul(half_cosc)?)
}

/// Rodrigues log at the compute tier: (omega, theta) with
/// theta = atan2(|vee(R - R^T)|, tr R - 1). Up to 90 degrees omega =
/// theta vee(R - R^T) / |vee(R - R^T)|, one quotient from the exact product.
/// Beyond 90 degrees the axis comes from the symmetric part,
/// (R + R^T) / 2 - cos(theta) I = (1 - cos(theta)) u u^T, which stays well
/// conditioned up to pi (the skew part vanishes there, and theta / (2 sin)
/// amplified its rounding: up to 70525 units in the mpmath round trip on
/// Q16.16 before 0.6.4),
/// with the sign of u taken from the skew part.
fn rodrigues_log_compute<S: Storage, const F: u32>(r: &ComputeMatrix<Fixed<S, F>>) -> Result<([Compute<Fixed<S, F>>; 3], Compute<Fixed<S, F>>), OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let one = Fixed::<S, F>::make_compute_int(1);
    let zero = Fixed::<S, F>::make_compute_int(0);
    let d = [
        Fixed::<S, F>::compute_checked_subtract(r.get(2, 1), r.get(1, 2))?,
        Fixed::<S, F>::compute_checked_subtract(r.get(0, 2), r.get(2, 0))?,
        Fixed::<S, F>::compute_checked_subtract(r.get(1, 0), r.get(0, 1))?,
    ];
    let tr_minus_one = Fixed::<S, F>::compute_checked_subtract(Fixed::<S, F>::compute_checked_add(Fixed::<S, F>::compute_checked_add(r.get(0, 0), r.get(1, 1))?, r.get(2, 2))?, one)?;
    let (_, d_norm) = angle_compute(&d)?;
    let d_zero = Fixed::<S, F>::compute_is_zero(&d_norm);

    if !Fixed::<S, F>::compute_is_negative(&tr_minus_one) {
        if d_zero {
            return Ok(([zero, zero, zero], zero));
        }
        let theta = atan2_compute(d_norm, tr_minus_one);
        let mut omega = [zero; 3];
        for i in 0..3 {
            omega[i] = kernels::divide_to_compute_nearest::<Fixed<S, F>>(S::widen_product(theta, d[i]), d_norm)?;
        }
        return Ok((omega, theta));
    }

    let theta = if d_zero { atan2_compute(zero, tr_minus_one) } else { atan2_compute(d_norm, tr_minus_one) };
    let cos_theta = Fixed::<S, F>::compute_halve(tr_minus_one);
    let one_minus_cos = Fixed::<S, F>::compute_checked_subtract(one, cos_theta)?;
    // largest diagonal entry: the largest axis component (|u_i| >= 1/sqrt(3))
    let mut i = 0;
    for k in 1..3 {
        if r.get(k, k) > r.get(i, i) { i = k; }
    }
    let ui_sq = Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_subtract(r.get(i, i), cos_theta)?, one_minus_cos)?;
    if Fixed::<S, F>::compute_is_negative(&ui_sq) || Fixed::<S, F>::compute_is_zero(&ui_sq) {
        return Err(OverflowDetected::DomainError);
    }
    let ui = Fixed::<S, F>::sqrt_at_compute_tier(ui_sq);
    let den = Fixed::<S, F>::compute_checked_multiply(Fixed::<S, F>::compute_checked_add(one_minus_cos, one_minus_cos)?, ui)?;
    let mut u = [zero; 3];
    for k in 0..3 {
        u[k] = if k == i { ui } else { Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_add(r.get(i, k), r.get(k, i))?, den)? };
    }
    // sin(theta) u = vee(R - R^T) / 2: u points along the skew part
    let mut dot = zero;
    for k in 0..3 { dot = Fixed::<S, F>::compute_checked_add(dot, Fixed::<S, F>::compute_checked_multiply(u[k], d[k])?)?; }
    let sign_flip = Fixed::<S, F>::compute_is_negative(&dot);
    let mut omega = [zero; 3];
    for k in 0..3 {
        let w = Fixed::<S, F>::compute_checked_multiply(theta, u[k])?;
        omega[k] = if sign_flip { Fixed::<S, F>::compute_checked_negate(w)? } else { w };
    }
    Ok((omega, theta))
}

/// SE(3) exp at the compute tier: [[R, V v], [0, 1]].
fn se3_exp_compute<S: Storage, const F: u32>(xi: &[Compute<Fixed<S, F>>]) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let omega = &xi[0..3];
    let r = rodrigues_exp_compute(omega)?;
    let (theta_sq, theta) = angle_compute(omega)?;
    let (c1, c2) = if theta < se3_series_threshold::<S, F>() {
        (
            series(theta_sq, &[(1, 2), (-1, 24), (1, 720), (-1, 40320)])?,
            series(theta_sq, &[(1, 6), (-1, 120), (1, 5040), (-1, 362880)])?,
        )
    } else {
        let (sin_c, cos_c) = Fixed::<S, F>::sincos_at_compute_tier(theta);
        // (theta - sin) / theta^2 / theta: theta^3 itself can round to 0
        // at the compute tier on narrow splits
        (
            Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_subtract(Fixed::<S, F>::make_compute_int(1), cos_c)?, theta_sq)?,
            Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_subtract(theta, sin_c)?, theta_sq)?, theta)?,
        )
    };
    let k = hat_compute(omega)?;
    let k2 = k.try_mat_mul(&k)?;
    let v_mat = ComputeMatrix::<Fixed<S, F>>::identity(3).try_add(&k.try_scalar_mul(c1)?)?.try_add(&k2.try_scalar_mul(c2)?)?;
    let t = v_mat.try_mul_vector_compute(&xi[3..6])?;
    Ok(ComputeMatrix::<Fixed<S, F>>::from_fn(4, 4, |i, j| {
        if i < 3 && j < 3 { r.get(i, j) }
        else if i < 3 { t[i] }
        else if j == 3 { Fixed::<S, F>::make_compute_int(1) }
        else { Fixed::<S, F>::make_compute_int(0) }
    }))
}

/// SE(3) log at the compute tier: [omega, V^-1 t].
fn se3_log_compute<S: Storage, const F: u32>(g: &ComputeMatrix<Fixed<S, F>>) -> Result<[Compute<Fixed<S, F>>; 6], OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let r = ComputeMatrix::<Fixed<S, F>>::from_fn(3, 3, |i, j| g.get(i, j));
    let t = [g.get(0, 3), g.get(1, 3), g.get(2, 3)];
    let (omega, theta) = rodrigues_log_compute(&r)?;
    let theta_sq = Fixed::<S, F>::compute_checked_multiply(theta, theta)?;
    let c2 = if theta < se3_series_threshold::<S, F>() {
        series(theta_sq, &[(1, 12), (1, 720), (1, 30240), (1, 1209600)])?
    } else {
        let one = Fixed::<S, F>::make_compute_int(1);
        let (sin_c, cos_c) = Fixed::<S, F>::sincos_at_compute_tier(theta);
        // alpha = theta sin(theta) / (2 (1 - cos(theta)))
        let one_minus_cos = Fixed::<S, F>::compute_checked_subtract(one, cos_c)?;
        let alpha = Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_multiply(theta, sin_c)?, Fixed::<S, F>::compute_checked_add(one_minus_cos, one_minus_cos)?)?;
        Fixed::<S, F>::compute_divide(Fixed::<S, F>::compute_checked_subtract(one, alpha)?, theta_sq)?
    };
    let k = hat_compute(&omega)?;
    let k2 = k.try_mat_mul(&k)?;
    let v_inv = ComputeMatrix::<Fixed<S, F>>::identity(3).try_sub(&k.halve())?.try_add(&k2.try_scalar_mul(c2)?)?;
    let v = v_inv.try_mul_vector_compute(&t)?;
    Ok([omega[0], omega[1], omega[2], v[0], v[1], v[2]])
}

/// g^-1 = [[R^T, -R^T t], [0, 1]] at the compute tier.
fn se3_inverse_compute<S: Storage, const F: u32>(g: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let mut out = ComputeMatrix::<Fixed<S, F>>::identity(4);
    for i in 0..3 {
        let mut acc = Fixed::<S, F>::make_compute_int(0);
        for k in 0..3 {
            out.set(i, k, g.get(k, i));
            acc = Fixed::<S, F>::compute_checked_add(acc, Fixed::<S, F>::compute_checked_multiply(g.get(k, i), g.get(k, 3))?)?;
        }
        out.set(i, 3, Fixed::<S, F>::compute_checked_negate(acc)?);
    }
    Ok(out)
}

fn up_all<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>) -> Vec<Compute<Fixed<S, F>>>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{ (0..v.len()).map(|i| up(v[i])).collect() }

/// SO(3) log_map at the compute tier: log(exp(base)^T exp(target)).
fn so3_log_map_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<[Compute<Fixed<S, F>>; 3], OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let g_base = rodrigues_exp_compute(&up_all(base))?;
    let g_target = rodrigues_exp_compute(&up_all(target))?;
    Ok(rodrigues_log_compute(&g_base.transpose().try_mat_mul(&g_target)?)?.0)
}

/// SE(3) log_map at the compute tier: log(exp(base)^-1 exp(target)).
fn se3_log_map_compute<S: Storage, const F: u32>(base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<[Compute<Fixed<S, F>>; 6], OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let g_base = se3_exp_compute(&up_all(base))?;
    let g_target = se3_exp_compute(&up_all(target))?;
    se3_log_compute(&se3_inverse_compute(&g_base)?.try_mat_mul(&g_target)?)
}

/// The raws of a vector and of a matrix (row-major).
fn vraws<S: Storage, const F: u32>(v: &FixedVector<Fixed<S, F>>) -> Vec<S> where Fixed<S, F>: FixedNum<Storage = S> { (0..v.len()).map(|i| v[i].raw()).collect() }
fn mraws<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> Vec<S> where Fixed<S, F>: FixedNum<Storage = S> {
    let mut out = Vec::with_capacity(m.rows() * m.cols());
    for i in 0..m.rows() { for j in 0..m.cols() { out.push(m.get(i, j).raw()); } }
    out
}
fn as_vector<S: Storage, const F: u32>(r: Vec<S>) -> FixedVector<Fixed<S, F>> where Fixed<S, F>: FixedNum<Storage = S> {
    FixedVector::from_slice(&r.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>())
}
fn as_matrix<S: Storage, const F: u32>(n: usize, r: Vec<S>) -> FixedMatrix<Fixed<S, F>> where Fixed<S, F>: FixedNum<Storage = S> {
    FixedMatrix::from_slice(n, n, &r.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>())
}

impl SO3 {
    /// hat: ω = [wx, wy, wz] → 3×3 skew-symmetric matrix.
    pub fn hat_so3<S: Storage, const F: u32>(omega: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let (wx, wy, wz) = (omega[0], omega[1], omega[2]);
        let z = Fixed::ZERO;
        FixedMatrix::<Fixed<S, F>>::from_slice(3, 3, &[z, -wz, wy, wz, z, -wx, -wy, wx, z])
    }

    /// vee: extract ω from skew-symmetric matrix.
    pub fn vee_so3<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        FixedVector::<Fixed<S, F>>::from_slice(&[m.get(2, 1), m.get(0, 2), m.get(1, 0)])
    }

    /// Rodrigues exponential: ω (3-vector) → rotation matrix R.
    ///
    /// R = I + sinc(θ)·\[ω\]× + half_cosc(θ)·\[ω\]×²
    ///
    /// **Precision:** θ² (exact), θ, the fused sincos, both coefficients (or
    /// their Taylor series below the threshold) and R are all at the compute
    /// tier; each entry is rounded to storage once. Before 0.6.4 θ² was
    /// rounded to storage and used as a divisor, so a θ just above the
    /// threshold with θ² below half a unit returned `Err(DivisionByZero)` on
    /// the i32 formats (omega = [0.002, 0, 0] at Q16.16).
    pub fn rodrigues_exp<S: Storage, const F: u32>(omega: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert_eq!(omega.len(), 3);
        match exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::So3Exp, &vraws(omega), &[], &[])? {
            Some(r) => Ok(as_matrix(3, r)),
            None => down_matrix(&rodrigues_exp_compute(&up_all(omega))?),
        }
    }

    /// Rodrigues logarithm: rotation matrix R → axis-angle ω.
    ///
    /// **Precision:** the trace, the skew part, θ = atan2(|vee(R - Rᵀ)|, tr R - 1)
    /// and the axis are at the compute tier; each component is rounded once.
    /// Up to 90 degrees ω = θ·vee(R - Rᵀ)/|vee(R - Rᵀ)|; beyond, the axis
    /// comes from the symmetric part of R, which stays well conditioned up
    /// to π (see `rodrigues_log_compute`).
    pub fn rodrigues_log<S: Storage, const F: u32>(r: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert!(r.rows() == 3 && r.cols() == 3, "rodrigues_log: R must be 3x3");
        match exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::So3Log, &mraws(r), &[], &[])? {
            Some(v) => Ok(as_vector(v)),
            None => down_vector(&rodrigues_log_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(r))?.0),
        }
    }
}

// SO(3) Manifold implementation
impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for SO3
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { 3 }

    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        u.dot_precise(v)
    }

    /// log(exp(base) exp(tangent)) with both exps, the product and the log
    /// at the compute tier; each component rounded once.
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::So3ExpMap, &vraws(base), &vraws(tangent), &[])? { return Ok(as_vector(v)); }
        let g_base = rodrigues_exp_compute(&up_all(base))?;
        let g_tangent = rodrigues_exp_compute(&up_all(tangent))?;
        down_vector(&rodrigues_log_compute(&g_base.try_mat_mul(&g_tangent)?)?.0)
    }

    /// log(exp(base)ᵀ exp(target)) entirely at the compute tier, rounded once.
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        // the same point: the relative rotation is exactly the identity. The
        // exact stage cannot see that through two exponentials (it went through
        // every precision undecided and the compute-tier result was returned)
        if vraws(base) == vraws(target) { return Ok(FixedVector::new(3)); }
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::So3LogMap, &vraws(base), &vraws(target), &[])? { return Ok(as_vector(v)); }
        down_vector(&so3_log_map_compute(base, target)?)
    }

    /// |log_map| of the exact values, one rounding.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        if vraws(p) == vraws(q) { return Ok(Fixed::ZERO); }
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::So3Dist, &vraws(p), &vraws(q), &[])? { return Ok(Fixed::from_raw(v[0])); }
        norm_to_storage(&so3_log_map_compute(p, q)?)
    }

    /// vee(R_half \[v\]× R_halfᵀ) = R_half v with R_half = exp(log_map / 2),
    /// the whole chain at the compute tier and each component rounded once.
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if vraws(base) == vraws(target) { return Ok(tangent.clone()); }
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::So3Transport, &vraws(base), &vraws(target), &vraws(tangent))? { return Ok(as_vector(v)); }
        let diff = so3_log_map_compute(base, target)?;
        let half = [Fixed::<S, F>::compute_halve(diff[0]), Fixed::<S, F>::compute_halve(diff[1]), Fixed::<S, F>::compute_halve(diff[2])];
        let r_half = rodrigues_exp_compute(&half)?;
        down_vector(&r_half.try_mul_vector_compute(&up_all(tangent))?)
    }
}

// SO(3) LieGroup implementation
impl<S: Storage, const F: u32> LieGroup<Fixed<S, F>> for SO3
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn algebra_dim(&self) -> usize { 3 }
    fn matrix_dim(&self) -> usize { 3 }
    fn identity_element(&self) -> FixedMatrix<Fixed<S, F>> { FixedMatrix::<Fixed<S, F>>::identity(3) }
    fn compose(&self, g1: &FixedMatrix<Fixed<S, F>>, g2: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { g1 * g2 }
    fn group_inverse(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { Ok(g.transpose()) }
    fn lie_exp(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { SO3::rodrigues_exp(xi) }
    fn lie_log(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SO3::rodrigues_log(g) }
    fn hat(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { SO3::hat_so3(xi) }
    fn vee(&self, xi_hat: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { SO3::vee_so3(xi_hat) }

    fn adjoint(&self, g: &FixedMatrix<Fixed<S, F>>, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        g.try_mul_vector(xi) // Ad_R(ω) = Rω for SO(3)
    }

    /// [ω₁, ω₂] = ω₁ × ω₂, each component one rounding of its exact value.
    fn bracket(&self, xi: &FixedVector<Fixed<S, F>>, eta: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        let c = cross_exact(xi, eta).expect("bracket: an entry leaves the compute tier");
        down_vector(&c).expect("SO3::bracket: result exceeds storage")
    }

    fn act(&self, g: &FixedMatrix<Fixed<S, F>>, point: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        g.mul_vector(point)
    }
}

// ============================================================================
// SE(3) — 3D rigid motions
// ============================================================================

/// SE(3): Special Euclidean group of 3D rigid body motions.
///
/// Elements: 4×4 homogeneous [[R, t], [0, 1]] where R ∈ SO(3), t ∈ R³.
/// Algebra se(3): 6-vectors (ω, v) where ω is rotational, v is translational.
pub struct SE3;

impl SE3 {
    /// hat: ξ = [ωx, ωy, ωz, vx, vy, vz] → 4×4 se(3) matrix.
    pub fn hat_se3<S: Storage, const F: u32>(xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert_eq!(xi.len(), 6);
        let z = Fixed::ZERO;
        FixedMatrix::<Fixed<S, F>>::from_slice(4, 4, &[
            z,     -xi[2], xi[1], xi[3],
            xi[2],  z,    -xi[0], xi[4],
            -xi[1], xi[0], z,     xi[5],
            z,      z,     z,     z,
        ])
    }

    /// vee: extract 6-vector from 4×4 se(3) matrix.
    pub fn vee_se3<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        FixedVector::<Fixed<S, F>>::from_slice(&[m.get(2, 1), m.get(0, 2), m.get(1, 0), m.get(0, 3), m.get(1, 3), m.get(2, 3)])
    }

    /// Extract R (3×3) from homogeneous matrix.
    pub fn extract_rotation<S: Storage, const F: u32>(g: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        g.submatrix(0, 0, 3, 3)
    }

    /// Extract t (3-vector) from homogeneous matrix.
    pub fn extract_translation<S: Storage, const F: u32>(g: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        FixedVector::<Fixed<S, F>>::from_slice(&[g.get(0, 3), g.get(1, 3), g.get(2, 3)])
    }

    /// Build 4×4 homogeneous from R and t.
    pub fn from_rt<S: Storage, const F: u32>(r: &FixedMatrix<Fixed<S, F>>, t: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let mut m = FixedMatrix::<Fixed<S, F>>::new(4, 4);
        m.set_submatrix(0, 0, r);
        m.set(0, 3, t[0]); m.set(1, 3, t[1]); m.set(2, 3, t[2]);
        m.set(3, 3, Fixed::one());
        m
    }

    /// SE(3) exponential: ξ = [ω, v] → [[R, V·v], [0, 1]].
    ///
    /// **Precision:** θ² (exact), the sincos, R, the V coefficients (their
    /// Taylor series below 2^(2 - F/2)) and V·v are at the compute tier; each
    /// entry is rounded to storage once. Before 0.6.4 θ² was rounded to
    /// storage (a `DivisionByZero` for small θ on the i32 formats) and the small-angle
    /// branch used the constants 1/2 and 1/6 alone (θ³/24·|v| truncation:
    /// 746 units at θ = 8.8e-6 on Q64.64).
    pub fn se3_exp<S: Storage, const F: u32>(xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        assert_eq!(xi.len(), 6);
        match exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::Se3Exp, &vraws(xi), &[], &[])? {
            Some(r) => Ok(as_matrix(4, r)),
            None => down_matrix(&se3_exp_compute(&up_all(xi))?),
        }
    }

    /// SE(3) logarithm: [[R, t], [0, 1]] → [ω, v].
    ///
    /// **Precision:** ω and θ from the compute-tier Rodrigues log (never
    /// rounded to storage before V⁻¹ is formed), the V⁻¹ coefficient (its
    /// Taylor series below 2^(2 - F/2)) and V⁻¹·t at the compute tier; each
    /// component is rounded once.
    pub fn se3_log<S: Storage, const F: u32>(g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        match exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::Se3Log, &mraws(g), &[], &[])? {
            Some(v) => Ok(as_vector(v)),
            None => down_vector(&se3_log_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(g))?),
        }
    }
}

// SE(3) Manifold implementation
impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for SE3
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { 6 }

    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        u.dot_precise(v)
    }

    /// log(exp(base) exp(tangent)) entirely at the compute tier, rounded once.
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::Se3ExpMap, &vraws(base), &vraws(tangent), &[])? { return Ok(as_vector(v)); }
        let g_base = se3_exp_compute(&up_all(base))?;
        let g_tangent = se3_exp_compute(&up_all(tangent))?;
        down_vector(&se3_log_compute(&g_base.try_mat_mul(&g_tangent)?)?)
    }

    /// log(exp(base)⁻¹ exp(target)) entirely at the compute tier (the inverse
    /// [[Rᵀ, -Rᵀt], [0, 1]] included), rounded once.
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        // the same point: the relative motion is exactly the identity (see SO(3))
        if vraws(base) == vraws(target) { return Ok(FixedVector::new(6)); }
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::Se3LogMap, &vraws(base), &vraws(target), &[])? { return Ok(as_vector(v)); }
        down_vector(&se3_log_map_compute(base, target)?)
    }

    /// |log_map| from the compute-tier log, one rounding.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        if vraws(p) == vraws(q) { return Ok(Fixed::ZERO); }
        if let Some(v) = exact_forms::settled::<Fixed<S, F>>(exact_forms::Op::Se3Dist, &vraws(p), &vraws(q), &[])? { return Ok(Fixed::from_raw(v[0])); }
        norm_to_storage(&se3_log_map_compute(p, q)?)
    }

    /// No parallel transport is defined here: SE(3) has no bi-invariant metric, so
    /// the transport depends on a choice this type does not make.
    /// Between a point and itself the tangent is returned; for two distinct
    /// points this is `Err(DomainError)`. (Through 0.7.8 it returned the
    /// tangent unchanged for any two points.)
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if vraws(base) == vraws(target) { Ok(tangent.clone()) } else { Err(OverflowDetected::DomainError) }
    }
}

// SE(3) LieGroup implementation
impl<S: Storage, const F: u32> LieGroup<Fixed<S, F>> for SE3
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn algebra_dim(&self) -> usize { 6 }
    fn matrix_dim(&self) -> usize { 4 }
    fn identity_element(&self) -> FixedMatrix<Fixed<S, F>> { FixedMatrix::<Fixed<S, F>>::identity(4) }
    fn compose(&self, g1: &FixedMatrix<Fixed<S, F>>, g2: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { g1 * g2 }

    /// [[Rᵀ, -Rᵀt], [0, 1]]: each translation entry one rounding of the exact
    /// negated sum.
    fn group_inverse(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> {
        let r = SE3::extract_rotation(g);
        let t = SE3::extract_translation(g);
        let rt = r.transpose();
        let t_raw: Vec<S> = (0..3).map(|i| t[i].raw()).collect();
        let mut neg_rt_t = FixedVector::<Fixed<S, F>>::new(3);
        for i in 0..3 {
            let col: Vec<S> = (0..3).map(|k| r.get(k, i).raw()).collect();
            neg_rt_t[i] = down(Fixed::<S, F>::compute_checked_negate(kernels::exact_dot::<Fixed<S, F>>(&col, &t_raw)?)?)?;
        }
        Ok(SE3::from_rt(&rt, &neg_rt_t))
    }

    fn lie_exp(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { SE3::se3_exp(xi) }
    fn lie_log(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SE3::se3_log(g) }
    fn hat(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { SE3::hat_se3(xi) }
    fn vee(&self, xi_hat: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { SE3::vee_se3(xi_hat) }

    /// Ad_g(ω, v) = (Rω, Rv + t × Rω): Rω and Rv exact at the compute tier,
    /// t × Rω exact at 3F, each component rounded once.
    fn adjoint(&self, g: &FixedMatrix<Fixed<S, F>>, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let r = SE3::extract_rotation(g);
        let t = SE3::extract_translation(g);
        let omega: Vec<S> = (0..3).map(|i| xi[i].raw()).collect();
        let v: Vec<S> = (0..3).map(|i| xi[3 + i].raw()).collect();
        let mut r_omega = [Fixed::<S, F>::make_compute_int(0); 3];
        let mut r_v = [Fixed::<S, F>::make_compute_int(0); 3];
        for i in 0..3 {
            let row: Vec<S> = (0..3).map(|k| r.get(i, k).raw()).collect();
            r_omega[i] = kernels::exact_dot::<Fixed<S, F>>(&row, &omega)?;
            r_v[i] = kernels::exact_dot::<Fixed<S, F>>(&row, &v)?;
        }
        let one = Fixed::one().raw();
        let mut out = FixedVector::<Fixed<S, F>>::new(6);
        for i in 0..3 {
            out[i] = down(r_omega[i])?;
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            // (t × Rω)_i = t_j (Rω)_k - t_k (Rω)_j
            out[3 + i] = triple_to_storage(&[
                (r_v[i], one),
                (r_omega[k], t[j].raw()),
                (Fixed::<S, F>::compute_checked_negate(r_omega[j])?, t[k].raw()),
            ], false)?;
        }
        Ok(out)
    }

    /// [(ω₁, v₁), (ω₂, v₂)] = (ω₁ × ω₂, ω₁ × v₂ - ω₂ × v₁), each component one
    /// rounding of its exact value.
    fn bracket(&self, xi: &FixedVector<Fixed<S, F>>, eta: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        let w1 = FixedVector::<Fixed<S, F>>::from_slice(&[xi[0], xi[1], xi[2]]);
        let v1 = FixedVector::<Fixed<S, F>>::from_slice(&[xi[3], xi[4], xi[5]]);
        let w2 = FixedVector::<Fixed<S, F>>::from_slice(&[eta[0], eta[1], eta[2]]);
        let v2 = FixedVector::<Fixed<S, F>>::from_slice(&[eta[3], eta[4], eta[5]]);
        let w = cross_exact(&w1, &w2).expect("bracket: an entry leaves the compute tier");
        let (a, b) = (cross_exact(&w1, &v2).expect("bracket: an entry leaves the compute tier"), cross_exact(&w2, &v1).expect("bracket: an entry leaves the compute tier"));
        let out = [w[0], w[1], w[2],
            Fixed::<S, F>::compute_subtract(a[0], b[0]), Fixed::<S, F>::compute_subtract(a[1], b[1]), Fixed::<S, F>::compute_subtract(a[2], b[2])];
        down_vector(&out).expect("SE3::bracket: result exceeds storage")
    }

    fn act(&self, g: &FixedMatrix<Fixed<S, F>>, point: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        let r = SE3::extract_rotation(g);
        let t = SE3::extract_translation(g);
        &r.mul_vector(point) + &t
    }
}

// ============================================================================
// SO(n) — General rotations via matrix_exp/matrix_log
// ============================================================================

/// SO(n): General special orthogonal group.
///
/// For n=3, prefer `SO3` (closed-form Rodrigues, faster + more precise).
/// For n>3, uses `matrix_exp`/`matrix_log` from L1D.
pub struct SOn {
    pub n: usize,
}

impl SOn {
    /// hat: vector → skew-symmetric n×n matrix.
    /// Convention: upper-triangular entries in row-major order.
    pub fn hat_son<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        self.try_hat_son(xi).expect("SOn::hat_son: the negative of an entry leaves the format")
    }

    /// The coordinates of a skew matrix: its upper triangle, row by row.
    fn pick(&self) -> Vec<(usize, usize)> { (0..self.n).flat_map(|i| ((i + 1)..self.n).map(move |j| (i, j))).collect() }

    /// A map through the exact evaluation; `Ok(None)` where it did not decide.
    #[allow(clippy::type_complexity)]
    fn certified<S: Storage, const F: u32>(&self, map: exact_forms::GroupMap, a: &FixedVector<Fixed<S, F>>, b: Option<&FixedVector<Fixed<S, F>>>, c: Option<&FixedVector<Fixed<S, F>>>) -> Result<Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let (ha, hb, hc) = (self.try_hat_son(a)?, b.map(|x| self.try_hat_son(x)).transpose()?, c.map(|x| self.try_hat_son(x)).transpose()?);
        Ok(certified_group_map(self.n, map, true, exact_forms::Project::Skew, &self.pick(), &ha, hb.as_ref(), hc.as_ref()))
    }

    /// [`hat_son`](Self::hat_son) for the fallible maps: `Err(TierOverflow)`
    /// for an entry equal to the word's minimum, whose negative does not exist.
    fn try_hat_son<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let mut m = FixedMatrix::<Fixed<S, F>>::new(n, n);
        let mut k = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                m.set(i, j, xi[k]);
                m.set(j, i, xi[k].try_neg()?);
                k += 1;
            }
        }
        Ok(m)
    }

    /// vee: skew-symmetric n×n matrix → vector.
    pub fn vee_son<S: Storage, const F: u32>(&self, m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let dim = n * (n - 1) / 2;
        let mut v = FixedVector::<Fixed<S, F>>::new(dim);
        let mut k = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                v[k] = m.get(i, j);
                k += 1;
            }
        }
        v
    }

    /// vee of a compute-tier skew matrix, each component rounded once.
    fn vee_son_compute<S: Storage, const F: u32>(&self, m: &ComputeMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let mut v = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n { v.push(m.get(i, j)); }
        }
        down_vector(&v)
    }

    /// The upper-triangle coordinates of skew(log g) at the compute tier.
    fn log_compute<S: Storage, const F: u32>(&self, g: &ComputeMatrix<Fixed<S, F>>) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let skew = skew_half(&verified_log_compute(g)?)?;
        let n = self.n;
        let mut v = Vec::with_capacity(n * (n - 1) / 2);
        for i in 0..n {
            for j in (i + 1)..n { v.push(skew.get(i, j)); }
        }
        Ok(v)
    }

    fn exp_compute<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        matrix_exp_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&self.try_hat_son(xi)?))
    }

    fn log_map_compute<S: Storage, const F: u32>(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let g = self.exp_compute(base)?.transpose().try_mat_mul(&self.exp_compute(target)?)?;
        self.log_compute(&g)
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for SOn
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.n * (self.n - 1) / 2 }
    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> { u.dot_precise(v) }

    /// log(exp(base) exp(tangent)): both matrix exps, the product, the matrix
    /// log and its skew part at the compute tier, rounded once.
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = self.certified(exact_forms::GroupMap::Exp, base, Some(tangent), None)? { return r; }
        let g = self.exp_compute(base)?.try_mat_mul(&self.exp_compute(tangent)?)?;
        down_vector(&self.log_compute(&g)?)
    }

    /// log(exp(base)ᵀ exp(target)), as [`exp_map`](Manifold::exp_map).
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = self.certified(exact_forms::GroupMap::Log, base, Some(target), None)? { return r; }
        down_vector(&self.log_map_compute(base, target)?)
    }

    /// |log_map|, as [`exp_map`](Manifold::exp_map): the logarithm, its norm
    /// and the root are one evaluation. Zero between a point and itself.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        if vraws(p) == vraws(q) { return Ok(Fixed::ZERO); }
        if let Some(r) = self.certified(exact_forms::GroupMap::Distance, p, Some(q), None)? { return r.map(|v| v[0]); }
        norm_to_storage(&self.log_map_compute(p, q)?)
    }

    /// Parallel transport along the geodesic from `base` to `target` for the
    /// bi-invariant metric: `vee(G c^ G^T)` with `G = exp(log_map / 2)`, the
    /// logarithm, the half-way rotation and the conjugation at the compute
    /// tier, each component rounded once (`SO3` is the closed form of the
    /// same map). Between a point and itself the tangent is returned.
    /// (Through 0.7.8 this returned the tangent unchanged for any two points.)
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if vraws(base) == vraws(target) { return Ok(tangent.clone()); }
        if let Some(r) = self.certified(exact_forms::GroupMap::Transport, base, Some(target), Some(tangent))? { return r; }
        let omega = self.log_map_compute(base, target)?;
        let n = self.n;
        let mut half = ComputeMatrix::<Fixed<S, F>>::new(n, n);
        let mut k = 0;
        for i in 0..n {
            for j in (i + 1)..n {
                let h = Fixed::<S, F>::compute_halve(omega[k]);
                half.set(i, j, h);
                half.set(j, i, Fixed::<S, F>::compute_checked_negate(h)?);
                k += 1;
            }
        }
        let g = matrix_exp_compute(&half)?;
        let c = ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&self.try_hat_son(tangent)?);
        self.vee_son_compute(&g.try_mat_mul(&c)?.try_mat_mul(&g.transpose())?)
    }
}

impl<S: Storage, const F: u32> LieGroup<Fixed<S, F>> for SOn
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn algebra_dim(&self) -> usize { self.n * (self.n - 1) / 2 }
    fn matrix_dim(&self) -> usize { self.n }
    fn identity_element(&self) -> FixedMatrix<Fixed<S, F>> { FixedMatrix::<Fixed<S, F>>::identity(self.n) }
    fn compose(&self, g1: &FixedMatrix<Fixed<S, F>>, g2: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { g1 * g2 }
    fn group_inverse(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { Ok(g.transpose()) }

    fn lie_exp(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> {
        matrix_exp(&self.try_hat_son(xi)?)
    }

    /// vee((log g - (log g)ᵀ) / 2) with the matrix log and the skew part at
    /// the compute tier, each component rounded once.
    fn lie_log(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = certified_group_map(self.n, exact_forms::GroupMap::LieLog, true, exact_forms::Project::Skew, &self.pick(), g, None, None) { return r; }
        down_vector(&self.log_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(g))?)
    }

    fn hat(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { self.hat_son(xi) }
    fn vee(&self, xi_hat: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { self.vee_son(xi_hat) }

    /// vee(g ξ^ gᵀ), each component one rounding of its exact value.
    fn adjoint(&self, g: &FixedMatrix<Fixed<S, F>>, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        Ok(self.vee_son(&conjugate_exact(g, &self.try_hat_son(xi)?, g)?))
    }

    /// vee(AB - BA), each component one rounding of its exact value.
    fn bracket(&self, xi: &FixedVector<Fixed<S, F>>, eta: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        self.vee_son_compute(&commutator_exact(&self.hat_son(xi), &self.hat_son(eta)).expect("bracket: an entry leaves the compute tier"))
            .expect("SOn::bracket: result exceeds storage")
    }

    fn act(&self, g: &FixedMatrix<Fixed<S, F>>, point: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        g.mul_vector(point)
    }
}

// ============================================================================
// GL(n) — General linear group (invertible n×n matrices)
// ============================================================================

/// GL(n): General linear group of invertible n×n matrices.
///
/// The most general matrix Lie group. Compose = matmul, inverse = LU-based.
/// Algebra gl(n) = all n×n matrices (no constraint), parameterized as n²-vectors.
///
/// **FASC-UGOD integration:** lie_exp/lie_log route through matrix_exp/matrix_log
/// which internally use ComputeMatrix<Fixed<S, F>> at tier N+1. Inverse uses LU with
/// compute_tier_sub_dot_raw. All precision guarantees from L1D flow through.
pub struct GLn {
    pub n: usize,
}

impl GLn {
    /// hat: n²-vector → n×n matrix (row-major).
    pub fn hat_gln<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        FixedMatrix::<Fixed<S, F>>::from_fn(n, n, |i, j| xi[i * n + j])
    }

    /// vee: n×n matrix → n²-vector (row-major).
    pub fn vee_gln<S: Storage, const F: u32>(&self, m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let mut v = FixedVector::<Fixed<S, F>>::new(n * n);
        for i in 0..n {
            for j in 0..n {
                v[i * n + j] = m.get(i, j);
            }
        }
        v
    }

    /// A map through the exact evaluation; `None` where it did not decide.
    fn certified<S: Storage, const F: u32>(&self, map: exact_forms::GroupMap, a: &FixedVector<Fixed<S, F>>, b: &FixedVector<Fixed<S, F>>) -> Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let pick: Vec<(usize, usize)> = (0..n * n).map(|k| (k / n, k % n)).collect();
        certified_group_map(n, map, false, exact_forms::Project::None, &pick, &self.hat_gln(a), Some(&self.hat_gln(b)), None)
    }

    fn vee_gln_compute<S: Storage, const F: u32>(&self, m: &ComputeMatrix<Fixed<S, F>>) -> Vec<Compute<Fixed<S, F>>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        (0..n * n).map(|k| m.get(k / n, k % n)).collect()
    }

    fn exp_compute<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        matrix_exp_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&self.hat_gln(xi)))
    }

    fn log_map_compute<S: Storage, const F: u32>(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let g = inverse_compute(&self.exp_compute(base)?)?.try_mat_mul(&self.exp_compute(target)?)?;
        Ok(self.vee_gln_compute(&verified_log_compute(&g)?))
    }
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for GLn
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.n * self.n }

    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> {
        u.dot_precise(v)
    }

    /// log(exp(base) exp(tangent)) with the exps, the product and the log at
    /// the compute tier, rounded once.
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = self.certified(exact_forms::GroupMap::Exp, base, tangent) { return r; }
        let g = self.exp_compute(base)?.try_mat_mul(&self.exp_compute(tangent)?)?;
        down_vector(&self.vee_gln_compute(&verified_log_compute(&g)?))
    }

    /// log(exp(base)⁻¹ exp(target)) with a compute-tier LU inverse (the
    /// storage LU inverse carried O(κ) units into the log before 0.6.4),
    /// rounded once.
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = self.certified(exact_forms::GroupMap::Log, base, target) { return r; }
        down_vector(&self.log_map_compute(base, target)?)
    }

    /// |log_map|: the logarithm, its norm and the root as one evaluation.
    /// Zero between a point and itself.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        if vraws(p) == vraws(q) { return Ok(Fixed::ZERO); }
        if let Some(r) = self.certified(exact_forms::GroupMap::Distance, p, q) { return r.map(|v| v[0]); }
        norm_to_storage(&self.log_map_compute(p, q)?)
    }

    /// No parallel transport is defined here: GL(n) has no bi-invariant metric, so the
    /// transport depends on a choice this type does not make.
    /// Between a point and itself the tangent is returned; for two distinct
    /// points this is `Err(DomainError)`. (Through 0.7.8 it returned the
    /// tangent unchanged for any two points.)
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if vraws(base) == vraws(target) { Ok(tangent.clone()) } else { Err(OverflowDetected::DomainError) }
    }
}

impl<S: Storage, const F: u32> LieGroup<Fixed<S, F>> for GLn
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn algebra_dim(&self) -> usize { self.n * self.n }
    fn matrix_dim(&self) -> usize { self.n }
    fn identity_element(&self) -> FixedMatrix<Fixed<S, F>> { FixedMatrix::<Fixed<S, F>>::identity(self.n) }
    fn compose(&self, g1: &FixedMatrix<Fixed<S, F>>, g2: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { g1 * g2 }
    /// g⁻¹, correctly rounded ([`derived::inverse`](super::derived::inverse)).
    fn group_inverse(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> {
        crate::fixed_point::imperative::derived::inverse(g)
    }
    fn lie_exp(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { matrix_exp(&self.hat_gln(xi)) }
    fn lie_log(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { Ok(self.vee_gln(&matrix_log(g)?)) }
    fn hat(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { self.hat_gln(xi) }
    fn vee(&self, xi_hat: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { self.vee_gln(xi_hat) }

    /// vee(g ξ^ g⁻¹), correctly rounded (nearest, ties toward +infinity): the
    /// value is rational in the entries and goes through the exact tree
    /// evaluation; the compute-tier form answers where it does not decide
    /// (a singular `g`: its error).
    fn adjoint(&self, g: &FixedMatrix<Fixed<S, F>>, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        let n = self.n;
        let pick: Vec<(usize, usize)> = (0..n * n).map(|k| (k / n, k % n)).collect();
        if let Some(r) = certified_group_map(n, exact_forms::GroupMap::Adjoint, false, exact_forms::Project::None, &pick, g, Some(&self.hat_gln(xi)), None) { return r; }
        down_vector(&self.vee_gln_compute(&conjugate_by_inverse(g, &self.hat_gln(xi))?))
    }

    /// vee(AB - BA), each component one rounding of its exact value.
    fn bracket(&self, xi: &FixedVector<Fixed<S, F>>, eta: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        let c = commutator_exact(&self.hat_gln(xi), &self.hat_gln(eta)).expect("bracket: an entry leaves the compute tier");
        down_vector(&self.vee_gln_compute(&c)).expect("GLn::bracket: result exceeds storage")
    }

    fn act(&self, g: &FixedMatrix<Fixed<S, F>>, point: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { g.mul_vector(point) }
}

// ============================================================================
// O(n) — Orthogonal group (rotations + reflections, det = ±1)
// ============================================================================

/// O(n): Orthogonal group: matrices with QᵀQ = I, det = ±1.
///
/// Same algebra as SO(n) (skew-symmetric), but includes reflections.
/// Inverse = transpose (exact, no LU). Delegates to SOn for exp/log.
///
/// **FASC-UGOD integration:** Identical to SOn: matrix_exp on skew-symmetric
/// input guarantees orthogonal output at tier N+1.
pub struct On {
    pub n: usize,
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for On
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.n * (self.n - 1) / 2 }
    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> { u.dot_precise(v) }
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SOn { n: self.n }.exp_map(base, tangent) }
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SOn { n: self.n }.log_map(base, target) }
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> { SOn { n: self.n }.distance(p, q) }
    /// The transport of `SOn` (the same algebra and metric).
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SOn { n: self.n }.parallel_transport(base, target, tangent) }
}

impl<S: Storage, const F: u32> LieGroup<Fixed<S, F>> for On
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn algebra_dim(&self) -> usize { self.n * (self.n - 1) / 2 }
    fn matrix_dim(&self) -> usize { self.n }
    fn identity_element(&self) -> FixedMatrix<Fixed<S, F>> { FixedMatrix::<Fixed<S, F>>::identity(self.n) }
    fn compose(&self, g1: &FixedMatrix<Fixed<S, F>>, g2: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { g1 * g2 }
    fn group_inverse(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { Ok(g.transpose()) }
    fn lie_exp(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { SOn { n: self.n }.lie_exp(xi) }
    fn lie_log(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SOn { n: self.n }.lie_log(g) }
    fn hat(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { SOn { n: self.n }.hat_son(xi) }
    fn vee(&self, xi_hat: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { SOn { n: self.n }.vee_son(xi_hat) }
    fn adjoint(&self, g: &FixedMatrix<Fixed<S, F>>, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> { SOn { n: self.n }.adjoint(g, xi) }
    fn bracket(&self, xi: &FixedVector<Fixed<S, F>>, eta: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { SOn { n: self.n }.bracket(xi, eta) }
    fn act(&self, g: &FixedMatrix<Fixed<S, F>>, point: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { g.mul_vector(point) }
}

// ============================================================================
// SL(n) — Special linear group (det = 1, traceless algebra)
// ============================================================================

/// SL(n): Special linear group: n×n matrices with det = 1.
///
/// Algebra sl(n) = traceless n×n matrices (tr(A) = 0), dimension n²-1.
/// det(exp(A)) = exp(tr(A)) = 1 when A is traceless: algebraic guarantee.
///
/// **FASC-UGOD integration:** lie_exp via matrix_exp at tier N+1 (Padé [6/6]).
/// The traceless constraint is preserved exactly by the exponential. lie_log
/// projects back to traceless via `project_traceless` to absorb numerical drift.
/// Inverse uses LU with compute_tier_sub_dot_raw.
pub struct SLn {
    pub n: usize,
}

impl SLn {
    /// hat: (n²-1)-vector → traceless n×n matrix.
    ///
    /// Layout: first (n-1) entries = diagonal d\[0\]..d\[n-2\],
    /// remaining n²-n entries = off-diagonal row-major.
    /// d\[n-1\] = -(d\[0\]+...+d\[n-2\]) enforces tr=0.
    pub fn hat_sln<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        self.try_hat_sln(xi).expect("SLn::hat_sln: the trace term leaves the format")
    }

    /// The coordinates of a traceless matrix: the first n - 1 diagonal
    /// entries, then the off-diagonal entries row by row.
    fn pick(&self) -> Vec<(usize, usize)> {
        let n = self.n;
        (0..n - 1).map(|i| (i, i)).chain((0..n * n).map(move |k| (k / n, k % n)).filter(|&(i, j)| i != j)).collect()
    }

    /// A map through the exact evaluation; `Ok(None)` where it did not decide.
    #[allow(clippy::type_complexity)]
    fn certified<S: Storage, const F: u32>(&self, map: exact_forms::GroupMap, a: &FixedVector<Fixed<S, F>>, b: &FixedVector<Fixed<S, F>>) -> Result<Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        Ok(certified_group_map(self.n, map, false, exact_forms::Project::Traceless, &self.pick(), &self.try_hat_sln(a)?, Some(&self.try_hat_sln(b)?), None))
    }

    /// [`hat_sln`](Self::hat_sln) for the fallible maps: `Err(TierOverflow)`
    /// where the sum of the diagonal coordinates, or its negative, leaves
    /// the format.
    fn try_hat_sln<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let mut m = FixedMatrix::<Fixed<S, F>>::new(n, n);
        let mut trace_sum = Fixed::ZERO;
        for i in 0..n - 1 {
            m.set(i, i, xi[i]);
            trace_sum = trace_sum.try_add(xi[i])?;
        }
        m.set(n - 1, n - 1, trace_sum.try_neg()?);
        let mut k = n - 1;
        for i in 0..n {
            for j in 0..n {
                if i != j { m.set(i, j, xi[k]); k += 1; }
            }
        }
        Ok(m)
    }

    /// vee: traceless n×n matrix → (n²-1)-vector.
    pub fn vee_sln<S: Storage, const F: u32>(&self, m: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let mut v = FixedVector::<Fixed<S, F>>::new(n * n - 1);
        for i in 0..n - 1 { v[i] = m.get(i, i); }
        let mut k = n - 1;
        for i in 0..n {
            for j in 0..n {
                if i != j { v[k] = m.get(i, j); k += 1; }
            }
        }
        v
    }

    /// Project matrix onto sl(n) by removing trace: A - (tr(A)/n)·I.
    ///
    /// The trace (exact), tr/n and each diagonal difference are at the compute
    /// tier; each diagonal entry is rounded once (before 0.6.4 tr/n was
    /// rounded to storage and then subtracted, and the trace summed at
    /// storage).
    pub fn project_traceless<S: Storage, const F: u32>(m: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        down_matrix(&project_traceless_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(m)).expect("SLn::project_traceless: an entry leaves the compute tier"))
            .expect("SLn::project_traceless: result exceeds storage")
    }

    fn vee_sln_compute<S: Storage, const F: u32>(&self, m: &ComputeMatrix<Fixed<S, F>>) -> Vec<Compute<Fixed<S, F>>>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let n = self.n;
        let mut v: Vec<Compute<Fixed<S, F>>> = (0..n - 1).map(|i| m.get(i, i)).collect();
        for i in 0..n {
            for j in 0..n {
                if i != j { v.push(m.get(i, j)); }
            }
        }
        v
    }

    fn exp_compute<S: Storage, const F: u32>(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        matrix_exp_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(&self.try_hat_sln(xi)?))
    }

    /// vee(project_traceless(log g)) at the compute tier.
    fn log_compute<S: Storage, const F: u32>(&self, g: &ComputeMatrix<Fixed<S, F>>) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        Ok(self.vee_sln_compute(&project_traceless_compute(&verified_log_compute(g)?)?))
    }

    fn log_map_compute<S: Storage, const F: u32>(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<Vec<Compute<Fixed<S, F>>>, OverflowDetected>
    where
        Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
        {
        let g = inverse_compute(&self.exp_compute(base)?)?.try_mat_mul(&self.exp_compute(target)?)?;
        self.log_compute(&g)
    }
}

/// A - (tr(A)/n) I at the compute tier.
fn project_traceless_compute<S: Storage, const F: u32>(m: &ComputeMatrix<Fixed<S, F>>) -> Result<ComputeMatrix<Fixed<S, F>>, OverflowDetected>
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    let n = m.rows();
    let mut trace = Fixed::<S, F>::make_compute_int(0);
    for i in 0..n { trace = Fixed::<S, F>::compute_checked_add(trace, m.get(i, i))?; }
    let trace_per_n = Fixed::<S, F>::compute_mul_div_int(trace, 1, n as i64)?;
    let mut result = m.copy();
    for i in 0..n { result.set(i, i, Fixed::<S, F>::compute_checked_subtract(m.get(i, i), trace_per_n)?); }
    Ok(result)
}

impl<S: Storage, const F: u32> Manifold<Fixed<S, F>> for SLn
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn dimension(&self) -> usize { self.n * self.n - 1 }
    fn inner_product(&self, _base: &FixedVector<Fixed<S, F>>, u: &FixedVector<Fixed<S, F>>, v: &FixedVector<Fixed<S, F>>) -> Fixed<S, F> { u.dot_precise(v) }

    /// log(exp(base) exp(tangent)), projected traceless, at the compute tier;
    /// rounded once.
    fn exp_map(&self, base: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = self.certified(exact_forms::GroupMap::Exp, base, tangent)? { return r; }
        let g = self.exp_compute(base)?.try_mat_mul(&self.exp_compute(tangent)?)?;
        down_vector(&self.log_compute(&g)?)
    }

    /// log(exp(base)⁻¹ exp(target)), projected traceless, as
    /// [`exp_map`](Manifold::exp_map).
    fn log_map(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = self.certified(exact_forms::GroupMap::Log, base, target)? { return r; }
        down_vector(&self.log_map_compute(base, target)?)
    }

    /// |log_map|: the logarithm, its norm and the root as one evaluation.
    /// Zero between a point and itself.
    fn distance(&self, p: &FixedVector<Fixed<S, F>>, q: &FixedVector<Fixed<S, F>>) -> Result<Fixed<S, F>, OverflowDetected> {
        if vraws(p) == vraws(q) { return Ok(Fixed::ZERO); }
        if let Some(r) = self.certified(exact_forms::GroupMap::Distance, p, q)? { return r.map(|v| v[0]); }
        norm_to_storage(&self.log_map_compute(p, q)?)
    }
    /// No parallel transport is defined here: SL(n) has no bi-invariant metric, so the
    /// transport depends on a choice this type does not make.
    /// Between a point and itself the tangent is returned; for two distinct
    /// points this is `Err(DomainError)`. (Through 0.7.8 it returned the
    /// tangent unchanged for any two points.)
    fn parallel_transport(&self, base: &FixedVector<Fixed<S, F>>, target: &FixedVector<Fixed<S, F>>, tangent: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if vraws(base) == vraws(target) { Ok(tangent.clone()) } else { Err(OverflowDetected::DomainError) }
    }
}

impl<S: Storage, const F: u32> LieGroup<Fixed<S, F>> for SLn
where
    Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions,
{
    fn algebra_dim(&self) -> usize { self.n * self.n - 1 }
    fn matrix_dim(&self) -> usize { self.n }
    fn identity_element(&self) -> FixedMatrix<Fixed<S, F>> { FixedMatrix::<Fixed<S, F>>::identity(self.n) }
    fn compose(&self, g1: &FixedMatrix<Fixed<S, F>>, g2: &FixedMatrix<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { g1 * g2 }
    /// g⁻¹, correctly rounded ([`derived::inverse`](super::derived::inverse)).
    fn group_inverse(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> {
        crate::fixed_point::imperative::derived::inverse(g)
    }
    fn lie_exp(&self, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedMatrix<Fixed<S, F>>, OverflowDetected> { matrix_exp(&self.try_hat_sln(xi)?) }

    /// vee(project_traceless(log g)) with the matrix log and the projection at
    /// the compute tier, each component rounded once.
    fn lie_log(&self, g: &FixedMatrix<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = certified_group_map(self.n, exact_forms::GroupMap::LieLog, false, exact_forms::Project::Traceless, &self.pick(), g, None, None) { return r; }
        down_vector(&self.log_compute(&ComputeMatrix::<Fixed<S, F>>::from_fixed_matrix(g))?)
    }

    fn hat(&self, xi: &FixedVector<Fixed<S, F>>) -> FixedMatrix<Fixed<S, F>> { self.hat_sln(xi) }
    fn vee(&self, xi_hat: &FixedMatrix<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { self.vee_sln(xi_hat) }

    /// vee(project_traceless(g ξ^ g⁻¹)), correctly rounded as `GLn::adjoint`.
    fn adjoint(&self, g: &FixedMatrix<Fixed<S, F>>, xi: &FixedVector<Fixed<S, F>>) -> Result<FixedVector<Fixed<S, F>>, OverflowDetected> {
        if let Some(r) = certified_group_map(self.n, exact_forms::GroupMap::Adjoint, false, exact_forms::Project::Traceless, &self.pick(), g, Some(&self.try_hat_sln(xi)?), None) { return r; }
        let conj = conjugate_by_inverse(g, &self.try_hat_sln(xi)?)?;
        down_vector(&self.vee_sln_compute(&project_traceless_compute(&conj)?))
    }

    /// vee(AB - BA), each component one rounding of its exact value.
    fn bracket(&self, xi: &FixedVector<Fixed<S, F>>, eta: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> {
        let c = commutator_exact(&self.hat_sln(xi), &self.hat_sln(eta)).expect("bracket: an entry leaves the compute tier");
        down_vector(&self.vee_sln_compute(&c)).expect("SLn::bracket: result exceeds storage")
    }

    fn act(&self, g: &FixedMatrix<Fixed<S, F>>, point: &FixedVector<Fixed<S, F>>) -> FixedVector<Fixed<S, F>> { g.mul_vector(point) }
}

// ============================================================================
// Correctly rounded closed forms (`docs/design/CORRECT_ROUNDING.md`)
// ============================================================================
//
// SO(3) and SE(3) exp, log and the manifold maps built on them, written once
// over `exact::Num` and settled per component (compute tier first, `Mpf`
// while undecided). Each output is the exact value of the formula on the
// stored inputs, rounded once. A branch the formula takes on a sign (the
// trace beyond 90 degrees, the axis orientation) must be certain on the
// backend, or the evaluation moves up in precision; if no precision settles
// it (an exactly 90 degree composite), the compute-tier result stands.

pub(crate) mod exact_forms {
    use super::*;
    use crate::fixed_point::domains::binary_fixed::transcendental::mpf::MpfErr;
    use crate::fixed_point::exact::{settle, Formula, Num};

    type R<X> = Result<X, MpfErr>;

    /// The maps of the matrix groups SO(n), O(n), GL(n) and SL(n) on the
    /// certified matrix functions (`matrix_functions::exact_forms`), each one
    /// evaluation with one rounding. `a`, `b`, `c` are `n x n` matrices,
    /// row-major: the hats of the coordinate vectors (for `LieLog`, `a` is the
    /// group element itself).
    ///
    /// - `Exp`: `log(exp(a) exp(b))`
    /// - `Log`: `log(exp(a)^-1 exp(b))`; `Distance`: the norm of its coordinates
    /// - `Transport` (orthogonal groups): `G c G^T`, `G = exp(Log / 2)`
    /// - `LieLog`: `log(a)`
    /// - `Adjoint`: `a b a^-1` for a group element `a` (rational: no logarithm)
    ///
    /// `orthogonal` takes the inverse as the transpose; `project` is the
    /// algebra's projection of the logarithm (skew part, or traceless part);
    /// `pick` lists the entries that are the coordinates, in order.
    #[derive(Clone, Copy, PartialEq)]
    pub(super) enum GroupMap { Exp, Log, Distance, Transport, LieLog, Adjoint }
    #[derive(Clone, Copy, PartialEq)]
    pub(super) enum Project { None, Skew, Traceless }
    pub(super) struct Group<'a, S> {
        pub a: &'a [S], pub b: &'a [S], pub c: &'a [S], pub n: usize,
        pub map: GroupMap, pub orthogonal: bool, pub project: Project, pub pick: &'a [(usize, usize)],
    }
    impl<'a, T: FixedNum> Formula<T> for Group<'a, T::Storage> {
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            use crate::fixed_point::imperative::derived::exact_forms::{solve, words};
            use crate::fixed_point::imperative::matrix_functions::exact_forms::{exp_num, identity, log_num, mat_mul, norm_below};
            let n = self.n;
            let exp = |m: Vec<B>| -> R<Vec<B>> {
                match norm_below::<T, B>(&m, n) {
                    None => identity::<T, B>(n),
                    Some(q) => exp_num::<T, B>(m, n, -q),
                }
            };
            let transpose = |m: &[B]| -> Vec<B> { (0..n * n).map(|k| m[(k % n) * n + k / n]).collect() };
            // an algebra element whose norm is beyond twice the word's bits: the
            // exponential is outside the format or a rotation by thousands of
            // turns, and the evaluation would spend its squarings on nothing
            if self.map == GroupMap::Adjoint {
                // X a = a b, as a^T X^T = (a b)^T
                let a = words::<T, B>(self.a)?;
                let ab = mat_mul::<T, B>(&a, &words::<T, B>(self.b)?, n)?;
                let mut x = transpose(&solve::<T, B>(&transpose(&a), &transpose(&ab), n, n)?);
                if self.project == Project::Traceless {
                    let mut tr = B::int(0)?;
                    for i in 0..n { tr = tr.add(x[i * n + i])?; }
                    let share = tr.div_small(n as u64)?;
                    for i in 0..n { x[i * n + i] = x[i * n + i].sub(share)?; }
                }
                return Ok(self.pick.iter().map(|&(i, j)| x[i * n + j]).collect());
            }
            if self.map != GroupMap::LieLog {
                use crate::fixed_point::width::WideInt;
                let bits = <T::Storage as WideInt>::BITS as i64;
                let limit = (63 - (bits as u64).leading_zeros() as i64) + 1;
                for m in [self.a, self.b] {
                    let mag = m.iter().map(|w| w.magnitude_bit_length() as i64).max().unwrap_or(0);
                    if mag + (usize::BITS - (n.max(1) - 1).leading_zeros()) as i64 - T::FRAC_BITS as i64 > limit { return Err(MpfErr::Unsupported); }
                }
            }
            let g = match self.map {
                GroupMap::LieLog => words::<T, B>(self.a)?,
                GroupMap::Exp => mat_mul::<T, B>(&exp(words::<T, B>(self.a)?)?, &exp(words::<T, B>(self.b)?)?, n)?,
                _ => {
                    let (ea, eb) = (exp(words::<T, B>(self.a)?)?, exp(words::<T, B>(self.b)?)?);
                    if self.orthogonal { mat_mul::<T, B>(&transpose(&ea), &eb, n)? } else { solve::<T, B>(&ea, &eb, n, n)? }
                }
            };
            let mut l = log_num::<T, B>(g, n)?;
            match self.project {
                Project::None => {}
                Project::Skew => {
                    let t = transpose(&l);
                    for k in 0..n * n { l[k] = l[k].sub(t[k])?.half(); }
                }
                Project::Traceless => {
                    let mut tr = B::int(0)?;
                    for i in 0..n { tr = tr.add(l[i * n + i])?; }
                    let share = tr.div_small(n as u64)?;
                    for i in 0..n { l[i * n + i] = l[i * n + i].sub(share)?; }
                }
            }
            let coords = |m: &[B]| -> Vec<B> { self.pick.iter().map(|&(i, j)| m[i * n + j]).collect() };
            match self.map {
                GroupMap::Distance => {
                    let v = coords(&l);
                    let mut sum = B::int(0)?;
                    for x in &v { sum = sum.add(x.mul(*x)?)?; }
                    Ok(vec![sum.sqrt()?])
                }
                GroupMap::Transport => {
                    let half: Vec<B> = l.iter().map(|x| x.half()).collect();
                    let gh = exp(half)?;
                    let moved = mat_mul::<T, B>(&mat_mul::<T, B>(&gh, &words::<T, B>(self.c)?, n)?, &transpose(&gh), n)?;
                    Ok(coords(&moved))
                }
                _ => Ok(coords(&l)),
            }
        }
    }

    /// A group map through the exact evaluation: `None` where it did not
    /// decide (the caller's compute-tier form stands).
    pub(super) fn group_map<S: Storage, const F: u32>(g: &Group<'_, S>) -> Option<Result<FixedVector<Fixed<S, F>>, OverflowDetected>>
    where Fixed<S, F>: FixedNum<Storage = S> + MatrixFunctions {
        match settle::<Fixed<S, F>, _>(g) {
            Ok(v) => Some(Ok(FixedVector::from_slice(&v.into_iter().map(Fixed::<S, F>::from_raw).collect::<Vec<_>>()))),
            Err(MpfErr::Overflow) => Some(Err(OverflowDetected::TierOverflow)),
            // a logarithm of a matrix with an eigenvalue on the closed negative
            // real axis: no principal value (the compute-tier form returned
            // the logarithm of another matrix)
            Err(MpfErr::Domain) if g.map != GroupMap::Adjoint => Some(Err(OverflowDetected::DomainError)),
            Err(_) => None,
        }
    }
    type M3<B> = [[B; 3]; 3];

    fn w<T: FixedNum, B: Num<T>>(x: T::Storage) -> R<B> { B::from_word(x, T::FRAC_BITS) }

    fn vec3<T: FixedNum, B: Num<T>>(x: &[T::Storage]) -> R<[B; 3]> { Ok([w::<T, B>(x[0])?, w::<T, B>(x[1])?, w::<T, B>(x[2])?]) }

    fn mat3<T: FixedNum, B: Num<T>>(m: &[T::Storage], stride: usize) -> R<M3<B>> {
        let mut out = [[B::int(0)?; 3]; 3];
        for i in 0..3 { for j in 0..3 { out[i][j] = w::<T, B>(m[i * stride + j])?; } }
        Ok(out)
    }

    fn sq3<T: FixedNum, B: Num<T>>(v: &[B; 3]) -> R<B> { v[0].mul(v[0])?.add(v[1].mul(v[1])?)?.add(v[2].mul(v[2])?) }

    fn hat<T: FixedNum, B: Num<T>>(v: &[B; 3]) -> R<M3<B>> {
        let z = B::int(0)?;
        Ok([[z, v[2].neg(), v[1]], [v[2], z, v[0].neg()], [v[1].neg(), v[0], z]])
    }

    fn matmul<T: FixedNum, B: Num<T>>(a: &M3<B>, b: &M3<B>) -> R<M3<B>> {
        let mut out = [[B::int(0)?; 3]; 3];
        for i in 0..3 { for j in 0..3 {
            out[i][j] = a[i][0].mul(b[0][j])?.add(a[i][1].mul(b[1][j])?)?.add(a[i][2].mul(b[2][j])?)?;
        } }
        Ok(out)
    }

    fn transpose<B: Copy>(a: &M3<B>) -> M3<B> { [[a[0][0], a[1][0], a[2][0]], [a[0][1], a[1][1], a[2][1]], [a[0][2], a[1][2], a[2][2]]] }

    fn mulvec<T: FixedNum, B: Num<T>>(a: &M3<B>, v: &[B; 3]) -> R<[B; 3]> {
        let row = |i: usize| -> R<B> { a[i][0].mul(v[0])?.add(a[i][1].mul(v[1])?)?.add(a[i][2].mul(v[2])?) };
        Ok([row(0)?, row(1)?, row(2)?])
    }

    /// `I + a K + b K^2`.
    fn poly<T: FixedNum, B: Num<T>>(k: &M3<B>, a: B, b: B) -> R<M3<B>> {
        let k2 = matmul::<T, B>(k, k)?;
        let mut out = [[B::int(0)?; 3]; 3];
        for i in 0..3 { for j in 0..3 {
            let id = if i == j { B::int(1)? } else { B::int(0)? };
            out[i][j] = id.add(a.mul(k[i][j])?)?.add(b.mul(k2[i][j])?)?;
        } }
        Ok(out)
    }

    /// `(theta, sin(theta)/theta, (1 - cos(theta))/theta^2)` from theta^2, the
    /// last as `(sin(theta/2)/(theta/2))^2 / 2` (no cancellation).
    fn coeffs<T: FixedNum, B: Num<T>>(t2: B) -> R<(B, B, B)> {
        if t2.is_exact_zero() { return Ok((t2, B::int(1)?, B::int(1)?.half())); }
        let th = t2.sqrt()?;
        let h = th.half();
        let sh = h.sin()?.div(h)?;
        Ok((th, th.sin()?.div(th)?, sh.mul(sh)?.half()))
    }

    pub(super) fn rod_exp<T: FixedNum, B: Num<T>>(omega: &[B; 3]) -> R<M3<B>> {
        let (_, sinc, hc) = coeffs::<T, B>(sq3::<T, B>(omega)?)?;
        poly::<T, B>(&hat::<T, B>(omega)?, sinc, hc)
    }

    /// `(omega, theta)`: up to 90 degrees `theta d / |d|`, `d = vee(R - R^T)`,
    /// `theta = atan2(|d|, tr R - 1)`; beyond, the axis from the symmetric
    /// part (as `rodrigues_log_compute`).
    pub(super) fn rod_log<T: FixedNum, B: Num<T>>(r: &M3<B>) -> R<([B; 3], B)> {
        let one = B::int(1)?;
        let zero = B::int(0)?;
        let d = [r[2][1].sub(r[1][2])?, r[0][2].sub(r[2][0])?, r[1][0].sub(r[0][1])?];
        let trm1 = r[0][0].add(r[1][1])?.add(r[2][2])?.sub(one)?;
        if !trm1.sign_certain() { return Err(MpfErr::Undecided); }
        let dn2 = sq3::<T, B>(&d)?;
        let d_zero = dn2.is_exact_zero();
        if !trm1.is_negative() {
            if d_zero { return Ok(([zero, zero, zero], zero)); }
            let dn = dn2.sqrt()?;
            let theta = dn.atan2(trm1)?;
            let s = theta.div(dn)?;
            return Ok(([d[0].mul(s)?, d[1].mul(s)?, d[2].mul(s)?], theta));
        }
        let theta = if d_zero { zero.atan2(trm1)? } else { dn2.sqrt()?.atan2(trm1)? };
        let cos_t = trm1.half();
        let omc = one.sub(cos_t)?;
        let mut i = 0;
        for k in 1..3 { if r[i][i].sub(r[k][k])?.is_negative() { i = k; } }
        let ui2 = r[i][i].sub(cos_t)?.div(omc)?;
        if !ui2.sign_certain() { return Err(MpfErr::Undecided); }
        if ui2.is_negative() || ui2.is_exact_zero() { return Err(MpfErr::Domain); }
        let ui = ui2.sqrt()?;
        let den = omc.add(omc)?.mul(ui)?;
        let mut u = [zero; 3];
        for k in 0..3 { u[k] = if k == i { ui } else { r[i][k].add(r[k][i])?.div(den)? }; }
        let mut flip = false;
        if !d_zero {
            let dot = u[0].mul(d[0])?.add(u[1].mul(d[1])?)?.add(u[2].mul(d[2])?)?;
            if !dot.sign_certain() { return Err(MpfErr::Undecided); }
            flip = dot.is_negative();
        }
        let mut omega = [zero; 3];
        for k in 0..3 { let v = theta.mul(u[k])?; omega[k] = if flip { v.neg() } else { v }; }
        Ok((omega, theta))
    }

    /// SE(3) exp: `[[R, V v], [0, 1]]`, `V = I + c1 K + c2 K^2`,
    /// `c1 = (1 - cos)/theta^2`, `c2 = (theta - sin)/theta^3`.
    pub(super) fn se3_exp<T: FixedNum, B: Num<T>>(xi: &[B; 6]) -> R<(M3<B>, [B; 3])> {
        let omega = [xi[0], xi[1], xi[2]];
        let t2 = sq3::<T, B>(&omega)?;
        let (th, sinc, c1) = coeffs::<T, B>(t2)?;
        let c2 = if t2.is_exact_zero() { B::int(1)?.div(B::int(6)?)? } else { th.sub(th.sin()?)?.div(t2.mul(th)?)? };
        let k = hat::<T, B>(&omega)?;
        let r = poly::<T, B>(&k, sinc, c1)?;
        let v = poly::<T, B>(&k, c1, c2)?;
        Ok((r, mulvec::<T, B>(&v, &[xi[3], xi[4], xi[5]])?))
    }

    /// SE(3) log: `[omega, V^-1 t]`, `V^-1 = I - K/2 + c K^2`,
    /// `c = (1 - alpha)/theta^2`, `alpha = (theta/2) / tan(theta/2)`.
    pub(super) fn se3_log<T: FixedNum, B: Num<T>>(r: &M3<B>, t: &[B; 3]) -> R<[B; 6]> {
        let (omega, theta) = rod_log::<T, B>(r)?;
        let c = if theta.is_exact_zero() {
            B::int(1)?.div(B::int(12)?)?
        } else {
            let h = theta.half();
            let alpha = h.div(h.tan()?)?;
            B::int(1)?.sub(alpha)?.div(theta.mul(theta)?)?
        };
        let k = hat::<T, B>(&omega)?;
        let vinv = poly::<T, B>(&k, B::int(1)?.half().neg(), c)?;
        let v = mulvec::<T, B>(&vinv, t)?;
        Ok([omega[0], omega[1], omega[2], v[0], v[1], v[2]])
    }

    /// `g^-1 = [[R^T, -R^T t], [0, 1]]`.
    fn se3_inverse<T: FixedNum, B: Num<T>>(r: &M3<B>, t: &[B; 3]) -> R<(M3<B>, [B; 3])> {
        let rt = transpose(r);
        let m = mulvec::<T, B>(&rt, t)?;
        Ok((rt, [m[0].neg(), m[1].neg(), m[2].neg()]))
    }

    fn se3_compose<T: FixedNum, B: Num<T>>(a: &(M3<B>, [B; 3]), b: &(M3<B>, [B; 3])) -> R<(M3<B>, [B; 3])> {
        let r = matmul::<T, B>(&a.0, &b.0)?;
        let m = mulvec::<T, B>(&a.0, &b.1)?;
        Ok((r, [m[0].add(a.1[0])?, m[1].add(a.1[1])?, m[2].add(a.1[2])?]))
    }

    fn vec6<T: FixedNum, B: Num<T>>(x: &[T::Storage]) -> R<[B; 6]> {
        let mut out = [B::int(0)?; 6];
        for i in 0..6 { out[i] = w::<T, B>(x[i])?; }
        Ok(out)
    }

    fn norm<T: FixedNum, B: Num<T>>(v: &[B]) -> R<B> {
        let mut acc = B::int(0)?;
        for x in v { acc = acc.add(x.mul(*x)?)?; }
        acc.sqrt()
    }

    /// Which map of SO(3) / SE(3).
    #[derive(Clone, Copy)]
    pub(crate) enum Op { So3Exp, So3Log, So3ExpMap, So3LogMap, So3Dist, So3Transport, Se3Exp, Se3Log, Se3ExpMap, Se3LogMap, Se3Dist }

    pub(crate) struct Form<'a, W> { pub op: Op, pub a: &'a [W], pub b: &'a [W], pub c: &'a [W] }

    impl<'a, T: FixedNum> Formula<T> for Form<'a, T::Storage> {
        fn eval<B: Num<T>>(&self) -> R<Vec<B>> {
            let flat = |m: &M3<B>| -> Vec<B> { m.iter().flat_map(|row| row.iter().copied()).collect() };
            Ok(match self.op {
                Op::So3Exp => flat(&rod_exp::<T, B>(&vec3::<T, B>(self.a)?)?),
                Op::So3Log => rod_log::<T, B>(&mat3::<T, B>(self.a, 3)?)?.0.to_vec(),
                Op::So3ExpMap | Op::So3LogMap | Op::So3Dist | Op::So3Transport => {
                    let ga = rod_exp::<T, B>(&vec3::<T, B>(self.a)?)?;
                    let gb = rod_exp::<T, B>(&vec3::<T, B>(self.b)?)?;
                    let g = match self.op { Op::So3ExpMap => matmul::<T, B>(&ga, &gb)?, _ => matmul::<T, B>(&transpose(&ga), &gb)? };
                    let omega = rod_log::<T, B>(&g)?.0;
                    match self.op {
                        Op::So3Dist => vec![norm::<T, B>(&omega)?],
                        Op::So3Transport => {
                            let half = [omega[0].half(), omega[1].half(), omega[2].half()];
                            mulvec::<T, B>(&rod_exp::<T, B>(&half)?, &vec3::<T, B>(self.c)?)?.to_vec()
                        }
                        _ => omega.to_vec(),
                    }
                }
                Op::Se3Exp => {
                    let (r, t) = se3_exp::<T, B>(&vec6::<T, B>(self.a)?)?;
                    let (z, o) = (B::int(0)?, B::int(1)?);
                    vec![r[0][0], r[0][1], r[0][2], t[0], r[1][0], r[1][1], r[1][2], t[1], r[2][0], r[2][1], r[2][2], t[2], z, z, z, o]
                }
                Op::Se3Log => {
                    let r = mat3::<T, B>(self.a, 4)?;
                    let t = [w::<T, B>(self.a[3])?, w::<T, B>(self.a[7])?, w::<T, B>(self.a[11])?];
                    se3_log::<T, B>(&r, &t)?.to_vec()
                }
                Op::Se3ExpMap | Op::Se3LogMap | Op::Se3Dist => {
                    let ga = se3_exp::<T, B>(&vec6::<T, B>(self.a)?)?;
                    let gb = se3_exp::<T, B>(&vec6::<T, B>(self.b)?)?;
                    let g = match self.op { Op::Se3ExpMap => se3_compose::<T, B>(&ga, &gb)?, _ => se3_compose::<T, B>(&se3_inverse::<T, B>(&ga.0, &ga.1)?, &gb)? };
                    let xi = se3_log::<T, B>(&g.0, &g.1)?;
                    match self.op { Op::Se3Dist => vec![norm::<T, B>(&xi)?], _ => xi.to_vec() }
                }
            })
        }
    }

    /// The settled outputs as raws, `None` where the exact stage did not
    /// decide (the caller's compute-tier result stands); domain and range
    /// errors as the library reports them.
    pub(crate) fn settled<T: FixedNum>(op: Op, a: &[T::Storage], b: &[T::Storage], c: &[T::Storage]) -> Result<Option<Vec<T::Storage>>, OverflowDetected> {
        match settle::<T, _>(&Form { op, a, b, c }) {
            Ok(v) => Ok(Some(v)),
            Err(MpfErr::Domain) => Err(OverflowDetected::DomainError),
            Err(MpfErr::Overflow) => Err(OverflowDetected::TierOverflow),
            Err(_) => Ok(None),
        }
    }
}
