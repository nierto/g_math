//! Cases the surface gate (`verify/src/bin/surface_samples.rs` checked by
//! `verify/check_surface_samples.py`: exact rationals and mpmath) found wrong
//! in 0.7.8, pinned with their exact values:
//!
//! - `FixedVector::normalize` / `normalized` divided by a length that was
//!   itself rounded: a component landed on the wrong side of a half about
//!   once in 1,500 (7 of 10,593 sampled);
//! - `fused::sigmoid_mul` multiplied `x` by a sigmoid carrying a few units of
//!   error at the compute tier: one unit off for large `|x|` (2 of 300
//!   sampled calls at Q64.64);
//! - `derived::determinant` of a singular matrix returned
//!   `Err(DivisionByZero)` instead of zero;
//! - `derived::condition_number_1` took the norm of an inverse already
//!   rounded to the compute tier: about 3 results in 100 were not the nearest
//!   value.
//!
//! Raw words are integers in storage units. No floating point.

use g_math::fixed_point::imperative::{derived, fused};
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector};

#[test]
fn a_normalised_component_is_the_nearest_value() {
    // (-4, 9, 1, -22) raw at Q30.2: |v| = sqrt(582), 9 * 4 / |v| = 1.4922 units
    type Q = Fixed<i32, 2>;
    let v = FixedVector::from_slice(&[Q::from_raw(-4), Q::from_raw(9), Q::from_raw(1), Q::from_raw(-22)]);
    let n: Vec<i32> = v.normalized().as_slice().iter().map(|c| c.raw()).collect();
    assert_eq!(n, [-1, 1, 0, -4]);
}

#[test]
fn sigmoid_mul_of_a_large_value_is_the_nearest_value() {
    type Q = Fixed<i128, 64>;
    let x = Q::from_raw(0x3f12_6e2f_ea0b_d57a_ffde_08be_a3b7_e7c3);
    let gate = Q::from_raw(0x22_3e9d);
    assert_eq!(fused::sigmoid_mul(x, gate).raw(), 0x1f89_3717_f508_06b5_71c5_9548_422e_e05a);
}

#[test]
fn the_determinant_of_a_singular_matrix_is_zero() {
    type Q = Fixed<i32, 16>;
    let zero = FixedMatrix::from_slice(1, 1, &[Q::ZERO]);
    assert_eq!(derived::determinant(&zero), Ok(Q::ZERO));
    // a zero row
    let m = FixedMatrix::from_slice(2, 2, &[Q::from_int(3), Q::from_int(5), Q::ZERO, Q::ZERO]);
    assert_eq!(derived::determinant(&m), Ok(Q::ZERO));
    // proportional rows
    let m = FixedMatrix::from_slice(2, 2, &[Q::from_int(1), Q::from_int(2), Q::from_int(2), Q::from_int(4)]);
    assert_eq!(derived::determinant(&m), Ok(Q::ZERO));
}

#[test]
fn the_condition_number_is_the_nearest_value() {
    // A = [[1, 0.25], [0.5, 0.75]] at Q30.2: det = 5/8, A^-1 = [[1.2, -0.4], [-0.8, 1.6]],
    // ||A||_1 = 1.5, ||A^-1||_1 = 2.0, kappa = 3 exactly
    type Q = Fixed<i32, 2>;
    let a = FixedMatrix::from_slice(2, 2, &[Q::from_raw(4), Q::from_raw(1), Q::from_raw(2), Q::from_raw(3)]);
    assert_eq!(derived::condition_number_1(&a).map(|k| k.raw()), Ok(12));
    // A = [[3, 1], [1, 2]] at Q16.16: A^-1 = [[0.4, -0.2], [-0.2, 0.6]], kappa = 4 * 0.8 = 3.2,
    // 209715.2 units
    type R = Fixed<i32, 16>;
    let a = FixedMatrix::from_slice(2, 2, &[R::from_int(3), R::from_int(1), R::from_int(1), R::from_int(2)]);
    assert_eq!(derived::condition_number_1(&a).map(|k| k.raw()), Ok(209715));
    // singular
    let s = FixedMatrix::from_slice(2, 2, &[R::from_int(1), R::from_int(2), R::from_int(2), R::from_int(4)]);
    assert!(derived::condition_number_1(&s).is_err());
}
