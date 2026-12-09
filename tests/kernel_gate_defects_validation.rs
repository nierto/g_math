//! Cases the kernel gate (`verify/src/bin/kernel_samples.rs` checked by
//! `verify/check_kernel_samples.py`: exact integers and mpmath) found wrong
//! in 0.7.8, pinned with their exact values:
//!
//! - norms and distances (`fused::sqrt_sum_sq`, `fused::euclidean_distance`,
//!   `FixedVector::length`, `distance_to`, `metric_distance_safe`, the
//!   Euclidean manifold distance) rounded the root twice: where the root lies
//!   just below a half, the compute-tier root landed on the half and the
//!   second rounding took it one unit up (about once in `2^F` vectors);
//! - `fused::silu` returned 0 where `e^-x` leaves the compute tier although
//!   the value is still thousands of units (x below about -10.4 at Q8.24),
//!   and a value near -0.01 for huge negative x on the wide formats;
//! - `fused::inv_sqrt_sum_sq` divided one by a root held at the compute
//!   tier's resolution: 79 units off for the vector below;
//! - `fused::rms_norm_factor` rounded the mean of a small sum at the compute
//!   tier's resolution: 1024.0 for the vector below, where the value is
//!   1254.1.
//!
//! Each case was printed on the unfixed code and differs there.
//!
//! - `fused::mobius_denominator_sq` rounded the product of the squared norms
//!   to the compute tier and the sum again: one unit high where the sum then
//!   sat exactly half way.
//!
//! Raw words are integers in storage units. No floating point.

use g_math::fixed_point::imperative::fused;
use g_math::fixed_point::imperative::manifold::{EuclideanSpace, Manifold};
use g_math::fixed_point::{Fixed, FixedVector, I256};

type Q22 = Fixed<i32, 10>;
type Q16 = Fixed<i32, 16>;

#[test]
fn a_norm_just_below_a_half_is_not_rounded_up() {
    // 3584^2 + 1984^2 = 4096^2 + 4096: the root is 4096.4999..., nearest 4096
    let v = [Q22::from_raw(3584), Q22::from_raw(1984)];
    let zero = [Q22::from_raw(0), Q22::from_raw(0)];
    assert_eq!(fused::sqrt_sum_sq(&v).raw(), 4096);
    assert_eq!(fused::euclidean_distance(&v, &zero).raw(), 4096);
    let (fv, fz) = (FixedVector::from_slice(&v), FixedVector::from_slice(&zero));
    assert_eq!(fv.length().raw(), 4096);
    assert_eq!(fv.length_fused().raw(), 4096);
    assert_eq!(fv.distance_to(&fz).raw(), 4096);
    assert_eq!(fv.metric_distance_safe(&fz).raw(), 4096);
    assert_eq!(EuclideanSpace { dim: 2 }.distance(&fv, &fz).expect("distance").raw(), 4096);

    // 209408^2 + 157696^2 = 262144^2 + 262144 at Q16.16
    let w = [Q16::from_raw(209408), Q16::from_raw(157696)];
    assert_eq!(fused::sqrt_sum_sq(&w).raw(), 262144);
    assert_eq!(FixedVector::from_slice(&w).length().raw(), 262144);
}

#[test]
fn silu_far_below_zero_is_the_rounded_value() {
    // silu(-11) = -11 / (1 + e^11) = -0.000183713..., -3082.2 units at Q8.24
    let x = Fixed::<i32, 24>::from_raw(-11 << 24);
    assert_eq!(fused::silu(x).raw(), -3082);
    // a huge negative argument at Q128.128: the value is far below one unit
    let hex = "fedfb9c669a2af0ae20e8daa3724f1a1f833b6db8beaad8bef49ecfe6e7c3511";
    let bytes: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex")).collect();
    let x = Fixed::<I256, 128>::from_raw(<I256 as g_math::fixed_point::Storage>::from_be_slice(&bytes));
    assert_eq!(fused::silu(x), Fixed::<I256, 128>::ZERO);
}

#[test]
fn the_reciprocal_norm_of_a_small_vector_is_correctly_rounded() {
    // |v| = sqrt(2) / 1024, 1 / |v| = 724.0773..., 741455.2 units at Q22.10
    let v = [Q22::from_raw(1), Q22::from_raw(1)];
    assert_eq!(fused::inv_sqrt_sum_sq(&v).raw(), 741455);
}

#[test]
fn the_rms_factor_of_a_small_vector_is_correctly_rounded() {
    // mean of squares (2 / 3) / 2^20, factor 1254.138..., 1284238 units
    let v = [Q22::from_raw(1), Q22::from_raw(1), Q22::from_raw(0)];
    assert_eq!(fused::rms_norm_factor(&v, Q22::from_raw(0)).expect("factor").raw(), 1284238);
}

#[test]
fn the_moebius_denominator_is_rounded_once() {
    // p = (20, -2, -5), q = (-6, 189, -50) raw at Q22.10: the value is
    // 1024.49966 units; rounding |p|^2 |q|^2 first made the sum exactly
    // 1024.5 and the result 1025
    let p = [Q22::from_raw(20), Q22::from_raw(-2), Q22::from_raw(-5)];
    let q = [Q22::from_raw(-6), Q22::from_raw(189), Q22::from_raw(-50)];
    assert_eq!(fused::mobius_denominator_sq(&p, &q).raw(), 1024);
}
