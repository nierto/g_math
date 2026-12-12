//! The panic contract (CONTRACT.md section 8): a function that returns
//! `Result` or `Option` does not panic for any value of its arguments.
//!
//! One case per defect the panic sweep (`verify/src/bin/panic_sweep.rs`)
//! found in 0.7.8, with the input that reached it. Each of these panicked;
//! each must now return, with the error named where the outcome is known.
//! Raw words are written in hex as the sweep printed them.
//!
//! - `matrix_exp` (and `matrix_pow` through it) panicked at Q2.30 for every
//!   matrix of 1-norm 0.5 or more: the scaling loop formed the value 2, which
//!   the format cannot hold.
//! - `matrix_exp`, `matrix_log`, `matrix_pow` panicked on matrices whose
//!   norms or products leave the compute tier.
//! - `derived::determinant` panicked where the determinant leaves the format.
//! - `derived::condition_number_2` panicked where the ratio leaves the format.
//! - `eigen_symmetric` panicked on an eigenvalue equal to the word's minimum
//!   (the sort key took its absolute value).
//! - `schur_decompose` panicked on shift products beyond the compute tier.
//! - `evaluate_sinhcosh` panicked on the compute word's minimum.
//! - `LUDecomposition::refine` panicked on a residual beyond the compute tier.
//! - `EuclideanSpace` and `HyperbolicSpace` maps panicked on sums, differences
//!   and products beyond the format.
//! - `FixedNum::compute_mul_div_int` panicked on an intermediate product
//!   beyond the compute tier, and `compute_div_count` read a count above
//!   `i64::MAX` as a negative divisor; `fused::rms_norm` reached the first
//!   through its epsilon term.

use g_math::canonical::{evaluate_sinhcosh_in, gmath_parse_in, ComputeMode, GmathMode, OutputMode};
use g_math::fixed_point::imperative::manifold::{EuclideanSpace, HyperbolicSpace, Manifold};
use g_math::fixed_point::imperative::{decompose, derived, fused, matrix_functions};
use g_math::fixed_point::{Fixed, FixedMatrix, FixedNum, FixedVector, OverflowDetected};

type Q2_30 = Fixed<i32, 30>;
type Q22_10 = Fixed<i32, 10>;
type Q32_32 = Fixed<i64, 32>;
type Q64_64 = Fixed<i128, 64>;

fn m32<const F: u32>(n: usize, words: &[u32]) -> FixedMatrix<Fixed<i32, F>>
where
    Fixed<i32, F>: FixedNum<Storage = i32>,
{
    let values: Vec<Fixed<i32, F>> = words.iter().map(|w| Fixed::from_raw(*w as i32)).collect();
    FixedMatrix::from_slice(n, n, &values)
}

fn m64(n: usize, words: &[u64]) -> FixedMatrix<Q32_32> {
    let values: Vec<Q32_32> = words.iter().map(|w| Q32_32::from_raw(*w as i64)).collect();
    FixedMatrix::from_slice(n, n, &values)
}

const HUGE_3X3: [u64; 9] = [
    0x8000000000000000, 0x8000000000000000, 0x0000000100000000,
    0x7fffffffffffffff, 0xffffffff00000000, 0x0000000000000000,
    0xffffffff00000000, 0xffffffff00000000, 0x7fffffffffffffff,
];

#[test]
fn matrix_exp_at_two_integer_bits() {
    // exp of the 1 x 1 matrix [x], x = 644245094 / 2^30 (0.6 rounded):
    // mpmath gives exp(x) * 2^30 = 1956485164 to the nearest unit
    let a = m32::<30>(1, &[644245094]);
    let got = matrix_functions::matrix_exp(&a).expect("exp(0.6) fits Q2.30").get(0, 0).raw();
    assert!((got as i64 - 1956485164).abs() <= 1, "matrix_exp([0.6]) at Q2.30: {got}");
    // a result beyond the format is an error
    let big = Q2_30::from_raw(0x7000_0000);
    assert!(matrix_functions::matrix_exp(&FixedMatrix::from_slice(1, 1, &[big])).is_err());
    // matrix_pow goes through the same scaling
    let _ = matrix_functions::matrix_pow(&m32::<30>(1, &[0x6000_0000]), Q2_30::from_raw(644245094));
}

#[test]
fn matrix_functions_return_on_matrices_beyond_the_compute_tier() {
    let a = m64(3, &HUGE_3X3);
    // entries near 2^31: the exponential cannot fit
    assert!(matrix_functions::matrix_exp(&a).is_err());
    // the logarithm, the root and the power may or may not exist in the
    // format; they must return either way
    let _ = matrix_functions::matrix_log(&a);
    let _ = matrix_functions::matrix_pow(&a, Q32_32::from_raw(0x24ca));
    let _ = matrix_functions::matrix_sqrt(&a);
}

#[test]
fn determinant_and_condition_number_return_their_overflow() {
    let a = m32::<10>(4, &[
        0xfffff9da, 0x00000001, 0xffffbc37, 0x000034a8, 0x00000000, 0x00730a8b, 0x00000274, 0x760d7d83,
        0x00000022, 0xfff39cab, 0x000fe90f, 0xffff8423, 0xffffe4ea, 0x000aa3e1, 0xfe9aa068, 0x00149cc4,
    ]);
    assert_eq!(derived::determinant(&a).map(|d| d.raw()), Err(OverflowDetected::TierOverflow));
    // singular values 77834.8 and 0.0186: the ratio is beyond Q22.10
    let c = m32::<10>(2, &[0x04c1a75c, 0, 0, 0x13]);
    assert_eq!(derived::condition_number_2(&c).map(|k| k.raw()), Err(OverflowDetected::TierOverflow));

    // the fallible determinant agrees with the infallible one where it fits
    let small: FixedMatrix<Q22_10> = FixedMatrix::from_slice(2, 2, &[Q22_10::from_int(2), Q22_10::from_int(1), Q22_10::from_int(1), Q22_10::from_int(3)]);
    let lu = decompose::lu_decompose(&small).unwrap();
    assert_eq!(lu.try_determinant().unwrap().raw(), Q22_10::from_int(5).raw());
    assert_eq!(lu.try_determinant().unwrap().raw(), lu.determinant().raw());
}

#[test]
fn eigen_and_schur_return_on_extreme_matrices() {
    let a = m32::<10>(4, &[
        0x80000000, 0, 0, 0, 0x400, 0, 0x400, 0xfffffc00, 0x400, 0x400, 0xfffffc00, 0x400, 0xfffffc00, 0xfffffc00, 0, 0x7fffffff,
    ]);
    let _ = decompose::eigen_symmetric(&a);
    // a 1 x 1 matrix holding the minimum: its eigenvalue is that entry
    let min = m32::<10>(1, &[0x80000000]);
    assert_eq!(decompose::eigen_symmetric(&min).map(|e| e.values[0].raw()), Ok(i32::MIN));
    let b = m64(4, &[
        0x7fffffffffffffff, 0x8000000000000000, 0, 0x8000000000000000, 0, 0x7fffffffffffffff, 0x7fffffffffffffff, 0x8000000000000000,
        0, 0x8000000000000000, 0xffffffff00000000, 0x8000000000000000, 0x8000000000000000, 0x7fffffffffffffff, 0x7fffffffffffffff, 0x0000000100000000,
    ]);
    let _ = decompose::schur_decompose(&b);
}

#[test]
fn refine_returns_on_a_residual_beyond_the_compute_tier() {
    let one = Q64_64::one();
    let max = Q64_64::from_raw(i128::MAX);
    let a = FixedMatrix::from_slice(2, 2, &[max, max, max, one]);
    let id = FixedMatrix::from_slice(2, 2, &[one, Q64_64::ZERO, Q64_64::ZERO, one]);
    let lu = decompose::lu_decompose(&id).unwrap();
    let v = FixedVector::from_slice(&[max, Q64_64::from_raw(i128::MIN)]);
    // The residual of this start leaves the compute tier (it panicked once).
    // Since refine returns the correctly rounded solution of `A x = b` where
    // that exists, the call must return: that solution, or an error.
    if let Ok(x) = lu.refine(&a, &v, &v) {
        assert_eq!(x.as_slice(), g_math::fixed_point::imperative::derived::solve(&a, &v).expect("solve").as_slice());
    }
}

#[test]
fn evaluator_sinhcosh_returns_on_the_compute_minimum() {
    let mode = GmathMode { compute: ComputeMode::Auto, output: OutputMode::Binary };
    let a = gmath_parse_in::<Q2_30>("4804131097617460274617221491/1348880177362297320250113710584112", mode).unwrap();
    let _ = evaluate_sinhcosh_in(&a.ln(), mode);
}

#[test]
fn flat_and_hyperbolic_maps_return_their_overflow() {
    let max = Q22_10::from_raw(i32::MAX);
    let min = Q22_10::from_raw(i32::MIN);
    let (p, q) = (FixedVector::from_slice(&[max, max, min]), FixedVector::from_slice(&[max, min, max]));
    let flat = EuclideanSpace { dim: 3 };
    assert!(flat.exp_map(&p, &p).is_err());
    assert!(flat.log_map(&p, &q).is_err());
    assert!(flat.distance(&p, &q).is_err());
    // in range the fallible forms are the old values
    let (u, v) = (FixedVector::from_slice(&[Q22_10::from_int(3), Q22_10::from_int(0), Q22_10::from_int(0)]), FixedVector::from_slice(&[Q22_10::from_int(0), Q22_10::from_int(4), Q22_10::from_int(0)]));
    assert_eq!(flat.distance(&u, &v).unwrap().raw(), Q22_10::from_int(5).raw());
    assert_eq!(flat.distance(&u, &v).unwrap().raw(), u.metric_distance_safe(&v).raw());
    assert_eq!(flat.exp_map(&u, &v).unwrap().as_slice()[1].raw(), Q22_10::from_int(4).raw());
    assert_eq!(flat.log_map(&u, &v).unwrap().as_slice()[0].raw(), Q22_10::from_int(-3).raw());

    let hyp = HyperbolicSpace { dim: 2 };
    let _ = hyp.distance(&p, &q);
    let _ = hyp.log_map(&p, &q);
    let _ = hyp.parallel_transport(&p, &q, &p);
    let _ = hyp.exp_map(&p, &q);
}

#[test]
fn integer_ratio_kernels_return_instead_of_panicking() {
    // Q32.32 compute word (Q64.64 in i128): 3 * (2^63 - 1) / (2^63 - 1) = 3.
    // The intermediate product is beyond i128; the quotient is not.
    let three = 3i128 << 64;
    assert_eq!(<Q32_32 as FixedNum>::compute_mul_div_int(three, i64::MAX, i64::MAX), Ok(three));
    assert_eq!(<Q32_32 as FixedNum>::compute_mul_div_int(three, 5, 0), Err(OverflowDetected::DivisionByZero));
    // i32 words: (-2^63) * (-2^63) / (2^63 - 1) is above i64, an overflow
    // (the rounding step formed 2 * 2^126, beyond i128)
    assert_eq!(<Q22_10 as FixedNum>::compute_mul_div_int(i64::MIN, i64::MIN, i64::MAX), Err(OverflowDetected::TierOverflow));
    assert_eq!(<Q22_10 as FixedNum>::compute_mul_div_int(7, 3, 2), Ok(11)); // 10.5 rounds toward +infinity
    assert_eq!(<Q22_10 as FixedNum>::compute_mul_div_int(-7, 3, 2), Ok(-10)); // -10.5 rounds toward +infinity
    // a count above i64::MAX: 2^126 / (2^64 - 1) to nearest is 2^62
    #[cfg(target_pointer_width = "64")]
    assert_eq!(<Q32_32 as FixedNum>::compute_div_count(1i128 << 126, usize::MAX), Ok(4611686018427387904));
    // the epsilon term of rms_norm goes through the same kernel
    let x = [Q32_32::one()];
    let _ = fused::rms_norm(&x, &x, i128::MAX);
    let _ = fused::rms_norm(&x, &x, i128::MIN);
}

// ---------------------------------------------------------------------------
// The geometry layer (converted 2026-12-09): 54 fallible functions panicked
// where a value left the format, 20 of them on ordinary inputs.
// ---------------------------------------------------------------------------

mod geometry {
    use super::*;
    use g_math::fixed_point::imperative::curvature::{self, HyperbolicMetric, MetricProvider, SphereMetric};
    use g_math::fixed_point::imperative::lie_group::{LieGroup, SOn, SO3};
    use g_math::fixed_point::imperative::ode::{self, Rk45Config};
    use g_math::fixed_point::imperative::projective;

    fn v(raws: &[i32]) -> FixedVector<Q22_10> {
        FixedVector::from_slice(&raws.iter().map(|r| Q22_10::from_raw(*r)).collect::<Vec<_>>())
    }
    const ONE: i32 = 1 << 10;

    #[test]
    fn metrics_return_their_error_at_a_bad_point() {
        // the upper half-plane at y = 0: 1 / y^2 does not exist
        let on_the_boundary = v(&[ONE / 2, 0]);
        assert_eq!(HyperbolicMetric.try_metric(&on_the_boundary).err(), Some(OverflowDetected::DivisionByZero));
        assert!(MetricProvider::<Q22_10>::metric_inverse(&HyperbolicMetric, &on_the_boundary).is_err());
        assert!(curvature::christoffel(&HyperbolicMetric, &on_the_boundary).is_err());
        // a sphere whose r^2 is beyond the format
        let huge = SphereMetric { radius: Q22_10::from_raw(i32::MAX) };
        assert_eq!(huge.try_metric(&v(&[ONE, ONE])).err(), Some(OverflowDetected::TierOverflow));
        // in range the fallible metric is the metric
        let unit = SphereMetric { radius: Q22_10::one() };
        let p = v(&[ONE, ONE / 2]);
        assert_eq!(unit.try_metric(&p).unwrap().get(1, 1).raw(), unit.metric(&p).get(1, 1).raw());
    }

    #[test]
    fn geodesic_integration_reports_a_failed_right_hand_side() {
        // Before 0.7.9 a failed Christoffel evaluation gave a zero derivative
        // and the integration went on; with zero steps it panicked.
        let start = v(&[ONE / 2, 0]);
        let velocity = v(&[ONE, ONE]);
        assert!(curvature::geodesic_integrate(&HyperbolicMetric, &start, &velocity, Q22_10::one(), 4).is_err());
        let inside = v(&[ONE / 2, ONE]);
        assert_eq!(curvature::geodesic_integrate(&HyperbolicMetric, &inside, &velocity, Q22_10::one(), 0).err(), Some(OverflowDetected::DivisionByZero));
        assert_eq!(curvature::geodesic_integrate(&HyperbolicMetric, &inside, &velocity, Q22_10::from_raw(ONE / 8), 2).map(|path| path.len()), Ok(3));
    }

    #[test]
    fn lie_group_maps_return_their_overflow() {
        let so3 = SOn { n: 3 };
        // the skew matrix needs the negative of the minimum
        assert_eq!(LieGroup::<Q22_10>::lie_exp(&so3, &v(&[i32::MIN, 0, 0])).err(), Some(OverflowDetected::TierOverflow));
        let big = FixedMatrix::from_slice(3, 3, &[Q22_10::from_raw(i32::MAX); 9]);
        assert_eq!(LieGroup::<Q22_10>::adjoint(&SO3, &big, &v(&[i32::MAX, i32::MAX, i32::MAX])).err(), Some(OverflowDetected::TierOverflow));
        // in range the adjoint of SO(3) is the matrix-vector product
        let id = FixedMatrix::from_slice(3, 3, &[
            Q22_10::one(), Q22_10::ZERO, Q22_10::ZERO, Q22_10::ZERO, Q22_10::one(), Q22_10::ZERO, Q22_10::ZERO, Q22_10::ZERO, Q22_10::one(),
        ]);
        let w = v(&[3 * ONE, -ONE, ONE / 4]);
        assert_eq!(LieGroup::<Q22_10>::adjoint(&SO3, &id, &w).unwrap().as_slice()[1].raw(), -ONE);
        assert_eq!(id.try_mul_vector(&w).unwrap().as_slice(), id.mul_vector(&w).as_slice());
        assert!(big.try_mul_vector(&v(&[i32::MAX, i32::MAX, i32::MAX])).is_err());
        assert_eq!(w.try_length().unwrap().raw(), w.length().raw());
        assert!(v(&[i32::MAX, i32::MAX]).try_length().is_err());
    }

    #[test]
    fn projective_and_ode_entry_points_return_their_overflow() {
        // the largest value over the smallest: beyond the format
        assert_eq!(projective::from_homogeneous(&v(&[i32::MAX, 1])).err(), Some(OverflowDetected::TierOverflow));
        assert_eq!(projective::from_homogeneous(&v(&[6 * ONE, 2 * ONE])).unwrap().as_slice()[0].raw(), 3 * ONE);
        assert!(projective::stereo_project(&v(&[i32::MAX, i32::MIN])).is_err());

        // a step cap that would leave the format is the largest step
        let config = Rk45Config::new(Q22_10::from_raw(4), Q22_10::from_raw(i32::MAX));
        assert_eq!(config.h_max.raw(), i32::MAX);
        assert_eq!(Rk45Config::new(Q22_10::from_raw(4), Q22_10::one()).h_max.raw(), 16 * ONE);
        // x' = x from the top of the format: the first stage leaves it
        let system = ode::ode_fn(|_t: Q22_10, x: &FixedVector<Q22_10>| x.clone());
        let config = Rk45Config::new(Q22_10::from_raw(4), Q22_10::one());
        assert!(ode::rk45_integrate(&system, &v(&[i32::MAX]), Q22_10::ZERO, Q22_10::one(), &config).is_err());
        assert!(ode::rk45_integrate(&system, &v(&[ONE]), Q22_10::ZERO, Q22_10::from_raw(ONE / 4), &config).is_ok());
    }
}
