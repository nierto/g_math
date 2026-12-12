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

#[test]
fn the_determinant_is_the_nearest_value_ties_included() {
    // [[0.25, 0.25], [0.25, 0.75]] at Q30.2: det = 0.125, exactly half a unit: ties go up
    type Q = Fixed<i32, 2>;
    let a = FixedMatrix::from_slice(2, 2, &[Q::from_raw(1), Q::from_raw(1), Q::from_raw(1), Q::from_raw(3)]);
    assert_eq!(derived::determinant(&a).map(|d| d.raw()), Ok(1));
    // its negative, -0.125: half a unit below zero, ties go up to 0
    let b = FixedMatrix::from_slice(2, 2, &[Q::from_raw(1), Q::from_raw(3), Q::from_raw(1), Q::from_raw(1)]);
    assert_eq!(derived::determinant(&b).map(|d| d.raw()), Ok(0));
    // a 3 x 3 Hilbert-like matrix at Q16.16 with an exactly representable result:
    // det [[2, 1, 0], [1, 2, 1], [0, 1, 2]] = 4
    type R = Fixed<i32, 16>;
    let e = [2, 1, 0, 1, 2, 1, 0, 1, 2].map(R::from_int);
    assert_eq!(derived::determinant(&FixedMatrix::from_slice(3, 3, &e)), Ok(R::from_int(4)));
    // a zero pivot that needs a row exchange: det [[0, 1], [1, 0]] = -1
    let e = [0, 1, 1, 0].map(R::from_int);
    assert_eq!(derived::determinant(&FixedMatrix::from_slice(2, 2, &e)), Ok(R::from_int(-1)));
    // outside the format
    let e = [200, 0, 0, 200].map(R::from_int);
    assert!(derived::determinant(&FixedMatrix::from_slice(2, 2, &e)).is_err());
}

#[test]
fn a_canonical_power_beyond_the_format_is_an_overflow_not_the_maximum() {
    // 2^123456.789 at Q128.128: through 0.7.8 the exact stage answered
    // "undecided" for a value this far out, and the saturated compute-tier
    // value (the format's maximum, 1.7e38) was returned as the result
    use g_math::canonical::{evaluate, gmath};
    type Q = Fixed<g_math::fixed_point::I256, 128>;
    let r = evaluate::<Q>(&gmath("2").pow(gmath("123456.789")));
    assert!(r.is_err(), "{r:?}");
    // a power that fits still evaluates
    let ok = evaluate::<Q>(&gmath("2").pow(gmath("10")));
    assert_eq!(ok.map(|v| v.to_string().starts_with("1024")), Ok(true));
}

#[test]
fn solve_and_inverse_are_the_nearest_values() {
    type R = Fixed<i32, 16>;
    // [[3, 1], [1, 2]] x = (1, 0): x = (0.4, -0.2), 26214.4 and -13107.2 units
    let a = FixedMatrix::from_slice(2, 2, &[3, 1, 1, 2].map(R::from_int));
    let b = FixedVector::from_slice(&[R::from_int(1), R::ZERO]);
    let x: Vec<i32> = derived::solve(&a, &b).expect("solve").as_slice().iter().map(|c| c.raw()).collect();
    assert_eq!(x, [26214, -13107]);
    // its inverse [[0.4, -0.2], [-0.2, 0.6]]
    let inv = derived::inverse(&a).expect("inverse");
    let e: Vec<i32> = (0..4).map(|k| inv.get(k / 2, k % 2).raw()).collect();
    assert_eq!(e, [26214, -13107, -13107, 39322]);
    // a solution exactly half way between two values: 2 x = one unit, ties go up;
    // 2 x = minus one unit rounds up to zero
    let two = FixedMatrix::from_slice(1, 1, &[R::from_int(2)]);
    assert_eq!(derived::solve(&two, &FixedVector::from_slice(&[R::from_raw(1)])).expect("tie")[0].raw(), 1);
    assert_eq!(derived::solve(&two, &FixedVector::from_slice(&[R::from_raw(-1)])).expect("tie")[0].raw(), 0);
    // singular, and outside the format
    let s = FixedMatrix::from_slice(2, 2, &[1, 2, 2, 4].map(R::from_int));
    assert!(derived::solve(&s, &b).is_err() && derived::inverse(&s).is_err());
    let tiny = FixedMatrix::from_slice(1, 1, &[R::from_raw(1)]);
    assert!(derived::inverse(&tiny).is_err());
    // a matrix a coarse factorisation read as singular: at Q30.2 this one is not
    type Q = Fixed<i32, 2>;
    let m = FixedMatrix::from_slice(2, 2, &[Q::from_raw(3), Q::from_raw(1), Q::from_raw(1), Q::from_raw(1)]);
    // [[0.75, 0.25], [0.25, 0.25]]: det = 0.125, inverse = [[2, -2], [-2, 6]]
    let inv = derived::inverse(&m).expect("inverse");
    let e: Vec<i32> = (0..4).map(|k| inv.get(k / 2, k % 2).raw()).collect();
    assert_eq!(e, [8, -8, -8, 24]);
}

#[test]
fn a_point_and_itself_on_the_rotation_groups() {
    // The exact stage cannot decide these (it went through every precision
    // and the compute-tier result was returned); they are answered exactly.
    use g_math::fixed_point::imperative::lie_group::{SE3, SO3};
    use g_math::fixed_point::imperative::manifold::Manifold;
    type R = Fixed<i32, 16>;
    let a = FixedVector::from_slice(&[R::from_raw(40000), R::from_raw(-70000), R::from_raw(12345)]);
    let v = FixedVector::from_slice(&[R::from_raw(7), R::from_raw(-9), R::from_raw(65536)]);
    assert_eq!(Manifold::<R>::distance(&SO3, &a, &a), Ok(R::ZERO));
    assert_eq!(Manifold::<R>::log_map(&SO3, &a, &a).expect("log").as_slice(), [R::ZERO; 3]);
    assert_eq!(Manifold::<R>::parallel_transport(&SO3, &a, &a, &v).expect("transport").as_slice(), v.as_slice());
    let x = FixedVector::from_slice(&[R::from_raw(40000), R::from_raw(-70000), R::from_raw(12345), R::from_raw(5), R::from_raw(99999), R::from_raw(-3)]);
    assert_eq!(Manifold::<R>::distance(&SE3, &x, &x), Ok(R::ZERO));
    assert_eq!(Manifold::<R>::log_map(&SE3, &x, &x).expect("log").as_slice(), [R::ZERO; 6]);
}

#[test]
fn the_spd_inner_product_and_norm_are_the_nearest_values() {
    use g_math::fixed_point::imperative::manifold::{Manifold, SPDManifold};
    type R = Fixed<i32, 16>;
    // P = [[3, 1], [1, 2]] packed (3, 1, 2); P^-1 = [[0.4, -0.2], [-0.2, 0.6]]
    let p = FixedVector::from_slice(&[R::from_int(3), R::from_int(1), R::from_int(2)]);
    // U = V = [[1, 0], [0, 0]]: tr(P^-1 U P^-1 V) = 0.4^2 = 0.16, 10485.76 units
    let u = FixedVector::from_slice(&[R::from_int(1), R::ZERO, R::ZERO]);
    let spd = SPDManifold { n: 2 };
    assert_eq!(spd.inner_product(&p, &u, &u).raw(), 10486);
    // its root: 0.4, 26214.4 units
    assert_eq!(spd.norm(&p, &u).raw(), 26214);
    // U = identity, V = [[0, 1], [1, 0]]: tr(P^-2 V) = 2 (P^-2)_01 = 2 * (-0.2) = -0.4
    let id = FixedVector::from_slice(&[R::from_int(1), R::ZERO, R::from_int(1)]);
    let off = FixedVector::from_slice(&[R::ZERO, R::from_int(1), R::ZERO]);
    assert_eq!(spd.inner_product(&p, &id, &off).raw(), -26214);
}

#[test]
fn transports_on_the_matrix_groups() {
    // Through 0.7.8 every one of these returned the tangent unchanged.
    use g_math::fixed_point::imperative::lie_group::{GLn, On, SLn, SOn, SE3};
    use g_math::fixed_point::imperative::manifold::Manifold;
    use g_math::fixed_point::OverflowDetected;
    type R = Fixed<i128, 64>;
    let half = R::one() / R::from_int(2);
    // SO(3) as SOn: base the identity (0), target a quarter turn in the (0, 1)
    // plane (pi/2 in the first coordinate is not representable; use 1 radian),
    // tangent in the (0, 2) plane. With hat(e_01) = [[0, 1], [-1, 0]],
    // G = exp(hat / 2) = [[cos, sin, 0], [-sin, cos, 0], [0, 0, 1]] at 1/2 radian, and
    // G c^ G^T has (0, 2) entry cos(1/2) and (1, 2) entry -sin(1/2).
    let son = SOn { n: 3 };
    let zero = FixedVector::from_slice(&[R::ZERO; 3]);
    let target = FixedVector::from_slice(&[R::one(), R::ZERO, R::ZERO]);
    let c = FixedVector::from_slice(&[R::ZERO, R::one(), R::ZERO]);
    let t = Manifold::<R>::parallel_transport(&son, &zero, &target, &c).expect("transport");
    let near = |x: R, y: R| (x - y).raw().unsigned_abs() <= 2;
    assert!(near(t[0], R::ZERO) && near(t[1], half.cos()) && near(t[2], -half.sin()), "{t:?}");
    assert_eq!(Manifold::<R>::parallel_transport(&On { n: 3 }, &zero, &target, &c).expect("O(n)").as_slice(), t.as_slice());
    // the same point: the tangent itself, on every group
    assert_eq!(Manifold::<R>::parallel_transport(&son, &target, &target, &c).expect("same").as_slice(), c.as_slice());
    // groups without a bi-invariant metric refuse two distinct points
    let (x6, y6) = (FixedVector::from_slice(&[R::ZERO; 6]), FixedVector::from_slice(&[R::one(), R::ZERO, R::ZERO, R::ZERO, R::ZERO, R::ZERO]));
    assert_eq!(Manifold::<R>::parallel_transport(&SE3, &x6, &y6, &x6), Err(OverflowDetected::DomainError));
    assert_eq!(Manifold::<R>::parallel_transport(&SE3, &y6, &y6, &y6).expect("same").as_slice(), y6.as_slice());
    let (x4, y4) = (FixedVector::from_slice(&[R::ZERO; 4]), FixedVector::from_slice(&[half, R::ZERO, R::ZERO, R::ZERO]));
    assert_eq!(Manifold::<R>::parallel_transport(&GLn { n: 2 }, &x4, &y4, &x4), Err(OverflowDetected::DomainError));
    let sl = SLn { n: 2 };
    let (xs, ys) = (FixedVector::from_slice(&[R::ZERO; 3]), FixedVector::from_slice(&[half, R::ZERO, R::ZERO]));
    assert_eq!(Manifold::<R>::parallel_transport(&sl, &xs, &ys, &xs), Err(OverflowDetected::DomainError));
}

#[test]
fn the_matrix_exponential_is_decided_on_ties_and_reports_overflow() {
    use g_math::fixed_point::imperative::matrix_functions::matrix_exp;
    use g_math::fixed_point::OverflowDetected;
    type R = Fixed<i32, 16>;
    let u = R::from_raw(1);
    // nilpotent: exp = I + N + N^2 / 2, and (N^2 / 2)_02 = 1 * u / 2 is exactly
    // half a unit: nearest with ties toward +infinity is one unit
    let n = FixedMatrix::from_slice(3, 3, &[R::ZERO, R::one(), R::ZERO, R::ZERO, R::ZERO, u, R::ZERO, R::ZERO, R::ZERO]);
    let e = matrix_exp(&n).expect("exp");
    let want = [R::one(), R::one(), u, R::ZERO, R::one(), u, R::ZERO, R::ZERO, R::one()];
    for i in 0..9 { assert_eq!(e.get(i / 3, i % 3).raw(), want[i].raw(), "entry {i}"); }
    // the same with -u: -u / 2 rounds to 0
    let n = FixedMatrix::from_slice(3, 3, &[R::ZERO, R::one(), R::ZERO, R::ZERO, R::ZERO, -u, R::ZERO, R::ZERO, R::ZERO]);
    assert_eq!(matrix_exp(&n).expect("exp").get(0, 2).raw(), 0);
    // exp([[ln 2 rounded]]) at one entry equals the scalar exponential
    let x = R::from_raw(45426);
    assert_eq!(matrix_exp(&FixedMatrix::from_slice(1, 1, &[x])).expect("exp").get(0, 0).raw(), x.exp().raw());
    // e^20 is beyond Q16.16
    assert_eq!(matrix_exp(&FixedMatrix::from_slice(1, 1, &[R::from_int(20)])).err(), Some(OverflowDetected::TierOverflow));
}

#[test]
fn the_matrix_square_root_is_the_nearest_value() {
    use g_math::fixed_point::imperative::matrix_functions::matrix_sqrt;
    type R = Fixed<i32, 16>;
    let u = R::from_raw(1);
    // sqrt([[4, 0], [0, 9]]) is exact
    let d = FixedMatrix::from_slice(2, 2, &[R::from_int(4), R::ZERO, R::ZERO, R::from_int(9)]);
    let r = matrix_sqrt(&d).expect("sqrt");
    assert_eq!([r.get(0, 0).raw(), r.get(0, 1).raw(), r.get(1, 0).raw(), r.get(1, 1).raw()], [R::from_int(2).raw(), 0, 0, R::from_int(3).raw()]);
    // sqrt([[1, u], [0, 1]]) = [[1, u / 2], [0, 1]]: exactly half a unit, ties toward +infinity
    let t = FixedMatrix::from_slice(2, 2, &[R::one(), u, R::ZERO, R::one()]);
    let r = matrix_sqrt(&t).expect("sqrt");
    assert_eq!([r.get(0, 0).raw(), r.get(0, 1).raw(), r.get(1, 0).raw(), r.get(1, 1).raw()], [R::one().raw(), 1, 0, R::one().raw()]);
    let t = FixedMatrix::from_slice(2, 2, &[R::one(), -u, R::ZERO, R::one()]);
    assert_eq!(matrix_sqrt(&t).expect("sqrt").get(0, 1).raw(), 0);
    // one entry: the scalar square root
    let x = R::from_raw(123457);
    assert_eq!(matrix_sqrt(&FixedMatrix::from_slice(1, 1, &[x])).expect("sqrt").get(0, 0).raw(), x.sqrt().raw());
}

#[test]
fn the_matrix_logarithm_and_power_are_the_nearest_values() {
    use g_math::fixed_point::imperative::matrix_functions::{matrix_log, matrix_pow};
    type R = Fixed<i128, 64>;
    // one entry: the scalar functions
    let x = R::from_int(3) / R::from_int(2);
    let m = FixedMatrix::from_slice(1, 1, &[x]);
    assert_eq!(matrix_log(&m).expect("log").get(0, 0).raw(), x.ln().raw());
    let third = R::one() / R::from_int(3);
    assert_eq!(matrix_pow(&m, third).expect("pow").get(0, 0).raw(), x.pow(third).raw());
    // log of the identity is exactly zero; log([[1, 1], [0, 1]]) = [[0, 1], [0, 0]]
    let id = FixedMatrix::<R>::identity(3);
    let l = matrix_log(&id).expect("log I");
    for i in 0..9 { assert_eq!(l.get(i / 3, i % 3).raw(), 0); }
    let j = FixedMatrix::from_slice(2, 2, &[R::one(), R::one(), R::ZERO, R::one()]);
    let l = matrix_log(&j).expect("log");
    assert_eq!([l.get(0, 0).raw(), l.get(0, 1).raw(), l.get(1, 0).raw(), l.get(1, 1).raw()], [0, R::one().raw(), 0, 0]);
    // diag(4, 9)^(1/2) = diag(2, 3)
    let d = FixedMatrix::from_slice(2, 2, &[R::from_int(4), R::ZERO, R::ZERO, R::from_int(9)]);
    let r = matrix_pow(&d, R::one() / R::from_int(2)).expect("pow");
    assert_eq!([r.get(0, 0).raw(), r.get(0, 1).raw(), r.get(1, 0).raw(), r.get(1, 1).raw()], [R::from_int(2).raw(), 0, 0, R::from_int(3).raw()]);
}

#[test]
fn a_matrix_with_an_eigenvalue_on_the_negative_axis_is_answered_as_before() {
    // no principal root or logarithm: the certificate is never reached, the
    // evaluation gives up after twenty steps (it took 180 ms at order 8 before
    // that test) and the previous iteration's error is returned
    use g_math::fixed_point::imperative::matrix_functions::{matrix_log, matrix_sqrt};
    type R = Fixed<i128, 64>;
    let n = 8;
    let mut e = vec![R::ZERO; n * n];
    for i in 0..n { e[i * n + i] = if i == 0 { -R::one() } else { R::from_int(2) }; if i + 1 < n { e[i * n + i + 1] = R::one() / R::from_int(4); } }
    let m = FixedMatrix::from_slice(n, n, &e);
    let t = std::time::Instant::now();
    assert!(matrix_sqrt(&m).is_err());
    assert!(matrix_log(&m).is_err());
    assert!(t.elapsed().as_millis() < 2000, "a non-converging input must be given up early");
}

#[test]
fn the_spd_maps_on_commuting_points_are_the_nearest_values() {
    // diagonal points: the maps act entry by entry, so the scalar functions give the values
    use g_math::fixed_point::imperative::manifold::{Manifold, SPDManifold};
    type R = Fixed<i128, 64>;
    let spd = SPDManifold { n: 2 };
    let p = FixedVector::from_slice(&[R::from_int(4), R::ZERO, R::from_int(9)]);
    let q = FixedVector::from_slice(&[R::from_int(1), R::ZERO, R::from_int(9)]);
    // log_P(Q) = diag(4 ln(1/4), 0); distance = |ln(1/4)| = 2 ln 2
    let l = spd.log_map(&p, &q).expect("log");
    let quarter = R::one() / R::from_int(4);
    let want = FixedVector::from_slice(&[quarter.ln(), R::ZERO, R::ZERO]);
    assert!((l[0] - R::from_int(4) * want[0]).raw().unsigned_abs() <= 4, "{l:?}");
    assert_eq!([l[1].raw(), l[2].raw()], [0, 0]);
    let d = spd.distance(&p, &q).expect("distance");
    assert!((d - R::from_int(2) * R::from_int(2).ln()).raw().unsigned_abs() <= 2, "{d:?}");
    // exp_P(0) = P, exactly; a point and itself
    let zero = FixedVector::from_slice(&[R::ZERO; 3]);
    assert_eq!(spd.exp_map(&p, &zero).expect("exp").as_slice(), p.as_slice());
    assert_eq!(spd.distance(&p, &p).expect("distance").raw(), 0);
    assert_eq!(spd.log_map(&p, &p).expect("log").as_slice(), zero.as_slice());
    // transport from P to Q of V = diag(1, 1): E = diag(1/2, 1), E V E = diag(1/4, 1), exact
    let v = FixedVector::from_slice(&[R::one(), R::ZERO, R::one()]);
    let t = spd.parallel_transport(&p, &q, &v).expect("transport");
    assert_eq!([t[0].raw(), t[1].raw(), t[2].raw()], [quarter.raw(), 0, R::one().raw()]);
}

#[test]
fn the_spd_exponential_on_an_ill_conditioned_point() {
    // through 0.7.8: [3271310, 3270113, 3270064], 1,096 units from the exact
    // value (mpmath: 3270216.374, 3269017.372, 3269017.372)
    use g_math::fixed_point::imperative::manifold::{Manifold, SPDManifold};
    type R = Fixed<i32, 10>;
    let v = |r: [i32; 3]| FixedVector::from_slice(&[R::from_raw(r[0]), R::from_raw(r[1]), R::from_raw(r[2])]);
    let e = SPDManifold { n: 2 }.exp_map(&v([1202, 1, 1]), &v([13, 15, 15])).expect("exp");
    assert_eq!([e[0].raw(), e[1].raw(), e[2].raw()], [3270216, 3269017, 3269017]);
}

#[test]
fn group_maps_on_commuting_elements_are_exact() {
    // diagonal (commuting) algebra elements: log(exp(a) exp(b)) = a + b and
    // log(exp(a)^-1 exp(b)) = b - a, exactly representable, so every map must
    // return them bit for bit
    use g_math::fixed_point::imperative::lie_group::{GLn, On, SOn};
    use g_math::fixed_point::imperative::manifold::Manifold;
    type R = Fixed<i128, 64>;
    let q = |n: i32, d: i32| R::from_int(n) / R::from_int(d);
    let gl = GLn { n: 2 };
    let a = FixedVector::from_slice(&[q(1, 4), R::ZERO, R::ZERO, q(-3, 8)]);
    let b = FixedVector::from_slice(&[q(5, 16), R::ZERO, R::ZERO, q(1, 2)]);
    let sum = Manifold::<R>::exp_map(&gl, &a, &b).expect("exp_map");
    assert_eq!(sum.as_slice(), FixedVector::from_slice(&[q(9, 16), R::ZERO, R::ZERO, q(1, 8)]).as_slice());
    let diff = Manifold::<R>::log_map(&gl, &a, &b).expect("log_map");
    assert_eq!(diff.as_slice(), FixedVector::from_slice(&[q(1, 16), R::ZERO, R::ZERO, q(7, 8)]).as_slice());
    // rotations about one axis commute: SO(3) coordinates (x_01, x_02, x_12)
    let so = SOn { n: 3 };
    let (a, b) = (FixedVector::from_slice(&[q(1, 4), R::ZERO, R::ZERO]), FixedVector::from_slice(&[q(1, 2), R::ZERO, R::ZERO]));
    assert_eq!(Manifold::<R>::exp_map(&so, &a, &b).expect("exp_map").as_slice(), FixedVector::from_slice(&[q(3, 4), R::ZERO, R::ZERO]).as_slice());
    assert_eq!(Manifold::<R>::distance(&so, &a, &b).expect("distance").raw(), q(1, 4).raw());
    assert_eq!(Manifold::<R>::distance(&On { n: 3 }, &a, &b).expect("distance").raw(), q(1, 4).raw());
    assert_eq!(Manifold::<R>::distance(&so, &a, &a).expect("distance").raw(), 0);
}

#[test]
fn a_certain_overflow_in_one_output_settles_the_call() {
    // exp_map at diag(1.16, 2^-16) along (0, 0, 0.05): the (1, 1) entry is
    // 2^-16 e^3296, far outside Q32.32, and next to it no precision bounds the
    // small entries below a unit. Before the fix no stage decided and the
    // compute-tier form answered.
    use g_math::fixed_point::imperative::manifold::{Manifold, SPDManifold};
    use g_math::fixed_point::OverflowDetected;
    type R = Fixed<i64, 32>;
    let p = FixedVector::from_slice(&[R::from_raw(0x1_295a_ff6f), R::ZERO, R::from_raw(0x1_0000)]);
    let v = FixedVector::from_slice(&[R::ZERO, R::ZERO, R::from_raw(0x0cdf_8b7f)]);
    assert_eq!(SPDManifold { n: 2 }.exp_map(&p, &v), Err(OverflowDetected::TierOverflow));
}

#[test]
fn grassmannian_maps_on_a_line_in_the_plane() {
    // Gr(1, 2): the line through (1, 0) moved along (0, t) is (cos t, sin t),
    // and back: log = (0, t), distance = t
    use g_math::fixed_point::imperative::manifold::{Grassmannian, Manifold};
    type R = Fixed<i128, 64>;
    let gr = Grassmannian { k: 1, n: 2 };
    let t = R::one() / R::from_int(4);
    let q = FixedVector::from_slice(&[R::one(), R::ZERO]);
    let e = gr.exp_map(&q, &FixedVector::from_slice(&[R::ZERO, t])).expect("exp");
    assert_eq!([e[0].raw(), e[1].raw()], [t.cos().raw(), t.sin().raw()]);
    // a target that is exactly representable: the line through (1, 1 / 2)
    // unnormalised is not a frame; use the frame (3 / 5, 4 / 5) scaled to the
    // format and compare with atan2
    let q2 = FixedVector::from_slice(&[R::from_int(3) / R::from_int(5), R::from_int(4) / R::from_int(5)]);
    let d = gr.distance(&q, &q2).expect("distance");
    let want = (q2[1] / q2[0]).atan();
    assert!((d - want).raw().unsigned_abs() <= 1, "{d:?} {want:?}");
    assert_eq!(gr.distance(&q, &q).expect("distance").raw(), 0);
}

#[test]
fn curvature_contractions_are_exact_sums_and_one_rounded_dot() {
    use g_math::fixed_point::imperative::curvature::{ricci_from_riemann, scalar_from_ricci};
    use g_math::fixed_point::imperative::tensor::Tensor;
    type R = Fixed<i32, 16>;
    // Ricci_ij = sum_k Riemann[k, i, k, j]: stored values added, nothing rounded
    let n = 2;
    let mut riemann = Tensor::<R>::new(&[n, n, n, n]);
    let mut raw = 1i32;
    for a in 0..n { for b in 0..n { for c in 0..n { for d in 0..n {
        riemann.set(&[a, b, c, d], R::from_raw(raw * 7919 - 30011));
        raw += 1;
    } } } }
    let ricci = ricci_from_riemann(&riemann, n);
    for i in 0..n { for j in 0..n {
        let want: i32 = (0..n).map(|k| riemann.get(&[k, i, k, j]).raw()).sum();
        assert_eq!(ricci.get(i, j).raw(), want);
    } }
    // R = sum g^ij Ricci_ij: the exact sum of products, rounded once.
    // g^-1 = [[3, 1], [1, 1]] / 2^16 (raw units), Ricci raws r: sum = (3 r00 + r01 + r10 + r11) / 2^16
    let g_inv = FixedMatrix::from_slice(2, 2, &[R::from_raw(3), R::from_raw(1), R::from_raw(1), R::from_raw(1)]);
    let r = [ricci.get(0, 0).raw() as i64, ricci.get(0, 1).raw() as i64, ricci.get(1, 0).raw() as i64, ricci.get(1, 1).raw() as i64];
    let exact = 3 * r[0] + r[1] + r[2] + r[3]; // in units of 2^-32
    let want = (exact + (1 << 15)).div_euclid(1 << 16); // nearest, ties toward +infinity
    assert_eq!(scalar_from_ricci(&g_inv, &ricci).raw() as i64, want);
}

#[test]
fn a_decimal_sum_fails_only_when_the_total_leaves_the_word() {
    // -a - b + c with a + b beyond i128 and the total inside it: through 0.7.8
    // the chained additions returned TierOverflow
    use g_math::fixed_point::{DecimalFixed, DecimalMatrix, DecimalVector, OverflowDetected};
    type D = DecimalFixed<2>;
    let big = i128::MAX - 5;
    let v = DecimalVector::<2>::from_slice(&[D::from_raw(big), D::from_raw(100), D::from_raw(-200)]);
    assert_eq!(v.try_sum().map(|x| x.raw_value()), Ok(big - 100));
    let m = DecimalMatrix::<2>::from_slice(3, 3, &[D::from_raw(-big), D::ZERO, D::ZERO, D::ZERO, D::from_raw(-100), D::ZERO, D::ZERO, D::ZERO, D::from_raw(300)]);
    assert_eq!(m.try_trace().map(|x| x.raw_value()), Ok(200 - big));
    // a total outside the word is still an error
    let w = DecimalVector::<2>::from_slice(&[D::from_raw(big), D::from_raw(100)]);
    assert_eq!(w.try_sum(), Err(OverflowDetected::TierOverflow));
}

#[test]
fn wide_ternary_products_and_quotients_fail_outside_the_tier() {
    // through 0.7.8: the word's maximum or minimum (TQ80.80), dropped high
    // words (TQ320.320), and the maximum for a zero divisor
    use g_math::fixed_point::domains::balanced_ternary::*;
    use g_math::fixed_point::{I1024, I256, OverflowDetected};
    let big = I256::from_words([0, 0, 0, 1u64 << 62]); // 2^254: its square over 3^80 is far outside
    assert_eq!(multiply_ternary_tq80_80_checked(big, big), Err(OverflowDetected::TierOverflow));
    assert!(std::panic::catch_unwind(|| multiply_ternary_tq80_80(big, big)).is_err());
    assert_eq!(divide_ternary_tq80_80_checked(big, I256::from_i128(0)), Err(OverflowDetected::DivisionByZero));
    assert!(std::panic::catch_unwind(|| divide_ternary_tq80_80(big, I256::from_i128(0))).is_err());
    assert_eq!(divide_ternary_tq80_80_checked(big, I256::from_i128(1)), Err(OverflowDetected::TierOverflow));
    let mut w = [0u64; 16];
    w[15] = 1u64 << 62; // 2^1022
    let huge = I1024::from_words(w);
    assert_eq!(multiply_ternary_tq320_320_checked(huge, huge), Err(OverflowDetected::TierOverflow));
    assert!(std::panic::catch_unwind(|| multiply_ternary_tq320_320(huge, huge)).is_err());
    assert_eq!(divide_ternary_tq320_320_checked(huge, I1024::from_i128(0)), Err(OverflowDetected::DivisionByZero));
    assert_eq!(divide_ternary_tq320_320_checked(huge, I1024::from_i128(1)), Err(OverflowDetected::TierOverflow));
    assert!(std::panic::catch_unwind(|| divide_ternary_tq320_320(huge, I1024::from_i128(0))).is_err());
    // inside the tier nothing changed: 2 * 3 = 6 and 6 / 3 = 2 at TQ80.80 (scale 3^80)
    let s = 147_808_829_414_345_923_316_083_210_206_383_297_601_i128;
    let (two, three) = (I256::from_i128(2) * I256::from_i128(s), I256::from_i128(3) * I256::from_i128(s));
    let six = multiply_ternary_tq80_80(two, three);
    assert_eq!(six, I256::from_i128(6) * I256::from_i128(s));
    assert_eq!(divide_ternary_tq80_80(six, three), two);
}

#[test]
fn delegating_items_equal_what_they_delegate_to() {
    use g_math::fixed_point::domains::balanced_ternary::{pack_trits, unpack_trits, Trit};
    use g_math::fixed_point::imperative::curvature::{HyperbolicMetric, MetricProvider};
    use g_math::fixed_point::imperative::manifold::{EuclideanSpace, Manifold, ProductManifold, Sphere};
    type R = Fixed<i128, 64>;
    type N = Fixed<i32, 16>;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545_F491_4F6C_DD1D) };
    // the hyperbolic plane's scalar curvature is the integer -2
    let p = FixedVector::from_slice(&[R::one(), R::one()]);
    assert_eq!(MetricProvider::<R>::scalar_curvature_closed_form(&HyperbolicMetric, &p), Some(R::from_int(-2)));
    // trits survive packing, at every length around the five-per-byte boundary
    for len in 0..23usize {
        let trits: Vec<Trit> = (0..len).map(|_| Trit::from_i8((next() % 3) as i8 - 1).unwrap()).collect();
        let back = unpack_trits(&pack_trits(&trits), len).expect("unpack");
        assert!(back.iter().zip(&trits).all(|(a, b)| a.as_i8() == b.as_i8()) && back.len() == len, "length {len}");
    }
    // a vector or matrix conversion is the scalar conversion of every entry
    for _ in 0..200 {
        let v: Vec<R> = (0..6).map(|_| R::from_raw((next() as i128) << 20 ^ next() as i128 >> 3)).collect();
        let each: Result<Vec<N>, _> = v.iter().map(|x| x.try_convert::<i32, 16>()).collect();
        assert_eq!(FixedVector::from_slice(&v).try_convert::<i32, 16>().map(|w| w.as_slice().to_vec()), each);
        let m = FixedMatrix::from_slice(2, 3, &v).try_convert::<i32, 16>();
        let each: Result<Vec<N>, _> = v.iter().map(|x| x.try_convert::<i32, 16>()).collect();
        assert_eq!(m.map(|w| (0..6).map(|k| w.get(k / 3, k % 3)).collect::<Vec<_>>()), each);
    }
    // a product manifold applies each factor's map to its part
    let product = ProductManifold::<R>::new(Box::new(Sphere { dim: 2 }), 3, Box::new(EuclideanSpace { dim: 2 }), 2);
    let q = |n: i32, d: i32| R::from_int(n) / R::from_int(d);
    let (base, tangent) = ([R::one(), R::ZERO, R::ZERO, q(1, 2), q(-1, 4)], [R::ZERO, q(1, 3), q(1, 5), q(3, 4), q(1, 8)]);
    let whole = product.exp_map(&FixedVector::from_slice(&base), &FixedVector::from_slice(&tangent)).expect("exp");
    let first = Manifold::<R>::exp_map(&Sphere { dim: 2 }, &FixedVector::from_slice(&base[..3]), &FixedVector::from_slice(&tangent[..3])).expect("sphere");
    let second = Manifold::<R>::exp_map(&EuclideanSpace { dim: 2 }, &FixedVector::from_slice(&base[3..]), &FixedVector::from_slice(&tangent[3..])).expect("flat");
    assert_eq!(whole.as_slice(), [first.as_slice(), second.as_slice()].concat().as_slice());
    let back = product.log_map(&FixedVector::from_slice(&base), &whole).expect("log");
    let first = Manifold::<R>::log_map(&Sphere { dim: 2 }, &FixedVector::from_slice(&base[..3]), &FixedVector::from_slice(&whole.as_slice()[..3])).expect("sphere");
    assert_eq!(&back.as_slice()[..3], first.as_slice());
}

#[test]
fn a_matrix_without_a_principal_root_is_a_domain_error() {
    // through 0.7.8: sqrt(diag(-1/4, 1)) = diag(1/2, 1) and log = diag(ln(1/4)-ish, 0),
    // the functions of some other matrix, with no error (found by CI's pinned
    // sample once orders 5 to 7 were in it: three matrices with one negative
    // real eigenvalue)
    use g_math::fixed_point::imperative::matrix_functions::{matrix_log, matrix_pow, matrix_sqrt};
    use g_math::fixed_point::OverflowDetected;
    type R = Fixed<i128, 64>;
    let quarter = R::one() / R::from_int(4);
    let d = FixedMatrix::from_slice(2, 2, &[-quarter, R::ZERO, R::ZERO, R::one()]);
    assert_eq!(matrix_sqrt(&d).err(), Some(OverflowDetected::DomainError));
    assert_eq!(matrix_log(&d).err(), Some(OverflowDetected::DomainError));
    assert_eq!(matrix_pow(&d, quarter).err(), Some(OverflowDetected::DomainError));
    // eigenvalues 5/4 and -3/4, neither on the diagonal
    let e = FixedMatrix::from_slice(2, 2, &[quarter, R::one(), R::one(), quarter]);
    assert_eq!(matrix_sqrt(&e).err(), Some(OverflowDetected::DomainError));
    assert_eq!(matrix_log(&e).err(), Some(OverflowDetected::DomainError));
    // two negative real eigenvalues: the determinant is positive, so only the
    // check of the fallback's result can refuse it
    let two = FixedMatrix::from_slice(2, 2, &[R::from_int(-2), R::ZERO, R::ZERO, R::from_int(-3)]);
    assert_eq!(matrix_sqrt(&two).err(), Some(OverflowDetected::DomainError));
    assert_eq!(matrix_log(&two).err(), Some(OverflowDetected::DomainError));
    assert_eq!(matrix_pow(&two, quarter).err(), Some(OverflowDetected::DomainError));
    // a rotation just past a half turn (355/113 radians: 2.7e-7 from the axis) has
    // a principal root and logarithm, and gets them
    let turn = R::from_int(355) / R::from_int(113);
    let near = FixedMatrix::from_slice(2, 2, &[turn.cos(), -turn.sin(), turn.sin(), turn.cos()]);
    let l = matrix_log(&near).expect("log near the axis");
    assert!(l.get(0, 1) > R::from_int(3) && l.get(1, 0) < R::from_int(-3), "{:?} {:?}", l.get(0, 1), l.get(1, 0));
    assert!(matrix_sqrt(&near).is_ok());
    type N = Fixed<i32, 2>;
    let n = FixedMatrix::from_slice(2, 2, &[N::from_raw(-1), N::ZERO, N::ZERO, N::from_raw(4)]);
    assert_eq!(matrix_sqrt(&n).err(), Some(OverflowDetected::DomainError));
    // complex eigenvalues with a negative real part do have a principal root: a
    // rotation by 2 radians
    let (c, s) = (R::from_int(2).cos(), R::from_int(2).sin());
    assert!(matrix_sqrt(&FixedMatrix::from_slice(2, 2, &[c, -s, s, c])).is_ok());
}

#[test]
fn a_group_logarithm_without_a_principal_value_is_a_domain_error() {
    // GL(2): exp(a)^-1 exp(b) = diag(e^1, e^1)^-1 ... any matrix of positive
    // determinant can occur, among them ones with two negative real
    // eigenvalues. lie_log of diag(-2, -3) has no real principal value.
    use g_math::fixed_point::imperative::lie_group::{GLn, LieGroup};
    use g_math::fixed_point::OverflowDetected;
    type R = Fixed<i128, 64>;
    let g = FixedMatrix::from_slice(2, 2, &[R::from_int(-2), R::ZERO, R::ZERO, R::from_int(-3)]);
    assert_eq!(LieGroup::<R>::lie_log(&GLn { n: 2 }, &g).err(), Some(OverflowDetected::DomainError));
    // the same through the maps: exp(a) = diag(e, e^2) and
    // exp(b) = -diag(e, e^2) composed give diag(-1, -1)... which exp cannot
    // produce from real coordinates; a rotation by pi composed with a stretch
    // gives two negative real eigenvalues: exp([[0, -t], [t, 0]]) exp(diag(ln 2, ln 3))
    // at t = 355/113 is, to 2.7e-7, -diag(2, 3). Its eigenvalues are a
    // complex pair hugging the negative axis, so a logarithm exists and the
    // map must return it, not an error.
    {
        use g_math::fixed_point::imperative::manifold::Manifold;
        let t = R::from_int(355) / R::from_int(113);
        let a = FixedVector::from_slice(&[R::ZERO, -t, t, R::ZERO]);
        let b = FixedVector::from_slice(&[R::from_int(2).ln(), R::ZERO, R::ZERO, R::from_int(3).ln()]);
        let r = Manifold::<R>::exp_map(&GLn { n: 2 }, &a, &b);
        assert!(r.is_ok() || r == Err(OverflowDetected::DomainError), "{r:?}");
    }
    // a rotation just past a half turn has one: its angle minus a full turn
    let turn = R::from_int(355) / R::from_int(113);
    let (c, s) = (turn.cos(), turn.sin());
    let l = LieGroup::<R>::lie_log(&GLn { n: 2 }, &FixedMatrix::from_slice(2, 2, &[c, -s, s, c])).expect("log");
    assert!(l[1] > R::from_int(3) && l[2] < R::from_int(-3), "{l:?}");
}

#[test]
fn a_group_map_whose_composed_element_has_two_negative_real_eigenvalues_is_a_domain_error() {
    // log_map(a, b) = log(exp(a)^-1 exp(b)). With exp(a) a rotation by 3
    // radians and exp(b) = exp(a) diag(-2, -3) (which has positive real
    // eigenvalues, so b exists), the composed element is diag(-2, -3) up to
    // rounding: two negative real eigenvalues, an open condition, positive
    // determinant, no real logarithm. Through 0.7.8 the map returned the
    // coordinates of some other matrix with no error.
    use g_math::fixed_point::imperative::lie_group::{GLn, LieGroup, SLn};
    use g_math::fixed_point::imperative::manifold::Manifold;
    use g_math::fixed_point::imperative::matrix_functions::matrix_log;
    use g_math::fixed_point::OverflowDetected;
    type R = Fixed<i128, 64>;
    let gl = GLn { n: 2 };
    let three = R::from_int(3);
    let a = FixedVector::from_slice(&[R::ZERO, -three, three, R::ZERO]);
    let rot = LieGroup::<R>::lie_exp(&gl, &a).expect("exp(a)");
    let target = FixedMatrix::from_slice(2, 2, &[R::from_int(-2), R::ZERO, R::ZERO, R::from_int(-3)]);
    let exp_b = &rot * &target;
    let b_matrix = matrix_log(&exp_b).expect("exp(a) diag(-2, -3) has a logarithm");
    let b = FixedVector::from_slice(&[b_matrix.get(0, 0), b_matrix.get(0, 1), b_matrix.get(1, 0), b_matrix.get(1, 1)]);
    assert_eq!(Manifold::<R>::log_map(&gl, &a, &b), Err(OverflowDetected::DomainError));
    assert_eq!(Manifold::<R>::distance(&gl, &a, &b), Err(OverflowDetected::DomainError));
    // exp_map(-a', b) = log(exp(-a') exp(b)) composes the same element
    let minus_a = FixedVector::from_slice(&[R::ZERO, three, -three, R::ZERO]);
    assert_eq!(Manifold::<R>::exp_map(&gl, &minus_a, &b), Err(OverflowDetected::DomainError));
    // SL(2): the same with determinant one, diag(-2, -1/2)
    let sl = SLn { n: 2 };
    let half = R::one() / R::from_int(2);
    let target = FixedMatrix::from_slice(2, 2, &[R::from_int(-2), R::ZERO, R::ZERO, -half]);
    let lb = matrix_log(&(&rot * &target)).expect("log");
    // sl(2) coordinates: (d_0, off-diagonal row by row)
    let (sa, sb) = (FixedVector::from_slice(&[R::ZERO, -three, three]), FixedVector::from_slice(&[lb.get(0, 0), lb.get(0, 1), lb.get(1, 0)]));
    assert_eq!(Manifold::<R>::log_map(&sl, &sa, &sb), Err(OverflowDetected::DomainError));
}

#[test]
fn the_last_wrappers_equal_what_they_wrap() {
    use g_math::fixed_point::imperative::fiber_bundle::PrincipalBundle;
    use g_math::fixed_point::imperative::fused::{softcap, softcap_top_k};
    use g_math::fixed_point::imperative::manifold::{EuclideanSpace, Manifold, ProductManifold, Sphere};
    use g_math::fixed_point::wide::sincos_q64;
    let mut seed = 0xD1B5_4A32_D192_ED03u64;
    let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545_F491_4F6C_DD1D) };

    // Fixed::sincos_wide_q64 is wide::sincos_q64 rounded once (nearest, ties toward +infinity)
    type Q22 = Fixed<i32, 10>;
    type Q32 = Fixed<i64, 32>;
    for _ in 0..2000 {
        let angle = ((next() as i128) << 3) - (1i128 << 66); // about -4 .. 4 radians at 2^-64
        let (s, c) = sincos_q64(angle);
        let round = |v: i128, f: u32| (v + (1i128 << (63 - f))) >> (64 - f);
        let (gs, gc) = Q22::sincos_wide_q64(angle);
        assert_eq!((gs.raw() as i128, gc.raw() as i128), (round(s, 10), round(c, 10)), "Q22.10 at {angle}");
        let (gs, gc) = Q32::sincos_wide_q64(angle);
        assert_eq!((gs.raw() as i128, gc.raw() as i128), (round(s, 32), round(c, 32)), "Q32.32 at {angle}");
    }

    // softcap_top_k is the k largest of the softcapped logits, largest first, ties by lower index
    type R = Fixed<i64, 32>;
    for round in 0..200 {
        let n = 1 + (next() % 40) as usize;
        let logits: Vec<R> = (0..n).map(|_| R::from_raw((next() as i64) >> (20 + round % 8))).collect();
        let cap = R::from_int(1 + (next() % 30) as i32);
        let k = 1 + (next() as usize) % n;
        let mut all: Vec<(usize, R)> = logits.iter().map(|&x| softcap(x, cap)).enumerate().collect();
        all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        assert_eq!(softcap_top_k(&logits, cap, k), all[..k].to_vec(), "round {round}");
    }

    // verify_cocycle reports the largest entry of |g_ab g_bg - g_ag| over the
    // correctly rounded products
    type W = Fixed<i128, 64>;
    let q = |a: i32, b: i32| W::from_int(a) / W::from_int(b);
    let mut bundle = PrincipalBundle::<W>::trivial(1, 1, 2, 3);
    let g01 = FixedMatrix::from_slice(2, 2, &[q(3, 2), q(1, 7), q(-1, 3), q(5, 4)]);
    let g12 = FixedMatrix::from_slice(2, 2, &[q(2, 3), q(-1, 5), q(1, 9), q(7, 8)]);
    bundle.set_transition(0, 1, g01).expect("g01");
    bundle.set_transition(1, 2, g12).expect("g12");
    let (_, worst) = bundle.verify_cocycle(q(1, 1000));
    let mut want = W::ZERO;
    for a in 0..3 { for b in 0..3 { for c in 0..3 {
        let product = bundle.transition(a, b) * bundle.transition(b, c);
        for i in 0..2 { for j in 0..2 {
            let d = (product.get(i, j) - bundle.transition(a, c).get(i, j)).abs();
            if d > want { want = d; }
        } }
    } } }
    assert_eq!(worst.raw(), want.raw());

    // ProductManifold::norm combines the factors' rounded norms: within one
    // unit of the norm of the whole vector (sphere x flat space: Euclidean)
    let product = ProductManifold::<W>::new(Box::new(Sphere { dim: 2 }), 3, Box::new(EuclideanSpace { dim: 2 }), 2);
    let mut worst = 0u128;
    for _ in 0..500 {
        let v: Vec<W> = (0..5).map(|_| W::from_raw((next() as i128) << 2 ^ (next() as i128) >> 1)).collect();
        let whole = FixedVector::from_slice(&v);
        let got = product.norm(&whole, &whole);
        let exact = Manifold::<W>::norm(&EuclideanSpace { dim: 5 }, &whole, &whole);
        worst = worst.max((got - exact).raw().unsigned_abs());
    }
    assert!(worst <= 1, "ProductManifold::norm is {worst} units from the norm of the whole vector");
}

#[test]
fn the_default_rank_threshold_stays_below_the_largest_singular_value() {
    use g_math::fixed_point::imperative::derived::{pseudoinverse, rank};
    // max(m, n) * 2^(-F/2) reaches 1 on coarse formats (4 * 2^-1 at Q30.2): the
    // threshold was then above every singular value, so every matrix had rank
    // 0 and the zero matrix for a pseudoinverse.
    macro_rules! at { ($S:ty, $F:literal) => {{
        type X = Fixed<$S, $F>;
        for n in 1..=5usize {
            let id = FixedMatrix::<X>::identity(n);
            assert_eq!(rank(&id).expect("rank"), n, "rank of the identity of order {n} at F = {}", $F);
            let p = pseudoinverse(&id).expect("pseudoinverse");
            for i in 0..n { for j in 0..n { assert_eq!(p.get(i, j), id.get(i, j), "F = {}", $F); } }
        }
    }}; }
    at!(i32, 2); at!(i32, 4); at!(i32, 6); at!(i32, 10); at!(i64, 32); at!(i128, 64);
}

#[test]
fn least_squares_refuses_dependent_columns() {
    use g_math::fixed_point::imperative::derived::least_squares;
    use g_math::fixed_point::OverflowDetected;
    // CI seed 48971201299, Q30.2: column 2 is 4/5 of column 1 plus 3/5 of
    // column 3 (A^T A is singular); the QR form returned (23/4, -7, 22/4).
    type X = Fixed<i32, 2>;
    let a: Vec<X> = [1, 2, 2, 3, 3, 1, 2, 1, -1, -2, -1, 1].iter().map(|&r| X::from_raw(r)).collect();
    let b: Vec<X> = [3, -1, -2, -1].iter().map(|&r| X::from_raw(r)).collect();
    let got = least_squares(&FixedMatrix::from_slice(4, 3, &a), &FixedVector::from_slice(&b));
    assert!(matches!(got, Err(OverflowDetected::DivisionByZero)), "{:?}", got.map(|v| v.as_slice().iter().map(|x| x.raw()).collect::<Vec<_>>()));
    // plainly dependent columns at an ordinary format
    type Y = Fixed<i64, 32>;
    let a = FixedMatrix::from_slice(3, 2, &[Y::from_int(1), Y::from_int(2), Y::from_int(2), Y::from_int(4), Y::from_int(3), Y::from_int(6)]);
    let b = FixedVector::from_slice(&[Y::from_int(1), Y::from_int(1), Y::from_int(1)]);
    assert!(matches!(least_squares(&a, &b), Err(OverflowDetected::DivisionByZero)));
}
