//! Validation of general fractional splits on 64-bit storage (`Fixed<i64, F>`,
//! `2 <= F <= 62`), including Q44.20 (`Fixed<i64, 20>`) and Q24.40 (`Fixed<i64, 40>`).
//! Checks all 17 transcendentals at 0 ULP against 160-digit mpmath references,
//! arithmetic, fused ops, intervals, predicates, canonical FASC chains,
//! serialization, and cross-format conversions.

// These tests still drive the ambient routing mode (set_gmath_mode), which is
// deprecated since 0.7.9 and supported until 0.8.0.
#![allow(deprecated)]

#[path = "data/i64_splits_refs.rs"]
mod refs;

use g_math::canonical::{evaluate, gmath, reset_gmath_mode, set_gmath_mode};
use g_math::fixed_point::imperative::fused::{
    dot, quadratic_form, rms_norm, silu_slice, softcap_slice, softmax,
};
use g_math::fixed_point::imperative::predicates::{orient2d, Sign};
use g_math::fixed_point::imperative::OverflowDetected;
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, Interval, Q64_64};

macro_rules! check_i64_split {
    ($mod_name:ident, $F:literal, $refs:ident) => {
        mod $mod_name {
            use super::*;
            type Fmt = Fixed<i64, $F>;

            #[test]
            fn all_17_transcendentals_match_mpmath_0_ulp() {
                for &(op, xr, yr, want) in refs::$refs {
                    let x = Fmt::from_raw(xr);
                    let y = Fmt::from_raw(yr);
                    let got = match op {
                        "exp" => x.try_exp().unwrap().raw(),
                        "ln" => x.try_ln().unwrap().raw(),
                        "sqrt" => x.try_sqrt().unwrap().raw(),
                        "sin" => x.try_sin().unwrap().raw(),
                        "cos" => x.try_cos().unwrap().raw(),
                        "tan" => x.try_tan().unwrap().raw(),
                        "atan" => x.try_atan().unwrap().raw(),
                        "atan2" => x.try_atan2(y).unwrap().raw(),
                        "asin" => x.try_asin().unwrap().raw(),
                        "acos" => x.try_acos().unwrap().raw(),
                        "sinh" => x.try_sinh().unwrap().raw(),
                        "cosh" => x.try_cosh().unwrap().raw(),
                        "tanh" => x.try_tanh().unwrap().raw(),
                        "asinh" => x.try_asinh().unwrap().raw(),
                        "acosh" => x.try_acosh().unwrap().raw(),
                        "atanh" => x.try_atanh().unwrap().raw(),
                        "pow" => x.try_pow(y).unwrap().raw(),
                        _ => panic!("unknown op {op}"),
                    };
                    assert_eq!(got, want, "Fixed<i64, {}> {op}({xr}, {yr}): got {got}, want {want}", $F);
                }
            }

            #[test]
            fn arithmetic_fused_intervals_predicates_and_serialization() {
                let a = Fmt::from_str("1.5");
                let b = Fmt::from_str("2.25");
                assert_eq!(a + b, Fmt::from_str("3.75"));
                assert_eq!(b - a, Fmt::from_str("0.75"));
                assert_eq!(a * b, Fmt::from_str("3.375"));
                assert_eq!(b / a, Fmt::from_str("1.5"));
                assert_eq!(a.try_div(Fmt::ZERO), Err(OverflowDetected::DivisionByZero));

                // Roundtrip serialization + cross-format conversion
                let bytes = a.to_bytes();
                assert_eq!(Fmt::from_bytes(&bytes).unwrap(), a);
                let q64 = Q64_64::from_bytes_converting(&bytes).unwrap();
                assert_eq!(q64, Q64_64::from_str("1.5"));
                assert_eq!(q64.convert::<i64, $F>(), a);

                // Fused ops
                let xs = [Fmt::from_str("0.5"), Fmt::from_str("-0.25"), Fmt::from_str("1.0")];
                let ws = [Fmt::one(), Fmt::one(), Fmt::one()];
                let eps = g_math::wide::try_from_str("1e-5", 64).unwrap();
                let normed = rms_norm(&xs, &ws, eps).unwrap();
                assert_eq!(normed.len(), 3);
                let probs = softmax(&xs).unwrap();
                assert_eq!(probs.len(), 3);
                assert_eq!(dot(&xs, &xs), Fmt::from_str("1.3125"));
                let _ = silu_slice(&xs);
                let _ = softcap_slice(&xs, Fmt::from_int(2));
                let v = FixedVector::from_slice(&[Fmt::one(), Fmt::from_str("2.0")]);
                let m = FixedMatrix::identity(2);
                assert_eq!(quadratic_form(&v, &m), Fmt::from_int(5));

                // Certified interval & exact predicate
                let iv = Interval::point(Fmt::from_str("2.0")).try_sqrt().unwrap();
                let s = Fmt::from_str("2.0").sqrt();
                assert!(iv.lo() <= s && s <= iv.hi());
                assert_eq!(
                    orient2d([Fmt::ZERO, Fmt::ZERO], [Fmt::one(), Fmt::ZERO], [Fmt::ZERO, Fmt::one()]),
                    Sign::Positive
                );

                // Canonical FASC evaluation in binary mode
                set_gmath_mode("binary:binary").unwrap();
                let c = evaluate::<Fmt>(&(gmath("1.5") + gmath("2.25"))).unwrap();
                reset_gmath_mode();
                assert_eq!(c.to_string(), Fmt::from_str("3.75").to_string());
            }
        }
    };
}

check_i64_split!(split_f16, 16, REFS_F16);
check_i64_split!(split_f20, 20, REFS_F20);
check_i64_split!(split_f32, 32, REFS_F32);
check_i64_split!(split_f40, 40, REFS_F40);
check_i64_split!(split_f48, 48, REFS_F48);
check_i64_split!(split_f56, 56, REFS_F56);

#[test]
fn edge_i64_splits_f2_and_f62() {
    type Q62_2 = Fixed<i64, 2>;
    type Q2_62 = Fixed<i64, 62>;

    let big = Q62_2::from_str("1000000000000.25");
    assert_eq!(big + Q62_2::from_str("0.5"), Q62_2::from_str("1000000000000.75"));
    assert_eq!(big.to_bytes(), Q62_2::from_bytes(&big.to_bytes()).unwrap().to_bytes());

    let fine = Q2_62::from_str("0.5");
    assert_eq!(fine * fine, Q2_62::from_str("0.25"));
    // 2.0 overflows Q2.62 (max is 2 - 2^-62)
    assert_eq!(Q2_62::try_from_int(2), Err(OverflowDetected::TierOverflow));
    assert_eq!(Q2_62::try_from_int(-2).unwrap().raw(), i64::MIN);
}

#[test]
fn gdn_q20_q40_recurrence_workflow() {
    // Concrete end-to-end check of the Q44.20 + Q24.40 recurrence format pair
    type Q20 = Fixed<i64, 20>;
    type Q40 = Fixed<i64, 40>;
    type Q22_10 = Fixed<i32, 10>;

    let act = Q22_10::from_str("1.75");
    let decay = Q20::from_str("0.875");
    let state = Q40::from_str("0.25");
    let decayed = state * decay.convert::<i64, 40>();
    let updated = decayed + (act.convert::<i64, 40>() * Q40::from_str("0.125"));
    // Exact: 0.25 * 0.875 + 1.75 * 0.125 = 0.21875 + 0.21875 = 0.4375
    assert_eq!(updated, Q40::from_str("0.4375"));
    assert_eq!(updated.convert::<i32, 10>(), Q22_10::from_str("0.4375"));
}
