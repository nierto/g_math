//! Validation tests for fused transcendental paths.
//!
//! Tests:
//! 1. evaluate_sincos() — fused sin+cos with single range reduction
//! 2. Identity short-circuits: exp(ln(x)) = x, ln(exp(x)) = x
//!
//! Reference values from mpmath at 50+ decimal digits.


macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            type FixedPoint = Fixed<$S, $F>;
            #[allow(dead_code)]
            const FRAC_BITS: u32 = $F;
            type StackValue<T = FixedPoint> = g_math::canonical::StackValue<T>;
            #[allow(dead_code)]
            const BITS: u32 = <$S as g_math::fixed_point::WideInt>::BITS;
            use g_math::fixed_point::Fixed;
            use g_math::canonical::{gmath, evaluate, evaluate_sincos};

            fn fp(s: &str) -> FixedPoint {
                if s.starts_with('-') { -FixedPoint::from_str(&s[1..]) }
                else { FixedPoint::from_str(s) }
            }

            /// Convert StackValue to FixedPoint, handling any domain.
            fn sv_to_fp(sv: &StackValue) -> FixedPoint {
                match sv {
                    StackValue::Error(e) => panic!("sv_to_fp: error value {:?}", e),
                    _ => {
                        // Binary-materializable values: take the stored raw directly. The
                        // Display string carries only as many digits as the split
                        // resolves (2 at F = 8), so re-parsing it adds up to
                        // ~1.3 units of error of its own.
                        if let Some(raw) = sv.as_binary_storage() {
                            return FixedPoint::from_raw(raw);
                        }
                        // Other domains: parse the formatted output as FixedPoint
                        let s = format!("{}", sv);
                        fp(&s)
                    }
                }
            }

            fn tight() -> FixedPoint {
                if BITS == 32 { fp("0.01") } else if BITS == 64 { fp("0.0001") } else { fp("0.000000001") }
            }

            /// `k` storage units (k * 2^-FRAC_BITS) for the suite's split.
            fn ulps(k: i32) -> FixedPoint {
                let mut u = FixedPoint::one();
                for _ in 0..FRAC_BITS { u = u / FixedPoint::from_int(2); }
                u * FixedPoint::from_int(k)
            }
            /// `t`, raised to `k` storage units where the split cannot resolve it.
            fn at_least(t: FixedPoint, k: i32) -> FixedPoint { if ulps(k) > t { ulps(k) } else { t } }

            fn assert_fp(got: FixedPoint, exp: FixedPoint, tol: FixedPoint, name: &str) {
                let d = (got - exp).abs();
                assert!(d < tol, "{}: got {}, expected {}, diff={} ({} raw units)", name, got, exp, d, d.raw());
            }

            /// The imperative fused pairs against the single functions (which the
            /// sampled gate holds to the nearest value): bit for bit, on words of
            /// every size, around zero and around the multiples of pi / 2.
            #[test]
            fn imperative_pairs_equal_the_single_functions() {
                use g_math::fixed_point::WideInt;
                type S = <FixedPoint as g_math::fixed_point::FixedNum>::Storage;
                let mut seed = 0x1357_9BDF_0246_8ACEu64 ^ ((FRAC_BITS as u64) << 24) ^ BITS as u64;
                let mut next = move || { seed ^= seed >> 12; seed ^= seed << 25; seed ^= seed >> 27; seed.wrapping_mul(0x2545_F491_4F6C_DD1D) };
                let one = <S as WideInt>::one();
                let mut word = |bits: u32| -> S {
                    let mut w = one;
                    for _ in 1..bits { w = w.shl_bits(1); if next() & 1 == 1 { w = w + one; } }
                    w
                };
                let half_pi = FixedPoint::from_str("1.5707963267948966192313216916397514420985846996875529104874722961");
                let (mut trig, mut hyp, mut differ) = (0u32, 0u32, Vec::new());
                for i in 0..6000u32 {
                    let bits = 1 + (i * 7919 % (BITS - 1));
                    let mut x = FixedPoint::from_raw(word(bits));
                    if i % 5 == 0 {
                        // a few units from a multiple of pi / 2 (where one of the pair is near zero)
                        let k = (i / 5 % 9) as i32;
                        if let (Ok(m), Ok(kk)) = (FixedPoint::try_from_int(k), FixedPoint::try_from_int(1)) {
                            if let Ok(base) = half_pi.try_mul(m) { x = base + FixedPoint::from_raw(word(1 + i % 6)) - kk + kk; }
                        }
                    }
                    for x in [x, -x] {
                        match (x.try_sincos(), x.try_sin(), x.try_cos()) {
                            (Ok((s, c)), Ok(s1), Ok(c1)) => { trig += 1; if (s.raw(), c.raw()) != (s1.raw(), c1.raw()) { differ.push(format!("sincos raw {:?}: pair ({:?}, {:?}), single ({:?}, {:?})", x.raw(), s.raw(), c.raw(), s1.raw(), c1.raw())); } }
                            (Err(_), a, b) => { if a.is_ok() && b.is_ok() { differ.push(format!("sincos raw {:?}: pair refuses, singles return", x.raw())); } }
                            (Ok(_), a, b) => differ.push(format!("sincos raw {:?}: pair returns, single refuses ({} {})", x.raw(), a.is_ok(), b.is_ok())),
                        }
                        match (x.try_sinhcosh(), x.try_sinh(), x.try_cosh()) {
                            (Ok((s, c)), Ok(s1), Ok(c1)) => { hyp += 1; if (s.raw(), c.raw()) != (s1.raw(), c1.raw()) { differ.push(format!("sinhcosh raw {:?}: pair ({:?}, {:?}), single ({:?}, {:?})", x.raw(), s.raw(), c.raw(), s1.raw(), c1.raw())); } }
                            (Err(_), a, b) => { if a.is_ok() && b.is_ok() { differ.push(format!("sinhcosh raw {:?}: pair refuses, singles return", x.raw())); } }
                            (Ok(_), a, b) => differ.push(format!("sinhcosh raw {:?}: pair returns, single refuses ({} {})", x.raw(), a.is_ok(), b.is_ok())),
                        }
                    }
                }
                assert!(differ.is_empty(), "{} differ (of {trig} trig, {hyp} hyperbolic): {:#?}", differ.len(), &differ[..differ.len().min(8)]);
                assert!(trig > 10_000 && hyp > 500, "{trig} trig and {hyp} hyperbolic pairs compared");
            }

            /// The pair evaluators against the separate functions, which the
            /// sampled gates hold to the nearest value: every pair must be those two
            /// results bit for bit, in the default mode and in an explicit one.
            #[test]
            fn pairs_equal_the_separate_functions() {
                use g_math::canonical::{evaluate_in, evaluate_sincos_in, evaluate_sinhcosh, evaluate_sinhcosh_in, gmath_parse, gmath_parse_in, ComputeMode, GmathMode, OutputMode};
                let mode = GmathMode { compute: ComputeMode::Binary, output: OutputMode::Binary };
                let raw = |v: &StackValue| sv_to_fp(v).raw();
                let (mut pairs, mut differ) = (0u32, Vec::new());
                for i in -37i32..=37 {
                    // i / 37 to nine digits: arguments in (-1, 1), nothing special about them
                    let n = (i.unsigned_abs() as u64 * 1_000_000_000) / 37;
                    let text = format!("{}0.{:09}", if i < 0 { "-" } else { "" }, n);
                    let x = gmath_parse::<FixedPoint>(&text).expect("literal");
                    let (s, c) = evaluate_sincos(&x).expect("sincos");
                    let want = (raw(&evaluate(&x.clone().sin()).expect("sin")), raw(&evaluate(&x.clone().cos()).expect("cos")));
                    if (raw(&s), raw(&c)) != want { differ.push(format!("sincos({text})")); }
                    let xm = gmath_parse_in::<FixedPoint>(&text, mode).expect("literal");
                    let (s, c) = evaluate_sincos_in(&xm, mode).expect("sincos_in");
                    let want = (raw(&evaluate_in(&xm.clone().sin(), mode).expect("sin")), raw(&evaluate_in(&xm.clone().cos(), mode).expect("cos")));
                    if (raw(&s), raw(&c)) != want { differ.push(format!("sincos_in({text})")); }
                    if BITS - FRAC_BITS >= 3 {
                        let (s, c) = evaluate_sinhcosh(&x).expect("sinhcosh");
                        let want = (raw(&evaluate(&x.clone().sinh()).expect("sinh")), raw(&evaluate(&x.clone().cosh()).expect("cosh")));
                        if (raw(&s), raw(&c)) != want { differ.push(format!("sinhcosh({text}): pair {:?}, separate {:?}", (raw(&s), raw(&c)), want)); }
                        let (s, c) = evaluate_sinhcosh_in(&xm, mode).expect("sinhcosh_in");
                        let want = (raw(&evaluate_in(&xm.clone().sinh(), mode).expect("sinh")), raw(&evaluate_in(&xm.clone().cosh(), mode).expect("cosh")));
                        if (raw(&s), raw(&c)) != want { differ.push(format!("sinhcosh_in({text})")); }
                    }
                    pairs += 1;
                }
                assert!(differ.is_empty(), "{} of {} arguments differ: {:?}", differ.len(), pairs, &differ[..differ.len().min(6)]);
            }

            // ============================================================================
            // evaluate_sincos — fused sin+cos
            // ============================================================================

            #[test]
            fn test_sincos_zero() {
                let (sin_val, cos_val) = evaluate_sincos(&gmath::<FixedPoint>("0")).unwrap();
                let sin_fp = sv_to_fp(&sin_val);
                let cos_fp = sv_to_fp(&cos_val);
                assert_fp(sin_fp, fp("0"), tight(), "sin(0)");
                assert_fp(cos_fp, fp("1"), tight(), "cos(0)");
            }

            #[test]
            fn test_sincos_half() {
                // mpmath: sin(0.5) = 0.47942553860420300027328793521557138808...
                // mpmath: cos(0.5) = 0.87758256189037271611726095893830865404...
                let (sin_val, cos_val) = evaluate_sincos(&gmath::<FixedPoint>("0.5")).unwrap();
                let sin_fp = sv_to_fp(&sin_val);
                let cos_fp = sv_to_fp(&cos_val);
                assert_fp(sin_fp, fp("0.479425538604203"), tight(), "sin(0.5)");
                assert_fp(cos_fp, fp("0.877582561890372"), tight(), "cos(0.5)");
            }

            #[test]
            fn test_sincos_one() {
                // mpmath: sin(1) = 0.84147098480789650665250232163029899962...
                // mpmath: cos(1) = 0.54030230586813971740093660744297660373...
                let (sin_val, cos_val) = evaluate_sincos(&gmath::<FixedPoint>("1")).unwrap();
                let sin_fp = sv_to_fp(&sin_val);
                let cos_fp = sv_to_fp(&cos_val);
                assert_fp(sin_fp, fp("0.841470984807896"), tight(), "sin(1)");
                assert_fp(cos_fp, fp("0.540302305868139"), tight(), "cos(1)");
            }

            #[test]
            fn test_sincos_negative() {
                // sin(-x) = -sin(x), cos(-x) = cos(x)
                let (sin_pos, cos_pos) = evaluate_sincos(&gmath::<FixedPoint>("1")).unwrap();
                let (sin_neg, cos_neg) = evaluate_sincos(&(-gmath::<FixedPoint>("1"))).unwrap();
                let sin_pos_fp = sv_to_fp(&sin_pos);
                let cos_pos_fp = sv_to_fp(&cos_pos);
                let sin_neg_fp = sv_to_fp(&sin_neg);
                let cos_neg_fp = sv_to_fp(&cos_neg);
                assert_fp(sin_neg_fp, -sin_pos_fp, tight(), "sin(-x) = -sin(x)");
                assert_fp(cos_neg_fp, cos_pos_fp, tight(), "cos(-x) = cos(x)");
            }

            #[test]
            fn test_sincos_pythagorean_identity() {
                // sin²(x) + cos²(x) = 1 for various x values
                for x_str in &["0.5", "1", "1.5", "2", "3", "0.1", "0.01"] {
                    let (sin_val, cos_val) = evaluate_sincos(&gmath::<FixedPoint>(x_str)).unwrap();
                    let sin_fp = sv_to_fp(&sin_val);
                    let cos_fp = sv_to_fp(&cos_val);
                    let sum_sq = sin_fp * sin_fp + cos_fp * cos_fp;
                    assert_fp(sum_sq, fp("1"), tight(), &format!("sin²({x_str}) + cos²({x_str}) = 1"));
                }
            }

            #[test]
            fn test_sincos_matches_separate_sin_cos() {
                // Fused sincos should produce identical results to separate sin() and cos()
                for x_str in &["0.5", "1.5", "2.718", "0.001"] {
                    let (sin_fused, cos_fused) = evaluate_sincos(&gmath::<FixedPoint>(x_str)).unwrap();
                    let sin_separate = evaluate(&gmath::<FixedPoint>(x_str).sin()).unwrap();
                    let cos_separate = evaluate(&gmath::<FixedPoint>(x_str).cos()).unwrap();

                    let sf = sv_to_fp(&sin_fused);
                    let cf = sv_to_fp(&cos_fused);
                    let ss = sv_to_fp(&sin_separate);
                    let cs = sv_to_fp(&cos_separate);

                    assert_fp(sf, ss, tight(), &format!("sincos vs sin({x_str})"));
                    assert_fp(cf, cs, tight(), &format!("sincos vs cos({x_str})"));
                }
            }

            #[test]
            fn test_sincos_large_angle() {
                // Large angle: range reduction should handle this
                let (sin_val, cos_val) = evaluate_sincos(&gmath::<FixedPoint>("100")).unwrap();
                let sin_fp = sv_to_fp(&sin_val);
                let cos_fp = sv_to_fp(&cos_val);
                // Pythagorean identity should still hold
                let sum_sq = sin_fp * sin_fp + cos_fp * cos_fp;
                assert_fp(sum_sq, fp("1"), tight(), "sin²(100) + cos²(100) = 1");
            }

            #[test]
            fn test_sincos_with_expression() {
                // evaluate_sincos of a compound expression: sin(1+2), cos(1+2)
                let expr = gmath::<FixedPoint>("1") + gmath::<FixedPoint>("2");
                let (sin_val, cos_val) = evaluate_sincos(&expr).unwrap();
                let sin3 = evaluate(&gmath::<FixedPoint>("3").sin()).unwrap();
                let cos3 = evaluate(&gmath::<FixedPoint>("3").cos()).unwrap();
                assert_fp(sv_to_fp(&sin_val), sv_to_fp(&sin3), tight(), "sincos(1+2) vs sin(3)");
                assert_fp(sv_to_fp(&cos_val), sv_to_fp(&cos3), tight(), "sincos(1+2) vs cos(3)");
            }

            // ============================================================================
            // Identity short-circuits
            // ============================================================================

            #[test]
            fn test_exp_ln_identity() {
                // exp(ln(x)) = x for positive x
                for x_str in &["0.5", "1", "2", "3", "10", "0.1", "0.01", "100"] {
                    let expr = gmath::<FixedPoint>(x_str).ln().exp();
                    let result = evaluate(&expr).unwrap();
                    let expected = evaluate(&gmath::<FixedPoint>(x_str)).unwrap();
                    let r = sv_to_fp(&result);
                    let e = sv_to_fp(&expected);
                    assert_fp(r, e, tight(), &format!("exp(ln({x_str})) = {x_str}"));
                }
            }

            #[test]
            fn test_ln_exp_identity() {
                // ln(exp(x)) = x
                for x_str in &["0.5", "1", "2", "3", "0.1", "0.01", "-1", "-2"] {
                    let expr = gmath::<FixedPoint>(x_str).exp().ln();
                    let result = evaluate(&expr).unwrap();
                    let expected = evaluate(&gmath::<FixedPoint>(x_str)).unwrap();
                    let r = sv_to_fp(&result);
                    let e = sv_to_fp(&expected);
                    assert_fp(r, e, tight(), &format!("ln(exp({x_str})) = {x_str}"));
                }
            }

            #[test]
            fn test_exp_ln_preserves_chain() {
                // exp(ln(x)) + 1 — the short-circuit should work inside larger expressions
                let expr = gmath::<FixedPoint>("2").ln().exp() + gmath::<FixedPoint>("1");
                let result = evaluate(&expr).unwrap();
                let expected = evaluate(&(gmath::<FixedPoint>("2") + gmath::<FixedPoint>("1"))).unwrap();
                let r = sv_to_fp(&result);
                let e = sv_to_fp(&expected);
                assert_fp(r, e, tight(), "exp(ln(2)) + 1 = 3");
            }

            #[test]
            fn test_identity_does_not_fire_on_different_inner() {
                // exp(ln(x) + y) should NOT short-circuit to x
                // This should compute normally: exp(ln(2) + ln(3)) = exp(ln(6)) = 6
                let expr = (gmath::<FixedPoint>("2").ln() + gmath::<FixedPoint>("3").ln()).exp();
                let result = evaluate(&expr).unwrap();
                let r = sv_to_fp(&result);
                // exp(ln(2) + ln(3)) = exp(ln(6)) = 6
                // 0.001 is 0 raw at F = 8: at least 1 unit (exact) there
                assert_fp(r, fp("6"), at_least(fp("0.001"), 1), "exp(ln(2)+ln(3)) = 6");
            }
        }
    };
}

for_each_format!(suite);
