//! ULP measurement for L1D matrix functions and L3A manifold operations.


macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            type FixedPoint = Fixed<$S, $F>;
            type FixedVector<T = FixedPoint> = g_math::fixed_point::FixedVector<T>;
            type FixedMatrix<T = FixedPoint> = g_math::fixed_point::FixedMatrix<T>;
            #[allow(dead_code)]
            const BITS: u32 = <$S as g_math::fixed_point::WideInt>::BITS;
            #[allow(dead_code)]
            const FRAC_BITS: u32 = $F;
            use g_math::fixed_point::{Fixed};
            use g_math::fixed_point::imperative::matrix_functions::*;
            use g_math::fixed_point::imperative::manifold::*;

            fn fp(s: &str) -> FixedPoint {
                if s.starts_with('-') { -FixedPoint::from_str(&s[1..]) }
                else { FixedPoint::from_str(s) }
            }

            /// `|d| / 2^-F` as an integer, for any word (saturating above 128 bits).
            fn raw_units(d: FixedPoint) -> u128 {
                // the raw magnitude read bit by bit (saturating above 128 bits)
                let r = d.raw();
                let m = if <$S as g_math::fixed_point::WideInt>::is_negative(r) { -r } else { r };
                let n = <$S as g_math::fixed_point::WideInt>::bit_length(m);
                if n > 128 { return u128::MAX; }
                let mut acc = 0u128;
                for i in 0..n { if <$S as g_math::fixed_point::WideInt>::bit(m, i) { acc |= 1u128 << i; } }
                acc
            }
            fn ulp_diff(a: FixedPoint, b: FixedPoint) -> u64 {
                raw_units((a - b).abs()).min(u64::MAX as u128) as u64
            }

            fn report(name: &str, got: FixedPoint, reference: FixedPoint) -> u64 {
                let ulp = ulp_diff(got, reference);
                println!("  {:<45} {:>8} ULP", name, ulp);
                ulp
            }

            #[test]
            fn test_l1d_l3a_ulp_report() {
                println!("\n╔══════════════════════════════════════════════════════════════╗");
                println!("║    L1D/L3A ULP MEASUREMENT (vs mpmath 78-digit)            ║");
                println!("╚══════════════════════════════════════════════════════════════╝\n");

                let mut max_ulp = 0u64;

                // ── Matrix Exp: rotation matrix ──
                println!("── matrix_exp: [[0,1],[-1,0]] → rotation ──");
                {
                    let a = FixedMatrix::from_slice(2, 2, &[fp("0"), fp("1"), fp("-1"), fp("0")]);
                    let r = matrix_exp(&a).unwrap();
                    max_ulp = max_ulp.max(report("exp_rot[0][0] = cos(1)", r.get(0, 0), fp("0.540302305868139717400936607442976603732310420617922227670097255381100394774472")));
                    max_ulp = max_ulp.max(report("exp_rot[0][1] = sin(1)", r.get(0, 1), fp("0.841470984807896506652502321630298999622563060798371065672751709991910404391240")));
                    max_ulp = max_ulp.max(report("exp_rot[1][0] = -sin(1)", r.get(1, 0), fp("-0.841470984807896506652502321630298999622563060798371065672751709991910404391240")));
                    max_ulp = max_ulp.max(report("exp_rot[1][1] = cos(1)", r.get(1, 1), fp("0.540302305868139717400936607442976603732310420617922227670097255381100394774472")));
                }
                println!();

                // ── Matrix Exp: diagonal ──
                println!("── matrix_exp: [[1,0],[0,2]] → diag(e, e²) ──");
                {
                    let a = FixedMatrix::from_slice(2, 2, &[fp("1"), fp("0"), fp("0"), fp("2")]);
                    let r = matrix_exp(&a).unwrap();
                    max_ulp = max_ulp.max(report("exp_diag[0][0] = e", r.get(0, 0), fp("2.71828182845904523536028747135266249775724709369995957496696762772407663035355")));
                    max_ulp = max_ulp.max(report("exp_diag[1][1] = e²", r.get(1, 1), fp("7.38905609893065022723042746057500781318031557055184732408712782252257379607906")));
                    max_ulp = max_ulp.max(report("exp_diag[0][1] = 0", r.get(0, 1), fp("0")));
                }
                println!();

                // ── Matrix Sqrt ──
                println!("── matrix_sqrt: [[2,1],[1,2]] ──");
                {
                    let a = FixedMatrix::from_slice(2, 2, &[fp("2"), fp("1"), fp("1"), fp("2")]);
                    let s = matrix_sqrt(&a).unwrap();
                    max_ulp = max_ulp.max(report("sqrt[0][0]", s.get(0, 0), fp("1.36602540378443864676372317075293618347140262690519031402790348972596650845440")));
                    max_ulp = max_ulp.max(report("sqrt[0][1]", s.get(0, 1), fp("0.366025403784438646763723170752936183471402626905190314027903489725966508454400")));
                    max_ulp = max_ulp.max(report("sqrt[1][0]", s.get(1, 0), fp("0.366025403784438646763723170752936183471402626905190314027903489725966508454400")));
                    // Reconstruction: S² should equal A
                    let s_sq = &s * &s;
                    for r in 0..2 {
                        for c in 0..2 {
                            max_ulp = max_ulp.max(report(
                                &format!("sqrt²[{}][{}] vs A", r, c),
                                s_sq.get(r, c), a.get(r, c)));
                        }
                    }
                }
                println!();

                // ── Sphere distance ──
                println!("── Sphere S² distance ──");
                {
                    let s = Sphere { dim: 2 };
                    let p = FixedVector::from_slice(&[fp("1"), fp("0"), fp("0")]);
                    let q = FixedVector::from_slice(&[fp("0"), fp("1"), fp("0")]);
                    let d = s.distance(&p, &q).unwrap();
                    max_ulp = max_ulp.max(report("d([1,0,0],[0,1,0]) = π/2", d, fp("1.57079632679489661923132169163975144209858469968755291048747229615390820314310")));

                    let d_same = s.distance(&p, &p).unwrap();
                    max_ulp = max_ulp.max(report("d(p, p) = 0", d_same, fp("0")));
                }
                println!();

                // ── Hyperbolic distance ──
                println!("── Hyperbolic H¹ distance ──");
                {
                    let h = HyperbolicSpace { dim: 1 };
                    let p = FixedVector::from_slice(&[fp("1"), fp("0")]);
                    let q = FixedVector::from_slice(&[fp("1.54308063481524377847790562075706168260152911236586370473740221471076906304922"), fp("1.17520119364380145688238185059560081515571798133409587022956541301330756730432")]);
                    let d = h.distance(&p, &q).unwrap();
                    max_ulp = max_ulp.max(report("d(origin, cosh1/sinh1) = 1", d, fp("1")));
                }
                println!();

                // ── Exp/Log roundtrip ──
                println!("── exp(log(A)) = A roundtrip ──");
                {
                    let a = FixedMatrix::from_slice(2, 2, &[fp("2"), fp("1"), fp("1"), fp("2")]);
                    let log_a = matrix_log(&a).unwrap();
                    let exp_log_a = matrix_exp(&log_a).unwrap();
                    for r in 0..2 {
                        for c in 0..2 {
                            max_ulp = max_ulp.max(report(
                                &format!("exp(log(A))[{}][{}]", r, c),
                                exp_log_a.get(r, c), a.get(r, c)));
                        }
                    }
                }
                println!();

                println!("╔══════════════════════════════════════════════════════════════╗");
                println!("║  MAX ULP ACROSS ALL L1D/L3A: {:>8}                      ║", max_ulp);
                // References are mpmath values at 78 digits, enough for every
                // format. Measured 2026-12-09: 1 unit at most at each of the six
                // formats (the squared root and the exp-log round trip).
                assert!(max_ulp <= 2, "largest difference {max_ulp} units");
                println!("╚══════════════════════════════════════════════════════════════╝");
            }
        }
    };
}

for_each_format!(suite);
