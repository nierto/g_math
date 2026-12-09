//! Gate for `fused::softcap*` and `fused::softcapped_swiglu*`: every result
//! is the exact value rounded once to storage (nearest, ties toward
//! +infinity), at every format.
//!
//! References: `scripts/generate_softcap_refs.py` (mpmath, 150 digits),
//! parsed at the build's format by the exact decimal parser, which rounds
//! them once; so the expected word is the correctly rounded value and the
//! gate asks for equality, not a tolerance. Every form (scalar, slice, in
//! place, interleaved, `_into`, wide inputs at 2F fraction bits) is checked.
//! The exhaustive check of the 32-bit first stage against the exact stage is
//! in the library's unit tests (`imperative::softcap`). Integer arithmetic only.

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            type FixedPoint = Fixed<$S, $F>;
            use g_math::fixed_point::imperative::fused::{
                softcap, softcap_in_place, softcap_slice, softcap_wide_slice, softcapped_swiglu, softcapped_swiglu_interleaved,
                softcapped_swiglu_interleaved_into, softcapped_swiglu_interleaved_wide, softcapped_swiglu_interleaved_wide_into,
                sigmoid_mul_wide_into, sigmoid_mul_wide_slice, softcap_top_k,
                silu_slice, silu_into, silu_in_place, silu_wide_slice, silu_wide_into,
                sigmoid_mul_exact_slice, sigmoid_mul_exact_into, sigmoid_mul_exact_in_place,
                softmax, softmax_mix_flat_values, softmax_mix_flat_values_into,
            };
            use g_math::fixed_point::{Fixed, Storage, WideInt};

            #[allow(dead_code)]
            mod refs {
                include!("data/softcap_refs.rs");
                include!("data/silu_exact_refs.rs");
            }

            type W = <$S as Storage>::Compute;

            fn fp(s: &str) -> FixedPoint {
                FixedPoint::from_str(s)
            }

            /// Every value of a reference row in range at this format (the
            /// narrow-range splits hold only part of the table).
            fn fits(vals: &[&str]) -> bool {
                vals.iter().all(|v| FixedPoint::try_from_str(v).is_ok())
            }

            /// The references are multiples of 2^-8 (2^-16 for the wide
            /// inputs): exact from 8 fraction bits up. Below that (the edge
            /// splits) the suite compiles and does nothing.
            const EXACT: bool = $F >= 8;

            /// Whether `k / 65536` lies within the storage range (the wide
            /// forms take any compute-word input; the references stay in range).
            fn wide_fits(k: i64) -> bool {
                FixedPoint::try_from_int(((k.unsigned_abs() >> 16) + 1) as i32).is_ok()
            }

            /// `k / 65536` as a raw at 2F fraction bits (exact: 2F >= 16).
            fn wide(k: i64) -> W {
                W::from_i128(k as i128).shl_bits((2 * $F as u32).saturating_sub(16))
            }

            #[test]
            fn softcap_is_correctly_rounded() {
                if !EXACT {
                    return;
                }
                let mut n = 0;
                for &(x, c, want) in refs::SOFTCAP.iter().filter(|r| fits(&[r.0, r.1, r.2])) {
                    let (x, c, want) = (fp(x), fp(c), fp(want));
                    assert_eq!(softcap(x, c), want, "softcap({x}, {c})");
                    n += 1;
                }
                // the slice and in-place forms per cap
                for cap in ["30", "4", "25", "-7", "0.75", "100"] {
                    let rows: Vec<_> = refs::SOFTCAP.iter().filter(|r| r.1 == cap && fits(&[r.0, r.1, r.2])).collect();
                    if rows.is_empty() {
                        continue;
                    }
                    let xs: Vec<FixedPoint> = rows.iter().map(|r| fp(r.0)).collect();
                    let want: Vec<FixedPoint> = rows.iter().map(|r| fp(r.2)).collect();
                    assert_eq!(softcap_slice(&xs, fp(cap)), want, "softcap_slice cap {cap}");
                    let mut ys = xs.clone();
                    softcap_in_place(&mut ys, fp(cap));
                    assert_eq!(ys, want, "softcap_in_place cap {cap}");
                }
                println!("softcap: {n} values equal the correctly rounded references");
                assert!(n > 0);
            }

            #[test]
            fn softcap_wide_is_correctly_rounded() {
                if !EXACT {
                    return;
                }
                let mut n = 0;
                for &(k, c, want) in refs::SOFTCAP_WIDE.iter().filter(|r| fits(&[r.1, r.2]) && wide_fits(r.0)) {
                    n += 1;
                    assert_eq!(softcap_wide_slice::<$S, $F>(&[wide(k)], fp(c)), vec![fp(want)], "softcap_wide({k}/65536, {c})");
                }
                if fits(&["30", "120"]) {
                    let xs: Vec<W> = refs::SOFTCAP_WIDE.iter().filter(|r| r.1 == "30").map(|r| wide(r.0)).collect();
                    let want: Vec<FixedPoint> = refs::SOFTCAP_WIDE.iter().filter(|r| r.1 == "30").map(|r| fp(r.2)).collect();
                    assert_eq!(softcap_wide_slice::<$S, $F>(&xs, fp("30")), want);
                }
                println!("softcap wide: {n} values equal");
                assert!(n > 0);
            }

            #[test]
            fn softcapped_swiglu_is_correctly_rounded() {
                if !EXACT {
                    return;
                }
                let mut n = 0;
                for &(g, u, gc, uc, want) in refs::SWIGLU.iter().filter(|r| fits(&[r.0, r.1, r.2, r.3, r.4])) {
                    n += 1;
                    assert_eq!(softcapped_swiglu(fp(g), fp(u), fp(gc), fp(uc)), fp(want), "swiglu({g}, {u}; {gc}, {uc})");
                }
                for (gc, uc) in [("4", "25"), ("-4", "25"), ("0.5", "3"), ("8", "12"), ("0.5", "1.5")] {
                    let rows: Vec<_> = refs::SWIGLU.iter().filter(|r| r.2 == gc && r.3 == uc && fits(&[r.0, r.1, r.2, r.3, r.4])).collect();
                    if rows.is_empty() {
                        continue;
                    }
                    let gate_up: Vec<FixedPoint> = rows.iter().flat_map(|r| [fp(r.0), fp(r.1)]).collect();
                    let want: Vec<FixedPoint> = rows.iter().map(|r| fp(r.4)).collect();
                    assert_eq!(softcapped_swiglu_interleaved(&gate_up, fp(gc), fp(uc)), want, "interleaved {gc} {uc}");
                    let mut out = vec![FixedPoint::ZERO; want.len()];
                    softcapped_swiglu_interleaved_into(&gate_up, fp(gc), fp(uc), &mut out);
                    assert_eq!(out, want, "interleaved_into {gc} {uc}");
                }
                println!("softcapped_swiglu: {n} values equal");
                assert!(n > 0);
            }

            #[test]
            fn softcapped_swiglu_wide_is_correctly_rounded() {
                if !EXACT {
                    return;
                }
                let mut n = 0;
                for (gc, uc) in [("4", "25"), ("-4", "25"), ("0.5", "3"), ("8", "12"), ("0.5", "1.5")] {
                    let rows: Vec<_> = refs::SWIGLU_WIDE.iter().filter(|r| r.2 == gc && r.3 == uc && fits(&[r.2, r.3, r.4]) && wide_fits(r.0) && wide_fits(r.1)).collect();
                    if rows.is_empty() {
                        continue;
                    }
                    n += rows.len();
                    let gate_up: Vec<W> = rows.iter().flat_map(|r| [wide(r.0), wide(r.1)]).collect();
                    let want: Vec<FixedPoint> = rows.iter().map(|r| fp(r.4)).collect();
                    assert_eq!(softcapped_swiglu_interleaved_wide::<$S, $F>(&gate_up, fp(gc), fp(uc)), want, "wide {gc} {uc}");
                    let mut out = vec![FixedPoint::ZERO; want.len()];
                    softcapped_swiglu_interleaved_wide_into::<$S, $F>(&gate_up, fp(gc), fp(uc), &mut out);
                    assert_eq!(out, want, "wide_into {gc} {uc}");
                }
                println!("softcapped_swiglu wide: {n} values equal");
                assert!(n > 0);
            }

            #[test]
            fn sigmoid_mul_wide_is_correctly_rounded() {
                if !EXACT {
                    return;
                }
                // both inputs within the storage range: then they also fit the 2F word
                let rows: Vec<_> = refs::SIGMUL_WIDE.iter().filter(|r| fits(&[r.2]) && wide_fits(r.0) && wide_fits(r.1)).collect();
                let xs: Vec<W> = rows.iter().map(|r| wide(r.0)).collect();
                let gs: Vec<W> = rows.iter().map(|r| wide(r.1)).collect();
                let want: Vec<FixedPoint> = rows.iter().map(|r| fp(r.2)).collect();
                assert_eq!(sigmoid_mul_wide_slice::<$S, $F>(&xs, &gs), want);
                let mut out = vec![FixedPoint::ZERO; want.len()];
                sigmoid_mul_wide_into::<$S, $F>(&xs, &gs, &mut out);
                assert_eq!(out, want);
                println!("sigmoid_mul_wide: {} values equal", rows.len());
                assert!(!rows.is_empty());
            }

            /// softcap_top_k returns what softcapping everything and sorting
            /// (value descending, index ascending) returns, ties at the cutoff included.
            #[test]
            fn softcap_top_k_equals_full_sort() {
                if !EXACT {
                    return;
                }
                let mut s: u64 = 0x70B + $F;
                let mut next = || { s ^= s >> 12; s ^= s << 25; s ^= s >> 27; s.wrapping_mul(0x2545_F491_4F6C_DD1D) };
                // k / 256 built from the raw word (exact for F >= 8, no intermediate value)
                let unit = |k: i64| FixedPoint::from_raw(<$S as WideInt>::from_i128((k as i128) << ($F as u32).saturating_sub(8)));
                let cap = fp("1.5");
                // cuts that fall between two equal softcapped values: the case the
                // tie rule (lower index first) exists for
                let mut tied_cuts = 0usize;
                for trial in 0..20 {
                    let n = [1usize, 7, 40, 300][trial % 4];
                    let lim = if fits(&["30"]) { 30 * 256 } else { 256 };
                    // repeated values and close neighbours make rounding ties
                    let logits: Vec<FixedPoint> = (0..n).map(|_| { let r = next(); unit(((r >> 8) % (2 * lim + 1)) as i64 - lim as i64) }).collect();
                    let full = softcap_slice(&logits, cap);
                    let mut all: Vec<(usize, FixedPoint)> = full.into_iter().enumerate().collect();
                    all.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
                    for k in [0usize, 1, 3, 10, n] {
                        let want: Vec<_> = all.iter().take(k).cloned().collect();
                        assert_eq!(softcap_top_k(&logits, cap, k), want, "n {n} k {k}");
                        if k >= 1 && k < n && all[k - 1].1 == all[k].1 {
                            tied_cuts += 1;
                        }
                    }
                }
                assert!(tied_cuts > 0, "no cut fell on a tie: the tie rule was not exercised");
            }

            #[test]
            fn silu_exact_and_wide_are_correctly_rounded() {
                if !EXACT {
                    return;
                }
                let rows: Vec<_> = refs::SILU_STORAGE.iter().filter(|r| fits(&[r.0, r.1])).collect();
                assert!(!rows.is_empty());
                let xs: Vec<FixedPoint> = rows.iter().map(|r| fp(r.0)).collect();
                let want: Vec<FixedPoint> = rows.iter().map(|r| fp(r.1)).collect();
                assert_eq!(silu_slice(&xs), want, "silu_slice");
                let mut out = vec![FixedPoint::ZERO; want.len()];
                silu_into(&xs, &mut out);
                assert_eq!(out, want, "silu_into");
                let mut ip = xs.clone();
                silu_in_place(&mut ip);
                assert_eq!(ip, want, "silu_in_place");

                let wrows: Vec<_> = refs::SILU_WIDE.iter().filter(|r| fits(&[r.1]) && wide_fits(r.0)).collect();
                assert!(!wrows.is_empty());
                let wxs: Vec<W> = wrows.iter().map(|r| wide(r.0)).collect();
                let wwant: Vec<FixedPoint> = wrows.iter().map(|r| fp(r.1)).collect();
                assert_eq!(silu_wide_slice::<$S, $F>(&wxs), wwant, "silu_wide_slice");
                let mut wout = vec![FixedPoint::ZERO; wwant.len()];
                silu_wide_into::<$S, $F>(&wxs, &mut wout);
                assert_eq!(wout, wwant, "silu_wide_into");
            }

            #[test]
            fn sigmoid_mul_exact_storage_is_correctly_rounded() {
                if !EXACT {
                    return;
                }
                let rows: Vec<_> = refs::SIGMUL_STORAGE.iter().filter(|r| fits(&[r.0, r.1, r.2])).collect();
                assert!(!rows.is_empty());
                let xs: Vec<FixedPoint> = rows.iter().map(|r| fp(r.0)).collect();
                let gs: Vec<FixedPoint> = rows.iter().map(|r| fp(r.1)).collect();
                let want: Vec<FixedPoint> = rows.iter().map(|r| fp(r.2)).collect();
                assert_eq!(sigmoid_mul_exact_slice(&xs, &gs), want, "sigmoid_mul_exact_slice");
                let mut out = vec![FixedPoint::ZERO; want.len()];
                sigmoid_mul_exact_into(&xs, &gs, &mut out);
                assert_eq!(out, want, "sigmoid_mul_exact_into");
                let mut ip = xs.clone();
                sigmoid_mul_exact_in_place(&mut ip, &gs);
                assert_eq!(ip, want, "sigmoid_mul_exact_in_place");
            }

            #[test]
            fn softmax_scratch_stack_and_heap_paths_agree() {
                if !EXACT {
                    return;
                }
                // Exercise both <= 256 (stack scratch) and > 256 (heap scratch)
                for &n in &[1usize, 17, 256, 300] {
                    let scores: Vec<FixedPoint> = (0..n).map(|i| FixedPoint::from_raw(<$S as WideInt>::from_i128((i % 7) as i128 - 3).shl_bits(($F as u32).saturating_sub(3)))).collect();
                    let probs = softmax(&scores).unwrap();
                    assert_eq!(probs.len(), n);
                    let dim = if n > 256 { 8 } else { 16 };
                    let vals: Vec<FixedPoint> = (0..n * dim).map(|i| FixedPoint::from_raw(<$S as WideInt>::from_i128((i % 5) as i128 - 2).shl_bits(($F as u32).saturating_sub(4)))).collect();
                    let mix_alloc = softmax_mix_flat_values(&scores, &vals, dim).unwrap();
                    let mut mix_into = vec![FixedPoint::ZERO; dim];
                    softmax_mix_flat_values_into(&scores, &vals, dim, &mut mix_into).unwrap();
                    assert_eq!(mix_alloc, mix_into);
                }
            }

            #[test]
            fn zero_caps_and_odd_lengths_panic() {
                let one = FixedPoint::one();
                assert!(std::panic::catch_unwind(|| softcap(one, FixedPoint::ZERO)).is_err());
                assert!(std::panic::catch_unwind(|| softcapped_swiglu(one, one, FixedPoint::ZERO, one)).is_err());
                assert!(std::panic::catch_unwind(|| softcapped_swiglu_interleaved(&[one, one, one], one, one)).is_err());
            }
        }
    };
}

for_each_format!(suite);
