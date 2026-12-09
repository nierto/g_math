//! Large-argument trigonometric validation: exact 0-ULP agreement against
//! 650-digit mpmath references and against the 1000-bit `sure` oracle across
//! Q32.32, Q64.64, Q128.128, and Q256.256, plus canonical path checks and
//! release-mode performance sanity.

// These tests still drive the ambient routing mode (set_gmath_mode), which is
// deprecated since 0.7.9 and supported until 0.8.0.
#![allow(deprecated)]

#[path = "data/large_trig_refs.rs"]
mod refs;

use g_math::fixed_point::domains::binary_fixed::transcendental::sure;
use g_math::fixed_point::{I256, I512, Q128_128, Q256_256, Q32_32, Q64_64};

#[test]
fn large_trig_mpmath_q32_32() {
    for &(raw, exp_s, exp_c, exp_t) in refs::Q32_REFS {
        let x = Q32_32::from_raw(raw);
        assert_eq!(x.try_sin().ok().map(|v| v.raw()), exp_s, "Q32.32 sin({raw})");
        assert_eq!(x.try_cos().ok().map(|v| v.raw()), exp_c, "Q32.32 cos({raw})");
        let (s, c) = x.try_sincos().expect("sincos fits");
        assert_eq!(Some(s.raw()), exp_s, "Q32.32 sincos.0({raw})");
        assert_eq!(Some(c.raw()), exp_c, "Q32.32 sincos.1({raw})");
        assert_eq!(x.try_tan().ok().map(|v| v.raw()), exp_t, "Q32.32 tan({raw})");
    }
}

#[test]
fn large_trig_mpmath_q64_64() {
    for &(raw, exp_s, exp_c, exp_t) in refs::Q64_REFS {
        let x = Q64_64::from_raw(raw);
        assert_eq!(x.try_sin().ok().map(|v| v.raw()), exp_s, "Q64.64 sin({raw})");
        assert_eq!(x.try_cos().ok().map(|v| v.raw()), exp_c, "Q64.64 cos({raw})");
        let (s, c) = x.try_sincos().expect("sincos fits");
        assert_eq!(Some(s.raw()), exp_s, "Q64.64 sincos.0({raw})");
        assert_eq!(Some(c.raw()), exp_c, "Q64.64 sincos.1({raw})");
        assert_eq!(x.try_tan().ok().map(|v| v.raw()), exp_t, "Q64.64 tan({raw})");
    }
}

#[test]
fn large_trig_mpmath_q128_128() {
    for &(raw_w, exp_s, exp_c, exp_t) in refs::Q128_REFS {
        let x = Q128_128::from_raw(I256::from_words(raw_w));
        assert_eq!(x.try_sin().ok().map(|v| v.raw().words), exp_s, "Q128.128 sin({raw_w:?})");
        assert_eq!(x.try_cos().ok().map(|v| v.raw().words), exp_c, "Q128.128 cos({raw_w:?})");
        let (s, c) = x.try_sincos().expect("sincos fits");
        assert_eq!(Some(s.raw().words), exp_s, "Q128.128 sincos.0({raw_w:?})");
        assert_eq!(Some(c.raw().words), exp_c, "Q128.128 sincos.1({raw_w:?})");
        assert_eq!(x.try_tan().ok().map(|v| v.raw().words), exp_t, "Q128.128 tan({raw_w:?})");
    }
}

#[test]
fn large_trig_mpmath_q256_256() {
    for &(raw_w, exp_s, exp_c, exp_t) in refs::Q256_REFS {
        let x = Q256_256::from_raw(I512::from_words(raw_w));
        assert_eq!(x.try_sin().ok().map(|v| v.raw().words), exp_s, "Q256.256 sin({raw_w:?})");
        assert_eq!(x.try_cos().ok().map(|v| v.raw().words), exp_c, "Q256.256 cos({raw_w:?})");
        let (s, c) = x.try_sincos().expect("sincos fits");
        assert_eq!(Some(s.raw().words), exp_s, "Q256.256 sincos.0({raw_w:?})");
        assert_eq!(Some(c.raw().words), exp_c, "Q256.256 sincos.1({raw_w:?})");
        assert_eq!(x.try_tan().ok().map(|v| v.raw().words), exp_t, "Q256.256 tan({raw_w:?})");
    }
}

#[test]
fn large_trig_differential_vs_sure() {
    // Deterministic xorshift64 sweep across all integer bit lengths on Q32.32 and Q64.64
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    // Q32.32: 4000 random large arguments across bit lengths 12..=30
    for _ in 0..4000 {
        let b = 12 + (next_u64() % 19) as u32;
        let mag = ((1i64 << (b + 32)) | ((next_u64() as i64) & ((1i64 << (b + 32)) - 1))) & i64::MAX;
        let raw = if (next_u64() & 1) == 0 { mag } else { -mag };
        let x = Q32_32::from_raw(raw);
        let (s, c) = x.try_sincos().unwrap();
        assert_eq!(Some(s.raw()), sure::sin_cos_to_raw::<i64>(raw, 32, false), "Q32 sin {raw}");
        assert_eq!(Some(c.raw()), sure::sin_cos_to_raw::<i64>(raw, 32, true), "Q32 cos {raw}");
        assert_eq!(x.try_sin().unwrap().raw(), s.raw());
        assert_eq!(x.try_cos().unwrap().raw(), c.raw());
        assert_eq!(x.try_tan().ok().map(|v| v.raw()), sure::tan_to_raw::<i64>(raw, 32), "Q32 tan {raw}");
    }

    // Q64.64: 4000 random large arguments across bit lengths 24..=62
    for _ in 0..4000 {
        let b = 24 + (next_u64() % 39) as u32;
        let hi = next_u64() as u128;
        let lo = next_u64() as u128;
        let mask = if b + 64 >= 127 { i128::MAX as u128 } else { (1u128 << (b + 64)) - 1 };
        let mag = (((1u128 << (b + 64).min(126)) | (((hi << 64) | lo) & mask)) & (i128::MAX as u128)) as i128;
        let raw = if (next_u64() & 1) == 0 { mag } else { -mag };
        let x = Q64_64::from_raw(raw);
        let (s, c) = x.try_sincos().unwrap();
        assert_eq!(Some(s.raw()), sure::sin_cos_to_raw::<i128>(raw, 64, false), "Q64 sin {raw}");
        assert_eq!(Some(c.raw()), sure::sin_cos_to_raw::<i128>(raw, 64, true), "Q64 cos {raw}");
        assert_eq!(x.try_sin().unwrap().raw(), s.raw());
        assert_eq!(x.try_cos().unwrap().raw(), c.raw());
        assert_eq!(x.try_tan().ok().map(|v| v.raw()), sure::tan_to_raw::<i128>(raw, 64), "Q64 tan {raw}");
    }
}

#[test]
fn large_trig_canonical_matches_imperative() {
    use g_math::canonical::{evaluate, gmath, reset_gmath_mode, set_gmath_mode};
    set_gmath_mode("binary:binary").unwrap();
    for &s in &["100000000.125", "-5000000000.75", "33554433.5", "1099511627776.25"] {
        let q64 = Q64_64::from_str(s);
        let ev_sin = evaluate::<Q64_64>(&gmath(s).sin()).unwrap();
        let ev_cos = evaluate::<Q64_64>(&gmath(s).cos()).unwrap();
        assert_eq!(ev_sin.to_string(), q64.sin().to_string(), "canonical binary sin({s})");
        assert_eq!(ev_cos.to_string(), q64.cos().to_string(), "canonical binary cos({s})");
    }
    reset_gmath_mode();
}

#[test]
fn large_trig_perf_no_cliff() {
    use std::time::Instant;
    let n = 2000usize;
    // Q64.64 at |x| ~ 2^48 (was ~30 us/call before reduce-then-engine)
    let base64: i128 = (1i128 << (48 + 64)) + 0x1234_5678_9abc_def0;
    // The best of five batches: one batch lasts about a millisecond, so a single
    // scheduler pause on a shared runner triples its figure (a CI run measured
    // 2556 ns where the same code takes about 650 ns). The cliff this guards
    // against (30 us per call) shows in every batch.
    let (mut acc64, mut q64_ns) = (0i128, f64::MAX);
    for _ in 0..5 {
        let t0 = Instant::now();
        for i in 0..n {
            let x = Q64_64::from_raw(base64 + (i as i128) * 1_000_003);
            acc64 = acc64.wrapping_add(x.try_sin().unwrap().raw());
        }
        q64_ns = q64_ns.min(t0.elapsed().as_nanos() as f64 / n as f64);
    }
    // Q32.32 at |x| ~ 2^28 (was ~29 us/call before reduce-then-engine)
    let base32: i64 = (1i64 << (28 + 32)) + 0x1234_5678;
    let (mut acc32, mut q32_ns) = (0i64, f64::MAX);
    for _ in 0..5 {
        let t1 = Instant::now();
        for i in 0..n {
            let x = Q32_32::from_raw(base32 + (i as i64) * 1_000_003);
            acc32 = acc32.wrapping_add(x.try_sin().unwrap().raw());
        }
        q32_ns = q32_ns.min(t1.elapsed().as_nanos() as f64 / n as f64);
    }
    std::hint::black_box((acc64, acc32));
    eprintln!("large_trig perf: Q64.64 @ 2^48 = {q64_ns:.1} ns/call, Q32.32 @ 2^28 = {q32_ns:.1} ns/call");
    #[cfg(not(debug_assertions))]
    {
        assert!(q64_ns < 2500.0, "Q64.64 large try_sin too slow: {q64_ns:.1} ns");
        assert!(q32_ns < 2500.0, "Q32.32 large try_sin too slow: {q32_ns:.1} ns");
    }
}
