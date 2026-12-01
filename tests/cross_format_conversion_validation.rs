//! Validation for cross-format conversions (`Fixed::try_convert`, `convert`,
//! `FixedVector::try_convert`, `FixedMatrix::try_convert`, and
//! `Fixed::from_bytes_converting`).

use g_math::fixed_point::imperative::OverflowDetected;
use g_math::fixed_point::{
    Fixed, FixedMatrix, FixedVector, I256, I512, Q128_128, Q16_16, Q256_256, Q32_32, Q64_64,
};

type Q22_10 = Fixed<i32, 10>;

#[test]
fn widening_is_lossless_and_roundtrips() {
    let samples_i32 = [0i32, 1, -1, 42, -42, 1024, -1024, i32::MAX, i32::MIN, i32::MAX - 1, i32::MIN + 1];
    for &r in &samples_i32 {
        let a = Q16_16::from_raw(r);
        let b: Q32_32 = a.try_convert().unwrap();
        let c: Q64_64 = b.try_convert().unwrap();
        let d: Q128_128 = c.try_convert().unwrap();
        let e: Q256_256 = d.try_convert().unwrap();
        assert_eq!(b.raw(), (r as i64) << 16);
        assert_eq!(c.raw(), (r as i128) << 48);
        assert_eq!(e.try_convert::<I256, 128>().unwrap(), d);
        assert_eq!(d.try_convert::<i128, 64>().unwrap(), c);
        assert_eq!(c.try_convert::<i64, 32>().unwrap(), b);
        assert_eq!(b.try_convert::<i32, 16>().unwrap(), a);
        assert_eq!(e.try_convert::<i32, 16>().unwrap(), a);
    }

    // Q22.10 -> Q32.32 -> Q64.64 -> Q256.256 -> Q22.10
    for &r in &samples_i32 {
        let a = Q22_10::from_raw(r);
        let w: Q256_256 = a.convert();
        let back: Q22_10 = w.convert();
        assert_eq!(back, a);
    }
}

#[test]
fn narrowing_rounds_nearest_ties_toward_plus_infinity() {
    // Exact half-unit ties from Q16.16 -> Q22.10 (shift = 6, half = 32)
    // +0.5 ulp at Q22.10 -> +1
    assert_eq!(Q16_16::from_raw(32).convert::<i32, 10>().raw(), 1);
    // -0.5 ulp at Q22.10 -> 0 (ties toward +infinity)
    assert_eq!(Q16_16::from_raw(-32).convert::<i32, 10>().raw(), 0);
    // +1.5 ulp -> +2
    assert_eq!(Q16_16::from_raw(96).convert::<i32, 10>().raw(), 2);
    // -1.5 ulp -> -1
    assert_eq!(Q16_16::from_raw(-96).convert::<i32, 10>().raw(), -1);
    // Just below tie: +31 -> 0, -33 -> -1
    assert_eq!(Q16_16::from_raw(31).convert::<i32, 10>().raw(), 0);
    assert_eq!(Q16_16::from_raw(-33).convert::<i32, 10>().raw(), -1);
    // Just above tie: +33 -> 1, -31 -> 0
    assert_eq!(Q16_16::from_raw(33).convert::<i32, 10>().raw(), 1);
    assert_eq!(Q16_16::from_raw(-31).convert::<i32, 10>().raw(), 0);

    // Same tie contract from Q64.64 -> Q32.32 (shift = 32, half = 1 << 31)
    let half32: i128 = 1i128 << 31;
    assert_eq!(Q64_64::from_raw(half32).convert::<i64, 32>().raw(), 1);
    assert_eq!(Q64_64::from_raw(-half32).convert::<i64, 32>().raw(), 0);
    assert_eq!(Q64_64::from_raw(3 * half32).convert::<i64, 32>().raw(), 2);
    assert_eq!(Q64_64::from_raw(-3 * half32).convert::<i64, 32>().raw(), -1);
    assert_eq!(Q64_64::from_raw(half32 - 1).convert::<i64, 32>().raw(), 0);
    assert_eq!(Q64_64::from_raw(-half32 - 1).convert::<i64, 32>().raw(), -1);

    // Same tie contract from Q256.256 -> Q128.128 (shift = 128, half = 1 << 127)
    let half128 = I512::from_i128(1) << 127usize;
    assert_eq!(Q256_256::from_raw(half128).convert::<I256, 128>().raw(), I256::from_i128(1));
    assert_eq!(Q256_256::from_raw(-half128).convert::<I256, 128>().raw(), I256::from_i128(0));
    assert_eq!(Q256_256::from_raw(-half128 - I512::from_i128(1)).convert::<I256, 128>().raw(), I256::from_i128(-1));
}

#[test]
fn overflow_and_min_max_boundaries() {
    // Q32.32 value 32768 - 2^-17 rounds up to 32768.0, which overflows Q16.16::MAX
    let just_below_limit = Q32_32::from_raw((32768i64 << 32) - (1i64 << 15));
    assert_eq!(just_below_limit.try_convert::<i32, 16>(), Err(OverflowDetected::TierOverflow));

    // One ulp below that rounds down to Q16.16::MAX (i32::MAX)
    let fits_max = Q32_32::from_raw((32768i64 << 32) - (1i64 << 15) - 1);
    assert_eq!(fits_max.try_convert::<i32, 16>().unwrap().raw(), i32::MAX);

    // Exact -32768.0 fits Q16.16::MIN
    let exact_min = Q32_32::from_raw(-32768i64 << 32);
    assert_eq!(exact_min.try_convert::<i32, 16>().unwrap().raw(), i32::MIN);

    // -32768.0 - 2^-17 still rounds toward +infinity to Q16.16::MIN!
    let tie_at_min = Q32_32::from_raw((-32768i64 << 32) - (1i64 << 15));
    assert_eq!(tie_at_min.try_convert::<i32, 16>().unwrap().raw(), i32::MIN);

    // One ulp below that rounds to -32768 - 2^-16 -> TierOverflow
    let below_min = Q32_32::from_raw((-32768i64 << 32) - (1i64 << 15) - 1);
    assert_eq!(below_min.try_convert::<i32, 16>(), Err(OverflowDetected::TierOverflow));

    // Widening fractional bits into a format with fewer integer bits: Q22.10(1000) -> Q8.24 overflows (max < 128)
    assert_eq!(Q22_10::from_int(1000).try_convert::<i32, 24>(), Err(OverflowDetected::TierOverflow));
    // Q22.10(-128) fits Q8.24::MIN exactly
    assert_eq!(Q22_10::from_int(-128).try_convert::<i32, 24>().unwrap().raw(), i32::MIN);
    // Q22.10(128) overflows Q8.24
    assert_eq!(Q22_10::from_int(128).try_convert::<i32, 24>(), Err(OverflowDetected::TierOverflow));
}

#[test]
fn foreign_format_serialization_conversion() {
    let v_q64 = Q64_64::from_str("3.141592653589793238");
    let bytes_q64 = v_q64.to_bytes();

    // Strict from_bytes rejects foreign format
    assert_eq!(Q32_32::from_bytes(&bytes_q64), Err(OverflowDetected::InvalidInput));
    // Converting reader narrows with exact single rounding
    let as_q32 = Q32_32::from_bytes_converting(&bytes_q64).unwrap();
    assert_eq!(as_q32, v_q64.convert::<i64, 32>());
    let as_q16 = Q16_16::from_bytes_converting(&bytes_q64).unwrap();
    assert_eq!(as_q16, v_q64.convert::<i32, 16>());
    let as_q256 = Q256_256::from_bytes_converting(&bytes_q64).unwrap();
    assert_eq!(as_q256, v_q64.convert::<I512, 256>());

    // Same-format converting equals strict from_bytes
    assert_eq!(Q64_64::from_bytes_converting(&bytes_q64).unwrap(), v_q64);

    // Overflowing foreign value returns TierOverflow
    let huge = Q64_64::from_int(1_000_000).to_bytes();
    assert_eq!(Q16_16::from_bytes_converting(&huge), Err(OverflowDetected::TierOverflow));

    // Malformed tag / short slice returns InvalidInput
    assert_eq!(Q64_64::from_bytes_converting(&[0x01, 0x00, 0x40]), Err(OverflowDetected::InvalidInput));
    assert_eq!(Q64_64::from_bytes_converting(&[0x23, 0x00, 0x40, 0, 0]), Err(OverflowDetected::InvalidInput));
}

#[test]
fn vector_and_matrix_cross_format_convert() {
    let v = FixedVector::from_slice(&[Q22_10::from_str("1.25"), Q22_10::from_str("-2.5"), Q22_10::from_str("3.75")]);
    let v64: FixedVector<Q64_64> = v.try_convert().unwrap();
    let v_back: FixedVector<Q22_10> = v64.try_convert().unwrap();
    assert_eq!(v_back, v);

    let m = FixedMatrix::from_slice(2, 2, &[
        Q16_16::from_str("0.5"), Q16_16::from_str("-1.25"),
        Q16_16::from_str("2.0"), Q16_16::from_str("4.75"),
    ]);
    let m32: FixedMatrix<Q32_32> = m.try_convert().unwrap();
    let m_back: FixedMatrix<Q16_16> = m32.try_convert().unwrap();
    assert_eq!(m_back, m);
}
