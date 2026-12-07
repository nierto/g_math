//! Regression tests for 2026-12-06 audit findings in g_math:
//! - try_from_str panics on non-ASCII inputs
//! - silent mis-parses ("1.-5" -> 0.95, "--1.5" -> 0.5)
//! - deserializers panicking / OOM-aborting on crafted invalid bytes

use g_math::fixed_point::imperative::tensor::Tensor;
use g_math::fixed_point::imperative::ManifoldPoint;
use g_math::fixed_point::{FixedMatrix, FixedVector, Q16_16, Q32_32, Q64_64};

#[test]
fn try_from_str_never_panics_on_non_ascii_and_rejects_malformed_signs() {
    let bad_inputs = [
        // Exact silent mis-parses from the audit
        "1.-5",
        "--1.5",
        "+-1.5",
        "-+1.5",
        "1.+5",
        "0.-1",
        "--0.5",
        "1.-3...",
        "0....",
        "0x-1",
        "0x0x1",
        "0b-1",
        "1/+2",
        "1/-2",
        // Non-ASCII strings straddling byte slice indices (previously panicked at Q16.16)
        "0.aééé",
        "0.ééééé",
        "0.123é456",
        "0.🔥",
        "0.1234🔥5678",
        "1.🔥",
        "0.é...",
        "0.🔥...",
        "1/🔥",
        "0x🔥",
        "0b🔥",
        "0t🔥",
        "é.1",
        "1.€€€€€",
    ];

    for input in bad_inputs {
        assert!(
            Q16_16::try_from_str(input).is_err(),
            "Q16_16::try_from_str({input:?}) must return Err, not Ok or panic"
        );
        assert!(
            Q32_32::try_from_str(input).is_err(),
            "Q32_32::try_from_str({input:?}) must return Err, not Ok or panic"
        );
        assert!(
            Q64_64::try_from_str(input).is_err(),
            "Q64_64::try_from_str({input:?}) must return Err, not Ok or panic"
        );
    }

    // Valid negative repeating decimal preserves sign
    let neg_third = Q32_32::try_from_str("-0.3...").unwrap();
    assert!(neg_third.raw() < 0);
}

#[test]
fn deserializers_return_err_on_crafted_invalid_inputs_without_panicking() {
    // 1. FixedVector::from_compact_bytes with u32::MAX length in 4 bytes (previously OOM-aborted)
    let oom_vec = [0xFF, 0xFF, 0xFF, 0xFF];
    assert!(FixedVector::<Q16_16>::from_compact_bytes(&oom_vec).is_err());

    // 2. FixedVector::from_bytes with huge element count
    assert!(FixedVector::<Q16_16>::from_bytes(&oom_vec).is_err());

    // 3. FixedMatrix::from_bytes with rows*cols overflow
    let huge_mat = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
    assert!(FixedMatrix::<Q16_16>::from_bytes(&huge_mat).is_err());

    // 4. Tensor::from_bytes with zero dim (previously panicked on shape/data len mismatch)
    let zero_dim_tensor = [1u8, 0, 0, 0, 0];
    let t = Tensor::<Q16_16>::from_bytes(&zero_dim_tensor).unwrap();
    assert_eq!(t.shape(), &[0]);
    assert_eq!(t.len(), 0);

    // 5. Tensor::from_bytes with leading zero + overflowing trailing dims (previously panicked in compute_strides)
    let stride_overflow_tensor = [
        4u8,
        0, 0, 0, 0, // dim 0 = 0
        0x40, 0x00, 0x00, 0x00, // dim 1 = 2^30
        0x40, 0x00, 0x00, 0x00, // dim 2 = 2^30
        0x40, 0x00, 0x00, 0x00, // dim 3 = 2^30
    ];
    assert!(Tensor::<Q16_16>::from_bytes(&stride_overflow_tensor).is_err());

    // 6. Tensor::from_bytes with overflowing product of non-zero dims
    let prod_overflow_tensor = [
        3u8,
        0x40, 0x00, 0x00, 0x00,
        0x40, 0x00, 0x00, 0x00,
        0x40, 0x00, 0x00, 0x00,
    ];
    assert!(Tensor::<Q16_16>::from_bytes(&prod_overflow_tensor).is_err());

    // 7. Fixed::from_compact_bytes with COMPACT_FULL + sign bit + MIN (previously panicked on -i32::MIN)
    let neg_min_full = [0b111u8, 0x80, 0x00, 0x00, 0x00];
    assert!(Q16_16::from_compact_bytes(&neg_min_full).is_err());

    // 8. Fixed::from_compact_bytes with COMPACT_SMALL + sig_len > S::BYTES
    let oversized_small = [0b010u8, 10, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
    assert!(Q16_16::from_compact_bytes(&oversized_small).is_err());

    // 9. ManifoldPoint::from_bytes truncated or huge vector length
    let bad_mp = [0x01, 0x01, 0, 0, 0, 3, 0xFF, 0xFF, 0xFF, 0xFF];
    assert!(ManifoldPoint::<Q16_16>::from_bytes(&bad_mp).is_err());
}
