//! Validation for Step 6 extensions:
//! - `DecimalFixed::{powf, rem, exp2, log2, log10, log}` against 160-digit mpmath
//! - `DecimalVector<D>` and `DecimalMatrix<D>` against exact Fraction and mpmath
//! - `Hash` on `Fixed<S, F>`, `Interval`, `DecimalInterval`, and wide integers
//! - `serde` round-trips for `DecimalFixed`, `Interval`, `DecimalInterval`,
//!   `DecimalVector`, and `DecimalMatrix` (under `--features serde`).

#[path = "data/decimal_ext_refs.rs"]
mod refs;

use std::collections::HashSet;
use g_math::fixed_point::imperative::OverflowDetected;
use g_math::fixed_point::{
    Currency, DecimalFixed, DecimalInterval, DecimalMatrix, DecimalRounding, DecimalVector,
    Fixed, Interval, I256, I512, Q128_128, Q16_16, Q256_256, Q32_32, Q64_64,
};

macro_rules! check_decimal_ops {
    ($name:ident, $D:literal, $table:ident) => {
        #[test]
        fn $name() {
            type Dec = DecimalFixed<$D>;
            for &(op, a_s, b_s, want) in refs::$table {
                let a = Dec::from_decimal_str_decimal(a_s).unwrap();
                let b = Dec::from_decimal_str_decimal(b_s).unwrap();
                let got = match op {
                    "powf" => a.try_powf(b).unwrap().raw_value(),
                    "exp2" => a.try_exp2().unwrap().raw_value(),
                    "log2" => a.try_log2().unwrap().raw_value(),
                    "log10" => a.try_log10().unwrap().raw_value(),
                    "log" => a.try_log(b).unwrap().raw_value(),
                    _ => panic!("unknown op {op}"),
                };
                assert_eq!(got, want, "DecimalFixed<{}> {op}({a_s}, {b_s}): got {got}, want {want}", $D);
            }
        }
    };
}

check_decimal_ops!(decimal_ops_mpmath_d2, 2, OPS_D2);
check_decimal_ops!(decimal_ops_mpmath_d6, 6, OPS_D6);
check_decimal_ops!(decimal_ops_mpmath_d12, 12, OPS_D12);
check_decimal_ops!(decimal_ops_mpmath_d18, 18, OPS_D18);

#[test]
fn decimal_rem_and_domain_errors() {
    let a = Currency::from_decimal_str_decimal("10.75").unwrap();
    let b = Currency::from_decimal_str_decimal("3.00").unwrap();
    assert_eq!((a % b).to_string(), "1.75");
    assert_eq!((-a % b).to_string(), "-1.75");
    assert_eq!(a.try_rem(Currency::ZERO), Err(OverflowDetected::DivisionByZero));

    let neg = Currency::from_decimal_str_decimal("-2.00").unwrap();
    let half = Currency::from_decimal_str_decimal("0.50").unwrap();
    assert_eq!(neg.try_powf(half), Err(OverflowDetected::DomainError));
    assert_eq!(Currency::ZERO.try_powf(-half), Err(OverflowDetected::DivisionByZero));
    assert_eq!(Currency::ZERO.try_log2(), Err(OverflowDetected::DomainError));
    assert_eq!(neg.try_log10(), Err(OverflowDetected::DomainError));
    assert_eq!(a.try_log(Currency::ONE), Err(OverflowDetected::DomainError));
    assert_eq!(a.try_log(Currency::ZERO), Err(OverflowDetected::DomainError));
}

#[test]
fn decimal_vector_and_matrix_exact_single_rounding() {
    for &(a_s, b_s, want_even, want_up) in refs::DOTS_D2 {
        let a = DecimalVector::from_vec(a_s.iter().map(|s| Currency::from_decimal_str_decimal(s).unwrap()).collect());
        let b = DecimalVector::from_vec(b_s.iter().map(|s| Currency::from_decimal_str_decimal(s).unwrap()).collect());
        assert_eq!(a.dot(&b).raw_value(), want_even, "dot HalfEven {a_s:?} . {b_s:?}");
        assert_eq!(a.try_dot_with(&b, DecimalRounding::HalfUp).unwrap().raw_value(), want_up, "dot HalfUp {a_s:?} . {b_s:?}");
    }

    for &(v_s, want_len) in refs::LENS_D2 {
        let v = DecimalVector::from_vec(v_s.iter().map(|s| Currency::from_decimal_str_decimal(s).unwrap()).collect());
        assert_eq!(v.length().raw_value(), want_len, "length {v_s:?}");
    }

    // Matrix * Vector and Matrix * Matrix with exact single rounding
    let m = DecimalMatrix::<2>::from_slice(2, 2, &[
        Currency::from_decimal_str_decimal("0.05").unwrap(),
        Currency::from_decimal_str_decimal("1.00").unwrap(),
        Currency::from_decimal_str_decimal("2.00").unwrap(),
        Currency::from_decimal_str_decimal("-0.50").unwrap(),
    ]);
    let v = DecimalVector::<2>::from_slice(&[
        Currency::from_decimal_str_decimal("0.10").unwrap(),
        Currency::from_decimal_str_decimal("3.00").unwrap(),
    ]);
    // Row 0: 0.05*0.10 + 1.00*3.00 = 3.005 -> HalfEven: 3.00, HalfUp: 3.01
    // Row 1: 2.00*0.10 - 0.50*3.00 = 0.20 - 1.50 = -1.30
    let y_even = m.mul_vector(&v);
    let y_up = m.try_mul_vector_with(&v, DecimalRounding::HalfUp).unwrap();
    assert_eq!(y_even[0].to_string(), "3.00");
    assert_eq!(y_up[0].to_string(), "3.01");
    assert_eq!(y_even[1].to_string(), "-1.30");

    let id = DecimalMatrix::<2>::identity(2);
    assert_eq!(m.mat_mul(&id), m);
    assert_eq!(id.mat_mul(&m), m);
    assert_eq!(m.transpose().transpose(), m);
    assert_eq!(m.trace().to_string(), "-0.45");
}

#[test]
fn hash_on_fixed_intervals_and_wide_ints() {
    let mut s16 = HashSet::new();
    s16.insert(Q16_16::from_str("1.5"));
    s16.insert(Q16_16::from_str("1.5"));
    s16.insert(Q16_16::from_str("-2.25"));
    assert_eq!(s16.len(), 2);

    let mut s64 = HashSet::new();
    s64.insert(Q64_64::from_str("3.14159"));
    assert!(s64.contains(&Q64_64::from_str("3.14159")));

    let mut s128 = HashSet::new();
    s128.insert(Q128_128::from_int(7));
    assert!(s128.contains(&Q128_128::from_raw(I256::from_i128(7) << 128usize)));

    let mut s256 = HashSet::new();
    s256.insert(Q256_256::from_int(-3));
    assert!(s256.contains(&Q256_256::from_raw(I512::from_i128(-3) << 256usize)));

    let mut siv = HashSet::new();
    siv.insert(Interval::new(Q32_32::from_int(1), Q32_32::from_int(2)));
    assert_eq!(siv.len(), 1);

    let mut sdiv = HashSet::new();
    sdiv.insert(DecimalInterval::<2>::point(Currency::from_decimal_str_decimal("9.99").unwrap()));
    assert_eq!(sdiv.len(), 1);

    let mut sf = HashSet::new();
    sf.insert(Fixed::<i64, 40>::from_str("0.25"));
    assert_eq!(sf.len(), 1);
}

#[cfg(feature = "serde")]
#[test]
fn serde_decimal_and_intervals_roundtrip() {
    use serde::de::value::{BytesDeserializer, Error as DeError, SeqDeserializer, StrDeserializer};
    use serde::de::Deserialize;
    use serde::ser::{self, Impossible, Serialize};

    #[derive(Debug)]
    struct E(String);
    impl std::fmt::Display for E {
        fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str(&self.0) }
    }
    impl std::error::Error for E {}
    impl ser::Error for E {
        fn custom<T: std::fmt::Display>(m: T) -> Self { E(m.to_string()) }
    }

    // Minimal value enum for lossless serde round-tripping in tests (no external crate needed)
    #[derive(Clone, Debug)]
    enum Val {
        Str(String),
        Bytes(Vec<u8>),
        U64(u64),
        Seq(Vec<Val>),
    }
    struct ValSer { human: bool }
    struct SeqSer { human: bool, items: Vec<Val> }
    impl ser::SerializeSeq for SeqSer {
        type Ok = Val; type Error = E;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), E> {
            self.items.push(v.serialize(ValSer { human: self.human })?); Ok(())
        }
        fn end(self) -> Result<Val, E> { Ok(Val::Seq(self.items)) }
    }
    impl ser::SerializeTuple for SeqSer {
        type Ok = Val; type Error = E;
        fn serialize_element<T: ?Sized + Serialize>(&mut self, v: &T) -> Result<(), E> {
            self.items.push(v.serialize(ValSer { human: self.human })?); Ok(())
        }
        fn end(self) -> Result<Val, E> { Ok(Val::Seq(self.items)) }
    }
    macro_rules! unsupported { ($($f:ident($($t:ty),*)),*) => { $(fn $f(self, $(_: $t),*) -> Result<Val, E> { Err(E("unsupported".into())) })* } }
    impl ser::Serializer for ValSer {
        type Ok = Val; type Error = E;
        type SerializeSeq = SeqSer; type SerializeTuple = SeqSer;
        type SerializeTupleStruct = Impossible<Val, E>; type SerializeTupleVariant = Impossible<Val, E>;
        type SerializeMap = Impossible<Val, E>; type SerializeStruct = Impossible<Val, E>;
        type SerializeStructVariant = Impossible<Val, E>;
        fn is_human_readable(&self) -> bool { self.human }
        fn serialize_str(self, v: &str) -> Result<Val, E> { Ok(Val::Str(v.to_string())) }
        fn serialize_bytes(self, v: &[u8]) -> Result<Val, E> { Ok(Val::Bytes(v.to_vec())) }
        fn serialize_u64(self, v: u64) -> Result<Val, E> { Ok(Val::U64(v)) }
        fn serialize_seq(self, _: Option<usize>) -> Result<Self::SerializeSeq, E> { Ok(SeqSer { human: self.human, items: vec![] }) }
        fn serialize_tuple(self, _: usize) -> Result<Self::SerializeTuple, E> { Ok(SeqSer { human: self.human, items: vec![] }) }
        unsupported!(serialize_bool(bool), serialize_i8(i8), serialize_i16(i16), serialize_i32(i32), serialize_i64(i64), serialize_u8(u8), serialize_u16(u16), serialize_u32(u32), serialize_f32(f32), serialize_f64(f64), serialize_char(char), serialize_none(), serialize_unit(), serialize_unit_struct(&'static str), serialize_unit_variant(&'static str, u32, &'static str));
        fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<Val, E> { Err(E("unsupported".into())) }
        fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, _: &T) -> Result<Val, E> { Err(E("unsupported".into())) }
        fn serialize_newtype_variant<T: ?Sized + Serialize>(self, _: &'static str, _: u32, _: &'static str, _: &T) -> Result<Val, E> { Err(E("unsupported".into())) }
        fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self::SerializeTupleStruct, E> { Err(E("unsupported".into())) }
        fn serialize_tuple_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self::SerializeTupleVariant, E> { Err(E("unsupported".into())) }
        fn serialize_map(self, _: Option<usize>) -> Result<Self::SerializeMap, E> { Err(E("unsupported".into())) }
        fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self::SerializeStruct, E> { Err(E("unsupported".into())) }
        fn serialize_struct_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self::SerializeStructVariant, E> { Err(E("unsupported".into())) }
    }

    // DecimalFixed: human-readable string AND binary tagged bytes
    let price = Currency::from_decimal_str_decimal("19.99").unwrap();
    match price.serialize(ValSer { human: true }).unwrap() {
        Val::Str(s) => {
            assert_eq!(s, "19.99");
            let back = Currency::deserialize(StrDeserializer::<DeError>::new(&s)).unwrap();
            assert_eq!(back, price);
        }
        other => panic!("expected string, got {other:?}"),
    }
    match price.serialize(ValSer { human: false }).unwrap() {
        Val::Bytes(b) => {
            assert_eq!(b.len(), 18);
            let back = Currency::deserialize(BytesDeserializer::<DeError>::new(&b)).unwrap();
            assert_eq!(back, price);
            let back_seq = Currency::deserialize(SeqDeserializer::<_, DeError>::new(b.into_iter())).unwrap();
            assert_eq!(back_seq, price);
            // Wrong precision tag rejected
            assert!(DecimalFixed::<6>::deserialize(BytesDeserializer::<DeError>::new(&[0x30, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1])).is_err());
        }
        other => panic!("expected bytes, got {other:?}"),
    }

    // Interval & DecimalInterval serialize as 2-element tuples
    let iv = Interval::new(Q64_64::from_str("1.25"), Q64_64::from_str("1.5"));
    let iv_val = iv.serialize(ValSer { human: false }).unwrap();
    if let Val::Seq(items) = iv_val {
        assert_eq!(items.len(), 2);
    } else {
        panic!("expected 2-tuple");
    }
    let div = DecimalInterval::<2>::new(
        Currency::from_decimal_str_decimal("1.00").unwrap(),
        Currency::from_decimal_str_decimal("2.50").unwrap(),
    );
    if let Val::Seq(items) = div.serialize(ValSer { human: true }).unwrap() {
        assert_eq!(items.len(), 2);
        let pair: Vec<&str> = items.iter().map(|v| match v { Val::Str(s) => s.as_str(), _ => panic!() }).collect();
        let back = DecimalInterval::<2>::deserialize(SeqDeserializer::<_, DeError>::new(pair.into_iter())).unwrap();
        assert_eq!(back, div);
        // Inverted interval rejected
        let bad = ["2.50", "1.00"];
        assert!(DecimalInterval::<2>::deserialize(SeqDeserializer::<_, DeError>::new(bad.into_iter())).is_err());
    } else {
        panic!("expected 2-tuple");
    }

    // DecimalVector roundtrip
    let dv = DecimalVector::<2>::from_slice(&[price, Currency::from_decimal_str_decimal("-0.07").unwrap()]);
    if let Val::Seq(items) = dv.serialize(ValSer { human: true }).unwrap() {
        let strs: Vec<&str> = items.iter().map(|v| match v { Val::Str(s) => s.as_str(), _ => panic!() }).collect();
        let back = DecimalVector::<2>::deserialize(SeqDeserializer::<_, DeError>::new(strs.into_iter())).unwrap();
        assert_eq!(back, dv);
    } else {
        panic!("expected seq");
    }

    // DecimalMatrix serializes cleanly (rows, cols, data)
    let dm = DecimalMatrix::<2>::identity(2);
    if let Val::Seq(items) = dm.serialize(ValSer { human: true }).unwrap() {
        assert_eq!(items.len(), 3);
        assert!(matches!(items[0], Val::U64(2)));
        assert!(matches!(items[1], Val::U64(2)));
    } else {
        panic!("expected 3-tuple");
    }
}
