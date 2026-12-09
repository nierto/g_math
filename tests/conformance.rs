//! Runs the conformance corpus (`conformance/`, format in its README) against
//! this library: every vector's expected value was computed outside the
//! crate (mpmath and exact integer arithmetic, `verify/make_conformance.py`),
//! and every result here must equal it, value or error.
//!
//! The corpus is the same for any implementation of these formats; this file
//! is the g_math runner. A failure prints the first cases that differ and the
//! count per file.

use g_math::fixed_point::{DecimalFixed, DecimalTier, Dp, Fixed, OverflowDetected, Storage, I256, I512};
use std::path::PathBuf;

fn corpus(relative: &str) -> Vec<(usize, Vec<String>)> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("conformance").join(relative);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
        .map(|(n, l)| (n + 1, l.split('\t').map(str::to_string).collect()))
        .collect()
}

fn outcome<T>(r: Result<T, OverflowDetected>, show: impl Fn(T) -> String) -> String {
    match r {
        Ok(v) => format!("ok:{}", show(v)),
        Err(e) => format!("err:{e:?}"),
    }
}

fn report(file: &str, cases: usize, wrong: &[String]) {
    assert!(cases > 0, "{file}: no cases");
    assert!(wrong.is_empty(), "{file}: {} of {cases} cases differ from the corpus, e.g.\n{}", wrong.len(), wrong[..wrong.len().min(12)].join("\n"));
}

fn word<S: Storage>(hex: &str) -> S {
    assert_eq!(hex.len(), 2 * S::BYTES, "word width");
    let bytes: Vec<u8> = (0..hex.len() / 2).map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex")).collect();
    S::from_be_slice(&bytes)
}

fn hex<S: Storage>(v: S) -> String { v.to_be_vec().iter().map(|b| format!("{b:02x}")).collect() }

// One test per format, with the concrete type: `try_pow` and `try_atan2` are
// not available on a generic `Fixed<S, F>`.
macro_rules! binary_format {
    ($name:ident, $S:ty, $F:literal, $file:literal) => {
        #[test]
        fn $name() {
    type S = $S;
    type X = Fixed<$S, $F>;
    let file = $file;
    let mut wrong = Vec::new();
    let cases = corpus(file);
    for (line, c) in &cases {
        let x = X::from_raw(word::<S>(&c[1]));
        let y = || X::from_raw(word::<S>(&c[2]));
        let r = match c[0].as_str() {
            "add" => x.try_add(y()),
            "sub" => x.try_sub(y()),
            "mul" => x.try_mul(y()),
            "div" => x.try_div(y()),
            "neg" => x.try_neg(),
            "exp" => x.try_exp(),
            "ln" => x.try_ln(),
            "sqrt" => x.try_sqrt(),
            "sin" => x.try_sin(),
            "cos" => x.try_cos(),
            "tan" => x.try_tan(),
            "atan" => x.try_atan(),
            "asin" => x.try_asin(),
            "acos" => x.try_acos(),
            "sinh" => x.try_sinh(),
            "cosh" => x.try_cosh(),
            "tanh" => x.try_tanh(),
            "asinh" => x.try_asinh(),
            "acosh" => x.try_acosh(),
            "atanh" => x.try_atanh(),
            "atan2" => x.try_atan2(y()),
            "pow" => x.try_pow(y()),
            other => panic!("{file}:{line}: unknown function {other}"),
        };
        let got = outcome(r, |v: X| hex(v.raw()));
        if got != c[3] {
            wrong.push(format!("{file}:{line}: {}({}, {}) = {got}, corpus {}", c[0], c[1], c[2], c[3]));
        }
    }
    report(file, cases.len(), &wrong);
        }
    };
}

fn decimal<const D: u8>(file: &str)
where
    Dp<D>: DecimalTier,
{
    let mut wrong = Vec::new();
    let cases = corpus(file);
    for (line, c) in &cases {
        let raw = |s: &str| DecimalFixed::<D>::from_raw(s.parse::<i128>().expect("integer"));
        let x = raw(&c[1]);
        let y = || raw(&c[2]);
        let r = match c[0].as_str() {
            "add" => x.try_add(y()),
            "sub" => x.try_sub(y()),
            "mul" => x.try_mul(y()),
            "div" => x.try_div(y()),
            "exp" => x.try_exp(),
            "ln" => x.try_ln(),
            "sqrt" => x.try_sqrt(),
            "sin" => x.try_sin(),
            "cos" => x.try_cos(),
            "tan" => x.try_tan(),
            "atan" => x.try_atan(),
            "asin" => x.try_asin(),
            "acos" => x.try_acos(),
            "sinh" => x.try_sinh(),
            "cosh" => x.try_cosh(),
            "tanh" => x.try_tanh(),
            "asinh" => x.try_asinh(),
            "acosh" => x.try_acosh(),
            "atanh" => x.try_atanh(),
            "atan2" => x.try_atan2(y()),
            other => panic!("{file}:{line}: unknown function {other}"),
        };
        let got = outcome(r, |v| v.raw_value().to_string());
        if got != c[3] {
            wrong.push(format!("{file}:{line}: {}({}, {}) = {got}, corpus {}", c[0], c[1], c[2], c[3]));
        }
    }
    report(file, cases.len(), &wrong);
}

binary_format!(binary_q22_10, i32, 10, "binary/Q22.10.tsv");
binary_format!(binary_q16_16, i32, 16, "binary/Q16.16.tsv");
binary_format!(binary_q8_24, i32, 24, "binary/Q8.24.tsv");
binary_format!(binary_q2_30, i32, 30, "binary/Q2.30.tsv");
binary_format!(binary_q32_32, i64, 32, "binary/Q32.32.tsv");
binary_format!(binary_q64_64, i128, 64, "binary/Q64.64.tsv");
binary_format!(binary_q128_128, I256, 128, "binary/Q128.128.tsv");
binary_format!(binary_q256_256, I512, 256, "binary/Q256.256.tsv");
#[test] fn decimal_d2() { decimal::<2>("decimal/D2.tsv"); }
#[test] fn decimal_d9() { decimal::<9>("decimal/D9.tsv"); }
#[test] fn decimal_d19() { decimal::<19>("decimal/D19.tsv"); }
#[test] fn decimal_d28() { decimal::<28>("decimal/D28.tsv"); }

/// The files are the ones the manifest names, unchanged.
#[test]
fn manifest_lists_every_file() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("conformance");
    let manifest = std::fs::read_to_string(root.join("MANIFEST")).expect("MANIFEST");
    let listed: Vec<(usize, &str)> = manifest
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let parts: Vec<&str> = l.split_whitespace().collect();
            (parts[1].parse().expect("case count"), parts[2])
        })
        .collect();
    assert_eq!(listed.len(), 12, "eight binary formats and four decimal scales");
    for (cases, file) in listed {
        assert_eq!(corpus(file).len(), cases, "{file}: case count differs from the manifest");
    }
}
