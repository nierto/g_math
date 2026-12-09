//! The decimal vectors of the conformance corpus against `decimal-scaled`
//! (`D38<SCALE>`, its strict integer-only functions, half-to-even).
//!
//! For each vector: `agree` (the same value), `differ` (another value),
//! `refused` (a panic or `None` where the corpus has a value) or, for a
//! vector whose expected outcome is an error, `error ok` (no value) or
//! `value for error` (a value where the corpus has an error). The crate
//! reports errors by panicking or `None`, without kinds, so an error vector
//! only checks that no value comes back.
//!
//! Exit code 1 if any vector differs or returns a value for an error.

use decimal_scaled::{DecimalArithmetic, DecimalTranscendental, Int, RoundingMode, D38};
use std::collections::BTreeMap;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn run<const S: u32>(file: &str, tally: &mut BTreeMap<(String, &'static str), u64>, examples: &mut Vec<String>)
where
    D38<S>: DecimalArithmetic + DecimalTranscendental + Copy,
{
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    for (n, line) in text.lines().enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let c: Vec<&str> = line.split('\t').collect();
        let raw = |s: &str| D38::<S>::from_bits(Int::<2>::try_from(s.parse::<i128>().expect("integer")).expect("fits"));
        let x = raw(c[1]);
        let y = if c[2] == "-" { None } else { Some(raw(c[2])) };
        let name = c[0];
        let got: Option<i128> = catch_unwind(AssertUnwindSafe(|| -> Option<D38<S>> {
            Some(match name {
                "add" => return x.checked_add(y.unwrap()),
                "sub" => return x.checked_sub(y.unwrap()),
                // `checked_mul` / `checked_div` round toward zero by
                // contract; the corpus rule is the crate's `_with` form
                "mul" => x.mul_with(y.unwrap(), RoundingMode::HalfToEven),
                "div" => x.div_with(y.unwrap(), RoundingMode::HalfToEven),
                "exp" => x.exp_strict(),
                "ln" => x.ln_strict(),
                "sqrt" => x.sqrt_strict(),
                "sin" => x.sin_strict(),
                "cos" => x.cos_strict(),
                "tan" => x.tan_strict(),
                "atan" => x.atan_strict(),
                "asin" => x.asin_strict(),
                "acos" => x.acos_strict(),
                "sinh" => x.sinh_strict(),
                "cosh" => x.cosh_strict(),
                "tanh" => x.tanh_strict(),
                "asinh" => x.asinh_strict(),
                "acosh" => x.acosh_strict(),
                "atanh" => x.atanh_strict(),
                "atan2" => x.atan2_strict(y.unwrap()),
                other => panic!("unknown function {other}"),
            })
        }))
        .ok()
        .flatten()
        .and_then(|v| v.to_bits().to_i128_checked());
        let verdict = match (c[3].strip_prefix("ok:"), got) {
            (Some(want), Some(v)) if want.parse::<i128>() == Ok(v) => "agree",
            (Some(_), Some(_)) => "differ",
            (Some(_), None) => "refused",
            (None, None) => "error ok",
            (None, Some(_)) => "value for error",
        };
        *tally.entry((format!("D{S} {name}"), verdict)).or_default() += 1;
        if verdict != "agree" && verdict != "error ok" && examples.len() < 40 {
            examples.push(format!("{file}:{}: {name}({}, {}) corpus {} got {:?} [{verdict}]", n + 1, c[1], c[2], c[3], got));
        }
    }
}

fn main() {
    std::panic::set_hook(Box::new(|_| {}));
    let (mut tally, mut examples) = (BTreeMap::new(), Vec::new());
    run::<2>("decimal/D2.tsv", &mut tally, &mut examples);
    run::<9>("decimal/D9.tsv", &mut tally, &mut examples);
    run::<19>("decimal/D19.tsv", &mut tally, &mut examples);
    run::<28>("decimal/D28.tsv", &mut tally, &mut examples);
    let _ = std::panic::take_hook();
    let mut total: BTreeMap<&str, u64> = BTreeMap::new();
    let mut rows: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for ((key, verdict), n) in &tally {
        *total.entry(verdict).or_default() += n;
        if *verdict != "agree" && *verdict != "error ok" {
            rows.entry(key.clone()).or_default().push(format!("{verdict} {n}"));
        }
    }
    for (key, v) in &rows {
        println!("{key:<12} {}", v.join("  "));
    }
    for e in &examples {
        println!("  {e}");
    }
    println!("total: {}", total.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join("  "));
    if total.get("differ").copied().unwrap_or(0) + total.get("value for error").copied().unwrap_or(0) > 0 {
        std::process::exit(1);
    }
}
