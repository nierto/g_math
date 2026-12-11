//! Seeded calls of the decimal vectors and matrices (`DecimalVector<D>`,
//! `DecimalMatrix<D>`) at four scales, for `check_decimal_samples.py`, which
//! recomputes every result in exact integers.
//!
//! One line per call, tab separated: name, D, input groups (raw scaled
//! integers in decimal, space separated; `#n` a dimension; `HalfEven` or
//! `HalfUp` a mode), result (the raw integers, or `err:<kind>`, or `panic`).
//!
//! Usage: `decimal_samples <seed> <cases per function and scale>`

use g_math::fixed_point::{DecimalFixed, DecimalMatrix, DecimalRounding, DecimalVector, OverflowDetected};
use std::io::Write;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
}

macro_rules! suite {
    ($m:ident, $D:literal) => {
        mod $m {
            use super::*;
            type X = DecimalFixed<$D>;
            type V = DecimalVector<$D>;
            type M = DecimalMatrix<$D>;
            const SCALE: i128 = X::SCALE;

            /// A raw value: small, of the size of one, a multiple of half a
            /// unit of the last place of a product (ties), or large (overflow).
            fn raw(r: &mut Rng, regime: u64) -> i128 {
                let wide = ((r.next() as u128) << 64 | r.next() as u128) as i128;
                let v = match regime {
                    0 => wide % (4 * SCALE + 1),                                  // around one
                    1 => (wide % 2001) * (SCALE / 2).max(1),                      // halves: ties in products
                    2 => wide % 1_000_003,                                        // a few last places
                    3 => wide >> (r.below(40) as u32),                            // up to the whole word
                    _ => (wide % (1000 * SCALE + 1)),                             // up to a thousand
                };
                v
            }
            fn vec_of(r: &mut Rng, n: usize, regime: u64) -> Vec<X> { (0..n).map(|_| X::from_raw(raw(r, regime))).collect() }
            fn g(v: &[X]) -> String { if v.is_empty() { "-".into() } else { v.iter().map(|x| x.raw_value().to_string()).collect::<Vec<_>>().join(" ") } }
            fn res(x: Result<Vec<X>, OverflowDetected>) -> String { match x { Ok(v) => g(&v), Err(e) => format!("err:{e:?}") } }
            fn one(x: Result<X, OverflowDetected>) -> Result<Vec<X>, OverflowDetected> { x.map(|v| vec![v]) }
            fn emit(out: &mut impl Write, name: &str, groups: &[String], result: String) {
                writeln!(out, "{name}\t{}\t{}\t{result}", $D, groups.join("\t")).unwrap();
            }

            pub fn run(out: &mut impl Write, seed: u64, cases: usize) {
                let mut r = Rng(seed ^ ($D as u64) << 32 ^ 0xDEC1);
                for _ in 0..cases {
                    let n = 1 + r.below(5) as usize;
                    let regime = r.below(5);
                    let second = if regime == 1 { r.below(2) } else { regime };
                    let a = vec_of(&mut r, n, regime);
                    let b = vec_of(&mut r, n, second);
                    let (va, vb) = (V::from_slice(&a), V::from_slice(&b));
                    let mode = if r.below(2) == 0 { DecimalRounding::HalfEven } else { DecimalRounding::HalfUp };
                    let ms = format!("{mode:?}");
                    emit(out, "vec_add", &[g(&a), g(&b)], res(va.try_add(&vb).map(|v| v.as_slice().to_vec())));
                    emit(out, "vec_sub", &[g(&a), g(&b)], res(va.try_sub(&vb).map(|v| v.as_slice().to_vec())));
                    emit(out, "vec_neg", &[g(&a)], res(va.try_neg().map(|v| v.as_slice().to_vec())));
                    emit(out, "vec_sum", &[g(&a)], res(one(va.try_sum())));
                    let s = X::from_raw(raw(&mut r, if regime == 3 { 0 } else { regime }));
                    emit(out, "vec_scale", &[g(&a), g(&[s]), ms.clone()], res(va.try_scale_with(s, mode).map(|v| v.as_slice().to_vec())));
                    emit(out, "vec_scale", &[g(&a), g(&[s]), "HalfEven".into()], res(va.try_scale(s).map(|v| v.as_slice().to_vec())));
                    emit(out, "vec_dot", &[g(&a), g(&b), ms.clone()], res(one(va.try_dot_with(&vb, mode))));
                    emit(out, "vec_dot", &[g(&a), g(&b), "HalfEven".into()], res(one(va.try_dot(&vb))));
                    emit(out, "vec_length_squared", &[g(&a)], res(one(va.try_length_squared())));
                    emit(out, "vec_length", &[g(&a)], res(one(va.try_length())));
                    // scalars: the exact parts, the older named forms, the scale change
                    // and the fused pairs (which must equal the separate functions)
                    let (x, y) = (X::from_raw(raw(&mut r, regime)), X::from_raw(raw(&mut r, second)));
                    let caught = |f: &(dyn Fn() -> Vec<i128> + std::panic::RefUnwindSafe)| std::panic::catch_unwind(f).map_or("panic".to_string(), |v| v.iter().map(|z| z.to_string()).collect::<Vec<_>>().join(" "));
                    let xy = [g(&[x]), g(&[y])];
                    emit(out, "rem", &xy, res(one(x.try_rem(y))));
                    emit(out, "integer_part", &xy[..1], caught(&|| vec![x.integer_part() as i128]));
                    emit(out, "fractional_part", &xy[..1], caught(&|| vec![x.fractional_part() as i128]));
                    emit(out, "abs", &xy[..1], caught(&|| vec![x.abs().raw_value()]));
                    emit(out, "named_multiply", &xy, caught(&|| vec![x.pure_decimal_multiply_decimal(y).raw_value(), x.pure_decimal_multiply_optimized_decimal(y).raw_value(), x.multiply_exact_decimal(y).raw_value()]));
                    emit(out, "named_add", &xy, caught(&|| vec![x.pure_decimal_add_decimal(y).raw_value()]));
                    emit(out, "named_subtract", &xy, caught(&|| vec![x.pure_decimal_subtract_decimal(y).raw_value()]));
                    emit(out, "named_negate", &xy[..1], caught(&|| vec![x.pure_decimal_negate_decimal().raw_value()]));
                    emit(out, "named_divide", &xy, caught(&|| vec![x.pure_decimal_divide_decimal(y).raw_value()]));
                    emit(out, "convert_to_4", &xy[..1], x.try_convert::<4>().map_or("err:None".to_string(), |v| v.raw_value().to_string()));
                    emit(out, "convert_to_12", &xy[..1], x.try_convert::<12>().map_or("err:None".to_string(), |v| v.raw_value().to_string()));
                    // the pairs against the separate functions: `same` or the two results
                    let t = X::from_raw(raw(&mut r, 4));
                    let pair = |p: Result<(X, X), OverflowDetected>, a: Result<X, OverflowDetected>, b: Result<X, OverflowDetected>| -> String {
                        match (p, a, b) {
                            (Ok((s1, c1)), Ok(s2), Ok(c2)) if s1 == s2 && c1 == c2 => "same".to_string(),
                            (Err(_), a, b) if a.is_err() || b.is_err() => "same".to_string(),
                            (p, a, b) => format!("differ:{p:?}/{a:?}/{b:?}"),
                        }
                    };
                    emit(out, "sincos_pair", &[g(&[t])], pair(t.try_sincos(), t.try_sin(), t.try_cos()));
                    emit(out, "sinhcosh_pair", &[g(&[t])], pair(t.try_sinhcosh(), t.try_sinh(), t.try_cosh()));
                    // matrices: rows x cols times cols x k
                    let (rows, cols, k) = (1 + r.below(3) as usize, 1 + r.below(3) as usize, 1 + r.below(3) as usize);
                    let (ma, mb, mc) = (vec_of(&mut r, rows * cols, regime), vec_of(&mut r, rows * cols, regime), vec_of(&mut r, cols * k, if regime == 1 { 0 } else { regime }));
                    let (xa, xb, xc) = (M::from_slice(rows, cols, &ma), M::from_slice(rows, cols, &mb), M::from_slice(cols, k, &mc));
                    let dims = [format!("#{rows}"), format!("#{cols}"), format!("#{k}")];
                    emit(out, "mat_add", &[g(&ma), g(&mb)], res(xa.try_add(&xb).map(|m| m.as_slice().to_vec())));
                    emit(out, "mat_sub", &[g(&ma), g(&mb)], res(xa.try_sub(&xb).map(|m| m.as_slice().to_vec())));
                    let sq = vec_of(&mut r, cols * cols, regime);
                    emit(out, "mat_trace", &[g(&sq), dims[1].clone()], res(one(M::from_slice(cols, cols, &sq).try_trace())));
                    let x = vec_of(&mut r, cols, if regime == 1 { 0 } else { regime });
                    emit(out, "mat_mul_vector", &[g(&ma), g(&x), dims[0].clone(), dims[1].clone(), ms.clone()], res(xa.try_mul_vector_with(&V::from_slice(&x), mode).map(|v| v.as_slice().to_vec())));
                    emit(out, "mat_mul_vector", &[g(&ma), g(&x), dims[0].clone(), dims[1].clone(), "HalfEven".into()], res(xa.try_mul_vector(&V::from_slice(&x)).map(|v| v.as_slice().to_vec())));
                    emit(out, "mat_mul", &[g(&ma), g(&mc), dims[0].clone(), dims[1].clone(), dims[2].clone(), ms.clone()], res(xa.try_mat_mul_with(&xc, mode).map(|m| m.as_slice().to_vec())));
                    emit(out, "mat_mul", &[g(&ma), g(&mc), dims[0].clone(), dims[1].clone(), dims[2].clone(), "HalfEven".into()], res(xa.try_mat_mul(&xc).map(|m| m.as_slice().to_vec())));
                }
            }
        }
    };
}
suite!(d2, 2);
suite!(d9, 9);
suite!(d19, 19);
suite!(d28, 28);

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() != 3 {
        eprintln!("usage: decimal_samples <seed> <cases per function and scale>");
        std::process::exit(2);
    }
    let (seed, cases): (u64, usize) = (a[1].parse().expect("seed"), a[2].parse().expect("cases"));
    std::panic::set_hook(Box::new(|_| {})); // panics are outcomes here, not noise
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    d2::run(&mut out, seed, cases);
    d9::run(&mut out, seed, cases);
    d19::run(&mut out, seed, cases);
    d28::run(&mut out, seed, cases);
}
