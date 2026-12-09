# g_math conformance corpus

Version 1. Test vectors for fixed-point arithmetic and elementary functions
with one rounding: for each argument, the exact mathematical result rounded
once to the format. Any implementation of these formats can run them; the
expected values do not come from g_math. They are computed by
`verify/make_conformance.py` with mpmath (two working precisions 200 bits
apart, the precision doubled until the result is clear of every rounding
boundary) and exact integer arithmetic.

55,200 vectors: 35,200 on eight binary formats, 20,000 on four decimal scales.

## Files

| File | Format |
| --- | --- |
| `binary/Q<i>.<f>.tsv` | two's complement word of `i + f` bits, value = word / 2^f. Q22.10, Q16.16, Q8.24, Q2.30 (32 bits), Q32.32, Q64.64, Q128.128, Q256.256 |
| `decimal/D<d>.tsv` | signed 128-bit integer, value = integer / 10^d. d = 2, 9, 19, 28 |
| `MANIFEST` | SHA-256 and case count of each file |
| `VERSION` | the corpus version |

Lines starting with `#` are comments. Every other line has four
tab-separated fields:

```
function    x    y    expected
```

- `x`, `y`: the arguments as raw integers of the format. Binary words are
  big-endian hexadecimal, two's complement, the full width of the word
  (`ffffffff` is -1 unit at 32 bits). Decimal integers are written in decimal.
  `y` is `-` for a function of one argument.
- `expected`: `ok:<raw>` in the same notation, or `err:<kind>`.

## Functions

| Name | Meaning | Notes |
| --- | --- | --- |
| `add`, `sub`, `neg` | exact | `neg` binary only |
| `mul`, `div` | exact product or quotient, rounded once | |
| `exp ln sqrt sin cos tan atan asin acos sinh cosh tanh asinh acosh atanh` | the function of `x` | |
| `atan2` | `atan2(x, y)`: `x` is the ordinate | |
| `pow` | `x^y`, positive `x` only | binary only |

## Rounding

- Binary formats: to nearest, a tie toward +infinity.
- Decimal scales: to nearest, a tie to even.

Among these functions a tie can only occur for `mul`, `div`, `sqrt` and
`pow`; elsewhere the result is never exactly half way.

## Errors

| Kind | When |
| --- | --- |
| `DomainError` | `ln(x <= 0)`, `sqrt(x < 0)`, `asin` / `acos` of `|x| > 1`, `acosh(x < 1)`, `atanh(|x| >= 1)`, `atan2(0, 0)` |
| `DivisionByZero` | `div` by zero |
| `TierOverflow` | the rounded result does not fit the format |

A result that rounds to zero is `ok` with a zero word, not an error. The
domain is decided on the raw integers (`|x| > 1` means `|raw| > raw of 1`).

## Which arguments

Binary: for each function and format, 200 arguments, half drawn from the
whole word (a uniform bit length, then uniform bits) and half within a few
units of the ends of the word, zero, one, the powers of two and the multiples
of pi/2. Arithmetic uses the argument pairs of `pow`.

Decimal: for each function and scale, 250 arguments of magnitude below 1000
(uniform in the number of digits) and a few units around 0, 1, -1, 1/2, 2, 3,
1/4 and 1/10. Version 1 does not test decimal arguments beyond that range.

## Running it

- g_math: `cargo test --release --test conformance` (`tests/conformance.rs`).
- Another implementation: read a file, call the function on the raw
  integers, compare the raw result or the error kind with `expected`. A
  runner is about a hundred lines.

## A second implementation

`runners/decimal_scaled/` runs the decimal files against the decimal-scaled
crate (`D38<SCALE>`, its strict integer-only functions, half-to-even), pinned
to commit e6c7497. Measured 2026-12-09, 20,000 vectors:

| Outcome | Vectors |
| --- | ---: |
| the same value | 17,103 |
| no value where the corpus has an error | 2,311 |
| a value where the corpus has an error | 509 |
| no value (a panic) where the corpus has one | 76 |
| a different value | 1 |

The differences, each checked against the corpus value by a separate
computation:

- `sqrt` of a negative argument returns 0 (452 vectors); the corpus has
  `DomainError`. A difference of error policy.
- `div_with` returns a wrapped value where the quotient is beyond 128 bits
  (57 vectors at scales 19 and 28); the corpus has `TierOverflow`.
- `tanh` panics for large arguments (76 vectors, for example `tanh(786.29)`
  at scale 2, whose value is 1.00), and returns 0 for `tanh(64.61...)` at
  scale 19, whose value rounds to 1.
- `checked_mul` and `checked_div` round toward zero by their contract, so the
  runner calls `mul_with` / `div_with` with `HalfToEven`.

On every other vector the two implementations and the oracle agree.

```
cd conformance/runners/decimal_scaled && cargo run --release
```

## What stands behind the expected values

- `verify/make_conformance.py` regenerates the corpus byte for byte from a
  pinned seed (CI job `conformance-corpus` checks that).
- The binary oracle is the one of `verify/check_fixed_samples.py`.
- The decimal oracle is checked against the golden tables of the
  decimal-scaled crate, which were produced by other code:
  `verify/check_conformance_oracle.py` recomputes their 8,364 lines for these
  functions at scales 9, 19 and 28 and agrees on every one.

## Versioning

The version changes when the format of the files, the meaning of a field or
the set of files changes. Adding vectors to a later version does not change
earlier files' meaning; the `MANIFEST` pins the exact bytes of each version.
