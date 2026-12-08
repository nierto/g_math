# verify: gates with an outside oracle

Not published. Each binary writes what the library computed for a seeded
corpus; a Python script recomputes it with mpmath and judges. No floating
point decides anything on either side.

## Bound soundness of `Mpf`

Every correctly rounded result of the crate is decided from a value with an
error bound: the rounding is taken only when the bound keeps the value clear
of a rounding boundary, and the precision is raised otherwise. The claim
"correctly rounded" is therefore exactly as true as the bounds are sound. A
bound that is too small misrounds silently, and only on inputs that also sit
next to a boundary, so tests of final results seldom see it.

`mpf_bounds` dumps, for every `Mpf` operation and function at all seven
capacities (128 to 4,160 bits), the value and the bound it claims.
`check_mpf_bounds.py` checks that the exact value lies inside the bound:

```sh
cd verify
cargo build --release
target/release/mpf_bounds 20261208 400 > /tmp/mpf.tsv     # seed, cases per function and capacity
python3 check_mpf_bounds.py /tmp/mpf.tsv                  # needs mpmath 1.3.0; exit 1 on a violation
```

What is drawn: exact dyadic arguments over the whole magnitude range, the
edges of every domain (`1 - 2^-k` for asin, acos and atanh, `1 + 2^-k` for
acosh and ln), arguments within `2^-f` of the multiples of pi/2, and
arguments that carry a bound of their own (`x / 3`, `sqrt|x|`), which is
what exercises the propagation rules.

What is checked:

- `|value - exact| <= bound` for every result, `value == exact` where the
  result claims to be exact;
- an `Err(Domain)` only where the exact argument is outside the domain;
- that the oracle itself was finer than the bound it judged by `2^-64`
  (each reference is computed at two precisions; a case that cannot be
  resolved is reported, never passed).

The report also gives, per function, the widest bound in units of the
result's last place and the least room the true error left below its bound.

The gate was checked against three deliberate defects in `mpf.rs`, each of
which it reports: the propagated argument error dropped from `exp` (seen
through `pow`), the rounding bound of every operation understated four
times, and the smaller term dropped from a sum of bounds.

What it does not cover: the compute-tier engine margins of
`fixed_point::exact::fast` (measured, tested against `Mpf` in the crate's
own tests), and the rounding decision `round_to_raw` itself.
