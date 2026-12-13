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

What it does not cover: the rounding decision `round_to_raw` itself, and
the compute-tier margins, which the next gate tests.

## The conformance corpus

`conformance/` holds test vectors any implementation of these formats can
run; `conformance/README.md` is its specification.

```
cd verify
cargo build --release --bin fixed_samples
target/release/fixed_samples 20261208 200 > dump.tsv
python3 make_conformance.py dump.tsv 4                          # rewrites ../conformance byte for byte
python3 -I check_conformance_oracle.py <decimal-scaled checkout> 4   # the decimal oracle against a second source
cd .. && cargo test --release --test conformance               # g_math against the corpus
```

`make_conformance.py` takes only the arguments from the dump; every expected
value is computed there. `check_conformance_oracle.py` recomputes the golden
tables of the decimal-scaled crate (pinned commit e6c7497) with the same
oracle and fails on any disagreement.

## The panic contract

CONTRACT.md section 8: a function that returns `Result` or `Option` does not
panic for any value of its arguments (shape preconditions aside).

```
cd verify
cargo build --release --bin panic_sweep
target/release/panic_sweep 20261208 2000 > sweep.out      # seed, cases per scalar function and format
python3 check_panic_sweep.py sweep.out
```

`panic_sweep` calls every fallible public function under `catch_unwind` with
seeded arguments of valid shape and arbitrary value, at eight binary formats
and four decimal scales, and prints one `swept` line per function and one
`PANIC` block per function and panic site (with the inputs; set
`PANIC_SWEEP_TRACE=1` for the library frames). `check_panic_sweep.py` reads
the list of fallible public functions from the source and fails when one
panicked and is not listed as `may-panic` in `panic_sweep.exempt`, or is
neither swept nor listed there as `not-swept`. A `may-panic` line is a known
breach waiting for its fix; the list is empty.

2,000 cases: about 1.7 million calls, 50 seconds. `PANIC_SWEEP_ORDINARY=1`
keeps every value at magnitude about one or less (a panic then is a panic on
an ordinary input); `PANIC_SWEEP_ONLY=<text>` calls only the functions whose
id contains the text, on the inputs of the full run.

## Results and compute-tier margins of `Fixed<S, F>`

A transcendental of `Fixed<S, F>` computes one tier above storage (`2F`
fraction bits on the next wider word) and rounds that value to storage when
it lies farther from a rounding boundary than a margin; otherwise the
1000-bit path decides. The margins were calibrated by measurement, not
derived. This gate tests them, and the results, on a sample:

```sh
cd verify                                                   # .cargo/config.toml here sets --cfg gmath_verify
cargo build --release --bin fixed_samples
target/release/fixed_samples 20261208 4000 > /tmp/fixed.tsv   # seed, cases per function and format
python3 check_fixed_samples.py /tmp/fixed.tsv 4               # mpmath 1.3.0, 4 processes; exit 1 on a failure
```

What is drawn, for 17 functions (the 15 of one argument, `atan2`, `pow` on
a positive base) at Q22.10, Q16.16, Q8.24, Q2.30, Q32.32, Q64.64, Q128.128
and Q256.256: half the arguments from the whole range of the word (a
uniform bit length, then uniform bits), half within a few units of the
ends of the word, zero, one, every power of two, the multiples of pi/2, and
the arguments where `exp`, `sinh`, `cosh` and `tanh` reach the top of the
format.

What is checked:

- every `ok` result is the storage value nearest the exact one;
- `DomainError` exactly when the argument is outside the domain,
  `TierOverflow` exactly when the correctly rounded value is outside the
  word, and no panic;
- for every call the compute tier decided, its value is within its margin
  of the exact one. `--cfg gmath_verify` compiles a hook into
  `Fixed::settle` that records the value, the margin and the decision
  (`src/fixed_point/imperative/verify_hook.rs`); a released build has none
  of it.

The report gives, per function and format, how often the compute tier
decided and how much of its margin the worst case used.

A sample cannot show that no argument is wrong: with no failure in `n`
cases, up to about `3 / n` of the arguments could still be (95 percent
confidence). The margin check is what makes a sample worth more than that
for the compute tier: a margin with room on every sampled argument fails
only if the engines' error has a spike the sample never touched.

The gate was checked against a deliberate defect (every margin 8 to 16
times smaller): 11 margin violations in 136,000 cases, on a sample where
every result was still correct.

What it does not cover: `pow` on a base that is not positive, the fused
pairs (`try_sincos`, `try_sinhcosh`), compute-precision arguments inside
canonical chains (`exact::fast`, tested against `Mpf` in the crate's own
tests), and formats other than the eight.

## Kernel samples

The vector and fused kernels are not transcendentals of one argument, so the
gate above does not reach them. This one does:

```sh
cd verify
cargo build --release --bin kernel_samples
target/release/kernel_samples 20261209 300 > /tmp/kernels.tsv   # seed, cases per kernel and format
python3 check_kernel_samples.py /tmp/kernels.tsv 4              # mpmath 1.3.0, 4 processes; exit 1 on a failure
```

What is drawn, at the same eight formats: vectors of 1 to 40 entries from
the whole range the result can hold and from small magnitudes, score vectors
of 1 to 12 entries of magnitude up to about one, and single arguments from
the whole word.

What is called: `fused::dot`, `FixedVector::dot`, `dot_precise`,
`length_squared`, `fused::sqrt_sum_sq`, `length`, `length_fused`,
`fused::euclidean_distance`, `distance_to`, `metric_distance_safe`,
`fused::euclidean_distance_squared`, `fused::dot_many` (and `_into`),
`FixedMatrix::mul_vector`, `fused::dot_many_scaled` (and `_into`),
`fused::softmax`, the softmax mix in its six public forms, `fused::silu`,
`fused::rms_norm_factor`, `fused::inv_sqrt_sum_sq`, `Fixed::try_inv_sqrt`,
`fused::mobius_denominator_sq`.

What is checked: the exact value is recomputed in Python, by integer
arithmetic for the sums of products and their square roots, by mpmath for
the rest. `BOUND` in the checker gives each kernel's class: 0 means every
result must be the nearest value (ties toward +infinity), 1 means within one
unit of it. An error or a panic is accepted only where the exact result does
not fit the format, with one documented exception: the softmax kernels
return `TierOverflow` when the sum of the exponentials leaves the compute
tier, which on Q2.30 happens from eight nearly equal scores. The run prints
the largest distance from the exact value per kernel and format, in storage
units.

## Surface samples

The same method for the functions the two gates above do not reach:

```sh
cd verify
cargo build --release --bin surface_samples
target/release/surface_samples 20261210 300 > /tmp/surface.tsv   # seed, cases per function and format
python3 check_surface_samples.py /tmp/surface.tsv 4
```

Ten formats: the eight above and two coarse ones, Q30.2 and Q26.6, where a
decimal test literal is not representable and only raw words say what a
function does.

What is called: `fused::entropy`, `fused::sigmoid_mul`,
`FixedVector::normalized`, `cross`, `derived::frobenius_norm`, `norm_1`,
`norm_inf`, `FixedMatrix::trace`, `derived::determinant`, `inverse`, `solve`,
`condition_number_1`, `Moebius::apply`, `compose`, `determinant`,
`cross_ratio_1d`.

What is checked: the exact value is recomputed with `fractions.Fraction`
wherever it is rational (everything except entropy, the sigmoid product, the
normalised vector and the Frobenius norm, which use mpmath or an integer
square root). `BOUND` gives each function's class as in the kernel gate;
`None` means measured and printed only (the solvers and the condition
number, whose error depends on the matrix). An error is accepted only where
the exact result does not exist or does not fit, except for `REFUSAL_OK`.

## Geometry samples

```sh
cd verify
cargo build --release --bin geometry_samples
target/release/geometry_samples 20261210 300 > /tmp/geometry.tsv
python3 check_geometry_samples.py /tmp/geometry.tsv 4
```

The closed-form maps of `Sphere` and `HyperbolicSpace` (`distance`,
`log_map`, `exp_map`, `parallel_transport`) and of `SO3` and `SE3`
(`rodrigues_exp`, `rodrigues_log`, `se3_exp`, `se3_log`, `exp_map`,
`log_map`, `distance`, the SO(3) transport) at nine formats, on points near
the manifold, rotation vectors up to about 3.4 radians (both branches of the
logarithm) and the degenerate inputs (the same point twice, the antipode, a
zero tangent or twist). The checker header lists the formula of each map;
every component must be the nearest value.

These maps round once through the exact tree evaluation and return the
compute-tier result if no stage of it decides. The dump records which stage
answered each call (`verify_hook::take_exact`, compiled only under
`--cfg gmath_verify`), and the checker fails if any call was undecided: the
fallback has to stay unused.


## Speed measurements

The figures quoted in the changelog and the README were taken on an Intel Core i7-7700 (4 cores / 8 threads, 3.6 GHz, AVX2), 62 GB, Ubuntu 22.04 (Linux 5.15), rustc 1.94.0, release profile with `opt-level = 3`, `lto = true`, `codegen-units = 1` and the default target CPU; single thread, best of five batches.

- `speedcmp/` (its own crate): nanoseconds per call for about fifty operations at four formats, the published 0.7.8 beside the tree in one process, best of five batches. `cd verify/speedcmp && cargo run --release > speed.tsv`. `cargo run --release --bin consumer` times the kernels inference and geometry consumers call on their hot paths, at Q22.10 and Q16.16.
- `src/bin/exact_stages.rs`: where the exact tree evaluation spends its time. For each slow operation it prints the stage attempts of `exact::settle` (0 the compute tier, 1.. the `Mpf` capacities) and their nanoseconds. `GMATH_SKIP_FAST=1` defers the compute tier for every formula and `GMATH_SKIP_FAST=0` for none, overriding `Formula::precision_first` (an experiment switch that exists only under `--cfg gmath_verify`). `GMATH_NO_F128=1` leaves out the native 128-bit stage and `GMATH_F128_BITS=n` sets the working precision it reports; `GMATH_MPF_COUNTS=1` prints the `Mpf` operations per call (sums, products, quotients, roots, dot products and their terms).
- `src/bin/so3_route.rs`: SO(n) at n = 3 beside the SO(3) closed form, results compared bit for bit and both timed (they use different coordinates and do not agree).
