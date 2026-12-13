# Changelog

All notable changes to gMath will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.8.0] - 2026-12-13

Correctness release. Every public item now carries a stated guarantee backed by a gate against an independent oracle (`GUARANTEES.md`), and the defects those gates found in 0.7.8 are fixed. Results change in places and some calls now return an error: read `docs/UPGRADING_0.8.md` first.

### Documentation

- **README rewritten.** It now leads with what the crate guarantees and how that is checked, has runnable examples for each layer (compiled as doc tests), a format table, and current speed figures and limits; the release history moved to the changelog and the upgrade guides.
- `docs/UPGRADING_0.8.md`; the linear-algebra and geometry guides state the 0.8 guarantees.

### Fixed

- **`exp` at Q32.32 below -40 computed outside its rounding margin.** The Q64.64 engine that format computes on returns 0 below -40 (its documented cut-off) where the value is still up to 78 compute units; the rounding step assumes an engine within 68. Below -40 the wider engine now answers. No stored result changes (the result is 0 there); found by a fresh CI seed of the sample gate as a margin violation with every output correct. `wide::exp_q64` keeps its documented cut-off. Pin: `q32_32_exp_below_minus_forty_stays_within_its_margin`.

- **The published crate can build its own lib tests again.** `exclude = ["tests/", ...]` was unanchored, so it also dropped `src/**/tests/` from the package and the 0.7.8 crate failed with E0583 on `cargo test --lib`. The patterns are now anchored at the crate root (`/tests/`, ...). `/.cargo/` and `/geodeploy.yaml` are no longer packaged.

- **`Fixed::try_from_str` no longer writes the ambient routing mode.** For a non-decimal literal (hex, binary, ternary, a fraction, a named constant) it set the mode to binary:binary, evaluated, and restored it. Under `no_std` the ambient mode is one value for the whole process, so other threads computed in binary mode meanwhile (6 lib tests failed whenever the `no_std` suite ran in parallel; they passed on one thread). Under `std` a panic in between left the thread's mode changed. The literal is now evaluated with the mode as an argument; results are unchanged.

- **`exp`, `sinh`, `cosh` and `tanh` at |x| >= 2^127 on Q128.128 and Q256.256.** The wide `exp` engines narrowed the argument's integer part to 128 bits before testing its range, so a huge argument was read as a small one: `exp(2^127)` returned 0 and `exp(-2^128)` returned 1 at Q256.256, `tanh(2^126)` returned -1, `sinh` of the minimum of Q128.128 returned 0. The range is now tested at full width: such an `exp` overflows (`TierOverflow`) or is 0.
- **`tanh` where it reaches 1.** Computed from `e^2x`, the quotient lost its margin once `1 - tanh x` was near a storage unit: at Q64.64 and x = 22.18 the result was 2 units above 1. It is now computed from `e^-2|x|`, which is at most 1.
- **`asin` and `acos` no longer panic near |x| = 1 on formats with few integer bits.** At Q2.30 every |x| from 0.992 up panicked ("division by zero in transcendental composition") because `x / sqrt(1 - x^2)` left the compute word; those arguments now go to the 1000-bit path. Affects `Fixed<i32, F>` from about F = 26 and the matching splits of the wider words.
- **`asinh` of the word's minimum** returned `TierOverflow` at every format; it returns the correctly rounded value.
- **`pow` where the result rounds to 0** (`x^y` with `y ln x` far below zero) returned `TierOverflow`; it returns 0, as `exp` does.
- **`pow` on formats whose compute word cannot hold `ln x`** (Q2.30: `|ln x| < 8` fits, `ln 2^-30` is -20.8) used the saturated logarithm and returned a wrong value without an error. Those arguments now go to the 1000-bit path; the canonical evaluator's compute tier had the same unguarded `ln` and leaves it undecided now.

- **`schur_decompose` no longer panics at Q2.30.** The exceptional shift formed 3/4 and 7/16 as quotients of the compute-tier integers 3, 4, 7 and 16; the compute word of a format with two integer bits holds integers below 8, so any matrix whose iteration reached an exceptional shift panicked ("make_compute_int: integer outside the realtime compute range") inside a function that returns `Result`. The constants are now ratios of one, the same values wherever the old form worked. Found by the determinism certificate; pinned by `tests/schur_narrow_integer_validation.rs` (400 seeded matrices: 391 decompose within 2 units, 9 return an error).

- **Fallible functions that panicked instead of returning their error.** Found by the panic sweep (below); each now returns `Err`, with the same value as before wherever it returned at all:
  - `matrix_exp` (and `matrix_pow` through it) at Q2.30 for every matrix of 1-norm 0.5 or more: the scaling loop formed the value 2, which the format cannot hold.
  - `matrix_exp`, `matrix_log`, `matrix_pow` on matrices whose norms or products leave the compute tier (every format).
  - `derived::determinant` where the determinant leaves the format; `derived::condition_number_2` where the ratio does; `derived::condition_number_1` on an entry at the compute word's minimum.
  - `eigen_symmetric` on an eigenvalue equal to the word's minimum; `schur_decompose` on shift products beyond the compute tier; `LUDecomposition::refine` on a residual beyond it.
  - `evaluate_sinhcosh` / `evaluate_sinhcosh_in` on the compute word's minimum.
  - `fused::rms_norm` / `rms_norm_in_place` on an epsilon term beyond the compute tier (Q32.32), through `FixedNum::compute_mul_div_int`, which panicked on an intermediate product beyond the compute tier on the 64-bit and wider words. The same kernel on 32-bit words formed `2 * c * num` in 128 bits and wrapped for `c = num = i64::MIN`; it now rounds from the floored quotient and its remainder.
  - `FixedNum::compute_div_count` read a count above `i64::MAX` as a negative divisor (`n as i64`); it is now exact on Q32.32 and an error on the wider words.
  - **The geometry layer, 54 functions** (20 of them panicked on ordinary inputs, not only on overflow): the Christoffel, Riemann, Ricci, scalar and sectional curvatures and `geodesic_integrate` / `parallel_transport_ode` (a metric evaluated at a bad point, such as the hyperbolic half-plane at `y = 0`, panicked inside the provider); `rk45_integrate`; the `SphereMetric` and `HyperbolicMetric` closed forms; `EuclideanSpace`, `HyperbolicSpace`, `SPDManifold`, `Grassmannian`, `StiefelManifold` and `ProductManifold` maps; the `SO3`, `SE3`, `SOn`, `GLn`, `On` and `SLn` exponential, logarithm, distance, transport, inverse and adjoint maps; the trivial and vector bundles' lifts and transports and `vector_bundle_curvature`; `projective::from_homogeneous` and `stereo_project`; `MoebiusComplex::apply` on the compute word's minimum (a width assertion that rejected a product which fits).
- **`geodesic_integrate` no longer continues after a failed right-hand side.** When the Christoffel symbols could not be evaluated at a step, the geodesic equation returned a zero derivative and the integration went on along a wrong path, returning `Ok`. It now returns the error. `geodesic_integrate` with `num_steps = 0` returns `Err(DivisionByZero)` (it panicked). `GeodesicOde::eval`, the infallible form, panics instead of returning zeros.
- **`Rk45Config::new`** panicked when `16 * h_init` left the format; the step cap is then the largest value of the format.
- **`SphereMetric::scalar_curvature_closed_form`** panicked on formats whose compute word cannot hold the value 2 times `1 / r^2` formed as `2 / r^2`; the closed forms of both built-in metrics return `None` where a symbol leaves the format (the numerical path then reports the error).

- **Norms and distances rounded their square root twice.** `fused::sqrt_sum_sq`, `fused::euclidean_distance`, `FixedVector::{length, try_length, length_fused, distance_to, metric_distance_safe}`, `EuclideanSpace::distance` and the manifold norms built on the same kernel took the root at the compute tier and rounded it again to storage. Where the true root lies just below a half, the compute-tier root landed exactly on the half and the second rounding took it one unit up: about one vector in `2^F` (`|(3584, 1984)|` raw at Q22.10 is 4096.4999, was returned as 4097). The candidate is now corrected against the exact sum of squares (`r^2 - r < N <= r^2 + r`), so every one of these is correctly rounded. Results change by one unit on those inputs only.
- **`FixedVector::normalize` / `normalized` rounded twice.** Each component was divided by a length that was itself rounded, which put it on the wrong side of a half about once in 1,500 components (`(-4, 9, 1, -22)` raw at Q30.2: the second component is 1.4922 units, returned as 2). The quotient is now corrected exactly against the sum of squares.
- **`fused::sigmoid_mul` at large `|x|`.** The sigmoid carries a few units of error at its working tier and the product multiplies that by `|x|`: one unit off for large values (2 of 300 sampled calls at Q64.64). Where the product lies within that error of a rounding boundary the 1000-bit path now decides, at every format, so the function is correctly rounded for every `x`. Those calls are slower.
- **`derived::condition_number_1` is correctly rounded.** It took the 1-norm of an inverse that had already been rounded to the compute tier, so about 3 results in 100 were not the nearest value (8 units off at Q30.2). The value is now evaluated through the exact tree evaluation (`fixed_point::exact`): elimination, column sums and the product with a carried error bound at the compute tier, and at growing precision where the result lands too close to a rounding boundary. A well-conditioned matrix is decided at the first stage; an ill-conditioned one costs more. On formats with few integer bits it now returns values where the intermediate inverse used to overflow.
- **`matrix_exp`, `matrix_sqrt`, `matrix_log` and `matrix_pow` are correctly rounded** (nearest, ties toward +infinity, for the matrix as given); they were within 1 unit, `sqrt` and `pow` with about 5 entries in 10,000 not the nearest value. Each is a formula over the exact tree evaluation, run with a carried error bound at the compute tier first and at higher precision where an entry lands too close to a rounding boundary. `exp`: a Taylor polynomial of `A / 2^s` whose remainder is bounded from the bit lengths of the entries, squared `s` times; a nilpotent matrix ends the series exactly. `sqrt`: a fixed number of inverse-root Denman-Beavers steps gives a rational function `Z` of the matrix, so `sqrt(A) = A Z (Z^2 A)^(-1/2)` holds exactly, the last factor by a binomial series whose remainder is bounded by a norm the evaluation certifies. `log`: `2^j log(A^(1/2^j))` on such roots, then the series of `log(I + Y)`. `pow`: the three as one evaluation with one rounding (`p = -1` is `derived::inverse`). Gate: the surface gate holds all four to the nearest value and fails on a call no precision decides (about 130,000 entries per seed, five seeds, no miss, none undecided). Where the certificate is not reached (an eigenvalue on the closed negative axis) the previous iteration answers as before. Cost beside the previous forms, which the compute-tier callers keep (`verify/src/bin/exact_cost.rs`, orders 2 to 16): `exp` 2 to 5 times on the 64-bit and wider words and 8 to 17 on the 32-bit word; `sqrt` 1 to 8 and 5 to 19; `log` and `pow` 3 to 14 and 9 to 24. The exact solver's fraction-free elimination is now used on exact entries only: on entries that carry a bound it multiplied the bounds up and left an order-8 logarithm undecided until 1088 bits (250 to 540 times the cost).
- **The certified matrix functions are faster** (same values: the gates hold them to the nearest value before and after). Every matrix product is a fused dot product per entry (`exact::Num::dot`: the products exact on one accumulator, one rounding and one bound; `Mpf::dot` is new, the compute tier uses the crate's exact accumulator), the series are evaluated by Paterson and Stockmeyer's scheme (about `2 sqrt(m)` products for degree `m`), and with long series cheap the exponential scales less and the logarithm takes fewer square roots. Cost beside the previous compute-tier forms, orders 4 and 16 (`verify/src/bin/exact_cost.rs`): `exp` 1 to 2 times on the 64-bit and wider words (it was 2 to 5) and 5 to 6 on the 32-bit word (8 to 17); `log` and `pow` 1 to 5 (3 to 14) and 5 to 10 (9 to 24); `sqrt` 1 to 2 (1 to 8) and 4 to 9 (5 to 19).
- **The Grassmannian maps are correctly rounded and no longer use the SVD.** `exp_map`, `log_map`, `distance` and `parallel_transport` are matrix functions of the frames as stored: `Q cos(S) + D sinc(S)` with `S^2 = D^T D` (power series in `D^T D` with bounded remainders); `L h(L^T L)` with `L = (Q2 - Q1 M) M^-1` and `h(x) = atan(sqrt x) / sqrt x` (half-angle steps on certified roots, then a series); the Frobenius norm of that logarithm; and the closed form of the transport on `(I + L^T L)^(1/2)`. Gate against mpmath on Gr(1..2, 3..4): 0 of about 8,400 components per map not the nearest value, none undecided. Before: `exp_map` up to 1.75 units off (9 percent of components not the nearest value), `log_map` up to 2.35 units at Q26.6 and about 1 elsewhere, the listed "within 1 unit" and the correctly rounded `distance` did not hold, and 20 of 1,600 `exp_map` calls returned `PrecisionLimit` from the SVD for a tangent whose result fits.
- **Projective maps and fiber bundles gated against exact rationals.** The surface gate now checks `from_homogeneous`, `projective_transform`, `projective_transform_homogeneous`, `compose_projective`, `cross_ratio`, `stereo_project`, `stereo_unproject`, `MoebiusComplex::apply` / `compose`, `VectorBundle::horizontal_lift`, `parallel_transport_along` and `vector_bundle_curvature` (36,000 calls, ten formats). All were the nearest value except `VectorBundle::parallel_transport_along`, which rounded once per step at the compute tier: 92 of 6,017 components not the nearest value, up to 0.88 unit at Q30.2, although listed as correctly rounded. It is one exact evaluation of the discrete scheme now (no miss). Rows that only copy entries (the trivial bundle, projections and lifts, the Moebius inverses) are listed as structural. The surface checker computed the displayed distance of a rational result by converting the value to a float first, which lost a wide word's low bits (10^15 "units" beside an exact match at Q256.256); it subtracts exactly now. No verdict depended on it.
- **`evaluate_sincos` / `evaluate_sinhcosh` (and `_in`) return the nearest value.** The pair evaluators rounded the fused compute-tier pair directly and skipped the exact settling `evaluate` applies, so an output could be one unit off (`evaluate_sinhcosh(0.459459459)` at Q24.8: cosh 284 units, exact 283.4999). Each output is now settled like the single function; pin `pairs_equal_the_separate_functions` at every format including the splits.
- **Speed, with every result unchanged** (about 1.7 million seeded calls through the build before and after give byte-identical outputs; `verify/speedcmp` against 0.7.8 on a quiet machine):
  - *Stage order per formula.* `exact::Formula::precision_first`: a formula built on a matrix logarithm starts at the `Mpf` stage and tries the compute tier last (a failed compute-tier attempt cost more than the stage that decided). `matrix_log` / `matrix_pow` and the SPD `log_map` / `distance`: 4.9 -> 4.2 times the 0.7.8 time at Q16.16, 5.7 -> 3.4 at Q32.32, 2.9 -> 1.2 at Q64.64, 1.0 -> 0.5 at Q128.128. SO(n) / GL(n) / SL(n) maps: 2.6-3.1 -> 1.3-1.5 at Q64.64, 1.7-1.9 -> 0.6 at Q128.128. Grassmannian `log_map` / `distance`: 10-15 -> 4-8.
  - *`evaluate` of one function of a stored binary value* answers from the imperative function directly (the compute-tier evaluation it replaced was discarded): 0.50-0.68 of the 0.7.8 time. Not `tanh` (its saturated result carries a shadow only the full path produces), not decimal operands, not two-argument functions.
  - *`evaluate_sincos` / `evaluate_sinhcosh` on a stored binary value* use the imperative fused pair (held bit for bit to the single functions at every format): 0.76-1.00 of the 0.7.8 time. On a decimal operand they remain 1.7-3.1 times slower than 0.7.8 (the price of the correct rounding fixed above).
  - *`FixedVector::normalize`* decides a component from a quotient with eight guard bits and runs the exact comparison only within two guard units of a rounding boundary: 1.2-1.7 -> 1.1 times 0.7.8.
  - *A native 128-bit floating stage for the 32- and 64-bit formats* (`exact/f128.rs`): `Mpf`'s first capacity written for exactly two limbs in one machine word, tried before it. A profile of the two-limb `Mpf` stage (operation counts times primitive costs) put nine tenths of its time in the arithmetic: about 80 ns per dot-product term, 53 ns per sum, 40 ns per product; the native word needs 23, 19 and 19. It decides 100% of the sampled SO(n) / GL(n) / Grassmannian logarithm maps and 99.5% of the SPD ones, and answers only with a rounded value (anything else goes on to `Mpf`). Against 0.7.8: `matrix_log` 4.2 -> 3.1 at Q16.16 and 3.4 -> 2.6 at Q32.32, SPD `log_map` 4.2 -> 3.1 / 3.1 -> 2.4, GL(n) `exp_map` 4.2 -> 3.1 / 3.2 -> 2.4, Grassmannian `log_map` 8.0 -> 6.0 / 6.8 -> 5.0, `condition_number_1` of order 8 at Q16.16 17.9 -> 13.5. Outputs byte-identical to the previous build on 1.35 million seeded calls; its bounds are tested against 1088-bit arithmetic (thirteen of fourteen planted defects fail the tests; the fourteenth, dropping the +1 of the 32-bit magnitude bound, is below what a test can see).
  - *32-bit formats, three further changes* (outputs byte-identical to the previous build on 810,000 seeded calls): (1) stage order: below 16 fraction bits every elimination and matrix function goes to the native stage first, from 16 the longer ones do (matrix square root, SPD `exp_map` / transport, Grassmannian transport, `determinant` / `condition_number_1` of order 8 and up); (2) the native stage reports a working precision of word + fraction bits + 24 (72 at Q16.16) for formulas to size series and root counts by, while computing with all 128 bits (it still decides 96-100% of the logarithm maps at every 32-bit format); (3) its division is two digits of Knuth's algorithm D on native words (tested against the 256-bit word division). Against 0.7.8 at Q16.16, before -> after: `matrix_sqrt` 3.1 -> 1.9, SPD `exp_map` 3.9 -> 2.2, `matrix_log` 3.1 -> 2.7, SPD `log_map` 3.1 -> 2.8, SO(n) `log_map` 3.6 -> 3.0, Grassmannian `log_map` 6.0 -> 4.6, `determinant` of order 8 9.2 -> 4.4, `condition_number_1` of order 8 13.5 -> 8.5. Tried and not adopted: routing SO(n) at n = 3 to the SO(3) closed form (2.5-6 times cheaper, but the two use different coordinates: 0 of 400 results equal; `verify/src/bin/so3_route.rs`).
  - *`Formula::needs_engines`*: a closed form on the engines (sphere, hyperbolic space, SO(3) / SE(3), the softcap family) skips the native stage, which has no engines and could only decline (it cost those maps 0.1 to 2.5 us per call on the 32-bit formats; found by `verify/speedcmp --bin consumer`).
  - *Consumer kernels* (`verify/speedcmp/src/bin/consumer.rs`: 34 kernels at Q22.10 and Q16.16: activations, normalisation, attention kernels, the Q64 engines, closed-form manifold maps, decompositions): within 5% of 0.7.8 except `rms_norm_factor` (1.38 at Q22.10, 1.02 at Q16.16) and `normalize` of 64 components (1.30 at Q22.10, 1.05 at Q16.16).
  - Still slower than 0.7.8: `determinant` / `condition_number_1` of order 8 at Q16.16 (4.4 / 8.5 times), `solve` of order 8 (1.6-3.4), the logarithm maps on 32-bit words (2.0-3.0), SPD `exp_map` at Q32.32 (3.5), the Grassmannian logarithm (3.5-5).
- **Speed measurement tools (no library change):** `verify/speedcmp` times 0.7.8 beside the tree; `verify/src/bin/exact_stages.rs` prints the per-stage cost of the exact evaluation (attempt timing is compiled only under `--cfg gmath_verify`).
- **`least_squares` with dependent columns is `Err(DivisionByZero)`.** Where `A^T A` is proven singular there is no unique minimiser; the QR form used to answer and could return numbers left by its rounding (a 4x3 system at Q30.2 on a fresh CI seed). BEHAVIOUR CHANGE for rank-deficient systems that happened to return a value.
- **`rank`, `nullspace`, `pseudoinverse`, `condition_number_2` on coarse formats.** The default singular-value threshold `max(m, n) * 2^(-F/2) * sigma_max` was above `sigma_max` itself once `max(m, n) * 2^(-F/2) >= 1` (order 4 at two fraction bits): every matrix had rank 0 and the zero pseudoinverse (`rank(identity(4))` was 0 at Q30.2). The threshold is now never more than `sigma_max / 2` (and, as before, never less than one quantum). Unchanged wherever the old threshold was below that (every format with `max(m, n) < 2^(F/2 - 1)`).
- **`evaluate_matrix` rounds the whole expression once.** A canonical matrix expression (sums, products, scalar multiples, transposes, inverse, exponential, root, logarithm, power) is one exact tree evaluation with one rounding per entry; it was a compute-tier chain. Where no precision decides, the chain answers with its roots and logarithms verified against their arguments. Gate: four chains against exact rationals and mpmath, about 49,500 entries, no miss.
- **`pseudoinverse`, `pseudoinverse_with_threshold` and `LUDecomposition::refine` are correctly rounded where a rational answer exists.** A matrix whose singular values above the threshold number `min(m, n)` has the pseudoinverse `(A^T A)^-1 A^T` (or `A^T (A A^T)^-1`), through the exact evaluation; a rank-deficient one keeps the SVD sum. An SVD that does not converge no longer fails a full-rank matrix (2 of 5,400 sampled calls returned `PrecisionLimit`). `refine` returns the correctly rounded solution, which is what refinement converges to. Gate: about 30,000 pseudoinverse entries and 6,700 refined components against exact rationals, no miss.
- **Wrappers pinned to what they wrap:** the canonical pair evaluators (`evaluate_sincos`, `evaluate_sinhcosh` and their `_in` forms) are bit-identical to the separate functions at every format; `Fixed::sincos_wide_q64` is `wide::sincos_q64` rounded once; `softcap_top_k` equals softcapping every logit and sorting; `PrincipalBundle::verify_cocycle` is the largest entry deviation of the rounded products; `ProductManifold::norm` is within 1 unit.
- **ODE integrators gated against their schemes and against true solutions** (`verify/src/bin/ode_samples.rs`, `verify/check_ode_samples.py`, CI job `ode-samples`). Two questions, kept apart. The scheme: RK4 and Stormer-Verlet are evaluated in exact rationals on linear systems (`x' = A x`; `q' = p, p' = -K q`), the state carried exactly and the right-hand side seeing it rounded to storage. `rk4_step` and `verlet_step` return the nearest value of that exact step on every gated case (13,554 outputs); `rk4_integrate` and `verlet_integrate` stay within 0.54 unit over up to 16 steps (52 of 22,590 outputs not the nearest: the state is carried at the compute tier, not exactly). The solution: against `expm(A) x0` at t = 1 the error of `rk4_integrate` falls by 15.3 to 16.9 from step 1/8 to 1/16 on the 601 runs above the rounding floor, and stays below the method's bound: fourth order. `monitor_invariant` reproduces the drifts of the trajectory it is given. No defect found.
- **`matrix_sqrt`, `matrix_log` and `matrix_pow` returned a value for a matrix that has no principal root or logarithm.** A matrix with an eigenvalue on the closed negative real axis (or zero) has none; the iteration returned the function of some other matrix with no error (`matrix_sqrt(diag(-1/4, 1))` came back as `diag(1/2, 1)`; present through 0.7.8). They return `Err(DomainError)` now, as the scalar functions do: a determinant that is certainly negative or zero proves a negative real or zero eigenvalue, and where the certified evaluation gives up for another reason the iteration's result is accepted only if it reproduces the matrix (the root squared, the exponential of the logarithm), which refuses matrices with an even number of negative real eigenvalues such as `diag(-2, -3)`. A matrix whose eigenvalues are merely close to that axis (a rotation 2.7e-7 past a half turn) keeps its value. `matrix_pow` with the exponents 0, 1 and -1 needs no logarithm and is unchanged. The group maps are covered the same way: the compute-tier logarithm behind the fallback of `SOn`, `GLn` and `SLn` (`exp_map`, `log_map`, `distance`, `lie_log`) is accepted only if its exponential is the composed element again, so `log_map` towards an element with two negative real eigenvalues is `Err(DomainError)` (it returned the coordinates of another matrix: pinned, and shown failing with the check switched off). **Behaviour change.** Found by CI's pinned surface sample once matrix orders 5 to 7 were in it (three 7 x 7 matrices at Q30.2 with one negative real eigenvalue); the checker, which had taken the real part of mpmath's complex answer as the expected value, now expects the refusal and verifies mpmath's root and logarithm by their defining properties.
- **The wide balanced-ternary products and quotients returned wrong values outside the tier.** `multiply_ternary_tq80_80` and `divide_ternary_tq80_80` returned the word's maximum or minimum, `multiply_ternary_tq320_320` and `divide_ternary_tq320_320` dropped the high words, and both divisions returned the maximum for a zero divisor; `UniversalTernaryFixed` at its top tier passed those values on as results. They panic now, like the sums and differences since 0.7.0, with fallible forms beside them (`multiply_ternary_tq320_320_checked` and `divide_ternary_tq320_320_checked` are new), and the top tier returns `TierOverflow` / `DivisionByZero`. **Behaviour change** for callers that relied on saturation. Inside the tier every result was and is the nearest value. Found by the new ternary gate (`verify/src/bin/ternary_samples.rs`, `verify/check_ternary_samples.py`, CI job `ternary-samples`): TQ40.40 to TQ320.320 against exact integers, 1,439 wrong of 54,000 calls before the fix (all outside the tier or zero divisors), 0 of 180,000 after.
- **`least_squares`, `inverse_spd` and `solve_spd` are correctly rounded.** The least-squares solution is rational in the entries (the normal equations `(A^T A) x = A^T b`) and goes through the exact evaluation; a rank-deficient system is answered by the QR form as before. The two SPD functions keep their Cholesky factorisation as the test for positive definiteness (and its error) and return the result of `inverse` / `solve`. Exact-rational gate: about 32,000 components, no miss. Tensors (`contract`, `outer`, `trace`, `symmetrize`, `antisymmetrize` on ranks 1 and 2), `FixedVector::outer_product`, `FixedMatrix::kronecker`, `Fixed::from_int` / `abs` are in the same gate (30,000 calls, no miss).
- **`DecimalVector::try_sum` / `sum` and `DecimalMatrix::try_trace` / `trace` failed on a partial sum.** They chained `try_add`, so a sum such as `-a - b + c` returned `TierOverflow` when `a + b` left the word although the total fits. They accumulate at 256 bits now and fail only when the total is outside the word. Found by the new decimal container gate (`verify/src/bin/decimal_samples.rs`, `verify/check_decimal_samples.py`, CI job `decimal-samples`): every function of `DecimalVector<D>` and `DecimalMatrix<D>` at D = 2, 9, 19, 28, both rounding modes, against exact integers; 408,000 calls on three seeds, no other difference.
- **The Stiefel maps are correctly rounded at every format.** `exp_map` (the QR retraction, as Gram-Schmidt on `Q + D`), `log_map`, `distance` and `parallel_transport` go through the exact evaluation. They were the nearest value except at the coarse Q26.6, where the compute tier has 12 fraction bits and its chained products missed 3 to 9 of about 8,200 components (up to 0.514 unit) although `log_map` and `distance` were listed as correctly rounded. Gate against exact rationals and Gram-Schmidt on St(1..2, 3..4): no miss, none undecided.
- **Work bounds and outcomes of the exact evaluation.** A certain overflow in any one output settles the call (SPD `exp_map` of `diag(1.16, 2^-16)` along `(0, 0, 0.05)` at Q32.32 has one entry near 2^4755; no precision bounded the small entries next to it below a unit, the call stayed undecided and the compute-tier form answered; it is `TierOverflow` now). Inputs with no usable answer are given up instead of climbing the precisions: a group map whose algebra element has a norm beyond twice the word's bits, a logarithm that needs more square roots than any matrix a format holds, a square root without its certificate after 64 steps at 1088 bits. Before these bounds the panic sweep ran 91 minutes on the group maps (54 seconds now). A given-up call has its own stage code, which the gates count as undecided. CI builds the split-format suite two compiler processes at a time (the targets peak at 7.7, 5.6, 3.5 and 2.7 GB; four at once took the 16 GB runner down).
- **The maps of `SOn`, `On`, `GLn` and `SLn` are correctly rounded** (nearest, ties toward +infinity): `exp_map`, `log_map`, `distance`, `lie_log` and the `SOn` / `On` transport are each one evaluation on the certified matrix functions (`lie_group::exact_forms::Group`: the exponentials, the product or inverse, the logarithm, the algebra's projection and, for the distance, the norm and root under one carried bound). Geometry gate against mpmath (orders 2 to 4): about 6,000 to 8,800 components per map and 1,350 distances per group, no miss, none undecided; about a quarter are decided at the compute tier. Before: several rows claimed correct rounding on compute-tier forms that were not (`SOn` 1 to 3 components in 4,900 not the nearest value). `On::distance` took the length of an already rounded `log_map` (two roundings); it is `SOn`'s now. `GLn` / `SLn::group_inverse` is `derived::inverse` (it was a compute-tier LU inverse). `distance` between a point and itself is zero. Where no certificate is reached (a rotation by pi) the compute-tier form answers as before. `GLn::adjoint` and `SLn::adjoint` (`g X g^-1`, rational in the entries) go through the exact evaluation as well; the gate checks them and `SOn::adjoint` against exact rationals (about 24,000 components, no miss).
- **`SPDManifold::exp_map`, `log_map`, `distance` and `parallel_transport` are correctly rounded** (nearest, ties toward +infinity): each is one evaluation on the certified matrix functions (`P^1/2`, its inverse, the inner exponential or logarithm and the outer products under one carried bound, one rounding). Geometry gate against mpmath, three seeds: about 28,500 components each for `exp_map`, `log_map` and `parallel_transport` and 6,300 distances, no miss, none undecided (about half decided at the compute tier). Before: 2 to 10 components in 3,210 not the nearest value on well-conditioned points, and far more on ill-conditioned ones, where "within 1 unit" did not hold: at Q22.10, `P = [[1202, 1], [1, 1]] / 1024` with tangent `[[13, 15], [15, 15]] / 1024` gave an `exp_map` 1,096 units from the exact value (found by the differential gate against 0.6.7, confirmed with mpmath; present through 0.7.8). The gate now samples points with condition numbers up to about 4^12 (one case in three): no miss there either. `log_map` and `distance` between a point and itself return zero directly. A matrix function whose iteration does not converge (an eigenvalue on the closed negative axis) is given up after twenty steps and answered by the previous form: such an input cost 180 ms at order 8 before the limit, 2 ms with it.
- **`SPDManifold::inner_product` and `norm` are correctly rounded.** `tr(P^-1 U P^-1 V)` is rational in the entries and its root one step away; they took the inverse at the compute tier first (about 4 results in 1,000 not the nearest value). They now go through the exact tree evaluation, sharing the elimination of `derived::solve`.
- **SO(3) and SE(3) between a point and itself.** `log_map`, `distance` and the SO(3) `parallel_transport` of two identical points went through every precision of the exact stage undecided (the relative rotation is exactly the identity, which two rounded exponentials cannot show) and then returned the compute-tier result: the right value, at the cost of the whole precision ladder, through a fallback nothing gated. Identical points are now answered exactly (zero, zero, the tangent), as on the sphere and the hyperboloid.
- **`parallel_transport` on `SOn`, `On`, `SE3`, `GLn` and `SLn` returned the tangent unchanged for any two points.** `SOn` and `On` now transport along the geodesic of the bi-invariant metric, `vee(G c^ G^T)` with `G = exp(log_map / 2)` at the compute tier (the map `SO3` has in closed form; within 1 unit, measured against mpmath). `SE3`, `GLn` and `SLn` have no bi-invariant metric, so no transport is defined without a choice these types do not make: they return the tangent between a point and itself and `Err(DomainError)` for two distinct points. **Behaviour change** for callers that relied on the identity.
- **`derived::solve` and `derived::inverse` are correctly rounded** (nearest, ties toward +infinity, every component, for the system as given). They returned the result of a compute-tier factorisation: within half a unit on well-conditioned systems at 10 or more fraction bits, but 9 units (`solve`) and 73 units (`inverse`) off on 9 x 9 matrices at Q30.2, and an error growing with the condition number everywhere. They now go through the exact tree evaluation: Gauss-Jordan elimination with a carried error bound at the compute tier, then fraction-free elimination at growing precision, which is exact for a solution of binary fractions (so a component exactly on a rounding boundary is decided) and sees a singular matrix as a column of exact zeros. Measured cost against `LUDecomposition::solve` / `inverse`, which keep the factorisation's result for callers that need the speed: 1 to 3 times on well-conditioned systems (11 times at 32 unknowns on Q16.16), 5 to 20 times on Hilbert matrices. Where the exact stage cannot decide (a component on a rounding boundary whose minors exceed about 4,000 bits) the factorisation's result is returned. `Scalar::inverse`, and through it the matrix Lie groups, use the same function.
- **`derived::determinant` is correctly rounded, and zero for a singular matrix.** It was the product of the pivots of a compute-tier factorisation: within a unit on well-conditioned matrices (17 of 2,994 sampled results not the nearest value) and `Err(DivisionByZero)` for a singular matrix, the 1 x 1 zero matrix included. It is now fraction-free elimination through the exact tree evaluation: a carried error bound at the compute tier first, then exact arithmetic at growing precision, which finds the determinant of a matrix of binary fractions without error, a tie and an exact zero included. Measured cost against the factorisation's determinant: 1 to 5 times up to 8 x 8, up to 13 times on ill-conditioned matrices on the 32-bit formats; `LUDecomposition::determinant` keeps the old method for callers that need the speed. Beyond about 4,000 bits of minors a determinant on a rounding boundary falls back to the factorisation's value.
- **The exact arithmetic reports a certain overflow as overflow.** `Mpf` rounding answered `Undecided` for a value far outside the format whenever its error bound exceeded one unit, so the exact stage climbed through every precision before giving up. It now returns `Overflow` as soon as the bound cannot bring the value back into the word. This also removes a wrong value: a canonical power far beyond the format (`2^123456.789` at Q128.128) came back as the format's maximum, because the undecided exact stage left the saturated compute-tier value standing; it is now `TierOverflow`. Found by the differential gate.
- **`fused::mobius_denominator_sq` rounded twice.** The product of the two squared norms was rounded to the compute tier and the sum again, which was one unit high where the sum then sat exactly half way (p = (20, -2, -5), q = (-6, 189, -50) raw at Q22.10: 1024.49966 units, returned 1025). The value is now formed exactly on the wide accumulator and rounded once. Found by a fresh seed of the kernel gate in CI; three samples ten times the CI size (744,000 calls each) then showed no other kernel claimed as correctly rounded with a miss.
- **`fused::silu` far below zero.** Where `e^-x` leaves the compute tier the function returned 0, although the value can still be thousands of units (Q8.24: 0 for every x below about -10.4, where silu(-11) is -3082 units); on the wide formats a huge negative argument returned a value near -0.01. Those arguments are now computed as `x e^x / (1 + e^x)`.
- **`fused::inv_sqrt_sum_sq`, `fused::rms_norm_factor` and `Fixed::inv_sqrt` / `try_inv_sqrt` on small arguments.** One was divided by a root held at the compute tier's fixed resolution, so the error grew as the radicand shrank, and `rms_norm_factor` also rounded the mean of a small sum at that resolution. Measured on the 0.7.8 code: `inv_sqrt_sum_sq` of the vector (1, 1) raw at Q22.10 was 79 units off; `rms_norm_factor` of (1, 1, 0) raw at Q22.10 returned 1024.0 where the value is 1254.1, and was up to 4e5 units off at Q22.10 and 2e14 at Q64.64 on sampled inputs; `inv_sqrt` was up to 0.61 units from the exact value (11 of 2,008 sampled results not the nearest). The radicand is now scaled by an even power of two to the top of the compute word first, and the mean is taken on the scaled value. Every sampled result is now the nearest value; the stated bound is 1 unit.

- **`pow` on a zero or negative base returned 0, 1 or a wrong value without an error.** The infallible `Fixed::pow` passed such a base to the logarithm engine, whose sentinel went on into the exponential: `(-2)^3` was 0, and after the `exp` fixes above some cases returned the format's maximum. `try_pow` reported `DomainError` for all of them, `x^0` and `0^y` included. Both forms now share one definition: `x^0 = 1` for every `x`; `0^y = 0` for `y > 0` and `DivisionByZero` for `y < 0`; a negative base with an integer exponent is the exact power, correctly rounded (nearest, ties toward +infinity, including the half-way cases such as `(-0.5)^11` at Q22.10); a negative base with any other exponent is a `DomainError`; `pow` panics exactly where `try_pow` returns an error. Found by the differential gate against 0.7.2. Pins: `tests/pow_nonpositive_base_validation.rs`.
- **The prime table was wrong.** `prime_table::PRIME_TABLE` (hidden from the docs, used by nothing inside the crate) held 1,145 entries where there are 1,229 primes up to 10,000: the wheel sieve in `build.rs` dropped the 152 primes congruent to 1 mod 30 (`is_prime(31)` and `is_prime(61)` were false) and kept 68 composites (`is_prime(1147)` was true, 1147 = 31 x 37). The sieve is now the plain one and the committed table is regenerated; `PRIME_COUNT` is 1229. The test accepted any count from 1100 to 1300 with the note "wheel may miss some"; it now checks every number up to 10,000 against trial division.

### Added

- **The differential gates accept declared corrections only.** `differential/` compares every outcome with the published 0.6.7 and 0.7.2 and was written for speed-only releases (zero differences). The 0.7.2 gate now writes every difference to a file (`GMATH_DIFF_DUMP`), and `verify/check_differential_dump.py` judges each one: a transcendental must be exactly the mpmath oracle's value or error, the reciprocal-root kernels must be within one unit of the exact value and no farther than 0.7.2, `pow` on a non-positive base must match exact rationals, anything else may only be a panic that became an error. At the compact profile: 10,190 differences, all confirmed corrections. The 0.6.7 gate takes the same classes through its exact-arithmetic helpers.
- **Reference tables for the other 32-bit formats CI runs**: the float boundary at 2, 4, 6, 8, 12, 20, 24, 26, 28 and 30 fraction bits, and the decimal chains at 8, 12 and 20. Those gates returned without checking at these formats.
- **Geometry sample gate** (`verify/src/bin/geometry_samples.rs`, `verify/check_geometry_samples.py`, CI job `geometry-samples`): the closed-form maps of `Sphere` and `HyperbolicSpace` (`distance`, `log_map`, `exp_map`, `parallel_transport`) and of `SO3` and `SE3` (`rodrigues_exp` / `rodrigues_log`, `se3_exp` / `se3_log`, `exp_map`, `log_map`, `distance`, the SO(3) transport) at nine formats against mpmath, degenerate inputs and both branches of the rotation logarithm included. Measured on three seeds (about 600,000 components): every one the nearest value. These maps fall back to the compute-tier result if the exact tree evaluation does not decide; the gate records which stage answered each call and fails on an undecided one. The SPD manifold is in the same gate: `inner_product` and `norm` held to the nearest value, `exp_map`, `log_map`, `distance` and `parallel_transport` measured (within 0.56 unit).
- **Surface sample gate** (`verify/src/bin/surface_samples.rs`, `verify/check_surface_samples.py`, CI job `surface-samples`): entropy, `sigmoid_mul`, the normalised vector, the cross product, the matrix norms, trace, determinant, inverse, solve, the 1-norm condition number, Moebius maps and the cross ratio, at ten formats (Q30.2 and Q26.6 among them), against exact rationals or mpmath. Measured on three seeds of 160,000 calls: every function claimed as correctly rounded or exact has no miss at any format. `determinant`, `solve`, `inverse` and `condition_number_1` are held to correct rounding by the same gate, on matrices up to 9 x 9. The matrix functions are measured there too (small, near-identity, larger-norm and positive definite matrices up to 4 x 4): `matrix_exp` and `matrix_log` had no miss, `matrix_sqrt` and `matrix_pow` are within 1 unit (about 5 entries in 10,000 not the nearest value).
- **Kernel sample gate** (`verify/src/bin/kernel_samples.rs`, `verify/check_kernel_samples.py`, CI job `kernel-samples`): the vector and fused kernels (dot products in every public form, matrix-vector product, squared norms, norms and distances, reciprocal norms, softmax and the softmax mix in every public form, SiLU, the RMS factor, the Moebius denominator) on seeded inputs at eight formats, each result compared with the value recomputed from exact integers or mpmath. Each kernel is held to the class `GUARANTEES.md` now states for it: 18 more items correctly rounded and 9 more bounded to 1 unit, moved out of "deterministic only" (293 to 266). Measured: softmax and the mix are within 1 unit, about one output in a thousand not the nearest; everything else in the gate is the nearest value on every sampled case. Pins: `tests/kernel_gate_defects_validation.rs`.
- **Conformance corpus** (`conformance/`, version 1; `tests/conformance.rs`; `verify/make_conformance.py`, `verify/check_conformance_oracle.py`; CI job `conformance-corpus`): 55,200 language-neutral test vectors, 35,200 on eight binary formats (22 functions: the 17 elementary functions and add, sub, neg, mul, div) and 20,000 on four decimal scales (20 functions), each an argument and the exact result rounded once, or the error. The expected values are computed outside the crate (mpmath and exact integers) and do not come from g_math; the decimal oracle is checked against the golden tables of the decimal-scaled crate (8,364 lines, all agree). g_math passes every vector. Any other implementation of these formats can run the same files; the format is in `conformance/README.md`. A second implementation has: `conformance/runners/decimal_scaled/` runs the decimal files against the decimal-scaled crate (17,103 of 20,000 vectors give the same value, 2,311 the same refusal; the 586 others are listed in the README and are differences on its side: `sqrt` of a negative returning 0, a wrapped quotient, `tanh` at large arguments).
- **Fallible twins on two public traits and two containers:** `MetricProvider::try_metric` and `OdeSystem::try_eval` (each defaults to the infallible method; the fallible functions of the crate call the twin, so an implementation that can fail should provide it and let the infallible method call it), `FixedMatrix::try_mul_vector`, `FixedVector::try_length`.
- **`LUDecomposition::try_determinant`**: the determinant as a `Result` (`determinant` is now this plus a panic); `ComputeMatrix::{try_add, try_sub, try_scalar_mul, try_mat_mul, try_frobenius_norm_compute, try_norm_1_compute}`, the checked forms the matrix functions run on.
- **Panic contract** (CONTRACT.md section 8, `verify/src/bin/panic_sweep.rs`, `verify/check_panic_sweep.py`, `verify/panic_sweep.exempt`, CI job `panic-sweep`): a function that returns `Result` or `Option` does not panic for any value of its arguments. The sweep calls every fallible public function found in the source (304) with seeded arguments of valid shape and arbitrary value, at eight binary formats and four decimal scales, 1.7 million calls per seed; the checker fails on any panic and on a fallible function that is not swept. After the fixes above: no panic on six seeds of 1.7 million calls and two of 16.8 million. `GUARANTEES.md` gained an "On failure" column: returns an error (301 items), panics with its `try_` twin named (81), or panics with no fallible form (63, the list to check before calling them on untrusted values).
- **Guarantee matrix** (`GUARANTEES.md`, generated by `scripts/gen_guarantees.py` from `PUBLIC_API.md` and the registry `scripts/guarantees.rules`; `docs/design/GUARANTEES.md`): one row per public item with its class (exact, correctly rounded, enclosure, bounded, deterministic only, structural, type), the rule or bound, and the gate that backs it. CI job `guarantees` fails when a public function has no class, when a claim above "deterministic only" names no test that is part of a test target and calls the function, when a rule is stale, or when the table is out of date. The classes were assigned by reading what each gate asserts: of 654 items that compute something, 363 carry a gated claim and 291 are listed as deterministic only (no gate strong enough was found), which is the list of gates still to write.
- **Determinism certificate** (`tests/determinism.rs`, `tests/data/determinism_digests.tsv`, crate `determinism/`, `docs/design/DETERMINISM.md`): 404 groups of seeded calls (arithmetic, transcendentals, long dot products on both sides of the SIMD threshold, softmax mix, decompositions, serialization, the canonical evaluator under seven explicit modes, `DecimalFixed` at four scales) whose SHA-256 must match a committed table on every build. Reproduced on x86_64 with `std`, without `std`, with AVX2 and BMI2 at compile time and unoptimised, on 32-bit x86 and on wasm32 under node. CI jobs `determinism-x86`, `determinism-wasm32` and `determinism-qemu` (riscv64, and s390x for byte order); aarch64 runs it in its full suite. A planted defect in the AVX2 paths fails the build that uses them and not the scalar one.
- **Sampled results and compute-tier margins** (`verify/fixed_samples`, `verify/check_fixed_samples.py`, CI job `fixed-samples`): 17 transcendentals of `Fixed<S, F>` at eight formats from Q22.10 to Q256.256, on arguments drawn from the whole word and from within a few units of the hard places, against mpmath. Every result must be the correctly rounded value, every error the right one, and every compute-tier value the rounding was decided on must lie within its margin (read through a hook compiled only under `--cfg gmath_verify`). It found the six defects above, and that `pow` on the wide words had no room in its margin (the worst sampled Q128.128 call used 0.81 of it; the margin now grows with `y ln x`, worst case 1/32). On the final code: two samples of 544,000 cases with no failure. Pinned cases: `tests/sampled_defects_validation.rs`.
- **Explicit-mode evaluation:** `evaluate_in(&expr, mode)`, `gmath_parse_in(s, mode)`, `evaluate_sincos_in`, `evaluate_sinhcosh_in` and `StackEvaluator::with_mode(mode)` / `StackEvaluator::mode()`. They read no ambient state: the result depends on the expression and the mode only. Under one mode they return exactly what the ambient functions return (tested for all 25 mode pairs at every format).
- **Bound-soundness gate for `Mpf`** (`verify/`, CI job `bound-soundness`): every correctly rounded result is decided from a value with an error bound, so the claim is as true as the bounds are sound. The gate checks, with mpmath outside the crate, that the exact value lies within the bound each `Mpf` operation and function claims, at all seven capacities (128 to 4,160 bits), over the domain edges, arguments next to the multiples of pi/2 and arguments that carry a bound of their own. Two corpora of 84,021 cases: no violation. It reports each of three deliberate defects planted in `mpf.rs`. Not part of the published crate.
- **`rust-version = "1.84"`**, measured: 1.75 to 1.83 fail to compile the library (1.83 on integer `isqrt`), 1.84 builds it with default features, without features and with every optional feature.
- **CI jobs:** `package` (tests the crate as packaged), `msrv`, `aarch64` (full suite on an arm64 runner) and `wasm32` (the `no_std` library builds for `wasm32-unknown-unknown`).

### Changed

- **Kernel plumbing is hidden from the documentation.** The methods and the two tuning constants of the sealed trait `FixedNum` (`upscale_to_compute`, `compute_multiply`, `direct_exp`, `exp_at_compute_tier`, ... 51 items) are `#[doc(hidden)]`. They exist for the crate's own generic code, the trait cannot be implemented outside the crate, and by CONTRACT.md hidden items are internal and may change between releases. Nothing was removed or renamed: code that calls them still compiles. `FixedNum` itself, its `Storage` type and `FRAC_BITS` stay documented as the bound of generic code.
- **`PUBLIC_API.md` lists the surface rustdoc shows.** `scripts/gen-public-api.rs` listed the methods of a `#[doc(hidden)]` type, of a hidden trait's impls and of impls of private traits (the working matrices `ComputeMatrix` and `WideMatrix` of the matrix functions, the compute-tier `MatrixFunctionsCompute` methods on `Fixed`, private closed-form helpers of the manifolds). It now follows the same rule as rustdoc. 82 rows leave the index and the guarantee table: 875 items, of which 184 are "deterministic only" (was 957 and 266).

### Tests

- **Tests that asserted less than they said, repaired** (the list from the guarantee-matrix reading; each new bound is a measurement at the six formats of the suite, 2026-12-09):
  - print-only reports now assert: SO(3) orthogonality, the L1D/L3A, L2A, L3B and L4B reports, the eigen/SVD/Schur report, the storage-tier engine report (`transcendental_ulp_validation`), canonical binary division, the `sin(exp(44))` chain (now equal to the mpmath value);
  - references that were too short for the format (16 to 20 digits, some float-derived, e.g. pi/4 as `0.7853981633974483`) are 78-digit mpmath values;
  - `scripts/generate_ulp_references.py` evaluated the reference at the unrounded decimal argument while the library is called at the stored one (it showed `ln(0.001)` 384 units off); the three `ulp_refs_*` tables are regenerated;
  - tolerances that passed for a zero result are in storage units: the Lie-group file (0.01 for a vector of size 0.000001; measured 0 to 3 units), the curvature file (1.0 for symbols of size 0.5; measured 0), the adversarial decompositions at Q32.32 (0.1 for a determinant of 1.65e-7), the pseudoinverse (0.01 at every format);
  - thresholds at the measured zero: `fasc_ulp_validation` and `validation_benchmark` (were 5 units, 15 for tan, 530 tolerated errors for atanh);
  - silent skips fail: missing reference tables in the curvature, manifold, one-rounding, float-boundary, exp-range and decimal-chain gates;
  - references no longer formed with the library (`2/3`), the Moebius pole test calls the library, the softcap top-k test asserts that a cut fell on a tie, the mode-routing tautology is replaced by exactness of the symbolic output modes.
- Not repaired: `fasc_width_validation` and `mode_routing_validation` compare library paths with each other by design; the adversarial decomposition references are still 20-digit literals (their tolerances on the wide formats stay loose); the curvature consistency check between two numerical paths keeps a decimal tolerance.

### Deprecated

- **The ambient routing mode:** `set_gmath_mode`, `reset_gmath_mode` (`g_math::canonical`) and `set_mode`, `reset_mode` (`fasc::mode`). Removed in 0.9.0. `evaluate`, `gmath_parse` and the other functions without `_in` still follow the ambient mode until then, so existing programs compute what they computed.

## [0.7.8] - 2026-12-07

### Fixed

- **Literal parser hardening (`try_from_str`):** fixed panics on non-ASCII input (byte-slicing inside multi-byte UTF-8 code points) and rejected malformed sign placements (e.g. `"1.-5"`, `"--1.5"`) that previously mis-parsed silently.
- **Binary/compact deserializer hardening:** guarded against allocation OOM, zero dimensions, integer overflow, and `MIN` edge cases on untrusted inputs.
- **`--no-default-features` lib tests & debug shift-left:** fixed lib tests compiling cleanly without optional features and fixed a debug-mode shift-left overflow in `fast.rs`.

## [0.7.7] - 2026-12-01

Additive and performance-focused: every pre-existing function returns the exact
same integers, errors, and panics as 0.7.6 (and 0.7.2).

### Added

- **Cross-format conversions (U2 contract):**
  - `Fixed::try_convert::<S2, F2>` and `Fixed::convert::<S2, F2>`, plus
    `FixedVector::try_convert` and `FixedMatrix::try_convert`: exact bit-shift
    widening, single-rounding narrowing (nearest, ties toward `+∞`), loud
    `TierOverflow` on out-of-range outputs.
  - `Fixed::from_bytes_converting`: reads serialized bytes of any supported
    binary format and applies the same conversion contract (`from_bytes`
    continues to reject foreign formats).
- **General 64-bit fractional splits (`Fixed<i64, F>` for `2 <= F <= 62`):**
  every format on `i64` storage (`Fixed<i64, 20>`, `Fixed<i64, 40>`,
  `Fixed<i64, 48>`, `Fixed<i64, 56>`, etc.) now implements `FixedNum`,
  `FascFormat`, all 17 correctly rounded transcendentals, fused ops, intervals,
  exact predicates, and serialization, while keeping `Q32_32` (`F = 32`) on its
  existing direct Q64.64 engine path.
- **Correctly rounded fast-stage fused activations:**
  `fused::silu_slice`, `silu_into`, `silu_in_place`, `silu_wide_slice`,
  `silu_wide_into`, `sigmoid_mul_exact_slice`, `sigmoid_mul_exact_into`, and
  `sigmoid_mul_exact_in_place` — exact value rounded once to storage, using the
  table-driven `i32` fast stage with exact fallback (pre-0.7.2 `fused::silu`
  and `fused::sigmoid_mul` remain untouched and bit-identical).
- **ARM64 / AArch64 NEON SIMD paths:** `bounded_dot_neon`, `unchecked_dot_neon`,
  `max_abs_neon`, `mix_row_neon`, and `mix_rows4_neon` wired behind
  `Storage::dot_acc_fast`, `dot_many_into_fast`, and `mix_numerators_fast` on
  `aarch64` for the 32-bit word (bit-identical to the scalar and AVX2 paths).
- **`Hash`, expanded `serde`, decimal math ops, and imperative decimal linalg:**
  - `Hash` derived on `Fixed<S, F>`, `Interval<T>`, `DecimalInterval<D>`,
    `I256`, `I512`, `I1024`, `I2048`, `D256`, and `D512`.
  - `serde` (`Serialize`/`Deserialize`) implemented for `DecimalFixed<D>`,
    `Interval<Fixed<S, F>>`, `DecimalInterval<D>`, `DecimalVector<D>`, and
    `DecimalMatrix<D>`.
  - `DecimalFixed::{rem, try_rem, powf, try_powf, exp2, try_exp2, log2,
    try_log2, log10, try_log10, log, try_log}` (plus `Rem` / `RemAssign`),
    with exact 2048-bit rational exponentiation for integer exponents so
    half-unit banker's-rounding ties are exact.
  - `DecimalVector<D>` and `DecimalMatrix<D>`: imperative decimal linear algebra
    with `D256` single-rounding `dot`, `mul_vector`, and `mat_mul` (default
    half-even plus `_with(DecimalRounding)` variants) and exact 0-ULP `length`.
- **`#![no_std]` + `alloc` build mode:** `default = ["std"]`; building with
  `default-features = false` compiles the library against `core` + `alloc`
  (compatible with `--features serde` and `--features infinite-precision`,
  bit-identical results). The `gmath` CLI binary requires `std`.

### Changed

- **Large-argument `sin`/`cos`/`sincos`/`tan` (20–85× faster, output-neutral):**
  replaced the direct 1000-bit `sure` Taylor fallback for large arguments with
  exact 1500-bit `pi/2` Payne-Hanek range reduction (`sure::reduce_half_pi_to_compute`)
  followed by the format's normal compute-tier `sincos` engine (and switched
  `try_tan` and `exact::Fast::sin_cos` to a single `sincos` call). Moved
  `sure::ln2()` and `sure::half_pi_2048()` to compile-time `const` evaluation.
  Measured (release, non-LTO, i7-7700): Q64.64 at `|x| ~ 2^48` drops from
  ~30.3 µs to ~0.76 µs/call; Q32.32 at `|x| ~ 2^28` drops from ~29.6 µs to
  ~0.44 µs/call.
- **Zero-allocation `fused::softcap_in_place` and stack scratch for
  `fused::softmax` / `softmax_mix*`:** `softcap_in_place` no longer copies
  the input slice to a temporary `Vec`, and `softmax` / `softmax_mix*` use a
  256-element stack scratch buffer for small slices (`<= 256` elements,
  `size_of <= 32` bytes), eliminating per-call heap allocations in attention
  hot loops.

### Fixed

- **`fused::rms_reciprocal` for asymmetric fractional splits:** replaced the
  hardcoded `4 * F - 1` bit-budget assumption with `<Compute as WideInt>::BITS - 1`
  and `compute_mul_div_int`, fixing a `DivisionByZero` failure on high-fraction
  asymmetric splits such as `Fixed<i64, 48>` and `Fixed<i64, 56>`.

### Validation

- `tests/large_trig_validation.rs`: 1,358 mpmath references (650 digits) across
  Q32.32, Q64.64, Q128.128, Q256.256 (`sin`, `cos`, `tan`, `sincos`), 2,000
  random differential checks vs `sure`, canonical parity, and regression timing
  bounds.
- `tests/softcap_validation.rs`: 160-digit mpmath references for `silu_slice`,
  `silu_in_place`, `silu_wide_slice`, `sigmoid_mul_exact_slice`,
  `sigmoid_mul_exact_in_place`, and stack-vs-heap `softmax` scratch parity across
  all six formats.
- `tests/cross_format_conversion_validation.rs`: lossless widening, exact-tie
  narrowing, overflow/min/max boundaries, vector/matrix conversions, and
  `from_bytes_converting`.
- `tests/i64_splits_validation.rs`: 882 mpmath references (160 digits) across
  `Fixed<i64, F>` for `F = 16, 20, 32, 40, 48, 56`, edge splits `F = 2, 62`,
  fused ops, intervals, predicates, serialization, and canonical parity.
- `tests/decimal_extensions_validation.rs`: 228 mpmath references (160 digits)
  for `DecimalFixed::{powf, exp2, log2, log10, log}` at `D = 2, 6, 12, 18`
  including exact half-to-even ties, `DecimalVector`/`DecimalMatrix` exact
  `Fraction` and `mpmath` checks, `Hash`, and `serde` round-trips.
- `differential/tests/differential_072_validation.rs`: 0 differences against
  published 0.7.2 on all pre-existing functions.

## [0.7.6] - 2026-11-26

Additive: nothing already shipped changes; every existing function returns
what it returned in 0.7.5.

### Added

- **`imperative::hadamard::walsh_hadamard_in_place`** and
  **`walsh_hadamard_blocks_in_place`**: the Walsh-Hadamard transform
  `H x`, `H[r][c] = (-1)^popcount(r & c)`, in place on any integer word
  (`i32`, `i64`, `i128`, `I256` and wider), exact: `log2(n)` butterfly
  passes of additions and subtractions, no rounding. The block form applies
  it to each consecutive block (a block-diagonal transform, the input
  rotation of Hadamard-rotated checkpoints). A normalised transform
  `H / sqrt(n)` is this one and the caller's division, an exact shift by
  `log2(n) / 2` when `n` is a power of four, which a caller folds into its
  one rounding. A result that does not fit the word is `TierOverflow` and
  leaves the input unchanged; below `2^(BITS - 1 - log2(n))` no check runs.

### Validation

- `tests/hadamard_validation.rs`: lengths 1 to 1024, the i32 word at and
  past its limits, i64, I256, against the matrix definition (integers,
  confirmed by mpmath; for `n = 4^j` the normalised floor checked against a
  real square root). Unit tests: the matrix definition at 256 bits, the
  checked path and its refusals, `H H = n I`, blocks independent.
- `tests/fused_ops_validation.rs`: attention with a sink logit as
  `softmax_mix` with the sink's logit and a zero value row, against mpmath
  at every format.

## [0.7.5] - 2026-11-24

Additive: nothing already shipped changes; every existing function returns
what it returned in 0.7.4.

### Added

- **`fused::sigmoid_mul_wide_slice`** (and `_into`): `x * sigmoid(gate)` for
  wide inputs (raws at `2F` fraction bits, as wide-output matvecs return
  them), the exact value rounded once to storage at every format. The same
  table-driven first stage as `softcap` on the 32-bit words: 13.3 ns per
  output at Q22.10 on an i7-7700, against 54.1 ns for `sigmoid_mul` (which
  is not correctly rounded). A gated attention output without rounding the
  projections first.
- **`fused::softcap_top_k(logits, cap, k)`**: the `k` largest softcapped
  logits with their indices, exactly what softcapping every logit and
  sorting gives (the correctly rounded softcap is monotone; the candidate
  window grows past rounding ties). 0.59 ms against 2.8 ms for 201024
  logits; for greedy and top-k sampling (temperature or top-p sampling needs
  every value).

### Validation

- `tests/softcap_validation.rs`: 80 more mpmath references for the wide
  sigmoid gate at every format; `softcap_top_k` equal to the full sort with
  constructed ties. Unit tests: the first stage equal to the exact stage on
  400,000 random pairs (the undecided ones, about 1 in 6000, are genuine
  near-ties: a half-unit `x` times a gate within 2^-40 of 1, settled by the
  exact stage), and through the API with every element forced to the exact
  stage.

## [0.7.4] - 2026-11-23

Additive: nothing already shipped changes; every existing function returns
what it returned in 0.7.3.

### Added

- **`fused::softcap`** (`softcap_slice`, `softcap_in_place`,
  `softcap_wide_slice`): `cap * tanh(x / cap)`, the logit and activation
  softcap, and **`fused::softcapped_swiglu`**
  (`softcapped_swiglu_interleaved`, `_into`, `_wide`, `_wide_into`):
  `gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)`,
  the interleaved forms reading a fused gate/up projection's output
  (`gate_up[2j]`, `gate_up[2j + 1]`), the wide forms its raws at `2F`
  fraction bits so the projection and the activation round once together.
  Every result is the exact value rounded once to storage (nearest, ties
  toward +infinity), at every format. On the 32-bit words a table-driven
  first stage (`exp(-a)` from a 5760-entry table at 62 fraction bits and a
  degree-6 polynomial, one table-and-Newton reciprocal instead of a
  division, four elements interleaved, an error bound carried to the end)
  answers when its bound keeps the result off a rounding boundary; the
  rest, and the wider words, go to the crate's exact two-stage evaluation.
  Both return the same word. Q22.10 on an i7-7700: 13.8 ns per softcapped
  value, 29.8 ns per SwiGLU output (`fused::silu` 32.6 ns,
  `sigmoid_mul` 53.5 ns, neither correctly rounded).

### Validation

- `tests/softcap_validation.rs`: 497 mpmath references (150 digits;
  `scripts/generate_softcap_refs.py`) at every format and split, every form,
  equal to the correctly rounded value. Unit tests in
  `imperative/softcap.rs`: the table within half a unit at 2^-62 of every
  entry, `exp(-a)` within its budget, and the first stage equal to the exact
  stage on every input up to saturation at Q22.10 (four caps) and Q16.16
  (97 million inputs), on 1.3 million random SwiGLU and wide inputs, and
  with every element forced through the exact stage; the reciprocal within
  4 units of exact division on 2 million divisors; the interleaved lanes
  equal to the single-element form.

## [0.7.3] - 2026-11-22

Speed only: every function returns the same integers as 0.7.2, value for
value, including its `Err` results and panics, except the division fixes
listed under Fixed. Gate: `differential/tests/differential_072_validation.rs`
links the published 0.7.2 beside this tree and compares about 1.6 million
outcomes across `Fixed<i32, F>` splits, Q32.32 to Q256.256, `DecimalFixed<D>`
for D = 0 to 38, the canonical pipeline, `g_math::wide`, the fused
operations and the decompositions; none differ.

### Changed

- **Wide integer division is word at a time.** `I256`, `I512`, `I1024`,
  `I2048`, `D256` and `D512` divided one quotient bit per step (1024 steps
  for an `I1024`). They now share Knuth's Algorithm D on 64-bit words with a
  precomputed-reciprocal quotient estimate (`binary_fixed/word_div.rs`), and
  quotient and remainder come from one division. On an i7-7700: `I512 /`
  1.7 us to 0.14 us, `I1024 /` 8.2 us to 0.30 us.
- **Square-root engines stop once their Newton sequence repeats.** The
  result is the one the full fixed count of rounds returns, for every input.
- **Constants are built at compile time:** the atan series coefficients
  (105 long divisions per Q128.128 call before) and the decimal engine's
  powers of ten (10^77 was rebuilt by 77 wide multiplications on every
  multiply at 37 digits).
- **The decimal engine divides by powers of ten with precomputed
  reciprocals** and skips leading zero words; `I1024` multiplication skips
  zero words.
- **`fused::softmax_mix*` on the i32 formats** forms the value mix with AVX2
  (signed 32 x 32-bit products and an exact offset in place of the 64-bit
  arithmetic shift AVX2 lacks), scalar elsewhere.

Measured on an i7-7700 against 0.7.2: Q128.128 `acos` 147 us to about 6 us,
`ln` 9.2 us to 1.7 us, `/` 2.4 us to 0.13 us; `DecimalFixed<37>` `exp`
31 us to 6.0 us, `ln` 117 us to 13 us, `cos` 103 us to 13 us, `atan`
221 us to 15 us, `acos` 303 us to 17 us; the canonical pipeline on
37-digit decimal literals 3 to 15 times faster; `softmax_mix_flat_values`
at 1024 positions 11 to 16 percent faster.

### Added

- **`fused::dot_many_scaled` and `fused::dot_many_scaled_into`**: the
  attention score form `q . k * scale` in one call, equal to `dot_many`
  followed by `*` for every input (both roundings kept, all dots formed
  before any product, so the same panics).

### Fixed

- **`I1024` division of `I1024::MIN`** returned quotient 0 and remainder
  `MIN` for every divisor.
- **`i128::MIN / -1` on the wide types** panicked in the `i128` shortcut,
  although `2^127` fits every wide type.
- **`MIN / -1` of a wide type itself** now panics as native integers do;
  `I256`, `I512`, `D256` and `D512` returned `MIN`.

Gate: `tests/wide_division_validation.rs` compares every public division
entry point of the six types with BigInt.

## [0.7.2] - 2026-11-17

### Fixed

- **`I256::checked_mul` returned `None` whenever an operand was negative.**
  `I256::mul_to_i512` (and the free `mul_i256_to_i512` it calls) multiplied
  the two's-complement words as unsigned numbers: the low 256 bits were
  right, so the wrapping `*` was correct, but the high half was wrong for any
  negative operand, and `checked_mul`, which tests that high half, rejected
  every such product (`-1 * 1`, `-3 * 5`, `(-2^100)^2`). `mul_to_i512` now
  returns the exact signed product (the unsigned product with the standard
  correction of the high half). `I512::mul_to_i1024` and
  `I1024::mul_to_i2048` had the same unsigned reading and are signed now too.
  Reported by a consumer against 0.7.0 and 0.7.1; present since the first
  releases.
- **`I512::checked_mul` returned `Some` for some products that overflow.**
  It tested the high words against bit 1023 of the product instead of bit
  511, so a positive product in `[2^511, 2^512)`, such as `-1 * I512::MIN`,
  came back as a negative `I512`. It now uses `fits_in_i512`.
- **`D256 * D256`, `D256::mul_to_d512` and `mul_d256_to_d512` returned wrong
  products.** The widening product split each operand into two signed
  `i128` halves, so a low half with bit 127 set was read as negative:
  `1 * -1` gave `-(2^128 + 1)`, and many products of positive operands were
  wrong as well. It is now the exact signed product.

The library's own arithmetic is unchanged: every internal caller of the
three widening multiplies passed magnitudes or non-negative values and now
calls the previous unsigned body under a crate-private name, and none
called `I256::checked_mul`, `I512::checked_mul` on an overflowing product
or the `D256` product. The fixes change only what these public integer
methods return. Gate: `tests/wide_integer_sign_semantics.rs` compares every
wrapping, widening and checked multiply of `I256`, `I512`, `I1024`,
`I2048`, `D256` and `D512` (and `mul_i128_to_i256`, `mul_i128_to_d256`)
with exact `BigInt` products over every sign combination, the extremes and
seeded random operands of every length; it fails on 0.7.1.

## [0.7.1] - 2026-11-02

### Fixed

- **`schur_decompose` could return a 2×2 block with real eigenvalues.** The
  decomposition carries H at the compute tier and rounds T to storage once
  at the end. It decided whether a converged 2×2 block is a complex pair on
  the compute-tier values; rounding the block to storage moves its
  discriminant `(a-d)² + 4bc` by about `|a-d| + 2(|b|+|c|)` units, and at a
  defective (repeated, non-diagonalisable) eigenvalue the discriminant sits
  at zero, so the returned T could carry a block whose eigenvalues are real,
  which a real Schur form does not allow. The block is now decided again,
  exactly, on the values T returns, and split when they read real. Found by
  the weekly random gate (`[[3, 3, -3], [8, -2, -3], [4, -1, 0]]`,
  eigenvalues 3, 3, -5, at Q32.32 and Q256.256); present since 0.6.4. Every
  other result is unchanged. Gate: the matrix is a fixed case of
  `tests/decomposition_convergence_validation.rs` (it fails without the
  fix on the same two formats).
- **The decompositions lost accuracy on large entries of the 32-bit
  formats with fewer than 16 fraction bits.** Rotation and reflection
  coefficients (magnitudes at most one) were held at the compute tier's
  `2F` fraction bits; an entry of magnitude `x` moved by about `x 2^-2F`,
  which is `x 2^-F` units once `x` exceeds `2^F`. On `x (J - I)` with `x`
  an eighth of half the range: 72 to 129 units at Q22.10, up to 3009 at
  Q24.8, 17,664 to 162,265 at Q26.6 and Q28.4, up to 16 million at Q30.2.
  These formats now carry the coefficients at 48 bits, formed exactly from
  integer square roots on the accumulator (`qr_decompose`, `eigen_symmetric`,
  `svd_decompose`, `schur_decompose`), and the deflation bound is at least
  `2^-17` relative there (it was `2^-(3F/2)`, `1/8` at Q30.2): the same matrix
  now decomposes with 0 units of error at every split from Q2.30 to Q30.2.
  Gate: `large_entries_decompose_without_wrapping`, now run at every split.

### Changed results

- On the 32-bit formats with `F < 16` (Q22.10 among them) the results of
  `qr_decompose`, `eigen_symmetric`, `svd_decompose`, `schur_decompose` and
  what is built on them (QR solves, `pseudoinverse`, `rank`,
  `condition_number_2`) change: by orders of magnitude toward the exact
  value on entries larger than `2^F` (a QR of entries near `2^19` at Q22.10:
  317 units to 0.4), and by compute-tier noise elsewhere. A real Schur form
  or a set of vectors may come back in another equally valid orientation
  (block order, signs). Q16.16, the 32-bit formats with `F >= 16`, and
  Q32.32 to Q256.256 take the 0.7.0 code path and return the integers they
  returned in 0.7.0 (the differential gate checks Q16.16 and Q32.32 to
  Q256.256 bit for bit against the published 0.6.7).

### Testing

- The random gate's Schur reading of a 2×2 block is exact on every format
  (it read the wide formats from two rounded products, which near a small
  imaginary part was off by several units: the dyadic class read 4 to 8
  units per unit of scale at Q64.64 and wider, 1 now), and a kept block
  must have a negative discriminant on its returned values, without
  tolerance. The gate's bounds are recalibrated to 0.7.1's measurements
  (eight corpora of 512 matrices per decomposition, every format and the
  32-bit word at F = 8 to 24; four times the largest value, which no seed
  exceeded the others by more than twice): spectrum bounds of 4 to 44
  units, against up to 10^27 before.
- The differential gate checks Q16.16 and Q32.32 to Q256.256 bit for bit
  as before. On the Q22.10 build the rotation-based decompositions are
  checked against exact (`Mpf`) values instead: QR factors entry by entry
  (no farther from exact than 0.6.7, or within 4 units), spectra within 4
  units, Schur forms by their spectrum, and QR solves in aggregate (closer
  on 60 of 95 moved components, half the total distance to exact).

## [0.7.0] - 2026-10-17

### Upgrading

The format is a type now. A build no longer selects one format through
`GMATH_PROFILE` / `GMATH_FRAC_BITS`: every format is available in every
build, as `Fixed<S, F>` (storage word `S`, `F` fraction bits) or one of the
aliases `Q16_16`, `Q32_32`, `Q64_64`, `Q128_128`, `Q256_256`. Code that named
`FixedPoint` names a format instead (one `type` line is usually the whole
change); canonical expressions are evaluated in a format,
`evaluate::<Q64_64>(&e)`. The ternary inference kernels (`tq19`, feature
`inference`) are the separate crate `g_math_inference`.

Results: the transcendentals, canonical chains and closed-form geometry are
correctly rounded now. Where 0.6.7 was not, results change, by one unit in
almost every case and by much more near the top of a format's range (see
"Changed results"). Everything else returns the integers it returned in
0.6.7: the differential gate compares every public operation with the
published 0.6.7 at its six build configurations and accepts a difference
only where the new value is the correctly rounded one.

Step-by-step migration: [docs/UPGRADING_0.7.md](docs/UPGRADING_0.7.md).

### Changed (breaking)

- **Formats are types.** `Fixed<S, const F: u32>` over the storage words
  `i32` (any `2 <= F <= 30`), `i64` (F = 32), `i128` (64), `I256` (128) and
  `I512` (256), with the aliases `Q16_16` .. `Q256_256`. All of them coexist
  in one build and one binary; two crates in one dependency graph can use
  different formats. The environment variables `GMATH_PROFILE` and
  `GMATH_FRAC_BITS`, the features `realtime`, `compact`, `embedded`,
  `balanced`, `scientific`, and the `FixedPoint` alias are gone; `build.rs`
  reads no environment.
- **Containers and layers are generic over the format:** `FixedVector<T>`,
  `FixedMatrix<T>`, `Tensor<T>`, `ComputeMatrix<T>`, `Interval<T>`,
  `PdVerdict<T>`, `ManifoldPoint<T>`, the decompositions, matrix functions,
  manifolds (`Manifold<T>`), Lie groups (`LieGroup<T>`), ODE integrators,
  curvature, projective maps, fiber bundles, the fused kernels and the
  certified predicates. There is no default type parameter: name the format.
- **The canonical layer is generic under its plain names.** `gmath`,
  `gmath_parse`, `evaluate`, `evaluate_sincos`, `evaluate_sinhcosh`,
  `evaluate_matrix` take the format as a type parameter, usually inferred
  from one annotation: `evaluate::<Q64_64>(&(gmath("1.5") + gmath("2.5")))`.
  Each thread keeps one evaluator per format it uses.
- **`compute_tier` is generic and ungated.** `exp::<T>(x: Compute<T>)`,
  `to_fixed::<T>`, `from_fixed(x)` (inferred) and the rest; `Compute<T>` is
  the format's compute word at `2F` fraction bits. The constants `FRAC_BITS`,
  `COMPUTE_FRAC_BITS` and the type `ComputeStorage` are gone (use `F`,
  `2 * F` and `Compute<T>`). The module no longer needs a feature.
- **Serialized scalars carry their word and split.** `to_bytes` writes
  `[0x20 | code, F as u16 big-endian][raw big-endian]` (code 1 = i32,
  2 = i64, 3 = i128, 4 = I256, 5 = I512); `from_bytes` requires that tag.
  Bytes written by 0.6.x read with `from_bytes_legacy`; `legacy_tag()`
  returns the byte 0.6.x wrote for the format (it replaces `profile_tag()`).
  `to_raw_bytes` / `from_raw_bytes` and the compact form are unchanged on
  the wire. The containers' and `ManifoldPoint`'s byte forms embed the new
  scalar tag.
- **The inference module moved.** `g_math::tq19` (TQ1.9, its planar,
  hybrid and row-scaled forms, the five-trit form, the weight decoders and
  quantisers, the parallel and wide-output matvecs) is the separate,
  separately licensed crate `g_math_inference`, unchanged apart from its
  paths (its differential gate against 0.6.7 shows no difference in value,
  error or panic). The `inference` feature and the `rayon` dependency are
  gone. 0.4.x to 0.6.8 keep the module under MIT or Apache-2.0.
- **Infallible operations that used to return a wrong value panic now:**
  `asin`, `acos` outside `[-1, 1]` and `atanh` outside `(-1, 1)`, `acosh`
  below 1 (0.6.7 returned a plausible number, e.g. `asin(-2097152) = 0`);
  the balanced-ternary `add/subtract_ternary_tq80_80` (saturated) and
  `_tq320_320` (wrapped) on overflow. The `try_` and `_checked` forms
  return `Err`.
- **Index maps keep the index in place.** `tensor::raise_index` and
  `lower_index` returned the mapped index at position 0, which transposed
  the result for `idx > 0`; it stays at position `idx` now.
- **Panic messages** name `Fixed` (`"Fixed: addition overflow"`,
  `"Fixed::from_str: parse failed"`) instead of `FixedPoint`, and the
  infallible transcendentals panic with the function's name and the error
  (`"Fixed::asin: DomainError"`) instead of `"transcendental overflow"`.

### Changed results (more accurate)

Every change below moves a result to the correctly rounded value (nearest,
ties toward +infinity for binary; nearest, ties to even for decimal), gated
against mpmath without tolerance.

- **Transcendentals over their full range** (exp, ln, sqrt, sin, cos, tan,
  atan, asin, acos, sinh, cosh, tanh, asinh, acosh, atanh, pow, atan2), on
  the imperative and the canonical paths. A fast engine decides when its
  result lies clear of a rounding boundary; otherwise a sure path at about
  1000 bits decides. 0.6.7 missed near the top of each range: of 2,720
  cases per format, 26 (Q16.16), 198 (Q22.10; pow up to 9,048 units off),
  108 (Q32.32; the known compact `exp` defect), 582 (Q64.64; exp family up
  to 1.5e10 units), 89 (Q128.128), 673 (Q256.256; sin and cos refused large
  arguments). Now 0 of 19,040, plus 214,200 stress cases.
- **Canonical chains** (any tree with an operation) are rounded once from
  the exact value of the whole tree (binary results to storage, decimal
  results at their storage places). 0.6.7 misrounded 10 to 30 of 300 random
  chains per format, some by millions of units; now 0 of 23,100 binary and
  15,400 decimal chains.
- **Closed-form geometry**: Sphere and HyperbolicSpace distance, exp, log
  and transport, SO(3) and SE(3) exp, log, exp_map, log_map and distance,
  SO(3) transport, each component correctly rounded (0 of 41,860; 0.6.7 was
  within a few units).
- **`sqrt`** is the exact integer root on words up to 256 bits (0.6.7 was 1
  unit off on about 1 input in 2,000 at Q22.10, e.g. raw 1023 gave 1024).
- **Decimal transcendentals** compute on a word chosen by the number of
  places D (`Dp<D>: DecimalTier`), with a wider sure word on an ambiguous
  rounding: the result no longer depends on a build profile. 0.6.7
  double-rounded at D <= 4 and overflowed above its profile's digits; now
  1573 of 1573 mpmath cases exact at every D. `atanh` near -1 lost
  significant digits (formed its ratio on x); fixed.
- **`DecimalFixed::to_f64_lossy`** is the nearest binary64 of the decimal
  (0.6.7 divided two converted floats and rounded twice).
- **Constants**: phi, sqrt 3 and sqrt 2 carried 138 to 253 bits (below a
  Q256.256 unit); Euler's gamma was 5772/10000 in the evaluator; `E_SQUARED`
  returned e. All now below 2^-381.
- **`compute_tier::exp`** raw values were 4.4e8 compute units off at
  Q64.64 and 8.6e60 at Q256.256 (a missing Taylor term); fixed.
- **RationalNumber** numerator, denominator, Display, `is_integer` and
  `is_one` read only the low 128 bits of the 256- and 512-bit tiers; fixed.

### Fixed

- serde: `Fixed`, `FixedVector`, `FixedMatrix`, `Tensor` and `ManifoldPoint`
  could not be deserialized from formats that write bytes as an array of
  numbers (JSON, among others); the visitors accept sequences now.
- The compact byte form of a word's minimum value panicked; it serializes
  now.
- Engine defects found by the full-range gate: the Q128.128 `exp` Taylor
  tail stopped at x^2/2; the tier-6 `exp` tables carried about 311 of 512
  bits; pi/2 was a storage-precision constant on two compute tiers; the
  compute-tier `atan` series stopped at 2^-85 / 2^-165.

### Removed

- `FixedPoint`, `BinaryStorage`, `ComputeStorage`, `frac_config`,
  `DeploymentProfile`, `profile_tag`, the profile features and the
  environment variables (see "Changed (breaking)").
- `DecimalFixed::from_raw_checked`: it compared a raw value with an
  integer-part bound and rejected valid raws; every `i128` is a valid raw.
- The `legacy-tests` feature (it gated nothing).
- The `tq19` module and the `inference` feature (see `g_math_inference`).

### Added

- `Fixed<S, F>`, `FixedNum`, the aliases `Q16_16` .. `Q256_256`, the word
  traits `Storage`, `WideInt`, `CircleStorage`, `Scalar`, `MatrixFunctions`,
  `Compute<T>`, and the wide integers `I256`, `I512`, `I1024`, `I2048` as
  documented public types (they were hidden).
- `DecimalTier` and `Dp<D>`: the words a `DecimalFixed<D>` computes on.
- `from_bytes_legacy`, `legacy_tag`, `format_tag` on `Fixed`.

### Performance

Release, one quiet machine, median of 9 alternating runs against 0.6.7
built once per profile:

- Arithmetic, `exp`, `ln`, `sin`, dot products and matrix-vector products at
  parity with 0.6.7 at the narrow formats; at Q64.64 and Q128.128 `exp`,
  `ln` and `sin` cost 12 to 33 ns more (the correct-rounding check).
- `atan` 9 to 76x faster at Q64.64 and wider; `sqrt` 37 to 340x faster at
  the narrow formats (14 to 50 ns) and 3 to 4x at Q64.64 / Q128.128.
- Canonical chains 1.2 to 1.9x slower (3.4x at Q22.10) and SO(3) `exp` 1.1
  to 1.5x slower (9.8x at Q22.10): the price of rounding them correctly.
- One binary with all six formats is 9.8 MB of code, against 10.1 MB for the
  six 0.6.7 builds together.

## [0.6.8] - 2026-10-17

### Upgrading

Deprecation only. No function changes a result: everything in 0.6.7
returns the same integers.

### Deprecated

- The `tq19` module (`g_math::tq19`, `g_math::fixed_point::tq19`) and with it
  the `inference` feature. From g_math 0.7.0 the ternary inference kernels
  (TQ1.9 and its planar, hybrid and row-scaled forms, the five-trit form,
  the weight decoders and quantisers, the parallel and wide-output matvecs)
  are the separate, separately licensed crate `g_math_inference`; 0.7.0
  removes the module and the feature. Every use of the module now prints a
  deprecation warning naming the new crate. `compute_tier`, which was also
  behind `inference`, stays in g_math 0.7.0 without a feature gate.
- Releases 0.4.x to 0.6.8 keep the module under their MIT or Apache-2.0
  licences.

## [0.6.7] - 2026-10-05

### Upgrading

Additions only. No existing function changes a result: everything in 0.6.6
returns the same integers. Nothing to do unless you want the new functions.

### Added

**Wide tier (`g_math::wide`, every profile)**

- `sigmoid_q64`, `softplus_q64`, `silu_q64`: gate functions on Q64.64
  integers, built on the Q64.64 `exp` and `ln` engines in sign-split forms
  that cannot overflow. Measured against mpmath on 400 inputs each
  (`|x| <= 40`): within 3, 9 and 79 units of `2^-64` (silu's error is the
  sigmoid's times `|x|`).
- `narrow_q64(v, frac_bits)`: one rounding of a Q64.64 value to fewer
  fractional bits, nearest with ties toward +infinity. Narrowed to 40 and to
  20 fractional bits, the three functions above were the nearest value on
  every tested input. They are not proven correctly rounded: a result can
  differ from the nearest value when the exact value lies within the
  Q64.64 error of a rounding boundary.
- `sqrt_q64` and `sqrt_q64_to(x, frac_bits)`: the square root correctly
  rounded, by exact integer arithmetic on the radicand. `sqrt_q64_to` rounds
  once at the precision asked for. Narrowing `sqrt_q64` afterwards rounds
  twice and can differ (`sqrt(1 + 2^-40)` at 40 bits does).
- `mul_div_floor`, `mul_div_nearest` (`i128`) and `mul_div_floor_u128`:
  `a * b / d` with the product formed exactly at double width.
  `Err(DivisionByZero)` or `Err(TierOverflow)`, never a wrapped product.
- `try_ratio_from_str`: a decimal literal as the exact fraction it denotes,
  in lowest terms (`"0.25"` gives `(1, 4)`, `"10000000.0"` gives
  `(10000000, 1)`). An integer literal is one whose denominator is 1. With
  `mul_div_floor` this covers exact scaling by a parsed ratio. No rational
  type is added.

**Fused**

- `fused::sigmoid_mul(x, gate)`, `sigmoid_mul_slice`, `sigmoid_mul_in_place`:
  `x * sigmoid(gate)` with the sigmoid at the wide tier (Q64.64 on realtime
  and compact, the compute tier on wider profiles), the product exact and
  one rounding. Infallible, since `|x * sigmoid| <= |x|`. 0 units from
  mpmath on 240 cases on every profile and on realtime at 8 to 24
  fractional bits.
- `fused::entropy(weights)`: `-sum(w ln w)` in nats, terms at the wide tier,
  one rounding. 0 units from mpmath on 60 cases (up to 300 weights) on every
  build. `Err(DomainError)` for a negative weight.

**Caller-provided output buffers**

- `fused::dot_many_into`, `softmax_mix_flat_into`,
  `softmax_mix_flat_values_into`: the existing functions writing into slices.
- `matvec_batch_par_into` on `TQ19Matrix`, `PlanarTQ19`, `HybridTQ19`,
  `RowScaledTQ19` and `RowScaledTQ5` (feature `inference`): a batch written
  into one flat, batch-major buffer (`out[b * rows + r]`). No result vector
  is allocated; rows are still computed in parallel.
- Each returns the integers its allocating twin returns
  (`tests/batch_into_validation.rs`, batch sizes across the kernels' tile
  boundaries). `RowScaledTQ5::matvec_batch_par` is now built on the buffer
  form: same outputs as 0.6.6, and measured 2 to 18 percent faster on a
  1024 x 4096 matrix; the buffer form a further 4 to 16 percent on the
  vectorised path.

### Verification

`scripts/generate_gate_refs.py` (mpmath at 140 digits, exact integers and
`Fraction`) and `tests/wide_gates_validation.rs`: 1,600 Q64.64 references,
600 signed and 300 unsigned `mul_div` triples, 200 ratio literals.

## [0.6.6] - 2026-10-05

### Upgrading

One defect fix in the `inference` feature. Nothing else changes: every other
result is the same integer as in 0.6.5, and so is every quantiser output for
rows whose values lie within 2^100 of each other.

**Do you need to act?**

- **You call `tq19::quantize::quantize_tq5_rowscaled` or
  `quantize_tq19_rowscaled` on bfloat16 weights** → Upgrade. If a row holds a
  value near the bottom of the bfloat16 range (around 2^-124) beside ordinary
  weights, 0.6.5 either panicked or, in a release build, could return wrong
  codes for that row. Re-run any conversion made with 0.6.5 on data that may
  contain such values; conversions of rows without them are byte-identical.
- **Anything else** → Nothing to do.

### Fixed

- **Row-scaled quantisers on rows with a wide exponent gap.** `row_max`
  compared two values by shifting one mantissa left by the difference of
  their binary exponents, in 128 bits. bfloat16 exponents span 2^-133 to
  2^120, so two elements of one row can differ by far more than that; from a
  gap of a little over 100 bits the shifted product left the integer. In a debug build this
  panicked ("attempt to multiply with overflow"). In a release build the
  comparison could pick a tiny element as the row maximum, after which the
  codes of the ordinary elements were computed from a wrapped product:
  `quantize_tq5_rowscaled` then panicked in `RowScaledTQ5::from_parts`
  ("code outside [-121, 121]") or returned wrong codes that happened to be in
  range, and `quantize_tq19_rowscaled` returned wrong codes. The comparison
  now decides by the exponents alone once they differ by 11 or more (a
  mantissa is below 2^11, so the larger exponent is the larger value) and
  shifts by less than 11 bits otherwise. With a correct row maximum the
  per-element quotient needs no shift above 10 bits either, and that is now
  asserted. binary16 rows were never affected (their exponents span 40 bits).

  The 0.6.5 reference matrices had no row with a gap above 14 bits, which is
  why the gate passed. `scripts/generate_weight_bits_refs.py` now also emits
  a 32-row bfloat16 matrix from the exact-rational model: values near 2^-124
  before and after ordinary weights, a row of tiny values only, rows spanning
  2^-126 to 2^10 in both directions, subnormals beside 1.0, and 26 random
  rows over the whole range that has a 64-bit row scale. Both quantisers
  match the model on all 288 elements and 32 scales
  (`tests/weight_bits_validation.rs`); the two new tests fail on 0.6.5 in
  debug and in release.

## [0.6.5] - 2026-10-05

### Upgrading

Defect fixes and additions. No existing function changes a result in range:
every in-range value is bit-identical to 0.6.4. What changes is what happens
outside the range (values that used to wrap or come back plausible-but-wrong
are now a panic or a typed error), plus new functions.

**Using `DecimalFixed` for money?** Use 0.6.4 or later, and prefer this
release. Before 0.6.4 a value between -1 and 0 printed without its sign
(`-0.07` as `0.07`), the parser accepted a doubled sign (`"--5"` gave 5), and
the operators saturated on overflow and on division by zero instead of
failing. 0.6.5 adds the tie rule (`DecimalRounding`) and the one-rounding
`mul_div`.

**Do you need to act?**

- **You use `g_math::tq19` (feature `inference`)** → The dot products and
  matvecs (`tq19_dot`, `trit_dot`, `packed_trit_dot`, `TQ19Matrix::matvec*`,
  `PlanarTQ19` / `HybridTQ19` matvecs, `packed_trit_matvec*`) panic with
  "tq19: result exceeds storage range" where they used to wrap. Nothing to do
  unless you relied on wrapped outputs.
- **You serialize `FixedPoint` with `to_bytes` on the realtime profile at a
  `GMATH_FRAC_BITS` other than 16** → The tag byte is now `0x80 | FRAC_BITS`
  (0x8A at Q22.10) and `from_bytes` refuses the old `0x05`. Read bytes written
  by 0.6.4 or earlier with `FixedPoint::from_raw_bytes(&bytes[1..])`. Q16.16
  and every other profile write and read exactly the bytes they did before.
- **You enable more than one profile feature, or set `GMATH_PROFILE` to a
  value the crate does not know** → The build now fails with a message
  instead of picking a profile for you.
- **You pass a negative epsilon to `fused::rms_norm_factor`** → A negative
  `mean + eps` is `Err(DomainError)`; it used to be `Ok(0)`.

### Added

Decimal:

- **`DecimalRounding::{HalfEven, HalfUp}`** and the methods that take it:
  `DecimalFixed::try_mul_with`, `try_div_with`, `try_mul_div_with`,
  `convert_with_rounding_mode`, `try_convert_with_rounding`. `HalfUp` sends a
  tie away from zero (commercial rounding) and is applied to the magnitude, so
  `f(-x) == -f(x)`. The methods without a mode and the operators keep half to
  even: no existing result moves. The tie rule is a policy rather than
  arithmetic: half to even is unbiased over a series, while a counterparty
  that recomputes one field usually specifies half up. For an included-tax
  share `t * R / (100 + R)` the two rules differ on 1 amount in 12 at a 20%
  rate and 1 in 56 at 12%, and never at the other whole-percent rates tested.
- **`DecimalFixed::mul_div` / `try_mul_div`**: `self * num / den` with one
  rounding from the exact value (256-bit product, one division). `num` and
  `den` may carry a precision of their own. Staging the same computation as a
  product at six decimals, a division and a narrowing to two rounds three
  times and lands one unit away on 22 of 1,200,000 tax cases, all at rates
  with two decimal places.
- **`try_div` contract, documented**: one rounding, from the exact quotient
  `a * 10^DECIMALS / b`. It always worked this way; it is now a stated
  guarantee.

Core types:

- **`FixedPoint` is `#[repr(transparent)]`** over its raw storage integer, as
  a documented guarantee, with zero-copy slice views `FixedPoint::raw_slice`,
  `from_raw_slice`, `raw_slice_mut`, `from_raw_slice_mut`, and
  `FixedVector::as_mut_slice`.
- **`FixedVector::rotate_pairs(sin, cos, rotary_dim)`**: rotates the pairs
  `(v[i], v[i + rotary_dim / 2])`, leaving the tail untouched. Each output is
  rounded once from the exact `x0 * cos - x1 * sin` (or `x0 * sin + x1 * cos`):
  the correctly rounded value, where the operator expression rounds each
  product first and can be a unit off.

Fused operations:

- **`fused::dot_many(query, keys_flat, dim)`**: one query against many keys in
  one contiguous buffer, each result rounded as `dot` rounds.
- **`fused::softmax_mix_values`, `softmax_mix_flat`,
  `softmax_mix_flat_values`**: `softmax_mix` without the observer weights
  and/or over one contiguous value buffer. Same mixed output.
- **`fused::rms_norm` / `rms_norm_in_place`**: RMS normalisation with a
  learned scale, `x[i] * weight[i] / sqrt(mean(x^2) + eps)`, each output
  rounded once. The sum of squares is exact, the reciprocal root is taken on a
  radicand scaled into `[1, 4)` (full relative precision at any input size),
  and the exact triple product is rounded to storage once. This is not
  `x[i] * rms_norm_factor_eps_wide(..) * weight[i]`, which rounds the factor
  and both products to storage (at 10 fraction bits a factor of 0.05 alone is
  0.4% off). On realtime the work is done in 128-bit integers at Q64.64, so
  the epsilon enters exactly and the result does not depend on the compute
  tier's `2 * FRAC_BITS`. Gate: `tests/one_rounding_validation.rs`, mpmath
  references, 0 units on every profile and every gated realtime split.

Inference (feature `inference`):

- **`tq19::RowScaledTQ5`** (realtime): five-trit row-scaled matrices, one i8
  code in `[-121, 121]` per weight plus a Q32.32 scale per row. `matvec`,
  `matvec_par`, `matvec_batch_par`, `matvec_q2f`, `matvec_q2f_par`,
  `write_to` / `read_from`. AVX2 kernels on 16-bit halves of the activations
  with a scalar fallback; every path computes the same integer per row.
- **`tq19::bits`**: binary16 and bfloat16 bit patterns to fixed point by
  integer shifts (`decompose`, `to_raw` at any fractional width, `to_q64_raw`,
  `to_storage_raw`, `to_fixed`, `to_tq19_raw`, and the `WeightBits` matrix).
- **`tq19::quantize`**: `quantize_tq19`, `quantize_tq19_rowscaled`,
  `quantize_tq5_rowscaled` from `WeightBits`, by exact rational rounding.

### Changed (faster, same results)

- **`FixedVector::dot`** and the dot products inside the matrix operations, on
  the realtime profile with AVX2: for 32 or more elements the operands are
  bounded first, and when `len * max|a| * max|b| < 2^63` proves that no
  partial sum can overflow, the sum runs without the per-term check, which
  the compiler vectorises. Same integer; an input that does overflow still
  takes the checked loop and panics as before. Measured against 0.6.4: 1.3x
  faster at 32 elements, 2x at 128, 2.6x at 1024; unchanged below 32.
- **`fused::softmax_mix`** on the realtime profile at 15 or fewer fractional
  bits: the numerators accumulate in plain i64 where bounds prove it exact
  (`(e * v + 2^(F-1)) >> F` is the compute-tier product without the 128-bit
  intermediate). Measured: 2x to 4x faster; bit-identical to the 0.6.4 body,
  which is kept as the test reference.

### Fixed

- **tq19 narrowing wrapped.** The narrowing from the compute tier to storage
  in the TQ1.9 and packed-trit kernels was an `as` cast, the one place left
  where an infallible narrowing did not follow the crate's rule (panic, never
  wrap). On realtime `trit_dot(&[1, 1], &[2^30, 2^30])` returned `-2^31` and
  `tq19_dot(&[MAX_RAW; 8], &[i32::MAX; 8])` returned `-436426` for a true value
  of 25,769,367,350. All of them now panic when the result does not fit
  storage. In range they return the same integers as before.
- **`packed_trit_dot` narrowed before scaling.** The accumulated dot was
  narrowed to storage and then multiplied by the block scale, so a dot above
  the storage range wrapped even when the scaled result fit. On realtime and
  compact the scale is now applied to the accumulator itself (one exact
  product, one rounding to nearest); the result is checked.
- **AVX2 trit kernel and `i32::MIN`.** The realtime AVX2 path applied the trit
  sign in 32 bits, where negating `i32::MIN` gives `i32::MIN` back, so a row
  of eight or more elements containing that activation under a `-1` trit
  differed from the scalar path by `2^32`. The kernel now detects that lane
  and sums the row exactly; rows without it run the same instructions as
  before plus two per iteration (measured at parity with 0.6.4).
- **Realtime TQ1.9 rows longer than 65,536 columns** could overflow the i64
  accumulator with worst-case weights and activations. Such rows are now
  summed exactly and checked; shorter rows keep the unchecked SIMD loop
  (the bound `2^16 * 2^15 * 2^31 < 2^63` makes it safe).
- **`fused::rms_norm_factor` and `rms_norm_factor_eps_wide` with a negative
  radicand** returned `Ok(0)`: the square-root kernel answers a negative
  argument with a sentinel and only zero was checked. Now `Err(DomainError)`.
  A negative epsilon whose `mean + eps` is still positive stays a value.
- **Serialization tag did not record the fractional split.** Every realtime
  build wrote tag `0x05`, so `FixedPoint::from_bytes` in a Q22.10 build
  accepted Q16.16 bytes and read them at the wrong scale. See Upgrading. The
  vector, matrix, tensor and manifold-point formats never carried a tag; the
  module documentation now says so.
- **Conflicting profile selection was silent.** With two profile features
  enabled (which Cargo does whenever two crates in a build ask for different
  ones) `build.rs` picked by a fixed priority, and an unknown `GMATH_PROFILE`
  value fell through to the default profile. Both are now build errors.
  `GMATH_PROFILE` overriding a single enabled profile feature stays allowed
  and prints a build warning.
- **Top of the decimal UGOD ladder truncated.** A tier-6 product or quotient
  wider than 512 bits kept its low words, and a tier-5 quotient wider than 256
  bits kept its low 256. The product and the tier-6 quotient are now
  `Err(TierOverflow)` (the canonical layer falls back to exact rational), and
  the tier-5 quotient promotes to tier 6.
- **`Currency` and `HighPrecisionCurrency`** were listed as public types but
  reachable only through a hidden module path. They are re-exported at
  `g_math::fixed_point`.
- **`DecimalFixed::from_decimal_str_decimal`** reported `InvalidFormat` for a
  whitespace-only string; it is `EmptyString`, like the empty string.

### Documentation

- Every `Err` condition of `fused::softmax`, `fused::softmax_mix`,
  `fused::rms_norm_factor` and `fused::rms_norm_factor_eps_wide` is stated on
  the function, with the input sizes at which the realtime compute tier
  overflows for a given `GMATH_FRAC_BITS`.
- Decimal rounding, stated precisely: results are rounded half to even.
  Inside the decimal transcendentals and inside canonical decimal chains that
  stay at the compute tier, intermediate products and quotients carry guard
  digits and round half away from zero before the one half-even narrowing.
  The 0.6.4 notes said "half to even wherever it occurs", which is true of
  results and not of those intermediates. No behaviour changed.

### Validation

`tests/defects_065_validation.rs`: one regression per defect with exact
integer references, the loud path, and the in-range value. Runs on every
profile and at Q22.10 in the `fused-tq19-precision` workflow. A differential
probe linking 0.6.4 and 0.6.5 into one realtime Q22.10 binary found no
differing bit in range (4,160 dot cases against an exact integer reference,
every matrix form, 2,000 RMS-norm and softmax cases) and no slowdown in the
TQ1.9 matvec or the trit dot.

New gates for the additions: `tests/decimal_rounding_mode_validation.rs`
(1.2 million tax cases under both tie rules against an independent integer
reference, with the tie counts and the 22-case pin from an exact-rational
model; the 256-bit path), `tests/weight_bits_validation.rs` (every one of the
65,536 bit patterns of both formats against exact-rational checksums; the
quantisers against literal expectations), `tests/tq5_validation.rs` (every
kernel path against an i128 reference), `tests/layout_and_rotation_validation.rs`,
and in-crate tests holding the faster `dot` and `softmax_mix` paths equal to
the checked ones at raw extremes.

`tests/compute_tier_validation.rs` now has mpmath references for every
realtime split (`GMATH_FRAC_BITS` 2 to 30); its tables were Q16.16 only, so
the suite failed at any other split, and the split workflow never noticed
because it built without the `inference` feature. Measured at every split:
primitives 0 compute-tier units, composed forms at most 1, storage results
exact from 5 fractional bits up (at 2, 3 and 4 the second rounding can land
one unit away). The `realtime-splits` workflow now builds with `inference`.

## [0.6.4] - 2026-09-25

### Upgrading

Mostly additive (new functions, the `g_math::wide` module, `try_` twins), with
three kinds of behaviour change: an overflow that used to wrap or saturate now
panics (or returns an error from the new `try_` twin); results that were
rounded several times are now rounded once, so computed values move toward the
exact result; and several functions that returned wrong values now return the
right ones. Everyone on `^0.6` receives it on their next `cargo update`.

**Do you need to act?**

- **You rely on `FixedPoint` `+ - * /` or unary `-` wrapping on overflow** →
  They now panic ("FixedPoint: addition overflow", "division by zero", ...),
  like every other infallible path in the crate. Use `try_add`, `try_sub`,
  `try_mul`, `try_div`, `try_neg` for `Err(TierOverflow)` /
  `Err(DivisionByZero)`, or the canonical API (`gmath`/`evaluate`) for
  automatic promotion. In range the results are bit-identical to 0.6.3.
- **You rely on `DecimalFixed` operators saturating** at `i128::MAX` /
  `i128::MIN` (overflow, division by zero) → They now panic; the new
  `try_add`, `try_sub`, `try_mul`, `try_div`, `try_neg` return the error.
  `from_parts` with a fraction of `10^DECIMALS` or more panics instead of
  clamping; `integer_part`, `fractional_part`, `abs` and
  `convert_with_rounding` panic where they wrapped or saturated.
- **You call `FixedPoint::to_int` on values of 2^31 or more** (embedded and
  wider) → It wrapped; it now panics. `try_to_int` returns the error.
- **You call `FixedPoint::from_int` out of range** → It panics (it shifted
  without a check); `try_from_int` returns the error.
- **You persist or compare computed results bit for bit** → Solvers,
  factorizations, eigen-, singular-value and Schur decompositions, ODE
  integrators, geodesics, manifold and Lie-group maps, curvature, projective
  maps and tensor decompositions now round once instead of at every step, so
  their results move (toward the exact value; see "State carried at the
  compute tier"). Conversions (`from_str`, `from_f64`, `from_int`) and the
  scalar transcendentals are unchanged.
- **You use `sectional_curvature`, `StiefelManifold::distance`, or
  `Grassmannian::log_map` / `parallel_transport` with k >= 2** → They returned
  wrong values (see Fixed); results change.
- **You call `HyperbolicSpace` `distance` / `log_map` with points off the
  hyperboloid's upper sheet** → They now return `Err(DomainError)` instead of
  clamping the Minkowski product. `SPDManifold::inner_product` panics on a
  singular base point instead of silently using the identity metric.
- **You build `LUDecomposition`, `QRDecomposition` or
  `CholeskyDecomposition` with a struct literal** → They now carry private
  compute-tier factors; obtain them from `lu_decompose` / `qr_decompose` /
  `cholesky_decompose`. The public fields are unchanged.
- **You depend on how `DecimalFixed` rounds an exact tie** → Decimal rounding is half to even
  wherever it occurs (transcendental results, dp above the compute dp,
  `from_binary_q256`); it was half away from zero or truncation in places.

- **You call `FixedPoint::from_str` with plain decimals of up to 38 fraction
  digits** → Nothing changes: the results are bit-identical to 0.6.3 (checked
  against the old path on 20,000 random literals per profile). Exponent
  notation (`"1e-06"`, `"1.5e3"`) now parses instead of panicking, `.5` and
  `5.` are accepted, and literals with more than 38 fraction digits are rounded
  exactly instead of being truncated to 38 digits first.
- **You call `from_str` on realtime at `GMATH_FRAC_BITS=10` with 4 fraction
  digits and a magnitude of 214748.3648 or more** → 0.6.3 returned a wrapped,
  wrong value (`"467295.6470"` gave 37799.9); you now get the right one.
- **You pass a small RMSNorm epsilon on realtime** → `rms_norm_factor` is
  unchanged and still drops any epsilon below `2^-FRAC_BITS`; switch to
  `rms_norm_factor_eps_wide` to apply it at the compute tier.
- **You write hex or binary literals (`"0xFF"`, `"0b101"`) in `gmath()` or
  `from_str`** → They now denote their integer (`0xFF` is 255) on every path.
  0.6.3 stored the digits as raw storage bits, so `gmath("0xFF")` evaluated to
  `255 / 2^FRAC_BITS` alone, to `1 + 255/65536` inside `+ 1` on embedded, and
  its exact shadow said 255; `FixedPoint::from_str("0x10")` was raw 16.
- **You evaluate canonical decimals near or beyond your profile's range, or
  literals with more than 38 digits** → You now get the exact value, the
  nearest binary value, or `Err(TierOverflow)`, where 0.6.3 returned a wrapped
  or one-unit-off value (see Fixed).
- **You reach `exp_q64_64_native` / `ln_q64_64_native` through
  `fixed_point::domains`** → `g_math::wide::exp_q64` / `ln_q64` are the same
  functions with a documented contract (bit-identical; `ln_q64` returns
  `Option` instead of the `i128::MIN` sentinel). The hidden paths stay.

### Added

- **`fused::rms_norm_factor_eps_wide(values, eps_q64)`**: RMSNorm factor with
  epsilon given in Q64.64 and added at the compute tier (`2 x FRAC_BITS`
  fractional bits), rounded once to nearest, ties toward +infinity; exact on
  compact and wider. `rms_norm_factor` took epsilon at the storage tier, where
  `1e-5` and `1e-6` are zero at realtime Q22.10, so an all-zero input was
  `Err(DivisionByZero)` rather than `1/sqrt(eps)`. The realtime compute tier
  still bounds the result: at Q22.10, `1e-5` becomes `10 / 2^20` and an
  all-zero input gives 323.83 (exact `1/sqrt(1e-5)`: 316.23); at Q16.16 it
  gives 316.23.
- **`FixedPoint::try_from_str`**, and exponent notation in `from_str`: decimal
  literals are converted exactly with integer arithmetic (any digit count) and
  rounded once to nearest, ties toward +infinity. Hex, binary, ternary,
  fraction, repeating-decimal and named-constant literals still go through the
  canonical parser. `Err(ParseError)` / `Err(TierOverflow)` instead of a panic.
- **`g_math::wide`**: `exp_q64`, `ln_q64` (returns `Option`), `sin_q64`,
  `cos_q64`, `sincos_q64` over raw Q64.64 `i128`, the same engines and results
  on every profile; `ONE_Q64`, `PI_Q64`, `TWO_PI_Q64`, `PI_HALF_Q64`, `PI_Q32`,
  `TWO_PI_Q32`, each `floor(c * 2^f)`; `try_from_str(s, frac_bits)`, the exact
  literal parser for any Q format up to 127 fraction bits. Measured accuracy
  against mpmath in units of `2^-64`: `exp` 4 relative to the result, `ln` 55,
  `sin`/`cos` 3 for `|x| <= 2 pi`, growing as `0.34 |x|` beyond because range
  reduction subtracts multiples of the truncated `PI_HALF_Q64` (1390 below
  `2^12`, 8e-11 absolute below `2^32`).
- **`FixedPoint::sincos_wide_q64(angle_q64)`** (realtime and compact): the
  computation behind `sincos_wide` without truncating the angle to Q32.32;
  `sincos_wide(a) == sincos_wide_q64((a as i128) << 32)`.
- Gate `tests/wide_q64_validation.rs` (references
  `scripts/generate_wide_refs.py`: mpmath 120 digits, exact fractions for the
  literals), CI `wide-tier` on every profile plus Q22.10.
- **`try_add`, `try_sub`, `try_mul`, `try_div`, `try_neg`** on `FixedPoint`
  and `DecimalFixed`, and `FixedPoint::try_to_int`, `try_from_int`,
  `DecimalFixed::try_from_integer`, `try_from_binary_q256`: the fallible twins
  of operations that now panic instead of wrapping or saturating. Gates
  `tests/operator_overflow_validation.rs` (every profile and realtime split
  2 to 30) and `tests/narrowing_defects_validation.rs`.
- **`DecimalFixed` `try_` transcendentals**: `try_exp`, `try_ln`, `try_sqrt`,
  `try_sin`, `try_cos`, `try_sincos`, `try_tan`, `try_atan`, `try_atan2`,
  `try_asin`, `try_acos`, `try_sinh`, `try_cosh`, `try_sinhcosh`, `try_tanh`,
  `try_asinh`, `try_acosh`, `try_atanh`. `Err(DomainError)` outside the domain,
  `Err(TierOverflow)` when a result or intermediate leaves the range,
  `Err(PrecisionLimit)` when an in-domain argument rounds onto a domain
  boundary at a compute precision coarser than `D` (for example `ln(1e-38)` at
  38 decimals on embedded). They never panic (a sweep of 14,859 extreme calls
  per build under `catch_unwind`) and equal the infallible methods bit for bit
  whenever those return. Gate `tests/decimal_try_transcendentals_validation.rs`.

### Fixed

Silent wraps and rounding slips in the canonical (`gmath`) layer, all found
while checking the parser change; each is gated in
`tests/ugod_promotion_validation.rs`, `tests/wide_q64_validation.rs` or the
parser equivalence unit test:

- **Decimal literals wrapped on realtime and compact.** `parse_decimal` stored
  `value * 10^dp` in the storage-width decimal through a truncating cast. At
  `GMATH_FRAC_BITS=10`, `gmath("467295.6470")` was 37798.9, `"214748.3648"` was
  -214748.3648 and `"3000000.0001"` was -6477.1. Beyond the decimal storage the
  literal is now kept as the exact rational.
- **Decimal arithmetic results wrapped on every profile.** Decimal UGOD promoted
  correctly, then `decimal_to_storage` narrowed the promoted result back with
  truncating casts (`as i32`, `as_i128`, `as_i256`): at Q22.10
  `214748.3647 + 1` was -214747.3649. It is now checked, and add, subtract,
  multiply and divide fall back to the exact rational.
- **Decimal-to-binary coercion wrapped out-of-range values on every profile**
  (`decimal_to_binary_storage`; at Q22.10 `"-3745932.2"` in binary mode came
  back as an in-range value). It now returns `TierOverflow`.
- **Decimal compute results rounded toward zero when converted to binary**
  (`decimal_compute_to_binary_storage`), up to one unit off the nearest rule the
  rest of the crate uses. Now nearest, ties toward +infinity.
- **Literals past 38 digits.** The I256 fallback (integer part times `10^dp`
  beyond i128) truncated toward zero, one unit off on embedded, balanced and
  scientific; wide profiles dropped fraction digits past 38 (76 on scientific)
  before converting, which on balanced (one unit is 2.9e-39) can lose whole
  units; the scientific two-part path rounded ties away from zero; integer
  parts past i128 were a `ParseError` even where the profile's range holds
  them; on realtime and compact, digits past the 38-digit rational budget
  were dropped, which can turn a value just past a tie into a tie. All of
  these now use the exact converter behind `FixedPoint::try_from_str`.
- **Hex and binary literals** mixed three meanings and wrapped beyond the
  storage width (see Upgrading); they are now integers through the same range
  check as decimal integers.
- `sincos_wide`'s documentation example called a function that does not exist.

Defects that only showed at a realtime split other than Q16.16 (found by
running the whole suite at `GMATH_FRAC_BITS=10`, where 49 tests failed; 0 now),
plus the ones behind them that affect every profile:

- **`StackValue::to_rational` read realtime binary values with 16 fraction
  bits** whatever `GMATH_FRAC_BITS` was: at Q22.10 every shadowless binary value
  came out 64 times too small (`-1000 + 1/1` became -999/64).
- **Curvature finite differences hardcoded 16 fraction bits** on realtime: the
  step was 2.0 and the `1/(2h)` scale 64 times too large at Q22.10, so
  Riemann, Ricci and sectional curvature were wrong at any other split. The
  shift is now checked instead of wrapping on overflow, on every profile.
- **RK4 rounded h/6 to storage before using it**: at h = 0.01 on Q22.10 every
  step ran 20% long (a flat geodesic ended at 1.171, not 1); at Q16.16 the same
  test was 38.7 units off. Every Runge-Kutta stage is now formed at the compute
  tier from the exact coefficients and rounded once, on every profile.
- **Dormand-Prince (`rk45_integrate`) left the b*7 k7 term out of its
  4th-order solution**, so the error estimate carried a constant `h k / 40`
  instead of the local error; its tableau coefficients were also rounded to
  storage, and the step-growth test `err < tol / 32` rounded to zero for small
  tolerances. All three fixed (one extra function evaluation per step).
- **Verlet's half kicks used a floored h/2** for an odd raw step.
- **`geodesic_integrate` rounded T/N to storage**, so N steps missed T by up to
  N/2 units (0.977 instead of 1 at Q22.10, N = 100); step k now runs from
  round(kT/N) to round((k+1)T/N).
- **Matrix exponential and logarithm coefficients were rounded to storage**:
  the Pade coefficients were 21-digit decimals parsed at storage precision (b5
  and b6 were 0 at 10 fraction bits, and the wide profiles got 21 digits rather
  than their own), and the log series k/(k+1) likewise. Both are now exact
  fractions at the compute tier.
- **`downscale_to_storage` checked the range before adding the round bit**, so
  a value rounding up to 2^(W-1) passed the check and then overflowed (a panic
  in debug builds, a wrap in release), on every profile.

Realtime splits other than 16 and 10 (`GMATH_FRAC_BITS` 2 to 30; the suite now
gates 8 to 24 in full and the rest with correctness gates) exposed more of the
same classes, all fixed:

- **Silent wraps at narrow ranges.** `FixedPoint::from_int` shifted without a
  range check (now panics; new `try_from_int`); `make_compute_int` likewise;
  `compute_divide` narrowed its quotient with a truncating cast on every profile
  and returned the wrapped value as `Ok` (now `Err(TierOverflow)`); symbolic,
  decimal and decimal-compute values converted to the compute tier through
  unchecked casts (`atan(999999999)` at 24 fraction bits returned -pi/2);
  compute-tier sums in dot products, norms and the fused operations used plain
  additions (now checked). Library code that turned counts or constants into
  storage values (`from_int(720)` in the Rodrigues series, `from_int(n)` for a
  vector length or `n!`) no longer requires them to fit the storage range.
- **Rodrigues threshold** `0.001` was zero at 8 fraction bits, so `exp(0)` erred
  and `log(I)` panicked on SO(3) and SE(3); it is now at least one unit.
- **`rms_norm_factor`, `softmax`, `softmax_mix`** panicked instead of returning
  `Err(TierOverflow)` when a result left storage.

Wrong results and silent wraps found while moving state to the compute tier
(each gated in the test named with the change):

- **`sectional_curvature` returned rounding noise on every profile.** It
  contracted `R^l_ijk u^i v^j v^k w_l`, which is exactly zero because `R` is
  antisymmetric in its last two indices (the sphere of radius 1.5 gave 0.0,
  not 1/r^2 = 0.444). It now computes `<R(u,v)v, u>`.
- **`StiefelManifold::distance` returned the square root of the distance**
  (`frobenius_norm(..).sqrt()`, and `frobenius_norm` already takes the root).
- **`Grassmannian::log_map` and `parallel_transport`** paired the i-th largest
  sine with the i-th largest cosine, wrong for k >= 2 with distinct angles, and
  used the wrong singular vectors, which flipped the sign for k = 1 when
  `Q1^T Q2 < 0`.
- **SO(3) and SE(3) `lie_exp` returned `Err(DivisionByZero)` for small
  angles** on realtime (theta^2 rounded to zero at storage precision while
  theta was above the series threshold: `omega = [0.002, 0, 0]` at Q16.16).
  The SE(3) small-angle branch kept only the constants 1/2 and 1/6: 746 units
  at |omega| = 8.8e-6 on Q64.64, over 10^6 on Q128.128 and Q256.256.
- **Sphere and hyperbolic `exp_map` / `log_map` panicked at 24 fraction bits**
  for tangents shorter than 1/128 (1/theta left the storage range).
- **`FixedPoint::atan2` panicked on every realtime split** (`atan2(1, 1)`):
  the direct engine call passed the `Q(2F)` compute values to the Q64.64
  engine unscaled and truncated its angle. `try_atan2` was right; the two now
  agree bit for bit (`tests/try_direct_bypass_validation.rs`).
- **`cross_ratio` returned a false `DomainError`** at 8 to 12 fraction bits
  when a small nonzero denominator rounded to zero.
- **`FixedPoint::to_int` wrapped** at 2^31 on embedded and wider
  (`"3000000000"` gave -1294967296).
- **`DecimalFixed`**: transcendental results beyond i128 wrapped (`exp(50)` at
  19 decimals on embedded); large inputs were truncated into the realtime and
  compact compute tier (`sqrt(20)` at 18 decimals on realtime gave 1.2463);
  `from_binary_q256` wrapped (`2^300` gave a negative value); `from_integer`
  overflowed, `from_parts(1, 100)` gave 1.99, `integer_part` wrapped; the
  operators saturated on overflow and division by zero; `Display` dropped
  the sign of values in (-1, 0) (`-0.5` printed `0.5`); the parser accepted
  `"--5"` and `"1.+5"` and rejected fractions of 20 or more digits.
- **Decimal `exp` was inaccurate at large arguments and wrapped on
  realtime.** Its integer-power table was `e * e * ... * e` at the compute
  precision, multiplying `e`'s rounding by k: realtime `exp(22)` at 4 decimals
  was 446565 units off, `exp` past 22.9 wrapped (`exp(22.9451)` gave
  -9222509832.1468), embedded lost up to 267 units at 19 decimals, balanced
  490 at 38, scientific 20 at 77 with errors for large negative arguments;
  its `|x| > 30` path shifted without a check (compact `exp(44.28)` gave
  -1.7e28). It now reduces `x = n ln2 + r` at a wider working precision and
  rounds once: correctly rounded over the whole range on every profile
  (`tests/decimal_exp_range_validation.rs`, mpmath at 500 digits). `sinh`
  and `cosh` combine both exponentials at that precision.
- **Decimal `sin`/`cos` range reduction** used pi at the compute precision and
  an i64 quadrant count that wrapped: up to 19938 units off at 4 decimals on
  realtime (`sin(1e9)` had the wrong sign), garbage at 0 decimals on embedded,
  panics for large arguments on balanced and scientific. The reduction is now
  exact at the wider precision; results are correctly rounded.
- **Decimal `tanh`** formed `2x` before any check (wrapped on realtime for
  |x| > 4.6e9); **`asinh` / `acosh`** squared their argument past the compute
  tier (`asinh(1e30)` on embedded died in `sqrt`), and `asinh` of a negative
  argument cancelled; it is now odd by construction.
- **`DecimalFixed` `sin`, `cos`, `sincos`, `atan` and `tanh` panicked on the
  compute tier's minimum value**, as did the compact decimal wide multiply;
  `atan2` failed when `|y/x|` left the compute tier although the angle is
  representable (it now uses `sign(y) pi/2 - atan(x/y)` there). Behaviour
  change: `DecimalFixed::sqrt` of a negative argument below the compute
  resolution panics (it returned 0), like every other negative argument.
- **Canonical compute-tier arithmetic** (`gmath` chains of transcendental
  results, binary and decimal) wrapped on overflow; it now returns
  `Err(TierOverflow)` like the rest of the canonical layer.
- **`I256` and `I512` `Display`** printed values beyond i128 truncated (or as
  a saturated approximation); it is exact at every width.
- **Compute-tier arithmetic wrapped or truncated**: `compute_add`,
  `compute_subtract`, `compute_multiply` and `compute_negate` wrapped (and the
  multiply narrowed with unchecked casts), and every compute-tier quotient was
  truncated toward zero instead of rounded to nearest. `D256`, `D512`,
  `I256`, `I512`, `I1024` and `I2048` division by zero returned a saturated
  quotient (or 0); it now panics like integer division. The scientific `ln`
  engine's Q512.512 divide returned 0 for a zero divisor and narrowed its
  quotient unchecked (both unreachable from its table-factor callers, now
  asserted).

One rounding instead of two, and no overflow of intermediates that were never
results (owner decision: rework rather than document):

- `FixedVector::dot` and `dot_precise` **floored** the compute-tier sum; they now
  round to nearest, ties toward +infinity, like `mat_mul` and every other binary
  result (results move by at most one unit, toward the exact value).
- Norms and distances (`FixedVector::length`, `metric_distance_safe`,
  `frobenius_norm`, the Grassmann distance, the SO(3) angle) rounded the sum of
  squares to storage and then took the root: two roundings, amplified by
  1/(2|x|) for small norms, and an overflow once the SQUARED norm left storage.
  The root is now taken at the compute tier with one rounding.
- `qr_decompose` rounded ||x||^2 and v^T v to storage and R and Q after every
  reflection; both now stay at the compute tier (see "State carried at the
  compute tier" below).
- The Minkowski product of `HyperbolicSpace` rounded its spatial and temporal
  parts separately before they cancel; it is one compute-tier sum.
- `symmetrize` / `antisymmetrize` rounded the sum of n! terms and multiplied by
  a rounded 1/n!; they now divide the exact sum once.
- The Householder reflection shared by the SVD, Schur and QR formed the factor
  2 (v.w) / (v.v) at the compute tier; for a short v (the noise column of a
  rank-deficient matrix) it left the realtime compute tier at 24 fraction bits
  although every update fits (`svd_decompose([[1,2],[2,4]])` was
  `TierOverflow`). Each update is now one exact quotient, rounded once.
- **`matrix_exp` and `matrix_log` were accurate only up to Q32.32.** Pade [6/6]
  at ||B|| < 0.5 truncates at about 2^-55 and the 22-term log series at
  ||X|| < 0.25 near 2^-50, both amplified by the scaling: 21 units off on
  Q64.64 and about 2^31 units (29 of 38 digits) on Q128.128 and Q256.256. The
  scaling now follows the precision (12k >= F - 36.4 + log2 ||A|| extra
  halvings for exp, square roots to 2^-m with 22m >= F + 6 + s for log);
  realtime and compact keep the previous scaling. `matrix_sqrt`
  (Denman-Beavers) stopped at a step of sqrt(quantum) (a fixed 2^-8 on
  realtime), which `matrix_log`'s unscaling amplified to 122 units at 24
  fraction bits; it now iterates to one relative unit.

A new mpmath gate, `tests/one_rounding_validation.rs` (references from
`scripts/generate_one_rounding_refs.py`), measures these operations against
the correctly rounded result on every profile and at realtime 8, 10, 16 and 24
fraction bits. Worst errors in storage units, 0.6.3 then now: dot 1 to 0;
length, distance, Frobenius and Minkowski norms up to 29 to 0; symmetrize 4 to
10 to 0; QR R 3 to 23 to 0; SO(3) exp up to 12 to 1; matrix_exp up to about
2^31 to at most 1; matrix_log and matrix_sqrt at most 1.

### State carried at the compute tier

Multi-step computations kept their running state at storage precision and
rounded it after every step, so errors grew with the number of steps, the
matrix size or the iteration count. They now carry the state at the compute
tier (`2 x FRAC_BITS` fractional bits), form every sum of products exactly,
and round to storage once. Each is gated against mpmath or exact rationals on
every profile and at realtime 8, 10, 12, 16, 20 and 24 fraction bits; worst
errors in storage units, 0.6.3 then now:

| Operation | 0.6.3 | now |
| --- | --- | --- |
| LU solve / inverse / determinant (well-conditioned 2x2 to 4x4) | 114 / 42 / 70 | 1 / 1 / 1 |
| Cholesky solve / determinant; QR solve | 2 / 43; 27 | 1 / 1; 1 |
| `eigen_symmetric` values / vectors | 8 / past 2^30 | 0 / 1 |
| `svd_decompose` values / vectors | 25 / past 2^30 | 1 / 1 |
| `schur_decompose` eigenvalues | past 2^30 | 1 |
| RK4, Dormand-Prince, Verlet (same scheme in exact arithmetic) | 24 | 1 |
| `geodesic_integrate`, `parallel_transport_ode` | 1536 | 1 |
| Christoffel / Riemann / scalar curvature (same scheme) | 1e25 | 0 |
| Sphere, hyperbolic, Grassmann, SPD, Stiefel maps and distances | past 2^40 | 1 |
| SO(3) / SE(3) log near pi, manifold maps of SO(n), GL(n), SL(n) | past 10^6 | 3 |
| Fiber-bundle transport, projective maps, Moebius, cross ratio | 198 | 0 |
| Tucker / CP-ALS factors, pseudoinverse terms, `normalize` | 23 | 2 |
| `matrix_exp` / `matrix_log` on realtime at 8 fraction bits | 8 / 6 | 0 / 0 |

- **LU, Cholesky and QR** factor at the compute tier and keep those factors:
  `solve`, `inverse`, `determinant` and `refine` run on them. The public
  `l`, `u`, `q`, `r` fields are the same factors rounded once.
- **Jacobi, Golub-Kahan SVD and Francis Schur** carry the matrix being
  reduced and the accumulated transforms at the compute tier; an
  off-diagonal entry now counts as zero within `2^-(3F/2)` of its diagonal
  neighbours (was `2^-(2F/3)`). Householder vectors are scaled by a power of
  two before use (at 10 fraction bits a small column kept a few significant
  bits of `v.v` and the reflection lost orthogonality; a large column
  overflowed the realtime compute tier), and SVD and Schur form their shifts
  from the active block scaled up by a power of two (a block near `2^-8`
  froze the iteration at 8 and 10 fraction bits).
- **ODE integrators, `geodesic_integrate`, `parallel_transport_ode`,
  `VectorBundle::parallel_transport_along`** carry their state across steps
  at the compute tier; the user's right-hand side still sees storage values.
- **Manifolds** compute angles from exact products (`atan2` of the cross and
  dot parts on the sphere, the `ln` form of `acosh` on the hyperboloid,
  principal angles `atan2(|P_i|, |C_i|)` on the Grassmannian) instead of
  `acos`/`acosh` of a rounded cosine, which lost half the bits for close
  points; SPD maps keep `P^1/2`, its inverse, the products and `expm`/`logm`
  at the compute tier.
- **Lie groups**: SO(3)/SE(3) exp and log (the axis beyond 90 degrees from
  the symmetric part), group products, inverses (compute-tier LU), adjoints
  and brackets at the compute tier.
- **Curvature**: metric partials, the inverse metric, Christoffel symbols and
  their central differences at the compute tier (a storage rounding inside a
  central difference came out multiplied by `2^(k-1)`).
- **Projective and tensor code**: cross ratios, projective transforms,
  Moebius maps, `FixedVector::cross` and `normalize`, Tucker and CP-ALS
  (factors across iterations), SVD reconstruction, `pseudoinverse` and
  `condition_number_1`.

- **Matrix functions on realtime run at Q64.64.** The realtime compute tier
  holds `2F` fractional bits (16 at 8 fraction bits), and scaling and
  squaring amplified it: `matrix_exp` of a norm-7 matrix was 8 units off and
  `matrix_log` 6 at 8 fraction bits (1 at 10 to 16). `matrix_exp`,
  `matrix_log`, `matrix_sqrt`, `matrix_pow` and their compute-tier forms used
  by the Lie groups and manifolds now run on i128 values with 64 fractional
  bits on realtime (inputs widened exactly, results rounded once), and
  Denman-Beavers stops at `2^-(F + 8)` relative, compared at the working
  precision, on every profile (a stop at one storage unit left `2^-2F`, which
  the logarithm's unscaling amplified). Measured: 0 units on every profile and
  split, including norms up to 7 and SPD spectra from 1/8 to 60.
  `ComputeMatrix` products are one rounding of their exact sums (each product
  was rounded first). The public matrix functions return `Err(TierOverflow)`
  where a result leaves storage (they panicked).

Gates: `tests/one_rounding_validation.rs`, `tests/ode_compute_state_validation.rs`,
`tests/curvature_compute_tier_validation.rs`,
`tests/manifold_compute_tier_validation.rs`,
`tests/lie_fiber_compute_tier_validation.rs`,
`tests/projective_tensor_compute_tier_validation.rs`, each with its reference
generator in `scripts/`.

### Performance

- **Checked operators.** Release-mode cost per operation against 0.6.3,
  measured on one core: `+` and `-` unchanged; `*` 0.24 ns slower on realtime
  (1.69 to 1.93 ns), 0.44 ns on compact (1.78 to 2.22), 15% on balanced (15.9
  to 18.3), unchanged on embedded and scientific; `/` unchanged.
- **Decimal-domain multiplication on balanced and scientific** divided by
  10^77 / 10^154 with a bit-serial long division (2048 steps for I2048), once
  per multiply, which made canonical decimal transcendentals on scientific
  about 570 times slower than the binary engine. The division by the constant
  is now limb-wise (bit-identical, gated by a unit test).

## [0.6.3] - 2026-09-19

### Upgrading

A patch release: `FixedPoint`'s float conversions become exact wherever the
format allows, and values outside the profile's range are refused instead of
wrapped. Two functions are added; nothing is removed. Everyone on `^0.6`
receives it on their next `cargo update`.

**Do you need to act?**

- **You never convert `FixedPoint` to or from `f64` / `f32`** → Nothing changes
  for you.
- **You call `to_f64` / `to_f32`** → Results move to the exact value (or the
  nearest float). 0.6.2 was low in magnitude, always toward zero, by up to one
  unit of the last decimal digit it printed: in raw steps up to 1.0 at
  `GMATH_FRAC_BITS=10`, 6.6 at the default realtime split, 4.3 on compact and
  1.8 on embedded; on embedded and wider this shows only for values small
  enough for an f64 to resolve that digit. If you replay earlier runs bit for
  bit, `x.to_string().parse::<f64>()` gives exactly what 0.6.2's `to_f64`
  returned, and `format!("{:.10}", x).parse::<f32>()` what its `to_f32`
  returned, on every profile.
- **You call `from_f64` / `from_f32` with values inside your profile's range**
  → Nothing changes: the results are bit-identical to 0.6.2 (still truncated
  toward zero).
- **You pass values outside the range, or NaN or infinity** → 0.6.2 returned a
  wrapped, wrong value for out-of-range input (at `GMATH_FRAC_BITS=10`,
  `from_f64(3e6)` gave -1194304 and `from_f64(4194304.0)` gave 0). Now
  `from_f64` / `from_f32` panic, and the new `try_from_f64` / `try_from_f32`
  return `Err(TierOverflow)` (`Err(InvalidInput)` for NaN).

### Fixed

- **`to_f64` / `to_f32` were lossy by construction.** They printed the value as
  a decimal string with a capped digit count (realtime `floor(F log10 2)`: 3
  digits at `GMATH_FRAC_BITS=10`, 4 at the default; compact 9, embedded 19,
  balanced 38, scientific 77), cut the remaining digits, and parsed the string.
  The cut was worth up to 1.0 raw step at `GMATH_FRAC_BITS=10`, 6.6 at the
  default realtime split, 4.3 on compact and 1.8 on embedded, always toward
  zero. At `GMATH_FRAC_BITS=10`, 1024 consecutive raw values gave 1000 distinct
  f64 values, and `from_f64(x.to_f64())` came back one step lower in magnitude
  for 1016 of every 1024; every further round trip lost one more step. The float
  is now assembled from the raw integer's bits with integer operations: exact
  whenever the raw value has at most 53 (f32: 24) significant bits, which is
  every realtime value, and otherwise rounded to nearest with ties to even. For
  f32 on the balanced and scientific profiles, values below f32's normal range
  become subnormal or zero and (scientific only) values beyond it infinite. The
  conversion is 16 to 99 times faster (151,936 conversions, release build:
  realtime 17.3 ms to 0.51 ms, scientific 266 ms to 2.7 ms).
- **`from_f64` / `from_f32` wrapped out-of-range values** on every profile. The
  "value too large" panic only fired once the shift reached the full storage
  width; below that the magnitude was narrowed by an unchecked cast or shift. A
  magnitude outside the storage range is now `TierOverflow` (the minimum,
  exactly `-2^(W-1)` raw, is still accepted). Compared with the published 0.6.2
  on 200,000 random in-range inputs per profile, f64 and f32: identical.

### Added

- `FixedPoint::try_from_f64` and `FixedPoint::try_from_f32`.
- `tests/float_boundary_validation.rs`: to-float conversions bit-identical to
  references computed on exact rationals (round half to even, f64 cross-checked
  against CPython's correctly rounded division; 351 to 1630 raws per profile,
  including rounding ties, carries, the range ends and f32's subnormal and
  overflow boundaries); from-float truncation and range errors on about 400 f64
  and up to 400 f32 inputs per profile; exactness and round trips on about
  200,000 raws; sign symmetry and monotonicity; NaN, infinity and panics.
  References from `scripts/generate_float_boundary_refs.py`. CI workflow
  `float-boundary` on all five profiles plus realtime at `GMATH_FRAC_BITS=10`.

## [0.6.2] - 2026-09-16

### Upgrading

A patch release with no API change: three matrix decompositions could return
a wrong answer as if it were right, and now either return a correct one or an
error. Everyone on `^0.6` receives it on their next `cargo update`.

**Do you need to act?**

- **You do not call `svd_decompose`, `eigen_symmetric` or `schur_decompose`,
  nor anything built on them** (`pseudoinverse`, `rank`, `nullspace`,
  `condition_number_2`, the Grassmannian, Stiefel and SPD manifold maps,
  `truncated_svd`, `tucker_decompose`) → Nothing changes for you.
- **You call them** → Their results change, usually by a few ulp, and on some
  inputs from a wrong value to a right one. If you store, hash or compare
  against earlier results, regenerate them in one pass.
- **You `unwrap` their results** → Two errors are new. `Err(PrecisionLimit)`
  where an iteration used to run out of steps and return what it had, and
  `Err(TierOverflow)` where a norm or an entry beyond the storage range used to
  panic or wrap. Both mean the old `Ok` was not a correct answer.

**What was wrong, in plain terms**

1. **The SVD gave up silently** on matrices that are exactly rank-deficient,
   on every profile, and returned its unfinished state as the answer. It could
   also rotate one of its factors the wrong way, which changed the matrix it
   reconstructs without changing the singular values.
2. **The real Schur form was not a Schur form.** Its last step was skipped, 2×2
   blocks were never reduced, and some matrices made it loop until it gave up.
3. **The symmetric eigenvalue solver could believe it had converged** when the
   squares in its convergence test overflowed, and returned the diagonal
   unchanged.

Full detail and measurements follow below.

### Fixed

- **`svd_decompose` returned the unconverged diagonal as singular values** on
  exactly rank-deficient input, on every profile. An exact zero singular value
  is computed as a block of a few ulp of rounding noise; the purely relative
  convergence test (floored at one quantum) never passes on it, the iteration
  only advances the bottom unreduced block, and on exhausting its `30 n²`
  budget the loop returned `Ok`. Measured on 0.6.1: a rank-6 8×8 integer matrix
  on realtime at `GMATH_FRAC_BITS=10` returned singular values up to 15 percent
  off with a reconstruction error of 4.69; a rank-3 8×8 on embedded returned
  17.69, 14.69, 1.24 for 38.54, 30.96, 26.29 (reconstruction error 17.65). On
  the first matrix the failure appeared with 0.5.0 because the rounding
  unification changed its rounding noise; the defect is older, and the 0.4.x
  result for that matrix was itself not orthogonal (off by 0.40).
- **`svd_decompose` rotated U the wrong way** in interior zero-diagonal
  deflation: U took the rotation instead of its transpose. Singular values and
  orthogonality were unaffected, so only reconstruction could show it: a 3×3
  bidiagonal input with an interior zero reconstructed 2.0 off on realtime and
  on embedded.
- **`schur_decompose` did not return a real Schur form.** The Francis bulge
  chase stopped one step short and left an entry below the subdiagonal; 2×2
  blocks, including a 2×2 input, were never reduced; there were no exceptional
  shifts, so a cyclic permutation matrix stalled; and budget exhaustion
  returned `Ok`. A symmetric 3×3 on embedded returned `T[2,0] = 0.274` and a
  diagonal entry 7.0319 for the eigenvalue 7.0489. On realtime it panicked in
  `round_to_storage` on a random 8×8 integer matrix with entries in [-10, 10],
  squaring the shift column at storage precision.
- **`eigen_symmetric` squared off-diagonal entries at storage precision** in
  its convergence test: squares beyond the storage range wrapped and could pass
  at the first sweep. On `v (J - I)` 3×3 with `v = 592` at `GMATH_FRAC_BITS=10`
  it returned 592, -592, 0 for 1184, -592, -592 (the same on embedded with `v`
  near 5.2e18). On realtime a random symmetric 64×64 integer matrix came back
  as its own diagonal: reconstruction off by 20. Stagnation and sweep
  exhaustion returned `Ok` whether converged or not.

### Changed

- Transforms: rotation coefficients and Householder factors stay at the
  compute tier, and every transformed entry is narrowed once from an exact
  accumulator; shifts are formed at the compute tier from exact products.
  Coefficients rounded to storage precision injected about `|x|` ulp per
  transform, enough to keep rank-deficient inputs above any few-ulp convergence
  floor. The crate-internal storage-precision `givens` and
  `apply_givens_compute` helpers are removed.
- `svd_decompose` carries the bidiagonal's diagonal and superdiagonal at the
  compute tier through the whole QR iteration and narrows each singular value
  once at the end. A chase rounded to storage after every rotation loses a
  bulge smaller than one quantum, and the shift with it: on entries of a few
  hundred quanta the step then reproduces its input (or its input with signs
  flipped) and the iteration spends its budget. The Wilkinson shift is formed
  from the compute-tier values, and every product is rounded once from its
  exact value and fits-checked.
- Convergence: an off-diagonal entry is negligible within the tight relative
  bound `2^-(2F/3)` of its diagonal neighbours, floored at four quanta; a
  diagonal entry of at most four quanta is deflated and set to exactly zero. An
  iteration that stops improving is taken to be at its precision floor and
  deflates its smallest-backward-error entry only within the looser
  sqrt(quantum) relative bound; otherwise it continues until its budget runs
  out and returns `Err(PrecisionLimit)`. "Stops improving" means that no
  off-diagonal (and, for the SVD, no diagonal) entry of the active block has
  reached a new smallest magnitude for five iterations, and for Schur that the
  block has also run 30 iterations. The largest entry, or a count of
  iterations alone, is no such evidence: on scientific a rank-deficient 8×8
  deflated a zero singular value at iteration 5 while it was still shrinking
  (reconstruction 9.3e-48 instead of 4.8e-69), and on embedded a
  well-conditioned 10×10 Schur ended at the loose bound after an exceptional
  shift interrupted its convergence (backward error 100 times that of any
  other case in its corpus). On realtime that looser bound shifts
  by `min(8, F/2)` bits for `F = GMATH_FRAC_BITS`: the shared threshold's fixed
  shift of 8 is sqrt(quantum) only at Q16.16, and at Q22.10 it sat under the
  rounding floor of a Francis step on entries near one.
- `schur_decompose` returns exact zeros below the subdiagonal, splits 2×2
  blocks with real eigenvalues, and uses the LAPACK `dlahqr` exceptional shifts
  every 10 iterations without deflation (anchored alternately at the top and
  the bottom of the block). With shifts at 10 and 20 only, a non-normal 8×8
  with a repeated eigenvalue took 1232 of its 1920 iterations on compact; now
  36.
- `eigen_symmetric` updates the diagonal in Rutishauser's form
  (`a_pp + t a_pq`, `a_qq - t a_pq`) and forms `tan θ` without squaring `τ`.
- Measured on the new gate, largest error over its fixed cases, in ulp
  (singular values / symmetric eigenvalues / Schur eigenvalues): realtime
  17 / 212 / 888; realtime at `GMATH_FRAC_BITS=10` 10 / 5 / 288; compact
  3 / 4 / 105716; embedded 3 / 4 / 19728208; balanced 4 / 4 / 2051743236;
  scientific 3 / 5 / 4.1e18. Reconstruction errors follow the relative
  deflation bound, and a Schur eigenvalue's error is that backward error times
  the eigenvalue's condition number (up to 252 among the cases). A matvec
  through the SVD of the rank-6 matrix above: worst relative error 26.14 per
  mille at `GMATH_FRAC_BITS=10` (2172.97 on 0.6.1).
- Cost against 0.6.1, release build, min of repetitions, random integer
  matrices of 8×8, 32×32 and 64×64: SVD of full-rank matrices takes 1.08 to
  1.19 times as long on realtime and 1.34 to 1.54 times on embedded; symmetric
  eigenvalues 0.92 to 1.05 times. Rank-deficient SVD and Schur are faster
  (0.04 to 0.64 times) where 0.6.1 ran out its iteration budget, and 0.6.1
  panicked on realtime for Schur at every size and for rank-deficient SVD from
  32×32. The 64×64 symmetric case on realtime took 31 µs on 0.6.1 because it
  returned the diagonal unchanged (see Fixed); it now takes 90 ms.

### Added

- `tests/decomposition_convergence_validation.rs`: 17 SVD, 8 symmetric
  eigenvalue and 12 Schur cases (exactly rank-deficient matrices, interior zero
  diagonals, real 2×2 blocks, permutation and companion matrices, up to
  16×16), each checked for reconstruction, orthogonality, its spectrum against
  references and, for Schur, exact real Schur structure; plus large entries
  whose squares leave storage, and `TierOverflow` beyond range. References from
  `scripts/generate_decomposition_refs.py` (mpmath at 120 digits, cross-checked
  against exact characteristic-polynomial roots); bounds measured per profile.
  On 0.6.1 the gate fails on realtime and embedded.
- A seeded random corpus in the same gate: 64 cases per decomposition drawn
  from the failure classes above plus rectangular, scaled (entries up to 600)
  and small-valued (`k/64`) matrices, Gram and repeated spectra, signed
  permutations, hidden complex pairs and companion matrices, sizes 2 to 12
  (`tests/data/decomposition_random_refs.rs`, seed 20260916;
  `scripts/generate_decomposition_refs.py --random --seed S --cases N`
  regenerates any corpus, with the same mpmath references and cross-checks; a
  non-normal matrix with a repeated eigenvalue carries no Schur spectrum
  references, being possibly defective). Every case must decompose, meet the
  structure checks, and stay within bounds on spectrum and reconstruction error
  per unit of its largest entry and on orthogonality. A failing run lists every
  failing case and the command that regenerates its corpus;
  `DECOMP_CALIBRATE=1` prints every measurement instead of asserting. The
  bounds come from calibration corpora on other seeds, 52,736
  decompositions in all (512 cases per seed; 8 seeds on realtime at both
  `GMATH_FRAC_BITS` 16 and 10 and on compact, 4 on embedded and scientific, 3 on
  balanced, fewer for symmetric eigenvalues on the two widest), every one
  converged; the committed corpus and a fresh one pass on all six
  configurations. Bounds are four times the largest calibrated value (sixteen
  times for Schur spectrum and reconstruction on embedded and wider, where some
  small-valued cases deflate at the looser bound). Before this release's
  compute-tier chase and threshold changes the same calibration found
  `Err(PrecisionLimit)` from the SVD on realtime (2×2 to 8×8 matrices, among
  them a 2×2 with singular values 0.2134 and 0.0103 at `GMATH_FRAC_BITS=10`)
  and from Schur at `GMATH_FRAC_BITS=10` (a signed 10×10 permutation).
- A library unit test that budget exhaustion is `Err(PrecisionLimit)` for all
  three decompositions.
- CI workflow `linalg-decompositions` on all five profiles, plus realtime at
  `GMATH_FRAC_BITS=10`, running both gates on every push; and
  `linalg-decompositions-fresh`, weekly and on demand, which draws a new seed,
  generates its corpus with mpmath 1.3.0, and runs it on the same six
  configurations (the seed is printed; a manual run accepts one).

## [0.6.1] - 2026-08-30

### Upgrading

Additive, with one enclosure getting tighter. `Interval::quadratic_form`
now narrows once instead of once per stage: its width is at most 1 ulp on
every profile (0 when the value is representable), where 0.6.0 measured a
mean of 3.2 ulp at 7 dimensions and 5 to 64 ulp at 23. Endpoints move
inward, never outward, so a consumer test that pinned a width bound still
passes; a test that pinned the exact endpoints of a quadratic form will
move. No other function changes its result.

### Added

- **`fused::quadratic_form(v, m)`** and **`fused::try_quadratic_form`**: the
  scalar `v^T M v` with ONE rounding. Every term `v_i m_ij v_j` is an exact
  triple product at `3 * FRAC_BITS` fractional bits on the profile's widest
  accumulator (i128, I256, I512, I1024, I2048 by profile: the same
  accumulators the orient3d predicate uses), the sum is exact and checked,
  and the single narrowing rounds to nearest with ties toward positive
  infinity, the binary house rule. The result is the correctly rounded value
  of the form for the stored operands and always lies inside
  `Interval::quadratic_form(v, m)`, which narrows the same exact value
  outward. The two-stage scalar (`M v` rounded per row, then the dot product
  rounded again) that consumers built from `dot` rounds twice with an error
  that grows with `sum |v_i|`; this is the fix the geometric-validation
  consumer's width decomposition asked for. Storage overflow is a panic on
  the infallible form and `Err(TierOverflow)` on the `try_` twin.
- `I2048::checked_add` (the scientific accumulator had no checked addition).
- Gates: `tests/interval_enclosure.rs` asserts the interval is exactly
  `[floor, ceil]` of the exact value and the fused scalar exactly its nearest
  on 3000 random forms of dimension 2 to 7 (narrow profiles, i128 model),
  constructed exact ties of both signs on every profile, the identity pin
  `fused::quadratic_form(v, I) == fused::dot(v, v)`, and typed overflow on
  both paths. `tests/certified_geometry_refs_validation.rs` gains quadratic
  form references computed on VALUES with exact rationals (no raw-integer
  shifts in common with the kernel) and cross-checked against mpmath at 700
  digits, including operands near the storage maximum. Library unit tests
  `wide_acc::` join the width-budget guard in the certified-geometry CI.

### Changed

- `Interval::quadratic_form` uses the fused accumulation above and narrows
  once (floor and ceil of one exact value). Off-diagonal terms are paired,
  `(m_ij + m_ji) v_i v_j`, without assuming symmetry of `M`; that halves the
  wide multiplies. Cost on the embedded profile, release build, 2000 records,
  min of 3 rounds: fused scalar 714 ns per record at n = 7 and 6832 ns at
  n = 23, 85 to 89 percent of the two-stage scalar; the certified form 719
  and 6862 ns, 107 to 122 percent of the 0.6.0 two-stage interval and 86 to
  90 percent of the two-stage scalar. The two-stage interval form remains
  available by composition (`Interval::dot` per row, then `dot_intervals`)
  for anyone who wants its lower cost with the wider bracket.
- The exact-accumulator trait and the per-profile accumulator table moved
  out of `predicates.rs` into a private shared module (`wide_acc`), so the
  predicates, the intervals and the fused form share one width budget. The
  predicates' behaviour and API are unchanged.
- `CONTRACT.md` section 3: the enclosure clause no longer says "unreleased".

## [0.6.0] - 2026-08-30

### Upgrading

Everything in 0.6.0 is additive: new types (`Interval`, `DecimalInterval`),
a new module (`imperative::predicates` with `pd_verdict`, `PdVerdict`,
`Sign`, `orient2d`, `orient3d`, `incircle`, `insphere`), and new gates. No
existing function changes its signature or its rounding. The three defect
fixes listed under 0.5.1 below are included; if you are on `^0.5` you can
take them without adopting the new API by staying on 0.5.1.

### Added

- **Certified interval arithmetic**: `g_math::fixed_point::Interval`
  (module `imperative::interval`). An enclosure `[lo, hi]` that is sound by
  construction: every product of storage values is formed exactly at the
  compute tier, and every narrowing back to storage rounds the lower endpoint
  toward negative infinity and the upper toward positive infinity.
  Operations: `+ - * /` and `Neg` (with `try_*` twins), `sqrt` (an integer
  Newton candidate at the compute tier, certified a posteriori by the exact
  integer check `k^2 <= n < (k+1)^2` with a bounded correction that fails
  loudly rather than loop; no transcendental engine involved), `dot` and
  `quadratic_form`
  (exact accumulation, one narrowing per stage), and the certainty predicates
  `contains`, `contains_zero`, `is_certainly_positive`, `is_certainly_negative`,
  `width`, `is_point`. Endpoint arithmetic never wraps: storage overflow is a
  typed `TierOverflow`, and dividing by an interval containing zero is
  `DivisionByZero`. No transcendental is provided; their accuracy is measured
  at test points rather than proven over the domain, and an interval widened
  by a measured error would not be an enclosure. Design and measurements in
  `docs/design/CERTIFIED_INTERVALS.md`. Measured at Q64.64 on a 23-dimensional
  quadratic form: 5 to 64 ulp wide on values of order 10, zero enclosure
  failures, unmoved by ill-conditioning, at 106 to 113 percent of the scalar
  path.
- Directed narrowing points `downscale_to_storage_floor` and
  `downscale_to_storage_ceil` beside the existing nearest variant, crate
  internal. The scalar paths are untouched; one rounding rule per domain
  still holds on every scalar path.
- `tests/interval_enclosure.rs`: the permanent gate (directed rounding
  brackets the nearest scalar by at most one ulp including negatives and
  constructed ties, enclosure against exact integer references, the sqrt
  certificate on sampled inputs, typed errors), on every profile and in the
  narrow-profile CI matrix.
- **Certified decimal intervals**: `g_math::fixed_point::DecimalInterval<D>`
  over `DecimalFixed<D>`, the same design with `10^D` in place of `2^F`:
  exact products at `2D` places in the decimal-domain `D256`, directed
  narrowing from the truncating quotient and its remainder, `+ - * /`, `Neg`,
  `sqrt` certified a posteriori by `k^2 <= x * 10^D < (k+1)^2` with an
  integer Newton candidate, `dot`, and the certainty predicates. One code
  path on every profile. Where the scalar `DecimalFixed` operators saturate
  on overflow and on division by zero, the interval returns a typed error.
  Gate: `tests/decimal_interval_enclosure.rs` (floor/ceil models, exact
  halves against banker's rounding, the 256-bit intermediate path, the sqrt
  certificate, typed errors), every profile.

- **Certified positive-definiteness verdict**:
  `g_math::fixed_point::imperative::predicates::{pd_verdict, PdVerdict}`.
  Runs the Cholesky factorisation in certified interval arithmetic
  (`Interval::dot_intervals`, new, is the one addition it needed). Every
  pivot certainly positive proves the stored matrix positive definite, with
  no arbitrary precision; a pivot certainly at or below zero proves it is
  not, at that pivot; a pivot straddling zero returns `Inconclusive` with
  the straddling enclosure so the caller can decide, which turns blind
  diagonal regularisation into a documented decision taken after a
  diagnosis. Measured on dyadic SPD matrices: last-pivot width `2.6e-17` at
  n = 23 and `1.2e-15` at n = 50 on Q64.64, sixteen orders of magnitude
  below the pivot value. Gate: `tests/pd_verdict_validation.rs` (proven PD,
  proven not PD at the right pivot with exact zero pivots, negative and
  indefinite matrices, an inexact singular matrix never proven positive,
  consistency with `cholesky_decompose`, width bound), every profile.

- **Exact geometric predicates**: `predicates::{orient2d, orient3d, incircle,
  insphere}` returning `Sign::{Negative, Zero, Positive}`, never a `bool`.
  Each is the sign of a fixed-degree determinant evaluated in exact integer
  arithmetic on an accumulator selected per profile from the storage width
  (`2W+2`, `3W+3`, `4W+5`, `5W+6` bits), with every multiply asserting its
  bit-length budget so a violation is loud rather than wrong. The exact-zero
  cases (collinear, coplanar, cocircular, cospherical) are decided exactly,
  including one ulp either side. `incircle` and `insphere` are not compiled
  on the scientific profile (2053 and 2566 bits needed against 2048); the
  route for a future consumer there is the arbitrary-precision type behind
  the `infinite-precision` gate. Gate: `tests/exact_predicates_validation.rs`
  (hand-checkable configurations with all three signs, permutation parity,
  agreement with an exact i128 evaluation on random coordinates), every
  profile.

- **Independent reference gate for all of the above**:
  `tests/certified_geometry_refs_validation.rs` over
  `tests/data/certified_geometry_refs.rs`, generated by
  `scripts/generate_certified_geometry_refs.py` from Python exact integers
  and fractions and cross-checked against mpmath at 300 digits inside the
  generator (a generator aliasing bug was caught by that cross-check before
  any value reached Rust). Certified sqrt, product and quotient endpoints
  with operands within a factor of four of the storage maximum on every
  profile, the exact rational last Cholesky pivot the interval Cholesky must
  enclose at n = 23 and 50, predicate signs on configurations scaled to
  near the storage maximum, and decimal endpoints; raw values travel as
  exact little-endian bytes at the storage width so the wide profiles need
  no string parsing.
- New workflow `certified-geometry.yml`: the six certified-geometry gates and
  the width-budget unit tests on all five profiles on every push.


## [0.5.1] - 2026-08-30

A patch release: three defects in the published 0.5.0, found by the gates
built for the certified-arithmetic work in 0.6.0, fixed with no change to
the public API so that every `^0.5` user receives them. Two of the three
are on the scientific profile; the third is in the widest decimal integer
types. If you compute on the scientific profile with values above about
`2^200`, or subtract decimal values wider than 128 bits, your results were
wrong before and are correct now.

### Fixed

- **Scientific profile: `FixedPoint::sqrt` lost precision for large
  arguments.** The Q512.512 reciprocal-square-root engine ran its Newton
  iteration directly on the input; for large inputs `1/sqrt(x)` and its
  square are tiny and the Q512.512 grid left them only about 260
  significant bits, so the iteration converged to a fixed point of the
  truncated map: 0 ULP over the validated `[0.0001, 10000]` range, but
  `2^124` ulp at `2^254 + 12345 ulp` and outside the certified enclosure
  from roughly `2^200` upward. The engine now normalises the input to
  `m in [1, 4)` (exact shift; no bit of a Q256.256 input is ever discarded),
  iterates at full precision, certifies the result at the normalised scale
  by the exact integer check `r^2 <= m * 2^512 < (r+1)^2` with a bounded
  correction that panics rather than return an unverified value, and shifts
  back exactly. Modelled exactly in Python before porting: 3220 inputs
  spanning the whole Q256.256 range, storage results correctly rounded in
  every case. Found by the new scalar-containment assertion of the
  reference gate; a magnitude-ladder gate in `tests/interval_enclosure.rs`
  now checks every profile's scalar sqrt against the certified enclosure
  across its full range.
- **`D256::Sub` and `D512::Sub` never propagated a borrow.** The borrow test
  compared a `u128` difference against `u128::MAX`, which is never true, so
  `0 - 1` produced `2^64 - 1` and any subtraction needing a borrow across a
  64-bit word lost it. These are the operations behind the UGOD decimal
  tier 5 and 6 subtraction arms. Found by the decimal interval gate.
- **`Ord` on `I1024`, `I2048`, `D256` and `D512` ordered two negative
  values backwards.** The word comparison was reversed for negatives, but
  two's-complement negatives already order correctly as unsigned words, so
  `-2` compared greater than `-1`. `I256` and `I512` had been corrected
  earlier; these four had not. On the scientific profile the compute tier is
  `I1024`, so `<`, `min` and `max` between two negative compute-tier values
  there were wrong. Found by the decimal interval gate's negative-product
  sweep.
- Gate for both: `tests/wide_integer_sign_semantics.rs` (ordering of
  negatives beyond i128 and mixed-sign sorts on all six wide types, borrow
  chains through one and two words on `D256`/`D512`, and consistency with
  i128 on every sign combination).

## [0.5.0] - 2026-08-24

### ⚠ Please read before upgrading to 0.5.0

0.5.0 makes gMath's answers more accurate. The side effect: some results
now end in a different final digit than 0.4.x gave you. Nothing became
less precise: the new values are simply closer to the true answer.

**Do you need to act?**

- **You compute and display results** → No. You just get better answers.
- **You save results, hash them, or compare them against numbers an older
  version produced** → Yes. Old and new values won't always match on the
  last digit. Pick one version per dataset and regenerate in one go
  rather than mixing.
- **You need the same input to give the same answer on every machine** →
  Nothing changes. That guarantee is untouched.

**What changed, in plain terms**

1. **Multiply and divide now round to the nearest value.** Some of them
   used to just drop the leftover instead, and which way they dropped it
   depended on which profile you built. Roughly half of all
   multiplications and divisions that don't come out exact will end in a
   different last digit.
2. **Balanced-ternary values sit on a finer grid.** Each ternary tier now
   fits 25% more digits into the same amount of memory. The values mean
   the same thing, but the raw stored numbers are different: the same
   measurement written on a finer ruler. Ternary weights for inference
   (TQ1.9) are not affected.

**The rounding rules now, one per domain.** The same rule applies on
every path (direct calls, expressions, fused ops) and every profile:

| Domain | Rule |
| ------ | ---- |
| Binary | Nearest; a value exactly halfway goes up |
| Decimal | Exact when the result fits, otherwise banker's rounding (halfway goes to the even digit) |
| Balanced ternary | Nearest; multiplication can never land exactly halfway, and where halfway is possible it goes up |

One deliberate exception: the TQ1.9 `matvec_q2f` inference path still
truncates, because its published contract guarantees it reproduces the
narrow matvec bit for bit.

**The rest**: `exp`, `ln`, `sqrt`, `sin`, `cos`, every other
transcendental, and chained expressions return the same bits as 0.4.34;
their reference tests are unchanged and still pass. It is plain
arithmetic, and matrix work built on it, that can move by one digit.

If in doubt: stay on 0.4.34 and upgrade when you can regenerate stored
data in one pass.

---

### Changed: 0.5.0 rounding unification (breaking-precision)

One rounding rule per domain, identical on every path (imperative,
canonical/UGOD, fused, and coercions), replacing rules that differed by
operation, by path, and (imperatively) by profile. Gated permanently by
`tests/rounding_unification.rs` (cross-path bit-equality sweeps plus
constructed exact-tie inputs, per profile). All five profiles green,
including the scientific 18/18 transcendental 0-ULP gate.

- **Binary: nearest, ties toward +∞, everywhere.** Imperative multiply
  was floor (realtime/compact), banker's (embedded), truncation
  (balanced/scientific); imperative divide truncated on all profiles;
  UGOD tier divide was half-away. All now match the wide-downscale rule.
  This REPAIRS path independence for plain mul/div (measured divergence
  before: 48.7% of sampled products, 1 ulp).
- **Decimal: exact when representable; banker's where rounding occurs.**
  Canonical divide tiers 1–5 discovered to be exact-or-rational-fallback
  (kept: better than rounding); the tier-6 best-effort arm moved from
  truncation to banker's; `decimal_to_binary_storage` coercion unified
  from per-profile truncation/add-half to nearest ties-+∞.
- **Ternary: nearest.** Multiply and `div3` are tie-free (odd scale:
  the 0.4.33 contract theorem, now shipped: error halves to ≤ ½ ulp and
  `div3` becomes a true trit shift); divide and conversion-in round
  nearest with ties toward +∞, a documented tie asymmetry, with the sign
  threaded through `from_str`. (The pins moved with the tier resize
  below: `0.5` → raw 29525, `-0.5` → raw −29524.)
- Contracted exception: TQ1.9 `matvec_q2f` narrowing stays truncation
  per its published 0.4.31 bit-reproducibility contract.
- Consumer notice: results may move by up to 1 ulp on direct storage-tier
  multiplies/divides (an accuracy improvement: nearest ≥ floor/trunc);
  consumers freezing hashed or persisted outputs should pin versions
  across this boundary. Compound/tier-N+1 results are unchanged.

### Audited: unsigned widening-multiply call sites (0.5.0 item 0b)

- Every `mul_to_i512/i1024/i2048` call site enumerated and classified;
  positive-by-construction sites (exp/ln/sqrt internals) now carry
  debug_asserts so the invariant is machine-checked in every test build;
  two private UNSIGNED helpers that shadowed the sign-safe
  `multiply_i1024_q512_512` renamed `*_nonneg` (hazard removed); three
  genuinely sign-broken `y·ln(x)` multiplies fixed in
  `pow_tier_n_plus_1.rs`: dead code with zero external callers (pow is
  composed as exp(y·ln x) through the sign-safe path), and the module was
  removed later in this same release (see Removed, below). New `negative_operand_battery` test
  (odd/even symmetries bit-exact, negative-intermediate chains) on every
  profile.

### Changed: ternary tier resize: TQ10.10 … TQ320.320 (breaking, owner-approved)

Every balanced-ternary UGOD tier gains 25% more trits in the SAME storage
word: TQ8.8→TQ10.10 (i32), TQ16.16→TQ20.20 (i64), TQ32.32→TQ40.40
(i128), TQ64.64→TQ80.80 (I256), TQ128.128→TQ160.160 (I512),
TQ256.256→TQ320.320 (I1024). A trit carries log2(3) ≈ 1.585 bits; the
old counts (chosen to mirror the binary tier names) left ~20% of every
word unused. The new counts fill the words; same storage, same
instruction count, 25% more ternary precision digits, and a clean 2×
ladder (10→20→40→80→160→320).

- BREAKING for persisted/hashed ternary raws: every scale factor changed
  (Tier 1 scale is now 3^10 = 59,049). Pinned conversion constants moved
  with it: `0t0.5` → raw 29,525, `-0.5` → −29,524 (tie asymmetry
  preserved), Tier-1 window ±29,524.
- Public fn renames follow the formats (`multiply_ternary_tq10_10` etc.);
  `SCALE_TQ10_10/TQ20_20/TQ40_40` replace the old constants.
- The FASC binary→ternary coercion's tier-3 arm now runs its
  multiply-divide at I256 width: with the larger 3^40 scale, a binary
  raw numerator times the scale can exceed i128 (caught by the mode-
  routing suite: `binary:ternary` sin(1.0) overflowed the old i128 path).
- The same coercion now targets the PROFILE's own tier and scale
  (realtime tier 1 / 3^10, compact tier 2 / 3^20): the old code borrowed
  the tier-3 arm on narrow profiles, whose 3^40-scaled raws no longer
  fit their storage (routed `0t2 + 1/3` on compact went TierOverflow
  instead of exact).
- `from_tier_raw`'s tier-1/2 constructors used bare `as i32`/`as i64`
  casts: oversized raws silently wrapped; now checked `TierOverflow`
  (wrap-defect class).
- `from_str`'s Tier-3 fractional multiply is now checked: long
  fractions cascade to Tier 4 instead of overflowing (latent pre-resize
  hazard, window merely shifted by the resize).
- TQ1.9 (`g_math::tq19`, the packed inference weight format) is a
  separate type and is NOT affected.
- Rationale and word-capacity math: docs/design/BALANCED_TERNARY_CONTRACT.md §1b.

### Removed: dead `pow_tier_n_plus_1.rs` engine (owner-approved)

The dedicated pow engine was superseded before it was ever wired in:
shipping pow (FASC and imperative) composes exp(y·ln x) at the compute
tier, which the 0-ULP suites validate. The module had zero production
callers; its three latent sign bugs were found and fixed in the 0b audit
and are now moot. Its direct-engine tests and reference data
(`POW_REFS`, generator section) are removed with it; the composed pow
keeps its own mpmath 0-ULP gates (integer and fractional exponents) in
`fasc_ulp_validation`.

### Changed: fallible composed transcendentals bypass FASC (0.5.0 item 2)

The `try_*` variants of the composed transcendentals (`try_tan`,
`try_atan`, `try_asin`, `try_acos`, `try_sinh`, `try_cosh`, `try_tanh`,
`try_asinh`, `try_acosh`, `try_atanh`) are now direct compute-tier
compositions mirroring their infallible twins, instead of routing
through the FASC pipeline (LazyExpr tree + TLS evaluator + domain
dispatch) per call. Same engines, same formulas, one downscale; results
are bit-identical to the infallible methods on in-domain inputs, and the
0.4.27 error contract is unchanged (`DomainError` for |x|>1 asin/acos,
x<1 acosh, |x|≥1 atanh; `TierOverflow` on storage overflow; `asin(±1)`
= ±π/2 exactly; tanh saturates to exactly 1 at the exp ceiling). Gated
by `tests/try_direct_bypass_validation.rs`.

Two silent-wrong-value defects flushed out by the new gate (both in the
0.5.0 wrap class):

- The imperative π/2 constant on the realtime profile cast a Q64.64
  quantity straight to i64: π/2·2^64 wrapped negative, silently
  corrupting every imperative `acos` on that profile (the FASC path was
  unaffected, which is why nothing gated it). Now a rounded shift to the
  profile's compute scale.
- `sinh`/`cosh` at the exp overflow sentinel: the q128_128 exp engine's
  sentinel (`i128::MAX` at storage scale) equals the storage maximum, so
  it downscaled CLEANLY into a plausible-wrong result: `cosh(180)` on
  balanced returned ~storage-max/2 as `Ok`, and the FASC pipeline's own
  ceiling guard (`== compute max`) had the same blind spot on that
  profile. A shared per-profile sentinel predicate now guards both
  paths: infallible sinh/cosh panic, `try_` variants return
  `TierOverflow`, FASC cosh/tanh use the corrected check.

### Fixed: UGOD ladder top (0.5.0 item 1): exact or loud, never wrapped

Verdict of the promotion audit: mid-ladder promotion (binary tiers 1→4)
was always correct, but the TOP of every ladder wrapped silently.
Contract now gated by `tests/ugod_promotion_validation.rs` on every
profile (and in CI): arithmetic on representable inputs either returns
the EXACT value (via a wider tier or the symbolic domain) or fails
loud.

- Binary Tier-4/5 multiply truncated its wide product unchecked
  (`1e20 × 1e20` on balanced returned 1.318e38: the product mod 2^256);
  Tier-4/5/6 add/sub used bare wrapping operators (`9e18 + 9e18` on
  embedded returned 0.0). All top tiers now use checked arithmetic with
  4→5→6 promotion arms.
- Storage narrowing of promoted results (`binary_to_storage`) used bare
  casts; now fits-checked, and the FASC binary arms fall back to the
  exact rational path on `TierOverflow`: the true ladder top.
- Divide branched into per-tier code before distinguishing zero divisors
  from quotient overflow, mislabeling overflow as `DivisionByZero`; the
  zero check now happens once at ladder entry, and overflow falls back
  to the exact rational quotient.
- The symbolic ladder's multiply "promotion" retried at the same i128
  width (Huge×Huge could never reach the existing Massive/I256 tier);
  `divide_mixed_tiers` returned the target-tier attempt without
  escalating (a quotient can need a wider tier than either operand:
  9e18 ÷ 1e-9 = 9e27 needs Huge). Both now climb the ladder.
- FASC's symbolic/ternary → binary coercion (`to_binary_storage`)
  shifted i128 numerators before any range check: a symbolic 1e20
  coerced on embedded wrapped mod 2^64 into a PLAUSIBLE WRONG value.
  Replaced with a checked nearest-ties-+∞ conversion at tier N+1 width.
- Fractional literals beyond a narrow profile's decimal cap silently
  truncated at parse: `"0.000000001"` on realtime parsed to exactly 0,
  turning later divisions into division-by-zero. Such literals now fall
  back to the exact Symbolic domain (the fractional twin of the item-0
  integer fallback below).
- The scientific (Q256.256) formatter squeezed integer parts through
  i128, so any result ≥ 2^127 DISPLAYED as its value mod 2^128 even when
  the stored bits were exact. Integer parts now print digit-at-a-time at
  I256 width.
- A sqrt compute-tier multiply helper assumed non-negative operands, but
  Newton's 3 − S·y² factor goes negative on seed overshoot (caught by
  the new 0b debug_asserts on scientific); the helper is now sign-safe.

### Fixed

- **Realtime FASC decimal results lost half their digits at
  materialization** ("the cosine plateau that wasn't"): DecimalCompute
  values were materialized at a fixed `DECIMAL_STORAGE_MAX_DP − 2` in
  Display/to_decimal_string/to_rational: 2 harmless digits of slack on
  wide profiles, but dp 4 → 2 on realtime, so cos(0.1) = 0.9952 rendered
  as "1.00" and masqueraded as a sin/cos kernel plateau (the kernels were
  bit-perfect all along). Now adaptive: full MAX_DP first, stepping down
  only when the magnitude needs fewer decimals (checked, deterministic).
  Wide profiles regain their two withheld display digits; realtime passes
  its original strict tolerances again.
- UGOD binary tier divide mis-signed its rounding bump for exact
  quotients in (−1, 0) raw units (branched on `quotient < 0`, which is 0
  there): e.g. an exact −0.75-ulp quotient rounded to **+1** raw instead
  of −1. Fixed by deriving the sign from the operands; covered by the
  unification gate's sub-ulp regression case.
- Ternary Tier-4 negation used `saturating_neg` (the one tier silently
  absorbing the binary-MIN edge); now fail-loud like every other tier.

- Integer literals beyond the profile's binary integer range now fall
  back to the Symbolic domain instead of failing parse with `Overflow`
  (UGOD's ladder top never fails). Pre-fix, realtime could not parse
  `32768`+ at Q16.16, so `1000000 * 0.001` errored there while
  succeeding on every other profile. Regression-tested on every profile;
  the router/domain integration suites now also run on realtime+compact
  in CI, which is how this stayed hidden.

## [0.4.34] - 2026-08-14

### Added

- **Ternary routing column**: the fractal router's classifier has computed
  `TERNARY_BIT` since v0.4.0 with no table column consuming it; ternary-exact
  values (denominator 3^k: 1/3, 2/3, 100/3…) fell through to the symbolic
  rational fallback. `DomainChoice::Ternary` now exists and cross-domain
  **Add/Sub** of 3-adic operands routes into the balanced-ternary domain,
  where it is exact by construction (sums of 3-adic values stay 3-adic).
  **Mul/Div are deliberately excluded**: products multiply denominators past
  the tier scale, where ternary truncates while symbolic stays exact, and
  the 4-bit class mask cannot see exponents: routing them would let routing
  change results. Full reasoning: `docs/design/TERNARY_ROUTING_COLUMN.md`.
- Coercion failure falls back silently to the previous route: on narrow
  profiles a large 3-adic value can overflow ternary storage, and the
  router must never introduce a failure the old path did not have.
- The classifier now reads **Symbolic operands' denominators directly**
  (they carry no shadow: the rational itself is richer than any shadow).
  Side effect beyond ternary: symbolic operands with 2-adic/10-adic
  denominators can now coerce into Binary/Decimal on Add/Sub/Mul/Div where
  both operands are exact there: exactness preserved in every such case.
- Measured (embedded, release, full evaluate pipeline including literal
  parsing): routed `0t2 + 1/3` 334 ns vs rational-fallback `0t2 + 1/7`
  355 ns (~1.06×). The win at expression scale is modest: parsing
  dominates; the value is architectural: the 3-adic exactness class now
  reaches its domain and results stay in fixed-point form.

### Fixed

- `convert_to_ternary` (output-mode/coercion conversion) stored tier-3
  raws through an **unchecked** narrowing cast in its tier-3 and fallback
  arms: on realtime/compact, converting e.g. `1/3` with output mode
  `ternary` silently wrapped (same defect class as the 0.4.33
  `ternary_to_storage` fix). Both arms now use the checked conversion:
  loud `TierOverflow`, never a wrap. Pinned by test.

- `multiply_ternary_tq256_256` (Tier-6 balanced ternary) passed operands
  straight into the unsigned `mul_to_i2048`, so any negative operand
  produced a product with corrupted sign extension. Now sign-wrapped
  (magnitudes in, sign restored) per the widening-multiply convention.
- `I2048::Mul`'s I512 fast path had the same defect via `mul_to_i1024`,
  corrupting Tier-6 ternary division of negative values. Sign-wrapped the
  same way. Scientific-profile transcendental validation (18/18) re-run
  clean after the change.

### Documentation

- CONTRACT.md's rounding table was wrong on two rows and is now stated
  per-path, verified against source: binary multiply is round-half-even
  in the imperative `FixedPoint` kernel but ties-toward-+∞ in the
  canonical/UGOD tier path: **1 ULP apart on exact half-ULP ties**
  (measured; the one known exception to path independence, scheduled for
  unification in 0.5.0); `DecimalFixed<D>` is banker's (not half-away),
  and the canonical decimal domain's multiply is exactness-preserving.
  README and routing guide updated to carry the same caveat.

### Testing

- Wide-tier ternary coverage closing the 0.4.33 gaps: Tiers 2–6
  arithmetic against exact integer models with every sign combination
  (the adversarial axis for the unsigned-word defect class), wide
  `ternary_to_storage` arm unit tests (exact-or-loud on every profile),
  FASC-transcendental-on-ternary path equivalence, and the pin that `0t`
  literals cap at Tier 3. All five profiles green.

## [0.4.33] - 2026-08-11

### Added

- **Balanced ternary contract + dedicated validation** (closes the
  long-standing ternary-coverage gap): `docs/design/BALANCED_TERNARY_CONTRACT.md`
  specifies both shipping representations (native trits for packing and
  zero-multiply inference kernels; radix-3 scaled integers for the UGOD
  tiers, with TQ1.9 as the window-enforced hybrid), verified operation
  semantics, and the tie-free rounding theorem (3^m is odd, so
  round-to-nearest onto a 3-adic grid never ties; trit truncation IS
  round-to-nearest). Suites: `ternary_domain_validation` (trit-vector
  reference oracle, exhaustive small-range equivalence, boundary families,
  theorem tests) and `ternary_path_equivalence` (UGOD promotion at
  raw-overflow boundaries, canonical-vs-imperative equivalence over `0t`
  literals, cross-domain coercion neutrality, conversion pins). New
  `ternary-domain` CI workflow runs both on every push.
- `FixedPoint::inv_sqrt` / `try_inv_sqrt`: 1/√x at the compute tier
  (square root and reciprocal both at tier N+1, one rounding at the final
  downscale). `try_` returns `DomainError` for x ≤ 0, `TierOverflow` if
  the result exceeds storage. Reciprocal norms are the target use:
  one `inv_sqrt` plus N multiplies replaces N per-component divisions in
  normalization (division is ~200× a multiply at Q64.64).
- `fused::inv_sqrt_sum_sq`: 1/√(Σ vᵢ²) entirely at the compute tier; the
  reciprocal-norm form vector normalization actually wants. Panics on a
  zero vector (documented), matching the fused family's conventions.
  Both additions are purely additive: no existing output bits move.

### Fixed

- `UniversalTernaryFixed::from_str` dropped the sign of `-0.x` inputs
  (`"-0".parse::<i64>()` is 0): `-0.5` parsed as +0.5. The sign is now
  stripped once and the parsed magnitude negated: identical results for
  every input with a nonzero integer part, correct results for `-0.x`.
- `ternary_to_storage` narrowed tier raws with bare `as` casts: on the
  realtime/compact profiles a Tier-2+ ternary value silently wrapped
  (`0t3281` displayed as `-11.56021` on realtime). Conversion is now
  checked end-to-end and returns `TierOverflow` instead: wrap-defect
  class, same family as the 0.4.28–0.4.31 fixes. Note the asymmetry pinned
  by test: values reached by arithmetic stay at their operand tier
  (0t3280 + 0t1 is fine everywhere), while `from_str` window-gates
  literals upward (a bare `0t3281` literal errors loudly on realtime).

## [0.4.32] - 2026-08-01

### Added

- `g_math::compute_tier` (feature `inference`): public compute-tier
  (tier N+1) transcendentals over raw `ComputeStorage` values at
  2·FRAC_BITS fractional precision: `exp`, `ln`, `sqrt`, `sinhcosh`
  primitives plus `sigmoid`, `softplus`, `ln1p` compositions, with
  `from_fixed`/`to_fixed`/`try_to_fixed` conversions and the `one`/
  `ceiling` constants. These are the same engines every other API path
  uses (results are path-independent with the canonical and imperative
  surfaces (pinned by test)) exposed so wide-precision inference
  consumers no longer re-derive integer-only exp/sigmoid/softplus/ln1p
  on top of the storage-tier API. The format matches the wide-output
  `matvec_q2f` family (0.4.31), so those accumulators feed these
  functions directly with no conversion.
- Contract: `exp` saturates at `ceiling()` and never wraps; `ln`/`sqrt`/
  `ln1p` panic on domain violations; `to_fixed` panics (and
  `try_to_fixed` returns `None`) when a value does not fit storage;
  nothing wraps silently. `sigmoid` and `softplus` use sign-split stable
  forms whose intermediates cannot overflow for any input.
- Validation (`tests/compute_tier_validation.rs`): mpmath 60-digit
  references at q16_16 and q32_32, gated at measured maxima: storage
  level exact (0 LSB) for every function at both profiles; compute-tier
  raw kernel output within 0–4 ULP (primitives) / 1–5 ULP (compositions)
  of the true value. Plus path-independence, saturation, domain-panic,
  and symmetry-identity gates.
- Free `ln_at_compute_tier` kernel wrapper (crate-internal), completing
  the exp/sqrt/sinhcosh free-function set.

## [0.4.31] - 2026-07-22

### Added

- Wide-output `matvec_q2f` family for all four TQ1.9 forms (`TQ19Matrix`,
  `RowScaledTQ19`, `HybridTQ19`, `PlanarTQ19`), plus `tq19_dot_q2f`, gated
  to the q16_16/q32_32 profiles under `inference`. Each returns the exact
  row accumulator at 2·FRAC_BITS fractional precision with exactly one
  rounding (truncation toward zero of `acc·2^FRAC_BITS / SCALE`) instead
  of rounding to storage in the epilogue: for consumers whose signal sits
  below the storage rounding floor (e.g. fine-grained-MoE expert outputs).
  Inner loops, SIMD dispatch, and rayon parallelism are unchanged; zero
  cost on the narrow path.
- Narrowing contract, pinned by property tests on every gated profile:
  `q2f / (1 << FRAC_BITS)` (Rust truncating division) reproduces the
  narrow `matvec` bit-for-bit for `TQ19Matrix`/`HybridTQ19`/`PlanarTQ19`
  (nested truncation toward zero is exact). `RowScaledTQ19::matvec_q2f`
  applies the per-row scale to the wide dot: strictly more precise, so
  narrowing it may differ from the narrow path by ±1 storage LSB for
  non-unit scales (exact for unit scales); its wide value is pinned
  against an independent i128 oracle. Out-of-range wide outputs fail
  loud, never wrap.

## [0.4.30] - 2026-07-22

### Added

- `tq19::RowScaledTQ19` ("TQ1.9-R"): TQ1.9 with one quantization scale per
  row (Maniference O27 contribution). Per-row scales adapt the quantization
  step to each row's own max: measured on Mixtral-8x7B, matvec output error
  drops ~20× and wrong-expert routing drops 6.4% → 0.22% of tokens, at
  unchanged 2 bytes/weight plus one i128 multiply-shift per output element.
  Matvec reuses the existing SIMD `tq19_dot` verbatim. Gated to the q16_16
  and q32_32 profiles (wider profiles would need bigint scale arithmetic).
  Review hardening on merge: the scaled output now fails loud if it exceeds
  the storage range instead of wrapping, and an independent i128-oracle test
  (no shared code with the SIMD path) pins matvec and scale application.

## [0.4.29] - 2026-07-22

Root-cause fix for a latent exp-overflow corruption reported by the
Maniference project (their O26: Mixtral-8x7B expert gates reach ±70 and
tripped a path dense models never reach).

### Fixed

- `downscale_q64_to_q32` (the Q64.64 → compute-tier downscale used by the
  q16_16 and q32_32 exp/trig wrappers) wrapped oversized results via a plain
  `as i64` cast, including the exp overflow sentinel `i128::MAX`. It now
  saturates to `i64::MAX`/`i64::MIN`, so oversized results stay detectable
  and every later storage downscale reports them instead of materializing
  wrapped garbage. Measured pre-fix corruption at Q22.10: `fused::silu(-70)`
  returned `-70` (the gate value passed through unsquashed: a 200× residual
  spike in Maniference's Mixtral run) and `tanh(25)` returned `-1`.
- Ceiling guards for every exp consumer whose follow-up add could wrap (or
  panic in debug builds) on a saturated/sentinel exp:
  `fused::silu` returns 0 (correctly rounded for every such input),
  `FixedPoint::tanh` returns 1 (likewise), `FixedPoint::cosh` and the FASC
  cosh path fail loud (`cosh overflow` / `TierOverflow`), the FASC tanh path
  returns 1, and `sinhcosh_at_compute_tier` pins the cosh sum at the ceiling
  so materialization reports overflow. Softmax paths were audited and are
  safe (max-subtraction bounds exp inputs at 1).
- `tests/tq19_bench.rs` weight generator overflowed i32 at 4096×4096 in
  debug builds (pre-existing, test-infrastructure only).

### Added

- Regression tests: exp monotonicity property over the full storage range
  (the wrap broke monotonicity), silu deep-negative (−30 … −100, all
  profiles), tanh saturation/sentinel region = 1 (all profiles), and FASC
  try_tanh/try_cosh behavior on narrow profiles.

## [0.4.28] - 2026-07-18

### Fixed

- `round_to_storage` (shared downscale for the fused kernels, linalg dot,
  and decompositions): results exceeding the storage tier's range now
  panic (matching the infallible imperative transcendentals) instead of
  silently wrapping via the old shift-and-cast fallback. On narrow
  profiles the wrap produced garbage (e.g. a squared distance of 520,000
  returned as −4288 on Q16.16). Valid-range results are unaffected.
- Fused test suite made multi-profile compliant: test magnitudes fit the
  narrowest profile, and tolerances are representable at Q22.10 (the old
  `0.0001` tolerance rounded to 0 raw, failing identical values) and
  account for input quantization of non-representable decimal literals.

## [0.4.27] - 2026-07-11

### Fixed

- `FixedPoint::try_ln` / `FixedPoint::try_sqrt`: out-of-domain inputs
  (ln(x ≤ 0), sqrt(x < 0)) again return `OverflowDetected::DomainError` as
  documented. Since the v0.4.0 direct-engine-call rewrite these methods
  bypassed the FASC domain checks and misreported out-of-domain input as
  `TierOverflow` (the raw engine's MIN sentinel failing the storage
  downscale). The domain check now runs before the engine call on the
  direct path; valid inputs are unaffected.

## [0.4.26] - 2026-07-11 (unpublished)

The U1 consumer asks from gHyper/gFile (see their ROADMAPs): the fused
no-transcendental kernels that hyperbolic metric trees and Möbius-ratio
distance kernels score with.

### Added

- `fused::euclidean_distance_squared`: Σ (a−b)² at compute tier, no sqrt.
  The no-transcendental half of `euclidean_distance`: squared-space VP-tree
  scoring and Möbius-ratio numerators need only the squared value, and a
  fixed-point sqrt (~15 µs at Q64.64) immediately re-squared is the
  dominant waste in those kernels.
- `fused::dot`: Σ a·b at compute tier; replaces consumers' storage-tier
  hand-rolled accumulators (wrap-prone for large coordinates/dimensions).
- `fused::mobius_denominator_sq`: |1 − p̄q|² = 1 − 2⟨p,q⟩ + |p|²·|q|²
  fused end-to-end (one downscale). With `euclidean_distance_squared` this
  gives consumers the one-sqrt Poincaré kernel: r = √(dist²/den²).

## [0.4.25] - 2026-07-09

Hardening of the trit-plane inference formats and the fused attention op, and a
documentation overhaul to the Geodineum README standard.

> Note: the changelog was not maintained between 0.1.0 and 0.4.24; see the git
> history and `ROADMAP.md` for the intervening milestones (five profiles, TQ1.9,
> decimal transcendentals, fractal router, geometric extension).

### Fixed

- `fused::softmax_mix`: the `Σⱼ eⱼ·vⱼ` numerator and the exp-sum now accumulate
  with overflow detection and return `OverflowDetected::TierOverflow` instead of
  silently wrapping on long-context × large-activation inputs.
- `fused::softmax_mix`: value-row length mismatch is now a hard `assert!` (was a
  `debug_assert!`), so a ragged value matrix cannot silently mix wrong dimensions
  in release builds.

### Added

- `I1024::checked_add`: signed overflow-detecting addition (mirrors
  `I256`/`I512`), enabling overflow-safe compute-tier accumulation on the
  scientific profile.
- `softmax_mix` oracle tests (`tests/fused_ops_validation.rs`): exact-rational
  uniform-mean (long-n, the storage-floor survival property) plus mpmath 60-digit
  references for distinct-scores and near-one-hot mixes, validated on all five
  profiles.
- CI workflow `fused-tq19-precision.yml`: fused oracle and PlanarTQ19/HybridTQ19
  bit-exactness across all five profiles, plus the realtime Q22.10 floor branch.
- Documentation: `README.md` rewritten to the Geodineum README standard; per-layer
  guides under `docs/`; `CONTRACT.md` (integration/precision/determinism contract)
  and `CONTRACT.scn.md` (agent primer); generated `PUBLIC_API.md` with its
  regenerable extractor `scripts/gen-public-api.rs`.

### Changed

- `HybridTQ19` exhaustive split test tightened to the true invariant `hi ∈ [-13, 13]`.

## [0.1.0] - 2026-03-01

Initial open-source release.

### Core

- **FASC** (Fixed-Allocation Stack Computation) pipeline: `LazyExpr` tree builder with operator overloading, thread-local `StackEvaluator` with fixed-size workspace (4KB-64KB)
- **UGOD** (Universal Graceful Overflow Delegation): automatic 6-tier promotion across all domains, with symbolic rational as guaranteed-success fallback
- **Tier N+1** precision strategy: all transcendentals compute one tier above storage, single downscale at materialization
- **BinaryCompute chain persistence**: chained transcendentals stay at compute tier throughout, preventing cumulative precision loss
- **CompactShadow** precision preservation: 0-32 byte exact rational shadow on all non-symbolic values, propagated through arithmetic

### Domains

- **Binary fixed-point**: Q64.64 / Q128.128 / Q256.256 with 18 transcendental functions via tier N+1 computation
- **Decimal fixed-point**: exact base-10 arithmetic (0.1 + 0.2 = 0.3), 6-tier UGOD
- **Symbolic rational**: exact a/b arithmetic with 7-tier storage hierarchy (i8 to I512)
- **Balanced ternary**: base-3 fixed-point with 6-tier UGOD

### Transcendental Functions (18 total)

- **Dedicated algorithms**: exp, ln, sqrt, sin/cos, atan; each with tier N+1 table-driven implementations
- **FASC-composed**: tan, pow, asin, acos, atan2, sinh, cosh, tanh, asinh, acosh, atanh
- **AVX2 SIMD**: Q64.64 multiply hotpath with scalar fallback

### Mode Routing

- 25 compute:output combinations via `set_gmath_mode("binary:decimal")`
- Thread-local `Cell<GmathMode>` for zero-contention mode switching

### Profiles

- `GMATH_PROFILE=embedded`: Q64.64, 19 decimals, scalar
- `GMATH_PROFILE=performance`: Q64.64, 19 decimals, AVX2-optimized
- `GMATH_PROFILE=balanced`: Q128.128, 38 decimals
- `GMATH_PROFILE=scientific`: Q256.256, 77 decimals

### Build System

- Pure-Rust `build.rs` with zero external runtime dependencies
- Algorithmic constant generation: Machin's formula (pi), factorial series (e), continued fractions (sqrt2)
- 3-stage x 1024 entry lookup tables per tier for exp, ln, and trig
- Build cache: skip regeneration when source/profile unchanged

### Validation

- 60,860 arithmetic reference points (mpmath-verified, 4 domains x 4 operations)
- 16,974 transcendental reference points (18 functions x 1,000+ values)
- 288 mode routing test points (12 modes x 24 cases)
- 0 lossy results across all mode combinations

### Cross-Platform

- Bit-identical results across all architectures (x86, ARM, RISC-V)
- Zero floating-point contamination (f32/f64 forbidden in internal logic)
- Consensus-safe for blockchain, financial auditing, scientific reproducibility
