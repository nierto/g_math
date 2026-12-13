# Upgrading from 0.7 to 0.8

0.8.0 is a correctness release. Every public item now has a stated guarantee
with a gate behind it ([GUARANTEES.md](../GUARANTEES.md)), and the defects
those gates found in 0.7.8 are fixed. No type or function was removed and no
signature changed, so most programs compile unchanged. What changes is
behaviour: some results move by one unit of the last place, some calls that
returned a number now return an error, and a few that saturated now panic.

Read sections 1 to 4 if you compare results with stored values, call the
matrix functions or the geometry on matrix groups, or use the wide balanced
ternary tiers. Section 7 is the checklist.

## 1. Results that change

These were not the nearest value in 0.7.8 and now are. Anything pinned to old
outputs (golden files, caches, cross-version comparisons) has to be
regenerated.

| What | Change |
|---|---|
| `FixedVector::length`, `distance_to`, `fused::sqrt_sum_sq`, `euclidean_distance`, manifold norms | The root was rounded twice: one unit high on about one input in `2^F`. |
| `FixedVector::normalize` / `normalized` | Each component is the nearest value of `v / |v|` (about 1 in 1,500 was not). |
| `fused::inv_sqrt_sum_sq`, `rms_norm_factor`, `Fixed::inv_sqrt` | Small radicands lost accuracy (up to 4e5 units at Q22.10 on the sampled inputs). |
| `fused::silu` | Far below zero it returned 0 where the value is still thousands of units. |
| `fused::sigmoid_mul` | One unit off on rare large values at Q64.64. |
| `Fixed::exp` at Q256.256 | Returned 0 for very large arguments (now `TierOverflow`). |
| `Fixed::tanh`, `asin`, `acos`, `asinh`, `pow` | Edge cases: saturation margin, arguments next to 1 at Q2.30, the word's minimum, results that round to 0. |
| `derived::solve`, `inverse`, `determinant`, `condition_number_1`, `least_squares`, `solve_spd`, `inverse_spd`, `pseudoinverse` (full rank) | Correctly rounded for the matrix as given. They were within about a unit on well-conditioned input and worse on coarse formats (`inverse` up to 73 units at Q30.2). |
| `LUDecomposition::refine` | Returns the correctly rounded solution, whatever the starting guess. |
| `matrix_exp`, `matrix_sqrt`, `matrix_log`, `matrix_pow` | Correctly rounded per entry (were within 1 unit). |
| `SPDManifold`, `SOn`, `On`, `GLn`, `SLn`, `Grassmannian`, `StiefelManifold` maps | Correctly rounded per component. SPD `exp_map` was up to 1,096 units off on ill-conditioned points; the Grassmannian up to 2.35 units. |
| `VectorBundle::parallel_transport_along` | One rounding for the whole path (it rounded at every step). |
| `evaluate_sincos`, `evaluate_sinhcosh` and their `_in` forms | Each output is the nearest value (one could be a unit off). |
| `evaluate_matrix` | The whole expression is evaluated exactly and rounded once. |
| `rank`, `nullspace`, `pseudoinverse`, `condition_number_2` on coarse formats | The default threshold exceeded the largest singular value once `max(m, n) 2^(-F/2) >= 1`: every matrix had rank 0 (order 4 at two fraction bits). |
| `DecimalVector::try_sum`, `DecimalMatrix::try_trace` | No longer fail on a partial sum when the total fits. |
| `PRIME_TABLE`, `PRIME_COUNT` | The table lacked 152 primes and held 68 composites. It now has the 1,229 primes below 10,000. |

## 2. Calls that now return an error

| Call | 0.7.8 | 0.8.0 |
|---|---|---|
| `matrix_sqrt`, `matrix_log`, `matrix_pow` of a matrix with a real eigenvalue that is zero or negative | a value that is not a root or logarithm of the input | `Err(DomainError)` |
| `SOn` / `GLn` / `SLn` `exp_map`, `log_map`, `distance`, `lie_log` where the composed element has no principal logarithm | a value | `Err(DomainError)` |
| `parallel_transport` on `SE3`, `GLn`, `SLn` between distinct points | the tangent unchanged | `Err(DomainError)` (no transport is defined) |
| `least_squares` with linearly dependent columns | whatever the QR form's rounding left | `Err(DivisionByZero)` |
| `GeodesicOde` when a Christoffel symbol cannot be evaluated | zeros (and `geodesic_integrate` returned `Ok` on a wrong path) | an error |

And the other way round:

| Call | 0.7.8 | 0.8.0 |
|---|---|---|
| `derived::determinant` of a singular matrix | an error | zero |
| `Fixed::try_pow` with `x^0`, `0^y` (y > 0), an integer power of a negative base | `DomainError` (and `pow` returned 0 or 1) | the correctly rounded value |
| `parallel_transport` on `SOn`, `On` | the tangent unchanged | the transport along the geodesic |
| `pow` whose result rounds to 0 | `TierOverflow` | 0 |

A function that returns `Result` or `Option` no longer panics for any value
of its arguments (it may still panic on a shape precondition such as
mismatched lengths; see CONTRACT.md section 8). About sixty functions, mostly
in geometry, panicked inside a `Result` before.

## 3. Calls that now panic

`multiply_ternary_tq80_80`, `divide_ternary_tq80_80`,
`multiply_ternary_tq320_320` and `divide_ternary_tq320_320` returned the
word's maximum or minimum, or dropped the high words, when the result left
the tier. They now panic, like the sums. Use the `_checked` forms
(`multiply_ternary_tq320_320_checked` and `divide_ternary_tq320_320_checked`
are new) where a result can leave the tier.

## 4. Speed

The scalar functions, the fused kernels and the factorisations are as fast as
in 0.7.8. The functions that became correctly rounded cost more:

- 64-bit and wider formats: the matrix functions and the group and manifold
  maps are within about 0.5 to 1.7 times the 0.7.8 time; `solve` and `inverse`
  about 1 to 2 times.
- 32-bit formats: about 2 to 3 times for the matrix functions and maps, and
  more for a determinant or condition number of order 8.

Where speed matters more than the last unit, the factorisation structs are
the previous fast path, unchanged: `lu_decompose(&a)?.solve(&b)`,
`.inverse()`, `.determinant()`, and `cholesky_decompose` likewise.

## 5. Deprecated

The ambient routing mode is deprecated: `set_gmath_mode`, `reset_gmath_mode`
(`g_math::canonical`) and `set_mode`, `reset_mode`. It is one value per
thread (one for the whole program under `no_std`), so a library that sets it
changes its caller's results. Pass the mode instead:

```rust
use g_math::canonical::{evaluate_in, gmath_parse_in, GmathMode};
use g_math::fixed_point::Q64_64;

let mode = GmathMode::from_str("binary:decimal").unwrap();
let x = gmath_parse_in::<Q64_64>("1.5", mode).unwrap();
let y = evaluate_in(&x.exp(), mode).unwrap();
# let _ = y;
```

The setters still work in 0.8 and are removed in 0.9.0.

## 6. Added

- `evaluate_in`, `gmath_parse_in`, `evaluate_sincos_in`,
  `evaluate_sinhcosh_in`, `StackEvaluator::with_mode`.
- Fallible twins: `MetricProvider::try_metric`, `OdeSystem::try_eval` (both
  default to the infallible method, so existing implementations compile),
  `FixedMatrix::try_mul_vector`, `FixedVector::try_length`,
  `LUDecomposition::try_determinant`.
- `GUARANTEES.md`: for each public item, the class of its result (exact,
  correctly rounded, enclosure, bounded, deterministic only), the bound, what
  it does on failure, and the gate that backs the claim.
- `conformance/`: 55,200 test vectors with expected values taken from an
  independent oracle, for other implementations of the same formats.
- The methods of the sealed `FixedNum` trait no longer appear in the
  documentation. They are still there; code that calls them compiles.

The minimum supported Rust version is 1.84 (measured; integer `isqrt`).

## 7. Checklist

1. `g_math = "0.8"` in `Cargo.toml`. A requirement of `"0.7"` does not select
   0.8, and a crate that depends on g_math 0.7 cannot share types with one on
   0.8: upgrade them together.
2. Regenerate stored results that pass through anything in section 1.
3. Handle the new errors of section 2 where you call the matrix functions, the
   group maps, `least_squares` or `parallel_transport`.
4. Replace the wide ternary products and quotients by their `_checked` forms
   where a result can leave the tier.
5. Replace the ambient mode setters (compiler warnings point at each use).
6. If you read `PRIME_TABLE` or `PRIME_COUNT`: they changed.
