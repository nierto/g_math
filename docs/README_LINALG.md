# Linear algebra

Decompositions, derived quantities, and matrix functions over `FixedMatrix`, each
chained at the wide compute tier.

## What it is

Three modules build on [`FixedMatrix`](README_IMPERATIVE.md): `decompose`
(factorizations and the solvers built on them), `derived` (norms, inverses,
condition numbers, least squares), and `matrix_functions` (`exp`, `log`, `sqrt`,
`pow` of a matrix). Operation chains run through a `ComputeMatrix` at tier N+1 so
the whole chain rounds once at the end rather than once per intermediate.

## Usage

```rust
use g_math::fixed_point::{FixedMatrix, FixedVector, Q64_64};
use g_math::fixed_point::imperative::decompose;

let a = FixedMatrix::from_slice(2, 2, &[
    Q64_64::from_int(4), Q64_64::from_int(3),
    Q64_64::from_int(6), Q64_64::from_int(3),
]);
let lu = decompose::lu_decompose(&a).unwrap();   // Doolittle, partial pivoting
let b = FixedVector::from_slice(&[Q64_64::from_int(1), Q64_64::from_int(2)]);
let x = lu.solve(&b).unwrap();                    // solve A x = b
let det = lu.determinant();
```

## What's here

- **Decompositions** (`decompose`): LU (Doolittle, partial pivoting), QR
  (Householder), Cholesky, SVD (Golub-Kahan), symmetric eigenvalues (Jacobi),
  Schur (Francis QR). Each returns a struct exposing `solve` / `determinant` /
  `inverse` where applicable, plus iterative refinement on LU.
- **Derived** (`derived`): `frobenius_norm`, `norm_1`, `norm_inf`, `solve`,
  `solve_spd`, `determinant`, `inverse`, `inverse_spd`, `pseudoinverse`, `rank`,
  `nullspace`, `least_squares`, `condition_number_1` / `_2`.
- **Matrix functions** (`matrix_functions`): `matrix_exp`, `matrix_sqrt`,
  `matrix_log`, `matrix_pow`. Since 0.8.0 each entry is correctly rounded
  (nearest, ties toward +infinity) for the matrix as given: the function is
  evaluated with a carried error bound and re-evaluated at higher precision
  only when an entry lands too close to a rounding boundary. A matrix with no
  principal root or logarithm (a real eigenvalue that is zero or negative) is
  `Err(DomainError)`; through 0.7.8 a value came back.
- **Walsh-Hadamard transform** (`hadamard`, 0.7.6): `walsh_hadamard_in_place`
  and the block-diagonal `walsh_hadamard_blocks_in_place` on any integer word,
  exact (additions and subtractions only); the `1 / sqrt(n)` normalisation is
  left to the caller's rounding (an exact shift for powers of four). A result
  past the word is `TierOverflow`, the input unchanged.

## Public API

See **[PUBLIC_API.md → Linear algebra](../PUBLIC_API.md#linear-algebra)** and
[docs.rs](https://docs.rs/g_math).

## Behaviour & limits

- What each function guarantees, and the gate behind it, is listed item by
  item in [GUARANTEES.md](../GUARANTEES.md). The summary below follows it.
- Error in a solved system scales with the condition number of the matrix. An
  ill-conditioned system (e.g. a Hilbert matrix) amplifies input error by orders
  of magnitude in any finite precision; iterative refinement recovers the residual
  but not the lost input information. See [the precision guide](README_PRECISION.md).
- `derived::solve`, `inverse`, `determinant`, `condition_number_1`,
  `least_squares`, `solve_spd`, `inverse_spd` and the `pseudoinverse` of a
  full-rank matrix are correctly rounded for the matrix as given (0.8.0): exact
  rational results, decided by the same certified evaluation as the matrix
  functions. A singular system is `Err(DivisionByZero)`, including a
  least-squares system with dependent columns. They cost more than a
  factorisation (about 1 to 4 times on 64-bit and wider formats, more on the
  32-bit ones: `CHANGELOG.md` has the measurements).
- The decomposition structs are the fast path. LU, Cholesky and QR factor at
  the compute tier (`2F` fractional bits) and keep those factors:
  `LUDecomposition::solve`, `inverse` and `determinant` run on them, every sum
  exact, and round the result once: within one unit on well-conditioned
  systems, with an error before the final rounding that grows as
  `kappa * 2^-2F`. `LUDecomposition::refine` returns the correctly rounded
  solution. The public `l`, `u`, `q`, `r` fields are the same factors rounded
  once, for inspection.
- `rank`, `nullspace`, `condition_number_2` and the pseudoinverse of a
  rank-deficient matrix are defined through the SVD and a threshold (at most
  half the largest singular value): they have no exact target and carry no
  accuracy claim.
- The iterative decompositions (`svd_decompose`, `eigen_symmetric`,
  `schur_decompose`) carry the matrix being reduced and the accumulated
  transforms at the compute tier and round them to storage once. They either
  converge or return an error, never a partially converged result:
  `Err(PrecisionLimit)` when the iteration budget runs out, `Err(TierOverflow)`
  when a norm or an entry leaves the range. An off-diagonal entry counts as
  zero within `2^-(3F/2)` of its diagonal neighbours (`2^-17` at least on
  the 32-bit formats with `F < 16`), never below `2^-(3F/2)` absolute, so
  exactly rank-deficient matrices converge. Rotation and reflection
  coefficients carry the compute tier's `2F` fraction bits, or 48 on the
  32-bit formats with `F < 16`, where `2F` would be coarser than the entries
  they rotate (before 0.7.1: 129 units at Q22.10 on entries of `2^17`). Against mpmath on
  well-separated spectra, eigenvalues and eigenvectors, singular values and
  vectors, and Schur eigenvalues are within one unit at every format and
  split (0.6.3 converged to `2^-(2F/3)`: up to 1483 units at Q16.16 and past
  `2^30` units at the wide formats). A Schur eigenvalue's error is still the
  deflation bound times the eigenvalue's condition number, and a vector of a
  nearly repeated eigen- or singular value is only as well determined as the
  gap allows. On matrices whose entries span many orders of magnitude the
  compute tier's own `2^-2F` is amplified by that spread: about `kappa 2^-F`
  units, one unit at Q22.10 on entries `2^10` apart. `schur_decompose` returns a real Schur form: exact zeros below
  the subdiagonal, and 2×2 blocks
  only for complex pairs, decided on the returned values (0.7.0 decided on
  the compute-tier values, and rounding to storage could make a block at a
  defective eigenvalue read real). Gate: `tests/decomposition_convergence_validation.rs`,
  38 fixed cases plus a seeded random corpus from the same failure classes
  (rank-deficient, interior zero diagonals, rectangular, scaled and small
  entries, repeated spectra, signed permutations, hidden complex pairs,
  companion matrices); CI draws a fresh seed weekly.

Determinism guarantees are in **[CONTRACT.md](../CONTRACT.md)**.

## Disclaimer

This software is provided **"as is"**, without warranty of any kind, express or
implied. Use of this software is entirely at your own risk. In no event shall the
author or contributors be held liable for any damages arising from the use or
inability to use this software.

---

Built by **Niels Erik Toren** · [support & donations](../README.md#author--support).
