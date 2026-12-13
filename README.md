# g_math

Fixed-point arithmetic in pure Rust with no floating point anywhere, where
every public function says what its result is and a test against an
independent oracle backs the claim.

[crates.io](https://crates.io/crates/g_math) ·
[docs.rs](https://docs.rs/g_math) ·
[guarantees](GUARANTEES.md) ·
[changelog](CHANGELOG.md) ·
[upgrading to 0.8](docs/UPGRADING_0.8.md)

- **Correctly rounded, not "close".** The 17 transcendentals, linear solves,
  matrix functions and the maps of the common manifolds and matrix groups
  return the nearest value of the format to the exact result.
- **The same bits everywhere.** Integer arithmetic only, so results are
  identical on every architecture: checked on x86_64 (with and without SIMD),
  i686, wasm32, aarch64, riscv64 and big-endian s390x.
- **Every claim is listed and gated.** [GUARANTEES.md](GUARANTEES.md) states,
  for each of the 877 public items, whether its result is exact, correctly
  rounded, a certified enclosure, bounded, or only deterministic, and names
  the test behind it. CI re-checks seeded samples against mpmath and exact
  rationals on every push.
- **Errors instead of wrong numbers.** Overflow, a domain violation or a
  singular system is an `Err` (or a panic on the infallible operators), never
  a wrapped or saturated value.

No runtime dependencies by default. `#![no_std]` with `alloc` is supported.
Minimum Rust version 1.84.

## Quick start

```bash
cargo add g_math
```

**Decimal literals stay exact.** The canonical layer routes each value to a
domain that represents it exactly (binary, decimal, balanced ternary or
rational) and rounds once at the end:

```rust
use g_math::canonical::{evaluate, gmath};
use g_math::fixed_point::Q64_64;

let sum = evaluate::<Q64_64>(&(gmath("0.1") + gmath("0.2"))).unwrap();
assert_eq!(sum.to_string(), "0.3");

// a third of 150, held as a rational until the single final rounding
let third = evaluate::<Q64_64>(&((gmath("100") + gmath("50")) / gmath("3"))).unwrap();
println!("{third}");
```

**One type per format, any number per program.** `Fixed<S, F>` is a `Copy`
value over a storage word `S` with `F` fraction bits:

```rust
use g_math::fixed_point::{Fixed, Q64_64};

type Q22 = Fixed<i32, 10>;                  // Q22.10: 32-bit word, 10 fraction bits
let r = Q22::from_str("2").sqrt();          // the nearest Q22.10 value to sqrt(2)
assert_eq!(r.raw(), 1448);                  // 1448 / 1024 = 1.4140625

let x = Q64_64::from_str("1.5");
let (s, c) = x.sincos();                    // each the nearest Q64.64 value
assert!(s > c);
```

**Linear algebra, correctly rounded for the matrix you pass in:**

```rust
use g_math::fixed_point::imperative::derived;
use g_math::fixed_point::{FixedMatrix, FixedVector, Q64_64};

let q = |n: i32, d: i32| Q64_64::from_int(n) / Q64_64::from_int(d);
let a = FixedMatrix::from_slice(2, 2, &[q(4, 1), q(1, 3), q(1, 3), q(3, 1)]);
let b = FixedVector::from_slice(&[q(1, 1), q(2, 1)]);
let x = derived::solve(&a, &b).unwrap();    // nearest Q64.64 value per component
assert_eq!(x.len(), 2);
```

**Geometry in fixed point:**

```rust
use g_math::fixed_point::imperative::manifold::{Manifold, Sphere};
use g_math::fixed_point::{FixedVector, Q64_64};

let sphere = Sphere { dim: 2 };
let p = FixedVector::from_slice(&[Q64_64::one(), Q64_64::ZERO, Q64_64::ZERO]);
let q = FixedVector::from_slice(&[Q64_64::ZERO, Q64_64::one(), Q64_64::ZERO]);
let quarter_turn = sphere.distance(&p, &q).unwrap();   // pi / 2, correctly rounded
let tangent = sphere.log_map(&p, &q).unwrap();
let back = sphere.exp_map(&p, &tangent).unwrap();
assert_eq!(back.len(), 3);
# let _ = quarter_turn;
```

**No answer is an error, not a number:**

```rust
use g_math::fixed_point::imperative::matrix_functions::matrix_log;
use g_math::fixed_point::{FixedMatrix, OverflowDetected, Q64_64};

// diag(-1, 1) has no real logarithm
let m = FixedMatrix::from_slice(2, 2, &[-Q64_64::one(), Q64_64::ZERO, Q64_64::ZERO, Q64_64::one()]);
assert!(matches!(matrix_log(&m), Err(OverflowDetected::DomainError)));
```

## What is guaranteed

Each public item is in one of these classes in [GUARANTEES.md](GUARANTEES.md):

| Class | Items | Meaning |
|---|---|---|
| Exact | 88 | No rounding at all (sums, products of integers, predicates, exact conversions). |
| Correctly rounded | 373 | One rounding from the exact value, by the domain's rule. |
| Enclosure | 22 | A certified interval that contains the exact value. |
| Bounded | 61 | Within a stated number of units of the last place, measured against an oracle. |
| Deterministic only | 9 | Same bits everywhere, no accuracy claim (results defined by a threshold or an approximation, such as `rank` or a truncated SVD). |
| Structural, types | 324 | Constructors, accessors, shapes: nothing to round. |

How the claims are checked:

- **Sample gates.** Rust samplers dump seeded results as raw words; Python
  checkers recompute each with mpmath or exact rationals. Every gate runs on
  a pinned seed and on a fresh seed per CI run. They cover the transcendentals,
  the fused kernels, linear algebra and matrix functions, geometry, the
  decimal domain, balanced ternary and the ODE steps.
- **A panic contract.** A function that returns `Result` or `Option` does not
  panic for any value of its arguments; a sweep of every fallible function
  with extreme inputs runs in CI.
- **A determinism certificate.** 404 result digests are compared on each
  target ([docs/design/DETERMINISM.md](docs/design/DETERMINISM.md)).
- **Differential gates.** Every difference from the 0.6.7 and 0.7.2 releases
  is judged against the oracle.
- **A conformance corpus.** `conformance/` holds 55,200 vectors with
  oracle-derived expected values for other implementations.

The claims are evidence from tests, not machine-checked proofs. "Correctly
rounded" means no sampled case was otherwise, on a design where every
rounding is decided by an error bound carried through the computation.
[CONTRACT.md](CONTRACT.md) has the precise statements (agents: prime from
[CONTRACT.scn.md](CONTRACT.scn.md)).

## Choosing a format

| Type | Word | Fraction bits | Decimal digits | Typical use |
|---|---|---|---|---|
| `Fixed<i32, F>`, `2 <= F <= 30` (`Q16_16` is `F = 16`) | i32 | F | about 0.3 F | inference, real time, embedded |
| `Fixed<i64, F>`, `2 <= F <= 62` (`Q32_32`) | i64 | F | 9 at 32 | games, signal processing |
| `Q64_64` = `Fixed<i128, 64>` | i128 | 64 | 19 | finance, general use |
| `Q128_128` = `Fixed<I256, 128>` | 256 bits | 128 | 38 | high precision |
| `Q256_256` = `Fixed<I512, 256>` | 512 bits | 256 | 77 | research |
| `DecimalFixed<D>` | by `D` | `D` decimal places | exact decimals | money, anything quoted in decimals |

Formats are types, so several can coexist in one program and convert with
`try_convert` (exact when widening, one rounding when narrowing).

## What is inside

- **Canonical layer** (`g_math::canonical`): `gmath("...")` builds a lazy
  expression; `evaluate` routes it across the four domains and rounds once.
  Use it for mixed-domain or chained work. `evaluate_in` takes the routing
  mode as an argument.
- **Imperative layer** (`g_math::fixed_point`): `Fixed<S, F>`,
  `FixedVector<T>`, `FixedMatrix<T>`, `DecimalFixed<D>`. One call, one
  engine. Use it in hot loops.
- **Transcendentals**: `exp`, `ln`, `pow`, `sqrt`, the circular and
  hyperbolic functions and their inverses, `atan2`; fused `sincos` and
  `sinhcosh`; `try_` forms that return errors.
- **Fused kernels** (`imperative::fused`): norms, distances, `softmax` and
  its mixes, `rms_norm`, `silu`, `sigmoid_mul`, `softcap`, `entropy`, dot
  products, the correctly rounded quadratic form; many with forms that write
  into caller buffers.
- **Linear algebra** (`imperative::{decompose, derived, matrix_functions}`):
  LU, QR, Cholesky, SVD, symmetric eigenvalues, Schur; `solve`, `inverse`,
  `determinant`, `least_squares`, `pseudoinverse`, condition numbers;
  `matrix_exp`, `matrix_sqrt`, `matrix_log`, `matrix_pow`.
- **Geometry** (`imperative::{manifold, lie_group, curvature, projective,
  fiber_bundle, ode, tensor}`): sphere, hyperbolic space, SPD, Grassmann and
  Stiefel manifolds; SO(3), SE(3), SO(n), O(n), GL(n), SL(n); curvature;
  projective and Moebius maps; bundles; RK4, RK45 and Verlet integrators;
  tensors.
- **Certified arithmetic** (`Interval`, `DecimalInterval`, `predicates`):
  brackets that contain the exact result; `pd_verdict` proves a matrix
  positive definite or not; exact `orient2d`, `orient3d`, `incircle`,
  `insphere`.
- **Wide engines** (`g_math::wide`, `g_math::compute_tier`): Q64.64
  `exp`/`ln`/`sin`/`cos`/`sigmoid`, exact decimal parsing and ratios, and the
  engines of each format's compute word, for values outside the storage types.
- **Balanced ternary and symbolic rationals**: the other two domains, usable
  directly.

The ternary inference kernels are the separate crate `g_math_inference`. The
per-symbol index is generated from source into [PUBLIC_API.md](PUBLIC_API.md);
signatures are on [docs.rs](https://docs.rs/g_math). The evaluator's
internals (`universal`, `fasc`) and the router are not part of the supported
surface.

## Speed

All figures here and in [CHANGELOG.md](CHANGELOG.md) were measured on one
machine, so that you can compare like with like:

| | |
|---|---|
| CPU | Intel Core i7-7700 (Kaby Lake, 4 cores / 8 threads, 3.6 GHz base, 4.2 GHz turbo, 8 MiB L3), x86_64 with AVX2 |
| Memory, OS | 62 GB, Ubuntu 22.04, Linux 5.15 |
| Compiler | rustc 1.94.0, `--release` with `opt-level = 3`, `lto = true`, `codegen-units = 1`, default target CPU (the AVX2 paths are selected at run time) |
| Method | single thread, best of five batches per operation, 0.7.8 and the current code linked into one process |

To reproduce on your own hardware: `cd verify/speedcmp && cargo run --release`
(about fifty operations at four formats) and `cargo run --release --bin
consumer` (34 inference and geometry kernels at Q22.10 and Q16.16). Both
print the 0.7.8 time, the current time and their ratio.


- Arithmetic, the transcendentals, the fused kernels and the factorisations
  run at the same speed as 0.7.8. A Q16.16 `exp` is about 25 ns, a `sqrt`
  about 20 ns, a `softmax` of 256 values about 10 us.
- Correct rounding costs time where it was added in 0.8. On 64-bit and wider
  formats the matrix functions and the group and manifold maps take about 0.5
  to 1.7 times what 0.7.8 took, and `solve` and `inverse` about 1 to 2 times.
  On 32-bit formats they take about 2 to 3 times, and a determinant or
  condition number of order 8 takes 4 to 9 times.
  In absolute terms on this machine, order 3: `matrix_exp` about 10 us at
  Q16.16 and 94 us at Q128.128; `matrix_log` about 150 us and 0.52 ms; an
  SO(n) `log_map` about 235 us and 0.79 ms.
- Where speed matters more than the last unit, the factorisation structs are
  the fast path: `lu_decompose(&a)?.solve(&b)` is within one unit on
  well-conditioned systems.

## Limits

- **A binary format cannot hold every literal.** `0.3` and `1/3` repeat in
  binary, so `Fixed::from_str("0.3")` is the nearest value, not 0.3. The
  canonical layer avoids this by routing; `DecimalFixed` avoids it for
  decimals.
- **"Correctly rounded" is about the values you pass in.** `solve` returns
  the nearest value to the exact solution of the stored system. If the stored
  matrix is itself a rounded version of yours and is ill-conditioned, that
  input error is amplified by the condition number, as in any finite
  precision.
- **Nine items have no accuracy claim** (`rank`, `nullspace`,
  `condition_number_2`, the truncated SVDs and tensor decompositions, two
  internal ODE nodes), and the adaptive `rk45_integrate`, the iterative
  decompositions and curvature by finite differences are bounded, not
  correctly rounded. The ODE claims are about the discrete scheme, not about
  the solution of the differential equation.
- **Narrow formats pay more for certification** (see Speed).
- **Results changed in 0.8.** Some move by one unit and some calls return an
  error where 0.7 returned a number:
  [docs/UPGRADING_0.8.md](docs/UPGRADING_0.8.md).

## Guides

| Guide | What it covers |
|---|---|
| [Routing](docs/README_ROUTING.md) | The canonical layer: lazy trees, cross-domain routing, one rounding per tree, overflow promotion, the explicit mode |
| [Imperative](docs/README_IMPERATIVE.md) | `Fixed`, `FixedVector`, `FixedMatrix`, `DecimalFixed` |
| [Transcendentals](docs/README_TRANSCENDENTALS.md) | The 17 functions, how they are rounded, fused pairs, `try_` forms |
| [Fused operations](docs/README_FUSED.md) | The kernels and their in-place and wide forms |
| [Linear algebra](docs/README_LINALG.md) | Decompositions, solvers, matrix functions, what each guarantees |
| [Geometry](docs/README_GEOMETRY.md) | Manifolds, Lie groups, curvature, projective geometry, bundles, ODE, tensors |
| [Balanced ternary](docs/README_TERNARY.md) | Ternary arithmetic and trit packing |
| [Formats and precision](docs/README_PRECISION.md) | Choosing a format, rounding rules, feature flags |
| [Guarantees](GUARANTEES.md), [contract](CONTRACT.md) | The per-item claims; the supported surface, determinism and rounding rules |
| [Upgrading to 0.8](docs/UPGRADING_0.8.md), [to 0.7](docs/UPGRADING_0.7.md) | What changes for your code |
| [Design notes](docs/design/) | Correct rounding, certified intervals, the determinism certificate, the guarantee matrix |

## Contributing

Issues and pull requests are welcome on
[GitHub](https://github.com/nierto/g_math), against `main`. A change to
behaviour needs a test against an independent reference (mpmath, exact
rationals or integers; no floating point in tests), an entry in
`CHANGELOG.md`, and, where the public surface or a guarantee changes, the
regenerated `PUBLIC_API.md` and `GUARANTEES.md`. `scripts/pre-push-gates.sh`
runs what CI runs. `g_math` is one component of the
[Geodineum](https://geodineum.com) ecosystem.

## Author & support

Built by **Niels Erik Toren**.

If you want to support the work:

| Currency | Address |
|---|---|
| Bitcoin (BTC) | `bc1qwf78fjgapt2gcts4mwf3gnfkclvqgtlg4gpu4d` |
| Ethereum (ETH) | `0xf38b517Dd2005d93E0BDc1e9807665074c5eC731` / `nierto.eth` |
| Monero (XMR) | `8BPaSoq1pEJH4LgbGNQ92kFJA3oi2frE4igHvdP9Lz2giwhFo2VnNvGT8XABYasjtoVY2Qb3LVHv6CP3qwcJ8UnyRtjWRZ5` |

## Disclaimer

This software is provided **"as is"**, without warranty of any kind, express or
implied. Use of this software is entirely at your own risk. In no event shall the
author or contributors be held liable for any damages arising from the use or
inability to use this software.

**"Certified" is a technical term, not a warranty.** Where this documentation
says *certified*, *proven* or *enclosure*, it means exactly what
[CONTRACT.md](CONTRACT.md) §3 and `docs/design/CERTIFIED_INTERVALS.md` define:
a statement about the exact integer computation performed on the values passed
in, established by construction and gated by tests. It is not a warranty of
fitness for any purpose, and the paragraph above applies to it in full.

## License

Licensed under either of

* [Apache License, Version 2.0](LICENSE-APACHE)
* [MIT License](LICENSE-MIT)

at your option.
