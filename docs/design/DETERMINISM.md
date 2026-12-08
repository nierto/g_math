# The determinism certificate

Status: built 2026-12-08 (0.7.9 cycle). The table of section 3 says which
builds have reproduced the certificate and which are set up but have not run.

## 1. What is claimed, and what backs it

CONTRACT.md section 2: for a given format, identical input gives bit-identical
output on every platform. The reason given there is the mechanism (integer
arithmetic only). A mechanism is an argument; this document describes the
test that checks the claim on real builds.

The library does have code that differs by target, and each piece is a place
where the claim could fail:

| Code | Differs by | Reached through |
| --- | --- | --- |
| `imperative/linalg.rs` bounded dot (AVX2), NEON twin | architecture; on x86_64 run-time detection with `std`, compile-time flag without | dot products of 32 or more elements on 32-bit words; matrix products |
| `width.rs` softmax-mix numerators (AVX2 / NEON) | the same | `fused::softmax_mix*` on 32-bit words with `F <= 15` |
| `binary_multiplication.rs` Q64.64 multiply (AVX2 or scalar) | the same | arithmetic and transcendentals at Q64.64 |
| `i256.rs` `mul_i128_to_i256_bmi2` (BMI2) | compile-time flag | nothing: no caller in the crate (2026-12-08) |
| sizes, indices and loop counts in `usize` | pointer width | everything with a length |
| serialization, `from_be_slice` / `to_be_vec` | byte order | `to_bytes`, the compact form, word construction |
| overflow checks, `debug_assert` | profile | everything |

## 2. The test

`tests/determinism.rs` runs 404 groups of seeded calls and compares the
SHA-256 of what each group returns with `tests/data/determinism_digests.tsv`.
A group hashes raw storage words (big-endian) or the error variant, each item
framed. The table was written on x86_64 Linux; a build that passes has
reproduced every byte, and a build that fails names the groups that differ.

Groups, at each of Q22.10, Q16.16, Q8.24, Q2.30, Q32.32, Q64.64, Q128.128
and Q256.256:

- arithmetic (`try_add`, `try_sub`, `try_mul`, `try_div`, `try_neg`),
  `sqrt`, `inv_sqrt` and the 17 transcendentals with the fused `sincos` and
  `sinhcosh` pairs, 300 calls each, on arguments from the whole word and
  from within a few units of the ends of the word, zero, one, the powers of
  two and the multiples of pi/2;
- dot products, norms and distances at 19 lengths from 1 to 127, on both
  sides of the 32-element threshold; a second group whose inputs the bounded
  fast path must refuse (two elements near the top of the word that meet
  zeros), so the checked loop is compared as well; `dot_many`;
- `softmax`, `softmax_mix_flat` (1 to 13 rows, 7 widths, so the four-row
  SIMD step and its remainder both run), `entropy`, `silu_slice`,
  `sigmoid_mul_exact_slice`;
- matrices near I/2 of order 2 to 6: product, matrix-vector product, norm,
  LU (factors, permutation, solve), determinant, inverse, QR, Cholesky,
  symmetric eigen, SVD, Schur, `matrix_exp`, `matrix_sqrt`;
- `to_bytes` and the compact form (with their round trips), conversion to
  three other formats, `try_from_str`;
- the canonical evaluator under seven explicit modes (auto, binary, decimal,
  symbolic, ternary compute; auto with binary and with decimal output), 27
  expressions each.

And for `DecimalFixed<D>` at D = 2, 9, 19, 30: arithmetic and 19
transcendentals, 300 calls each.

Only fallible entry points and inputs whose results fit are used, so the
test never depends on unwinding (wasm32 aborts on panic).

The test is a target of the main crate, so `cargo test` runs it wherever the
suite runs. The crate `determinism/` carries the same file with no
dependency but `g_math`: the main crate's dev-dependencies do not compile
for wasm32, and its `--no-default-features` builds the `no_std` library.

That the test sees the target-specific paths was checked by planting
defects and restoring the source: in the AVX2 dot product and the AVX2 mix
(the `std` build on x86_64 then failed in 8 groups: dot, softmax-mix and
matrix at the 32-bit words) and in the AVX2 Q64.64 multiply (45 groups: the
exp family, `ln`, `pow` and softmax at the 32-bit and 64-bit words). The
build without `std`, which takes the scalar paths, passed both times. NEON
has had no such check; it needs an arm64 machine.

## 3. Builds

| Build | How | Result |
| --- | --- | --- |
| x86_64 Linux, `std` (AVX2 detected at run time), release | `cargo test --release --test determinism` | reproduced 2026-12-08 |
| x86_64, library without `std` (scalar paths) | `cd determinism && cargo test --release --no-default-features` | reproduced 2026-12-08 |
| x86_64, `-C target-cpu=native` (AVX2 and BMI2 at compile time) | `RUSTFLAGS` | reproduced 2026-12-08 |
| x86_64, unoptimised with overflow checks | `cd determinism && cargo test` | reproduced 2026-12-08 |
| i686-unknown-linux-musl (32-bit) | `--target` | reproduced 2026-12-08 |
| wasm32-wasip1 under node 22, with and without `std` | `determinism/wasi_run.mjs` as the cargo runner | reproduced 2026-12-08 |
| aarch64 Linux (NEON) | CI job `aarch64` (the full suite) | set up, not yet run |
| riscv64gc Linux under qemu-user | CI job `determinism-qemu` | set up, not yet run |
| s390x Linux under qemu-user (big-endian) | CI job `determinism-qemu` | set up, not yet run |

The first six rows also run in CI (`full-suite`, `determinism-x86`,
`determinism-wasm32`). Until the last three have run, the claim for NEON,
for riscv64 and for a big-endian target rests on the mechanism alone.

## 4. What it does not cover

- It is a sample of inputs. Two builds that agree on it can differ on an
  input it does not contain.
- Not in the groups: geometry (manifolds, Lie groups, curvature, bundles),
  ODE integrators, tensors and tensor decompositions, certified intervals
  and predicates, the Walsh-Hadamard transform, the `serde` forms, the
  `infinite-precision` feature, panicking entry points.
- Operating systems other than Linux, and compilers other than the one
  toolchain of the day.
- It certifies agreement between builds, not correctness. Correct rounding
  is the business of the mpmath gates (`verify/`, the reference suites).

## 5. When a digest changes

A digest changes only when a result changes. For a release that is meant to
change results, rewrite the table (the header of `tests/determinism.rs` says
how) and name the change in the CHANGELOG. A digest that differs on one
target only is a defect in that target's path.

## 6. Found while building it

`schur_decompose` panicked at Q2.30 whenever its iteration reached an
exceptional shift: the constants 3/4 and 7/16 were formed as quotients of
compute-tier integers, and 16 is beyond the compute word of a format with
two integer bits. Fixed (ratios of one); pinned by
`tests/schur_narrow_integer_validation.rs`.
