# The guarantee matrix

Status: built 2026-12-08 (0.7.9 cycle). The table is
[GUARANTEES.md](../../GUARANTEES.md) at the repository root.

## 1. What it is for

CONTRACT.md states the guarantees in prose, per area, and names gates per
paragraph. Nothing tied one public function to one claim and one test, so a
function could be public with no accuracy gate and nothing would notice.
`GUARANTEES.md` has one row per item of the public surface (the items
`PUBLIC_API.md` lists, 952 at the time of writing): the strongest claim made
for it, the gate that backs the claim, and what the item does when it cannot
return a value (section 8).

## 2. The classes

| Class | Meaning |
| --- | --- |
| Exact | The mathematical value, no rounding (integer predicates, exact sums, lossless conversions and encodings), or an error. |
| Correctly rounded | The exact value rounded once by the stated rule: nearest with ties toward +infinity for binary formats, half to even for decimal, or a named directed rule (floor, truncation toward zero, nearest-even at the float boundary). |
| Enclosure | The returned interval contains the exact value. |
| Bounded | Within a stated number of storage units of the exact value, or of the discrete scheme the function defines (an ODE step, a central difference), on the gated inputs. Measured, not proven. |
| Deterministic only | Bit-identical on every build (CONTRACT.md section 2) and nothing more. The note says what a test does check, if anything. |
| Structural | Construction, access, shape, iteration, layout: no arithmetic on values. |
| Type | A type, trait, alias or constant. |

## 3. How a class was assigned

By reading the gates, not the function's documentation and not the gate's
header (several headers promise more than their assertions enforce):

1. Every test file was read for what it asserts about each public function
   it calls: equality with an independent reference, a tolerance, an
   enclosure, an identity between two library paths, or nothing. The gates
   behind the "correctly rounded" and "bounded" rows were then checked a
   second time at their assertions.
2. Equality with an independent reference (mpmath tables, exact integers or
   rationals) over a real sample gives "exact" or "correctly rounded".
3. A tolerance in storage units against such a reference gives "bounded"
   with that number.
4. Everything weaker gives "deterministic only": a decimal tolerance such
   as 0.01, a round trip, agreement between two library paths, integer-only
   or single-point cases, a test that only runs the function.

So "deterministic only" means "no gate strong enough to back more was
found". It does not mean the function is inaccurate. Many of these are
exact or correctly rounded by construction (one exact accumulation, one
rounding), and the note says where a weaker check exists.

## 4. The check

`scripts/gen_guarantees.py` reads `PUBLIC_API.md` and the registry
`scripts/guarantees.rules`, writes `GUARANTEES.md`, and fails when

- a public function, method or re-export has no rule,
- a rule matches nothing (the item was renamed or removed),
- a claim above "deterministic only" names no gate,
- a gate file does not exist, is not compiled by any test target, or never
  names the item,
- a "bounded" claim has no bound,
- (`--check`) the committed `GUARANTEES.md` differs from what would be
  written.

CI job `guarantees` (workflow `public-api-freshness`) runs it on every push.
A new public function therefore cannot land without a class, and cannot
claim more than "deterministic only" without a test that calls it.

## 5. What the check cannot see

- It checks that the gate names the item (as a call; `try_name(` also
  counts for `name`, the infallible form being the fallible one plus a
  panic). It does not check what the gate asserts. That part is the reading
  of section 3 and can go stale: a gate weakened later keeps its row.
- Names are not types: a rule for `Sphere::distance` is satisfied by a file
  that calls any `distance(`. The registry cites the file that was read for
  that type.
- The classes rest on samples. "Correctly rounded" for the binary
  transcendentals is the design (a compute tier with a margin, a 1000-bit
  path when the margin is not met) plus the sampled gates of `verify/`; it
  is not a proof over every input.
- `PUBLIC_API.md` is a source scan of a curated list of files. An item it
  misses has no row.

## 6. What the first table shows (2026-12-08)

951 items: 47 exact, 231 correctly rounded, 22 enclosure, 63 bounded, 291
deterministic only, 210 structural, 87 types. Of the 654 that compute
something, 363 carry a claim with a gate and 291 do not. (One item and one
bounded row were added the same day with `LUDecomposition::try_determinant`.)

Update 2026-12-09: the kernel sample gate (`verify/check_kernel_samples.py`)
moved 27 of them to "correctly rounded" or "bounded" (dot products in
every form, matrix-vector product, norms, distances, reciprocal norms,
softmax and the softmax mix, SiLU, the RMS factor): 266 remained. The same day
the kernel and plumbing group below left the surface: the methods of the
sealed `FixedNum` trait are `#[doc(hidden)]`, and the index generator no
longer lists methods of hidden types, of hidden traits or of impls of private
traits (the working matrices were never public; the index had listed them).
That removed 82 rows: 875 items, 184 "deterministic only". `GUARANTEES.md`
has the current counts; the list below is the first table's.

Where the 291 are:

- **Kernel and plumbing made public for the generic code** (about 80): the
  `FixedNum` methods on `Fixed`, `ComputeMatrix`, `WideMatrix`, the
  `MatrixFunctions` methods, evaluator nodes. Candidates for
  `#[doc(hidden)]` or a sealed trait, which would take them off the surface.
- **Fused kernels gated only to a decimal tolerance**: `softmax`,
  `softmax_mix` and its forms, scalar `silu`, `sqrt_sum_sq`,
  `euclidean_distance`, `inv_sqrt_sum_sq`, `rms_norm_factor`, `dot`,
  `dot_many`. These are the hot paths of the inference consumers.
- **Linear algebra conveniences**: `solve`, `determinant`, `inverse`,
  `inverse_spd`, `solve_spd`, `rank`, `nullspace`, the condition numbers,
  `matrix_pow`; `FixedMatrix::mul_vector`, `trace`, `kronecker`.
- **Lie group operations without a unit bound**: `compose`, most
  `group_inverse`, `adjoint` on SO(3), `On` almost entirely, parallel
  transport on SE(3), SO(n), GL(n), SL(n); the fiber bundles other than the
  vector bundle's lift and transport.
- **Decimal containers**: most of `DecimalVector` and `DecimalMatrix`
  arithmetic; `DecimalFixed::rem`; the fused decimal `sincos` / `sinhcosh`
  pairs.
- **Balanced ternary at the wide tiers** (TQ80.80 and up), gated only where
  the result is exact.
- **Canonical**: `evaluate_matrix`, `evaluate_sincos`, `evaluate_sinhcosh`
  and the `_in` forms of the last two.

Reading the gates also showed tests that assert less than they say (a test
with no assertion, tolerances wider than the value tested, a reference that
is the library's own result). They are listed in the finding
`gmath-quality-900-g6-guarantee-matrix-2026-12-08`; none of them backs a
row above "deterministic only".

## 7. Changing a row

Edit `scripts/guarantees.rules` (the last matching rule wins: general rules
first, exceptions after), run `python3 scripts/gen_guarantees.py`, commit
both files. Raise a class only after reading the gate's assertion.

## 8. The "On failure" column

Read from the source by `verify/check_panic_sweep.py` (signatures and doc
comments) and from `verify/panic_sweep.exempt`:

- `error`: the item returns `Result` or `Option`. CONTRACT.md section 8 says
  it then does not panic for any value of its arguments, and the panic sweep
  checks that.
- `error; may still panic`: it returns `Result` and the sweep has seen it
  panic. A known breach with a line in the exemption file. None at present.
- `panics; try_x returns the error`: the infallible form of a fallible twin.
- `panics (documented), no fallible form`: its documentation says it panics
  and there is no `try_` twin. The list to read before calling the crate on
  untrusted values.
- blank: no failure path the scan can see. Not a proof that the item cannot
  panic: an item whose panic is undocumented is blank.
