# Geometry

Riemannian manifolds, Lie groups, differential geometry, projective geometry,
fiber bundles, ODE integrators, and tensors: all over the binary fixed-point
types.

## What it is

The geometric layer builds on [`FixedVector`/`FixedMatrix`](README_IMPERATIVE.md)
and the [linear algebra](README_LINALG.md) modules to provide coordinate-free
constructs: geodesics and parallel transport on manifolds, exp/log and the
adjoint on Lie groups, curvature tensors, projective transforms, connections on
bundles, ODE integration, and arbitrary-rank tensors. Closed-form algorithms are
used where they exist (Rodrigues for SO(3), the V-matrix for SE(3)); everything
else composes the wide-tier matrix functions.

## Usage

```rust
use g_math::fixed_point::{FixedVector, Q64_64};
use g_math::fixed_point::imperative::manifold::{Manifold, Sphere};

let s = Sphere { dim: 2 };                    // unit 2-sphere (ambient = dim + 1)
let p = FixedVector::from_slice(&[Q64_64::one(), Q64_64::ZERO, Q64_64::ZERO]);
let q = FixedVector::from_slice(&[Q64_64::ZERO, Q64_64::one(), Q64_64::ZERO]);
let d = s.distance(&p, &q).unwrap();          // geodesic distance
let v = s.log_map(&p, &q).unwrap();           // tangent vector p → q
let back = s.exp_map(&p, &v).unwrap();        // ≈ q
```

## What's here

- **Manifolds** (`manifold`): trait `exp_map`, `log_map`, `distance`,
  `parallel_transport`, `inner_product`: Euclidean, Sphere, Hyperbolic
  (hyperboloid model), SPD, Grassmannian, Stiefel, products.
- **Lie groups** (`lie_group`): trait adds `lie_exp`, `lie_log`, `hat`/`vee`,
  `adjoint`, `bracket`, `act`: SO(3) via closed-form Rodrigues, SE(3) via
  closed-form V-matrix, plus SO(n), GL(n), O(n), SL(n) via matrix exp/log.
- **Differential geometry** (`curvature`): Christoffel symbols,
  Riemann/Ricci/scalar/sectional curvature, geodesic integration, parallel
  transport along curves.
- **Projective** (`projective`): homogeneous coordinates, projective transforms,
  cross-ratios, stereographic projection, Möbius transformations (real and
  complex).
- **Fiber bundles** (`fiber_bundle`): trivial, vector (connection coefficients,
  horizontal lift, parallel transport, curvature 2-form), principal (transition
  cocycles).
- **ODE solvers** (`ode`): RK4 (fixed step), Dormand-Prince RK45 (adaptive),
  symplectic Störmer-Verlet (energy-preserving). Weighted sums accumulate at the
  compute tier; step halving is an exact bit shift.
- **Tensors** (`tensor`, `tensor_decompose`): arbitrary-rank contraction, outer
  product, trace, index raising/lowering via a metric, (anti)symmetrization;
  decompositions `truncated_svd`, `tucker_decompose` (HOSVD), `cp_decompose` (ALS).

## Public API

See **[PUBLIC_API.md → Geometry](../PUBLIC_API.md#geometry)**,
**[→ ODE](../PUBLIC_API.md#ode)**, **[→ Tensors](../PUBLIC_API.md#tensors)**, and
[docs.rs](https://docs.rs/g_math).

## Behaviour & limits

- All operations are in the binary domain via `FixedMatrix`/`FixedVector`.
- What each map guarantees, and the gate behind it, is listed item by item
  in [GUARANTEES.md](../GUARANTEES.md).
- Correctly rounded per component (nearest, ties toward +infinity) for the
  points as stored: Sphere and HyperbolicSpace distance, exp, log and
  transport; SO(3) and SE(3) exp, log, exp_map, log_map and distance (0.7.0);
  and since 0.8.0 the SPD manifold, SO(n), O(n), GL(n), SL(n), the
  Grassmannian (no SVD) and the Stiefel manifold, the group adjoints,
  compositions and actions, the vector-bundle transport and the projective
  maps. Gates: `verify/check_geometry_samples.py` and
  `verify/check_surface_samples.py` against mpmath and exact rationals.
- Parallel transport: SO(n) and O(n) transport along the geodesic; SE(3),
  GL(n) and SL(n) return `Err(DomainError)` between distinct points (through
  0.7.8 all five returned the tangent unchanged).
- A group map whose composed element has no principal logarithm is
  `Err(DomainError)`. At the Grassmannian cut locus (subspaces containing
  orthogonal directions) the logarithm is not unique and one of the valid
  tangents is returned.
- ODE steps (`rk4_step`, `verlet_step`) are the nearest value of the scheme on
  the gated linear systems and the integrators are within one unit of it; that
  is a statement about the scheme, not about the solution of the equation.
  `rk45_integrate`, curvature by finite differences (within 2 units) and the
  tensor decompositions carry weaker or no accuracy claims.
- The certified matrix-based maps cost more than the forms they replaced on
  the 32-bit formats (about 2 to 3 times; near parity or faster from 64 bits
  up): `CHANGELOG.md` has the measurements.
- Further tests with pinned references:
  `tests/manifold_compute_tier_validation.rs`,
  `tests/lie_fiber_compute_tier_validation.rs`,
  `tests/curvature_compute_tier_validation.rs`,
  `tests/ode_compute_state_validation.rs`,
  `tests/projective_tensor_compute_tier_validation.rs`.
- Angles are formed from exact products (`atan2` of the sine and cosine
  parts, the logarithmic form of `acosh`), so close points keep their
  precision. Accuracy of formula-sensitive constructs still depends on input
  representability (see [the precision guide](README_PRECISION.md)).
- `HyperbolicSpace` distance and log return `Err(DomainError)` for points off
  the upper sheet; `SPDManifold::inner_product` panics on a singular base
  point.

Determinism guarantees are in **[CONTRACT.md](../CONTRACT.md)**.

## Disclaimer

This software is provided **"as is"**, without warranty of any kind, express or
implied. Use of this software is entirely at your own risk. In no event shall the
author or contributors be held liable for any damages arising from the use or
inability to use this software.

---

Built by **Niels Erik Toren** · [support & donations](../README.md#author--support).
