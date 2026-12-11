//! Dump what the closed-form maps of the sphere and the hyperboloid return
//! for seeded inputs, for `verify/check_geometry_samples.py` to measure
//! against mpmath, and which stage of the exact tree evaluation answered each
//! call (`#stage` lines: 0 the compute tier, 1 to 7 the `Mpf` capacities, -1
//! none, so the caller's fallback was used, -2 a domain or overflow answer).
//!
//! Usage: `geometry_samples <seed> <cases per function and format>`
//!
//! Line format as in `kernel_samples`. Points are near the manifold (a
//! normalised vector, a point of the hyperboloid with its first coordinate
//! rounded), and one case in four is degenerate: the same point twice, the
//! antipode, a zero tangent.

use g_math::fixed_point::imperative::lie_group::{GLn, LieGroup, SLn, SOn, SE3, SO3};
use g_math::fixed_point::imperative::manifold::{Grassmannian, HyperbolicSpace, Manifold, SPDManifold, Sphere, StiefelManifold};
use g_math::fixed_point::imperative::verify_hook;
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, OverflowDetected, Storage, WideInt, I256, I512};
use std::collections::BTreeMap;
use std::io::Write;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn below(&mut self, n: u64) -> u64 { self.next() % n }
    fn flip(&mut self) -> bool { self.next() & 1 == 1 }
}

fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }

fn magnitude<S: Storage>(r: &mut Rng, bits: u32) -> S {
    let mut bytes = vec![0u8; S::BYTES];
    for b in bytes.iter_mut() {
        *b = r.next() as u8;
    }
    let total = S::BITS;
    for i in bits..total {
        bytes[(total - 1 - i) as usize / 8] &= !(1u8 << (i % 8));
    }
    let top = bits - 1;
    bytes[(total - 1 - top) as usize / 8] |= 1u8 << (top % 8);
    S::from_be_slice(&bytes)
}

/// A word of at most `max_bits` significant bits, either sign; zero one time in sixteen.
fn bounded<S: Storage>(r: &mut Rng, max_bits: u32) -> S {
    if r.below(16) == 0 {
        return S::ZERO;
    }
    let bits = 1 + r.below(max_bits as u64) as u32;
    let m = magnitude::<S>(r, bits);
    if r.flip() { -m } else { m }
}

macro_rules! suite {
    ($m:ident, $S:ty, $F:literal) => {
        mod $m {
            use super::*;
            type S = $S;
            const F: u32 = $F;
            type X = Fixed<$S, $F>;
            type V = FixedVector<X>;

            fn w(x: X) -> String { hex(&x.raw().to_be_vec()) }
            fn g(v: &V) -> String { v.as_slice().iter().map(|x| w(*x)).collect::<Vec<_>>().join(" ") }
            fn res(r: Result<V, OverflowDetected>) -> String {
                match r {
                    Ok(v) => g(&v),
                    Err(e) => format!("err:{e:?}"),
                }
            }
            fn emit(out: &mut impl Write, stages: &mut BTreeMap<(String, i8), u64>, name: &str, groups: &[String], result: String) {
                for s in verify_hook::take_exact() { *stages.entry((name.to_string(), s)).or_insert(0) += 1; }
                writeln!(out, "{name}\t{}\t{F}\t{}\t{result}", <S as WideInt>::BITS, groups.join("\t")).unwrap();
            }
            fn vec_of(r: &mut Rng, n: usize, max_bits: u32) -> V { V::from_slice(&(0..n).map(|_| X::from_raw(bounded::<S>(r, max_bits))).collect::<Vec<_>>()) }
            fn unit(r: &mut Rng, n: usize, bits: u32) -> V {
                loop {
                    let v = vec_of(r, n, bits);
                    if v.as_slice().iter().any(|c| !c.is_zero()) { return v.normalized(); }
                }
            }
            fn neg(v: &V) -> V { V::from_slice(&v.as_slice().iter().map(|c| -*c).collect::<Vec<_>>()) }
            fn zero(n: usize) -> V { V::from_slice(&vec![X::ZERO; n]) }

            fn spd_ip(n: usize, p: &V, u: &V, v: &V) -> X { SPDManifold { n }.inner_product(p, u, v) }
            fn spd_norm(n: usize, p: &V, v: &V) -> X { SPDManifold { n }.norm(p, v) }

            pub fn run(out: &mut impl Write, seed: u64, cases: usize) {
                let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 8 ^ F as u64 ^ 0xA5A5);
                let mut stages = BTreeMap::new();
                let int_bits = <S as WideInt>::BITS - 1 - F;
                // components below one; below a half where the format holds less than 2
                let comp = if int_bits >= 2 { F } else { F - 1 };
                for _ in 0..cases {
                    let _ = verify_hook::take_exact();
                    // the sphere S^2 or S^3
                    let n = 3 + r.below(2) as usize;
                    let sphere = Sphere { dim: n - 1 };
                    let p = unit(&mut r, n, comp);
                    let kind = r.below(8);
                    let q = match kind { 0 => p.clone(), 1 => neg(&p), _ => unit(&mut r, n, comp) };
                    let v = if kind == 2 { zero(n) } else { vec_of(&mut r, n, comp) };
                    emit(out, &mut stages, "sphere_distance", &[g(&p), g(&q)], res(sphere.distance(&p, &q).map(|d| V::from_slice(&[d]))));
                    emit(out, &mut stages, "sphere_log", &[g(&p), g(&q)], res(sphere.log_map(&p, &q)));
                    emit(out, &mut stages, "sphere_exp", &[g(&p), g(&v)], res(sphere.exp_map(&p, &v)));
                    emit(out, &mut stages, "sphere_transport", &[g(&p), g(&q), g(&v)], res(sphere.parallel_transport(&p, &q, &v)));

                    // the hyperboloid H^2: (sqrt(1 + x^2 + y^2), x, y) with the first coordinate rounded
                    if int_bits >= 2 {
                        let hyp = HyperbolicSpace { dim: 2 };
                        let lift = |r: &mut Rng| -> V {
                            let xy = vec_of(r, 2, comp);
                            let t = (X::one() + xy[0] * xy[0] + xy[1] * xy[1]).sqrt();
                            V::from_slice(&[t, xy[0], xy[1]])
                        };
                        let p = lift(&mut r);
                        let kind = r.below(8);
                        let q = if kind == 0 { p.clone() } else { lift(&mut r) };
                        let v = if kind == 2 { zero(3) } else { vec_of(&mut r, 3, comp) };
                        emit(out, &mut stages, "hyp_distance", &[g(&p), g(&q)], res(hyp.distance(&p, &q).map(|d| V::from_slice(&[d]))));
                        emit(out, &mut stages, "hyp_log", &[g(&p), g(&q)], res(hyp.log_map(&p, &q)));
                        emit(out, &mut stages, "hyp_exp", &[g(&p), g(&v)], res(hyp.exp_map(&p, &v)));
                        emit(out, &mut stages, "hyp_transport", &[g(&p), g(&q), g(&v)], res(hyp.parallel_transport(&p, &q, &v)));
                    }
                }
                // SO(3) and SE(3): points are axis-angle vectors and twists
                for _ in 0..cases {
                    let _ = verify_hook::take_exact();
                    // rotation vectors up to about 2 per component where the format allows
                    let rot = if int_bits >= 3 { F + 1 } else { comp };
                    let (a, c3) = (vec_of(&mut r, 3, rot), vec_of(&mut r, 3, comp));
                    let kind = r.below(8);
                    let b = match kind { 0 => a.clone(), 1 => zero(3), _ => vec_of(&mut r, 3, rot) };
                    let mat = |m: Result<FixedMatrix<X>, OverflowDetected>| -> (String, Option<FixedMatrix<X>>) {
                        match m {
                            Ok(m) => { let v: Vec<X> = (0..m.rows()).flat_map(|i| (0..m.cols()).map(move |j| (i, j))).map(|(i, j)| m.get(i, j)).collect(); (g(&V::from_slice(&v)), Some(m)) }
                            Err(e) => (format!("err:{e:?}"), None),
                        }
                    };
                    let (text, ra) = mat(SO3::rodrigues_exp(&a));
                    emit(out, &mut stages, "so3_exp", &[g(&a)], text.clone());
                    if let Some(ra) = ra {
                        emit(out, &mut stages, "so3_log", &[text], res(SO3::rodrigues_log(&ra)));
                    }
                    emit(out, &mut stages, "so3_exp_map", &[g(&a), g(&b)], res(Manifold::<X>::exp_map(&SO3, &a, &b)));
                    emit(out, &mut stages, "so3_log_map", &[g(&a), g(&b)], res(Manifold::<X>::log_map(&SO3, &a, &b)));
                    emit(out, &mut stages, "so3_distance", &[g(&a), g(&b)], res(Manifold::<X>::distance(&SO3, &a, &b).map(|d| V::from_slice(&[d]))));
                    emit(out, &mut stages, "so3_transport", &[g(&a), g(&b), g(&c3)], res(Manifold::<X>::parallel_transport(&SO3, &a, &b, &c3)));

                    let twist = |r: &mut Rng| -> V { let (w3, t3) = (vec_of(r, 3, rot), vec_of(r, 3, comp)); V::from_slice(&[w3[0], w3[1], w3[2], t3[0], t3[1], t3[2]]) };
                    let xa = twist(&mut r);
                    let xb = match kind { 0 => xa.clone(), 1 => zero(6), _ => twist(&mut r) };
                    let (text, ga) = mat(SE3::se3_exp(&xa));
                    emit(out, &mut stages, "se3_exp", &[g(&xa)], text.clone());
                    if let Some(ga) = ga {
                        emit(out, &mut stages, "se3_log", &[text], res(SE3::se3_log(&ga)));
                    }
                    emit(out, &mut stages, "se3_exp_map", &[g(&xa), g(&xb)], res(Manifold::<X>::exp_map(&SE3, &xa, &xb)));
                    emit(out, &mut stages, "se3_log_map", &[g(&xa), g(&xb)], res(Manifold::<X>::log_map(&SE3, &xa, &xb)));
                    emit(out, &mut stages, "se3_distance", &[g(&xa), g(&xb)], res(Manifold::<X>::distance(&SE3, &xa, &xb).map(|d| V::from_slice(&[d]))));
                }
                // SO(n), n = 3 or 4: points and tangents as the upper triangle of a
                // skew matrix, row by row; these run on the matrix exponential and logarithm
                for _ in 0..cases {
                    let _ = verify_hook::take_exact();
                    let n = 3 + r.below(2) as usize;
                    let son = SOn { n };
                    let dim = n * (n - 1) / 2;
                    let (a, c) = (vec_of(&mut r, dim, comp), vec_of(&mut r, dim, comp));
                    let b = if r.below(8) == 0 { a.clone() } else { vec_of(&mut r, dim, comp) };
                    let nn = format!("#{n}");
                    emit(out, &mut stages, "son_exp_map", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::exp_map(&son, &a, &b)));
                    emit(out, &mut stages, "son_log_map", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::log_map(&son, &a, &b)));
                    emit(out, &mut stages, "son_distance", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::distance(&son, &a, &b).map(|d| V::from_slice(&[d]))));
                    emit(out, &mut stages, "son_transport", &[g(&a), g(&b), g(&c), nn.clone()], res(Manifold::<X>::parallel_transport(&son, &a, &b, &c)));
                }
                // GL(n) and SL(n), n = 2 or 3: coordinates of the algebra element
                // (GL: all entries row by row; SL: the first n - 1 diagonal entries,
                // then the off-diagonal entries row by row)
                for _ in 0..cases {
                    let _ = verify_hook::take_exact();
                    let n = 2 + r.below(2) as usize;
                    let nn = format!("#{n}");
                    let gl = GLn { n };
                    let (a, b) = (vec_of(&mut r, n * n, comp), vec_of(&mut r, n * n, comp));
                    emit(out, &mut stages, "gln_exp_map", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::exp_map(&gl, &a, &b)));
                    emit(out, &mut stages, "gln_log_map", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::log_map(&gl, &a, &b)));
                    emit(out, &mut stages, "gln_distance", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::distance(&gl, &a, &b).map(|d| V::from_slice(&[d]))));
                    let sl = SLn { n };
                    let (a, b) = (vec_of(&mut r, n * n - 1, comp), vec_of(&mut r, n * n - 1, comp));
                    emit(out, &mut stages, "sln_exp_map", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::exp_map(&sl, &a, &b)));
                    emit(out, &mut stages, "sln_log_map", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::log_map(&sl, &a, &b)));
                    emit(out, &mut stages, "sln_distance", &[g(&a), g(&b), nn.clone()], res(Manifold::<X>::distance(&sl, &a, &b).map(|d| V::from_slice(&[d]))));
                    // adjoints: a group element (any stored matrix: the identity plus a
                    // quarter of a small one) acting on algebra coordinates
                    let small = vec_of(&mut r, n * n, comp);
                    let ge: Vec<X> = (0..n * n).map(|k| { let q = X::from_raw(small[k].raw().shr_bits(2)); if k / n == k % n && int_bits >= 2 { q + X::one() } else { q } }).collect();
                    let gm = FixedMatrix::from_slice(n, n, &ge);
                    let gv = V::from_slice(&ge);
                    let xg = vec_of(&mut r, n * n, comp);
                    emit(out, &mut stages, "gln_adjoint", &[g(&gv), g(&xg), nn.clone()], res(g_math::fixed_point::imperative::lie_group::LieGroup::<X>::adjoint(&gl, &gm, &xg)));
                    let xs = vec_of(&mut r, n * n - 1, comp);
                    emit(out, &mut stages, "sln_adjoint", &[g(&gv), g(&xs), nn.clone()], res(g_math::fixed_point::imperative::lie_group::LieGroup::<X>::adjoint(&sl, &gm, &xs)));
                    let xo = vec_of(&mut r, n * (n - 1) / 2, comp);
                    emit(out, &mut stages, "son_adjoint", &[g(&gv), g(&xo), nn.clone()], res(g_math::fixed_point::imperative::lie_group::LieGroup::<X>::adjoint(&SOn { n }, &gm, &xo)));
                    // the rational group operations: products, actions, brackets, projections
                    let small2 = vec_of(&mut r, n * n, comp);
                    let gm2 = FixedMatrix::from_slice(n, n, small2.as_slice());
                    let flat = |m: &FixedMatrix<X>| V::from_slice(&(0..m.rows()).flat_map(|i| (0..m.cols()).map(move |j| (i, j))).map(|(i, j)| m.get(i, j)).collect::<Vec<_>>());
                    emit(out, &mut stages, "grp_compose", &[g(&gv), g(&small2), nn.clone()], res(Ok(flat(&LieGroup::<X>::compose(&gl, &gm, &gm2)))));
                    let px = vec_of(&mut r, n, comp);
                    emit(out, &mut stages, "grp_act", &[g(&gv), g(&px), nn.clone()], res(Ok(LieGroup::<X>::act(&gl, &gm, &px))));
                    emit(out, &mut stages, "grp_inner", &[g(&xg), g(&small2)], res(Ok(V::from_slice(&[Manifold::<X>::inner_product(&gl, &xg, &xg, &small2)]))));
                    emit(out, &mut stages, "gln_bracket", &[g(&xg), g(&small2), nn.clone()], res(Ok(LieGroup::<X>::bracket(&gl, &xg, &small2))));
                    let xs2 = vec_of(&mut r, n * n - 1, comp);
                    emit(out, &mut stages, "sln_bracket", &[g(&xs), g(&xs2), nn.clone()], res(Ok(LieGroup::<X>::bracket(&sl, &xs, &xs2))));
                    let xo2 = vec_of(&mut r, n * (n - 1) / 2, comp);
                    emit(out, &mut stages, "son_bracket", &[g(&xo), g(&xo2), nn.clone()], res(Ok(LieGroup::<X>::bracket(&SOn { n }, &xo, &xo2))));
                    emit(out, &mut stages, "sln_project", &[g(&gv), nn.clone()], res(Ok(flat(&SLn::project_traceless(&gm)))));
                    // inner products that are not a plain dot product in the source, and the flat space
                    emit(out, &mut stages, "hyp_inner", &[g(&xg), g(&small2)], res(Ok(V::from_slice(&[Manifold::<X>::inner_product(&HyperbolicSpace { dim: n * n - 1 }, &xg, &xg, &small2)]))));
                    emit(out, &mut stages, "gr_inner", &[g(&xg), g(&small2)], res(Ok(V::from_slice(&[Manifold::<X>::inner_product(&Grassmannian { k: n, n }, &xg, &xg, &small2)]))));
                    emit(out, &mut stages, "st_inner", &[g(&xg), g(&small2)], res(Ok(V::from_slice(&[Manifold::<X>::inner_product(&g_math::fixed_point::imperative::manifold::StiefelManifold { k: n, n }, &xg, &xg, &small2)]))));
                    let euc = g_math::fixed_point::imperative::manifold::EuclideanSpace { dim: n * n };
                    emit(out, &mut stages, "euc_exp", &[g(&xg), g(&small2)], res(Manifold::<X>::exp_map(&euc, &xg, &small2)));
                    emit(out, &mut stages, "euc_log", &[g(&xg), g(&small2)], res(Manifold::<X>::log_map(&euc, &xg, &small2)));
                    // SE(3) and SO(3): g = [[R, t], [0, 1]] with R the identity plus a quarter of a small matrix
                    let rs = vec_of(&mut r, 9, comp);
                    let re: Vec<X> = (0..9).map(|k| { let q = X::from_raw(rs[k].raw().shr_bits(2)); if k / 3 == k % 3 && int_bits >= 2 { q + X::one() } else { q } }).collect();
                    let (rm, tv) = (FixedMatrix::from_slice(3, 3, &re), vec_of(&mut r, 3, comp));
                    let g4 = SE3::from_rt(&rm, &tv);
                    let g4v = flat(&g4);
                    let (x6, y6, p3) = (vec_of(&mut r, 6, comp), vec_of(&mut r, 6, comp), vec_of(&mut r, 3, comp));
                    emit(out, &mut stages, "se3_inverse", &[g(&g4v)], res(LieGroup::<X>::group_inverse(&SE3, &g4).map(|m| flat(&m))));
                    emit(out, &mut stages, "se3_adjoint", &[g(&g4v), g(&x6)], res(LieGroup::<X>::adjoint(&SE3, &g4, &x6)));
                    emit(out, &mut stages, "se3_bracket", &[g(&x6), g(&y6)], res(Ok(LieGroup::<X>::bracket(&SE3, &x6, &y6))));
                    emit(out, &mut stages, "se3_act", &[g(&g4v), g(&p3)], res(Ok(LieGroup::<X>::act(&SE3, &g4, &p3))));
                    emit(out, &mut stages, "so3_bracket", &[g(&p3), g(&tv)], res(Ok(LieGroup::<X>::bracket(&SO3, &p3, &tv))));
                    emit(out, &mut stages, "so3_adjoint", &[g(&V::from_slice(&re)), g(&p3)], res(LieGroup::<X>::adjoint(&SO3, &rm, &p3)));
                }
                // Gr(k, n): points are the first k columns of the Q of a QR
                // factorisation (orthonormal to the format's rounding), column by
                // column; tangents are W - Q (Q^T W) for a small W
                if int_bits >= 4 {
                    for _ in 0..cases {
                        let _ = verify_hook::take_exact();
                        let n = 3 + r.below(2) as usize;
                        let k = 1 + r.below(2) as usize;
                        let gr = Grassmannian { k, n };
                        let colmaj = |m: &FixedMatrix<X>| -> V { V::from_slice(&(0..k).flat_map(|c| (0..n).map(move |i| (i, c))).map(|(i, c)| m.get(i, c)).collect::<Vec<_>>()) };
                        let frame = |r: &mut Rng| -> Option<FixedMatrix<X>> {
                            let e = vec_of(r, n * n, comp);
                            let m = &FixedMatrix::from_slice(n, n, e.as_slice()) + &FixedMatrix::identity(n);
                            let q = g_math::fixed_point::imperative::decompose::qr_decompose(&m).ok()?.q;
                            Some(FixedMatrix::from_fn(n, k, |i, j| q.get(i, j)))
                        };
                        let (Some(q1), Some(q2)) = (frame(&mut r), frame(&mut r)) else { continue };
                        let w = FixedMatrix::from_slice(n, k, vec_of(&mut r, n * k, comp).as_slice());
                        let d = &w - &(&q1 * &(&q1.transpose() * &w));
                        let (p, q, t) = (colmaj(&q1), colmaj(&q2), colmaj(&d));
                        let dims = [format!("#{n}"), format!("#{k}")];
                        emit(out, &mut stages, "gr_exp_map", &[g(&p), g(&t), dims[0].clone(), dims[1].clone()], res(gr.exp_map(&p, &t)));
                        emit(out, &mut stages, "gr_log_map", &[g(&p), g(&q), dims[0].clone(), dims[1].clone()], res(gr.log_map(&p, &q)));
                        emit(out, &mut stages, "gr_distance", &[g(&p), g(&q), dims[0].clone(), dims[1].clone()], res(gr.distance(&p, &q).map(|x| V::from_slice(&[x]))));
                        emit(out, &mut stages, "gr_transport", &[g(&p), g(&q), g(&t), dims[0].clone(), dims[1].clone()], res(gr.parallel_transport(&p, &q, &t)));
                        // St(k, n) on the same frames: QR retraction, first-order log, projection
                        let st = StiefelManifold { k, n };
                        emit(out, &mut stages, "st_exp_map", &[g(&p), g(&t), dims[0].clone(), dims[1].clone()], res(st.exp_map(&p, &t)));
                        emit(out, &mut stages, "st_log_map", &[g(&p), g(&q), dims[0].clone(), dims[1].clone()], res(st.log_map(&p, &q)));
                        emit(out, &mut stages, "st_distance", &[g(&p), g(&q), dims[0].clone(), dims[1].clone()], res(st.distance(&p, &q).map(|x| V::from_slice(&[x]))));
                        emit(out, &mut stages, "st_transport", &[g(&p), g(&q), g(&t), dims[0].clone(), dims[1].clone()], res(st.parallel_transport(&p, &q, &t)));
                    }
                }
                // symmetric positive definite matrices B B^T + I, packed as the upper
                // triangle row by row; tangents are symmetric matrices
                if int_bits >= 8 {
                    for _ in 0..cases {
                        let _ = verify_hook::take_exact();
                        let n = 2 + r.below(2) as usize;
                        let spd = SPDManifold { n };
                        let pack = |m: &FixedMatrix<X>| -> V { V::from_slice(&(0..n).flat_map(|i| (i..n).map(move |j| (i, j))).map(|(i, j)| m.get(i, j)).collect::<Vec<_>>()) };
                        // one case in three is ill-conditioned: the last row of B and the
                        // last diagonal unit scaled down (condition number to about 4^j)
                        let ill = if r.below(3) == 0 && F >= 10 { 1 + r.below(((F / 2 - 3) as u64).min(12)) as u32 } else { 0 };
                        let point = |r: &mut Rng| -> V {
                            let mut e = vec_of(r, n * n, F);
                            let mut d = FixedMatrix::<X>::identity(n);
                            if ill > 0 {
                                for j in 0..n { e.as_mut_slice()[(n - 1) * n + j] = X::from_raw(e[(n - 1) * n + j].raw().shr_bits(ill)); }
                                d.set(n - 1, n - 1, X::from_raw(X::one().raw().shr_bits(2 * ill)));
                            }
                            let b = FixedMatrix::from_slice(n, n, e.as_slice());
                            pack(&(&(&b * &b.transpose()) + &d))
                        };
                        let (p, q) = (point(&mut r), point(&mut r));
                        let dim = n * (n + 1) / 2;
                        let (u, v) = (vec_of(&mut r, dim, F), vec_of(&mut r, dim, F));
                        let nn = format!("#{n}");
                        let one = |x: X| V::from_slice(&[x]);
                        { let (p2, u2, v2) = (p.clone(), u.clone(), v.clone()); let got = std::panic::catch_unwind(move || spd_ip(n, &p2, &u2, &v2)); emit(out, &mut stages, "spd_inner_product", &[g(&p), g(&u), g(&v), nn.clone()], got.map_or("panic".to_string(), |x| g(&one(x)))); }
                        { let (p2, v2) = (p.clone(), v.clone()); let got = std::panic::catch_unwind(move || spd_norm(n, &p2, &v2)); emit(out, &mut stages, "spd_norm", &[g(&p), g(&v), nn.clone()], got.map_or("panic".to_string(), |x| g(&one(x)))); }
                        emit(out, &mut stages, "spd_exp", &[g(&p), g(&v), nn.clone()], res(spd.exp_map(&p, &v)));
                        emit(out, &mut stages, "spd_log", &[g(&p), g(&q), nn.clone()], res(spd.log_map(&p, &q)));
                        emit(out, &mut stages, "spd_distance", &[g(&p), g(&q), nn.clone()], res(spd.distance(&p, &q).map(one)));
                        emit(out, &mut stages, "spd_transport", &[g(&p), g(&q), g(&v), nn.clone()], res(spd.parallel_transport(&p, &q, &v)));
                    }
                }
                for ((name, stage), count) in stages {
                    writeln!(out, "#stage\t{name}\t{}\t{F}\t{stage}\t{count}", <S as WideInt>::BITS).unwrap();
                }
            }
        }
    };
}

suite!(q26_6, i32, 6);
suite!(q22_10, i32, 10);
suite!(q16_16, i32, 16);
suite!(q8_24, i32, 24);
suite!(q2_30, i32, 30);
suite!(q32_32, i64, 32);
suite!(q64_64, i128, 64);
suite!(q128_128, I256, 128);
suite!(q256_256, I512, 256);

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: geometry_samples <seed> <cases per function and format>");
        std::process::exit(2);
    }
    let seed: u64 = args[1].parse().expect("seed");
    let cases: usize = args[2].parse().expect("cases");
    std::panic::set_hook(Box::new(|_| {}));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    q26_6::run(&mut out, seed, cases);
    q22_10::run(&mut out, seed, cases);
    q16_16::run(&mut out, seed, cases);
    q8_24::run(&mut out, seed, cases);
    q2_30::run(&mut out, seed, cases);
    q32_32::run(&mut out, seed, cases);
    q64_64::run(&mut out, seed, cases);
    q128_128::run(&mut out, seed, cases);
    q256_256::run(&mut out, seed, cases);
}
