//! Dump what the linear-algebra, vector, projective and gate functions return
//! for seeded inputs, for `verify/check_surface_samples.py` to measure
//! against the exact value (exact rationals where the value is rational,
//! mpmath otherwise).
//!
//! Usage: `surface_samples <seed> <cases per function and format>`
//!
//! Same line format as `kernel_samples`: function, word bits, F, input
//! groups, output group; words are big-endian hex, `#n` an integer,
//! `err:<kind>` an error, `panic` a panic of an infallible function.
//!
//! Formats: the eight of the other gates and two coarse ones (Q30.2, Q26.6),
//! where decimal test literals are not representable and only raw words can
//! say what a function does.

use g_math::fixed_point::imperative::matrix_functions::{matrix_exp, matrix_log, matrix_pow, matrix_sqrt};
use g_math::fixed_point::imperative::{derived, fused};
use g_math::fixed_point::imperative::projective::{compose_projective, cross_ratio, cross_ratio_1d, from_homogeneous, projective_transform, projective_transform_homogeneous, stereo_project, stereo_unproject, Moebius, MoebiusComplex};
use g_math::fixed_point::{Fixed, FixedMatrix, FixedVector, OverflowDetected, Storage, WideInt, I256, I512};
use g_math::fixed_point::imperative::fiber_bundle::{vector_bundle_curvature, BundleConnection, VectorBundle};
use g_math::fixed_point::imperative::tensor::{self, Tensor};
use g_math::canonical::{evaluate_matrix, LazyMatrixExpr};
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

            fn w(x: X) -> String { hex(&x.raw().to_be_vec()) }
            fn g(v: &[X]) -> String { if v.is_empty() { "-".to_string() } else { v.iter().map(|x| w(*x)).collect::<Vec<_>>().join(" ") } }
            fn res(r: Result<Vec<X>, OverflowDetected>) -> String {
                match r {
                    Ok(v) => g(&v),
                    Err(e) => format!("err:{e:?}"),
                }
            }
            fn caught(f: impl FnOnce() -> Vec<X> + std::panic::UnwindSafe) -> String {
                std::panic::catch_unwind(f).map_or("panic".to_string(), |v| g(&v))
            }
            fn emit(out: &mut impl Write, name: &str, groups: &[String], result: String) {
                writeln!(out, "{name}\t{}\t{F}\t{}\t{result}", <S as WideInt>::BITS, groups.join("\t")).unwrap();
            }
            fn vec_of(r: &mut Rng, n: usize, max_bits: u32) -> Vec<X> { (0..n).map(|_| X::from_raw(bounded::<S>(r, max_bits))).collect() }
            fn mat_out(m: &FixedMatrix<X>) -> Vec<X> { (0..m.rows()).flat_map(|i| (0..m.cols()).map(move |j| (i, j))).map(|(i, j)| m.get(i, j)).collect() }

            pub fn run(out: &mut impl Write, seed: u64, cases: usize) {
                let mut r = Rng(seed ^ (<S as WideInt>::BITS as u64) << 8 ^ F as u64 ^ 0x5F5F);
                let mut exp_tally = [0u64; 3];
                let mut sqrt_tally = [0u64; 3];
                let mut log_tally = [0u64; 3];
                let int_bits = <S as WideInt>::BITS - 1 - F;
                // entries of magnitude below 2^k with a few integer bits to spare
                let small = F + int_bits.saturating_sub(1).min(3);
                let unit = if int_bits >= 2 { F } else { F - 1 };
                for _ in 0..cases {
                    // gates: weights in [0, 1], a value and a gate argument
                    let k = 1 + r.below(12) as usize;
                    let weights: Vec<X> = (0..k).map(|_| { let v = X::from_raw(bounded::<S>(&mut r, unit)); if v.is_negative() { -v } else { v } }).collect();
                    emit(out, "entropy", &[g(&weights)], res(fused::entropy(&weights).map(|v| vec![v])));
                    let (x, gate) = (X::from_raw(bounded::<S>(&mut r, <S as WideInt>::BITS - 2)), X::from_raw(bounded::<S>(&mut r, <S as WideInt>::BITS - 2)));
                    emit(out, "sigmoid_mul", &[w(x), w(gate)], w(fused::sigmoid_mul(x, gate)));

                    // vectors
                    let n = 1 + r.below(6) as usize;
                    let mut v = vec_of(&mut r, n, small);
                    if v.iter().all(|c| c.is_zero()) { v[0] = X::from_raw(<S as WideInt>::one()); }
                    let fv = FixedVector::from_slice(&v);
                    emit(out, "normalized", &[g(&v)], caught(move || fv.normalized().as_slice().to_vec()));
                    let (a3, b3) = (vec_of(&mut r, 3, unit), vec_of(&mut r, 3, unit));
                    let (fa, fb) = (FixedVector::from_slice(&a3), FixedVector::from_slice(&b3));
                    emit(out, "cross", &[g(&a3), g(&b3)], caught(move || fa.cross(&fb).as_slice().to_vec()));

                    // square matrices of entries below about one, the diagonal raised
                    // mostly up to 4 x 4, one in eight up to 9 x 9
                    let d = if r.below(8) == 0 { 5 + r.below(5) as usize } else { 1 + r.below(4) as usize };
                    let mut entries = vec_of(&mut r, d * d, unit.saturating_sub(1).max(1));
                    if int_bits >= 3 {
                        for i in 0..d { entries[i * d + i] = entries[i * d + i] + X::from_raw(<S as WideInt>::one().shl_bits(F)); }
                    }
                    let m = FixedMatrix::from_slice(d, d, &entries);
                    let min = [g(&entries), format!("#{d}")];
                    { let m = m.clone(); emit(out, "frobenius_norm", &min, caught(move || vec![derived::frobenius_norm(&m)])); }
                    { let m = m.clone(); emit(out, "norm_1", &min, caught(move || vec![derived::norm_1(&m)])); }
                    { let m = m.clone(); emit(out, "norm_inf", &min, caught(move || vec![derived::norm_inf(&m)])); }
                    { let m = m.clone(); emit(out, "trace", &min, caught(move || vec![m.trace()])); }
                    emit(out, "determinant", &min, res(derived::determinant(&m).map(|v| vec![v])));
                    emit(out, "inverse", &min, res(derived::inverse(&m).map(|i| mat_out(&i))));
                    emit(out, "condition_number_1", &min, res(derived::condition_number_1(&m).map(|v| vec![v])));
                    let rhs = vec_of(&mut r, d, unit);
                    emit(out, "solve", &[min[0].clone(), min[1].clone(), g(&rhs)], res(derived::solve(&m, &FixedVector::from_slice(&rhs)).map(|x| x.as_slice().to_vec())));

                    // matrix functions: exp of a matrix of entries below a half; log,
                    // sqrt and a power of the identity plus a quarter of such a matrix
                    // orders 1 to 4, and one case in eight of order 5 to 7
                    let k = if r.below(8) == 0 { 5 + r.below(3) as usize } else { 1 + r.below(4) as usize };
                    let small_m = vec_of(&mut r, k * k, unit.saturating_sub(1).max(1));
                    let near_one: Vec<X> = (0..k * k).map(|i| {
                        let q = X::from_raw(small_m[i].raw().shr_bits(2));
                        if i / k == i % k { q + X::one() } else { q }
                    }).collect();
                    let fin = [g(&small_m), format!("#{k}")];
                    // an exponential the exact evaluation left undecided is reported as an error
                    let exp_decided = |m: &[X], tally: &mut [u64; 3]| {
                        let _ = g_math::fixed_point::imperative::verify_hook::take_exact();
                        let r = matrix_exp(&FixedMatrix::from_slice(k, k, m)).map(|m| mat_out(&m));
                        let st = g_math::fixed_point::imperative::verify_hook::take_exact();
                        if st.contains(&-1) || st.contains(&-3) { tally[2] += 1; return "err:Undecided".to_string(); }
                        if st.contains(&0) { tally[0] += 1 } else { tally[1] += 1 }
                        res(r)
                    };
                    emit(out, "matrix_exp", &fin, exp_decided(&small_m, &mut exp_tally));
                    if r.below(4) == 0 {
                        // strictly upper triangular: the series ends, and entries can sit exactly on a rounding boundary
                        let mut nil = small_m.clone();
                        for i in 0..k { for j in 0..=i { nil[i * k + j] = X::ZERO; } }
                        if r.below(2) == 0 { for x in nil.iter_mut() { if x.raw() != X::ZERO.raw() { *x = X::from_raw(X::one().raw().shr_bits(r.below(F.min(8) as u64) as u32)); } } }
                        emit(out, "matrix_exp", &[g(&nil), format!("#{k}")], exp_decided(&nil, &mut exp_tally));
                    }
                    if int_bits >= 8 {
                        // entries up to 4: norms up to 16, through scaling and squaring
                        let wide_m = vec_of(&mut r, k * k, F + 2);
                        emit(out, "matrix_exp_wide", &[g(&wide_m), format!("#{k}")], exp_decided(&wide_m, &mut exp_tally));
                        // the square root and logarithm of a positive definite matrix B B^T + I
                        let b = FixedMatrix::from_slice(k, k, &vec_of(&mut r, k * k, F + 1));
                        let spd = &(&b * &b.transpose()) + &FixedMatrix::identity(k);
                        let sin = [g(&mat_out(&spd)), format!("#{k}")];
                        emit(out, "matrix_sqrt_spd", &sin, { let _ = g_math::fixed_point::imperative::verify_hook::take_exact(); let rr = matrix_sqrt(&spd).map(|m| mat_out(&m)); let st = g_math::fixed_point::imperative::verify_hook::take_exact(); if st.contains(&-1) || st.contains(&-3) { sqrt_tally[2] += 1; "err:Undecided".to_string() } else { if st.contains(&0) { sqrt_tally[0] += 1 } else { sqrt_tally[1] += 1 } res(rr) } });
                        emit(out, "matrix_log_spd", &sin, { let _ = g_math::fixed_point::imperative::verify_hook::take_exact(); let rr = matrix_log(&spd).map(|m| mat_out(&m)); let st = g_math::fixed_point::imperative::verify_hook::take_exact(); if st.contains(&-1) || st.contains(&-3) { log_tally[2] += 1; "err:Undecided".to_string() } else { if st.contains(&0) { log_tally[0] += 1 } else { log_tally[1] += 1 } res(rr) } });
                    }
                    if int_bits >= 2 {
                        let nm = FixedMatrix::from_slice(k, k, &near_one);
                        let nin = [g(&near_one), format!("#{k}")];
                        emit(out, "matrix_log", &nin, { let _ = g_math::fixed_point::imperative::verify_hook::take_exact(); let rr = matrix_log(&nm).map(|m| mat_out(&m)); let st = g_math::fixed_point::imperative::verify_hook::take_exact(); if st.contains(&-1) || st.contains(&-3) { log_tally[2] += 1; "err:Undecided".to_string() } else { if st.contains(&0) { log_tally[0] += 1 } else { log_tally[1] += 1 } res(rr) } });
                        emit(out, "matrix_sqrt", &nin, { let _ = g_math::fixed_point::imperative::verify_hook::take_exact(); let rr = matrix_sqrt(&nm).map(|m| mat_out(&m)); let st = g_math::fixed_point::imperative::verify_hook::take_exact(); if st.contains(&-1) || st.contains(&-3) { sqrt_tally[2] += 1; "err:Undecided".to_string() } else { if st.contains(&0) { sqrt_tally[0] += 1 } else { sqrt_tally[1] += 1 } res(rr) } });
                        let pw = X::from_raw(bounded::<S>(&mut r, unit));
                        emit(out, "matrix_pow", &[nin[0].clone(), nin[1].clone(), w(pw)], { let _ = g_math::fixed_point::imperative::verify_hook::take_exact(); let rr = matrix_pow(&nm, pw).map(|m| mat_out(&m)); let st = g_math::fixed_point::imperative::verify_hook::take_exact(); if st.contains(&-1) || st.contains(&-3) { log_tally[2] += 1; "err:Undecided".to_string() } else { if st.contains(&0) { log_tally[0] += 1 } else { log_tally[1] += 1 } res(rr) } });
                    }

                    // Moebius maps of the line and the cross ratio
                    let c4 = vec_of(&mut r, 4, small);
                    let (mo, x1) = (Moebius::new(c4[0], c4[1], c4[2], c4[3]), X::from_raw(bounded::<S>(&mut r, small)));
                    emit(out, "moebius_apply", &[g(&c4), w(x1)], res(mo.apply(x1).map(|v| vec![v])));
                    emit(out, "moebius_determinant", &[g(&c4)], caught(move || vec![mo.determinant()]));
                    let e4 = vec_of(&mut r, 4, unit);
                    let other = Moebius::new(e4[0], e4[1], e4[2], e4[3]);
                    let c4s = vec_of(&mut r, 4, unit);
                    let ms = Moebius::new(c4s[0], c4s[1], c4s[2], c4s[3]);
                    emit(out, "moebius_compose", &[g(&c4s), g(&e4)], caught(move || { let c = ms.compose(&other); vec![c.a, c.b, c.c, c.d] }));
                    let p4 = vec_of(&mut r, 4, small);
                    emit(out, "cross_ratio_1d", &[g(&p4)], res(cross_ratio_1d(p4[0], p4[1], p4[2], p4[3]).map(|v| vec![v])));
                    // projective maps in affine dimension 2 or 3: all rational
                    let d = 2 + r.below(2) as usize;
                    let fv = |v: &[X]| FixedVector::from_slice(v);
                    let hv = vec_of(&mut r, d + 1, unit);
                    emit(out, "from_homogeneous", &[g(&hv)], res(from_homogeneous(&fv(&hv)).map(|v| v.as_slice().to_vec())));
                    let (h1, h2) = (vec_of(&mut r, (d + 1) * (d + 1), unit), vec_of(&mut r, (d + 1) * (d + 1), unit));
                    let (m1, m2) = (FixedMatrix::from_slice(d + 1, d + 1, &h1), FixedMatrix::from_slice(d + 1, d + 1, &h2));
                    let pt = vec_of(&mut r, d, unit);
                    emit(out, "projective_transform", &[g(&h1), g(&pt)], res(projective_transform(&m1, &fv(&pt)).map(|v| v.as_slice().to_vec())));
                    { let (m, h) = (m1.clone(), fv(&hv)); emit(out, "projective_transform_homogeneous", &[g(&h1), g(&hv)], caught(move || projective_transform_homogeneous(&m, &h).as_slice().to_vec())); }
                    { let (a, b) = (m1.clone(), m2.clone()); emit(out, "compose_projective", &[g(&h1), g(&h2)], caught(move || mat_out(&compose_projective(&a, &b)))); }
                    let pts: Vec<Vec<X>> = (0..4).map(|_| vec_of(&mut r, d, unit)).collect();
                    emit(out, "cross_ratio", &[g(&pts[0]), g(&pts[1]), g(&pts[2]), g(&pts[3])], res(cross_ratio(&fv(&pts[0]), &fv(&pts[1]), &fv(&pts[2]), &fv(&pts[3])).map(|v| vec![v])));
                    emit(out, "stereo_project", &[g(&hv)], res(stereo_project(&fv(&hv)).map(|v| v.as_slice().to_vec())));
                    { let x = fv(&pt); emit(out, "stereo_unproject", &[g(&pt)], caught(move || stereo_unproject(&x).as_slice().to_vec())); }
                    // a vector bundle with constant connection coefficients A^a_{bi}
                    // (base dimension n, fiber dimension k): all polynomial
                    let (bn, bk) = (1 + r.below(3) as usize, 1 + r.below(3) as usize);
                    let coeffs = vec_of(&mut r, bk * bk * bn, unit);
                    let dims = [format!("#{bn}"), format!("#{bk}")];
                    let bundle = || VectorBundle::with_connection(bn, bk, coeffs.clone());
                    let (total, tangent) = (vec_of(&mut r, bn + bk, unit), vec_of(&mut r, bn, unit));
                    emit(out, "bundle_horizontal_lift", &[g(&coeffs), g(&total), g(&tangent), dims[0].clone(), dims[1].clone()], res(bundle().horizontal_lift(&fv(&total), &fv(&tangent)).map(|v| v.as_slice().to_vec())));
                    let steps = 2 + r.below(3) as usize;
                    let path: Vec<Vec<X>> = (0..steps).map(|_| vec_of(&mut r, bn, unit)).collect();
                    let fiber0 = vec_of(&mut r, bk, unit);
                    let flat_path: Vec<X> = path.iter().flatten().cloned().collect();
                    emit(out, "bundle_transport", &[g(&coeffs), g(&flat_path), g(&fiber0), dims[0].clone(), dims[1].clone()], res(bundle().parallel_transport_along(&path.iter().map(|p| fv(p)).collect::<Vec<_>>(), &fv(&fiber0)).map(|v| v.as_slice().to_vec())));
                    emit(out, "bundle_curvature", &[g(&coeffs), dims[0].clone(), dims[1].clone()], res(vector_bundle_curvature(&bundle(), &fv(&tangent)).map(|t| t.data().to_vec())));
                    // positive definite systems B B^T + I and least squares (m rows, n unknowns)
                    if int_bits >= 4 {
                        let pn = 1 + r.below(4) as usize;
                        let bm = FixedMatrix::from_slice(pn, pn, &vec_of(&mut r, pn * pn, unit));
                        let spd_m = &(&bm * &bm.transpose()) + &FixedMatrix::identity(pn);
                        let (sv, rhs) = (mat_out(&spd_m), vec_of(&mut r, pn, unit));
                        emit(out, "inverse_spd", &[g(&sv), format!("#{pn}")], res(derived::inverse_spd(&spd_m).map(|i| mat_out(&i))));
                        emit(out, "solve_spd", &[g(&sv), format!("#{pn}"), g(&rhs)], res(derived::solve_spd(&spd_m, &fv(&rhs)).map(|x| x.as_slice().to_vec())));
                        let (ln, extra) = (1 + r.below(3) as usize, r.below(3) as usize);
                        let lm = ln + extra;
                        let (la, lb) = (vec_of(&mut r, lm * ln, unit), vec_of(&mut r, lm, unit));
                        emit(out, "least_squares", &[g(&la), g(&lb), format!("#{lm}"), format!("#{ln}")], res(derived::least_squares(&FixedMatrix::from_slice(lm, ln, &la), &fv(&lb)).map(|x| x.as_slice().to_vec())));
                    }
                    // canonical matrix expressions, each a chain evaluated as a whole:
                    //   chain_inverse   (A B + I)^-1
                    //   chain_rational  (A + B) C - A^T        (c: the scalar s in s C)
                    //   chain_exp       exp(A) B
                    //   chain_log       log(I + A / 4) + B
                    if int_bits >= 4 {
                        let cn = 1 + r.below(3) as usize;
                        let (ca, cb, cc) = (vec_of(&mut r, cn * cn, unit.saturating_sub(1).max(1)), vec_of(&mut r, cn * cn, unit), vec_of(&mut r, cn * cn, unit));
                        let lit = |v: &[X]| LazyMatrixExpr::from(FixedMatrix::from_slice(cn, cn, v));
                        let cd = format!("#{cn}");
                        let chain = |e: LazyMatrixExpr<X>| res(evaluate_matrix(&e).map(|m| mat_out(&m)));
                        emit(out, "chain_inverse", &[g(&ca), g(&cb), cd.clone()], chain((lit(&ca) * lit(&cb) + LazyMatrixExpr::identity(cn)).inverse()));
                        let sc = X::from_raw(bounded::<S>(&mut r, unit));
                        emit(out, "chain_rational", &[g(&ca), g(&cb), g(&cc), w(sc), cd.clone()], chain((lit(&ca) + lit(&cb)) * lit(&cc).scale(sc) - lit(&ca).transpose()));
                        emit(out, "chain_exp", &[g(&ca), g(&cb), cd.clone()], chain(lit(&ca).exp() * lit(&cb)));
                        let near: Vec<X> = (0..cn * cn).map(|i| { let q = X::from_raw(ca[i].raw().shr_bits(2)); if i / cn == i % cn { q + X::one() } else { q } }).collect();
                        emit(out, "chain_log", &[g(&near), g(&cb), cd.clone()], chain(lit(&near).log() + lit(&cb)));
                    }
                    // the pseudoinverse of a well-conditioned full-rank matrix (the
                    // identity pattern plus a quarter of a small matrix: its singular
                    // values are near one, far above any threshold), and LU refinement
                    if int_bits >= 4 {
                        let (pm, pn) = (1 + r.below(4) as usize, 1 + r.below(4) as usize);
                        let ps = vec_of(&mut r, pm * pn, unit);
                        let pa: Vec<X> = (0..pm * pn).map(|i| { let q = X::from_raw(ps[i].raw().shr_bits(2)); if i / pn == i % pn { q + X::one() } else { q } }).collect();
                        // from six fraction bits: below that the default threshold (a few
                        // units) is above singular values near one and the result is the
                        // truncated one by definition
                        if F >= 6 { emit(out, "pseudoinverse", &[g(&pa), format!("#{pm}"), format!("#{pn}")], res(derived::pseudoinverse(&FixedMatrix::from_slice(pm, pn, &pa)).map(|m| mat_out(&m)))); }
                        // with an explicit threshold of one unit every singular value near one is kept
                        if F >= 6 { emit(out, "pseudoinverse", &[g(&pa), format!("#{pm}"), format!("#{pn}")], res(derived::pseudoinverse_with_threshold(&FixedMatrix::from_slice(pm, pn, &pa), X::from_raw(X::one().raw().shr_bits(F))).map(|m| mat_out(&m)))); }
                        let rn = 1 + r.below(4) as usize;
                        let rs = vec_of(&mut r, rn * rn, unit);
                        let ra: Vec<X> = (0..rn * rn).map(|i| { let q = X::from_raw(rs[i].raw().shr_bits(2)); if i / rn == i % rn { q + X::one() } else { q } }).collect();
                        let (rm, rb) = (FixedMatrix::from_slice(rn, rn, &ra), vec_of(&mut r, rn, unit));
                        emit(out, "lu_refine", &[g(&ra), format!("#{rn}"), g(&rb)], res(g_math::fixed_point::imperative::decompose::lu_decompose(&rm).and_then(|lu| { let x0 = lu.solve(&fv(&rb))?; lu.refine(&rm, &fv(&rb), &x0) }).map(|x| x.as_slice().to_vec())));
                    }
                    // tensors of rank 1 and 2, the outer and Kronecker products: exact
                    // sums and products, each entry rounded once
                    let (tr_, tc_, tk_) = (1 + r.below(3) as usize, 1 + r.below(3) as usize, 1 + r.below(3) as usize);
                    let (ta, tb) = (vec_of(&mut r, tr_ * tc_, unit), vec_of(&mut r, tc_ * tk_, unit));
                    let td = [format!("#{tr_}"), format!("#{tc_}"), format!("#{tk_}")];
                    { let (a, b) = (Tensor::from_data(&[tr_, tc_], &ta), Tensor::from_data(&[tc_, tk_], &tb));
                      emit(out, "tensor_contract", &[g(&ta), g(&tb), td[0].clone(), td[1].clone(), td[2].clone()], caught(move || tensor::contract(&a, &b, &[(1, 0)]).data().to_vec())); }
                    { let (a, b) = (Tensor::from_data(&[tr_, tc_], &ta), Tensor::from_data(&[tc_, tk_], &tb));
                      emit(out, "tensor_outer", &[g(&ta), g(&tb)], caught(move || tensor::outer(&a, &b).data().to_vec())); }
                    { let a = Tensor::from_data(&[tr_, tc_], &ta);
                      emit(out, "tensor_transpose", &[g(&ta), td[0].clone(), td[1].clone()], caught(move || tensor::transpose(&a, &[1, 0]).data().to_vec())); }
                    let tsq = vec_of(&mut r, tc_ * tc_, unit);
                    { let a = Tensor::from_data(&[tc_, tc_], &tsq);
                      emit(out, "tensor_trace", &[g(&tsq), td[1].clone()], caught(move || tensor::trace(&a, 0, 1).data().to_vec())); }
                    { let a = Tensor::from_data(&[tc_, tc_], &tsq);
                      emit(out, "tensor_antisymmetrize", &[g(&tsq), td[1].clone()], caught(move || tensor::antisymmetrize(&a, &[0, 1]).data().to_vec())); }
                    { let a = Tensor::from_data(&[tc_, tc_], &tsq);
                      emit(out, "tensor_symmetrize", &[g(&tsq), td[1].clone()], caught(move || tensor::symmetrize(&a, &[0, 1]).data().to_vec())); }
                    { let (a, b) = (fv(&ta), fv(&tb)); emit(out, "outer_product", &[g(&ta), g(&tb)], caught(move || mat_out(&a.outer_product(&b)))); }
                    { let (a, b) = (FixedMatrix::from_slice(tr_, tc_, &ta), FixedMatrix::from_slice(tc_, tk_, &tb));
                      emit(out, "kronecker", &[g(&ta), g(&tb), td[0].clone(), td[1].clone(), td[2].clone()], caught(move || mat_out(&a.kronecker(&b)))); }
                    // integers and magnitudes: exact
                    let k = (r.next() as i32) >> (r.below(31) as u32);
                    emit(out, "from_int", &[format!("#{k}")], res(X::try_from_int(k).map(|v| vec![v])));
                    let xa = X::from_raw(bounded::<S>(&mut r, <S as WideInt>::BITS - 1));
                    emit(out, "abs", &[w(xa)], caught(move || vec![xa.abs()]));
                    // complex Moebius maps: coefficients (re, im) of a, b, c, d
                    let (k8, e8, z) = (vec_of(&mut r, 8, unit), vec_of(&mut r, 8, unit), vec_of(&mut r, 2, small));
                    let mc = |c: &[X]| MoebiusComplex::new((c[0], c[1]), (c[2], c[3]), (c[4], c[5]), (c[6], c[7]));
                    emit(out, "moebius_complex_apply", &[g(&k8), g(&z)], res(mc(&k8).apply((z[0], z[1])).map(|v| vec![v.0, v.1])));
                    { let (a, b) = (mc(&k8), mc(&e8)); emit(out, "moebius_complex_compose", &[g(&k8), g(&e8)], caught(move || { let c = a.compose(&b); vec![c.a.0, c.a.1, c.b.0, c.b.1, c.c.0, c.c.1, c.d.0, c.d.1] })); }
                }
                eprintln!("matrix_log+pow at {} bits, F = {}: {} compute tier, {} higher precision, {} undecided", <S as WideInt>::BITS, F, log_tally[0], log_tally[1], log_tally[2]);
                eprintln!("matrix_sqrt at {} bits, F = {}: {} compute tier, {} higher precision, {} undecided", <S as WideInt>::BITS, F, sqrt_tally[0], sqrt_tally[1], sqrt_tally[2]);
                eprintln!("matrix_exp at {} bits, F = {}: {} compute tier, {} higher precision, {} undecided", <S as WideInt>::BITS, F, exp_tally[0], exp_tally[1], exp_tally[2]);
            }
        }
    };
}

suite!(q30_2, i32, 2);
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
        eprintln!("usage: surface_samples <seed> <cases per function and format>");
        std::process::exit(2);
    }
    let seed: u64 = args[1].parse().expect("seed");
    let cases: usize = args[2].parse().expect("cases");
    std::panic::set_hook(Box::new(|_| {}));
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    q30_2::run(&mut out, seed, cases);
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
