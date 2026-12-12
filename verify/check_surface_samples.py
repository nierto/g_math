#!/usr/bin/env python3
"""Measure the linear-algebra, vector, gate and projective functions against
their exact values.

    python3 verify/check_surface_samples.py <dump.tsv> [jobs]

Reads the dump of verify/src/bin/surface_samples.rs. The exact value of each
call is recomputed here: exact rationals (`fractions.Fraction`) for
everything rational (cross product, norms 1 and inf, trace, determinant,
inverse, solve, the 1-norm condition number, Moebius maps, the cross ratio),
an integer square root for the Frobenius norm, mpmath for entropy,
`x * sigmoid(g)` and the normalised vector.

Per function, `BOUND` is the largest distance from the correctly rounded
value the gate accepts, in storage units: 0 = every output is the nearest
value (ties toward +infinity), k = within k units, None = measured and
reported only. An error or a panic is accepted only where the exact result
does not exist or does not fit the format; `REFUSAL_OK` names the functions
that may also refuse an ill-conditioned input.

Integers, rationals and mpmath only.
"""
import sys
from fractions import Fraction
from math import isqrt
from multiprocessing import Pool

import mpmath
from mpmath import mp, mpf

BOUND = {
    "cross": 0, "norm_1": 0, "norm_inf": 0, "trace": 0, "frobenius_norm": 0,
    "moebius_determinant": 0, "moebius_compose": 0, "moebius_apply": 0, "cross_ratio_1d": 0,
    "from_homogeneous": 0, "projective_transform": 0, "projective_transform_homogeneous": 0,
    "compose_projective": 0, "cross_ratio": 0, "stereo_project": 0, "stereo_unproject": 0,
    "moebius_complex_apply": 0, "moebius_complex_compose": 0,
    "bundle_horizontal_lift": 0, "bundle_curvature": 0, "bundle_transport": 0,
    "tensor_contract": 0, "tensor_outer": 0, "tensor_transpose": 0, "tensor_trace": 0,
    "tensor_antisymmetrize": 0, "tensor_symmetrize": 0, "outer_product": 0, "kronecker": 0,
    "from_int": 0, "abs": 0, "inverse_spd": 0, "solve_spd": 0, "least_squares": 0,
    "chain_inverse": 0, "chain_rational": 0, "chain_exp": 0, "chain_log": 0,
    "pseudoinverse": 0, "lu_refine": 0,
    "sigmoid_mul": 0, "entropy": 0, "normalized": 0,
    "condition_number_1": 0, "determinant": 0, "inverse": 0, "solve": 0,
    "matrix_exp": 0, "matrix_log": 0, "matrix_sqrt": 0, "matrix_pow": 0,
    "matrix_exp_wide": 0, "matrix_sqrt_spd": 0, "matrix_log_spd": 0,
}
# may return an error although the exact value exists and fits
REFUSAL_OK = set()


def twos(text):
    v = int(text, 16)
    bits = 4 * len(text)
    return v - (1 << bits) if v >> (bits - 1) else v


def words(group):
    return [] if group == "-" else [twos(t) for t in group.split(" ")]


def nearest(q):
    """floor(q + 1/2) for a Fraction."""
    return (2 * q.numerator + q.denominator) // (2 * q.denominator)


def solve_exact(a, b):
    """Gauss-Jordan on Fractions: x with a x = b (b a list of columns), or None."""
    n = len(a)
    m = [row[:] + [col[i] for col in b] for i, row in enumerate(a)]
    for c in range(n):
        p = next((r for r in range(c, n) if m[r][c] != 0), None)
        if p is None:
            return None
        m[c], m[p] = m[p], m[c]
        inv = 1 / m[c][c]
        m[c] = [v * inv for v in m[c]]
        for r in range(n):
            if r != c and m[r][c] != 0:
                k = m[r][c]
                m[r] = [v - k * w for v, w in zip(m[r], m[c])]
    return [[m[i][n + j] for i in range(n)] for j in range(len(b))]


def det_exact(a):
    n = len(a)
    m = [row[:] for row in a]
    det = Fraction(1)
    for c in range(n):
        p = next((r for r in range(c, n) if m[r][c] != 0), None)
        if p is None:
            return Fraction(0)
        if p != c:
            m[c], m[p] = m[p], m[c]
            det = -det
        det *= m[c][c]
        for r in range(c + 1, n):
            k = m[r][c] / m[c][c]
            m[r] = [v - k * w for v, w in zip(m[r], m[c])]
    return det


def eigen(a, d):
    """Eigenvalues and, where mpmath's QR iteration converges, eigenvectors.
    It does not always (a 7 x 7 matrix of quarter-integers took 605 steps and
    gave up); the eigenvalues then come from the characteristic polynomial
    (Faddeev-LeVerrier, exact in the working precision's rationals) and there
    are no eigenvectors."""
    try:
        return mpmath.eig(a)
    except Exception:
        # c_k = -(1 / k) tr(A M_k), M_{k+1} = A M_k + c_k I
        m, coeffs = mpmath.eye(d), [mpf(1)]
        for k in range(1, d + 1):
            am = a * m
            c = -sum(am[i, i] for i in range(d)) / k
            coeffs.append(c)
            m = am + c * mpmath.eye(d)
        return mpmath.polyroots(coeffs, maxsteps=2000, extraprec=4 * mp.prec), None


def complex_q(re, im):
    return (re, im)


def cmul(x, y):
    return (x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0])


def cadd(x, y):
    return (x[0] + y[0], x[1] + y[1])


def exact(name, groups, bits, f):
    """-> list of exact values in storage units (Fraction or mpf), or None when
    the value does not exist."""
    one = 1 << f
    fr = lambda raws: [Fraction(r, one) for r in raws]
    if name == "cross":
        a, b = fr(words(groups[0])), fr(words(groups[1]))
        return [(a[1] * b[2] - a[2] * b[1]) * one, (a[2] * b[0] - a[0] * b[2]) * one, (a[0] * b[1] - a[1] * b[0]) * one]
    if name in ("frobenius_norm", "norm_1", "norm_inf", "trace", "determinant", "inverse", "condition_number_1", "solve"):
        raw, d = words(groups[0]), int(groups[1][1:])
        a = [fr(raw[i * d:(i + 1) * d]) for i in range(d)]
        if name == "frobenius_norm":
            n = sum(r * r for r in raw)
            r = isqrt(n)
            return [Fraction(r + 1 if n > r * r + r else r) if n != r * r else Fraction(r)] if False else [("sqrt", n)]
        if name == "norm_1":
            return [max(sum(abs(a[i][j]) for i in range(d)) for j in range(d)) * one]
        if name == "norm_inf":
            return [max(sum(abs(v) for v in row) for row in a) * one]
        if name == "trace":
            return [sum(a[i][i] for i in range(d)) * one]
        if name == "determinant":
            return [det_exact(a) * one]
        eye = [[Fraction(int(i == j)) for i in range(d)] for j in range(d)]
        if name == "solve":
            x = solve_exact(a, [fr(words(groups[2]))])
            return None if x is None else [v * one for v in x[0]]
        inv_cols = solve_exact(a, eye)
        if inv_cols is None:
            return None
        if name == "inverse":
            return [inv_cols[j][i] * one for i in range(d) for j in range(d)]
        n1 = lambda cols: max(sum(abs(v) for v in col) for col in cols)
        return [n1([[a[i][j] for i in range(d)] for j in range(d)]) * n1(inv_cols) * one]
    if name in ("from_homogeneous", "stereo_project"):
        h = fr(words(groups[0]))
        if name == "from_homogeneous":
            return None if h[-1] == 0 else [v / h[-1] * one for v in h[:-1]]
        den = 1 - h[-1]
        return None if den == 0 else [v / den * one for v in h[:-1]]
    if name == "stereo_unproject":
        x = fr(words(groups[0]))
        sq = sum((v * v for v in x), Fraction(0))
        return [2 * v / (1 + sq) * one for v in x] + [(sq - 1) / (sq + 1) * one]
    if name in ("projective_transform", "projective_transform_homogeneous", "compose_projective"):
        h = fr(words(groups[0]))
        d1 = int(round(len(h) ** 0.5))
        row = lambda i, v: sum((h[i * d1 + j] * v[j] for j in range(d1)), Fraction(0))
        v = fr(words(groups[1]))
        if name == "projective_transform":
            v = v + [Fraction(1)]
            wv = row(d1 - 1, v)
            return None if wv == 0 else [row(i, v) / wv * one for i in range(d1 - 1)]
        if name == "projective_transform_homogeneous":
            return [row(i, v) * one for i in range(d1)]
        return [sum((h[i * d1 + t] * v[t * d1 + j] for t in range(d1)), Fraction(0)) * one for i in range(d1) for j in range(d1)]
    if name in ("chain_inverse", "chain_rational"):
        n = int(groups[-1][1:])
        mat = lambda g: [[x for x in fr(words(g))[i * n:(i + 1) * n]] for i in range(n)]
        mul = lambda x, y: [[sum((x[i][t] * y[t][j] for t in range(n)), Fraction(0)) for j in range(n)] for i in range(n)]
        a, b = mat(groups[0]), mat(groups[1])
        if name == "chain_inverse":
            m = mul(a, b)
            for i in range(n):
                m[i][i] += 1
            cols = solve_exact(m, [[Fraction(int(i == j)) for i in range(n)] for j in range(n)])
            return None if cols is None else [cols[j][i] * one for i in range(n) for j in range(n)]
        c, sc = mat(groups[2]), Fraction(twos(groups[3]), one)
        p = mul([[a[i][j] + b[i][j] for j in range(n)] for i in range(n)], [[sc * v for v in row] for row in c])
        return [(p[i][j] - a[j][i]) * one for i in range(n) for j in range(n)]
    if name == "lu_refine":
        a, n = fr(words(groups[0])), int(groups[1][1:])
        x = solve_exact([[a[i * n + j] for j in range(n)] for i in range(n)], [fr(words(groups[2]))])
        return None if x is None else [v * one for v in x[0]]
    if name == "pseudoinverse":
        a, m_, n = fr(words(groups[0])), int(groups[1][1:]), int(groups[2][1:])
        at = [[a[i * n + j] for i in range(m_)] for j in range(n)]          # n x m
        if m_ >= n:
            gram = [[sum((at[i][t] * at[j][t] for t in range(m_)), Fraction(0)) for j in range(n)] for i in range(n)]
            cols = solve_exact(gram, [[at[i][c] for i in range(n)] for c in range(m_)])   # columns of (A^T A)^-1 A^T
            return None if cols is None else [cols[c][i] * one for i in range(n) for c in range(m_)]
        ar = [[a[i * n + j] for j in range(n)] for i in range(m_)]
        gram = [[sum((ar[i][t] * ar[j][t] for t in range(n)), Fraction(0)) for j in range(m_)] for i in range(m_)]
        cols = solve_exact(gram, [[ar[i][c] for i in range(m_)] for c in range(n)])      # columns of (A A^T)^-1 A: m x n
        return None if cols is None else [cols[i][c] * one for i in range(n) for c in range(m_)]
    if name in ("inverse_spd", "solve_spd"):
        a, n = fr(words(groups[0])), int(groups[1][1:])
        rows = [[a[i * n + j] for j in range(n)] for i in range(n)]
        if name == "solve_spd":
            x = solve_exact(rows, [fr(words(groups[2]))])
            return None if x is None else [v * one for v in x[0]]
        cols = solve_exact(rows, [[Fraction(int(i == j)) for i in range(n)] for j in range(n)])
        return None if cols is None else [cols[j][i] * one for i in range(n) for j in range(n)]
    if name == "least_squares":
        a, b, m_, n = fr(words(groups[0])), fr(words(groups[1])), int(groups[2][1:]), int(groups[3][1:])
        normal = [[sum((a[t * n + i] * a[t * n + j] for t in range(m_)), Fraction(0)) for j in range(n)] for i in range(n)]
        rhs = [sum((a[t * n + i] * b[t] for t in range(m_)), Fraction(0)) for i in range(n)]
        x = solve_exact(normal, [rhs])
        return None if x is None else [v * one for v in x[0]]
    if name == "from_int":
        return [Fraction(int(groups[0][1:])) * one]
    if name == "abs":
        return [abs(Fraction(twos(groups[0]), one)) * one]
    if name.startswith("tensor_") or name in ("outer_product", "kronecker"):
        a = fr(words(groups[0]))
        if name in ("tensor_outer", "outer_product"):
            b = fr(words(groups[1]))
            return [x * y * one for x in a for y in b]
        if name == "tensor_transpose":
            rr, cc = int(groups[1][1:]), int(groups[2][1:])
            return [a[i * cc + j] * one for j in range(cc) for i in range(rr)]
        if name in ("tensor_trace", "tensor_antisymmetrize", "tensor_symmetrize"):
            n = int(groups[1][1:])
            if name == "tensor_trace":
                return [sum((a[i * n + i] for i in range(n)), Fraction(0)) * one]
            sign = -1 if name == "tensor_antisymmetrize" else 1
            return [(a[i * n + j] + sign * a[j * n + i]) / 2 * one for i in range(n) for j in range(n)]
        b = fr(words(groups[1]))
        rr, cc, kk = int(groups[2][1:]), int(groups[3][1:]), int(groups[4][1:])
        if name == "tensor_contract":
            return [sum((a[i * cc + t] * b[t * kk + j] for t in range(cc)), Fraction(0)) * one for i in range(rr) for j in range(kk)]
        # kronecker: (rr x cc) (x) (cc x kk)
        return [a[(r // cc) * cc + (c // kk)] * b[(r % cc) * kk + (c % kk)] * one for r in range(rr * cc) for c in range(cc * kk)]
    if name.startswith("bundle_"):
        # A^a_{bi} at [a k n + b n + i]; base dimension n, fiber dimension k
        n, k = int(groups[-2][1:]), int(groups[-1][1:])
        coeff = fr(words(groups[0]))
        aa = lambda a, b, i: coeff[a * k * n + b * n + i]
        if name == "bundle_curvature":
            # F^a_{bij} = A^a_{ci} A^c_{bj} - A^a_{cj} A^c_{bi}, row-major over [a, b, i, j]
            return [sum((aa(a, c, i) * aa(c, b, j) - aa(a, c, j) * aa(c, b, i) for c in range(k)), Fraction(0)) * one
                    for a in range(k) for b in range(k) for i in range(n) for j in range(n)]
        if name == "bundle_horizontal_lift":
            total, v = fr(words(groups[1])), fr(words(groups[2]))
            fiber = total[n:]
            return [x * one for x in v] + [-sum((aa(a, b, i) * fiber[b] * v[i] for b in range(k) for i in range(n)), Fraction(0)) * one for a in range(k)]
        # the discrete transport xi <- xi - A xi dx along the path, exactly
        path, xi = fr(words(groups[1])), fr(words(groups[2]))
        for step in range(len(path) // n - 1):
            dx = [path[(step + 1) * n + i] - path[step * n + i] for i in range(n)]
            xi = [xi[a] - sum((aa(a, b, i) * dx[i] * xi[b] for b in range(k) for i in range(n)), Fraction(0)) for a in range(k)]
        return [x * one for x in xi]
    if name == "cross_ratio":
        a, b, c, d = (fr(words(g)) for g in groups[:4])
        direction = [y - x for x, y in zip(a, b)]
        t = lambda p: sum(((y - x) * e for x, y, e in zip(a, p, direction)), Fraction(0))
        tb, tc, td = t(b), t(c), t(d)
        den = (-td) * (tb - tc)
        return None if tb == 0 or den == 0 else [(-tc) * (tb - td) / den * one]
    if name.startswith("moebius_complex"):
        k = fr(words(groups[0]))
        cx = lambda v, i: complex_q(v[2 * i], v[2 * i + 1])
        a, b, c, d = (cx(k, i) for i in range(4))
        if name == "moebius_complex_apply":
            z = cx(fr(words(groups[1])), 0)
            num, den = cadd(cmul(a, z), b), cadd(cmul(c, z), d)
            n2 = den[0] * den[0] + den[1] * den[1]
            if n2 == 0:
                return None
            return [(num[0] * den[0] + num[1] * den[1]) / n2 * one, (num[1] * den[0] - num[0] * den[1]) / n2 * one]
        e = fr(words(groups[1]))
        a2, b2, c2, d2 = (cx(e, i) for i in range(4))
        out = [cadd(cmul(a, a2), cmul(b, c2)), cadd(cmul(a, b2), cmul(b, d2)), cadd(cmul(c, a2), cmul(d, c2)), cadd(cmul(c, b2), cmul(d, d2))]
        return [v * one for pair in out for v in pair]
    if name.startswith("moebius") or name == "cross_ratio_1d":
        c = fr(words(groups[0]))
        if name == "moebius_determinant":
            return [(c[0] * c[3] - c[1] * c[2]) * one]
        if name == "moebius_apply":
            x = Fraction(twos(groups[1]), one)
            den = c[2] * x + c[3]
            return None if den == 0 else [(c[0] * x + c[1]) / den * one]
        if name == "moebius_compose":
            e = fr(words(groups[1]))
            return [(c[0] * e[0] + c[1] * e[2]) * one, (c[0] * e[1] + c[1] * e[3]) * one,
                    (c[2] * e[0] + c[3] * e[2]) * one, (c[2] * e[1] + c[3] * e[3]) * one]
        den = (c[0] - c[3]) * (c[1] - c[2])
        return None if den == 0 else [(c[0] - c[2]) * (c[1] - c[3]) / den * one]

    mp.prec = 3 * bits + 4 * f + 400
    real = lambda r: mpmath.ldexp(mpf(r), -f)
    if name in ("chain_exp", "chain_log"):
        d = int(groups[-1][1:])
        mk = lambda g: mpmath.matrix(d, d, ) if False else mpmath.matrix([[real(v) for v in words(g)[i * d:(i + 1) * d]] for i in range(d)])
        a, b = mk(groups[0]), mk(groups[1])
        if name == "chain_exp":
            out = mpmath.expm(a) * b
        else:
            lg = mpmath.logm(a)
            if mpmath.norm(mpmath.expm(lg) - a, 1) > mpmath.ldexp(1, -(mp.prec // 2)) or any(abs(mpmath.im(e)) >= mpmath.pi for e in eigen(lg, d)[0]):
                raise ValueError("no checked principal logarithm for chain_log")
            out = lg + b
        return [mpmath.ldexp(mpmath.re(out[i, j]), f) for i in range(d) for j in range(d)]
    if name.startswith("matrix_"):
        raw, d = words(groups[0]), int(groups[1][1:])
        a = mpmath.matrix(d, d)
        for i in range(d):
            for j in range(d):
                a[i, j] = real(raw[i * d + j])
        if name in ("matrix_exp", "matrix_exp_wide"):
            out = mpmath.expm(a)
        elif name == "matrix_pow" and twos(groups[2]) in (0, 1 << f, -(1 << f)):
            # the exponents 0, 1 and -1 need no logarithm and are defined for
            # every (invertible) matrix
            e = twos(groups[2])
            if e == -(1 << f) and mpmath.det(a) == 0:
                return None
            out = mpmath.eye(d) if e == 0 else a if e > 0 else mpmath.inverse(a)
        else:
            # The principal root and logarithm exist only off the closed negative
            # real axis: a matrix with a real eigenvalue <= 0 has none, and the
            # library must refuse it (mpmath returns a complex or non-principal
            # matrix there, whose real part is the function of nothing).
            vals, vecs = eigen(a, d)
            tiny = mpmath.ldexp(1, -(mp.prec // 3))
            if any(abs(mpmath.im(v)) <= tiny * (1 + abs(v)) and mpmath.re(v) <= tiny for v in vals):
                return None
            eye = mpmath.eye(d)
            near = lambda x, y: mpmath.norm(x - y, 1) < mpmath.ldexp(1 + mpmath.norm(y, 1), -(mp.prec // 2))
            def checked(candidate, back, branch):
                """A candidate accepted only if it maps back to `a` and lies on
                the principal branch; otherwise the eigendecomposition's."""
                if near(back(candidate), a) and all(branch(e) for e in eigen(candidate, d)[0]):
                    return candidate
                return None
            if name in ("matrix_sqrt", "matrix_sqrt_spd"):
                out = checked(mpmath.sqrtm(a), lambda x: x * x, lambda e: mpmath.re(e) > 0)
                if out is None and vecs is not None:
                    out = checked(vecs * mpmath.diag([mpmath.sqrt(v) for v in vals]) * mpmath.inverse(vecs), lambda x: x * x, lambda e: mpmath.re(e) > 0)
            else:
                inside = lambda e: abs(mpmath.im(e)) < mpmath.pi - tiny
                lg = checked(mpmath.logm(a), mpmath.expm, inside)
                if lg is None and vecs is not None:
                    lg = checked(vecs * mpmath.diag([mpmath.log(v) for v in vals]) * mpmath.inverse(vecs), mpmath.expm, inside)
                out = lg if lg is None or name in ("matrix_log", "matrix_log_spd") else mpmath.expm(real(twos(groups[2])) * lg)
            if out is None:
                raise ValueError(f"no checked principal value for {name}")
            _ = eye
        return [mpmath.ldexp(mpmath.re(out[i, j]), f) for i in range(d) for j in range(d)]
    if name == "entropy":
        ws = words(groups[0])
        if any(v < 0 for v in ws):
            return None
        return [mpmath.ldexp(-sum(real(v) * mpmath.log(real(v)) for v in ws if v > 0), f)]
    if name == "sigmoid_mul":
        x, gate = twos(groups[0]), real(twos(groups[1]))
        # x * sigmoid(g) = x / (1 + e^-g); for g far below zero that is x e^g
        if gate < -(bits + f + 64):
            return [mpf(x) * mpmath.exp(gate)]
        return [mpf(x) / (1 + mpmath.exp(-gate))]
    if name == "normalized":
        v = words(groups[0])
        length = mpmath.sqrt(sum(mpf(c) ** 2 for c in v))
        return [mpmath.ldexp(mpf(c) / length, f) for c in v]
    raise ValueError(name)


def check(line):
    """-> (key, verdict, detail, worst distance from the exact value, outputs, outputs not nearest, refusals)"""
    parts = line.rstrip("\n").split("\t")
    name, bits, f = parts[0], int(parts[1]), int(parts[2])
    groups, result = parts[3:-1], parts[-1]
    key = (name, bits, f)
    where = f"{name} W={bits} F={f} " + " | ".join(g[:100] for g in groups)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    want = exact(name, groups, bits, f)
    refused = result == "panic" or result.startswith("err:")
    if want is None:
        return key, ("ok" if refused else "wrong"), ("" if refused else f"{where}: a value where none exists: {result[:60]}"), 0, 0, 0, 0
    targets, exacts = [], []
    for v in want:
        if isinstance(v, tuple):                    # ("sqrt", n): nearest integer to sqrt(n), never a tie
            r = isqrt(v[1])
            targets.append(r + 1 if v[1] > r * r + r else r)
            exacts.append(mpmath.sqrt(mpf(v[1])))
        elif isinstance(v, Fraction):
            targets.append(nearest(v))
            exacts.append(v)
        else:
            t = v + mpf(1) / 2
            n = int(mpmath.floor(t))
            slack = mpmath.ldexp(abs(v) + 1, -(mp.prec - 32))
            targets.append(None if (t - n < slack or n + 1 - t < slack) else n)
            exacts.append(v)
    fits = all(t is None or lo <= t <= hi for t in targets)
    if refused:
        if not fits:
            return key, "ok", "", 0, 0, 0, 0
        if name in REFUSAL_OK:
            return key, "refused", "", 0, 0, 0, 1
        return key, "wrong", f"{where}: {result} where the value fits", 0, 0, 0, 0
    if not fits:
        return key, "wrong", f"{where}: a value where the result does not fit", 0, 0, 0, 0
    got = words(result)
    if len(got) != len(targets):
        return key, "wrong", f"{where}: {len(got)} outputs, expected {len(targets)}", 0, 0, 0, 0
    worst, off = mpf(0), 0
    for g, t, e in zip(got, targets, exacts):
        if t is not None and g != t:
            off += 1
        if isinstance(e, Fraction):
            # the difference exactly, then to a float: converting the value first
            # loses a wide word's low bits at the working precision (a Q256.256
            # result showed 10^15 units from an exact value it equalled)
            diff = abs(e - g)
            d = mpf(diff.numerator) / diff.denominator
        else:
            d = abs(e - g)
        worst = max(worst, d)
    return key, "ok", (f"{where}: got {result[:70]}, nearest {' '.join(format(t & ((1 << bits) - 1), 'x') for t in targets if t is not None)[:70]}" if off else ""), worst, len(got), off, 0


def main(path, jobs):
    mp.prec = 200
    tally, failures, examples = {}, [], {}
    with Pool(jobs) as pool:
        for key, verdict, detail, worst, outputs, off, refusals in pool.imap(check, open(path, encoding="utf-8"), chunksize=32):
            t = tally.setdefault(key, [0, 0, 0, mpf(0), 0])
            t[0] += 1
            t[1] += outputs
            t[2] += off
            t[3] = max(t[3], worst)
            t[4] += refusals
            if verdict == "wrong":
                failures.append(detail)
            elif off:
                examples.setdefault(key[0], detail)
    names = sorted({k[0] for k in tally})
    formats = sorted({(k[1], k[2]) for k in tally}, key=lambda bf: (bf[0], bf[1]))
    print("largest distance from the exact value, in storage units (0.5 is the limit of correct rounding)")
    print(f"{'function':<22}" + "".join(f"{'Q%d.%d' % (b - f, f):>10}" for b, f in formats) + "   outputs  not nearest  refused")
    exceeded = []
    for name in names:
        cells, outs, offs, worst_all, refs = [], 0, 0, mpf(0), 0
        for b, f in formats:
            t = tally.get((name, b, f))
            if t is None:
                cells.append(f"{'.':>10}")
                continue
            outs, offs, refs = outs + t[1], offs + t[2], refs + t[4]
            worst_all = max(worst_all, t[3])
            cells.append(f"{mpmath.nstr(t[3], 3):>10}")
        print(f"{name:<22}" + "".join(cells) + f"{outs:>10}{offs:>13}{refs:>9}")
        bound = BOUND.get(name)
        if bound == 0 and offs:
            exceeded.append(f"{name}: {offs} of {outs} output(s) not correctly rounded; {examples.get(name, '')}")
        elif bound and worst_all > bound + mpf(1) / 2:
            exceeded.append(f"{name}: {mpmath.nstr(worst_all, 4)} units from exact, bound {bound}")
    for line in failures[:20]:
        print("FAIL " + line, file=sys.stderr)
    for e in exceeded:
        print("BOUND " + e, file=sys.stderr)
    print(f"{sum(t[0] for t in tally.values())} calls, {len(failures)} wrong outcome(s), {len(exceeded)} function(s) over their bound")
    return 1 if failures or exceeded else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 1))
