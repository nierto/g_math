#!/usr/bin/env python3
"""Measure the closed-form maps of the sphere and the hyperboloid against
mpmath.

    python3 verify/check_geometry_samples.py <dump.tsv> [jobs]

Reads the dump of verify/src/bin/geometry_samples.rs. Each map is the formula
its documentation states, applied to the points as given (they are near the
manifold, not on it), recomputed here with exact rationals up to the first
transcendental step and mpmath after it:

  sphere    distance  atan2(sqrt(pp qq - c^2), c)
            log       theta w / |w|,  w = q - (c / pp) p        (0 for parallel or antipodal points)
            exp       cos(theta) p + sin(theta) v / theta,  theta = |v|
            transport v - (v.p + v.q) / (1 + p.q) (p + q)
  SO(3), points as rotation vectors
            exp       I + sin(t)/t K + (1 - cos(t))/t^2 K^2  (Rodrigues)
            log       up to 90 degrees t d / |d|, d = vee(R - R^T), t = atan2(|d|, tr R - 1);
                      beyond, the axis from the symmetric part of R
            exp_map   log(exp(a) exp(b));  log_map  log(exp(a)^T exp(b));  distance  |log_map|
            transport exp(log_map / 2) c
  SE(3), points as twists (omega, v)
            exp       [[R, V v], [0, 1]],  V = I + (1 - cos)/t^2 K + (t - sin)/t^3 K^2
            log       (omega, V^-1 t),  V^-1 = I - K/2 + (1 - (t/2)/tan(t/2))/t^2 K^2
            exp_map, log_map, distance as for SO(3)
  hyperboloid, <a, b> = -a0 b0 + sum a_i b_i, alpha = -<p, q>, PP = -<p, p>, QQ = -<q, q>
            distance  ln((alpha + sqrt(alpha^2 - PP QQ)) / sqrt(PP QQ))
            log       d w / |w|,  w = q - (alpha / PP) p
            exp       cosh(theta) p + sinh(theta) v / theta,  theta = sqrt(|<v, v>|)
            transport v + <v, u> (sinh(d) p + (cosh(d) - 1) u),  u = w / |w|

Every output must be the nearest value (ties toward +infinity). An error is
accepted only where the map is not defined (a zero vector, points not both
timelike on one sheet, the antipode for the transport) or a component does
not fit the format.

The `#stage` lines say which stage of the exact tree evaluation answered.
A call that no stage decided used the compute-tier fallback: such calls are
counted, and the run fails if any exists (`ALLOW_UNDECIDED` names exceptions).

Integers, rationals and mpmath only.
"""
import sys
from fractions import Fraction
from multiprocessing import Pool

import mpmath
from mpmath import mp, mpf

ALLOW_UNDECIDED = set()
# maps reported but not held to the nearest value (their class is "within 1 unit")
MEASURED_ONLY = ()


def twos(text):
    v = int(text, 16)
    bits = 4 * len(text)
    return v - (1 << bits) if v >> (bits - 1) else v


def vec(group, f):
    return [Fraction(twos(t), 1 << f) for t in group.split(" ")]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def mdot(a, b):
    return dot(a[1:], b[1:]) - a[0] * b[0]


def m(q):
    return mpf(q.numerator) / mpf(q.denominator)


def hat(v):
    return mpmath.matrix([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def coeffs(t2):
    """(theta, sin(theta)/theta, (1 - cos(theta))/theta^2) from theta^2 (a Fraction)."""
    if t2 == 0:
        return mpf(0), mpf(1), mpf(1) / 2
    th = mpmath.sqrt(m(t2))
    return th, mpmath.sin(th) / th, (1 - mpmath.cos(th)) / th ** 2


def rod_exp(w):
    """Rodrigues: I + sinc K + hc K^2 for a rotation vector (Fractions, or mpf values)."""
    if all(isinstance(x, Fraction) for x in w):
        _, sinc, hc = coeffs(sum(x * x for x in w))
        k = hat([m(x) for x in w])
    else:
        t2 = sum(x * x for x in w)
        th = mpmath.sqrt(t2)
        sinc, hc = (mpf(1), mpf(1) / 2) if t2 == 0 else (mpmath.sin(th) / th, (1 - mpmath.cos(th)) / th ** 2)
        k = hat(w)
    return mpmath.eye(3) + sinc * k + hc * k * k


def rod_log(r, d_zero=False):
    """(omega, theta) of a 3 x 3 matrix by the library's rule: up to 90 degrees
    theta d / |d| with d = vee(R - R^T), theta = atan2(|d|, tr R - 1); beyond,
    the axis from the symmetric part. `(("err",), None)` where that axis does
    not exist. `d_zero`: the caller knows R is exactly symmetric."""
    d = [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]
    trm1 = r[0, 0] + r[1, 1] + r[2, 2] - 1
    dn2 = d[0] ** 2 + d[1] ** 2 + d[2] ** 2
    d_zero = d_zero or dn2 == 0
    if trm1 >= 0:
        if d_zero:
            return [mpf(0)] * 3, mpf(0)
        dn = mpmath.sqrt(dn2)
        theta = mpmath.atan2(dn, trm1)
        return [x * theta / dn for x in d], theta
    theta = mpmath.atan2(mpf(0) if d_zero else mpmath.sqrt(dn2), trm1)
    cos_t = trm1 / 2
    omc = 1 - cos_t
    i = 0
    for k in (1, 2):
        if r[i, i] - r[k, k] < 0:
            i = k
    ui2 = (r[i, i] - cos_t) / omc
    if ui2 <= 0:
        return ("err",), None
    ui = mpmath.sqrt(ui2)
    den = 2 * omc * ui
    u = [ui if k == i else (r[i, k] + r[k, i]) / den for k in range(3)]
    if not d_zero and u[0] * d[0] + u[1] * d[1] + u[2] * d[2] < 0:
        u = [-x for x in u]
    return [theta * x for x in u], theta


def se3_exp(xi):
    w, v = xi[:3], xi[3:]
    t2 = sum(x * x for x in w)
    th, sinc, c1 = coeffs(t2)
    c2 = mpf(1) / 6 if t2 == 0 else (th - mpmath.sin(th)) / th ** 3
    k = hat([m(x) for x in w])
    rot = mpmath.eye(3) + sinc * k + c1 * k * k
    vm = mpmath.eye(3) + c1 * k + c2 * k * k
    return rot, vm * mpmath.matrix([m(x) for x in v])


def se3_log(rot, t, d_zero=False):
    omega, theta = rod_log(rot, d_zero)
    if omega == ("err",):
        return ("err",)
    if theta == 0:
        c = mpf(1) / 12
    else:
        h = theta / 2
        c = (1 - h / mpmath.tan(h)) / theta ** 2
    k = hat(omega)
    v = (mpmath.eye(3) - k / 2 + c * k * k) * t
    return list(omega) + [v[0], v[1], v[2]]


def lie(name, groups, bits, f):
    a = vec(groups[0], f)
    if name == "so3_exp":
        r = rod_exp(a)
        return [r[i, j] for i in range(3) for j in range(3)]
    if name == "so3_log":
        r = mpmath.matrix(3, 3)
        for i in range(3):
            for j in range(3):
                r[i, j] = m(a[3 * i + j])
        omega, _ = rod_log(r, a[7] == a[5] and a[2] == a[6] and a[3] == a[1])
        return omega if omega == ("err",) else list(omega)
    if name == "se3_exp":
        rot, t = se3_exp(a)
        out = []
        for i in range(3):
            out += [rot[i, 0], rot[i, 1], rot[i, 2], t[i]]
        return out + [Fraction(0), Fraction(0), Fraction(0), Fraction(1)]
    if name == "se3_log":
        r = mpmath.matrix(3, 3)
        for i in range(3):
            for j in range(3):
                r[i, j] = m(a[4 * i + j])
        return se3_log(r, mpmath.matrix([m(a[3]), m(a[7]), m(a[11])]), a[9] == a[6] and a[2] == a[8] and a[4] == a[1])
    b = vec(groups[1], f)
    same = a == b
    if name.startswith("so3"):
        if name == "so3_exp_map":
            omega, _ = rod_log(rod_exp(a) * rod_exp(b))
            return omega if omega == ("err",) else list(omega)
        # the same point twice: the relative rotation is exactly the identity
        if same:
            if name == "so3_distance":
                return [Fraction(0)]
            return [Fraction(0)] * 3 if name == "so3_log_map" else vec(groups[2], f)
        omega, _ = rod_log(rod_exp(a).T * rod_exp(b))
        if omega == ("err",):
            return omega
        if name == "so3_log_map":
            return list(omega)
        if name == "so3_distance":
            return [mpmath.sqrt(sum(x * x for x in omega))]
        out = rod_exp([x / 2 for x in omega]) * mpmath.matrix([m(x) for x in vec(groups[2], f)])
        return [out[0], out[1], out[2]]
    ra, ta = se3_exp(a)
    rb, tb = se3_exp(b)
    if name == "se3_exp_map":
        return se3_log(ra * rb, ra * tb + ta)
    if same:
        return [Fraction(0)] if name == "se3_distance" else [Fraction(0)] * 6
    xi = se3_log(ra.T * rb, ra.T * tb - ra.T * ta)
    if xi == ("err",):
        return xi
    return [mpmath.sqrt(sum(x * x for x in xi))] if name == "se3_distance" else xi


def sym(group, n, f):
    """The symmetric matrix packed as its upper triangle, row by row."""
    v = vec(group, f)
    a = mpmath.matrix(n, n)
    k = 0
    for i in range(n):
        for j in range(i, n):
            a[i, j] = a[j, i] = m(v[k])
            k += 1
    return a


def upper(a, n):
    return [mpmath.re(a[i, j]) for i in range(n) for j in range(i, n)]


def spd(name, groups, bits, f):
    """The affine-invariant maps of the SPD manifold, on packed symmetric matrices."""
    n = int(groups[-1][1:])
    p = sym(groups[0], n, f)
    pinv = mpmath.inverse(p)
    if name == "spd_inner_product":
        u, v = sym(groups[1], n, f), sym(groups[2], n, f)
        t = pinv * u * pinv * v
        return [sum(t[i, i] for i in range(n))]
    if name == "spd_norm":
        t = pinv * sym(groups[1], n, f)
        t = t * t
        return [mpmath.sqrt(sum(t[i, i] for i in range(n)))]
    if name == "spd_transport":
        e = mpmath.sqrtm(sym(groups[1], n, f) * pinv)
        return upper(e * sym(groups[2], n, f) * e.T, n)
    s = mpmath.sqrtm(p)
    sinv = mpmath.inverse(s)
    x = sym(groups[1], n, f)
    if name == "spd_exp":
        return upper(s * mpmath.expm(sinv * x * sinv) * s, n)
    lg = principal_log(sinv * x * sinv)
    if name == "spd_log":
        return upper(s * lg * s, n)
    return [mpmath.sqrt(sum(mpmath.re(lg[i, j]) ** 2 for i in range(n) for j in range(n)))]


def principal_log(g):
    """The principal logarithm of g, checked: mpmath.logm leaves the principal
    branch when an eigenvalue is near the negative axis (a rotation by 3.07
    radians came back with eigenvalues -3.21i and -3.07i, not even skew). A
    logarithm is accepted only if its eigenvalues have |Im| < pi and its
    exponential is g; otherwise the eigendecomposition of g is used, and that
    result checked the same way."""
    def good(x):
        if mpmath.norm(mpmath.expm(x) - g, 1) > mpmath.ldexp(1, -(mp.prec // 2)):
            return False
        return all(abs(mpmath.im(e)) < mpmath.pi - mpmath.ldexp(1, -(mp.prec // 4)) for e in mpmath.eig(x)[0])
    x = mpmath.logm(g)
    if good(x):
        return x
    vals, vecs = mpmath.eig(g)
    x = vecs * mpmath.diag([mpmath.log(v) for v in vals]) * mpmath.inverse(vecs)
    if good(x):
        return x
    raise ValueError("no checked principal logarithm")


def son(name, groups, bits, f):
    """SO(n) on the matrix exponential and logarithm: points and tangents are
    the upper triangle of a skew matrix, row by row."""
    n = int(groups[-1][1:])

    def hat_n(v):
        a = mpmath.matrix(n, n)
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                a[i, j], a[j, i] = v[k], -v[k]
                k += 1
        return a

    def vee_skew(x):
        return [mpmath.re(x[i, j] - x[j, i]) / 2 for i in range(n) for j in range(i + 1, n)]

    a, b = [m(x) for x in vec(groups[0], f)], [m(x) for x in vec(groups[1], f)]
    ea, eb = mpmath.expm(hat_n(a)), mpmath.expm(hat_n(b))
    if name == "son_exp_map":
        return vee_skew(principal_log(ea * eb))
    same = groups[0] == groups[1]
    omega = [mpf(0)] * len(a) if same else vee_skew(principal_log(ea.T * eb))
    if name == "son_log_map":
        return omega
    if name == "son_distance":
        return [mpmath.sqrt(sum(x * x for x in omega))]
    c = [m(x) for x in vec(groups[2], f)]
    if same:
        return c
    gh = mpmath.expm(hat_n([x / 2 for x in omega]))
    out = gh * hat_n(c) * gh.T
    return [mpmath.re(out[i, j]) for i in range(n) for j in range(i + 1, n)]


def stiefel(name, groups, f):
    """St(k, n) as the library defines it (frames n x k, column by column):
    exp_map is the QR retraction (the thin Q of Q + D with a positive diagonal
    of R: Gram-Schmidt), log_map the first-order D - Q sym(Q^T D) with
    D = Q' - Q, the distance its Frobenius norm, and the transport the
    projection of the tangent at the target, T - Q' sym(Q'^T T). The last three
    are polynomial or one root away: exact rationals."""
    n, k = int(groups[-2][1:]), int(groups[-1][1:])

    def cols(g):
        v = vec(g, f)
        return [[v[c * n + r] for r in range(n)] for c in range(k)]

    def project(q, d):
        # d - q sym(q^T d), by columns
        qd = [[sum((q[i][r] * d[j][r] for r in range(n)), Fraction(0)) for j in range(k)] for i in range(k)]
        sym = [[(qd[i][j] + qd[j][i]) / 2 for j in range(k)] for i in range(k)]
        return [[d[j][r] - sum((q[i][r] * sym[i][j] for i in range(k)), Fraction(0)) for r in range(n)] for j in range(k)]

    q = cols(groups[0])
    if name == "st_exp_map":
        d = cols(groups[1])
        a = [[m(q[c][r] + d[c][r]) for r in range(n)] for c in range(k)]
        out = []
        for c in range(k):
            v = a[c][:]
            for e in out:
                pr = sum(x * y for x, y in zip(e, a[c]))
                v = [x - pr * y for x, y in zip(v, e)]
            nrm = mpmath.sqrt(sum(x * x for x in v))
            if nrm == 0:
                return ("err",)
            out.append([x / nrm for x in v])
        return [x for col in out for x in col]
    if name == "st_transport":
        t = cols(groups[2])
        return [x for col in project(cols(groups[1]), t) for x in col]
    q2 = cols(groups[1])
    lg = project(q, [[q2[c][r] - q[c][r] for r in range(n)] for c in range(k)])
    if name == "st_log_map":
        return [x for col in lg for x in col]
    return [mpmath.sqrt(m(sum((x * x for col in lg for x in col), Fraction(0))))]


def singular(a):
    """Whether the square matrix of Fractions `a` has determinant zero."""
    a, k = [row[:] for row in a], len(a)
    for c in range(k):
        p = next((r for r in range(c, k) if a[r][c] != 0), None)
        if p is None:
            return True
        a[c], a[p] = a[p], a[c]
        for r in range(c + 1, k):
            q = a[r][c] / a[c][c]
            for j in range(c, k):
                a[r][j] -= q * a[c][j]
    return False


def grassmann(name, groups, f):
    """Gr(k, n) for the frames as stored (n x k, column by column). The maps
    are written as matrix functions, so they are defined whatever the frames'
    rounding: exp_Q(D) = Q cos(S) + D sinc(S) with S = (D^T D)^(1/2);
    log_Q1(Q2) = L h(L^T L) with L = (Q2 - Q1 M) M^-1, M = Q1^T Q2 and
    h(x) = atan(sqrt x) / sqrt x; the distance is the root of the sum of the
    squared angles atan(sqrt lambda_i); the transport of D is
    D - Q1 A sin(T) U^T D + U (cos(T) - I) U^T D for L = U tan(T) A^T."""
    n, k = int(groups[-2][1:]), int(groups[-1][1:])

    def mat(g):
        v = vec(g, f)
        a = mpmath.matrix(n, k)
        for c in range(k):
            for r in range(n):
                a[r, c] = m(v[c * n + r])
        return a

    def flat(a):
        return [mpmath.re(a[r, c]) for c in range(k) for r in range(n)]

    q1 = mat(groups[0])
    if name == "gr_exp_map":
        d = mat(groups[1])
        lam, w = mpmath.eigsy(d.T * d)
        cos_s = w * mpmath.diag([mpmath.cos(mpmath.sqrt(abs(x))) for x in lam]) * w.T
        sinc_s = w * mpmath.diag([mpmath.sinc(mpmath.sqrt(abs(x))) for x in lam]) * w.T
        return flat(q1 * cos_s + d * sinc_s)
    q2 = mat(groups[1])
    if groups[0] == groups[1]:
        if name == "gr_distance":
            return [mpf(0)]
        return [mpf(0)] * (n * k) if name == "gr_log_map" else flat(mat(groups[2]))
    # M = Q1^T Q2 exactly singular: the subspaces contain orthogonal directions
    # (the cut locus). The logarithm and the transport are not unique there
    # (two geodesics of equal length), so any outcome is accepted; on Gr(1, n)
    # the distance is still pi / 2.
    a1, a2 = vec(groups[0], f), vec(groups[1], f)
    gram = [[sum((Fraction(a1[i * n + r]) * Fraction(a2[j * n + r]) for r in range(n)), Fraction(0)) for j in range(k)] for i in range(k)]
    if singular(gram):
        return [mpmath.pi / 2] if (name == "gr_distance" and k == 1) else ("any",)
    mm = q1.T * q2
    l = (q2 - q1 * mm) * mpmath.inverse(mm)
    lam, a = mpmath.eigsy(l.T * l)
    lam = [abs(x) for x in lam]
    theta = [mpmath.atan(mpmath.sqrt(x)) for x in lam]
    if name == "gr_distance":
        return [mpmath.sqrt(sum(t * t for t in theta))]
    h = [t / mpmath.sqrt(x) if x != 0 else mpf(1) for t, x in zip(theta, lam)]
    if name == "gr_log_map":
        return flat(l * a * mpmath.diag(h) * a.T)
    d = mat(groups[2])
    u = l * a * mpmath.diag([1 / mpmath.sqrt(x) if x != 0 else mpf(0) for x in lam])
    utd = u.T * d
    along = q1 * a * mpmath.diag([mpmath.sin(t) for t in theta]) * utd
    within = u * mpmath.diag([mpmath.cos(t) - 1 for t in theta]) * utd
    return flat(d - along + within)


RATIONAL_OPS = ("hyp_inner", "gr_inner", "st_inner", "euc_exp", "euc_log", "grp_compose", "grp_act", "grp_inner", "gln_bracket", "sln_bracket", "son_bracket", "sln_project",
                "se3_inverse", "se3_adjoint", "se3_bracket", "se3_act", "so3_bracket", "so3_adjoint")


def rational_op(name, groups, f):
    """The group operations that are rational in the stored values: matrix
    products and actions, brackets (commutators, cross products), the
    traceless projection, and the SE(3) inverse and adjoint."""
    zero = Fraction(0)
    a = vec(groups[0], f)
    cross = lambda x, y: [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]]
    if name in ("grp_inner", "gr_inner", "st_inner"):
        return [sum((x * y for x, y in zip(a, vec(groups[1], f))), zero)]
    if name == "hyp_inner":
        b = vec(groups[1], f)
        return [sum((x * y for x, y in zip(a[1:], b[1:])), zero) - a[0] * b[0]]
    if name == "euc_exp":
        return [x + y for x, y in zip(a, vec(groups[1], f))]
    if name == "euc_log":
        return [y - x for x, y in zip(a, vec(groups[1], f))]
    if name == "so3_bracket":
        return cross(a, vec(groups[1], f))
    if name == "se3_bracket":
        b = vec(groups[1], f)
        w = cross(a[:3], b[:3])
        p, q = cross(a[:3], b[3:]), cross(b[:3], a[3:])
        return w + [x - y for x, y in zip(p, q)]
    if name == "so3_adjoint":
        w = vec(groups[1], f)
        return [sum((a[i * 3 + j] * w[j] for j in range(3)), zero) for i in range(3)]
    if name.startswith("se3"):
        rot = [[a[i * 4 + j] for j in range(3)] for i in range(3)]
        t = [a[i * 4 + 3] for i in range(3)]
        mv = lambda v: [sum((rot[i][j] * v[j] for j in range(3)), zero) for i in range(3)]
        if name == "se3_act":
            return [x + y for x, y in zip(mv(vec(groups[1], f)), t)]
        if name == "se3_adjoint":
            xi = vec(groups[1], f)
            rw, rv = mv(xi[:3]), mv(xi[3:])
            return rw + [x + y for x, y in zip(rv, cross(t, rw))]
        nt = [-sum((rot[k][i] * t[k] for k in range(3)), zero) for i in range(3)]
        out = []
        for i in range(3):
            out += [rot[j][i] for j in range(3)] + [nt[i]]
        return out + [zero, zero, zero, Fraction(1)]
    n = int(groups[-1][1:])
    mat = lambda v: [[v[i * n + j] for j in range(n)] for i in range(n)]
    mul = lambda x, y: [[sum((x[i][k] * y[k][j] for k in range(n)), zero) for j in range(n)] for i in range(n)]
    off = [(i, j) for i in range(n) for j in range(n) if i != j]
    if name == "grp_compose":
        c = mul(mat(a), mat(vec(groups[1], f)))
        return [c[i][j] for i in range(n) for j in range(n)]
    if name == "grp_act":
        x = vec(groups[1], f)
        return [sum((a[i * n + j] * x[j] for j in range(n)), zero) for i in range(n)]
    if name == "sln_project":
        tr = sum((a[i * n + i] for i in range(n)), zero) / n
        return [a[i * n + j] - (tr if i == j else 0) for i in range(n) for j in range(n)]

    def hat(v):
        if name.startswith("gln"):
            return mat(v)
        h = [[zero] * n for _ in range(n)]
        if name.startswith("sln"):
            for i in range(n - 1):
                h[i][i] = v[i]
            h[n - 1][n - 1] = -sum(v[: n - 1], zero)
            for k, (i, j) in enumerate(off):
                h[i][j] = v[n - 1 + k]
            return h
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                h[i][j], h[j][i] = v[k], -v[k]
                k += 1
        return h

    x, y = hat(a), hat(vec(groups[1], f))
    xy, yx = mul(x, y), mul(y, x)
    c = [[xy[i][j] - yx[i][j] for j in range(n)] for i in range(n)]
    if name.startswith("gln"):
        return [c[i][j] for i in range(n) for j in range(n)]
    if name.startswith("sln"):
        return [c[i][i] for i in range(n - 1)] + [c[i][j] for (i, j) in off]
    return [c[i][j] for i in range(n) for j in range(i + 1, n)]


def adjoint(name, groups, f):
    """vee(g X g^-1) (GL, SL: then the traceless part) or vee(g X g^T) (SO), in
    exact rationals. g is the stored matrix, row by row."""
    n = int(groups[-1][1:])
    gw = vec(groups[0], f)
    xv = vec(groups[1], f)
    gm = [[gw[i * n + j] for j in range(n)] for i in range(n)]
    hat = [[Fraction(0)] * n for _ in range(n)]
    off = [(i, j) for i in range(n) for j in range(n) if i != j]
    if name.startswith("gln"):
        for k in range(n * n):
            hat[k // n][k % n] = xv[k]
    elif name.startswith("sln"):
        for i in range(n - 1):
            hat[i][i] = xv[i]
        hat[n - 1][n - 1] = -sum(xv[: n - 1], Fraction(0))
        for k, (i, j) in enumerate(off):
            hat[i][j] = xv[n - 1 + k]
    else:
        k = 0
        for i in range(n):
            for j in range(i + 1, n):
                hat[i][j], hat[j][i] = xv[k], -xv[k]
                k += 1
    mul = lambda a, b: [[sum((a[i][k] * b[k][j] for k in range(n)), Fraction(0)) for j in range(n)] for i in range(n)]
    if name.startswith("son"):
        x = mul(mul(gm, hat), [[gm[j][i] for j in range(n)] for i in range(n)])
        return [x[i][j] for i in range(n) for j in range(i + 1, n)]
    # the inverse by Gauss-Jordan on [g | I]
    aug = [gm[i][:] + [Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for c in range(n):
        piv = next((r for r in range(c, n) if aug[r][c] != 0), None)
        if piv is None:
            return ("err",)
        aug[c], aug[piv] = aug[piv], aug[c]
        d = aug[c][c]
        aug[c] = [v / d for v in aug[c]]
        for r in range(n):
            if r != c and aug[r][c] != 0:
                fct = aug[r][c]
                aug[r] = [a - fct * b for a, b in zip(aug[r], aug[c])]
    x = mul(mul(gm, hat), [row[n:] for row in aug])
    if name.startswith("gln"):
        return [x[k // n][k % n] for k in range(n * n)]
    tr = sum((x[i][i] for i in range(n)), Fraction(0)) / n
    return [x[i][i] - tr for i in range(n - 1)] + [x[i][j] for (i, j) in off]


def linear_group(name, groups, bits, f):
    """GL(n) and SL(n) on the matrix exponential and logarithm. GL coordinates
    are the entries row by row; SL: the first n - 1 diagonal entries, then the
    off-diagonal entries row by row (the last diagonal entry makes the trace 0)."""
    n = int(groups[-1][1:])
    sl = name.startswith("sln")
    off = [(i, j) for i in range(n) for j in range(n) if i != j]

    def hat_l(v):
        a = mpmath.matrix(n, n)
        if not sl:
            for k in range(n * n):
                a[k // n, k % n] = v[k]
            return a
        for i in range(n - 1):
            a[i, i] = v[i]
        a[n - 1, n - 1] = -sum(v[: n - 1])
        for k, (i, j) in enumerate(off):
            a[i, j] = v[n - 1 + k]
        return a

    def vee_l(x):
        if not sl:
            return [mpmath.re(x[k // n, k % n]) for k in range(n * n)]
        tr = sum(x[i, i] for i in range(n)) / n
        return [mpmath.re(x[i, i] - tr) for i in range(n - 1)] + [mpmath.re(x[i, j]) for (i, j) in off]

    a, b = [m(x) for x in vec(groups[0], f)], [m(x) for x in vec(groups[1], f)]
    ea, eb = mpmath.expm(hat_l(a)), mpmath.expm(hat_l(b))
    if name.endswith("exp_map"):
        return vee_l(principal_log(ea * eb))
    same = groups[0] == groups[1]
    coords = [mpf(0)] * len(a) if same else vee_l(principal_log(mpmath.inverse(ea) * eb))
    if name.endswith("log_map"):
        return coords
    return [mpmath.sqrt(sum(x * x for x in coords))]


def exact(name, groups, bits, f):
    """-> ("err",) | list of exact components (Fraction or mpf), in value units."""
    mp.prec = 6 * bits + 600
    if name in RATIONAL_OPS:
        return rational_op(name, groups, f)
    if name.endswith("_adjoint"):
        return adjoint(name, groups, f)
    if name.startswith("gr_"):
        return grassmann(name, groups, f)
    if name.startswith("st_"):
        return stiefel(name, groups, f)
    if name.startswith("son"):
        return son(name, groups, bits, f)
    if name.startswith(("gln", "sln")):
        return linear_group(name, groups, bits, f)
    if name.startswith("spd"):
        return spd(name, groups, bits, f)
    if name.startswith(("so3", "se3")):
        return lie(name, groups, bits, f)
    p = vec(groups[0], f)
    if name.startswith("sphere"):
        if name == "sphere_exp":
            v = vec(groups[1], f)
            t2 = dot(v, v)
            if t2 == 0:
                return p
            theta = mpmath.sqrt(m(t2))
            c, k = mpmath.cos(theta), mpmath.sin(theta) / theta
            return [c * m(pi) + k * m(vi) for pi, vi in zip(p, v)]
        q = vec(groups[1], f)
        pp, qq, c = dot(p, p), dot(q, q), dot(p, q)
        if name == "sphere_transport":
            v = vec(groups[2], f)
            if 1 + c == 0:
                return ("err",)
            k = (dot(v, p) + dot(v, q)) / (1 + c)
            return [vi - k * (pi + qi) for vi, pi, qi in zip(v, p, q)]
        if pp == 0 or qq == 0:
            return ("err",)
        cross2 = pp * qq - c * c
        theta = mpmath.atan2(mpmath.sqrt(m(cross2)), m(c))
        if name == "sphere_distance":
            return [theta]
        if cross2 == 0:
            return [Fraction(0)] * len(p)
        w = [qi - c / pp * pi for pi, qi in zip(p, q)]
        s = theta / mpmath.sqrt(m(dot(w, w)))
        return [m(wi) * s for wi in w]
    if name == "hyp_exp":
        v = vec(groups[1], f)
        t2 = mdot(v, v)
        if t2 == 0:
            return p
        theta = mpmath.sqrt(m(abs(t2)))
        ch, k = mpmath.cosh(theta), mpmath.sinh(theta) / theta
        return [ch * m(pi) + k * m(vi) for pi, vi in zip(p, v)]
    q = vec(groups[1], f)
    alpha, pp, qq = -mdot(p, q), -mdot(p, p), -mdot(q, q)
    if not (alpha > 0 and pp > 0 and qq > 0):
        return ("err",)
    degenerate = alpha * alpha == pp * qq
    if name == "hyp_distance":
        if degenerate:
            return [Fraction(0)]
        return [mpmath.log((m(alpha) + mpmath.sqrt(m(alpha * alpha - pp * qq))) / mpmath.sqrt(m(pp * qq)))]
    if name == "hyp_log":
        if degenerate:
            return [Fraction(0)] * len(p)
    if name == "hyp_transport":
        v = vec(groups[2], f)
        if degenerate:
            return v
    d = mpmath.log((m(alpha) + mpmath.sqrt(m(alpha * alpha - pp * qq))) / mpmath.sqrt(m(pp * qq)))
    w = [qi - alpha / pp * pi for pi, qi in zip(p, q)]
    wl = mpmath.sqrt(m(mdot(w, w)))
    if name == "hyp_log":
        return [m(wi) * d / wl for wi in w]
    coeff = m(mdot(v, w)) / wl
    sh, chm1 = mpmath.sinh(d), mpmath.cosh(d) - 1
    return [m(vi) + coeff * (sh * m(pi) + chm1 * m(wi) / wl) for vi, pi, wi in zip(v, p, w)]


def check(line):
    parts = line.rstrip("\n").split("\t")
    name, bits, f = parts[0], int(parts[1]), int(parts[2])
    groups, result = parts[3:-1], parts[-1]
    key = (name, bits, f)
    where = f"{name} W={bits} F={f} " + " | ".join(g[:90] for g in groups)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    want = exact(name, groups, bits, f)
    refused = result.startswith("err:") or result == "panic"
    if want == ("any",):
        return key, "ok", "", 0, 0, 0
    if want == ("err",):
        return key, ("ok" if refused else "wrong"), ("" if refused else f"{where}: a value where the map is not defined: {result[:60]}"), 0, 0, 0
    targets, units = [], []
    for v in want:
        if isinstance(v, Fraction):
            u = v * (1 << f)
            targets.append((2 * u.numerator + u.denominator) // (2 * u.denominator))
            units.append(m(u))
        else:
            u = mpmath.ldexp(v, f)
            t = u + mpf(1) / 2
            n = int(mpmath.floor(t))
            slack = mpmath.ldexp(abs(u) + 1, -(mp.prec - 64))
            targets.append(None if (t - n < slack or n + 1 - t < slack) else n)
            units.append(u)
    # a value far beyond the word has no target (its slack exceeds a unit): judge it by magnitude
    fits = all(t is None or lo <= t <= hi for t in targets) and all(lo - 1 < u < hi + 1 for u in units)
    if refused:
        return key, ("ok" if not fits else "wrong"), ("" if not fits else f"{where}: {result} where the value fits"), 0, 0, 0
    if not fits:
        return key, "wrong", f"{where}: a value where the result does not fit", 0, 0, 0
    got = [twos(t) for t in result.split(" ")]
    if len(got) != len(targets):
        return key, "wrong", f"{where}: {len(got)} outputs, expected {len(targets)}", 0, 0, 0
    worst, off = mpf(0), 0
    for gv, t, u in zip(got, targets, units):
        if t is not None and gv != t:
            off += 1
        worst = max(worst, abs(u - gv))
    detail = f"{where}: got {result[:70]}, nearest {' '.join(format(t & ((1 << bits) - 1), 'x') for t in targets if t is not None)[:70]}" if off else ""
    return key, "ok", detail, worst, len(got), off


def main(path, jobs):
    mp.prec = 200
    lines, stages = [], {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("#stage"):
            _, name, _bits, _f, stage, count = line.rstrip("\n").split("\t")
            stage = int(stage)
            kind = "fast" if stage == 0 else "mpf" if stage > 0 else "undecided" if stage in (-1, -3) else "refused"
            stages.setdefault(name, {}).setdefault(kind, 0)
            stages[name][kind] += int(count)
        else:
            lines.append(line)
    tally, failures, examples = {}, [], {}
    with Pool(jobs) as pool:
        for key, verdict, detail, worst, outputs, off in pool.imap(check, lines, chunksize=16):
            t = tally.setdefault(key, [0, 0, 0, mpf(0)])
            t[0] += 1
            t[1] += outputs
            t[2] += off
            t[3] = max(t[3], worst)
            if verdict == "wrong":
                failures.append(detail)
            elif off:
                examples.setdefault(key[0], detail)
    names = sorted({k[0] for k in tally})
    formats = sorted({(k[1], k[2]) for k in tally}, key=lambda bf: (bf[0], bf[1]))
    print("largest distance from the exact value, in storage units (0.5 is the limit of correct rounding)")
    print(f"{'map':<18}" + "".join(f"{'Q%d.%d' % (b - f, f):>10}" for b, f in formats) + "   outputs  not nearest |   fast    mpf  undecided")
    exceeded = []
    for name in names:
        cells, outs, offs = [], 0, 0
        for b, f in formats:
            t = tally.get((name, b, f))
            if t is None:
                cells.append(f"{'.':>10}")
                continue
            outs, offs = outs + t[1], offs + t[2]
            cells.append(f"{mpmath.nstr(t[3], 3):>10}")
        st = stages.get(name, {})
        print(f"{name:<18}" + "".join(cells) + f"{outs:>10}{offs:>13} |{st.get('fast', 0):>7}{st.get('mpf', 0):>7}{st.get('undecided', 0):>11}")
        if offs and not name.startswith(MEASURED_ONLY):
            exceeded.append(f"{name}: {offs} of {outs} output(s) not correctly rounded; {examples.get(name, '')}")
        if st.get("undecided", 0) and name not in ALLOW_UNDECIDED:
            exceeded.append(f"{name}: {st['undecided']} call(s) no stage decided (the compute-tier fallback was returned)")
    for line in failures[:20]:
        print("FAIL " + line, file=sys.stderr)
    for e in exceeded:
        print("BOUND " + e, file=sys.stderr)
    print(f"{sum(t[0] for t in tally.values())} calls, {len(failures)} wrong outcome(s), {len(exceeded)} finding(s)")
    return 1 if failures or exceeded else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 1))
