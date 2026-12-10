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


def exact(name, groups, bits, f):
    """-> ("err",) | list of exact components (Fraction or mpf), in value units."""
    mp.prec = 6 * bits + 600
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
    refused = result.startswith("err:")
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
    fits = all(t is None or lo <= t <= hi for t in targets)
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
            kind = "fast" if stage == 0 else "mpf" if stage > 0 else "undecided" if stage == -1 else "refused"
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
        if offs:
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
