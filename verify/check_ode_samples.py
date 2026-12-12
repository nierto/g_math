#!/usr/bin/env python3
"""Check an `ode_samples` dump: the integrators against their own discrete
schemes in exact rationals, and against the true solution.

Two different questions, kept apart:

1. Does the library compute the scheme it documents? RK4 and Stormer-Verlet
   are evaluated here with fractions.Fraction: the state is carried exactly,
   the right-hand side sees it rounded to storage (nearest, ties toward
   +infinity, as the library documents) and returns each component as the
   nearest storage value (the systems are linear: `x' = A x`, and
   `q' = p, p' = -K q`). The library's result must be within `SCHEME_BOUND`
   storage units of that exact value; the table shows the largest distance and
   how many outputs are not the nearest value.

2. Does the scheme converge to the solution at its order? For `x' = A x` the
   solution at t = 1 is `expm(A) x0` (mpmath). With steps 1/8 and 1/16 the
   error of a fourth-order method falls by 16; where both errors are above
   the rounding floor the ratio must lie in `ORDER_RANGE`, and the error at
   1/8 must be below the method's bound.

The drift monitor is checked for consistency with the trajectory it was given.

Usage: check_ode_samples.py <dump.tsv>
"""
import sys
from collections import defaultdict
from fractions import Fraction

import mpmath
from mpmath import mpf

SCHEME_BOUND = 1          # storage units from the exact value of the scheme
ORDER_RANGE = (10, 26)    # error(h) / error(h / 2) for a fourth-order method
FLOOR = 256               # storage units: below this the rounding floor decides


def twos(text):
    v = int(text, 16)
    bits = 4 * len(text)
    return v - (1 << bits) if v >> (bits - 1) else v


def words(group):
    return [twos(t) for t in group.split(" ")]


def nearest(q):
    return (2 * q.numerator + q.denominator) // (2 * q.denominator)


def main():
    stats = defaultdict(lambda: [Fraction(0), 0, 0])   # worst distance, outputs, not nearest
    ratios = defaultdict(list)
    failures = []
    calls = 0
    for line in open(sys.argv[1], encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        name, bits, f = parts[0], int(parts[1]), int(parts[2])
        groups, result = parts[3:-1], parts[-1]
        calls += 1
        one = 1 << f
        key = (name, bits, f)
        where = f"{name} W={bits} F={f} " + " | ".join(g[:60] for g in groups)
        if result == "panic":
            failures.append(f"{where}: panic")
            continue
        got = words(result)
        to_s = lambda v: Fraction(nearest(v * one), one)          # a value rounded to storage
        mat_vec = lambda m, y, n: [to_s(sum((m[i * n + j] * y[j] for j in range(n)), Fraction(0))) for i in range(n)]

        def judge(exact_values):
            for gv, ev in zip(got, exact_values):
                d = abs(ev * one - gv)
                s = stats[key]
                s[0] = max(s[0], d)
                s[1] += 1
                if gv != nearest(ev * one):
                    s[2] += 1
                if d > SCHEME_BOUND:
                    failures.append(f"{where}: {float(d):.3f} units from the scheme's exact value")
                    return

        if name in ("rk4_step", "rk4_integrate", "rk4_solution", "monitor_invariant"):
            a = [Fraction(v, one) for v in words(groups[0])]
            x0 = [Fraction(v, one) for v in words(groups[1])]
            n = len(x0)
            rhs = lambda y: mat_vec(a, [to_s(c) for c in y], n)

            def rk4(x, h, steps):
                for _ in range(steps):
                    k1 = rhs(x)
                    k2 = rhs([x[i] + h / 2 * k1[i] for i in range(n)])
                    k3 = rhs([x[i] + h / 2 * k2[i] for i in range(n)])
                    k4 = rhs([x[i] + h * k3[i] for i in range(n)])
                    x = [x[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(n)]
                return x

            if name == "rk4_solution":
                mpmath.mp.prec = 2 * bits + 200
                am = mpmath.matrix(n, n)
                for i in range(n):
                    for j in range(n):
                        am[i, j] = mpf(a[i * n + j].numerator) / a[i * n + j].denominator
                true = mpmath.expm(am) * mpmath.matrix([mpf(v.numerator) / v.denominator for v in x0])
                err = lambda vals: max(abs(mpf(vals[i]) - true[i] * one) for i in range(n))
                e1, e2 = err(got[:n]), err(got[n:])
                # also: each of the two runs is the scheme's value
                judge(rk4(x0, Fraction(1, 8), 8) + rk4(x0, Fraction(1, 16), 16))
                norm = max(sum(abs(a[i * n + j]) for j in range(n)) for i in range(n))
                size = max(abs(v) for v in x0)
                # global error of RK4 at t = 1: at most h^4 L^5 e^L |x| / 120 * (e^L - 1) / L, loosely
                bound = mpf(8) ** -4 * mpf(float(norm)) ** 4 * mpmath.exp(2 * float(norm)) * float(size) * one + FLOOR
                if e1 > bound:
                    failures.append(f"{where}: error {mpmath.nstr(e1, 5)} units at h = 1/8, bound {mpmath.nstr(bound, 5)}")
                if e2 >= FLOOR:
                    ratio = e1 / e2
                    ratios[(bits, f)].append(ratio)
                    if not (ORDER_RANGE[0] <= ratio <= ORDER_RANGE[1]):
                        failures.append(f"{where}: error ratio {mpmath.nstr(ratio, 5)} between h = 1/8 and 1/16, expected about 16")
                continue
            h = Fraction(twos(groups[2]), one)
            if name == "rk4_step":
                judge(rk4(x0, h, 1))
                continue
            steps = int(groups[4][1:])
            if name == "rk4_integrate":
                judge(rk4(x0, h, steps))
                continue
            # monitor_invariant: [max, drift_0 .. drift_steps, x_0[0] .. x_steps[0]]
            count = steps + 1
            max_drift, drifts, firsts = got[0], got[1:1 + count], got[1 + count:]
            want = [abs(v - firsts[0]) for v in firsts]
            if len(firsts) != count or drifts != want or max_drift != max(want):
                failures.append(f"{where}: the drifts are not |C(x_i) - C(x_0)| of the trajectory")
            stats[key][1] += len(got)
            continue

        # Hamiltonian: q' = p, p' = -K q
        k = [Fraction(v, one) for v in words(groups[0])]
        q = [Fraction(v, one) for v in words(groups[1])]
        p = [Fraction(v, one) for v in words(groups[2])]
        h = Fraction(twos(groups[3]), one)
        n = len(q)
        steps = 1 if name == "verlet_step" else int(groups[5][1:])
        for _ in range(steps):
            qs, ps = [to_s(c) for c in q], [to_s(c) for c in p]
            f0 = [-v for v in mat_vec(k, qs, n)]
            p_half = [p[i] + h / 2 * f0[i] for i in range(n)]
            p_half_s = [to_s(c) for c in p_half]
            q = [q[i] + h * p_half_s[i] for i in range(n)]
            f1 = [-v for v in mat_vec(k, [to_s(c) for c in q], n)]
            p = [p_half[i] + h / 2 * f1[i] for i in range(n)]
            _ = ps
        judge(q + p)

    names = sorted({k[0] for k in stats})
    formats = sorted({(k[1], k[2]) for k in stats}, key=lambda t: (t[0], t[1]))
    label = lambda b, f: f"Q{b - f}.{f}"
    print("largest distance from the exact value of the discrete scheme, in storage units")
    print(f"{'function':<20}" + "".join(f"{label(*fm):>11}" for fm in formats) + f"{'outputs':>10}{'not nearest':>13}")
    for nm in names:
        cells, outs, offs = [], 0, 0
        for fm in formats:
            s = stats.get((nm, fm[0], fm[1]))
            cells.append(f"{'.':>11}" if s is None else f"{float(s[0]):>11.3g}")
            if s is not None:
                outs += s[1]
                offs += s[2]
        print(f"{nm:<20}" + "".join(cells) + f"{outs:>10}{offs:>13}")
    print("error at h = 1/8 over error at h = 1/16 against expm(A) x0 (a fourth-order method: 16)")
    for fm in formats:
        rs = ratios.get(fm, [])
        if rs:
            print(f"  {label(*fm):<10} {len(rs):>5} runs above the rounding floor: ratio {mpmath.nstr(min(rs), 4)} .. {mpmath.nstr(max(rs), 4)}")
        else:
            print(f"  {label(*fm):<10}     0 runs above the rounding floor")
    for msg in failures[:20]:
        print("FAIL " + msg, file=sys.stderr)
    print(f"{calls} calls, {len(failures)} failure(s)")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
