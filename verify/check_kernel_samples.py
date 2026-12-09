#!/usr/bin/env python3
"""Measure the vector and fused kernels against their exact values.

    python3 verify/check_kernel_samples.py <dump.tsv> [jobs]

Reads the dump of verify/src/bin/kernel_samples.rs. For every call the exact
value is recomputed here: by exact integer arithmetic for the dot products,
the squared norms, the norms and distances (integer square roots) and the
Moebius denominator, by mpmath for the reciprocal norms, softmax, the softmax
mix, SiLU and the RMS factor. Each result is compared with the correctly
rounded value (nearest, ties toward +infinity) and its distance from the
exact value is recorded in storage units.

Per kernel: BOUND[kernel] is the largest distance from the correctly rounded
value the gate accepts, in units. 0 means "correctly rounded on every case";
the others are measured bounds (see the table the run prints). The run fails
when a kernel exceeds its bound, returns an error or panics where the value
fits, or returns a value where it does not. One documented limit is accepted:
the softmax kernels return `TierOverflow` when the sum of exp(s_i - max) is
beyond the compute tier (eight or more nearly equal scores at Q2.30).

Integers and mpmath only.
"""
import sys
from math import isqrt
from multiprocessing import Pool

import mpmath
from mpmath import mp, mpf

# kernel -> accepted distance from the correctly rounded value, in units
BOUND = {
    "dot": 0, "vector_dot": 0, "dot_precise": 0, "length_squared": 0, "dot_many": 0, "mul_vector": 0, "dot_many_scaled": 0,
    "sqrt_sum_sq": 0, "length": 0, "length_fused": 0, "euclidean_distance": 0, "distance_to": 0, "metric_distance_safe": 0,
    "euclidean_distance_squared": 0, "mobius_denominator_sq": 0,
    "inv_sqrt_sum_sq": 1, "inv_sqrt": 1, "softmax": 1, "softmax_mix": 1, "softmax_mix_weights": 1,
    "softmax_mix_flat_values": 1, "silu": 1, "rms_norm_factor": 1,
}
# other public forms of a kernel, checked against the same exact value
ALIAS = {
    "dot_many_into": "dot_many", "dot_many_scaled_into": "dot_many_scaled",
    "softmax_mix_nested": "softmax_mix", "softmax_mix_values": "softmax_mix", "softmax_mix_flat_into": "softmax_mix",
    "softmax_mix_flat_values_into": "softmax_mix", "softmax_mix_nested_weights": "softmax_mix_weights",
    "softmax_mix_flat_into_weights": "softmax_mix_weights",
}
SOFTMAX = ("softmax", "softmax_mix", "softmax_mix_weights", "softmax_mix_flat_values")


def softmax_sum_fits(groups, bits, f):
    """The softmax kernels sum exp(s_i - max) at the compute tier, which has
    2 * bits - 2 * f - 1 integer bits: 3 at Q2.30, so eight or more nearly
    equal scores there are `TierOverflow` by a documented limit."""
    mp.prec = 400
    s = [mpmath.ldexp(mpf(x), -f) for x in words(groups[0])]
    total = sum(mpmath.exp(x - max(s)) for x in s)
    return total < mpmath.ldexp(mpf(1), 2 * bits - 2 * f - 1) - mpmath.ldexp(mpf(1), -10)


def twos(text):
    v = int(text, 16)
    bits = 4 * len(text)
    return v - (1 << bits) if v >> (bits - 1) else v


def words(group):
    return [] if group == "-" else [twos(t) for t in group.split(" ")]


def nearest(num, den):
    """floor(num / den + 1/2), den > 0."""
    return (2 * num + den) // (2 * den)


def nearest_sqrt(n):
    r = isqrt(n)
    return r + 1 if n > r * r + r else r


def mp_nearest(v, f, prec):
    """(nearest raw or None when on a boundary, exact value in units)."""
    t = mpmath.ldexp(v, f)
    n = int(mpmath.floor(t + mpf(1) / 2))
    slack = mpmath.ldexp(abs(t) + 1, -(prec - 16))
    frac = t + mpf(1) / 2 - mpmath.floor(t + mpf(1) / 2)
    if frac < slack or 1 - frac < slack:
        return None, t
    return n, t


def exact(name, groups, bits, f):
    """-> ("int", [raw...]) or ("mp", [value mpf...]) or ("err", kind)."""
    one = 1 << f
    if name in ("dot", "vector_dot", "dot_precise"):
        a, b = words(groups[0]), words(groups[1])
        return "int", [nearest(sum(x * y for x, y in zip(a, b)), one)]
    if name == "length_squared":
        a = words(groups[0])
        return "int", [nearest(sum(x * x for x in a), one)]
    if name in ("sqrt_sum_sq", "length", "length_fused"):
        a = words(groups[0])
        return "int", [nearest_sqrt(sum(x * x for x in a))]
    if name in ("euclidean_distance", "distance_to", "metric_distance_safe", "euclidean_distance_squared"):
        a, b = words(groups[0]), words(groups[1])
        n = sum((x - y) ** 2 for x, y in zip(a, b))
        return "int", [nearest(n, one) if name == "euclidean_distance_squared" else nearest_sqrt(n)]
    if name in ("dot_many", "mul_vector", "dot_many_scaled"):
        q, keys, dim = words(groups[0]), words(groups[1]), int(groups[2][1:])
        rows = [nearest(sum(x * y for x, y in zip(q, keys[i:i + dim])), one) for i in range(0, len(keys), dim)]
        if name == "dot_many_scaled":
            scale = twos(groups[3])
            rows = [nearest(r * scale, one) for r in rows]
        return "int", rows
    if name == "mobius_denominator_sq":
        p, q = words(groups[0]), words(groups[1])
        pq, pp, qq = sum(x * y for x, y in zip(p, q)), sum(x * x for x in p), sum(x * x for x in q)
        return "int", [nearest((1 << 4 * f) - 2 * pq * (1 << 2 * f) + pp * qq, 1 << 3 * f)]

    prec = 2 * bits + 4 * f + 400
    mp.prec = prec
    real = lambda raw: mpmath.ldexp(mpf(raw), -f)
    if name == "silu":
        x = real(twos(groups[0]))
        return "mp", [x / (1 + mpmath.exp(-x))]
    if name == "inv_sqrt":
        return "mp", [1 / mpmath.sqrt(real(twos(groups[0])))]
    if name == "inv_sqrt_sum_sq":
        return "mp", [1 / mpmath.sqrt(sum(real(x) ** 2 for x in words(groups[0])))]
    if name == "rms_norm_factor":
        v, eps = words(groups[0]), real(twos(groups[1]))
        radicand = sum(real(x) ** 2 for x in v) / len(v) + eps
        if radicand == 0:
            return "err", "DivisionByZero"
        return "mp", [1 / mpmath.sqrt(radicand)]
    if name in ("softmax", "softmax_mix", "softmax_mix_weights", "softmax_mix_flat_values"):
        s = [real(x) for x in words(groups[0])]
        top = max(s)
        e = [mpmath.exp(x - top) for x in s]
        total = sum(e)
        w = [x / total for x in e]
        if name in ("softmax", "softmax_mix_weights"):
            return "mp", w
        values, dim = [real(x) for x in words(groups[1])], int(groups[2][1:])
        return "mp", [sum(w[j] * values[j * dim + d] for j in range(len(s))) for d in range(dim)]
    raise ValueError(name)


def check(line):
    """-> (kernel, bits, f, verdict, detail, worst units as mpf or 0, outputs, outputs not correctly rounded)."""
    parts = line.rstrip("\n").split("\t")
    name, bits, f = parts[0], int(parts[1]), int(parts[2])
    groups, result = parts[3:-1], parts[-1]
    key = (name, bits, f)
    where = f"{name} W={bits} F={f} " + " | ".join(g[:120] for g in groups)
    lo, hi = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    label, name = name, ALIAS.get(name, name)
    kind, want = exact(name, groups, bits, f)
    if kind == "err":
        ok = result == f"err:{want}"
        return key, "ok" if ok else "wrong", "" if ok else f"{where}: got {result}, expected err:{want}", 0, 0, 0
    if kind == "int":
        nearest_raws, exact_units = want, None
    else:
        nearest_raws, exact_units = [], want
        for v in want:
            n, _ = mp_nearest(v, f, mp.prec)
            nearest_raws.append(n)
    fits = all(n is None or lo <= n <= hi for n in nearest_raws)
    if result == "panic" or result.startswith("err:"):
        if name in SOFTMAX and result == "err:TierOverflow" and not softmax_sum_fits(groups, bits, f):
            return key, "limit", "", 0, 0, 0
        if fits:
            return key, "wrong", f"{where}: {result} where the value fits", 0, 0, 0
        return key, "ok", "", 0, 0, 0
    if not fits:
        return key, "wrong", f"{where}: a value where the result does not fit", 0, 0, 0
    got = words(result)
    if len(got) != len(nearest_raws):
        return key, "wrong", f"{where}: {len(got)} outputs, expected {len(nearest_raws)}", 0, 0, 0
    worst, off = mpf(0), 0
    for i, g in enumerate(got):
        n = nearest_raws[i]
        if n is None:
            continue                       # on a rounding boundary of the oracle: either neighbour
        if g != n:
            off += 1
        d = mpf(abs(g - n)) if exact_units is None else abs(mpmath.ldexp(exact_units[i], f) - g)
        worst = max(worst, d)
    return key, "ok", (f"{where}: got {result[:80]}" if off else ""), worst, len(got), off


def main(path, jobs):
    tally, failures, examples, limits = {}, [], {}, 0
    with Pool(jobs) as pool:
        for key, verdict, detail, worst, outputs, off in pool.imap(check, open(path, encoding="utf-8"), chunksize=64):
            t = tally.setdefault(key, [0, 0, 0, mpf(0)])
            t[0] += 1
            t[1] += outputs
            t[2] += off
            t[3] = max(t[3], worst)
            if verdict == "limit":
                limits += 1
            if verdict == "wrong":
                failures.append(detail)
            elif off and key[0] not in examples:
                examples[key[0]] = detail
    kernels = sorted({k[0] for k in tally})
    formats = sorted({(k[1], k[2]) for k in tally}, key=lambda bf: (bf[0], bf[1]))
    print("largest distance from the exact value, in storage units (0.5 is the limit of correct rounding); '.' = not sampled")
    print(f"{'kernel':<28}" + "".join(f"{'Q%d.%d' % (b - f, f):>10}" for b, f in formats) + "   outputs  not nearest")
    exceeded = []
    for name in kernels:
        cells, outs, offs, worst_off = [], 0, 0, mpf(0)
        for b, f in formats:
            t = tally.get((name, b, f))
            if t is None:
                cells.append(f"{'.':>10}")
                continue
            outs += t[1]
            offs += t[2]
            worst_off = max(worst_off, t[3])
            cells.append(f"{mpmath.nstr(t[3], 3):>10}")
        print(f"{name:<28}" + "".join(cells) + f"{outs:>10}{offs:>13}")
        bound = BOUND[ALIAS.get(name, name)]
        # distance from the correctly rounded value is at most distance from exact + 1/2
        if bound == 0 and offs:
            exceeded.append(f"{name}: {offs} output(s) not correctly rounded; {examples.get(name, '')}")
        elif bound and worst_off > bound + mpf(1) / 2:
            exceeded.append(f"{name}: {mpmath.nstr(worst_off, 4)} units from exact, bound {bound}")
    for f in failures[:20]:
        print("FAIL " + f, file=sys.stderr)
    for e in exceeded:
        print("BOUND " + e, file=sys.stderr)
    print(f"{sum(t[0] for t in tally.values())} calls, {len(failures)} wrong outcome(s), {len(exceeded)} kernel(s) over their bound, "
          f"{limits} softmax call(s) refused by the compute tier's documented limit")
    return 1 if failures or exceeded else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 1))
