#!/usr/bin/env python3
"""Check a `decimal_samples` dump in exact integers.

Every function of DecimalVector<D> and DecimalMatrix<D> is either exact (sums,
differences, negation, trace) or one rounding of an exact value (products at
scale 10^(2D) rounded to 10^D half to even or half away from zero; the length,
the nearest integer to the root of the exact sum of squares). The expected raw
result is computed with Python integers; a result outside the i128 word must be
an error, and an error where the result fits is a failure.

Usage: check_decimal_samples.py <dump.tsv>
"""
import sys
from collections import defaultdict
from math import isqrt

LO, HI = -(1 << 127), (1 << 127) - 1


def rounded(num, scale, mode):
    """num / scale to the nearest integer; ties to even or away from zero."""
    neg, mag = num < 0, abs(num)
    q, rem = divmod(mag, scale)
    if 2 * rem > scale or (2 * rem == scale and (mode == "HalfUp" or q & 1)):
        q += 1
    return -q if neg else q


def expected(name, groups, d):
    scale = 10 ** d
    ints = lambda g: [] if g == "-" else [int(t) for t in g.split(" ")]
    a = ints(groups[0])
    if name == "vec_add" or name == "mat_add":
        return [x + y for x, y in zip(a, ints(groups[1]))]
    if name == "vec_sub" or name == "mat_sub":
        return [x - y for x, y in zip(a, ints(groups[1]))]
    if name == "vec_neg":
        return [-x for x in a]
    if name == "vec_sum":
        return [sum(a)]
    if name == "vec_scale":
        s = ints(groups[1])[0]
        return [rounded(x * s, scale, groups[2]) for x in a]
    if name == "vec_dot":
        return [rounded(sum(x * y for x, y in zip(a, ints(groups[1]))), scale, groups[2])]
    if name == "vec_length_squared":
        return [rounded(sum(x * x for x in a), scale, "HalfEven")]
    if name == "vec_length":
        s = sum(x * x for x in a)
        k = isqrt(s)
        return [k + 1 if s - k * k > k else k]
    if name == "mat_trace":
        n = int(groups[1][1:])
        return [sum(a[i * n + i] for i in range(n))]
    if name == "mat_mul_vector":
        x, rows, cols, mode = ints(groups[1]), int(groups[2][1:]), int(groups[3][1:]), groups[4]
        return [rounded(sum(a[i * cols + j] * x[j] for j in range(cols)), scale, mode) for i in range(rows)]
    if name == "mat_mul":
        b, rows, cols, k, mode = ints(groups[1]), int(groups[2][1:]), int(groups[3][1:]), int(groups[4][1:]), groups[5]
        return [rounded(sum(a[i * cols + t] * b[t * k + j] for t in range(cols)), scale, mode) for i in range(rows) for j in range(k)]
    raise ValueError(name)


def main():
    tally = defaultdict(lambda: [0, 0, 0, 0])  # calls, values, refused where it does not fit, wrong
    failures = []
    for line in open(sys.argv[1], encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        name, d, groups, result = parts[0], int(parts[1]), parts[2:-1], parts[-1]
        want = expected(name, groups, d)
        fits = all(LO <= v <= HI for v in want)
        t = tally[(name, d)]
        t[0] += 1
        refused = result == "panic" or result.startswith("err:")
        if refused:
            if fits:
                t[3] += 1
                failures.append(f"{name} D={d} {' | '.join(g[:80] for g in groups)}: {result} where the result fits")
            else:
                t[2] += 1
            continue
        got = [int(x) for x in result.split(" ")]
        if not fits or got != want:
            t[3] += 1
            failures.append(f"{name} D={d} {' | '.join(g[:80] for g in groups)}: got {result[:80]}, exact {' '.join(map(str, want))[:80]}")
        else:
            t[1] += 1
    names = sorted({k[0] for k in tally})
    scales = sorted({k[1] for k in tally})
    print(f"{'function':<20}" + "".join(f"{'D=' + str(d):>16}" for d in scales) + "   (correct values / correct refusals / wrong)")
    for n in names:
        print(f"{n:<20}" + "".join(f"{tally[(n, d)][1]:>8}/{tally[(n, d)][2]}/{tally[(n, d)][3]}".rjust(16) for d in scales))
    calls = sum(t[0] for t in tally.values())
    for f in failures[:20]:
        print("FAIL " + f, file=sys.stderr)
    print(f"{calls} calls, {len(failures)} wrong")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
