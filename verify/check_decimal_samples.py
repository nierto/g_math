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
    neg, mag, scale = (num < 0) != (scale < 0), abs(num), abs(scale)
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
    b = ints(groups[1])[0] if len(groups) > 1 and groups[1] not in ("HalfEven", "HalfUp") else None
    x = a[0]
    trunc_div = lambda p, q: abs(p) // abs(q) * (1 if (p < 0) == (q < 0) else -1)
    if name == "rem":
        return None if b == 0 else [x - b * trunc_div(x, b)]
    if name == "integer_part":
        q = trunc_div(x, scale)
        return [q] if -(1 << 63) <= q < (1 << 63) else None
    if name == "fractional_part":
        r = abs(x) % scale
        return [r] if r < (1 << 64) else None
    if name == "abs":
        return [abs(x)]
    if name == "named_multiply":
        return [rounded(x * b, scale, "HalfEven")] * 3
    if name == "named_add":
        return [x + b]
    if name == "named_subtract":
        return [x - b]
    if name == "named_negate":
        return [-x]
    if name == "named_divide":
        return None if b == 0 else [rounded(x * scale, b, "HalfEven")]
    if name.startswith("convert_to_"):
        nd = int(name.rsplit("_", 1)[1])
        if nd >= d:
            return [x * 10 ** (nd - d)]
        q, r = divmod(abs(x), 10 ** (d - nd))
        return None if r else [q if x >= 0 else -q]
    raise ValueError(name)


def main():
    tally = defaultdict(lambda: [0, 0, 0, 0])  # calls, values, refused where it does not fit, wrong
    failures = []
    for line in open(sys.argv[1], encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        name, d, groups, result = parts[0], int(parts[1]), parts[2:-1], parts[-1]
        t = tally[(name, d)]
        t[0] += 1
        if name.endswith("_pair"):
            # a fused pair must equal the two separate functions, which the
            # decimal corpus gates
            if result == "same":
                t[1] += 1
            else:
                t[3] += 1
                failures.append(f"{name} D={d} {groups[0][:60]}: {result[:160]}")
            continue
        want = expected(name, groups, d)
        if want is None:
            # no value exists (zero divisor, a part outside its integer type, a lossy scale change)
            if result == "panic" or result.startswith("err:"):
                t[2] += 1
            else:
                t[3] += 1
                failures.append(f"{name} D={d} {' | '.join(g[:60] for g in groups)}: a value ({result[:60]}) where none exists")
            continue
        fits = all(LO <= v <= HI for v in want)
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
