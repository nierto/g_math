#!/usr/bin/env python3
"""Check a `ternary_samples` dump in exact integers.

A balanced-ternary fixed-point value with k fraction trits is an integer raw
with value raw / 3^k. Sums and differences are exact. A product is
a b / 3^k rounded to the nearest integer (the scale is odd: no ties); a
quotient is a 3^k / b rounded to the nearest integer, ties toward +infinity.
A result outside the word, or a division by zero, must be an error or a panic;
an error where the result fits is a failure.

Usage: check_ternary_samples.py <dump.tsv>
"""
import sys
from collections import defaultdict

BITS = {40: 128, 80: 256, 160: 512, 320: 1024}


def signed(h, bits):
    v = int(h, 16)
    return v - (1 << bits) if v >> (bits - 1) else v


def nearest(num, den):
    """num / den to the nearest integer, ties toward +infinity."""
    if den < 0:
        num, den = -num, -den
    return (2 * num + den) // (2 * den)


def main():
    tally = defaultdict(lambda: [0, 0, 0, 0])
    failures = []
    for line in open(sys.argv[1], encoding="utf-8"):
        name, k, ha, hb, result = line.rstrip("\n").split("\t")
        k = int(k)
        bits = BITS[k]
        a, b = signed(ha, bits), signed(hb, bits)
        op = name.split("_")[0]
        if op == "add":
            want = a + b
        elif op == "subtract":
            want = a - b
        elif op == "multiply":
            want = nearest(a * b, 3 ** k)
        else:
            want = None if b == 0 else nearest(a * 3 ** k, b)
        fits = want is not None and -(1 << (bits - 1)) <= want < (1 << (bits - 1))
        t = tally[(name, k)]
        t[0] += 1
        refused = result == "panic" or result.startswith("err:")
        where = f"{name} TQ{k}.{k} a={ha[:40]} b={hb[:40]}"
        if refused:
            if fits:
                t[3] += 1
                failures.append(f"{where}: {result} where the result fits")
            else:
                t[2] += 1
        elif not fits:
            t[3] += 1
            failures.append(f"{where}: a value ({result[:40]}) where the result does not exist or does not fit")
        elif signed(result, bits) != want:
            t[3] += 1
            failures.append(f"{where}: got {result[:40]}, off by {signed(result, bits) - want}")
        else:
            t[1] += 1
    print(f"{'function':<20}{'tier':>10}   correct values / correct refusals / wrong")
    for (name, k) in sorted(tally):
        t = tally[(name, k)]
        print(f"{name:<20}{'TQ%d.%d' % (k, k):>10}   {t[1]} / {t[2]} / {t[3]}")
    for f in failures[:20]:
        print("FAIL " + f, file=sys.stderr)
    print(f"{sum(t[0] for t in tally.values())} calls, {len(failures)} wrong")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
