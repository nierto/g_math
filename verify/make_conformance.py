#!/usr/bin/env python3
"""Write the conformance corpus (conformance/, format in its README).

    python3 verify/make_conformance.py <fixed_samples dump> [jobs]

Every expected value is computed here, by mpmath or by exact integer
arithmetic; nothing in the corpus is copied from what the library returned.
The dump only supplies the binary arguments (`verify/src/bin/fixed_samples.rs`
draws them from the whole word and from near the hard places); its results
column is ignored.

Binary formats: the 17 transcendentals of the dump, plus add, sub, mul, div
and neg on the argument pairs of its `pow` lines. Decimal scales 2, 9, 19 and
28: arithmetic and 16 transcendentals on arguments drawn here from a seeded
generator, inside the domain the README states.

A case whose value sits on a rounding boundary at every precision tried is
left out (counted on stderr). Integers and mpmath only; no floats.
"""
import hashlib
import os
import random
import sys
from multiprocessing import Pool

import mpmath
from mpmath import mp, mpf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_fixed_samples as oracle  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "conformance")
VERSION = 1
DECIMAL_SEED = 20261209
DECIMAL_SCALES = (2, 9, 19, 28)
DECIMAL_CASES = 250
I128_MIN, I128_MAX = -(1 << 127), (1 << 127) - 1


# ---------------------------------------------------------------------------
# Binary formats
# ---------------------------------------------------------------------------

def hexword(raw, bits):
    return f"{raw & ((1 << bits) - 1):0{bits // 4}x}"


def fits(raw, bits):
    return -(1 << (bits - 1)) <= raw < (1 << (bits - 1))


def nearest_ties_up(num, den):
    """floor(num / den + 1/2) for den > 0, exact."""
    return (2 * num + den) // (2 * den)


def binary_arithmetic(bits, f, x, y):
    """[(fn, x, y or None, expected)] for one argument pair."""
    ok = lambda raw: f"ok:{hexword(raw, bits)}" if fits(raw, bits) else "err:TierOverflow"
    out = [("add", x, y, ok(x + y)), ("sub", x, y, ok(x - y)), ("neg", x, None, ok(-x))]
    out.append(("mul", x, y, ok(nearest_ties_up(x * y, 1 << f))))
    if y == 0:
        out.append(("div", x, y, "err:DivisionByZero"))
    else:
        num, den = (x << f, y) if y > 0 else (-(x << f), -y)
        out.append(("div", x, y, ok(nearest_ties_up(num, den))))
    return out


def binary_case(line):
    name, bits, f, xh, yh, _result, _stage = line.rstrip("\n").split("\t")
    bits, f = int(bits), int(f)
    x = oracle.twos(xh)
    y = oracle.twos(yh) if yh != "-" else None
    expected, _ = oracle.expected_result(name, bits, f, x, y if y is not None else 0)
    rows = [] if expected is None else [(name, x, y, expected)]
    if name == "pow":
        rows += binary_arithmetic(bits, f, x, y)
    return bits, f, rows, expected is None


# ---------------------------------------------------------------------------
# Decimal scales
# ---------------------------------------------------------------------------

DEC_UNARY = dict(oracle.UNARY)
DEC_FUNCTIONS = list(DEC_UNARY) + ["atan2"]


def dec_outside_domain(name, x, y, scale):
    if name == "ln":
        return x <= 0
    if name == "sqrt":
        return x < 0
    if name in ("asin", "acos"):
        return abs(x) > scale
    if name == "acosh":
        return x < scale
    if name == "atanh":
        return abs(x) >= scale
    if name == "atan2":
        return x == 0 and y == 0
    return False


def dec_value(name, x, y, d, prec):
    mp.prec = prec
    a = mpf(x) / mpf(10) ** d
    if name == "atan2":
        return mpmath.atan2(a, mpf(y) / mpf(10) ** d)
    return DEC_UNARY[name](a)


def half_even(num, den):
    """num / den rounded half to even, den > 0, exact."""
    q, r = divmod(num, den)
    if 2 * r > den or (2 * r == den and q % 2 == 1):
        q += 1
    return q


def dec_ok(raw):
    return f"ok:{raw}" if I128_MIN <= raw <= I128_MAX else "err:TierOverflow"


def decimal_expected(name, x, y, d):
    scale = 10 ** d
    if name == "add":
        return dec_ok(x + y)
    if name == "sub":
        return dec_ok(x - y)
    if name == "mul":
        return dec_ok(half_even(x * y, scale))
    if name == "div":
        if y == 0:
            return "err:DivisionByZero"
        num, den = (x * scale, y) if y > 0 else (-x * scale, -y)
        return dec_ok(half_even(num, den))
    if dec_outside_domain(name, x, y, scale):
        return "err:DomainError"
    prec = 600
    for _ in range(5):
        lo = dec_value(name, x, y, d, prec)
        hi = dec_value(name, x, y, d, prec + 200)
        mp.prec = prec + 200
        err = 2 * abs(hi - lo) + mpmath.ldexp(abs(hi), -(prec - 8))
        if abs(hi) - err > mpf(2) ** 127 / mpf(10) ** d:
            return "err:TierOverflow"
        t = hi * mpf(10) ** d
        et = err * mpf(10) ** d
        n = int(mpmath.floor(t))
        frac = t - n
        # an exactly representable value (sqrt of a square, exp(0)): the
        # error bound is then far below the distance to the half
        if abs(frac - mpf(1) / 2) > et:
            return dec_ok(n + 1 if frac > mpf(1) / 2 else n)
        prec *= 2
    return None


def decimal_inputs(d, rng):
    """Arguments of magnitude below 1000 (uniform in the number of digits),
    and a few units around 0, 1, -1 and the simple fractions."""
    scale = 10 ** d
    anchors = [0, scale, -scale, scale // 2, -(scale // 2), 2 * scale, scale // 4, 3 * scale, scale // 10]

    def one():
        kind = rng.randrange(4)
        if kind == 0:
            a = anchors[rng.randrange(len(anchors))]
            return a + rng.randrange(-3, 4)
        digits = rng.randrange(1, d + 4)
        m = rng.randrange(10 ** (digits - 1), 10 ** digits)
        return -m if rng.randrange(2) else m
    return one


def decimal_case(job):
    d, name, x, y = job
    return d, name, x, y, decimal_expected(name, x, y, d)


# ---------------------------------------------------------------------------

def write(path, header, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(header)
        fh.write("\n".join(lines) + "\n")


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    jobs = int(sys.argv[2]) if len(sys.argv) == 3 else 1
    skipped = 0
    with Pool(jobs) as pool:
        # binary
        files = {}
        for bits, f, rows, boundary in pool.imap(binary_case, open(sys.argv[1], encoding="utf-8"), chunksize=64):
            skipped += boundary
            for name, x, y, expected in rows:
                files.setdefault((bits, f), []).append(f"{name}\t{hexword(x, bits)}\t{'-' if y is None else hexword(y, bits)}\t{expected}")
        for (bits, f), lines in sorted(files.items()):
            header = (f"# g_math conformance corpus, version {VERSION}. Binary fixed point Q{bits - f}.{f}: a {bits}-bit two's complement\n"
                      f"# word, value = word / 2^{f}. Columns: function, x, y (or -), expected. Words are big-endian hex.\n"
                      f"# Expected: ok:<word>, the exact result rounded to nearest (ties toward +infinity), or err:<kind>.\n")
            write(os.path.join(OUT, "binary", f"Q{bits - f}.{f}.tsv"), header, lines)

        # decimal
        todo = []
        for d in DECIMAL_SCALES:
            rng = random.Random(DECIMAL_SEED * 100 + d)
            draw = decimal_inputs(d, rng)
            for name in ["add", "sub", "mul", "div"] + DEC_FUNCTIONS:
                for _ in range(DECIMAL_CASES):
                    x = draw()
                    y = draw() if name in ("add", "sub", "mul", "div", "atan2") else None
                    todo.append((d, name, x, y))
        dec = {}
        for d, name, x, y, expected in pool.imap(decimal_case, todo, chunksize=32):
            if expected is None:
                skipped += 1
                continue
            dec.setdefault(d, []).append(f"{name}\t{x}\t{'-' if y is None else y}\t{expected}")
        for d, lines in sorted(dec.items()):
            header = (f"# g_math conformance corpus, version {VERSION}. Decimal fixed point at scale {d}: a signed 128-bit integer,\n"
                      f"# value = integer / 10^{d}. Columns: function, x, y (or -), expected. Integers are decimal.\n"
                      f"# Expected: ok:<integer>, the exact result rounded to nearest (ties to even), or err:<kind>.\n")
            write(os.path.join(OUT, "decimal", f"D{d}.tsv"), header, lines)

    # manifest
    entries = []
    for sub in ("binary", "decimal"):
        for name in sorted(os.listdir(os.path.join(OUT, sub))):
            rel = f"{sub}/{name}"
            data = open(os.path.join(OUT, rel), "rb").read()
            cases = sum(1 for l in data.decode().split("\n") if l and not l.startswith("#"))
            entries.append(f"{hashlib.sha256(data).hexdigest()}  {cases:>6}  {rel}")
    with open(os.path.join(OUT, "MANIFEST"), "w", encoding="utf-8") as fh:
        fh.write(f"# version {VERSION}: sha256, cases, file\n" + "\n".join(entries) + "\n")
    with open(os.path.join(OUT, "VERSION"), "w", encoding="utf-8") as fh:
        fh.write(f"{VERSION}\n")
    print("\n".join(entries))
    print(f"{skipped} case(s) left out: on a rounding boundary at every precision tried", file=sys.stderr)


if __name__ == "__main__":
    main()
