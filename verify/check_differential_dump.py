#!/usr/bin/env python3
"""Judge every outcome that differs from the published 0.7.2.

    python3 verify/check_differential_dump.py <dump directory> [jobs]

`differential/tests/differential_072_validation.rs` links crates.io 0.7.2
beside this tree and compares the outcome of every call. It was written for
speed-only releases and demanded zero differences. Since 0.7.9 the tree
changes outcomes on purpose (wrong values corrected, panics turned into
errors), so with `GMATH_DIFF_DUMP=<directory>` the gate writes each
difference to `<test>.tsv` (test, function, input, 0.7.2 outcome, new
outcome) and this script decides whether it is a correction:

- a transcendental of `Fixed` (and its `try_` form): the new outcome must be
  exactly what the mpmath oracle of `check_fixed_samples.py` gives, value or
  error; an infallible form panics where the oracle gives an error;
- `inv_sqrt`, `try_inv_sqrt`, `fused::inv_sqrt_sum_sq`,
  `fused::rms_norm_factor_eps_wide`: the new value must be within one unit of
  the exact value and no farther from it than the 0.7.2 value;
- `pow` on a zero or negative base: the contract of `Fixed::pow` (x^0 = 1,
  0^y, integer powers of a negative base exactly rounded, errors otherwise);
- `derived::determinant`: the new outcome must be the nearest value to the
  exact determinant (a singular matrix has determinant zero), or an error
  where that does not fit;
- `derived::inverse`: every entry the nearest value to the exact inverse, or
  an error where the matrix is singular or an entry does not fit;
- the canonical `a ^ b`: the format's maximum (a saturated value) that
  became `TierOverflow`, where the power really is beyond the format;
- anything else: only a panic that became an `Err` is accepted.

Exit 1 when a difference is none of these. Integers and mpmath only.
"""
import ast
import os
import re
import sys
from fractions import Fraction
from multiprocessing import Pool

import mpmath
from mpmath import mp, mpf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_fixed_samples import expected_result  # noqa: E402

FORMATS = {"i32_10": (32, 10), "i32_16": (32, 16), "i32_24": (32, 24), "q32_32": (64, 32), "q64_64": (128, 64),
           "q128_128": (256, 128), "q256_256": (512, 256)}
SCALAR = {"exp", "ln", "sqrt", "sin", "cos", "tan", "atan", "asin", "acos", "sinh", "cosh", "tanh", "asinh", "acosh",
          "atanh", "atan2", "pow"}


def fmt_of(test):
    for key, wf in FORMATS.items():
        if key in test:
            return wf
    raise ValueError(test)


def signed(words, bits):
    v = sum(w << (64 * i) for i, w in enumerate(words)) & ((1 << bits) - 1)
    return v - (1 << bits) if v >> (bits - 1) else v


def outcome(text, bits):
    """-> ("panic",) | ("err", kind) | ("ok", [raw, ...])"""
    if text == "panic":
        return ("panic",)
    m = re.search(r"Err\((\w+)", text)
    if m:
        return ("err", m.group(1))
    raws = []
    for m in re.finditer(r"raw: (?:(-?\d+)|I\d+ \{ words: \[([^\]]*)\] \})", text):
        raws.append(int(m.group(1)) if m.group(1) else signed([int(w) for w in m.group(2).split(",")], bits))
    return ("ok", raws)


def oracle_scalar(name, bits, f, x, y):
    want, _ = expected_result(name, bits, f, x, y)
    if want is None:
        return None
    if want.startswith("err:"):
        return ("err", want[4:])
    v = int(want[3:], 16)
    return ("ok", [v - (1 << bits) if v >> (bits - 1) else v])


def pow_nonpositive(x, y, bits, f, n, fallible, where):
    """`pow` of a zero or negative base, by the contract of `Fixed::pow`:
    x^0 = 1; 0^y = 0 for y > 0, DivisionByZero for y < 0; a negative base with
    an integer exponent is the exact power, rounded to nearest with ties
    toward +infinity; DomainError otherwise. (Through 0.7.8 `try_pow` gave
    DomainError for all of these and `pow` gave 0, 1 or a wrong value.)"""
    one, top = 1 << f, 1 << (bits - 1)
    k, rem = divmod(y, one)
    if y == 0:
        want = ("ok", [one])
    elif x == 0:
        want = ("ok", [0]) if y > 0 else ("err", "DivisionByZero")
    elif rem:
        want = ("err", "DomainError")
    else:
        if abs(k) <= 4096:
            raw = (2 * Fraction(x, one) ** k * one + 1) // 2       # floor(v 2^f + 1/2), exact
        else:
            mp.prec = 4 * bits + 400
            mag = mpmath.ldexp(mpmath.exp(k * mpmath.log(mpmath.ldexp(mpf(-x), -f))), f)
            raw = top if mag > mpmath.ldexp(mpf(1), bits) else int(mpmath.floor(mag + mpf(1) / 2)) * (-1 if k % 2 else 1)
        want = ("ok", [int(raw)]) if -top <= raw < top else ("err", "TierOverflow")
    good = n == want if (fallible or want[0] == "ok") else n == ("panic",)
    return ("correction" if good else "REGRESSION"), where + f" | oracle {str(want)[:60]}"


def judge(line):
    test, what, inp, old, new = line.rstrip("\n").split("\t")
    bits, f = fmt_of(test)
    args = ast.literal_eval(inp)
    o, n = outcome(old, bits), outcome(new, bits)
    base = what[4:] if what.startswith("try_") else what
    fallible = what.startswith("try_")
    where = f"{test} {what} {inp[:90]}: 0.7.2 {old[:70]} | now {new[:70]}"

    if base in SCALAR or base == "sinhcosh":
        if base == "sinhcosh":
            parts = [oracle_scalar(g, bits, f, signed(args, bits), 0) for g in ("sinh", "cosh")]
            if None in parts:
                return "unverified", where
            errs = [p for p in parts if p[0] == "err"]
            want = errs[0] if errs else ("ok", parts[0][1] + parts[1][1])
        else:
            two = base in ("pow", "atan2")
            x, y = (signed(args[0], bits), signed(args[1], bits)) if two else (signed(args, bits), 0)
            if base == "pow" and x <= 0:
                return pow_nonpositive(x, y, bits, f, n, fallible, where)
            want = oracle_scalar(base, bits, f, x, y)
            if want is None:
                return "unverified", where
        if want[0] == "err":
            good = n == want if fallible else n == ("panic",)
        else:
            good = n == want
        return ("correction" if good else "REGRESSION"), where + f" | oracle {want}"

    if base in ("inv_sqrt", "inv_sqrt_sum_sq", "rms_norm_factor_eps_wide"):
        if o[0] != "ok" or n[0] != "ok":
            return "REGRESSION", where
        mp.prec = 4 * bits + 400
        real = lambda words: mpmath.ldexp(mpf(signed(words, bits)), -f)
        if base == "inv_sqrt":
            radicand = real(args)
        else:
            xs = [real(w) for w in args[0]]
            radicand = sum(v * v for v in xs)
            if base == "rms_norm_factor_eps_wide":
                # the epsilon is a Q64.64 value brought to the compute tier's 2F
                # fraction bits, nearest with ties toward +infinity
                eps = mpmath.floor(mpmath.ldexp(mpf(args[2]), 2 * f - 64) + mpf(1) / 2)
                radicand = radicand / len(xs) + mpmath.ldexp(eps, -2 * f)
        exact = mpmath.ldexp(1 / mpmath.sqrt(radicand), f)
        d_new, d_old = abs(exact - n[1][0]), abs(exact - o[1][0])
        good = d_new <= 1 and d_new <= d_old
        return ("correction" if good else "REGRESSION"), where + f" | off by {mpmath.nstr(d_new, 4)} (was {mpmath.nstr(d_old, 4)})"

    if what == "div/mul/pow":
        # canonical a / b, a * b, a ^ b on two literals. Through 0.7.8 a power
        # far beyond the format came back as the format's maximum (the exact
        # stage answered "undecided" and the saturated compute-tier value
        # stood); since 0.7.9 it is TierOverflow. Only that component may
        # differ, and only where a ^ b really is beyond the format.
        olds, news = re.findall(r"Ok\(\"[^\"]*\"\)|Err\(\w+\)", old), re.findall(r"Ok\(\"[^\"]*\"\)|Err\(\w+\)", new)
        lit = lambda t: mpf(int(t, 16)) if t.lower().startswith("0x") else mpf(t)
        mp.prec = 400
        a, b = lit(args[0]), lit(args[1])
        beyond = a > 0 and b * mpmath.log(a) > (bits - f) * mpmath.log(2)
        good = len(olds) == 3 and len(news) == 3 and olds[:2] == news[:2] and news[2] == "Err(TierOverflow)" and beyond
        return ("correction" if good else "REGRESSION"), where + f" | a^b beyond the format: {beyond}"
    if what == "inverse":
        # correctly rounded since 0.7.9: every entry must be the nearest value
        # to the exact inverse of the n x n matrix the gate builds from the
        # first n * n values; an error where the matrix is singular or an
        # entry does not fit
        raws = [signed(w, bits) for w in args[0]]
        size = max(k for k in range(1, 6) if k * k <= len(raws))
        m = [[Fraction(raws[i * size + j], 1 << f) for j in range(size)] + [Fraction(int(i == j)) for j in range(size)] for i in range(size)]
        singular = False
        for c in range(size):
            pivot = next((r for r in range(c, size) if m[r][c] != 0), None)
            if pivot is None:
                singular = True
                break
            m[c], m[pivot] = m[pivot], m[c]
            inv = 1 / m[c][c]
            m[c] = [v * inv for v in m[c]]
            for r in range(size):
                if r != c and m[r][c] != 0:
                    k = m[r][c]
                    m[r] = [v - k * w for v, w in zip(m[r], m[c])]
        top = 1 << (bits - 1)
        if singular:
            good, want = n[0] in ("err", "panic"), "singular"
        else:
            want = []
            for i in range(size):
                for j in range(size):
                    q = m[i][size + j] * (1 << f)
                    want.append((2 * q.numerator + q.denominator) // (2 * q.denominator))
            good = (n == ("ok", want)) if all(-top <= v < top for v in want) else n[0] in ("err", "panic")
        return ("correction" if good else "REGRESSION"), where + f" | exact {str(want)[:60]}"
    if what == "determinant":
        # correctly rounded since 0.7.9 (exact fraction-free elimination; a
        # singular matrix has determinant zero, through 0.7.8 the
        # factorisation's DivisionByZero): the new outcome must be the nearest
        # value to the exact determinant of the n x n matrix the gate builds
        # from the first n * n values, or an error where that does not fit
        raws = [signed(w, bits) for w in args[0]]
        size = max(k for k in range(1, 6) if k * k <= len(raws))
        m = [[Fraction(raws[i * size + j], 1 << f) for j in range(size)] for i in range(size)]
        det = Fraction(1)
        for c in range(size):
            pivot = next((r for r in range(c, size) if m[r][c] != 0), None)
            if pivot is None:
                det = Fraction(0)
                break
            if pivot != c:
                m[c], m[pivot] = m[pivot], m[c]
                det = -det
            det *= m[c][c]
            for r in range(c + 1, size):
                k = m[r][c] / m[c][c]
                m[r] = [v - k * w for v, w in zip(m[r], m[c])]
        q = det * (1 << f)
        want = (2 * q.numerator + q.denominator) // (2 * q.denominator)
        top = 1 << (bits - 1)
        good = (n == ("ok", [want])) if -top <= want < top else n[0] in ("err", "panic")
        return ("correction" if good else "REGRESSION"), where + f" | exact {want}"
    if o == ("panic",) and n[0] == "err":
        return "correction", where
    return "REGRESSION", where


def main(directory, jobs):
    lines = []
    for name in sorted(os.listdir(directory)):
        if name.endswith(".tsv"):
            lines += [l for l in open(os.path.join(directory, name), encoding="utf-8") if l.count("\t") == 4]
    tally, bad = {}, []
    with Pool(jobs) as pool:
        for (verdict, detail), line in zip(pool.imap(judge, lines, chunksize=16), lines):
            what = line.split("\t")[1]
            tally.setdefault(what, {}).setdefault(verdict, 0)
            tally[what][verdict] += 1
            if verdict != "correction":
                bad.append(f"{verdict}: {detail}")
    for what in sorted(tally):
        print(f"{what:<28}" + "  ".join(f"{k} {v}" for k, v in sorted(tally[what].items())))
    for b in bad[:40]:
        print(b, file=sys.stderr)
    print(f"{len(lines)} differences from 0.7.2, {len(lines) - len(bad)} verified corrections, {len(bad)} not")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 1))
