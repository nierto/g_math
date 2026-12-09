#!/usr/bin/env python3
"""Correct-rounding and margin gate for `Fixed<S, F>` on sampled arguments.

Reads the dump of `verify/src/bin/fixed_samples.rs` and checks, with mpmath
as the oracle:

1. Results. Each `ok` result is the storage value nearest the exact one (a
   tie goes toward +infinity). `DomainError` is returned exactly when the
   argument is outside the function's domain, `TierOverflow` exactly when
   the correctly rounded value is outside the word. No call panics.

2. Margins. A transcendental computes one tier above storage and rounds that
   value to storage when it lies farther from a rounding boundary than a
   margin, `(floor(|value|) + 1) * 2^shift + 4` compute units; otherwise a
   slower path of about 1000 bits decides. The margins were calibrated by
   measurement, not derived. For every call the compute tier decided, its
   value must be within its margin of the exact one. The report gives, per
   function and format, how much of the margin the worst case used and how
   often the compute tier decided.

The oracle: each reference is computed at two precisions 200 bits apart;
their difference bounds the oracle's own error, and a case too close to call
is recomputed at higher precision. A result still on a rounding boundary
after that is a tie when the function can have one (pow, sqrt) and
unverified otherwise.

No floating point is used for any decision (mpmath values and integers only).

Usage: check_fixed_samples.py <dump.tsv> [jobs]     exit status 1 on any failure
"""

import sys
from multiprocessing import Pool

import mpmath
from mpmath import mp, mpf

ATTEMPTS = 6
# Functions whose value at a dyadic argument can be exactly half way between
# two storage values. The others are transcendental there.
CAN_TIE = {"pow", "sqrt"}

UNARY = {
    "exp": mpmath.exp, "ln": mpmath.log, "sqrt": mpmath.sqrt,
    "sin": mpmath.sin, "cos": mpmath.cos, "tan": mpmath.tan,
    "atan": mpmath.atan, "asin": mpmath.asin, "acos": mpmath.acos,
    "sinh": mpmath.sinh, "cosh": mpmath.cosh, "tanh": mpmath.tanh,
    "asinh": mpmath.asinh, "acosh": mpmath.acosh, "atanh": mpmath.atanh,
}


def twos(text):
    """A two's complement hex string as an integer."""
    v = int(text, 16)
    bits = 4 * len(text)
    return v - (1 << bits) if v >> (bits - 1) else v


def outside_domain(name, x, y, one):
    """Decided on the raw integers: `one` is the raw of 1."""
    if name == "ln":
        return x <= 0
    if name == "sqrt":
        return x < 0
    if name in ("asin", "acos"):
        return abs(x) > one
    if name == "acosh":
        return x < one
    if name == "atanh":
        return abs(x) >= one
    if name == "atan2":
        return x == 0 and y == 0
    return False


def value(name, x, y, f, prec, magnitude_only=False):
    """The function's exact value at the raw arguments, to `prec` bits."""
    mp.prec = prec
    a = mpmath.ldexp(mpf(x), -f)
    if name == "atan2":
        return mpmath.atan2(a, mpmath.ldexp(mpf(y), -f))
    if name == "pow":
        return mpmath.power(a, mpmath.ldexp(mpf(y), -f))
    if magnitude_only:
        a = abs(a)
    return UNARY[name](a)


def reference(name, x, y, f, prec, magnitude_only=False):
    """(value, bound on its absolute error), from two precisions."""
    lo = value(name, x, y, f, prec, magnitude_only)
    hi = value(name, x, y, f, prec + 200, magnitude_only)
    mp.prec = prec + 200
    return hi, 2 * abs(hi - lo) + mpmath.ldexp(abs(hi), -(prec - 8))


def log2_ratio(num, den):
    """ceil(log2(num / den)) for positive mpf values, as an integer; None for num = 0."""
    if num == 0:
        return None
    q = num / den
    return int(mpmath.ceil(mpmath.log(q, 2)))


def expected_result(name, bits, f, x, y):
    """The oracle's answer for one case: `ok:<hex>`, `err:DomainError`,
    `err:TierOverflow`, or None when the value sits on a rounding boundary at
    every precision tried. Also returns the precision reached."""
    one = 1 << f
    if outside_domain(name, x, y, one):
        return "err:DomainError", bits + f + 200
    top = 1 << (bits - 1)
    prec = bits + f + 200
    for attempt in range(ATTEMPTS):
        v, e = reference(name, x, y, f, prec)
        # far outside the word: no need to round
        if abs(v) - e > mpmath.ldexp(mpf(1), bits - f + 1):
            return "err:TierOverflow", prec
        t = mpmath.ldexp(v, f) + mpmath.mpf(1) / 2
        et = mpmath.ldexp(e, f)
        n = int(mpmath.floor(t))
        if t - n > et and (n + 1) - t > et:
            raw = n
        elif attempt + 1 < ATTEMPTS:
            prec *= 2
            continue
        elif name in CAN_TIE:
            # on a boundary at every precision tried: a tie, toward +infinity
            raw = int(mpmath.nint(t))
        else:
            return None, prec
        return (f"ok:{raw & ((1 << bits) - 1):0{bits // 4}x}" if -top <= raw < top else "err:TierOverflow"), prec
    return None, prec


def check(line):
    """One case -> (key, verdict, detail, stage) with stage = (decided, log2 share of margin) or None."""
    name, bits, f, xh, yh, result, stage = line.rstrip("\n").split("\t")
    bits, f = int(bits), int(f)
    x = twos(xh)
    y = twos(yh) if yh != "-" else 0
    key = (name, bits, f)
    where = f"{name} W={bits} F={f} x={xh}" + (f" y={yh}" if yh != "-" else "")
    if result == "panic":
        return key, "panic", where, None
    expected, prec = expected_result(name, bits, f, x, y)
    if expected == "err:DomainError":
        ok = result == "err:DomainError"
        return key, "ok" if ok else "wrong", f"{where}: outside the domain, got {result}", None
    if expected is None:
        return key, "unverified", f"{where}: on a rounding boundary at {prec} bits", None
    stage_out = None
    if result != expected:
        return key, "wrong", f"{where}: got {result}, expected {expected}", None

    if stage != "-" and result.startswith("ok:"):
        ch, shift, decided = stage.split(":")
        c = twos(ch)
        if decided == "d":
            # asinh is evaluated on |x| and the sign reapplied afterwards
            mag = name == "asinh"
            margin = ((abs(c) >> (2 * f)) + 1 << int(shift)) + 4
            for attempt in range(ATTEMPTS):
                v, e = reference(name, x, y, f, prec, mag)
                err = abs(mpmath.ldexp(v, 2 * f) - c)
                eu = mpmath.ldexp(e, 2 * f)
                if err - eu > margin:
                    return key, "margin", f"{where}: compute tier off by {mpmath.nstr(err, 8)} units, margin {margin}", None
                if err + eu <= margin:
                    stage_out = (True, log2_ratio(err + eu, mpf(margin)))
                    break
                prec *= 2
            else:
                return key, "unverified", f"{where}: compute-tier error within the oracle's slack of the margin", None
        else:
            stage_out = (False, None)
    return key, "ok", "", stage_out


def main(path, jobs):
    with open(path) as fh:
        lines = fh.readlines()
    with Pool(jobs) as pool:
        results = pool.map(check, lines, chunksize=256)

    bad = {"wrong": [], "margin": [], "panic": [], "unverified": []}
    table = {}
    counts = {}
    for key, verdict, detail, stage in results:
        row = table.setdefault(key, {"n": 0, "staged": 0, "decided": 0, "worst": None})
        row["n"] += 1
        if verdict != "ok":
            bad[verdict].append(detail)
            counts[(verdict, key)] = counts.get((verdict, key), 0) + 1
        if stage is not None:
            row["staged"] += 1
            if stage[0]:
                row["decided"] += 1
                if stage[1] is not None and (row["worst"] is None or stage[1] > row["worst"]):
                    row["worst"] = stage[1]

    print(f"{len(lines)} cases read from {path}")
    print("per function and format: cases / reached the compute-tier decision / decided there /")
    print("  worst share of the margin used (log2; 0 = all of it, -3 = an eighth)")
    order = {}
    for (name, bits, f), row in table.items():
        order.setdefault(name, []).append((bits, f, row))
    for name, rows in order.items():
        for bits, f, row in sorted(rows, key=lambda r: (r[0], r[1])):
            worst = "exact" if row["worst"] is None else str(row["worst"])
            print(f"  {name:6} Q{bits - f}.{f:<4} {row['n']:7} {row['staged']:7} {row['decided']:7} {worst:>6}")
    titles = {
        "wrong": "WRONG RESULT", "margin": "MARGIN EXCEEDED",
        "panic": "PANIC", "unverified": "UNVERIFIED",
    }
    for kind, items in bad.items():
        for item in items[:40]:
            print(f"{titles[kind]}: {item}")
        if len(items) > 40:
            print(f"{titles[kind]}: ... and {len(items) - 40} more")
    for (kind, (name, bits, f)), count in sorted(counts.items()):
        print(f"{titles[kind]} count: {name} Q{bits - f}.{f}: {count}")
    print(", ".join(f"{titles[k].lower()} {len(v)}" for k, v in bad.items()))
    return 1 if any(bad.values()) else 0


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) == 3 else 1))
