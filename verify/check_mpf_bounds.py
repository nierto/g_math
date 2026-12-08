#!/usr/bin/env python3
"""Bound-soundness gate for `Mpf` (src/.../transcendental/mpf.rs).

Reads the dump of `verify/src/bin/mpf_bounds.rs` and checks, with mpmath as
the oracle, that every result's exact value lies within the error bound the
result claims:

    |value - exact| <= bound_m * 2^bound_x        (bound "exact": value == exact)

Every correct-rounding claim of the crate rests on these bounds: a rounding
is decided only when the bound keeps the value clear of a rounding boundary.
A bound that is too small misrounds silently, and only on the rare inputs
that also sit near a boundary, so tests of final results seldom see it. This
gate tests the bound itself on every input.

The oracle: each reference is computed twice, at P + 200 and P + 400 bits
(P the precision of the result under test). Their difference bounds the
oracle's own error at the lower precision, so it is far below the error of
the higher one; it is added to the bound as slack. A case whose oracle
slack is not below 2^-64 of the claimed bound is recomputed at higher
precision, and reported as unverified if it stays so.

Also checked: an `Err(Domain)` is only returned when the exact argument is
outside the function's domain.

No floating point is used for any decision (mpmath values and integers only).

Usage: check_mpf_bounds.py <dump.tsv>       exit status 1 on any violation
"""

import sys

import mpmath
from mpmath import mp, mpf

THIRD = 3


def exact_dyadic(n, s):
    """n * 2^s as an mpf, exact at the current precision (callers hold enough)."""
    return mpmath.ldexp(mpf(n), s)


def argument(form, n, s):
    """The exact real the function was applied to, at the current precision."""
    x = exact_dyadic(n, s)
    if form == "d":
        return x
    if form == "t":
        return x / THIRD
    if form == "r":
        return mpmath.sqrt(abs(x))
    raise ValueError(form)


class OutsideDomain(Exception):
    pass


def need(cond):
    if not cond:
        raise OutsideDomain()


def f_ln(x):
    need(x > 0)
    return mpmath.log(x)


def f_ln1p(x):
    need(x > -1)
    return mpmath.log1p(x)


def f_asin(x):
    need(abs(x) <= 1)
    return mpmath.asin(x)


def f_acos(x):
    need(abs(x) <= 1)
    return mpmath.acos(x)


def f_acosh(x):
    need(x >= 1)
    return mpmath.acosh(x)


def f_atanh(x):
    need(abs(x) < 1)
    return mpmath.atanh(x)


def f_sqrt_abs(x):
    return mpmath.sqrt(abs(x))


UNARY = {
    "sqrt": f_sqrt_abs,
    "exp": mpmath.exp,
    "ln": lambda x: f_ln(abs(x)),
    "ln_near_1": f_ln,
    "ln_signed": f_ln,
    "ln1p": f_ln1p,
    "sin": mpmath.sin,
    "cos": mpmath.cos,
    "tan": mpmath.tan,
    "sin_near_half_pi": mpmath.sin,
    "cos_near_half_pi": mpmath.cos,
    "tan_near_half_pi": mpmath.tan,
    "atan": mpmath.atan,
    "asin": f_asin,
    "acos": f_acos,
    "asin_outside": f_asin,
    "sinh": mpmath.sinh,
    "cosh": mpmath.cosh,
    "tanh": mpmath.tanh,
    "asinh": mpmath.asinh,
    "acosh": f_acosh,
    "acosh_any": f_acosh,
    "atanh": f_atanh,
}


def f_div(x, y):
    need(y != 0)
    return x / y


def f_atan2(y, x):
    need(not (x == 0 and y == 0))
    return mpmath.atan2(y, x)


def f_pow_abs(x, y):
    x = abs(x)
    need(x > 0)
    return mpmath.exp(y * mpmath.log(x))


def f_pow(x, y):
    # Mpf::pow is exp(y ln x): defined for a positive base
    need(x > 0)
    return mpmath.exp(y * mpmath.log(x))


BINARY = {
    "add": lambda x, y: x + y,
    "sub": lambda x, y: x - y,
    "mul": lambda x, y: x * y,
    "div": f_div,
    "atan2": f_atan2,
    "pow": f_pow_abs,
    "pow_signed": f_pow,
}

CONSTANT = {
    "pi": lambda: +mpmath.pi,
    "ln2": lambda: mpmath.log(2),
    "euler_gamma": lambda: +mpmath.euler,
}


def reference(name, form, xn, xs, yn, ys, prec):
    """The exact value at `prec` bits; raises OutsideDomain."""
    # the arguments are dyadics of at most 128 bits: exact at any prec >= 128
    with mpmath.workprec(prec):
        if name in CONSTANT:
            return CONSTANT[name]()
        x = argument(form, xn, xs)
        if name in UNARY:
            return UNARY[name](x)
        y = exact_dyadic(yn, ys)
        return BINARY[name](x, y)


def bitlog(v):
    """floor(log2 |v|) of a nonzero mpf, as an integer (no floats)."""
    man, exp = mpmath.frexp(abs(v))  # v = man * 2^exp, 0.5 <= man < 1
    return int(exp) - 1


def main(path):
    violations = []
    unverified = []
    wrong_domain = []
    stats = {}  # (name, limbs) -> [checked, exact_claims, max_bound_ulps_log2, min_margin_bits, errs{}]
    total = 0
    with open(path) as fh:
        for line in fh:
            total += 1
            name, limbs, form, xn, xs, yn, ys, status, neg, hexm, e, bm, bx = line.rstrip("\n").split("\t")
            limbs, xn, xs, yn, ys, e = int(limbs), int(xn), int(xs), int(yn), int(ys), int(e)
            P = 64 * limbs
            st = stats.setdefault((name, limbs), [0, 0, None, None, {}])
            where = f"{name} at {limbs} limbs, form {form}, x = {xn} * 2^{xs}, y = {yn} * 2^{ys}"

            if status != "ok":
                st[4][status] = st[4].get(status, 0) + 1
                if status == "Domain":
                    # a Domain error must be true of the exact argument
                    try:
                        reference(name, form, xn, xs, yn, ys, P + 400)
                        wrong_domain.append(where)
                    except OutsideDomain:
                        pass
                continue

            prec_lo, prec_hi = P + 200, P + 400
            for attempt in range(8):
                try:
                    y_lo = reference(name, form, xn, xs, yn, ys, prec_lo)
                    y_hi = reference(name, form, xn, xs, yn, ys, prec_hi)
                except OutsideDomain:
                    violations.append(where + ": returned a value, but the exact argument is outside the domain")
                    y_hi = None
                    break
                with mpmath.workprec(prec_hi + 64):
                    value = mpmath.ldexp(mpf(int(hexm, 16)), e - P + 1)
                    if neg == "1":
                        value = -value
                    diff = abs(value - y_hi)
                    oracle = 2 * abs(y_lo - y_hi) + mpmath.ldexp(abs(y_hi), -(prec_hi - 8))
                    if bm == "exact":
                        bound = mpf(0)
                        resolved = True
                    else:
                        bound = mpmath.ldexp(mpf(int(bm)), int(bx))
                        # the oracle must be far finer than the bound it judges
                        resolved = oracle <= mpmath.ldexp(bound, -64)
                    if resolved:
                        break
                prec_lo, prec_hi = prec_hi, 2 * prec_hi
            else:
                unverified.append(where)
                continue
            if y_hi is None:
                continue

            st[0] += 1
            with mpmath.workprec(prec_hi + 64):
                if bm == "exact":
                    st[1] += 1
                    if diff > oracle:
                        violations.append(f"{where}: claimed exact, off by 2^{bitlog(diff)}")
                    continue
                if diff > bound + oracle:
                    violations.append(f"{where}: |value - exact| = 2^{bitlog(diff)} beyond the bound 2^{bitlog(bound)}")
                    continue
                # the bound in units of the result's last place, log2
                ulps = bitlog(bound) + 1 - (e - P + 1)
                if st[2] is None or ulps > st[2]:
                    st[2] = ulps
                # how many bits of room the true error left below the bound
                room = bitlog(bound) - bitlog(diff) if diff != 0 else None
                if room is not None and (st[3] is None or room < st[3]):
                    st[3] = room

    names = sorted({k[0] for k in stats})
    caps = sorted({k[1] for k in stats})
    print(f"{total} cases read from {path}")
    print("per function: checked / claimed exact / widest bound (log2 units in the last place) / least room (bits) / errors")
    for name in names:
        checked = exact = 0
        widest = room = None
        errs = {}
        for limbs in caps:
            st = stats.get((name, limbs))
            if not st:
                continue
            checked += st[0]
            exact += st[1]
            if st[2] is not None and (widest is None or st[2] > widest):
                widest = st[2]
            if st[3] is not None and (room is None or st[3] < room):
                room = st[3]
            for k, v in st[4].items():
                errs[k] = errs.get(k, 0) + v
        err_text = ", ".join(f"{k} {v}" for k, v in sorted(errs.items())) or "-"
        print(f"  {name:18} {checked:7} {exact:7} {str(widest):>5} {str(room):>5}   {err_text}")
    by_cap = {}
    for (name, limbs), st in stats.items():
        by_cap[limbs] = by_cap.get(limbs, 0) + st[0]
    print("checked per capacity (limbs): " + ", ".join(f"{k}: {v}" for k, v in sorted(by_cap.items())))

    for title, items in (("VIOLATION", violations), ("WRONG DOMAIN ERROR", wrong_domain), ("UNVERIFIED (oracle not finer than the bound)", unverified)):
        for item in items[:40]:
            print(f"{title}: {item}")
        if len(items) > 40:
            print(f"{title}: ... and {len(items) - 40} more")
    print(f"violations {len(violations)}, wrong domain errors {len(wrong_domain)}, unverified {len(unverified)}")
    return 1 if (violations or wrong_domain or unverified) else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
