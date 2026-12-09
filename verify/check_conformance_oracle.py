#!/usr/bin/env python3
"""Check the decimal oracle of the conformance corpus against a second,
independent source: the golden tables of the decimal-scaled crate.

    python3 verify/check_conformance_oracle.py <decimal-scaled checkout> [jobs]

decimal-scaled publishes, per function and scale, `tests/golden/
<fn>_d38_s<scale>.txt`: for each argument the floor of the exact result and
the class of the discarded fraction (Z exact, L below one half, E exactly one
half, G above one half). Their generator and this crate's
`verify/make_conformance.py` share no code. Every line whose function and
scale the corpus covers is recomputed with the corpus oracle and must give
the same half-even result.

Exit 1 on any disagreement. Integers and mpmath only.
"""
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_conformance as corpus  # noqa: E402

FUNCTIONS = ["add", "sub", "mul", "div"] + corpus.DEC_FUNCTIONS
SCALES = corpus.DECIMAL_SCALES


def golden_value(floor, cls):
    if cls in ("Z", "L"):
        return floor
    if cls == "G":
        return floor + 1
    if cls == "E":
        return floor if floor % 2 == 0 else floor + 1
    raise ValueError(cls)


def judge(job):
    name, scale, cols = job
    try:
        ints = [int(c) for c in cols[:-1]]
    except ValueError:
        return name, scale, "skipped", ""
    if len(ints) == 2:
        x, y, floor = ints[0], None, ints[1]
    elif len(ints) == 3:
        x, y, floor = ints
    else:
        return name, scale, "skipped", ""
    if not all(corpus.I128_MIN <= v <= corpus.I128_MAX for v in ([x] if y is None else [x, y])):
        return name, scale, "skipped", ""
    theirs = golden_value(floor, cols[-1])
    ours = corpus.decimal_expected(name, x, y, scale)
    if ours is None:
        return name, scale, "boundary", f"{name} s={scale} x={x} y={y}"
    want = corpus.dec_ok(theirs)
    if ours == want:
        return name, scale, "agree", ""
    return name, scale, "differ", f"{name} s={scale} x={x} y={y}: corpus oracle {ours}, decimal-scaled {want}"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    root = os.path.join(sys.argv[1], "tests", "golden")
    jobs = []
    for name in FUNCTIONS:
        for scale in SCALES:
            path = os.path.join(root, f"{name}_d38_s{scale}.txt")
            if not os.path.isfile(path):
                continue
            for line in open(path, encoding="utf-8"):
                line = line.rstrip("\n")
                if line and not line.startswith("#"):
                    jobs.append((name, scale, line.split("\t")))
    tally, details = {}, []
    with Pool(int(sys.argv[2]) if len(sys.argv) == 3 else 1) as pool:
        for name, scale, verdict, detail in pool.imap(judge, jobs, chunksize=64):
            tally.setdefault((name, scale), {}).setdefault(verdict, 0)
            tally[(name, scale)][verdict] += 1
            if detail:
                details.append((verdict, detail))
    total = {}
    for (name, scale), t in sorted(tally.items()):
        for k, v in t.items():
            total[k] = total.get(k, 0) + v
        print(f"{name:<6} s={scale:<3} " + "  ".join(f"{k} {v}" for k, v in sorted(t.items())))
    print("total: " + "  ".join(f"{k} {v}" for k, v in sorted(total.items())))
    bad = [d for v, d in details if v in ("differ", "boundary")]
    for d in bad[:20]:
        print("  " + d, file=sys.stderr)
    if total.get("differ", 0) or total.get("boundary", 0) or not total.get("agree", 0):
        sys.exit(1)
    print("the corpus oracle and the decimal-scaled golden tables agree")


if __name__ == "__main__":
    main()
