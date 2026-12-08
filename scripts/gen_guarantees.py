#!/usr/bin/env python3
"""Generate GUARANTEES.md: one guarantee class per public item, with the gate
that backs it.

Inputs: PUBLIC_API.md (the generated index of the public surface) and
scripts/guarantees.rules (the registry: which class each item claims and
which test backs the claim).

    python3 scripts/gen_guarantees.py            write GUARANTEES.md
    python3 scripts/gen_guarantees.py --check    fail if it is stale

Either way the run fails when
  - a public function, method or re-export matches no rule (types, traits,
    aliases and constants that `PUBLIC_API.md` lists by kind are classed
    "type" without one),
  - a rule matches no item (a stale rule),
  - a claim stronger than "deterministic" names no gate,
  - a gate file does not exist, is not part of a test target, or never
    names the item it is cited for,
  - a "bounded" claim states no bound.

"Names the item" is a text check: the gate must contain the item's name as a
call (`name(`, `name::<`; `try_name(` also counts for `name`, the infallible
form being the fallible one plus a panic) or, for constants and types, as a
word. A rule can
cite `file#token` to name a different witness (an operator, a wrapper). The
check proves that a claim points at a test that exercises the item; it does
not prove what the test asserts. That was read by hand when the rule was
written (see docs/design/GUARANTEES.md).

Text and integers only.
"""
import fnmatch
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = os.path.join(ROOT, "PUBLIC_API.md")
RULES = os.path.join(ROOT, "scripts", "guarantees.rules")
OUT = os.path.join(ROOT, "GUARANTEES.md")

CLASSES = {
    "exact": "Exact",
    "rounded": "Correctly rounded",
    "enclosure": "Enclosure",
    "bounded": "Bounded",
    "deterministic": "Deterministic only",
    "structural": "Structural",
    "type": "Type",
}
TYPE_KINDS = ("const", "enum", "struct", "trait", "type")
TYPE_RULE = {"line": 0, "cls": "type", "detail": "", "gates": [], "used": 0}
NEEDS_GATE = ("exact", "rounded", "enclosure", "bounded")
ORDER = ["exact", "rounded", "enclosure", "bounded", "deterministic", "structural", "type"]

LEGEND = [
    ("Exact", "The result is the mathematical value: no rounding happens (integer predicates, exact sums, lossless conversions and encodings), or an error is returned."),
    ("Correctly rounded", "The result is the exact value rounded once by the stated rule. The rule is in the third column."),
    ("Enclosure", "The returned interval contains the exact value."),
    ("Bounded", "The result is within the stated distance of the exact value (or of the stated discrete scheme) on the gated inputs. The bound is measured against an independent reference; it is not proven."),
    ("Deterministic only", "Same input, same bytes on every build (CONTRACT.md section 2); no accuracy claim is made. The third column says what a test does check, if anything."),
    ("Structural", "Construction, access, shape, iteration, layout: no arithmetic on values, nothing to round."),
    ("Type", "A type, trait, alias or constant; the claims sit on its methods."),
]


def parse_api():
    """[(section, type, name, kind)] in the order of PUBLIC_API.md."""
    items, sec, typ, mode = [], None, "", None
    row = re.compile(r"\| `([^`]+)` \| (.*) \|$")
    for line in open(API, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("## "):
            sec, typ, mode = line[3:], "", "free"
        elif line.startswith("### "):
            typ, mode = line[4:], "method"
        elif line.startswith("**Re-exports**"):
            mode = "reexport"
        else:
            m = row.match(line)
            if not m or sec is None:
                continue
            name, rest = m.group(1), m.group(2)
            if mode == "free":
                kind = rest.split(" | ", 1)[0]
            else:
                kind = mode
            items.append((sec, typ, name, kind))
    return items


def parse_rules():
    rules = []
    for n, line in enumerate(open(RULES, encoding="utf-8"), 1):
        line = line.rstrip("\n")
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) != 6:
            sys.exit(f"guarantees.rules:{n}: expected 6 fields separated by '|', found {len(parts)}")
        sec, typ, names, cls, detail, gates = parts
        if cls not in CLASSES:
            sys.exit(f"guarantees.rules:{n}: unknown class '{cls}'")
        rules.append({
            "line": n, "sec": sec, "typ": typ, "names": names.split(), "cls": cls,
            "detail": detail, "gates": gates.split(), "used": 0,
        })
    return rules


def rule_matches(rule, sec, typ, name):
    if not fnmatch.fnmatchcase(sec, rule["sec"]):
        return False
    if rule["typ"] == "-":
        if typ:
            return False
    elif rule["typ"] != "*" and rule["typ"] != typ:
        return False
    return any(fnmatch.fnmatchcase(name, pat) for pat in rule["names"])


_wired = None


def wired_tests():
    """Test files that some test target compiles."""
    global _wired
    if _wired is None:
        _wired = set()
        cargo = open(os.path.join(ROOT, "Cargo.toml"), encoding="utf-8").read()
        for target in re.findall(r'path = "tests/([a-z0-9_]+\.rs)"', cargo):
            _wired.add(target)
            body = open(os.path.join(ROOT, "tests", target), encoding="utf-8").read()
            _wired.update(re.findall(r'#\[path = "([a-z0-9_]+\.rs)"\]', body))
    return _wired


_text = {}


def gate_text(path):
    if path not in _text:
        full = os.path.join(ROOT, path)
        _text[path] = open(full, encoding="utf-8").read() if os.path.isfile(full) else None
    return _text[path]


def check_gate(gate, name):
    """None if the gate backs `name`, else the reason it does not."""
    path, _, token = gate.partition("#")
    if "/" not in path:
        path = "tests/" + path
    text = gate_text(path)
    if text is None:
        return f"{path} does not exist"
    if path.startswith("tests/") and os.path.basename(path) not in wired_tests():
        return f"{path} is not part of any test target"
    if token:
        return None if token in text else f"{path} does not contain '{token}'"
    if name[0].islower():
        # `try_name(` also backs `name`: the infallible form of a method is
        # its fallible twin plus a panic on the error
        pat = r"(?<![A-Za-z0-9_])(try_)?" + re.escape(name) + r"\s*(::<[^>]*>)?\s*\("
    else:
        pat = r"(?<![A-Za-z0-9_])" + re.escape(name) + r"(?![A-Za-z0-9_])"
    return None if re.search(pat, text) else f"{path} never names `{name}`"


def failure_modes():
    """Lookup for the "On failure" column, from the source scan and the
    exemption list of the panic sweep (verify/check_panic_sweep.py)."""
    sys.path.insert(0, os.path.join(ROOT, "verify"))
    import check_panic_sweep as sweep
    functions = sweep.public_functions()
    may_panic, _ = sweep.read_exempt()
    by_name = {}
    for fid in functions:
        owner, name = fid.split("::")
        by_name.setdefault(name, []).append(owner)

    def mode(typ, name, kind):
        if kind in TYPE_KINDS:
            return ""
        owners = [typ] if typ else [o for o in by_name.get(name, []) if o[:1].islower()]
        fid = next((f"{o}::{name}" for o in owners if f"{o}::{name}" in functions), None)
        if fid is None:
            return ""
        _, fallible, says_panic = functions[fid]
        if fallible:
            return "error; **may still panic**" if fid in may_panic else "error"
        owner = fid.split("::")[0]
        if f"{owner}::try_{name}" in functions:
            return f"panics; `try_{name}` returns the error"
        return "panics (documented), no fallible form" if says_panic else ""
    return mode


def main():
    items, rules, errors = parse_api(), parse_rules(), []
    mode = failure_modes()
    rows = []
    for sec, typ, name, kind in items:
        hit = None
        for rule in rules:
            if rule_matches(rule, sec, typ, name):
                hit = rule
        where = f"{sec} :: {typ + '::' if typ else ''}{name}"
        if hit is None and kind in TYPE_KINDS:
            hit = TYPE_RULE
        if hit is None:
            errors.append(f"no rule for {where}")
            continue
        hit["used"] += 1
        cls = hit["cls"]
        if cls in NEEDS_GATE and not hit["gates"]:
            errors.append(f"rules:{hit['line']}: '{cls}' claim without a gate ({where})")
        if cls == "bounded" and not hit["detail"]:
            errors.append(f"rules:{hit['line']}: 'bounded' claim without a bound ({where})")
        for gate in hit["gates"]:
            why = check_gate(gate, name)
            if why:
                errors.append(f"rules:{hit['line']}: {where}: {why}")
        rows.append((sec, typ, name, kind, hit))
    for rule in rules:
        if rule["used"] == 0:
            errors.append(f"rules:{rule['line']}: matches no public item (stale rule)")
    if errors:
        for e in errors:
            print("error: " + e, file=sys.stderr)
        sys.exit(f"{len(errors)} error(s); GUARANTEES.md not written")

    out = []
    w = out.append
    w("# Guarantees\n")
    w("Generated by `scripts/gen_guarantees.py` from `PUBLIC_API.md` and `scripts/guarantees.rules`. Do not edit by hand. Regenerate with: `python3 scripts/gen_guarantees.py`\n")
    w("One row per public item of the surface `PUBLIC_API.md` lists: the strongest claim the crate makes for it, and the gate that backs the claim. A claim stronger than \"deterministic only\" must name a test that is part of a test target and exercises the item, or generation fails (CI job `guarantees`). What each class means, how the classes were assigned and what the check cannot see are in [docs/design/GUARANTEES.md](docs/design/GUARANTEES.md).\n")
    w("The last column says what the item does when it cannot return a value: `error` (it returns `Result` or `Option`; CONTRACT.md section 8 says it then never panics for any value of its arguments, and `verify/panic_sweep` checks that), `error; may still panic` (it returns `Result` but the sweep has seen it panic: a known breach, listed in `verify/panic_sweep.exempt`), `panics` with the fallible twin to call instead, or `panics (documented), no fallible form`. Blank: the item has no failure path the scan can see. The column is read from signatures and doc comments; it does not prove that a blank item cannot panic.\n")
    w("| Class | Meaning |\n| --- | --- |")
    for title, meaning in LEGEND:
        w(f"| {title} | {meaning} |")
    w("")

    sections = []
    for sec, *_ in rows:
        if sec not in sections:
            sections.append(sec)
    w("## Summary\n")
    w("| Section | " + " | ".join(CLASSES[c] for c in ORDER) + " | Items |")
    w("| --- |" + " ---: |" * (len(ORDER) + 1))
    total = {c: 0 for c in ORDER}
    for sec in sections:
        count = {c: 0 for c in ORDER}
        for s, _, _, _, rule in rows:
            if s == sec:
                count[rule["cls"]] += 1
        for c in ORDER:
            total[c] += count[c]
        w(f"| {sec} | " + " | ".join(str(count[c]) for c in ORDER) + f" | {sum(count.values())} |")
    w("| **All** | " + " | ".join(f"**{total[c]}**" for c in ORDER) + f" | **{sum(total.values())}** |")
    w("")

    for sec in sections:
        w(f"## {sec}\n")
        w("| Item | Class | Rule, bound or note | Gate | On failure |")
        w("| --- | --- | --- | --- | --- |")
        for s, typ, name, kind, rule in rows:
            if s != sec:
                continue
            label = f"`{typ}::{name}`" if typ else f"`{name}`"
            gates = ", ".join("`" + g.partition("#")[0] + "`" for g in rule["gates"])
            w(f"| {label} | {CLASSES[rule['cls']]} | {rule['detail']} | {gates} | {mode(typ, name, kind)} |")
        w("")
    text = "\n".join(out)

    if "--check" in sys.argv:
        current = open(OUT, encoding="utf-8").read() if os.path.isfile(OUT) else ""
        if current != text:
            sys.exit("GUARANTEES.md is stale. Run: python3 scripts/gen_guarantees.py")
        print(f"GUARANTEES.md is up to date ({len(rows)} items)")
    else:
        open(OUT, "w", encoding="utf-8").write(text)
        print(f"wrote GUARANTEES.md ({len(rows)} items: " + ", ".join(f"{total[c]} {c}" for c in ORDER) + ")")


if __name__ == "__main__":
    main()
