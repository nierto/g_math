#!/usr/bin/env python3
"""Judge a panic sweep (verify/src/bin/panic_sweep.rs) against the panic
contract of CONTRACT.md section 8.

    python3 verify/check_panic_sweep.py <sweep output>

Fails (exit 1) when

  - a function that returns `Result` or `Option` panicked and is not listed
    as `may-panic` in verify/panic_sweep.exempt,
  - a fallible public function found in the source was neither swept nor
    listed as `not-swept` there,
  - the exemption file names a function the source does not have, or one
    that is swept and listed as `not-swept` (a stale line).

It reports, without failing, the `may-panic` functions that did not panic in
this run: either the seed did not reach the case or the function has been
fixed and its line can go.

The list of fallible functions is read from the source: every `pub fn`
(and every method of a crate trait implemented for a public type) whose
return type starts with `Result` or `Option`, in the files that
scripts/gen-public-api.rs scans plus the canonical evaluator. The id is
`Type::method` for a method and `module::function` for a free function,
which is what the sweep prints.

Text only.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXEMPT = os.path.join(ROOT, "verify", "panic_sweep.exempt")

# Files outside the generator's surface list whose fallible functions are
# re-exported at g_math::canonical.
EXTRA = [("src/fixed_point/universal/fasc/stack_evaluator/mod.rs", "canonical")]

# Traits of the standard library and serde: their methods are not entry
# points of this crate's contract.
STD_TRAITS = {
    "Add", "Sub", "Mul", "Div", "Neg", "Rem", "AddAssign", "SubAssign", "MulAssign", "DivAssign", "Index", "IndexMut", "Display", "Debug",
    "Clone", "Copy", "PartialEq", "Eq", "PartialOrd", "Ord", "Hash", "From", "Into", "TryFrom", "TryInto", "Default", "Deref", "DerefMut",
    "Iterator", "IntoIterator", "FromIterator", "AsRef", "AsMut", "Sum", "Product", "Not", "Shl", "Shr", "Error", "Drop", "FromStr",
    "Serialize", "Deserialize", "Visitor",
}

# Free functions of the canonical evaluator that are not part of the public
# re-export list at g_math::canonical.
CANONICAL = {
    "evaluate", "evaluate_in", "evaluate_sincos", "evaluate_sincos_in", "evaluate_sinhcosh", "evaluate_sinhcosh_in", "gmath_parse",
    "gmath_parse_in", "set_gmath_mode",
}


def surface_files():
    out = []
    for line in open(os.path.join(ROOT, "scripts", "gen-public-api.rs"), encoding="utf-8"):
        m = re.match(r'\s*\("(src/[^"]+)"', line)
        if m:
            out.append((m.group(1), os.path.basename(m.group(1))[:-3]))
    return out + EXTRA


def public_traits():
    names = set()
    for base, _, files in os.walk(os.path.join(ROOT, "src")):
        for f in files:
            if f.endswith(".rs"):
                names.update(re.findall(r"^pub trait ([A-Za-z_][A-Za-z0-9_]*)", open(os.path.join(base, f), encoding="utf-8").read(), re.M))
    return names


def public_functions():
    """{id: (where, fallible, documented_panic)} for every public function
    and public-trait method in the scanned files."""
    ids, origin = {}, {}
    pub_traits = public_traits()
    for path, module in surface_files():
        text = open(os.path.join(ROOT, path), encoding="utf-8").read()
        cut = text.find("#[cfg(test)]\nmod ")
        if cut > 0:
            text = text[:cut]
        lines = text.split("\n")
        owner, trait, hidden, doc = None, None, False, []
        i = 0
        while i < len(lines):
            line = lines[i]
            if line.startswith("impl"):
                head = line
                j = i
                while "{" not in head and j + 1 < len(lines):
                    j += 1
                    head += " " + lines[j].strip()
                m = re.match(r"impl(?:<.*?>)?\s+(?:(?P<trait>[A-Za-z_][A-Za-z0-9_:]*)(?:<.*?>)?\s+for\s+)?(?P<type>[A-Za-z_][A-Za-z0-9_]*)", re.sub(r"<[^<>]*>", "", re.sub(r"<[^<>]*>", "", head)).replace("impl ", "impl ", 1))
                if m:
                    owner = m.group("type")
                    trait = (m.group("trait") or "").split("::")[-1] or None
            elif line.startswith("}"):
                owner, trait = None, None
            stripped = line.strip()
            if stripped.startswith("///"):
                doc.append(stripped)
            if stripped.startswith("#[doc(hidden)]"):
                hidden = True
            m = re.match(r"(pub(?:\(crate\))? )?(?:const )?(?:unsafe )?fn ([a-z_][a-z0-9_]*)", stripped)
            if m:
                sig = stripped
                j = i
                while "{" not in sig and ";" not in sig and j + 1 < len(lines):
                    j += 1
                    sig += " " + lines[j].strip()
                ret = re.search(r"\)\s*->\s*(.*?)\s*(where\b.*)?[{;]", sig)
                returns = ret.group(1) if ret else ""
                public = m.group(1) == "pub " or (trait is not None and trait in pub_traits and trait not in STD_TRAITS and m.group(1) is None and owner is not None and line.startswith("    "))
                if public and not hidden:
                    name = m.group(2)
                    fallible = returns.startswith("Result") or returns.startswith("Option")
                    says_panic = any(re.search(r"\bpanic", d, re.I) for d in doc)
                    entry = (f"{path}:{i + 1}", fallible, says_panic)
                    if owner is None or not line.startswith(" "):
                        if module == "canonical" and name not in CANONICAL:
                            pass
                        else:
                            ids.setdefault(f"{module}::{name}", entry)
                    elif trait is not None and origin.get(f"{owner}::{name}", trait) != trait:
                        # a trait method that shares its name with an
                        # inherent one (Fixed::exp and MatrixFunctions::exp)
                        ids.setdefault(f"{owner}.{trait}::{name}", entry)
                    else:
                        ids.setdefault(f"{owner}::{name}", entry)
                        origin.setdefault(f"{owner}::{name}", trait)
                hidden = False
                doc = []
            elif stripped and not stripped.startswith(("#", "//")):
                hidden = False
                doc = []
            i += 1
    return ids


def fallible_ids():
    """{id: "file:line"} of the fallible public entry points."""
    return {fid: where for fid, (where, fallible, _) in public_functions().items() if fallible}


def read_exempt():
    may_panic, not_swept = {}, {}
    for n, line in enumerate(open(EXEMPT, encoding="utf-8"), 1):
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split(None, 2)
        if len(parts) != 3 or parts[0] not in ("may-panic", "not-swept"):
            sys.exit(f"panic_sweep.exempt:{n}: expected `may-panic|not-swept <id> <reason>`")
        (may_panic if parts[0] == "may-panic" else not_swept)[parts[1]] = parts[2]
    return may_panic, not_swept


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    swept, reports, total = {}, {}, ""
    current = None
    for line in open(sys.argv[1], encoding="utf-8"):
        line = line.rstrip("\n")
        parts = line.split("\t")
        if parts[0] == "swept" and len(parts) == 4:
            swept[parts[1]] = (int(parts[2]), int(parts[3]))
        elif parts[0] == "PANIC" and len(parts) >= 3:
            current = parts[1]
            reports.setdefault(current, []).append(line)
        elif parts[0] == "total":
            total = line
            current = None
        elif current and line.startswith("  "):
            reports[current].append(line)
    if not total:
        sys.exit("the sweep output has no `total` line: the run did not finish")

    source = fallible_ids()
    may_panic, not_swept = read_exempt()
    errors = []

    for fid, (calls, panics) in sorted(swept.items()):
        if panics and fid not in may_panic:
            errors.append(f"{fid}: {panics} of {calls} calls panicked\n" + "\n".join(reports.get(fid, [])[:9]))
    for fid, where in sorted(source.items()):
        if fid not in swept and fid not in not_swept:
            errors.append(f"{fid} ({where}) is fallible and public, and is neither swept nor listed as not-swept")
    for fid in sorted(not_swept):
        if fid in swept:
            errors.append(f"panic_sweep.exempt: {fid} is listed as not-swept but the sweep calls it")
        elif fid not in source:
            errors.append(f"panic_sweep.exempt: {fid} (not-swept) is not a fallible public function of the source")
    for fid in sorted(may_panic):
        if fid not in swept:
            errors.append(f"panic_sweep.exempt: {fid} (may-panic) is not swept")

    quiet = sorted(fid for fid in may_panic if fid in swept and swept[fid][1] == 0)
    clean = sum(1 for fid, (c, p) in swept.items() if p == 0)
    print(total.replace("\t", "  "))
    print(f"{len(swept)} functions swept: {clean} without a panic, {len(swept) - clean} with (all {len(may_panic)} may-panic lines accounted for)" if not errors else f"{len(swept)} functions swept")
    print(f"{len(source)} fallible public functions in the source, {len(not_swept)} listed as not swept")
    if quiet:
        print(f"may-panic lines that did not panic in this run ({len(quiet)}): " + " ".join(quiet))
    if errors:
        print(f"\n{len(errors)} failure(s):", file=sys.stderr)
        for e in errors:
            print("  " + e, file=sys.stderr)
        sys.exit(1)
    print(f"no panic outside the {len(may_panic)} functions listed as may-panic" if may_panic else "the panic contract holds on this sweep")


if __name__ == "__main__":
    main()
