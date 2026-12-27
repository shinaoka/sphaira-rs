"""Compares the output of `damping_probe.rs` with the reference (sphaira-rs#113).

usage: python3 -I damping_probe.py FIXTURES_DIR PROBE_OUTPUT...

Prints differences and sphaira's own contributions only, never a value of the reference.
Stress in Ha per cell, forces in Ha/bohr with F = -dU/dR.
"""

import re
import sys
from pathlib import Path

AXES = "xyz"


def read_probe(path):
    stress, force = {}, {}
    name = None
    for line in Path(path).read_text().splitlines():
        # The test harness prints its own text before the first line.
        words = line[line.find("PROBE ") :].split() if "PROBE " in line else []
        if len(words) < 3:
            continue
        name = words[1]
        if words[2] == "stress":
            stress[words[3]] = [float(x) for x in words[4:13]]
        elif words[2] == "force":
            force.setdefault(words[3], []).extend(float(x) for x in words[5:8])
    return name, stress, force


def matrix(text, title):
    lines = text.splitlines()
    hits = [i for i, l in enumerate(lines) if l.strip().rstrip(":").rstrip() == title]
    if not hits:
        return None
    assert len(hits) == 1, title
    return [float(x) for l in lines[hits[0] + 1 : hits[0] + 4] for x in l.split()]


def term_force(text, label):
    rows = {}
    for line in text.splitlines():
        m = re.search(r"force\(" + re.escape(label) + r"\).*Gc_AN=\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)", line)
        if m:
            # Printed with the sign of the gradient.
            rows[int(m[1])] = [-float(m[i]) for i in (2, 3, 4)]
    return [x for k in sorted(rows) for x in rows[k]] or None


def total_force(text):
    block = text.split("<coordinates.forces")[1].split("coordinates.forces>")[0]
    rows = [l.split() for l in block.splitlines()]
    return [float(x) for r in rows if len(r) == 8 for x in r[5:8]]


def add(*vectors):
    return [sum(v) for v in zip(*vectors)]


def scale(a, v):
    return [a * x for x in v]


def sub(a, b):
    return [x - y for x, y in zip(a, b)]


def big(v):
    return max((abs(x) for x in v), default=0.0)


def show(v):
    return " ".join(f"{x:+.2e}" for x in v)


def total(terms, prefix, n, cut=False):
    out = [0.0] * n
    for label, v in terms.items():
        if label.startswith(prefix) and (cut or ".CUT" not in label):
            out = add(out, v)
    return out


def fit(gap, x):
    """Least-squares factor of `x` in `gap` and the largest remaining component."""
    xx = sum(v * v for v in x)
    if xx == 0.0:
        return 0.0, big(gap)
    a = sum(g * v for g, v in zip(gap, x)) / xx
    return a, big(sub(gap, scale(a, x)))


def candidates(terms, prefix):
    """Single contributions, and their sums over the row/column side and over the pair class."""
    groups = {}
    for label, v in terms.items():
        if not label.startswith(prefix):
            continue
        words = label.split(".")
        cut = "CUT" in words
        words = [w for w in words if w != "CUT"]
        names = {".".join(words)}
        names.add(".".join(w for w in words if w not in ("row", "col")))
        names.add(".".join(w for w in words if w not in ("row", "col", "image", "inter", "same")))
        names.add(".".join(w for w in words if w not in ("row", "col", "two", "three")))
        for n in names:
            n += ".CUT" if cut else ""
            groups[n] = add(groups[n], v) if n in groups else v
    return groups


def report(what, gap, terms, prefix, n):
    ranked = []
    for label, v in candidates(terms, prefix).items():
        if big(v) == 0.0:
            continue
        a, rest = fit(gap, v)
        ranked.append((rest, a, big(v), label))
    print(f"  {what}: best single contributions (gap {big(gap):.2e})")
    for rest, a, size, label in sorted(ranked)[:n]:
        print(f"    rest {rest:.2e}  factor {a:+.5f}  size {size:.2e}  {label}")


def models(what, gap, terms, t, n):
    """Remainder of `gap` for fixed models without any fitted factor."""
    f = lambda prefix, cut=False: total(terms, prefix, n, cut)
    d, twice, weighted = f(f"{t}.D"), f(f"TWICE:{t}"), f(f"WEIGHTED:{t}.D")
    pole = f(f"POLE:{t}")
    cut = sub(f(t, True), f(t))
    # The reference is taken to drop the transverse derivative of pairs parallel to z.
    rows = {
        "nothing": [0.0] * n,
        "D": d,
        "-pole": scale(-1, pole),
        "D - pole": sub(d, pole),
        "(f^2-f)dH - pole": sub(twice, pole),
        "D + (f^2-f)dH - pole": sub(add(d, twice), pole),
        "derivative of f^2 H - pole": sub(add(scale(2, weighted), scale(-1, d), twice), pole),
        "no damping of dH - pole": sub(cut, pole),
    }
    if t == "NA":
        rows["same-atom blocks from the expansion"] = sub(f("EXP:NA"), f("NA.same"))
        rows["same-atom blocks damped (D part)"] = f("SAMED:NA.D")
    print(f"  {what}: remainder of fixed models")
    for label, v in rows.items():
        print(f"    {big(sub(gap, v)):.2e}  {label}  (size {big(v):.2e})")


def main():
    root = Path(sys.argv[1])
    for path in sys.argv[2:]:
        name, stress, force = read_probe(path)
        print(f"== {name}")
        n = len(force["TOTAL"])
        d_stress = {t: total(stress, f"{t}.D", 9) for t in ("NL", "NA")}
        d_force = {t: total(force, f"{t}.D", n) for t in ("NL", "NA")}
        for t in ("NL", "NA"):
            print(f"  largest D ({t}): stress {big(d_stress[t]):.2e}, force {big(d_force[t]):.2e}")
            for c in ("image", "inter"):
                part = [total(x, f"{t}.D.{c}", m) for x, m in ((stress, 9), (force, n))]
                print(f"    {c} pairs: stress {big(part[0]):.2e}, force {big(part[1]):.2e}")
        detailed = root / "#102" / "stress" / name / f"{name}.stdout"
        text = detailed.read_text() if detailed.is_file() else ""
        titles = {"NL": "Components of stress HNL", "NA": "Stress: projector expansion of VNA"}
        for t, printed in (("NL", "HNL"), ("NA", "4B")):
            reference = matrix(text, titles[t])
            if reference and any(l.startswith(t) for l in stress):
                gap = sub(reference, total(stress, t, 9))
                print(f"  {t} stress ref-sphaira   {show(gap)}")
                print(f"  {t} stress D             {show(d_stress[t])}")
                print(f"  {t} stress ref-sphaira-D {show(sub(gap, d_stress[t]))}")
                print(f"  {t} stress ref-sphaira {big(gap):.2e}, ref-sphaira-D {big(sub(gap, d_stress[t])):.2e}")
                models(f"{t} stress", gap, stress, t, 9)
                report(f"{t} stress", gap, stress, t, 4)
            reference = term_force(text, printed)
            if reference and any(l.startswith(t) for l in force):
                gap = sub(reference, total(force, t, n))
                print(f"  {t} force ref-sphaira   {show(gap)}")
                print(f"  {t} force D             {show(d_force[t])}")
                print(f"  {t} force ref-sphaira {big(gap):.2e}, ref-sphaira-D {big(sub(gap, d_force[t])):.2e}")
                models(f"{t} force", gap, force, t, n)
                report(f"{t} force", gap, force, t, 4)
        out = root / "#2" / name / f"{name}.out"
        if out.is_file():
            gap = sub(total_force(out.read_text()), force["TOTAL"])
            nl = sub(gap, d_force["NL"])
            print(f"  total force: ref-sphaira {big(gap):.2e}, -D(NL) {big(nl):.2e}, -D(NL)-D(NA) {big(sub(nl, d_force['NA'])):.2e}")


main()
