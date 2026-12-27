"""J(h) = U(h) - U(0) - integral of sphaira's analytic dU/dt from 0 to h: what the stress does not contain.

usage: jumps.py <output directory>
S(t) = Omega(t) sigma(t) / (1 + t) is smooth; it is interpolated by a natural-order polynomial fit (degree 4).
"""
import json
import pathlib
import sys
from fractions import Fraction

sys.argv.insert(1, "f32")
import importlib.util

root = pathlib.Path(__file__).resolve().parent
directory = root / sys.argv[2]
source = (root / "compare.py").read_text()
parse_code = source[source.index("def parse("):source.index("\n\nours = ")]
import re
exec(parse_code)
reference = json.loads((root / "reference.json").read_text())
rows = {p.stem: parse(p) for p in directory.glob("*.out")}


def step(name):
    if name == "base":
        return 0.0
    size, sign = name.split("_")[1:]
    return float(size) * (1 if sign == "p" else -1)


def polynomial(x, y, degree):
    a = [[Fraction(v) ** k for k in range(degree + 1)] for v in x]
    n = degree + 1
    m = [[sum(r[j] * r[k] for r in a) for k in range(n)] + [sum(r[j] * Fraction(v) for r, v in zip(a, y))] for j in range(n)]
    for j in range(n):
        m[j] = [v / m[j][j] for v in m[j]]
        for k in range(n):
            if k != j:
                m[k] = [v - m[k][j] * w for v, w in zip(m[k], m[j])]
    return [float(r[n]) for r in m]


for axis, i in [("xx", 0), ("yy", 1)]:
    names = sorted([n for n in rows if n.startswith(axis)] + ["base"], key=step)
    h = [step(n) for n in names]
    s = [rows[n]["sigma"][i][i] / (1 + t) for n, t in zip(names, h)]
    c = polynomial(h, s, 4)
    residual = max(abs(sum(a * t**k for k, a in enumerate(c)) - v) for t, v in zip(h, s))
    print(f"== {axis}: S(0) {s[names.index('base')]:+.9f}, fit of S(t): largest residual {residual:.1e} Ha")
    for n, t in zip(names, h):
        integral = sum(a * t ** (k + 1) / (k + 1) for k, a in enumerate(c))
        ours = rows[n]["Utot"] - rows["base"]["Utot"] - integral
        text = f"{t:+8.1e}  J sphaira {ours:+.3e}"
        if n in reference:
            text += f"  J reference {reference[n]['Utot'] - reference['base']['Utot'] - integral:+.3e}"
        if t:
            text += f"  J/h {ours / t:+.2e}"
        print(text)
