"""Compares U(h) - U(0) of sphaira-rs with the reference, in total and per term.

usage: compare.py <f32|f64>
"""
import json
import pathlib
import re
import sys
from fractions import Fraction

root = pathlib.Path(__file__).resolve().parent
precision = sys.argv[1]
reference = json.loads((root / "reference.json").read_text())
TERMS = ["Ukin", "UH0", "UH1", "Una", "Unl", "Uxc", "Ucore"]
PRINTED = {"xx": -0.025461161, "yy": -0.060594876}  # Omega_0 sigma of the reference (part A)


def parse(path):
    text = path.read_text()
    assert "\nConverged after" in text and "WARNING" not in text, path
    value = lambda key: float(re.search(rf"^  {re.escape(key)}\s+(-?[\d.]+)", text, re.M)[1])
    row = {k: value(k) for k in ["Utot", "Uele", "Ukin", "UH0", "UH1", "Una", "Unl", "Uxc0", "Ucore"]}
    row["TS"] = value("Entropy term T*S")
    volume = float(re.search(r"cell volume ([\d.]+)", text)[1])
    block = text.split("Sigma/Omega (Hartree/bohr^3)\n")[1].splitlines()[:3]
    row["sigma"] = [[volume * float(x) for x in line.split()] for line in block]
    row["iterations"] = int(re.search(r"Converged after (\d+)", text)[1])
    return row


ours = {p.stem: parse(p) for p in sorted((root / f"out-{precision}").glob("*.out"))}
for row in [*ours.values(), *reference.values()]:
    row["Uxc"] = 2 * row["Uxc0"]
print(f"{precision}: {len(ours)} cells, largest T*S {max(abs(r['TS']) for r in ours.values()):.1e}, "
      f"iterations {min(r['iterations'] for r in ours.values())}..{max(r['iterations'] for r in ours.values())}")
offset = {k: ours["base"][k] - reference["base"][k] for k in ["Utot", *TERMS]}
print("h=0, sphaira - reference:", " ".join(f"{k} {v:+.2e}" for k, v in offset.items()))


def fit(h, u, degree):
    """Least squares in exact arithmetic: slope at 0, its standard error, residual deviation."""
    scale = max(map(abs, h))
    a = [[Fraction(x / scale) ** k for k in range(degree + 1)] for x in h]
    u = [Fraction(x) for x in u]
    n = degree + 1
    m = [[sum(r[j] * r[k] for r in a) for k in range(n)] + [sum(r[j] * y for r, y in zip(a, u))]
         + [Fraction(int(j == k)) for k in range(n)] for j in range(n)]
    for j in range(n):
        pivot = m[j][j]
        m[j] = [x / pivot for x in m[j]]
        for k in range(n):
            if k != j:
                m[k] = [x - m[k][j] * y for x, y in zip(m[k], m[j])]
    c = [row[n] for row in m]
    residual = sum((sum(p * q for p, q in zip(r, c)) - y) ** 2 for r, y in zip(a, u))
    s = float(residual / (len(h) - n)) ** 0.5
    return float(c[1]) / scale, s * float(m[1][n + 2]) ** 0.5 / scale, s


for axis, i in [("xx", 0), ("yy", 1)]:
    names = sorted((n for n in ours if n.startswith(axis)), key=lambda n: reference[n]["h"])
    print(f"\n== {axis}: [U(h)-U(0)] sphaira - reference (Ha)")
    print(f"{'h':>8} {'dU ref':>14} " + " ".join(f"{k:>9}" for k in ["Utot", *TERMS]))
    for n in names:
        d = [ours[n][k] - reference[n][k] - offset[k] for k in ["Utot", *TERMS]]
        print(f"{reference[n]['h']:+8.1e} {reference[n]['Utot'] - reference['base']['Utot']:+14.12f} "
              + " ".join(f"{x:+9.1e}" for x in d))
    s0 = ours["base"]["sigma"][i][i]
    print(f"\n== {axis}: central differences (Ha); sphaira stress {s0:+.9f}, printed reference "
          f"{PRINTED[axis]:+.9f}, reference - sphaira {PRINTED[axis] - s0:+.2e}")
    print(f"{'h':>8} {'FD ref':>13} {'FD sphaira':>13} {'difference':>10}  per term: " + " ".join(f"{k:>9}" for k in TERMS)
          + f" {'S-FDcorr':>9} {'ref-FDcorr':>10}  (own energy, curvature from sphaira's stress)")
    for n in names:
        if not n.endswith("_p") or n[:-1] + "m" not in ours:
            continue
        m, h = n[:-1] + "m", reference[n]["h"]
        quotient = lambda t, k: (t[n][k] - t[m][k]) / (2 * h)
        fr, fo = quotient(reference, "Utot"), quotient(ours, "Utot")
        # S(t) = dU/dt = Omega(t) sigma(t) / (1 + t)
        curvature = (ours[n]["sigma"][i][i] / (1 + h) + ours[m]["sigma"][i][i] / (1 - h)) / 2 - s0
        print(f"{h:8.1e} {fr:+13.9f} {fo:+13.9f} {fo - fr:+10.1e}            "
              + " ".join(f"{quotient(ours, k) - quotient(reference, k):+9.1e}" for k in TERMS)
              + f" {s0 - fo + curvature / 3:+9.1e} {PRINTED[axis] - fr + curvature / 3:+10.1e}")
    points = [*names, "base"]
    h = [reference[n]["h"] for n in points]
    for limit, degree in [(8.1e-3, 4), (5.1e-3, 4), (3.1e-3, 2), (3.1e-3, 4)]:
        use = [n for n in points if abs(reference[n]["h"]) < limit]
        x = [reference[n]["h"] for n in use]
        if len(use) < degree + 3:
            continue
        for label, t in [("reference", reference), ("sphaira", ours)]:
            slope, error, s = fit(x, [t[n]["Utot"] - t["base"]["Utot"] for n in use], degree)
            print(f"fit |h|<{limit:.0e} deg {degree} {label:<9} U'(0) = {slope:+.7f} +/- {error:.1e} (s {s:.1e});"
                  f" sphaira stress - U' {s0 - slope:+.1e}; printed reference - U' {PRINTED[axis] - slope:+.1e}")
        slope, error, s = fit(x, [ours[n]["Utot"] - reference[n]["Utot"] for n in use], degree)
        print(f"    of the difference sphaira - reference: {slope:+.1e} +/- {error:.1e} (s {s:.1e})")
