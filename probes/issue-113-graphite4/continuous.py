"""Finite differences of the energy with a PZ81 correlation made continuous at r_s = 1, and the origin of the jumps.

usage: continuous.py      (needs out-f32 and out-cont of run_all.py)

The discontinuous energy is U = U_cont + JUMP * (Q_quadrature - Q_grid), where Q is the number of electrons of the
atomic densities on the side r_s >= 1, in the atom-centred quadrature and on the grid.
"""
import json
import pathlib
import re

root = pathlib.Path(__file__).resolve().parent
source = (root / "compare.py").read_text()
exec(source[source.index("def parse("):source.index("\n\nours = ")])
exec(source[source.index("def fit("):source.index("\n\nfor axis, i in")].replace("Fraction(", "__import__('fractions').Fraction("))
reference = json.loads((root / "reference.json").read_text())
JUMP = -0.1423 / (1 + 1.0529 + 0.3334) - (-0.048 - 0.0116)
PRINTED = {"xx": -0.025461161, "yy": -0.060594876}

cont, orig = {}, {}
for path in (root / "out-cont").glob("*.out"):
    name, text = path.stem, path.read_text()
    cont[name] = parse(path)
    cont[name]["grid"] = -JUMP * float(re.search(r"PROBE grid dilute (\S+)", text)[1])
    cont[name]["quadrature"] = JUMP * float(re.search(r"PROBE quadrature dilute (\S+)", text)[1])
    cont[name]["dense"] = int(re.search(r"dense_points (\d+)", text)[1])
    orig[name] = parse(root / "out-f32" / f"{name}.out")
print(f"{len(cont)} cells; jump {JUMP:.4e} Ha per electron")
error = max(abs(cont[n]["Utot"] + cont[n]["grid"] + cont[n]["quadrature"] - orig[n]["Utot"]) for n in cont)
print(f"U_cont + jumps reproduces U within {error:.1e} Ha at every cell")

for axis, i in [("xx", 0), ("yy", 1)]:
    names = sorted((n for n in cont if n.startswith(axis)), key=lambda n: reference[n]["h"])
    s, s_orig = cont["base"]["sigma"][i][i], orig["base"]["sigma"][i][i]
    print(f"\n== {axis}: stress of sphaira: PZ81 {s_orig:+.9f}, continuous {s:+.9f}; reference printed {PRINTED[axis]:+.9f}")
    print(f"{'h':>8} {'FD PZ81':>13} {'FD cont.':>13} {'jumps grid':>11} {'jumps quad.':>11} {'sum':>9}"
          f" {'S-FDcorr PZ81':>14} {'S-FDcorr cont.':>14} {'ref-FDcorr without jumps':>25}")
    for n in names:
        if not n.endswith("_p"):
            continue
        m, h = n[:-1] + "m", reference[n]["h"]
        q = lambda t, k: (t[n][k] - t[m][k]) / (2 * h)
        curve = lambda t: ((t[n]["sigma"][i][i] / (1 + h) + t[m]["sigma"][i][i] / (1 - h)) / 2 - t["base"]["sigma"][i][i]) / 3
        jumps = q(cont, "grid") + q(cont, "quadrature")
        fd_reference = q(reference, "Utot") - jumps
        print(f"{h:8.1e} {q(orig, 'Utot'):+13.9f} {q(cont, 'Utot'):+13.9f} {q(cont, 'grid'):+11.1e} {q(cont, 'quadrature'):+11.1e}"
              f" {jumps:+9.1e} {s_orig - q(orig, 'Utot') + curve(orig):+14.1e} {s - q(cont, 'Utot') + curve(cont):+14.1e}"
              f" {PRINTED[axis] + (s - s_orig) - fd_reference + curve(cont):+25.1e}")
    points = [*names, "base"]
    x = [reference[n]["h"] for n in points]
    for degree in (2, 4):
        u = [cont[n]["Utot"] - cont["base"]["Utot"] for n in points]
        slope, sigma, rough = fit(x, u, degree)
        r = [reference[n]["Utot"] - cont[n]["grid"] - cont[n]["quadrature"] for n in points]
        slope_r, sigma_r, rough_r = fit(x, [v - r[-1] for v in r], degree)
        print(f"fit deg {degree}, continuous: sphaira stress - U'(0) {s - slope:+.1e} +/- {sigma:.1e} (s {rough:.1e});"
              f"  printed reference - U'(0) of the reference without jumps"
              f" {PRINTED[axis] + (s - s_orig) - slope_r:+.2e} +/- {sigma_r:.1e} (s {rough_r:.1e})")
    print("grid points with r_s < 1:", [cont[n]["dense"] for n in names[: len(names) // 2] + ["base"] + names[len(names) // 2 :]])

print("""
Integral test: mean over [-h, h] of (stress - dU/dt), with the integral of sphaira's smooth stress S(t) instead of an
end-point correction. 'printed' is the reference's stress at h = 0 minus the slope of its own energy.""")
for axis, i in [("xx", 0), ("yy", 1)]:
    names = [n for n in cont if n.startswith(axis)] + ["base"]
    t = [reference[n]["h"] for n in names]

    def integral(rows, h):
        """Integral of the degree-4 fit of S(t) over [-h, h], divided by 2h, minus S(0)."""
        from fractions import Fraction as F
        a = [[F(x) ** k for k in range(5)] for x in t]
        y = [F(rows[n]["sigma"][i][i] / (1 + x)) for n, x in zip(names, t)]
        m = [[sum(r[j] * r[k] for r in a) for k in range(5)] + [sum(r[j] * v for r, v in zip(a, y))] for j in range(5)]
        for j in range(5):
            m[j] = [v / m[j][j] for v in m[j]]
            for k in range(5):
                if k != j:
                    m[k] = [v - m[k][j] * w for v, w in zip(m[k], m[j])]
        c = [float(r[5]) for r in m]
        return c[0] + c[2] * h**2 / 3 + c[4] * h**4 / 5 - rows["base"]["sigma"][i][i]

    s0, s1 = orig["base"]["sigma"][i][i], cont["base"]["sigma"][i][i]
    print(f"== {axis}: printed reference - sphaira {PRINTED[axis] - s0:+.2e}")
    print(f"{'h':>8} {'sphaira':>10} {'sphaira without jumps':>22} {'printed':>10} {'printed without jumps':>22}")
    for n in sorted((n for n in names if n.endswith("_p")), key=lambda n: reference[n]["h"]):
        m, h = n[:-1] + "m", reference[n]["h"]
        q = lambda r, k: (r[n][k] - r[m][k]) / (2 * h)
        jumps = q(cont, "grid") + q(cont, "quadrature")
        a, b = integral(orig, h), integral(cont, h)
        print(f"{h:8.1e} {s0 + a - q(orig, 'Utot'):+10.1e} {s1 + b - q(cont, 'Utot'):+22.1e}"
              f" {PRINTED[axis] + a - q(reference, 'Utot'):+10.1e}"
              f" {PRINTED[axis] + s1 - s0 + b - q(reference, 'Utot') + jumps:+22.1e}")
