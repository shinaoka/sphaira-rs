"""Bias of the degree-4 energy fit: the same fit applied to the integral of sphaira's smooth stress (no jumps, no scatter)."""
import io, contextlib, pathlib
root = pathlib.Path(__file__).resolve().parent
src = (root / "continuous.py").read_text().replace("__file__", repr(str(root / "continuous.py")))
with contextlib.redirect_stdout(io.StringIO()):
    exec(src)
from fractions import Fraction as F
for axis, i in [("xx", 0), ("yy", 1)]:
    names = [n for n in cont if n.startswith(axis)] + ["base"]
    t = [reference[n]["h"] for n in names]
    S = [cont[n]["sigma"][i][i] / (1 + x) for n, x in zip(names, t)]
    # polynomial of S, degree 4 and 6, by normal equations in scaled variable
    sc = max(map(abs, t))
    for deg in (4, 6):
        if len(t) < deg + 2: continue
        a = [[F(x / sc) ** k for k in range(deg + 1)] for x in t]
        n = deg + 1
        m = [[sum(r[j] * r[k] for r in a) for k in range(n)] + [sum(r[j] * F(v) for r, v in zip(a, S))] for j in range(n)]
        for j in range(n):
            m[j] = [v / m[j][j] for v in m[j]]
            for k in range(n):
                if k != j: m[k] = [v - m[k][j] * w for v, w in zip(m[k], m[j])]
        c = [float(r[n]) for r in m]
        res = max(abs(sum(q * (x / sc) ** k for k, q in enumerate(c)) - v) for x, v in zip(t, S))
        U = [sc * sum(q * (x / sc) ** (k + 1) / (k + 1) for k, q in enumerate(c)) for x in t]
        slope = fit(t, U, 4)[0]
        dU = [cont[q]["Utot"] - cont["base"]["Utot"] - u for q, u in zip(names, U)]
        s1 = fit(t, dU, 1)
        print(f"{axis} S degree {deg}: max residual {res:.1e}; S(0) - quartic slope of integrated S {S[-1]-slope:+.1e};"
              f" linear slope of (U_cont - integral S) {s1[0]:+.1e} +/- {s1[1]:.1e} (s {s1[2]:.1e})")
