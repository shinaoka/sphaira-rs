"""Atom pairs of Graphite4 near the pair cutoff (10 bohr = 2 x 5.0) at every strain of part A."""
import itertools
import json
import math
import pathlib

root = pathlib.Path(__file__).resolve().parent
BOHR = 0.529177249
cell = (4.26, 2.45951214674781, 10.0)
atoms = [(0, 0, 0), (2.84, 0, 0), (0.71, 1.229756, 0), (2.13, 1.229756, 0)]
steps = sorted({r["h"] for r in json.loads((root / "reference.json").read_text()).values()})


def distances(ex, ey):
    scale = (1 + ex, 1 + ey, 1)
    out = {}
    for i, j in itertools.product(range(4), repeat=2):
        for n in itertools.product(range(-4, 5), range(-6, 7), range(-1, 2)):
            d = [scale[k] * (atoms[j][k] - atoms[i][k] + n[k] * cell[k]) / BOHR for k in range(3)]
            r = math.hypot(*d)
            if r > 0:
                out[i, j, n] = (r, abs(d[2]) > 0)
    return out


base = distances(0, 0)
shells = {}
for r, vertical in base.values():
    if 8.5 < r < 11:
        shells[round(r, 4), vertical] = shells.get((round(r, 4), vertical), 0) + 1
print("h=0 shells between 8.5 and 11 bohr (distance, out of plane): ordered pairs per cell", dict(sorted(shells.items())))
print("in-plane pairs with d > 10 at h=0 and closest approach below:", min((r for r, _ in base.values() if r > 10), default=None))
for axis in "xy":
    for edge in (9.0, 10.0):
        counts = [sum(r < edge for r, _ in distances(*((h, 0) if axis == "x" else (0, h))).values()) for h in steps]
        print(f"{axis}{axis} pairs closer than {edge}: ", sorted(set(counts)), "changes at",
              [f"{a:+.1e}..{b:+.1e}" for a, b, c, d in zip(steps, steps[1:], counts, counts[1:]) if c != d])
