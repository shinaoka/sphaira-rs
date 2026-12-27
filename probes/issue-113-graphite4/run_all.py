"""Runs sphaira-cli on many decks at the same time, one thread each. Finished outputs are kept.

usage: run_all.py <f32|f64|cont> <jobs> <deck name>...   (no names: every deck)
"cont": f32 with the probe binary and a PZ81 correlation made continuous at r_s = 1.
"""
import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

root = pathlib.Path(__file__).resolve().parent
binary = root.parent / "sphaira-rs/target/release/sphaira-cli"
data = root.parent / "sphaira-rs/data/DFT_DATA19"
precision, jobs, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
names = names or sorted(p.stem for p in (root / "decks").glob("*.dat"))
out = root / f"out-{precision}"
environment = os.environ | {"RAYON_NUM_THREADS": "1"}
if precision == "cont":
    precision = "f32"
    binary = root.parent / "sphaira-probe/target/release/sphaira-cli"
    environment["SPHAIRA_PROBE_CONTINUOUS_PZ"] = "1"
out.mkdir(exist_ok=True)


def run(name):
    target = out / f"{name}.out"
    if target.exists():
        return name, 0
    command = [binary, root / "decks" / f"{name}.dat", "--data", data, "--orbital-precision", precision,
               "--zeta-clamp", "reference", "--forces", "off", "--stress", "terms", "--gga-stress", "covariant"]
    done = subprocess.run(command, capture_output=True, text=True, env=environment)
    (target if done.returncode == 0 else out / f"{name}.failed").write_text(done.stdout + done.stderr)
    return name, done.returncode


start = time.time()
with ThreadPoolExecutor(jobs) as pool:
    results = list(pool.map(run, names))
print(len(results), "runs,", [r for r in results if r[1]], "failed,", f"{time.time() - start:.0f} s")
