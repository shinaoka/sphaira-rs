"""Extracts the handover (book#15 comments 4 and 5): reference energies to JSON, inputs to .dat files.

usage: extract.py <issue.json> <decks dir> <reference.json>
"""
import json
import pathlib
import re
import sys

issue, decks, reference = sys.argv[1:]
comments = [c["body"] for c in json.load(open(issue))["comments"]]
bodies = [comments[4], comments[5]]

COLUMNS = ["h", "Utot", "Uele", "Ukin", "UH0", "UH1", "Una", "Unl", "Uxc0", "Ucore"]
table = {}
for line in bodies[0].splitlines():
    cells = [c.strip(" `") for c in line.strip().strip("|").split("|")]
    if len(cells) == 11 and re.fullmatch(r"base|(xx|yy)_[\d.e-]+_[pm]", cells[0]):
        table[cells[0]] = dict(zip(COLUMNS, map(float, cells[1:])))
json.dump(table, open(reference, "w"), indent=1)

out = pathlib.Path(decks)
out.mkdir(parents=True, exist_ok=True)
names = []
for body in bodies:
    for name, text in re.findall(r"#### `([\w.\-]+)\.dat`\s*\n```\n(.*?)```", body, re.S):
        assert re.fullmatch(r"base|(xx|yy)_[\d.e-]+_[pm]", name), name
        (out / f"{name}.dat").write_text(text)
        names.append(name)
print(len(table), "energies", len(names), "inputs", set(table) ^ set(names))
for name, row in table.items():
    total = sum(row[k] for k in ["Ukin", "UH0", "UH1", "Una", "Unl", "Ucore"]) + 2 * row["Uxc0"]
    assert abs(total - row["Utot"]) < 1e-11, (name, total - row["Utot"])
