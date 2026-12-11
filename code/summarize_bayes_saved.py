"""Recompute Table 3 edge-count means and check them against main.tex."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[1]
groups = defaultdict(list)
with (root / "bayes_snap_results.csv").open(newline="", encoding="utf-8") as stream:
    for row in csv.DictReader(stream):
        groups[row["dataset"]].append(row)
columns = ["sim_true", "sim_dp", "sim_prior", "sim_bayes",
           "seq_true", "seq_dp", "seq_prior", "seq_bayes", "random"]
source = (root / "main.tex").read_text(encoding="utf-8")
start = source.index(r"\label{tab:bayes-snap}")
table = source[start:source.index(r"\end{table*}", start)]
assert len(groups) == 9
for name, trials in groups.items():
    assert len(trials) == len({r["trial"] for r in trials}) == 10
    cells = [f"{mean(int(r[c]) for r in trials):,.0f}" for c in columns]
    label = name.replace("_", " ")
    line = next(line for line in table.splitlines() if line.startswith(label + " &"))
    actual = [c.strip() for c in line.removesuffix(r"\\").split("&")[1:]]
    assert actual == cells, (name, actual, cells)
    print(label + " & " + " & ".join(cells) + r"\\")
print("Verified all 81 Table 3 cells against 90 saved trials.")
