"""Audit sweep records, recompute aggregates, and regenerate saved trials."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from chung_lu_recovery import measure, sample_graph, top_order
from chung_lu_sweeps import summarize_sweeps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/chung_lu_sweeps"))
    args = parser.parse_args()
    config = json.loads((args.out / "config.json").read_text())
    for name, field in (("chung_lu_sweeps.py", "source_sha256"), ("chung_lu_recovery.py", "sampler_sha256")):
        assert hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() == config[field]
    with (args.out / "trials.csv").open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    floats = {"gamma", "c", "b", "mean_degree", "max_abs_noise", "overlap"}
    strings = {"degree_sha256", "experiment", "true_vertices", "dp_vertices"}
    rows = [{key: value if key in strings else float(value) if key in floats else int(value)
             for key, value in row.items()} for row in raw]
    expected = len(config["gammas"]) * config["trials"] * (len(config["sizes"]) + len(config["budgets"]))
    assert len(rows) == expected
    indexed = {(r["gamma"], r["n"], r["trial"], r["experiment"], r["k"]): r for r in rows}
    assert len(indexed) == len(rows)
    for row in rows:
        if row["experiment"] == "size":
            assert row["k"] == config["fixed_k"] and row["n"] in config["sizes"]
        else:
            assert row["experiment"] == "budget"
            assert row["n"] == config["fixed_n"] and row["k"] in config["budgets"]
        true = set(json.loads(row["true_vertices"]))
        dp = set(json.loads(row["dp_vertices"]))
        assert len(true) == len(dp) == row["k"]
        assert row["dp_true_equal"] == int(true == dp)
        assert row["graph_recovery"] == int(row["weight_gap"] > 0)
        assert row["joint_recovery"] == int(row["graph_recovery"] and dp == set(range(row["k"])))
        other = indexed.get((row["gamma"], row["n"], row["trial"], "size", row["k"]))
        if row["experiment"] == "budget" and other:
            assert all(row[key] == value for key, value in other.items() if key != "experiment")
    assert summarize_sweeps(rows) == json.loads((args.out / "summary.json").read_text())
    for gamma in config["gammas"]:
        for n in sorted(set(config["sizes"] + [config["fixed_n"]])):
            group = [r for r in rows if r["gamma"] == gamma and r["n"] == n and r["trial"] == 0]
            row = group[0]
            weights = row["c"] * (n / np.arange(1, n + 1, dtype=float)) ** (1 / (gamma - 1))
            degree, _ = sample_graph(weights, row["graph_seed"])
            assert hashlib.sha256(degree.tobytes()).hexdigest() == row["degree_sha256"]
            noise = np.random.default_rng(row["noise_seed"]).laplace(0, row["b"], n)
            ties = np.random.default_rng(row["tie_seed"]).permutation(n)
            maxk = max(r["k"] for r in group)
            true = top_order(degree, maxk + 1, ties)
            dp = top_order(degree + noise, maxk, ties)
            for saved in group:
                measured = measure(degree, noise, ties, saved["k"], true, dp, row["b"])
                assert all(saved[key] == value for key, value in measured.items())
    print(f"Passed: {len(rows)} records, all aggregates, matching sweep intersections, and regenerated trials at every parameter combination.")


if __name__ == "__main__":
    main()
