"""Check the sampler distribution and recovery measurements before experiments."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from chung_lu_recovery import budgets, measure, sample_graph, summarize, top_order, wilson


def check_distribution(weights, trials=100000):
    """Compare every small graph's probability, not just its mean degree."""
    n = len(weights)
    pairs = list(itertools.combinations(range(n), 2))
    codes = {i * n + j: index for index, (i, j) in enumerate(pairs)}
    probabilities = np.array([min(weights[i] * weights[j] / weights.sum(), 1) for i, j in pairs])
    expected = np.zeros(2 ** len(pairs))
    for state in range(len(expected)):
        bits = np.array([(state >> j) & 1 for j in range(len(pairs))])
        expected[state] = np.prod(np.where(bits, probabilities, 1 - probabilities))
    counts = np.zeros(len(expected), dtype=int)
    for seed in range(trials):
        degree, edges = sample_graph(weights, seed, True)
        state = sum(1 << codes[int(code)] for code in edges)
        counts[state] += 1
        if seed < 10:
            direct = np.zeros(n, dtype=int)
            for code in edges:
                i, j = divmod(int(code), n)
                assert i < j
                direct[i] += 1
                direct[j] += 1
            assert np.array_equal(degree, direct)
            assert np.array_equal(degree, sample_graph(weights, seed)[0])
    # Fixed seeds; conservative simultaneous tolerance, including small cells.
    tolerance = 7 * np.sqrt(expected * (1 - expected) / trials) + 7 / trials
    assert np.all(np.abs(counts / trials - expected) <= tolerance)
    assert not np.any(counts[expected == 0])
    print(f"Full {n}-vertex graph distribution passed: {trials} draws, weights={weights.tolist()}")


def check_measurements():
    rng = np.random.default_rng(17)
    for n in (10, 100):
        for _ in range(100):
            degree = rng.integers(0, n, n)
            noise = rng.laplace(size=n)
            ties = rng.permutation(n)
            full_true = np.lexsort((ties, -degree))
            full_dp = np.lexsort((ties, -(degree + noise)))
            k = n // 3
            true = top_order(degree, k + 1, ties)
            dp = top_order(degree + noise, k, ties)
            assert np.array_equal(true, full_true[:k + 1])
            assert np.array_equal(dp, full_dp[:k])
            row = measure(degree, noise, ties, k, true, dp, 1)
            assert row["dp_true_equal"] == int(set(full_true[:k]) == set(full_dp[:k]))
            assert row["joint_recovery"] <= row["graph_recovery"]
            assert row["joint_recovery"] <= row["dp_true_equal"]
    assert budgets(1000, 2.3) == {"slow": 2, "fast": 6}
    assert 0 <= wilson(0, 100)[0] < wilson(0, 100)[1] < 1
    assert 0 < wilson(100, 100)[0] < wilson(100, 100)[1] <= 1
    print("Top-k selection, random tie-breaking, joint event, and interval checks passed.")


def check_saved(path):
    config = json.loads((path / "config.json").read_text())
    assert hashlib.sha256(Path(__file__).with_name("chung_lu_recovery.py").read_bytes()).hexdigest() == config["source_sha256"]
    with (path / "trials.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    floats = {"gamma", "c", "b", "mean_degree", "max_abs_noise", "overlap"}
    strings = {"degree_sha256", "schedule", "true_vertices", "dp_vertices"}
    rows = [{key: value if key in strings else float(value) if key in floats else int(value)
             for key, value in row.items()} for row in rows]
    assert len(rows) == len(config["sizes"]) * len(config["gammas"]) * config["trials"] * 2
    assert len({(r["gamma"], r["n"], r["trial"], r["schedule"]) for r in rows}) == len(rows)
    for row in rows:
        assert row["k"] == budgets(row["n"], row["gamma"])[row["schedule"]]
        true = set(json.loads(row["true_vertices"]))
        dp = set(json.loads(row["dp_vertices"]))
        assert len(true) == len(dp) == row["k"]
        assert row["dp_true_equal"] == int(true == dp)
        assert row["graph_recovery"] == int(row["weight_gap"] > 0)
        assert row["joint_recovery"] == int(row["graph_recovery"] and dp == set(range(row["k"])))
    assert summarize(rows) == json.loads((path / "summary.json").read_text())
    # Regenerate a complete graph/release/tie realization at every (gamma,n).
    for row in rows:
        if row["trial"] != 0 or row["schedule"] != "slow":
            continue
        n, gamma = row["n"], row["gamma"]
        weights = row["c"] * (n / np.arange(1, n + 1, dtype=float)) ** (1 / (gamma - 1))
        degree, _ = sample_graph(weights, row["graph_seed"])
        assert hashlib.sha256(degree.tobytes()).hexdigest() == row["degree_sha256"]
        assert int(degree.sum()) // 2 == row["edges"]
        noise = np.random.default_rng(row["noise_seed"]).laplace(0, row["b"], n)
        ties = np.random.default_rng(row["tie_seed"]).permutation(n)
        maxk = max(budgets(n, gamma).values())
        true = top_order(degree, maxk + 1, ties)
        dp = top_order(degree + noise, maxk, ties)
        for saved in (r for r in rows if r["gamma"] == gamma and r["n"] == n and r["trial"] == 0):
            measured = measure(degree, noise, ties, saved["k"], true, dp, row["b"])
            assert all(saved[key] == value for key, value in measured.items())
    print(f"Saved-data audit passed: {len(rows)} records, all aggregates, and regenerated trials at every parameter combination.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved", type=Path)
    args = parser.parse_args()
    if args.saved:
        check_saved(args.saved)
    else:
        check_distribution(np.array([2.0, 1.5, 0.7, 0.2]))
        check_distribution(np.array([8.0, 5.0, 2.0, 0.5]))  # capped hub pair
        check_measurements()
