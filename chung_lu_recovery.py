"""Reproduce Section 3.3: simultaneous top-k recovery in capped Chung--Lu graphs.

Run with the pinned NumPy/Numba environment in requirements-edge.txt.
Each independent graph receives one independent Laplace release; both budget
schedules share that graph, release, and independent tie-breaking permutation.
The sampler uses geometric skipping with rejection (Miller and Hagberg, 2011).
"""
import argparse
import csv
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numba
import numpy as np
from numba import njit


@njit(cache=True)
def sample_graph(weights, seed, record_edges=False):
    """Independent edges with p_ij=min(w_i*w_j/sum(w),1), i<j.

    Requires positive, nonincreasing weights. Optional edge recording is used
    to validate the full distribution against exhaustive small-graph enumeration.
    """
    np.random.seed(seed)
    n = len(weights)
    total = weights.sum()
    degree = np.zeros(n, dtype=np.int32)
    edge_codes = [np.int64(x) for x in range(0)]
    for i in range(n - 1):
        j = i + 1
        while j < n:
            upper = min(weights[i] * weights[j] / total, 1.0)
            if upper < 1.0:
                skip = math.log(1.0 - np.random.random()) / math.log1p(-upper)
                if skip >= n - j:
                    break
                j += int(skip)
            actual = min(weights[i] * weights[j] / total, 1.0)
            if np.random.random() < actual / upper:
                degree[i] += 1
                degree[j] += 1
                if record_edges:
                    edge_codes.append(np.int64(i) * n + j)
            j += 1
    return degree, np.asarray(edge_codes, dtype=np.int64)


def top_order(scores, k, tie_rank):
    cutoff = np.partition(scores, len(scores) - k)[len(scores) - k]
    candidates = np.flatnonzero(scores >= cutoff)
    order = np.lexsort((tie_rank[candidates], -scores[candidates]))
    return candidates[order[:k]]


def budgets(n, gamma):
    exponent = 1.0 / (2 * gamma - 1)
    return {"slow": max(1, int(n ** (exponent / 2))),
            "fast": max(1, int(n ** exponent))}


def measure(degree, noise, tie_rank, k, true_order, dp_order, b):
    true_set = set(true_order[:k].tolist())
    dp_set = set(dp_order[:k].tolist())
    weight_set = set(range(k))
    weight_gap = int(degree[:k].min()) - int(degree[k:].max())
    true_gap = int(degree[true_order[k - 1]]) - int(degree[true_order[k]])
    graph_recovery = weight_gap > 0  # strict: no ambiguous boundary ties
    return dict(
        k=k, true_gap=true_gap, weight_gap=weight_gap,
        true_boundary_tie=int(true_gap == 0),
        graph_recovery=int(graph_recovery),
        joint_recovery=int(graph_recovery and dp_set == weight_set),
        dp_true_equal=int(dp_set == true_set),
        overlap=len(dp_set & true_set) / k,
        gap_certificate=int(true_gap > 4 * b * math.log(len(degree))),
        true_vertices=json.dumps(sorted(true_set), separators=(",", ":")),
        dp_vertices=json.dumps(sorted(dp_set), separators=(",", ":")),
    )


def wilson(successes, count):
    z = 1.959963984540054
    p = successes / count
    scale = 1 + z * z / count
    center = (p + z * z / (2 * count)) / scale
    half = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / scale
    return [max(0.0, center - half), min(1.0, center + half)]


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["gamma"], row["n"], row["schedule"])
        groups.setdefault(key, []).append(row)
    result = []
    for (gamma, n, schedule), group in sorted(groups.items()):
        item = dict(gamma=gamma, n=n, schedule=schedule, k=group[0]["k"],
                    trials=len(group), mean_degree=float(np.mean([r["mean_degree"] for r in group])),
                    mean_overlap=float(np.mean([r["overlap"] for r in group])),
                    median_true_gap=float(np.median([r["true_gap"] for r in group])))
        for name in ("graph_recovery", "joint_recovery", "dp_true_equal", "gap_certificate", "true_boundary_tie"):
            count = sum(r[name] for r in group)
            item[name] = count / len(group)
            item[name + "_ci"] = wilson(count, len(group))
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/chung_lu_recovery"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 3000, 10000, 30000, 100000, 300000, 1000000])
    parser.add_argument("--gammas", nargs="+", type=float, default=[2.3, 2.7, 3.1])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--b", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    if min(args.sizes) < 10 or min(args.gammas) <= 2 or min(args.c, args.b, args.trials) <= 0:
        parser.error("Require n>=10, gamma>2, and positive c, b, and trials.")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key != "out"}
    config.update(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  model="independent p_ij=min(w_i*w_j/W,1), i<j; w_i=c*(n/(i+1))^(1/(gamma-1))",
                  releases_per_graph=1, tie_breaking="independent random permutation",
                  vertex_ids="zero-based; weight top-k is range(k)",
                  sampling_reference="https://doi.org/10.1007/978-3-642-21286-4_10")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    started = time.perf_counter()
    with (args.out / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for gamma in args.gammas:
            # Key seeds by parameter values, so changing traversal order has no effect.
            gamma_key = int(round(gamma * 1000000))
            for n in args.sizes:
                weights = args.c * (n / np.arange(1, n + 1, dtype=float)) ** (1 / (gamma - 1))
                ks = budgets(n, gamma)
                maxk = max(ks.values())
                for trial in range(args.trials):
                    seeds = np.random.SeedSequence([args.seed, gamma_key, n, trial]).generate_state(3)
                    graph_seed, noise_seed, tie_seed = map(int, seeds)
                    degree, _ = sample_graph(weights, graph_seed)
                    noise = np.random.default_rng(noise_seed).laplace(0, args.b, n)
                    tie_rank = np.random.default_rng(tie_seed).permutation(n)
                    true_order = top_order(degree, maxk + 1, tie_rank)
                    dp_order = top_order(degree + noise, maxk, tie_rank)
                    common = dict(gamma=gamma, n=n, trial=trial, c=args.c, b=args.b,
                                  graph_seed=graph_seed, noise_seed=noise_seed, tie_seed=tie_seed,
                                  edges=int(degree.sum()) // 2, mean_degree=float(degree.mean()),
                                  degree_sha256=hashlib.sha256(degree.tobytes()).hexdigest(),
                                  max_abs_noise=float(np.max(np.abs(noise))))
                    for schedule, k in ks.items():
                        row = dict(common, schedule=schedule, **measure(degree, noise, tie_rank, k, true_order, dp_order, args.b))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                stream.flush()
                print(f"gamma={gamma:g}, n={n:,}, k={ks}, {args.trials} trials; elapsed={time.perf_counter()-started:.1f}s", flush=True)
    summary = summarize(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Saved {len(rows)} trial/schedule rows in {args.out}", flush=True)


if __name__ == "__main__":
    main()
