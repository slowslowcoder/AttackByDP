"""Section 3.3: fixed-k size sweeps and fixed-n budget sweeps.

Uses the validated sampler and recovery measures from chung_lu_recovery.py.
Parameter-based seeds preserve the graph/release draws of the earlier experiment.
"""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numba
import numpy as np

from chung_lu_recovery import measure, sample_graph, top_order, wilson


def summarize_sweeps(rows):
    groups = {}
    for row in rows:
        key = (row["gamma"], row["experiment"], row["n"], row["k"])
        groups.setdefault(key, []).append(row)
    result = []
    for (gamma, experiment, n, k), group in sorted(groups.items()):
        item = dict(gamma=gamma, experiment=experiment, n=n, k=k, trials=len(group),
                    mean_degree=float(np.mean([r["mean_degree"] for r in group])),
                    mean_overlap=float(np.mean([r["overlap"] for r in group])),
                    median_true_gap=float(np.median([r["true_gap"] for r in group])))
        for name in ("graph_recovery", "joint_recovery", "dp_true_equal", "gap_certificate", "true_boundary_tie"):
            successes = sum(r[name] for r in group)
            item[name] = successes / len(group)
            item[name + "_ci"] = wilson(successes, len(group))
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/chung_lu_sweeps"))
    parser.add_argument("--sizes", nargs="+", type=int, default=[1000, 3000, 10000, 30000, 100000, 300000, 1000000])
    parser.add_argument("--gammas", nargs="+", type=float, default=[2.3, 2.7])
    parser.add_argument("--fixed-k", type=int, default=5)
    parser.add_argument("--fixed-n", type=int, default=100000)
    parser.add_argument("--budgets", nargs="+", type=int, default=[1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50])
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--b", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=20261112)
    args = parser.parse_args()
    if min(args.gammas) <= 2 or min(args.c, args.b, args.trials, args.fixed_k, *args.budgets) <= 0:
        parser.error("Require gamma>2 and positive c, b, trials, and budgets.")
    if min(args.sizes) <= args.fixed_k or args.fixed_n <= max(args.budgets):
        parser.error("Every compromise budget must be smaller than its graph size.")
    args.out.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key != "out"}
    config.update(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  sampler_sha256=hashlib.sha256(Path(__file__).with_name("chung_lu_recovery.py").read_bytes()).hexdigest(),
                  releases_per_graph=1, tie_breaking="independent random permutation",
                  vertex_ids="zero-based; weight top-k is range(k)",
                  model="independent p_ij=min(w_i*w_j/W,1), i<j; w_i=c*(n/(i+1))^(1/(gamma-1))")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    rows = []
    started = time.perf_counter()
    with (args.out / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for gamma in args.gammas:
            gamma_key = int(round(gamma * 1000000))
            for n in sorted(set(args.sizes + [args.fixed_n])):
                settings = [("size", args.fixed_k)] if n in args.sizes else []
                if n == args.fixed_n:
                    settings += [("budget", k) for k in args.budgets]
                maxk = max(k for _, k in settings)
                weights = args.c * (n / np.arange(1, n + 1, dtype=float)) ** (1 / (gamma - 1))
                for trial in range(args.trials):
                    seeds = np.random.SeedSequence([args.seed, gamma_key, n, trial]).generate_state(3)
                    graph_seed, noise_seed, tie_seed = map(int, seeds)
                    degree, _ = sample_graph(weights, graph_seed)
                    noise = np.random.default_rng(noise_seed).laplace(0, args.b, n)
                    ties = np.random.default_rng(tie_seed).permutation(n)
                    true = top_order(degree, maxk + 1, ties)
                    dp = top_order(degree + noise, maxk, ties)
                    common = dict(gamma=gamma, n=n, trial=trial, c=args.c, b=args.b,
                                  graph_seed=graph_seed, noise_seed=noise_seed, tie_seed=tie_seed,
                                  edges=int(degree.sum()) // 2, mean_degree=float(degree.mean()),
                                  degree_sha256=hashlib.sha256(degree.tobytes()).hexdigest(),
                                  max_abs_noise=float(np.max(np.abs(noise))))
                    for experiment, k in settings:
                        row = dict(common, experiment=experiment, **measure(degree, noise, ties, k, true, dp, args.b))
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                stream.flush()
                print(f"gamma={gamma:g}, n={n:,}, {len(settings)} settings, {args.trials} trials; elapsed={time.perf_counter()-started:.1f}s", flush=True)
    (args.out / "summary.json").write_text(json.dumps(summarize_sweeps(rows), indent=2) + "\n")
    print(f"Saved {len(rows)} trial/setting rows in {args.out}", flush=True)


if __name__ == "__main__":
    main()
