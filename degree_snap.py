"""Degree-guided compromise on the full SNAP networks (Section 3.2: Table 1 and Figure 1).

Every vertex releases Y_v = d_v + Lap(b) with b = 1 / eps_user. Policies:
  true / dp, simultaneous: compromise the k largest true / noisy degrees
  true / dp, sequential:   Algorithm 1, subtracting each revealed edge from its other endpoint
  random:                  k uniformly random vertices (same for both modes)
Disclosure counts distinct edges with at least one compromised endpoint. Selection order does
not depend on k, so one run with the largest k gives the disclosure for every smaller k.
Every trial is saved; nothing is aggregated before writing raw.csv.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bayes_snap import DATASETS, load

SEED = 20261024


def neighbors(indptr, indices, v):
    return indices[indptr[v]:indptr[v + 1]]


def disclosure_curve(order, indptr, indices, n):
    """Cumulative distinct edges disclosed after compromising order[0], ..., order[i]."""
    taken = np.zeros(n, dtype=bool)
    total, curve = 0, []
    for v in order:
        nb = neighbors(indptr, indices, v)
        total += len(nb) - int(taken[nb].sum())
        taken[v] = True
        curve.append(total)
    return curve


def sequential_order(scores, k, indptr, indices):
    """Algorithm 1 (sequential mode): take the largest score, then subtract revealed edges."""
    z = scores.astype(float).copy()
    order = []
    for _ in range(k):
        v = int(np.argmax(z))
        order.append(v)
        z[v] = -np.inf
        nb = neighbors(indptr, indices, v)
        nb = nb[np.isfinite(z[nb])]
        z[nb] -= 1
    return order


def simultaneous_order(scores, k):
    """The k largest scores; ties broken by vertex index for reproducibility."""
    return np.lexsort((np.arange(len(scores)), -scores))[:k].tolist()


def run_trial(degree, indptr, indices, b, k, rng):
    n = len(degree)
    y = degree + rng.laplace(0.0, b, size=n)
    curves = {
        ("simultaneous", "dp"): disclosure_curve(simultaneous_order(y, k), indptr, indices, n),
        ("sequential", "dp"): disclosure_curve(sequential_order(y, k, indptr, indices), indptr, indices, n),
    }
    random_curve = disclosure_curve(rng.choice(n, size=k, replace=False).tolist(), indptr, indices, n)
    curves["simultaneous", "random"] = curves["sequential", "random"] = random_curve
    return curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/snap"))
    parser.add_argument("--out", type=Path, default=Path("results/degree_snap"))
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--k", type=int, default=50, help="budget for Table 1")
    parser.add_argument("--eps", type=float, default=0.1, help="per-user epsilon for Table 1")
    parser.add_argument("--sweep-dataset", default="facebook_combined")
    parser.add_argument("--sweep-kmax", type=int, default=300)
    parser.add_argument("--sweep-eps-k", type=int, default=200, help="budget for the epsilon sweep")
    parser.add_argument("--sweep-eps", nargs="+", type=float,
                        default=[round(0.01 * i, 2) for i in range(1, 21)])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["experiment", "dataset", "eps_user", "trial", "mode", "policy", "k", "edges"]
    rows, graphs = [], {}

    for index, name in enumerate(DATASETS):
        n, m, indptr, indices = load(args.data / f"{name}.txt.gz")
        degree = np.diff(indptr).astype(float)
        graphs[name] = dict(vertices=n, edges=m)
        kmax = max(args.k, max(args.sweep_kmax, args.sweep_eps_k) if name == args.sweep_dataset else 0)
        # True-degree selection does not depend on the noise, so it is one deterministic run.
        true_curves = {
            "simultaneous": disclosure_curve(simultaneous_order(degree, kmax), indptr, indices, n),
            "sequential": disclosure_curve(sequential_order(degree, kmax, indptr, indices), indptr, indices, n),
        }
        sweeps = [("table", args.eps, [args.k])]
        if name == args.sweep_dataset:
            sweeps.append(("budget", args.eps, list(range(1, args.sweep_kmax + 1))))
            sweeps += [("epsilon", eps, [args.sweep_eps_k]) for eps in args.sweep_eps]
        for experiment, eps, ks in sweeps:
            for mode in ("simultaneous", "sequential"):
                rows += [dict(experiment=experiment, dataset=name, eps_user=eps, trial="", mode=mode,
                              policy="true", k=k, edges=true_curves[mode][k - 1]) for k in ks]
            eps_index = 0 if experiment != "epsilon" else 1 + args.sweep_eps.index(eps)
            for trial in range(args.trials):
                rng = np.random.default_rng([SEED, index, eps_index, trial])
                curves = run_trial(degree, indptr, indices, 1.0 / eps, max(ks), rng)
                for (mode, policy), curve in curves.items():
                    rows += [dict(experiment=experiment, dataset=name, eps_user=eps, trial=trial, mode=mode,
                                  policy=policy, k=k, edges=curve[k - 1]) for k in ks]
        print(f"{name}: n={n}, m={m}", flush=True)

    with (args.out / "raw.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    config = dict(vars(args), data=str(args.data), out=str(args.out), seed=SEED, graphs=graphs,
                  noise="Y_v = d_v + Laplace(1 / eps_user), independent per vertex and trial")
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Wrote {len(rows)} rows to {args.out / 'raw.csv'}")


if __name__ == "__main__":
    main()
