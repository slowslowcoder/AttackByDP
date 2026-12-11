"""Validate saved experiment artifacts and generate manuscript tables."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from bayes_snap import DATASETS


POLICIES = ["random", "true", "dp", "prior", "bayes_density", "bayes_mf"]
RELATIVE_POLICIES = [p for p in POLICIES if p != "true"]
# Keep all saved outcomes in validation and summaries; select manuscript columns here.
DISPLAY_POLICIES = [p for p in POLICIES if p != "bayes_density"]
RELATIVE_DISPLAY_POLICIES = [p for p in DISPLAY_POLICIES if p != "true"]


def stacked(*lines):
    """A right-aligned multi-line table header cell."""
    return r"\begin{tabular}[b]{@{}r@{}}" + r"\\".join(lines) + r"\end{tabular}"


TRUE_HEAD = stacked("Attacks using", "true degrees")
DP_HEAD = stacked("Attacks using", "degrees published", "from DP")
RANDOM_HEAD = stacked("Random", "attacks")
PRIOR_HEAD = stacked("Attacks using", "only prior", "information")
BAYES_HEAD = stacked("Attacks using", "prior information", "and DP degrees")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/edge_gibbs"))
    # Graph-edge budget shown in the per-network table; the per-budget table varies it.
    parser.add_argument("--table-epsilon", type=float, default=1.0)
    args = parser.parse_args()
    config = json.loads((args.out / "config.json").read_text())
    policies = POLICIES
    if "source_config" in config:
        # Output of edge_public_sensitivity.py: same graphs and releases, fewer public vertices.
        policies = [p for p in POLICIES if p in config["policies"]]
        config = {**config["source_config"], "public": config["public"]}
    relative_policies = [p for p in policies if p != "true"]
    by_key = {}
    all_rows = []
    summaries = []
    for name in DATASETS:
        path = args.out / f"{name}.csv"
        if not path.exists():
            raise ValueError(f"Missing network results: {name}")
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        expected = config["targets"] * config["releases"] * len(config["epsilon"]) * len(policies)
        assert len(rows) == expected, (name, len(rows), expected)
        artifacts = np.load(args.out / f"{name}_artifacts.npz", allow_pickle=False)
        train_ids = set(artifacts["training_ids"].ravel().tolist())
        seen_test_ids = set()
        for target in range(config["targets"]):
            ids = set(artifacts[f"target_{target}_ids"].tolist())
            assert not ids & train_ids, "Training/test leakage"
            assert not ids & seen_test_ids, "Test graphs overlap"
            seen_test_ids.update(ids)
        for row in rows:
            for field in ("target", "release", "edges", "unknown_edges", "target_edges"):
                row[field] = int(row[field])
            row["epsilon"] = float(row["epsilon"])
            key = (name, row["target"], row["release"], row["epsilon"], row["policy"])
            assert key not in by_key, key
            by_key[key] = row
            graph = artifacts[f"target_{row['target']}_graph"]
            public = artifacts[f"target_{row['target']}_public"]
            choices = json.loads(row["choices"])
            trajectory = json.loads(row["trajectory"])
            assert len(set(choices)) == config["budget"]
            assert not public[choices].any()
            observed = public.copy()
            actual = [0]
            for v in choices:
                actual.append(actual[-1] + int(graph[v, ~observed].sum()))
                observed[v] = True
            assert trajectory == actual
            assert row["edges"] == actual[-1] <= row["unknown_edges"]
        all_rows.extend(rows)

        def paired_difference(epsilon, policy, baseline):
            """Mean of target-level paired differences and its 95% t interval over targets."""
            differences = []
            for target in range(config["targets"]):
                paired = [by_key[(name, target, release, epsilon, policy)]["edges"]
                          - by_key[(name, target, release, epsilon, baseline)]["edges"]
                          for release in range(config["releases"])]
                differences.append(np.mean(paired))
            delta = float(np.mean(differences))
            half = float(t.ppf(0.975, len(differences) - 1) * np.std(differences, ddof=1) / np.sqrt(len(differences)))
            return delta, [delta - half, delta + half]

        for epsilon in config["epsilon"]:
            selected = [r for r in rows if r["epsilon"] == epsilon]
            means = {p: float(np.mean([r["edges"] for r in selected if r["policy"] == p])) for p in policies}
            delta, ci = paired_difference(epsilon, "bayes_mf", "dp")
            delta_prior, ci_prior = paired_difference(epsilon, "bayes_mf", "prior")
            rhats = np.array([v for r in selected if r["policy"].startswith("bayes") for v in json.loads(r["rhats"])])
            summaries.append(dict(dataset=name, epsilon=epsilon, means=means,
                                  unknown_edges=float(np.mean([r["unknown_edges"] for r in selected])),
                                  target_edges=float(np.mean([r["target_edges"] for r in selected])),
                                  paired_mf_minus_dp=delta, target_level_ci=ci,
                                  paired_mf_minus_prior=delta_prior, target_level_ci_mf_minus_prior=ci_prior,
                                  max_rhat=float(rhats.max()), rhat_gt_1_1=int((rhats > 1.1).sum()),
                                  posterior_evaluations=len(rhats)))
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")

    table = [r"\begin{table*}[t]", r"\centering\small",
             rf"\caption{{Edge-level attacks at graph-edge $\varepsilon={args.table_epsilon:g}$ ($b={2 / args.table_epsilon:g}$), averaged over the 10 test graphs of each network ({config['size']} vertices, {config['public']} public) and five DP releases per test graph. Edges is the number of edges in a test graph; the other columns give the number of edges disclosed by eight node compromises, excluding those disclosed by public users.}}\label{{tab:edge-snap}}",
             r"\begin{tabular}{@{}lr@{\qquad}rrrrr@{}}", r"\toprule",
             rf"Dataset & Edges & {RANDOM_HEAD} & {TRUE_HEAD} & {DP_HEAD} & {PRIOR_HEAD} & {BAYES_HEAD}\\", r"\midrule"]
    for name in DATASETS:
        r = next(r for r in summaries if r["dataset"] == name and r["epsilon"] == args.table_epsilon)
        cells = [f"{r['target_edges']:.1f}"] + [f"{r['means'][p]:.1f}" for p in ("random", "true", "dp", "prior", "bayes_mf")]
        table.append(name.replace("_", " ") + " & " + " & ".join(cells) + r"\\")
    table += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (args.out / "table_by_network.tex").write_text("\n".join(table) + "\n")

    aggregate = []
    table = [r"\begin{table}[t]", r"\centering\scriptsize",
             r"\caption{Edge-level disclosure as a percentage of true-degree greedy on the same test graph, averaged equally over 90 test graphs (10 per network) after averaging five releases per test graph. All policies make eight sequential compromises.}\label{tab:edge-epsilon}",
             r"\begin{tabular}{@{}crrrr@{}}", r"\toprule",
             rf"$\varepsilon$ & {RANDOM_HEAD} & {DP_HEAD} & {PRIOR_HEAD} & {BAYES_HEAD}\\", r"\midrule"]
    for epsilon in sorted(config["epsilon"]):
        ratios = defaultdict(list)
        for name in DATASETS:
            for target in range(config["targets"]):
                truth = by_key[(name, target, 0, epsilon, "true")]["edges"]
                assert truth > 0
                for p in relative_policies:
                    value = np.mean([by_key[(name, target, release, epsilon, p)]["edges"]
                                     for release in range(config["releases"])])
                    ratios[p].append(100 * value / truth)
        means = {p: float(np.mean(vals)) for p, vals in ratios.items()}
        aggregate.append(dict(epsilon=epsilon, percentages=means))
        table.append(f"{epsilon:g} & " + " & ".join(f"{means[p]:.1f}" for p in RELATIVE_DISPLAY_POLICIES) + r"\\")
    table += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (args.out / "table_by_epsilon.tex").write_text("\n".join(table) + "\n")
    (args.out / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2))
    print(f"Validated {len(all_rows)} policy outcomes, every trajectory, and train/test separation.")
    print("Diagnostic maximum:", max(r["max_rhat"] for r in summaries))
    print("Posterior evaluations with Rhat > 1.1:", sum(r["rhat_gt_1_1"] for r in summaries),
          "/", sum(r["posterior_evaluations"] for r in summaries))


if __name__ == "__main__":
    main()
