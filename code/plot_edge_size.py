"""Plot edge-level disclosure against the test-graph size at a fixed budget.

Reads <root>/n<size>/<dataset>.csv written by edge_gibbs_snap.py (one run per size)
and writes the figure plus a JSON summary; needs numpy, scipy, and matplotlib.
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_edge_epsilon import LEGEND_ORDER, SERIES

# Plotted policies plus the true-degree benchmark used to normalize them.
POLICIES = [key for key, *_ in SERIES] + ["true"]


def summarize(path, epsilon):
    """Mean percentage of true-degree greedy per policy, and MF - prior paired CI in edges."""
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if float(r["epsilon"]) == epsilon]
    targets = sorted({int(r["target"]) for r in rows})
    edges = {(int(r["target"]), r["policy"]): [] for r in rows}
    for r in rows:
        edges[int(r["target"]), r["policy"]].append(int(r["edges"]))
    per_target = {p: np.array([np.mean(edges[target, p]) for target in targets]) for p in POLICIES}
    truth = per_target["true"]
    assert np.all(truth > 0)
    differences = per_target["bayes_mf"] - per_target["prior"]
    half = t.ppf(0.975, len(targets) - 1) * differences.std(ddof=1) / math.sqrt(len(targets))
    return dict(targets=len(targets),
                percentages={p: float(np.mean(100 * per_target[p] / truth)) for p in POLICIES},
                mf_minus_prior=float(differences.mean()),
                mf_minus_prior_ci=[float(differences.mean() - half), float(differences.mean() + half)],
                target_edges=float(np.mean([int(r["target_edges"]) for r in rows])),
                max_rhat=max((v for r in rows if r["policy"] == "bayes_mf" for v in json.loads(r["rhats"])), default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/edge_size"))
    parser.add_argument("--dataset", default="soc-Epinions1")
    parser.add_argument("--epsilon", type=float, default=0.5)
    parser.add_argument("--figure", type=Path, default=Path("figures/edge_size.pdf"))
    parser.add_argument("--omit", nargs="*", default=[], choices=[key for key, *_ in SERIES],
                        help="policies to leave out of the figure (still summarized)")
    args = parser.parse_args()
    shown = [series for series in SERIES if series[0] not in args.omit]
    legend_order = [label for label in LEGEND_ORDER if label in {s[1] for s in shown}]
    runs = sorted((int(d.name[1:]), d) for d in args.root.glob("n*") if (d / f"{args.dataset}.csv").exists())
    sizes = [n for n, _ in runs]
    results = {n: summarize(d / f"{args.dataset}.csv", args.epsilon) for n, d in runs}
    (args.root / "summary.json").write_text(json.dumps(
        {"dataset": args.dataset, "epsilon": args.epsilon, "by_size": results}, indent=2) + "\n")

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    for key, label, color, marker, style, width, size, filled in shown:
        ax.plot(sizes, [results[n]["percentages"][key] for n in sizes], color=color, linestyle=style,
                linewidth=width, marker=marker, markersize=size,
                markerfacecolor=color if filled else "white",
                markeredgecolor="white" if filled else color,
                markeredgewidth=0.8 if filled else 1.0, label=label, zorder=3)
    ax.set_xticks(sizes)
    ax.set_xticklabels([f"{n:g}" for n in sizes])
    ax.set_xlabel(r"Vertices per test graph $n$")
    ax.set_ylabel("Disclosure (% of true degree)")
    # The axis spans only the plotted series (the true-degree benchmark is always 100%).
    top = max(results[n]["percentages"][s[0]] for n in sizes for s in shown)
    bottom = min(results[n]["percentages"][s[0]] for n in sizes for s in shown)
    ax.set_ylim(10 * math.floor((bottom - 3) / 10), min(100, 10 * math.ceil((top + 3) / 10)))
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, colors="#3d3d3a")
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))
    ax.legend([handles[label] for label in legend_order], legend_order, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2 if len(legend_order) > 3 else len(legend_order),
              frameon=False, handlelength=2.2,
              columnspacing=1.5, handletextpad=0.5, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".png"), dpi=300, bbox_inches="tight")
    for n in sizes:
        r = results[n]
        p = r["percentages"]
        print(f"n={n:>4}: edges={r['target_edges']:.0f} MF={p['bayes_mf']:.1f} DP={p['dp']:.1f} "
              f"prior={p['prior']:.1f} random={p['random']:.1f} MF-prior={r['mf_minus_prior']:.2f} "
              f"[{r['mf_minus_prior_ci'][0]:.2f},{r['mf_minus_prior_ci'][1]:.2f}] maxRhat={r['max_rhat']}")
    print(f"Saved {args.figure}")


if __name__ == "__main__":
    main()
