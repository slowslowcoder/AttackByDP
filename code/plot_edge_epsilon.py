"""Plot edge-level disclosure against the graph-edge budget (replaces the per-budget table).

Reads aggregate.json written by summarize_edge_gibbs.py; needs only matplotlib.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fixed categorical order (series 1-3); the uninformed baseline stays neutral gray.
# Bayes MF is the emphasized series: thickest line, largest filled markers. The
# baselines are thin with hollow markers. Prior only nearly coincides with Bayes MF
# at small budgets and DP only at large ones, so both are drawn after it, as thin
# lines riding on top of the thick one.
# Columns: key, label, color, marker, line style, line width, marker size, filled.
RANDOM_LABEL = "Random attacks"
DP_LABEL = "Attacks using degrees published from DP"
PRIOR_LABEL = "Attacks using only prior information"
BAYES_LABEL = "Attacks using prior information and DP degrees"
SERIES = [
    ("random", RANDOM_LABEL, "#8a8a85", "D", "--", 1.0, 3.5, False),
    ("bayes_mf", BAYES_LABEL, "#2a78d6", "o", "-", 2.6, 6.0, True),
    ("prior", PRIOR_LABEL, "#1baf7a", "^", "-", 1.0, 4.0, False),
    ("dp", DP_LABEL, "#eb6834", "s", "-", 1.0, 3.5, False),
]
LEGEND_ORDER = [BAYES_LABEL, DP_LABEL, PRIOR_LABEL, RANDOM_LABEL]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/edge_gibbs_eps05"))
    parser.add_argument("--figure", type=Path, default=Path("figures/edge_epsilon.pdf"))
    parser.add_argument("--epsilons", nargs="+", type=float, help="budgets to plot (default: all saved)")
    args = parser.parse_args()
    aggregate = sorted(json.loads((args.out / "aggregate.json").read_text()), key=lambda r: r["epsilon"])
    if args.epsilons:
        missing = set(args.epsilons) - {r["epsilon"] for r in aggregate}
        if missing:
            parser.error(f"No saved results for epsilon {sorted(missing)}")
        aggregate = [r for r in aggregate if r["epsilon"] in args.epsilons]
    epsilons = [r["epsilon"] for r in aggregate]

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    for key, label, color, marker, style, width, size, filled in SERIES:
        ax.plot(epsilons, [r["percentages"][key] for r in aggregate], color=color, linestyle=style,
                linewidth=width, marker=marker, markersize=size,
                markerfacecolor=color if filled else "white",
                markeredgecolor="white" if filled else color,
                markeredgewidth=0.8 if filled else 1.0, label=label, zorder=3)
    # A log axis only for unevenly spaced budgets that span more than a factor of four.
    steps = [b - a for a, b in zip(epsilons, epsilons[1:])]
    evenly_spaced = max(steps) - min(steps) < 1e-9 if steps else True
    if not evenly_spaced and max(epsilons) / min(epsilons) > 4:
        ax.set_xscale("log")
    ax.set_xticks(epsilons)
    ax.set_xticklabels([f"{e:g}" for e in epsilons])
    ax.minorticks_off()
    ax.set_xlabel(r"Graph-edge privacy budget $\varepsilon$")
    ax.set_ylabel("Disclosure (% of true degree)")
    top = max(r["percentages"][key] for r in aggregate for key, *_ in SERIES)
    ax.set_ylim(30, min(100, 10 * math.ceil((top + 3) / 10)))
    ax.grid(axis="y", color="#e4e3df", linewidth=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6, colors="#3d3d3a")
    handles = dict(zip(*reversed(ax.get_legend_handles_labels())))
    ax.legend([handles[label] for label in LEGEND_ORDER], LEGEND_ORDER, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=2.2,
              columnspacing=1.5, handletextpad=0.5, borderaxespad=0.2)
    fig.tight_layout(pad=0.3)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {args.figure}")


if __name__ == "__main__":
    main()
