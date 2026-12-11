"""Two side-by-side panels in one column: (a) edge-level disclosure against the
graph-edge budget over all networks, and (b) against the test-graph size on one network.

Reads the same inputs as plot_edge_epsilon.py and plot_edge_size.py and uses their
series styles, scaled down for the narrower panels; needs numpy, scipy, and matplotlib.
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_edge_epsilon import LEGEND_ORDER, SERIES
from plot_edge_size import summarize

FONT = 6.5
SCALE = 0.7  # line widths and marker sizes relative to the single-panel figures


def draw(ax, x, values, shown):
    for key, label, color, marker, style, width, size, filled in shown:
        ax.plot(x, values(key), color=color, linestyle=style, linewidth=SCALE * width, marker=marker,
                markersize=SCALE * size, markerfacecolor=color if filled else "white",
                markeredgecolor="white" if filled else color,
                markeredgewidth=0.6 if filled else 0.8, label=label, zorder=3)
    ax.minorticks_off()
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.0, width=0.6, pad=2, colors="#3d3d3a")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget-out", type=Path, default=Path("results/edge_gibbs_eps_full"))
    parser.add_argument("--epsilons", nargs="+", type=float,
                        default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--size-root", type=Path, default=Path("results/edge_size_fb"))
    parser.add_argument("--dataset", default="facebook_combined")
    parser.add_argument("--size-epsilon", type=float, default=0.5)
    parser.add_argument("--size-omit", nargs="*", default=["random"], choices=[key for key, *_ in SERIES],
                        help="policies to leave out of panel (b)")
    parser.add_argument("--figure", type=Path, default=Path("figures/edge_results.pdf"))
    args = parser.parse_args()

    aggregate = sorted(json.loads((args.budget_out / "aggregate.json").read_text()), key=lambda r: r["epsilon"])
    missing = set(args.epsilons) - {r["epsilon"] for r in aggregate}
    if missing:
        parser.error(f"No saved results for epsilon {sorted(missing)}")
    aggregate = [r for r in aggregate if r["epsilon"] in args.epsilons]
    epsilons = [r["epsilon"] for r in aggregate]

    runs = sorted((int(d.name[1:]), d) for d in args.size_root.glob("n*")
                  if (d / f"{args.dataset}.csv").exists())
    sizes = [n for n, _ in runs]
    by_size = {n: summarize(d / f"{args.dataset}.csv", args.size_epsilon) for n, d in runs}
    size_series = [s for s in SERIES if s[0] not in args.size_omit]

    plt.rcParams.update({"font.size": FONT, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.35, 1.75))

    draw(left, epsilons, lambda key: [r["percentages"][key] for r in aggregate], SERIES)
    # Every budget is plotted; every other one is labelled to fit the narrow panel.
    left.set_xticks(epsilons[1::2])
    left.set_xticklabels([f"{e:g}" for e in epsilons[1::2]])
    left.set_xlabel(r"Graph-edge budget $\varepsilon$")
    left.set_ylabel("Disclosure (% of true degree)")
    high = max(r["percentages"][key] for r in aggregate for key, *_ in SERIES)
    left.set_ylim(30, min(100, 10 * math.ceil((high + 3) / 10)))
    left.set_title("(a) Nine networks", fontsize=FONT, pad=3)

    draw(right, sizes, lambda key: [by_size[n]["percentages"][key] for n in sizes], size_series)
    right.set_xticks(sizes[1::2])
    right.set_xticklabels([f"{n:g}" for n in sizes[1::2]])
    right.set_xlabel(r"Vertices per test graph $n$")
    values = [by_size[n]["percentages"][s[0]] for n in sizes for s in size_series]
    right.set_ylim(10 * math.floor((min(values) - 3) / 10), min(100, 10 * math.ceil((max(values) + 3) / 10)))
    right.set_title(f"(b) Facebook, $\\varepsilon={args.size_epsilon:g}$", fontsize=FONT, pad=3)

    # Panel (a) draws every policy, so its handles cover the shared legend.
    handles = dict(zip(*reversed(left.get_legend_handles_labels())))
    fig.legend([handles[label] for label in LEGEND_ORDER], LEGEND_ORDER, loc="lower center",
               bbox_to_anchor=(0.5, 0.99), ncol=1, frameon=False, handlelength=1.8,
               columnspacing=1.0, handletextpad=0.4, borderaxespad=0.0)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {args.figure}")


if __name__ == "__main__":
    main()
