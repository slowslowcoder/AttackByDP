"""Four panels: gamma=2.3 and 2.7, each varying n and varying k."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/chung_lu_sweeps"))
    parser.add_argument("--figure", type=Path, default=Path("figures/chung_lu_recovery.pdf"))
    parser.add_argument("--max-k", type=int, default=20, help="largest budget k shown in the budget panels")
    args = parser.parse_args()
    rows = json.loads((args.out / "summary.json").read_text())
    config = json.loads((args.out / "config.json").read_text())
    gammas = sorted({r["gamma"] for r in rows})
    series = [("graph_recovery", "True degrees select targets with highest weights", "#666666", "--", "^"),
              ("dp_true_equal", "Degrees published from DP and true degrees select the same targets", "#eb6834", "-", "s"),
              ("joint_recovery", "Both algorithms select targets with highest weights", "#2a78d6", "-", "o")]
    plt.rcParams.update({"font.size": 6.5, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(len(gammas), 2, figsize=(3.35, 3.3), sharey=True, squeeze=False)
    for i, gamma in enumerate(gammas):
        for j, experiment in enumerate(("size", "budget")):
            ax = axes[i, j]
            xkey = "n" if experiment == "size" else "k"
            data = sorted([r for r in rows if r["experiment"] == experiment and r["gamma"] == gamma
                           and (experiment == "size" or r["k"] <= args.max_k)], key=lambda r: r[xkey])
            x = [r[xkey] for r in data]
            for key, label, color, style, marker in series:
                ax.plot(x, [100 * r[key] for r in data], label=label, color=color,
                        linestyle=style, linewidth=1.0, marker=marker, markersize=2.2,
                        markerfacecolor="white" if key != "joint_recovery" else color,
                        markeredgewidth=0.7)
                ax.fill_between(x, [100 * r[key + "_ci"][0] for r in data],
                                [100 * r[key + "_ci"][1] for r in data], color=color, alpha=0.10, linewidth=0)
            letter = chr(ord("a") + 2 * i + j)
            fixed = f"k={config['fixed_k']}" if experiment == "size" else rf"n={config['fixed_n']:,}"
            ax.set_title(rf"({letter}) $\gamma={gamma:g}$, ${fixed}$", fontsize=6.5, pad=4)
            if experiment == "size":
                ax.set_xscale("log")
                ax.set_xticks([1000, 10000, 100000, 1000000], [r"$10^3$", r"$10^4$", r"$10^5$", r"$10^6$"])
                ax.set_xlabel("Vertices $n$")
            else:
                ax.set_xticks([1] + list(range(5, args.max_k + 1, 5)))
                ax.set_xlabel("Compromised vertices $k$")
            ax.minorticks_off()
            ax.set_ylim(-3, 103)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.grid(axis="y", color="#e4e3df", linewidth=0.5)
            ax.tick_params(length=2.5, width=0.6)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            if j == 0:
                ax.set_ylabel("Recovery (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=1,
               frameon=False, handlelength=2.5, fontsize=6.5, labelspacing=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.88), pad=0.4, h_pad=1.2, w_pad=1.5)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".png"), dpi=220, bbox_inches="tight")
    lines = ["# Chung--Lu size and budget sweeps", "", "Each frequency uses 100 independent graph/release pairs; budget points are paired within each graph.", "",
             "| gamma | sweep | n | k | graph recovery | joint recovery | DP/true agreement |", "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['gamma']} | {r['experiment']} | {r['n']} | {r['k']} | {r['graph_recovery']:.2f} | {r['joint_recovery']:.2f} | {r['dp_true_equal']:.2f} |")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {args.figure} and summary.md")


if __name__ == "__main__":
    main()
