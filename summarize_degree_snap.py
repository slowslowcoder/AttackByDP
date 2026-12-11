"""Build Table 1 and Figure 1 from the raw trials written by degree_snap.py.

Needs numpy and matplotlib. Means are over the saved trials; shaded bands are +/- one
standard deviation across trials.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from bayes_snap import DATASETS

# Same roles as Figures 3 and 4: DP only is orange, the uninformed baseline is gray.
STYLE = {
    "true": dict(label="Attacks using true degrees", color="#3d3d3a", linestyle="-", linewidth=1.2),
    "dp": dict(label="Attacks using degrees published from DP", color="#eb6834", linestyle="-", linewidth=1.6),
    "random": dict(label="Random attacks", color="#8a8a85", linestyle="--", linewidth=1.0),
}


def load_rows(path):
    groups = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            key = (r["experiment"], r["dataset"], float(r["eps_user"]), r["mode"], r["policy"], int(r["k"]))
            groups[key].append(float(r["edges"]))
    return groups


def stacked(*lines):
    """A right-aligned multi-line table header cell."""
    return r"\begin{tabular}[b]{@{}r@{}}" + r"\\".join(lines) + r"\end{tabular}"


TRUE_HEAD = stacked("Attacks using", "true degrees")
DP_HEAD = stacked("Attacks using", "degrees published", "from DP")
RANDOM_HEAD = stacked("Random", "attacks")


def table(groups, config, out):
    k, eps = config["k"], config["eps"]
    lines = [r"\begin{table*}[t]",
             rf"\caption{{Distinct edges disclosed on nine SNAP networks ($k={k}$, $\varepsilon_{{\mathrm{{user}}}}={eps:g}$), averaged over {config['trials']} DP releases. DP/True is the mean disclosure of attacks using degrees published from DP as a percentage of that of attacks using true degrees; random attacks are the same in both modes.}}\label{{tab:snap}}",
             r"\centering\small", r"\begin{tabular}{@{}lrr@{\qquad}rrr@{\qquad}rrr@{\qquad}r@{}}", r"\toprule",
             r"& & & \multicolumn{3}{c}{Simultaneous attack} & \multicolumn{3}{c}{Sequential attack} &\\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             rf"Dataset & $n$ & $|E|$ & {TRUE_HEAD} & {DP_HEAD} & DP/True & {TRUE_HEAD} & {DP_HEAD} & DP/True & {RANDOM_HEAD}\\",
             r"\midrule"]
    summary = {}
    for name in DATASETS:
        mean = lambda mode, policy: float(np.mean(groups["table", name, eps, mode, policy, k]))
        row = {f"{mode}_{policy}": mean(mode, policy) for mode in ("simultaneous", "sequential")
               for policy in ("true", "dp", "random")}
        summary[name] = row
        g = config["graphs"][name]
        cells = [f"{g['vertices']:,}", f"{g['edges']:,}"]
        for mode in ("simultaneous", "sequential"):
            true, dp = row[f"{mode}_true"], row[f"{mode}_dp"]
            ratio = 100 * dp / true
            # Two decimals only where one decimal would round a shortfall up to 100.0%.
            digits = 2 if ratio < 100 and round(ratio, 1) == 100 else 1
            cells += [f"{true:,.0f}", f"{dp:,.1f}", f"{ratio:.{digits}f}\\%"]
        cells.append(f"{row['simultaneous_random']:,.1f}")
        lines.append(name.replace("_", " ") + " & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (out / "table_snap.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def panel(ax, groups, experiment, name, eps_values, ks, mode, x, xlabel, title):
    for policy, style in STYLE.items():
        values = [groups[experiment, name, eps, mode, policy, k] for eps in eps_values for k in ks]
        mean = np.array([np.mean(v) for v in values])
        ax.plot(x, mean, zorder=3, **style)
        if policy != "true":
            sd = np.array([np.std(v) for v in values])
            ax.fill_between(x, mean - sd, mean + sd, color=style["color"], alpha=0.18, linewidth=0, zorder=2)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=7, pad=3)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.5, colors="#3d3d3a")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k"))


def figure(groups, config, path):
    name, eps, k = config["sweep_dataset"], config["eps"], config.get("sweep_eps_k", config["k"])
    ks = list(range(1, config["sweep_kmax"] + 1))
    eps_values = config["sweep_eps"]
    plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.15), sharey="row")
    for col, mode in enumerate(("simultaneous", "sequential")):
        panel(axes[0, col], groups, "budget", name, [eps], ks, mode, ks, "Compromised vertices $k$",
              f"({'ab'[col]}) {mode.capitalize()}, $\\varepsilon_{{\\mathrm{{user}}}}={eps:g}$")
        panel(axes[1, col], groups, "epsilon", name, eps_values, [k], mode, eps_values,
              r"Per-user budget $\varepsilon_{\mathrm{user}}$", f"({'cd'[col]}) {mode.capitalize()}, $k={k}$")
    # Finer gridlines in the budget panels so the gap between (a) and (b) can be read off;
    # both panels share the y-axis, so one locator sets both.
    axes[0, 0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(10000))
    axes[0, 0].yaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(2500))
    for ax in axes[0]:
        ax.grid(axis="y", which="minor", color="#efeeea", linewidth=0.4, zorder=0)
        ax.tick_params(which="minor", length=0)
    for row in range(2):
        axes[row, 0].set_ylabel("Disclosed edges")
    handles = [plt.Line2D([], [], **style) for style in STYLE.values()]
    fig.legend(handles, [s["label"] for s in STYLE.values()], loc="upper center", ncol=1, frameon=False,
               bbox_to_anchor=(0.5, 1.02), handlelength=2.0, labelspacing=0.3)
    fig.tight_layout(pad=0.3, h_pad=1.6, rect=(0, 0, 1, 0.87))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/degree_snap"))
    parser.add_argument("--figure", type=Path, default=Path("figures/degree_snap.pdf"))
    args = parser.parse_args()
    config = json.loads((args.out / "config.json").read_text())
    groups = load_rows(args.out / "raw.csv")
    summary = table(groups, config, args.out)
    figure(groups, config, args.figure)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, row in summary.items():
        print(f"{name:18s} " + " ".join(f"{key}={value:,.1f}" for key, value in row.items()))


if __name__ == "__main__":
    main()
