"""Illustration for Section 4.1: the gap condition of Lemma 4.1 and how weight gaps shrink with rank.

Panel (a) is a schematic with illustrative numbers. Panel (b) plots the gap w_k - w_{k+1}
between consecutive Chung--Lu weights w_i = c (n/i)^(1/(gamma-1)) against the threshold
2 beta = 2 b log(n/delta). Needs numpy and matplotlib only; no experiment data.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TOP, REST, NEUTRAL = "#eb6834", "#8a8a85", "#3d3d3a"
GAMMA_STYLE = {2.3: dict(color="#2a78d6", marker="o"), 2.7: dict(color="#1baf7a", marker="^")}


def schematic(ax):
    """Degrees on a line with noise intervals [d - beta, d + beta]; top-k in orange."""
    degrees = [72, 60, 49, 32, 28, 23]
    k, beta = 3, 5
    for rank, d in enumerate(degrees, start=1):
        color = TOP if rank <= k else REST
        ax.plot([d - beta, d + beta], [rank, rank], color=color, linewidth=2.2, solid_capstyle="butt", alpha=0.45)
        ax.plot(d, rank, "o", color=color, markersize=3.2, zorder=3)
    low_top, high_rest = degrees[k - 1] - beta, degrees[k] + beta
    ax.axvspan(high_rest, low_top, color="#e4e3df", zorder=0, linewidth=0)
    y = k + 0.5
    ax.annotate("", xy=(degrees[k - 1], y), xytext=(degrees[k], y),
                arrowprops=dict(arrowstyle="<->", color=NEUTRAL, linewidth=0.7, shrinkA=0, shrinkB=0))
    # Between the rows of ranks k and k+1, to the right of the arrow, nothing else is drawn.
    ax.text(degrees[k - 1] + 2, y, r"gap $>2\beta$", ha="left", va="center", fontsize=6)
    ax.text(degrees[0] + beta + 1.5, 1, r"$\pm\beta$", va="center", fontsize=6, color=TOP)
    ax.text(77, 2.0, f"top-{k}", color=TOP, fontsize=6, va="center", ha="left")
    ax.text(77, 5.0, "others", color=REST, fontsize=6, va="center", ha="left")
    ax.set_xlim(15, 90)
    ax.set_ylim(len(degrees) + 0.7, 0.3)
    ax.set_yticks(range(1, len(degrees) + 1))
    ax.set_xticks([])
    ax.set_xlabel("Degree")
    ax.set_ylabel("Rank")
    ax.set_title("(a) Gap condition (Lemma 4.1)", fontsize=6.5, pad=3)


def weight_gaps(ax, n, b, delta, kmax, ymax):
    threshold = 2 * b * math.log(n / delta)
    k = np.arange(1, kmax + 1)
    for gamma, style in GAMMA_STYLE.items():
        w = (n / np.arange(1, kmax + 2)) ** (1 / (gamma - 1))
        gap = w[:-1] - w[1:]
        ax.plot(k, gap, color=style["color"], linewidth=1.1, label=rf"$\gamma={gamma:g}$", zorder=3)
        last = int(k[gap > threshold].max())
        ax.plot(last, gap[last - 1], style["marker"], color=style["color"], markersize=3.5, zorder=4)
    ax.axhline(threshold, color=NEUTRAL, linewidth=0.8, linestyle="--", zorder=2)
    ax.text(kmax / 2, threshold + 0.02 * ymax, r"$2\beta$", ha="center", va="bottom", fontsize=6.5, color=NEUTRAL)
    ax.set_xlim(0, kmax + 0.5)
    # The first gaps for the smaller gamma run off the top; the cap keeps the 2*beta crossings readable.
    ax.set_ylim(0, ymax)
    ax.set_xticks([1] + list(range(5, kmax + 1, 5)))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel(r"Rank $k$")
    ax.set_ylabel(r"$w_k-w_{k+1}$")
    ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.6)
    ax.set_title(rf"(b) Weight gaps, $n=10^{{{int(round(math.log10(n)))}}}$", fontsize=6.5, pad=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=10**5)
    parser.add_argument("--b", type=float, default=2.0, help="Laplace scale")
    parser.add_argument("--ymax", type=float, default=300.0, help="upper limit of the gap axis")
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--kmax", type=int, default=15)
    parser.add_argument("--figure", type=Path, default=Path("figures/recovery_illustration.pdf"))
    args = parser.parse_args()
    plt.rcParams.update({"font.size": 6.5, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.35, 1.6), gridspec_kw=dict(width_ratios=[1, 1.1]))
    schematic(left)
    weight_gaps(right, args.n, args.b, args.delta, args.kmax, args.ymax)
    for ax in (left, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=0.5, colors=NEUTRAL)
    right.grid(axis="y", which="major", color="#e4e3df", linewidth=0.5, zorder=0)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, bbox_inches="tight")
    fig.savefig(args.figure.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {args.figure}; 2*beta = {2 * args.b * math.log(args.n / args.delta):.1f}")


if __name__ == "__main__":
    main()
