"""Paired degree-prior epsilon sweep on full ca-GrQc; generate a two-panel figure.

Uses the original Section 4.3 implementation and seeds. Public sets and unit
Laplace noise are held fixed across budgets, and noise is scaled by 2/epsilon.
"""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

import bayes_snap as attack


NAME = "ca-GrQc"
EPSILONS = [i / 10 for i in range(1, 11)]
POLICIES = ["random", "true", "dp", "prior", "bayes"]


def summarize(rows, out):
    keyed = {(float(r["epsilon"]), int(r["trial"])): r for r in rows}
    assert len(keyed) == len(rows) == len(EPSILONS) * attack.TRIALS
    original = [r for r in csv.DictReader(Path("bayes_snap_results.csv").open()) if r["dataset"] == NAME]
    for old in original:
        new = keyed[0.2, int(old["trial"])]
        for key in old.keys() - {"dataset", "trial"}:
            assert int(new[key]) == int(old[key]), (key, old["trial"], new[key], old[key])
    for trial in range(attack.TRIALS):
        for key in ("random", "sim_true", "seq_true", "sim_prior", "seq_prior"):
            assert len({int(keyed[e, trial][key]) for e in EPSILONS}) == 1, (trial, key)
    summary = []
    for epsilon in EPSILONS:
        selected = [keyed[epsilon, i] for i in range(attack.TRIALS)]
        entry = dict(epsilon=epsilon, epsilon_user=epsilon / 2, noise_scale=2 / epsilon)
        for mode in ("sim", "seq"):
            means = {p: float(np.mean([int(r["random" if p == "random" else mode + "_" + p])
                                      for r in selected])) for p in POLICIES}
            # Table 3 reports ratios of trial means; use the same normalization.
            entry[mode] = dict(edges=means, percentages={p: 100 * v / means["true"] for p, v in means.items()})
        summary.append(entry)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = ["# Degree-prior attacks on ca-GrQc across privacy budgets", "",
              "Full graph, 5% public vertices, 50 compromises, 10 paired trials. "
              "Graph-edge epsilon ranges from 0.1 to 1; per-user epsilon is half this value. "
              "Each trial reuses its public set and unit-Laplace noise across budgets. "
              "Percentages are ratios of mean disclosure to mean true-degree disclosure in the same mode, as in the Section 4.3 table.", "",
              "| Mode | Epsilon | True degree (edges) | Random (%) | DP only (%) | Prior only (%) | Bayesian (%) |",
              "|---|---|---|---|---|---|---|"]
    for mode, label in (("sim", "Simultaneous"), ("seq", "Sequential")):
        for r in summary:
            p = r[mode]["percentages"]
            report.append(f"| {label} | {r['epsilon']:g} | {r[mode]['edges']['true']:.1f} | {p['random']:.2f} | {p['dp']:.2f} | {p['prior']:.2f} | {p['bayes']:.2f} |")
    report += ["", "Validation: every outcome at graph-edge epsilon 0.2 exactly matches the original 10 ca-GrQc trials. "
               "Random, true-degree, and prior-only outcomes are identical across budgets within each trial. "
               "True-degree selection is a reference policy, so percentages above 100 are possible.", ""]
    (out / "summary.md").write_text("\n".join(report), encoding="utf-8")
    return summary


def plot(summary, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from plot_edge_epsilon import LEGEND_ORDER, SERIES

    # Two side-by-side panels in one column; fonts, lines, and markers match Figure 4.
    font, scale = 6.5, 0.7
    plt.rcParams.update({"font.size": font, "font.family": "serif", "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 1.75), sharey=True)
    top = max(r[mode]["percentages"][p] for r in summary for mode in ("sim", "seq") for p in POLICIES)
    for ax, mode, title in zip(axes, ("sim", "seq"), ("(a) Simultaneous", "(b) Sequential")):
        ax.axhline(100, color="#b4b4ae", linewidth=0.6, linestyle=":", zorder=1)
        for key, label, color, marker, style, width, size, filled in SERIES:
            if key == "bayes_mf":
                key = "bayes"
            ax.plot(EPSILONS, [r[mode]["percentages"][key] for r in summary], color=color, linestyle=style,
                    linewidth=scale * width, marker=marker, markersize=scale * size,
                    markerfacecolor=color if filled else "white", markeredgecolor="white" if filled else color,
                    markeredgewidth=0.6 if filled else 0.8, label=label, zorder=3)
        ax.set_title(title, fontsize=font, pad=3)
        ax.set_ylim(0, 10 * math.ceil((top + 4) / 10))
        # Every budget is plotted; every other one is labelled to fit the narrow panel.
        ax.set_xticks(EPSILONS[1::2])
        ax.set_xticklabels([f"{e:g}" for e in EPSILONS[1::2]])
        ax.set_xlabel(r"Graph-edge budget $\varepsilon$")
        ax.minorticks_off()
        ax.grid(axis="y", color="#e4e3df", linewidth=0.5, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2.0, width=0.6, pad=2, colors="#3d3d3a")
    axes[0].set_ylabel("Disclosure (% of true degree)")
    handles, labels = axes[0].get_legend_handles_labels()
    mapping = dict(zip(labels, handles))
    order = LEGEND_ORDER
    fig.legend([mapping[k] for k in order], order, loc="lower center", bbox_to_anchor=(0.5, 0.99),
               ncol=1, frameon=False, handlelength=1.8, columnspacing=1.0, handletextpad=0.4,
               borderaxespad=0.0)
    fig.tight_layout(pad=0.3, w_pad=1.2)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, bbox_inches="tight")
    fig.savefig(destination.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"Saved {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/snap/ca-GrQc.txt.gz"))
    parser.add_argument("--out", type=Path, default=Path("results/degree_epsilon_grqc"))
    parser.add_argument("--figure", type=Path, default=Path("figures/degree_epsilon_grqc.pdf"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-plot", action="store_true", help="Save results without requiring matplotlib")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=NAME, source=str(args.data), source_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  epsilon=EPSILONS, rho=attack.RHO, budget=attack.K, trials=attack.TRIALS, seed=attack.SEED,
                  pairing="same public masks and unit Laplace noise across epsilon; same release across policies",
                  normalization="ratio of mean disclosure to mean true-degree disclosure within each mode",
                  implementation_sha256=hashlib.sha256(Path(attack.__file__).read_bytes()).hexdigest())
    cfg = args.out / "config.json"
    if cfg.exists():
        assert json.loads(cfg.read_text()) == config, "Experiment configuration changed"
        if not (args.resume or args.plot_only):
            parser.error("Output exists; use --resume, --plot-only, or another output directory")
    cfg.write_text(json.dumps(config, indent=2) + "\n")
    csv_path = args.out / "trials.csv"
    rows = list(csv.DictReader(csv_path.open())) if csv_path.exists() else []
    completed = {(float(r["epsilon"]), int(r["trial"])) for r in rows}
    if not args.plot_only:
        n, m, indptr, indices = attack.load(args.data)
        deg = np.diff(indptr)
        artifacts = dict(n=n, m=m, indptr=indptr, indices=indices)
        index = attack.DATASETS.index(NAME)
        for trial in range(attack.TRIALS):
            rng = np.random.default_rng([attack.SEED, index, trial])
            mask = np.zeros(n, dtype=bool)
            mask[rng.choice(n, size=int(round(attack.RHO * n)), replace=False)] = True
            artifacts[f"public_{trial}"] = mask
            artifacts[f"unit_noise_{trial}"] = rng.laplace(0, 1, size=n)
        np.savez_compressed(args.out / "artifacts.npz", **artifacts)
        started = time.perf_counter()
        for epsilon in EPSILONS:
            attack.B = 2 / epsilon
            attack.W = int(math.ceil(40 * attack.B))
            for trial in range(attack.TRIALS):
                if (epsilon, trial) in completed:
                    continue
                values = attack.run_trial(n, indptr, indices, deg, np.random.default_rng([attack.SEED, index, trial]))
                row = dict(dataset=NAME, epsilon=epsilon, epsilon_user=epsilon / 2, trial=trial, **values)
                with csv_path.open("a", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    if not rows:
                        writer.writeheader()
                    writer.writerow(row)
                rows.append(row)
            print(f"epsilon={epsilon:g}: {attack.TRIALS} trials complete, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    summary = summarize(rows, args.out)
    if not args.no_plot:
        plot(summary, args.figure)


if __name__ == "__main__":
    main()
