"""Per-network diagnostics of the test graphs: prior quality and unknown-degree spread.

For every saved test graph, scores the unknown pairs (both endpoints non-public) with the
fitted mutual-public-neighbor prior and reports, per network:
  auc            probability that a random unknown edge gets a higher q than a random nonedge
  zero_mutual    fraction of unknown edges whose endpoints share no public neighbor
  degree_mean/sd/max   unknown degree (neighbors among non-public vertices) of non-public vertices
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from bayes_snap import DATASETS
from edge_gibbs_snap import prior_matrix


def auc(scores, labels):
    """Area under the ROC curve via the Mann-Whitney rank sum (ties count one half)."""
    ranks = rankdata(scores)
    positives = labels.sum()
    negatives = len(labels) - positives
    return (ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/edge_gibbs_eps_full"))
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    args = parser.parse_args()
    config = json.loads((args.out / "config.json").read_text())
    report = {}
    for name in args.datasets:
        with np.load(args.out / f"{name}_artifacts.npz", allow_pickle=False) as artifacts:
            aucs, zero_mutual, degrees = [], [], []
            # A run may stop early when the test pool cannot supply another test graph.
            saved = [t for t in range(config["targets"]) if f"target_{t}_graph" in artifacts.files]
            for target in saved:
                adjacency = artifacts[f"target_{target}_graph"]
                public = artifacts[f"target_{target}_public"].astype(bool)
                q = prior_matrix(adjacency, public, artifacts["fitted"])
                private, known = np.flatnonzero(~public), np.flatnonzero(public)
                i, j = np.triu_indices(len(private), 1)
                u, v = private[i], private[j]
                edge = adjacency[u, v].astype(bool)
                cross = adjacency[np.ix_(private, known)].astype(np.int64)
                mutual = (cross @ cross.T)[i, j]
                aucs.append(auc(q[u, v], edge))
                zero_mutual.append(np.mean(mutual[edge] == 0))
                degrees.extend(adjacency[np.ix_(private, private)].sum(axis=1).tolist())
        degrees = np.array(degrees)
        report[name] = dict(auc=float(np.mean(aucs)), zero_mutual=float(np.mean(zero_mutual)),
                            degree_mean=float(degrees.mean()), degree_sd=float(degrees.std()),
                            degree_max=int(degrees.max()))
        r = report[name]
        print(f"{name:18s} AUC={r['auc']:.2f} zero_mutual={100 * r['zero_mutual']:.1f}% "
              f"degree mean={r['degree_mean']:.2f} sd={r['degree_sd']:.2f} max={r['degree_max']}")
    (args.out / "prior_diagnostics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
