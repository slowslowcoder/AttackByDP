"""Degree-level Bayesian compromise attack on SNAP networks.

Setting (per trial): a uniformly random fraction RHO of vertices is public, so
their adjacency lists are known.  The attacker compromises K non-public
vertices and is credited only with edges whose endpoints are both non-public.
Every vertex releases Y_v = d_v + Lap(B).

Attacks (simultaneous = top-K by initial score, sequential = greedy with
residual updates after each compromise):
  true   : score d_v - c_v - r_v               (oracle)
  dp     : score Y_v - c_v - r_v
  bayes  : score E[d_v | c_v, Y_v, d_v >= c_v + r_v] - c_v - r_v
  random : K uniformly random non-public vertices
where c_v = #public neighbours and r_v = #neighbours among compromised vertices.
The Bayesian posterior treats vertices independently: prior on d from the
degrees of public vertices (smoothed with a 1/(d+1) tail), likelihood
Binomial(c_v; d, rho') * Laplace(Y_v; d, B).
"""
import csv
import gzip
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaln

K = 50
B = 10.0          # Laplace scale = 1 / eps_user, eps_user = 0.1
RHO = 0.05
TRIALS = 10
SEED = 20261022
W = int(40 * B)   # likelihood window half-width (e^{-40} outside)
TAIL_WEIGHT = 0.05

DATASETS = ["ca-AstroPh", "ca-CondMat", "ca-GrQc", "ca-HepTh", "email-Enron",
            "facebook_combined", "p2p-Gnutella04", "soc-Epinions1", "wiki-Vote"]


def load(path):
    ids = {}
    src, dst = [], []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            a, b = line.split()[:2]
            if a == b:
                continue
            ia = ids.setdefault(a, len(ids))
            ib = ids.setdefault(b, len(ids))
            src.append(min(ia, ib))
            dst.append(max(ia, ib))
    n = len(ids)
    e = np.unique(np.stack([src, dst], axis=1), axis=0)
    u = np.concatenate([e[:, 0], e[:, 1]])
    v = np.concatenate([e[:, 1], e[:, 0]])
    order = np.argsort(u, kind="stable")
    u, v = u[order], v[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, u + 1, 1)
    indptr = np.cumsum(indptr)
    return n, len(e), indptr, v


def nbrs(indptr, indices, x):
    return indices[indptr[x]:indptr[x + 1]]


class Posterior:
    def __init__(self, n, public_deg, rho):
        counts = np.bincount(public_deg, minlength=n).astype(float)
        emp = counts / counts.sum()
        tail = 1.0 / np.arange(1, n + 1)
        tail /= tail.sum()
        self.logprior = np.log((1 - TAIL_WEIGHT) * emp + TAIL_WEIGHT * tail)
        self.lr, self.l1r = np.log(rho), np.log1p(-rho)
        self.n = n
        self.grid = np.arange(n)
        self.lgam = gammaln(self.grid + 1.0)
        self.cache = {}

    def prior_mean(self, c, lower):
        """E[d | c, d >= lower] without the noisy degree (prior-only attack)."""
        key = (int(c), int(lower))
        if key not in self.cache:
            d = self.grid[int(lower):]
            ll = (self.logprior[d] + self.lgam[d] - self.lgam[int(c)] - self.lgam[d - int(c)]
                  + c * self.lr + (d - c) * self.l1r)
            ll -= ll.max()
            p = np.exp(ll)
            self.cache[key] = float((p * d).sum() / p.sum())
        return self.cache[key]

    def mean(self, c, y, lower):
        """E[d | c, y, d >= lower] for arrays c, y, lower."""
        out = np.empty(len(c))
        offs = np.arange(-W, W + 1)
        for s in range(0, len(c), 4000):
            cc, yy, lo_ = c[s:s + 4000], y[s:s + 4000], lower[s:s + 4000]
            centre = np.clip(np.round(yy), lo_ + W, None)
            d = centre[:, None] + offs[None, :]
            valid = (d >= lo_[:, None]) & (d <= self.n - 1)
            dc = np.clip(d, 0, self.n - 1).astype(np.int64)
            ll = (self.logprior[dc]
                  + gammaln(dc + 1) - gammaln(cc[:, None] + 1) - gammaln(np.maximum(dc - cc[:, None], 0) + 1)
                  + cc[:, None] * self.lr + (dc - cc[:, None]) * self.l1r
                  - np.abs(yy[:, None] - dc) / B)
            ll = np.where(valid, ll, -np.inf)
            ll -= ll.max(axis=1, keepdims=True)
            p = np.exp(ll)
            out[s:s + 4000] = (p * dc).sum(axis=1) / p.sum(axis=1)
        return out


def run_trial(n, indptr, indices, deg, rng):
    public = np.zeros(n, dtype=bool)
    public[rng.choice(n, size=int(round(RHO * n)), replace=False)] = True
    cand = np.flatnonzero(~public)
    c = np.zeros(n, dtype=np.int64)
    pub_idx = np.flatnonzero(public)
    for p in pub_idx:
        c[nbrs(indptr, indices, p)] += 1
    hidden = deg - c                      # neighbours among non-public vertices
    y = deg + rng.laplace(0.0, B, size=n)
    rho_eff = public.sum() / (n - 1)
    post = Posterior(n, deg[public], rho_eff)

    zeros = np.zeros(n, dtype=np.int64)
    bayes0 = np.full(n, -np.inf)
    bayes0[cand] = post.mean(c[cand].astype(float), y[cand], (c[cand]).astype(float)) - c[cand]
    prior0 = np.full(n, -np.inf)
    prior0[cand] = [post.prior_mean(c[v], c[v]) - c[v] for v in cand]

    def coverage(S):
        """Distinct non-public edges with at least one endpoint in S."""
        inS = np.zeros(n, dtype=bool)
        inS[S] = True
        incident, inside = 0, 0
        for v in S:
            nb = nbrs(indptr, indices, v)
            nb = nb[~public[nb]]
            incident += len(nb)
            inside += int(inS[nb].sum())
        return incident - inside // 2   # edges inside S were counted twice

    def simultaneous(score):
        s = np.full(n, -np.inf)
        s[cand] = score[cand]
        S = np.argpartition(-s, K)[:K]
        return coverage(S)

    def sequential(kind):
        r = np.zeros(n, dtype=np.int64)
        taken = public.copy()
        if kind == "true":
            score = (hidden - r).astype(float)
        elif kind == "dp":
            score = y - c - r
        elif kind == "prior":
            score = prior0.copy()
        else:
            score = bayes0.copy()
        score[taken] = -np.inf
        total = 0
        for _ in range(K):
            v = int(np.argmax(score))
            nb = nbrs(indptr, indices, v)
            nb = nb[~taken[nb]]
            total += len(nb)
            taken[v] = True
            score[v] = -np.inf
            r[nb] += 1
            if kind == "true":
                score[nb] = hidden[nb] - r[nb]
            elif kind == "dp":
                score[nb] = y[nb] - c[nb] - r[nb]
            elif kind == "prior":
                score[nb] = [post.prior_mean(c[w], c[w] + r[w]) - c[w] - r[w] for w in nb]
            else:
                score[nb] = post.mean(c[nb].astype(float), y[nb], (c[nb] + r[nb]).astype(float)) - c[nb] - r[nb]
        return total

    res = {
        "sim_true": simultaneous(hidden.astype(float)),
        "sim_dp": simultaneous(y - c),
        "sim_bayes": simultaneous(bayes0),
        "sim_prior": simultaneous(prior0),
        "seq_true": sequential("true"),
        "seq_dp": sequential("dp"),
        "seq_bayes": sequential("bayes"),
        "seq_prior": sequential("prior"),
        "random": coverage(rng.choice(cand, size=K, replace=False)),
    }
    return res


def main(data_dir, out_csv):
    rows = []
    for name in DATASETS:
        n, m, indptr, indices = load(Path(data_dir) / f"{name}.txt.gz")
        deg = np.diff(indptr)
        for t in range(TRIALS):
            rng = np.random.default_rng([SEED, DATASETS.index(name), t])
            res = run_trial(n, indptr, indices, deg, rng)
            rows.append({"dataset": name, "trial": t, **res})
        means = {k: np.mean([r[k] for r in rows if r["dataset"] == name]) for k in res}
        print(name, n, m, {k: round(v, 1) for k, v in means.items()}, flush=True)
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    # usage: bayes_snap.py DATA_DIR OUT_CSV [RHO]
    if len(sys.argv) > 3:
        RHO = float(sys.argv[3])
    main(sys.argv[1], sys.argv[2])
