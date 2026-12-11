"""Held-out SNAP subgraphs: fixed mutual-public-neighbor prior + Laplace Gibbs.

Default: 9 networks, 10 vertex-disjoint test subgraphs/network, 5 paired
releases/target/budget, epsilon = 0.2, 1, 4. All graph sizes refer to induced
subgraphs. Training and test vertices are disjoint; training graphs may overlap.
Input edges never enter a policy except via its public/compromised observations
(or the explicitly labelled true-degree benchmark).
"""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
import importlib.metadata
import platform
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import ndtri
from scipy.stats import rankdata

from bayes_snap import DATASETS, load


@njit(cache=True)
def gibbs_chain(initial, observed, y, logits, b, burn, samples, seed):
    """Systematic single-edge Gibbs; traces contain residual degree scores."""
    np.random.seed(seed)
    state = initial.copy()
    n = len(y)
    degrees = state.sum(axis=1)
    known = np.zeros(n, dtype=np.int64)
    for u in range(n):
        for v in range(n):
            if observed[v]:
                known[u] += state[u, v]
    traces = np.zeros((samples, n))
    for sweep in range(burn + samples):
        for u in range(n):
            if observed[u]:
                continue
            for v in range(u + 1, n):
                if observed[v]:
                    continue
                old = state[u, v]
                du = degrees[u] - old
                dv = degrees[v] - old
                change = (abs(y[u] - du - 1) - abs(y[u] - du)
                          + abs(y[v] - dv - 1) - abs(y[v] - dv))
                logit = logits[u, v] - change / b
                new = int(np.random.random() < 1.0 / (1.0 + np.exp(-logit)))
                state[u, v] = new
                state[v, u] = new
                degrees[u] += new - old
                degrees[v] += new - old
        if sweep >= burn:
            for u in range(n):
                if not observed[u]:
                    traces[sweep - burn, u] = degrees[u] - known[u]
    return traces


def _basic_rhat(chains):
    m, draws, _ = chains.shape
    within = chains.var(axis=1, ddof=1).mean(axis=0)
    between = draws * chains.mean(axis=1).var(axis=0, ddof=1)
    pooled = (draws - 1) / draws * within + between / draws
    result = np.ones_like(within)
    valid = within > 0
    result[valid] = np.sqrt(pooled[valid] / within[valid])
    result[(~valid) & (between > 0)] = np.inf
    return result


def split_rhat(traces):
    """Maximum rank-normalized and folded split R-hat across candidate scores.

Constant identical chains are assigned 1; different constant chains get inf.
This is a diagnostic, never a certified posterior-score error bound.
"""
    chains, samples, candidates = traces.shape
    half = samples // 2
    if half < 2 or candidates == 0:
        return float("nan")
    split = np.concatenate((traces[:, :half], traces[:, -half:]), axis=0)
    flat = split.reshape(-1, candidates)

    def normalized_rhat(values):
        ranks = rankdata(values, axis=0, method="average")
        z = ndtri((ranks - 0.375) / (len(values) + 0.25))
        return _basic_rhat(z.reshape(2 * chains, half, candidates))

    bulk = normalized_rhat(flat)
    folded = normalized_rhat(np.abs(flat - np.median(flat, axis=0)))
    return float(np.maximum(bulk, folded).max())


def posterior_scores(revealed, observed, y, q, b, burn, samples, rng):
    n = len(y)
    pairs_known = observed[:, None] | observed[None, :]
    known_state = np.where(pairs_known, revealed, 0).astype(np.int64)
    logits = np.log(q / (1 - q))
    traces = []
    # Dispersed starts: all unknown pairs absent in chain 1, present in chain 2.
    for fill in (0, 1):
        initial = np.where(pairs_known, known_state, fill).astype(np.int64)
        np.fill_diagonal(initial, 0)
        trace = gibbs_chain(initial, observed, y, logits, b, burn, samples,
                            int(rng.integers(1, 2**31 - 1)))
        traces.append(trace)
    traces = np.stack(traces)
    return traces.mean(axis=(0, 1)), split_rhat(traces[:, :, ~observed])


def sample_subgraph(graph, allowed, size, rng):
    """Uniform eligible seed, randomized BFS; return its induced subgraph.

Seeds are restricted to components of the allowed-induced graph with at least
size vertices. Sampling is deliberately not claimed to be uniform over subsets.
"""
    vertices = np.flatnonzero(allowed)
    restricted = graph[vertices][:, vertices].tocsr()
    _, labels = connected_components(restricted, directed=False)
    counts = np.bincount(labels)
    eligible = np.flatnonzero(counts[labels] >= size)
    if len(eligible) == 0:
        raise ValueError("No sufficiently large component in the permitted pool")
    start = int(rng.choice(eligible))
    selected = [start]
    visited = np.zeros(len(vertices), dtype=bool)
    visited[start] = True
    head = 0
    while len(selected) < size:
        u = selected[head]
        head += 1
        neighbors = restricted.indices[restricted.indptr[u]:restricted.indptr[u + 1]]
        for v in rng.permutation(neighbors):
            if not visited[v]:
                visited[v] = True
                selected.append(int(v))
                if len(selected) == size:
                    break
    ids = vertices[np.array(selected)]
    # Randomize local labels so that tie breaking cannot favor the BFS seed.
    ids = rng.permutation(ids)
    adjacency = graph[ids][:, ids].toarray().astype(np.int64)
    return ids, adjacency


def public_set(n, count, rng):
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, count, replace=False)] = True
    return mask


def fit_prior(training_graphs, public_masks, smoothing=20.0):
    n = training_graphs.shape[1]
    pair_counts = np.zeros(n + 1, dtype=np.int64)
    edge_counts = np.zeros(n + 1, dtype=np.int64)
    for adjacency, public in zip(training_graphs, public_masks):
        candidates = np.flatnonzero(~public)
        m = adjacency[:, public] @ adjacency[:, public].T
        u, v = np.triu_indices(len(candidates), 1)
        u, v = candidates[u], candidates[v]
        pair_counts += np.bincount(m[u, v], minlength=n + 1)
        edge_counts += np.bincount(m[u, v], weights=adjacency[u, v], minlength=n + 1).astype(np.int64)
    density = (1 + edge_counts.sum()) / (2 + pair_counts.sum())
    fitted = np.clip((edge_counts + smoothing * density) / (pair_counts + smoothing), 0.005, 0.995)
    return fitted, float(density), pair_counts, edge_counts


def prior_matrix(public_adjacency, public, fitted):
    # Only edges to public vertices are accessed here.
    m = public_adjacency[:, public] @ public_adjacency[:, public].T
    return fitted[m]


def run_policy(adjacency, public, y, q, b, budget, policy, burn, samples, rng):
    observed = public.copy()
    # The policy sees only these rows; the simulator alone retains the truth.
    revealed = np.where(observed[:, None] | observed[None, :], adjacency, 0)
    trajectory = [0]
    choices, diagnostics = [], []
    for _ in range(budget):
        candidates = np.flatnonzero(~observed)
        if policy == "random":
            v = int(rng.choice(candidates))
        else:
            known_count = revealed[:, observed].sum(axis=1)
            if policy == "true":
                scores = adjacency.sum(axis=1) - known_count
            elif policy == "dp":
                scores = y - known_count
            elif policy == "prior":
                scores = q[:, candidates].sum(axis=1) - np.diag(q)
            else:
                scores, rhat = posterior_scores(revealed, observed, y, q, b, burn, samples, rng)
                diagnostics.append(rhat)
            v = int(candidates[np.argmax(scores[candidates])])
        gain = int(adjacency[v, candidates].sum())
        trajectory.append(trajectory[-1] + gain)
        choices.append(v)
        observed[v] = True
        revealed[v, :] = adjacency[v, :]
        revealed[:, v] = adjacency[:, v]
    return trajectory, choices, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/snap"))
    parser.add_argument("--out", type=Path, default=Path("results/edge_gibbs"))
    parser.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    parser.add_argument("--targets", type=int, default=10)
    parser.add_argument("--releases", type=int, default=5)
    parser.add_argument("--training", type=int, default=30)
    parser.add_argument("--size", type=int, default=60)
    parser.add_argument("--public", type=int, default=15)
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--epsilon", nargs="+", type=float, default=[0.2, 1.0, 4.0])
    parser.add_argument("--burn", type=int, default=80)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args()
    if not (0 < args.public < args.size and 0 < args.budget <= args.size - args.public):
        parser.error("Require 0 < public < size and 0 < budget <= size-public")
    if args.samples < 4 or min(args.targets, args.releases, args.training) < 1:
        parser.error("Need >=4 samples and positive numbers of graphs/releases")
    if args.burn < 0 or min(args.epsilon) <= 0:
        parser.error("Require nonnegative burn-in and positive epsilon")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    metadata["policies"] = ["true", "dp", "prior", "random", "bayes_mf", "bayes_density"]
    metadata["software"] = {m: importlib.metadata.version(m) for m in ("numpy", "scipy", "numba", "llvmlite")}
    metadata["python"] = platform.python_version()
    metadata["chains"] = 2
    metadata["training_target_split"] = "uniform random halves; test graphs vertex-disjoint"
    metadata["sampling"] = "uniform eligible BFS seed with randomized neighbor order; induced subgraph"
    metadata["diagnostic"] = "maximum rank-normalized/folded split R-hat over remaining vertex scores"
    old_config_path = args.out / "config.json"
    if args.resume and old_config_path.exists():
        old = json.loads(old_config_path.read_text())
        for key in ("targets", "releases", "training", "size", "public", "budget", "epsilon", "burn", "samples", "seed"):
            if old[key] != metadata[key]:
                raise ValueError(f"Cannot resume with a changed parameter: {key}")
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tasks = []
    for name in args.datasets:
        output = args.out / f"{name}.csv"
        artifact_path = args.out / f"{name}_artifacts.npz"
        if args.resume and output.exists() and artifact_path.exists():
            with output.open(encoding="utf-8") as stream:
                row_count = sum(1 for _ in csv.DictReader(stream))
            expected = args.targets * args.releases * len(args.epsilon) * len(metadata["policies"])
            if row_count == expected:
                with np.load(artifact_path, allow_pickle=False) as artifacts:
                    required = [f"target_{target}_eps_{ei}_release_{release}_y"
                                for target in range(args.targets) for ei in range(len(args.epsilon))
                                for release in range(args.releases)]
                    complete = all(key in artifacts for key in required)
                if complete:
                    print(f"Already complete: {name}", flush=True)
                    continue
        tasks.append((name, args, metadata))
    if args.workers == 1:
        for task in tasks:
            run_dataset(task)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_dataset, tasks))


def run_dataset(task):
    name, args, metadata = task
    fields = ["dataset", "target", "release", "epsilon", "policy", "edges", "unknown_edges",
              "target_edges", "density_prior", "max_rhat", "seconds", "choices", "trajectory", "rhats"]
    started = time.perf_counter()
    index = DATASETS.index(name)
    rng = np.random.default_rng([args.seed, index, 0])
    path = args.data / f"{name}.txt.gz"
    n, m, indptr, indices = load(path)
    graph = csr_matrix((np.ones(len(indices), dtype=np.int64), indices, indptr), shape=(n, n))
    partition = rng.permutation(n)
    train_allowed = np.zeros(n, dtype=bool)
    train_allowed[partition[:n // 2]] = True
    target_allowed = ~train_allowed
    training_ids, training_graphs, training_public = [], [], []
    for _ in range(args.training):
        ids, adjacency = sample_subgraph(graph, train_allowed, args.size, rng)
        training_ids.append(ids)
        training_graphs.append(adjacency)
        training_public.append(public_set(args.size, args.public, rng))
    training_graphs = np.stack(training_graphs)
    training_public = np.stack(training_public)
    fitted, density, pair_counts, edge_counts = fit_prior(training_graphs, training_public)
    artifacts = {"training_ids": np.stack(training_ids), "training_graphs": training_graphs,
                 "training_public": training_public, "fitted": fitted, "density": density,
                 "pair_counts": pair_counts, "edge_counts": edge_counts,
                 "train_pool": np.flatnonzero(train_allowed),
                 "test_pool": np.flatnonzero(target_allowed),
                 "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    output = args.out / f"{name}.csv"
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for target in range(args.targets):
            ids, adjacency = sample_subgraph(graph, target_allowed, args.size, rng)
            target_allowed[ids] = False
            public = public_set(args.size, args.public, rng)
            q = prior_matrix(adjacency, public, fitted)
            q_density = np.full_like(q, density)
            unknown = int(adjacency[np.ix_(~public, ~public)].sum() // 2)
            artifacts[f"target_{target}_ids"] = ids
            artifacts[f"target_{target}_graph"] = adjacency
            artifacts[f"target_{target}_public"] = public
            for eps_index, epsilon in enumerate(args.epsilon):
                b = 2.0 / epsilon
                for release in range(args.releases):
                    noise_rng = np.random.default_rng([args.seed, index, target, eps_index, release, 1])
                    y = adjacency.sum(axis=1) + noise_rng.laplace(0, b, args.size)
                    artifacts[f"target_{target}_eps_{eps_index}_release_{release}_y"] = y
                    for policy_index, policy in enumerate(metadata["policies"]):
                        policy_rng = np.random.default_rng([args.seed, index, target, eps_index, release, policy_index, 2])
                        t0 = time.perf_counter()
                        trajectory, choices, rhats = run_policy(
                            adjacency, public, y, q_density if policy == "bayes_density" else q,
                            b, args.budget, policy, args.burn, args.samples, policy_rng)
                        writer.writerow(dict(dataset=name, target=target, release=release,
                            epsilon=epsilon, policy=policy, edges=trajectory[-1], unknown_edges=unknown,
                            target_edges=int(adjacency.sum() // 2), density_prior=density,
                            max_rhat=max(rhats) if rhats else "", seconds=time.perf_counter() - t0,
                            choices=json.dumps(choices), trajectory=json.dumps(trajectory), rhats=json.dumps(rhats)))
            stream.flush()
            np.savez_compressed(args.out / f"{name}_artifacts.npz", **artifacts)
            print(f"{name}: target {target + 1}/{args.targets}, unknown={unknown}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    print(f"Completed {name}: {output}", flush=True)


if __name__ == "__main__":
    main()
