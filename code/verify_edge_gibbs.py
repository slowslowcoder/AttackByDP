"""Check Gibbs scores against exact enumeration and test observation boundaries."""
import itertools
import numpy as np
from scipy.special import logsumexp
from scipy.sparse import csr_matrix

from edge_gibbs_snap import (gibbs_chain, posterior_scores, prior_matrix,
                             fit_prior, sample_subgraph, split_rhat)


def exact_scores(adjacency, observed, y, q, b):
    n = len(y)
    candidates = np.flatnonzero(~observed)
    pairs = list(itertools.combinations(candidates, 2))
    values, logweights = [], []
    for bits in itertools.product((0, 1), repeat=len(pairs)):
        state = np.where(observed[:, None] | observed[None, :], adjacency, 0).copy()
        logprior = 0.0
        for (u, v), bit in zip(pairs, bits):
            state[u, v] = state[v, u] = bit
            logprior += np.log(q[u, v] if bit else 1 - q[u, v])
        logweights.append(logprior - np.abs(y - state.sum(axis=1)).sum() / b)
        scores = state[:, candidates].sum(axis=1).astype(float)
        scores[observed] = 0
        values.append(scores)
    logweights = np.array(logweights)
    weights = np.exp(logweights - logsumexp(logweights))
    return weights @ np.array(values)


def main():
    rng = np.random.default_rng(81345)
    adjacency = np.array([[0, 1, 0, 1, 0], [1, 0, 1, 1, 0], [0, 1, 0, 0, 1],
                          [1, 1, 0, 0, 1], [0, 0, 1, 1, 0]], dtype=np.int64)
    q = rng.uniform(0.1, 0.8, (5, 5))
    q = (q + q.T) / 2
    # Later budgets (epsilon = 0.5, then 0.4, 0.6, ..., 0.9, then 0.1 and 0.3) are appended
    # so earlier draws are unchanged.
    for b in (0.5, 2.0, 10.0, 4.0) + tuple(2 / e for e in (0.4, 0.6, 0.7, 0.8, 0.9, 0.1, 0.3)):
        y = adjacency.sum(axis=1) + rng.laplace(0, b, 5)
        for known in ([0], [0, 2]):
            observed = np.zeros(5, dtype=bool)
            observed[known] = True
            exact = exact_scores(adjacency, observed, y, q, b)
            estimated, rhat = posterior_scores(adjacency, observed, y, q, b, 1000, 30000, rng)
            error = np.max(np.abs(exact - estimated))
            assert error < 0.035, (b, known, exact, estimated, error)
            assert rhat < 1.02, rhat
            print(f"Exact posterior check b={b}, observed={known}: max score error={error:.5f}, Rhat={rhat:.4f}")

    # True hidden edges must not influence either prior features or Gibbs input.
    observed = np.array([True, False, False, False, False])
    modified = adjacency.copy()
    modified[1:, 1:] = 1 - modified[1:, 1:]
    np.fill_diagonal(modified, 0)
    fitted = np.linspace(0.1, 0.9, 6)
    np.testing.assert_array_equal(prior_matrix(adjacency, observed, fitted),
                                  prior_matrix(modified, observed, fitted))
    s1, r1 = posterior_scores(adjacency, observed, y, q, 2, 80, 120, np.random.default_rng(9))
    s2, r2 = posterior_scores(modified, observed, y, q, 2, 80, 120, np.random.default_rng(9))
    np.testing.assert_array_equal(s1, s2)
    assert r1 == r2

    # Training frequencies count each unknown pair exactly once.
    _, _, counts, edgecounts = fit_prior(adjacency[None], observed[None])
    assert counts.sum() == 6
    assert edgecounts.sum() == np.triu(adjacency[1:, 1:], 1).sum()

    # Induced-subgraph sampling cannot leave its allowed pool.
    graph = csr_matrix(np.ones((20, 20), dtype=np.int64) - np.eye(20, dtype=np.int64))
    allowed = np.arange(20) < 10
    ids, subgraph = sample_subgraph(graph, allowed, 6, rng)
    assert np.all(allowed[ids]) and len(set(ids)) == 6
    np.testing.assert_array_equal(subgraph, graph[ids][:, ids].toarray())
    assert split_rhat(np.zeros((2, 120, 3))) == 1
    print("PASS: exact scores, hidden-edge isolation, prior counts, induced sampling, and diagnostics")


if __name__ == "__main__":
    main()
