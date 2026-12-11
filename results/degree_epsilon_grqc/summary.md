# Degree-prior attacks on ca-GrQc across privacy budgets

Full graph, 5% public vertices, 50 compromises, 10 paired trials. Graph-edge epsilon ranges from 0.1 to 1; per-user epsilon is half this value. Each trial reuses its public set and unit-Laplace noise across budgets. Percentages are ratios of mean disclosure to mean true-degree disclosure in the same mode, as in the Section 4.3 table.

| Mode | Epsilon | True degree (edges) | Random (%) | DP only (%) | Prior only (%) | Bayesian (%) |
|---|---|---|---|---|---|---|
| Simultaneous | 0.1 | 1615.8 | 16.72 | 37.59 | 81.20 | 100.16 |
| Simultaneous | 0.2 | 1615.8 | 16.72 | 85.57 | 81.20 | 105.43 |
| Simultaneous | 0.3 | 1615.8 | 16.72 | 106.93 | 81.20 | 108.58 |
| Simultaneous | 0.4 | 1615.8 | 16.72 | 110.83 | 81.20 | 109.42 |
| Simultaneous | 0.5 | 1615.8 | 16.72 | 110.22 | 81.20 | 110.27 |
| Simultaneous | 0.6 | 1615.8 | 16.72 | 109.91 | 81.20 | 109.32 |
| Simultaneous | 0.7 | 1615.8 | 16.72 | 110.00 | 81.20 | 108.94 |
| Simultaneous | 0.8 | 1615.8 | 16.72 | 108.24 | 81.20 | 108.27 |
| Simultaneous | 0.9 | 1615.8 | 16.72 | 107.45 | 81.20 | 107.83 |
| Simultaneous | 1 | 1615.8 | 16.72 | 106.75 | 81.20 | 107.00 |
| Sequential | 0.1 | 2028.3 | 13.32 | 27.51 | 63.91 | 75.15 |
| Sequential | 0.2 | 2028.3 | 13.32 | 57.57 | 63.91 | 80.86 |
| Sequential | 0.3 | 2028.3 | 13.32 | 75.96 | 63.91 | 86.27 |
| Sequential | 0.4 | 2028.3 | 13.32 | 87.63 | 63.91 | 91.08 |
| Sequential | 0.5 | 2028.3 | 13.32 | 92.27 | 63.91 | 94.30 |
| Sequential | 0.6 | 2028.3 | 13.32 | 95.55 | 63.91 | 95.61 |
| Sequential | 0.7 | 2028.3 | 13.32 | 96.79 | 63.91 | 96.80 |
| Sequential | 0.8 | 2028.3 | 13.32 | 97.51 | 63.91 | 97.31 |
| Sequential | 0.9 | 2028.3 | 13.32 | 97.91 | 63.91 | 97.95 |
| Sequential | 1 | 2028.3 | 13.32 | 98.64 | 63.91 | 98.53 |

Validation: every outcome at graph-edge epsilon 0.2 exactly matches the original 10 ca-GrQc trials. Random, true-degree, and prior-only outcomes are identical across budgets within each trial. True-degree selection is a reference policy, so percentages above 100 are possible.
