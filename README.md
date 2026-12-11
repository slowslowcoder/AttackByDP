# When Differential Privacy Guides the Attacker

Anonymous research artifact for **When Differential Privacy Guides the Attacker: Link Disclosure Through Targeted Node Compromise**.

The archive contains the code, public graph inputs, saved experiment outcomes, figures, and manuscript sources used in the current paper. No account access or live attacks are performed: compromises are simulated on public graph datasets.

## Setup

Use Python 3.12. The saved experiments used Python 3.12.8 and the versions pinned in `requirements.txt`. Run commands from this directory after activating an environment:

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell (instead of the preceding command):
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The numerical dependencies are pinned to the saved experiment environment. Matplotlib 3.11.1 was used to generate the figures. The nine compressed graph inputs are included; no data download is needed for the saved-data checks or experiments. Dependency installation requires package access.

## Map from the paper to the artifact

| Paper item | Saved data | Code |
|---|---|---|
| Section 3.2, Table 1, Figure 1: degree-guided attacks | `results/degree_snap/` | `degree_snap.py`, `summarize_degree_snap.py` |
| Figure 2: recovery illustration | deterministic illustration | `plot_recovery_illustration.py` |
| Section 4.2, Figure 3: Chung--Lu recovery | `results/chung_lu_sweeps/` | `chung_lu_sweeps.py`, `plot_chung_lu_sweeps.py` |
| Figure 4: two-star example | diagram in `main.tex` | LaTeX/TikZ |
| Section 6, Table 2, Figure 5(a): edge-level prior | `results/edge_gibbs_eps_full/` | `edge_gibbs_snap.py`, `summarize_edge_gibbs.py` |
| Figure 5(b): Facebook graph-size experiment | `results/edge_size_fb/n*/` | `edge_gibbs_snap.py`, `plot_edge_combined.py` |
| Section 7, Table 3: degree-level prior | `bayes_snap_results.csv` | `bayes_snap.py`, `summarize_bayes_saved.py` |
| Figure 6: degree-prior privacy-budget sweep | `results/degree_epsilon_grqc/` | `degree_epsilon_grqc.py`, `plot_degree_epsilon_saved.py` |

All scripts in the last column are under `code/`. Some historical comments in the experiment code use section numbers from an earlier manuscript; this table gives the current mapping. Historical pilot experiments and superseded experiment directories are not included.

## Inspect and validate saved results

```sh
python verify_archive.py
python code/summarize_bayes_saved.py
python code/verify_edge_gibbs.py
python code/verify_chung_lu_recovery.py
python code/summarize_edge_gibbs.py --out results/edge_gibbs_eps_full --table-epsilon 0.5
```

`verify_archive.py` checks all packaged file hashes; run it before regenerating outputs. The Table 3 checker recomputes all 81 cells from 90 saved trials and compares them with the manuscript. The edge-level checker tests inference against exact enumeration on a small graph, hidden-edge isolation, prior counts, and sampling. Its summarizer audits the saved disclosure trajectories and separation of training and test vertices, then regenerates the summary files and Table 2.

For a larger audit of Chung--Lu results:

```sh
python code/verify_chung_lu_sweeps.py
```

This checks 3,600 records and aggregates and regenerates one graph/release realization at each parameter combination, including million-vertex graphs. It is more expensive than inspecting the saved summaries.

## Regenerate tables and figures from saved results

```sh
python code/summarize_degree_snap.py
python code/plot_recovery_illustration.py
python code/plot_chung_lu_sweeps.py
python code/summarize_edge_gibbs.py --out results/edge_gibbs_eps_full --table-epsilon 0.5
python code/plot_edge_combined.py
python code/summarize_bayes_saved.py
python code/plot_degree_epsilon_saved.py
```

These commands write figures and derived summaries without rerunning the full attacks. Table 3 is embedded in `main.tex`; its checker prints the recomputed rows. The Figure 6 helper plots the saved summary directly, avoiding platform-specific path comparisons in the experiment runner.

## Rerun experiments

Run in a separate copy if you want to retain all packaged outputs unchanged. These commands use fresh output destinations where appropriate:

```sh
python code/degree_snap.py --out results/rerun_degree_snap
python code/chung_lu_sweeps.py --out results/rerun_chung_lu
python code/bayes_snap.py data/snap rerun_bayes_snap_results.csv
python code/degree_epsilon_grqc.py --out results/rerun_degree_epsilon --no-plot
python code/edge_gibbs_snap.py --out results/rerun_edge_gibbs --epsilon 0.2 1 4 0.5 0.4 0.6 0.7 0.8 0.9 0.1 0.3 --workers 1
```

Keep the edge-level epsilon order exactly as shown: its position determines the noise seed. The saved data also include epsilon 4 and the `bayes_density` comparator, which are not displayed in the current paper. `bayes_mf` is the edge-level combined attack shown in the paper. The complete Gibbs runs and Chung--Lu sweeps can be computationally expensive; saved outputs permit review without completing them. Numba may compile kernels on the first run. More workers can accelerate independent network experiments at additional memory cost.

For the six Facebook size settings, run the following command separately with `(N, PUBLIC)` equal to `(25,6)`, `(50,12)`, `(75,18)`, `(100,25)`, `(125,31)`, and `(150,37)`:

```sh
python code/edge_gibbs_snap.py --out results/rerun_size/nN --datasets facebook_combined --size N --public PUBLIC --epsilon 0.5
```

Replace `N` and `PUBLIC` with the corresponding integers, including `nN` in the output path. Public sets contain `floor(N/4)` users. All other parameters retain the defaults recorded in the saved configurations.

## Data and interpretation

- `data/snap/manifest.json` records each input's acquisition URL, byte count, and SHA-256 hash. These are public SNAP datasets, obtained from the original source or the recorded mirrors. External URLs in this manifest identify dataset sources, not artifact authors. Dataset attribution remains with the original providers; see the references in `references.bib` and the source URLs.
- `code/download_snap.py --mirror github` can reacquire inputs using the manifest. The loader symmetrizes directed pairs, removes self-loops, and merges duplicate edges.
- Public-neighborhood experiments count edges disclosed by `P union S` but not by `P`: `f(P union S) - f(P)`. Each edge is counted once. Table 3 reports means over ten trials rounded to whole edges; plotted percentages are relative to the true-degree benchmark in the same attack mode.
- Raw CSVs preserve trial-level outcomes. NPZ files contain arrays and can be loaded with `allow_pickle=False`. Configurations retain the original environment, seeds, and relative paths; Windows separators in saved metadata do not indicate missing files.
- Sampled edge-level experiments use BFS neighborhoods and do not represent uniform samples of full networks. Gibbs diagnostics do not establish exact inference or rapid mixing. The full-network degree-prior attack is a separate approximation. The true-degree comparator is a benchmark, not an upper bound on disclosure.
- `code/chung_lu_recovery.py` provides the sampler used by the current sweeps. Its standalone command implements an older experiment; use `chung_lu_sweeps.py` for the paper's Figure 3.

## Build the paper

The manuscript sources and required figures are included. Install a LaTeX distribution providing `acmart`, then run:

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

The supplied source uses the current anonymous review configuration. The artifact is independent of any final conference formatting changes. No local environments, build logs, caches, Git history, or submission-planning notes are included.
