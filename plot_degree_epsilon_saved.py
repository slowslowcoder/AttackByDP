"""Plot Figure 6 from saved summaries without changing experiment metadata."""
import json
from pathlib import Path
from degree_epsilon_grqc import plot

root = Path(__file__).resolve().parents[1]
summary = json.loads((root / "results/degree_epsilon_grqc/summary.json").read_text())
plot(summary, root / "figures/degree_epsilon_grqc.pdf")
