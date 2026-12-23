"""Figure 1: Whisper Small LoRA rank-by-data grid, micro CER / SER / BoTok-SWER.

Reads the tables.json written by score.py and writes the figure.
Usage: python scripts/eval/plot_rank_grid.py [--tables results/scores/tables.json] [--out rank_grid.pdf]
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description="Plot the LoRA rank-by-data grid (Figure 1).")
ap.add_argument("--tables", default=str(ROOT / "results/scores/tables.json"))
ap.add_argument("--out", default=str(ROOT / "results/figures/rank_grid.pdf"))
args = ap.parse_args()
OUT = Path(args.out)
OUT.parent.mkdir(parents=True, exist_ok=True)
RANKS, FRACS = (4, 8, 16, 32), (25, 50, 75, 100)
METRICS = (("cer", "CER"), ("ser", "SER"), ("botok_swer", "BoTok-SWER"))

cells = json.load(open(args.tables))["cells"]
fig, axes = plt.subplots(1, 3, figsize=(737.921 / 72, 231.6 / 72))
for ax, (m, title) in zip(axes, METRICS):
    g = np.array([[cells[f"rank_ablation/r{r}_frac{f}"][m]["micro"] for f in FRACS] for r in RANKS])
    ax.imshow(g, cmap="Greys", vmin=g.min() - 0.15 * (g.max() - g.min()), vmax=g.max() + 0.6 * (g.max() - g.min()))
    thr = g.min() + 0.55 * (g.max() - g.min())
    for i in range(len(RANKS)):
        for j in range(len(FRACS)):
            ax.text(j, i, f"{g[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if g[i, j] > thr else "black")
    ax.set_xticks(range(len(FRACS)), FRACS)
    ax.set_yticks(range(len(RANKS)), RANKS)
    ax.set_xlabel("Training data (%)")
    ax.set_ylabel("LoRA rank")
    ax.set_title(title)
fig.tight_layout()
fig.savefig(OUT)
print("wrote", OUT)
