"""
Seed-sweep robustness figure for the workshop paper.

Reads the VERIFIED results/run-007-seed-sweep/seed_sweep.csv (per-seed probe
refits; regenerates byte-identically from the extraction caches via
src/seed_sweep.py) and draws results/real/figure_seedsweep.png: three panels
(forward, reverse, hard target), one box per model per panel showing the
across-100-seed distribution of the cross-format AUC, with the chance line
at 0.5 and the seed-42 value (the one the runs reported) marked as a
diamond on each box. The design goal is that the headline is legible at a
glance: the three below-chance inversions (Llama reverse, Mistral reverse,
Qwen hard) sit clearly below chance across essentially all seeds, while the
clean forward transfers never cross it.

Ships with its data per the plots rule: results/real/figure_seedsweep_data.csv
(one row per model x condition x seed) plus a REPRO_CONTRACT sidecar.

Usage:  python3 src/make_seedsweep_figure.py   (CPU, deterministic)
"""

import csv
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_common import write_sidecar

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results/run-007-seed-sweep/seed_sweep.csv"
OUT = REPO / "results/real"
REPORTED_SEED = 42

SHORT = {"Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
         "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
         "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B-v0.3"}
MODELS = list(SHORT)
COLORS = {"Qwen/Qwen2.5-7B-Instruct": "#1f77b4",
          "meta-llama/Llama-3.1-8B-Instruct": "#2ca02c",
          "mistralai/Mistral-7B-Instruct-v0.3": "#ff7f0e"}
PANELS = [("forward", "Forward\narithmetic to capitals"),
          ("reverse", "Reverse\ncapitals to arithmetic"),
          ("hard", "Hard target\narithmetic to confusable capitals")]


def main():
    rows = []
    with open(SRC) as f:
        for r in csv.DictReader(f):
            rows.append({"model": r["model"], "condition": r["condition"],
                         "seed": int(r["seed"]),
                         "cross_auc": float(r["cross_auc"]),
                         "is_reported_seed": int(int(r["seed"]) == REPORTED_SEED)})
    assert len(rows) == 9 * 100, f"expected 900 rows, got {len(rows)}"

    with open(OUT / "figure_seedsweep_data.csv", "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)

    by = {}
    for r in rows:
        by.setdefault((r["condition"], r["model"]), []).append(r)

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.8), dpi=120, sharey=True)
    for ax, (cond, title) in zip(axes, PANELS):
        data = [[r["cross_auc"] for r in by[(cond, m)]] for m in MODELS]
        bp = ax.boxplot(data, positions=np.arange(len(MODELS)), widths=0.55,
                        patch_artist=True, whis=(5, 95), showfliers=True,
                        flierprops={"marker": ".", "markersize": 4,
                                    "markerfacecolor": "#555555",
                                    "markeredgecolor": "#555555"},
                        medianprops={"color": "black", "lw": 1.4})
        for patch, m in zip(bp["boxes"], MODELS):
            patch.set_facecolor(COLORS[m]); patch.set_alpha(0.55)
        for k, m in enumerate(MODELS):
            s42 = [r["cross_auc"] for r in by[(cond, m)] if r["is_reported_seed"]]
            ax.plot([k], s42, marker="D", markersize=7, color=COLORS[m],
                    markeredgecolor="black", zorder=5,
                    label="seed 42 (reported)" if (cond == "forward" and k == 0) else None)
        ax.axhline(0.5, color="k", ls="--", lw=0.9)
        ax.set_xticks(np.arange(len(MODELS)))
        ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=9)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0.0, 1.06)
    axes[0].set_ylabel("Cross-format AUC-ROC across 100 split seeds", fontsize=10)
    axes[2].text(2.42, 0.515, "chance", fontsize=8, va="bottom", ha="right")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=1, fontsize=9,
               bbox_to_anchor=(0.5, 0.93), framealpha=0.95)
    fig.suptitle("The below-chance inversions are seed-robust: boxes span 100 "
                 "probe refits (whiskers 5th to 95th percentile)", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(OUT / "figure_seedsweep.png")
    plt.close(fig)

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    write_sidecar(OUT / "figure_seedsweep_data.csv.md", "figure_seedsweep_data.csv", {
        "Generated-By": "src/make_seedsweep_figure.py",
        "Command": "python3 src/make_seedsweep_figure.py",
        "Git-Commit": commit,
        "Seeds": "split seeds 0..99 from the sweep (no randomness in this script; seed 42 flagged in is_reported_seed)",
        "Source-Data": "results/run-007-seed-sweep/seed_sweep.csv (verified: regenerates byte-identically via python3 src/seed_sweep.py --n_seeds 100)",
        "Analysis-Command": "python3 src/make_seedsweep_figure.py   (regenerates this CSV and results/real/figure_seedsweep.png from the per-seed artifact)",
        "Columns": "model (HF id), condition (forward = arithmetic-trained probe on easy capitals; reverse = capitals-trained probe on arithmetic; hard = arithmetic-trained probe on confusable-city capitals), seed (train/test split seed, 0-99), cross_auc (cross-format AUC-ROC of the probe refit under that seed, 0-1), is_reported_seed (1 for seed 42, the split the per-run papers report)",
    }, "Data behind results/real/figure_seedsweep.png, the workshop paper's "
       "seed-robustness figure (Figure 2). Boxes are across-seed distributions "
       "of the cross-format AUC; diamonds mark the reported seed-42 values.")
    print(f"wrote {OUT}/figure_seedsweep_data.csv (900 rows) + figure_seedsweep.png + sidecar")


if __name__ == "__main__":
    main()
