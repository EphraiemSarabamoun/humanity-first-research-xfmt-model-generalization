"""
Combined three-condition figure for the workshop paper.

Reads the VERIFIED per-run curve.csv artifacts (never hardcoded numbers),
assembles them into results/real/figure_data.csv, and draws
results/real/figure_main.png: three panels (forward, reverse, hard target),
models on the x axis, three bars per model (in-format, cross-format,
internal control) with bootstrap 95% CI error bars and a chance line. The
design goal is that the two headline facts are legible at a glance: Qwen is
the forward outlier, and Llama's cross-format bar collapses below chance the
moment the training format is swapped (reverse panel) while Qwen's collapses
below chance the moment the target gets hard (hard panel).

Run 001's original two-model figure is preserved as
results/real/figure_run001.png (extracted from the run-001 commit) before
this script's output takes the figure_main.png path the publish card attaches.

Usage:  python3 src/make_workshop_figure.py   (CPU, deterministic)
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
OUT = REPO / "results/real"

SHORT = {"Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
         "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
         "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B-v0.3"}

# (condition, model) -> (curve.csv path, tag column, tag value, arm rename map)
FWD_ARMS = {"in_format": "in_format", "cross_format": "cross_format",
            "capitals_internal": "internal"}
RR_ARMS = {"in_format": "in_format", "cross_format": "cross_format",
           "internal": "internal"}
SOURCES = [
    ("forward", "Qwen/Qwen2.5-7B-Instruct",
     "results/run-005-qwen-rerun/curve.csv", "source", "this_run", FWD_ARMS),
    ("forward", "meta-llama/Llama-3.1-8B-Instruct",
     "results/real/curve.csv", "source", "this_run", FWD_ARMS),
    ("forward", "mistralai/Mistral-7B-Instruct-v0.3",
     "results/run-002/curve.csv", "source", "this_run", FWD_ARMS),
    ("reverse", "Qwen/Qwen2.5-7B-Instruct",
     "results/run-003/qwen/curve.csv", "direction", "reverse_this_run", RR_ARMS),
    ("reverse", "meta-llama/Llama-3.1-8B-Instruct",
     "results/run-003/llama/curve.csv", "direction", "reverse_this_run", RR_ARMS),
    ("reverse", "mistralai/Mistral-7B-Instruct-v0.3",
     "results/run-006/mistral-reverse/curve.csv", "direction", "reverse_this_run", RR_ARMS),
    ("hard", "Qwen/Qwen2.5-7B-Instruct",
     "results/run-004/qwen/curve.csv", "task", "hard_this_run", RR_ARMS),
    ("hard", "meta-llama/Llama-3.1-8B-Instruct",
     "results/run-004/llama/curve.csv", "task", "hard_this_run", RR_ARMS),
    ("hard", "mistralai/Mistral-7B-Instruct-v0.3",
     "results/run-006/mistral-hard/curve.csv", "task", "hard_this_run", RR_ARMS),
]

PANELS = [
    ("forward", "Forward\narithmetic to capitals",
     ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
      "mistralai/Mistral-7B-Instruct-v0.3"]),
    ("reverse", "Reverse\ncapitals to arithmetic",
     ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
      "mistralai/Mistral-7B-Instruct-v0.3"]),
    ("hard", "Hard target\narithmetic to confusable capitals",
     ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct",
      "mistralai/Mistral-7B-Instruct-v0.3"]),
]
ARM_STYLE = [("in_format", "In-format (held-out)", "#9ecae1", None),
             ("cross_format", "Cross-format", "#d62728", None),
             ("internal", "Internal control (OOF)", "#bdbdbd", "//")]


def main():
    rows = []
    for cond, model, path, tagcol, tagval, armmap in SOURCES:
        with open(REPO / path) as f:
            for r in csv.DictReader(f):
                if r.get(tagcol) != tagval or r["arm"] not in armmap:
                    continue
                rows.append({
                    "condition": cond, "model": model,
                    "arm": armmap[r["arm"]], "auc": float(r["auc"]),
                    "auc_lo": float(r["auc_lo"]), "auc_hi": float(r["auc_hi"]),
                    "n": int(r["n"]), "source_artifact": path,
                })
    assert len(rows) == 9 * 3, f"expected 27 rows, got {len(rows)}"

    with open(OUT / "figure_data.csv", "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)

    get = {(r["condition"], r["model"], r["arm"]): r for r in rows}
    fig, axes = plt.subplots(
        1, 3, figsize=(14.4, 5.4), dpi=120, sharey=True,
        gridspec_kw={"width_ratios": [1, 1, 1]})
    for ax, (cond, title, models) in zip(axes, PANELS):
        x = np.arange(len(models)); w = 0.26
        for k, (arm, label, color, hatch) in enumerate(ARM_STYLE):
            vals = [get[(cond, m, arm)] for m in models]
            aucs = [v["auc"] for v in vals]
            los = [v["auc"] - v["auc_lo"] for v in vals]
            his = [v["auc_hi"] - v["auc"] for v in vals]
            bars = ax.bar(x + (k - 1) * w, aucs, w, yerr=[los, his], capsize=3,
                          color=color, hatch=hatch, alpha=0.92,
                          label=label if cond == "forward" else None,
                          error_kw={"lw": 1.1, "ecolor": "#333333"})
            _ = bars
            for b, v in zip(bars, aucs):
                ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=7.5, rotation=90,
                        color="black")
        ax.axhline(0.5, color="k", ls="--", lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[m] for m in models], fontsize=9.5)
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0.0, 1.06)
    axes[0].set_ylabel("AUC-ROC (error bars: bootstrap 95% CI)", fontsize=10.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=9.5,
               bbox_to_anchor=(0.5, 0.945), framealpha=0.95)
    axes[2].text(2.55, 0.515, "chance", fontsize=8, va="bottom", ha="right")
    fig.suptitle("Error-awareness probe portability is model-, direction-, and "
                 "difficulty-dependent", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(OUT / "figure_main.png")
    plt.close(fig)

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    write_sidecar(OUT / "figure_data.csv.md", "figure_data.csv", {
        "Generated-By": "src/make_workshop_figure.py",
        "Command": "python3 src/make_workshop_figure.py",
        "Git-Commit": commit,
        "Seeds": "none (assembles already-computed values; all CIs originate from the per-run seed-42 bootstraps)",
        "Source-Data": "verified per-run curve.csv artifacts, recorded per row in the source_artifact column (runs 001, 002, 003, 004, 005, 006)",
        "Analysis-Command": "python3 src/make_workshop_figure.py   (regenerates this CSV and results/real/figure_main.png from the per-run artifacts; each source artifact independently verified by its own recompute.py)",
        "Columns": "condition (forward = arithmetic-trained probe on easy capitals; reverse = capitals-trained probe on arithmetic; hard = arithmetic-trained probe on confusable-city capitals), model (HF id), arm (in_format = held-out training-format test; cross_format = the transfer arm; internal = 5-fold OOF control within the evaluation format), auc (AUC-ROC, 0-1), auc_lo / auc_hi (bootstrap percentile 95% CI bounds), n (evaluation set size, statements), source_artifact (repo path of the verified curve.csv this row was read from)",
    }, "Data behind results/real/figure_main.png, the workshop paper's combined "
       "figure. Run 001's original two-model figure is preserved as "
       "figure_run001.png.")
    print(f"wrote {OUT}/figure_data.csv (27 rows) + figure_main.png + sidecar")


if __name__ == "__main__":
    main()
