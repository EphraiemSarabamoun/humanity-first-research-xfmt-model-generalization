# figure_breakdown.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99 (results/run-007-seed-sweep)
Source-Data: results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv
Analysis-Command: python3 src/make_synthesis.py (regenerates this figure from its CSV)
Columns: condition, model, cross_auc, cross_auc_polarity_corrected (1-AUC where below chance). The nine (family x training-direction/target) cross-format AUCs plotted in figure_breakdown.png; below-chance bars are annotated with their polarity-corrected recovery

Axes: see Columns. Numbers trace to the seed-42 refit and the 100-seed sweep; headline values are asserted in results/real/recompute.py.
