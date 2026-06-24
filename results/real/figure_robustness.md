# figure_robustness.png — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99
Source-Data: results/real/figure_robustness.csv (generated from results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv)
Analysis-Command: python3 src/make_synthesis.py (regenerates this figure from its CSV)
Columns: Boxplots of cross-format AUC over 100 split seeds, one box per (family, condition). X: the 9 conditions. Y: cross-format AUC. Dashed line: chance. Data: figure_robustness.csv (900 rows).

Figure generated directly from its sibling CSV; no number is hand-placed.
