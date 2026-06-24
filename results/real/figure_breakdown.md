# figure_breakdown.png — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99
Source-Data: results/real/figure_breakdown.csv (generated from results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv)
Analysis-Command: python3 src/make_synthesis.py (regenerates this figure from its CSV)
Columns: Cross-format AUC for the 9 (family x condition) cells. X: training direction / target (forward, reverse, hard; hard is a different country set). Y: cross-format AUC. Bars colored by family. Dashed line: chance. Below-chance bars carry a black tick at the polarity-corrected 1-AUC, showing a sign flip recovers above-chance signal. Data: figure_breakdown.csv.

Figure generated directly from its sibling CSV; no number is hand-placed.
