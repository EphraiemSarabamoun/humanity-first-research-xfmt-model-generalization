# figure_main.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99 (results/run-007-seed-sweep)
Source-Data: results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv
Analysis-Command: python3 src/make_synthesis.py (regenerates this figure from its CSV)
Columns: model, in_format_auc, cross_auc (forward arm), internal_ceiling_auc (within-capitals OOF). Source data for figure_main.png

Axes: see Columns. Numbers trace to the seed-42 refit and the 100-seed sweep; headline values are asserted in results/real/recompute.py.
