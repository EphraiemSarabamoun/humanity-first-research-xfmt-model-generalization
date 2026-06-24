# figure_difficulty.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99 (results/run-007-seed-sweep)
Source-Data: results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv
Analysis-Command: python3 src/make_synthesis.py (regenerates this figure from its CSV)
Columns: model, difficulty (easy = 150-country set, hard = 116-country set; these are DIFFERENT items, so the difficulty axis is suggestive not controlled), cross_auc, internal_ceiling_auc (leakage-optimistic). Source for figure_difficulty.png

Axes: see Columns. Numbers trace to the seed-42 refit and the 100-seed sweep; headline values are asserted in results/real/recompute.py.
