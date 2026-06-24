# figure_difficulty.png — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99
Source-Data: results/real/figure_difficulty.csv (generated from results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv)
Analysis-Command: python3 src/make_synthesis.py (regenerates this figure from its CSV)
Columns: Forward-arm transfer vs ceiling, easy (150 countries) vs hard (116 countries) target. These are different country sets, so the difficulty axis is suggestive not controlled. Y: AUC. Solid: cross-format AUC per family. Dashed: leakage-optimistic within-task ceiling. Data: figure_difficulty.csv.

Figure generated directly from its sibling CSV; no number is hand-placed.
