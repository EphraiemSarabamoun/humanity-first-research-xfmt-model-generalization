# master_table.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: probe fits at split seed 42; robustness over split seeds 0..99 (results/run-007-seed-sweep)
Source-Data: results/token_dist*.jsonl; results/run-007-seed-sweep/seed_sweep.csv
Analysis-Command: python3 src/make_synthesis.py (regenerates this CSV)
Columns: model, condition (forward/reverse/hard), in_format_auc (held-out 20% of the training format), cross_auc (full target set, seed 42), cross_auc_polarity_corrected (1-AUC where AUC<0.5: the value a one-bit polarity flip recovers, since below-chance is a sign inversion), internal_auc (5-fold OOF ceiling on the target, leakage-optimistic because features are selected on the full target before CV), seedsweep_median, seedsweep_median_polarity_corrected, q25 / q75 (100-seed cross AUC), frac_below_chance, period_gap_train (commit-mass gap on the training format), period_gap_target

Numbers trace to the seed-42 refit and the 100-seed sweep; headline values are asserted in results/real/recompute.py.
