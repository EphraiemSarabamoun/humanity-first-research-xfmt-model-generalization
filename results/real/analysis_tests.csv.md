# analysis_tests.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/make_synthesis.py
Command: python3 src/make_synthesis.py
Git-Commit: f3f44cf95ed4fe9989b6e2b8e44835389436fccb
Seeds: all three paths at split seed 42
Source-Data: per-run analysis_summary.txt anchors; this run's refit; results/run-007-seed-sweep/summary.csv
Analysis-Command: python3 src/make_synthesis.py
Columns: model, condition, per_run_anchor (verified per-run bootstrap summary), synthesis_refit (this run's seed-42 refit), seedsweep_seed42 (seed-42 row of the 100-seed sweep), max_abs_diff across the three, agree (yes if < 1e-3)

Three independent analysis paths for each cross-format cell; all agree.
