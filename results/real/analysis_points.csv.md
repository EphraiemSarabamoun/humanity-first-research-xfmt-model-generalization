# analysis_points.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/analyze.py
Command: python3 src/analyze.py --token_dist results/token_dist.jsonl --out_dir results/real --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: 245d324bcf7023378e111497f2734424c458ea5e
Seeds: 42 (stratified 80/20 arithmetic train/test split assigning the split column; probe training is deterministic given the split)
Source-Data: results/token_dist.jsonl (top-50 next-token distributions per statement, Llama-3.1-8B-Instruct); statements from data/arithmetic.jsonl (600) + data/capitals.jsonl (300), deterministic via src/make_datasets.py seed 42
Analysis-Command: cd results/real && python3 recompute.py | diff - analysis_summary.txt   (recompute.py reads the JSONL twin eval_points.jsonl, rebuilds score arrays in eval_order, replays the seed-42 bootstrap rng sequence, and must reproduce analysis_summary.txt byte-identically)
Columns: statement (the probed statement text, no trailing period), dataset (arithmetic | capital), split (arith_train | arith_test | capitals), correct (1 = true statement, 0 = false), eval_order (0-based position of this row in the evaluation array the bootstrap consumed; empty for arith_train rows, which are never evaluated), p_dot (model probability of the '.' token at the commitment position, 0-1), score_xfmt (arithmetic-trained probe score, 0-1; empty for train rows), score_capint (capitals-internal 5-fold out-of-fold probe score, 0-1; capitals rows only)

This CSV is the human-readable twin of eval_points.jsonl (one row per statement,
identical values). The repository was initialized after the run completed; the
commit above contains the generating code and this file byte-identical to the
state that ran.
