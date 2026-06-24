# eval_points.jsonl — sidecar (REPRO_CONTRACT)

Generated-By: src/analyze.py
Command: python3 src/analyze.py --token_dist results/token_dist.jsonl --out_dir results/real --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: 245d324bcf7023378e111497f2734424c458ea5e
Seeds: 42 (stratified 80/20 arithmetic train/test split; eval_order records the exact array order the seed-42 bootstrap consumed)
Source-Data: results/token_dist.jsonl (top-50 next-token distributions per statement, Llama-3.1-8B-Instruct); statements from data/arithmetic.jsonl + data/capitals.jsonl (src/make_datasets.py, seed 42)
Analysis-Command: cd results/real && python3 recompute.py | diff - analysis_summary.txt   (must be empty; recompute.py reads NOTHING but this file)
Columns: statement (probed text), dataset (arithmetic | capital), split (arith_train | arith_test | capitals), correct (bool), eval_order (0-based bootstrap array position; null for train rows), p_dot (P('.') at the commitment position), score_xfmt (arithmetic-trained probe score; null for train rows), score_capint (capitals-internal OOF score; capitals rows only)

This JSONL is the machine-consumed twin of analysis_points.csv and the sole
input to recompute.py. The repository was initialized after the run completed;
the commit above contains the generating code and this file byte-identical to
the state that ran.
