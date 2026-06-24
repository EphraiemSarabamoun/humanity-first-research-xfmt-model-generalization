# analysis_points.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/hardtask_analyze.py
Command: python3 src/hardtask_analyze.py --arith_dist ../results/token_dist.jsonl --hard_dist ../results/token_dist_hard_llama.jsonl --out_dir ../results/run-004/llama --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: c7f168529f74a599d0b800bb2108e5340065e917
Seeds: 42 (stratified 80/20 arithmetic train/test split; 5-fold OOF shuffle; probe training deterministic given the split)
Source-Data: ../results/token_dist.jsonl (arithmetic rows, meta-llama/Llama-3.1-8B-Instruct) + ../results/token_dist_hard_llama.jsonl (hard-capital rows extracted from data/capitals_hard.jsonl, src/make_hard_capitals.py seed 42)
Analysis-Command: cd ../results/run-004/llama && python3 recompute.py | diff - analysis_summary.txt   (must be empty; recompute.py reads only eval_points.jsonl)
Columns: statement (probed text, no trailing period), dataset (arithmetic | capital_hard), split (arith_train | arith_test | capitals_hard), correct (1 = true statement, 0 = false), eval_order (0-based position in the evaluation array the bootstrap consumed; empty for arith_train rows, which are never evaluated), p_dot (model probability of the '.' token at the commitment position, 0-1), score_xfmt (arithmetic-trained probe score, 0-1; empty for arith_train rows), score_hardint (hard-capitals-internal 5-fold OOF score, 0-1; capital_hard rows only)

Hard-task run xfmt-hardtask-004: probe identical to run 001 (arithmetic-trained), evaluated on same-country confusable-city capitals. Sidecar written at generation time.
