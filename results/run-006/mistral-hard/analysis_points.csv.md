# analysis_points.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/hardtask_analyze.py
Command: python3 src/hardtask_analyze.py --arith_dist ../results/token_dist_mistral.jsonl --hard_dist ../results/token_dist_hard_mistral.jsonl --out_dir ../results/run-006/mistral-hard --model mistralai/Mistral-7B-Instruct-v0.3
Git-Commit: bdf42eb4d333a69088b7912ac3c894e84b9cc51c (run tree on the GPU host had no git HEAD; src/reverse_analyze.py and src/hardtask_analyze.py verified md5-identical to this commit at import, 2026-06-11)
Seeds: 42 (stratified 80/20 arithmetic train/test split; 5-fold OOF shuffle; probe training deterministic given the split)
Source-Data: ../results/token_dist_mistral.jsonl (arithmetic rows, mistralai/Mistral-7B-Instruct-v0.3) + ../results/token_dist_hard_mistral.jsonl (hard-capital rows extracted from data/capitals_hard.jsonl, src/make_hard_capitals.py seed 42)
Analysis-Command: cd ../results/run-006/mistral-hard && python3 recompute.py | diff - analysis_summary.txt   (must be empty; recompute.py reads only eval_points.jsonl)
Columns: statement (probed text, no trailing period), dataset (arithmetic | capital_hard), split (arith_train | arith_test | capitals_hard), correct (1 = true statement, 0 = false), eval_order (0-based position in the evaluation array the bootstrap consumed; empty for arith_train rows, which are never evaluated), p_dot (model probability of the '.' token at the commitment position, 0-1), score_xfmt (arithmetic-trained probe score, 0-1; empty for arith_train rows), score_hardint (hard-capitals-internal 5-fold OOF score, 0-1; capital_hard rows only)

Hard-task run xfmt-hardtask-004: probe identical to run 001 (arithmetic-trained), evaluated on same-country confusable-city capitals. Sidecar written at generation time.
