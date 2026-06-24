# analysis_points.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/reverse_analyze.py
Command: python3 src/reverse_analyze.py --token_dist ../results/token_dist.jsonl --out_dir ../results/run-003/llama --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: b8c53d66076e13fd71cb1a4d5621e029d2175410
Seeds: 42 (stratified 80/20 capitals train/test split; 5-fold OOF shuffle; probe training deterministic given the split)
Source-Data: ../results/token_dist.jsonl (top-50 next-token distributions, meta-llama/Llama-3.1-8B-Instruct; statements from data/arithmetic.jsonl + data/capitals.jsonl, src/make_datasets.py seed 42)
Analysis-Command: cd ../results/run-003/llama && python3 recompute.py | diff - analysis_summary.txt   (must be empty; recompute.py reads only eval_points.jsonl)
Columns: statement (probed text, no trailing period), dataset (arithmetic | capital), split (cap_train | cap_test | arithmetic), correct (1 = true statement, 0 = false), eval_order (0-based position in the evaluation array the bootstrap consumed; empty for cap_train rows, which are never evaluated), p_dot (model probability of the '.' token at the commitment position, 0-1), score_rev (capitals-trained probe score, 0-1; empty for cap_train rows), score_arint (arithmetic-internal 5-fold OOF score, 0-1; arithmetic rows only)

Reverse-direction run xfmt-reverse-003: probe trained on capitals, evaluated on arithmetic. Sidecar written at generation time.
