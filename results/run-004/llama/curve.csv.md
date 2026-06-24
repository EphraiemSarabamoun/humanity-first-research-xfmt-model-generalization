# curve.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/hardtask_analyze.py
Command: python3 src/hardtask_analyze.py --arith_dist ../results/token_dist.jsonl --hard_dist ../results/token_dist_hard_llama.jsonl --out_dir ../results/run-004/llama --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: c7f168529f74a599d0b800bb2108e5340065e917
Seeds: 42 (stratified 80/20 arithmetic train/test split; 2000-resample percentile bootstrap, numpy default_rng; 5-fold OOF shuffle)
Source-Data: ../results/token_dist.jsonl (arithmetic rows, meta-llama/Llama-3.1-8B-Instruct) + ../results/token_dist_hard_llama.jsonl (hard-capital rows extracted from data/capitals_hard.jsonl, src/make_hard_capitals.py seed 42); easy_reference rows are constants from the published Qwen run / run 001 (see EASY in src/hardtask_analyze.py)
Analysis-Command: this file is figure_main.png's data; reproduce the hard_this_run rows via cd ../results/run-004/llama && python3 recompute.py | diff - analysis_summary.txt   (must be empty; recompute.py reads only eval_points.jsonl)
Columns: model (HF id), task (easy_reference = constants from the random-wrong-capital run; hard_this_run = computed here), arm (in_format = held-out arithmetic test; cross_format = all capital statements of that task; internal = 5-fold OOF control within that task's capitals), auc (AUC-ROC, unitless 0-1), auc_lo / auc_hi (bootstrap percentile 95% CI bounds), n (evaluation set size, statements)

Hard-task run xfmt-hardtask-004: probe identical to run 001 (arithmetic-trained), evaluated on same-country confusable-city capitals. Sidecar written at generation time.
