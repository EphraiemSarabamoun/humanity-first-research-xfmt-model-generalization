# curve.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/reverse_analyze.py
Command: python3 src/reverse_analyze.py --token_dist ../results/token_dist.jsonl --out_dir ../results/run-003/llama --model meta-llama/Llama-3.1-8B-Instruct
Git-Commit: b8c53d66076e13fd71cb1a4d5621e029d2175410
Seeds: 42 (stratified 80/20 capitals train/test split; 2000-resample percentile bootstrap, numpy default_rng; 5-fold OOF shuffle)
Source-Data: ../results/token_dist.jsonl (top-50 next-token distributions, meta-llama/Llama-3.1-8B-Instruct; statements from data/arithmetic.jsonl + data/capitals.jsonl, src/make_datasets.py seed 42); forward_reference rows are constants from the published Qwen run / run 001 (see FORWARD in src/reverse_analyze.py)
Analysis-Command: this file is figure_main.png's data; reproduce the reverse_this_run rows via cd ../results/run-003/llama && python3 recompute.py | diff - analysis_summary.txt   (must be empty; recompute.py reads only eval_points.jsonl)
Columns: model (HF id), direction (forward_reference = constants from the arithmetic-trained run; reverse_this_run = computed here), arm (in_format = held-out 20% of the training format; cross_format = all statements of the other format; internal = 5-fold OOF control within the evaluation format), auc (AUC-ROC, unitless 0-1), auc_lo / auc_hi (bootstrap percentile 95% CI bounds), n (evaluation set size, statements)

Reverse-direction run xfmt-reverse-003: probe trained on capitals, evaluated on arithmetic. Sidecar written at generation time.
