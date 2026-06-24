# selected_tokens.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/token_overlap_analysis.py
Command: python3 src/token_overlap_analysis.py
Git-Commit: bdf42eb4d333a69088b7912ac3c894e84b9cc51c
Seeds: 42 (probe splits identical to the runs; analysis otherwise deterministic)
Source-Data: extraction caches results/token_dist*.jsonl + verified per-run curve.csv files
Analysis-Command: python3 src/token_overlap_analysis.py   (CPU, deterministic; reruns probes with the run seeds)
Columns: model (HF id), train_format, eval_format, token (decoded string), token_id (vocab id), lr_weight (logistic coefficient on standardized probability), d_train (signed Cohen's d true-minus-false on the training split), d_eval (signed d on the full evaluation set), class (format_bound |d_eval|<=0.1 / consistent same-sign / inverted opposite-sign)

Selected-token portability analysis. The agreement statistic is computable at training time plus one labeled sample of the target format; observed AUCs are read from the verified per-run curve.csv artifacts, never typed in.
