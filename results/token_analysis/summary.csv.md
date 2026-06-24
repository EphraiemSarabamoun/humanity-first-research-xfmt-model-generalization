# summary.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/token_overlap_analysis.py
Command: python3 src/token_overlap_analysis.py
Git-Commit: bdf42eb4d333a69088b7912ac3c894e84b9cc51c
Seeds: 42 (probe splits identical to the runs; analysis otherwise deterministic)
Source-Data: extraction caches results/token_dist*.jsonl + verified per-run curve.csv files
Analysis-Command: python3 src/token_overlap_analysis.py   (CPU, deterministic; reruns probes with the run seeds)
Columns: model, train_format, eval_format, weighted_sign_agreement ([-1,1], |weight|-weighted sign agreement among signal-carrying tokens), n_format_bound / n_consistent / n_inverted (token counts of 50), observed_transfer_auc (from the verified run artifact); trailing comment row carries the Spearman rho across conditions

Selected-token portability analysis. The agreement statistic is computable at training time plus one labeled sample of the target format; observed AUCs are read from the verified per-run curve.csv artifacts, never typed in.
