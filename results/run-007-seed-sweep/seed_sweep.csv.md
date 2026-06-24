# seed_sweep.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/seed_sweep.py
Command: python3 src/seed_sweep.py --n_seeds 100 --out_dir results/run-007-seed-sweep
Git-Commit: bdf42eb4d333a69088b7912ac3c894e84b9cc51c (run tree on the GPU host had no git HEAD; src/seed_sweep.py verified md5-identical to this commit, the last to touch it, at import 2026-06-11)
Seeds: split seeds 0..99 (seed 42, the value the runs reported, is among them); no bootstrap (the across-seed distribution is the quantity of interest)
Source-Data: extraction caches results/token_dist*.jsonl (unchanged; probes refit per seed)
Analysis-Command: python3 src/seed_sweep.py --n_seeds 100 --out_dir results/run-007-seed-sweep   (deterministic; regenerates both CSVs)
Columns: model (HF id), condition (forward = arithmetic-trained on easy capitals; reverse = capitals-trained on arithmetic; hard = arithmetic-trained on hard capitals), seed (train/test split seed), in_format_auc (held-out 20% of the training format, AUC-ROC 0-1), cross_auc (full evaluation set, AUC-ROC 0-1)

Stability check for the below-chance inversions: are they properties of the pipeline or of the single seed-42 fit?
