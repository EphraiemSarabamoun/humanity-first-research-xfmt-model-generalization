# figure_data.csv — sidecar (REPRO_CONTRACT)

Generated-By: src/make_workshop_figure.py
Command: python3 src/make_workshop_figure.py
Git-Commit: bdf42eb4d333a69088b7912ac3c894e84b9cc51c
Seeds: none (assembles already-computed values; all CIs originate from the per-run seed-42 bootstraps)
Source-Data: verified per-run curve.csv artifacts, recorded per row in the source_artifact column (runs 001, 002, 003, 004, 005, 006)
Analysis-Command: python3 src/make_workshop_figure.py   (regenerates this CSV and results/real/figure_main.png from the per-run artifacts; each source artifact independently verified by its own recompute.py)
Columns: condition (forward = arithmetic-trained probe on easy capitals; reverse = capitals-trained probe on arithmetic; hard = arithmetic-trained probe on confusable-city capitals), model (HF id), arm (in_format = held-out training-format test; cross_format = the transfer arm; internal = 5-fold OOF control within the evaluation format), auc (AUC-ROC, 0-1), auc_lo / auc_hi (bootstrap percentile 95% CI bounds), n (evaluation set size, statements), source_artifact (repo path of the verified curve.csv this row was read from)

Data behind results/real/figure_main.png, the workshop paper's combined figure. Run 001's original two-model figure is preserved as figure_run001.png.
