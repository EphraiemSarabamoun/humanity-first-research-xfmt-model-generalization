# token_dist_qwen.jsonl — sidecar (REPRO_CONTRACT)

Generated-By: src/extract_token_dist.py (run by the parent cross-format-error-awareness study, 2026-06-08)
Command: python3 src/extract_token_dist.py --model Qwen/Qwen2.5-7B-Instruct --in data/arithmetic.jsonl data/capitals.jsonl --out results/token_dist.jsonl --top_k 50 --batch_size 16
Git-Commit: 245d324bcf7023378e111497f2734424c458ea5e (commit of this repo's byte-identical extraction code and datasets; the file itself is a verbatim copy of the parent study's results/token_dist.jsonl, md5 562e742066af377bea73d5bdf6d4bf11 at copy time 2026-06-09)
Seeds: none (single deterministic forward pass per statement, no sampling; bfloat16, RTX 5090)
Source-Data: data/arithmetic.jsonl (600 statements) + data/capitals.jsonl (300 statements), deterministic via src/make_datasets.py seed 42, byte-identical between this repo and the parent study (md5-verified during run 001)
Analysis-Command: python3 src/reverse_analyze.py --token_dist results/token_dist_qwen.jsonl --out_dir results/run-003/qwen --model Qwen/Qwen2.5-7B-Instruct   (run xfmt-reverse-003; the parent study's own forward-direction numbers came from its analyze.py)
Columns: statement (probed text, no trailing period), correct (bool label), dataset (arithmetic | capital), model (HF id), top_token_ids (top-50 next-token ids by logprob at the commitment position), top_token_strs (decoded tokens), top_probs (probabilities, 0-1), top_logprobs (natural-log probabilities)

Provenance: this is the raw extraction cache of the PUBLISHED Qwen2.5-7B-Instruct
run, copied into this repo so runs 003 and 004 are self-contained. Copied from
the parent study's results/token_dist.jsonl on 2026-06-09; md5 of source and
copy matched at copy time.
