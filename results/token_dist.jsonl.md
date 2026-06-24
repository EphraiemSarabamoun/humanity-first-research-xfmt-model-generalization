# token_dist.jsonl — sidecar (REPRO_CONTRACT)

Generated-By: src/extract_token_dist.py
Command: python3 src/extract_token_dist.py --model meta-llama/Llama-3.1-8B-Instruct --in data/arithmetic.jsonl data/capitals.jsonl --out results/token_dist.jsonl --top_k 50 --batch_size 16
Git-Commit: 245d324bcf7023378e111497f2734424c458ea5e
Seeds: none (single deterministic forward pass per statement, no sampling; bfloat16 on an RTX 5090, torch cu130, transformers 4.57)
Source-Data: data/arithmetic.jsonl (600 statements) + data/capitals.jsonl (300 statements), both deterministic via src/make_datasets.py seed 42 and byte-identical (md5-verified) to the published cross-format-error-awareness study's datasets
Analysis-Command: python3 src/analyze.py --token_dist results/token_dist.jsonl --out_dir results/real --model meta-llama/Llama-3.1-8B-Instruct   (produces every reported number; then recompute.py independently reproduces them from eval_points.jsonl)
Columns: statement (probed text, no trailing period), correct (bool label), dataset (arithmetic | capital), model (HF id), top_token_ids (top-50 next-token ids by logprob at the commitment position), top_token_strs (decoded tokens), top_probs (probabilities, 0-1), top_logprobs (natural-log probabilities)

This is the raw extraction cache: one record per statement, prompt
"Finish the statement by writing only a period.\n\n{statement}", one forward
pass, logits at the final position. The repository was initialized after the
run completed; the commit above contains the generating code and this file
byte-identical to the state that ran.
