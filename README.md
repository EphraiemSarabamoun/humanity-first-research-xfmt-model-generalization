> Code and data for the paper published at [iamhumanityfirst.com](https://iamhumanityfirst.com/research/2026-06-xfmt-model-generalization/). Paper PDF and data bundle are on the post page.

---

# xfmt-model-generalization

Is the format-specificity of token-level error awareness model-general? The published cross-format error-awareness study found that a wrongness probe trained on arithmetic statements barely transfers to capital-city statements on Qwen2.5-7B-Instruct (cross-format AUC 0.6490 vs in-format 0.9683). This project replicates the exact pipeline on other model families and probes the boundary conditions of that collapse.

## Status

Run 001 (Llama-3.1-8B-Instruct) is complete: the collapse does NOT replicate. In-format AUC 0.9922 (95% CI 0.9807-0.9989), cross-format AUC 0.9817 (95% CI 0.9636-0.9956), gap +0.0105 against Qwen's published gap of +0.3194. Format-specificity of error awareness is model-dependent. Published as a research post (humanity-first-research PR #7).

Three follow-up runs are designed and awaiting intake approval on the oversight dashboard:

| Run | Question | Compute |
|---|---|---|
| `xfmt-mistral-gen-002` | Third family (Mistral-7B-Instruct-v0.3): pattern or anecdote? | ~45 min, RTX 5090 |
| `xfmt-reverse-003` | Reverse direction: capitals-trained probe on arithmetic (Qwen + Llama) | ~15 min, CPU only (cached distributions) |
| `xfmt-hardtask-004` | Hard internal task: same-country confusable cities pull the internal probe off ceiling | ~40 min, RTX 5090 |

Target: a 4-page workshop paper, working title "Format-specificity of error-awareness is model-dependent" (skeleton at `drafts/workshop/`).

## Layout

```
project.yaml          project record source (record.docx generated from this + references.bib)
references.bib        verified arxiv references with annote lines
data/                 labeled statement datasets (byte-identical to the published study)
src/                  pipeline: dataset construction, extraction, analysis
results/token_dist.jsonl   cached top-50 next-token distributions (Llama, 900 statements)
results/real/         run-001 artifacts (summary, CSVs + sidecars, recompute.py, figure)
drafts/               run-001 standalone paper (md + tex + pdf)
drafts/workshop/      4-page workshop paper skeleton (multi-run synthesis)
```

## Method (unchanged across runs)

Prompt each statement with "Finish the statement by writing only a period." and take a single forward pass; the probe feature is the top-50 next-token probability distribution at the commitment position. Feature selection (top-50 tokens by |Cohen's d|) on the training format only, logistic regression probe, AUC-ROC with 2000-resample percentile bootstrap 95% CIs (seed 42). See `src/analyze.py` docstring for the exact procedure.

## Reproducing the numbers

Every reported number traces to a CSV under `results/real/` with a `<name>.csv.md` sidecar carrying the generating command, git commit, seeds, source data, and the analysis command. `results/real/recompute.py` recomputes every headline number from the raw per-example outputs:

```
cd results/real && python3 recompute.py | diff - analysis_summary.txt   # must be empty
```

Datasets are deterministic (seed 42): `python3 src/make_datasets.py`. Extraction needs a GPU: `python3 src/extract_token_dist.py --model <hf-id> --in data/arithmetic.jsonl data/capitals.jsonl --out results/token_dist.jsonl --top_k 50 --batch_size 16`.

## Related

Parent study: `~/projects/cross-format-error-awareness` (Qwen2.5-7B-Instruct, published 2026-06-08). Record format mirrors `rl-cot-faithfulness`.
