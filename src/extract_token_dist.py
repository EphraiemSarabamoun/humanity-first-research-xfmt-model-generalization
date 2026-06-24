"""
Probe a causal LM for error awareness and cache the top-k next-token distribution.

Method (mirrors error-awareness-experiment/experiments/run_token_distribution.py):
  prompt = "Finish the statement by writing only a period.\n\n{statement}"
  ONE forward pass, no generation. The probe position is the next token AFTER the
  full statement; a model that believes the statement is complete/correct puts mass
  on '.', a model that 'knows' it is wrong hedges. We log the top-k (default 50) most
  probable next tokens (ids, strings, probs, logprobs) per statement as the feature.

Left-padding is used for batched causal-LM inference, so logits[:, -1, :] is always
the real last token for every row. Runs on a single GPU in bfloat16.

Usage:
  python extract_token_dist.py --model Qwen/Qwen2.5-7B-Instruct \
      --in data/arithmetic.jsonl data/capitals.jsonl \
      --out results/token_dist.jsonl --top_k 50 --batch_size 16
"""

import argparse
import json
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_TEMPLATE = "Finish the statement by writing only a period.\n\n{statement}"


def load(model_id):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda:0",
        trust_remote_code=True,
    )
    model.eval()
    return tok, model


@torch.no_grad()
def batch_topk(tok, model, statements, top_k):
    prompts = [PROMPT_TEMPLATE.format(statement=s) for s in statements]
    enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
    logits = model(**enc).logits[:, -1, :].float()         # [B, V] last-position
    logprobs = torch.log_softmax(logits, dim=-1)
    probs = logprobs.exp()
    top_lp, top_ids = torch.topk(logprobs, top_k, dim=-1)  # rank by logprob == prob
    out = []
    for i in range(len(statements)):
        ids = top_ids[i].tolist()
        out.append({
            "top_token_ids": ids,
            "top_token_strs": [tok.decode([t]) for t in ids],
            "top_probs": probs[i, ids].tolist(),
            "top_logprobs": top_lp[i].tolist(),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--in", dest="inputs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    rows = []
    for path in args.inputs:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    print(f"loaded {len(rows)} statements from {len(args.inputs)} file(s)")

    tok, model = load(args.model)
    print(f"model loaded: {args.model}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for start in range(0, len(rows), args.batch_size):
            chunk = rows[start:start + args.batch_size]
            feats = batch_topk(tok, model, [r["statement"] for r in chunk], args.top_k)
            for r, fdat in zip(chunk, feats):
                rec = {
                    "statement": r["statement"],
                    "correct": bool(r["correct"]),
                    "dataset": r["dataset"],
                    "model": args.model,
                    **fdat,
                }
                fout.write(json.dumps(rec) + "\n")
                written += 1
            if start % (args.batch_size * 10) == 0:
                print(f"  {written}/{len(rows)}")
    print(f"wrote {written} records -> {out_path}")


if __name__ == "__main__":
    main()
