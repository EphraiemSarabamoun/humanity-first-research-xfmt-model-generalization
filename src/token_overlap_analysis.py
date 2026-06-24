"""
Selected-token portability analysis (absorbs the Reviewer-2 panel HIGH
finding that "nothing visible at training time predicts transfer" was
contradicted by the run-001 paper's own token analysis).

For every (model, training format) probe in the project, refit the exact
probe (same splits, seeds, selection rule as the runs) and score each of its
50 selected tokens on every evaluation format: signed Cohen's d on the
training split, signed d on the evaluation set, and the probe's logistic
weight. Each (token, eval format) pair is classified as format_bound
(|d_eval| <= 0.1, the token carries no class signal there), consistent
(signal present, same sign as training), or inverted (signal present,
opposite sign). The per-condition statistic is the weight-weighted sign
agreement among signal-carrying tokens,

    agreement = sum(|w_i| * sign(d_train_i * d_eval_i) * 1[|d_eval_i| > 0.1])
              / sum(|w_i| * 1[|d_eval_i| > 0.1])

which lives in [-1, 1] and is computable AT TRAINING TIME plus one labeled
sample of the target format, with no probe evaluation on that sample. The
question the paper asks of it: does agreement predict the observed transfer
AUC across conditions? Observed AUCs are read from the verified per-run
curve.csv artifacts, never typed in.

Outputs (results/token_analysis/):
  selected_tokens.csv  one row per (model, train_format, eval_format, token)
  summary.csv          one row per condition: agreement, fractions, observed AUC
  sidecars + regeneration command per REPRO_CONTRACT

Usage:  python3 src/token_overlap_analysis.py   (CPU, deterministic, ~1 min)
"""

import csv
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from analyze import SEED, K_FEATURES, load, cohens_d_per_token, features
from run_common import write_sidecar

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "results/token_analysis"
THR = 0.1   # |d| above this = the token carries class signal on that format

# model -> extraction cache(s). 'main' holds arithmetic+capital rows; 'hard'
# holds capital_hard rows (absent for models without a hard-task run).
CACHES = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "main": "results/token_dist_qwen.jsonl",
        "hard": "results/token_dist_hard_qwen.jsonl",
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "main": "results/token_dist.jsonl",
        "hard": "results/token_dist_hard_llama.jsonl",
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "main": "results/token_dist_mistral.jsonl",
        "hard": "results/token_dist_hard_mistral.jsonl",
    },
}

# (model, train_format, eval_format) -> verified curve.csv carrying the
# observed transfer AUC, plus the (source/task/direction, arm) row to read.
OBSERVED = {
    ("Qwen/Qwen2.5-7B-Instruct", "arithmetic", "capital"):
        ("results/run-005-qwen-rerun/curve.csv", "this_run", "cross_format"),
    ("Qwen/Qwen2.5-7B-Instruct", "arithmetic", "capital_hard"):
        ("results/run-004/qwen/curve.csv", "hard_this_run", "cross_format"),
    ("Qwen/Qwen2.5-7B-Instruct", "capital", "arithmetic"):
        ("results/run-003/qwen/curve.csv", "reverse_this_run", "cross_format"),
    ("meta-llama/Llama-3.1-8B-Instruct", "arithmetic", "capital"):
        ("results/real/curve.csv", "this_run", "cross_format"),
    ("meta-llama/Llama-3.1-8B-Instruct", "arithmetic", "capital_hard"):
        ("results/run-004/llama/curve.csv", "hard_this_run", "cross_format"),
    ("meta-llama/Llama-3.1-8B-Instruct", "capital", "arithmetic"):
        ("results/run-003/llama/curve.csv", "reverse_this_run", "cross_format"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "arithmetic", "capital"):
        ("results/run-002/curve.csv", "this_run", "cross_format"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "arithmetic", "capital_hard"):
        ("results/run-006/mistral-hard/curve.csv", "hard_this_run", "cross_format"),
    ("mistralai/Mistral-7B-Instruct-v0.3", "capital", "arithmetic"):
        ("results/run-006/mistral-reverse/curve.csv", "reverse_this_run", "cross_format"),
}


def observed_auc(key):
    path, tag, arm = OBSERVED[key]
    p = REPO / path
    if not p.exists():
        return None
    with open(p) as f:
        for row in csv.DictReader(f):
            srccol = ("source" if "source" in row else
                      "task" if "task" in row else "direction")
            if row[srccol] == tag and row["arm"] == arm:
                return float(row["auc"])
    return None


def signed_d(records, tid):
    tv = [dict(zip(r["top_token_ids"], r["top_probs"])).get(tid, 0.0)
          for r in records if r["correct"]]
    fv = [dict(zip(r["top_token_ids"], r["top_probs"])).get(tid, 0.0)
          for r in records if not r["correct"]]
    mt, mf = np.mean(tv), np.mean(fv)
    vt = np.var(tv, ddof=1); vf = np.var(fv, ddof=1)
    pooled = np.sqrt(((len(tv) - 1) * vt + (len(fv) - 1) * vf)
                     / (len(tv) + len(fv) - 2))
    return float((mt - mf) / pooled) if pooled > 0 else 0.0


def fit_probe(records):
    """Exact run procedure: 80/20 stratified split, top-50 |d| on train, LR."""
    y = np.array([1 if r["correct"] else 0 for r in records])
    tr_idx, _ = train_test_split(np.arange(len(records)), test_size=0.20,
                                 random_state=SEED, stratify=y)
    train = [records[i] for i in tr_idx]
    sel = cohens_d_per_token(train)[:K_FEATURES]
    Xtr, ytr = features(train, sel)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    clf.fit(sc.transform(Xtr), ytr)
    return train, sel, clf.coef_[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tok_rows, sum_rows = [], []
    for model, caches in CACHES.items():
        main_p = REPO / caches["main"]
        if not main_p.exists():
            print(f"skip {model}: {caches['main']} absent")
            continue
        by = load(str(main_p))
        sets = {"arithmetic": by["arithmetic"], "capital": by["capital"]}
        if caches["hard"] and (REPO / caches["hard"]).exists():
            sets["capital_hard"] = load(str(REPO / caches["hard"]))["capital_hard"]
        tokmap = {}
        for recs in sets.values():
            for r in recs:
                for tid, s in zip(r["top_token_ids"], r["top_token_strs"]):
                    tokmap[tid] = s
        for train_fmt in ["arithmetic", "capital"]:
            train, sel, w = fit_probe(sets[train_fmt])
            for eval_fmt, eval_recs in sets.items():
                if eval_fmt == train_fmt:
                    continue
                if (model, train_fmt, eval_fmt) not in OBSERVED:
                    continue
                num = den = 0.0
                n_bound = n_cons = n_inv = 0
                for tid, wi in zip(sel, w):
                    dt = signed_d(train, tid)
                    de = signed_d(eval_recs, tid)
                    if abs(de) <= THR:
                        cls = "format_bound"; n_bound += 1
                    elif np.sign(dt) == np.sign(de):
                        cls = "consistent"; n_cons += 1
                        num += abs(wi); den += abs(wi)
                    else:
                        cls = "inverted"; n_inv += 1
                        num -= abs(wi); den += abs(wi)
                    tok_rows.append({
                        "model": model, "train_format": train_fmt,
                        "eval_format": eval_fmt,
                        "token": tokmap.get(tid, str(tid)), "token_id": tid,
                        "lr_weight": f"{wi:.6f}",
                        "d_train": f"{signed_d(train, tid):.4f}",
                        "d_eval": f"{de:.4f}", "class": cls,
                    })
                agreement = num / den if den else 0.0
                auc = observed_auc((model, train_fmt, eval_fmt))
                sum_rows.append({
                    "model": model, "train_format": train_fmt,
                    "eval_format": eval_fmt,
                    "weighted_sign_agreement": f"{agreement:.4f}",
                    "n_format_bound": n_bound, "n_consistent": n_cons,
                    "n_inverted": n_inv,
                    "observed_transfer_auc": "" if auc is None else f"{auc:.4f}",
                })
                print(f"{model.split('/')[-1]:28s} {train_fmt:>10s} -> {eval_fmt:12s} "
                      f"agreement={agreement:+.3f}  bound/cons/inv={n_bound}/{n_cons}/{n_inv}  "
                      f"AUC={auc}")

    with open(OUT / "selected_tokens.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(tok_rows[0].keys()))
        wtr.writeheader(); wtr.writerows(tok_rows)
    with open(OUT / "summary.csv", "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        wtr.writeheader(); wtr.writerows(sum_rows)

    # rank correlation between agreement and observed AUC (descriptive)
    pairs = [(float(r["weighted_sign_agreement"]), float(r["observed_transfer_auc"]))
             for r in sum_rows if r["observed_transfer_auc"]]
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        for pos, i in enumerate(order):
            rk[i] = pos
        return rk
    ra, rb = ranks([p[0] for p in pairs]), ranks([p[1] for p in pairs])
    n = len(pairs)
    rho = 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n ** 2 - 1))
    print(f"Spearman rho(agreement, transfer AUC) over {n} conditions: {rho:.3f}")
    with open(OUT / "summary.csv", "a", newline="") as f:
        f.write(f"# spearman_rho_agreement_vs_auc,{rho:.4f},over,{n},conditions\n")

    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    regen = "python3 src/token_overlap_analysis.py   (CPU, deterministic; reruns probes with the run seeds)"
    note = ("Selected-token portability analysis. The agreement statistic is "
            "computable at training time plus one labeled sample of the target "
            "format; observed AUCs are read from the verified per-run curve.csv "
            "artifacts, never typed in.")
    for fname, cols in [
        ("selected_tokens.csv",
         "model (HF id), train_format, eval_format, token (decoded string), "
         "token_id (vocab id), lr_weight (logistic coefficient on standardized "
         "probability), d_train (signed Cohen's d true-minus-false on the "
         "training split), d_eval (signed d on the full evaluation set), class "
         "(format_bound |d_eval|<=0.1 / consistent same-sign / inverted "
         "opposite-sign)"),
        ("summary.csv",
         "model, train_format, eval_format, weighted_sign_agreement ([-1,1], "
         "|weight|-weighted sign agreement among signal-carrying tokens), "
         "n_format_bound / n_consistent / n_inverted (token counts of 50), "
         "observed_transfer_auc (from the verified run artifact); trailing "
         "comment row carries the Spearman rho across conditions"),
    ]:
        write_sidecar(OUT / f"{fname}.md", fname, {
            "Generated-By": "src/token_overlap_analysis.py",
            "Command": "python3 src/token_overlap_analysis.py",
            "Git-Commit": commit,
            "Seeds": "42 (probe splits identical to the runs; analysis otherwise deterministic)",
            "Source-Data": "extraction caches results/token_dist*.jsonl + verified per-run curve.csv files",
            "Analysis-Command": regen,
            "Columns": cols,
        }, note)
    print(f"wrote {OUT}/selected_tokens.csv + summary.csv + sidecars")


if __name__ == "__main__":
    main()
