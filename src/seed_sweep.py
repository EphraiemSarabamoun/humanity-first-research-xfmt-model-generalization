"""
Probe-fit seed sweep (reviewer-panel stability check for the below-chance
inversions).

Both below-chance transfer results rest on a single seed-42 train/test split
and feature selection. This sweep refits each probe under N random split
seeds (feature selection, scaler, and classifier all re-run per seed; the
statistical procedure is otherwise byte-identical to the runs) and reports
the distribution of the cross-format AUC per condition, answering whether
the inversions are properties of the pipeline or of one seed.

Conditions (inputs are the existing extraction caches; CPU only):
  forward  arithmetic-trained -> easy capitals      (qwen, llama, mistral)
  reverse  capitals-trained   -> arithmetic         (qwen, llama)
  hard     arithmetic-trained -> hard capitals      (qwen, llama)
Plus mistral reverse/hard when results/token_dist_hard_mistral.jsonl exists
(written by the companion strengthening run).

Output (REPRO_CONTRACT): results/run-007-seed-sweep/seed_sweep.csv (one row
per condition x seed), summary.csv (per-condition median, IQR, fraction
below 0.5, seed-42 value), sidecars, and a printed summary. No bootstrap;
the variation of interest IS the across-seed distribution.

Usage:  python3 src/seed_sweep.py [--n_seeds 100] [--out_dir results/run-007-seed-sweep]
"""

import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from analyze import K_FEATURES, load, cohens_d_per_token, features
from run_common import write_sidecar

REPO = Path(__file__).resolve().parent.parent

CACHES = {
    "Qwen/Qwen2.5-7B-Instruct":
        {"main": "results/token_dist_qwen.jsonl",
         "hard": "results/token_dist_hard_qwen.jsonl"},
    "meta-llama/Llama-3.1-8B-Instruct":
        {"main": "results/token_dist.jsonl",
         "hard": "results/token_dist_hard_llama.jsonl"},
    "mistralai/Mistral-7B-Instruct-v0.3":
        {"main": "results/token_dist_mistral.jsonl",
         "hard": "results/token_dist_hard_mistral.jsonl"},
}


def fit_and_score(train_pool, eval_recs, seed):
    """One probe fit under one split seed; returns (in_format_auc, cross_auc).
    Identical procedure to the runs: 80/20 stratified split on the training
    pool, top-50 |Cohen's d| selection on the train side only, standardized
    logistic regression, evaluated on the held-out split and the eval set."""
    y = np.array([1 if r["correct"] else 0 for r in train_pool])
    tr_idx, te_idx = train_test_split(np.arange(len(train_pool)), test_size=0.20,
                                      random_state=seed, stratify=y)
    train = [train_pool[i] for i in tr_idx]
    test = [train_pool[i] for i in te_idx]
    sel = cohens_d_per_token(train)[:K_FEATURES]
    Xtr, ytr = features(train, sel)
    Xte, yte = features(test, sel)
    Xev, yev = features(eval_recs, sel)
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    clf.fit(sc.transform(Xtr), ytr)
    in_auc = roc_auc_score(yte, clf.predict_proba(sc.transform(Xte))[:, 1])
    cr_auc = roc_auc_score(yev, clf.predict_proba(sc.transform(Xev))[:, 1])
    return float(in_auc), float(cr_auc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_seeds", type=int, default=100)
    ap.add_argument("--out_dir", default="results/run-007-seed-sweep")
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args()
    out = (REPO / args.out_dir) if not Path(args.out_dir).is_absolute() \
        else Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    conditions = []   # (model, condition, train_pool, eval_recs)
    for model, paths in CACHES.items():
        main_p = REPO / paths["main"]
        if not main_p.exists():
            print(f"skip {model}: {paths['main']} absent")
            continue
        by = load(str(main_p))
        arith, caps = by["arithmetic"], by["capital"]
        conditions.append((model, "forward", arith, caps))
        conditions.append((model, "reverse", caps, arith))
        hard_p = REPO / paths["hard"]
        if hard_p.exists():
            hard = load(str(hard_p))["capital_hard"]
            conditions.append((model, "hard", arith, hard))
        else:
            print(f"note: {model} hard cache absent, hard condition skipped")

    seeds = list(range(args.n_seeds))
    if 42 not in seeds:
        seeds.append(42)
    rows = []
    for model, cond, pool, ev in conditions:
        for seed in seeds:
            in_auc, cr_auc = fit_and_score(pool, ev, seed)
            rows.append({"model": model, "condition": cond, "seed": seed,
                         "in_format_auc": f"{in_auc:.6f}",
                         "cross_auc": f"{cr_auc:.6f}"})
        cr = np.array([float(r["cross_auc"]) for r in rows
                       if r["model"] == model and r["condition"] == cond])
        print(f"{model.split('/')[-1]:26s} {cond:8s} n={len(cr)} "
              f"median={np.median(cr):.4f} IQR=[{np.percentile(cr,25):.4f},"
              f"{np.percentile(cr,75):.4f}] min={cr.min():.4f} max={cr.max():.4f} "
              f"frac<0.5={np.mean(cr < 0.5):.2f}")

    with open(out / "seed_sweep.csv", "w", newline="\n") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    with open(out / "summary.csv", "w", newline="\n") as f:
        f.write("model,condition,n_seeds,median_cross_auc,q25,q75,min,max,"
                "frac_below_chance,seed42_cross_auc\n")
        for model, cond, _, _ in conditions:
            cr = {int(r["seed"]): float(r["cross_auc"]) for r in rows
                  if r["model"] == model and r["condition"] == cond}
            v = np.array(list(cr.values()))
            f.write(f"{model},{cond},{len(v)},{np.median(v):.6f},"
                    f"{np.percentile(v,25):.6f},{np.percentile(v,75):.6f},"
                    f"{v.min():.6f},{v.max():.6f},{np.mean(v < 0.5):.4f},"
                    f"{cr.get(42, float('nan')):.6f}\n")

    commit = args.git_commit or subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        capture_output=True, text=True).stdout.strip() or "UNKNOWN"
    cmd = f"python3 src/seed_sweep.py --n_seeds {args.n_seeds} --out_dir {args.out_dir}"
    for fname, cols in [
        ("seed_sweep.csv",
         "model (HF id), condition (forward = arithmetic-trained on easy "
         "capitals; reverse = capitals-trained on arithmetic; hard = "
         "arithmetic-trained on hard capitals), seed (train/test split seed), "
         "in_format_auc (held-out 20% of the training format, AUC-ROC 0-1), "
         "cross_auc (full evaluation set, AUC-ROC 0-1)"),
        ("summary.csv",
         "model, condition, n_seeds, median_cross_auc, q25 / q75 (interquartile "
         "bounds), min / max, frac_below_chance (fraction of seeds with "
         "cross_auc < 0.5), seed42_cross_auc (the value the runs reported)"),
    ]:
        write_sidecar(out / f"{fname}.md", fname, {
            "Generated-By": "src/seed_sweep.py", "Command": cmd,
            "Git-Commit": commit,
            "Seeds": f"split seeds 0..{args.n_seeds - 1} plus 42; no bootstrap "
                     "(the across-seed distribution is the quantity of interest)",
            "Source-Data": "extraction caches results/token_dist*.jsonl "
                           "(unchanged; probes refit per seed)",
            "Analysis-Command": cmd + "   (deterministic; regenerates both CSVs)",
            "Columns": cols,
        }, "Stability check for the below-chance inversions: are they "
           "properties of the pipeline or of the single seed-42 fit?")
    (out / "RUN_COMPLETE").touch()
    print(f"wrote {out}/seed_sweep.csv + summary.csv + sidecars")


if __name__ == "__main__":
    main()
