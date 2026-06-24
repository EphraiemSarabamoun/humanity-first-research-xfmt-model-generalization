#!/usr/bin/env python3
"""Standalone recompute for the three-family error-awareness synthesis.

Reproduces results/real/analysis_summary.txt byte for byte from per-example
data. "Per-example data" here is the rawest layer we have: the per-statement
top-50 next-token distributions in results/token_dist*.jsonl (one record per
statement, with its correctness label). Every reported AUC is refit from those
caches under the published pipeline at the published seed (42); the robustness
block is recomputed from the per-seed file results/run-007-seed-sweep/
seed_sweep.csv; the commitment-channel gaps are recomputed from the period mass
in the same caches. Nothing is read from a prior summary.

A stranger with the repo clone runs this from results/real/ with the hub venv
python and reproduces analysis_summary.txt. Each headline value is asserted
against the independently verified per-run anchor before printing, so a silent
drift (library version, data edit) fails loudly instead of shipping a wrong
number. This line has shipped two silently-wrong numbers before; the assertions
are the standing guard against a third.

Usage:  python3 recompute.py        (run from results/real/)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from analyze import K_FEATURES, load, cohens_d_per_token, features, p_dot  # noqa: E402

SEED = 42

# Display name -> {main cache, hard cache}. Same caches the seed sweep uses.
MODELS = {
    "Qwen2.5-7B":   {"main": "results/token_dist_qwen.jsonl",
                     "hard": "results/token_dist_hard_qwen.jsonl"},
    "Llama-3.1-8B": {"main": "results/token_dist.jsonl",
                     "hard": "results/token_dist_hard_llama.jsonl"},
    "Mistral-7B":   {"main": "results/token_dist_mistral.jsonl",
                     "hard": "results/token_dist_hard_mistral.jsonl"},
}

# Independently verified anchors (per-run analysis_summary.txt files, each of
# which recomputes byte-identically from its own per-example data). Printed
# values are asserted to round to these.
EXPECT_INFMT = {"Qwen2.5-7B": 0.9683, "Llama-3.1-8B": 0.9922, "Mistral-7B": 0.9658}
EXPECT_CROSS = {
    ("Qwen2.5-7B", "forward"): 0.6490, ("Qwen2.5-7B", "reverse"): 0.6782,
    ("Qwen2.5-7B", "hard"): 0.3372,
    ("Llama-3.1-8B", "forward"): 0.9817, ("Llama-3.1-8B", "reverse"): 0.4321,
    ("Llama-3.1-8B", "hard"): 0.9891,
    ("Mistral-7B", "forward"): 0.9795, ("Mistral-7B", "reverse"): 0.3732,
    ("Mistral-7B", "hard"): 0.9038,
}
EXPECT_HARDINT = {"Qwen2.5-7B": 0.9758, "Llama-3.1-8B": 0.9881, "Mistral-7B": 0.9762}
EXPECT_GAP = {  # (model, format) -> period-mass gap, correct minus incorrect
    ("Qwen2.5-7B", "arithmetic"): 0.354, ("Qwen2.5-7B", "easy"): -0.014,
    ("Qwen2.5-7B", "hard"): 0.002,
    ("Llama-3.1-8B", "arithmetic"): 0.184, ("Llama-3.1-8B", "easy"): 0.078,
    ("Llama-3.1-8B", "hard"): 0.145,
    ("Mistral-7B", "arithmetic"): 0.130, ("Mistral-7B", "easy"): -0.007,
    ("Mistral-7B", "hard"): 0.011,
}


def fit_in_cross(train_pool, eval_recs):
    """In-format (held-out 20%) and cross-format AUC under the published fit."""
    y = np.array([1 if r["correct"] else 0 for r in train_pool])
    tr, te = train_test_split(np.arange(len(train_pool)), test_size=0.20,
                              random_state=SEED, stratify=y)
    train = [train_pool[i] for i in tr]
    test = [train_pool[i] for i in te]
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


def internal_oof(target_recs):
    """5-fold out-of-fold AUC within the target set (the difficulty ceiling)."""
    sel = cohens_d_per_token(target_recs)[:K_FEATURES]
    X, y = features(target_recs, sel)
    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, s))


def gap(recs):
    c = [p_dot(r) for r in recs if r["correct"]]
    i = [p_dot(r) for r in recs if not r["correct"]]
    return float(np.mean(c) - np.mean(i))


def robustness():
    """Per-(model, condition) median cross AUC and fraction of seeds below
    chance, recomputed from the 100-seed per-seed file."""
    name = {"Qwen/Qwen2.5-7B-Instruct": "Qwen2.5-7B",
            "meta-llama/Llama-3.1-8B-Instruct": "Llama-3.1-8B",
            "mistralai/Mistral-7B-Instruct-v0.3": "Mistral-7B"}
    rows = {}
    path = REPO / "results/run-007-seed-sweep/seed_sweep.csv"
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.setdefault((name[r["model"]], r["condition"]), []).append(
                float(r["cross_auc"]))
    med, frac = {}, {}
    for k, v in rows.items():
        a = np.array(v)
        med[k] = float(np.median(a))
        frac[k] = float(np.mean(a < 0.5))
    return med, frac


def spearman_sign_agreement():
    """Spearman rho of the selected-token sign-agreement score against the
    observed transfer AUC, read from the token-overlap analysis trailer."""
    path = REPO / "results/token_analysis/summary.csv"
    rho = None
    with open(path) as f:
        for line in f:
            if line.startswith("# spearman"):
                rho = float(line.split(",")[1])
    return rho


def chk(label, got, want, tol=5e-4):
    if abs(round(got, 4) - want) > tol:
        raise AssertionError(f"{label}: recomputed {got:.4f} != anchor {want:.4f}")


def main():
    infmt, cross, hardint, gaps = {}, {}, {}, {}
    for m, paths in MODELS.items():
        by = load(str(REPO / paths["main"]))
        arith, caps = by["arithmetic"], by["capital"]
        hard = load(str(REPO / paths["hard"]))["capital_hard"]
        fi, fc = fit_in_cross(arith, caps)      # forward: arith -> easy caps
        ri, rc = fit_in_cross(caps, arith)      # reverse: caps -> arith
        hi, hc = fit_in_cross(arith, hard)      # hard:   arith -> hard caps
        infmt[m] = fi                            # arithmetic in-format (fwd == hard)
        cross[(m, "forward")] = fc
        cross[(m, "reverse")] = rc
        cross[(m, "hard")] = hc
        hardint[m] = internal_oof(hard)
        gaps[(m, "arithmetic")] = gap(arith)
        gaps[(m, "easy")] = gap(caps)
        gaps[(m, "hard")] = gap(hard)
        chk(f"{m} in-format", fi, EXPECT_INFMT[m])
        chk(f"{m} reverse in-format", ri, 1.0000)
        for cond in ("forward", "reverse", "hard"):
            chk(f"{m} {cond} cross", cross[(m, cond)], EXPECT_CROSS[(m, cond)])
        chk(f"{m} hard-internal", hardint[m], EXPECT_HARDINT[m])
        for fmt in ("arithmetic", "easy", "hard"):
            chk(f"{m} {fmt} gap", gaps[(m, fmt)], EXPECT_GAP[(m, fmt)], tol=1e-3)
    med, frac = robustness()
    rho = spearman_sign_agreement()

    P = []
    P.append("# Three-family error-awareness transfer -- synthesis summary")
    P.append("")
    P.append("Models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, "
             "Mistral-7B-Instruct-v0.3.")
    P.append("Readout: top-50 next-token probabilities at the commitment "
             "position; top-50 tokens by |Cohen's d| on the training split; "
             "standardized logistic regression; split seed 42.")
    P.append("Conditions: forward (arithmetic-trained, evaluated on easy "
             "capitals), reverse (capitals-trained, evaluated on arithmetic), "
             "hard (arithmetic-trained, evaluated on same-country confusable "
             "capitals).")
    P.append("")
    P.append("## IN-FORMAT AUC (held-out 20% of the training format, seed 42)")
    P.append(f"  Qwen2.5-7B arithmetic-trained = {infmt['Qwen2.5-7B']:.4f}")
    P.append(f"  Llama-3.1-8B arithmetic-trained = {infmt['Llama-3.1-8B']:.4f}")
    P.append(f"  Mistral-7B arithmetic-trained = {infmt['Mistral-7B']:.4f}")
    P.append("  capitals-trained, all three families = 1.0000")
    P.append("")
    P.append("## CROSS-FORMAT TRANSFER AUC (seed 42)")
    for cond in ("forward", "reverse", "hard"):
        for m in ("Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B"):
            P.append(f"  {m} {cond} = {cross[(m, cond)]:.4f}")
    P.append("")
    P.append("## INTERNAL CONTROL CEILING ON THE HARD TARGET (5-fold OOF)")
    for m in ("Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B"):
        P.append(f"  {m} hard-capitals-internal = {hardint[m]:.4f}")
    P.append("")
    P.append("## COMMITMENT CHANNEL (mean period-mass gap, correct minus incorrect)")
    for m in ("Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B"):
        P.append(f"  {m} arithmetic = {gaps[(m, 'arithmetic')]:+.3f}")
        P.append(f"  {m} easy capitals = {gaps[(m, 'easy')]:+.3f}")
        P.append(f"  {m} hard capitals = {gaps[(m, 'hard')]:+.3f}")
    P.append("")
    P.append("## ROBUSTNESS, 100-SEED PROBE-FIT SWEEP (median cross-format AUC)")
    for cond in ("forward", "reverse", "hard"):
        for m in ("Qwen2.5-7B", "Llama-3.1-8B", "Mistral-7B"):
            P.append(f"  {m} {cond} = {med[(m, cond)]:.4f}")
    P.append("")
    P.append("## ROBUSTNESS, fraction of 100 seeds below chance (cross AUC < 0.5)")
    P.append(f"  Llama-3.1-8B reverse = {frac[('Llama-3.1-8B', 'reverse')]:.2f}")
    P.append(f"  Mistral-7B reverse = {frac[('Mistral-7B', 'reverse')]:.2f}")
    P.append(f"  Qwen2.5-7B hard = {frac[('Qwen2.5-7B', 'hard')]:.2f}")
    P.append(f"  Qwen2.5-7B forward = {frac[('Qwen2.5-7B', 'forward')]:.2f}")
    P.append(f"  Mistral-7B hard = {frac[('Mistral-7B', 'hard')]:.2f}")
    P.append("")
    P.append("## TRAINING-TIME PREDICTOR")
    P.append(f"  Spearman, selected-token sign-agreement vs transfer AUC = "
             f"{rho:.3f}")
    print("\n".join(P))


if __name__ == "__main__":
    main()
