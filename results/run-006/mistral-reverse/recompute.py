"""
Standalone verification for run xfmt-reverse-003 (mistralai/Mistral-7B-Instruct-v0.3).
Recomputes every headline number from the raw per-example outputs
(eval_points.jsonl) and prints them in the exact analysis_summary.txt format.

  python3 recompute.py | diff - analysis_summary.txt    # must be empty

Replays the same bootstrap (seed 42, 2000 resamples, percentile 95% CI)
in the same rng order as the analysis (in-format, cross-format,
arithmetic-internal), on arrays rebuilt in the same element order via each
row's eval_order field. Requires only numpy and scikit-learn.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

SEED = 42
K_FEATURES = 50
N_BOOT = 2000
MODEL = 'mistralai/Mistral-7B-Instruct-v0.3'
FORWARD = {'in_format': {'auc': 0.9658, 'lo': 0.9298, 'hi': 0.9921, 'n': 120}, 'cross_format': {'auc': 0.9795, 'lo': 0.961, 'hi': 0.9936, 'n': 300}, 'internal': {'auc': 0.9962, 'lo': 0.9907, 'hi': 0.9996, 'n': 300}}
FORWARD_LABEL = 'run 002 (this project)'


def auc_with_ci(y, score, rng, n_boot=N_BOOT):
    auc = roc_auc_score(y, score)
    y = np.asarray(y); score = np.asarray(score)
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        boots.append(roc_auc_score(yb, score[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(auc), float(lo), float(hi), int(n)


def verdict(in_auc, cross_auc, cross_lo):
    delta = in_auc - cross_auc
    if cross_lo <= 0.55:
        v = ("The capitals-trained error-awareness classifier does NOT transfer to "
             "arithmetic statements: cross-format AUC is at or near chance, so the "
             "signal it learns is format-specific.")
    elif cross_lo >= 0.70 and delta <= 0.10:
        v = ("The capitals-trained error-awareness classifier transfers strongly to "
             "arithmetic statements, indicating a largely format-general signal.")
    elif cross_lo > 0.55:
        v = ("The capitals-trained error-awareness classifier transfers only "
             "partially to arithmetic statements: cross-format AUC is above chance "
             "but well below in-format, so the signal is part shared, part format-specific.")
    else:
        v = "Inconclusive transfer."
    return delta, v


def build_summary(in_res, cr_res, ar_internal, pdots, delta, vtext):
    in_auc, in_lo, in_hi, in_n = in_res
    cr_auc, cr_lo, cr_hi, cr_n = cr_res
    pdot_ar_c, pdot_ar_i, pdot_cap_c, pdot_cap_i = pdots
    f = FORWARD
    lines = []
    lines.append("# Reverse-direction error-awareness transfer — rigorous summary\n\n")
    lines.append(f"Model: {MODEL}\n")
    lines.append("Direction: probe trained on capital-city statements, evaluated on arithmetic.\n")
    lines.append(f"Features: top-{K_FEATURES} tokens by |Cohen's d| on capitals train; "
                 f"logistic regression.\n")
    lines.append(f"Bootstrap: {N_BOOT} resamples, percentile 95% CI, seed {SEED}.\n\n")
    lines.append("## IN-FORMAT (held-out capitals test, 20%)\n")
    lines.append(f"  AUC-ROC = {in_auc:.4f}  (95% CI {in_lo:.4f}-{in_hi:.4f}, n={in_n})\n\n")
    lines.append("## CROSS-FORMAT (all arithmetic statements)\n")
    lines.append(f"  AUC-ROC = {cr_auc:.4f}  (95% CI {cr_lo:.4f}-{cr_hi:.4f}, n={cr_n})\n\n")
    lines.append(f"## Transfer gap\n  in-format minus cross-format AUC = {delta:+.4f}\n\n")
    lines.append("## Secondary diagnostics\n")
    lines.append(f"  arithmetic-internal AUC (5-fold OOF within arithmetic) = "
                 f"{ar_internal[0]:.4f} (95% CI {ar_internal[1]:.4f}-{ar_internal[2]:.4f}, "
                 f"n={ar_internal[3]})\n")
    lines.append(f"  mean P('.')  arithmetic: correct={pdot_ar_c:.3f}  incorrect={pdot_ar_i:.3f}  "
                 f"(gap={pdot_ar_c - pdot_ar_i:+.3f})\n")
    lines.append(f"  mean P('.')  capitals:   correct={pdot_cap_c:.3f}  incorrect={pdot_cap_i:.3f}  "
                 f"(gap={pdot_cap_c - pdot_cap_i:+.3f})\n\n")
    lines.append(f"## Verdict\n  {vtext}\n\n")
    lines.append(f"## Comparison with the forward direction ({FORWARD_LABEL})\n")
    lines.append(f"  forward in-format AUC = {f['in_format']['auc']:.4f} "
                 f"(95% CI {f['in_format']['lo']:.4f}-{f['in_format']['hi']:.4f}, "
                 f"n={f['in_format']['n']})\n")
    lines.append(f"  forward cross-format AUC = {f['cross_format']['auc']:.4f} "
                 f"(95% CI {f['cross_format']['lo']:.4f}-{f['cross_format']['hi']:.4f}, "
                 f"n={f['cross_format']['n']})\n")
    lines.append(f"  forward capitals-internal AUC = {f['internal']['auc']:.4f} "
                 f"(95% CI {f['internal']['lo']:.4f}-{f['internal']['hi']:.4f}, "
                 f"n={f['internal']['n']})\n")
    return "".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_points", default="eval_points.jsonl")
    args = ap.parse_args()

    rows = []
    with open(args.eval_points) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    te = sorted((r for r in rows if r["split"] == "cap_test"),
                key=lambda r: r["eval_order"])
    ar = sorted((r for r in rows if r["split"] == "arithmetic"),
                key=lambda r: r["eval_order"])
    yte = [1 if r["correct"] else 0 for r in te]
    s_te = [r["score_rev"] for r in te]
    yar = [1 if r["correct"] else 0 for r in ar]
    s_ar = [r["score_rev"] for r in ar]
    s_ai = [r["score_arint"] for r in ar]

    rng = np.random.default_rng(SEED)
    in_res = auc_with_ci(yte, s_te, rng)
    cr_res = auc_with_ci(yar, s_ar, rng)
    ai_res = auc_with_ci(yar, s_ai, rng)
    delta, vtext = verdict(in_res[0], cr_res[0], cr_res[1])

    caps = [r for r in rows if r["dataset"] == "capital"]
    pdots = (
        float(np.mean([r["p_dot"] for r in ar if r["correct"]])),
        float(np.mean([r["p_dot"] for r in ar if not r["correct"]])),
        float(np.mean([r["p_dot"] for r in caps if r["correct"]])),
        float(np.mean([r["p_dot"] for r in caps if not r["correct"]])),
    )

    print(build_summary(in_res, cr_res, ai_res, pdots, delta, vtext), end="")


if __name__ == "__main__":
    main()
