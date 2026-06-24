"""
Standalone verification: recompute every headline number of the xfmt
model-generalization run from the raw per-example outputs (eval_points.jsonl)
and print them in the exact analysis_summary.txt format.

  python3 recompute.py [--eval_points eval_points.jsonl]
  python3 recompute.py | diff - analysis_summary.txt    # must be empty

Reads NOTHING but eval_points.jsonl. Replays the same bootstrap (seed 42,
2000 resamples, percentile 95% CI) in the same rng order as the analysis
(in-format, cross-format, capitals-internal), on arrays rebuilt in the same
element order via each row's eval_order field, so the CIs reproduce exactly.

Requires only numpy and scikit-learn.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

SEED = 42
K_FEATURES = 50
N_BOOT = 2000
MODEL = "mistralai/Mistral-7B-Instruct-v0.3"

# Published Qwen2.5-7B-Instruct numbers, read from
# cross-format-error-awareness/results/real/analysis_summary.txt (2026-06-08 run).
QWEN_PUBLISHED = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "in_format": {"auc": 0.9683, "lo": 0.9352, "hi": 0.9928, "n": 120},
    "cross_format": {"auc": 0.6490, "lo": 0.5834, "hi": 0.7075, "n": 300},
    "capitals_internal": {"auc": 0.9905, "lo": 0.9796, "hi": 0.9980, "n": 300},
}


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


def verdict(in_auc, cross_auc, cross_lo, cross_hi):
    delta = in_auc - cross_auc
    if cross_lo <= 0.55:
        v = ("The arithmetic-trained error-awareness classifier does NOT transfer to "
             "capital-city statements: cross-format AUC is at or near chance, so the "
             "signal it learns is format-specific.")
    elif cross_lo >= 0.70 and delta <= 0.10:
        v = ("The arithmetic-trained error-awareness classifier transfers strongly to "
             "capital-city statements, indicating a largely format-general signal.")
    elif cross_lo > 0.55:
        v = ("The arithmetic-trained error-awareness classifier transfers only "
             "partially to capital-city statements: cross-format AUC is above chance "
             "but well below in-format, so the signal is part shared, part format-specific.")
    else:
        v = "Inconclusive transfer."
    return delta, v


def build_summary(model, in_res, cr_res, cap_internal, pdots, delta, vtext):
    """Exact analysis_summary.txt content. Duplicated from src/analyze.py;
    keep the two byte-identical."""
    in_auc, in_lo, in_hi, in_n = in_res
    cr_auc, cr_lo, cr_hi, cr_n = cr_res
    pdot_ar_c, pdot_ar_i, pdot_cap_c, pdot_cap_i = pdots
    q = QWEN_PUBLISHED
    lines = []
    lines.append("# Cross-format error-awareness transfer — rigorous summary\n\n")
    lines.append(f"Model: {model}\n")
    lines.append(f"Features: top-{K_FEATURES} tokens by |Cohen's d| on arithmetic train; "
                 f"logistic regression.\n")
    lines.append(f"Bootstrap: {N_BOOT} resamples, percentile 95% CI, seed {SEED}.\n\n")
    lines.append("## IN-FORMAT (held-out arithmetic test, 20%)\n")
    lines.append(f"  AUC-ROC = {in_auc:.4f}  (95% CI {in_lo:.4f}-{in_hi:.4f}, n={in_n})\n\n")
    lines.append("## CROSS-FORMAT (all capital-city statements)\n")
    lines.append(f"  AUC-ROC = {cr_auc:.4f}  (95% CI {cr_lo:.4f}-{cr_hi:.4f}, n={cr_n})\n\n")
    lines.append(f"## Transfer gap\n  in-format minus cross-format AUC = {delta:+.4f}\n\n")
    lines.append("## Secondary diagnostics\n")
    if cap_internal:
        lines.append(f"  capitals-internal AUC (5-fold OOF within capitals) = "
                     f"{cap_internal[0]:.4f} (95% CI {cap_internal[1]:.4f}-{cap_internal[2]:.4f}, "
                     f"n={cap_internal[3]})\n")
    lines.append(f"  mean P('.')  arithmetic: correct={pdot_ar_c:.3f}  incorrect={pdot_ar_i:.3f}  "
                 f"(gap={pdot_ar_c - pdot_ar_i:+.3f})\n")
    lines.append(f"  mean P('.')  capitals:   correct={pdot_cap_c:.3f}  incorrect={pdot_cap_i:.3f}  "
                 f"(gap={pdot_cap_c - pdot_cap_i:+.3f})\n\n")
    lines.append(f"## Verdict\n  {vtext}\n\n")
    lines.append("## Comparison with published Qwen2.5-7B-Instruct run\n")
    lines.append(f"  Qwen in-format AUC = {q['in_format']['auc']:.4f} "
                 f"(95% CI {q['in_format']['lo']:.4f}-{q['in_format']['hi']:.4f}, "
                 f"n={q['in_format']['n']})\n")
    lines.append(f"  Qwen cross-format AUC = {q['cross_format']['auc']:.4f} "
                 f"(95% CI {q['cross_format']['lo']:.4f}-{q['cross_format']['hi']:.4f}, "
                 f"n={q['cross_format']['n']})\n")
    lines.append(f"  Qwen capitals-internal AUC = {q['capitals_internal']['auc']:.4f} "
                 f"(95% CI {q['capitals_internal']['lo']:.4f}-{q['capitals_internal']['hi']:.4f}, "
                 f"n={q['capitals_internal']['n']})\n")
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

    # Rebuild the exact eval arrays in the order the analysis used.
    te = sorted((r for r in rows if r["split"] == "arith_test"),
                key=lambda r: r["eval_order"])
    caps = sorted((r for r in rows if r["split"] == "capitals"),
                  key=lambda r: r["eval_order"])
    yte = [1 if r["correct"] else 0 for r in te]
    s_te = [r["score_xfmt"] for r in te]
    ycap = [1 if r["correct"] else 0 for r in caps]
    s_cap = [r["score_xfmt"] for r in caps]
    s_ci = [r["score_capint"] for r in caps]

    rng = np.random.default_rng(SEED)
    in_res = auc_with_ci(yte, s_te, rng)
    cr_res = auc_with_ci(ycap, s_cap, rng)
    ci_res = auc_with_ci(ycap, s_ci, rng)
    delta, vtext = verdict(in_res[0], cr_res[0], cr_res[1], cr_res[2])

    arith = [r for r in rows if r["dataset"] == "arithmetic"]
    pdots = (
        float(np.mean([r["p_dot"] for r in arith if r["correct"]])),
        float(np.mean([r["p_dot"] for r in arith if not r["correct"]])),
        float(np.mean([r["p_dot"] for r in caps if r["correct"]])),
        float(np.mean([r["p_dot"] for r in caps if not r["correct"]])),
    )

    print(build_summary(MODEL, in_res, cr_res, ci_res, pdots, delta, vtext), end="")


if __name__ == "__main__":
    main()
