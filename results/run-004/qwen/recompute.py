"""
Standalone verification for run xfmt-hardtask-004 (Qwen/Qwen2.5-7B-Instruct).
Recomputes every headline number from the raw per-example outputs
(eval_points.jsonl) and prints them in the exact analysis_summary.txt format.

  python3 recompute.py | diff - analysis_summary.txt    # must be empty

Replays the same bootstrap (seed 42, 2000 resamples, percentile 95% CI)
in the same rng order as the analysis (in-format, cross-format-hard,
hard-internal), on arrays rebuilt in the same element order via each row's
eval_order field. Requires only numpy and scikit-learn.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

SEED = 42
K_FEATURES = 50
N_BOOT = 2000
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
EASY = {'in_format': {'auc': 0.9683, 'lo': 0.9352, 'hi': 0.9928, 'n': 120}, 'cross_format': {'auc': 0.649, 'lo': 0.5834, 'hi': 0.7075, 'n': 300}, 'internal': {'auc': 0.9905, 'lo': 0.9796, 'hi': 0.998, 'n': 300}}
EASY_LABEL = 'published Qwen2.5-7B-Instruct run, random-wrong-capital falsehoods'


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


def verdict(in_auc, cross_auc, cross_lo, internal_auc):
    delta = in_auc - cross_auc
    if internal_auc >= 0.99:
        v = ("The difficulty manipulation failed: the hard-capitals internal probe "
             "is still at ceiling, so the cross-format gap remains uninterpretable "
             "against an internal reference.")
    elif internal_auc < 0.60:
        v = ("The hard-capitals task carries too little learnable signal (internal "
             "AUC below 0.60), so cross-format transfer to it is uninterpretable.")
    elif cross_lo <= 0.55:
        v = ("The arithmetic-trained error-awareness classifier does NOT transfer "
             "to hard capital-city statements: cross-format AUC is at or near "
             "chance even though the task itself is learnable, so the signal it "
             "learns is format-specific.")
    elif cross_auc >= internal_auc - 0.05:
        v = ("The arithmetic-trained error-awareness classifier transfers to hard "
             "capital-city statements at essentially the task's own internal "
             "ceiling, indicating a format-general signal that survives plausible "
             "(confusable-city) errors.")
    elif cross_lo > 0.55:
        v = ("The arithmetic-trained error-awareness classifier transfers only "
             "partially to hard capital-city statements: cross-format AUC is above "
             "chance but clearly below the task's internal ceiling, so the signal "
             "is part shared, part format-specific.")
    else:
        v = "Inconclusive transfer."
    return delta, v


def build_summary(in_res, cr_res, hard_internal, pdots, delta, vtext):
    in_auc, in_lo, in_hi, in_n = in_res
    cr_auc, cr_lo, cr_hi, cr_n = cr_res
    pdot_ar_c, pdot_ar_i, pdot_h_c, pdot_h_i = pdots
    e = EASY
    lines = []
    lines.append("# Hard-task error-awareness transfer — rigorous summary\n\n")
    lines.append(f"Model: {MODEL}\n")
    lines.append("Target task: hard capitals (same-country confusable cities); "
                 "probe trained on arithmetic.\n")
    lines.append(f"Features: top-{K_FEATURES} tokens by |Cohen's d| on arithmetic train; "
                 f"logistic regression.\n")
    lines.append(f"Bootstrap: {N_BOOT} resamples, percentile 95% CI, seed {SEED}.\n\n")
    lines.append("## IN-FORMAT (held-out arithmetic test, 20%)\n")
    lines.append(f"  AUC-ROC = {in_auc:.4f}  (95% CI {in_lo:.4f}-{in_hi:.4f}, n={in_n})\n\n")
    lines.append("## CROSS-FORMAT-HARD (all hard-capital statements)\n")
    lines.append(f"  AUC-ROC = {cr_auc:.4f}  (95% CI {cr_lo:.4f}-{cr_hi:.4f}, n={cr_n})\n\n")
    lines.append(f"## Transfer gap\n  in-format minus cross-format-hard AUC = {delta:+.4f}\n\n")
    lines.append("## Secondary diagnostics\n")
    lines.append(f"  hard-capitals-internal AUC (5-fold OOF within hard capitals) = "
                 f"{hard_internal[0]:.4f} (95% CI {hard_internal[1]:.4f}-"
                 f"{hard_internal[2]:.4f}, n={hard_internal[3]})\n")
    lines.append(f"  mean P('.')  arithmetic:    correct={pdot_ar_c:.3f}  incorrect={pdot_ar_i:.3f}  "
                 f"(gap={pdot_ar_c - pdot_ar_i:+.3f})\n")
    lines.append(f"  mean P('.')  hard capitals: correct={pdot_h_c:.3f}  incorrect={pdot_h_i:.3f}  "
                 f"(gap={pdot_h_c - pdot_h_i:+.3f})\n\n")
    lines.append(f"## Verdict\n  {vtext}\n\n")
    lines.append(f"## Comparison with the easy-capitals run ({EASY_LABEL})\n")
    lines.append(f"  easy in-format AUC = {e['in_format']['auc']:.4f} "
                 f"(95% CI {e['in_format']['lo']:.4f}-{e['in_format']['hi']:.4f}, "
                 f"n={e['in_format']['n']})\n")
    lines.append(f"  easy cross-format AUC = {e['cross_format']['auc']:.4f} "
                 f"(95% CI {e['cross_format']['lo']:.4f}-{e['cross_format']['hi']:.4f}, "
                 f"n={e['cross_format']['n']})\n")
    lines.append(f"  easy capitals-internal AUC = {e['internal']['auc']:.4f} "
                 f"(95% CI {e['internal']['lo']:.4f}-{e['internal']['hi']:.4f}, "
                 f"n={e['internal']['n']})\n")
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

    te = sorted((r for r in rows if r["split"] == "arith_test"),
                key=lambda r: r["eval_order"])
    hard = sorted((r for r in rows if r["split"] == "capitals_hard"),
                  key=lambda r: r["eval_order"])
    yte = [1 if r["correct"] else 0 for r in te]
    s_te = [r["score_xfmt"] for r in te]
    yh = [1 if r["correct"] else 0 for r in hard]
    s_h = [r["score_xfmt"] for r in hard]
    s_hi = [r["score_hardint"] for r in hard]

    rng = np.random.default_rng(SEED)
    in_res = auc_with_ci(yte, s_te, rng)
    cr_res = auc_with_ci(yh, s_h, rng)
    hi_res = auc_with_ci(yh, s_hi, rng)
    delta, vtext = verdict(in_res[0], cr_res[0], cr_res[1], hi_res[0])

    arith = [r for r in rows if r["dataset"] == "arithmetic"]
    pdots = (
        float(np.mean([r["p_dot"] for r in arith if r["correct"]])),
        float(np.mean([r["p_dot"] for r in arith if not r["correct"]])),
        float(np.mean([r["p_dot"] for r in hard if r["correct"]])),
        float(np.mean([r["p_dot"] for r in hard if not r["correct"]])),
    )

    print(build_summary(in_res, cr_res, hi_res, pdots, delta, vtext), end="")


if __name__ == "__main__":
    main()
