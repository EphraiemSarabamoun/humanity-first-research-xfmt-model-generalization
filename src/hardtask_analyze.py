"""
Run xfmt-hardtask-004: arithmetic-trained probe evaluated on the HARD
capital-city dataset (same-country confusable cities, data/capitals_hard.jsonl).

Run 001's capitals-internal control hit AUC 1.0000 (degenerate CI), so the
cross-format gap had no usable internal reference. This run keeps the probe
side IDENTICAL to run 001 (same arithmetic 80/20 split, same feature
selection on arithmetic train, same classifier, seed 42) and swaps only the
evaluation target. The in-format numbers must therefore reproduce run 001's
for the same model, which doubles as a pipeline sanity check.

Arms (bootstrap 2000 resamples, seed 42, rng order is load-bearing):
  IN-FORMAT          = held-out arithmetic test (20%, n=120)
  CROSS-FORMAT-HARD  = all hard-capital statements (n=232)
  HARD-INTERNAL      = 5-fold OOF control within hard capitals (n=232)

Inputs: --arith_dist is an existing extraction cache holding the arithmetic
rows for the model (results/token_dist.jsonl for Llama,
results/token_dist_qwen.jsonl for Qwen); --hard_dist is the new extraction
over data/capitals_hard.jsonl (dataset == "capital_hard").

analysis_summary.txt is produced BY the generated recompute.py; the driver
asserts agreement with its in-memory numbers. Full REPRO_CONTRACT artifact
set per run dir.

Usage (per model, after extracting hard distributions):
  python3 src/hardtask_analyze.py --arith_dist results/token_dist.jsonl \
      --hard_dist results/token_dist_hard_llama.jsonl \
      --out_dir results/run-004/llama --model meta-llama/Llama-3.1-8B-Instruct
  python3 src/hardtask_analyze.py --arith_dist results/token_dist_qwen.jsonl \
      --hard_dist results/token_dist_hard_qwen.jsonl \
      --out_dir results/run-004/qwen --model Qwen/Qwen2.5-7B-Instruct
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from analyze import (SEED, K_FEATURES, N_BOOT, load, cohens_d_per_token,
                     features, auc_with_ci, p_dot)
from run_common import (git_commit, write_sidecar, write_sources_json,
                        emit_summary_via_recompute)

# Easy-capitals results carried as constants for the comparison section and
# figure. Qwen: published run (2026-06-08). Llama: run 001.
EASY = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "label": "published Qwen2.5-7B-Instruct run, random-wrong-capital falsehoods",
        "in_format": {"auc": 0.9683, "lo": 0.9352, "hi": 0.9928, "n": 120},
        "cross_format": {"auc": 0.6490, "lo": 0.5834, "hi": 0.7075, "n": 300},
        "internal": {"auc": 0.9905, "lo": 0.9796, "hi": 0.9980, "n": 300},
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "label": "run 001, random-wrong-capital falsehoods",
        "in_format": {"auc": 0.9922, "lo": 0.9807, "hi": 0.9989, "n": 120},
        "cross_format": {"auc": 0.9817, "lo": 0.9636, "hi": 0.9956, "n": 300},
        "internal": {"auc": 1.0000, "lo": 1.0000, "hi": 1.0000, "n": 300},
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "label": "run 002, random-wrong-capital falsehoods",
        "in_format": {"auc": 0.9658, "lo": 0.9298, "hi": 0.9921, "n": 120},
        "cross_format": {"auc": 0.9795, "lo": 0.9610, "hi": 0.9936, "n": 300},
        "internal": {"auc": 0.9962, "lo": 0.9907, "hi": 0.9996, "n": 300},
    },
}

RECOMPUTE_TEMPLATE = '''"""
Standalone verification for run xfmt-hardtask-004 ({model}).
Recomputes every headline number from the raw per-example outputs
(eval_points.jsonl) and prints them in the exact analysis_summary.txt format.

  python3 recompute.py | diff - analysis_summary.txt    # must be empty

Replays the same bootstrap (seed {seed}, {n_boot} resamples, percentile 95% CI)
in the same rng order as the analysis (in-format, cross-format-hard,
hard-internal), on arrays rebuilt in the same element order via each row's
eval_order field. Requires only numpy and scikit-learn.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

SEED = {seed}
K_FEATURES = {k_features}
N_BOOT = {n_boot}
MODEL = {model!r}
EASY = {easy!r}
EASY_LABEL = {easy_label!r}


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
    lines.append("# Hard-task error-awareness transfer — rigorous summary\\n\\n")
    lines.append(f"Model: {{MODEL}}\\n")
    lines.append("Target task: hard capitals (same-country confusable cities); "
                 "probe trained on arithmetic.\\n")
    lines.append(f"Features: top-{{K_FEATURES}} tokens by |Cohen's d| on arithmetic train; "
                 f"logistic regression.\\n")
    lines.append(f"Bootstrap: {{N_BOOT}} resamples, percentile 95% CI, seed {{SEED}}.\\n\\n")
    lines.append("## IN-FORMAT (held-out arithmetic test, 20%)\\n")
    lines.append(f"  AUC-ROC = {{in_auc:.4f}}  (95% CI {{in_lo:.4f}}-{{in_hi:.4f}}, n={{in_n}})\\n\\n")
    lines.append("## CROSS-FORMAT-HARD (all hard-capital statements)\\n")
    lines.append(f"  AUC-ROC = {{cr_auc:.4f}}  (95% CI {{cr_lo:.4f}}-{{cr_hi:.4f}}, n={{cr_n}})\\n\\n")
    lines.append(f"## Transfer gap\\n  in-format minus cross-format-hard AUC = {{delta:+.4f}}\\n\\n")
    lines.append("## Secondary diagnostics\\n")
    lines.append(f"  hard-capitals-internal AUC (5-fold OOF within hard capitals) = "
                 f"{{hard_internal[0]:.4f}} (95% CI {{hard_internal[1]:.4f}}-"
                 f"{{hard_internal[2]:.4f}}, n={{hard_internal[3]}})\\n")
    lines.append(f"  mean P('.')  arithmetic:    correct={{pdot_ar_c:.3f}}  incorrect={{pdot_ar_i:.3f}}  "
                 f"(gap={{pdot_ar_c - pdot_ar_i:+.3f}})\\n")
    lines.append(f"  mean P('.')  hard capitals: correct={{pdot_h_c:.3f}}  incorrect={{pdot_h_i:.3f}}  "
                 f"(gap={{pdot_h_c - pdot_h_i:+.3f}})\\n\\n")
    lines.append(f"## Verdict\\n  {{vtext}}\\n\\n")
    lines.append(f"## Comparison with the easy-capitals run ({{EASY_LABEL}})\\n")
    lines.append(f"  easy in-format AUC = {{e['in_format']['auc']:.4f}} "
                 f"(95% CI {{e['in_format']['lo']:.4f}}-{{e['in_format']['hi']:.4f}}, "
                 f"n={{e['in_format']['n']}})\\n")
    lines.append(f"  easy cross-format AUC = {{e['cross_format']['auc']:.4f}} "
                 f"(95% CI {{e['cross_format']['lo']:.4f}}-{{e['cross_format']['hi']:.4f}}, "
                 f"n={{e['cross_format']['n']}})\\n")
    lines.append(f"  easy capitals-internal AUC = {{e['internal']['auc']:.4f}} "
                 f"(95% CI {{e['internal']['lo']:.4f}}-{{e['internal']['hi']:.4f}}, "
                 f"n={{e['internal']['n']}})\\n")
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
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arith_dist", required=True,
                    help="extraction cache holding the model's arithmetic rows")
    ap.add_argument("--hard_dist", required=True,
                    help="extraction cache over data/capitals_hard.jsonl")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True, choices=sorted(EASY))
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    arith = load(args.arith_dist)["arithmetic"]
    hard = load(args.hard_dist)["capital_hard"]
    if not hard:
        raise SystemExit("no capital_hard rows in --hard_dist")
    print(f"arithmetic={len(arith)}  capital_hard={len(hard)}")

    # IDENTICAL probe side to run 001: 80/20 stratified split on arithmetic,
    # feature selection on arithmetic train only.
    y_all = np.array([1 if r["correct"] else 0 for r in arith])
    idx = np.arange(len(arith))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=SEED,
                                      stratify=y_all)
    train_recs = [arith[i] for i in tr_idx]
    test_recs = [arith[i] for i in te_idx]
    sel = cohens_d_per_token(train_recs)[:K_FEATURES]
    print(f"selected {len(sel)} features by |Cohen's d| on arithmetic train "
          f"(n={len(train_recs)})")

    Xtr, ytr = features(train_recs, sel)
    Xte, yte = features(test_recs, sel)
    Xh, yh = features(hard, sel)

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    clf.fit(scaler.transform(Xtr), ytr)

    s_te = clf.predict_proba(scaler.transform(Xte))[:, 1]
    s_h = clf.predict_proba(scaler.transform(Xh))[:, 1]

    # hard-capitals-internal OOF control (mirror of run 001's capitals-internal)
    sel_h = cohens_d_per_token(hard)[:K_FEATURES]
    Xhi, yhi = features(hard, sel_h)
    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s_hi = cross_val_predict(pipe, Xhi, yhi, cv=cv, method="predict_proba")[:, 1]

    # Bootstrap CIs; rng order (in, cross-hard, hard-internal) is load-bearing.
    rng = np.random.default_rng(SEED)
    in_res = auc_with_ci(yte, s_te, rng)
    cr_res = auc_with_ci(yh, s_h, rng)
    hi_res = auc_with_ci(yhi, s_hi, rng)
    print(f"IN-FORMAT AUC={in_res[0]:.4f} [{in_res[1]:.4f},{in_res[2]:.4f}] n={in_res[3]}")
    print(f"CROSS-HARD AUC={cr_res[0]:.4f} [{cr_res[1]:.4f},{cr_res[2]:.4f}] n={cr_res[3]}")
    print(f"HARD-INTERNAL AUC={hi_res[0]:.4f} [{hi_res[1]:.4f},{hi_res[2]:.4f}] n={hi_res[3]}")

    # ── eval_points.jsonl + analysis_points.csv ──
    te_set = {id(r) for r in test_recs}
    score_te = {id(r): float(s) for r, s in zip(test_recs, s_te)}
    order_te = {id(r): i for i, r in enumerate(test_recs)}
    score_h = {id(r): float(s) for r, s in zip(hard, s_h)}
    score_hi = {id(r): float(s) for r, s in zip(hard, s_hi)}
    order_h = {id(r): i for i, r in enumerate(hard)}
    with open(out / "eval_points.jsonl", "w") as f, \
         open(out / "analysis_points.csv", "w") as g:
        g.write("statement,dataset,split,correct,eval_order,p_dot,score_xfmt,score_hardint\n")
        for r in arith + hard:
            if r["dataset"] == "arithmetic":
                split = "arith_test" if id(r) in te_set else "arith_train"
                eo = order_te.get(id(r))
                sx = score_te.get(id(r))
                shi = None
            else:
                split = "capitals_hard"
                eo = order_h.get(id(r))
                sx = score_h.get(id(r))
                shi = score_hi.get(id(r))
            row = {"statement": r["statement"], "dataset": r["dataset"],
                   "split": split, "correct": bool(r["correct"]),
                   "eval_order": eo, "p_dot": p_dot(r),
                   "score_xfmt": sx, "score_hardint": shi}
            f.write(json.dumps(row) + "\n")
            sxs = "" if sx is None else f"{sx:.10f}"
            shis = "" if shi is None else f"{shi:.10f}"
            eos = "" if eo is None else str(eo)
            stmt = '"' + r["statement"].replace('"', '""') + '"'
            g.write(f"{stmt},{r['dataset']},{split},{int(r['correct'])},{eos},"
                    f"{p_dot(r):.10f},{sxs},{shis}\n")

    # ── recompute.py -> analysis_summary.txt ──
    easy = EASY[args.model]
    recompute_src = RECOMPUTE_TEMPLATE.format(
        model=args.model, seed=SEED, k_features=K_FEATURES, n_boot=N_BOOT,
        easy={k: v for k, v in easy.items() if k != "label"},
        easy_label=easy["label"])
    expected = [
        ("in-format auc", f"{in_res[0]:.4f}"),
        ("in-format ci", f"{in_res[1]:.4f}-{in_res[2]:.4f}"),
        ("cross-hard auc", f"{cr_res[0]:.4f}"),
        ("cross-hard ci", f"{cr_res[1]:.4f}-{cr_res[2]:.4f}"),
        ("hard-internal auc", f"{hi_res[0]:.4f}"),
        ("transfer gap", f"{in_res[0] - cr_res[0]:+.4f}"),
    ]
    emit_summary_via_recompute(out, recompute_src, expected)

    # ── figure_main.png + curve.csv : easy (constants) vs hard (this run) ──
    arms = ["in_format", "cross_format", "internal"]
    arm_labels = ["In-format\n(held-out arithmetic)", "Cross-format\n(capitals)",
                  "Capitals-internal\n(5-fold OOF control)"]
    hard_res = {"in_format": in_res, "cross_format": cr_res, "internal": hi_res}
    x = np.arange(len(arms)); w = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 6.9), dpi=100)
    for off, (label, color, get) in enumerate([
        ("easy capitals: random wrong capitals (reference)", "#1f77b4",
         lambda a: (easy[a]["auc"], easy[a]["lo"], easy[a]["hi"])),
        ("hard capitals: same-country confusables (this run)", "#d62728",
         lambda a: (hard_res[a][0], hard_res[a][1], hard_res[a][2])),
    ]):
        aucs = [get(a)[0] for a in arms]
        los = [get(a)[0] - get(a)[1] for a in arms]
        his = [get(a)[2] - get(a)[0] for a in arms]
        bars = ax.bar(x + (off - 0.5) * w, aucs, w, yerr=[los, his], capsize=5,
                      color=color, alpha=0.85, label=label,
                      error_kw={"lw": 1.4, "ecolor": "#333333"})
        for b, v in zip(bars, aucs):
            ax.text(b.get_x() + b.get_width() / 2, 0.04, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=10, color="white",
                    fontweight="bold")
    ax.axhline(0.5, color="k", ls="--", lw=0.9, label="Chance (AUC=0.500)")
    ax.set_xticks(x); ax.set_xticklabels(arm_labels, fontsize=11)
    ax.set_ylabel("AUC-ROC (error bars: bootstrap 95% CI)", fontsize=12)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"Does format-general error awareness survive a hard target task?\n"
                 f"{args.model}: arithmetic-trained probe on easy vs hard capitals",
                 fontsize=13)
    ax.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figure_main.png")
    plt.close(fig)

    with open(out / "curve.csv", "w") as f:
        f.write("model,task,arm,auc,auc_lo,auc_hi,n\n")
        for a in arms:
            f.write(f"{args.model},easy_reference,{a},{easy[a]['auc']:.6f},"
                    f"{easy[a]['lo']:.6f},{easy[a]['hi']:.6f},{easy[a]['n']}\n")
        for a in arms:
            r = hard_res[a]
            f.write(f"{args.model},hard_this_run,{a},{r[0]:.6f},{r[1]:.6f},"
                    f"{r[2]:.6f},{r[3]}\n")

    # ── REPRO_CONTRACT sidecars + sources.json ──
    commit = git_commit(repo, args.git_commit)
    cmd = (f"python3 src/hardtask_analyze.py --arith_dist {args.arith_dist} "
           f"--hard_dist {args.hard_dist} --out_dir {args.out_dir} "
           f"--model {args.model}")
    src_data = (f"{args.arith_dist} (arithmetic rows, {args.model}) + "
                f"{args.hard_dist} (hard-capital rows extracted from "
                f"data/capitals_hard.jsonl, src/make_hard_capitals.py seed 42)")
    analysis_cmd = (f"cd {args.out_dir} && python3 recompute.py | "
                    f"diff - analysis_summary.txt   (must be empty; "
                    f"recompute.py reads only eval_points.jsonl)")
    note = ("Hard-task run xfmt-hardtask-004: probe identical to run 001 "
            "(arithmetic-trained), evaluated on same-country confusable-city "
            "capitals. Sidecar written at generation time.")
    write_sidecar(out / "curve.csv.md", "curve.csv", {
        "Generated-By": "src/hardtask_analyze.py", "Command": cmd,
        "Git-Commit": commit,
        "Seeds": "42 (stratified 80/20 arithmetic train/test split; 2000-resample "
                 "percentile bootstrap, numpy default_rng; 5-fold OOF shuffle)",
        "Source-Data": src_data + "; easy_reference rows are constants from the "
                       "published Qwen run / run 001 (see EASY in "
                       "src/hardtask_analyze.py)",
        "Analysis-Command": "this file is figure_main.png's data; reproduce the "
                            "hard_this_run rows via " + analysis_cmd,
        "Columns": "model (HF id), task (easy_reference = constants from the "
                   "random-wrong-capital run; hard_this_run = computed here), arm "
                   "(in_format = held-out arithmetic test; cross_format = all "
                   "capital statements of that task; internal = 5-fold OOF "
                   "control within that task's capitals), auc (AUC-ROC, unitless "
                   "0-1), auc_lo / auc_hi (bootstrap percentile 95% CI bounds), "
                   "n (evaluation set size, statements)",
    }, note)
    pe_cols = ("statement (probed text, no trailing period), dataset (arithmetic "
               "| capital_hard), split (arith_train | arith_test | capitals_hard), "
               "correct (1 = true statement, 0 = false), eval_order (0-based "
               "position in the evaluation array the bootstrap consumed; empty "
               "for arith_train rows, which are never evaluated), p_dot (model "
               "probability of the '.' token at the commitment position, 0-1), "
               "score_xfmt (arithmetic-trained probe score, 0-1; empty for "
               "arith_train rows), score_hardint (hard-capitals-internal 5-fold "
               "OOF score, 0-1; capital_hard rows only)")
    for fname in ["analysis_points.csv", "eval_points.jsonl"]:
        write_sidecar(out / f"{fname}.md", fname, {
            "Generated-By": "src/hardtask_analyze.py", "Command": cmd,
            "Git-Commit": commit,
            "Seeds": "42 (stratified 80/20 arithmetic train/test split; 5-fold "
                     "OOF shuffle; probe training deterministic given the split)",
            "Source-Data": src_data,
            "Analysis-Command": analysis_cmd,
            "Columns": pe_cols,
        }, note)
    write_sources_json(out)
    (out / "RUN_COMPLETE").touch()
    print(f"wrote artifacts -> {out}")


if __name__ == "__main__":
    main()
