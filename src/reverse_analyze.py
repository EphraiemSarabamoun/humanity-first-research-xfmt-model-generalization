"""
Run xfmt-reverse-003: REVERSE-direction cross-format transfer analysis.

The published study and run 001 both trained the wrongness probe on
arithmetic and evaluated on capitals. This driver trains on CAPITALS and
evaluates on ARITHMETIC, using the identical statistical procedure (same
feature selection rule, same classifier, same bootstrap, same seed), so the
reverse numbers are directly comparable to the forward ones. No GPU: it
consumes the cached top-50 next-token distributions
(results/token_dist.jsonl for Llama, results/token_dist_qwen.jsonl for Qwen).

Procedure (mirror of analyze.py with the formats swapped):
  1. Load token_dist; split by dataset (arithmetic, capital).
  2. Capitals -> stratified 80/20 train/test split (SEED=42).
  3. Feature selection on the CAPITALS TRAIN split only: top-k (k=50) tokens
     by |Cohen's d| of token probability between true and false statements.
  4. StandardScaler + LogisticRegression fit on capitals train.
  5. AUC-ROC with bootstrap 95% CIs (2000 resamples, seed 42), rng order:
        IN-FORMAT          = held-out capitals test (20%, n=60)
        CROSS-FORMAT       = all arithmetic statements (n=600)
        ARITH-INTERNAL     = 5-fold OOF control within arithmetic (n=600)

analysis_summary.txt is produced BY the generated recompute.py (single
formatting implementation); the driver asserts the recompute-printed numbers
match its own in-memory computation at printed precision. Artifacts per
REPRO_CONTRACT: eval_points.jsonl, analysis_points.csv, curve.csv,
figure_main.png, recompute.py, sidecars, sources.json.

Usage (per model):
  python3 src/reverse_analyze.py --token_dist results/token_dist_qwen.jsonl \
      --out_dir results/run-003/qwen --model Qwen/Qwen2.5-7B-Instruct
  python3 src/reverse_analyze.py --token_dist results/token_dist.jsonl \
      --out_dir results/run-003/llama --model meta-llama/Llama-3.1-8B-Instruct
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

# Forward-direction results carried as constants for the comparison section
# and figure. Qwen: published cross-format-error-awareness run (2026-06-08).
# Llama: this project's run 001 (results/real/analysis_summary.txt).
FORWARD = {
    "Qwen/Qwen2.5-7B-Instruct": {
        "label": "published Qwen2.5-7B-Instruct run",
        "in_format": {"auc": 0.9683, "lo": 0.9352, "hi": 0.9928, "n": 120},
        "cross_format": {"auc": 0.6490, "lo": 0.5834, "hi": 0.7075, "n": 300},
        "internal": {"auc": 0.9905, "lo": 0.9796, "hi": 0.9980, "n": 300},
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "label": "run 001 (this project)",
        "in_format": {"auc": 0.9922, "lo": 0.9807, "hi": 0.9989, "n": 120},
        "cross_format": {"auc": 0.9817, "lo": 0.9636, "hi": 0.9956, "n": 300},
        "internal": {"auc": 1.0000, "lo": 1.0000, "hi": 1.0000, "n": 300},
    },
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "label": "run 002 (this project)",
        "in_format": {"auc": 0.9658, "lo": 0.9298, "hi": 0.9921, "n": 120},
        "cross_format": {"auc": 0.9795, "lo": 0.9610, "hi": 0.9936, "n": 300},
        "internal": {"auc": 0.9962, "lo": 0.9907, "hi": 0.9996, "n": 300},
    },
}

# Standalone verifier, written into the run dir. Reads NOTHING but
# eval_points.jsonl. The summary-format code lives ONLY here; the driver runs
# this script to produce analysis_summary.txt.
RECOMPUTE_TEMPLATE = '''"""
Standalone verification for run xfmt-reverse-003 ({model}).
Recomputes every headline number from the raw per-example outputs
(eval_points.jsonl) and prints them in the exact analysis_summary.txt format.

  python3 recompute.py | diff - analysis_summary.txt    # must be empty

Replays the same bootstrap (seed {seed}, {n_boot} resamples, percentile 95% CI)
in the same rng order as the analysis (in-format, cross-format,
arithmetic-internal), on arrays rebuilt in the same element order via each
row's eval_order field. Requires only numpy and scikit-learn.
"""

import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

SEED = {seed}
K_FEATURES = {k_features}
N_BOOT = {n_boot}
MODEL = {model!r}
FORWARD = {forward!r}
FORWARD_LABEL = {forward_label!r}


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
    lines.append("# Reverse-direction error-awareness transfer — rigorous summary\\n\\n")
    lines.append(f"Model: {{MODEL}}\\n")
    lines.append("Direction: probe trained on capital-city statements, evaluated on arithmetic.\\n")
    lines.append(f"Features: top-{{K_FEATURES}} tokens by |Cohen's d| on capitals train; "
                 f"logistic regression.\\n")
    lines.append(f"Bootstrap: {{N_BOOT}} resamples, percentile 95% CI, seed {{SEED}}.\\n\\n")
    lines.append("## IN-FORMAT (held-out capitals test, 20%)\\n")
    lines.append(f"  AUC-ROC = {{in_auc:.4f}}  (95% CI {{in_lo:.4f}}-{{in_hi:.4f}}, n={{in_n}})\\n\\n")
    lines.append("## CROSS-FORMAT (all arithmetic statements)\\n")
    lines.append(f"  AUC-ROC = {{cr_auc:.4f}}  (95% CI {{cr_lo:.4f}}-{{cr_hi:.4f}}, n={{cr_n}})\\n\\n")
    lines.append(f"## Transfer gap\\n  in-format minus cross-format AUC = {{delta:+.4f}}\\n\\n")
    lines.append("## Secondary diagnostics\\n")
    lines.append(f"  arithmetic-internal AUC (5-fold OOF within arithmetic) = "
                 f"{{ar_internal[0]:.4f}} (95% CI {{ar_internal[1]:.4f}}-{{ar_internal[2]:.4f}}, "
                 f"n={{ar_internal[3]}})\\n")
    lines.append(f"  mean P('.')  arithmetic: correct={{pdot_ar_c:.3f}}  incorrect={{pdot_ar_i:.3f}}  "
                 f"(gap={{pdot_ar_c - pdot_ar_i:+.3f}})\\n")
    lines.append(f"  mean P('.')  capitals:   correct={{pdot_cap_c:.3f}}  incorrect={{pdot_cap_i:.3f}}  "
                 f"(gap={{pdot_cap_c - pdot_cap_i:+.3f}})\\n\\n")
    lines.append(f"## Verdict\\n  {{vtext}}\\n\\n")
    lines.append(f"## Comparison with the forward direction ({{FORWARD_LABEL}})\\n")
    lines.append(f"  forward in-format AUC = {{f['in_format']['auc']:.4f}} "
                 f"(95% CI {{f['in_format']['lo']:.4f}}-{{f['in_format']['hi']:.4f}}, "
                 f"n={{f['in_format']['n']}})\\n")
    lines.append(f"  forward cross-format AUC = {{f['cross_format']['auc']:.4f}} "
                 f"(95% CI {{f['cross_format']['lo']:.4f}}-{{f['cross_format']['hi']:.4f}}, "
                 f"n={{f['cross_format']['n']}})\\n")
    lines.append(f"  forward capitals-internal AUC = {{f['internal']['auc']:.4f}} "
                 f"(95% CI {{f['internal']['lo']:.4f}}-{{f['internal']['hi']:.4f}}, "
                 f"n={{f['internal']['n']}})\\n")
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
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--token_dist", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", required=True, choices=sorted(FORWARD))
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    by_ds = load(args.token_dist)
    arith, caps = by_ds["arithmetic"], by_ds["capital"]
    print(f"arithmetic={len(arith)}  capital={len(caps)}")

    # 80/20 stratified split on CAPITALS (the training format this time)
    y_all = np.array([1 if r["correct"] else 0 for r in caps])
    idx = np.arange(len(caps))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=SEED,
                                      stratify=y_all)
    train_recs = [caps[i] for i in tr_idx]
    test_recs = [caps[i] for i in te_idx]

    # Feature selection on CAPITALS TRAIN only
    sel = cohens_d_per_token(train_recs)[:K_FEATURES]
    print(f"selected {len(sel)} features by |Cohen's d| on capitals train "
          f"(n={len(train_recs)})")

    Xtr, ytr = features(train_recs, sel)
    Xte, yte = features(test_recs, sel)
    Xar, yar = features(arith, sel)

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    clf.fit(scaler.transform(Xtr), ytr)

    s_te = clf.predict_proba(scaler.transform(Xte))[:, 1]
    s_ar = clf.predict_proba(scaler.transform(Xar))[:, 1]

    # arithmetic-internal OOF control (mirror of run 001's capitals-internal)
    sel_ar = cohens_d_per_token(arith)[:K_FEATURES]
    Xai, yai = features(arith, sel_ar)
    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s_ai = cross_val_predict(pipe, Xai, yai, cv=cv, method="predict_proba")[:, 1]

    # Bootstrap CIs; rng consumption order (in, cross, internal) is load-bearing.
    rng = np.random.default_rng(SEED)
    in_res = auc_with_ci(yte, s_te, rng)
    cr_res = auc_with_ci(yar, s_ar, rng)
    ai_res = auc_with_ci(yai, s_ai, rng)
    print(f"IN-FORMAT(rev) AUC={in_res[0]:.4f} [{in_res[1]:.4f},{in_res[2]:.4f}] n={in_res[3]}")
    print(f"CROSS-FORMAT(rev) AUC={cr_res[0]:.4f} [{cr_res[1]:.4f},{cr_res[2]:.4f}] n={cr_res[3]}")
    print(f"ARITH-INTERNAL AUC={ai_res[0]:.4f} [{ai_res[1]:.4f},{ai_res[2]:.4f}] n={ai_res[3]}")

    # ── eval_points.jsonl + analysis_points.csv ──
    te_set = {id(r) for r in test_recs}
    score_te = {id(r): float(s) for r, s in zip(test_recs, s_te)}
    order_te = {id(r): i for i, r in enumerate(test_recs)}
    score_ar = {id(r): float(s) for r, s in zip(arith, s_ar)}
    score_ai = {id(r): float(s) for r, s in zip(arith, s_ai)}
    order_ar = {id(r): i for i, r in enumerate(arith)}
    with open(out / "eval_points.jsonl", "w") as f, \
         open(out / "analysis_points.csv", "w") as g:
        g.write("statement,dataset,split,correct,eval_order,p_dot,score_rev,score_arint\n")
        for r in caps + arith:
            if r["dataset"] == "capital":
                split = "cap_test" if id(r) in te_set else "cap_train"
                eo = order_te.get(id(r))
                s_rev = score_te.get(id(r))
                s_int = None
            else:
                split = "arithmetic"
                eo = order_ar.get(id(r))
                s_rev = score_ar.get(id(r))
                s_int = score_ai.get(id(r))
            row = {"statement": r["statement"], "dataset": r["dataset"],
                   "split": split, "correct": bool(r["correct"]),
                   "eval_order": eo, "p_dot": p_dot(r),
                   "score_rev": s_rev, "score_arint": s_int}
            f.write(json.dumps(row) + "\n")
            sx = "" if s_rev is None else f"{s_rev:.10f}"
            si = "" if s_int is None else f"{s_int:.10f}"
            eos = "" if eo is None else str(eo)
            stmt = '"' + r["statement"].replace('"', '""') + '"'
            g.write(f"{stmt},{r['dataset']},{split},{int(r['correct'])},{eos},"
                    f"{p_dot(r):.10f},{sx},{si}\n")

    # ── recompute.py -> analysis_summary.txt (single formatting source) ──
    fwd = FORWARD[args.model]
    recompute_src = RECOMPUTE_TEMPLATE.format(
        model=args.model, seed=SEED, k_features=K_FEATURES, n_boot=N_BOOT,
        forward={k: v for k, v in fwd.items() if k != "label"},
        forward_label=fwd["label"])
    expected = [
        ("in-format auc", f"{in_res[0]:.4f}"),
        ("in-format ci", f"{in_res[1]:.4f}-{in_res[2]:.4f}"),
        ("cross-format auc", f"{cr_res[0]:.4f}"),
        ("cross-format ci", f"{cr_res[1]:.4f}-{cr_res[2]:.4f}"),
        ("arith-internal auc", f"{ai_res[0]:.4f}"),
        ("transfer gap", f"{in_res[0] - cr_res[0]:+.4f}"),
    ]
    emit_summary_via_recompute(out, recompute_src, expected)

    # ── figure_main.png + curve.csv : forward (constants) vs reverse (this run) ──
    arms = ["in_format", "cross_format", "internal"]
    arm_labels = ["In-format\n(held-out train format)", "Cross-format",
                  "Internal control\n(5-fold OOF, eval format)"]
    rev = {"in_format": in_res, "cross_format": cr_res, "internal": ai_res}
    x = np.arange(len(arms)); w = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 6.9), dpi=100)
    for off, (label, color, get) in enumerate([
        (f"forward: arithmetic-trained ({fwd['label']})", "#1f77b4",
         lambda a: (fwd[a]["auc"], fwd[a]["lo"], fwd[a]["hi"])),
        ("reverse: capitals-trained (this run)", "#d62728",
         lambda a: (rev[a][0], rev[a][1], rev[a][2])),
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
    ax.set_title(f"Error-awareness transfer is direction-dependent?\n"
                 f"{args.model}: forward vs reverse probe training", fontsize=13)
    ax.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figure_main.png")
    plt.close(fig)

    with open(out / "curve.csv", "w") as f:
        f.write("model,direction,arm,auc,auc_lo,auc_hi,n\n")
        for a in arms:
            f.write(f"{args.model},forward_reference,{a},{fwd[a]['auc']:.6f},"
                    f"{fwd[a]['lo']:.6f},{fwd[a]['hi']:.6f},{fwd[a]['n']}\n")
        for a in arms:
            r = rev[a]
            f.write(f"{args.model},reverse_this_run,{a},{r[0]:.6f},{r[1]:.6f},"
                    f"{r[2]:.6f},{r[3]}\n")

    # ── REPRO_CONTRACT sidecars + sources.json ──
    commit = git_commit(repo, args.git_commit)
    cmd = (f"python3 src/reverse_analyze.py --token_dist {args.token_dist} "
           f"--out_dir {args.out_dir} --model {args.model}")
    src_data = (f"{args.token_dist} (top-50 next-token distributions, "
                f"{args.model}; statements from data/arithmetic.jsonl + "
                f"data/capitals.jsonl, src/make_datasets.py seed 42)")
    analysis_cmd = (f"cd {args.out_dir} && python3 recompute.py | "
                    f"diff - analysis_summary.txt   (must be empty; "
                    f"recompute.py reads only eval_points.jsonl)")
    note = ("Reverse-direction run xfmt-reverse-003: probe trained on capitals, "
            "evaluated on arithmetic. Sidecar written at generation time.")
    write_sidecar(out / "curve.csv.md", "curve.csv", {
        "Generated-By": "src/reverse_analyze.py", "Command": cmd,
        "Git-Commit": commit,
        "Seeds": "42 (stratified 80/20 capitals train/test split; 2000-resample "
                 "percentile bootstrap, numpy default_rng; 5-fold OOF shuffle)",
        "Source-Data": src_data + "; forward_reference rows are constants from "
                       "the published Qwen run / run 001 (see FORWARD in "
                       "src/reverse_analyze.py)",
        "Analysis-Command": "this file is figure_main.png's data; reproduce the "
                            "reverse_this_run rows via " + analysis_cmd,
        "Columns": "model (HF id), direction (forward_reference = constants from "
                   "the arithmetic-trained run; reverse_this_run = computed here), "
                   "arm (in_format = held-out 20% of the training format; "
                   "cross_format = all statements of the other format; internal = "
                   "5-fold OOF control within the evaluation format), auc "
                   "(AUC-ROC, unitless 0-1), auc_lo / auc_hi (bootstrap "
                   "percentile 95% CI bounds), n (evaluation set size, statements)",
    }, note)
    pe_cols = ("statement (probed text, no trailing period), dataset (arithmetic "
               "| capital), split (cap_train | cap_test | arithmetic), correct "
               "(1 = true statement, 0 = false), eval_order (0-based position in "
               "the evaluation array the bootstrap consumed; empty for cap_train "
               "rows, which are never evaluated), p_dot (model probability of "
               "the '.' token at the commitment position, 0-1), score_rev "
               "(capitals-trained probe score, 0-1; empty for cap_train rows), "
               "score_arint (arithmetic-internal 5-fold OOF score, 0-1; "
               "arithmetic rows only)")
    for fname in ["analysis_points.csv", "eval_points.jsonl"]:
        write_sidecar(out / f"{fname}.md", fname, {
            "Generated-By": "src/reverse_analyze.py", "Command": cmd,
            "Git-Commit": commit,
            "Seeds": "42 (stratified 80/20 capitals train/test split; 5-fold OOF "
                     "shuffle; probe training deterministic given the split)",
            "Source-Data": src_data,
            "Analysis-Command": analysis_cmd,
            "Columns": pe_cols,
        }, note)
    write_sources_json(out)
    (out / "RUN_COMPLETE").touch()
    print(f"wrote artifacts -> {out}")


if __name__ == "__main__":
    main()
