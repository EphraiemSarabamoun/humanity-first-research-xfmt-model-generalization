"""
Cross-format transfer analysis for token-level error awareness, model-generalization
replication (Llama-3.1-8B-Instruct). Pipeline is the published cross-format study's
analyze.py with three additions and zero changes to the statistical procedure:

  a) per-example outputs land in eval_points.jsonl + analysis_points.csv so every
     headline number is recomputable from raw outputs (see recompute.py);
  b) figure_main.png is the direct Qwen-vs-Llama comparison (AUC bars with 95% CI),
     with the published Qwen numbers carried as constants below;
  c) analysis_summary.txt keeps the exact section shape of the published study
     (the metric parser reads it) with a comparison section appended at the end.

Procedure (unchanged from the published study):
  1. Load token_dist.jsonl; split by dataset (arithmetic, capital).
  2. Arithmetic -> stratified 80/20 train/test split (SEED=42).
  3. Feature selection on the ARITHMETIC TRAIN split only: Cohen's d between
     true and false for each vocab token's probability; take top-k (k=50) by |d|.
  4. Features = raw probability of each selected token (0 if absent from a record's
     top-k). StandardScaler fit on train; LogisticRegression fit on arithmetic train.
  5. Evaluate AUC-ROC with bootstrap 95% CIs (2000 resamples, same as published):
        IN-FORMAT    = held-out arithmetic test (20%)
        CROSS-FORMAT = all capitals
        plus the capitals-internal 5-fold OOF control.

All numbers in the paper must be read back from analysis_summary.txt / curve.csv.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

SEED = 42
K_FEATURES = 50
N_BOOT = 2000

# Published Qwen2.5-7B-Instruct numbers, read from
# cross-format-error-awareness/results/real/analysis_summary.txt (2026-06-08 run).
QWEN_PUBLISHED = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "in_format": {"auc": 0.9683, "lo": 0.9352, "hi": 0.9928, "n": 120},
    "cross_format": {"auc": 0.6490, "lo": 0.5834, "hi": 0.7075, "n": 300},
    "capitals_internal": {"auc": 0.9905, "lo": 0.9796, "hi": 0.9980, "n": 300},
}


def load(path):
    by_ds = defaultdict(list)
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                by_ds[r["dataset"]].append(r)
    return by_ds


def cohens_d_per_token(records):
    """|Cohen's d| of each token's probability, correct vs incorrect. Ranked desc."""
    n_c = sum(1 for r in records if r["correct"])
    n_i = len(records) - n_c
    if n_c < 2 or n_i < 2:
        return []
    stats = defaultdict(lambda: {"sc": 0.0, "qc": 0.0, "si": 0.0, "qi": 0.0})
    for r in records:
        c = r["correct"]
        for tid, p in zip(r["top_token_ids"], r["top_probs"]):
            s = stats[tid]
            if c:
                s["sc"] += p; s["qc"] += p * p
            else:
                s["si"] += p; s["qi"] += p * p
    out = []
    for tid, s in stats.items():
        mc, mi = s["sc"] / n_c, s["si"] / n_i
        vc = max(0.0, s["qc"] / n_c - mc * mc) * (n_c / (n_c - 1))
        vi = max(0.0, s["qi"] / n_i - mi * mi) * (n_i / (n_i - 1))
        pooled = np.sqrt(((n_c - 1) * vc + (n_i - 1) * vi) / (n_c + n_i - 2))
        d = (mc - mi) / pooled if pooled > 0 else 0.0
        out.append((tid, abs(d)))
    out.sort(key=lambda x: x[1], reverse=True)
    return [tid for tid, _ in out]


def features(records, sel_ids):
    col = {tid: i for i, tid in enumerate(sel_ids)}
    X = np.zeros((len(records), len(sel_ids)), dtype=np.float32)
    y = np.zeros(len(records), dtype=np.int32)
    for i, r in enumerate(records):
        y[i] = 1 if r["correct"] else 0          # 1 = correct, 0 = incorrect
        for tid, p in zip(r["top_token_ids"], r["top_probs"]):
            j = col.get(tid)
            if j is not None:
                X[i, j] = p
    return X, y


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


def p_dot(r):
    """Commit probability: summed prob of top-k tokens whose stripped string is '.'."""
    return float(sum(p for s, p in zip(r["top_token_strs"], r["top_probs"])
                     if s.strip() == "."))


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
    """Exact analysis_summary.txt content. recompute.py duplicates this function;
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
    ap.add_argument("--token_dist", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    by_ds = load(args.token_dist)
    arith, caps = by_ds["arithmetic"], by_ds["capital"]
    print(f"arithmetic={len(arith)}  capital={len(caps)}")

    # 80/20 stratified split on arithmetic
    y_all = np.array([1 if r["correct"] else 0 for r in arith])
    idx = np.arange(len(arith))
    tr_idx, te_idx = train_test_split(idx, test_size=0.20, random_state=SEED, stratify=y_all)
    train_recs = [arith[i] for i in tr_idx]
    test_recs = [arith[i] for i in te_idx]

    # Feature selection on TRAIN only
    sel = cohens_d_per_token(train_recs)[:K_FEATURES]
    print(f"selected {len(sel)} features by |Cohen's d| on arithmetic train (n={len(train_recs)})")

    Xtr, ytr = features(train_recs, sel)
    Xte, yte = features(test_recs, sel)
    Xcap, ycap = features(caps, sel)

    scaler = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0)
    clf.fit(scaler.transform(Xtr), ytr)

    s_te = clf.predict_proba(scaler.transform(Xte))[:, 1]
    s_cap = clf.predict_proba(scaler.transform(Xcap))[:, 1]

    # capitals-internal OOF scores (control: does capitals carry ANY learnable signal)
    sel_cap = cohens_d_per_token(caps)[:K_FEATURES]
    Xci, yci = features(caps, sel_cap)
    pipe = Pipeline([("sc", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, solver="lbfgs", C=1.0))])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    s_ci = cross_val_predict(pipe, Xci, yci, cv=cv, method="predict_proba")[:, 1]

    # Bootstrap CIs. The rng consumption ORDER here (in-format, cross-format,
    # capitals-internal) is load-bearing: recompute.py replays the same order with
    # the same seed to reproduce these CIs exactly.
    rng = np.random.default_rng(SEED)
    in_res = auc_with_ci(yte, s_te, rng)
    cr_res = auc_with_ci(ycap, s_cap, rng)
    ci_res = auc_with_ci(yci, s_ci, rng)
    in_auc, in_lo, in_hi, in_n = in_res
    cr_auc, cr_lo, cr_hi, cr_n = cr_res
    delta, vtext = verdict(in_auc, cr_auc, cr_lo, cr_hi)

    # P('.') diagnostics over ALL arithmetic and ALL capitals
    pd_ar_c = float(np.mean([p_dot(r) for r in arith if r["correct"]]))
    pd_ar_i = float(np.mean([p_dot(r) for r in arith if not r["correct"]]))
    pd_cap_c = float(np.mean([p_dot(r) for r in caps if r["correct"]]))
    pd_cap_i = float(np.mean([p_dot(r) for r in caps if not r["correct"]]))
    pdots = (pd_ar_c, pd_ar_i, pd_cap_c, pd_cap_i)

    print(f"IN-FORMAT  AUC={in_auc:.4f} [{in_lo:.4f},{in_hi:.4f}] n={in_n}")
    print(f"CROSS-FORMAT AUC={cr_auc:.4f} [{cr_lo:.4f},{cr_hi:.4f}] n={cr_n}")
    print(f"CAPITALS-INTERNAL AUC={ci_res[0]:.4f} [{ci_res[1]:.4f},{ci_res[2]:.4f}] n={ci_res[3]}")
    print(f"delta={delta:.4f}")
    print(vtext)

    # ── eval_points.jsonl : one row per statement, every raw quantity any headline
    #    number needs. recompute.py reads ONLY this file. ──
    # eval_order pins each row's position in the score array its arm used, because
    # bootstrap resampling is order-sensitive: recompute.py rebuilds the exact
    # arrays from this field before replaying the rng.
    te_set = {id(r) for r in test_recs}
    score_te = {id(r): float(s) for r, s in zip(test_recs, s_te)}
    order_te = {id(r): i for i, r in enumerate(test_recs)}
    score_cap = {id(r): float(s) for r, s in zip(caps, s_cap)}
    score_ci = {id(r): float(s) for r, s in zip(caps, s_ci)}
    order_cap = {id(r): i for i, r in enumerate(caps)}
    with open(out / "eval_points.jsonl", "w") as f, \
         open(out / "analysis_points.csv", "w") as g:
        g.write("statement,dataset,split,correct,eval_order,p_dot,score_xfmt,score_capint\n")
        for r in arith + caps:
            if r["dataset"] == "arithmetic":
                split = "arith_test" if id(r) in te_set else "arith_train"
            else:
                split = "capitals"
            row = {
                "statement": r["statement"],
                "dataset": r["dataset"],
                "split": split,
                "correct": bool(r["correct"]),
                "eval_order": order_te.get(id(r)) if split == "arith_test"
                              else order_cap.get(id(r)),
                "p_dot": p_dot(r),
                "score_xfmt": score_te.get(id(r)) if split == "arith_test"
                              else score_cap.get(id(r)),
                "score_capint": score_ci.get(id(r)),
            }
            f.write(json.dumps(row) + "\n")
            sx = "" if row["score_xfmt"] is None else f"{row['score_xfmt']:.10f}"
            sc = "" if row["score_capint"] is None else f"{row['score_capint']:.10f}"
            eo = "" if row["eval_order"] is None else str(row["eval_order"])
            stmt = '"' + row["statement"].replace('"', '""') + '"'
            g.write(f"{stmt},{row['dataset']},{split},{int(row['correct'])},{eo},"
                    f"{row['p_dot']:.10f},{sx},{sc}\n")

    # ── figure_main.png : direct Qwen-vs-Llama AUC comparison with 95% CI bars ──
    arms = ["in_format", "cross_format", "capitals_internal"]
    arm_labels = ["In-format\n(held-out arithmetic)", "Cross-format\n(capitals)",
                  "Capitals-internal\n(control)"]
    llama_res = {"in_format": in_res, "cross_format": cr_res, "capitals_internal": ci_res}
    q = QWEN_PUBLISHED
    x = np.arange(len(arms)); w = 0.36
    fig, ax = plt.subplots(figsize=(10.8, 6.9), dpi=100)
    for off, (label, color, get) in enumerate([
        (f"{q['model']} (published)", "#1f77b4", lambda a: (q[a]["auc"], q[a]["lo"], q[a]["hi"])),
        (f"{args.model} (this run)", "#d62728",
         lambda a: (llama_res[a][0], llama_res[a][1], llama_res[a][2])),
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
    ax.set_title("Token-level error-awareness transfer: is format-specificity model-general?\n"
                 "Probe trained on arithmetic, tested in-format and on capital-city facts",
                 fontsize=13)
    ax.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "figure_main.png")
    plt.close(fig)

    # ── curve.csv : the figure's data ──
    with open(out / "curve.csv", "w") as f:
        f.write("model,source,arm,auc,auc_lo,auc_hi,n\n")
        for a in arms:
            f.write(f"{q['model']},published,{a},{q[a]['auc']:.6f},"
                    f"{q[a]['lo']:.6f},{q[a]['hi']:.6f},{q[a]['n']}\n")
        for a in arms:
            r = llama_res[a]
            f.write(f"{args.model},this_run,{a},{r[0]:.6f},{r[1]:.6f},{r[2]:.6f},{r[3]}\n")

    # ── analysis_summary.txt (exact published shape + appended comparison) ──
    summary = build_summary(args.model, in_res, cr_res, ci_res, pdots, delta, vtext)
    (out / "analysis_summary.txt").write_text(summary)

    print("wrote eval_points.jsonl, analysis_points.csv, figure_main.png, curve.csv, "
          "analysis_summary.txt")


if __name__ == "__main__":
    main()
