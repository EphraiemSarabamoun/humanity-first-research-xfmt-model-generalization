"""
Smoke test for the follow-up run drivers (no GPU, no real run numbers).

Builds a SYNTHETIC token-distribution cache with a weak planted signal, runs
reverse_analyze.py and hardtask_analyze.py on it end-to-end in a temp dir,
and checks that every REPRO_CONTRACT artifact lands and that each generated
recompute.py reproduces its analysis_summary.txt byte-identically (the
drivers assert value agreement internally; this re-runs the diff from a cold
process for good measure). Also verifies gen_recompute.py against the REAL
run-001 artifacts: templating with the unchanged model id must yield a
verifier whose output still matches results/real/analysis_summary.txt.

Run with an interpreter that has numpy/sklearn/matplotlib:
  <python> tests/smoke_drivers.py
"""

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "src"
ARTIFACTS = ["eval_points.jsonl", "analysis_points.csv", "curve.csv",
             "curve.csv.md", "analysis_points.csv.md", "eval_points.jsonl.md",
             "figure_main.png", "analysis_summary.txt", "recompute.py",
             "sources.json", "RUN_COMPLETE"]


def synth_rows(n, dataset, rng):
    """Rows whose '.' probability weakly tracks correctness (planted signal)."""
    rows = []
    for i in range(n):
        correct = i % 2 == 0
        base = 0.55 if correct else 0.40
        p_dot = min(0.95, max(0.01, rng.gauss(base, 0.12)))
        # token id 13 plays '.'; ids 100..119 are uninformative fillers
        ids = [13] + rng.sample(range(100, 160), 19)
        probs = [p_dot] + [max(1e-4, rng.random() * (1 - p_dot) / 19)
                           for _ in range(19)]
        rows.append({
            "statement": f"synthetic {dataset} statement {i}",
            "correct": correct, "dataset": dataset, "model": "synthetic/model",
            "top_token_ids": ids,
            "top_token_strs": ["."] + [f"tok{j}" for j in ids[1:]],
            "top_probs": probs,
            "top_logprobs": [0.0] * 20,
        })
    return rows


def run(cmd, cwd):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout); print(res.stderr)
        raise SystemExit(f"FAILED: {' '.join(map(str, cmd))}")
    return res.stdout


def check_dir(out):
    missing = [a for a in ARTIFACTS if not (out / a).exists()]
    assert not missing, f"{out}: missing artifacts {missing}"
    diff = subprocess.run([sys.executable, "recompute.py"], cwd=out,
                          capture_output=True, text=True)
    assert diff.stdout == (out / "analysis_summary.txt").read_text(), \
        f"{out}: recompute output != analysis_summary.txt"
    print(f"  ok: {out.name} ({len(ARTIFACTS)} artifacts, recompute diff empty)")


def main():
    rng = random.Random(7)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        cache = td / "token_dist_synth.jsonl"
        with open(cache, "w") as f:
            for r in (synth_rows(80, "arithmetic", rng)
                      + synth_rows(60, "capital", rng)):
                f.write(json.dumps(r) + "\n")
        hard_cache = td / "token_dist_hard_synth.jsonl"
        with open(hard_cache, "w") as f:
            for r in synth_rows(40, "capital_hard", rng):
                f.write(json.dumps(r) + "\n")

        print("reverse_analyze.py on synthetic cache:")
        run([sys.executable, str(SRC / "reverse_analyze.py"),
             "--token_dist", str(cache), "--out_dir", str(td / "rev"),
             "--model", "Qwen/Qwen2.5-7B-Instruct",
             "--git-commit", "smoketest"], cwd=SRC)
        check_dir(td / "rev")

        print("hardtask_analyze.py on synthetic caches:")
        run([sys.executable, str(SRC / "hardtask_analyze.py"),
             "--arith_dist", str(cache), "--hard_dist", str(hard_cache),
             "--out_dir", str(td / "hard"),
             "--model", "meta-llama/Llama-3.1-8B-Instruct",
             "--git-commit", "smoketest"], cwd=SRC)
        check_dir(td / "hard")

        print("gen_recompute.py against REAL run-001 artifacts:")
        gen = td / "real_recompute.py"
        run([sys.executable, str(SRC / "gen_recompute.py"),
             "--model", "meta-llama/Llama-3.1-8B-Instruct",
             "--out", str(gen)], cwd=SRC)
        out = run([sys.executable, str(gen)], cwd=REPO / "results/real")
        real = (REPO / "results/real/analysis_summary.txt").read_text()
        assert out == real, "templated recompute output != run-001 summary"
        print("  ok: templated verifier reproduces run-001 byte-identically")

    print("SMOKE PASS")


if __name__ == "__main__":
    main()
