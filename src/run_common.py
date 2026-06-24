"""
Shared plumbing for the follow-up run drivers (reverse_analyze.py,
hardtask_analyze.py). Statistical core functions are imported from analyze.py
by the drivers themselves; this module only handles the REPRO_CONTRACT
artifact mechanics so every run dir ships the same provenance surface:

  - sidecar writing (<name>.md with the seven required fields),
  - sources.json (metric-to-file map + per_example declaration),
  - generating each run's standalone recompute.py from a template and then
    USING IT to produce analysis_summary.txt, so the summary and the
    recompute output are identical by construction (single formatting
    implementation). The driver still asserts that the recompute-printed
    headline numbers match its own in-memory computation at printed
    precision, which is what catches a driver that wrote eval_points wrong.
"""

import re
import subprocess
import sys
from pathlib import Path

SIDECAR_FIELDS = ["Generated-By", "Command", "Git-Commit", "Seeds",
                  "Source-Data", "Analysis-Command", "Columns"]


def git_commit(repo_dir, override=None):
    if override:
        return override
    try:
        return subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True
                              ).stdout.strip()
    except Exception:
        return "UNKNOWN (repo had no git HEAD at run time; pass --git-commit)"


def write_sidecar(path, title, fields, note=""):
    """fields: dict with exactly the SIDECAR_FIELDS keys, all non-empty."""
    missing = [k for k in SIDECAR_FIELDS if not str(fields.get(k, "")).strip()]
    if missing:
        raise ValueError(f"sidecar {path}: empty required fields {missing}")
    lines = [f"# {title} — sidecar (REPRO_CONTRACT)", ""]
    for k in SIDECAR_FIELDS:
        lines.append(f"{k}: {fields[k]}")
    if note:
        lines.append("")
        lines.append(note)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sources_json(out_dir):
    (Path(out_dir) / "sources.json").write_text(
        '{\n'
        '  "metrics": {\n'
        '    "*AUC*": {"csv": "curve.csv"},\n'
        '    "*": {"csv": "analysis_points.csv"}\n'
        '  },\n'
        '  "per_example": ["analysis_points.csv", "eval_points.jsonl"]\n'
        '}\n', encoding="utf-8")


def emit_summary_via_recompute(out_dir, recompute_source, expected):
    """Write recompute.py, run it, write its stdout as analysis_summary.txt,
    and assert every expected '{value:.4f}' string appears in the output.

    expected: list of (label, formatted_string) pairs the driver computed
    in memory, e.g. ("in-format auc", "0.9922").
    """
    out = Path(out_dir)
    (out / "recompute.py").write_text(recompute_source, encoding="utf-8")
    res = subprocess.run([sys.executable, "recompute.py"], cwd=out,
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"recompute.py failed:\n{res.stderr}")
    summary = res.stdout
    for label, frag in expected:
        if frag not in summary:
            raise AssertionError(
                f"recompute output disagrees with driver: {label}={frag} "
                f"not found in summary")
    (out / "analysis_summary.txt").write_text(summary, encoding="utf-8")
    # The gate's own check: recompute | diff - analysis_summary.txt is empty
    # by construction here, but run the diff anyway as a belt-and-braces.
    res2 = subprocess.run([sys.executable, "recompute.py"], cwd=out,
                          capture_output=True, text=True)
    if res2.stdout != summary:
        raise AssertionError("recompute.py is not deterministic across calls")
    return summary


def parse_auc_line(summary, section):
    """Return (auc, lo, hi, n) parsed from the 'AUC-ROC = ...' line under
    '## <section>' in a summary string. Used by smoke tests."""
    m = re.search(rf"## {re.escape(section)}.*?=\s*([0-9.]+)\s*\(95% CI "
                  rf"([0-9.]+)-([0-9.]+), n=(\d+)\)", summary, re.DOTALL)
    if not m:
        raise ValueError(f"section {section} not found")
    return float(m[1]), float(m[2]), float(m[3]), int(m[4])
