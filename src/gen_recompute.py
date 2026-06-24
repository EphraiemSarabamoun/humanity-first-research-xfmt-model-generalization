"""
Generate a run-002 (or any forward-direction rerun) recompute.py by templating
results/real/recompute.py with a different MODEL constant. Everything else in
the verifier (procedure, rng order, summary format, published Qwen constants)
is identical by construction, which is the point: run 002 is the same forward
pipeline as run 001 with only the model swapped, so its verifier must differ
by exactly one line.

Usage:
  python3 src/gen_recompute.py --model mistralai/Mistral-7B-Instruct-v0.3 \
      --out results/run-002/recompute.py
Then, after analyze.py has produced the run dir:
  cd results/run-002 && python3 recompute.py | diff - analysis_summary.txt
"""

import argparse
import re
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "results/real/recompute.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    src = TEMPLATE.read_text(encoding="utf-8")
    new, n = re.subn(r'^MODEL = ".*"$', f'MODEL = "{args.model}"', src,
                     count=1, flags=re.MULTILINE)
    if n != 1:
        raise SystemExit("MODEL constant not found in template recompute.py")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(new, encoding="utf-8")
    print(f"wrote {out} (MODEL = {args.model})")


if __name__ == "__main__":
    main()
