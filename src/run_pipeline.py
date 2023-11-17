"""CLI entry point: run the identify -> estimate -> refute pipeline.

Usage:
    python -m src.run_pipeline --config configs/default.yaml --data data.csv

Outputs a JSON document on stdout with per-estimator results and the
refutation outcomes. Also writes a small text summary to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys

import pandas as pd

from .pipeline import load_config, run


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="run causal pipeline on a CSV")
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--output", default=None, help="write JSON results here (default stdout)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    df = pd.read_csv(args.data)

    results = run(cfg, df)

    out_text = json.dumps(results, indent=2, default=str)
    if args.output:
        with open(args.output, "w") as f:
            f.write(out_text)
    else:
        print(out_text)

    # human summary on stderr
    print(f"\ntreatment={results['treatment']} outcome={results['outcome']}", file=sys.stderr)
    print(f"confounders={results['confounders']}", file=sys.stderr)
    for name, est in results["estimates"].items():
        e = est.get("estimate")
        m = est.get("method", name)
        print(f"  {m:<14s} ATE = {e}", file=sys.stderr)
    for r in results["refutations"]:
        if "name" in r:
            print(
                f"  refute {r['name']:<22s} "
                f"orig={r.get('original_estimate')} new={r.get('new_estimate')} "
                f"pass={r.get('passes')}",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
