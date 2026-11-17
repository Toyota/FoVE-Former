# Copyright (c) 2024-2026 TOYOTA MOTOR CORPORATION. ALL RIGHTS RESERVED.
# Licensed under CC BY-NC 4.0. See LICENSE and NOTICE in the repository root.

"""Summarize per-pair evaluation CSVs into the table format of the paper.

Prints the mean of each metric per method and mask type, and the number of test pairs
without a valid score (counted as failures, e.g. missing outputs).

Example:
    python evaluation/summarize.py eval_fove-former-geo.csv eval_fove-former-gen.csv
"""

import argparse
import os
import sys
from typing import List, Optional

import pandas as pd

DEFAULT_PAIRS = os.path.join(os.path.dirname(__file__), "splits", "simfoveds_test_pairs.txt")
TABLE_METRICS = ["mPSNR", "cPSNR@0.2", "cSSIM@0.2", "cLPIPS@0.2"]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="CSV files written by evaluation/evaluation.py")
    p.add_argument("--pairs", default=DEFAULT_PAIRS,
                   help="List of expected test pair IDs (used to count failures)")
    p.add_argument("--metrics", nargs="+", default=TABLE_METRICS)
    args = p.parse_args(argv)

    frames = []
    for path in args.csv:
        if not os.path.exists(path):
            print(f"CSV not found: {path}", file=sys.stderr)
            return 1
        frames.append(pd.read_csv(path))
    df = pd.concat(frames, ignore_index=True)
    metrics = [m for m in args.metrics if m in df.columns]
    if not metrics:
        print(f"None of the metrics {args.metrics} are in the CSV files", file=sys.stderr)
        return 1

    expected = None
    if args.pairs and os.path.exists(args.pairs):
        with open(args.pairs) as f:
            expected = len([line for line in f if line.strip()])

    rows = []
    for (method, mask_type), g in df.groupby(["method", "mask_type"]):
        row = {"method": method, "mask_type": mask_type}
        row.update(g[metrics].mean().round(4).to_dict())
        valid = int(g[metrics].notna().all(axis=1).sum())
        row["N"] = valid
        if expected is not None:
            row["failures"] = expected - valid
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
