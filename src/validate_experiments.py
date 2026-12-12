#!/usr/bin/env python3
"""Validate experiment datasets — data-quality gate for CI.

Checks:
- No null wallet_id / treated / outcome
- treated is binary {0,1}
- Unique wallet_id within each dataset
- No infinite / NaN outcome values
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd


def validate(df: pd.DataFrame, kind: str) -> dict:
    """Run data-quality validation. Returns {passed, failed[]}."""
    results = {"total": len(df), "passed": 0, "failed": []}

    required = {"panel": ["wallet_id", "treated", "post", "activity"],
                "uplift": ["wallet_id", "treated", "outcome"]}[kind]

    # Required columns present
    missing = [c for c in required if c not in df.columns]
    if missing:
        results["failed"].append(f"missing columns: {missing}")
        return results
    results["passed"] += 1

    # No nulls in required columns
    nulls = int(df[required].isna().to_numpy().sum())
    if nulls > 0:
        results["failed"].append(f"{nulls} null values in required columns")
    else:
        results["passed"] += 1

    # treated binary
    bad = int((~df["treated"].isin([0, 1])).sum())
    if bad > 0:
        results["failed"].append(f"{bad} rows where treated not in {{0,1}}")
    else:
        results["passed"] += 1

    # Finite outcome/activity
    col = "activity" if kind == "panel" else "outcome"
    non_finite = int((~np.isfinite(df[col].to_numpy())).sum())
    if non_finite > 0:
        results["failed"].append(f"{non_finite} non-finite {col} values")
    else:
        results["passed"] += 1

    # wallet_id unique (uplift is cross-section; panel has 2 periods/wallet)
    if kind == "uplift" and df["wallet_id"].nunique() != len(df):
        results["failed"].append("duplicate wallet_id in uplift dataset")
    else:
        results["passed"] += 1

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate experiment datasets")
    parser.add_argument("--data", required=True, help="Path to CSV")
    parser.add_argument("--kind", required=True, choices=["panel", "uplift"])
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    res = validate(df, args.kind)
    print(f"Rows: {res['total']} | passed: {res['passed']} | failed: {len(res['failed'])}")
    for f in res["failed"]:
        print(f"  - {f}")
    return 1 if res["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
