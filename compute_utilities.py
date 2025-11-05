#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute utility scores with GLOBAL normalization and Duo mean ratios.

Utility per question:
    size        = length * (1 - rate)
    norm_len    = size / MAX_SIZE
    utility     = alpha * ROUGEL - norm_len

GLOBAL MAX_SIZE:
    MAX_SIZE = max_{all rows, all methods} length_row * (1 - rate_method(row))
Duo rates use *_ratio_mean only.

Outputs per row:
  - Per-question utilities for q1..q8:
      alpha{α}_q{q}_{method}
  - Row-average utilities across q1..q8 (convenience):
      alpha{α}_avg_{method}
  Along with: dataset, index_in_dataset, length
"""

import argparse
from typing import Dict, List
import numpy as np
import pandas as pd

METHODS = ["base", "kvzip_0p5", "kvzip_0p7", "duo_0p75", "duo_0p5"]
ALPHAS = [0.1, 1.0, 10.0]
QUESTIONS = list(range(1, 9))

def _duo_rate_from_mean(row: pd.Series, which: str) -> float:
    if which == "duo_0p75":
        val = row.get("duo_0p75_ratio_mean", np.nan); default = 0.75
    elif which == "duo_0p5":
        val = row.get("duo_0p5_ratio_mean", np.nan);  default = 0.50
    else:
        raise ValueError(which)
    if pd.isna(val):
        return default
    try:
        r = float(val)
    except Exception:
        r = default
    return float(np.clip(r, 0.0, 1.0))

def method_rate(row: pd.Series, method: str) -> float:
    if method == "base":       return 0.0
    if method == "kvzip_0p5":  return 0.5
    if method == "kvzip_0p7":  return 0.7
    if method == "duo_0p75":   return _duo_rate_from_mean(row, "duo_0p75")
    if method == "duo_0p5":    return _duo_rate_from_mean(row, "duo_0p5")
    raise ValueError(f"Unknown method: {method}")

def compute_global_max_size(df: pd.DataFrame) -> float:
    max_size = 0.0
    for _, row in df.iterrows():
        try:
            length = float(row.get("length", np.nan))
        except Exception:
            length = np.nan
        if pd.isna(length) or length <= 0:
            continue
        for m in METHODS:
            r = method_rate(row, m)
            size = length * max(0.0, 1.0 - r)
            if size > max_size:
                max_size = size
    return max_size if max_size > 0 else 1.0

def get_rgl(row: pd.Series, method: str, qidx: int) -> float:
    col = f"q{qidx}_{method}"
    val = row.get(col, np.nan)
    try:
        return float(val) if not pd.isna(val) else 0.0
    except Exception:
        return 0.0

def compute_row_utilities_per_question(row: pd.Series, max_size: float) -> Dict[str, float]:
    """
    Return per-question utilities and row-averages:
      alpha{α}_q{q}_{method}  (for q in 1..8, all methods)
      alpha{α}_avg_{method}
    """
    out: Dict[str, float] = {}

    try:
        length = float(row.get("length", np.nan))
    except Exception:
        length = np.nan
    if pd.isna(length) or length < 0:
        length = 0.0

    # precompute normalized length per method (same for all questions because rate doesn't vary by q)
    norm_len = {}
    for m in METHODS:
        r = method_rate(row, m)
        size = length * max(0.0, 1.0 - r)
        norm_len[m] = (size / max_size) if max_size > 0 else 0.0

    # collect per-question utilities to compute averages later
    accum = {a: {m: [] for m in METHODS} for a in ALPHAS}

    for q in QUESTIONS:
        for m in METHODS:
            rgl = get_rgl(row, m, q)
            for a in ALPHAS:
                u = a * rgl - norm_len[m]
                out[f"alpha{a}_q{q}_{m}"] = u
                accum[a][m].append(u)

    # add row-averages across q1..q8
    for a in ALPHAS:
        for m in METHODS:
            vals = accum[a][m]
            out[f"alpha{a}_avg_{m}"] = float(np.mean(vals)) if vals else np.nan

    return out

def main():
    ap = argparse.ArgumentParser(description="Compute per-question utilities (global normalization; Duo mean ratios).")
    ap.add_argument("--csv-files", nargs="+", required=True, help="One or more input CSVs (same schema).")
    ap.add_argument("--out", required=True, help="Output CSV path.")
    args = ap.parse_args()

    # read / concat
    dfs: List[pd.DataFrame] = [pd.read_csv(p) for p in args.csv_files]
    data = pd.concat(dfs, ignore_index=True) if len(dfs) > 1 else dfs[0]

    # sanity checks
    for col in ["dataset", "index_in_dataset", "length"]:
        if col not in data.columns:
            raise ValueError(f"Missing required column: '{col}'")

    # global MAX_SIZE
    max_size = compute_global_max_size(data)

    # compute
    records = []
    for _, row in data.iterrows():
        rec = {
            "dataset": row["dataset"],
            "index_in_dataset": row["index_in_dataset"],
            "length": row["length"],
        }
        rec.update(compute_row_utilities_per_question(row, max_size))
        records.append(rec)

    out_df = pd.DataFrame.from_records(records)

    # define column order
    cols = ["dataset", "index_in_dataset", "length"]
    # per-question utilities in a stable order
    for a in ALPHAS:
        for q in QUESTIONS:
            for m in METHODS:
                cols.append(f"alpha{a}_q{q}_{m}")
    # row-averages at the end
    for a in ALPHAS:
        for m in METHODS:
            cols.append(f"alpha{a}_avg_{m}")

    # keep only existing (robustness)
    cols = [c for c in cols if c in out_df.columns]
    out_df = out_df[cols]

    out_df.to_csv(args.out, index=False)
    print(f"MAX_SIZE (global) = {max_size:.6f}")
    print(f"Wrote {len(out_df)} rows to {args.out}")

if __name__ == "__main__":
    main()
