#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge two evaluation CSVs by row position (line number), not by keys.

Inputs:
  CSV1 (score.csv):
    dataset,index_in_dataset,
    q1_base,q1_duo,q1_kvzip, ..., q8_base,q8_duo,q8_kvzip

  CSV2 (score_2.csv):
    dataset,index_in_dataset,length,
    duo_0p75_ratio_mean,duo_0p75_ratio_1..8,
    duo_0p5_ratio_mean,duo_0p5_ratio_1..8,
    q1_duo_0p75,q1_duo_0p5,q1_kvzip, ..., q8_duo_0p75,q8_duo_0p5,q8_kvzip

Output columns (exact order):
  dataset,index_in_dataset,length,
  for x in 1..8:
    q{x}_base,
    q{x}_kvzip_0p5   (from CSV1 q{x}_kvzip),
    q{x}_kvzip_0p7   (from CSV2 q{x}_kvzip),
    q{x}_duo_0p75    (from CSV2),
    q{x}_duo_0p5     (from CSV2),
  duo_0p75_ratio_mean, duo_0p75_ratio_1..8,
  duo_0p5_ratio_mean,  duo_0p5_ratio_1..8
"""

import argparse
import sys
import pandas as pd

Q_IDS = [f"q{i}" for i in range(1, 9)]

RATIO_COLS = (
    ["duo_0p75_ratio_mean"]
    + [f"duo_0p75_ratio_{i}" for i in range(1, 9)]
    + ["duo_0p5_ratio_mean"]
    + [f"duo_0p5_ratio_{i}" for i in range(1, 9)]
)

def require_columns(df: pd.DataFrame, cols: list, name: str):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")

def parse_args():
    ap = argparse.ArgumentParser(description="Merge two evaluation CSVs by row number.")
    ap.add_argument("--csv1", required=True, help="Path to first CSV (base/duo/kvzip at 0.5).")
    ap.add_argument("--csv2", required=True, help="Path to second CSV (length, ratios, duo_0p75/0p5, kvzip_0p7).")
    ap.add_argument("--out", required=True, help="Path to write combined CSV.")
    return ap.parse_args()

def main():
    args = parse_args()

    try:
        df1 = pd.read_csv(args.csv1)
        df2 = pd.read_csv(args.csv2)

        # Print row counts
        print(f"csv1 rows: {len(df1)}")
        print(f"csv2 rows: {len(df2)}")

        # If lengths differ, truncate to shortest and notify
        n = min(len(df1), len(df2))
        if len(df1) != len(df2):
            print(f"Note: lengths differ, truncating both to {n} rows.", file=sys.stderr)

        df1 = df1.iloc[:n].reset_index(drop=True)
        df2 = df2.iloc[:n].reset_index(drop=True)

        # Validate required columns
        need_df1 = []
        for q in Q_IDS:
            need_df1 += [f"{q}_base", f"{q}_kvzip"]  # qx_kvzip -> qx_kvzip_0p5
        require_columns(df1, need_df1, "First CSV")

        need_df2 = ["length"] + RATIO_COLS
        for q in Q_IDS:
            need_df2 += [f"{q}_duo_0p75", f"{q}_duo_0p5", f"{q}_kvzip"]  # qx_kvzip -> qx_kvzip_0p7
        require_columns(df2, need_df2, "Second CSV")

        # dataset/index_in_dataset: prefer from CSV2 (aligned with length). Fall back to CSV1 if missing.
        if "dataset" in df2.columns:
            dataset_col = df2["dataset"]
        elif "dataset" in df1.columns:
            dataset_col = df1["dataset"]
        else:
            raise ValueError("Neither CSV contains 'dataset' column.")

        if "index_in_dataset" in df2.columns:
            index_col = df2["index_in_dataset"]
        elif "index_in_dataset" in df1.columns:
            index_col = df1["index_in_dataset"]
        else:
            raise ValueError("Neither CSV contains 'index_in_dataset' column.")

        # Build output DataFrame
        out_cols = {
            "dataset": dataset_col,
            "index_in_dataset": index_col,
            "length": df2["length"],
        }

        # Scores
        for q in Q_IDS:
            out_cols[f"{q}_base"] = df1[f"{q}_base"]
            out_cols[f"{q}_kvzip_0p5"] = df1[f"{q}_kvzip"]      # from CSV1
            out_cols[f"{q}_kvzip_0p7"] = df2[f"{q}_kvzip"]      # from CSV2
            out_cols[f"{q}_duo_0p75"] = df2[f"{q}_duo_0p75"]
            out_cols[f"{q}_duo_0p5"]  = df2[f"{q}_duo_0p5"]

        # Ratios
        for c in RATIO_COLS:
            out_cols[c] = df2[c]

        out = pd.DataFrame(out_cols)

        # Enforce final column order
        final_cols = ["dataset", "index_in_dataset", "length"]
        for q in Q_IDS:
            final_cols += [
                f"{q}_base",
                f"{q}_kvzip_0p5",
                f"{q}_kvzip_0p7",
                f"{q}_duo_0p75",
                f"{q}_duo_0p5",
            ]
        final_cols += RATIO_COLS

        out = out[final_cols]

        out.to_csv(args.out, index=False)
        print(f"Wrote {len(out)} rows to {args.out}")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
