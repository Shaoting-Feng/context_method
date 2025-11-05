#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Batch violin plots of relative score difference:

Y = (qX_duo - qX_kvzip) / qX_kvzip    # keep sign, denom is the subtrahend (kvzip)
X = each context (dataset#index)
Each violin aggregates q1..qN for that context.

Features:
- Style like the reference:
  * --style quartiles : draw dashed lines at 25/50/75% inside each violin
  * --style box       : overlay a narrow boxplot on top of each violin
- Batch output: one figure per N contexts (default 10)

Input CSV columns:
dataset,index_in_dataset,
q1_base,q1_duo,q1_kvzip, ..., q8_base,q8_duo,q8_kvzip
"""

import argparse
import math
import os
from typing import List, Dict, Tuple

import pandas as pd
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(description="Batched violin plots of (duo - kvzip)/kvzip per context.")
    p.add_argument("--csv", required=True, help="Input CSV.")
    p.add_argument("--outdir", default="violin_out", help="Directory to save figures.")
    p.add_argument("--prefix", default="violin", help="Output filename prefix.")
    p.add_argument("--questions", type=int, default=8, help="Number of questions q1..qN.")
    p.add_argument("--batch-size", type=int, default=10, help="Contexts per figure.")
    p.add_argument("--dpi", type=int, default=200, help="Figure DPI.")
    p.add_argument("--height", type=float, default=8.0, help="Figure height (inches).")
    p.add_argument("--width-per-context", type=float, default=0.9,
                   help="Width scale per context to auto-size figure width. Final width = max(12, width_per_context*batch_size).")
    p.add_argument("--epsilon", type=float, default=1e-8, help="Small value to avoid division by zero.")
    p.add_argument("--style", choices=["quartiles", "box"], default="quartiles",
                   help="Inner markings style (quartiles or box).")
    p.add_argument("--rotate-xticks", type=int, default=90, help="X tick rotation.")
    return p.parse_args()


def find_columns(df: pd.DataFrame, Q: int) -> Dict[str, List[str]]:
    duo, kvzip = [], []
    for i in range(1, Q + 1):
        d_col = f"q{i}_duo"
        k_col = f"q{i}_kvzip"
        for col in (d_col, k_col):
            if col not in df.columns:
                raise ValueError(f"Missing column: {col}")
        duo.append(d_col)
        kvzip.append(k_col)
    for c in ("dataset", "index_in_dataset"):
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    return {"duo": duo, "kvzip": kvzip}


def compute_ratios_row(row: pd.Series, cols: Dict[str, List[str]], eps: float) -> List[float]:
    vals = []
    for d_col, k_col in zip(cols["duo"], cols["kvzip"]):
        v_duo = float(row[d_col])
        v_kvz = float(row[k_col])
        denom = v_kvz if abs(v_kvz) > eps else eps
        vals.append((v_duo - v_kvz) / denom)  # keep sign
    # drop NaN/Inf just in case
    vals = [v for v in vals if not math.isnan(v) and not math.isinf(v)]
    return vals


def batch(iterable, n):
    for i in range(0, len(iterable), n):
        yield i, iterable[i:i + n]


def draw_quartile_lines(ax, data: List[List[float]], line_len=0.6):
    """
    Draw dashed lines at Q1, median, Q3 for each violin.
    line_len: length in x units (span centered at each x position).
    """
    import numpy as np
    centers = range(1, len(data) + 1)
    half = line_len / 2.0
    for x, vals in zip(centers, data):
        if len(vals) == 0:
            continue
        q1, med, q3 = np.percentile(vals, [25, 50, 75])
        for y in (q1, med, q3):
            ax.hlines(y, x - half, x + half, linestyles="dashed")


def overlay_boxplot(ax, data: List[List[float]]):
    """
    Overlay a narrow boxplot at the same x positions as violins.
    """
    ax.boxplot(
        data,
        positions=list(range(1, len(data) + 1)),
        widths=0.15,
        manage_ticks=False,
        showfliers=False,
    )


def make_fig(df_slice: pd.DataFrame,
             cols: Dict[str, List[str]],
             out_path: str,
             args: argparse.Namespace):
    # Labels and data
    labels: List[str] = []
    dist: List[List[float]] = []
    for _, row in df_slice.iterrows():
        label = f"{row['dataset']}#{row['index_in_dataset']}"
        labels.append(label)
        dist.append(compute_ratios_row(row, cols, args.epsilon))

    # Auto width
    width = max(12.0, args.width_per_context * len(labels))
    fig, ax = plt.subplots(figsize=(width, args.height))

    parts = ax.violinplot(
        dataset=dist,
        showmeans=False,   # we'll show medians via quartiles/box
        showextrema=True,  # keep extrema whiskers
        showmedians=False,
    )

    # Inner style
    if args.style == "quartiles":
        draw_quartile_lines(ax, dist, line_len=0.6)
    else:
        overlay_boxplot(ax, dist)

    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=args.rotate_xticks)
    ax.set_xlabel("Context (dataset#index)")
    ax.set_ylabel("(duo - kvzip) / kvzip")
    ax.set_title("Relative Score Difference per Context (batched)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    df = pd.read_csv(args.csv)
    cols = find_columns(df, args.questions)

    # Build (label, row) list to preserve order
    rows = [row for _, row in df.iterrows()]

    total = len(rows)
    digits = max(3, len(str(total)))  # for nice zero-padded filenames

    for start_idx, chunk in batch(rows, args.batch_size):
        end_idx = min(start_idx + args.batch_size, total)
        df_chunk = pd.DataFrame(chunk)

        fname = f"{args.prefix}_{start_idx+1:0{digits}d}-{end_idx:0{digits}d}.png"
        out_path = os.path.join(args.outdir, fname)
        make_fig(df_chunk, cols, out_path, args)

        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
