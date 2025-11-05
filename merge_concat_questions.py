#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Concatenate duplicate (dataset, index_in_dataset) rows by appending questions.

Behavior
--------
- Groups rows by (dataset, index_in_dataset).
- Uses the first row in each group as the "base".
- For each additional row in the group, appends its questions as the next
  question slots (e.g., 9..16), BUT:
    * If a question text already appears in the base (case/space-insensitive),
      that question (and its associated answers/ratios) is skipped.
- Carries over:
    questionN, answerN, duo_0p75_answerN, duo_0p5_answerN, kvzip_answerN
    duo_0p75_ratio_N, duo_0p5_ratio_N
- Recomputes duo_0p75_ratio_mean and duo_0p5_ratio_mean from the
  available per-question ratios in the merged row.
- Keeps other metadata (context, input, answers, length) from the base row.
- Sorts final rows by descending number of questions.
- Writes a wide CSV with columns up to the maximum number of questions observed.

Usage
-----
python merge_concat_questions.py --in input.csv --out output.csv
"""

import argparse
import math
import re
from typing import List, Dict, Any, Tuple

import pandas as pd
import numpy as np


BASE_Q_PER_ROW = 8
QUESTION_COL_TPL = "question{}"
ANSWER_COL_TPL = "answer{}"
DUO075_ANS_TPL = "duo_0p75_answer{}"
DUO05_ANS_TPL  = "duo_0p5_answer{}"
KVZIP_ANS_TPL  = "kvzip_answer{}"

DUO075_RATIO_MEAN = "duo_0p75_ratio_mean"
DUO05_RATIO_MEAN  = "duo_0p5_ratio_mean"
DUO075_RATIO_TPL  = "duo_0p75_ratio_{}"
DUO05_RATIO_TPL   = "duo_0p5_ratio_{}"

LEADING_FIXED = ["dataset", "index_in_dataset", "context", "input", "answers", "length"]


def _norm_q(s: Any) -> str:
    """Normalize question text for duplicate detection (case/space/punct-insensitive)."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return ""
    s = str(s)
    s = s.lower()
    s = re.sub(r"\s+", " ", s)
    s = s.strip()
    return s


def _get_row_question_count(row: pd.Series, max_slots: int) -> int:
    cnt = 0
    for i in range(1, max_slots + 1):
        q = row.get(QUESTION_COL_TPL.format(i), np.nan)
        if isinstance(q, str) and q.strip():
            cnt += 1
        elif pd.notna(q) and str(q).strip():
            cnt += 1
    return cnt


def _collect_existing_questions(base_row: pd.Series, max_slots: int) -> Tuple[Dict[str, int], int]:
    """Return map of normalized question -> slot index, and last used slot."""
    seen = {}
    last_slot = 0
    for i in range(1, max_slots + 1):
        q = base_row.get(QUESTION_COL_TPL.format(i), None)
        nq = _norm_q(q)
        if nq:
            seen[nq] = i
            last_slot = i
    return seen, last_slot


def _append_from_row(dest: Dict[str, Any],
                     src: pd.Series,
                     start_slot: int,
                     seen_norm_questions: Dict[str, int]) -> int:
    """
    Append non-duplicate questions (and associated answers/ratios) from src into dest,
    starting from start_slot+1. Returns the new last_slot.
    """
    last_slot = start_slot
    for j in range(1, BASE_Q_PER_ROW + 1):
        q_col = QUESTION_COL_TPL.format(j)
        q = src.get(q_col, None)
        nq = _norm_q(q)
        if not nq:
            continue
        if nq in seen_norm_questions:
            continue  # skip duplicate question text

        # Append to next slot
        last_slot += 1
        slot = last_slot

        # Questions & ground-truth answer
        dest[QUESTION_COL_TPL.format(slot)] = q
        dest[ANSWER_COL_TPL.format(slot)]   = src.get(ANSWER_COL_TPL.format(j), None)

        # Per-policy answers
        dest[DUO075_ANS_TPL.format(slot)] = src.get(DUO075_ANS_TPL.format(j), None)
        dest[DUO05_ANS_TPL.format(slot)]  = src.get(DUO05_ANS_TPL.format(j), None)
        dest[KVZIP_ANS_TPL.format(slot)]  = src.get(KVZIP_ANS_TPL.format(j), None)

        # Per-question ratios (carry over by position)
        dest[DUO075_RATIO_TPL.format(slot)] = src.get(DUO075_RATIO_TPL.format(j), None)
        dest[DUO05_RATIO_TPL.format(slot)]  = src.get(DUO05_RATIO_TPL.format(j), None)

        # Mark as seen
        seen_norm_questions[nq] = slot

    return last_slot


def _recompute_ratio_means(row_dict: Dict[str, Any], max_slot: int):
    """Recompute ratio means from available per-question ratios."""
    vals_075 = []
    vals_05 = []
    for i in range(1, max_slot + 1):
        v075 = row_dict.get(DUO075_RATIO_TPL.format(i), None)
        v05  = row_dict.get(DUO05_RATIO_TPL.format(i), None)

        try:
            if v075 is not None and v075 != "" and not (isinstance(v075, float) and math.isnan(v075)):
                vals_075.append(float(v075))
        except Exception:
            pass

        try:
            if v05 is not None and v05 != "" and not (isinstance(v05, float) and math.isnan(v05)):
                vals_05.append(float(v05))
        except Exception:
            pass

    row_dict[DUO075_RATIO_MEAN] = (sum(vals_075) / len(vals_075)) if vals_075 else np.nan
    row_dict[DUO05_RATIO_MEAN]  = (sum(vals_05) / len(vals_05)) if vals_05 else np.nan


def merge_groups(df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge groups with same (dataset, index_in_dataset).
    Returns a new DataFrame with appended questions per group,
    sorted by descending number of questions.
    """
    # Ensure required columns exist
    needed = set(LEADING_FIXED)
    for i in range(1, BASE_Q_PER_ROW + 1):
        needed.update({
            QUESTION_COL_TPL.format(i),
            ANSWER_COL_TPL.format(i),
            DUO075_ANS_TPL.format(i),
            DUO05_ANS_TPL.format(i),
            KVZIP_ANS_TPL.format(i),
            DUO075_RATIO_TPL.format(i),
            DUO05_RATIO_TPL.format(i),
        })
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing expected columns: {missing}")

    merged_rows: List[Dict[str, Any]] = []
    global_max_slot = BASE_Q_PER_ROW  # track for final column layout

    # Group and process
    for (dataset, idx), group in df.groupby(["dataset", "index_in_dataset"], sort=False, dropna=False):
        group_sorted = group.reset_index(drop=True)
        base = group_sorted.iloc[0].copy()

        # Start with a dict containing all columns from base,
        # but we will only keep the ones we design later.
        out: Dict[str, Any] = {}
        for k in df.columns:
            out[k] = base.get(k, None)

        # Build seen map & last slot based on base row's first 8 questions
        seen, last_slot = _collect_existing_questions(base, BASE_Q_PER_ROW)

        # Ensure base's per-question answers/ratios are present in out dict explicitly
        for i in range(1, BASE_Q_PER_ROW + 1):
            for col_tpl in [QUESTION_COL_TPL, ANSWER_COL_TPL,
                            DUO075_ANS_TPL, DUO05_ANS_TPL, KVZIP_ANS_TPL,
                            DUO075_RATIO_TPL, DUO05_RATIO_TPL]:
                col = col_tpl.format(i)
                out[col] = base.get(col, None)

        # Append from the remaining rows in the group
        for r in range(1, len(group_sorted)):
            row = group_sorted.iloc[r]
            last_slot = _append_from_row(out, row, last_slot, seen)

        # Recompute means based on all per-question ratios we now have
        _recompute_ratio_means(out, last_slot)

        # Record num_questions for sorting
        out["_num_questions"] = len([1 for i in range(1, last_slot + 1)
                                     if _norm_q(out.get(QUESTION_COL_TPL.format(i), ""))])

        # Track max slot seen globally
        global_max_slot = max(global_max_slot, last_slot)

        merged_rows.append(out)

    # Build final columns dynamically
    question_block_cols: List[str] = []
    for i in range(1, global_max_slot + 1):
        question_block_cols.extend([
            QUESTION_COL_TPL.format(i),
            ANSWER_COL_TPL.format(i),
            DUO075_ANS_TPL.format(i),
            DUO05_ANS_TPL.format(i),
            KVZIP_ANS_TPL.format(i),
        ])

    ratio_cols = [DUO075_RATIO_MEAN, DUO05_RATIO_MEAN]
    for i in range(1, global_max_slot + 1):
        ratio_cols.append(DUO075_RATIO_TPL.format(i))
        ratio_cols.append(DUO05_RATIO_TPL.format(i))

    final_cols = LEADING_FIXED + question_block_cols + ratio_cols

    # Materialize DataFrame and keep only final columns (fill missing with NaN)
    out_df = pd.DataFrame(merged_rows)

    # Sort by descending number of questions, then by dataset/index for stability
    out_df = out_df.sort_values(by=["_num_questions", "dataset", "index_in_dataset"],
                                ascending=[False, True, True]).reset_index(drop=True)

    # Drop helper column
    if "_num_questions" in out_df.columns:
        out_df = out_df.drop(columns=["_num_questions"])

    # Ensure all final columns exist; if not, add them
    for c in final_cols:
        if c not in out_df.columns:
            out_df[c] = np.nan

    # Reorder columns
    out_df = out_df[final_cols]

    return out_df


def main():
    ap = argparse.ArgumentParser(description="Merge duplicate (dataset, index_in_dataset) rows by appending questions.")
    ap.add_argument("--in", dest="in_csv", required=True, help="Input CSV path")
    ap.add_argument("--out", dest="out_csv", required=True, help="Output CSV path")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)
    merged = merge_groups(df)
    merged.to_csv(args.out_csv, index=False)
    print(f"[OK] Wrote merged CSV with {len(merged)} rows to: {args.out_csv}")


if __name__ == "__main__":
    main()
