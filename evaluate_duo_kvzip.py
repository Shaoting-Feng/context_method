#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Per-question evaluation for duo_0p75 / duo_0p5 / kvzip using mixed metrics:
- Q1,2,3,8: ROUGE-L
- Q4,5: F1
- Q6: accuracy (CWE)
- Q7: accuracy (FWE)
Skips datasets: dureader, vcsum, multifieldqa_zh

Changes vs original:
- Input now provides specific Duo rates (duo_0p75, duo_0p5) and kvzip, each with answer{i}.
- Copies ratio columns and length column to output when present.
"""

import argparse
import math
import re
import pandas as pd

# ---------------------------
# Text helpers
# ---------------------------
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)

def _normalize_text(s: str) -> str:
    if s is None:
        return ""
    s = str(s).lower()
    s = _PUNCT_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()

def _tokens(s: str):
    return _normalize_text(s).split()

def _extract_word_list(s: str):
    if s is None:
        return []
    parts = []
    for chunk in str(s).split(","):
        chunk = _normalize_text(chunk)
        parts.extend(chunk.split())
    seen, result = set(), []
    for w in parts:
        if w and w not in seen:
            seen.add(w)
            result.append(w)
    return result

# ---------------------------
# Metrics
# ---------------------------
def _lcs(a, b):
    n, m = len(a), len(b)
    dp = [0]*(m+1)
    for i in range(1, n+1):
        prev = 0
        for j in range(1, m+1):
            temp = dp[j]
            if a[i-1] == b[j-1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j-1])
            prev = temp
    return dp[m]

def rouge_l_f1(pred, ref):
    ref_toks, pred_toks = _tokens(ref), _tokens(pred)
    if not ref_toks or not pred_toks:
        return 0.0
    l = _lcs(ref_toks, pred_toks)
    if l == 0:
        return 0.0
    p, r = l/len(pred_toks), l/len(ref_toks)
    return 2*p*r/(p+r) if (p+r) > 0 else 0.0

def f1_overlap(pred, ref):
    ref_toks, pred_toks = _tokens(ref), _tokens(pred)
    if not ref_toks and not pred_toks:
        return 1.0
    if not ref_toks or not pred_toks:
        return 0.0
    ref_counts, pred_counts = {}, {}
    for t in ref_toks:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    for t in pred_toks:
        pred_counts[t] = pred_counts.get(t, 0) + 1
    overlap = sum(min(ref_counts.get(t,0), c) for t,c in pred_counts.items())
    if overlap == 0:
        return 0.0
    p, r = overlap/len(pred_toks), overlap/len(ref_toks)
    return 2*p*r/(p+r) if (p+r)>0 else 0.0

def list_recall_accuracy(pred, ref):
    ref_set = set(_extract_word_list(ref))
    pred_set = set(_extract_word_list(pred))
    if not ref_set:
        return 1.0
    return len(ref_set & pred_set) / len(ref_set)

# ---------------------------
# Evaluation
# ---------------------------
def metric_for_q(q):
    if q in (1,2,3,8):
        return rouge_l_f1
    elif q in (4,5):
        return f1_overlap
    elif q in (6,7):
        return list_recall_accuracy
    return rouge_l_f1

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input CSV path")
    ap.add_argument("--output", default="output.csv", help="Output CSV path")
    args = ap.parse_args()

    df = pd.read_csv(args.input)

    # Filter unwanted datasets
    skip_datasets = {"dureader", "vcsum", "multifieldqa_zh"}
    before = len(df)
    if "dataset" in df.columns:
        df = df[~df["dataset"].isin(skip_datasets)]
    print(f"Filtered out {before - len(df)} rows from {before} (datasets: {', '.join(skip_datasets)})")

    methods = ["duo_0p75", "duo_0p5", "kvzip"]

    # Detect ratio columns to pass through
    ratio_cols = []
    for rate in ("duo_0p75", "duo_0p5"):
        mean_col = f"{rate}_ratio_mean"
        if mean_col in df.columns:
            ratio_cols.append(mean_col)
        for q in range(1, 9):
            c = f"{rate}_ratio_{q}"
            if c in df.columns:
                ratio_cols.append(c)

    results = []

    for _, row in df.iterrows():
        row_out = {
            "dataset": row.get("dataset", ""),
            "index_in_dataset": row.get("index_in_dataset", ""),
        }

        # Add length column if available
        if "length" in df.columns:
            try:
                row_out["length"] = float(row.get("length", 0))
            except Exception:
                row_out["length"] = 0.0

        # Copy ratio columns if present
        for c in ratio_cols:
            row_out[c] = row.get(c, "")

        # Evaluate Q1..Q8 for each method
        for q in range(1, 9):
            gt = str(row.get(f"answer{q}", "") or "")
            metric_fn = metric_for_q(q)
            for m in methods:
                pred = str(row.get(f"{m}_answer{q}", "") or "")
                try:
                    score = metric_fn(pred, gt)
                except Exception:
                    score = 0.0
                if not (isinstance(score, float) and math.isfinite(score)):
                    score = 0.0
                row_out[f"q{q}_{m}"] = score

        results.append(row_out)

    out_df = pd.DataFrame(results)

    # Reorder columns: IDs, length, ratios, then scores
    id_cols = ["dataset", "index_in_dataset"]
    all_ratio_cols = [c for c in ratio_cols if c in out_df.columns]
    score_cols = [c for c in out_df.columns if c.startswith("q") and any(c.endswith(m) for m in methods)]
    ordered_cols = [c for c in id_cols if c in out_df.columns]
    if "length" in out_df.columns:
        ordered_cols.append("length")
    ordered_cols += all_ratio_cols + score_cols

    remainder = [c for c in out_df.columns if c not in ordered_cols]
    out_df = out_df[ordered_cols + remainder]

    out_df.to_csv(args.output, index=False)
    print(f"Saved per-question scores to {args.output} (remaining {len(out_df)} rows)")

if __name__ == "__main__":
    main()
