#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
pick_longbench.py

Sample N examples from LongBench subsets and save a unified CSV with columns:
  dataset, index_in_dataset, context, input, answers, length

Supports:
- Hugging Face "THUDM/LongBench" via datasets
- Local JSONL directory containing subset files
- Even sampling across subsets (capped by available size)

Dependencies:
  pip install datasets pandas

Examples:
  HF mode:
    python pick_longbench.py --subsets hotpotqa qasper --total 200 --out longbench_200.csv

  Local JSONL mode:
    python pick_longbench.py --data-dir /path/to/jsonl --subsets hotpotqa qasper --total 200 --out out.csv
"""

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

# Try to import datasets lazily (only needed for HF mode)
try:
    from datasets import load_dataset  # type: ignore
    _HAS_DATASETS = True
except Exception:
    _HAS_DATASETS = False


# --------------------------------------------
# Field alias maps (robust across LB variants)
# --------------------------------------------
CONTEXT_ALIASES = [
    "context", "source", "text", "passage", "content", "document", "article",
    "dialogue", "review", "chapter", "transcript"
]
INPUT_ALIASES = [
    "input", "question", "query", "instruction", "prompt", "topic", "title"
]
ANSWERS_ALIASES = [
    "answers", "answer", "target", "summary", "label", "labels", "reference", "output"
]


def first_present(d: Dict[str, Any], keys: List[str]) -> Optional[str]:
    """Return the first key present in dict d from keys list."""
    for k in keys:
        if k in d and d[k] is not None:
            return k
    return None


def to_jsonable_answers(val: Any) -> str:
    """
    Normalize answers to a JSON-serializable string for the CSV.
    - If list/tuple: keep as JSON string
    - If scalar: wrap as single-item list for consistency
    """
    try:
        if isinstance(val, (list, tuple)):
            return json.dumps(list(val), ensure_ascii=False)
        else:
            # Some datasets use a single string; normalize to list[str]
            return json.dumps([val], ensure_ascii=False)
    except Exception:
        # Fallback to string
        return json.dumps([str(val)], ensure_ascii=False)


def word_len(s: str) -> int:
    """Rough length measure (#words) for the chosen context field."""
    return len(str(s).split())


def normalize_row(raw: Dict[str, Any]) -> Tuple[str, str, str]:
    """
    Extract (context, input, answers_json) from a raw example using aliases.
    Missing fields are replaced with empty strings.
    """
    c_key = first_present(raw, CONTEXT_ALIASES)
    i_key = first_present(raw, INPUT_ALIASES)
    a_key = first_present(raw, ANSWERS_ALIASES)

    context = "" if c_key is None else (raw.get(c_key) or "")
    inp = "" if i_key is None else (raw.get(i_key) or "")
    answers = [] if a_key is None else raw.get(a_key)

    return str(context), str(inp), to_jsonable_answers(answers)


def sample_indices(n_total: int, n_want: int, rng: random.Random) -> List[int]:
    """Sample up to n_want unique indices from range(n_total)."""
    n_pick = min(n_total, n_want)
    return rng.sample(range(n_total), n_pick)


def load_subset_hf(name: str, seed: int) -> List[Dict[str, Any]]:
    """Load a LongBench subset from HF test split."""
    if not _HAS_DATASETS:
        raise RuntimeError("The 'datasets' package is required for HF mode. `pip install datasets`")
    # LongBench typically uses test split
    ds = load_dataset("THUDM/LongBench", name=name, split="test")
    # Convert to list of dicts for uniform handling
    return [ds[i] for i in range(len(ds))]


def load_subset_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load a subset from a local JSONL file."""
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                # Skip malformed lines
                continue
    return rows


def even_budget(total: int, k: int) -> List[int]:
    """Split 'total' items across 'k' buckets as evenly as possible."""
    base = total // k
    rem = total % k
    out = [base] * k
    for i in range(rem):
        out[i] += 1
    return out


def main():
    parser = argparse.ArgumentParser(description="Sample contexts from LongBench subsets and save as CSV.")
    parser.add_argument("--subsets", nargs="+", required=True,
                        help="Subset names, e.g., hotpotqa qasper gov_report qmsum multinews")
    parser.add_argument("--total", type=int, default=200, help="Total number of samples across all subsets (default: 200)")
    parser.add_argument("--out", type=str, required=True, help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Optional: path to local JSONL directory (if provided, loads from here instead of HF)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    subsets = args.subsets
    budgets = even_budget(args.total, len(subsets))

    all_rows: List[Dict[str, Any]] = []

    for subset, want in zip(subsets, budgets):
        # Load data
        if args.data_dir:
            # Local mode: expect <subset>.jsonl
            jsonl_path = Path(args.data_dir) / f"{subset}.jsonl"
            if not jsonl_path.exists():
                print(f"[WARN] JSONL not found for subset '{subset}': {jsonl_path} — skipping.")
                continue
            data = load_subset_jsonl(jsonl_path)
        else:
            # HF mode
            try:
                data = load_subset_hf(subset, args.seed)
            except Exception as e:
                print(f"[WARN] Failed to load HF subset '{subset}': {e} — skipping.")
                continue

        if not data:
            print(f"[WARN] Subset '{subset}' is empty — skipping.")
            continue

        # Sample
        idxs = sample_indices(len(data), want, rng)

        # Normalize and append
        for idx in idxs:
            raw = data[idx]
            context, inp, answers_json = normalize_row(raw)
            row = {
                "dataset": subset,
                "index_in_dataset": idx,
                "context": context,
                "input": inp,
                "answers": answers_json,
                "length": word_len(context),
            }
            all_rows.append(row)

    if not all_rows:
        raise SystemExit("No rows collected. Check subset names or data paths.")

    # Save CSV
    df = pd.DataFrame(all_rows,
                      columns=["dataset", "index_in_dataset", "context", "input", "answers", "length"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8")
    print(f"[OK] Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
