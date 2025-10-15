#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate 8 QA items per CSV row using OpenAI Chat Completions API,
and append columns question1..answer8 to the CSV.

Required input columns:
  dataset,index_in_dataset,context,input,answers,length

Usage:
  pip install --upgrade openai pandas python-dotenv
  export OPENAI_API_KEY=sk-...
  python generate_qa_pairs_chat.py --in input.csv --out enriched.csv --model gpt-4.1-mini

Notes:
- Uses Chat Completions for maximum compatibility (no Responses API).
- Retries with exponential backoff on transient errors.
- Truncates long text fields (configurable).
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd

# OpenAI client (works with v0.28+ and v1.x series via "from openai import OpenAI")
try:
    from openai import OpenAI
except Exception:
    print("Please install the official OpenAI Python client:\n  pip install --upgrade openai", file=sys.stderr)
    raise

DEFAULT_MODEL = "gpt-4.1-mini"

SYSTEM_PROMPT = """\
You are an expert dataset enricher. Given a passage and its metadata, you will generate 8 items:
1) A one-paragraph summary of the entire text.
2) A one-paragraph summary of a coherent part/segment of the text (distinct from #3).
3) Another one-paragraph summary of a different coherent part/segment (distinct from #2).
4) A question about the text and its direct, concise answer.
5) Another question about the text and its direct, concise answer.
6) The 10 most common words in the text (lowercase, alphabetic only), as a comma-separated list, sorted by frequency desc then alphabetically.
7) EXACT OUTPUT: The three most frequently appeared words in the coded text, comma-separated, lowercase, with NO extra words/explanations/labels—just the words.
8) A short continuation of the passage (2–4 sentences), maintaining style/voice.

Rules:
- Treat the "text" as the concatenation of available fields among: context, input, answers (if present, strip brackets/quotes).
- Ignore the 'dataset' and 'index' fields for content; they're just metadata.
- Keep answers concise and faithful to content; do not invent facts.
- For #6 and #7, tokenize by splitting on non-letters, lowercase everything, exclude empty tokens and stopwords: a, an, the, and, or, but, if, then, else, when, of, to, in, on, for, with, by, from, as, is, are, was, were, be, been, being, at, that, which, who, whom, this, these, those, it, its, into, over, under, up, down, out, about, across, after, before, between, within, without, during, while, against, among, through, per.
- If the text is extremely short, do your best and keep outputs brief.
- Output **valid JSON only** with keys:
  question1, answer1, question2, answer2, question3, answer3, question4, answer4,
  question5, answer5, question6, answer6, question7, answer7, question8, answer8.

Where:
- For items 1,6,7,8: put a placeholder question string that restates the user's prompt, and put the generated content in the corresponding "answer" fields.
- For items 2–5: generate both the question and the answer.
- Do not include markdown fences or any commentary in the JSON—return pure JSON.
"""

USER_PROMPT_TEMPLATE = """\
Given the following row from a dataset, generate outputs per the system instructions.

[METADATA]
dataset: {dataset}
index_in_dataset: {index}
length: {length}

[TEXT FIELDS]
context:
{context}

input:
{input}

answers:
{answers}

Return ONLY the JSON object per the schema.
"""

@dataclass
class RowText:
    dataset: str
    index: Any
    context: str
    input_text: str
    answers: str
    length: Any

def safe_str(x: Any) -> str:
    if x is None:
        return ""
    s = str(x)
    return "" if s == "nan" else s

def truncate_middle(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = max_chars // 2
    return text[:keep] + "\n...\n" + text[-keep:]

def build_user_prompt(row: RowText, max_chars: int) -> str:
    return USER_PROMPT_TEMPLATE.format(
        dataset=safe_str(row.dataset),
        index=safe_str(row.index),
        length=safe_str(row.length),
        context=truncate_middle(safe_str(row.context), max_chars),
        input=truncate_middle(safe_str(row.input_text), max_chars),
        answers=truncate_middle(safe_str(row.answers), max_chars),
    )

def call_openai_chat(client: OpenAI, model: str, system: str, user: str, retries: int = 5) -> Dict[str, Any]:
    last_exc: Optional[Exception] = None
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=1,
            )
            text = resp.choices[0].message.content or ""
            text = text.strip()
            # Extract JSON if any stray text appears
            s, e = text.find("{"), text.rfind("}")
            if s != -1 and e != -1:
                text = text[s:e+1]
            data = json.loads(text)
            return data
        except Exception as e:
            last_exc = e
            time.sleep(1.5 ** attempt)
    raise RuntimeError(f"OpenAI call failed after {retries} retries: {last_exc}")

def ensure_output_columns(df: pd.DataFrame) -> pd.DataFrame:
    out_cols = []
    for i in range(1, 9):
        out_cols.append(f"question{i}")
        out_cols.append(f"answer{i}")
    for c in out_cols:
        if c not in df.columns:
            df[c] = ""
    return df

# ---- Fixed question rendering for 1, 6, 7, 8 (only change) ----
Q_FIXED = {
    1: "Summarize the above text in one paragraph.",
    6: "What are the 10 most common words in the above list?",
    7: "Do not provide any explanation. What are the three most frequently appeared words in the above coded text?",
    8: "Write the continuation of the above passage.",
}

def _print_progress(done: int, total: int, width: int = 30) -> None:
    """Simple counting bar (prints in-place)."""
    pct = 0 if total == 0 else done / total
    fill = int(width * pct)
    bar = "#" * fill + "-" * (width - fill)
    print(f"\r[{bar}] {done}/{total} ({pct:.0%})", end="", flush=True)

def main():
    ap = argparse.ArgumentParser(description="Append 8 QA items per row using OpenAI Chat Completions.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV with columns: dataset,index_in_dataset,context,input,answers,length")
    ap.add_argument("--out", dest="out", required=True, help="Output CSV path")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"OpenAI model (default: {DEFAULT_MODEL})")
    ap.add_argument("--max-chars", type=int, default=20000, help="Max characters per text field")
    ap.add_argument("--rows", type=int, default=None, help="If set, process only first N rows")
    ap.add_argument("--rate-limit", type=float, default=0.0, help="Seconds to sleep between calls")
    # NEW: start index support (0-based)
    ap.add_argument("--start-row", type=int, default=0, help="Start processing from this 0-based row index (default: 0)")
    args = ap.parse_args()

    if not os.environ.get("OPENAI_API_KEY"):
        print("ERROR: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(2)

    df = pd.read_csv(args.inp)
    required = ["dataset", "index_in_dataset", "context", "input", "answers", "length"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"ERROR: Missing required columns: {missing}", file=sys.stderr)
        sys.exit(2)

    client = OpenAI()
    df = ensure_output_columns(df)

    n_rows = len(df)
    start = max(0, min(args.start_row, n_rows))
    remaining = n_rows - start
    to_process = remaining if args.rows is None else min(args.rows, remaining)

    # --- Row-by-row writing setup ---
    out_cols = list(df.columns)  # preserve column order after ensure_output_columns

    # If continuing (start > 0) and output exists, append; else write header fresh
    write_header = True
    if start > 0 and os.path.exists(args.out):
        write_header = False

    if write_header:
        pd.DataFrame(columns=out_cols).to_csv(args.out, index=False, encoding="utf-8")

    done = 0
    _print_progress(done, to_process)

    for i in range(start, start + to_process):
        row = df.iloc[i]
        rt = RowText(
            dataset=row.get("dataset", ""),
            index=row.get("index_in_dataset", ""),
            context=row.get("context", ""),
            input_text=row.get("input", ""),
            answers=row.get("answers", ""),
            length=row.get("length", ""),
        )
        user_prompt = build_user_prompt(rt, args.max_chars)
        try:
            data = call_openai_chat(client, args.model, SYSTEM_PROMPT, user_prompt, retries=5)
        except Exception as e:
            print(f"\n[Row {i}] API error: {e}", file=sys.stderr)
            # Still show progress and continue
            done += 1
            _print_progress(done, to_process)
            if args.rate_limit > 0:
                time.sleep(args.rate_limit)
            continue

        # Build a row dict from the original row, then set model outputs
        row_out = row.to_dict()

        # Fill outputs from model
        for k in [f"{p}{n}" for n in range(1,9) for p in ("question","answer")]:
            if k in data:
                row_out[k] = str(data[k])

        # --- Only override question text for 1,6,7,8 ---
        for n in (1, 6, 7, 8):
            row_out[f"question{n}"] = Q_FIXED[n]

        # Append this single row to CSV immediately
        pd.DataFrame([row_out], columns=out_cols).to_csv(
            args.out, mode="a", header=False, index=False, encoding="utf-8"
        )

        done += 1
        _print_progress(done, to_process)

        if args.rate_limit > 0:
            time.sleep(args.rate_limit)

    print()  # newline after progress bar
    print(f"Wrote enriched CSV to: {args.out}")

if __name__ == "__main__":
    main()
