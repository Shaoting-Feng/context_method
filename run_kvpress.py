#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run baseline, DuoAttentionPress, and KVzipPress inference on each CSV row.
Generates:
  base_answer1..8, duo_answer1..8, kvzip_answer1..8
based on `context + question{i}` prompts.

GPU assignment (parallel):
  - GPUs 0,1: baseline (no compression)
  - GPUs 2,3: DuoAttentionPress
  - GPUs 4,5: KVzipPress

Autosaves partial results to <out>.partial.csv every 5 rows and on exceptions.
Suppresses common HF warnings by setting eos/pad token IDs and lowering verbosity.
"""

from __future__ import annotations
import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from transformers import pipeline
from kvpress import DuoAttentionPress, KVzipPress

# ---- minimise HF verbosity + fix pad/eos chatter ----
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
DEFAULT_EOS_PAD_ID = 128001  # Llama 3.* eos; also safe as pad to silence the warning


def build_prompt(context: str, question: str) -> str:
    context = context or ""
    question = question or ""
    return f"{context}\n\nQ: {question}\nA:"


def _dtype_from_str(s: Optional[str]):
    if not s:
        return None
    try:
        import torch  # type: ignore
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(s)
    except Exception:
        return None


class GenPipe:
    """A thin wrapper that couples a HF pipeline with a device-specific lock."""
    def __init__(self, pipe, kind: str, device_str: str):
        self.pipe = pipe
        self.kind = kind
        self.device_str = device_str
        self.lock = threading.Lock()  # ensure safety if HF pipeline isn't fully thread-safe


def mk_text_pipe(model: str, device: str, torch_dtype: Optional[str]) -> GenPipe:
    dtype = _dtype_from_str(None if torch_dtype == "none" else torch_dtype)
    dev = device if not device.isdigit() else f"cuda:{device}"
    p = pipeline(
        "text-generation",
        model=model,
        device=dev,
        model_kwargs={},
        torch_dtype=dtype,
    )
    return GenPipe(p, "base", dev)


def mk_kvpress_pipe(model: str, device: str, torch_dtype: Optional[str]) -> GenPipe:
    dtype = _dtype_from_str(None if torch_dtype == "none" else torch_dtype)
    dev = device if not device.isdigit() else f"cuda:{device}"
    p = pipeline(
        "kv-press-text-generation",
        model=model,
        device=dev,
        model_kwargs={},
        torch_dtype=dtype,
    )
    return GenPipe(p, "kvpress", dev)


# ------------- generation helpers (explicit eos/pad to avoid warnings) -------------
def generate_baseline(genpipe: GenPipe, prompt: str, temperature: float) -> str:
    with genpipe.lock:
        out = genpipe.pipe(
            prompt,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            num_return_sequences=1,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
    text = out[0].get("generated_text", "")
    if text.startswith(prompt):
        text = text[len(prompt):]
    return text.strip()


def generate_kvpress(genpipe: GenPipe, prompt: str, press, temperature: float) -> str:
    with genpipe.lock:
        res = genpipe.pipe(
            prompt,
            press=press,
            do_sample=(temperature > 0.0),
            temperature=temperature if temperature > 0.0 else 1.0,
            eos_token_id=DEFAULT_EOS_PAD_ID,
            pad_token_id=DEFAULT_EOS_PAD_ID,
        )
    return res.get("answer", "").strip()


# ------------------------------- main row logic -----------------------------------
def process_row_parallel(
    row: pd.Series,
    base_pipes: List[GenPipe],
    duo_pipes: List[Tuple[GenPipe, DuoAttentionPress]],
    kvzip_pipes: List[Tuple[GenPipe, KVzipPress]],
    temperature: float,
    rr_state: Dict[str, int],
    executor: ThreadPoolExecutor,
) -> Dict[str, str]:
    """
    For q1..q8, submit 3 tasks each to the appropriate GPU group.
    Round-robin within each group (0/1 for base, 2/3 for duo, 4/5 for kvzip).
    """
    out: Dict[str, str] = {}
    context = str(row.get("context", "") or "")

    futures = []
    idx_map = []  # remember where to put results: (kind, i)

    for i in range(1, 9):
        qcol = f"question{i}"
        question = str(row.get(qcol, "") or "").strip()
        if not question:
            out[f"base_answer{i}"] = ""
            out[f"duo_answer{i}"] = ""
            out[f"kvzip_answer{i}"] = ""
            continue

        prompt = build_prompt(context, question)

        # BASELINE -> GPUs [0,1]
        bi = rr_state["base"] % len(base_pipes); rr_state["base"] += 1
        futures.append(executor.submit(generate_baseline, base_pipes[bi], prompt, temperature))
        idx_map.append(("base", i))

        # DUO -> GPUs [2,3]
        di = rr_state["duo"] % len(duo_pipes); rr_state["duo"] += 1
        duo_gp, duo_press = duo_pipes[di]
        futures.append(executor.submit(generate_kvpress, duo_gp, prompt, duo_press, temperature))
        idx_map.append(("duo", i))

        # KVZIP -> GPUs [4,5]
        ki = rr_state["kvzip"] % len(kvzip_pipes); rr_state["kvzip"] += 1
        kv_gp, kv_press = kvzip_pipes[ki]
        futures.append(executor.submit(generate_kvpress, kv_gp, prompt, kv_press, temperature))
        idx_map.append(("kvzip", i))

    # collect in submission order (already know which future maps to which slot)
    for fut, (kind, i) in zip(futures, idx_map):
        try:
            ans = fut.result()
        except Exception as e:
            ans = f"[ERROR {kind}: {e}]"
        out[f"{kind}_answer{i}"] = ans

    return out


def main():
    ap = argparse.ArgumentParser(description="Run baseline, DuoAttentionPress, and KVzipPress over CSV with 8 QAs per row.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV path")
    ap.add_argument("--out", dest="out", required=True, help="Output CSV path")
    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--device", type=str, default="cuda:0", help="(kept for backward compat; not used in pipelined mode)")
    ap.add_argument("--torch-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32", "none"])
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--duo-rate", type=float, default=0.5)
    ap.add_argument("--duo-rate-csv", type=str, default=None)
    ap.add_argument("--kvzip-rate", type=float, default=0.5)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)

    # NEW: device lists for pipelining (defaults to your 6-GPU layout)
    ap.add_argument("--devices-base", type=str, default="0,1", help="Comma-separated GPU ids for baseline group")
    ap.add_argument("--devices-duo", type=str, default="2,3", help="Comma-separated GPU ids for DuoAttention group")
    ap.add_argument("--devices-kvzip", type=str, default="4,5", help="Comma-separated GPU ids for KVzip group")
    ap.add_argument("--save-every", type=int, default=5, help="Autosave every N processed rows")
    args = ap.parse_args()

    in_path = Path(args.inp)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(out_path.suffix + ".partial.csv")

    torch_dtype = None if args.torch_dtype == "none" else args.torch_dtype

    # ---------- build per-GPU pipelines ----------
    base_devices = [d.strip() for d in args.devices_base.split(",") if d.strip() != ""]
    duo_devices = [d.strip() for d in args.devices_duo.split(",") if d.strip() != ""]
    kvz_devices = [d.strip() for d in args.devices_kvzip.split(",") if d.strip() != ""]

    # Baseline (text-generation) on GPUs 0/1
    base_pipes: List[GenPipe] = [mk_text_pipe(args.model, dev, torch_dtype) for dev in base_devices]

    # Duo/KVzip use kv-press-text-generation; give each device its own Press instance
    duo_pipes: List[Tuple[GenPipe, DuoAttentionPress]] = []
    for dev in duo_devices:
        gp = mk_kvpress_pipe(args.model, dev, torch_dtype)
        press = DuoAttentionPress(head_compression_ratio=args.duo_rate, csv_file=args.duo_rate_csv)
        duo_pipes.append((gp, press))

    kvzip_pipes: List[Tuple[GenPipe, KVzipPress]] = []
    for dev in kvz_devices:
        gp = mk_kvpress_pipe(args.model, dev, torch_dtype)
        press = KVzipPress(compression_ratio=args.kvzip_rate)
        kvzip_pipes.append((gp, press))

    # ---------- read & prep dataframe ----------
    try:
        df = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    except Exception:
        df = pd.read_csv(in_path, sep=None, engine="python", dtype=str, keep_default_na=False)

    for i in range(1, 9):
        for prefix in ("base", "duo", "kvzip"):
            col = f"{prefix}_answer{i}"
            if col not in df.columns:
                df[col] = ""

    start = max(0, int(args.start))
    end = len(df) if args.limit is None else min(len(df), start + int(args.limit))

    # round-robin indices for each group
    rr_state = {"base": 0, "duo": 0, "kvzip": 0}

    processed = 0
    executor = ThreadPoolExecutor(max_workers=len(base_pipes) + len(duo_pipes) + len(kvzip_pipes))

    try:
        for ridx in range(start, end):
            row = df.iloc[ridx]
            results = process_row_parallel(
                row=row,
                base_pipes=base_pipes,
                duo_pipes=duo_pipes,
                kvzip_pipes=kvzip_pipes,
                temperature=args.temperature,
                rr_state=rr_state,
                executor=executor,
            )
            for k, v in results.items():
                df.at[df.index[ridx], k] = v

            processed += 1
            if processed % args.save_every == 0:
                df.iloc[:ridx + 1].to_csv(partial_path, index=False)
                print(f"[CHKPT] Autosaved partial to {partial_path} (rows: {ridx - start + 1})", file=sys.stderr)

            if processed % 10 == 0:
                print(f"[INFO] Processed {processed} rows...", file=sys.stderr)

    except KeyboardInterrupt:
        print("[WARN] Interrupted by user. Saving partial results...", file=sys.stderr)
    except Exception as e:
        print(f"[ERROR] {e}\nSaving partial results...", file=sys.stderr)
    finally:
        # always save what we have so far
        df.iloc[: (start + processed)].to_csv(partial_path, index=False)
        executor.shutdown(wait=True)

    # Final write
    df.to_csv(out_path, index=False)
    print(f"[DONE] Wrote: {out_path}\n[PARTIAL] Latest checkpoint at: {partial_path}")
    

if __name__ == "__main__":
    main()
