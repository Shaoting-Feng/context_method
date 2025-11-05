#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run DuoAttentionPress at multiple rates (one device per rate) and KVzipPress on each CSV row.
Generates, per question (1..8):
  duo_<rate_tag>_answer{i}  (for each Duo rate)
  kvzip_answer{i}

- No baseline.
- Duo rates: pass with --duo-rates "0.25,0.50" (any float list).
- One-rate-per-device mapping: rate i -> devices-duo[i % len(devices-duo)].
- Devices:
    --devices-duo   comma-separated GPU ids for Duo (e.g., "0,1")
    --devices-kvzip comma-separated GPU ids for KVzip (e.g., "2,3")
- Autosaves partial results every N rows and on exceptions to <out>.partial.csv.
- Suppresses common HF warnings by setting eos/pad token IDs and lowering verbosity.

Also logs Duo "real" compression ratios per rate into *columns* (no JSON):
  duo_<rate_tag>_ratio_mean
  duo_<rate_tag>_ratio_1, duo_<rate_tag>_ratio_2, ...

Example rate_tag format:
  0.25  -> "0p25"  ('.' -> 'p')
  0.5   -> "0p5"
  0.271428 -> "0p271428"
"""

from __future__ import annotations
import argparse
import os
import sys
import statistics
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import threading
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from transformers import pipeline
from kvpress import DuoAttentionPress, KVzipPress

# ---- minimise HF verbosity + fix pad/eos chatter ----
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
DEFAULT_EOS_PAD_ID = 128001  # Llama 3.* eos; also safe as pad to silence the warning


def _rate_tag(rate: float) -> str:
    """Turn 0.25 -> '0p25', 0.5 -> '0p5', 0.271428571 -> '0p271428571' (no trailing zeros)."""
    s = f"{rate:.9f}".rstrip("0").rstrip(".")
    return s.replace(".", "p")


def build_prompt(context: str, question: str) -> str:
    context = context or ""
    question = question or ""
    return f"{context}\n\nQ: {question}\nA:"


def _dtype_from_str(s: Optional[str]):
    if not s or s == "none":
        return None
    try:
        import torch  # type: ignore
        return {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(s)
    except Exception:
        return None


class GenPipe:
    """A thin wrapper that couples a HF pipeline with a device-specific lock."""
    def __init__(self, pipe, kind: str, device_str: str):
        self.pipe = pipe
        self.kind = kind
        self.device_str = device_str
        self.lock = threading.Lock()


def mk_kvpress_pipe(model: str, device: str, torch_dtype: Optional[str]) -> GenPipe:
    dtype = _dtype_from_str(torch_dtype)
    dev = device if not device.isdigit() else f"cuda:{device}"
    p = pipeline(
        "kv-press-text-generation",
        model=model,
        device=dev,
        model_kwargs={},
        dtype=dtype,
    )
    return GenPipe(p, "kvpress", dev)


# ------------- generation helper (explicit eos/pad to avoid warnings) -------------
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
    duo_pools: Dict[str, List[Tuple[GenPipe, DuoAttentionPress]]],
    kvzip_pool: List[Tuple[GenPipe, KVzipPress]],
    temperature: float,
    rr_state: Dict[str, int],
    executor_duo: ThreadPoolExecutor,
    executor_kvz: ThreadPoolExecutor,
) -> Dict[str, str]:
    """
    For q1..q8, submit tasks for each Duo rate tag (one device per tag), and KVzip.
    Duo tasks go to executor_duo; KVzip tasks go to executor_kvz.
    This guarantees KVzip can utilize all its GPUs concurrently, independent of Duo.
    """
    out: Dict[str, str] = {}
    context = str(row.get("context", "") or "")

    futures = []
    idx_map = []  # (prefix, i)

    for i in range(1, 8 + 1):
        qcol = f"question{i}"
        question = str(row.get(qcol, "") or "").strip()
        if not question:
            # populate empty outputs
            for tag in duo_pools.keys():
                out[f"{tag}_answer{i}"] = ""
            if kvzip_pool:
                out[f"kvzip_answer{i}"] = ""
            continue

        prompt = build_prompt(context, question)

        # Duo: each rate has its own single-device pool
        for tag, pool in duo_pools.items():
            di = rr_state[tag] % len(pool); rr_state[tag] += 1
            gp, press = pool[di]
            futures.append(executor_duo.submit(generate_kvpress, gp, prompt, press, temperature))
            idx_map.append((tag, i))

        # KVzip (own executor => can run on all kvzip GPUs simultaneously)
        if kvzip_pool:
            ki = rr_state["kvzip"] % len(kvzip_pool); rr_state["kvzip"] += 1
            kv_gp, kv_press = kvzip_pool[ki]
            futures.append(executor_kvz.submit(generate_kvpress, kv_gp, prompt, kv_press, temperature))
            idx_map.append(("kvzip", i))

    # collect in submission order
    for fut, (prefix, i) in zip(futures, idx_map):
        try:
            ans = fut.result()
        except Exception as e:
            ans = f"[ERROR {prefix}: {e}]"
        out[f"{prefix}_answer{i}"] = ans

    return out


def main():
    ap = argparse.ArgumentParser(description="Run DuoAttentionPress (multi-rate, one device per rate) + KVzipPress over CSV with 8 QAs per row.")
    ap.add_argument("--in", dest="inp", required=True, help="Input CSV path")
    ap.add_argument("--out", dest="out", required=True, help="Output CSV path")
    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct")
    ap.add_argument("--torch-dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32", "none"])
    ap.add_argument("--temperature", type=float, default=0.0)

    # Duo & KVzip params
    ap.add_argument("--duo-rates", type=str, default="0.25,0.50", help="Comma-separated DuoAttentionPress rates, e.g. '0.25,0.50'")
    ap.add_argument("--kvzip-rate", type=float, default=0.3)

    # device lists
    ap.add_argument("--devices-duo", type=str, default="0,1", help="Comma-separated GPU ids for DuoAttention (one device per rate)")
    ap.add_argument("--devices-kvzip", type=str, default="2,3", help="Comma-separated GPU ids for KVzip")

    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=5, help="Autosave every N processed rows")
    args = ap.parse_args()

    in_path = Path(args.inp)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_suffix(out_path.suffix + ".partial.csv")

    torch_dtype = None if args.torch_dtype == "none" else args.torch_dtype

    # ---------- build per-GPU pipelines ----------
    duo_devices = [d.strip() for d in args.devices_duo.split(",") if d.strip() != ""]
    kvz_devices = [d.strip() for d in args.devices_kvzip.split(",") if d.strip() != ""]

    # Build Duo pools: one device per rate (round-robin device assignment if rates > devices)
    duo_rates = [float(x) for x in args.duo_rates.split(",") if x.strip() != ""]
    if not duo_devices:
        raise ValueError("No Duo devices specified (use --devices-duo).")
    if not duo_rates:
        raise ValueError("No Duo rates provided (use --duo-rates).")

    duo_pools: Dict[str, List[Tuple[GenPipe, DuoAttentionPress]]] = {}
    for i, rate in enumerate(duo_rates):
        tag = f"duo_{_rate_tag(rate)}"
        dev = duo_devices[i % len(duo_devices)]  # one device per rate
        gp = mk_kvpress_pipe(args.model, dev, torch_dtype)
        press = DuoAttentionPress(head_compression_ratio=rate)
        duo_pools[tag] = [(gp, press)]  # single-device pool
        print(f"[INIT] {tag} bound to device {gp.device_str}", file=sys.stderr)

    # KVzip: pool across its devices (can be 0,1,... GPUs)
    kvzip_pool: List[Tuple[GenPipe, KVzipPress]] = []
    for dev in kvz_devices:
        gp = mk_kvpress_pipe(args.model, dev, torch_dtype)
        press = KVzipPress(compression_ratio=args.kvzip_rate)
        kvzip_pool.append((gp, press))

    # ---------- read & prep dataframe ----------
    try:
        df = pd.read_csv(in_path, dtype=str, keep_default_na=False)
    except Exception:
        df = pd.read_csv(in_path, sep=None, engine="python", dtype=str, keep_default_na=False)

    # Ensure answer columns exist
    for i in range(1, 8 + 1):
        for tag in duo_pools.keys():
            col = f"{tag}_answer{i}"
            if col not in df.columns:
                df[col] = ""
        if kvzip_pool:
            col = f"kvzip_answer{i}"
            if col not in df.columns:
                df[col] = ""

    # Duo ratio columns (per-rate mean; per-ratio expand dynamically)
    for tag in duo_pools.keys():
        mean_col = f"{tag}_ratio_mean"
        if mean_col not in df.columns:
            df[mean_col] = ""

    start = max(0, int(args.start))
    end = len(df) if args.limit is None else min(len(df), start + int(args.limit))

    # rr counters: one per duo rate tag + one for kvzip
    rr_state: Dict[str, int] = {**{tag: 0 for tag in duo_pools.keys()}, "kvzip": 0}

    processed = 0

    # --- Separate executors so KVzip can always fully utilize its GPUs concurrently ---
    workers_duo = sum(len(pool) for pool in duo_pools.values())  # one per duo rate (by design)
    workers_kvz = len(kvzip_pool) if kvzip_pool else 0

    # Ensure at least 1 worker for Duo
    workers_duo = max(1, workers_duo)

    executor_duo = ThreadPoolExecutor(max_workers=workers_duo)
    executor_kvz = ThreadPoolExecutor(max_workers=max(1, workers_kvz)) if workers_kvz > 0 else None

    try:
        for ridx in range(start, end):
            row = df.iloc[ridx]

            results = process_row_parallel(
                row=row,
                duo_pools=duo_pools,
                kvzip_pool=kvzip_pool,
                temperature=args.temperature,
                rr_state=rr_state,
                executor_duo=executor_duo,
                executor_kvz=executor_kvz if executor_kvz is not None else executor_duo,  # fallback if no kvzip devices
            )
            for k, v in results.items():
                df.at[df.index[ridx], k] = v

            # ---- collect Duo real ratios per rate tag AFTER finishing this row ----
            for tag, pool in duo_pools.items():
                ratios_row: List[float] = []
                for _, press in pool:
                    # Collect & clear logged ratios for this row
                    ratios_row.extend(press.pop_logged_ratios())

                # mean
                duo_ratio_mean = (statistics.fmean(ratios_row) if ratios_row else 0.0)
                df.at[df.index[ridx], f"{tag}_ratio_mean"] = f"{duo_ratio_mean:.6f}"

                # expand per-ratio into individual columns, no JSON, no printing
                for j, r in enumerate(ratios_row, start=1):
                    col = f"{tag}_ratio_{j}"
                    if col not in df.columns:
                        df[col] = ""
                    df.at[df.index[ridx], col] = f"{float(r):.6f}"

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
        executor_duo.shutdown(wait=True)
        if executor_kvz is not None:
            executor_kvz.shutdown(wait=True)

    # Final write
    df.to_csv(out_path, index=False)
    print(f"[DONE] Wrote: {out_path}\n[PARTIAL] Latest checkpoint at: {partial_path}")


if __name__ == "__main__":
    main()
