"""Teacher-forced KLD scorer for MiniCPM5-15B-A2.5B (`minicpm5-fast`, Q4RF v1 compatible).

Supports:
  - `--write-ref ref.bin`: record a model's top-K logprobs + tail mass per position
  - `--ref ref.bin`: score another model (e.g. merged Unbound LoRA vs base, or LES vs full)
    against the reference, reporting KLD mean / p50 / p95 / p99 / max, NLL, perplexity, and top-1 agreement.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAGIC, VERSION = b"Q4RF", 1
HEADER = struct.Struct("<4sIIIIIIfQ")


def fnv64(data: bytes, h: int = 0xCBF29CE484222325) -> int:
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def spec_hash(windows: list[list[int]], ctx: int, prefill: int, top_k: int, vocab: int, temp: float = 1.0) -> int:
    h = 0xCBF29CE484222325
    for w in windows:
        h = fnv64(struct.pack("<i", len(w)) + np.asarray(w, dtype="<i4").tobytes(), h)
    h = fnv64(struct.pack("<4i", ctx, prefill, top_k, vocab) + struct.pack("<d", temp), h)
    return h


def score_logits_pair(ref_logits: mx.array, cand_logits: mx.array) -> dict[str, float]:
    """Compute exact per-position KL(ref || cand), NLL delta, and top-1 agreement on `[N, V]` logits."""
    p_log = ref_logits.astype(mx.float32) - mx.logsumexp(ref_logits.astype(mx.float32), axis=-1, keepdims=True)
    q_log = cand_logits.astype(mx.float32) - mx.logsumexp(cand_logits.astype(mx.float32), axis=-1, keepdims=True)
    p = mx.exp(p_log)
    kl = mx.sum(p * (p_log - q_log), axis=-1)
    top1_agree = (mx.argmax(ref_logits, axis=-1) == mx.argmax(cand_logits, axis=-1)).astype(mx.float32)
    mx.eval(kl, top1_agree)
    kl_np = np.asarray(kl.tolist(), dtype=np.float64)
    return {
        "kld_mean": round(float(np.mean(kl_np)), 6),
        "kld_p50": round(float(np.percentile(kl_np, 50)), 6),
        "kld_p95": round(float(np.percentile(kl_np, 95)), 6),
        "kld_p99": round(float(np.percentile(kl_np, 99)), 6),
        "kld_max": round(float(np.max(kl_np)), 6),
        "top1_agree": round(float(top1_agree.mean().item()), 4),
    }


def collect_top_k_records(
    model: Any,
    windows: list[list[int]],
    *,
    prefill: int,
    top_k: int = 64,
    kv_bits: int = 16,
) -> np.ndarray:
    """Teacher-force `windows` and return Q4RF v1 structured numpy array."""
    rec_dt = np.dtype(
        [
            ("next", "<i4"),
            ("lp_next", "<f4"),
            ("tail", "<f4"),
            ("lse", "<f4"),
            ("ids", "<i4", (top_k,)),
            ("lps", "<f4", (top_k,)),
        ]
    )
    total_pos = sum(len(w) - prefill - 1 for w in windows if len(w) > prefill + 1)
    recs = np.zeros(total_pos, dtype=rec_dt)
    cursor = 0

    for w in windows:
        if len(w) <= prefill + 1:
            continue
        cache = model.make_cache(kv_bits=kv_bits)
        inp = mx.array([w[:-1]], dtype=mx.int32)
        logits = model(inp, cache=cache)[0].astype(mx.float32)  # [T-1, V]
        mx.eval(logits)
        for pos in range(prefill, len(w) - 1):
            row = logits[pos]
            lse = float(mx.logsumexp(row).item())
            lp = row - lse
            next_id = int(w[pos + 1])
            lp_next = float(lp[next_id].item())

            k_eff = min(top_k, int(row.shape[0]))
            part = mx.argpartition(-lp, kth=k_eff - 1)[:k_eff]
            vals = lp[part]
            ord_idx = mx.argsort(-vals)
            ids_k = part[ord_idx]
            lps_k = vals[ord_idx]
            mx.eval(ids_k, lps_k)
            ids_np = np.asarray(ids_k.tolist(), dtype="<i4")
            lps_np = np.asarray(lps_k.tolist(), dtype="<f4")
            tail = max(0.0, 1.0 - float(np.exp(lps_np).sum()))

            recs[cursor]["next"] = next_id
            recs[cursor]["lp_next"] = lp_next
            recs[cursor]["tail"] = tail
            recs[cursor]["lse"] = lse
            recs[cursor]["ids"][:k_eff] = ids_np
            recs[cursor]["lps"][:k_eff] = lps_np
            cursor += 1
    return recs[:cursor]


def compare_against_ref(model: Any, ref_path: Path, windows: list[list[int]], prefill: int, kv_bits: int = 16) -> dict[str, float]:
    raw = ref_path.read_bytes()
    magic, ver, top_k, vocab, pos_n, ctx, ref_prefill, temp, _ = HEADER.unpack_from(raw)
    if magic != MAGIC or ver != VERSION:
        raise ValueError(f"Unsupported reference format {magic!r} v{ver}")
    rec_dt = np.dtype(
        [
            ("next", "<i4"),
            ("lp_next", "<f4"),
            ("tail", "<f4"),
            ("lse", "<f4"),
            ("ids", "<i4", (top_k,)),
            ("lps", "<f4", (top_k,)),
        ]
    )
    ref_recs = np.frombuffer(raw, dtype=rec_dt, offset=HEADER.size, count=pos_n)

    kls: list[float] = []
    nlls: list[float] = []
    ref_nlls: list[float] = []
    top1_hits = 0
    cursor = 0

    for w in windows:
        if len(w) <= prefill + 1:
            continue
        cache = model.make_cache(kv_bits=kv_bits)
        inp = mx.array([w[:-1]], dtype=mx.int32)
        logits = model(inp, cache=cache)[0].astype(mx.float32)
        mx.eval(logits)
        for pos in range(prefill, len(w) - 1):
            r = ref_recs[cursor]
            cursor += 1
            row = logits[pos]
            lse = float(mx.logsumexp(row).item())
            lp = row - lse

            ids_arr = mx.array(r["ids"].tolist(), dtype=mx.int32)
            cand_lps = np.asarray(lp[ids_arr].tolist(), dtype=np.float64)
            ref_lps = r["lps"].astype(np.float64)
            ref_p = np.exp(ref_lps)
            kl = float(np.sum(ref_p * (ref_lps - cand_lps)))
            tail_p = float(r["tail"])
            if tail_p > 1e-9:
                cand_tail = max(1e-12, 1.0 - float(np.sum(np.exp(cand_lps))))
                kl += tail_p * (math.log(tail_p) - math.log(cand_tail))
            kls.append(max(0.0, kl))

            nid = int(r["next"])
            nlls.append(-float(lp[nid].item()))
            ref_nlls.append(-float(r["lp_next"]))
            if int(mx.argmax(row).item()) == int(r["ids"][0]):
                top1_hits += 1

    arr = np.asarray(kls, dtype=np.float64)
    mean_nll = float(np.mean(nlls)) if nlls else 0.0
    ref_nll = float(np.mean(ref_nlls)) if ref_nlls else 0.0
    return {
        "positions": cursor,
        "kld_mean": round(float(np.mean(arr)), 6) if cursor else 0.0,
        "kld_p50": round(float(np.percentile(arr, 50)), 6) if cursor else 0.0,
        "kld_p95": round(float(np.percentile(arr, 95)), 6) if cursor else 0.0,
        "kld_p99": round(float(np.percentile(arr, 99)), 6) if cursor else 0.0,
        "kld_max": round(float(np.max(arr)), 6) if cursor else 0.0,
        "nll": round(mean_nll, 4),
        "ref_nll": round(ref_nll, 4),
        "ppl": round(math.exp(min(mean_nll, 20.0)), 3),
        "top1_agree": round(top1_hits / max(cursor, 1), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Teacher-forced KLD scorer for minicpm5-fast")
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", required=True, help="Text file to score")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--prefill", type=int, default=64)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--write-ref", default="")
    ap.add_argument("--ref", default="")
    ap.add_argument("--expert-budget-mb", default="auto")
    ap.add_argument("--kv-bits", type=int, choices=[8, 16], default=16)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from minicpm5.guard import cap_cache, ram_gate
    from minicpm5.model import load_fast
    from minicpm5.server import parse_expert_budget

    ram_gate(7.6, "minicpm5 kld")
    cap_cache()
    model_dir = Path(args.model).expanduser()
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    ids = [int(x) for x in tok.encode(Path(args.text).expanduser().read_text())]
    wins = [ids[i : i + args.ctx] for i in range(0, len(ids), args.ctx) if len(ids[i : i + args.ctx]) > args.prefill + 1]

    model, _ = load_fast(model_dir, expert_budget_mb=parse_expert_budget(args.expert_budget_mb))
    if args.write_ref:
        recs = collect_top_k_records(model, wins, prefill=args.prefill, top_k=args.topk, kv_bits=args.kv_bits)
        h = spec_hash(wins, args.ctx, args.prefill, args.topk, model.config.vocab_size)
        out = Path(args.write_ref).expanduser()
        with open(out, "wb") as f:
            f.write(HEADER.pack(MAGIC, VERSION, args.topk, model.config.vocab_size, len(recs), args.ctx, args.prefill, 1.0, h))
            f.write(recs.tobytes())
        print(json.dumps({"event": "wrote_ref", "path": str(out), "positions": len(recs)}))
    elif args.ref:
        res = compare_against_ref(model, Path(args.ref).expanduser(), wins, args.prefill, kv_bits=args.kv_bits)
        print(json.dumps(res, indent=2))
    else:
        ap.error("Specify --write-ref FILE or --ref FILE")


if __name__ == "__main__":
    main()
