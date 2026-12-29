"""Quantize BF16 MiniCPM5-15B-A2.5B-DSpark (857 MB) -> 4-bit affine g64 (~240 MB).

Quantizes `fc`, all 5 transformer layers' attention + MLP linears, and `markov_head`
(`markov_w1` QuantizedEmbedding + `markov_w2` QuantizedLinear) while keeping norms and the
tiny 4.6 KB `confidence_head.proj` in full precision.

Usage:
    ~/.local/bonsai-venv/bin/python -I -m minicpm5.quantize_dspark \
        --src ~/models/MiniCPM5-15B-A2.5B-DSpark \
        --out ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit \
        --bits 4 --group-size 64
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

if __package__ in (None, ""):
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    __package__ = "minicpm5"

from .spec.dspark import load_dspark


def quantize_dspark_checkpoint(
    src_dir: str | Path,
    out_dir: str | Path,
    *,
    bits: int = 4,
    group_size: int = 64,
    quantize_markov: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    src = Path(src_dir).expanduser()
    dst = Path(out_dir).expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    drafter = load_dspark(src)
    orig_bytes = sum(v.nbytes for _, v in tree_flatten(drafter.parameters()))

    def _pred(path: str, module: nn.Module) -> bool:
        if path == "confidence_head.proj":
            return False
        if not quantize_markov and path.startswith("markov_head."):
            return False
        if isinstance(module, nn.Linear):
            return (module.weight.shape[-1] % group_size) == 0
        if isinstance(module, nn.Embedding):
            return (module.weight.shape[-1] % group_size) == 0
        return False

    nn.quantize(drafter, group_size=group_size, bits=bits, mode="affine", class_predicate=_pred)
    flat = dict(tree_flatten(drafter.parameters()))
    mx.eval(*flat.values())
    new_bytes = sum(v.nbytes for v in flat.values())

    # Preserve d2t/t2d if present in source
    src_sf = src / "model.safetensors"
    if src_sf.exists():
        raw = mx.load(str(src_sf))
        for extra_k in ("d2t", "t2d"):
            if extra_k in raw:
                flat[extra_k] = raw[extra_k]

    mx.save_safetensors(str(dst / "model.safetensors"), flat)

    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization"] = {"group_size": int(group_size), "bits": int(bits), "mode": "affine"}
    # Normalize redundant draft_vocab_size == vocab_size so downstream loaders never choke
    if cfg.get("draft_vocab_size") == cfg.get("vocab_size"):
        cfg.pop("draft_vocab_size", None)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    for item in src.iterdir():
        if item.name in ("model.safetensors", "config.json") or item.name.endswith(".safetensors"):
            continue
        if item.is_file():
            shutil.copy2(item, dst / item.name)

    report = {
        "src": str(src),
        "out": str(dst),
        "bits": bits,
        "group_size": group_size,
        "orig_mb": round(orig_bytes / (1024 * 1024), 1),
        "quantized_mb": round(new_bytes / (1024 * 1024), 1),
        "compression_ratio": round(orig_bytes / max(new_bytes, 1), 2),
        "num_tensors": len(flat),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if verbose:
        print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize BF16 MiniCPM5 DSpark drafter to 4-bit affine g64")
    ap.add_argument("--src", required=True, help="Source BF16 DSpark dir (e.g. ~/models/MiniCPM5-15B-A2.5B-DSpark)")
    ap.add_argument("--out", required=True, help="Output 4-bit DSpark dir (e.g. ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit)")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--no-quantize-markov", action="store_true", help="Keep markov_head in BF16")
    args = ap.parse_args()

    quantize_dspark_checkpoint(
        args.src,
        args.out,
        bits=args.bits,
        group_size=args.group_size,
        quantize_markov=not args.no_quantize_markov,
        verbose=True,
    )


if __name__ == "__main__":
    main()
