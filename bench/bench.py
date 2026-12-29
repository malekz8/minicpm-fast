"""End-to-end decode & speculative benchmark for MiniCPM5-15B-A2.5B (`minicpm5-fast`).

Supports both:
  - Real weights:
      ~/.local/bonsai-venv/bin/python -I bench/bench.py \
          --model ~/models/MiniCPM5-15B-A2.5B-Unbound-MLX \
          --dspark ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit \
          --modes m1,dspark --expert-budget-mb 5500 --confidence-threshold 0.3
  - Synthetic lightweight shape bench (--synthetic-15b):
      ~/.local/bonsai-venv/bin/python -I bench/bench.py --synthetic-15b --modes m1,dspark --tokens 64

Reports per-run JSONL + summary with min/mean/p50/p95/max tok/s, accept/round,
peak phys_footprint (MB), swapouts (MB), memory pressure, and LES hit rate.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from minicpm5.guard import (  # noqa: E402
    cap_cache,
    phys_footprint_mb,
    pressure,
    ram_gate,
    red_only_watchdog,
    swapouts_mb,
)
from minicpm5.server import parse_expert_budget  # noqa: E402

BENCH_PROMPTS = [
    "Explain spectral graph theory in one clear paragraph.",
    "Write an efficient binary search in Python with type hints and edge-case handling.",
    "Solve step by step: If 3x + 7 = 43, what is x^2 - 5x + 6?",
    "Give 8 concrete Python project packaging best practices as a numbered list.",
]


def _percentiles(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "p50": round(float(np.percentile(arr, 50)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def _build_synthetic_pair(scale: str = "tiny"):
    """Build a synthetic MiniCPM5 + DSpark pair for kernel/loop throughput smoke testing."""
    import mlx.core as mx
    import mlx.nn as nn
    from minicpm5.config import DSparkConfig, MiniCPM5MoEConfig
    from minicpm5.model import MiniCPM5MoEForCausalLM
    from minicpm5.spec.dspark import DSparkDraftModel

    if scale == "15b_micro":
        # Preserves exact 15B attention/MoE proportions with scaled layers/experts (< 80 MB)
        cfg = MiniCPM5MoEConfig(
            hidden_size=512,
            num_hidden_layers=6,
            intermediate_size=1024,
            first_k_dense_replace=1,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=2048,
            n_routed_experts=32,
            n_shared_experts=1,
            num_experts_per_tok=8,
            moe_intermediate_size=256,
            quantization={"group_size": 128, "bits": 4},
        )
        taps = [1, 2, 3, 4, 5]
    else:
        cfg = MiniCPM5MoEConfig(
            hidden_size=256,
            num_hidden_layers=6,
            intermediate_size=512,
            first_k_dense_replace=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=1024,
            n_routed_experts=16,
            n_shared_experts=1,
            num_experts_per_tok=4,
            moe_intermediate_size=128,
            quantization={"group_size": 64, "bits": 4},
        )
        taps = [1, 2, 3, 4, 5]

    model = MiniCPM5MoEForCausalLM(cfg, quantized_switch=True)
    nn.quantize(
        model,
        group_size=cfg.quant_group_size,
        bits=cfg.quant_bits,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and p != "lm_head",
    )
    model.fuse_projections()

    dcfg = DSparkConfig(
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=2,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        vocab_size=cfg.vocab_size,
        block_size=7,
        mask_token_id=5,
        target_layer_ids=taps,
        num_target_layers=cfg.num_hidden_layers,
        markov_rank=64,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
    )
    drafter = DSparkDraftModel(dcfg)
    drafter.bind(model)
    mx.eval(model.parameters(), drafter.parameters())
    return model, drafter


def main() -> None:
    ap = argparse.ArgumentParser(description="MiniCPM5-15B-A2.5B benchmark harness")
    ap.add_argument("--model", default="", help="Real MLX model directory")
    ap.add_argument("--dspark", default="", help="Optional DSpark drafter directory")
    ap.add_argument("--lora", action="append", default=[], help="Runtime in-RAM merged LoRA dir or .safetensors (repeatable)")
    ap.add_argument("--synthetic-15b", action="store_true", help="Run scaled synthetic MiniCPM5+DSpark bench (< 100 MB)")
    ap.add_argument("--modes", default="m1,dspark", help="Comma-separated modes: m1, m1_s, dspark, dspark_s")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--prompts", default="0,1,2")
    ap.add_argument("--prompts-file", default="", help="Optional JSONL ({'prompt': ...}) or line-per-prompt file")
    ap.add_argument("--expert-budget-mb", default="auto", help="'auto', 'full', or integer MB (e.g. 5500)")
    ap.add_argument("--ssd-embed", action="store_true", default=True)
    ap.add_argument("--no-ssd-embed", dest="ssd_embed", action="store_false")
    ap.add_argument("--kv-bits", type=int, choices=[8, 16], default=16)
    ap.add_argument("--confidence-threshold", type=float, default=0.3)
    ap.add_argument("--max-draft", type=int, default=None)
    ap.add_argument("--lm-head-bits", type=int, choices=[4, 8, 16], default=16)
    ap.add_argument("--draft-lm-head-bits", type=int, choices=[4, 8, 16], default=None)
    ap.add_argument("--kl-mu", type=float, default=None)
    ap.add_argument("--measure-kl", action="store_true")
    ap.add_argument("--mlx-cap-mb", type=int, default=7800)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    args = ap.parse_args()

    if not args.synthetic_15b and not args.model:
        ap.error("Provide --model <dir> or --synthetic-15b")

    import mlx.core as mx
    from minicpm5.spec.dspark import generate_dspark, generate_plain, load_dspark

    budget = parse_expert_budget(args.expert_budget_mb)
    so0 = swapouts_mb()
    t0 = time.perf_counter()

    tokenizer = None
    load_info: dict[str, Any] = {}
    if args.synthetic_15b:
        cap_cache(mb=128, limit_gb=4.0)
        model, drafter = _build_synthetic_pair("15b_micro")
        load_info = {"synthetic_15b_micro": True}
    else:
        need_gb = 7.6 if budget != "full" else 9.4
        ram_gate(need_gb, "minicpm5 bench")
        cap_cache(mb=256, limit_gb=args.mlx_cap_mb * 2**20 / 1e9)
        red_only_watchdog(red_s=5.0)
        from transformers import AutoTokenizer
        from minicpm5.model import load_fast

        model_dir = Path(args.model).expanduser()
        model, tokenizer = load_fast(
            model_dir,
            ssd_embed=args.ssd_embed,
            expert_budget_mb=budget,
            fuse=True,
            lm_head_bits=args.lm_head_bits,
            lora_paths=args.lora or None,
        )
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
        load_info = getattr(model, "load_info", {})
        drafter = (
            load_dspark(
                args.dspark,
                target_model=model,
                draft_lm_head_bits=args.draft_lm_head_bits,
            )
            if args.dspark
            else None
        )

    peak_fp = phys_footprint_mb()
    print(
        json.dumps(
            {
                "event": "loaded",
                "load_s": round(time.perf_counter() - t0, 2),
                "active_mb": round(mx.get_active_memory() / (1024 * 1024), 1),
                "phys_footprint_mb": round(peak_fp, 1),
                "pressure": pressure(),
                "info": load_info,
            }
        ),
        flush=True,
    )

    # Build prompt token lists
    if args.prompts_file:
        pf = Path(args.prompts_file).expanduser()
        raw_prompts = [
            json.loads(line)["prompt"] if line.startswith("{") else line
            for line in (l.strip() for l in pf.read_text().splitlines())
            if line
        ]
        prompt_texts = list(enumerate(raw_prompts))
    else:
        prompt_texts = [(int(i), BENCH_PROMPTS[int(i)]) for i in args.prompts.split(",") if i.strip()]

    encoded_prompts: list[tuple[int, list[int]]] = []
    for idx, txt in prompt_texts:
        if tokenizer is not None:
            msgs = [{"role": "user", "content": txt}]
            if getattr(tokenizer, "chat_template", None):
                try:
                    ids = tokenizer.apply_chat_template(
                        msgs, add_generation_prompt=True, enable_thinking=args.enable_thinking, tokenize=True
                    )
                except TypeError:
                    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
                if isinstance(ids, dict) and "input_ids" in ids:
                    ids = ids["input_ids"]
                elif hasattr(ids, "input_ids"):
                    ids = ids.input_ids
                if ids and isinstance(ids[0], list):
                    ids = ids[0]
                encoded_prompts.append((idx, [int(x) for x in ids]))
            else:
                encoded_prompts.append((idx, [int(x) for x in tokenizer.encode(txt)]))
        else:
            # Deterministic synthetic token sequence
            rng = np.random.default_rng(1000 + idx)
            ids = rng.integers(10, model.config.vocab_size - 10, size=32).tolist()
            encoded_prompts.append((idx, ids))

    # Warmup pass (discarded so JIT kernel compilation doesn't skew timings)
    warm_ids = encoded_prompts[0][1][:16]
    generate_plain(model, warm_ids, max_new_tokens=8, temperature=0.0, kv_bits=args.kv_bits)
    if drafter is not None:
        generate_dspark(
            model, drafter, warm_ids, max_new_tokens=8, temperature=0.0, kv_bits=args.kv_bits
        )

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    summary: dict[str, Any] = {}

    for mode in modes:
        use_dspark = mode.startswith("dspark")
        sampled = mode.endswith("_s") or mode.startswith("s")
        temp = 0.7 if sampled else 0.0
        if use_dspark and drafter is None:
            print(json.dumps({"event": "skip", "mode": mode, "reason": "no --dspark provided"}), flush=True)
            continue

        mode_tps: list[float] = []
        mode_acc: list[float] = []
        mode_kld: list[float] = []

        for pidx, p_ids in encoded_prompts:
            mx.random.seed(1234 + pidx)
            if use_dspark:
                assert drafter is not None
                st = generate_dspark(
                    model,
                    drafter,
                    p_ids,
                    max_new_tokens=args.tokens,
                    max_draft=args.max_draft,
                    confidence_threshold=args.confidence_threshold,
                    temperature=temp,
                    top_k=20,
                    top_p=0.95,
                    kl_mu=args.kl_mu,
                    measure_kl=args.measure_kl,
                    seed=99 + pidx,
                    kv_bits=args.kv_bits,
                )
            else:
                st = generate_plain(
                    model,
                    p_ids,
                    max_new_tokens=args.tokens,
                    temperature=temp,
                    top_k=20,
                    top_p=0.95,
                    seed=99 + pidx,
                    kv_bits=args.kv_bits,
                )

            fp = phys_footprint_mb()
            peak_fp = max(peak_fp, fp)
            mode_tps.append(st.decode_tps)
            mode_acc.append(st.mean_accept_len)
            if st.mean_kld is not None:
                mode_kld.append(st.mean_kld)

            h_tok = hashlib.md5(json.dumps(st.token_ids).encode()).hexdigest()[:10]
            rec = {
                "event": "run",
                "mode": mode,
                "prompt": pidx,
                "prompt_tokens": st.prompt_tokens,
                "gen_tokens": st.gen_tokens,
                "decode_tps": round(st.decode_tps, 2),
                "prompt_tps": round(st.prompt_tps, 1),
                "accept_per_round": round(st.mean_accept_len, 3),
                "rounds": st.rounds,
                "kld": round(st.mean_kld, 6) if st.mean_kld is not None else None,
                "phys_footprint_mb": round(fp, 1),
                "swapout_mb": round(swapouts_mb() - so0, 1),
                "pressure": pressure(),
                "les": model._les_bank.stats() if model._les_bank is not None else None,
                "tokens_md5": h_tok,
            }
            print(json.dumps(rec), flush=True)

        summary[mode] = {
            "tps": _percentiles(mode_tps),
            "accept_per_round_mean": round(statistics.mean(mode_acc), 3) if mode_acc else 0.0,
            "kld_mean": round(statistics.mean(mode_kld), 6) if mode_kld else None,
        }

    print(
        json.dumps(
            {
                "event": "summary",
                "modes": summary,
                "peak_phys_footprint_mb": round(peak_fp, 1),
                "total_swapout_mb": round(swapouts_mb() - so0, 1),
                "pressure": pressure(),
                "les": model._les_bank.stats() if model._les_bank is not None else None,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
