# minicpm5-fast — Standalone MLX + Metal 4 Engine for MiniCPM5-15B-A2.5B

Standalone Apple Silicon (16 GB M5, Metal 4) inference engine for **`openbmb/MiniCPM5-15B-A2.5B-MLX`**
with **runtime in-RAM merged `nokeepai/MiniCPM5-15B-A2.5B-Unbound-LoRA`** (Stage 3 SFT + Stage 4 DPO —
zero extra disk, zero extra resident RAM) and **`openbmb/MiniCPM5-15B-A2.5B-DSpark`** 5-layer
block-parallel speculative decoding.

## Verified Performance (16 GB Apple M5 alongside VS Code + Chrome)

| Configuration | Throughput | Peak `phys_footprint` | Memory Pressure / Swap | Fidelity |
|---|---:|---:|---|---|
| **Plain `M=1` (Q8 / Q4 `lm_head`, Zero-Sync)** | **66.4 / 72.7 tok/s** | 5.6–5.9 GB | `P=1` green, `0 MB` swap | — |
| **DSpark-4bit + 96K Draft Vocab + Unbound LoRA S3+S4 (`4400 MB`, `--kl-mu 0.85`)** | **98.9 p50 / 98.6 mean / 115.0 p95 / 117.7–129.0 max tok/s** | **6.19–6.45 GB** | `P=1` green, `0 MB` decode swap | Live `spec_kld ≈ 0.031–0.034` |
| **Strict KLD Profile (`6×160 + 21×96`, Q8 `lm_head`, Zero-Sync `0.0 MB` SSD)** | **87–101 tok/s** | **6.21–6.50 GB** | `P=1` green, `0 MB` decode swap | **Unseen `KLD = 0.04617` (`≤ 0.05`), `top-1 = 92.1%`** |

## Architecture & Key Metal 4 / MLX 0.32 Optimizations

| Component | Spec | Active / token (M=1) |
|---|---|---|
| Backbone | 28 layers (`H=2048`, 32 Q / 2 KV heads, `head_dim=128`, gated attention) | 28 KiB/tok FP16/BF16 KV |
| Layer 0 | Dense SwiGLU (`I=8192`), 4-bit g128 | ~28 MB |
| Layers 1..27 | 160 routed experts (`I=512`, top-16 sigmoid+bias `×3.66`, `1.59 MB`/expert) + 1 shared expert | 16/160 experts (~688 MB/tok) |
| Embeddings & Head | `SSDEmbedding` (`~16 MB` LRU, `-535 MB` RAM, bit-exact) + `Q8` `lm_head` (`284 MB`, `2.53 ms` at `M=5`) | `1.48 GB/tok` total active |
| Drafter | `DSpark-4bit` (`230 MB` 4-bit g64) + `draft_vocab_96k.json` (`106 MB` 4-bit head, 100% pure-ASCII coverage) | `5.39–6.33 ms/draft` |

1. **Front-Loaded Zero-Sync LES Bank (`minicpm5/les.py`):** Per-layer KLD ablation showed early layers `L1, L2, L3, L6, L7, L8` drive >80% of expert-drop error. `build_front_loaded_slots_map()` keeps those 6 critical layers `160/160` resident and distributes remaining slots evenly (`21×96` → unseen **`KLD = 0.04617`** with `0.0 MB` decode SSD reads and zero CPU-GPU syncs).
2. **Zero-Sync Prefill Capture & Parallel Incremental Promotion (`promote_from_counts`):** Captures prompt routing during prefill without redundant cold merges, then swaps only newly active prompt experts into the GPU bank in parallel (`~300–475 ms`) with per-layer Metal CoW buffer flushing (`set_cache_limit(0)`).
3. **Runtime In-RAM Unbound LoRA Merger (`minicpm5/lora.py`):** Holds only `~100 KB` metadata + `F_NOCACHE` file descriptors; merges Stage 3 SFT → BF16 → Stage 4 DPO → BF16 → 4-bit g128 directly on GPU in micro-batches of 8 (`~19.5 s` load, `0 MB` extra resident RAM, `0 GB` extra disk, 444/444 tensors matched).
4. **Custom Metal 4 Kernels (`minicpm5/kernels/ops.py`, `moe.py`):**
   - `fused_router_topk`: 1-launch 32-lane simdgroup-register sigmoid + bias top-16 + norm `×3.66` with cached pre-transposed BF16 router weights.
   - `presorted_moe_forward` & `sparse_cold_moe_forward`: Pre-sorted `mx.gather_qmm(..., sorted_indices=True)` for `M >= 2` verify + sparse cold-only dispatch.
   - 2-stage 64-block parallel Metal `fused_filt_sparse` sampler (`16,384` threads/row on 130K vocab) feeding exact `KL=0` or KKT KL-optimal (`--kl-mu`) `kl_walk`.
   - Co-input QKV and dense/shared Gate+Up fusion + native BF16 `fused_swiglu`.
5. **Zero-Sync DSpark-4bit Drafter (`minicpm5/spec/dspark.py`):** Fused QKV/MLP projections, 1 `mx.eval()` per draft block, `PreallocDSparkCtxCache`, adaptive draft-cap sizing, and 96K 100%-ASCII restricted 4-bit draft head (`draft_vocab_96k.json`, lossless full-vocab target verification).
6. **Hardened 16 GB Memory Guard (`minicpm5/guard.py`):** Preflight RAM gate (`≥ 2.5 GiB` reserve), MLX cache cap (`48–128 MB`), `1.5 s` CRITICAL pressure watchdog + `max_phys_gb` self-footprint cap, and automatic 16 GB full-load OOM protection.

## Quickstart Commands

### 1. Quantize DSpark Drafter (`818 MB` BF16 → `230 MB` 4-bit g64)
```bash
~/.local/bonsai-venv/bin/python -I minicpm5-fast/minicpm5/quantize_dspark.py \
  --src ~/models/MiniCPM5-15B-A2.5B-DSpark \
  --out ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit
```

### 2. Serve OpenAI API with Runtime In-RAM Unbound LoRA (Recommended — Zero Extra Disk!)
```bash
# Terminal 1 (auto-detects DSpark-4bit, hot_experts_stock.json, draft_vocab_96k.json, Q8 lm_head, front-loaded LES)
PYTHONPATH=minicpm5-fast ~/.local/bonsai-venv/bin/python -I -m minicpm5.server \
  --model ~/models/MiniCPM5-15B-A2.5B-MLX \
  --lora ~/models/MiniCPM5-15B-A2.5B-Unbound-LoRA \
  --port 8115 --expert-budget-mb 4450 --kl-mu 0.9 --confidence-threshold 0.20

# Memory preflight check only (no weights loaded)
PYTHONPATH=minicpm5-fast ~/.local/bonsai-venv/bin/python -I -m minicpm5.server \
  --preflight-json --expert-budget-mb 4450

# Terminal 2
~/.local/bonsai-venv/bin/python -I minicpm5-fast/minicpm5/chat.py --url http://127.0.0.1:8115
```
*(Optional offline streaming merge to disk via `minicpm5/merge_lora.py` is also supported if you have ≥ 10 GB spare disk.)*

### 3. Run Benchmarks & Unit Tests
```bash
# 37 unit tests (< 100 MB GPU, ~1.3 s)
PYTHONPATH=minicpm5-fast ~/.local/bonsai-venv/bin/python -m pytest minicpm5-fast/tests -q

# Standalone plain M=1 vs DSpark benchmark
~/.local/bonsai-venv/bin/python -I minicpm5-fast/bench/bench.py \
  --model ~/models/MiniCPM5-15B-A2.5B-MLX \
  --dspark ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit \
  --modes m1,dspark --expert-budget-mb 4450 --confidence-threshold 0.20 --tokens 256

# 10-category custom_bench suite (from workspace root, with runtime Unbound LoRA)
~/.local/bonsai-venv/bin/python custom_bench/run.py \
  --backend minicpm5 --difficulty easy --limit 1 \
  --temperature 0.6 --kl-mu 0.85 --confidence-threshold 0.15 --tokens 2048 --expert-budget-mb 4400
```
