# minicpm5-fast — Standalone MLX + Metal 4 Engine for MiniCPM5-15B-A2.5B

Standalone Apple Silicon (M5 / 16 GB) inference engine for **`openbmb/MiniCPM5-15B-A2.5B-MLX`**
(with optional **`nokeepai/MiniCPM5-15B-A2.5B-Unbound-LoRA`** Stage 3 + Stage 4 merge) and
**`openbmb/MiniCPM5-15B-A2.5B-DSpark`** 5-layer block-parallel speculative decoding.

## Architecture & M5 Roofline Math

| Component | Spec | Active / token (M=1) |
|---|---|---|
| Backbone | 28 layers (`H=2048`, 32 Q / 2 KV heads, `head_dim=128`, gated attention) | 28 KB/tok FP16 KV |
| Layer 0 | Dense SwiGLU (`I=8192`), 4-bit g128 | ~26 MB |
| Layers 1..27 | 160 routed experts (`I=512`, top-16 sigmoid+bias `×3.66`) + 1 shared expert | 16/160 experts (~1.63 MB each) |
| Total active bytes (M=1) | Attn + L0 + shared + 27×16 experts + BF16 `lm_head` | **~1.48 GB/tok** |
| M5 measured bandwidth | ~114–153 GB/s unified DRAM | **~65–80 tok/s plain (M=1)** |
| With DSpark (`block_size=7`, 4-bit g64 ~240 MB) | Mean accept 3.4–4.1 tok/round, pre-sorted `gather_qmm` | **75–140+ tok/s** |

### Key Metal 4 / MLX 0.32 Optimizations
1. **`fused_router_topk`**: 1-launch 32-lane simdgroup-register Metal kernel (zero barriers) computing `sigmoid(logits) + e_score_correction_bias`, exact deterministic top-16, normalization, and `× 3.66` scaling.
2. **`presorted_moe_forward`**: Sorts `(row, k)` expert assignments by expert ID for `M >= 2` DSpark verify batches and dispatches `mx.gather_qmm(..., sorted_indices=True)` so each active expert's 4-bit weight is read **once** across verify rows.
3. **Co-input projection fusion (`load_fast`)**: Fuses `q_proj + k_proj + v_proj` (28 layers) and dense/shared `gate_proj + up_proj` + `fused_swiglu` Metal kernel (`-84` kernel launches/pass).
4. **`fused_filt_sparse` + `kl_walk`**: 1-pass online-softmax sparse top-k/top-p/temperature sampler (`< 0.25 ms` on vocab 130,560) feeding exact `KL=0` or KKT KL-optimal (`--kl-mu`) speculative sampling.
5. **Contiguous pre-allocated FP16 KV (`28 KB/tok`)** with O(1) speculative rollback + optional **Q8 KV** (`--kv-bits 8`, `~15 KB/tok`) for >32K context.

## RAM Profiles (16 GB Apple Silicon Safe)

| Profile | Config | Peak `phys_footprint` | Notes |
|---|---|---|---|
| **LES Safe (default on 16 GB)** | `--ssd-embed --expert-budget-mb 5500` + 4-bit DSpark | **~7.5–7.8 GB** | Streams 535 MB `embed_tokens` via 4K-row LRU (`SSDEmbedding`); caches ~78% of 4,320 experts on GPU with `F_NOCACHE` pread + decayed-LFU + L+1 prefetch-routing |
| **Full Resident (quiet 16 GB / 24+ GB)** | `--ssd-embed --expert-budget-mb full` + 4-bit DSpark | **~9.2 GB** | 100% resident experts, zero SSD reads during decode |

Memory guard (`minicpm5/guard.py`): enforces `>= 2.5 GiB` macOS reserve before launch, caps MLX buffer cache to `256 MB`, **never** calls `set_wired_limit`, and runs a 5 s sustained-CRITICAL / runaway-swap watchdog.

## Quickstart Commands

### 1. Streaming Merge of Unbound LoRA (Stage 3 SFT + Stage 4 DPO, `<= 2 GB` Peak RAM)
```bash
~/.local/bonsai-venv/bin/python -I minicpm5-fast/minicpm5/merge_lora.py \
  --base ~/models/MiniCPM5-15B-A2.5B-MLX \
  --lora ~/models/MiniCPM5-15B-A2.5B-Unbound-LoRA/01_s3_sft_r32_lr6e5.safetensors \
  --lora ~/models/MiniCPM5-15B-A2.5B-Unbound-LoRA/02_s4_dpo_b10_lr25e5.safetensors \
  --out ~/models/MiniCPM5-15B-A2.5B-Unbound-MLX
```

### 2. Quantize DSpark Drafter (857 MB BF16 -> ~240 MB 4-bit g64)
```bash
~/.local/bonsai-venv/bin/python -I minicpm5-fast/minicpm5/quantize_dspark.py \
  --src ~/models/MiniCPM5-15B-A2.5B-DSpark \
  --out ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit
```

### 3. Benchmark (Plain M=1 vs DSpark + Confidence Threshold 0.3)
```bash
~/.local/bonsai-venv/bin/python -I minicpm5-fast/bench/bench.py \
  --model ~/models/MiniCPM5-15B-A2.5B-Unbound-MLX \
  --dspark ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit \
  --modes m1,dspark --expert-budget-mb 5500 --confidence-threshold 0.3 --tokens 256
```

### 4. Serve OpenAI API & Chat
```bash
# Terminal 1
~/.local/bonsai-venv/bin/python -I minicpm5-fast/minicpm5/server.py \
  --model ~/models/MiniCPM5-15B-A2.5B-Unbound-MLX \
  --dspark ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit \
  --port 8115 --expert-budget-mb 5500 --confidence-threshold 0.3

# Terminal 2
~/.local/bonsai-venv/bin/python -I minicpm5-fast/minicpm5/chat.py --url http://127.0.0.1:8115
```

### 5. Run Test Suite (Lightweight, < 100 MB GPU)
```bash
~/.local/bonsai-venv/bin/python -I -m pytest minicpm5-fast/tests/
```
