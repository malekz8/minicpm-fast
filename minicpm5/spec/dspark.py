"""Exact 5-layer Qwen3DSparkModel block-parallel speculative drafter & verify loop.

Matches the verified 62-tensor BF16 / 138-tensor 4-bit schema of `openbmb/MiniCPM5-2B-DSpark`
and `openbmb/MiniCPM5-15B-A2.5B-DSpark`:
  - `fc.weight`: [H, len(target_layer_ids) * H]  (5-tap projector for [1, 7, 13, 19, 25])
  - `hidden_norm.weight`: [H]
  - `layers.{0..4}`: Qwen3 cross-context + bidirectional block attention with `q_norm`/`k_norm`,
    SiLU gated MLP (`gate_proj`, `up_proj`, `down_proj`), `input_layernorm`, `post_attention_layernorm`
  - `norm.weight`: [H]
  - `markov_head.markov_w1.weight`: [vocab_size, markov_rank]
  - `markov_head.markov_w2.weight`: [out_vocab_size, markov_rank]
  - `confidence_head.proj.{weight,bias}`: [1, H + markov_rank] (or [1, H])
  - Zero-sync lazy GPU Markov + confidence block drafting (1 `mx.eval()` per draft round)
  - Optional fused QKV & Gate+Up projections (`fuse_projections()`) and optional quantized
    draft-only `lm_head` (`draft_lm_head_bits=4` -> 3.7x lower drafter head bandwidth, KL=0!)
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..config import DSparkConfig
from ..kernels.ops import fused_filt_sparse, fused_swiglu
from ..kv import rollback_cache
from ..model import _fuse_linears
from .kl_walk import walk as kl_spec_walk


class DSparkCtxCache:
    """Pre-allocated append-only per-layer cache of roped context K and V for the DSpark drafter."""

    __slots__ = ("_k_buf", "_v_buf", "_offset", "_step")

    def __init__(self, step: int = 256) -> None:
        self._k_buf: mx.array | None = None
        self._v_buf: mx.array | None = None
        self._offset: int = 0
        self._step: int = int(step)

    @property
    def k(self) -> mx.array | None:
        return None if (self._k_buf is None or self._offset == 0) else self._k_buf[:, :, : self._offset, :]

    @property
    def v(self) -> mx.array | None:
        return None if (self._v_buf is None or self._offset == 0) else self._v_buf[:, :, : self._offset, :]

    def append(self, k: mx.array, v: mx.array) -> None:
        b, n_kv, s, d = k.shape
        need = self._offset + s
        if self._k_buf is None or need > self._k_buf.shape[2]:
            new_cap = ((need + self._step - 1) // self._step) * self._step
            new_k = mx.zeros((b, n_kv, new_cap, d), dtype=k.dtype)
            new_v = mx.zeros((b, n_kv, new_cap, d), dtype=v.dtype)
            if self._k_buf is not None and self._offset > 0:
                new_k[:, :, : self._offset, :] = self._k_buf[:, :, : self._offset, :]
                new_v[:, :, : self._offset, :] = self._v_buf[:, :, : self._offset, :]
            self._k_buf, self._v_buf = new_k, new_v
        self._k_buf[:, :, self._offset : need, :] = k
        self._v_buf[:, :, self._offset : need, :] = v
        self._offset = need

    def trim_to(self, length: int) -> None:
        if length < self._offset:
            self._offset = max(0, int(length))

    @property
    def length(self) -> int:
        return self._offset


class DSparkAttention(nn.Module):
    """Cross-context + block-parallel GQA with Qwen3 `q_norm` & `k_norm` + optional QKV/KV fusion."""

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.causal_block = bool(config.causal_block)

        h = config.hidden_size
        b = config.attention_bias
        self.q_proj = nn.Linear(h, self.n_heads * self.head_dim, bias=b)
        self.k_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=b)
        self.v_proj = nn.Linear(h, self.n_kv_heads * self.head_dim, bias=b)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, h, bias=b)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.rope = nn.RoPE(
            self.head_dim,
            traditional=config.rope_traditional,
            base=config.rope_theta,
        )
        self._fused_qkv: nn.Module | None = None
        self._fused_kv: nn.Module | None = None
        self._qkv_splits: tuple[int, int] = (
            self.n_heads * self.head_dim,
            (self.n_heads + self.n_kv_heads) * self.head_dim,
        )
        self._k_out: int = self.n_kv_heads * self.head_dim

    def fuse(self) -> bool:
        fqkv = _fuse_linears([self.q_proj, self.k_proj, self.v_proj])
        fkv = _fuse_linears([self.k_proj, self.v_proj])
        if fqkv is None or fkv is None:
            return False
        q_out = int(self.q_proj.weight.shape[0])
        k_out = int(self.k_proj.weight.shape[0])
        self._qkv_splits = (q_out, q_out + k_out)
        self._k_out = k_out
        self._fused_qkv = fqkv
        self._fused_kv = fkv
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        return True

    def _kv(self, x: mx.array) -> tuple[mx.array, mx.array]:
        b, s, _ = x.shape
        if self._fused_kv is not None:
            kv = self._fused_kv(x)
            k_raw = kv[..., : self._k_out]
            v_raw = kv[..., self._k_out :]
        else:
            k_raw = self.k_proj(x)
            v_raw = self.v_proj(x)
        k = self.k_norm(k_raw.reshape(b, s, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = v_raw.reshape(b, s, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def update_ctx(self, fused_ctx: mx.array, ctx_offset: int, cache: DSparkCtxCache) -> None:
        k, v = self._kv(fused_ctx)
        cache.append(self.rope(k, offset=ctx_offset), v)

    def attend(self, hidden: mx.array, block_offset: int, cache: DSparkCtxCache) -> mx.array:
        b, q_len, _ = hidden.shape
        if self._fused_qkv is not None:
            qkv = self._fused_qkv(hidden)
            s0, s1 = self._qkv_splits
            q_raw = qkv[..., :s0]
            k_raw = qkv[..., s0:s1]
            v_raw = qkv[..., s1:]
            q = self.q_norm(q_raw.reshape(b, q_len, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k_blk = self.k_norm(k_raw.reshape(b, q_len, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v_blk = v_raw.reshape(b, q_len, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        else:
            q = self.q_norm(
                self.q_proj(hidden).reshape(b, q_len, self.n_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            k_blk, v_blk = self._kv(hidden)

        q = self.rope(q, offset=block_offset)
        k_blk = self.rope(k_blk, offset=block_offset)

        if cache.k is not None:
            k = mx.concatenate([cache.k, k_blk], axis=2)
            v = mx.concatenate([cache.v, v_blk], axis=2)
        else:
            k, v = k_blk, v_blk

        mask = None
        if self.causal_block and q_len > 1:
            total = int(k.shape[2])
            ctx_len = total - q_len
            qpos = ctx_len + mx.arange(q_len)[:, None]
            kpos = mx.arange(total)[None, :]
            mask = (kpos <= qpos)[None, None]

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(b, q_len, -1))


class DSparkMLP(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        h, i = config.hidden_size, config.intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=config.mlp_bias)
        self.up_proj = nn.Linear(h, i, bias=config.mlp_bias)
        self.down_proj = nn.Linear(i, h, bias=config.mlp_bias)
        self._fused_gu: nn.Module | None = None

    def fuse(self) -> bool:
        fused = _fuse_linears([self.gate_proj, self.up_proj])
        if fused is None:
            return False
        self._fused_gu = fused
        self.gate_proj = None
        self.up_proj = None
        return True

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gu is not None:
            return self.down_proj(fused_swiglu(self._fused_gu(x)))
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DSparkDecoderLayer(nn.Module):
    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.self_attn = DSparkAttention(config)
        self.mlp = DSparkMLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def __call__(self, x: mx.array, block_offset: int, cache: DSparkCtxCache) -> mx.array:
        h = x + self.self_attn.attend(self.input_layernorm(x), block_offset, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


class VanillaMarkov(nn.Module):
    """Low-rank previous-token transition head: logits += markov_w2(markov_w1[prev_token])."""

    def __init__(self, vocab_size: int, out_vocab_size: int, rank: int):
        super().__init__()
        self.markov_w1 = nn.Embedding(vocab_size, rank)
        self.markov_w2 = nn.Linear(rank, out_vocab_size, bias=False)

    def prev_embeddings(self, token_ids: mx.array) -> mx.array:
        return self.markov_w1(token_ids)

    def step_bias(self, token_ids: mx.array) -> mx.array:
        return self.markov_w2(self.markov_w1(token_ids))


class DSparkConfidenceHead(nn.Module):
    def __init__(self, hidden_size: int, markov_rank: int, with_markov: bool = True):
        super().__init__()
        self.with_markov = bool(with_markov)
        in_dim = hidden_size + (markov_rank if self.with_markov else 0)
        self.proj = nn.Linear(in_dim, 1, bias=True)

    def __call__(self, hidden: mx.array, markov_emb: mx.array | None = None) -> mx.array:
        feats = (
            mx.concatenate([hidden, markov_emb], axis=-1)
            if (self.with_markov and markov_emb is not None)
            else hidden
        )
        return self.proj(feats).squeeze(-1).astype(mx.float32)


class DSparkDraftModel(nn.Module):
    """Standalone 5-layer Qwen3DSparkModel matching MiniCPM5 DSpark checkpoints 1:1."""

    def __init__(self, config: DSparkConfig):
        super().__init__()
        self.config = config
        self.fc = nn.Linear(
            len(config.target_layer_ids) * config.hidden_size,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = [DSparkDecoderLayer(config) for _ in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.markov_head = (
            VanillaMarkov(config.vocab_size, config.out_vocab_size, config.markov_rank)
            if config.markov_rank > 0
            else None
        )
        self.confidence_head = (
            DSparkConfidenceHead(
                config.hidden_size,
                config.markov_rank,
                with_markov=config.confidence_head_with_markov and config.markov_rank > 0,
            )
            if config.enable_confidence_head
            else None
        )

        self._embed_fn: Callable[[mx.array], mx.array] | None = None
        self._lm_head_fn: Callable[[mx.array], mx.array] | None = None
        self._draft_lm_head: nn.Module | None = None
        self._draft_to_target: mx.array | None = None
        self.fused: bool = False

    def fuse_projections(self) -> dict[str, int]:
        """Fuse QKV/KV and Gate+Up projections across all DSpark layers."""
        qkv_n = sum(1 for ly in self.layers if ly.self_attn.fuse())
        gu_n = sum(1 for ly in self.layers if ly.mlp.fuse())
        self.fused = True
        return {"dspark_qkv_fused": qkv_n, "dspark_gate_up_fused": gu_n}

    def bind(
        self,
        target_model: Any,
        *,
        draft_lm_head_bits: int | None = None,
        draft_vocab: list[int] | str | Path | None = None,
    ) -> "DSparkDraftModel":
        """Bind target's embed_tokens (supports SSDEmbedding!) and lm_head.

        - `draft_lm_head_bits=4` (or `8`) builds a quantized draft-only copy of
          `target_model.lm_head` (~142 MB full / ~71 MB at 64K vocab vs 535 MB BF16).
        - `draft_vocab` (list of target token IDs or path to JSON with `{"ids": [...]}`)
          restricts ONLY the drafter's `lm_head` and `markov_w2` to those rows (~2x faster
          drafting, -71 MB RAM), while target verification stays 100% lossless on full vocab!
        """
        if hasattr(target_model, "model") and hasattr(target_model.model, "embed"):
            self._embed_fn = target_model.model.embed
        elif hasattr(target_model, "embed_tokens"):
            self._embed_fn = target_model.embed_tokens
        else:
            raise AttributeError("Target model exposes neither model.embed nor embed_tokens")

        vocab_idx: mx.array | None = None
        if draft_vocab is not None:
            if isinstance(draft_vocab, (str, Path)):
                raw_v = json.loads(Path(draft_vocab).expanduser().read_text())
                ids_list = raw_v["ids"] if isinstance(raw_v, dict) else raw_v
            else:
                ids_list = list(draft_vocab)
            vocab_idx = mx.array([int(x) for x in ids_list], dtype=mx.int32)
            self._draft_to_target = vocab_idx
            mx.eval(vocab_idx)

            # Slice markov_w2 to match the restricted draft output vocabulary
            if self.markov_head is not None and hasattr(self.markov_head, "markov_w2"):
                mw2 = self.markov_head.markov_w2
                if int(mw2.weight.shape[0]) != int(vocab_idx.size):
                    if isinstance(mw2, nn.QuantizedLinear):
                        mw2.weight = mw2.weight[vocab_idx]
                        mw2.scales = mw2.scales[vocab_idx]
                        if getattr(mw2, "biases", None) is not None:
                            mw2.biases = mw2.biases[vocab_idx]
                        mx.eval(mw2.weight, mw2.scales)
                        if getattr(mw2, "biases", None) is not None:
                            mx.eval(mw2.biases)
                    elif isinstance(mw2, nn.Linear):
                        mw2.weight = mw2.weight[vocab_idx]
                        mx.eval(mw2.weight)
                    mx.clear_cache()

        if (
            (draft_lm_head_bits in (4, 8) or vocab_idx is not None)
            and hasattr(target_model, "lm_head")
            and isinstance(target_model.lm_head, (nn.Linear, nn.QuantizedLinear))
        ):
            lm = target_model.lm_head
            eff_bits = draft_lm_head_bits if draft_lm_head_bits in (4, 8) else 4
            if isinstance(lm, nn.QuantizedLinear):
                if vocab_idx is None and lm.bits == eff_bits:
                    q_head = lm
                else:
                    if vocab_idx is not None:
                        w_sub = lm.weight[vocab_idx]
                        s_sub = lm.scales[vocab_idx]
                        b_sub = lm.biases[vocab_idx] if getattr(lm, "biases", None) is not None else None
                        if lm.bits == eff_bits:
                            out_d = int(vocab_idx.size)
                            in_d = int(s_sub.shape[-1]) * lm.group_size
                            q_head = nn.QuantizedLinear(
                                in_d, out_d, bias=False, group_size=lm.group_size, bits=lm.bits, mode=lm.mode
                            )
                            q_head.weight, q_head.scales, q_head.biases = w_sub, s_sub, b_sub
                            mx.eval(q_head.weight, q_head.scales)
                            if b_sub is not None:
                                mx.eval(q_head.biases)
                        else:
                            # Micro-batch dequant->requant in chunks of 16384 rows to keep peak RAM < 100 MB
                            n_tot = int(vocab_idx.size)
                            in_d = int(s_sub.shape[-1]) * lm.group_size
                            qw_l, qs_l, qb_l = [], [], []
                            for st_r in range(0, n_tot, 16384):
                                ed_r = min(st_r + 16384, n_tot)
                                w_c = mx.dequantize(
                                    w_sub[st_r:ed_r],
                                    s_sub[st_r:ed_r],
                                    b_sub[st_r:ed_r] if b_sub is not None else None,
                                    group_size=lm.group_size,
                                    bits=lm.bits,
                                    mode=lm.mode,
                                )
                                c_w, c_s, c_b = mx.quantize(w_c, group_size=64, bits=eff_bits)
                                mx.eval(c_w, c_s, c_b)
                                qw_l.append(c_w); qs_l.append(c_s); qb_l.append(c_b)
                                del w_c
                            q_head = nn.QuantizedLinear(in_d, n_tot, bias=False, group_size=64, bits=eff_bits)
                            q_head.weight = mx.concatenate(qw_l, axis=0)
                            q_head.scales = mx.concatenate(qs_l, axis=0)
                            q_head.biases = mx.concatenate(qb_l, axis=0)
                            mx.eval(q_head.weight, q_head.scales, q_head.biases)
                            del w_sub, s_sub, b_sub, qw_l, qs_l, qb_l
                            prev_c = mx.set_cache_limit(0); mx.clear_cache(); mx.set_cache_limit(prev_c)
                    else:
                        w = mx.dequantize(lm.weight, lm.scales, lm.biases, group_size=lm.group_size, bits=lm.bits, mode=lm.mode)
                        out_d, in_d = int(w.shape[0]), int(w.shape[1])
                        q_head = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=64, bits=eff_bits)
                        qw, qs, qb = mx.quantize(w, group_size=64, bits=eff_bits)
                        q_head.weight, q_head.scales, q_head.biases = qw, qs, qb
                        mx.eval(qw, qs, qb)
                        del w
                        mx.clear_cache()
            else:
                w = lm.weight[vocab_idx] if vocab_idx is not None else lm.weight
                out_d, in_d = int(w.shape[0]), int(w.shape[1])
                q_head = nn.QuantizedLinear(in_d, out_d, bias=False, group_size=64, bits=eff_bits)
                qw, qs, qb = mx.quantize(w, group_size=64, bits=eff_bits)
                q_head.weight, q_head.scales, q_head.biases = qw, qs, qb
                mx.eval(qw, qs, qb)
                if vocab_idx is not None:
                    del w
                    mx.clear_cache()
            self._draft_lm_head = q_head
            scale = float(getattr(target_model, "logit_scale", 1.0))
            self._lm_head_fn = (
                (lambda h, _qh=q_head, _sc=scale: _qh(h / _sc))
                if scale != 1.0
                else q_head
            )
        elif hasattr(target_model, "project_logits"):
            self._lm_head_fn = target_model.project_logits
        elif hasattr(target_model, "lm_head") and target_model.lm_head is not None:
            self._lm_head_fn = target_model.lm_head
        else:
            raise AttributeError("Target model exposes neither project_logits nor lm_head")
        return self

    def set_draft_vocab_map(self, d2t_offsets: mx.array) -> None:
        n = int(d2t_offsets.size)
        self._draft_to_target = mx.arange(n, dtype=mx.int32) + d2t_offsets.astype(mx.int32)

    def to_target_ids(self, draft_ids: mx.array) -> mx.array:
        if self._draft_to_target is None:
            return draft_ids
        return self._draft_to_target[draft_ids]

    def make_ctx_cache(self) -> list[DSparkCtxCache]:
        return [DSparkCtxCache() for _ in self.layers]

    def fuse_target(self, target_hidden_cat: mx.array) -> mx.array:
        return self.hidden_norm(self.fc(target_hidden_cat))

    def update_context(
        self,
        target_hidden_cat: mx.array,
        ctx_offset: int,
        ctx_caches: list[DSparkCtxCache],
    ) -> None:
        fused = self.fuse_target(target_hidden_cat)
        for layer, cache in zip(self.layers, ctx_caches):
            layer.self_attn.update_ctx(fused, ctx_offset, cache)

    def backbone(
        self,
        input_ids: mx.array,
        block_offset: int,
        ctx_caches: list[DSparkCtxCache],
    ) -> mx.array:
        if self._embed_fn is None:
            raise RuntimeError("Call drafter.bind(target_model) before drafting.")
        h = self._embed_fn(input_ids)
        for layer, cache in zip(self.layers, ctx_caches):
            h = layer(h, block_offset, cache)
        return self.norm(h)

    def compute_logits(self, hidden: mx.array) -> mx.array:
        if self._lm_head_fn is None:
            raise RuntimeError("Call drafter.bind(target_model) before drafting.")
        logits = self._lm_head_fn(hidden)
        if self.config.final_logit_softcapping is not None:
            sc = float(self.config.final_logit_softcapping)
            logits = mx.tanh(logits / sc) * sc
        return logits

    def confidence_probs(
        self,
        draft_hidden: mx.array,
        prev_token_ids: mx.array,
    ) -> mx.array | None:
        """Compute per-position acceptance confidence sigmoid probabilities `[k]`."""
        if self.confidence_head is None:
            return None
        m_emb = (
            self.markov_head.prev_embeddings(prev_token_ids)
            if (self.confidence_head.with_markov and self.markov_head is not None)
            else None
        )
        return mx.sigmoid(self.confidence_head(draft_hidden, m_emb))

    def draft_block(
        self,
        anchor_token: int,
        block_offset: int,
        ctx_caches: list[DSparkCtxCache],
        *,
        max_draft: int | None = None,
        temperature: float = 0.0,
        top_k: int = 20,
        top_p: float = 0.95,
        confidence_threshold: float = 0.3,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[int], mx.array | None, mx.array | None, list[float] | None]:
        """Run one parallel DSpark block pass with **zero mid-block GPU syncs** (1 eval/round).

        - Greedy (`temperature == 0`): builds all `cap` Markov argmax steps + confidence head
          in one lazy GPU graph, then calls a single `mx.eval()`.
        - Sampled (`temperature > 0`): pre-draws `cap` uniform scalars on CPU, executes all `cap`
          `fused_filt_sparse` + GPU inverse-CDF draws + confidence head in one lazy GPU graph,
          then calls a single `mx.eval()`.
        - Confidence truncation: cumulative survival `surv *= conf[i]`, keeping >= 1 token.
        """
        bs = int(self.config.block_size)
        s0 = int(self.config.logits_start)
        cap = (
            self.config.max_draft
            if max_draft is None
            else max(1, min(int(max_draft), self.config.max_draft))
        )

        block_ids = mx.array(
            [[int(anchor_token)] + [int(self.config.mask_token_id)] * (bs - 1)],
            dtype=mx.int32,
        )
        block_hidden = self.backbone(block_ids, block_offset, ctx_caches)
        pred_hidden = block_hidden[0, s0 : s0 + cap, :]  # [cap, H]
        base_logits = self.compute_logits(pred_hidden)    # [cap, V_out]

        prev = mx.array([int(anchor_token)], dtype=mx.int32)
        prev_list: list[mx.array] = []
        tok_list: list[mx.array] = []
        q_ids_list: list[mx.array] = []
        q_w_list: list[mx.array] = []

        if temperature <= 0.0:
            for i in range(cap):
                prev_list.append(prev)
                step_logits = base_logits[i]
                if self.markov_head is not None:
                    step_logits = step_logits + self.markov_head.step_bias(prev)[0]
                nxt = self.to_target_ids(mx.argmax(step_logits, axis=-1, keepdims=True).astype(mx.int32))
                tok_list.append(nxt)
                prev = nxt
        else:
            eff_k = min(max(1, int(top_k)) if top_k > 0 else 20, int(base_logits.shape[-1]))
            gen = rng if rng is not None else np.random.default_rng()
            u_vals = mx.array(gen.random(cap, dtype=np.float32), dtype=mx.float32)
            for i in range(cap):
                prev_list.append(prev)
                step_logits = base_logits[i]
                if self.markov_head is not None:
                    step_logits = step_logits + self.markov_head.step_bias(prev)[0]
                qi, qw = fused_filt_sparse(step_logits[None, :], top_k=eff_k, top_p=top_p, temp=temperature)
                if self._draft_to_target is not None:
                    qi = self.to_target_ids(qi)
                cdf = mx.cumsum(qw[0], axis=-1)
                slot = mx.sum((cdf < u_vals[i]).astype(mx.int32))
                slot = mx.minimum(slot, mx.array(eff_k - 1, dtype=mx.int32))
                nxt = qi[0, slot].reshape(1).astype(mx.int32)
                tok_list.append(nxt)
                q_ids_list.append(qi[0])
                q_w_list.append(qw[0])
                prev = nxt

        draft_arr = mx.concatenate(tok_list, axis=0)
        want_conf = confidence_threshold > 0.0 and self.confidence_head is not None
        confs_arr = self.confidence_probs(pred_hidden, mx.concatenate(prev_list, axis=0)) if want_conf else None
        q_ids_stack = mx.stack(q_ids_list, axis=0) if q_ids_list else None
        q_w_stack = mx.stack(q_w_list, axis=0) if q_w_list else None

        # ONE single GPU sync for the entire draft block!
        eval_items = [draft_arr]
        if confs_arr is not None:
            eval_items.append(confs_arr)
        if q_ids_stack is not None and q_w_stack is not None:
            eval_items.extend([q_ids_stack, q_w_stack])
        mx.eval(*eval_items)

        draft_tokens = [int(x) for x in draft_arr.tolist()]
        confs_list: list[float] | None = None
        if confs_arr is not None:
            confs_list = [float(x) for x in confs_arr.tolist()]
            surv = 1.0
            keep = 0
            for i, c in enumerate(confs_list):
                surv *= c
                if surv < confidence_threshold:
                    break
                keep = i + 1
            keep = max(1, keep)
            draft_tokens = draft_tokens[:keep]
            if q_ids_stack is not None and q_w_stack is not None:
                q_ids_stack = q_ids_stack[:keep]
                q_w_stack = q_w_stack[:keep]

        return draft_tokens, q_ids_stack, q_w_stack, confs_list

    def sanitize(self, weights: Mapping[str, mx.array]) -> dict[str, mx.array]:
        out: dict[str, mx.array] = {}
        for k, v in weights.items():
            nk = k[6:] if k.startswith("model.") else k
            if nk in ("d2t", "t2d"):
                continue
            out[nk] = v
        return out


def load_dspark(
    model_dir: str | Path,
    *,
    target_model: Any = None,
    fuse: bool = True,
    draft_lm_head_bits: int | None = None,
    draft_vocab: list[int] | str | Path | None = None,
) -> DSparkDraftModel:
    """Load a BF16 or 4-bit quantized DSpark checkpoint (`config.json` + `model.safetensors`)."""
    d = Path(model_dir).expanduser()
    config = DSparkConfig.from_file(d)
    drafter = DSparkDraftModel(config)

    sf_path = d / "model.safetensors"
    if not sf_path.exists():
        shards = sorted(d.glob("*.safetensors"))
        if not shards:
            raise FileNotFoundError(f"No .safetensors files found in {d}")
        raw_weights: dict[str, mx.array] = {}
        for s in shards:
            raw_weights.update(mx.load(str(s)))
    else:
        raw_weights = mx.load(str(sf_path))

    d2t_key = "d2t" if "d2t" in raw_weights else ("model.d2t" if "model.d2t" in raw_weights else None)
    if config.draft_vocab_size is not None:
        if d2t_key is None:
            raise ValueError(
                f"DSpark config declares draft_vocab_size={config.draft_vocab_size} != vocab_size={config.vocab_size} "
                f"but checkpoint has no d2t mapping."
            )
        drafter.set_draft_vocab_map(raw_weights[d2t_key])

    clean = drafter.sanitize(raw_weights)

    has_quant = any(k.endswith(".scales") for k in clean)
    if has_quant:
        qcfg = config.quantization or {}
        bits = int(qcfg.get("bits", 4))
        gs = int(qcfg.get("group_size", 64))
        mode = str(qcfg.get("mode", "affine"))

        def _pred(path: str, module: nn.Module) -> bool:
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                return False
            return f"{path}.scales" in clean

        nn.quantize(drafter, group_size=gs, bits=bits, mode=mode, class_predicate=_pred)

    drafter.load_weights(list(clean.items()), strict=False)
    if fuse:
        drafter.fuse_projections()
    if target_model is not None:
        drafter.bind(target_model, draft_lm_head_bits=draft_lm_head_bits, draft_vocab=draft_vocab)
    mx.eval(drafter.parameters())
    return drafter


@dataclass
class DSparkStats:
    token_ids: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    gen_tokens: int = 0
    rounds: int = 0
    accept_lens: list[int] = field(default_factory=list)
    draft_lens: list[int] = field(default_factory=list)
    prefill_s: float = 0.0
    decode_s: float = 0.0
    kld_values: list[float] = field(default_factory=list)
    finish_reason: str = "length"

    @property
    def mean_accept_len(self) -> float:
        return (sum(self.accept_lens) / len(self.accept_lens)) if self.accept_lens else 0.0

    @property
    def decode_tps(self) -> float:
        return self.gen_tokens / max(self.decode_s, 1e-9)

    @property
    def prompt_tps(self) -> float:
        return self.prompt_tokens / max(self.prefill_s, 1e-9)

    @property
    def mean_kld(self) -> float | None:
        return (sum(self.kld_values) / len(self.kld_values)) if self.kld_values else None


def _sample_single(
    logits_row: mx.array,
    temperature: float,
    top_k: int,
    top_p: float,
    rng: np.random.Generator,
) -> int:
    if temperature <= 0.0:
        return int(mx.argmax(logits_row, axis=-1).item())
    eff_k = min(max(1, int(top_k)) if top_k > 0 else 20, int(logits_row.shape[-1]))
    ids, probs = fused_filt_sparse(logits_row[None, :], top_k=eff_k, top_p=top_p, temp=temperature)
    mx.eval(ids, probs)
    i_l = ids[0].tolist()
    p_l = probs[0].tolist()
    u = float(rng.random()) * sum(p_l)
    acc = 0.0
    pick = int(i_l[-1])
    for tid, w in zip(i_l, p_l):
        acc += w
        if u < acc:
            pick = int(tid)
            break
    return pick


def generate_plain(
    target_model: Any,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 20,
    top_p: float = 0.95,
    eos_ids: set[int] | None = None,
    seed: int = 42,
    kv_bits: int = 16,
    chunk_size: int = 512,
    on_token: Callable[[int], None] | None = None,
) -> DSparkStats:
    """Plain M=1 autoregressive generation (baseline comparison arm)."""
    rng = np.random.default_rng(seed)
    eos = set(eos_ids) if eos_ids is not None else set(target_model.config.eos_token_ids)
    cache = target_model.make_cache(kv_bits=kv_bits)

    t0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    logits, _ = target_model.prefill_chunked(inp, cache, chunk_size=chunk_size, capture_layers=None)
    t_pre = time.perf_counter()

    tok = _sample_single(logits[0, -1], temperature, top_k, top_p, rng)
    out: list[int] = [tok]
    if on_token is not None:
        on_token(tok)
    finish = "length"
    if tok in eos:
        finish = "stop"

    while len(out) < max_new_tokens and finish != "stop":
        step_logits = target_model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        mx.eval(step_logits)
        tok = _sample_single(step_logits[0, -1], temperature, top_k, top_p, rng)
        out.append(tok)
        if on_token is not None:
            on_token(tok)
        if tok in eos:
            finish = "stop"
            break

    t_end = time.perf_counter()
    return DSparkStats(
        token_ids=out,
        prompt_tokens=len(prompt_ids),
        gen_tokens=len(out),
        rounds=len(out),
        accept_lens=[1] * len(out),
        draft_lens=[0] * len(out),
        prefill_s=t_pre - t0,
        decode_s=max(t_end - t_pre, 1e-9),
        finish_reason=finish,
    )


def _generate_dspark_ids(
    target_model: Any,
    drafter: DSparkDraftModel,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    max_draft: int | None = None,
    confidence_threshold: float = 0.3,
    temperature: float = 0.0,
    top_k: int = 20,
    top_p: float = 0.95,
    kl_mu: float | None = None,
    measure_kl: bool = False,
    eos_ids: set[int] | None = None,
    seed: int = 42,
    kv_bits: int = 16,
    chunk_size: int = 512,
    auto_promote: bool = True,
    on_token: Callable[[int], None] | None = None,
) -> DSparkStats:
    """Core lossless (KL=0) or KKT KL-optimal (`kl_mu > 0`) DSpark speculative decoding loop."""
    if drafter._embed_fn is None or drafter._lm_head_fn is None:
        drafter.bind(target_model)
    rng = np.random.default_rng(seed)
    eos = set(eos_ids) if eos_ids is not None else set(target_model.config.eos_token_ids)
    tap_layers = list(drafter.config.target_layer_ids)

    cache = target_model.make_cache(kv_bits=kv_bits)
    ctx_caches = drafter.make_ctx_cache()

    les_bank = getattr(target_model, "_les_bank", None)
    do_promote = (
        auto_promote
        and les_bank is not None
        and not les_bank.fully_resident
        and les_bank.expert_tau > 0.0
    )

    t0 = time.perf_counter()
    inp = mx.array([prompt_ids], dtype=mx.int32)
    if do_promote:
        les_bank.record_routing = True
        les_bank.route_counts.clear()
        try:
            logits, prompt_taps = target_model.prefill_chunked(
                inp, cache, chunk_size=chunk_size, capture_layers=tap_layers
            )
        finally:
            les_bank.record_routing = False
        les_bank.promote_from_counts()
    else:
        logits, prompt_taps = target_model.prefill_chunked(
            inp, cache, chunk_size=chunk_size, capture_layers=tap_layers
        )
    assert prompt_taps is not None
    drafter.update_context(prompt_taps, ctx_offset=0, ctx_caches=ctx_caches)
    mx.eval(*[c.k for c in ctx_caches if c.k is not None])
    t_pre = time.perf_counter()

    pending = _sample_single(logits[0, -1], temperature, top_k, top_p, rng)
    out: list[int] = [pending]
    if on_token is not None:
        on_token(pending)

    accept_lens: list[int] = []
    draft_lens: list[int] = []
    kld_values: list[float] = []
    finish = "stop" if pending in eos else "length"
    cfg_cap = int(max_draft if max_draft is not None else drafter.config.max_draft)
    ema_keep = float(cfg_cap)
    use_adaptive_cap = confidence_threshold > 0.0 and drafter.confidence_head is not None

    while len(out) < max_new_tokens and finish != "stop":
        rem = max_new_tokens - len(out)
        dyn_cap = (
            max(3, min(cfg_cap, int(ema_keep + 2.5)))
            if (use_adaptive_cap and len(draft_lens) >= 2)
            else cfg_cap
        )
        eff_max_draft = min(dyn_cap, max(1, rem))
        block_offset = ctx_caches[0].length

        # 1. Draft block (single GPU sync!)
        draft_toks, q_ids, q_w, _ = drafter.draft_block(
            pending,
            block_offset,
            ctx_caches,
            max_draft=eff_max_draft,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            confidence_threshold=confidence_threshold,
            rng=rng,
        )
        k = len(draft_toks)
        ema_keep = 0.65 * ema_keep + 0.35 * float(k)
        draft_lens.append(k)

        # 2. Verify [pending] + draft_toks in ONE target forward pass (M = k + 1 >= 2 -> presorted MoE!)
        verify_ids = mx.array([[pending] + draft_toks], dtype=mx.int32)
        v_logits, v_taps = target_model.forward_with_taps(
            verify_ids, cache=cache, capture_layers=tap_layers
        )
        assert v_taps is not None

        # 3. Accept prefix + 1 bonus/corrected token
        if temperature <= 0.0:
            tt = mx.argmax(v_logits[0], axis=-1)
            mx.eval(tt, v_taps)
            tt_l = [int(x) for x in tt.tolist()]
            n_acc = 0
            for i in range(k):
                if tt_l[i] == draft_toks[i]:
                    n_acc += 1
                else:
                    break
            committed = draft_toks[:n_acc] + [tt_l[n_acc]]
        else:
            eff_k = min(max(1, int(top_k)) if top_k > 0 else 20, int(v_logits.shape[-1]))
            p_ids, p_w = fused_filt_sparse(v_logits[0], top_k=eff_k, top_p=top_p, temp=temperature)
            mx.eval(p_ids, p_w, v_taps)
            mode = "opt" if (kl_mu is not None and kl_mu > 0.0) else "exact"
            n_acc, committed, kls = kl_spec_walk(
                rng,
                p_ids,
                p_w,
                q_ids,
                q_w,
                draft_toks,
                mode=mode,
                mu=kl_mu,
                want_kl=measure_kl,
            )
            if measure_kl and kls is not None and len(kls) > 0:
                kld_values.extend(float(x) for x in kls.tolist())

        # 4. O(1) KV cache rollback for rejected suffix & append committed taps to drafter ctx
        reject_n = k - n_acc
        rollback_cache(cache, reject_n)
        committed_taps = v_taps[:, : n_acc + 1, :]
        drafter.update_context(committed_taps, ctx_offset=block_offset, ctx_caches=ctx_caches)

        accept_lens.append(len(committed))
        for tok in committed:
            out.append(int(tok))
            if on_token is not None:
                on_token(int(tok))
            if int(tok) in eos:
                finish = "stop"
                break
            if len(out) >= max_new_tokens:
                break
        pending = int(committed[-1])

    t_end = time.perf_counter()
    return DSparkStats(
        token_ids=out,
        prompt_tokens=len(prompt_ids),
        gen_tokens=len(out),
        rounds=len(accept_lens),
        accept_lens=accept_lens,
        draft_lens=draft_lens,
        prefill_s=t_pre - t0,
        decode_s=max(t_end - t_pre, 1e-9),
        kld_values=kld_values,
        finish_reason=finish,
    )


def generate_dspark(
    target_model: Any,
    drafter: DSparkDraftModel,
    prompt_or_tokenizer: Any,
    prompt_text: str | None = None,
    *,
    max_new_tokens: int | None = None,
    max_tokens: int | None = None,
    max_draft: int | None = None,
    confidence_threshold: float = 0.3,
    temperature: float | None = None,
    temp: float | None = None,
    top_k: int = 20,
    top_p: float = 0.95,
    kl_mu: float | None = None,
    measure_kl: bool = False,
    eos_ids: set[int] | None = None,
    seed: int = 42,
    kv_bits: int = 16,
    chunk_size: int = 512,
    auto_promote: bool = True,
    on_token: Callable[[int], None] | None = None,
) -> DSparkStats | dict[str, Any]:
    """Polymorphic DSpark entrypoint supporting both:
      1. Token-ID form: `generate_dspark(model, drafter, prompt_ids: list[int], ...)` -> `DSparkStats`
      2. String/tokenizer form (used by `custom_bench/backends.py`):
         `generate_dspark(model, drafter, tokenizer, rendered: str, max_tokens=..., temp=...)` -> `dict`
    """
    eff_max = (
        int(max_new_tokens)
        if max_new_tokens is not None
        else (int(max_tokens) if max_tokens is not None else 128)
    )
    eff_temp = (
        float(temperature)
        if temperature is not None
        else (float(temp) if temp is not None else 0.0)
    )

    if prompt_text is not None:
        tokenizer = prompt_or_tokenizer
        prompt_ids = [int(x) for x in tokenizer.encode(prompt_text, add_special_tokens=False)]
        eos = set(eos_ids) if eos_ids is not None else set(target_model.config.eos_token_ids)
        for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    eos.add(tid)
            except Exception:
                pass
        st = _generate_dspark_ids(
            target_model,
            drafter,
            prompt_ids,
            max_new_tokens=eff_max,
            max_draft=max_draft,
            confidence_threshold=confidence_threshold,
            temperature=eff_temp,
            top_k=top_k,
            top_p=top_p,
            kl_mu=kl_mu,
            measure_kl=bool(measure_kl or (kl_mu is not None and kl_mu > 0)),
            eos_ids=eos,
            seed=seed,
            kv_bits=kv_bits,
            chunk_size=chunk_size,
            auto_promote=auto_promote,
            on_token=on_token,
        )
        clean_ids = [t for t in st.token_ids if t not in eos]
        text = tokenizer.decode(clean_ids, skip_special_tokens=True) if tokenizer is not None else ""
        return {
            "text": text,
            "ttft_ms": round(st.prefill_s * 1000.0, 2),
            "decode_tps": round(st.decode_tps, 2),
            "prompt_tps": round(st.prompt_tps, 1),
            "prompt_tokens": st.prompt_tokens,
            "gen_tokens": st.gen_tokens,
            "accept_per_round": round(st.mean_accept_len, 3),
            "kld": round(st.mean_kld, 6) if st.mean_kld is not None else 0.0,
            "token_ids": st.token_ids,
            "finish_reason": st.finish_reason,
        }

    return _generate_dspark_ids(
        target_model,
        drafter,
        [int(x) for x in prompt_or_tokenizer],
        max_new_tokens=eff_max,
        max_draft=max_draft,
        confidence_threshold=confidence_threshold,
        temperature=eff_temp,
        top_k=top_k,
        top_p=top_p,
        kl_mu=kl_mu,
        measure_kl=measure_kl,
        eos_ids=eos_ids,
        seed=seed,
        kv_bits=kv_bits,
        chunk_size=chunk_size,
        on_token=on_token,
    )
