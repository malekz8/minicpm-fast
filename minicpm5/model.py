"""MiniCPM5-15B-A2.5B MoE model in MLX + Metal 4 (`minicpm5_moe`).

Key optimizations in `load_fast()`:
  - Co-input QKV projection fusion (`q_proj + k_proj + v_proj` -> 1 quantized/linear matmul)
  - Dense L0 MLP & shared-expert `gate + up` projection fusion + `fused_swiglu` Metal kernel
  - Custom 1-launch `fused_router_topk` Metal kernel (sigmoid + bias top-16 + norm * 3.66)
  - `presorted_moe_forward` with `mx.gather_qmm(..., sorted_indices=True)` for M >= 2 verify
  - Optional `SSDEmbedding` (-535 MB RAM, bit-identical)
  - Optional `LESExpertBank` (adaptive GPU slot bank + F_NOCACHE SSD pread + L+1 prefetch)
  - Hidden-state tap capture at `target_layer_ids` (e.g. `[1, 7, 13, 19, 25]`) for DSpark
  - Dynamic gated-attention & QK-norm inspection from checkpoint weight shapes
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Sequence

import mlx.core as mx
import mlx.nn as nn

from .config import MiniCPM5MoEConfig
from .kernels.moe import presorted_moe_forward
from .kernels.ops import fused_router_topk, fused_swiglu
from .kv import PreallocKVCache, QuantizedKVCache, make_kv_cache
from .les import LESExpertBank, SSDEmbedding, index_safetensors


def _make_causal_mask(q_len: int, kv_len: int) -> mx.array | str | None:
    if q_len <= 1:
        return None
    if q_len == kv_len:
        return "causal"
    offset = kv_len - q_len
    q_pos = offset + mx.arange(q_len)[:, None]
    k_pos = mx.arange(kv_len)[None, :]
    return k_pos <= q_pos


def _fuse_linears(layers: Sequence[nn.Module]) -> nn.Module | None:
    """Concatenate co-input Linear or QuantizedLinear projections along output axis 0."""
    if not layers:
        return None
    if all(isinstance(m, nn.QuantizedLinear) for m in layers):
        bits_set = {m.bits for m in layers}
        gs_set = {m.group_size for m in layers}
        mode_set = {getattr(m, "mode", "affine") for m in layers}
        has_bias = any("bias" in m for m in layers)
        if len(bits_set) != 1 or len(gs_set) != 1 or len(mode_set) != 1 or has_bias:
            return None
        bits = next(iter(bits_set))
        gs = next(iter(gs_set))
        mode = next(iter(mode_set))
        in_dims = layers[0].scales.shape[-1] * gs
        out_dims = sum(int(m.weight.shape[0]) for m in layers)
        fused = nn.QuantizedLinear(in_dims, out_dims, bias=False, group_size=gs, bits=bits, mode=mode)
        fused.weight = mx.concatenate([m.weight for m in layers], axis=0)
        fused.scales = mx.concatenate([m.scales for m in layers], axis=0)
        if all(getattr(m, "biases", None) is not None for m in layers):
            fused.biases = mx.concatenate([m.biases for m in layers], axis=0)
        else:
            fused.biases = None
        return fused
    if all(isinstance(m, nn.Linear) for m in layers):
        has_bias = any("bias" in m for m in layers)
        if has_bias:
            return None
        in_dims = int(layers[0].weight.shape[1])
        out_dims = sum(int(m.weight.shape[0]) for m in layers)
        fused = nn.Linear(in_dims, out_dims, bias=False)
        fused.weight = mx.concatenate([m.weight for m in layers], axis=0)
        return fused
    return None


class QuantizedSwitchLinear(nn.Module):
    """3D stacked quantized SwitchLinear matching MLX `switch_mlp.{gate,up,down}_proj` keys."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        *,
        group_size: int = 128,
        bits: int = 4,
        mode: str = "affine",
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.bits = int(bits)
        self.mode = str(mode)
        scale = math.sqrt(1.0 / max(input_dims, 1))
        w, s, *b = mx.quantize(
            mx.random.uniform(low=-scale, high=scale, shape=(num_experts, output_dims, input_dims)).astype(mx.float16),
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        self.weight = w
        self.scales = s
        self.biases = b[0] if b else None
        self.freeze()


class SwitchLinear(nn.Module):
    """Unquantized 3D stacked SwitchLinear [E, Out, In] (used for tiny/fp16 tests)."""

    def __init__(self, input_dims: int, output_dims: int, num_experts: int):
        super().__init__()
        scale = math.sqrt(1.0 / max(input_dims, 1))
        self.weight = mx.random.uniform(
            low=-scale, high=scale, shape=(num_experts, output_dims, input_dims)
        ).astype(mx.float16)

    def __call__(self, x: mx.array, indices: mx.array, *, lhs_indices=None, sorted_indices: bool = False) -> mx.array:
        return mx.gather_mm(
            x,
            self.weight.swapaxes(-1, -2),
            lhs_indices=lhs_indices,
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )


class SwitchMLP(nn.Module):
    """Routed 3D expert bank (`model.layers.{i}.mlp.switch_mlp`)."""

    def __init__(
        self,
        input_dims: int,
        hidden_dims: int,
        num_experts: int,
        *,
        quantized: bool = True,
        bits: int = 4,
        group_size: int = 128,
    ):
        super().__init__()
        self.quantized = quantized
        self.bits = bits
        self.group_size = group_size
        if quantized:
            self.gate_proj = QuantizedSwitchLinear(input_dims, hidden_dims, num_experts, group_size=group_size, bits=bits)
            self.up_proj = QuantizedSwitchLinear(input_dims, hidden_dims, num_experts, group_size=group_size, bits=bits)
            self.down_proj = QuantizedSwitchLinear(hidden_dims, input_dims, num_experts, group_size=group_size, bits=bits)
        else:
            self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts)
            self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts)
            self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts)

    def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
        if isinstance(self.gate_proj, QuantizedSwitchLinear):
            return presorted_moe_forward(
                x,
                indices,
                weights,
                self.gate_proj.weight,
                self.gate_proj.scales,
                self.gate_proj.biases,
                self.up_proj.weight,
                self.up_proj.scales,
                self.up_proj.biases,
                self.down_proj.weight,
                self.down_proj.scales,
                self.down_proj.biases,
                bits=self.gate_proj.bits,
                group_size=self.gate_proj.group_size,
                down_bits=self.down_proj.bits,
                down_group_size=self.down_proj.group_size,
                mode=self.gate_proj.mode,
            )
        # Unquantized fallback (unit tests)
        lead = x.shape[:-1]
        d = x.shape[-1]
        k = indices.shape[-1]
        m = math.prod(lead) if lead else 1
        x_2d = x.reshape(m, d)
        idx_2d = indices.reshape(m, k).astype(mx.uint32)
        w_2d = weights.reshape(m, k).astype(x.dtype)
        x_exp = x_2d[:, None, None, :]
        g = self.gate_proj(x_exp, idx_2d)
        u = self.up_proj(x_exp, idx_2d)
        h = nn.silu(g) * u
        y = self.down_proj(h, idx_2d).squeeze(-2)
        return (y * w_2d[..., None]).sum(axis=1).reshape(*lead, d)


class MiniCPM5MLP(nn.Module):
    """Dense SwiGLU MLP (Layer 0 and MoE shared_experts) with optional gate+up fusion."""

    def __init__(self, hidden_size: int, intermediate_size: int, bias: bool = False):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)
        self._fused_gu: nn.Module | None = None

    def fuse(self) -> bool:
        fused = _fuse_linears([self.gate_proj, self.up_proj])
        if fused is None:
            return False
        self._fused_gu = fused
        # Free duplicate unfused projections immediately to minimize RAM footprint
        self.gate_proj = None
        self.up_proj = None
        return True

    def __call__(self, x: mx.array) -> mx.array:
        if self._fused_gu is not None:
            gu = self._fused_gu(x)
            return self.down_proj(fused_swiglu(gu))
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class MiniCPM5MoEGate(nn.Module):
    """DeepSeek-V3 / noaux sigmoid router with `e_score_correction_bias`."""

    def __init__(self, config: MiniCPM5MoEConfig):
        super().__init__()
        self.n_routed_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = mx.zeros((config.n_routed_experts, config.hidden_size), dtype=mx.float16)
        self.e_score_correction_bias = mx.zeros((config.n_routed_experts,), dtype=mx.float32)
        self._weight_t_cache: tuple[mx.Dtype, mx.array] | None = None

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        wt_entry = self._weight_t_cache
        if wt_entry is None or wt_entry[0] != x.dtype:
            wt = self.weight.astype(x.dtype).T
            self._weight_t_cache = (x.dtype, wt)
        else:
            wt = wt_entry[1]
        logits = x @ wt
        return fused_router_topk(
            logits,
            self.e_score_correction_bias,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            norm_topk_prob=self.norm_topk_prob,
        )


class MiniCPM5MoEBlock(nn.Module):
    """MoE block: router + 160 routed experts (resident or LES) + 1 shared expert."""

    def __init__(
        self,
        config: MiniCPM5MoEConfig,
        layer_idx: int,
        *,
        quantized_switch: bool = True,
        skip_switch_init: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.gate = MiniCPM5MoEGate(config)
        self.shared_experts = (
            MiniCPM5MLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
                bias=config.mlp_bias,
            )
            if config.n_shared_experts > 0
            else None
        )
        if skip_switch_init:
            self.switch_mlp = None
        else:
            self.switch_mlp = SwitchMLP(
                config.hidden_size,
                config.moe_intermediate_size,
                config.n_routed_experts,
                quantized=quantized_switch,
                bits=config.quant_bits,
                group_size=config.quant_group_size,
            )
        self._les_bank: LESExpertBank | None = None

    def attach_les(self, bank: LESExpertBank) -> None:
        self._les_bank = bank
        self.switch_mlp = None  # free duplicate tensors when LES owns the expert bank

    def __call__(self, x: mx.array) -> mx.array:
        indices, weights = self.gate(x)
        if self._les_bank is not None:
            y = self._les_bank.forward_layer(self.layer_idx, x, indices, weights)
        else:
            assert self.switch_mlp is not None
            y = self.switch_mlp(x, indices, weights)
        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class MiniCPM5Attention(nn.Module):
    """GQA with dynamic gated-attention & optional QK-norm + co-input QKV fusion."""

    def __init__(
        self,
        config: MiniCPM5MoEConfig,
        *,
        gated_q_proj: bool | None = None,
        has_separate_gate: bool = False,
        use_qk_norm: bool = False,
    ):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5

        self.gated_q_proj = (
            bool(config.use_gated_attention) if gated_q_proj is None else bool(gated_q_proj)
        )
        self.has_separate_gate = bool(has_separate_gate)
        if self.has_separate_gate:
            self.gated_q_proj = False

        q_out = self.n_heads * self.head_dim * (2 if self.gated_q_proj else 1)
        kv_out = self.n_kv_heads * self.head_dim

        self.q_proj = nn.Linear(config.hidden_size, q_out, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, kv_out, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, kv_out, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        if self.has_separate_gate:
            self.g_proj = nn.Linear(config.hidden_size, self.n_heads * self.head_dim, bias=config.attention_bias)
        else:
            self.g_proj = None

        self.use_qk_norm = bool(use_qk_norm)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps) if self.use_qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps) if self.use_qk_norm else None

        self.rope = nn.RoPE(
            self.head_dim,
            traditional=config.rope_traditional,
            base=config.rope_theta,
        )
        self._fused_qkv: nn.Module | None = None
        self._qkv_splits: tuple[int, int] = (q_out, q_out + kv_out)

    def fuse(self) -> bool:
        fused = _fuse_linears([self.q_proj, self.k_proj, self.v_proj])
        if fused is None:
            return False
        q_out = int(self.q_proj.weight.shape[0])
        k_out = int(self.k_proj.weight.shape[0])
        self._qkv_splits = (q_out, q_out + k_out)
        self._fused_qkv = fused
        # Free duplicate unfused Q/K/V weights immediately to minimize RAM footprint
        self.q_proj = None
        self.k_proj = None
        self.v_proj = None
        return True

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: PreallocKVCache | QuantizedKVCache | None = None,
    ) -> mx.array:
        b, l, _ = x.shape

        if self._fused_qkv is not None:
            qkv = self._fused_qkv(x)
            s0, s1 = self._qkv_splits
            q_raw = qkv[..., :s0]
            k_raw = qkv[..., s0:s1]
            v_raw = qkv[..., s1:]
        else:
            q_raw = self.q_proj(x)
            k_raw = self.k_proj(x)
            v_raw = self.v_proj(x)

        gate = None
        if self.gated_q_proj:
            q_split = q_raw.reshape(b, l, self.n_heads, 2 * self.head_dim)
            queries, gate_h = mx.split(q_split, 2, axis=-1)
            gate = gate_h.reshape(b, l, self.n_heads * self.head_dim)
        else:
            queries = q_raw.reshape(b, l, self.n_heads, self.head_dim)
            if self.g_proj is not None:
                gate = self.g_proj(x)

        keys = k_raw.reshape(b, l, self.n_kv_heads, self.head_dim)
        values = v_raw.reshape(b, l, self.n_kv_heads, self.head_dim)

        if self.q_norm is not None:
            queries = self.q_norm(queries)
        if self.k_norm is not None:
            keys = self.k_norm(keys)

        queries = queries.transpose(0, 2, 1, 3)
        keys = keys.transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        queries = self.rope(queries, offset=offset)
        keys = self.rope(keys, offset=offset)

        if cache is not None:
            if isinstance(cache, QuantizedKVCache):
                cache.update_and_fetch(keys, values)
                keys, values = cache.fetch_dequantized(dtype=queries.dtype)
            else:
                keys, values = cache.update_and_fetch(keys, values)

        sdpa_mask = mask if mask is not None else _make_causal_mask(l, int(keys.shape[2]))
        out = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=self.scale,
            mask=sdpa_mask,
        )
        out = out.transpose(0, 2, 1, 3).reshape(b, l, self.n_heads * self.head_dim)
        if gate is not None:
            out = out * mx.sigmoid(gate)
        return self.o_proj(out)


class MiniCPM5DecoderLayer(nn.Module):
    def __init__(
        self,
        config: MiniCPM5MoEConfig,
        layer_idx: int,
        *,
        gated_q_proj: bool | None = None,
        has_separate_gate: bool = False,
        use_qk_norm: bool = False,
        quantized_switch: bool = True,
        skip_switch_init: bool = False,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = config.is_moe_layer(layer_idx)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = MiniCPM5Attention(
            config,
            gated_q_proj=gated_q_proj,
            has_separate_gate=has_separate_gate,
            use_qk_norm=use_qk_norm,
        )
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.is_moe:
            self.mlp = MiniCPM5MoEBlock(
                config,
                layer_idx,
                quantized_switch=quantized_switch,
                skip_switch_init=skip_switch_init,
            )
        else:
            self.mlp = MiniCPM5MLP(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.residual_scale = (
            float(config.scale_depth) / math.sqrt(config.num_hidden_layers)
            if config.scale_depth is not None
            else 1.0
        )

    def __call__(
        self,
        x: mx.array,
        mask: mx.array | str | None = None,
        cache: PreallocKVCache | QuantizedKVCache | None = None,
        next_moe_gate: MiniCPM5MoEGate | None = None,
        les_bank: LESExpertBank | None = None,
    ) -> mx.array:
        r = self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        h = x + (r * self.residual_scale if self.residual_scale != 1.0 else r)

        # L+1 native prefetch-routing lookahead: overlap SSD pread of layer L+1's cold
        # experts with GPU execution of layer L's MLP!
        if (
            les_bank is not None
            and not les_bank.fully_resident
            and next_moe_gate is not None
            and (les_bank.expert_tau < 1.0 or les_bank._is_boundary_exact(self.layer_idx + 1))
        ):
            les_bank.prefetch_next_layer(
                self.layer_idx + 1,
                h,
                next_moe_gate.weight,
                next_moe_gate.e_score_correction_bias,
                next_moe_gate.top_k,
            )

        m = self.mlp(self.post_attention_layernorm(h))
        return h + (m * self.residual_scale if self.residual_scale != 1.0 else m)


class MiniCPM5Model(nn.Module):
    def __init__(
        self,
        config: MiniCPM5MoEConfig,
        *,
        gated_q_proj: bool | None = None,
        has_separate_gate: bool = False,
        use_qk_norm: bool = False,
        quantized_switch: bool = True,
        skip_switch_init: bool = False,
        skip_embed_init: bool = False,
    ):
        super().__init__()
        self.config = config
        self.embed_tokens: Any = (
            None if skip_embed_init else nn.Embedding(config.vocab_size, config.hidden_size)
        )
        self.layers = [
            MiniCPM5DecoderLayer(
                config,
                i,
                gated_q_proj=gated_q_proj,
                has_separate_gate=has_separate_gate,
                use_qk_norm=use_qk_norm,
                quantized_switch=quantized_switch,
                skip_switch_init=skip_switch_init,
            )
            for i in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._les_bank: LESExpertBank | None = None

    def embed(self, input_ids: mx.array) -> mx.array:
        h = self.embed_tokens(input_ids)
        if self.config.scale_emb != 1.0:
            h = h * self.config.scale_emb
        return h

    def __call__(
        self,
        input_ids: mx.array,
        cache: list[PreallocKVCache | QuantizedKVCache] | None = None,
        mask: mx.array | str | None = None,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        h = self.embed(input_ids)
        tap_set = set(capture_layers) if capture_layers is not None else ()
        captured: list[mx.array] = []
        n_layers = len(self.layers)

        for i, layer in enumerate(self.layers):
            c = cache[i] if cache is not None else None
            next_gate = None
            if self._les_bank is not None and not self._les_bank.fully_resident and i + 1 < n_layers:
                nxt = self.layers[i + 1]
                if nxt.is_moe:
                    next_gate = nxt.mlp.gate
            h = layer(h, mask=mask, cache=c, next_moe_gate=next_gate, les_bank=self._les_bank)
            if i in tap_set:
                captured.append(h)

        out = self.norm(h)
        fused_taps = mx.concatenate(captured, axis=-1) if captured else None
        return out, fused_taps


class MiniCPM5MoEForCausalLM(nn.Module):
    """Top-level causal LM for MiniCPM5-15B-A2.5B (`MiniCPM5MoEForCausalLM`)."""

    def __init__(
        self,
        config: MiniCPM5MoEConfig,
        *,
        gated_q_proj: bool | None = None,
        has_separate_gate: bool = False,
        use_qk_norm: bool = False,
        quantized_switch: bool = True,
        skip_switch_init: bool = False,
        skip_embed_init: bool = False,
    ):
        super().__init__()
        self.config = config
        self.model = MiniCPM5Model(
            config,
            gated_q_proj=gated_q_proj,
            has_separate_gate=has_separate_gate,
            use_qk_norm=use_qk_norm,
            quantized_switch=quantized_switch,
            skip_switch_init=skip_switch_init,
            skip_embed_init=skip_embed_init,
        )
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        else:
            self.lm_head = None
        self.logit_scale = (
            config.hidden_size / float(config.dim_model_base)
            if config.dim_model_base is not None
            else 1.0
        )
        self._ssd_embed: SSDEmbedding | None = None
        self._les_bank: LESExpertBank | None = None
        self._lora_merger: Any = None
        self.fused: bool = False

    @property
    def embed_tokens(self):
        return self.model.embed_tokens

    def project_logits(self, hidden: mx.array) -> mx.array:
        if self.logit_scale != 1.0:
            hidden = hidden / self.logit_scale
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return self.model.embed_tokens.as_linear(hidden)

    def make_cache(
        self,
        *,
        kv_bits: int = 16,
        kv_group_size: int = 64,
        step: int = 256,
        max_len: int | None = None,
        dtype: mx.Dtype | None = None,
    ) -> list[PreallocKVCache | QuantizedKVCache]:
        return make_kv_cache(
            self.config.num_hidden_layers,
            kv_bits=kv_bits,
            kv_group_size=kv_group_size,
            step=step,
            max_len=max_len,
            dtype=dtype,
        )

    def forward_with_taps(
        self,
        input_ids: mx.array,
        cache: list[PreallocKVCache | QuantizedKVCache] | None = None,
        capture_layers: Sequence[int] | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        hidden, taps = self.model(input_ids, cache=cache, capture_layers=capture_layers)
        logits = self.project_logits(hidden)
        return logits, taps

    def __call__(
        self,
        input_ids: mx.array,
        cache: list[PreallocKVCache | QuantizedKVCache] | None = None,
    ) -> mx.array:
        logits, _ = self.forward_with_taps(input_ids, cache=cache, capture_layers=None)
        return logits

    def prefill_chunked(
        self,
        input_ids: mx.array,
        cache: list[PreallocKVCache | QuantizedKVCache],
        *,
        chunk_size: int = 512,
        capture_layers: Sequence[int] | None = None,
        on_chunk: Callable[[int, int], None] | None = None,
    ) -> tuple[mx.array, mx.array | None]:
        """Chunked async prefill to keep peak activation memory bounded on 16 GB RAM."""
        total = int(input_ids.shape[1])
        taps_chunks: list[mx.array] = []
        last_logits: mx.array | None = None

        for start in range(0, total, max(1, int(chunk_size))):
            end = min(total, start + int(chunk_size))
            sub = input_ids[:, start:end]
            hidden, taps = self.model(sub, cache=cache, capture_layers=capture_layers)
            if capture_layers is not None and taps is not None:
                taps_chunks.append(taps)
            if end == total:
                last_logits = self.project_logits(hidden[:, -1:, :])
                eval_targets = [last_logits]
            else:
                eval_targets = [hidden]
            if taps is not None:
                eval_targets.append(taps)
            mx.async_eval(*eval_targets)
            if on_chunk is not None:
                on_chunk(end, total)

        assert last_logits is not None
        mx.eval(last_logits)
        all_taps = (
            mx.concatenate(taps_chunks, axis=1)
            if len(taps_chunks) > 1
            else (taps_chunks[0] if taps_chunks else None)
        )
        if all_taps is not None:
            mx.eval(all_taps)
        return last_logits, all_taps

    def fuse_projections(self) -> dict[str, int]:
        """Fuse co-input QKV and dense/shared gate+up projections in-place."""
        qkv_n = 0
        gu_n = 0
        for layer in self.model.layers:
            if layer.self_attn.fuse():
                qkv_n += 1
            if layer.is_moe:
                if layer.mlp.shared_experts is not None and layer.mlp.shared_experts.fuse():
                    gu_n += 1
            else:
                if layer.mlp.fuse():
                    gu_n += 1
        self.fused = True
        return {"qkv_fused": qkv_n, "gate_up_fused": gu_n}

    def close(self) -> None:
        if self._ssd_embed is not None:
            self._ssd_embed.close()
        if self._les_bank is not None:
            self._les_bank.close()
        if self._lora_merger is not None:
            self._lora_merger.close()


def _detect_checkpoint_traits(
    config: MiniCPM5MoEConfig, refs: dict[str, Any]
) -> tuple[bool, bool, bool, bool]:
    """Inspect safetensors header shapes (zero RAM) to detect gated attention, qk_norm, and quantization."""
    q_key = "model.layers.0.self_attn.q_proj.weight"
    g_key = "model.layers.0.self_attn.g_proj.weight"
    qn_key = "model.layers.0.self_attn.q_norm.weight"
    sw_scales_key = f"model.layers.{config.first_k_dense_replace}.mlp.switch_mlp.gate_proj.scales"

    has_separate_gate = g_key in refs
    if q_key in refs:
        q_out = int(refs[q_key].shape[0])
        expected_plain = config.num_attention_heads * config.head_dim
        gated_q_proj = (q_out == 2 * expected_plain)
    else:
        gated_q_proj = bool(config.use_gated_attention) and not has_separate_gate

    use_qk_norm = (
        bool(config.use_qk_norm)
        if config.use_qk_norm is not None
        else (qn_key in refs)
    )
    quantized_switch = (sw_scales_key in refs) or (config.quantization is not None)
    return gated_q_proj, has_separate_gate, use_qk_norm, quantized_switch


def _pread_tensor(fd_map: dict[Path, int], ref: Any) -> mx.array:
    import os
    from .les import _bytes_to_mx

    fd = fd_map[ref.file_path]
    raw = os.pread(fd, ref.nbytes, ref.data_offset)
    if len(raw) != ref.nbytes:
        raise IOError(f"short pread {ref.file_path}: {len(raw)} != {ref.nbytes}")
    return _bytes_to_mx(raw, ref.dtype, ref.shape)


def _make_empty_qlinear(
    in_dims: int, out_dims: int, *, group_size: int, bits: int, mode: str
) -> nn.QuantizedLinear:
    """Create a QuantizedLinear shell without allocating random FP32 weights."""
    ql = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(ql)
    ql.group_size = int(group_size)
    ql.bits = int(bits)
    ql.mode = str(mode)
    ql.weight = mx.zeros((1,), dtype=mx.uint32)
    ql.scales = mx.zeros((1,), dtype=mx.bfloat16)
    ql.biases = mx.zeros((1,), dtype=mx.bfloat16)
    ql.freeze()
    return ql


def _make_empty_linear() -> nn.Linear:
    lin = nn.Linear.__new__(nn.Linear)
    nn.Module.__init__(lin)
    lin.weight = mx.zeros((1,), dtype=mx.bfloat16)
    return lin


def _replace_linears_lazy(
    model: nn.Module,
    refs: dict[str, Any],
    *,
    group_size: int,
    bits: int,
    mode: str,
) -> None:
    """Replace nn.Linear submodules with zero-RAM shells before streaming real weights in."""
    def _walk(mod: Any, prefix: str) -> None:
        if isinstance(mod, list):
            for i, item in enumerate(mod):
                _walk(item, f"{prefix}.{i}" if prefix else str(i))
            return
        if not isinstance(mod, nn.Module):
            return
        for name, child in list(mod.children().items()):
            path = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if f"{path}.scales" in refs:
                    setattr(mod, name, _make_empty_qlinear(1, 1, group_size=group_size, bits=bits, mode=mode))
                else:
                    setattr(mod, name, _make_empty_linear())
            elif isinstance(child, (nn.Module, list)):
                _walk(child, path)

    _walk(model, "")


def load_fast(
    model_dir: str | Path,
    *,
    ssd_embed: bool = True,
    expert_budget_mb: int | str | None = "auto",
    fuse: bool = True,
    quantize_lm_head: bool = False,
    lm_head_bits: int | None = None,
    lora_paths: str | Path | list[str | Path] | None = None,
    lora_alpha: float | None = None,
    cast_scales_bf16: bool = True,
    expert_tau: float = 0.0,
    draft_tau: float | None = None,
    exact_boundary_layers: int = 0,
    renorm_dropped: bool = False,
    hot_plan: dict[int, list[int]] | str | Path | None = None,
    slots_map: dict[int, int] | None = None,
    front_loaded: bool = True,
    prefill_chunk: int = 16,
) -> tuple[MiniCPM5MoEForCausalLM, Any]:
    """Load MiniCPM5-15B-A2.5B with zero-spike memory footprint and fast Metal 4 / MLX 0.32 optimizations.

    Returns `(model, tokenizer)` (attaching `model.load_info` metadata dict on `model`),
    matching `custom_bench/backends.py`. When `model_dir` contains no tokenizer files
    (e.g. synthetic unit-test checkpoints), `tokenizer` is `None`.
    """
    import gc
    import os
    import re
    from .les import _open_fd
    from .lora import InRAMLoRAMerger

    d = Path(model_dir).expanduser()
    config = MiniCPM5MoEConfig.from_file(d)
    refs = index_safetensors(d)
    gated_q_proj, has_separate_gate, use_qk_norm, quantized_switch = _detect_checkpoint_traits(config, refs)

    lora_merger = (
        InRAMLoRAMerger(lora_paths, alpha_override=lora_alpha)
        if lora_paths
        else None
    )

    has_switch = any(".mlp.switch_mlp." in k for k in refs)
    switch_bytes = sum(r.nbytes for k, r in refs.items() if ".mlp.switch_mlp." in k)
    force_les_16g = False
    if has_switch and quantized_switch and switch_bytes > 2_000_000_000 and os.environ.get("MINICPM5_ALLOW_FULL_16GB") != "1":
        try:
            from .guard import ram_bytes
            force_les_16g = ram_bytes() <= 18_000_000_000
        except Exception:
            force_les_16g = False
    use_les = has_switch and quantized_switch and (force_les_16g or expert_budget_mb not in ("full", None))
    use_ssd_embed = bool(ssd_embed and "model.embed_tokens.weight" in refs and not config.tie_word_embeddings)

    # 1) Build model skeleton (skipping switch_mlp & embed_tokens when streamed), then immediately
    #    drop all lazy FP32 linear initializers BEFORE allocating LES or reading any weights!
    model = MiniCPM5MoEForCausalLM(
        config,
        gated_q_proj=gated_q_proj,
        has_separate_gate=has_separate_gate,
        use_qk_norm=use_qk_norm,
        quantized_switch=quantized_switch,
        skip_switch_init=use_les,
        skip_embed_init=use_ssd_embed,
    )

    q_bits = config.quant_bits
    q_gs = config.quant_group_size
    q_mode = str((config.quantization or {}).get("mode", "affine"))
    _replace_linears_lazy(model, refs, group_size=q_gs, bits=q_bits, mode=q_mode)
    gc.collect()
    mx.clear_cache()

    # 2) Stream dense weights (and resident switch_mlp if not LES) directly via pread
    fd_map: dict[Path, int] = {}
    for r in refs.values():
        if r.file_path not in fd_map:
            fd_map[r.file_path] = _open_fd(r.file_path, nocache=True)

    sw_re = re.compile(r"^model\.layers\.(\d+)\.mlp\.switch_mlp\.(gate_proj|up_proj|down_proj)$")
    weights_to_load: dict[str, mx.array] = {}
    handled: set[str] = set()
    try:
        for k in sorted(refs.keys()):
            if k in handled:
                continue
            if use_ssd_embed and k == "model.embed_tokens.weight":
                handled.add(k)
                continue
            if use_les and ".mlp.switch_mlp." in k:
                handled.add(k)
                continue

            if k.endswith(".weight"):
                pref = k[: -len(".weight")]
                sk, bk = f"{pref}.scales", f"{pref}.biases"
                if sk in refs:
                    handled.add(k)
                    handled.add(sk)
                    if bk in refs:
                        handled.add(bk)
                    w_q = _pread_tensor(fd_map, refs[k])
                    s_q = _pread_tensor(fd_map, refs[sk])
                    b_q = _pread_tensor(fd_map, refs[bk]) if bk in refs else None

                    if lora_merger is not None:
                        m_sw = sw_re.match(pref)
                        if m_sw:
                            lidx, pname = int(m_sw.group(1)), m_sw.group(2)
                            if lora_merger.has_moe(lidx, pname):
                                w_q, s_q, b_q = lora_merger.merge_moe_contiguous_gpu(
                                    lidx, pname, w_q, s_q, b_q,
                                    start_expert=0, bits=q_bits, group_size=q_gs, mode=q_mode,
                                )
                                mx.clear_cache()
                        elif lora_merger.has_dense(pref):
                            w_q, s_q, b_q = lora_merger.merge_dense_quantized(
                                pref, w_q, s_q, b_q, bits=q_bits, group_size=q_gs, mode=q_mode
                            )

                    if cast_scales_bf16:
                        if s_q.dtype == mx.float32:
                            s_q = s_q.astype(mx.bfloat16)
                        if b_q is not None and b_q.dtype == mx.float32:
                            b_q = b_q.astype(mx.bfloat16)

                    mx.eval(w_q, s_q)
                    if b_q is not None:
                        mx.eval(b_q)
                    weights_to_load[k] = w_q
                    weights_to_load[sk] = s_q
                    if b_q is not None:
                        weights_to_load[bk] = b_q
                    continue

                w = _pread_tensor(fd_map, refs[k])
                if lora_merger is not None and lora_merger.has_dense(pref):
                    w = lora_merger.merge_dense_fp(pref, w)
                mx.eval(w)
                weights_to_load[k] = w
                handled.add(k)
                continue

            t = _pread_tensor(fd_map, refs[k])
            mx.eval(t)
            weights_to_load[k] = t
            handled.add(k)
    finally:
        for fd in fd_map.values():
            try:
                os.close(fd)
            except OSError:
                pass

    model.load_weights(list(weights_to_load.items()), strict=False)
    weights_to_load.clear()

    eff_lm_bits = lm_head_bits if lm_head_bits is not None else (4 if quantize_lm_head else 16)
    if eff_lm_bits in (4, 8) and isinstance(model.lm_head, nn.Linear):
        model.lm_head = nn.QuantizedLinear.from_linear(
            model.lm_head, group_size=64, bits=eff_lm_bits
        )

    fuse_info = model.fuse_projections() if fuse else {"qkv_fused": 0, "gate_up_fused": 0}
    mx.eval(model.parameters())
    gc.collect()
    mx.clear_cache()

    if use_ssd_embed:
        ssd_emb = SSDEmbedding(d, "model.embed_tokens.weight", refs=refs)
        model.model.embed_tokens = ssd_emb
        model._ssd_embed = ssd_emb

    # 3) Allocate LES expert slot bank AFTER dense weights are fused & temp buffers freed!
    les_bank: LESExpertBank | None = None
    if use_les:
        les_bank = LESExpertBank(
            d,
            config.num_hidden_layers,
            config.first_k_dense_replace,
            config.n_routed_experts,
            expert_budget_mb=expert_budget_mb,
            bits=config.quant_bits,
            group_size=config.quant_group_size,
            refs=refs,
            lora_merger=lora_merger,
            cast_scales_bf16=cast_scales_bf16,
            expert_tau=expert_tau,
            draft_tau=draft_tau,
            exact_boundary_layers=exact_boundary_layers,
            renorm_dropped=renorm_dropped,
            hot_plan=hot_plan,
            slots_map=slots_map,
            front_loaded=front_loaded,
            prefill_chunk=prefill_chunk,
        )
        model._les_bank = les_bank
        model.model._les_bank = les_bank
        for l in range(config.first_k_dense_replace, config.num_hidden_layers):
            if l in les_bank.banks:
                model.model.layers[l].mlp.attach_les(les_bank)

    if lora_merger is not None:
        if les_bank is None or les_bank.fully_resident:
            lora_merger.close()
        else:
            model._lora_merger = lora_merger

    gc.collect()
    mx.clear_cache()

    tokenizer = None
    if (d / "tokenizer.json").exists() or (d / "tokenizer_config.json").exists():
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(d), trust_remote_code=True)

    info = {
        "config": config.to_dict(),
        "gated_q_proj": gated_q_proj,
        "has_separate_gate": has_separate_gate,
        "use_qk_norm": use_qk_norm,
        "ssd_embed": use_ssd_embed,
        "lm_head_bits": eff_lm_bits,
        "cast_scales_bf16": cast_scales_bf16,
        "lora": lora_merger.stats() if lora_merger is not None else None,
        "les": les_bank.stats() if les_bank is not None else {"fully_resident": True},
        **fuse_info,
    }
    model.load_info = info
    return model, tokenizer


def generate_m1(
    model: MiniCPM5MoEForCausalLM,
    tokenizer: Any,
    prompt: str | list[int],
    *,
    max_tokens: int = 512,
    temp: float = 0.0,
    top_k: int = 20,
    top_p: float = 0.95,
    seed: int = 42,
    kv_bits: int = 16,
    chunk_size: int = 512,
) -> dict[str, Any]:
    """High-level plain M=1 generation helper (used by `custom_bench/backends.py`)."""
    from .spec.dspark import generate_plain

    if isinstance(prompt, str):
        prompt_ids = [int(x) for x in tokenizer.encode(prompt, add_special_tokens=False)]
    else:
        prompt_ids = [int(x) for x in prompt]

    eos = set(model.config.eos_token_ids)
    if tokenizer is not None:
        for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
            try:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    eos.add(tid)
            except Exception:
                pass

    st = generate_plain(
        model,
        prompt_ids,
        max_new_tokens=max_tokens,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        eos_ids=eos,
        seed=seed,
        kv_bits=kv_bits,
        chunk_size=chunk_size,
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
        "kld": 0.0,
        "token_ids": st.token_ids,
        "finish_reason": st.finish_reason,
    }
