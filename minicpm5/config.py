"""Configuration dataclasses for MiniCPM5-15B-A2.5B MoE and DSpark drafters."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass
class MiniCPM5MoEConfig:
    """Configuration for MiniCPM5-15B-A2.5B (model_type='minicpm5_moe')."""

    model_type: str = "minicpm5_moe"
    architectures: list[str] = field(default_factory=lambda: ["MiniCPM5MoEForCausalLM"])
    hidden_size: int = 2048
    num_hidden_layers: int = 28
    intermediate_size: int = 8192
    first_k_dense_replace: int = 1
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    use_gated_attention: bool = True
    use_qk_norm: bool | None = None  # None = auto-detect from checkpoint weights
    attention_bias: bool = False
    mlp_bias: bool = False
    rope_theta: float = 5_000_000.0
    rope_scaling: dict[str, Any] | None = None
    rope_traditional: bool = False
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    vocab_size: int = 130560
    tie_word_embeddings: bool = False
    bos_token_id: int = 0
    eos_token_id: list[int] = field(default_factory=lambda: [1, 130073])

    # MoE parameters (layers first_k_dense_replace .. num_hidden_layers - 1)
    n_routed_experts: int = 160
    n_shared_experts: int = 1
    num_experts_per_tok: int = 16
    moe_intermediate_size: int = 512
    routed_scaling_factor: float = 3.66
    norm_topk_prob: bool = True
    scoring_func: str = "sigmoid"
    topk_method: str = "noaux_tc"
    n_group: int = 1
    topk_group: int = 1

    # Optional MiniCPM muP scaling fields (1.0 / None when unused)
    scale_emb: float = 1.0
    dim_model_base: int | None = None
    scale_depth: float | None = None

    # Quantization metadata from MLX checkpoints
    quantization: dict[str, Any] | None = field(
        default_factory=lambda: {"group_size": 128, "bits": 4}
    )

    @property
    def eos_token_ids(self) -> list[int]:
        if isinstance(self.eos_token_id, int):
            return [self.eos_token_id]
        return [int(x) for x in self.eos_token_id]

    @property
    def num_moe_layers(self) -> int:
        return max(0, self.num_hidden_layers - self.first_k_dense_replace)

    @property
    def quant_bits(self) -> int:
        if not self.quantization:
            return 16
        return int(self.quantization.get("bits", 4))

    @property
    def quant_group_size(self) -> int:
        if not self.quantization:
            return 128
        return int(self.quantization.get("group_size", 128))

    @property
    def kv_bytes_per_token_fp16(self) -> int:
        """Exact FP16 KV footprint per token across all layers (28 KB/tok for 15B)."""
        return self.num_hidden_layers * self.num_key_value_heads * self.head_dim * 2 * 2

    def is_moe_layer(self, layer_idx: int) -> bool:
        return self.n_routed_experts > 0 and layer_idx >= self.first_k_dense_replace

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MiniCPM5MoEConfig":
        raw = dict(data)
        rp = raw.get("rope_parameters")
        rope_theta = raw.get("rope_theta")
        rope_scaling = raw.get("rope_scaling")
        if isinstance(rp, Mapping):
            if rope_theta is None and "rope_theta" in rp:
                rope_theta = rp["rope_theta"]
            if rope_scaling is None and rp.get("rope_type") not in (None, "default"):
                rope_scaling = dict(rp)
        eos = raw.get("eos_token_id", [1, 130073])
        if isinstance(eos, int):
            eos = [eos]
        elif eos is None:
            eos = [1, 130073]
        else:
            eos = [int(x) for x in eos]

        qcfg = raw.get("quantization") or raw.get("quantization_config")
        if isinstance(qcfg, Mapping) and "bits" in qcfg:
            quantization = {
                "group_size": int(qcfg.get("group_size", 128)),
                "bits": int(qcfg.get("bits", 4)),
            }
            if "mode" in qcfg:
                quantization["mode"] = str(qcfg["mode"])
        else:
            quantization = None

        hidden_size = int(raw.get("hidden_size", 2048))
        n_heads = int(raw.get("num_attention_heads", 32))
        head_dim = int(raw.get("head_dim", hidden_size // max(n_heads, 1)))

        return cls(
            model_type=str(raw.get("model_type", "minicpm5_moe")),
            architectures=list(raw.get("architectures", ["MiniCPM5MoEForCausalLM"])),
            hidden_size=hidden_size,
            num_hidden_layers=int(raw.get("num_hidden_layers", 28)),
            intermediate_size=int(raw.get("intermediate_size", 8192)),
            first_k_dense_replace=int(raw.get("first_k_dense_replace", 1)),
            num_attention_heads=n_heads,
            num_key_value_heads=int(raw.get("num_key_value_heads", 2)),
            head_dim=head_dim,
            use_gated_attention=bool(raw.get("use_gated_attention", True)),
            use_qk_norm=raw.get("use_qk_norm", None),
            attention_bias=bool(raw.get("attention_bias", False)),
            mlp_bias=bool(raw.get("mlp_bias", False)),
            rope_theta=float(rope_theta if rope_theta is not None else 5_000_000.0),
            rope_scaling=rope_scaling,
            rope_traditional=bool(raw.get("rope_traditional", False)),
            max_position_embeddings=int(raw.get("max_position_embeddings", 131072)),
            rms_norm_eps=float(raw.get("rms_norm_eps", 1e-6)),
            vocab_size=int(raw.get("vocab_size", 130560)),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            bos_token_id=int(raw.get("bos_token_id") or 0),
            eos_token_id=eos,
            n_routed_experts=int(raw.get("n_routed_experts", raw.get("num_experts", 160))),
            n_shared_experts=int(raw.get("n_shared_experts", 1)),
            num_experts_per_tok=int(raw.get("num_experts_per_tok", 16)),
            moe_intermediate_size=int(raw.get("moe_intermediate_size", 512)),
            routed_scaling_factor=float(raw.get("routed_scaling_factor", 3.66)),
            norm_topk_prob=bool(raw.get("norm_topk_prob", True)),
            scoring_func=str(raw.get("scoring_func", "sigmoid")),
            topk_method=str(raw.get("topk_method", "noaux_tc")),
            n_group=int(raw.get("n_group", 1)),
            topk_group=int(raw.get("topk_group", 1)),
            scale_emb=float(raw.get("scale_emb", 1.0)),
            dim_model_base=(
                float(raw["dim_model_base"]) if raw.get("dim_model_base") is not None else None
            ),
            scale_depth=(
                float(raw["scale_depth"]) if raw.get("scale_depth") is not None else None
            ),
            quantization=quantization,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "MiniCPM5MoEConfig":
        p = Path(path).expanduser()
        if p.is_dir():
            p = p / "config.json"
        return cls.from_dict(json.loads(p.read_text()))

    def to_dict(self) -> dict[str, Any]:
        d = {
            "model_type": self.model_type,
            "architectures": list(self.architectures),
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "intermediate_size": self.intermediate_size,
            "first_k_dense_replace": self.first_k_dense_replace,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "use_gated_attention": self.use_gated_attention,
            "attention_bias": self.attention_bias,
            "mlp_bias": self.mlp_bias,
            "rope_theta": self.rope_theta,
            "max_position_embeddings": self.max_position_embeddings,
            "rms_norm_eps": self.rms_norm_eps,
            "vocab_size": self.vocab_size,
            "tie_word_embeddings": self.tie_word_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": list(self.eos_token_ids),
            "n_routed_experts": self.n_routed_experts,
            "n_shared_experts": self.n_shared_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "moe_intermediate_size": self.moe_intermediate_size,
            "routed_scaling_factor": self.routed_scaling_factor,
            "norm_topk_prob": self.norm_topk_prob,
            "scoring_func": self.scoring_func,
            "topk_method": self.topk_method,
            "n_group": self.n_group,
            "topk_group": self.topk_group,
        }
        if self.use_qk_norm is not None:
            d["use_qk_norm"] = self.use_qk_norm
        if self.rope_scaling is not None:
            d["rope_scaling"] = self.rope_scaling
        if self.quantization is not None:
            d["quantization"] = dict(self.quantization)
        return d


@dataclass
class DSparkConfig:
    """Configuration for Qwen3DSparkModel drafters (MiniCPM5-15B-A2.5B-DSpark & MiniCPM5-2B-DSpark).

    Normalizes ``draft_vocab_size == vocab_size`` -> ``None`` so full-vocab checkpoints
    (130560 == 130560) never fail looking for a reduced-vocabulary ``d2t`` mapping table.
    """

    architectures: list[str] = field(default_factory=lambda: ["Qwen3DSparkModel"])
    model_type: str = "qwen3"
    hidden_size: int = 2048
    intermediate_size: int = 8192
    num_hidden_layers: int = 5
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    vocab_size: int = 130560
    draft_vocab_size: int | None = None
    max_position_embeddings: int = 524288
    rope_theta: float = 5_000_000.0
    rope_scaling: dict[str, Any] | None = None
    rope_traditional: bool = False
    attention_bias: bool = False
    mlp_bias: bool = False
    tie_word_embeddings: bool = False
    sliding_window: int | None = None
    layer_types: list[str] = field(default_factory=list)
    final_logit_softcapping: float | None = None

    # DSpark-specific fields
    block_size: int = 7
    mask_token_id: int = 5
    logits_start: int = 0
    causal_block: bool = False
    target_layer_ids: list[int] = field(default_factory=lambda: [1, 7, 13, 19, 25])
    num_target_layers: int = 28
    projector_type: str = "dspark"
    markov_head_type: str = "vanilla"
    markov_rank: int = 256
    enable_confidence_head: bool = True
    confidence_head_with_markov: bool = True
    confidence_head_alpha: float = 1.0
    quantization: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        # Equal draft_vocab_size and vocab_size means full vocabulary (no d2t needed).
        if self.draft_vocab_size is not None and int(self.draft_vocab_size) == int(self.vocab_size):
            self.draft_vocab_size = None
        if not self.layer_types:
            self.layer_types = ["full_attention"] * self.num_hidden_layers

    @property
    def out_vocab_size(self) -> int:
        return int(self.draft_vocab_size) if self.draft_vocab_size is not None else int(self.vocab_size)

    @property
    def max_draft(self) -> int:
        return max(1, int(self.block_size) - int(self.logits_start))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DSparkConfig":
        flat = dict(data)
        dflash = flat.get("dflash_config")
        if isinstance(dflash, Mapping):
            for k in (
                "block_size",
                "mask_token_id",
                "target_layer_ids",
                "num_target_layers",
                "projector_type",
                "markov_head_type",
                "markov_rank",
                "enable_confidence_head",
                "confidence_head_with_markov",
                "confidence_head_alpha",
                "sample_from_anchor",
                "logits_start",
                "causal",
            ):
                if k in dflash and k not in flat:
                    flat[k] = dflash[k]

        rp = flat.get("rope_parameters")
        rope_theta = flat.get("rope_theta")
        rope_scaling = flat.get("rope_scaling")
        if isinstance(rp, Mapping):
            if rope_theta is None and "rope_theta" in rp:
                rope_theta = rp["rope_theta"]
            if rope_scaling is None and rp.get("rope_type") not in (None, "default"):
                rope_scaling = dict(rp)

        vocab_size = int(flat.get("vocab_size", 130560))
        raw_dv = flat.get("draft_vocab_size")
        draft_vocab_size = (
            int(raw_dv) if (raw_dv is not None and int(raw_dv) != vocab_size) else None
        )

        if "logits_start" in flat:
            logits_start = int(flat["logits_start"])
        elif "sample_from_anchor" in flat:
            logits_start = 0 if bool(flat["sample_from_anchor"]) else 1
        else:
            logits_start = 0

        rope_trad = (
            (not bool(flat["rope_is_neox_style"]))
            if "rope_is_neox_style" in flat
            else bool(flat.get("rope_traditional", False))
        )

        qcfg = flat.get("quantization") or flat.get("quantization_config")
        quantization = dict(qcfg) if isinstance(qcfg, Mapping) and "bits" in qcfg else None

        n_layers = int(flat.get("num_hidden_layers", 5))
        taps = [int(x) for x in flat.get("target_layer_ids", [1, 7, 13, 19, 25])]

        return cls(
            architectures=list(flat.get("architectures", ["Qwen3DSparkModel"])),
            model_type=str(flat.get("model_type", "qwen3")),
            hidden_size=int(flat.get("hidden_size", 2048)),
            intermediate_size=int(flat.get("intermediate_size", 8192)),
            num_hidden_layers=n_layers,
            num_attention_heads=int(flat.get("num_attention_heads", 32)),
            num_key_value_heads=int(flat.get("num_key_value_heads", 2)),
            head_dim=int(flat.get("head_dim", 128)),
            hidden_act=str(flat.get("hidden_act", "silu")),
            rms_norm_eps=float(flat.get("rms_norm_eps", 1e-6)),
            vocab_size=vocab_size,
            draft_vocab_size=draft_vocab_size,
            max_position_embeddings=int(flat.get("max_position_embeddings", 524288)),
            rope_theta=float(rope_theta if rope_theta is not None else 5_000_000.0),
            rope_scaling=rope_scaling,
            rope_traditional=rope_trad,
            attention_bias=bool(flat.get("attention_bias", False)),
            mlp_bias=bool(flat.get("mlp_bias", False)),
            tie_word_embeddings=bool(flat.get("tie_word_embeddings", False)),
            sliding_window=flat.get("sliding_window"),
            layer_types=list(flat.get("layer_types") or ["full_attention"] * n_layers),
            final_logit_softcapping=flat.get("final_logit_softcapping"),
            block_size=int(flat.get("block_size", 7)),
            mask_token_id=int(flat.get("mask_token_id", 5)),
            logits_start=logits_start,
            causal_block=bool(flat.get("causal_block", flat.get("causal", False))),
            target_layer_ids=taps,
            num_target_layers=int(flat.get("num_target_layers", max(taps) + 1 if taps else 28)),
            projector_type=str(flat.get("projector_type", "dspark")),
            markov_head_type=str(flat.get("markov_head_type", "vanilla")),
            markov_rank=int(flat.get("markov_rank", 256)),
            enable_confidence_head=bool(flat.get("enable_confidence_head", True)),
            confidence_head_with_markov=bool(flat.get("confidence_head_with_markov", True)),
            confidence_head_alpha=float(flat.get("confidence_head_alpha", 1.0)),
            quantization=quantization,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "DSparkConfig":
        p = Path(path).expanduser()
        if p.is_dir():
            p = p / "config.json"
        return cls.from_dict(json.loads(p.read_text()))

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "architectures": list(self.architectures),
            "model_type": self.model_type,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "head_dim": self.head_dim,
            "hidden_act": self.hidden_act,
            "rms_norm_eps": self.rms_norm_eps,
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_parameters": {"rope_theta": self.rope_theta, "rope_type": "default"},
            "attention_bias": self.attention_bias,
            "mlp_bias": self.mlp_bias,
            "tie_word_embeddings": self.tie_word_embeddings,
            "layer_types": list(self.layer_types),
            "block_size": self.block_size,
            "mask_token_id": self.mask_token_id,
            "logits_start": self.logits_start,
            "target_layer_ids": list(self.target_layer_ids),
            "num_target_layers": self.num_target_layers,
            "projector_type": self.projector_type,
            "markov_head_type": self.markov_head_type,
            "markov_rank": self.markov_rank,
            "enable_confidence_head": self.enable_confidence_head,
            "confidence_head_with_markov": self.confidence_head_with_markov,
            "confidence_head_alpha": self.confidence_head_alpha,
        }
        if self.draft_vocab_size is not None:
            d["draft_vocab_size"] = self.draft_vocab_size
        if self.quantization is not None:
            d["quantization"] = dict(self.quantization)
        return d
