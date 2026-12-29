"""Tests for MiniCPM5MoEForCausalLM: unfused vs fused equivalence, KV rollback, Q8 KV, taps, and guard."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from minicpm5.config import MiniCPM5MoEConfig
from minicpm5.guard import phys_footprint, preflight_check
from minicpm5.kv import rollback_cache
from minicpm5.model import MiniCPM5MoEForCausalLM


def _make_tiny_config(**overrides) -> MiniCPM5MoEConfig:
    base = dict(
        hidden_size=128,
        num_hidden_layers=4,
        intermediate_size=256,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        use_gated_attention=True,
        vocab_size=256,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        routed_scaling_factor=3.66,
        quantization={"group_size": 64, "bits": 4},
    )
    base.update(overrides)
    return MiniCPM5MoEConfig(**base)


def test_unfused_vs_fused_projection_equivalence():
    mx.random.seed(11)
    cfg = _make_tiny_config()
    model = MiniCPM5MoEForCausalLM(cfg, use_qk_norm=True, quantized_switch=True)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and p != "lm_head",
    )
    mx.eval(model.parameters())

    ids = mx.array([[3, 17, 42, 99, 5]], dtype=mx.int32)
    c1 = model.make_cache()
    logits_unfused, taps_unfused = model.forward_with_taps(ids, cache=c1, capture_layers=[1, 2, 3])
    mx.eval(logits_unfused, taps_unfused)

    info = model.fuse_projections()
    assert info["qkv_fused"] == 4
    assert info["gate_up_fused"] == 4

    c2 = model.make_cache()
    logits_fused, taps_fused = model.forward_with_taps(ids, cache=c2, capture_layers=[1, 2, 3])
    mx.eval(logits_fused, taps_fused)

    assert taps_fused is not None
    assert taps_fused.shape == (1, 5, 3 * cfg.hidden_size)
    max_diff = float(mx.abs(logits_unfused.astype(mx.float32) - logits_fused.astype(mx.float32)).max().item())
    assert max_diff < 2e-2, f"fused vs unfused drift too large: {max_diff}"


def test_kv_cache_rollback_exact():
    mx.random.seed(21)
    cfg = _make_tiny_config()
    model = MiniCPM5MoEForCausalLM(cfg, quantized_switch=False)
    mx.eval(model.parameters())

    prompt = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
    spec_bad = mx.array([[5, 6, 7]], dtype=mx.int32)
    real_next = mx.array([[8]], dtype=mx.int32)

    # Path A: prompt -> real_next
    ca = model.make_cache()
    _ = model(prompt, cache=ca)
    la = model(real_next, cache=ca)
    mx.eval(la)

    # Path B: prompt -> spec_bad -> rollback(3) -> real_next
    cb = model.make_cache()
    _ = model(prompt, cache=cb)
    _ = model(spec_bad, cache=cb)
    assert cb[0].offset == 7
    rollback_cache(cb, 3)
    assert cb[0].offset == 4
    lb = model(real_next, cache=cb)
    mx.eval(lb)

    np.testing.assert_allclose(
        np.asarray(la.astype(mx.float32)),
        np.asarray(lb.astype(mx.float32)),
        atol=1e-4,
        rtol=1e-4,
    )


def test_q8_kv_cache_and_chunked_prefill():
    mx.random.seed(31)
    cfg = _make_tiny_config()
    model = MiniCPM5MoEForCausalLM(cfg, quantized_switch=False)
    mx.eval(model.parameters())

    ids = mx.array([list(range(1, 25))], dtype=mx.int32)
    c_fp16 = model.make_cache(kv_bits=16)
    l16, t16 = model.prefill_chunked(ids, c_fp16, chunk_size=8, capture_layers=[1, 3])
    assert c_fp16[0].offset == 24
    assert t16 is not None and t16.shape == (1, 24, 2 * cfg.hidden_size)

    c_q8 = model.make_cache(kv_bits=8, kv_group_size=32)
    l8, _ = model.prefill_chunked(ids, c_q8, chunk_size=8, capture_layers=None)
    assert c_q8[0].offset == 24
    # Q8 KV cache should closely track FP16 logits
    diff = float(mx.abs(l16.astype(mx.float32) - l8.astype(mx.float32)).mean().item())
    assert diff < 0.05


def test_separate_gate_attention_variant():
    mx.random.seed(41)
    cfg = _make_tiny_config(use_gated_attention=True)
    model = MiniCPM5MoEForCausalLM(cfg, has_separate_gate=True, quantized_switch=False)
    mx.eval(model.parameters())
    logits = model(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(logits)
    assert logits.shape == (1, 3, cfg.vocab_size)


def test_guard_preflight_and_phys_footprint():
    fp = phys_footprint()
    assert fp > 0
    ok_res = preflight_check(need_gb=7.5, ram_total_bytes=16_000_000_000, wired_total_bytes=4_000_000_000)
    assert ok_res["ok"] is True
    bad_res = preflight_check(need_gb=12.0, ram_total_bytes=16_000_000_000, wired_total_bytes=4_000_000_000)
    assert bad_res["ok"] is False
    assert "safe to use" in bad_res["reason"]
