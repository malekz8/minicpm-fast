"""Tests for SSDEmbedding (bit-identical + LRU) and LESExpertBank (budgeted slots + L+1 prefetch)."""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from minicpm5.config import MiniCPM5MoEConfig
from minicpm5.les import LESExpertBank, SSDEmbedding
from minicpm5.model import MiniCPM5MoEForCausalLM, load_fast


def _write_tiny_checkpoint(out_dir: Path) -> MiniCPM5MoEConfig:
    mx.random.seed(88)
    cfg = MiniCPM5MoEConfig(
        hidden_size=128,
        num_hidden_layers=3,
        intermediate_size=256,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        n_routed_experts=24,
        n_shared_experts=1,
        num_experts_per_tok=4,
        moe_intermediate_size=128,
        quantization={"group_size": 64, "bits": 4},
    )
    model = MiniCPM5MoEForCausalLM(cfg, quantized_switch=True)
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and p != "lm_head",
    )
    # Save embed_tokens in BF16 just like real MiniCPM5-15B-A2.5B-MLX
    model.model.embed_tokens.weight = model.model.embed_tokens.weight.astype(mx.bfloat16)
    flat = dict(tree_flatten(model.parameters()))
    mx.eval(*flat.values())

    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "model.safetensors"), flat)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    return cfg


def test_ssd_embedding_bit_identical_and_lru(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    _write_tiny_checkpoint(ckpt)
    raw = mx.load(str(ckpt / "model.safetensors"))["model.embed_tokens.weight"]

    ssd_emb = SSDEmbedding(ckpt, lru_capacity=32)
    ids = mx.array([[0, 5, 17, 255, 5, 17]], dtype=mx.int32)
    got = ssd_emb(ids)
    ref = raw[ids]
    mx.eval(got, ref)

    assert got.dtype == mx.bfloat16
    # Bit-identical BF16 comparison
    np.testing.assert_array_equal(
        np.asarray(got.view(mx.uint16)),
        np.asarray(ref.view(mx.uint16)),
    )
    assert ssd_emb.misses == 4
    assert ssd_emb.hits == 2
    assert ssd_emb.hit_rate > 0.3
    ssd_emb.close()


def test_les_expert_bank_tight_budget_matches_full_resident(tmp_path: Path):
    ckpt = tmp_path / "ckpt"
    cfg = _write_tiny_checkpoint(ckpt)

    # Full resident reference
    m_full, _ = load_fast(ckpt, ssd_embed=False, expert_budget_mb="full", fuse=True)
    assert m_full.load_info["les"]["fully_resident"] is True

    # Tight LES budget: force fewer slots than n_routed_experts (e.g. 16 slots out of 24 experts!)
    m_les, _ = load_fast(ckpt, ssd_embed=True, expert_budget_mb=0, fuse=True)
    assert m_les._les_bank is not None
    # With 24 experts and min_slots clamp=16, slots_per_layer = 16 < 24 -> active streaming!
    assert m_les._les_bank.slots_per_layer == 16
    assert m_les._les_bank.fully_resident is False

    ids = mx.array([[1, 15, 42, 100, 200, 7]], dtype=mx.int32)
    l_full = m_full(ids)
    l_les = m_les(ids)
    mx.eval(l_full, l_les)

    # Exact numerical equivalence between full resident and LES-streamed execution!
    # (2e-3 tolerance accounts for FP32 intermediate in fused_swiglu vs FP16 nn.silu)
    np.testing.assert_allclose(
        np.asarray(l_les.astype(mx.float32)),
        np.asarray(l_full.astype(mx.float32)),
        atol=2e-3,
        rtol=2e-3,
    )

    # Also test explicit L+1 prefetch lookahead and subsequent hit
    m_les._les_bank.prefetch_experts(1, [20, 21, 22, 23])
    # Run another decode token that exercises router + L+1 prefetch path
    c_full = m_full.make_cache()
    c_les = m_les.make_cache()
    _ = m_full(ids, cache=c_full)
    _ = m_les(ids, cache=c_les)
    step_full = m_full(mx.array([[9]], dtype=mx.int32), cache=c_full)
    step_les = m_les(mx.array([[9]], dtype=mx.int32), cache=c_les)
    mx.eval(step_full, step_les)

    np.testing.assert_allclose(
        np.asarray(step_les.astype(mx.float32)),
        np.asarray(step_full.astype(mx.float32)),
        atol=2e-3,
        rtol=2e-3,
    )
    st = m_les._les_bank.stats()
    assert st["prefetches"] >= 1
    assert st["hits"] + st["misses"] > 0

    # Test incremental promote_from_counts() preserves exact output after swapping fused slots
    m_les._les_bank.record_routing = True
    m_les._les_bank.route_counts.clear()
    _ = m_les(ids)
    m_les._les_bank.record_routing = False
    swaps = m_les._les_bank.promote_from_counts()
    assert swaps >= 0
    l_after = m_les(ids)
    mx.eval(l_after)
    np.testing.assert_allclose(
        np.asarray(l_after.astype(mx.float32)),
        np.asarray(l_full.astype(mx.float32)),
        atol=2e-3,
        rtol=2e-3,
    )

    m_full.close()
    m_les.close()
