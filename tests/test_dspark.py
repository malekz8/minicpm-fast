"""Tests for DSpark drafter: real MiniCPM5-2B/15B schema verification + tiny E2E spec decoding + 4-bit quantization."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from minicpm5.config import DSparkConfig, MiniCPM5MoEConfig
from minicpm5.model import MiniCPM5MoEForCausalLM
from minicpm5.quantize_dspark import quantize_dspark_checkpoint
from minicpm5.spec.dspark import DSparkDraftModel, generate_dspark, generate_plain, load_dspark


def test_real_minicpm5_2b_dspark_schema_zero_ram():
    """Verify DSparkConfig & 62-tensor schema against ~/models/MiniCPM5-2B-DSpark without loading weights."""
    d2b = Path.home() / "models/MiniCPM5-2B-DSpark"
    if not (d2b / "config.json").exists():
        pytest.skip("MiniCPM5-2B-DSpark not present")

    cfg = DSparkConfig.from_file(d2b)
    assert cfg.architectures == ["Qwen3DSparkModel"]
    assert cfg.num_hidden_layers == 5
    assert cfg.hidden_size == 2048
    assert cfg.block_size == 7
    assert cfg.target_layer_ids == [1, 10, 20, 30, 39]
    assert cfg.vocab_size == 130560
    # Crucial: draft_vocab_size == vocab_size must normalize to None!
    assert cfg.draft_vocab_size is None
    assert cfg.out_vocab_size == 130560
    assert cfg.enable_confidence_head is True
    assert cfg.confidence_head_with_markov is True
    assert cfg.markov_rank == 256

    sf = d2b / "model.safetensors"
    if sf.exists():
        with open(sf, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        st_keys = {k for k in hdr if k != "__metadata__"}
        assert len(st_keys) == 62
        assert hdr["fc.weight"]["shape"] == [2048, 10240]
        assert hdr["confidence_head.proj.weight"]["shape"] == [1, 2304]
        assert hdr["markov_head.markov_w1.weight"]["shape"] == [130560, 256]
        assert hdr["markov_head.markov_w2.weight"]["shape"] == [130560, 256]

        # Verify our DSparkDraftModel parameter tree matches all 62 checkpoint keys 1:1
        from mlx.utils import tree_flatten

        # Build a tiny proxy config with identical structure (zero 130K weight alloc) just to check key names
        tiny_proxy = DSparkConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=5,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=64,
            block_size=7,
            mask_token_id=5,
            target_layer_ids=[1, 10, 20, 30, 39],
            num_target_layers=42,
            markov_rank=16,
            enable_confidence_head=True,
            confidence_head_with_markov=True,
        )
        m = DSparkDraftModel(tiny_proxy)
        model_keys = {k for k, _ in tree_flatten(m.parameters())}
        assert model_keys == st_keys


def test_real_minicpm5_15b_dspark_config():
    d15 = Path.home() / "models/MiniCPM5-15B-A2.5B-DSpark"
    if not (d15 / "config.json").exists():
        pytest.skip("MiniCPM5-15B-A2.5B-DSpark config.json not present")

    cfg = DSparkConfig.from_file(d15)
    assert cfg.num_hidden_layers == 5
    assert cfg.hidden_size == 2048
    assert cfg.intermediate_size == 8192
    assert cfg.num_attention_heads == 32
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.block_size == 7
    assert cfg.mask_token_id == 5
    assert cfg.target_layer_ids == [1, 7, 13, 19, 25]
    assert cfg.draft_vocab_size is None
    assert cfg.vocab_size == 130560


def _make_tiny_target_and_drafter():
    mx.random.seed(55)
    tcfg = MiniCPM5MoEConfig(
        hidden_size=128,
        num_hidden_layers=6,
        intermediate_size=256,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        eos_token_id=[1],
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        moe_intermediate_size=128,
        quantization=None,
    )
    target = MiniCPM5MoEForCausalLM(tcfg, quantized_switch=False)

    dcfg = DSparkConfig(
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        draft_vocab_size=256,  # must normalize to None
        block_size=7,
        mask_token_id=5,
        target_layer_ids=[1, 3, 5],
        num_target_layers=6,
        markov_rank=64,
        enable_confidence_head=True,
        confidence_head_with_markov=True,
    )
    drafter = DSparkDraftModel(dcfg)
    drafter.bind(target)
    mx.eval(target.parameters(), drafter.parameters())
    return target, drafter


def test_dspark_greedy_exact_match_with_plain():
    target, drafter = _make_tiny_target_and_drafter()
    prompt = [10, 20, 30, 40, 50]

    plain = generate_plain(target, prompt, max_new_tokens=16, temperature=0.0, eos_ids={999})
    spec = generate_dspark(
        target,
        drafter,
        prompt,
        max_new_tokens=16,
        temperature=0.0,
        confidence_threshold=0.3,
        eos_ids={999},
    )
    assert spec.token_ids == plain.token_ids
    assert spec.gen_tokens == 16
    assert spec.rounds >= 1


def test_dspark_sampled_kl0_and_kkt_opt():
    target, drafter = _make_tiny_target_and_drafter()
    prompt = [12, 24, 36, 48]

    # Exact KL=0 speculative sampling
    st_exact = generate_dspark(
        target,
        drafter,
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        kl_mu=None,
        measure_kl=True,
        confidence_threshold=0.3,
        eos_ids={999},
        seed=7,
    )
    assert st_exact.gen_tokens == 12
    assert st_exact.mean_kld is not None
    assert st_exact.mean_kld < 1e-9

    # KKT KL-optimal speculative sampling (kl_mu=0.9)
    st_opt = generate_dspark(
        target,
        drafter,
        prompt,
        max_new_tokens=12,
        temperature=0.8,
        top_k=20,
        top_p=0.95,
        kl_mu=0.9,
        measure_kl=True,
        confidence_threshold=0.3,
        eos_ids={999},
        seed=7,
    )
    assert st_opt.gen_tokens == 12
    assert st_opt.mean_kld is not None
    assert st_opt.mean_kld >= 0.0


def test_quantize_dspark_roundtrip(tmp_path: Path):
    target, drafter = _make_tiny_target_and_drafter()
    src = tmp_path / "dspark_bf16"
    dst = tmp_path / "dspark_q4"
    src.mkdir()

    from mlx.utils import tree_flatten

    flat = dict(tree_flatten(drafter.parameters()))
    mx.save_safetensors(str(src / "model.safetensors"), flat)
    (src / "config.json").write_text(json.dumps(drafter.config.to_dict(), indent=2))

    rep = quantize_dspark_checkpoint(src, dst, bits=4, group_size=64, verbose=False)
    assert rep["compression_ratio"] > 1.5
    assert (dst / "model.safetensors").exists()

    q_drafter = load_dspark(dst, target_model=target, draft_lm_head_bits=4)
    st = generate_dspark(target, q_drafter, [10, 20, 30], max_new_tokens=8, temperature=0.0, eos_ids={999})
    assert st.gen_tokens == 8


def test_custom_bench_api_signatures():
    """Verify exact call signatures used by custom_bench/backends.py (generate_m1 & generate_dspark)."""
    from minicpm5.model import generate_m1

    class _DummyTok:
        def encode(self, s: str, add_special_tokens: bool = False):
            return [10 + (ord(c) % 40) for c in s[:8]]

        def decode(self, ids: list[int], skip_special_tokens: bool = True):
            return " ".join(str(i) for i in ids)

        def convert_tokens_to_ids(self, tok: str):
            return -1

    target, drafter = _make_tiny_target_and_drafter()
    target.config.eos_token_id = [999]
    drafter.fuse_projections()
    tok = _DummyTok()

    r_m1 = generate_m1(target, tok, "hello world", max_tokens=10, temp=0.0, seed=7)
    assert isinstance(r_m1, dict) and r_m1["gen_tokens"] == 10 and "decode_tps" in r_m1

    r_ds = generate_dspark(
        target,
        drafter,
        tok,
        "hello world",
        max_tokens=10,
        temp=0.0,
        top_k=20,
        top_p=0.95,
        confidence_threshold=0.3,
        kl_mu=None,
        seed=7,
    )
    assert isinstance(r_ds, dict) and r_ds["gen_tokens"] == 10
    assert r_ds["text"] == r_m1["text"]


def test_real_minicpm5_15b_dspark_4bit_header_zero_ram():
    """Verify quantized ~/models/MiniCPM5-15B-A2.5B-DSpark-4bit config & 138-tensor header."""
    d4 = Path.home() / "models/MiniCPM5-15B-A2.5B-DSpark-4bit"
    if not (d4 / "model.safetensors").exists():
        pytest.skip("MiniCPM5-15B-A2.5B-DSpark-4bit not present")
    cfg = DSparkConfig.from_file(d4)
    assert cfg.quantization == {"group_size": 64, "bits": 4, "mode": "affine"}
    assert cfg.draft_vocab_size is None
    with open(d4 / "model.safetensors", "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    keys = {k for k in hdr if k != "__metadata__"}
    assert len(keys) == 138
    assert "fc.scales" in keys and "markov_head.markov_w2.scales" in keys
    assert "confidence_head.proj.weight" in keys and "confidence_head.proj.scales" not in keys
