"""Tests for streaming LoRA merge (Stage 3 + Stage 4, 2D + 3D stacked MoE) and runtime LoRAAdapter."""
from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from minicpm5.config import MiniCPM5MoEConfig
from minicpm5.lora import LoRAAdapter
from minicpm5.merge_lora import merge_lora_streaming
from minicpm5.model import MiniCPM5MoEForCausalLM, load_fast


def _create_tiny_quantized_checkpoint(out_dir: Path) -> tuple[MiniCPM5MoEConfig, dict[str, mx.array]]:
    mx.random.seed(77)
    cfg = MiniCPM5MoEConfig(
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        use_gated_attention=True,
        vocab_size=128,
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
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
    flat = dict(tree_flatten(model.parameters()))
    mx.eval(*flat.values())

    out_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out_dir / "model.safetensors"), flat)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    return cfg, flat


def test_streaming_two_stage_merge_2d_and_3d_moe(tmp_path: Path):
    base_dir = tmp_path / "base"
    lora_dir = tmp_path / "unbound_lora"
    merged_dir = tmp_path / "merged"
    lora_dir.mkdir()

    cfg, base_w = _create_tiny_quantized_checkpoint(base_dir)
    r = 8
    alpha1, alpha2 = 16.0, 8.0
    s1, s2 = alpha1 / r, alpha2 / r

    mx.random.seed(101)
    # Build Stage 3 (s1) and Stage 4 (s2) adapters covering:
    # - 2D self_attn.q_proj [256, 128]
    # - 2D L0 dense mlp.gate_proj [256, 128]
    # - 2D L1 shared_experts.down_proj [128, 128]
    # - 3D stacked L1 experts.gate_up_proj [8, 256, 128] (split [:128] -> gate, [128:] -> up)
    # - 3D stacked L1 experts.down_proj [8, 128, 128]
    def _make_stage(seed: int, alpha: float, fname: str):
        mx.random.seed(seed)
        tensors = {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (mx.random.normal((r, 128)) * 0.05).astype(mx.float16),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (mx.random.normal((256, r)) * 0.05).astype(mx.float16),
            "model.layers.0.mlp.gate_proj.lora_A.weight": (mx.random.normal((r, 128)) * 0.05).astype(mx.float16),
            "model.layers.0.mlp.gate_proj.lora_B.weight": (mx.random.normal((256, r)) * 0.05).astype(mx.float16),
            "model.layers.1.mlp.shared_experts.down_proj.lora_A.weight": (mx.random.normal((r, 128)) * 0.05).astype(mx.float16),
            "model.layers.1.mlp.shared_experts.down_proj.lora_B.weight": (mx.random.normal((128, r)) * 0.05).astype(mx.float16),
            "model.layers.1.mlp.experts.gate_up_proj.lora_A.weight": (mx.random.normal((8, r, 128)) * 0.05).astype(mx.float16),
            "model.layers.1.mlp.experts.gate_up_proj.lora_B.weight": (mx.random.normal((8, 256, r)) * 0.05).astype(mx.float16),
            "model.layers.1.mlp.experts.down_proj.lora_A.weight": (mx.random.normal((8, r, 128)) * 0.05).astype(mx.float16),
            "model.layers.1.mlp.experts.down_proj.lora_B.weight": (mx.random.normal((8, 128, r)) * 0.05).astype(mx.float16),
        }
        mx.eval(*tensors.values())
        mx.save_safetensors(str(lora_dir / fname), tensors, metadata={"lora_alpha": str(alpha), "r": str(r)})
        return tensors

    st3 = _make_stage(201, alpha1, "01_s3_sft_r8.safetensors")
    st4 = _make_stage(202, alpha2, "02_s4_dpo_r8.safetensors")

    rep = merge_lora_streaming(
        base_dir,
        [lora_dir],  # directory expansion loads 01 before 02
        merged_dir,
        verbose=False,
    )
    assert rep["merged_targets"] == 6  # q_proj, L0 gate_proj, L1 shared down_proj, L1 switch gate, up, down
    assert rep["unmatched_keys"] == {}

    merged_w = mx.load(str(merged_dir / "model.safetensors"))

    # Verify 2D target (q_proj) matches FP32 reference within 4-bit quantization tolerance
    def _dq(wmap, pref):
        return mx.dequantize(
            wmap[f"{pref}.weight"], wmap[f"{pref}.scales"], wmap[f"{pref}.biases"], group_size=64, bits=4
        ).astype(mx.float32)

    q_base = _dq(base_w, "model.layers.0.self_attn.q_proj")
    q_ref = (
        q_base
        + s1 * (st3["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].astype(mx.float32)
                @ st3["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"].astype(mx.float32))
        + s2 * (st4["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"].astype(mx.float32)
                @ st4["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"].astype(mx.float32))
    )
    q_got = _dq(merged_w, "model.layers.0.self_attn.q_proj")
    mx.eval(q_ref, q_got)
    assert float(mx.abs(q_ref - q_got).mean().item()) < 0.03

    # Verify 3D MoE gate_proj (first half of gate_up_proj) and up_proj (second half)
    for half, pref in [(slice(0, 128), "model.layers.1.mlp.switch_mlp.gate_proj"),
                       (slice(128, 256), "model.layers.1.mlp.switch_mlp.up_proj")]:
        b3 = _dq(base_w, pref)
        d3 = (
            s1 * (st3["model.layers.1.mlp.experts.gate_up_proj.lora_B.weight"][:, half, :].astype(mx.float32)
                  @ st3["model.layers.1.mlp.experts.gate_up_proj.lora_A.weight"].astype(mx.float32))
            + s2 * (st4["model.layers.1.mlp.experts.gate_up_proj.lora_B.weight"][:, half, :].astype(mx.float32)
                    @ st4["model.layers.1.mlp.experts.gate_up_proj.lora_A.weight"].astype(mx.float32))
        )
        ref3 = b3 + d3
        got3 = _dq(merged_w, pref)
        mx.eval(ref3, got3)
        assert float(mx.abs(ref3 - got3).mean().item()) < 0.03

    # Confirm merged checkpoint loads cleanly via load_fast
    model, _ = load_fast(merged_dir, ssd_embed=True, expert_budget_mb="full", fuse=True)
    out = model(mx.array([[1, 2, 3]], dtype=mx.int32))
    mx.eval(out)
    assert out.shape == (1, 3, cfg.vocab_size)
    model.close()


def test_in_ram_runtime_lora_matches_disk_merge_full_and_les(tmp_path: Path):
    """Verify 0-extra-disk / 0-extra-RAM InRAMLoRAMerger (full resident AND tight LES slot-fill)
    matches disk-merged checkpoint logits exactly!"""
    base_dir = tmp_path / "base24"
    lora_dir = tmp_path / "unbound_lora24"
    disk_merged_dir = tmp_path / "disk_merged24"
    lora_dir.mkdir()

    # Use 24 routed experts so tight LES (16 slots < 24) actively exercises cold SSD merge-on-slot-fill!
    mx.random.seed(404)
    cfg = MiniCPM5MoEConfig(
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        first_k_dense_replace=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        use_gated_attention=True,
        vocab_size=128,
        n_routed_experts=24,
        n_shared_experts=1,
        num_experts_per_tok=4,
        moe_intermediate_size=128,
        quantization={"group_size": 64, "bits": 4},
    )
    m_init = MiniCPM5MoEForCausalLM(cfg, quantized_switch=True)
    # Randomize router weight so cold experts 16..23 are actually selected during forward!
    m_init.model.layers[1].mlp.gate.weight = mx.random.normal((24, 128)).astype(mx.float16)
    nn.quantize(
        m_init,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: isinstance(m, nn.Linear) and p != "lm_head",
    )
    flat = dict(tree_flatten(m_init.parameters()))
    mx.eval(*flat.values())
    base_dir.mkdir()
    mx.save_safetensors(str(base_dir / "model.safetensors"), flat)
    (base_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    r = 8
    for idx, (seed, alpha, fname) in enumerate([(501, 16.0, "01_s3_sft.safetensors"), (502, 16.0, "02_s4_dpo.safetensors")]):
        mx.random.seed(seed)
        tensors = {
            "model.layers.0.self_attn.k_proj.lora_A": (mx.random.normal((r, 128)) * 0.05).astype(mx.bfloat16),
            "model.layers.0.self_attn.k_proj.lora_B": (mx.random.normal((64, r)) * 0.05).astype(mx.bfloat16),
            "model.layers.0.mlp.gate_proj.lora_A": (mx.random.normal((r, 128)) * 0.05).astype(mx.bfloat16),
            "model.layers.0.mlp.gate_proj.lora_B": (mx.random.normal((256, r)) * 0.05).astype(mx.bfloat16),
            "model.layers.1.mlp.shared_experts.down_proj.lora_A": (mx.random.normal((r, 128)) * 0.05).astype(mx.bfloat16),
            "model.layers.1.mlp.shared_experts.down_proj.lora_B": (mx.random.normal((128, r)) * 0.05).astype(mx.bfloat16),
            "model.layers.1.mlp.experts.gate_up_proj.lora_A": (mx.random.normal((24, r, 128)) * 0.05).astype(mx.bfloat16),
            "model.layers.1.mlp.experts.gate_up_proj.lora_B": (mx.random.normal((24, 256, r)) * 0.05).astype(mx.bfloat16),
            "model.layers.1.mlp.experts.down_proj.lora_A": (mx.random.normal((24, r, 128)) * 0.05).astype(mx.bfloat16),
            "model.layers.1.mlp.experts.down_proj.lora_B": (mx.random.normal((24, 128, r)) * 0.05).astype(mx.bfloat16),
        }
        mx.eval(*tensors.values())
        mx.save_safetensors(str(lora_dir / fname), tensors, metadata={"alpha": str(alpha), "r": str(r)})

    # 1) Disk-merged reference
    merge_lora_streaming(base_dir, [lora_dir], disk_merged_dir, verbose=False)
    m_disk, _ = load_fast(disk_merged_dir, ssd_embed=True, expert_budget_mb="full", fuse=True)

    # 2) In-RAM runtime merge (full resident)
    m_ram_full, _ = load_fast(base_dir, ssd_embed=True, expert_budget_mb="full", fuse=True, lora_paths=[lora_dir])
    assert m_ram_full._lora_merger is None  # closed immediately after full resident startup merge!

    # 3) In-RAM runtime merge + tight LES streaming (16/24 slots -> forces cold SSD misses & merge-on-slot-fill!)
    m_ram_les, _ = load_fast(base_dir, ssd_embed=True, expert_budget_mb=0, fuse=True, lora_paths=[lora_dir])
    assert m_ram_les._les_bank is not None and m_ram_les._les_bank.slots_per_layer == 16
    assert m_ram_les._lora_merger is not None

    # 4) Unmerged base (sanity check that LoRA actually changed logits)
    m_base, _ = load_fast(base_dir, ssd_embed=True, expert_budget_mb="full", fuse=True)

    inp = mx.array([[1, 7, 19, 33, 64, 100]], dtype=mx.int32)
    l_disk = m_disk(inp)
    l_full = m_ram_full(inp)
    l_les = m_ram_les(inp)
    l_base = m_base(inp)
    mx.eval(l_disk, l_full, l_les, l_base)

    # Verify LoRA actually shifted logits away from base
    assert float(mx.abs(l_disk - l_base).max().item()) > 1e-2

    # Verify In-RAM full resident AND In-RAM LES slot-fill match disk-merged checkpoint!
    np.testing.assert_allclose(
        np.asarray(l_full.astype(mx.float32)),
        np.asarray(l_disk.astype(mx.float32)),
        atol=2e-3,
        rtol=2e-3,
    )
    np.testing.assert_allclose(
        np.asarray(l_les.astype(mx.float32)),
        np.asarray(l_disk.astype(mx.float32)),
        atol=2e-3,
        rtol=2e-3,
    )
    # Confirm cold LES expert merges actually fired!
    assert m_ram_les._lora_merger.cold_merges > 0

    for m in (m_disk, m_ram_full, m_ram_les, m_base):
        m.close()


def test_runtime_lora_adapter_2d(tmp_path: Path):
    base_dir = tmp_path / "base"
    _create_tiny_quantized_checkpoint(base_dir)
    adapter_path = tmp_path / "rt.safetensors"
    mx.random.seed(303)
    a_t = (mx.random.normal((8, 128)) * 0.1).astype(mx.float16)
    b_t = (mx.random.normal((256, 8)) * 0.1).astype(mx.float16)
    mx.save_safetensors(
        str(adapter_path),
        {
            "model.layers.0.self_attn.q_proj.lora_A.weight": a_t,
            "model.layers.0.self_attn.q_proj.lora_B.weight": b_t,
        },
        metadata={"lora_alpha": "16"},
    )

    m_base, _ = load_fast(base_dir, ssd_embed=False, expert_budget_mb="full", fuse=False)
    m_rt, _ = load_fast(base_dir, ssd_embed=False, expert_budget_mb="full", fuse=False)

    res = LoRAAdapter([adapter_path]).attach(m_rt)
    assert res["wrapped_2d_modules"] == 1

    inp = mx.array([[4, 5, 6]], dtype=mx.int32)
    l_base = m_base(inp)
    l_rt = m_rt(inp)
    mx.eval(l_base, l_rt)
    # Output must differ noticeably because of non-zero LoRA delta
    assert float(mx.abs(l_base - l_rt).max().item()) > 1e-3
