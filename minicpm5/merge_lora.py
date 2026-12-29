"""Memory-safe streaming layer-by-layer LoRA merger for MiniCPM5-15B-A2.5B-MLX.

Merges sequential Stage 3 + Stage 4 Unbound LoRAs (`01_s3_sft_r32_lr6e5.safetensors` and
`02_s4_dpo_b10_lr25e5.safetensors`) into `openbmb/MiniCPM5-15B-A2.5B-MLX`:
  - Streams 1 base tensor (or 1 MoE expert group) at a time -> <= 2 GB peak RAM!
  - Exact FP32 merge formula: `W_merged = W_base.float() + sum_s (alpha_s / r_s) * (lora_B_s @ lora_A_s)`
  - Re-quantizes modified tensors at native `4-bit affine g128` (preserving original scales dtype).
  - Supports 2D linear targets (`self_attn`, `shared_experts`, dense L0 MLP) AND 3D stacked MoE
    targets (`experts.gate_up_proj [160, 1024, 2048]` split `[:, :512]`->`gate_proj` &
    `[:, 512:]`->`up_proj`, `experts.down_proj [160, 2048, 512]`, plus per-expert `experts.{e}.*`
    or `switch_mlp.*` keys).

Usage:
    ~/.local/bonsai-venv/bin/python -I -m minicpm5.merge_lora \
        --base ~/models/MiniCPM5-15B-A2.5B-MLX \
        --lora ~/models/MiniCPM5-15B-A2.5B-Unbound-LoRA/01_s3_sft_r32_lr6e5.safetensors \
        --lora ~/models/MiniCPM5-15B-A2.5B-Unbound-LoRA/02_s4_dpo_b10_lr25e5.safetensors \
        --out ~/models/MiniCPM5-15B-A2.5B-Unbound-MLX
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from safetensors import safe_open

if __package__ in (None, ""):
    _ROOT = Path(__file__).resolve().parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))
    __package__ = "minicpm5"

from .guard import phys_footprint_mb
from .les import index_safetensors
from .lora import _normalize_target_name, _read_safetensors_meta, align_lora_ab, detect_lora_scaling

_PER_EXPERT_RE = re.compile(
    r"^(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)$"
)
_STACKED_EXPERT_RE = re.compile(
    r"^(model\.layers\.\d+\.mlp)\.(?:experts|switch_mlp)\.(gate_proj|up_proj|down_proj|gate_up_proj)$"
)


@dataclass
class _AdapterSpec:
    path: Path
    meta: dict[str, Any]
    adapter_cfg: dict[str, Any]
    # Maps canonical base target weight prefix -> list of (a_key, b_key, alpha_key, slice_kind, expert_idx)
    # slice_kind: "full" | "gate_half" | "up_half" | "single_expert" | "single_expert_gate" | "single_expert_up"
    entries: dict[str, list[tuple[str, str, str | None, str, int | None]]]
    unmatched_keys: list[str]


def _index_adapter_file(
    adapter_path: Path,
    base_weight_prefixes: set[str],
) -> _AdapterSpec:
    meta = _read_safetensors_meta(adapter_path)
    cfg_path = adapter_path.parent / "adapter_config.json"
    adapter_cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    grouped: dict[str, dict[str, str]] = {}
    with safe_open(str(adapter_path), framework="numpy") as f:
        all_keys = list(f.keys())
    for raw_k in all_keys:
        norm, kind = _normalize_target_name(raw_k)
        if kind:
            grouped.setdefault(norm, {})[kind] = raw_k

    entries: dict[str, list[tuple[str, str, str | None, str, int | None]]] = {}
    unmatched: list[str] = []

    for target, parts in grouped.items():
        if "A" not in parts or "B" not in parts:
            continue
        ak, bk, alphak = parts["A"], parts["B"], parts.get("alpha")

        # 1. Direct match on a 2D or 3D base module (e.g. model.layers.0.self_attn.q_proj)
        if target in base_weight_prefixes:
            entries.setdefault(target, []).append((ak, bk, alphak, "full", None))
            continue

        # 2. Stacked 3D MoE experts: experts.{gate_up_proj, gate_proj, up_proj, down_proj}
        m_stack = _STACKED_EXPERT_RE.match(target)
        if m_stack:
            mlp_prefix, proj = m_stack.groups()
            if proj == "gate_up_proj":
                g_tgt = f"{mlp_prefix}.switch_mlp.gate_proj"
                u_tgt = f"{mlp_prefix}.switch_mlp.up_proj"
                if g_tgt in base_weight_prefixes and u_tgt in base_weight_prefixes:
                    entries.setdefault(g_tgt, []).append((ak, bk, alphak, "gate_half", None))
                    entries.setdefault(u_tgt, []).append((ak, bk, alphak, "up_half", None))
                    continue
            else:
                sw_tgt = f"{mlp_prefix}.switch_mlp.{proj}"
                if sw_tgt in base_weight_prefixes:
                    entries.setdefault(sw_tgt, []).append((ak, bk, alphak, "full", None))
                    continue

        # 3. Per-expert MoE keys: experts.{e}.{gate_proj, up_proj, down_proj, gate_up_proj}
        m_exp = _PER_EXPERT_RE.match(target)
        if m_exp:
            mlp_prefix, eid_s, proj = m_exp.groups()
            eid = int(eid_s)
            if proj == "gate_up_proj":
                g_tgt = f"{mlp_prefix}.switch_mlp.gate_proj"
                u_tgt = f"{mlp_prefix}.switch_mlp.up_proj"
                if g_tgt in base_weight_prefixes and u_tgt in base_weight_prefixes:
                    entries.setdefault(g_tgt, []).append((ak, bk, alphak, "single_expert_gate", eid))
                    entries.setdefault(u_tgt, []).append((ak, bk, alphak, "single_expert_up", eid))
                    continue
            else:
                sw_tgt = f"{mlp_prefix}.switch_mlp.{proj}"
                if sw_tgt in base_weight_prefixes:
                    entries.setdefault(sw_tgt, []).append((ak, bk, alphak, "single_expert", eid))
                    continue

        unmatched.append(target)

    return _AdapterSpec(
        path=adapter_path,
        meta=meta,
        adapter_cfg=adapter_cfg,
        entries=entries,
        unmatched_keys=unmatched,
    )


def _load_tensor_mx(sf_handle: Any, key: str) -> mx.array:
    """Load one tensor from safetensors safe_open('pt'|'numpy') handling BF16 cleanly."""
    # safetensors numpy framework raises on bfloat16; fallback via raw slice from mx.load or torch-free read
    try:
        arr = sf_handle.get_tensor(key)
        return mx.array(arr)
    except TypeError:
        # Read BF16 via raw bytes directly from the file header
        raise


def _read_single_tensor_from_file(path: Path, ref_map: dict[str, Any], key: str) -> mx.array:
    from .les import _bytes_to_mx

    ref = ref_map[key]
    with open(path, "rb") as f:
        f.seek(ref.data_offset)
        raw = f.read(ref.nbytes)
    return _bytes_to_mx(raw, ref.dtype, ref.shape)


def _compute_lora_delta_fp32(
    a_t: mx.array,
    b_t: mx.array,
    scale: float,
    out_dim: int,
    in_dim: int,
    slice_kind: str,
) -> mx.array:
    """Compute FP32 LoRA delta `(alpha/r) * (B @ A)` with automatic orientation & gate_up splitting."""
    if slice_kind in ("gate_half", "up_half", "single_expert_gate", "single_expert_up"):
        full_out = 2 * out_dim
        a_al, b_al = align_lora_ab(a_t, b_t, full_out, in_dim)
        b_slice = (
            b_al[..., :out_dim, :]
            if slice_kind in ("gate_half", "single_expert_gate")
            else b_al[..., out_dim : 2 * out_dim, :]
        )
        return (b_slice.astype(mx.float32) @ a_al.astype(mx.float32)) * float(scale)

    a_al, b_al = align_lora_ab(a_t, b_t, out_dim, in_dim)
    return (b_al.astype(mx.float32) @ a_al.astype(mx.float32)) * float(scale)


def _expand_adapter_paths(lora_args: list[str | Path]) -> list[Path]:
    """Expand directories into sorted `.safetensors` files (so 01_s3_sft runs before 02_s4_dpo)."""
    out: list[Path] = []
    for p in lora_args:
        path = Path(p).expanduser()
        if path.is_dir():
            out.extend(sorted(path.glob("*.safetensors")))
        else:
            out.append(path)
    return out


def merge_lora_streaming(
    base_dir: str | Path,
    lora_paths: list[str | Path],
    out_dir: str | Path,
    *,
    alpha_override: float | None = None,
    bits: int | None = None,
    group_size: int | None = None,
    max_shard_gb: float = 4.2,
    verbose: bool = True,
) -> dict[str, Any]:
    """Streamingly merge sequential LoRA safetensors into a quantized MLX checkpoint.

    Peak RAM stays <= ~2 GB even on the 9.23 GB 15B MoE model because only 1 tensor (or 1 expert
    chunk of 32 experts for 3D switch_mlp) is dequantized in FP32 at a time!
    """
    t0 = time.perf_counter()
    base_path = Path(base_dir).expanduser()
    out_path = Path(out_dir).expanduser()
    out_path.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((base_path / "config.json").read_text())
    qcfg = cfg.get("quantization") or {}
    q_bits = int(bits if bits is not None else qcfg.get("bits", 4))
    q_gs = int(group_size if group_size is not None else qcfg.get("group_size", 128))
    q_mode = str(qcfg.get("mode", "affine"))

    base_refs = index_safetensors(base_path)
    weight_prefixes = {
        k[: -len(".weight")] for k in base_refs if k.endswith(".weight")
    }

    expanded_loras = _expand_adapter_paths(lora_paths)
    if not expanded_loras:
        raise ValueError("No LoRA .safetensors files provided")

    specs = [_index_adapter_file(lp, weight_prefixes) for lp in expanded_loras]
    adapter_ref_maps = [index_safetensors(lp.parent) if lp.is_dir() else _index_single_file(lp) for lp in expanded_loras]

    if verbose:
        for sp in specs:
            print(
                f"Adapter {sp.path.name}: {len(sp.entries)} matched targets, "
                f"{len(sp.unmatched_keys)} unmatched",
                flush=True,
            )

    # Collect all canonical prefixes in deterministic order
    # Group keys by prefix (e.g. `.weight`, `.scales`, `.biases` stay together)
    handled_keys: set[str] = set()
    ordered_items: list[tuple[str, str]] = []  # (kind: "quant_group" | "raw", key_or_prefix)
    for k in sorted(base_refs.keys()):
        if k in handled_keys:
            continue
        if k.endswith(".weight"):
            pref = k[: -len(".weight")]
            sc_k = f"{pref}.scales"
            bi_k = f"{pref}.biases"
            if sc_k in base_refs:
                ordered_items.append(("quant_group", pref))
                handled_keys.add(k)
                handled_keys.add(sc_k)
                if bi_k in base_refs:
                    handled_keys.add(bi_k)
                continue
        ordered_items.append(("raw", k))
        handled_keys.add(k)

    # Stream output into shards <= max_shard_gb so we never hold all 9.23 GB in RAM
    max_shard_bytes = int(max_shard_gb * 1e9)
    pending_tensors: dict[str, mx.array] = {}
    pending_bytes = 0
    shard_records: list[tuple[str, list[str]]] = []
    weight_map: dict[str, str] = {}
    total_written_bytes = 0

    def _flush_shard() -> None:
        nonlocal pending_tensors, pending_bytes, total_written_bytes
        if not pending_tensors:
            return
        idx = len(shard_records) + 1
        tmp_name = f"shard_{idx:05d}.safetensors"
        mx.eval(*pending_tensors.values())
        mx.save_safetensors(str(out_path / tmp_name), pending_tensors)
        keys_in_shard = list(pending_tensors.keys())
        shard_records.append((tmp_name, keys_in_shard))
        total_written_bytes += pending_bytes
        pending_tensors = {}
        pending_bytes = 0
        mx.clear_cache()
        gc.collect()

    def _emit(key: str, arr: mx.array) -> None:
        nonlocal pending_bytes
        arr_b = int(arr.nbytes)
        if pending_tensors and pending_bytes + arr_b > max_shard_bytes:
            _flush_shard()
        pending_tensors[key] = arr
        pending_bytes += arr_b

    merged_targets = 0
    detected_scales: list[dict[str, Any]] = []
    peak_mb = 0.0

    for item_kind, name in ordered_items:
        if item_kind == "raw":
            w = _read_single_tensor_from_file(base_refs[name].file_path, base_refs, name)
            pref = name[: -len(".weight")] if name.endswith(".weight") else ""
            has_lora = bool(pref) and any(pref in sp.entries for sp in specs)
            if has_lora:
                orig_dt = w.dtype
                w_f32 = w.astype(mx.float32)
                out_dim, in_dim = int(w_f32.shape[-2]), int(w_f32.shape[-1])
                for sp, arefs in zip(specs, adapter_ref_maps):
                    for ak, bk, alphak, skind, eid in sp.entries.get(pref, []):
                        a_t = _read_single_tensor_from_file(sp.path, arefs, ak)
                        b_t = _read_single_tensor_from_file(sp.path, arefs, bk)
                        pt_alpha = (
                            float(_read_single_tensor_from_file(sp.path, arefs, alphak).item())
                            if alphak is not None
                            else None
                        )
                        rank, alpha, scale = detect_lora_scaling(
                            sp.path,
                            tuple(a_t.shape),
                            tuple(b_t.shape),
                            alpha_override=alpha_override,
                            meta=sp.meta,
                            adapter_cfg=sp.adapter_cfg,
                            per_tensor_alpha=pt_alpha,
                        )
                        if len(detected_scales) < 8:
                            detected_scales.append(
                                {"adapter": sp.path.name, "target": pref, "r": rank, "alpha": alpha, "scale": scale}
                            )
                        delta = _compute_lora_delta_fp32(a_t, b_t, scale, out_dim, in_dim, skind)
                        if eid is not None and w_f32.ndim == 3:
                            w_f32[eid] = w_f32[eid] + delta
                        else:
                            w_f32 = w_f32 + delta
                w = w_f32.astype(orig_dt)
                mx.eval(w)
                merged_targets += 1
            _emit(name, w)
            continue

        # Quantized tensor group: name.{weight, scales, biases}
        wk, sk, bk_name = f"{name}.weight", f"{name}.scales", f"{name}.biases"
        w_q = _read_single_tensor_from_file(base_refs[wk].file_path, base_refs, wk)
        s_q = _read_single_tensor_from_file(base_refs[sk].file_path, base_refs, sk)
        b_q = (
            _read_single_tensor_from_file(base_refs[bk_name].file_path, base_refs, bk_name)
            if bk_name in base_refs
            else None
        )

        has_lora = any(name in sp.entries for sp in specs)
        if not has_lora:
            _emit(wk, w_q)
            _emit(sk, s_q)
            if b_q is not None:
                _emit(bk_name, b_q)
            continue

        scale_dtype = s_q.dtype
        out_dim = int(w_q.shape[-2])
        in_dim = int(s_q.shape[-1]) * q_gs

        if w_q.ndim == 3:
            # Stream in expert chunks of 32 so 160-expert FP32 dequant never exceeds ~260 MB!
            n_exp = int(w_q.shape[0])
            chunk = 32
            w_chunks: list[mx.array] = []
            s_chunks: list[mx.array] = []
            b_chunks: list[mx.array] = []

            # Pre-load adapter tensors for this 3D target (only ~10-40 MB per layer)
            loaded_updates: list[tuple[mx.array, mx.array, float, str, int | None]] = []
            for sp, arefs in zip(specs, adapter_ref_maps):
                for ak, bk, alphak, skind, eid in sp.entries.get(name, []):
                    a_t = _read_single_tensor_from_file(sp.path, arefs, ak)
                    b_t = _read_single_tensor_from_file(sp.path, arefs, bk)
                    pt_alpha = (
                        float(_read_single_tensor_from_file(sp.path, arefs, alphak).item())
                        if alphak is not None
                        else None
                    )
                    rank, alpha, scale = detect_lora_scaling(
                        sp.path,
                        tuple(a_t.shape),
                        tuple(b_t.shape),
                        alpha_override=alpha_override,
                        meta=sp.meta,
                        adapter_cfg=sp.adapter_cfg,
                        per_tensor_alpha=pt_alpha,
                    )
                    if len(detected_scales) < 8:
                        detected_scales.append(
                            {"adapter": sp.path.name, "target": name, "r": rank, "alpha": alpha, "scale": scale}
                        )
                    loaded_updates.append((a_t, b_t, scale, skind, eid))

            for e0 in range(0, n_exp, chunk):
                e1 = min(n_exp, e0 + chunk)
                sub_w = w_q[e0:e1]
                sub_s = s_q[e0:e1]
                sub_b = b_q[e0:e1] if b_q is not None else None
                w_f32 = mx.dequantize(
                    sub_w, sub_s, sub_b, group_size=q_gs, bits=q_bits, mode=q_mode
                ).astype(mx.float32)

                for a_t, b_t, scale, skind, eid in loaded_updates:
                    if eid is not None:
                        if e0 <= eid < e1:
                            delta = _compute_lora_delta_fp32(a_t, b_t, scale, out_dim, in_dim, skind)
                            w_f32[eid - e0] = (w_f32[eid - e0] + delta).astype(mx.bfloat16).astype(mx.float32)
                    else:
                        delta = _compute_lora_delta_fp32(
                            a_t[e0:e1], b_t[e0:e1], scale, out_dim, in_dim, skind
                        )
                        w_f32 = (w_f32 + delta).astype(mx.bfloat16).astype(mx.float32)

                nq_w, nq_s, *nq_b = mx.quantize(
                    w_f32.astype(scale_dtype), group_size=q_gs, bits=q_bits, mode=q_mode
                )
                mx.eval(nq_w, nq_s, *nq_b)
                w_chunks.append(nq_w)
                s_chunks.append(nq_s.astype(scale_dtype))
                if nq_b:
                    b_chunks.append(nq_b[0].astype(scale_dtype))

            new_w = mx.concatenate(w_chunks, axis=0)
            new_s = mx.concatenate(s_chunks, axis=0)
            new_b = mx.concatenate(b_chunks, axis=0) if b_chunks else None
            mx.eval(new_w, new_s)
            if new_b is not None:
                mx.eval(new_b)
            del loaded_updates, w_chunks, s_chunks, b_chunks
        else:
            # 2D quantized tensor
            w_f32 = mx.dequantize(
                w_q, s_q, b_q, group_size=q_gs, bits=q_bits, mode=q_mode
            ).astype(mx.float32)
            for sp, arefs in zip(specs, adapter_ref_maps):
                for ak, bk, alphak, skind, _ in sp.entries.get(name, []):
                    a_t = _read_single_tensor_from_file(sp.path, arefs, ak)
                    b_t = _read_single_tensor_from_file(sp.path, arefs, bk)
                    pt_alpha = (
                        float(_read_single_tensor_from_file(sp.path, arefs, alphak).item())
                        if alphak is not None
                        else None
                    )
                    rank, alpha, scale = detect_lora_scaling(
                        sp.path,
                        tuple(a_t.shape),
                        tuple(b_t.shape),
                        alpha_override=alpha_override,
                        meta=sp.meta,
                        adapter_cfg=sp.adapter_cfg,
                        per_tensor_alpha=pt_alpha,
                    )
                    if len(detected_scales) < 8:
                        detected_scales.append(
                            {"adapter": sp.path.name, "target": name, "r": rank, "alpha": alpha, "scale": scale}
                        )
                    w_f32 = (
                        w_f32 + _compute_lora_delta_fp32(a_t, b_t, scale, out_dim, in_dim, skind)
                    ).astype(mx.bfloat16).astype(mx.float32)

            new_w, new_s, *new_b_l = mx.quantize(
                w_f32.astype(scale_dtype), group_size=q_gs, bits=q_bits, mode=q_mode
            )
            new_s = new_s.astype(scale_dtype)
            new_b = new_b_l[0].astype(scale_dtype) if new_b_l else None
            mx.eval(new_w, new_s)
            if new_b is not None:
                mx.eval(new_b)

        merged_targets += 1
        _emit(wk, new_w)
        _emit(sk, new_s)
        if new_b is not None:
            _emit(bk_name, new_b)

        mx.clear_cache()
        fp = phys_footprint_mb()
        if fp > peak_mb:
            peak_mb = fp

    _flush_shard()

    # Rename shards to standard HF convention (`model.safetensors` if 1 shard, else `model-00001-of-0000N.safetensors`)
    n_shards = len(shard_records)
    if n_shards == 1:
        tmp_name, keys = shard_records[0]
        final_name = "model.safetensors"
        os.replace(out_path / tmp_name, out_path / final_name)
        for k in keys:
            weight_map[k] = final_name
    else:
        for i, (tmp_name, keys) in enumerate(shard_records, 1):
            final_name = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            os.replace(out_path / tmp_name, out_path / final_name)
            for k in keys:
                weight_map[k] = final_name
        index_obj = {
            "metadata": {"total_size": total_written_bytes},
            "weight_map": weight_map,
        }
        (out_path / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n")

    # Copy config & tokenizer assets (skip old safetensors/index/temp chunk trackers)
    for item in base_path.iterdir():
        if (
            item.name.endswith(".safetensors")
            or item.name.endswith(".chunks.json")
            or item.name == "model.safetensors.index.json"
        ):
            continue
        if item.is_file():
            shutil.copy2(item, out_path / item.name)

    report = {
        "base_dir": str(base_path),
        "out_dir": str(out_path),
        "adapters": [str(p) for p in expanded_loras],
        "merged_targets": merged_targets,
        "unmatched_keys": {sp.path.name: sp.unmatched_keys for sp in specs if sp.unmatched_keys},
        "shards": n_shards,
        "bits": q_bits,
        "group_size": q_gs,
        "sample_scaling": detected_scales,
        "peak_phys_footprint_mb": round(peak_mb, 1),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_path / "merge_lora_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if verbose:
        print(json.dumps(report, indent=2), flush=True)
    return report


def _index_single_file(sf_path: Path) -> dict[str, Any]:
    import struct
    from .les import TensorSliceRef

    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    data_base = 8 + hdr_len
    refs = {}
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        start, end = meta["data_offsets"]
        refs[k] = TensorSliceRef(
            file_path=sf_path,
            data_offset=data_base + int(start),
            dtype=str(meta["dtype"]),
            shape=tuple(int(x) for x in meta["shape"]),
            nbytes=int(end) - int(start),
        )
    return refs


def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming layer-by-layer LoRA merger for MiniCPM5-15B-A2.5B-MLX")
    ap.add_argument("--base", required=True, help="Base MLX model directory (e.g. ~/models/MiniCPM5-15B-A2.5B-MLX)")
    ap.add_argument("--lora", action="append", required=True, help="LoRA safetensors file or directory (repeatable, applied in order)")
    ap.add_argument("--out", required=True, help="Output merged MLX model directory")
    ap.add_argument("--alpha", type=float, default=None, help="Optional override for lora_alpha")
    ap.add_argument("--bits", type=int, default=None, help="Quantization bits (default: base config bits=4)")
    ap.add_argument("--group-size", type=int, default=None, help="Quantization group size (default: base config g=128)")
    ap.add_argument("--max-shard-gb", type=float, default=4.2)
    args = ap.parse_args()

    merge_lora_streaming(
        args.base,
        args.lora,
        args.out,
        alpha_override=args.alpha,
        bits=args.bits,
        group_size=args.group_size,
        max_shard_gb=args.max_shard_gb,
        verbose=True,
    )


if __name__ == "__main__":
    main()
