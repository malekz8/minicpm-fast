"""In-RAM runtime LoRA merger (merge-on-load + merge-on-slot-fill) and optional unmerged 2D adapter.

For MiniCPM5-15B-A2.5B-Unbound (`01_s3_sft_r32_lr6e5.safetensors` + `02_s4_dpo_b10_lr25e5.safetensors`),
`InRAMLoRAMerger` eliminates both the 9.22 GB duplicate disk checkpoint AND the ~2.4 GB unmerged
LoRA RAM overhead:
  - Keeps only ~100 KB of safetensors byte-offset metadata + F_NOCACHE file descriptors in RAM.
  - Dense weights (`self_attn.{k,v,o}_proj`, L0 dense MLP, 27x `shared_experts`): merged into 4-bit
    weights in RAM on load (exact sequential Stage 3 -> Stage 4 BF16 IEEE rounding), freeing LoRA
    buffers immediately before `fuse_projections()`.
  - Routed MoE experts (27 x 160): merged on GPU during initial slot preload (32-expert chunks)
    and on any cold LES SSD miss (`F_NOCACHE` pread alongside base expert bytes -> GPU merge ->
    4-bit g128 slot write -> LoRA slice discarded).
  - Result: 0 GB extra disk, 0 MB extra resident RAM, 0% decode matmul overhead.
"""
from __future__ import annotations

import fcntl
import json
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from .les import TensorSliceRef, _bytes_to_mx

_MACOS_F_NOCACHE = 48

_PER_EXPERT_RE = re.compile(
    r"^(model\.layers\.\d+\.mlp)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)$"
)
_STACKED_EXPERT_RE = re.compile(
    r"^(model\.layers\.\d+\.mlp)\.(?:experts|switch_mlp)\.(gate_proj|up_proj|down_proj|gate_up_proj)$"
)
_LAYER_NUM_RE = re.compile(r"^model\.layers\.(\d+)\.")


@dataclass
class LoRAPair:
    lora_a: mx.array   # [r, in_dim] or [E, r, in_dim]
    lora_b: mx.array   # [out_dim, r] or [E, out_dim, r]
    scale: float


def _read_safetensors_meta(path: Path) -> dict[str, Any]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr.get("__metadata__") or {}


def _index_safetensors_file(sf_path: Path) -> tuple[dict[str, Any], dict[str, TensorSliceRef]]:
    with open(sf_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
    meta = hdr.get("__metadata__") or {}
    data_base = 8 + hdr_len
    refs: dict[str, TensorSliceRef] = {}
    for k, info in hdr.items():
        if k == "__metadata__":
            continue
        start, end = info["data_offsets"]
        refs[k] = TensorSliceRef(
            file_path=sf_path,
            data_offset=data_base + int(start),
            dtype=str(info["dtype"]),
            shape=tuple(int(x) for x in info["shape"]),
            nbytes=int(end) - int(start),
        )
    return meta, refs


def _open_nocache_fd(path: Path) -> int:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        fcntl.fcntl(fd, _MACOS_F_NOCACHE, 1)
    except OSError:
        pass
    return fd


def detect_lora_scaling(
    adapter_path: Path,
    lora_a_shape: tuple[int, ...],
    lora_b_shape: tuple[int, ...],
    *,
    alpha_override: float | None = None,
    meta: dict[str, Any] | None = None,
    adapter_cfg: dict[str, Any] | None = None,
    per_tensor_alpha: float | None = None,
) -> tuple[int, float, float]:
    """Detect `(rank, alpha, scale = alpha / rank)` cleanly from metadata/config/tensors."""
    a_tail = lora_a_shape[-2:]
    b_tail = lora_b_shape[-2:]
    common = set(a_tail) & set(b_tail)
    rank = min(common) if common else min(a_tail[0], b_tail[1])

    if alpha_override is not None:
        alpha = float(alpha_override)
    elif per_tensor_alpha is not None:
        alpha = float(per_tensor_alpha)
    else:
        m = meta if meta is not None else _read_safetensors_meta(adapter_path)
        cfg = adapter_cfg
        if cfg is None:
            cfg_path = adapter_path.parent / "adapter_config.json"
            cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        if "scaling" in m:
            sc = float(m["scaling"])
            return int(rank), sc * rank, sc
        raw_alpha = (
            m.get("lora_alpha")
            or m.get("alpha")
            or cfg.get("lora_alpha")
            or cfg.get("alpha")
        )
        alpha = float(raw_alpha) if raw_alpha is not None else float(rank)

    return int(rank), float(alpha), float(alpha) / max(float(rank), 1.0)


def align_lora_ab(
    lora_a: mx.array,
    lora_b: mx.array,
    out_dim: int,
    in_dim: int,
) -> tuple[mx.array, mx.array]:
    """Orient 2D or 3D `(lora_a, lora_b)` to `([..., r, in_dim], [..., out_dim, r])`."""
    if lora_a.ndim == 2:
        if lora_a.shape[1] != in_dim and lora_a.shape[0] == in_dim:
            lora_a = lora_a.T
        if lora_b.shape[0] != out_dim and lora_b.shape[1] == out_dim:
            lora_b = lora_b.T
    elif lora_a.ndim == 3:
        if lora_a.shape[2] != in_dim and lora_a.shape[1] == in_dim:
            lora_a = lora_a.swapaxes(1, 2)
        if lora_b.shape[1] != out_dim and lora_b.shape[2] == out_dim:
            lora_b = lora_b.swapaxes(1, 2)
    return lora_a, lora_b


def _normalize_target_name(raw_key: str) -> tuple[str, str]:
    """Strip PEFT/base_model prefixes and split `(module_path, suffix)`."""
    k = raw_key
    for pref in ("base_model.model.", "base_model."):
        if k.startswith(pref):
            k = k[len(pref) :]
    for suffix, kind in (
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A.default.weight", "A"),
        (".lora_B.default.weight", "B"),
        (".lora_a.weight", "A"),
        (".lora_b.weight", "B"),
        (".lora_a", "A"),
        (".lora_b", "B"),
        (".lora_A", "A"),
        (".lora_B", "B"),
        (".alpha", "alpha"),
    ):
        if k.endswith(suffix):
            base = k[: -len(suffix)]
            if not base.startswith("model.") and base.startswith("layers."):
                base = "model." + base
            return base, kind
    return k, ""


def expand_lora_paths(lora_paths: str | Path | list[str | Path]) -> list[Path]:
    """Expand directories into sorted `.safetensors` files (so 01_s3_sft runs before 02_s4_dpo)."""
    items = [lora_paths] if isinstance(lora_paths, (str, Path)) else list(lora_paths)
    out: list[Path] = []
    for p in items:
        path = Path(p).expanduser()
        if path.is_dir():
            out.extend(sorted(path.glob("*.safetensors")))
        elif path.exists():
            out.append(path)
        else:
            raise FileNotFoundError(f"LoRA path not found: {path}")
    return out


# ---------------------------------------------------------------------------
# Zero-Extra-RAM In-RAM Merge-on-Load + Merge-on-Slot-Fill
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class _LoRAStageEntry:
    stage_idx: int
    fd: int
    ref_a: TensorSliceRef
    ref_b: TensorSliceRef
    scale: float
    slice_kind: str  # "full" | "gate_half" | "up_half" | "single_expert" | "single_expert_gate" | "single_expert_up"
    expert_idx: int | None = None


def _pread_ref(fd: int, ref: TensorSliceRef) -> mx.array:
    raw = os.pread(fd, ref.nbytes, ref.data_offset)
    if len(raw) != ref.nbytes:
        raise IOError(f"short LoRA pread: {len(raw)} != {ref.nbytes}")
    return _bytes_to_mx(raw, ref.dtype, ref.shape)


def _pread_ref_rows(fd: int, ref: TensorSliceRef, start: int, count: int) -> mx.array:
    rb = ref.row_nbytes
    raw = os.pread(fd, rb * count, ref.data_offset + start * rb)
    if len(raw) != rb * count:
        raise IOError(f"short LoRA row pread: {len(raw)} != {rb * count}")
    return _bytes_to_mx(raw, ref.dtype, (count, *ref.row_shape))


def _pread_ref_one_row_bytes(fd: int, ref: TensorSliceRef, row: int) -> bytes:
    rb = ref.row_nbytes
    raw = os.pread(fd, rb, ref.data_offset + row * rb)
    if len(raw) != rb:
        raise IOError(f"short LoRA single-row pread: {len(raw)} != {rb}")
    return raw


def _compute_delta_fp32(
    a_t: mx.array,
    b_t: mx.array,
    scale: float,
    out_dim: int,
    in_dim: int,
    slice_kind: str,
) -> mx.array:
    if slice_kind in ("gate_half", "up_half", "single_expert_gate", "single_expert_up"):
        a_al, b_al = align_lora_ab(a_t, b_t, 2 * out_dim, in_dim)
        b_slice = (
            b_al[..., :out_dim, :]
            if slice_kind in ("gate_half", "single_expert_gate")
            else b_al[..., out_dim : 2 * out_dim, :]
        )
        return (b_slice.astype(mx.float32) @ a_al.astype(mx.float32)) * float(scale)
    a_al, b_al = align_lora_ab(a_t, b_t, out_dim, in_dim)
    return (b_al.astype(mx.float32) @ a_al.astype(mx.float32)) * float(scale)


class InRAMLoRAMerger:
    """Zero-extra-RAM runtime LoRA merger for dense weights (on load) and MoE experts (on slot fill).

    Holds ONLY header metadata + `F_NOCACHE` file descriptors (~100 KB RAM). Never retains
    unmerged LoRA tensors in RAM; merges sequentially (Stage 3 -> BF16 -> Stage 4 -> BF16 -> 4-bit)
    straight into the model's quantized weights.
    """

    def __init__(
        self,
        lora_paths: str | Path | list[str | Path],
        *,
        alpha_override: float | None = None,
    ):
        self.paths = expand_lora_paths(lora_paths)
        if not self.paths:
            raise ValueError("InRAMLoRAMerger requires at least one .safetensors LoRA file")
        self.alpha_override = alpha_override
        self._fds: list[int] = []
        # Dense 2D targets: canonical prefix (e.g. "model.layers.0.self_attn.k_proj") -> [entries]
        self.dense_entries: dict[str, list[_LoRAStageEntry]] = {}
        # 3D MoE expert targets: (layer_idx, proj_name) -> [entries]
        # where proj_name in ("gate_proj", "up_proj", "down_proj")
        self.moe_entries: dict[tuple[int, str], list[_LoRAStageEntry]] = {}
        self.stage_info: list[dict[str, Any]] = []
        self.cold_merges: int = 0
        self.startup_expert_merges: int = 0

        for stage_idx, path in enumerate(self.paths):
            meta, refs = _index_safetensors_file(path)
            cfg_p = path.parent / "adapter_config.json"
            adapter_cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
            fd = _open_nocache_fd(path)
            self._fds.append(fd)

            grouped: dict[str, dict[str, TensorSliceRef]] = {}
            for raw_k, ref in refs.items():
                norm, kind = _normalize_target_name(raw_k)
                if kind:
                    grouped.setdefault(norm, {})[kind] = ref

            n_dense = 0
            n_moe = 0
            sample_scale: float | None = None
            sample_r: int | None = None
            sample_alpha: float | None = None

            for target, parts in grouped.items():
                if "A" not in parts or "B" not in parts:
                    continue
                ref_a, ref_b = parts["A"], parts["B"]
                pt_alpha = float(_pread_ref(fd, parts["alpha"]).item()) if "alpha" in parts else None
                rank, alpha, scale = detect_lora_scaling(
                    path,
                    ref_a.shape,
                    ref_b.shape,
                    alpha_override=alpha_override,
                    meta=meta,
                    adapter_cfg=adapter_cfg,
                    per_tensor_alpha=pt_alpha,
                )
                if sample_scale is None:
                    sample_r, sample_alpha, sample_scale = rank, alpha, scale

                m_stack = _STACKED_EXPERT_RE.match(target)
                if m_stack:
                    mlp_pref, proj = m_stack.groups()
                    m_l = _LAYER_NUM_RE.match(mlp_pref)
                    if m_l:
                        lidx = int(m_l.group(1))
                        if proj == "gate_up_proj":
                            self.moe_entries.setdefault((lidx, "gate_proj"), []).append(
                                _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "gate_half")
                            )
                            self.moe_entries.setdefault((lidx, "up_proj"), []).append(
                                _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "up_half")
                            )
                            n_moe += 2
                        else:
                            self.moe_entries.setdefault((lidx, proj), []).append(
                                _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "full")
                            )
                            n_moe += 1
                        continue

                m_exp = _PER_EXPERT_RE.match(target)
                if m_exp:
                    mlp_pref, eid_s, proj = m_exp.groups()
                    m_l = _LAYER_NUM_RE.match(mlp_pref)
                    if m_l:
                        lidx = int(m_l.group(1))
                        eid = int(eid_s)
                        if proj == "gate_up_proj":
                            self.moe_entries.setdefault((lidx, "gate_proj"), []).append(
                                _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "single_expert_gate", eid)
                            )
                            self.moe_entries.setdefault((lidx, "up_proj"), []).append(
                                _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "single_expert_up", eid)
                            )
                            n_moe += 2
                        else:
                            self.moe_entries.setdefault((lidx, proj), []).append(
                                _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "single_expert", eid)
                            )
                            n_moe += 1
                        continue

                # Standard 2D target (`self_attn.*`, dense L0 `mlp.*`, `shared_experts.*`)
                self.dense_entries.setdefault(target, []).append(
                    _LoRAStageEntry(stage_idx, fd, ref_a, ref_b, scale, "full")
                )
                n_dense += 1

            self.stage_info.append(
                {
                    "file": path.name,
                    "r": sample_r,
                    "alpha": sample_alpha,
                    "scale": sample_scale,
                    "dense_targets": n_dense,
                    "moe_targets": n_moe,
                }
            )

    def close(self) -> None:
        for fd in self._fds:
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __del__(self) -> None:
        self.close()

    def has_dense(self, prefix: str) -> bool:
        return prefix in self.dense_entries

    def has_moe(self, layer_idx: int, proj_name: str) -> bool:
        return (layer_idx, proj_name) in self.moe_entries

    def merge_dense_quantized(
        self,
        prefix: str,
        w_q: mx.array,
        s_q: mx.array,
        b_q: mx.array | None,
        *,
        bits: int = 4,
        group_size: int = 128,
        mode: str = "affine",
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Merge all stages into one 2D quantized tensor in RAM, returning native quantized tuple."""
        entries = self.dense_entries.get(prefix)
        if not entries:
            return w_q, s_q, b_q
        scale_dt = s_q.dtype
        out_dim = int(w_q.shape[-2])
        in_dim = int(s_q.shape[-1]) * group_size
        w_f32 = mx.dequantize(w_q, s_q, b_q, group_size=group_size, bits=bits, mode=mode).astype(mx.float32)

        for e in entries:
            a_t = _pread_ref(e.fd, e.ref_a)
            b_t = _pread_ref(e.fd, e.ref_b)
            delta = _compute_delta_fp32(a_t, b_t, e.scale, out_dim, in_dim, e.slice_kind)
            # Exact sequential IEEE BF16 rounding between stages
            w_f32 = (w_f32 + delta).astype(mx.bfloat16).astype(mx.float32)

        nq_w, nq_s, *nq_b = mx.quantize(
            w_f32.astype(scale_dt), group_size=group_size, bits=bits, mode=mode
        )
        nq_s = nq_s.astype(scale_dt)
        nq_b0 = nq_b[0].astype(scale_dt) if nq_b else None
        mx.eval(nq_w, nq_s)
        if nq_b0 is not None:
            mx.eval(nq_b0)
        return nq_w, nq_s, nq_b0

    def merge_dense_fp(self, prefix: str, w: mx.array) -> mx.array:
        """Merge all stages into an unquantized 2D weight tensor in RAM."""
        entries = self.dense_entries.get(prefix)
        if not entries:
            return w
        orig_dt = w.dtype
        out_dim, in_dim = int(w.shape[-2]), int(w.shape[-1])
        w_f32 = w.astype(mx.float32)
        for e in entries:
            a_t = _pread_ref(e.fd, e.ref_a)
            b_t = _pread_ref(e.fd, e.ref_b)
            delta = _compute_delta_fp32(a_t, b_t, e.scale, out_dim, in_dim, e.slice_kind)
            w_f32 = (w_f32 + delta).astype(mx.bfloat16).astype(mx.float32)
        out = w_f32.astype(orig_dt)
        mx.eval(out)
        return out

    def merge_moe_contiguous_gpu(
        self,
        layer_idx: int,
        proj_name: str,
        w_q: mx.array,
        s_q: mx.array,
        b_q: mx.array | None,
        *,
        start_expert: int = 0,
        bits: int = 4,
        group_size: int = 128,
        mode: str = "affine",
        chunk_size: int = 32,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Fast batched GPU startup merge for contiguous experts `[start_expert .. start_expert + N)`.

        Processes `chunk_size=32` experts at a time (~260 MB peak scratch), immediately discarding
        LoRA slices after each chunk so resident RAM overhead is 0 MB!
        """
        entries = self.moe_entries.get((layer_idx, proj_name))
        if not entries:
            return w_q, s_q, b_q

        n_exp = int(w_q.shape[0])
        scale_dt = s_q.dtype
        out_dim = int(w_q.shape[-2])
        in_dim = int(s_q.shape[-1]) * group_size

        w_chunks: list[mx.array] = []
        s_chunks: list[mx.array] = []
        b_chunks: list[mx.array] = []

        for c0 in range(0, n_exp, chunk_size):
            c1 = min(n_exp, c0 + chunk_size)
            cnt = c1 - c0
            e_start = start_expert + c0
            e_end = start_expert + c1

            sub_w = w_q[c0:c1]
            sub_s = s_q[c0:c1]
            sub_b = b_q[c0:c1] if b_q is not None else None
            w_f32 = mx.dequantize(
                sub_w, sub_s, sub_b, group_size=group_size, bits=bits, mode=mode
            ).astype(mx.float32)

            for e in entries:
                if e.expert_idx is not None:
                    if e_start <= e.expert_idx < e_end:
                        a_t = _pread_ref(e.fd, e.ref_a)
                        b_t = _pread_ref(e.fd, e.ref_b)
                        delta = _compute_delta_fp32(a_t, b_t, e.scale, out_dim, in_dim, e.slice_kind)
                        w_f32[e.expert_idx - e_start] = (
                            (w_f32[e.expert_idx - e_start] + delta).astype(mx.bfloat16).astype(mx.float32)
                        )
                else:
                    a_t = _pread_ref_rows(e.fd, e.ref_a, e_start, cnt)
                    b_t = _pread_ref_rows(e.fd, e.ref_b, e_start, cnt)
                    delta = _compute_delta_fp32(a_t, b_t, e.scale, out_dim, in_dim, e.slice_kind)
                    w_f32 = (w_f32 + delta).astype(mx.bfloat16).astype(mx.float32)

            nq_w, nq_s, *nq_b = mx.quantize(
                w_f32.astype(scale_dt), group_size=group_size, bits=bits, mode=mode
            )
            nq_s = nq_s.astype(scale_dt)
            nq_b0 = nq_b[0].astype(scale_dt) if nq_b else None
            mx.eval(nq_w, nq_s)
            if nq_b0 is not None:
                mx.eval(nq_b0)
            w_chunks.append(nq_w)
            s_chunks.append(nq_s)
            if nq_b0 is not None:
                b_chunks.append(nq_b0)

        self.startup_expert_merges += n_exp
        out_w = mx.concatenate(w_chunks, axis=0) if len(w_chunks) > 1 else w_chunks[0]
        out_s = mx.concatenate(s_chunks, axis=0) if len(s_chunks) > 1 else s_chunks[0]
        out_b = (
            (mx.concatenate(b_chunks, axis=0) if len(b_chunks) > 1 else b_chunks[0])
            if b_chunks
            else None
        )
        mx.eval(out_w, out_s)
        if out_b is not None:
            mx.eval(out_b)
        return out_w, out_s, out_b

    def pread_expert_lora_bytes(self, layer_idx: int, eid: int) -> dict[tuple[int, str], tuple[bytes, bytes]]:
        """Thread-safe F_NOCACHE pread of ONE expert's LoRA slices across all stages.

        Deduplicates shared `gate_up_proj` reads so each stage reads `gate_up_proj` ONCE
        and reuses the raw bytes for both `gate_proj` and `up_proj`.
        """
        raw_cache: dict[tuple[int, int, int], tuple[bytes, bytes]] = {}
        out: dict[tuple[int, str], tuple[bytes, bytes]] = {}
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            entries = self.moe_entries.get((layer_idx, proj_name))
            if not entries:
                continue
            for idx, e in enumerate(entries):
                if e.expert_idx is not None:
                    if e.expert_idx != eid:
                        continue
                    cache_key = (e.stage_idx, e.ref_a.data_offset, -1)
                    if cache_key not in raw_cache:
                        raw_a = os.pread(e.fd, e.ref_a.nbytes, e.ref_a.data_offset)
                        raw_b = os.pread(e.fd, e.ref_b.nbytes, e.ref_b.data_offset)
                        raw_cache[cache_key] = (raw_a, raw_b)
                    out[(idx, proj_name)] = raw_cache[cache_key]
                else:
                    cache_key = (e.stage_idx, e.ref_a.data_offset, eid)
                    if cache_key not in raw_cache:
                        raw_a = _pread_ref_one_row_bytes(e.fd, e.ref_a, eid)
                        raw_b = _pread_ref_one_row_bytes(e.fd, e.ref_b, eid)
                        raw_cache[cache_key] = (raw_a, raw_b)
                    out[(idx, proj_name)] = raw_cache[cache_key]
        return out

    def merge_cold_experts_gpu(
        self,
        layer_idx: int,
        proj_name: str,
        w_q: mx.array,
        s_q: mx.array,
        b_q: mx.array | None,
        eids: list[int],
        lora_raw_list: list[dict[tuple[int, str], tuple[bytes, bytes]]],
        *,
        bits: int = 4,
        group_size: int = 128,
        mode: str = "affine",
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        """Merge a small batch of cold-missed experts (`[M_miss, ...]`) on GPU straight into 4-bit."""
        entries = self.moe_entries.get((layer_idx, proj_name))
        if not entries or not eids:
            return w_q, s_q, b_q

        m = len(eids)
        scale_dt = s_q.dtype
        out_dim = int(w_q.shape[-2])
        in_dim = int(s_q.shape[-1]) * group_size
        w_f32 = mx.dequantize(w_q, s_q, b_q, group_size=group_size, bits=bits, mode=mode).astype(mx.float32)

        for idx, e in enumerate(entries):
            if e.expert_idx is not None:
                for row_i, eid in enumerate(eids):
                    if eid == e.expert_idx and (idx, proj_name) in lora_raw_list[row_i]:
                        ra, rb = lora_raw_list[row_i][(idx, proj_name)]
                        a_t = _bytes_to_mx(ra, e.ref_a.dtype, e.ref_a.shape)
                        b_t = _bytes_to_mx(rb, e.ref_b.dtype, e.ref_b.shape)
                        delta = _compute_delta_fp32(a_t, b_t, e.scale, out_dim, in_dim, e.slice_kind)
                        w_f32[row_i] = (w_f32[row_i] + delta).astype(mx.bfloat16).astype(mx.float32)
            else:
                raw_a_cat = b"".join(lora_raw_list[r][(idx, proj_name)][0] for r in range(m))
                raw_b_cat = b"".join(lora_raw_list[r][(idx, proj_name)][1] for r in range(m))
                a_t = _bytes_to_mx(raw_a_cat, e.ref_a.dtype, (m, *e.ref_a.row_shape))
                b_t = _bytes_to_mx(raw_b_cat, e.ref_b.dtype, (m, *e.ref_b.row_shape))
                delta = _compute_delta_fp32(a_t, b_t, e.scale, out_dim, in_dim, e.slice_kind)
                w_f32 = (w_f32 + delta).astype(mx.bfloat16).astype(mx.float32)

        nq_w, nq_s, *nq_b = mx.quantize(
            w_f32.astype(scale_dt), group_size=group_size, bits=bits, mode=mode
        )
        nq_s = nq_s.astype(scale_dt)
        nq_b0 = nq_b[0].astype(scale_dt) if nq_b else None
        self.cold_merges += m
        return nq_w, nq_s, nq_b0

    def stats(self) -> dict[str, Any]:
        return {
            "mode": "in_ram_merge_on_load_and_slot_fill",
            "stages": self.stage_info,
            "startup_expert_merges": self.startup_expert_merges,
            "cold_expert_merges": self.cold_merges,
        }


# ---------------------------------------------------------------------------
# Optional Unmerged Runtime 2D LoRA Adapter (kept for lightweight debugging)
# ---------------------------------------------------------------------------
class RuntimeLoRALinear(nn.Module):
    """Wraps a frozen Linear / QuantizedLinear with additive runtime LoRA delta(s)."""

    def __init__(self, base: nn.Module, pairs: list[LoRAPair]):
        super().__init__()
        self.base = base
        self.pairs = pairs

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        x_f = x.astype(mx.float32)
        delta = None
        for p in self.pairs:
            d = (x_f @ p.lora_a.astype(mx.float32).T) @ p.lora_b.astype(mx.float32).T
            d = d * p.scale
            delta = d if delta is None else (delta + d)
        if delta is not None:
            y = y + delta.astype(y.dtype)
        return y


class LoRAAdapter:
    """Attach one or more sequential LoRA safetensors files at runtime (2D unmerged mode)."""

    def __init__(self, adapter_paths: list[str | Path], alpha_override: float | None = None):
        self.adapter_paths = expand_lora_paths(adapter_paths)
        self.alpha_override = alpha_override
        self.attached_modules: list[str] = []

    def attach(self, model: nn.Module) -> dict[str, int]:
        if getattr(model, "fused", False):
            raise RuntimeError(
                "Attach unmerged RuntimeLoRALinear before fuse_projections(), or use load_fast(..., lora_paths=...)."
            )

        per_module: dict[str, list[LoRAPair]] = {}
        for ap in self.adapter_paths:
            meta = _read_safetensors_meta(ap)
            tensors = mx.load(str(ap))
            grouped: dict[str, dict[str, mx.array]] = {}
            for k, v in tensors.items():
                mod_name, kind = _normalize_target_name(k)
                if kind:
                    grouped.setdefault(mod_name, {})[kind] = v
            for mod_name, parts in grouped.items():
                if "A" not in parts or "B" not in parts:
                    continue
                a_t, b_t = parts["A"], parts["B"]
                pt_alpha = float(parts["alpha"].item()) if "alpha" in parts else None
                _, _, scale = detect_lora_scaling(
                    ap,
                    tuple(a_t.shape),
                    tuple(b_t.shape),
                    alpha_override=self.alpha_override,
                    meta=meta,
                    per_tensor_alpha=pt_alpha,
                )
                per_module.setdefault(mod_name, []).append(LoRAPair(a_t, b_t, scale))

        wrapped = 0
        for mod_name, pairs in per_module.items():
            parts = mod_name.split(".")
            cur: Any = model
            ok = True
            for p in parts[:-1]:
                if p.isdigit() and isinstance(cur, list):
                    idx = int(p)
                    if idx < len(cur):
                        cur = cur[idx]
                    else:
                        ok = False
                        break
                elif hasattr(cur, p):
                    cur = getattr(cur, p)
                else:
                    ok = False
                    break
            if not ok or not hasattr(cur, parts[-1]):
                continue
            leaf = getattr(cur, parts[-1])
            if isinstance(leaf, (nn.Linear, nn.QuantizedLinear)):
                out_dim = int(leaf.weight.shape[0])
                in_dim = (
                    int(leaf.scales.shape[-1] * leaf.group_size)
                    if isinstance(leaf, nn.QuantizedLinear)
                    else int(leaf.weight.shape[1])
                )
                aligned = [
                    LoRAPair(*align_lora_ab(p.lora_a, p.lora_b, out_dim, in_dim), p.scale)
                    for p in pairs
                ]
                setattr(cur, parts[-1], RuntimeLoRALinear(leaf, aligned))
                self.attached_modules.append(mod_name)
                wrapped += 1
        return {"wrapped_2d_modules": wrapped}
