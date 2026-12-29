"""Locality-Enhanced Streaming (LES) for 16 GB Apple Silicon:
  1. SSDEmbedding: row-streamed `model.embed_tokens.weight` (-535 MB RAM, bit-identical,
     4,096-row host LRU cache, pread directly from safetensors).
  2. LESExpertBank: adaptive hybrid GPU slot bank + F_NOCACHE SSD pread for cold MoE experts,
     with decayed-LFU eviction and L+1 native prefetch-routing lookahead.
"""
from __future__ import annotations

import concurrent.futures
import fcntl
import json
import os
import struct
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .kernels.moe import presorted_moe_forward, presorted_moe_forward_fused, sparse_cold_moe_forward

# macOS F_NOCACHE fcntl command (bypasses unified buffer cache so cold expert reads
# never pollute macOS page cache or induce memory pressure).
_MACOS_F_NOCACHE = 48

_SAFETENSORS_DTYPE_INFO: dict[str, tuple[np.dtype, mx.Dtype, int]] = {
    "BF16": (np.dtype("<u2"), mx.bfloat16, 2),
    "F16": (np.dtype("<f2"), mx.float16, 2),
    "F32": (np.dtype("<f4"), mx.float32, 4),
    "U32": (np.dtype("<u4"), mx.uint32, 4),
    "I32": (np.dtype("<i4"), mx.int32, 4),
    "U8": (np.dtype("u1"), mx.uint8, 1),
}


@dataclass(frozen=True)
class TensorSliceRef:
    file_path: Path
    data_offset: int  # absolute byte offset in file where tensor data begins
    dtype: str        # safetensors dtype string ("BF16", "U32", "F16", ...)
    shape: tuple[int, ...]
    nbytes: int

    @property
    def row_nbytes(self) -> int:
        if not self.shape or self.shape[0] <= 0:
            return self.nbytes
        return self.nbytes // self.shape[0]

    @property
    def row_shape(self) -> tuple[int, ...]:
        return self.shape[1:]


def index_safetensors(model_dir: str | Path) -> dict[str, TensorSliceRef]:
    """Read only the JSON headers of all safetensors files in `model_dir` (zero weight RAM)."""
    d = Path(model_dir).expanduser()
    index_path = d / "model.safetensors.index.json"
    if index_path.exists():
        wmap = json.loads(index_path.read_text()).get("weight_map", {})
        shard_files = sorted({d / fname for fname in wmap.values()})
    else:
        single = d / "model.safetensors"
        if single.exists():
            shard_files = [single]
        else:
            shard_files = sorted(d.glob("*.safetensors"))

    refs: dict[str, TensorSliceRef] = {}
    for sf in shard_files:
        with open(sf, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        data_base = 8 + hdr_len
        for key, meta in hdr.items():
            if key == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            refs[key] = TensorSliceRef(
                file_path=sf,
                data_offset=data_base + int(start),
                dtype=str(meta["dtype"]),
                shape=tuple(int(x) for x in meta["shape"]),
                nbytes=int(end) - int(start),
            )
    return refs


def _bytes_to_mx(raw: bytes, st_dtype: str, shape: tuple[int, ...]) -> mx.array:
    np_dt, mx_dt, _ = _SAFETENSORS_DTYPE_INFO[st_dtype]
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape)
    if st_dtype == "BF16":
        return mx.array(arr).view(mx.bfloat16)
    return mx.array(arr).astype(mx_dt)


def _open_fd(path: Path, nocache: bool = False) -> int:
    fd = os.open(str(path), os.O_RDONLY)
    if nocache:
        try:
            fcntl.fcntl(fd, _MACOS_F_NOCACHE, 1)
        except OSError:
            pass
    return fd


class SSDEmbedding:
    """Bit-identical SSD row-streamed embedding table with a 4,096-row host LRU cache.

    Saves 535 MB RAM on MiniCPM5-15B-A2.5B (`[130560, 2048]` BF16) while keeping hot tokens
    in ~16 MB host LRU. Callable identically to `nn.Embedding`.
    """

    def __init__(
        self,
        model_dir: str | Path,
        key: str = "model.embed_tokens.weight",
        *,
        lru_capacity: int = 4096,
        nocache: bool = False,
        out_dtype: mx.Dtype | None = None,
        refs: dict[str, TensorSliceRef] | None = None,
    ):
        all_refs = refs if refs is not None else index_safetensors(model_dir)
        if key not in all_refs:
            raise KeyError(f"SSDEmbedding: key {key!r} not found in {model_dir}")
        self.ref = all_refs[key]
        self.vocab_size, self.hidden_size = self.ref.shape
        self.row_bytes = self.ref.row_nbytes
        self.lru_capacity = max(16, int(lru_capacity))
        self.out_dtype = out_dtype
        self._fd = _open_fd(self.ref.file_path, nocache=nocache)
        self._lru: OrderedDict[int, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def close(self) -> None:
        if getattr(self, "_fd", -1) >= 0:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = -1

    def __del__(self) -> None:
        self.close()

    def _get_row_bytes(self, tok_id: int) -> bytes:
        if tok_id < 0 or tok_id >= self.vocab_size:
            raise IndexError(f"token id {tok_id} out of range [0, {self.vocab_size})")
        with self._lock:
            hit = self._lru.get(tok_id)
            if hit is not None:
                self._lru.move_to_end(tok_id)
                self.hits += 1
                return hit
        off = self.ref.data_offset + tok_id * self.row_bytes
        raw = os.pread(self._fd, self.row_bytes, off)
        if len(raw) != self.row_bytes:
            raise IOError(f"short pread for embed row {tok_id}: {len(raw)} != {self.row_bytes}")
        with self._lock:
            self.misses += 1
            self._lru[tok_id] = raw
            self._lru.move_to_end(tok_id)
            while len(self._lru) > self.lru_capacity:
                self._lru.popitem(last=False)
        return raw

    def __call__(self, token_ids: mx.array | list[int]) -> mx.array:
        if isinstance(token_ids, mx.array):
            shape = token_ids.shape
            flat_ids = token_ids.reshape(-1).tolist()
        else:
            arr = np.asarray(token_ids, dtype=np.int64)
            shape = arr.shape
            flat_ids = arr.reshape(-1).tolist()

        if not flat_ids:
            mx_dt = self.out_dtype or _SAFETENSORS_DTYPE_INFO[self.ref.dtype][1]
            return mx.zeros((*shape, self.hidden_size), dtype=mx_dt)

        buf = bytearray(len(flat_ids) * self.row_bytes)
        rb = self.row_bytes
        for i, tid in enumerate(flat_ids):
            buf[i * rb : (i + 1) * rb] = self._get_row_bytes(int(tid))

        out = _bytes_to_mx(bytes(buf), self.ref.dtype, (*shape, self.hidden_size))
        if self.out_dtype is not None and out.dtype != self.out_dtype:
            out = out.astype(self.out_dtype)
        return out

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return (self.hits / tot) if tot else 0.0


# ---------------------------------------------------------------------------
# Adaptive LES Hybrid Expert Cache (`LESExpertBank`)
# ---------------------------------------------------------------------------
_PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")
_FIELD_NAMES = ("weight", "scales", "biases")


@dataclass
class _LayerExpertRefs:
    """Safetensors slice refs for all 9 quantized tensors of one MoE layer's switch_mlp."""

    refs: dict[tuple[str, str], TensorSliceRef]
    expert_bytes: int


class _LayerSlotBank:
    """Fixed-capacity GPU slot bank for one MoE layer with decayed-LFU eviction & optional in-RAM LoRA merge."""

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        num_slots: int,
        layer_refs: _LayerExpertRefs,
        fd_map: dict[Path, int],
        *,
        bits: int = 4,
        group_size: int = 128,
        decay: float = 0.995,
        lora_merger: Any = None,
        cast_scales_bf16: bool = True,
        fuse_gate_up: bool = False,
        initial_eids: list[int] | None = None,
    ):
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.num_slots = min(num_slots, num_experts)
        self.layer_refs = layer_refs
        self.fd_map = fd_map
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.decay = float(decay)
        self.lora_merger = lora_merger
        self.cast_scales_bf16 = bool(cast_scales_bf16)
        self.fuse_gate_up = bool(fuse_gate_up)

        self.tensors: dict[tuple[str, str], mx.array] = {}
        self.expert_to_slot: dict[int, int] = {}
        self.slot_to_expert: list[int] = [-1] * self.num_slots
        self.scores: list[float] = [0.0] * self.num_slots
        self.lut: mx.array = mx.full((self.num_experts,), -1, dtype=mx.int32)
        self._step = 0

        if self.num_slots > 0:
            init_ids = (
                initial_eids[: self.num_slots]
                if (initial_eids is not None and len(initial_eids) >= self.num_slots)
                else list(range(self.num_slots))
            )
            self._bulk_preload(init_ids)
        else:
            for k, ref in layer_refs.refs.items():
                _, mx_dt, _ = _SAFETENSORS_DTYPE_INFO[ref.dtype]
                if self.cast_scales_bf16 and k[1] in ("scales", "biases") and mx_dt == mx.float32:
                    mx_dt = mx.bfloat16
                self.tensors[k] = mx.zeros((0, *ref.row_shape), dtype=mx_dt)
        self._rebuild_lut()

    def _fuse_gate_up_in_place(self) -> None:
        """Concatenate gate_proj + up_proj along output axis into gate_up (0 extra RAM, -1 gather_qmm/layer)."""
        if ("gate_proj", "weight") not in self.tensors or ("up_proj", "weight") not in self.tensors:
            return
        for fname in _FIELD_NAMES:
            gk, uk = ("gate_proj", fname), ("up_proj", fname)
            if gk in self.tensors and uk in self.tensors:
                self.tensors[("gate_up", fname)] = mx.concatenate([self.tensors.pop(gk), self.tensors.pop(uk)], axis=1)
        mx.eval(*self.tensors.values())
        mx.clear_cache()

    def swap_in_experts(
        self,
        victim_slots: list[int],
        new_eids: list[int],
        pool: concurrent.futures.ThreadPoolExecutor | None = None,
    ) -> None:
        """Replace ONLY `victim_slots` with `new_eids` (parallel pread, evaluates immediately!)."""
        if not victim_slots:
            return
        if pool is not None and len(new_eids) > 1:
            futs = [(int(eid), pool.submit(self._pread_expert_raw, int(eid))) for eid in new_eids]
            raw_items = [(eid, *fut.result()) for eid, fut in futs]
        else:
            raw_items = []
            for eid in new_eids:
                rb, lr = self._pread_expert_raw(int(eid))
                raw_items.append((int(eid), rb, lr))
        ct = self.build_cold_overlay_tensors(raw_items)
        if ("gate_up", "weight") in self.tensors:
            for fname in _FIELD_NAMES:
                gk, uk = ("gate_proj", fname), ("up_proj", fname)
                if gk in ct and uk in ct:
                    ct[("gate_up", fname)] = mx.concatenate([ct.pop(gk), ct.pop(uk)], axis=1)
        s_idx = mx.array(victim_slots, dtype=mx.uint32)
        for k in list(self.tensors.keys()):
            if k in ct:
                old_t = self.tensors[k]
                old_t[s_idx] = ct[k]
                self.tensors[k] = old_t
                mx.eval(self.tensors[k])
                del ct[k], old_t
        del ct, s_idx
        prev_lim = mx.set_cache_limit(0)
        mx.clear_cache()
        mx.set_cache_limit(prev_lim)
        for slot, eid in zip(victim_slots, new_eids):
            old = self.slot_to_expert[slot]
            if old >= 0:
                self.expert_to_slot.pop(old, None)
            self.slot_to_expert[slot] = int(eid)
            self.expert_to_slot[int(eid)] = int(slot)
            self.scores[slot] = 1.0
        self._rebuild_lut()

    def _rebuild_lut(self) -> None:
        arr = [-1] * self.num_experts
        for eid, slot in self.expert_to_slot.items():
            if 0 <= eid < self.num_experts:
                arr[eid] = int(slot)
        self.lut = mx.array(arr, dtype=mx.int32)
        mx.eval(self.lut)

    def _pread_expert_raw(self, eid: int) -> tuple[dict[tuple[str, str], bytes], dict | None]:
        out: dict[tuple[str, str], bytes] = {}
        for k, ref in self.layer_refs.refs.items():
            fd = self.fd_map[ref.file_path]
            rb = ref.row_nbytes
            raw = os.pread(fd, rb, ref.data_offset + eid * rb)
            if len(raw) != rb:
                raise IOError(f"LES short pread layer={self.layer_idx} expert={eid} {k}")
            out[k] = raw
        lora_raw = (
            self.lora_merger.pread_expert_lora_bytes(self.layer_idx, eid)
            if self.lora_merger is not None
            else None
        )
        return out, lora_raw

    def _bulk_preload(self, eids: list[int]) -> None:
        """Load initial contiguous experts 0..S-1 in one bulk read per tensor (+ batched GPU LoRA merge)."""
        n = len(eids)
        if n == 0:
            return
        contiguous = eids == list(range(eids[0], eids[0] + n))
        if contiguous:
            start_e = eids[0]
            for k, ref in self.layer_refs.refs.items():
                fd = self.fd_map[ref.file_path]
                rb = ref.row_nbytes
                raw = os.pread(fd, rb * n, ref.data_offset + start_e * rb)
                self.tensors[k] = _bytes_to_mx(raw, ref.dtype, (n, *ref.row_shape))
            if self.lora_merger is not None:
                for pname in _PROJ_NAMES:
                    if not self.lora_merger.has_moe(self.layer_idx, pname):
                        continue
                    nw, ns, nb = self.lora_merger.merge_moe_contiguous_gpu(
                        self.layer_idx,
                        pname,
                        self.tensors[(pname, "weight")],
                        self.tensors[(pname, "scales")],
                        self.tensors.get((pname, "biases")),
                        start_expert=start_e,
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    self.tensors[(pname, "weight")] = nw
                    self.tensors[(pname, "scales")] = ns
                    if nb is not None:
                        self.tensors[(pname, "biases")] = nb
            if self.cast_scales_bf16:
                for k, arr in list(self.tensors.items()):
                    if k[1] in ("scales", "biases") and arr.dtype == mx.float32:
                        self.tensors[k] = arr.astype(mx.bfloat16)
            for slot, eid in enumerate(eids):
                self.expert_to_slot[eid] = slot
                self.slot_to_expert[slot] = eid
                self.scores[slot] = 1.0
            mx.eval(*self.tensors.values())
            if self.lora_merger is not None:
                prev_c = mx.set_cache_limit(0)
                mx.clear_cache()
                mx.set_cache_limit(prev_c)
            else:
                mx.clear_cache()
        else:
            # Non-contiguous hot-expert preload: assemble fresh bank arrays once (zero scatter copies!)
            self.expert_to_slot.clear()
            self.slot_to_expert = [-1] * self.num_slots
            raw_list: list[tuple[int, dict[tuple[str, str], bytes], dict | None]] = []
            for slot, eid in enumerate(eids):
                raw_map, lora_raw = self._pread_expert_raw(int(eid))
                raw_list.append((int(eid), raw_map, lora_raw))
                self.expert_to_slot[int(eid)] = slot
                self.slot_to_expert[slot] = int(eid)
                self.scores[slot] = 1.0
            for pname in _PROJ_NAMES:
                if (pname, "weight") not in self.layer_refs.refs:
                    continue
                ref_w = self.layer_refs.refs[(pname, "weight")]
                ref_s = self.layer_refs.refs[(pname, "scales")]
                ref_b = self.layer_refs.refs.get((pname, "biases"))
                w_arr = _bytes_to_mx(
                    b"".join(r[1][(pname, "weight")] for r in raw_list),
                    ref_w.dtype,
                    (n, *ref_w.row_shape),
                )
                s_arr = _bytes_to_mx(
                    b"".join(r[1][(pname, "scales")] for r in raw_list),
                    ref_s.dtype,
                    (n, *ref_s.row_shape),
                )
                b_arr = (
                    _bytes_to_mx(
                        b"".join(r[1][(pname, "biases")] for r in raw_list),
                        ref_b.dtype,
                        (n, *ref_b.row_shape),
                    )
                    if ref_b is not None
                    else None
                )
                if self.lora_merger is not None and self.lora_merger.has_moe(self.layer_idx, pname):
                    # Merge in small GPU micro-batches of 8 experts to keep peak FP32 scratch < 64 MB
                    merged_w, merged_s, merged_b = [], [], []
                    for st_i in range(0, n, 8):
                        ed_i = min(st_i + 8, n)
                        sub_eids = [r[0] for r in raw_list[st_i:ed_i]]
                        sub_lora = [r[2] or {} for r in raw_list[st_i:ed_i]]
                        mw, ms, mb = self.lora_merger.merge_cold_experts_gpu(
                            self.layer_idx,
                            pname,
                            w_arr[st_i:ed_i],
                            s_arr[st_i:ed_i],
                            b_arr[st_i:ed_i] if b_arr is not None else None,
                            sub_eids,
                            sub_lora,
                            bits=self.bits,
                            group_size=self.group_size,
                        )
                        mx.eval(mw, ms)
                        if mb is not None:
                            mx.eval(mb)
                        merged_w.append(mw)
                        merged_s.append(ms)
                        if mb is not None:
                            merged_b.append(mb)
                    del w_arr, s_arr, b_arr
                    w_arr = mx.concatenate(merged_w, axis=0)
                    s_arr = mx.concatenate(merged_s, axis=0)
                    b_arr = mx.concatenate(merged_b, axis=0) if merged_b else None
                    del merged_w, merged_s, merged_b
                if self.cast_scales_bf16:
                    if s_arr.dtype == mx.float32:
                        s_arr = s_arr.astype(mx.bfloat16)
                    if b_arr is not None and b_arr.dtype == mx.float32:
                        b_arr = b_arr.astype(mx.bfloat16)
                self.tensors[(pname, "weight")] = w_arr
                self.tensors[(pname, "scales")] = s_arr
                if b_arr is not None:
                    self.tensors[(pname, "biases")] = b_arr
                mx.eval(w_arr, s_arr)
                if b_arr is not None:
                    mx.eval(b_arr)
            raw_list.clear()
            if self.lora_merger is not None:
                import gc
                gc.collect()
                prev_c = mx.set_cache_limit(0)
                mx.clear_cache()
                mx.set_cache_limit(prev_c)
            else:
                mx.clear_cache()
        if self.fuse_gate_up:
            self._fuse_gate_up_in_place()
        self._rebuild_lut()

    def build_cold_overlay_tensors(
        self,
        cold_items: list[tuple[int, dict[tuple[str, str], bytes], dict | None]],
    ) -> dict[tuple[str, str], mx.array]:
        """Build tiny temporary [N_cold, ...] tensors for cold experts WITHOUT copying the main bank!"""
        n = len(cold_items)
        eids = [u[0] for u in cold_items]
        out: dict[tuple[str, str], mx.array] = {}
        for pname in _PROJ_NAMES:
            if (pname, "weight") not in self.layer_refs.refs:
                continue
            ref_w = self.layer_refs.refs[(pname, "weight")]
            ref_s = self.layer_refs.refs[(pname, "scales")]
            ref_b = self.layer_refs.refs.get((pname, "biases"))
            w_arr = _bytes_to_mx(
                b"".join(u[1][(pname, "weight")] for u in cold_items),
                ref_w.dtype,
                (n, *ref_w.row_shape),
            )
            s_arr = _bytes_to_mx(
                b"".join(u[1][(pname, "scales")] for u in cold_items),
                ref_s.dtype,
                (n, *ref_s.row_shape),
            )
            b_arr = (
                _bytes_to_mx(
                    b"".join(u[1][(pname, "biases")] for u in cold_items),
                    ref_b.dtype,
                    (n, *ref_b.row_shape),
                )
                if ref_b is not None
                else None
            )
            if self.lora_merger is not None and self.lora_merger.has_moe(self.layer_idx, pname):
                lora_list = [u[2] or {} for u in cold_items]
                if n <= 8:
                    w_arr, s_arr, b_arr = self.lora_merger.merge_cold_experts_gpu(
                        self.layer_idx,
                        pname,
                        w_arr,
                        s_arr,
                        b_arr,
                        eids,
                        lora_list,
                        bits=self.bits,
                        group_size=self.group_size,
                    )
                    mx.eval(w_arr, s_arr)
                    if b_arr is not None:
                        mx.eval(b_arr)
                else:
                    mw_l, ms_l, mb_l = [], [], []
                    for st_i in range(0, n, 8):
                        ed_i = min(st_i + 8, n)
                        mw, ms, mb = self.lora_merger.merge_cold_experts_gpu(
                            self.layer_idx,
                            pname,
                            w_arr[st_i:ed_i],
                            s_arr[st_i:ed_i],
                            b_arr[st_i:ed_i] if b_arr is not None else None,
                            eids[st_i:ed_i],
                            lora_list[st_i:ed_i],
                            bits=self.bits,
                            group_size=self.group_size,
                        )
                        mx.eval(mw, ms)
                        if mb is not None:
                            mx.eval(mb)
                        mw_l.append(mw); ms_l.append(ms)
                        if mb is not None:
                            mb_l.append(mb)
                    w_arr = mx.concatenate(mw_l, axis=0)
                    s_arr = mx.concatenate(ms_l, axis=0)
                    b_arr = mx.concatenate(mb_l, axis=0) if mb_l else None
                    del mw_l, ms_l, mb_l
            if self.cast_scales_bf16:
                if s_arr.dtype == mx.float32:
                    s_arr = s_arr.astype(mx.bfloat16)
                if b_arr is not None and b_arr.dtype == mx.float32:
                    b_arr = b_arr.astype(mx.bfloat16)
            out[(pname, "weight")] = w_arr
            out[(pname, "scales")] = s_arr
            if b_arr is not None:
                out[(pname, "biases")] = b_arr
        if self.lora_merger is not None and n > 4:
            prev_c = mx.set_cache_limit(0)
            mx.clear_cache()
            mx.set_cache_limit(prev_c)
        return out

    def _install_batch_raw(
        self,
        updates: list[tuple[int, int, dict[tuple[str, str], bytes], dict | None]],
    ) -> None:
        if not updates:
            return
        slots_idx = mx.array([u[0] for u in updates], dtype=mx.uint32)
        eids = [u[1] for u in updates]
        for slot, eid, _, _ in updates:
            old_eid = self.slot_to_expert[slot]
            if old_eid >= 0:
                self.expert_to_slot.pop(old_eid, None)
            self.slot_to_expert[slot] = eid
            self.expert_to_slot[eid] = slot
            self.scores[slot] = 1.0

        # Build batched raw tensors [M_miss, ...] per projection; merge LoRA on GPU before slot write!
        for pname in _PROJ_NAMES:
            if (pname, "weight") not in self.layer_refs.refs:
                continue
            ref_w = self.layer_refs.refs[(pname, "weight")]
            ref_s = self.layer_refs.refs[(pname, "scales")]
            ref_b = self.layer_refs.refs.get((pname, "biases"))

            w_arr = _bytes_to_mx(
                b"".join(u[2][(pname, "weight")] for u in updates),
                ref_w.dtype,
                (len(updates), *ref_w.row_shape),
            )
            s_arr = _bytes_to_mx(
                b"".join(u[2][(pname, "scales")] for u in updates),
                ref_s.dtype,
                (len(updates), *ref_s.row_shape),
            )
            b_arr = (
                _bytes_to_mx(
                    b"".join(u[2][(pname, "biases")] for u in updates),
                    ref_b.dtype,
                    (len(updates), *ref_b.row_shape),
                )
                if ref_b is not None
                else None
            )
            if self.lora_merger is not None and self.lora_merger.has_moe(self.layer_idx, pname):
                lora_list = [u[3] or {} for u in updates]
                w_arr, s_arr, b_arr = self.lora_merger.merge_cold_experts_gpu(
                    self.layer_idx,
                    pname,
                    w_arr,
                    s_arr,
                    b_arr,
                    eids,
                    lora_list,
                    bits=self.bits,
                    group_size=self.group_size,
                )
            if self.cast_scales_bf16:
                if s_arr.dtype == mx.float32:
                    s_arr = s_arr.astype(mx.bfloat16)
                if b_arr is not None and b_arr.dtype == mx.float32:
                    b_arr = b_arr.astype(mx.bfloat16)

            self.tensors[(pname, "weight")][slots_idx] = w_arr
            self.tensors[(pname, "scales")][slots_idx] = s_arr
            if b_arr is not None:
                self.tensors[(pname, "biases")][slots_idx] = b_arr

    def pick_victims(self, count: int, pinned_slots: set[int]) -> list[int]:
        """Select `count` lowest decayed-LFU slots not in `pinned_slots`."""
        candidates = [
            (self.scores[s], s) for s in range(self.num_slots) if s not in pinned_slots
        ]
        candidates.sort()
        if len(candidates) < count:
            raise RuntimeError(
                f"LES layer {self.layer_idx}: need {count} slots but only {len(candidates)} unpinned "
                f"(num_slots={self.num_slots}, pinned={len(pinned_slots)}). Increase expert_budget_mb."
            )
        return [s for _, s in candidates[:count]]

    def decay_and_touch(self, used_slots: set[int]) -> None:
        self._step += 1
        d = self.decay
        scores = self.scores
        for s in range(self.num_slots):
            scores[s] *= d
        for s in used_slots:
            scores[s] += 1.0


# Empirically calibrated highest-KLD early MoE layers in MiniCPM5-15B-A2.5B
FRONT_LOADED_CRITICAL_LAYERS = (1, 2, 3, 6, 7, 8)


def build_front_loaded_slots_map(
    num_layers: int,
    first_k_dense_replace: int,
    n_routed_experts: int,
    total_slots_budget: int,
    critical_layers: tuple[int, ...] = FRONT_LOADED_CRITICAL_LAYERS,
) -> dict[int, int]:
    """Allocate 100% resident slots (160/160) to KLD-critical early layers and distribute the rest evenly."""
    moe_layers = [l for l in range(first_k_dense_replace, num_layers)]
    if not moe_layers:
        return {}
    if total_slots_budget >= len(moe_layers) * n_routed_experts:
        return {l: n_routed_experts for l in moe_layers}
    crit = [l for l in critical_layers if l in moe_layers]
    rest = [l for l in moe_layers if l not in crit]
    # Keep critical layers full whenever remaining layers still get >= 80 slots
    if rest and (total_slots_budget - len(crit) * n_routed_experts) // len(rest) >= 80:
        rem_slots = total_slots_budget - len(crit) * n_routed_experts
        per_rest = max(16, min(n_routed_experts, rem_slots // len(rest)))
        out = {l: n_routed_experts for l in crit}
        for l in rest:
            out[l] = per_rest
        return out
    per_all = max(16, min(n_routed_experts, total_slots_budget // len(moe_layers)))
    return {l: per_all for l in moe_layers}


class LESExpertBank:
    """Adaptive Hybrid GPU + SSD Expert Cache across all MoE layers.

    - When `slots_per_layer == n_routed_experts`: 100% resident (zero SSD reads, zero overhead).
    - When `expert_budget_mb` caps GPU slots (e.g. 5500 MB -> ~78% of 4,320 experts):
      holds hot experts in fixed GPU slot banks, streams cold misses via F_NOCACHE pread,
      evicts via decayed-LFU, and overlaps L+1 cold misses via native prefetch-routing lookahead.
    """

    def __init__(
        self,
        model_dir: str | Path,
        num_layers: int,
        first_k_dense_replace: int,
        n_routed_experts: int,
        *,
        expert_budget_mb: int | str = "auto",
        bits: int = 4,
        group_size: int = 128,
        decay: float = 0.995,
        prefetch_workers: int = 4,
        refs: dict[str, TensorSliceRef] | None = None,
        lora_merger: Any = None,
        cast_scales_bf16: bool = True,
        expert_tau: float = 0.0,
        draft_tau: float | None = None,
        exact_boundary_layers: int = 0,
        renorm_dropped: bool = False,
        hot_plan: dict[int, list[int]] | str | Path | None = None,
        slots_map: dict[int, int] | None = None,
        front_loaded: bool = True,
        prefill_chunk: int = 16,
    ):
        self.model_dir = Path(model_dir).expanduser()
        self.num_layers = int(num_layers)
        self.first_k_dense_replace = int(first_k_dense_replace)
        self.n_routed_experts = int(n_routed_experts)
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.lora_merger = lora_merger
        self.cast_scales_bf16 = bool(cast_scales_bf16)
        self.expert_tau = float(expert_tau)
        self.draft_tau = float(draft_tau) if draft_tau is not None else None
        self.exact_boundary_layers = int(exact_boundary_layers)
        self.renorm_dropped = bool(renorm_dropped)
        self.prefill_chunk = max(1, int(prefill_chunk))
        self.record_routing: bool = False
        self.route_counts: dict[int, list[int]] = {}
        self.refs = refs if refs is not None else index_safetensors(self.model_dir)

        self._layer_refs: dict[int, _LayerExpertRefs] = {}
        self._fds: dict[Path, int] = {}
        for l in range(self.first_k_dense_replace, self.num_layers):
            prefix = f"model.layers.{l}.mlp.switch_mlp"
            lrefs: dict[tuple[str, str], TensorSliceRef] = {}
            ebytes = 0
            for pname in _PROJ_NAMES:
                for fname in _FIELD_NAMES:
                    k = f"{prefix}.{pname}.{fname}"
                    if k in self.refs:
                        r = self.refs[k]
                        lrefs[(pname, fname)] = r
                        # Account for BF16 cast halving F32 scale/bias memory footprint in RAM
                        eff_rb = (
                            r.row_nbytes // 2
                            if (self.cast_scales_bf16 and fname in ("scales", "biases") and r.dtype == "F32")
                            else r.row_nbytes
                        )
                        ebytes += eff_rb
                        if r.file_path not in self._fds:
                            self._fds[r.file_path] = _open_fd(r.file_path, nocache=True)
            if lrefs:
                self._layer_refs[l] = _LayerExpertRefs(refs=lrefs, expert_bytes=ebytes)

        n_moe = len(self._layer_refs)
        avg_ebytes = (
            sum(lr.expert_bytes for lr in self._layer_refs.values()) // max(n_moe, 1)
            if n_moe
            else 1
        )
        total_expert_bytes = sum(
            lr.expert_bytes * self.n_routed_experts for lr in self._layer_refs.values()
        )
        self.total_expert_mb = total_expert_bytes / (1024 * 1024)

        if expert_budget_mb in ("full", None):
            # Protect 16 GB machines from accidental 160/160 OOM unless tiny test model or explicitly allowed
            try:
                from .guard import ram_bytes
                if (
                    total_expert_bytes > 2_000_000_000
                    and ram_bytes() <= 18_000_000_000
                    and os.environ.get("MINICPM5_ALLOW_FULL_16GB") != "1"
                ):
                    from .guard import auto_expert_budget_mb
                    budget_b = auto_expert_budget_mb() * 1024 * 1024
                    slots_per_layer = int(budget_b // max(n_moe * avg_ebytes, 1))
                else:
                    slots_per_layer = self.n_routed_experts
            except Exception:
                slots_per_layer = self.n_routed_experts
        elif expert_budget_mb == "auto":
            try:
                from .guard import auto_expert_budget_mb
                if total_expert_bytes <= 2_000_000_000:
                    slots_per_layer = self.n_routed_experts
                else:
                    budget_b = auto_expert_budget_mb() * 1024 * 1024
                    slots_per_layer = int(budget_b // max(n_moe * avg_ebytes, 1))
            except Exception:
                slots_per_layer = self.n_routed_experts
        else:
            budget_b = int(expert_budget_mb) * 1024 * 1024
            slots_per_layer = int(budget_b // max(n_moe * avg_ebytes, 1))

        # Clamp: must hold at least top-16 slots (or n_routed_experts if smaller) for a single pass
        min_slots = min(self.n_routed_experts, 16)
        self.slots_per_layer = max(min_slots, min(self.n_routed_experts, slots_per_layer))
        if slots_map is None and front_loaded and n_moe >= 10 and self.slots_per_layer < self.n_routed_experts:
            slots_map = build_front_loaded_slots_map(
                self.num_layers,
                self.first_k_dense_replace,
                self.n_routed_experts,
                self.slots_per_layer * n_moe,
            )
        self.fully_resident = self.slots_per_layer >= self.n_routed_experts
        self.allocated_mb = (n_moe * self.slots_per_layer * avg_ebytes) / (1024 * 1024)

        parsed_hot: dict[int, list[int]] = {}
        if hot_plan is not None:
            raw_hp = json.loads(Path(hot_plan).expanduser().read_text()) if isinstance(hot_plan, (str, Path)) else hot_plan
            layers_map = raw_hp.get("layers", raw_hp) if isinstance(raw_hp, dict) else {}
            for lk, eids in layers_map.items():
                parsed_hot[int(lk)] = [int(x) for x in eids]
        self._base_hot_plan: dict[str, list[int]] = {str(k): v for k, v in parsed_hot.items()}

        self.banks: dict[int, _LayerSlotBank] = {}
        total_alloc_bytes = 0
        for l, lr in self._layer_refs.items():
            l_slots = (
                max(min_slots, min(self.n_routed_experts, int(slots_map[l])))
                if (slots_map is not None and l in slots_map)
                else self.slots_per_layer
            )
            init_ids = (
                parsed_hot[l]
                if (l_slots < self.n_routed_experts and l in parsed_hot and len(parsed_hot[l]) >= l_slots)
                else None
            )
            bank = _LayerSlotBank(
                l,
                self.n_routed_experts,
                l_slots,
                lr,
                self._fds,
                bits=self.bits,
                group_size=self.group_size,
                decay=decay,
                lora_merger=self.lora_merger,
                cast_scales_bf16=self.cast_scales_bf16,
                initial_eids=init_ids,
            )
            self.banks[l] = bank
            total_alloc_bytes += l_slots * lr.expert_bytes
        self.allocated_mb = total_alloc_bytes / (1024 * 1024)
        self.fully_resident = all(b.num_slots >= self.n_routed_experts for b in self.banks.values())

        # Telemetry
        self.dropped = 0

        self._pool = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=max(4, prefetch_workers),
                thread_name_prefix="les-prefetch",
            )
            if not self.fully_resident
            else None
        )
        self._prefetch_lock = threading.Lock()
        self._prefetch_futures: dict[tuple[int, int], concurrent.futures.Future] = {}

        # Telemetry
        self.hits = 0
        self.misses = 0
        self.prefetches = 0
        self.prefetch_hits = 0
        self.bytes_read = 0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        for fd in list(self._fds.values()):
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()

    def __del__(self) -> None:
        self.close()

    def prefetch_experts(self, layer_idx: int, expert_ids: list[int]) -> None:
        """Asynchronously pread cold experts for `layer_idx` into host memory."""
        if self.fully_resident or self._pool is None or layer_idx not in self.banks:
            return
        bank = self.banks[layer_idx]
        with self._prefetch_lock:
            for eid in expert_ids:
                eid = int(eid)
                if eid in bank.expert_to_slot:
                    continue
                key = (layer_idx, eid)
                if key not in self._prefetch_futures:
                    self._prefetch_futures[key] = self._pool.submit(bank._pread_expert_raw, eid)
                    self.prefetches += 1

    def prefetch_next_layer(
        self,
        next_layer_idx: int,
        h_approx: mx.array,
        next_gate_weight: mx.array,
        next_gate_bias: mx.array | None,
        top_k: int,
    ) -> None:
        """L+1 native prefetch-routing lookahead using layer L+1's tiny resident router."""
        if self.fully_resident or self._pool is None or next_layer_idx not in self.banks:
            return
        # Never prefetch during multi-row prefill or if prefetch queue already has pending entries
        if h_approx.ndim >= 2 and int(h_approx.shape[-2]) > 8:
            return
        with self._prefetch_lock:
            if len(self._prefetch_futures) >= 24:
                return
        # Approximate next-layer top-K experts from current residual stream (last token)
        h_last = h_approx.reshape(-1, h_approx.shape[-1])[-1:]
        logits = (h_last.astype(mx.float32) @ next_gate_weight.astype(mx.float32).T).reshape(-1)
        scores = mx.sigmoid(logits)
        if next_gate_bias is not None:
            scores = scores + next_gate_bias.astype(mx.float32)
        pred_ids = mx.argpartition(-scores, kth=min(top_k, scores.shape[0] - 1))[:top_k]
        mx.eval(pred_ids)
        self.prefetch_experts(next_layer_idx, [int(x) for x in pred_ids.tolist()])

    def _drain_layer_prefetches(self, layer_idx: int) -> None:
        """Discard any unused prefetched futures for `layer_idx` so raw bytes never accumulate."""
        with self._prefetch_lock:
            stale = [k for k in self._prefetch_futures if k[0] == layer_idx]
            for k in stale:
                fut = self._prefetch_futures.pop(k, None)
                if fut is not None:
                    fut.cancel()

    def _fetch_raw(self, layer_idx: int, eid: int) -> tuple[dict[tuple[str, str], bytes], dict | None]:
        key = (layer_idx, eid)
        fut = None
        with self._prefetch_lock:
            fut = self._prefetch_futures.pop(key, None)
        if fut is not None:
            self.prefetch_hits += 1
            raw_pair = fut.result()
        else:
            raw_pair = self.banks[layer_idx]._pread_expert_raw(eid)
        self.bytes_read += self._layer_refs[layer_idx].expert_bytes
        return raw_pair

    def _is_boundary_exact(self, layer_idx: int) -> bool:
        b = self.exact_boundary_layers
        if b <= 0:
            return False
        first_moe = self.first_k_dense_replace
        return (layer_idx < first_moe + b) or (layer_idx >= self.num_layers - b)

    def _dispatch_bank(self, t: dict[tuple[str, str], mx.array], x: mx.array, slot_ids: mx.array, weights: mx.array) -> mx.array:
        if ("gate_up", "weight") in t:
            return presorted_moe_forward_fused(
                x,
                slot_ids,
                weights,
                t[("gate_up", "weight")],
                t[("gate_up", "scales")],
                t.get(("gate_up", "biases")),
                t[("down_proj", "weight")],
                t[("down_proj", "scales")],
                t.get(("down_proj", "biases")),
                bits=self.bits,
                group_size=self.group_size,
            )
        return presorted_moe_forward(
            x,
            slot_ids,
            weights,
            t[("gate_proj", "weight")],
            t[("gate_proj", "scales")],
            t.get(("gate_proj", "biases")),
            t[("up_proj", "weight")],
            t[("up_proj", "scales")],
            t.get(("up_proj", "biases")),
            t[("down_proj", "weight")],
            t[("down_proj", "scales")],
            t.get(("down_proj", "biases")),
            bits=self.bits,
            group_size=self.group_size,
        )

    def _forward_zero_sync(
        self,
        bank: _LayerSlotBank,
        x: mx.array,
        indices: mx.array,
        weights: mx.array,
    ) -> mx.array:
        """Zero-sync GPU LUT path: 0 CPU-GPU syncs, 0 SSD reads, 0 bank copies."""
        slot_ids = bank.lut[indices]
        is_hit = slot_ids >= 0
        # Reuse an already-active hit slot for masked routes so gather_qmm never reads an extra cold slot 0
        fallback = mx.maximum(mx.max(slot_ids, axis=-1, keepdims=True), mx.array(0, dtype=mx.int32))
        safe_slots = mx.where(is_hit, slot_ids, fallback).astype(mx.uint32)
        eff_w = mx.where(is_hit, weights, mx.zeros_like(weights))
        if self.renorm_dropped:
            orig_sum = mx.sum(weights, axis=-1, keepdims=True)
            kept_sum = mx.maximum(mx.sum(eff_w, axis=-1, keepdims=True), mx.array(1e-6, dtype=weights.dtype))
            eff_w = eff_w * (orig_sum / kept_sum)
        return self._dispatch_bank(bank.tensors, x, safe_slots, eff_w)

    def forward_layer(
        self,
        layer_idx: int,
        x: mx.array,
        indices: mx.array,
        weights: mx.array,
    ) -> mx.array:
        """Execute MoE layer `layer_idx` with zero 192 MB bank copies and leak-free prefill."""
        bank = self.banks[layer_idx]
        if self.fully_resident or (bank.num_slots >= self.n_routed_experts and not self.record_routing):
            return self._dispatch_bank(bank.tensors, x, indices, weights)

        # Pure Zero-Sync GPU LUT fast path (when tau >= 1.0 and not exact boundary)
        boundary_exact = self._is_boundary_exact(layer_idx)
        if self.expert_tau >= 1.0 and not boundary_exact:
            if self.record_routing:
                mx.eval(indices)
                rc = self.route_counts.setdefault(layer_idx, [0] * self.n_routed_experts)
                for row_eids in indices.reshape(-1, indices.shape[-1]).tolist():
                    for e in row_eids:
                        rc[int(e)] += 1
            return self._forward_zero_sync(bank, x, indices, weights)

        # Leak-free chunked prefill: evaluate each micro-batch so scratch stays < 100 MB!
        lead = x.shape[:-1]
        d = int(x.shape[-1])
        k = int(indices.shape[-1])
        m_rows = int(indices.size // max(k, 1))
        if m_rows > self.prefill_chunk:
            return self._forward_chunked(layer_idx, x, indices, weights)

        # Materialize tiny routing indices (and weights if threshold skipping is active)
        row_tau_0 = 0.0 if boundary_exact else self.expert_tau
        row_tau_d = (
            row_tau_0
            if (boundary_exact or self.draft_tau is None)
            else self.draft_tau
        )
        need_weights = (row_tau_0 > 0.0) or (row_tau_d > 0.0)
        if need_weights:
            mx.eval(indices, weights)
            w_flat = weights.astype(mx.float32).reshape(m_rows, k).tolist()
        else:
            mx.eval(indices)
            w_flat = None

        idx_2d = indices.reshape(m_rows, k).tolist()
        if self.record_routing:
            rc = self.route_counts.setdefault(layer_idx, [0] * self.n_routed_experts)
            for row_eids in idx_2d:
                for e in row_eids:
                    rc[int(e)] += 1

        # Partition routes into: (a) resident routes on static bank, (b) sparse cold routes on tiny overlay, (c) dropped
        cold_map: dict[int, int] = {}
        cold_eids: list[int] = []
        res_slots: list[int] = []
        res_mask: list[float] = []
        cold_row_ids: list[int] = []
        cold_slot_ids: list[int] = []
        cold_flat_pos: list[int] = []
        has_res = False
        has_cold = False

        for r in range(m_rows):
            rtau = row_tau_0 if r == 0 else row_tau_d
            r_sum = sum(w_flat[r]) if w_flat is not None else 1.0
            inv_sum = 1.0 / max(r_sum, 1e-12)
            # Pick a resident slot from this row (if any) as cache-hot dummy for masked entries
            row_fallback = 0
            for j in range(k):
                s0 = bank.expert_to_slot.get(int(idx_2d[r][j]))
                if s0 is not None:
                    row_fallback = s0
                    break
            for j in range(k):
                eid = int(idx_2d[r][j])
                slot = bank.expert_to_slot.get(eid)
                if slot is not None:
                    self.hits += 1
                    res_slots.append(slot)
                    res_mask.append(1.0)
                    has_res = True
                else:
                    self.misses += 1
                    nw = (w_flat[r][j] * inv_sum) if w_flat is not None else 1.0
                    if rtau <= 0.0 or (rtau < 1.0 and nw >= rtau):
                        cslot = cold_map.get(eid)
                        if cslot is None:
                            cslot = len(cold_eids)
                            cold_map[eid] = cslot
                            cold_eids.append(eid)
                        res_slots.append(row_fallback)
                        res_mask.append(0.0)
                        cold_row_ids.append(r)
                        cold_slot_ids.append(cslot)
                        cold_flat_pos.append(r * k + j)
                        has_cold = True
                    else:
                        self.dropped += 1
                        res_slots.append(row_fallback)
                        res_mask.append(0.0)

        out: mx.array | None = None
        if has_res:
            res_slot_arr = mx.array(res_slots, dtype=mx.uint32).reshape(indices.shape)
            res_w = weights * mx.array(res_mask, dtype=weights.dtype).reshape(weights.shape)
            if self.renorm_dropped and not has_cold:
                orig_sum = mx.sum(weights, axis=-1, keepdims=True)
                kept_sum = mx.maximum(mx.sum(res_w, axis=-1, keepdims=True), mx.array(1e-6, dtype=weights.dtype))
                res_w = res_w * (orig_sum / kept_sum)
            out = self._dispatch_bank(bank.tensors, x, res_slot_arr, res_w)
            if has_cold:
                # Overlap resident GPU MoE compute with parallel NVMe pread of cold experts!
                mx.async_eval(out)

        if has_cold:
            # Parallel F_NOCACHE pread of ONLY the kept cold experts -> tiny zero-copy overlay!
            if len(cold_eids) > 1 and self._pool is not None:
                futs: list[tuple[int, concurrent.futures.Future]] = []
                with self._prefetch_lock:
                    for eid in cold_eids:
                        fut = self._prefetch_futures.pop((layer_idx, eid), None)
                        if fut is not None:
                            self.prefetch_hits += 1
                        else:
                            fut = self._pool.submit(bank._pread_expert_raw, eid)
                        futs.append((eid, fut))
                ebytes = self._layer_refs[layer_idx].expert_bytes
                cold_items = []
                for eid, fut in futs:
                    raw_base, lora_raw = fut.result()
                    self.bytes_read += ebytes
                    cold_items.append((eid, raw_base, lora_raw))
            else:
                cold_items = []
                for eid in cold_eids:
                    raw_base, lora_raw = self._fetch_raw(layer_idx, eid)
                    cold_items.append((eid, raw_base, lora_raw))

            self._drain_layer_prefetches(layer_idx)
            ct = bank.build_cold_overlay_tensors(cold_items)
            # Fuse gate_proj + up_proj on the tiny cold overlay and run ONLY the C active cold routes!
            for fname in _FIELD_NAMES:
                gk, uk = ("gate_proj", fname), ("up_proj", fname)
                if gk in ct and uk in ct:
                    ct[("gate_up", fname)] = mx.concatenate([ct.pop(gk), ct.pop(uk)], axis=1)
            c_rows = mx.array(cold_row_ids, dtype=mx.uint32)
            c_slots = mx.array(cold_slot_ids, dtype=mx.uint32)
            c_pos = mx.array(cold_flat_pos, dtype=mx.uint32)
            c_w = weights.reshape(-1)[c_pos]
            y_cold = sparse_cold_moe_forward(
                x,
                c_rows,
                c_slots,
                c_w,
                ct[("gate_up", "weight")],
                ct[("gate_up", "scales")],
                ct.get(("gate_up", "biases")),
                ct[("down_proj", "weight")],
                ct[("down_proj", "scales")],
                ct.get(("down_proj", "biases")),
                bits=self.bits,
                group_size=self.group_size,
            )
            out = y_cold if out is None else (out + y_cold)
            # Evaluate immediately so cold overlay weights (`ct`) free at this layer
            # instead of accumulating across all 27 MoE layers (~1.2 GB lazy spike!).
            mx.eval(out)
            del ct
        else:
            self._drain_layer_prefetches(layer_idx)

        if out is None:
            return mx.zeros_like(x)
        return out

    def _forward_chunked(
        self,
        layer_idx: int,
        x: mx.array,
        indices: mx.array,
        weights: mx.array,
    ) -> mx.array:
        """Leak-free micro-batched prefill: evaluates each chunk immediately so scratch RAM stays < 100 MB."""
        lead = x.shape[:-1]
        d = int(x.shape[-1])
        k = int(indices.shape[-1])
        x_2d = x.reshape(-1, d)
        idx_2d = indices.reshape(-1, k)
        w_2d = weights.reshape(-1, k)
        n_rows = int(x_2d.shape[0])
        step = self.prefill_chunk
        outs: list[mx.array] = []
        for s in range(0, n_rows, step):
            e = min(s + step, n_rows)
            chunk = self.forward_layer(layer_idx, x_2d[s:e], idx_2d[s:e], w_2d[s:e])
            mx.eval(chunk)
            outs.append(chunk)
        return mx.concatenate(outs, axis=0).reshape(*lead, d)

    def promote_from_counts(self, base_plan: dict[str, list[int]] | None = None) -> int:
        """Promote prefill-active experts into each layer's bank via minimal incremental swaps."""
        if self.fully_resident:
            return 0
        eff_base = base_plan if base_plan is not None else self._base_hot_plan
        total_swaps = 0
        for l, bank in self.banks.items():
            if bank.num_slots >= self.n_routed_experts:
                continue
            rc = self.route_counts.get(l)
            if not rc:
                continue
            base_rank = (
                {eid: idx for idx, eid in enumerate(eff_base.get(str(l), []))}
                if eff_base
                else {}
            )
            order = sorted(range(self.n_routed_experts), key=lambda e: (-rc[e], base_rank.get(e, e)))
            want_set = set(order[: bank.num_slots])
            new_eids = [e for e in order[: bank.num_slots] if e not in bank.expert_to_slot]
            if not new_eids:
                continue
            victim_slots = [
                slot for slot, eid in enumerate(bank.slot_to_expert) if eid not in want_set
            ][: len(new_eids)]
            if len(victim_slots) == len(new_eids):
                bank.swap_in_experts(victim_slots, new_eids, pool=self._pool)
                total_swaps += len(new_eids)
        if total_swaps > 0:
            # Briefly zero MLX's cache limit so Metal releases CoW swap buffers immediately
            import gc
            gc.collect()
            prev_lim = mx.set_cache_limit(0)
            mx.clear_cache()
            mx.set_cache_limit(prev_lim)
        return total_swaps

    def export_hot_plan(self, out_path: str | Path) -> dict[str, Any]:
        """Export per-layer expert IDs sorted hottest-first from recorded routing counts."""
        layers_sorted: dict[str, list[int]] = {}
        for l, counts in sorted(self.route_counts.items()):
            order = sorted(range(len(counts)), key=lambda i: (-counts[i], i))
            layers_sorted[str(l)] = order
        plan = {
            "kind": "minicpm5-hot-experts",
            "version": 1,
            "n_routed_experts": self.n_routed_experts,
            "layers": layers_sorted,
        }
        p = Path(out_path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(plan) + "\n")
        return plan

    def stats(self) -> dict[str, Any]:
        tot = self.hits + self.misses
        return {
            "fully_resident": self.fully_resident,
            "slots_per_layer": self.slots_per_layer,
            "n_routed_experts": self.n_routed_experts,
            "allocated_mb": round(self.allocated_mb, 1),
            "total_expert_mb": round(self.total_expert_mb, 1),
            "expert_tau": self.expert_tau,
            "draft_tau": self.draft_tau,
            "hits": self.hits,
            "misses": self.misses,
            "dropped": self.dropped,
            "hit_rate": round(self.hits / tot, 4) if tot else 1.0,
            "prefetches": self.prefetches,
            "prefetch_hits": self.prefetch_hits,
            "bytes_read_mb": round(self.bytes_read / (1024 * 1024), 2),
        }
