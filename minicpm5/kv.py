"""Contiguous pre-allocated FP16 & optional Q8 KV cache with O(1) speculative rollback.

MiniCPM5-15B-A2.5B has 28 layers x 2 KV heads x 128 head_dim x (K,V) x 2 bytes = 28 KiB/tok
(28,672 B/tok) in FP16, or ~15 KiB/tok in Q8 (group_size=64) for >32K context.
"""
from __future__ import annotations

from typing import Optional

import mlx.core as mx


class PreallocKVCache:
    """Contiguous pre-allocated FP16/BF16 KV cache with zero-copy slice writes & O(1) trim."""

    def __init__(
        self,
        step: int = 256,
        max_len: int | None = None,
        dtype: mx.Dtype | None = None,
    ):
        self.step = max(16, int(step))
        self.max_len = int(max_len) if max_len is not None else None
        self.dtype: mx.Dtype | None = dtype
        self.keys: Optional[mx.array] = None
        self.values: Optional[mx.array] = None
        self.offset: int = 0

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(self.keys.nbytes + self.values.nbytes)

    def _grow(self, b: int, n_kv_heads: int, head_dim: int, need: int, dtype: mx.Dtype) -> None:
        if self.max_len is not None:
            new_cap = min(self.max_len, max(need, ((need + self.step - 1) // self.step) * self.step))
            if need > self.max_len:
                new_cap = ((need + self.step - 1) // self.step) * self.step
        else:
            new_cap = ((need + self.step - 1) // self.step) * self.step

        if self.keys is None:
            self.keys = mx.zeros((b, n_kv_heads, new_cap, head_dim), dtype=dtype)
            self.values = mx.zeros((b, n_kv_heads, new_cap, head_dim), dtype=dtype)
            return

        cur_cap = self.keys.shape[2]
        if new_cap <= cur_cap:
            return
        extra = new_cap - cur_cap
        pad = mx.zeros((b, n_kv_heads, extra, head_dim), dtype=dtype)
        self.keys = mx.concatenate([self.keys, pad], axis=2)
        self.values = mx.concatenate([self.values, pad], axis=2)

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        b, n_kv_heads, seq_len, head_dim = keys.shape
        target_dtype = self.dtype if self.dtype is not None else keys.dtype
        prev = self.offset
        end = prev + seq_len
        if self.keys is None or end > self.keys.shape[2]:
            self._grow(b, n_kv_heads, head_dim, end, target_dtype)
        k_in = keys.astype(target_dtype) if keys.dtype != target_dtype else keys
        v_in = values.astype(target_dtype) if values.dtype != target_dtype else values
        self.keys[..., prev:end, :] = k_in
        self.values[..., prev:end, :] = v_in
        self.offset = end
        return self.keys[..., :end, :], self.values[..., :end, :]

    def trim(self, n: int) -> int:
        """O(1) speculative rollback: discard the last `n` cached tokens."""
        n = min(max(0, int(n)), self.offset)
        self.offset -= n
        return n

    def truncate(self, new_offset: int) -> None:
        self.offset = max(0, min(int(new_offset), self.offset))

    def snapshot(self) -> tuple[Optional[mx.array], Optional[mx.array], int]:
        if self.keys is None or self.offset == 0:
            return None, None, 0
        k = mx.array(self.keys[..., : self.offset, :])
        v = mx.array(self.values[..., : self.offset, :])
        return k, v, self.offset

    def restore(self, snap: tuple[Optional[mx.array], Optional[mx.array], int]) -> None:
        k, v, off = snap
        if k is None or off == 0:
            self.keys = None
            self.values = None
            self.offset = 0
            return
        self.keys = mx.array(k)
        self.values = mx.array(v)
        self.offset = int(off)


class QuantizedKVCache:
    """Pre-allocated 8-bit affine quantized KV cache for >32K contexts (~15 KiB/tok)."""

    def __init__(
        self,
        bits: int = 8,
        group_size: int = 64,
        step: int = 256,
    ):
        self.bits = int(bits)
        self.group_size = int(group_size)
        self.step = max(16, int(step))
        self.keys: Optional[tuple[mx.array, mx.array, mx.array]] = None
        self.values: Optional[tuple[mx.array, mx.array, mx.array]] = None
        self.offset: int = 0

    @property
    def nbytes(self) -> int:
        if self.keys is None or self.values is None:
            return 0
        return int(sum(a.nbytes for a in self.keys) + sum(a.nbytes for a in self.values))

    @staticmethod
    def _alloc_tuple(sample: tuple[mx.array, mx.array, mx.array], cap: int) -> tuple[mx.array, mx.array, mx.array]:
        out = []
        for a in sample:
            shape = list(a.shape)
            shape[2] = cap
            out.append(mx.zeros(tuple(shape), dtype=a.dtype))
        return (out[0], out[1], out[2])

    @staticmethod
    def _grow_tuple(
        cur: tuple[mx.array, mx.array, mx.array], new_cap: int
    ) -> tuple[mx.array, mx.array, mx.array]:
        cur_cap = cur[0].shape[2]
        if new_cap <= cur_cap:
            return cur
        extra = new_cap - cur_cap
        out = []
        for a in cur:
            shape = list(a.shape)
            shape[2] = extra
            out.append(mx.concatenate([a, mx.zeros(tuple(shape), dtype=a.dtype)], axis=2))
        return (out[0], out[1], out[2])

    def update_and_fetch(
        self, keys: mx.array, values: mx.array
    ) -> tuple[tuple[mx.array, mx.array, mx.array], tuple[mx.array, mx.array, mx.array]]:
        seq_len = keys.shape[2]
        prev = self.offset
        end = prev + seq_len

        qk = mx.quantize(keys, group_size=self.group_size, bits=self.bits)
        qv = mx.quantize(values, group_size=self.group_size, bits=self.bits)

        if self.keys is None:
            cap = ((end + self.step - 1) // self.step) * self.step
            self.keys = self._alloc_tuple(qk, cap)
            self.values = self._alloc_tuple(qv, cap)
        elif end > self.keys[0].shape[2]:
            cap = ((end + self.step - 1) // self.step) * self.step
            self.keys = self._grow_tuple(self.keys, cap)
            self.values = self._grow_tuple(self.values, cap)

        for dst, src in zip(self.keys, qk):
            dst[..., prev:end, :] = src
        for dst, src in zip(self.values, qv):
            dst[..., prev:end, :] = src
        self.offset = end

        k_view = tuple(a[..., :end, :] for a in self.keys)
        v_view = tuple(a[..., :end, :] for a in self.values)
        return k_view, v_view  # type: ignore[return-value]

    def fetch_dequantized(self, dtype: mx.Dtype = mx.float16) -> tuple[mx.array, mx.array]:
        assert self.keys is not None and self.values is not None
        end = self.offset
        k = mx.dequantize(
            self.keys[0][..., :end, :],
            self.keys[1][..., :end, :],
            self.keys[2][..., :end, :],
            group_size=self.group_size,
            bits=self.bits,
            dtype=dtype,
        )
        v = mx.dequantize(
            self.values[0][..., :end, :],
            self.values[1][..., :end, :],
            self.values[2][..., :end, :],
            group_size=self.group_size,
            bits=self.bits,
            dtype=dtype,
        )
        return k, v

    def trim(self, n: int) -> int:
        n = min(max(0, int(n)), self.offset)
        self.offset -= n
        return n

    def truncate(self, new_offset: int) -> None:
        self.offset = max(0, min(int(new_offset), self.offset))


def make_kv_cache(
    num_layers: int,
    *,
    kv_bits: int = 16,
    kv_group_size: int = 64,
    step: int = 256,
    max_len: int | None = None,
    dtype: mx.Dtype | None = None,
) -> list[PreallocKVCache | QuantizedKVCache]:
    if kv_bits == 8:
        return [
            QuantizedKVCache(bits=8, group_size=kv_group_size, step=step)
            for _ in range(num_layers)
        ]
    return [PreallocKVCache(step=step, max_len=max_len, dtype=dtype) for _ in range(num_layers)]


def rollback_cache(cache: list[PreallocKVCache | QuantizedKVCache], n: int) -> None:
    if n <= 0:
        return
    for c in cache:
        c.trim(n)
