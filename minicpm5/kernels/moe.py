"""Pre-sorted quantized MoE expert dispatch using MLX `gather_qmm(..., sorted_indices=True)`.

For verify batches (M >= 2, e.g. DSpark M = 2..8) and prefill, sorting the (row, k) assignments
by expert ID groups all tokens sharing an expert consecutively, allowing MLX's sorted gather_qmm
kernel to read each active expert's 4-bit weights ONCE from unified DRAM across all rows instead
of re-reading per token!
"""
from __future__ import annotations

import math
import mlx.core as mx
import mlx.nn as nn

from .ops import fused_swiglu


def presorted_moe_forward_fused(
    x: mx.array,
    indices: mx.array,
    weights: mx.array,
    gate_up_w: mx.array,
    gate_up_s: mx.array,
    gate_up_b: mx.array | None,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array | None,
    *,
    bits: int = 4,
    group_size: int = 128,
    down_bits: int | None = None,
    down_group_size: int | None = None,
    mode: str = "affine",
    sort_threshold_m: int = 2,
) -> mx.array:
    """Fused gate_up_proj + fused_swiglu + down_proj MoE dispatch (1 fewer gather_qmm/layer)."""
    d_bits = bits if down_bits is None else down_bits
    d_gs = group_size if down_group_size is None else down_group_size
    lead = x.shape[:-1]
    d = int(x.shape[-1])
    k = int(indices.shape[-1])
    m = math.prod(lead) if lead else 1

    x_2d = x.reshape(m, d)
    idx_2d = indices.reshape(m, k).astype(mx.uint32)
    w_2d = weights.reshape(m, k).astype(x.dtype)

    if m >= sort_threshold_m:
        flat_idx = idx_2d.reshape(m * k)
        order = mx.argsort(flat_idx)
        inv_order = mx.argsort(order)
        sorted_experts = flat_idx[order]
        row_ids = (order // k).astype(mx.uint32)

        x_in = x_2d[:, None, :]
        gu = mx.gather_qmm(
            x_in,
            gate_up_w,
            gate_up_s,
            gate_up_b,
            lhs_indices=row_ids,
            rhs_indices=sorted_experts,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=True,
        )
        h = fused_swiglu(gu)
        y_sorted = mx.gather_qmm(
            h,
            down_w,
            down_s,
            down_b,
            rhs_indices=sorted_experts,
            transpose=True,
            group_size=d_gs,
            bits=d_bits,
            mode=mode,
            sorted_indices=True,
        )
        y = y_sorted[inv_order].reshape(m, k, d)
    else:
        x_exp = x_2d[:, None, None, :]
        gu = mx.gather_qmm(
            x_exp,
            gate_up_w,
            gate_up_s,
            gate_up_b,
            rhs_indices=idx_2d,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=False,
        )
        h = fused_swiglu(gu)
        y = mx.gather_qmm(
            h,
            down_w,
            down_s,
            down_b,
            rhs_indices=idx_2d,
            transpose=True,
            group_size=d_gs,
            bits=d_bits,
            mode=mode,
            sorted_indices=False,
        ).squeeze(-2)

    out = mx.sum(y * w_2d[..., None], axis=1)
    return out.reshape(*lead, d)


def sparse_cold_moe_forward(
    x: mx.array,
    row_ids: mx.array,
    slot_ids: mx.array,
    weights: mx.array,
    gate_up_w: mx.array,
    gate_up_s: mx.array,
    gate_up_b: mx.array | None,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array | None,
    *,
    bits: int = 4,
    group_size: int = 128,
    down_bits: int | None = None,
    down_group_size: int | None = None,
    mode: str = "affine",
) -> mx.array:
    """Sparse cold-overlay MoE forward: runs gather_qmm ONLY on the C active cold routes.

    Instead of computing all M*K routes and multiplying (M*K - C) of them by zero,
    dispatches strictly C matvecs (typically C = 1..4) and scatter-adds into [M, D].
    """
    d_bits = bits if down_bits is None else down_bits
    d_gs = group_size if down_group_size is None else down_group_size
    lead = x.shape[:-1]
    d = int(x.shape[-1])
    m = math.prod(lead) if lead else 1
    c = int(slot_ids.size)
    if c == 0:
        return mx.zeros_like(x)

    x_2d = x.reshape(m, d)
    r_u = row_ids.reshape(c).astype(mx.uint32)
    s_u = slot_ids.reshape(c).astype(mx.uint32)
    w_c = weights.reshape(c).astype(x.dtype)

    use_sorted = c >= 2
    if use_sorted:
        order = mx.argsort(s_u)
        r_u = r_u[order]
        s_u = s_u[order]
        w_c = w_c[order]

    x_in = x_2d[:, None, :]
    gu = mx.gather_qmm(
        x_in,
        gate_up_w,
        gate_up_s,
        gate_up_b,
        lhs_indices=r_u,
        rhs_indices=s_u,
        transpose=True,
        group_size=group_size,
        bits=bits,
        mode=mode,
        sorted_indices=use_sorted,
    )
    h = fused_swiglu(gu)
    y = mx.gather_qmm(
        h,
        down_w,
        down_s,
        down_b,
        rhs_indices=s_u,
        transpose=True,
        group_size=d_gs,
        bits=d_bits,
        mode=mode,
        sorted_indices=use_sorted,
    ).squeeze(-2)
    yw = y * w_c[:, None]
    if m == 1:
        out_2d = mx.sum(yw, axis=0, keepdims=True)
    else:
        out_2d = mx.zeros((m, d), dtype=x.dtype).at[r_u].add(yw)
    return out_2d.reshape(*lead, d)


def presorted_moe_forward(
    x: mx.array,
    indices: mx.array,
    weights: mx.array,
    gate_w: mx.array,
    gate_s: mx.array,
    gate_b: mx.array | None,
    up_w: mx.array,
    up_s: mx.array,
    up_b: mx.array | None,
    down_w: mx.array,
    down_s: mx.array,
    down_b: mx.array | None,
    *,
    bits: int = 4,
    group_size: int = 128,
    down_bits: int | None = None,
    down_group_size: int | None = None,
    mode: str = "affine",
    sort_threshold_m: int = 2,
) -> mx.array:
    """Compute weighted top-K SwiGLU MoE output for x [..., D].

    Args:
      x: [..., D] hidden states
      indices: [..., K] integer expert indices (0..E-1)
      weights: [..., K] routing weights (already normalized & scaled by routed_scaling_factor)
      gate_w, gate_s, gate_b: quantized SwitchLinear tensors [E, I, D_packed]
      up_w, up_s, up_b:       quantized SwitchLinear tensors [E, I, D_packed]
      down_w, down_s, down_b: quantized SwitchLinear tensors [E, D, I_packed]
      sort_threshold_m:       sort expert assignments whenever M >= this (default 2 for verify)

    Returns:
      [..., D] weighted sum across the K selected experts (same dtype as x).
    """
    d_bits = bits if down_bits is None else down_bits
    d_gs = group_size if down_group_size is None else down_group_size
    lead = x.shape[:-1]
    d = int(x.shape[-1])
    k = int(indices.shape[-1])
    m = math.prod(lead) if lead else 1

    x_2d = x.reshape(m, d)
    idx_2d = indices.reshape(m, k).astype(mx.uint32)
    w_2d = weights.reshape(m, k).astype(x.dtype)

    if m >= sort_threshold_m:
        flat_idx = idx_2d.reshape(m * k)
        order = mx.argsort(flat_idx)
        inv_order = mx.argsort(order)
        sorted_experts = flat_idx[order]
        row_ids = (order // k).astype(mx.uint32)

        # x_in has shape [M, 1, D]; lhs_indices selects each sorted assignment's row without copying x
        x_in = x_2d[:, None, :]
        g = mx.gather_qmm(
            x_in,
            gate_w,
            gate_s,
            gate_b,
            lhs_indices=row_ids,
            rhs_indices=sorted_experts,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=True,
        )
        u = mx.gather_qmm(
            x_in,
            up_w,
            up_s,
            up_b,
            lhs_indices=row_ids,
            rhs_indices=sorted_experts,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=True,
        )
        h = nn.silu(g) * u
        y_sorted = mx.gather_qmm(
            h,
            down_w,
            down_s,
            down_b,
            rhs_indices=sorted_experts,
            transpose=True,
            group_size=d_gs,
            bits=d_bits,
            mode=mode,
            sorted_indices=True,
        )
        y = y_sorted[inv_order].reshape(m, k, d)
    else:
        # M == 1 (single-token decode): expand x to [1, 1, 1, D] and dispatch directly
        x_exp = x_2d[:, None, None, :]
        g = mx.gather_qmm(
            x_exp,
            gate_w,
            gate_s,
            gate_b,
            rhs_indices=idx_2d,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=False,
        )
        u = mx.gather_qmm(
            x_exp,
            up_w,
            up_s,
            up_b,
            rhs_indices=idx_2d,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
            sorted_indices=False,
        )
        h = nn.silu(g) * u
        y = mx.gather_qmm(
            h,
            down_w,
            down_s,
            down_b,
            rhs_indices=idx_2d,
            transpose=True,
            group_size=d_gs,
            bits=d_bits,
            mode=mode,
            sorted_indices=False,
        ).squeeze(-2)

    out = (y * w_2d[..., None]).sum(axis=1)
    return out.reshape(*lead, d)
