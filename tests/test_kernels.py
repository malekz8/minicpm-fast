"""Unit tests for custom Metal kernels: fused_router_topk, fused_swiglu, fused_filt_sparse, presorted_moe_forward."""
from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from minicpm5.kernels.moe import presorted_moe_forward
from minicpm5.kernels.ops import fused_filt_sparse, fused_router_topk, fused_swiglu


def _ref_router_topk(logits: np.ndarray, bias: np.ndarray, top_k: int, scale: float, norm: bool):
    sig = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))
    biased = sig + bias.astype(np.float64)[None, :]
    m = logits.shape[0]
    out_idx = np.zeros((m, top_k), dtype=np.uint32)
    out_w = np.zeros((m, top_k), dtype=np.float32)
    for r in range(m):
        # Deterministic sort: score descending, tie-break by smaller index
        order = sorted(range(logits.shape[1]), key=lambda e: (-biased[r, e], e))[:top_k]
        idx = np.array(order, dtype=np.uint32)
        w = sig[r, idx]
        if norm:
            w = w / (w.sum() + 1e-20)
        w = w * scale
        out_idx[r] = idx
        out_w[r] = w.astype(np.float32)
    return out_idx, out_w


@pytest.mark.parametrize("m,e,k", [(1, 160, 16), (7, 160, 16), (8, 16, 4), (4, 8, 2)])
def test_fused_router_topk_exact(m: int, e: int, k: int):
    rng = np.random.default_rng(42 + m + e)
    logits_np = rng.normal(0.0, 2.0, size=(m, e)).astype(np.float32)
    bias_np = rng.normal(0.0, 0.25, size=(e,)).astype(np.float32)

    ref_idx, ref_w = _ref_router_topk(logits_np, bias_np, top_k=k, scale=3.66, norm=True)
    got_idx, got_w = fused_router_topk(
        mx.array(logits_np),
        mx.array(bias_np),
        top_k=k,
        routed_scaling_factor=3.66,
        norm_topk_prob=True,
    )
    mx.eval(got_idx, got_w)

    np.testing.assert_array_equal(np.asarray(got_idx), ref_idx)
    np.testing.assert_allclose(np.asarray(got_w), ref_w, atol=1e-5, rtol=1e-5)


def test_fused_router_topk_tie_breaking():
    logits = mx.zeros((2, 160), dtype=mx.float32)
    bias = mx.zeros((160,), dtype=mx.float32)
    idx, w = fused_router_topk(logits, bias, top_k=16, routed_scaling_factor=3.66, norm_topk_prob=True)
    mx.eval(idx, w)
    np.testing.assert_array_equal(np.asarray(idx[0]), np.arange(16, dtype=np.uint32))
    np.testing.assert_allclose(np.asarray(w).sum(axis=-1), [3.66, 3.66], atol=1e-5)


@pytest.mark.parametrize("shape", [(1, 1024), (7, 1024), (2, 3, 512), (4, 18)])
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
def test_fused_swiglu_matches_reference(shape: tuple[int, ...], dtype):
    mx.random.seed(7)
    gu = mx.random.normal(shape).astype(dtype)
    i_dim = shape[-1] // 2
    ref = nn.silu(gu[..., :i_dim]) * gu[..., i_dim:]
    got = fused_swiglu(gu)
    mx.eval(ref, got)
    assert got.dtype == dtype
    np.testing.assert_allclose(
        np.asarray(got.astype(mx.float32)),
        np.asarray(ref.astype(mx.float32)),
        atol=2e-2,
        rtol=2e-2,
    )


def test_fused_filt_sparse_matches_reference():
    rng = np.random.default_rng(123)
    v = 4096
    logits_np = rng.normal(0.0, 2.5, size=(4, v)).astype(np.float16)
    top_k, top_p, temp = 20, 0.95, 0.8

    ids, probs = fused_filt_sparse(mx.array(logits_np), top_k=top_k, top_p=top_p, temp=temp)
    mx.eval(ids, probs)
    ids_np = np.asarray(ids)
    probs_np = np.asarray(probs)

    for r in range(4):
        row = logits_np[r].astype(np.float64)
        lse = np.log(np.exp(row - row.max()).sum()) + row.max()
        lp = row - lse
        order = np.argsort(-row, kind="stable")[:top_k]
        np.testing.assert_array_equal(ids_np[r], order.astype(np.int32))
        assert abs(probs_np[r].sum() - 1.0) < 1e-4
        # Top-1 token must carry positive probability
        assert probs_np[r, 0] > 0.0


@pytest.mark.parametrize("m", [1, 2, 4, 8])
def test_presorted_moe_forward_matches_naive_reference(m: int):
    mx.random.seed(99 + m)
    e, d, inter, k = 16, 128, 128, 4
    bits, gs = 4, 64

    x = mx.random.normal((1, m, d)).astype(mx.float16)
    gate_fp = (mx.random.normal((e, inter, d)) * 0.1).astype(mx.float16)
    up_fp = (mx.random.normal((e, inter, d)) * 0.1).astype(mx.float16)
    down_fp = (mx.random.normal((e, d, inter)) * 0.1).astype(mx.float16)

    gw, gs_s, gb = mx.quantize(gate_fp, group_size=gs, bits=bits)
    uw, us_s, ub = mx.quantize(up_fp, group_size=gs, bits=bits)
    dw, ds_s, db = mx.quantize(down_fp, group_size=gs, bits=bits)

    # Dequantize once for exact reference comparison
    g_dq = mx.dequantize(gw, gs_s, gb, group_size=gs, bits=bits).astype(mx.float32)
    u_dq = mx.dequantize(uw, us_s, ub, group_size=gs, bits=bits).astype(mx.float32)
    d_dq = mx.dequantize(dw, ds_s, db, group_size=gs, bits=bits).astype(mx.float32)

    router_logits = mx.random.normal((1, m, e)).astype(mx.float32)
    indices, weights = fused_router_topk(router_logits, None, top_k=k, routed_scaling_factor=3.66)

    got = presorted_moe_forward(
        x, indices, weights,
        gw, gs_s, gb,
        uw, us_s, ub,
        dw, ds_s, db,
        bits=bits, group_size=gs,
    )
    mx.eval(got, indices, weights, g_dq, u_dq, d_dq)

    # Naive per-(row, k) FP32 reference
    x_np = np.asarray(x[0].astype(mx.float32))
    idx_np = np.asarray(indices[0])
    w_np = np.asarray(weights[0].astype(mx.float32))
    g_np, u_np, d_np = np.asarray(g_dq), np.asarray(u_dq), np.asarray(d_dq)

    ref = np.zeros((m, d), dtype=np.float32)
    for r in range(m):
        for j in range(k):
            eid = int(idx_np[r, j])
            gv = x_np[r] @ g_np[eid].T
            uv = x_np[r] @ u_np[eid].T
            hv = (gv / (1.0 + np.exp(-gv))) * uv
            yv = hv @ d_np[eid].T
            ref[r] += w_np[r, j] * yv

    np.testing.assert_allclose(
        np.asarray(got[0].astype(mx.float32)),
        ref,
        atol=3e-2,
        rtol=3e-2,
    )
